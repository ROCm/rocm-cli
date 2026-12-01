// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT

//! Static contract test: no function builds a name from only the process id
//! and a wall-clock read, the shape that let two tests in one process share a
//! scratch root (issue #621). The rule, what each exemption guarantees, the
//! `ALLOWED` policy and this scan's known limits are in `docs/testing.md`
//! ("Test scratch roots get a unique name").

#[cfg(test)]
mod tests {
    use crate::rust_source::strip_literals_and_comments;
    use std::path::{Path, PathBuf};

    /// Calls that read the process id.
    const PID_READS: &[&str] = &["process::id()", "getpid("];

    /// Calls that read the wall clock: the direct reads, then each helper in the
    /// tree whose job is to return the current time, by name. A new helper is
    /// added here by hand (docs/testing.md, "Test scratch roots get a unique
    /// name").
    const CLOCK_READS: &[&str] = &[
        "SystemTime::now(",
        "Utc::now(",
        "Local::now(",
        "unix_time_millis(",
        "current_unix_millis(",
        "now_unix_millis(",
        "RemoteSessionRecord::now(",
        "unix_seconds(",
        "now_utc(",
        "now_secs(",
        "today(",
    ];

    /// The heading of the section in `docs/testing.md` that states the rule,
    /// which the failure messages point at.
    const RULE_HEADING: &str = "Test scratch roots get a unique name";

    /// The macro that builds the name.
    const NAME_BUILDER: &str = "format!(";

    /// Calls whose presence in a body exempts it; what each one guarantees is
    /// in docs/testing.md ("Test scratch roots get a unique name").
    const EXEMPTIONS: &[&str] = &[
        "fetch_add(",
        "thread::current(",
        "ThreadId",
        "create_new(",
        "create_dir(",
    ];

    /// Patterns the scan recognises that no code in the tree uses today (a
    /// comment naming one does not count). They are watched for in case they
    /// arrive, so
    /// `every_listed_pattern_still_occurs_in_the_tree` skips them, and each has
    /// a hand-written fixture instead.
    const NOT_YET_IN_TREE: &[&str] = &["getpid(", "Local::now(", "ThreadId"];

    /// Reported functions that are safe for a reason the scan cannot see, as
    /// (file, number of reported functions in it, reason); the policy is in
    /// docs/testing.md ("Test scratch roots get a unique name").
    const ALLOWED: &[(&str, usize, &str)] = &[
        (
            "crates/rocm-core/src/atomic_write.rs",
            1,
            "`process_temp_id` is only a prefix: every caller appends an attempt \
             number, and `stage_file_for_atomic_publish_with_writer` reserves each \
             candidate exclusively (`create_new`, or `open_new_owner_only`) and \
             moves to the next attempt when the name is taken",
        ),
        (
            "crates/rocm-core/src/uv.rs",
            1,
            "`uv_staging_dir`'s production caller, `install_managed_uv`, calls it \
             only after taking the per-version `FileLock`, and the name carries that \
             version, so no two callers that could share a name run at once",
        ),
        (
            "apps/rocm/src/remote/provision.rs",
            1,
            "`tempdir_for_download` hands its name to `create_restricted_dir`, \
             which creates the directory exclusively (`DirBuilder::create` / \
             `create_dir`, never `_all`) and fails rather than adopt an existing \
             one; the exclusive create sits in that other function, out of the \
             scan's sight",
        ),
        (
            "apps/rocm/src/dash.rs",
            1,
            "`demo_session_path` runs once per `rocm dash --demo` launch, from \
             `run`; its one test calls it under a data dir named with \
             `unique_suffix()`, so no two calls in one process share a directory",
        ),
        (
            "xtask/src/demos.rs",
            1,
            "`unique_demo_root` runs once per `cargo xtask demos` invocation, from \
             `run`, and no test calls it",
        ),
        (
            "tests/e2e-cucumber/tests/e2e/automations_steps.rs",
            1,
            "`write_harness_autostart_claim` formats the pid and a timestamp into \
             the claim file's CONTENT, which the CLI parses as `<pid> <millis>`; \
             the path comes from `autostart_claim_path` in the scenario's own \
             isolated root",
        ),
    ];

    #[derive(Clone, Debug, PartialEq, Eq)]
    struct Offense {
        line: usize,
        function: String,
    }

    /// One `fn` with a body: its name, the line of its `fn` keyword, and the
    /// byte range of its body braces, both inclusive.
    struct Function {
        name: String,
        line: usize,
        open: usize,
        close: usize,
    }

    fn is_ident_byte(b: u8) -> bool {
        b.is_ascii_alphanumeric() || b == b'_' || b >= 0x80
    }

    /// Whether `pattern` occurs in `text` where it is not part of a longer
    /// identifier: not its tail (so `unix_time_millis(` does not match
    /// `my_unix_time_millis(`), and, for a pattern ending in an identifier
    /// character, not its head either (so `ThreadId` does not match
    /// `ThreadIdent`).
    fn contains_call(text: &str, pattern: &str) -> bool {
        let bytes = text.as_bytes();
        let open_ended = pattern.bytes().last().is_some_and(is_ident_byte);
        text.match_indices(pattern).any(|(at, _)| {
            let starts_clean = at == 0 || !is_ident_byte(bytes[at - 1]);
            let ends_clean = !open_ended
                || bytes
                    .get(at + pattern.len())
                    .is_none_or(|b| !is_ident_byte(*b));
            starts_clean && ends_clean
        })
    }

    /// Every `fn` in `code` (already stripped) that has a body.
    fn functions(code: &[u8]) -> Vec<Function> {
        let mut found = Vec::new();
        // Lines are counted incrementally: `fn` keywords are found in order.
        let (mut counted_to, mut line) = (0, 1);
        let mut i = 0;
        while i + 2 < code.len() {
            let is_fn_keyword = &code[i..i + 2] == b"fn"
                && (i == 0 || !is_ident_byte(code[i - 1]))
                && code[i + 2].is_ascii_whitespace();
            if !is_fn_keyword {
                i += 1;
                continue;
            }
            let mut j = i + 2;
            while j < code.len() && code[j].is_ascii_whitespace() {
                j += 1;
            }
            let name_start = j;
            while j < code.len() && is_ident_byte(code[j]) {
                j += 1;
            }
            if j == name_start {
                i += 2;
                continue;
            }
            let name = String::from_utf8_lossy(&code[name_start..j]).into_owned();
            // The signature runs to the first `{` or `;` outside brackets.
            let mut depth = 0i32;
            let mut open = None;
            while j < code.len() {
                match code[j] {
                    b'(' | b'[' => depth += 1,
                    b')' | b']' => depth -= 1,
                    b';' if depth <= 0 => break,
                    b'{' if depth <= 0 => {
                        open = Some(j);
                        break;
                    }
                    _ => {}
                }
                j += 1;
            }
            let Some(open) = open else {
                i = j.max(i + 2);
                continue;
            };
            let mut depth = 0usize;
            let mut close = code.len() - 1;
            for (k, b) in code.iter().enumerate().skip(open) {
                match b {
                    b'{' => depth += 1,
                    b'}' => {
                        depth -= 1;
                        if depth == 0 {
                            close = k;
                            break;
                        }
                    }
                    _ => {}
                }
            }
            line += code[counted_to..i].split(|b| *b == b'\n').count() - 1;
            counted_to = i;
            found.push(Function {
                name,
                line,
                open,
                close,
            });
            // Continue inside the body, so nested functions are found too.
            i = open + 1;
        }
        found
    }

    /// `function`'s body with the bodies of the functions nested in it blanked.
    ///
    /// Each blanked range runs from a `{` to its `}`, both ASCII, and blanks
    /// every byte in between, so the result is still valid UTF-8.
    fn own_body(code: &[u8], function: &Function, all: &[Function]) -> String {
        let mut body = code[function.open..=function.close].to_vec();
        for inner in all {
            if inner.open > function.open && inner.close <= function.close {
                for b in &mut body[inner.open - function.open..=inner.close - function.open] {
                    *b = b' ';
                }
            }
        }
        String::from_utf8(body).expect("blanking whole brace ranges keeps UTF-8 valid")
    }

    fn builds_pid_and_clock_name(body: &str) -> bool {
        contains_call(body, NAME_BUILDER)
            && PID_READS.iter().any(|p| contains_call(body, p))
            && CLOCK_READS.iter().any(|p| contains_call(body, p))
            && !EXEMPTIONS.iter().any(|p| contains_call(body, p))
    }

    /// The scan of one file's source: how many functions with a body it holds,
    /// and the ones that build a pid-and-clock name.
    struct FileScan {
        functions: usize,
        offenses: Vec<Offense>,
    }

    /// Takes the raw text, so a caller cannot forget to strip comments and
    /// literals first.
    fn scan(source: &str) -> FileScan {
        let stripped = strip_literals_and_comments(source);
        let code = stripped.as_bytes();
        let all = functions(code);
        let offenses = all
            .iter()
            .filter(|f| builds_pid_and_clock_name(&own_body(code, f, &all)))
            .map(|f| Offense {
                line: f.line,
                function: f.name.clone(),
            })
            .collect();
        FileScan {
            functions: all.len(),
            offenses,
        }
    }

    fn offenses(source: &str) -> Vec<Offense> {
        scan(source).offenses
    }

    fn repo_root() -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .expect("xtask crate has a parent directory")
            .to_path_buf()
    }

    /// Every `.rs` file in the repository, as `(repo-relative `/` path, text)`.
    ///
    /// `target/` (generated and vendored code) and dot-directories (which
    /// include other branches' worktree checkouts) are skipped, so the verdict
    /// never depends on state outside the commit under test: the same two
    /// exclusions, for the same reasons, as `env_mutation_contract`.
    fn workspace_rust_sources(root: &Path) -> Vec<(String, String)> {
        fn walk(root: &Path, dir: &Path, out: &mut Vec<(String, String)>) {
            let Ok(entries) = std::fs::read_dir(dir) else {
                return;
            };
            for entry in entries.flatten() {
                let path = entry.path();
                if path.is_dir() {
                    let skip = path
                        .file_name()
                        .and_then(|name| name.to_str())
                        .is_none_or(|name| name == "target" || name.starts_with('.'));
                    if !skip {
                        walk(root, &path, out);
                    }
                } else if path.extension().is_some_and(|ext| ext == "rs") {
                    let relative = path
                        .strip_prefix(root)
                        .expect("under the root")
                        .to_string_lossy()
                        .replace('\\', "/");
                    let text = std::fs::read_to_string(&path)
                        .unwrap_or_else(|err| panic!("cannot read {relative}: {err}"));
                    out.push((relative, text));
                }
            }
        }
        let mut found = Vec::new();
        walk(root, root, &mut found);
        found.sort();
        found
    }

    /// The failure lines for `files`: each offense outside `allowed`, each
    /// entry whose count no longer matches, and each entry whose file is gone.
    fn check(files: &[(String, String)], allowed: &[(&str, usize, &str)]) -> Vec<String> {
        let mut failures = Vec::new();
        for (path, source) in files {
            let found = offenses(source);
            let Some((_, expected, _)) = allowed.iter().find(|(file, _, _)| file == path) else {
                for o in found {
                    failures.push(format!(
                        "{path}:{}: fn `{}` builds a name with format! from the process id and \
                         a clock read, and nothing in its body exempts it. What to use instead \
                         is in docs/testing.md, \"{RULE_HEADING}\"",
                        o.line, o.function
                    ));
                }
                continue;
            };
            if found.len() != *expected {
                let listed = found
                    .iter()
                    .map(|o| format!("{}:{} `{}`", path, o.line, o.function))
                    .collect::<Vec<_>>()
                    .join(", ");
                failures.push(format!(
                    "ALLOWED entry `{path}` documents {expected} pid-and-clock name(s) and the \
                     file now has {} ({}). Fix a new one as docs/testing.md \
                     (\"{RULE_HEADING}\") says; lower the count, or remove the entry, when a \
                     documented one is gone",
                    found.len(),
                    if listed.is_empty() { "none" } else { &listed }
                ));
            }
        }
        for (file, _, _) in allowed {
            if !files.iter().any(|(path, _)| path == file) {
                failures.push(format!(
                    "ALLOWED entry `{file}` names a file that does not exist; update it in \
                     xtask/src/scratch_name_contract.rs"
                ));
            }
        }
        failures
    }

    #[test]
    fn no_scratch_name_is_built_from_only_the_pid_and_a_clock() {
        let files = workspace_rust_sources(&repo_root());
        let failures = check(&files, ALLOWED);
        assert!(
            failures.is_empty(),
            "names built from only the pid and a clock collide between tests of one process:\n  {}",
            failures.join("\n  ")
        );
    }

    #[test]
    fn the_whole_tree_walk_reaches_the_sources_and_their_functions() {
        let files = workspace_rust_sources(&repo_root());
        let bodies: usize = files.iter().map(|(_, source)| scan(source).functions).sum();
        // Floors well under today's tree (hundreds of files, thousands of
        // bodies), so only a broken walk or a broken `fn` finder trips them.
        assert!(
            files.len() > 300,
            "the walk found only {} files",
            files.len()
        );
        assert!(bodies > 5_000, "the scan found only {bodies} fn bodies");
        for needed in [
            "crates/rocm-core/src/test_scratch.rs",
            "apps/rocm/src/dash.rs",
            "tests/e2e-cucumber/tests/e2e/automations_steps.rs",
            "xtask/src/demos.rs",
        ] {
            assert!(
                files.iter().any(|(path, _)| path == needed),
                "the walk did not reach {needed}"
            );
        }
    }

    /// The shared helper builds exactly the shape this scan bans, plus the
    /// counter that makes it safe: without `fetch_add` it must read as an
    /// offender, so the exemption is what keeps it green.
    #[test]
    fn unique_suffix_is_exempt_only_through_its_counter() {
        let files = workspace_rust_sources(&repo_root());
        let source = &files
            .iter()
            .find(|(path, _)| path == "crates/rocm-core/src/test_scratch.rs")
            .expect("test_scratch.rs is in the tree")
            .1;
        assert!(
            !offenses(source)
                .iter()
                .any(|o| o.function == "unique_suffix"),
            "unique_suffix itself is reported"
        );
        let without_counter = source.replace("fetch_add(", "load(");
        assert!(
            offenses(&without_counter)
                .iter()
                .any(|o| o.function == "unique_suffix"),
            "unique_suffix no longer reads as pid + clock + format!, so the scan \
             does not see the shape it guards"
        );
    }

    /// Every pattern the scan matches still occurs in the tree's code, so a
    /// renamed helper (`unix_time_millis` becoming something else) cannot leave
    /// a pattern that silently matches nothing. The patterns no code uses yet
    /// are in [`NOT_YET_IN_TREE`] and covered by fixtures instead.
    #[test]
    fn every_listed_pattern_still_occurs_in_the_tree() {
        let files = workspace_rust_sources(&repo_root());
        let code: Vec<String> = files
            .iter()
            .map(|(_, source)| strip_literals_and_comments(source))
            .collect();
        let stale: Vec<&str> = PID_READS
            .iter()
            .chain(CLOCK_READS)
            .chain(EXEMPTIONS)
            .chain([&NAME_BUILDER])
            .copied()
            .filter(|p| !NOT_YET_IN_TREE.contains(p))
            .filter(|p| !code.iter().any(|c| contains_call(c, p)))
            .collect();
        assert!(
            stale.is_empty(),
            "patterns nothing in the tree uses any more: {stale:?}"
        );
        for pattern in NOT_YET_IN_TREE {
            assert!(
                PID_READS.contains(pattern)
                    || CLOCK_READS.contains(pattern)
                    || EXEMPTIONS.contains(pattern),
                "NOT_YET_IN_TREE names `{pattern}`, which the scan does not match"
            );
        }
    }

    #[test]
    fn every_allowed_entry_carries_a_reason() {
        for (file, expected, reason) in ALLOWED {
            assert!(*expected > 0, "ALLOWED entry `{file}` expects no offenses");
            assert!(
                reason.len() > 60,
                "ALLOWED entry `{file}` has no real justification: {reason:?}"
            );
        }
    }

    // ---- the allow-list check ----

    const ONE_OFFENSE: &str = "\
fn scratch() -> String {
    format!(\"x-{}-{}\", std::process::id(), unix_time_millis())
}
";

    fn file(path: &str, source: &str) -> (String, String) {
        (path.to_owned(), source.to_owned())
    }

    #[test]
    fn an_unlisted_offense_is_reported_with_file_line_and_function() {
        let failures = check(&[file("a/b.rs", &format!("\n{ONE_OFFENSE}"))], &[]);
        assert_eq!(failures.len(), 1, "{failures:?}");
        assert!(
            failures[0].starts_with("a/b.rs:2: fn `scratch`"),
            "{failures:?}"
        );
        assert!(failures[0].contains(RULE_HEADING), "{failures:?}");
    }

    #[test]
    fn a_listed_offense_with_the_right_count_passes() {
        let allowed = [("a/b.rs", 1, "reason")];
        assert!(check(&[file("a/b.rs", ONE_OFFENSE)], &allowed).is_empty());
    }

    #[test]
    fn an_entry_whose_count_no_longer_matches_is_stale() {
        let allowed = [("a/b.rs", 2, "reason")];
        let failures = check(&[file("a/b.rs", ONE_OFFENSE)], &allowed);
        assert_eq!(failures.len(), 1, "{failures:?}");
        assert!(failures[0].contains("documents 2"), "{failures:?}");

        let failures = check(&[file("a/b.rs", "fn clean() {}\n")], &[("a/b.rs", 1, "r")]);
        assert_eq!(failures.len(), 1, "{failures:?}");
        assert!(failures[0].contains("now has 0 (none)"), "{failures:?}");
    }

    /// The other direction: a second offender in a listed file is not hidden
    /// by the entry for the first.
    #[test]
    fn a_new_offender_in_a_listed_file_fails() {
        let two = format!("{ONE_OFFENSE}{}", ONE_OFFENSE.replace("scratch", "another"));
        let failures = check(&[file("a/b.rs", &two)], &[("a/b.rs", 1, "reason")]);
        assert_eq!(failures.len(), 1, "{failures:?}");
        assert!(failures[0].contains("documents 1"), "{failures:?}");
        assert!(failures[0].contains("now has 2"), "{failures:?}");
        assert!(failures[0].contains("a/b.rs:4 `another`"), "{failures:?}");
        assert!(failures[0].contains(RULE_HEADING), "{failures:?}");
    }

    /// The failure messages send the reader to this section, so it must exist.
    #[test]
    fn the_rule_the_messages_point_at_is_in_docs_testing() {
        let testing = std::fs::read_to_string(repo_root().join("docs/testing.md"))
            .expect("read docs/testing.md");
        assert!(
            testing.contains(&format!("\n### {RULE_HEADING}\n")),
            "docs/testing.md has no `### {RULE_HEADING}` section"
        );
    }

    /// `target/` and dot-directories are not walked, so build output and other
    /// branches' worktree checkouts cannot fail the scan; a source beside them
    /// is.
    #[test]
    fn the_walk_skips_target_and_dot_directories() {
        // Removed when dropped, so a failed write or assertion leaves nothing.
        let scratch = tempfile::tempdir().expect("create scratch root");
        let root = scratch.path();
        for dir in ["src", "target/debug", ".worktrees/other/src", "src/.hidden"] {
            let dir = root.join(dir);
            std::fs::create_dir_all(&dir).expect("create fixture dir");
            std::fs::write(dir.join("lib.rs"), ONE_OFFENSE).expect("write fixture");
        }
        let files = workspace_rust_sources(root);
        let failures = check(&files, &[]);
        let paths: Vec<&str> = files.iter().map(|(path, _)| path.as_str()).collect();
        assert_eq!(paths, ["src/lib.rs"]);
        assert_eq!(failures.len(), 1, "{failures:?}");
        assert!(failures[0].starts_with("src/lib.rs:1:"), "{failures:?}");
    }

    #[test]
    fn an_entry_whose_file_is_gone_is_stale() {
        let failures = check(&[], &[("gone.rs", 1, "reason")]);
        assert_eq!(failures.len(), 1, "{failures:?}");
        assert!(failures[0].contains("does not exist"), "{failures:?}");
    }

    // ---- what the scan flags ----

    fn names(source: &str) -> Vec<String> {
        offenses(source).into_iter().map(|o| o.function).collect()
    }

    #[test]
    fn pid_and_helper_millis_in_format_is_flagged() {
        assert_eq!(names(ONE_OFFENSE), ["scratch"]);
    }

    #[test]
    fn each_clock_read_is_recognised() {
        // Written out by hand rather than built from `CLOCK_READS`, so a typo
        // or a dropped entry there fails here.
        let clocks = [
            "SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos()",
            "rocm_core::unix_time_millis()",
            "current_unix_millis()",
            "chrono::Utc::now().timestamp_millis()",
            "chrono::Local::now().timestamp_millis()",
            "now_unix_millis()",
            "RemoteSessionRecord::now()",
            "unix_seconds()",
            "now_utc()",
            "now_secs()",
            "today()",
        ];
        assert_eq!(
            clocks.len(),
            CLOCK_READS.len(),
            "a clock read has no case here"
        );
        for clock in clocks {
            let source = format!(
                "fn scratch() -> String {{\n    format!(\"x-{{}}-{{}}\", std::process::id(), {clock})\n}}\n"
            );
            assert_eq!(
                names(&source),
                ["scratch"],
                "{clock} is not seen as a clock read"
            );
        }
    }

    #[test]
    fn each_pid_read_is_recognised() {
        let pids = ["std::process::id()", "unsafe { libc::getpid() }"];
        assert_eq!(pids.len(), PID_READS.len(), "a pid read has no case here");
        for pid in pids {
            let source = format!(
                "fn scratch() -> String {{\n    format!(\"x-{{}}-{{}}\", {pid}, unix_time_millis())\n}}\n"
            );
            assert_eq!(
                names(&source),
                ["scratch"],
                "{pid} is not seen as a pid read"
            );
        }
    }

    #[test]
    fn values_captured_into_locals_first_are_flagged() {
        let source = "\
use std::process;
fn scratch() -> PathBuf {
    let pid = process::id();
    let ms = unix_time_millis();
    std::env::temp_dir().join(format!(\"x-{pid}-{ms}\"))
}
";
        assert_eq!(names(source), ["scratch"]);
    }

    #[test]
    fn a_test_fn_an_impl_method_and_a_cfg_gated_fn_are_all_flagged() {
        let body = "format!(\"x-{}-{}\", std::process::id(), unix_time_millis())";
        let source = format!(
            "#[cfg(test)]\nmod tests {{\n    #[test]\n    fn in_test() {{ let _ = {body}; }}\n}}\n\
             impl Thing {{\n    fn method(&self) -> String {{ {body} }}\n}}\n\
             #[cfg(windows)]\nfn on_windows() -> String {{ {body} }}\n"
        );
        assert_eq!(names(&source), ["in_test", "method", "on_windows"]);
    }

    #[test]
    fn create_dir_all_does_not_exempt() {
        let source = "\
fn scratch() -> PathBuf {
    let dir = temp_dir().join(format!(\"x-{}-{}\", std::process::id(), unix_time_millis()));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}
";
        assert_eq!(names(source), ["scratch"]);
    }

    #[test]
    fn the_reported_line_is_the_fn_keyword() {
        let source = format!("// one\n// two\n{ONE_OFFENSE}");
        assert_eq!(offenses(&source)[0].line, 3);
    }

    // ---- what the scan leaves alone ----

    #[test]
    fn each_exemption_exempts() {
        let exempting = [
            "NEXT.fetch_add(1, Ordering::Relaxed);",
            "let _t = std::thread::current().id();",
            "let _t: ThreadId = id;",
            "std::fs::OpenOptions::new().write(true).create_new(true).open(&p).unwrap();",
            "std::fs::create_dir(&p).unwrap();",
        ];
        assert_eq!(
            exempting.len(),
            EXEMPTIONS.len(),
            "an exemption has no case here"
        );
        for line in exempting {
            let source = format!(
                "fn scratch() -> String {{\n    {line}\n    format!(\"x-{{}}-{{}}\", std::process::id(), unix_time_millis())\n}}\n"
            );
            assert!(names(&source).is_empty(), "`{line}` does not exempt");
        }
    }

    #[test]
    fn a_longer_name_starting_with_an_exemption_does_not_exempt() {
        let source = "\
fn scratch() -> String {
    let _x: ThreadIdent = y;
    format!(\"x-{}-{}\", std::process::id(), unix_time_millis())
}
";
        assert_eq!(names(source), ["scratch"]);
    }

    #[test]
    fn a_pid_alone_or_a_clock_alone_is_not_flagged() {
        let pid_alone = "fn a() -> String { format!(\"x-{}\", std::process::id()) }\n";
        assert!(names(pid_alone).is_empty(), "{:?}", names(pid_alone));
        let clock_alone = "fn b() -> String { format!(\"x-{}\", unix_time_millis()) }\n";
        assert!(names(clock_alone).is_empty(), "{:?}", names(clock_alone));
    }

    #[test]
    fn a_pid_and_clock_in_comments_or_strings_is_not_flagged() {
        let source = "\
fn commented() -> String {
    // format!(\"x-{}-{}\", std::process::id(), unix_time_millis())
    /* std::process::id() and SystemTime::now() */
    format!(\"x\")
}
fn quoted() -> String {
    let _doc = \"std::process::id() unix_time_millis()\";
    let _raw = r#\"SystemTime::now() process::id()\"#;
    format!(\"x\")
}
";
        assert!(names(source).is_empty(), "{:?}", names(source));
    }

    #[test]
    fn instant_now_is_not_a_clock_read() {
        let source = "\
fn timed() -> String {
    let started = std::time::Instant::now();
    format!(\"x-{}-{}\", std::process::id(), started.elapsed().as_millis())
}
";
        assert!(names(source).is_empty(), "{:?}", names(source));
    }

    #[test]
    fn pid_and_clock_without_format_is_not_flagged() {
        let source = "fn claim() -> (u32, u128) { (std::process::id(), unix_time_millis()) }\n";
        assert!(names(source).is_empty(), "{:?}", names(source));
    }

    #[test]
    fn a_pid_in_one_fn_and_a_clock_in_another_is_not_flagged() {
        let source = "\
fn pid() -> u32 { std::process::id() }
fn name() -> String { format!(\"x-{}-{}\", pid(), unix_time_millis()) }
";
        assert!(names(source).is_empty());
    }

    #[test]
    fn a_function_name_merely_ending_like_a_pattern_is_not_one() {
        let clock_look_alike =
            "fn f() -> String { format!(\"{}-{}\", std::process::id(), my_unix_time_millis()) }\n";
        assert!(names(clock_look_alike).is_empty());
        let pid_look_alike =
            "fn g() -> String { format!(\"{}-{}\", libc::my_getpid(), unix_time_millis()) }\n";
        assert!(names(pid_look_alike).is_empty());
    }

    /// A `;` inside brackets, as in an array type in a parameter or the return
    /// type, does not end the signature.
    #[test]
    fn an_array_type_in_the_signature_does_not_end_it() {
        let source = "\
fn f(x: [u8; 3]) -> [u8; 3] {
    let _ = format!(\"x-{}-{}\", std::process::id(), unix_time_millis());
    x
}
";
        assert_eq!(names(source), ["f"]);
    }

    #[test]
    fn a_braceless_fn_declaration_does_not_open_a_body() {
        let source = "\
trait T { fn declared(&self) -> u32; }
fn later() -> String { format!(\"x-{}-{}\", std::process::id(), unix_time_millis()) }
";
        assert_eq!(names(source), ["later"]);
    }

    // ---- nested functions: each body is judged on its own ----

    #[test]
    fn a_nested_fn_with_the_pattern_is_flagged_even_if_its_outer_fn_is_exempt() {
        let source = "\
fn outer() {
    std::fs::create_dir(&p).unwrap();
    fn inner() -> String {
        format!(\"x-{}-{}\", std::process::id(), unix_time_millis())
    }
}
";
        assert_eq!(names(source), ["inner"]);
    }

    #[test]
    fn an_exemption_in_a_nested_fn_does_not_cover_the_outer_fn() {
        let source = "\
fn outer() -> String {
    fn next() -> u64 { NEXT.fetch_add(1, Ordering::Relaxed) }
    format!(\"x-{}-{}\", std::process::id(), unix_time_millis())
}
";
        assert_eq!(names(source), ["outer"]);
    }

    #[test]
    fn a_pattern_split_across_an_outer_and_a_nested_fn_is_not_flagged() {
        let source = "\
fn outer() -> String {
    fn pid() -> u32 { std::process::id() }
    format!(\"x-{}-{}\", pid(), unix_time_millis())
}
";
        assert!(names(source).is_empty());
    }

    #[test]
    fn a_closure_belongs_to_the_fn_it_is_written_in() {
        let source = "\
fn outer() -> String {
    let make = || format!(\"x-{}-{}\", std::process::id(), unix_time_millis());
    make()
}
";
        assert_eq!(names(source), ["outer"]);
    }
}
