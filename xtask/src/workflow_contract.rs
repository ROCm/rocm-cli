// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT

//! Static contract tests for the CI workflow split.
//!
//! Regression guard for EAI-7548: the self-hosted GPU E2E lanes must live in a
//! SEPARATE workflow from `ci.yml`, with a DISTINCT concurrency group, so a job
//! queued on an offline self-hosted runner (which GitHub cannot cancel) can never
//! hold `ci.yml`'s concurrency group and stall its merge-required checks.
//!
//! There is no YAML dependency in this crate, so instead of a whole-file
//! substring match (which can false-pass — a label hidden across a multiline
//! `runs-on`, or `github.workflow` found only in a comment) these helpers
//! extract the COMPLETE value of each `runs-on` and of the top-level
//! `concurrency.group`, then assert on those extracted values.

#[cfg(test)]
pub(crate) mod tests {
    use std::collections::BTreeMap;
    use std::path::{Path, PathBuf};

    fn repo_root() -> PathBuf {
        // CARGO_MANIFEST_DIR is the xtask/ crate dir; its parent is the repo root
        // (same idiom as verify_pinned_keys::repo_root).
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .expect("xtask crate has a parent directory")
            .to_path_buf()
    }

    fn read_workflow(name: &str) -> String {
        let p = repo_root().join(".github/workflows").join(name);
        std::fs::read_to_string(&p)
            .unwrap_or_else(|e| panic!("reading {}: {e}", p.display()))
            .replace("\r\n", "\n")
    }

    /// The self-hosted runner labels that must not appear in a `runs-on`.
    const SELF_HOSTED_LABELS: [&str; 5] =
        ["self-hosted", "amd-gpu", "strix-halo", "mi300x", "r9700"];

    /// Labels that do NOT narrow a `runs-on` to one kind of hardware.
    ///
    /// `self-hosted`, `linux` and `windows` are self-evidently generic.
    /// `amd-gpu` reads specific but is not: every AMD GPU runner registers it,
    /// so a lane selecting on it alone draws from a mixed-silicon pool.
    const GENERIC_LABELS: [&str; 4] = ["self-hosted", "linux", "windows", "amd-gpu"];

    /// Strip a trailing `# …` comment from a YAML line (best-effort: our
    /// workflows never put a literal `#` inside a runs-on/group value).
    fn strip_comment(line: &str) -> &str {
        line.split_once(" #").map_or(line, |(v, _)| v)
    }

    fn indent_of(line: &str) -> usize {
        line.len() - line.trim_start().len()
    }

    /// Extract the COMPLETE value of every `runs-on:` in the workflow, joining any
    /// block/flow continuation lines so a label split across lines can't hide.
    /// Returns one flattened string per `runs-on` key.
    fn runs_on_values(text: &str) -> Vec<String> {
        flattened_values(text, "runs-on")
    }

    /// Extract the COMPLETE value of every `{key}:` in `text`, joining any
    /// block/flow continuation lines so a list item split across lines can't
    /// hide. Returns one flattened string per occurrence of the key.
    fn flattened_values(text: &str, key: &str) -> Vec<String> {
        let marker = format!("{key}:");
        let lines: Vec<&str> = text.lines().collect();
        let mut out = Vec::new();
        for (i, raw) in lines.iter().enumerate() {
            let line = strip_comment(raw);
            let trimmed = line.trim_start();
            let Some(rest) = trimmed.strip_prefix(&marker) else {
                continue;
            };
            let key_indent = indent_of(line);
            let mut value = rest.trim().to_owned();
            // Gather deeper-indented continuation lines (block list `- x`, or a
            // flow list `[…]` wrapped across lines).
            for cont in &lines[i + 1..] {
                let c = strip_comment(cont);
                if c.trim().is_empty() {
                    continue;
                }
                if indent_of(c) <= key_indent {
                    break;
                }
                value.push(' ');
                value.push_str(c.trim());
            }
            out.push(value);
        }
        out
    }

    /// Split a flattened YAML sequence into its items. Handles the flow form
    /// (`[a, b]`) and the block form, which [`flattened_values`] joins into
    /// `- a - b`, so the two spellings compare equal. Surrounding quotes are
    /// stripped from each item too, so `release/**` and `"release/**"` — both
    /// valid, semantically identical YAML — also compare equal.
    fn flattened_list_items(value: &str) -> Vec<String> {
        let value = value.trim();
        let items: Vec<String> =
            if let Some(inner) = value.strip_prefix('[').and_then(|v| v.strip_suffix(']')) {
                inner
                    .split(',')
                    .map(|item| item.trim().to_owned())
                    .collect()
            } else if let Some(block) = value.strip_prefix("- ") {
                block
                    .split(" - ")
                    .map(|item| item.trim().to_owned())
                    .collect()
            } else {
                vec![value.to_owned()]
            };
        items
            .into_iter()
            .map(|item| strip_quotes(&item))
            .filter(|item| !item.is_empty())
            .collect()
    }

    /// Strip one layer of matching `"..."` or `'...'` quoting, if present.
    fn strip_quotes(item: &str) -> String {
        let mut chars = item.chars();
        match (chars.next(), chars.next_back()) {
            (Some('"'), Some('"')) | (Some('\''), Some('\'')) if item.len() >= 2 => {
                chars.as_str().to_owned()
            }
            _ => item.to_owned(),
        }
    }

    /// Extract the top-level `concurrency.group` value, joining folded (`>-`)
    /// continuation lines. Returns the whole group expression as one string.
    fn concurrency_group(text: &str) -> String {
        let lines: Vec<&str> = text.lines().collect();
        // Find a top-level (column-0) `concurrency:` key.
        let start = lines
            .iter()
            .position(|l| *l == "concurrency:")
            .expect("workflow declares a top-level concurrency:");
        // Within that block, find the `group:` key.
        let mut group_val = String::new();
        let mut in_group = false;
        let mut group_indent = 0;
        for line in &lines[start + 1..] {
            // A new column-0 key ends the concurrency block.
            if !line.is_empty() && indent_of(line) == 0 {
                break;
            }
            let stripped = strip_comment(line);
            let trimmed = stripped.trim_start();
            if !in_group {
                if let Some(rest) = trimmed.strip_prefix("group:") {
                    in_group = true;
                    group_indent = indent_of(stripped);
                    group_val = rest.trim().to_owned();
                }
                continue;
            }
            // Collecting folded continuation lines under group:.
            if trimmed.is_empty() {
                continue;
            }
            if indent_of(stripped) <= group_indent {
                break;
            }
            group_val.push(' ');
            group_val.push_str(trimmed);
        }
        assert!(in_group, "concurrency block has no group: key");
        group_val
    }

    fn workflow_name(text: &str) -> String {
        text.lines()
            .find_map(|l| l.strip_prefix("name:"))
            .map(|n| strip_comment(n).trim().to_owned())
            .expect("workflow declares a top-level name:")
    }

    fn multiline_run_blocks(text: &str) -> Vec<String> {
        let lines: Vec<&str> = text.lines().collect();
        let mut blocks = Vec::new();
        for (i, line) in lines.iter().enumerate() {
            if line.trim_start() != "run: |" {
                continue;
            }
            let run_indent = indent_of(line);
            let mut block = String::new();
            for body_line in &lines[i + 1..] {
                if !body_line.trim().is_empty() && indent_of(body_line) <= run_indent {
                    break;
                }
                block.push_str(body_line.trim());
                block.push('\n');
            }
            blocks.push(block);
        }
        blocks
    }

    fn invokes_e2e(block: &str) -> bool {
        block.lines().any(|line| {
            let line = line.trim();
            line == "cargo xtask e2e" || line.starts_with("cargo xtask e2e --")
        })
    }

    fn assert_prebuilt_e2e_lanes_export_rocmd(workflow: &str, text: &str) {
        let blocks: Vec<_> = multiline_run_blocks(text)
            .into_iter()
            .filter(|block| block.contains("ROCM_CLI_BINARY") && invokes_e2e(block))
            .collect();
        assert!(
            !blocks.is_empty(),
            "{workflow} must contain prebuilt E2E run blocks"
        );

        let mut unix_lanes = 0;
        let mut powershell_lanes = 0;
        for block in blocks {
            assert!(
                block.contains("cargo build --release -p rocm -p rocmd"),
                "{workflow} prebuilt E2E lane must build rocm and rocmd together:\n{block}"
            );
            assert!(
                block.contains("ROCM_CLI_ROCMD_BINARY"),
                "{workflow} prebuilt E2E lane exports ROCM_CLI_BINARY but not \
                 ROCM_CLI_ROCMD_BINARY:\n{block}"
            );

            if block.contains("export ROCM_CLI_BINARY=") {
                unix_lanes += 1;
                assert!(
                    block.contains(
                        "export ROCM_CLI_ROCMD_BINARY=\"$CARGO_TARGET_DIR/release/rocmd\""
                    ),
                    "{workflow} Unix E2E lane must export the release rocmd path:\n{block}"
                );
            } else if block.contains("$env:ROCM_CLI_BINARY") {
                powershell_lanes += 1;
                assert!(
                    block.contains(
                        "$env:ROCM_CLI_ROCMD_BINARY = \"$targetDir\\release\\rocmd.exe\""
                    ),
                    "{workflow} PowerShell E2E lane must export the release rocmd.exe path:\n{block}"
                );
            } else {
                panic!("{workflow} prebuilt E2E lane uses an unknown shell contract:\n{block}");
            }
        }
        assert!(
            unix_lanes > 0,
            "{workflow} must cover at least one Unix E2E lane"
        );
        assert!(
            powershell_lanes > 0,
            "{workflow} must cover at least one PowerShell E2E lane"
        );
    }

    /// Every lane that pre-builds `rocm` and hands it to the suite via
    /// `ROCM_CLI_BINARY` must enable `rocm/e2e-test-hooks`.
    ///
    /// The suite's deterministic failure seams (e.g. the scripted Lemonade
    /// backend-install failure) are `#[cfg(feature = "e2e-test-hooks")]`. A lane
    /// that omits the feature ships a binary in which those seams do not exist,
    /// so the scenarios relying on them cannot reach their premise and fail as
    /// regressions — but only on whichever lane happens to select them, which is
    /// what made this divergence so hard to read the first time. Pin it here so a
    /// new lane copying an existing block cannot silently reintroduce it.
    ///
    /// `cargo xtask e2e` builds a *superset* for itself
    /// (`rocm/e2e-test-hooks rocm/e2e-oom-fault-injection`), so this asserts the
    /// shared floor rather than an exact match. The extra
    /// `e2e-oom-fault-injection` hook is deliberately absent from the prebuilt
    /// lanes: the scenarios needing it carry `@requires-oom-fault-injection` and
    /// the harness skips them when `xtask` did not build the binary itself, so a
    /// missing hook is a reported skip rather than a silent green.
    fn assert_prebuilt_e2e_lanes_enable_test_hooks(workflow: &str, text: &str) {
        let blocks: Vec<_> = multiline_run_blocks(text)
            .into_iter()
            .filter(|block| block.contains("ROCM_CLI_BINARY") && invokes_e2e(block))
            .collect();
        assert!(
            !blocks.is_empty(),
            "{workflow} must contain prebuilt E2E run blocks"
        );
        for block in blocks {
            assert!(
                block.contains(
                    "cargo build --release -p rocm -p rocmd --features rocm/e2e-test-hooks"
                ),
                "{workflow} prebuilt E2E lane must build with \
                 `--features rocm/e2e-test-hooks`, the hook floor `cargo xtask e2e` \
                 also builds for itself; without it the suite's scripted failure \
                 seams are compiled out:\n{block}"
            );
        }
    }

    /// Extract one top-level job's complete YAML block by its job id.
    fn job_block<'a>(text: &'a str, job: &str) -> &'a str {
        let marker = format!("  {job}:\n");
        let start = text
            .find(&marker)
            .unwrap_or_else(|| panic!("workflow defines job `{job}`"));
        let rest = &text[start + marker.len()..];
        let end = rest
            .match_indices("\n  ")
            .find_map(|(i, _)| {
                rest[i + 1..]
                    .lines()
                    .next()
                    .is_some_and(|line| line.starts_with("  ") && !line.starts_with("    "))
                    .then_some(i)
            })
            .unwrap_or(rest.len());
        &rest[..end]
    }

    /// Every job in `text` that targets a self-hosted runner, as
    /// `(job id, flattened runs-on)` pairs in file order.
    ///
    /// This is what lets the docs guard assert against the workflow instead of
    /// against a list copied into the test source: add a lane and the derived
    /// list grows, so the documentation assertions fail until the docs follow.
    fn self_hosted_e2e_jobs(text: &str) -> Vec<(String, String)> {
        job_ids(text)
            .into_iter()
            .filter_map(|job| {
                let mut values = runs_on_values(job_block(text, &job));
                assert!(
                    values.len() <= 1,
                    "job `{job}` declares more than one runs-on"
                );
                // A job without a runs-on (e.g. one that only `uses:` a
                // reusable workflow) schedules nothing self-hosted.
                let runs_on = values.pop()?.trim().to_owned();
                let labels = flattened_list_items(&runs_on);
                SELF_HOSTED_LABELS
                    .iter()
                    .any(|self_hosted| labels.iter().any(|label| label == self_hosted))
                    .then_some((job, runs_on))
            })
            .collect()
    }

    /// Every job id in `text`'s `jobs:` block, in file order.
    ///
    /// Scoped to the `jobs:` block, because top-level keys like `push:` (under
    /// `on:`) and `group:` (under `concurrency:`) sit at the same indent and
    /// would otherwise read as job ids.
    fn job_ids(text: &str) -> Vec<String> {
        top_level_block(text, "jobs")
            .lines()
            .filter(|line| indent_of(line) == 2 && !line.trim_start().starts_with('#'))
            .filter_map(|line| line.trim().strip_suffix(':'))
            .map(str::to_owned)
            .collect()
    }

    #[test]
    fn a_column_zero_comment_does_not_end_the_jobs_block() {
        let text = "on: push\njobs:\n  first:\n    runs-on: x\n# ---- later lanes ----\n  second:\n    runs-on: y\nenv:\n  A: b\n";
        assert_eq!(job_ids(text), ["first", "second"]);

        // A comment directly above the next top-level key belongs to that key.
        let text = "jobs:\n  only:\n    runs-on: x\n\n# shared settings\nenv:\n  A: b\n";
        let jobs = top_level_block(text, "jobs");
        assert!(!jobs.contains("shared settings"), "{jobs:?}");
        assert!(jobs.trim_end().ends_with("runs-on: x"), "{jobs:?}");
    }

    /// Extract the direct scalar entries from a named job-level mapping such as
    /// `env:`. Nested step mappings cannot satisfy this extractor.
    fn job_mapping(block: &str, mapping: &str) -> BTreeMap<String, String> {
        let marker = format!("{mapping}:");
        let lines: Vec<&str> = block.lines().collect();
        let (start, mapping_indent) = lines
            .iter()
            .enumerate()
            .find_map(|(i, line)| {
                (line.trim() == marker && indent_of(line) == 4).then_some((i, indent_of(line)))
            })
            .unwrap_or_else(|| panic!("job defines top-level mapping `{mapping}`"));

        let mut entries = BTreeMap::new();
        for raw in &lines[start + 1..] {
            if raw.trim().is_empty() || raw.trim_start().starts_with('#') {
                continue;
            }
            let line = strip_comment(raw);
            let indent = indent_of(line);
            if indent <= mapping_indent {
                break;
            }
            if indent != mapping_indent + 2 {
                continue;
            }
            let (key, raw_value) = line
                .trim()
                .split_once(':')
                .unwrap_or_else(|| panic!("mapping entry has a scalar value: `{line}`"));
            let value = raw_value.trim();
            let value = value
                .strip_prefix('"')
                .and_then(|v| v.strip_suffix('"'))
                .or_else(|| value.strip_prefix('\'').and_then(|v| v.strip_suffix('\'')))
                .unwrap_or(value);
            assert!(
                entries.insert(key.to_owned(), value.to_owned()).is_none(),
                "mapping `{mapping}` contains duplicate key `{key}`"
            );
        }
        entries
    }

    fn job_scalar<'a>(block: &'a str, key: &str) -> &'a str {
        let marker = format!("{key}:");
        block
            .lines()
            .find_map(|line| {
                (indent_of(line) == 4)
                    .then(|| line.trim().strip_prefix(&marker))
                    .flatten()
                    .map(str::trim)
            })
            .unwrap_or_else(|| panic!("job defines top-level scalar `{key}`"))
    }

    fn markdown_table_rows(text: &str, header: &str) -> Vec<Vec<String>> {
        let mut lines = text.lines().skip_while(|line| *line != header);
        assert_eq!(
            lines.next(),
            Some(header),
            "markdown table `{header}` exists"
        );
        let separator = lines.next().expect("markdown table has a separator row");
        assert!(
            separator.starts_with("|---"),
            "markdown table has a separator row"
        );
        lines
            .take_while(|line| line.starts_with('|'))
            .map(|line| {
                line.trim_matches('|')
                    .split('|')
                    .map(|cell| cell.trim().to_owned())
                    .collect()
            })
            .collect()
    }

    /// Every backtick-delimited span in `text`, in order.
    fn backticked_items(text: &str) -> Vec<String> {
        text.split('`')
            .enumerate()
            .filter_map(|(i, item)| (i % 2 == 1).then_some(item.to_owned()))
            .collect()
    }

    fn backticked_list_between(text: &str, prefix: &str, suffix: &str) -> Vec<String> {
        let section = text
            .split_once(prefix)
            .unwrap_or_else(|| panic!("section starts with `{prefix}`"))
            .1
            .split_once(suffix)
            .unwrap_or_else(|| panic!("section ends with `{suffix}`"))
            .0;
        backticked_items(section)
    }

    fn normalized_whitespace(text: &str) -> String {
        text.split_whitespace().collect::<Vec<_>>().join(" ")
    }

    /// Extract a top-level YAML value/block, stopping at the next column-zero
    /// key. Column-zero comments inside the block do not end it, and comment
    /// and blank lines directly above the next key are left out. This is
    /// deliberately small: workflow contract tests
    /// inspect only checked-in files with the repository's established layout.
    fn top_level_block(text: &str, key: &str) -> String {
        let marker = format!("{key}:");
        let lines: Vec<&str> = text.lines().collect();
        let start = lines
            .iter()
            .position(|line| line.starts_with(&marker))
            .unwrap_or_else(|| panic!("workflow declares a top-level {marker}"));
        let end = lines[start + 1..]
            .iter()
            // A column-0 `#` comment is not a key: it must not end the block,
            // or every job after a section-divider comment would drop out.
            .position(|line| {
                !line.is_empty() && !line.starts_with(char::is_whitespace) && !line.starts_with('#')
            })
            .map_or(lines.len(), |offset| start + 1 + offset);
        // A comment just above the next key belongs to that key, not to this
        // block, so trailing comment and blank lines are left out.
        let mut end = end;
        while end > start + 1 && (lines[end - 1].is_empty() || lines[end - 1].starts_with('#')) {
            end -= 1;
        }
        let mut block = lines[start]
            .strip_prefix(&marker)
            .expect("top-level key prefix was just matched")
            .to_owned();
        for line in &lines[start + 1..end] {
            block.push('\n');
            block.push_str(line);
        }
        block
    }

    /// Extract an exact nested YAML mapping block, including its key line and
    /// all more-deeply-indented children.
    fn nested_block(text: &str, marker: &str) -> String {
        let lines: Vec<&str> = text.lines().collect();
        let start = lines
            .iter()
            .position(|line| *line == marker)
            .unwrap_or_else(|| panic!("workflow declares nested block `{marker}`"));
        let marker_indent = indent_of(marker);
        let end = lines[start + 1..]
            .iter()
            .position(|line| !line.trim().is_empty() && indent_of(line) <= marker_indent)
            .map_or(lines.len(), |offset| start + 1 + offset);
        lines[start..end].join("\n")
    }

    /// Parse the scalar entries under an exact nested `permissions:` block.
    /// Returning every entry makes equality assertions fail if any capability
    /// is added, even when the new permission is not `contents: write`.
    fn permission_mapping(text: &str, marker: &str) -> std::collections::BTreeMap<String, String> {
        let block = nested_block(text, marker);
        let mut permissions = std::collections::BTreeMap::new();
        for raw in block.lines().skip(1) {
            let line = strip_comment(raw).trim();
            if line.is_empty() {
                continue;
            }
            let (name, access) = line
                .split_once(':')
                .unwrap_or_else(|| panic!("permission entry is not `name: access`: {line}"));
            let name = name.trim();
            let access = access.trim();
            assert!(
                !name.is_empty() && !access.is_empty(),
                "permission entry must have a scalar name and access: {line}"
            );
            assert!(
                permissions
                    .insert(name.to_owned(), access.to_owned())
                    .is_none(),
                "duplicate permission entry: {name}"
            );
        }
        permissions
    }

    #[test]
    fn permission_mapping_extractor_preserves_every_declared_permission() {
        let job = "\
  example:
    permissions:
      # This comment is not a capability.
      contents: read
      pull-requests: write
    steps: []
";
        assert_eq!(
            permission_mapping(job, "    permissions:"),
            std::collections::BTreeMap::from([
                ("contents".to_owned(), "read".to_owned()),
                ("pull-requests".to_owned(), "write".to_owned()),
            ])
        );
    }

    /// Whether `block` has `line` as a whole line — so a commented-out copy,
    /// or the same text inside an echo, does not count.
    fn has_line(block: &str, line: &str) -> bool {
        block.lines().any(|l| l == line)
    }

    /// [`has_line`], ignoring a trailing ` # comment` (the runner labels
    /// carry one saying why they are pinned).
    fn has_code_line(block: &str, line: &str) -> bool {
        block.lines().any(|l| strip_comment(l).trim_end() == line)
    }

    /// A job's steps as `(name, step without comments)`; an unnamed step has
    /// an empty name.
    fn runtime_job_steps(text: &str, job: &str) -> Vec<(String, String)> {
        let block = job_block(text, job);
        let steps: Vec<(String, String)> = job_steps(block)
            .unwrap_or_else(|| panic!("job `{job}` has steps"))
            .into_iter()
            .map(|(name, step)| (name, without_comments(&step)))
            .collect();
        // `job_steps` sees only `- key: …` items. Every list item at the step
        // indent — a bare `-` followed by an indented mapping included — must
        // be one of them, or a step could hide from every check here.
        let items = block
            .lines()
            .skip_while(|l| strip_comment(l).trim() != "steps:")
            .skip(1)
            .filter(|l| indent_of(l) == 6 && l.trim_start().starts_with('-'))
            .count();
        assert_eq!(
            items,
            steps.len(),
            "job `{job}` has a step `job_steps` cannot see"
        );
        steps
    }

    const HIDDEN_STEP: &str = "jobs:\n  j:\n    runs-on: ubuntu-latest\n    steps:  # the job's steps\n      - name: Seen\n        run: echo seen\n      -\n        run: echo hidden\n";

    #[test]
    #[should_panic(expected = "has a step `job_steps` cannot see")]
    fn a_bare_dash_step_is_caught() {
        runtime_job_steps(HIDDEN_STEP, "j");
    }

    #[test]
    fn a_job_without_bare_dash_steps_passes_the_guard() {
        let plain = HIDDEN_STEP.replace("      -\n        run: echo hidden\n", "");
        assert_eq!(step_names(&runtime_job_steps(&plain, "j")), ["Seen"]);
    }

    /// The step named `name`, asserting it runs unconditionally unless
    /// `expected_if` says otherwise, and never with `continue-on-error`.
    fn pinned_step<'a>(steps: &'a [(String, String)], name: &str, expected_if: &str) -> &'a str {
        let step = &steps
            .iter()
            .find(|(n, _)| n == name)
            .unwrap_or_else(|| panic!("no step named `{name}`"))
            .1;
        assert_eq!(
            step_key(step, "if"),
            expected_if,
            "step `{name}` has an unexpected `if:`"
        );
        // An allow-list rather than a deny-list: `continue-on-error`, in any
        // spelling (quoted keys included), is simply not on it.
        for key in step_keys(step) {
            assert!(
                ["name", "id", "if", "run", "uses", "with", "env"].contains(&key.as_str()),
                "step `{name}` has key `{key}`, which a pinned step may not carry"
            );
        }
        step
    }

    /// An unnamed step may only `uses:` an action `with:` inputs.
    fn assert_plain_action_step(step: &str) {
        for key in step_keys(step) {
            assert!(
                ["uses", "with"].contains(&key.as_str()),
                "unnamed step has key `{key}`: {step}"
            );
        }
    }

    /// The keys of a job, one level under its `<job>:` line, comments ignored.
    fn job_keys(job: &str) -> Vec<String> {
        job.lines()
            .filter(|l| indent_of(l) == 4 && !l.trim_start().starts_with('#'))
            .filter_map(|l| l.trim().split_once(':').map(|(k, _)| k.trim().to_owned()))
            .collect()
    }

    /// A step's `run:` script, one trimmed line each, single-line form included.
    fn run_lines(step: &str) -> Vec<String> {
        let single = step_key(step, "run");
        if single == "|" {
            block_scalar_lines(step, "run")
        } else {
            vec![single]
        }
    }

    /// A step's `run: |` script exactly as the shell sees it: only the block's
    /// own indent is removed, so the indentation inside it (which decides what
    /// an embedded Python heredoc does) is compared too. Blank lines dropped.
    fn run_script_dedented(step: &str) -> Vec<String> {
        let mut lines = step.lines().skip_while(|l| l.trim() != "run: |");
        let head = lines.next().expect("step has a `run: |` block");
        let head_indent = indent_of(head);
        let body: Vec<&str> = lines
            .take_while(|l| l.trim().is_empty() || indent_of(l) > head_indent)
            .filter(|l| !l.trim().is_empty())
            .collect();
        let base = body.iter().map(|l| indent_of(l)).min().unwrap_or(0);
        body.iter()
            .map(|l| l[base..].trim_end().to_owned())
            .collect()
    }

    /// A job that runs upstream code (uv builds AMD's `rocm` sdist): exactly
    /// this environment, runner and limit, and no step that adds variables or
    /// passes an action inputs other than the ones listed.
    fn assert_relock_job_inputs(
        job: &str,
        steps: &[(String, String)],
        timeout: &str,
        upload_with: &[(&str, &str)],
    ) {
        assert_eq!(
            step_env(job),
            env_map(&[
                (
                    "MISE_TRUSTED_CONFIG_PATHS",
                    "${{ github.workspace }}/runtimes"
                ),
                ("MISE_VERSION", ""),
                ("GITHUB_TOKEN", "${{ github.token }}"),
                ("UV_NO_CACHE", "1"),
                ("UV_HTTP_TIMEOUT", "900"),
            ]),
            "the job's environment reaches the upstream code it runs"
        );
        assert!(has_code_line(job, "    runs-on: ubuntu-24.04"));
        assert!(has_line(job, &format!("    timeout-minutes: {timeout}")));
        for (name, step) in steps {
            assert!(
                step_env(step).is_empty(),
                "step `{name}` sets env, which reaches the upstream code: {step}"
            );
            let uses = step_key(step, "uses");
            let expected_with = if uses.starts_with("actions/checkout@") {
                env_map(&[("persist-credentials", "false")])
            } else if uses.starts_with("actions-rust-lang/setup-rust-toolchain@") {
                env_map(&[("cache", "false")])
            } else if uses.starts_with("actions/upload-artifact@") {
                env_map(upload_with)
            } else {
                assert!(uses.is_empty(), "unexpected action {uses}");
                assert!(!step_keys(step).contains(&"with".to_owned()), "{name}");
                continue;
            };
            assert_eq!(mapping_under(step, "with"), expected_with, "{name} {uses}");
        }
    }

    /// The entries of the mapping under a step's `key:`, comments ignored.
    fn mapping_under(step: &str, key: &str) -> BTreeMap<String, String> {
        let marker = format!("{key}:");
        let mut lines = step.lines().skip_while(|l| l.trim() != marker);
        let head = lines
            .next()
            .unwrap_or_else(|| panic!("step has `{marker}`"));
        let indent = indent_of(head);
        lines
            .filter(|l| !l.trim().is_empty() && !l.trim_start().starts_with('#'))
            .take_while(|l| indent_of(l) > indent)
            // Deeper lines belong to a value (a `|` block or a nested map),
            // which then reads as `|` or empty and fails any pin it is not in.
            .filter(|l| indent_of(l) == indent + 2)
            .map(|l| {
                let (k, v) = l.trim().split_once(':').expect("`key: value`");
                (
                    strip_quotes(k.trim()),
                    strip_quotes(strip_comment(v).trim()),
                )
            })
            .collect()
    }

    fn env_map(entries: &[(&str, &str)]) -> BTreeMap<String, String> {
        entries
            .iter()
            .map(|(k, v)| ((*k).to_owned(), (*v).to_owned()))
            .collect()
    }

    fn step_names(steps: &[(String, String)]) -> Vec<&str> {
        steps.iter().map(|(n, _)| n.as_str()).collect()
    }

    /// Every action the runtime-lock workflows run is pinned to a full commit
    /// SHA, never a tag: `open-pr` holds a write token, and a moved tag would
    /// run new code with it.
    #[test]
    fn the_runtime_lock_workflows_pin_every_action_to_a_commit() {
        let update = read_workflow("runtime-deps-update.yml");
        let ci = read_workflow("ci.yml");
        let locks = job_block(&ci, "runtime-locks");
        // Each source is counted on its own, so an empty or wrong slice of one
        // cannot hide behind the other's count. A line-based scan: it reads
        // `uses:` as these files write it (one step key per line, unquoted,
        // a `# vX.Y.Z` comment after it), not every YAML form.
        for (label, text, expected) in [
            ("runtime-deps-update.yml", update.as_str(), 7),
            ("runtime-locks", locks, 3),
        ] {
            let mut seen = 0;
            for line in without_comments(text).lines() {
                let Some(value) = line.trim().trim_start_matches("- ").strip_prefix("uses:") else {
                    continue;
                };
                // The reference itself, without the `# vX.Y.Z` comment after it.
                let value = value.split_whitespace().next().unwrap_or_default();
                seen += 1;
                let pinned = value.split_once('@').is_some_and(|(_, sha)| {
                    sha.len() == 40 && sha.chars().all(|c| c.is_ascii_hexdigit())
                });
                assert!(
                    pinned,
                    "{label}: `{value}` is not pinned to a full commit SHA"
                );
            }
            assert_eq!(seen, expected, "{label}: `uses:` lines found");
        }
    }

    /// The update refuses to reset its branch over a commit it did not make.
    /// Its own commits are recognised by the bot's login, or, only when
    /// GitHub leaves the commit's user unresolved, by the bot's commit email;
    /// a maintainer's fixup is counted either way, even one carrying the
    /// bot's email. Runs the workflow's own jq
    /// filter on compare-API shaped input.
    #[test]
    #[cfg(unix)]
    fn the_update_counts_only_commits_the_workflow_did_not_make() {
        if !jq_available_or_skip("the_update_counts_only_commits_the_workflow_did_not_make") {
            return;
        }
        let workflow = read_workflow("runtime-deps-update.yml");
        let filter = workflow
            .lines()
            .find_map(|l| l.trim().strip_prefix("--jq '"))
            .and_then(|l| l.strip_suffix("')"))
            .expect("the ownership check passes a --jq filter");
        let bot_email = "41898282+github-actions[bot]@users.noreply.github.com";
        let commit = |login: Option<&str>, email: &str| {
            serde_json::json!({
                "author": login.map(|l| serde_json::json!({"login": l})),
                "commit": {"author": {"email": email}},
            })
        };
        for (commits, expected) in [
            (vec![commit(Some("github-actions[bot]"), bot_email)], "0"),
            // The login alone decides when GitHub resolved one.
            (
                vec![commit(Some("github-actions[bot]"), "x@example.com")],
                "0",
            ),
            (vec![commit(Some("a-maintainer"), bot_email)], "1"),
            // The email decides only when the author is unresolved.
            (vec![commit(None, bot_email)], "0"),
            (vec![commit(Some("a-maintainer"), "m@example.com")], "1"),
            (vec![commit(None, "m@example.com")], "1"),
            (
                vec![
                    commit(None, bot_email),
                    commit(Some("a-maintainer"), "m@example.com"),
                ],
                "1",
            ),
        ] {
            let input = serde_json::json!({ "commits": commits }).to_string();
            let mut child = std::process::Command::new("jq")
                .arg(filter)
                .stdin(std::process::Stdio::piped())
                .stdout(std::process::Stdio::piped())
                .spawn()
                .expect("jq must be on PATH");
            std::io::Write::write_all(child.stdin.as_mut().unwrap(), input.as_bytes()).unwrap();
            let output = child.wait_with_output().unwrap();
            assert!(output.status.success(), "{input}");
            assert_eq!(
                String::from_utf8_lossy(&output.stdout).trim(),
                expected,
                "{input}"
            );
        }
    }

    /// Runs the commit step's own payload builder — the Python heredoc, taken
    /// from the workflow — on a fixture, so what it commits and deletes is
    /// checked as behaviour and not only as pinned text.
    #[test]
    #[cfg(unix)]
    fn the_update_commit_replaces_the_pins_and_deletes_only_dropped_locks() {
        if !tool_available_or_skip(
            "python3",
            "the_update_commit_replaces_the_pins_and_deletes_only_dropped_locks",
        ) {
            return;
        }
        let workflow = read_workflow("runtime-deps-update.yml");
        let open_pr = runtime_job_steps(&workflow, "open-pr");
        let script = run_script_dedented(pinned_step(
            &open_pr,
            "Commit to the update branch and open the pull request",
            "",
        ));
        let start = script
            .iter()
            .position(|l| l == "python3 - \"$committed\" <<'PY' > payload.json")
            .expect("the step builds its payload with a Python heredoc");
        let end = start
            + script[start..]
                .iter()
                .position(|l| l == "PY")
                .expect("the heredoc ends");
        let builder = script[start + 1..end].join("\n");

        let dir = tempfile::tempdir().unwrap();
        let update = dir.path().join("update");
        std::fs::create_dir_all(update.join("locks")).unwrap();
        std::fs::write(update.join("mise.toml"), "toml").unwrap();
        std::fs::write(update.join("mise.lock"), "lock").unwrap();
        std::fs::write(update.join("locks/pylock.a-linux.toml"), "a").unwrap();
        std::fs::write(update.join("locks/notes.txt"), "not a lock").unwrap();
        std::fs::write(dir.path().join("builder.py"), builder).unwrap();
        let output = std::process::Command::new("python3")
            .arg("-I")
            .arg("builder.py")
            // One stray path per condition of the filter: a lock-named file
            // that is not TOML, a TOML file not named like a lock, and a lock
            // name one directory too deep.
            .arg("runtimes/locks/pylock.a-linux.toml runtimes/locks/pylock.gone-linux.toml runtimes/locks/pylock.x.json runtimes/locks/other.toml runtimes/locks/pylock.x/nested.toml")
            .current_dir(dir.path())
            .env("REPO", "o/r")
            .env("BRANCH", "runtime-deps/update")
            .env("BASE_SHA", "abc123")
            .output()
            .expect("python3 must be on PATH");
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        let payload: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
        let input = &payload["variables"]["input"];
        assert_eq!(input["expectedHeadOid"], "abc123");
        assert_eq!(input["branch"]["branchName"], "runtime-deps/update");
        assert_eq!(input["branch"]["repositoryNameWithOwner"], "o/r");
        let added: Vec<(&str, String)> = input["fileChanges"]["additions"]
            .as_array()
            .unwrap()
            .iter()
            .map(|a| {
                let contents = a["contents"].as_str().unwrap();
                (
                    a["path"].as_str().unwrap(),
                    String::from_utf8(
                        base64::Engine::decode(
                            &base64::engine::general_purpose::STANDARD,
                            contents,
                        )
                        .unwrap(),
                    )
                    .unwrap(),
                )
            })
            .collect();
        assert_eq!(
            added,
            [
                ("runtimes/mise.toml", "toml".to_owned()),
                ("runtimes/mise.lock", "lock".to_owned()),
                ("runtimes/locks/pylock.a-linux.toml", "a".to_owned()),
            ],
            "the pins, their lock and every produced lock; nothing else"
        );
        assert_eq!(
            input["fileChanges"]["deletions"],
            serde_json::json!([{"path": "runtimes/locks/pylock.gone-linux.toml"}]),
            "only the committed lock the update no longer produces"
        );
        assert!(
            input["message"]["body"]
                .as_str()
                .unwrap()
                .contains("Signed-off-by: github-actions[bot]")
        );
    }

    #[test]
    #[expect(
        clippy::literal_string_with_formatting_args,
        reason = "the pinned lines are the workflow's Python f-strings, not Rust format strings"
    )]
    fn runtime_deps_update_resolves_read_only_and_commits_only_validated_files() {
        let workflow = read_workflow("runtime-deps-update.yml");
        assert_eq!(top_level_block(&workflow, "permissions").trim(), "{}");
        // No `defaults:` (a shell or working directory) or other top-level
        // key can reach the jobs unpinned.
        let top_level: Vec<&str> = workflow
            .lines()
            .filter(|l| !l.is_empty() && !l.starts_with([' ', '#']))
            .filter_map(|l| l.split_once(':').map(|(key, _)| key))
            .collect();
        assert_eq!(
            top_level,
            ["name", "on", "permissions", "concurrency", "env", "jobs"]
        );
        let triggers: Vec<String> = top_level_block(&workflow, "on")
            .lines()
            .filter(|l| indent_of(l) == 2 && !l.trim_start().starts_with('#'))
            .map(|l| l.trim().trim_end_matches(':').to_owned())
            .collect();
        assert_eq!(
            triggers,
            ["schedule", "workflow_dispatch"],
            "only a schedule or a person may start it"
        );

        // `propose` runs upstream code (uv builds the `rocm` sdist): read-only
        // token, no persisted credentials, no cache to poison, main only.
        let propose_job = without_comments(job_block(&workflow, "propose"));
        assert_eq!(
            permission_mapping(&propose_job, "    permissions:"),
            std::collections::BTreeMap::from([("contents".to_owned(), "read".to_owned())]),
        );
        assert!(has_line(
            &propose_job,
            "    if: github.ref == 'refs/heads/main'"
        ));
        assert!(has_line(&propose_job, "      MISE_VERSION: \"\""));
        let propose = runtime_job_steps(&workflow, "propose");
        assert_eq!(
            step_names(&propose),
            [
                "",
                "",
                "Free disk space for wheel downloads",
                "Update pins and re-lock",
                "Summarise what moved",
                "Upload the proposed update"
            ]
        );
        assert!(step_key(&propose[0].1, "uses").starts_with("actions/checkout@"));
        assert!(has_line(
            &propose[0].1,
            "          persist-credentials: false"
        ));
        assert!(step_key(&propose[1].1, "uses").contains("setup-rust-toolchain@"));
        assert!(has_line(&propose[1].1, "          cache: false"));
        assert_plain_action_step(&propose[0].1);
        assert_plain_action_step(&propose[1].1);
        assert_eq!(
            job_keys(&propose_job),
            [
                "name",
                "if",
                "runs-on",
                "timeout-minutes",
                "permissions",
                "outputs",
                "env",
                "steps"
            ],
            "propose's job-level keys (no continue-on-error, no needs)"
        );
        assert!(has_line(
            &propose_job,
            "      changed: ${{ steps.diff.outputs.changed }}"
        ));
        // The job's whole environment, runner and limits: an added variable
        // (`UV_INDEX_URL`, `PYTHONPATH`) or a self-hosted runner would change
        // what the upstream code it runs can reach.
        assert_relock_job_inputs(
            &propose_job,
            &propose,
            "240",
            &[
                ("name", "runtime-deps-update"),
                ("path", "${{ runner.temp }}/update/"),
                ("retention-days", "7"),
            ],
        );
        assert_eq!(
            job_ids(&workflow),
            ["propose", "check", "open-pr"],
            "no other job may run in this workflow"
        );
        assert_eq!(
            step_env(&format!("env:{}", top_level_block(&workflow, "env"))),
            env_map(&[
                ("CARGO_TERM_COLOR", "always"),
                ("RUSTFLAGS", "-D warnings"),
                ("BRANCH", "runtime-deps/update"),
            ])
        );
        assert_eq!(
            without_comments(&top_level_block(&workflow, "concurrency")).trim(),
            "group: runtime-deps-update\n  cancel-in-progress: false"
        );
        assert_eq!(
            run_lines(pinned_step(
                &propose,
                "Free disk space for wheel downloads",
                ""
            )),
            [
                "sudo rm -rf /usr/share/dotnet /usr/local/lib/android /opt/ghc /opt/hostedtoolcache/CodeQL",
                "df -h /"
            ],
            "the step runs in a job that runs upstream code; its script is pinned whole"
        );
        // Whether a pull request is opened at all hangs on this step's
        // output, so its id and its script are pinned whole.
        let summarise = pinned_step(&propose, "Summarise what moved", "");
        assert_eq!(step_key(summarise, "id"), "diff");
        assert_eq!(
            run_lines(summarise),
            [
                "set -euo pipefail",
                "git add -N runtimes",
                "if git diff --quiet -- runtimes; then",
                "echo \"Every runtime is current; nothing to propose.\"",
                "echo \"changed=false\" >> \"$GITHUB_OUTPUT\"",
                "exit 0",
                "fi",
                "mkdir -p \"$RUNNER_TEMP/update\"",
                "cargo xtask deps diff --base HEAD > \"$RUNNER_TEMP/update/summary.md\"",
                "cp -r runtimes/mise.toml runtimes/mise.lock runtimes/locks \"$RUNNER_TEMP/update/\"",
                "cat \"$RUNNER_TEMP/update/summary.md\" >> \"$GITHUB_STEP_SUMMARY\"",
                "echo \"changed=true\" >> \"$GITHUB_OUTPUT\"",
            ]
        );
        assert_eq!(
            run_lines(pinned_step(&propose, "Update pins and re-lock", "")),
            ["runtimes/bin/mise run --cd runtimes update"]
        );
        let upload = pinned_step(
            &propose,
            "Upload the proposed update",
            "steps.diff.outputs.changed == 'true'",
        );
        assert!(step_key(upload, "uses").starts_with("actions/upload-artifact@"));
        assert!(has_line(upload, "          name: runtime-deps-update"));
        assert!(has_line(
            upload,
            "          path: ${{ runner.temp }}/update/"
        ));

        // `check` runs this commit's own `deps check` against the artifact,
        // read-only, before anything holds a write token.
        let check_job = without_comments(job_block(&workflow, "check"));
        assert_eq!(
            permission_mapping(&check_job, "    permissions:"),
            std::collections::BTreeMap::from([("contents".to_owned(), "read".to_owned())]),
        );
        assert_eq!(
            job_keys(&check_job),
            [
                "name",
                "needs",
                "if",
                "runs-on",
                "timeout-minutes",
                "permissions",
                "steps"
            ],
        );
        assert!(has_line(&check_job, "    needs: propose"));
        assert!(has_line(&check_job, "    timeout-minutes: 30"));
        assert!(has_line(
            &check_job,
            "    if: needs.propose.outputs.changed == 'true'"
        ));
        assert!(has_code_line(&check_job, "    runs-on: ubuntu-24.04"));
        let check = runtime_job_steps(&workflow, "check");
        assert_eq!(
            step_names(&check),
            [
                "",
                "",
                "Download the proposed update",
                "Check the update with this commit's code"
            ]
        );
        for (name, step) in &check {
            assert!(step_env(step).is_empty(), "{name}");
        }
        assert_plain_action_step(&check[0].1);
        assert_plain_action_step(&check[1].1);
        assert!(step_key(&check[0].1, "uses").starts_with("actions/checkout@"));
        assert_eq!(
            mapping_under(&check[0].1, "with"),
            env_map(&[("persist-credentials", "false")])
        );
        assert!(
            step_key(&check[1].1, "uses").starts_with("actions-rust-lang/setup-rust-toolchain@")
        );
        assert_eq!(
            mapping_under(&check[1].1, "with"),
            env_map(&[("cache", "false")])
        );
        let check_download = pinned_step(&check, "Download the proposed update", "");
        assert!(step_key(check_download, "uses").starts_with("actions/download-artifact@"));
        assert_eq!(
            mapping_under(check_download, "with"),
            env_map(&[
                ("name", "runtime-deps-update"),
                ("path", "${{ runner.temp }}/update")
            ])
        );
        assert_eq!(
            run_script_dedented(pinned_step(
                &check,
                "Check the update with this commit's code",
                ""
            )),
            [
                "set -euo pipefail",
                "python3 -I scripts/validate_runtime_update.py \"$RUNNER_TEMP/update\" runtimes/mise.toml",
                "cp \"$RUNNER_TEMP/update/mise.toml\" \"$RUNNER_TEMP/update/mise.lock\" runtimes/",
                "rm -rf runtimes/locks",
                "cp -r \"$RUNNER_TEMP/update/locks\" runtimes/locks",
                "cargo xtask deps check",
                "cargo xtask deps verify-downloads",
                "cargo xtask deps diff --base HEAD | cmp - \"$RUNNER_TEMP/update/summary.md\"",
            ],
            "the check must validate the artifact, run deps check on it, and recompute its summary"
        );

        // `open-pr` holds the write token: exactly these three steps, none of
        // which can run code from the artifact or a checkout.
        let open_pr_job = without_comments(job_block(&workflow, "open-pr"));
        assert_eq!(
            permission_mapping(&open_pr_job, "    permissions:"),
            std::collections::BTreeMap::from([
                ("contents".to_owned(), "write".to_owned()),
                ("pull-requests".to_owned(), "write".to_owned()),
            ]),
        );
        assert_eq!(
            job_keys(&open_pr_job),
            [
                "name",
                "needs",
                "if",
                "runs-on",
                "timeout-minutes",
                "permissions",
                "steps"
            ],
            "open-pr's job-level keys (no continue-on-error)"
        );
        assert!(has_line(&open_pr_job, "    needs: [propose, check]"));
        assert!(has_code_line(&open_pr_job, "    runs-on: ubuntu-24.04"));
        assert!(has_line(&open_pr_job, "    timeout-minutes: 20"));
        assert!(has_line(
            &open_pr_job,
            "    if: needs.propose.outputs.changed == 'true'"
        ));
        let open_pr = runtime_job_steps(&workflow, "open-pr");
        assert_eq!(
            step_names(&open_pr),
            [
                "Download the proposed update",
                "Validate the artifact",
                "Commit to the update branch and open the pull request"
            ],
            "open-pr must run exactly its three steps, in this order"
        );
        let download = pinned_step(&open_pr, "Download the proposed update", "");
        assert!(step_key(download, "uses").starts_with("actions/download-artifact@"));
        // Its inputs whole: `run-id:` plus `github-token:` would fetch another
        // run's artifact into the job that holds the write token.
        assert_eq!(
            mapping_under(download, "with"),
            env_map(&[("name", "runtime-deps-update"), ("path", "update")])
        );

        let validate = pinned_step(&open_pr, "Validate the artifact", "");
        assert_eq!(
            step_env(validate),
            env_map(&[
                ("GH_TOKEN", "${{ github.token }}"),
                ("REPO", "${{ github.repository }}"),
                ("BASE_SHA", "${{ github.sha }}"),
            ])
        );
        let sentinel = "^def validate(artifact: Path, base_config: Path) -> None:$";
        assert_eq!(
            run_lines(validate),
            [
                "set -euo pipefail".to_owned(),
                "gh api \"repos/$REPO/contents/runtimes/mise.toml?ref=$BASE_SHA\" --jq .content | base64 -d > base-mise.toml".to_owned(),
                "gh api \"repos/$REPO/contents/scripts/validate_runtime_update.py?ref=$BASE_SHA\" --jq .content | base64 -d > validate_runtime_update.py".to_owned(),
                format!("grep -q '{sentinel}' validate_runtime_update.py"),
                "python3 -I validate_runtime_update.py update base-mise.toml".to_owned(),
            ]
        );
        // The sentinel and the CLI shape are matched across files: tie them.
        let script =
            std::fs::read_to_string(repo_root().join("scripts/validate_runtime_update.py"))
                .unwrap();
        let def_line = sentinel.trim_start_matches('^').trim_end_matches('$');
        assert!(
            has_line(&script, def_line),
            "the workflow's grep sentinel must match the validator's `def validate` line"
        );
        assert!(
            script.contains("    if len(argv) != 2:\n"),
            "the workflow passes the validator exactly two arguments"
        );

        let commit = pinned_step(
            &open_pr,
            "Commit to the update branch and open the pull request",
            "",
        );
        // The whole env, so no variable (a second token, a `PYTHONPATH`) can
        // be slipped into the step that holds the write token.
        assert_eq!(
            step_env(commit),
            env_map(&[
                ("GH_TOKEN", "${{ github.token }}"),
                ("REPO", "${{ github.repository }}"),
                ("BASE", "main"),
                ("BASE_SHA", "${{ github.sha }}"),
            ])
        );
        // Pinned whole: the step holds the write token, and any line added
        // to it (a plain `sh update/x.sh` included) must fail this test.
        assert_eq!(
            run_script_dedented(commit),
            [
                "set -euo pipefail",
                "base_sha=\"$BASE_SHA\"",
                "if head_sha=$(gh api \"repos/$REPO/git/ref/heads/$BRANCH\" --jq .object.sha 2>ref.err); then",
                "  others=$(gh api \"repos/$REPO/compare/$base_sha...$head_sha\" \\",
                "    --jq '[.commits[] | select((.author.login == \"github-actions[bot]\" or (.author == null and .commit.author.email == \"41898282+github-actions[bot]@users.noreply.github.com\")) | not)] | length')",
                "  if [ \"$others\" != \"0\" ]; then",
                "    echo \"::error::$BRANCH has $others commit(s) this workflow did not make. Merge its pull request (which deletes the branch), or close it and delete the branch, or move the fixups to main, before the next update.\"",
                "    exit 1",
                "  fi",
                "else",
                "  grep -q 'HTTP 404' ref.err || { cat ref.err >&2; exit 1; }",
                "  head_sha=0000000000000000000000000000000000000000",
                "fi",
                "repo_id=$(gh api \"repos/$REPO\" --jq .node_id)",
                "gh api graphql \\",
                "  -f query='mutation($repo: ID!, $name: GitRefname!, $before: GitObjectID!, $after: GitObjectID!) { updateRefs(input: {repositoryId: $repo, refUpdates: [{name: $name, beforeOid: $before, afterOid: $after, force: true}]}) { clientMutationId } }' \\",
                "  -f repo=\"$repo_id\" -f name=\"refs/heads/$BRANCH\" -f before=\"$head_sha\" -f after=\"$base_sha\" >/dev/null",
                "if ! committed=$(gh api \"repos/$REPO/contents/runtimes/locks?ref=$base_sha\" --jq '.[].path' 2>listing.err); then",
                "  grep -q 'HTTP 404' listing.err || { cat listing.err >&2; exit 1; }",
                "  committed=\"\"",
                "fi",
                "python3 - \"$committed\" <<'PY' > payload.json",
                "import base64, json, os, sys",
                "from pathlib import Path",
                "root = Path(\"update\")",
                "additions = []",
                "for name in (\"mise.toml\", \"mise.lock\"):",
                "    additions.append({\"path\": f\"runtimes/{name}\",",
                "                      \"contents\": base64.b64encode((root / name).read_bytes()).decode()})",
                "produced = set()",
                "for lock in sorted((root / \"locks\").glob(\"pylock.*.toml\")):",
                "    path = f\"runtimes/locks/{lock.name}\"",
                "    produced.add(path)",
                "    additions.append({\"path\": path, \"contents\": base64.b64encode(lock.read_bytes()).decode()})",
                "deletions = [{\"path\": p} for p in sys.argv[1].split()",
                "             if p not in produced and p.startswith(\"runtimes/locks/pylock.\") and p.endswith(\".toml\")",
                "             and p.count(\"/\") == 2]",
                "print(json.dumps({",
                "    \"query\": \"mutation($input: CreateCommitOnBranchInput!) { createCommitOnBranch(input: $input) { commit { oid } } }\",",
                "    \"variables\": {\"input\": {",
                "        \"branch\": {\"repositoryNameWithOwner\": os.environ[\"REPO\"], \"branchName\": os.environ[\"BRANCH\"]},",
                "        \"expectedHeadOid\": os.environ[\"BASE_SHA\"],",
                "        \"message\": {",
                "            \"headline\": \"build(deps): update runtime pins and locks\",",
                "            \"body\": \"Generated by the runtime-deps-update workflow (`runtimes/bin/mise run --cd runtimes update`).\\n\\n\"",
                "                    \"Signed-off-by: github-actions[bot] <41898282+github-actions[bot]@users.noreply.github.com>\",",
                "        },",
                "        \"fileChanges\": {\"additions\": additions, \"deletions\": deletions},",
                "    }},",
                "}))",
                "PY",
                "gh api graphql --input payload.json >/dev/null",
                "{",
                "  echo \"Weekly update of the third-party runtimes rocm-cli installs, from \\`runtimes/bin/mise run --cd runtimes update\\`.\"",
                "  echo",
                "  cat update/summary.md",
                "  echo",
                "  echo \"Pull requests opened by this workflow do not trigger CI on their own: close and reopen this one to run the checks. The GPU lanes exercise a new Lemonade version; no installer reads the Python locks yet, so their changes are checked by \\`cargo xtask deps check\\` and the runtime-locks job only.\"",
                "} > body.md",
                "existing=$(gh pr list --repo \"$REPO\" --head \"$BRANCH\" --state open --json number --jq '.[0].number // empty')",
                "if [ -n \"$existing\" ]; then",
                "  gh pr edit \"$existing\" --repo \"$REPO\" --body-file body.md",
                "else",
                "  gh pr create --repo \"$REPO\" --base \"$BASE\" --head \"$BRANCH\" \\",
                "    --title \"build(deps): update runtime pins and locks\" --body-file body.md",
                "fi",
            ],
            "the commit step's script changed; review it as a privileged change and update this pin"
        );

        // The validator's own tests run in CI.
        let ci = read_workflow("ci.yml");
        let build = runtime_job_steps(&ci, "build-and-test");
        let self_tests = pinned_step(
            &build,
            "Runtime update validator self-test",
            "needs.changes.outputs.heavy == 'true'",
        );
        assert_eq!(
            run_lines(self_tests),
            ["python scripts/validate_runtime_update.py --self-test"],
            "CI must run the validator's self-test"
        );
    }

    /// Every filter a change under `runtimes/` (a Lemonade pin bump, a
    /// re-lock) must trip, so the jobs that exercise it run on its pull
    /// request: the Rust tests that check the locks, the heavy lanes, and the
    /// self-hosted GPU lanes that run the pinned Lemonade. The update
    /// validator (Linux-only xtask tests read it) needs no entry of its own:
    /// `scripts/**` in `rust` already matches it, and
    /// `every_path_category_glob_is_pinned_by_a_sample` refuses a second,
    /// narrower entry no sample could tell apart from that glob.
    #[test]
    fn a_runtimes_change_trips_every_filter_that_tests_it() {
        // Both workflows classify through the one shared action (see
        // `both_change_jobs_classify_through_the_shared_action`), so there is
        // one set of filters to check, not one per workflow.
        let filters = paths_filters(&read_classify_action());
        for (filter, entry) in [
            ("rust", "runtimes/**"),
            ("heavy", "runtimes/**"),
            ("rust", "scripts/**"),
            ("serve", "runtimes/**"),
        ] {
            assert!(
                paths_filter(&filters, filter).contains(&entry.to_owned()),
                "the classify-changes action's `{filter}` filter must list `{entry}`"
            );
        }
    }

    #[test]
    fn runtime_locks_job_is_read_only_and_runs_only_for_runtime_changes() {
        let ci = read_workflow("ci.yml");
        let changes = without_comments(job_block(&ci, "changes"));
        assert!(
            has_line(
                &changes,
                "      runtimes: ${{ steps.classify.outputs.runtimes == 'true' }}"
            ),
            "the runtimes output must not be forced true off pull requests: the job downloads every AMD wheel the locks name"
        );
        let action = read_classify_action();
        let filters = paths_filters(&action);
        assert_eq!(
            paths_filter(&filters, "runtimes"),
            [
                "runtimes/**".to_owned(),
                "xtask/src/deps/**".to_owned(),
                "crates/rocm-deps/src/pins_gen.rs".to_owned(),
            ],
            "only a change that can alter a lock may trigger the full re-lock"
        );
        assert!(
            has_line(
                &action,
                "    value: ${{ steps.filter.outputs.runtimes == 'true' }}"
            ),
            "the action's own runtimes output must not fold in the `all`/forced fallback either"
        );

        let job = without_comments(job_block(&ci, "runtime-locks"));
        assert_eq!(
            permission_mapping(&job, "    permissions:"),
            std::collections::BTreeMap::from([("contents".to_owned(), "read".to_owned())]),
        );
        assert!(has_line(
            &job,
            "    if: needs.changes.outputs.runtimes == 'true'"
        ));
        assert!(has_line(&job, "    needs: changes"));
        assert!(has_line(&job, "      MISE_VERSION: \"\""));
        let steps = runtime_job_steps(&ci, "runtime-locks");
        assert_relock_job_inputs(
            &job,
            &steps,
            "180",
            &[
                ("name", "runtime-locks"),
                ("path", "|"),
                ("retention-days", "7"),
            ],
        );
        assert_eq!(
            step_names(&steps),
            [
                "",
                "",
                "Free disk space for wheel downloads",
                "Re-lock at the committed pins",
                "Check every locked download against the lock",
                "Fail if any lock changed",
                "Upload the re-locked files"
            ]
        );
        assert_eq!(
            run_lines(pinned_step(
                &steps,
                "Check every locked download against the lock",
                ""
            )),
            ["cargo xtask deps verify-downloads"]
        );
        assert!(has_line(
            &steps[0].1,
            "          persist-credentials: false"
        ));
        assert!(has_line(&steps[1].1, "          cache: false"));
        assert_plain_action_step(&steps[0].1);
        assert_plain_action_step(&steps[1].1);
        assert_eq!(
            job_keys(&job),
            [
                "name",
                "needs",
                "if",
                "runs-on",
                "timeout-minutes",
                "permissions",
                "env",
                "steps"
            ],
            "runtime-locks' job-level keys (no continue-on-error: the gate must be able to fail)"
        );
        assert_eq!(
            run_lines(pinned_step(
                &steps,
                "Free disk space for wheel downloads",
                ""
            )),
            [
                "sudo rm -rf /usr/share/dotnet /usr/local/lib/android /opt/ghc /opt/hostedtoolcache/CodeQL",
                "df -h /"
            ],
            "the step runs in a job that runs upstream code; its script is pinned whole"
        );
        assert_eq!(
            run_lines(pinned_step(&steps, "Re-lock at the committed pins", "")),
            ["runtimes/bin/mise run --cd runtimes lock"]
        );
        assert_eq!(
            run_lines(pinned_step(&steps, "Fail if any lock changed", "")),
            [
                "git add -N runtimes",
                "if ! git diff --exit-code --stat -- runtimes; then",
                "echo \"::error::A runtime lock is missing or stale, or AMD published a new build of an AMD-only package (those are not held back by a lock's cutoff). Commit the files from the 'runtime-locks' artifact, or run 'runtimes/bin/mise run --cd runtimes lock'.\"",
                "exit 1",
                "fi",
            ]
        );
        let upload = pinned_step(&steps, "Upload the re-locked files", "failure()");
        assert!(step_key(upload, "uses").starts_with("actions/upload-artifact@"));
        // The gate's error message tells people to commit this artifact.
        assert!(has_line(upload, "          name: runtime-locks"));
        assert_eq!(
            block_scalar_lines(upload, "path"),
            ["runtimes/mise.lock", "runtimes/locks/"],
            "the runtime-locks artifact holds exactly what the gate regenerates"
        );
    }

    #[test]
    fn dependabot_pull_request_workflow_is_strictly_read_only() {
        let generator = read_workflow("dependabot-manifests.yml");
        let trigger = top_level_block(&generator, "on");
        let permissions = top_level_block(&generator, "permissions");
        let jobs = top_level_block(&generator, "jobs");

        assert!(trigger.contains("pull_request:"));
        assert_eq!(permissions.trim(), "{}");
        let generate_job = nested_block(&jobs, "  generate:");
        assert_eq!(
            permission_mapping(&generate_job, "    permissions:"),
            std::collections::BTreeMap::from([("contents".to_owned(), "read".to_owned())]),
            "the untrusted generator job must have exactly contents: read"
        );
        assert!(jobs.contains("actions/upload-artifact@"));
        assert!(jobs.contains("MANIFEST.md"));
        assert!(jobs.contains("THIRD_PARTY_NOTICES.txt"));
        assert!(
            !jobs.contains("contents: write")
                && !jobs.contains("createCommitOnBranch")
                && !jobs.contains("Commit regenerated manifests"),
            "a Dependabot pull_request run receives a read-only GITHUB_TOKEN; it must only \
             generate and upload the bounded manifest artifact, never contain a write job"
        );
    }

    #[test]
    fn dependabot_manifest_commit_is_a_guarded_workflow_run_follow_up() {
        let follow_up = read_workflow("dependabot-manifests-commit.yml");
        let trigger = top_level_block(&follow_up, "on");
        let permissions = top_level_block(&follow_up, "permissions");
        let jobs = top_level_block(&follow_up, "jobs");

        assert!(trigger.contains("workflow_run:"));
        assert!(trigger.contains("Dependabot manifests"));
        assert!(trigger.contains("completed"));
        assert_eq!(permissions.trim(), "{}");
        let commit_job = nested_block(&jobs, "  commit:");
        assert_eq!(
            permission_mapping(&commit_job, "    permissions:"),
            std::collections::BTreeMap::from([
                ("actions".to_owned(), "read".to_owned()),
                ("contents".to_owned(), "write".to_owned()),
                ("pull-requests".to_owned(), "read".to_owned()),
            ]),
            "the privileged follow-up job must have exactly its minimal API permissions"
        );
        let commit_job_if = nested_block(&commit_job, "    if: >-");
        for required_job_gate in [
            "github.event.workflow_run.conclusion == 'success'",
            "github.event.workflow_run.actor.login == 'dependabot[bot]'",
            "github.event.workflow_run.event == 'pull_request'",
        ] {
            assert!(
                commit_job_if.contains(required_job_gate),
                "privileged commit.if is missing semantic clause `{required_job_gate}`"
            );
        }
        assert!(
            !commit_job_if.contains("||"),
            "privileged commit.if must not weaken its required gates with an OR clause"
        );

        for required_guard in [
            "dependabot[bot]",
            "pull_request",
            ".pull_requests | length",
            "commits/$run_sha/pulls",
            "select(.state == \"open\")",
            ".head.repo.full_name",
            "dependabot/*",
            ".head.sha",
            "!= \"$run_sha\"",
        ] {
            assert!(
                jobs.contains(required_guard),
                "follow-up workflow is missing fail-closed guard `{required_guard}`"
            );
        }

        assert!(
            jobs.contains("actions/runs/$run_id/artifacts?name=regenerated-manifests&per_page=100")
        );
        assert!(jobs.contains("select(.name == \"regenerated-manifests\""));
        assert!(jobs.contains("artifact_id=$(jq -r '.[0].id'"));
        assert!(jobs.contains("actions/artifacts/$ARTIFACT_ID/zip"));
        assert!(!jobs.contains("actions/download-artifact@"));
        assert!(jobs.contains("artifact_count\" -gt 1"));
        assert!(jobs.contains("MAX_ARTIFACT_BYTES=$((25 * 1024 * 1024))"));
        assert!(jobs.contains("artifact_size=$(jq -r '.[0].size_in_bytes // empty'"));
        assert!(jobs.contains("artifact_size > MAX_ARTIFACT_BYTES"));
        let size_guard = jobs
            .find("artifact_size=$(jq -r '.[0].size_in_bytes // empty'")
            .expect("workflow validates artifact size metadata");
        let artifact_id_export = jobs
            .find("artifact_id=$(jq -r '.[0].id'")
            .expect("workflow exports the validated artifact ID");
        let artifact_download = jobs
            .find("actions/artifacts/$ARTIFACT_ID/zip")
            .expect("workflow downloads the validated artifact");
        assert!(
            size_guard < artifact_id_export && artifact_id_export < artifact_download,
            "artifact size must be validated before its ID is exported or downloaded"
        );
        assert!(jobs.contains("artifact must contain exactly the two generated files"));
        assert!(jobs.contains("from stat import S_ISREG"));
        assert!(jobs.contains("mode != 0 and not S_ISREG(mode)"));
        assert!(jobs.contains("entry.file_size > 10 * 1024 * 1024"));
        assert!(jobs.contains("(destination / entry.filename).write_bytes(archive.read(entry))"));
        assert!(!jobs.contains("archive.extract("));
        assert!(!jobs.contains("archive.extractall("));
        assert_eq!(
            jobs.matches("regenerated/").count(),
            2,
            "artifact files may only be read by the two fixed-path base64 commands"
        );
        assert!(jobs.contains("base64 -w0 regenerated/MANIFEST.md > manifest.b64"));
        assert!(jobs.contains("base64 -w0 regenerated/THIRD_PARTY_NOTICES.txt > tpn.b64"));
        for forbidden_execution in [
            "bash regenerated/",
            "sh regenerated/",
            "python3 regenerated/",
            "source regenerated/",
            "chmod +x regenerated/",
            "./regenerated/",
            "subprocess",
            "os.system",
        ] {
            assert!(
                !jobs.contains(forbidden_execution),
                "the write-scoped follow-up must not execute artifact content via \
                 `{forbidden_execution}`"
            );
        }
        assert!(jobs.contains("expectedHeadOid"));
        assert!(jobs.contains("EXPECTED_HEAD"));
        assert!(jobs.contains("Signed-off-by: github-actions[bot]"));
        assert!(jobs.contains("{ path: \"MANIFEST.md\", contents: $manifest }"));
        assert!(jobs.contains("{ path: \"THIRD_PARTY_NOTICES.txt\", contents: $tpn }"));
        assert_eq!(
            jobs.matches("{ path:").count(),
            2,
            "createCommitOnBranch must add exactly the two generated paths"
        );
        assert!(!jobs.contains("deletions:"));
        assert!(
            !jobs.contains("actions/checkout@"),
            "the write-scoped workflow_run follow-up must never check out or execute PR code"
        );
        assert!(
            !follow_up.contains("pull_request_target"),
            "the privileged follow-up must use workflow_run, never pull_request_target"
        );

        let generator = read_workflow("dependabot-manifests.yml");
        assert!(generator.contains(
            "https://docs.github.com/en/actions/how-tos/write-workflows/choose-when-workflows-run/\
trigger-a-workflow#triggering-a-workflow-from-a-workflow"
        ));
    }

    /// `step` without its full-line comments, so prose that quotes a command
    /// cannot stand in for the command.
    fn without_comments(step: &str) -> String {
        step.lines()
            .filter(|line| !line.trim_start().starts_with('#'))
            .collect::<Vec<_>>()
            .join("\n")
    }

    /// Whether `line` runs `cargo build` with `--release` or `-r`, in any flag
    /// order and quoted or not. A command wrapped over several lines is not seen.
    fn is_release_cargo_build(line: &str) -> bool {
        let tokens: Vec<&str> = line
            .split_whitespace()
            .map(|token| token.trim_matches(|c| c == '\'' || c == '"'))
            .collect();
        tokens.windows(2).any(|pair| pair == ["cargo", "build"])
            && tokens
                .iter()
                .any(|token| matches!(*token, "--release" | "-r"))
    }

    /// Every step in `text` that builds shipped release binaries: a release
    /// `cargo build` that is not the `e2e-test-hooks` harness build.
    /// Named and unnamed (`- run:`) steps both count.
    fn shipped_release_build_steps(text: &str) -> Vec<String> {
        let lines: Vec<&str> = text.lines().collect();
        lines
            .iter()
            .enumerate()
            .filter(|(_, line)| {
                let item = line.trim_start();
                item.starts_with("- name:") || item.starts_with("- run:")
            })
            .map(|(i, _)| step_block(&lines, i))
            .filter(|step| {
                let code = without_comments(step);
                code.lines().any(is_release_cargo_build) && !code.contains("e2e-test-hooks")
            })
            .collect()
    }

    /// The `docker run` flag tokens before the image name (the first token
    /// naming `manylinux`) of the invocation that runs the release build,
    /// comments excluded.
    fn container_build_flags(step: &str) -> Option<Vec<String>> {
        let code = without_comments(step);
        let invocation = code
            .split("docker run")
            .skip(1)
            .find(|part| part.lines().any(is_release_cargo_build))?;
        Some(
            invocation
                .split_whitespace()
                .take_while(|token| !token.contains("manylinux"))
                .map(str::to_owned)
                .collect(),
        )
    }

    /// Where each shipped release build in a workflow gets `AWS_LC_SYS_USE_SYSTEM`
    /// from, as one message per way it can fail to be `0`.
    ///
    /// `aws-lc-sys` 0.46+ links an AWS-LC it detects on the build host
    /// (`OPENSSL_DIR` or pkg-config) unless the variable is `0`, so a shipped
    /// binary could depend on whatever that host provides. GitHub resolves the
    /// value step, then job, then workflow, so each build step is judged on its
    /// own against that order. A manylinux container inherits none of them: a
    /// dropped `-e AWS_LC_SYS_USE_SYSTEM` reverts that build to host detection
    /// with no other symptom.
    fn aws_lc_opt_out_violations(workflow: &str, text: &str, expected_steps: usize) -> Vec<String> {
        const VAR: &str = "AWS_LC_SYS_USE_SYSTEM";
        let entry = |line: &str| {
            line.trim()
                .strip_prefix("AWS_LC_SYS_USE_SYSTEM:")
                .map(|value| strip_quotes(strip_comment(value).trim()))
        };
        let workflow_value = text
            .lines()
            .filter(|line| indent_of(line) == 2)
            .find_map(entry);
        let jobs = top_level_block(text, "jobs");
        let job_ids: Vec<&str> = jobs
            .lines()
            .filter(|line| indent_of(line) == 2 && !line.trim_start().starts_with('#'))
            .filter_map(|line| line.trim().strip_suffix(':'))
            .collect();

        let mut violations = Vec::new();
        let mut shipped_steps = 0;
        for job in job_ids {
            let block = job_block(text, job);
            // Entries of a job-level `env:` sit at indent 6; a step's own keys
            // are two columns deeper, so they cannot match here.
            let job_value = block
                .lines()
                .filter(|line| indent_of(line) == 6)
                .find_map(entry);
            for step in shipped_release_build_steps(block) {
                shipped_steps += 1;
                let value = step_env(&step)
                    .get(VAR)
                    .cloned()
                    .or_else(|| job_value.clone())
                    .or_else(|| workflow_value.clone());
                if value.as_deref() != Some("0") {
                    violations.push(format!(
                        "{workflow}: a shipped release build resolves `{VAR}` to {value:?} from \
                         its step, job and workflow env, not \"0\":\n{step}"
                    ));
                }
                let Some(flags) = container_build_flags(&step) else {
                    continue;
                };
                let forwarded = flags.windows(2).any(|pair| {
                    matches!(pair[0].as_str(), "-e" | "--env")
                        && (pair[1] == VAR || pair[1] == format!("{VAR}=0"))
                });
                if !forwarded {
                    violations.push(format!(
                        "{workflow}: the manylinux container build does not forward `{VAR}` \
                         (`-e {VAR}`), so it builds against whatever AWS-LC the host \
                         provides:\n{step}"
                    ));
                }
            }
        }
        if shipped_steps != expected_steps {
            violations.push(format!(
                "{workflow}: expected {expected_steps} shipped release build steps, found \
                 {shipped_steps}. A step is counted when a line runs `cargo build` with \
                 `--release` or `-r`; if a build was added or removed, update the count and \
                 make sure it pins `{VAR}`, and if one was reshaped so it is no longer \
                 recognised, teach `is_release_cargo_build` its spelling instead"
            ));
        }
        violations
    }

    #[test]
    fn shipped_release_builds_pin_the_vendored_aws_lc_opt_out() {
        // The Linux and the Windows bundle build of each workflow. release.yml
        // and nightly.yml add the packaging-tool build of their two signing jobs.
        for (workflow, expected_steps) in [("release.yml", 4), ("nightly.yml", 4), ("ci.yml", 2)] {
            let violations =
                aws_lc_opt_out_violations(workflow, &read_workflow(workflow), expected_steps);
            assert!(violations.is_empty(), "{}", violations.join("\n\n"));
        }
    }

    #[test]
    fn aws_lc_opt_out_check_resolves_every_env_layer_and_spelling() {
        const OFF: &str = "AWS_LC_SYS_USE_SYSTEM: \"0\"";
        const ON: &str = "AWS_LC_SYS_USE_SYSTEM: \"1\"";
        let workflow = |workflow_env: &str, job_env: &str, steps: &str| {
            let job_env = if job_env.is_empty() {
                String::new()
            } else {
                format!("    env:\n      {job_env}\n")
            };
            format!(
                "env:\n  {workflow_env}\njobs:\n  build:\n    runs-on: ubuntu-latest\n{job_env}    steps:\n{steps}"
            )
        };
        let native = |step_env: &str| {
            let env = if step_env.is_empty() {
                String::new()
            } else {
                format!("        env:\n          {step_env}\n")
            };
            format!("      - name: Build\n{env}        run: cargo build --release -p rocm\n")
        };
        let container = |flag: &str| {
            r"      - name: Build
        run: |
          docker run --rm \
            FLAG \
            quay.io/pypa/manylinux2014_x86_64 \
            /bin/bash -lc 'cargo build --release -p rocm'
"
            .replace("FLAG", flag)
        };
        let check =
            |text: &str, expected: usize| aws_lc_opt_out_violations("t.yml", text, expected);

        assert!(check(&workflow(OFF, "", &native("")), 1).is_empty());
        assert!(
            check(&workflow(OFF, ON, &native("")), 1).len() == 1,
            "job env overrides the workflow's"
        );
        assert!(
            check(&workflow(OFF, ON, &native(OFF)), 1).is_empty(),
            "step env overrides the job's"
        );
        assert!(
            check(&workflow(OFF, "", &native(ON)), 1).len() == 1,
            "step env overrides the workflow's"
        );
        assert!(
            check(&workflow("", "", &native("")), 1).len() == 1,
            "an unset variable is not 0"
        );

        for flag in [
            "-e AWS_LC_SYS_USE_SYSTEM",
            "--env AWS_LC_SYS_USE_SYSTEM",
            "-e AWS_LC_SYS_USE_SYSTEM=0",
        ] {
            assert!(
                check(&workflow(OFF, "", &container(flag)), 1).is_empty(),
                "{flag}"
            );
        }
        for flag in [
            "-e CARGO_HOME=/c",
            "-e AWS_LC_SYS_USE_SYSTEM=1",
            "# -e AWS_LC_SYS_USE_SYSTEM",
        ] {
            assert!(
                check(&workflow(OFF, "", &container(flag)), 1).len() == 1,
                "{flag}"
            );
        }

        let unnamed = "      - run: cargo build --release -p rocm\n";
        assert!(check(&workflow(OFF, "", unnamed), 1).is_empty());
        assert_eq!(
            check(&workflow(OFF, "", unnamed), 0).len(),
            1,
            "unnamed steps are counted"
        );
        assert_eq!(
            check(&workflow("", "", unnamed), 1).len(),
            1,
            "unnamed steps are checked"
        );
        let harness = "      - name: Harness\n        run: cargo build --release -p rocm --features rocm/e2e-test-hooks\n";
        assert!(
            check(&workflow("", "", harness), 0).is_empty(),
            "the e2e harness build is not shipped"
        );
        for spelling in [
            "cargo build --locked --release -p rocm",
            "cargo build -p rocm -r",
        ] {
            let step = format!("      - run: {spelling}\n");
            assert_eq!(check(&workflow("", "", &step), 1).len(), 1, "{spelling}");
            assert!(check(&workflow(OFF, "", &step), 1).is_empty(), "{spelling}");
        }
        assert!(
            check(&workflow("", "", "      - run: cargo build -p rocm\n"), 0).is_empty(),
            "a debug build is not shipped"
        );
        let quoting_the_harness = "      - name: Build\n        # unlike the e2e-test-hooks build\n        run: cargo build --release -p rocm\n";
        assert_eq!(
            check(&workflow("", "", quoting_the_harness), 1).len(),
            1,
            "a comment cannot exempt a shipped build"
        );

        assert_eq!(
            check(&workflow(OFF, "", &native("")), 2).len(),
            1,
            "a missing shipped build is reported"
        );
        let commented = "AWS_LC_SYS_USE_SYSTEM: \"0\"  # vendored";
        assert!(
            check(&workflow(commented, "", &native("")), 1).is_empty(),
            "workflow value with a trailing comment"
        );
        assert!(
            check(&workflow("", commented, &native("")), 1).is_empty(),
            "job value with a trailing comment"
        );
        let after_image = "      - name: Build\n        run: |\n          docker run --rm quay.io/pypa/manylinux2014_x86_64 \\\n            -e AWS_LC_SYS_USE_SYSTEM \\\n            /bin/bash -lc 'cargo build --release -p rocm'\n";
        assert_eq!(
            check(&workflow(OFF, "", after_image), 1).len(),
            1,
            "a flag after the image is not a docker flag"
        );
        let comment_key = workflow(OFF, "", &native("")).replace("jobs:\n", "jobs:\n  # note:\n");
        assert!(
            check(&comment_key, 1).is_empty(),
            "a comment ending in a colon is not a job"
        );
    }

    #[test]
    fn every_ci_job_declares_a_timeout() {
        let ci = read_workflow("ci.yml");
        let job_ids = job_ids(&ci);
        assert!(!job_ids.is_empty(), "expected at least one job in ci.yml");
        for job in &job_ids {
            let block = job_block(&ci, job);
            assert!(
                block
                    .lines()
                    .any(|line| indent_of(line) == 4 && line.trim().starts_with("timeout-minutes:")),
                "job `{job}` in ci.yml has no timeout-minutes -- GitHub's 360min default applies, \
                 so a hung step (an unbounded network call, an unresponsive registry) holds a \
                 runner for six hours instead of failing fast (see the convention comment at the \
                 top of the jobs: block)"
            );
        }
    }

    #[test]
    fn ci_yml_schedules_no_self_hosted_job() {
        let ci = read_workflow("ci.yml");
        let values = runs_on_values(&ci);
        assert!(
            !values.is_empty(),
            "expected at least one runs-on in ci.yml (extractor sanity check)"
        );
        for value in values {
            for label in SELF_HOSTED_LABELS {
                assert!(
                    !value.contains(label),
                    "ci.yml runs-on `{value}` references the self-hosted label {label:?}: \
                     the GPU E2E lanes belong in e2e-selfhosted.yml so a job queued on an \
                     offline runner can't stall ci.yml's required checks (EAI-7548)"
                );
            }
        }
    }

    /// Every workflow file as `(file name, text)`, read from the directory
    /// rather than from a list, so a workflow added later is covered too.
    fn all_workflows() -> Vec<(String, String)> {
        let dir = repo_root().join(".github/workflows");
        let mut names: Vec<String> = std::fs::read_dir(&dir)
            .unwrap_or_else(|e| panic!("reading {}: {e}", dir.display()))
            .map(|entry| entry.expect("workflow dir entry").file_name())
            .map(|name| name.to_string_lossy().into_owned())
            .filter(|name| {
                Path::new(name).extension().is_some_and(|ext| {
                    ext.eq_ignore_ascii_case("yml") || ext.eq_ignore_ascii_case("yaml")
                })
            })
            .collect();
        names.sort();
        names
            .into_iter()
            .map(|name| {
                let text = read_workflow(&name);
                (name, text)
            })
            .collect()
    }

    /// `(line number, line)` for every line naming `ubuntu-latest` outside a
    /// comment, wherever it sits: a `runs-on`, a matrix list, an `include`.
    fn moving_ubuntu_label_lines(text: &str) -> Vec<(usize, String)> {
        text.lines()
            .enumerate()
            .filter(|(_, line)| !line.trim_start().starts_with('#'))
            .filter(|(_, line)| strip_comment(line).contains("ubuntu-latest"))
            .map(|(i, line)| (i + 1, line.trim().to_owned()))
            .collect()
    }

    /// No hosted job may run on `ubuntu-latest`.
    ///
    /// The label moves. When GitHub repointed it from ubuntu-24.04 to
    /// ubuntu-26.04, every merge-group run went red overnight on a change
    /// nobody in this repository made: 26.04's uutils coreutils broke the
    /// reclaim decoys. Linux jobs name their images instead — the test and build
    /// jobs run on both LTS releases, the rest on one — so a new release is
    /// adopted by an edit to this repository, which CI then exercises.
    #[test]
    fn no_workflow_runs_on_the_moving_ubuntu_latest_label() {
        let workflows = all_workflows_and_actions();
        assert!(
            workflows
                .iter()
                .any(|(name, _)| name == ".github/workflows/ci.yml"),
            "expected ci.yml among the workflows (directory scan sanity check)"
        );
        for (name, text) in workflows {
            let hits = moving_ubuntu_label_lines(&text);
            assert!(
                hits.is_empty(),
                "{name} names `ubuntu-latest`, which GitHub repoints to each new Ubuntu \
                 release without notice; name `ubuntu-24.04` and/or `ubuntu-26.04` instead \
                 (lines: {hits:?})"
            );
        }
    }

    #[test]
    fn moving_ubuntu_label_detector_flags_values_but_not_comments() {
        let yaml = "\
jobs:
  # ubuntu-latest moved under us once; see the contract test.
  a:
    runs-on: ubuntu-24.04 # not ubuntu-latest
  b:
    runs-on: ubuntu-latest
  c:
    strategy:
      matrix:
        os: [ubuntu-24.04, ubuntu-latest]
";
        let hits = moving_ubuntu_label_lines(yaml);
        assert_eq!(
            hits,
            vec![
                (6, "runs-on: ubuntu-latest".to_owned()),
                (10, "os: [ubuntu-24.04, ubuntu-latest]".to_owned()),
            ]
        );
    }

    /// The one place each workflow may read the release signing private key: its
    /// signing jobs, in this protected environment. `nightly.yml` signs the
    /// unattended nightly, `release.yml` the releases.
    const SIGNING_KEY_ENVIRONMENTS: [(&str, &str); 2] = [
        (".github/workflows/nightly.yml", "nightly-signing"),
        (".github/workflows/release.yml", "release-signing"),
    ];

    /// What the key-holding jobs of one file get wrong, as messages.
    ///
    /// `files` are `(path, text)` pairs of every workflow and local action. A
    /// file may name the signing key only within jobs that run in the
    /// environment listed for it (in practice the `env:` of a signing step; the
    /// scan checks the job, not the key's position inside it), and those jobs
    /// must have no other duties: no build of the shipped binaries, no release
    /// write access, no `gh release`.
    /// Nothing may pass secrets on wholesale: `secrets: inherit` and
    /// `toJSON(secrets)` hand the key to a job that never names it.
    fn signing_key_violations(files: &[(String, String)]) -> Vec<String> {
        const KEY: &str = "secrets.ROCM_CLI_SIGNING_PRIVATE_KEY";
        let code = |text: &str| -> Vec<String> {
            without_comments(text)
                .lines()
                .map(|line| strip_comment(line).to_owned())
                .collect()
        };
        let mut violations = Vec::new();
        for (path, text) in files {
            let lines = code(text);
            for line in &lines {
                let squashed = line.replace(' ', "").to_ascii_lowercase();
                if squashed.contains("secrets:inherit") || squashed.contains("tojson(secrets)") {
                    violations.push(format!(
                        "{path}: `{}` hands every secret, the signing key included, to a job \
                         that never names it",
                        line.trim()
                    ));
                }
            }
            let total = lines.iter().filter(|line| line.contains(KEY)).count();
            if total == 0 {
                continue;
            }
            let Some((_, environment)) = SIGNING_KEY_ENVIRONMENTS
                .iter()
                .find(|(file, _)| path == file)
            else {
                violations.push(format!(
                    "{path} reads the signing key, which only the signing jobs of nightly.yml \
                     and release.yml may"
                ));
                continue;
            };
            let mut in_jobs = 0;
            for job in job_ids(text) {
                let block = job_block(text, &job);
                let block_lines = code(block);
                let refs = block_lines.iter().filter(|line| line.contains(KEY)).count();
                if refs == 0 {
                    continue;
                }
                in_jobs += refs;
                let declared = block_lines
                    .iter()
                    .find(|line| indent_of(line) == 4 && line.trim().starts_with("environment:"))
                    .map(|line| line.trim().trim_start_matches("environment:").trim());
                if declared != Some(environment) {
                    violations.push(format!(
                        "{path}: job `{job}` reads the signing key, so it must declare \
                         `environment: {environment}` (found {declared:?}); the environment's \
                         deployment rules are what keep the key off other branches"
                    ));
                }
                for (needle, why) in [
                    (
                        "contents: write",
                        "release write access belongs to a job that never holds the key",
                    ),
                    (
                        "gh release",
                        "creating or editing releases belongs to a job that never holds the key",
                    ),
                    (
                        "-p rocm",
                        "building the shipped binaries belongs to a job that never holds the key",
                    ),
                ] {
                    if block_lines.iter().any(|line| line.contains(needle)) {
                        violations.push(format!(
                            "{path}: job `{job}` holds the signing key and also contains \
                             `{needle}`: {why}"
                        ));
                    }
                }
            }
            if in_jobs != total {
                violations.push(format!(
                    "{path} names the signing key outside any job ({} of {total} references), \
                     which every job would inherit",
                    total - in_jobs
                ));
            }
        }
        violations
    }

    /// The release signing key is read only by jobs that run in a protected
    /// environment and do nothing else (ROCMAI-2019).
    ///
    /// A repository secret is readable by every job of every workflow that
    /// names it, on any branch a workflow runs from. An environment secret is
    /// readable only by a job that declares the environment, and only on the
    /// branches and tags the environment allows. The nightly signs on a daily
    /// schedule with nobody watching, so the environment's branch rule is what
    /// stops a branch from signing; the signing jobs hold nothing else of value
    /// so a compromised build or publish job cannot reach the key.
    #[test]
    fn the_signing_key_is_only_read_by_environment_bound_signing_jobs() {
        let files = all_workflows_and_actions();
        let violations = signing_key_violations(&files);
        assert!(violations.is_empty(), "{}", violations.join("\n"));
        // The scan must see the jobs, or an empty list proves nothing.
        for (path, _) in SIGNING_KEY_ENVIRONMENTS {
            let text = &files
                .iter()
                .find(|(name, _)| name == path)
                .unwrap_or_else(|| panic!("{path} is among the scanned files"))
                .1;
            assert!(
                text.lines()
                    .any(|line| line.contains("secrets.ROCM_CLI_SIGNING_PRIVATE_KEY_PEM")),
                "{path} no longer signs anything with the key; update this test with it"
            );
        }
    }

    /// A failed signing job must stop the release being drafted or published.
    /// `release.yml` has no always-run readiness job to fold results, so this
    /// rests on the default `success()` gate of `needs:`: each link below
    /// needs the one before it, and none overrides the gate with a job-level
    /// `if:` (`always()`, `!cancelled()`), which would let a failed signing
    /// job through (ROCMAI-2019).
    #[test]
    fn a_failed_release_signing_job_stops_the_draft_and_the_publish() {
        let release = read_workflow("release.yml");
        let needs_of = |job: &str| job_needs(job_block(&release, job));
        assert_eq!(needs_of("sign-release-linux"), ["release"]);
        assert_eq!(
            needs_of("sign-release-windows"),
            ["release", "windows-release"]
        );
        let draft = needs_of("draft-release");
        for signer in ["sign-release-linux", "sign-release-windows"] {
            assert!(
                draft.iter().any(|need| need == signer),
                "draft-release must need {signer}: {draft:?}"
            );
        }
        assert!(
            needs_of("publish-release")
                .iter()
                .any(|need| need == "draft-release"),
            "publish-release must need draft-release"
        );
        for job in [
            "sign-release-linux",
            "sign-release-windows",
            "draft-release",
            "publish-release",
        ] {
            assert!(
                !job_block(&release, job)
                    .lines()
                    .any(|line| indent_of(line) == 4 && line.trim_start().starts_with("if:")),
                "{job} must keep the default success() gate on its needs, so a failed signing \
                 job stops it"
            );
        }
    }

    #[test]
    fn signing_key_check_flags_each_way_the_key_can_leak() {
        let file = |text: &str| vec![(".github/workflows/nightly.yml".to_owned(), text.to_owned())];
        let ok = "\
jobs:
  build:
    runs-on: x
    steps:
      - run: cargo build --release -p rocm
  sign:
    environment: nightly-signing
    steps:
      - env:
          ROCM_CLI_SIGNING_PRIVATE_KEY_PEM: ${{ secrets.ROCM_CLI_SIGNING_PRIVATE_KEY_PEM }}
        run: cargo xtask package x # secrets.ROCM_CLI_SIGNING_PRIVATE_KEY_PEM
";
        assert!(signing_key_violations(&file(ok)).is_empty());

        let no_environment = ok.replace("    environment: nightly-signing\n", "");
        assert_eq!(signing_key_violations(&file(&no_environment)).len(), 1);

        let wrong_environment = ok.replace("nightly-signing", "release-signing");
        assert_eq!(signing_key_violations(&file(&wrong_environment)).len(), 1);

        let builds = ok.replace("cargo xtask package x", "cargo build --release -p rocm");
        assert_eq!(signing_key_violations(&file(&builds)).len(), 1);

        let writes = ok.replace(
            "    environment:",
            "    permissions:\n      contents: write\n    environment:",
        );
        assert_eq!(signing_key_violations(&file(&writes)).len(), 1);

        let second_reader = format!(
            "{ok}  other:\n    steps:\n      - env:\n          K: ${{{{ secrets.ROCM_CLI_SIGNING_PRIVATE_KEY_PEM }}}}\n"
        );
        assert_eq!(signing_key_violations(&file(&second_reader)).len(), 1);

        let workflow_level =
            format!("env:\n  K: ${{{{ secrets.ROCM_CLI_SIGNING_PRIVATE_KEY_PEM }}}}\n{ok}");
        assert_eq!(signing_key_violations(&file(&workflow_level)).len(), 1);

        let inherit =
            format!("{ok}  reuse:\n    uses: ./.github/workflows/x.yml\n    secrets: inherit\n");
        assert_eq!(signing_key_violations(&file(&inherit)).len(), 1);

        let other_file = vec![(".github/workflows/ci.yml".to_owned(), ok.to_owned())];
        assert_eq!(signing_key_violations(&other_file).len(), 1);
        let action = vec![(".github/actions/a/action.yml".to_owned(), ok.to_owned())];
        assert_eq!(signing_key_violations(&action).len(), 1);
    }

    /// The `ci.yml` jobs that run on both Ubuntu LTS images, with the name each
    /// reported before the split. Branch protection requires the first three
    /// names verbatim, so the 24.04 leg must keep reporting them; the
    /// `remote-ssh` check is not required, and keeps its name so that it can
    /// be made required without a rename.
    const LTS_SPLIT_JOBS: [(&str, &str); 4] = [
        ("build-and-test", "build-and-test"),
        ("test", "Test (affected crates)"),
        ("e2e", "E2E tests"),
        ("remote-ssh", "remote control channel (containerised)"),
    ];

    /// A split job keeps its required check, and also runs on 26.04.
    ///
    /// A plain matrix renames every leg to `<name> (<os>)`, so the bare name
    /// branch protection waits for would never report and every pull request
    /// would sit on a missing required check. The 24.04 leg therefore keeps the
    /// bare name and only the 26.04 leg gets a suffix.
    #[test]
    fn lts_split_jobs_keep_their_required_name_on_24_04() {
        let ci = read_workflow("ci.yml");
        for (job, context) in LTS_SPLIT_JOBS {
            let block = job_block(&ci, job);
            let expected = format!(
                "name: ${{{{ matrix.os == 'ubuntu-24.04' && '{context}' || \
                 format('{context} ({{0}})', matrix.os) }}}}"
            );
            assert!(
                block.lines().any(|line| line.trim() == expected),
                "ci.yml job `{job}` must report as `{context}` on ubuntu-24.04 — the name \
                 branch protection requires — and with an image suffix on ubuntu-26.04; \
                 expected the line `{expected}`"
            );
            assert_eq!(
                runs_on_values(block),
                vec!["${{ matrix.os }}".to_owned()],
                "ci.yml job `{job}` must run on its matrix image"
            );
            let os = flattened_values(block, "os");
            assert_eq!(
                os.len(),
                1,
                "ci.yml job `{job}` declares one `os` matrix axis"
            );
            assert_eq!(
                flattened_list_items(&os[0]),
                vec!["ubuntu-24.04".to_owned(), "ubuntu-26.04".to_owned()],
                "ci.yml job `{job}` must run on both Ubuntu LTS images"
            );
            assert!(
                block.lines().any(|line| line.trim() == "fail-fast: false"),
                "ci.yml job `{job}`: one image failing must not cancel the other's leg"
            );
        }
    }

    /// What the E2E gate step produced: the `run=` value it wrote to
    /// `$GITHUB_OUTPUT` and everything it printed to stdout (where a
    /// `::notice::` annotation goes).
    #[cfg(unix)]
    struct E2eGateOutcome {
        run: String,
        stdout: String,
    }

    /// Run `ci.yml`'s E2E "Decide whether to run" step under bash, as a `run:`
    /// step does, with each `${{ … }}` expression replaced by the value given
    /// for it, and return what it wrote to `run=` in `$GITHUB_OUTPUT` together
    /// with what it printed to stdout (where a `::notice::` annotation goes).
    ///
    /// An expression the table does not name fails the test rather than
    /// expanding to nothing, so the gate cannot start reading a new context
    /// that this test silently feeds as empty.
    #[cfg(unix)]
    fn run_e2e_gate(
        event: &str,
        clippy: &str,
        build_and_test: &str,
        heavy: &str,
    ) -> E2eGateOutcome {
        let ci = read_workflow("ci.yml");
        let step = job_steps(job_block(&ci, "e2e"))
            .expect("ci.yml's `e2e` job has a `steps:` list")
            .into_iter()
            .find_map(|(name, step)| (name == "Decide whether to run").then_some(step))
            .expect("ci.yml's `e2e` job has a \"Decide whether to run\" step");
        let mut script = dedent(&run_block(&step).expect(
            "the E2E gate step has no block-scalar `run:`; `run_block` reads `run: |`, \
             `run: |-`, `run: >` and the like, but not a one-line `run:`",
        ))
        .expect("the gate step's script is not empty");
        let values = [
            ("github.event_name", event),
            ("needs.clippy.result", clippy),
            ("needs.build-and-test.result", build_and_test),
            ("needs.changes.outputs.heavy", heavy),
        ];
        while let Some(open) = script.find("${{") {
            let close = open
                + script[open..]
                    .find("}}")
                    .expect("every `${{` in the gate step is closed");
            let expr = script[open + 3..close].trim().to_owned();
            let value = values
                .iter()
                .find(|(name, _)| *name == expr)
                .unwrap_or_else(|| {
                    panic!("the E2E gate reads `{expr}`, which this test does not feed")
                })
                .1;
            script.replace_range(open..close + 2, value);
        }

        let dir = tempfile::tempdir().expect("temp dir");
        let output = dir.path().join("github_output");
        std::fs::write(&output, "").expect("write GITHUB_OUTPUT");
        let out = std::process::Command::new("bash")
            .arg("-e")
            .arg("-c")
            .arg(&script)
            .env("GITHUB_OUTPUT", &output)
            .output()
            .expect("running the gate script");
        assert!(
            out.status.success(),
            "the E2E gate script failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        let written = std::fs::read_to_string(&output).expect("read GITHUB_OUTPUT");
        let runs: Vec<&str> = written
            .lines()
            .filter_map(|line| line.strip_prefix("run="))
            .collect();
        assert_eq!(
            runs.len(),
            1,
            "the E2E gate writes `run=` exactly once; wrote {written:?}"
        );
        E2eGateOutcome {
            run: runs[0].to_owned(),
            stdout: String::from_utf8_lossy(&out.stdout).into_owned(),
        }
    }

    /// Assert the gate's two observable effects together: the `run=` it wrote
    /// and whether it printed a `::notice::`. `notice_for` is `Some(result)`
    /// when the notice must be printed and must name that clippy result, and
    /// `None` when no notice may be printed at all.
    #[cfg(unix)]
    fn assert_e2e_gate(
        event: &str,
        clippy: &str,
        build_and_test: &str,
        heavy: &str,
        expected_run: &str,
        notice_for: Option<&str>,
    ) {
        let E2eGateOutcome { run, stdout } = run_e2e_gate(event, clippy, build_and_test, heavy);
        let context = format!(
            "ci.yml E2E gate with event={event}, clippy={clippy}, \
             build-and-test={build_and_test}, heavy={heavy:?}"
        );
        assert_eq!(run, expected_run, "{context}: wrong `run=`");
        match notice_for {
            Some(result) => {
                assert!(
                    stdout.contains("::notice") && stdout.contains(&format!("result: {result}")),
                    "{context}: must print a notice naming clippy's result, got {stdout:?}"
                );
                // The notice is printed for every non-success result, including
                // `cancelled`, where nothing is red and nothing is blocked. So it
                // may tell the reader what to re-run but must not claim the merge
                // is blocked; `run=false` above is what makes "no scenario ran" true.
                // Re-running only this job would reuse the clippy result recorded
                // by the earlier attempt, so the advice is to re-run the workflow,
                // which runs clippy again and then this job.
                assert!(
                    stdout.contains("re-run the workflow")
                        && !stdout.contains("re-run this job")
                        && !stdout.contains("blocks the merge"),
                    "{context}: the notice must say to re-run the workflow, must not say to \
                     re-run only this job (it would reuse the old clippy result) and must not \
                     assert a merge block that a `cancelled` clippy does not cause, got {stdout:?}"
                );
            }
            None => assert!(
                !stdout.contains("::notice"),
                "{context}: must not print the clippy skip notice, got {stdout:?}"
            ),
        }
    }

    /// The E2E scenarios run whenever `build-and-test` reached a verdict, not
    /// only when it succeeded.
    ///
    /// `build-and-test` is a matrix over both LTS images and `needs` sees only
    /// its aggregate result, so a failure on ubuntu-26.04 alone reads as
    /// `failure` here. Gating on `success` alone would then skip the scenarios
    /// on the required 24.04 leg, which would report green without having run
    /// one.
    #[cfg(unix)]
    #[test]
    fn e2e_gate_runs_scenarios_whenever_build_and_test_reached_a_verdict() {
        // (event, build-and-test result, heavy, expected run=); clippy passed
        // in every case, which `e2e_gate_skips_scenarios_unless_clippy_passed`
        // varies.
        let cases = [
            ("pull_request", "success", "true", "true"),
            ("pull_request", "failure", "true", "true"),
            ("merge_group", "failure", "true", "true"),
            ("pull_request", "cancelled", "true", "false"),
            ("pull_request", "skipped", "true", "false"),
            ("pull_request", "success", "false", "false"),
            ("pull_request", "failure", "false", "false"),
            ("workflow_dispatch", "skipped", "", "true"),
        ];
        for (event, result, heavy, expected) in cases {
            assert_eq!(
                run_e2e_gate(event, "success", result, heavy).run,
                expected,
                "ci.yml E2E gate with event={event}, build-and-test={result}, heavy={heavy:?}"
            );
        }
    }

    /// A lint-red run spends no E2E runner time: the scenarios run only when
    /// `clippy` succeeded, whatever `build-and-test` did, and the skip says why.
    ///
    /// `clippy` is a required check of its own, so a red one blocks the merge
    /// regardless of E2E. The skipped E2E check then reports green without
    /// having run a scenario, which is the same shape as a skipped build; the
    /// `::notice::` the gate prints is what keeps that from being silent. The
    /// notice's claim that no scenario ran is the `run=false` asserted next to
    /// it, and `ci_e2e_steps_after_the_gate_follow_its_decision` is what makes
    /// every later step honour that decision. A `cancelled` clippy reaches the
    /// same branch with nothing red, so the notice must hold for it too: it says
    /// to re-run the workflow (not just this job, which would reuse the old
    /// clippy result), and does not say the merge is blocked.
    #[cfg(unix)]
    #[test]
    fn e2e_gate_skips_scenarios_unless_clippy_passed() {
        for event in ["push", "pull_request", "merge_group"] {
            for build in ["success", "failure"] {
                for clippy in ["failure", "cancelled", "skipped"] {
                    assert_e2e_gate(event, clippy, build, "true", "false", Some(clippy));
                }
                assert_e2e_gate(event, "success", build, "true", "true", None);
            }
            // A change with no heavy work has no E2E work to skip, so the clippy
            // notice would be noise: it is for the run that would have run.
            for clippy in ["success", "failure"] {
                assert_e2e_gate(event, clippy, "success", "false", "false", None);
            }
        }
        // `clippy` skips itself on a dispatch, which opens the gate regardless.
        assert_e2e_gate("workflow_dispatch", "skipped", "skipped", "", "true", None);
    }

    /// The runner image a hosted Linux job's caches must be keyed by, as it
    /// appears in a key: the literal image, or `matrix.os` for a split job.
    /// `None` for a job that is not a hosted Linux job.
    fn hosted_linux_image_token(job_block_text: &str) -> Option<String> {
        let runs_on = runs_on_values(job_block_text);
        let value = runs_on.first()?;
        if value == "${{ matrix.os }}" {
            Some("matrix.os".to_owned())
        } else if value.starts_with("ubuntu-") {
            Some(value.clone())
        } else {
            None
        }
    }

    /// Every compiled-artifact cache on a hosted Linux job is keyed by the
    /// runner image.
    ///
    /// rust-cache keys on the OS family and architecture only ("Linux-x64"),
    /// and sccache on the compiler binary, which is the same rustup download on
    /// every image. Without the image in the key, a target dir or a proc macro
    /// linked against 26.04's glibc is restored on 24.04, where it cannot load.
    /// Covers `setup-rust-toolchain`'s `cache-key` (unless caching is off), the
    /// sccache key prefix, and `actions/cache` keys over cargo output; the
    /// manylinux release caches are exempt, as those builds run in a container.
    #[test]
    fn hosted_linux_compile_caches_are_keyed_by_runner_image() {
        let mut checked = 0;
        for (name, text) in all_workflows() {
            for job in job_ids(&text) {
                let block = job_block(&text, &job);
                let Some(image) = hosted_linux_image_token(block) else {
                    continue;
                };
                for (at, _) in block.match_indices("actions-rust-lang/setup-rust-toolchain@") {
                    let step = &block[at..];
                    let step = step.find("\n      - ").map_or(step, |end| &step[..end]);
                    if step.lines().any(|line| line.trim() == "cache: false") {
                        continue;
                    }
                    checked += 1;
                    let keys = flattened_values(step, "cache-key");
                    assert!(
                        keys.iter().any(|key| key.contains(&image)),
                        "{name} job `{job}`: setup-rust-toolchain's rust-cache must carry \
                         `cache-key` naming the runner image ({image}); its own key is only \
                         \"Linux-x64\", so a target dir built on another Ubuntu release \
                         would be restored here. Found: {keys:?}"
                    );
                }
                for prefix in flattened_values(block, "SCCACHE_AZURE_KEY_PREFIX") {
                    checked += 1;
                    assert!(
                        prefix.contains(&image),
                        "{name} job `{job}`: SCCACHE_AZURE_KEY_PREFIX `{prefix}` must name \
                         the runner image ({image})"
                    );
                }
                for key in flattened_values(block, "key") {
                    if !key.contains("cargo") || key.contains("manylinux") {
                        continue;
                    }
                    checked += 1;
                    assert!(
                        key.contains(&image),
                        "{name} job `{job}`: cache key `{key}` holds cargo output and must \
                         name the runner image ({image})"
                    );
                }
            }
        }
        assert!(
            checked > 0,
            "no hosted Linux compile cache found (extractor sanity check)"
        );
    }

    #[test]
    fn self_hosted_workflow_owns_the_gpu_lanes() {
        let sh = read_workflow("e2e-selfhosted.yml");
        // Each GPU lane must be present AND actually target a self-hosted runner.
        let values = runs_on_values(&sh);
        assert!(
            values.iter().any(|v| v.contains("self-hosted")),
            "e2e-selfhosted.yml must schedule at least one `self-hosted` runner (EAI-7548)"
        );
        for job in ["e2e-gpu-strix-ubuntu:", "e2e-gpu-strix-windows:"] {
            assert!(
                sh.contains(job),
                "e2e-selfhosted.yml must define the job `{job}` (EAI-7548)"
            );
        }
    }

    /// The full `on.push.branches` list from a workflow's top-level `push:`
    /// trigger, as a flattened item vector (e.g. `["main", "release/**"]`).
    fn push_branches(text: &str) -> Vec<String> {
        let push_block = nested_block(text, "  push:");
        let branches = flattened_values(&push_block, "branches");
        assert_eq!(
            branches.len(),
            1,
            "expected exactly one branches: list under this workflow's push trigger"
        );
        flattened_list_items(&branches[0])
    }

    /// Reverting or mistyping the `release/**` push branch (EAI-8761) would
    /// leave every other assertion in this suite green, since none of them
    /// read `on.push.branches`. Only `e2e-selfhosted.yml` carries it — a
    /// release-branch push should get the self-hosted regression matrix ahead
    /// of cutting the `v*` tag `release.yml` builds from. `ci.yml`'s own push
    /// trigger stays `main`-only, so it does not run on the release-branch
    /// commit itself; a direct push or cherry-pick to a release branch is not
    /// covered by it, and coverage instead comes from whatever pull request
    /// produced that commit.
    #[test]
    fn self_hosted_workflow_fires_on_release_branch_push() {
        let workflow = read_workflow("e2e-selfhosted.yml");
        assert_eq!(
            push_branches(&workflow),
            vec!["main".to_string(), "release/**".to_string()],
            "e2e-selfhosted.yml must run its push-triggered jobs on `main` and any \
             `release/**` branch, ahead of cutting the `v*` tag release.yml builds from (EAI-8761)"
        );
    }

    #[test]
    fn ci_workflow_push_trigger_stays_main_only() {
        let workflow = read_workflow("ci.yml");
        assert_eq!(
            push_branches(&workflow),
            vec!["main".to_string()],
            "ci.yml's push trigger must stay main-only; it does not run on the \
             release-branch commit itself, so it must not re-run on push too"
        );
    }

    #[test]
    fn self_hosted_wsl_enables_merge_queue_scenarios_only_for_merge_group() {
        let sh = read_workflow("e2e-selfhosted.yml");
        let wsl = job_block(&sh, "e2e-wsl");
        let env = job_mapping(wsl, "env");
        assert_eq!(
            env.get("E2E_MERGE_QUEUE").map(String::as_str),
            Some("${{ github.event_name == 'merge_group' && '1' || '' }}"),
            "e2e-wsl's job-level env must opt into @merge-queue scenarios for merge_group only"
        );

        let nightly = read_workflow("nightly.yml");
        let nightly_wsl = job_block(&nightly, "e2e-wsl-nightly");
        let nightly_env = job_mapping(nightly_wsl, "env");
        assert!(
            !nightly_env.contains_key("E2E_MERGE_QUEUE"),
            "the nightly WSL job cannot receive merge_group events and must not opt into @merge-queue scenarios"
        );
    }

    #[test]
    fn wsl_jobs_accept_every_canonical_wsl_detection_signal() {
        for (workflow, job) in [
            ("e2e-selfhosted.yml", "e2e-wsl"),
            ("nightly.yml", "e2e-wsl-nightly"),
        ] {
            let text = read_workflow(workflow);
            let block = job_block(&text, job);
            // Remove shell line-continuation backslashes after whitespace has
            // been normalized so the assertion describes the effective test.
            let block = normalized_whitespace(block).replace("\\ ", "");
            assert!(
                block.contains("proc_version=$(cat /proc/version 2>/dev/null || true)"),
                "{workflow} job {job} must read the canonical kernel-version signal"
            );
            let distro_signal = ["$", "{", "WSL_DISTRO_NAME+x", "}"].concat();
            let canonical_union = format!(
                "if [ ! -e /dev/dxg ] && [ -z \"{distro_signal}\" ] && ! printf '%s\\n' \"$proc_version\" | grep -qiE 'microsoft|wsl'; then"
            );
            assert!(
                block.contains(&canonical_union),
                "{workflow} job {job} must accept the canonical union of WSL signals"
            );
            assert!(
                !block.contains("/proc/sys/kernel/osrelease"),
                "{workflow} job {job} must not use the narrower osrelease-only WSL check"
            );
        }
    }

    /// In each pair below, the nightly lane's `runs-on` must equal its
    /// e2e-selfhosted.yml counterpart's, which must name the `devlab-dispatch`
    /// pool. Nothing else ties the two together: reverting a nightly job to its
    /// old static `native`/`wsl` labels would leave every other assertion in
    /// this file green.
    #[test]
    fn nightly_devlab_dispatch_lanes_share_the_per_pr_pool_labels() {
        let sh = read_workflow("e2e-selfhosted.yml");
        let nightly = read_workflow("nightly.yml");
        for (per_pr_job, nightly_job) in [
            ("e2e-wsl", "e2e-wsl-nightly"),
            ("e2e-gpu-strix-windows", "e2e-gpu-nightly-strix-windows"),
            // Off the PR path since the two-node PR scope, so the nightly is where
            // this lane runs on a schedule: it must not drift back to the
            // offline static `native` host.
            ("e2e-gpu-strix-ubuntu", "e2e-gpu-nightly-strix"),
        ] {
            let per_pr = runs_on_values(job_block(&sh, per_pr_job));
            let nightly_values = runs_on_values(job_block(&nightly, nightly_job));
            assert!(!per_pr.is_empty(), "{per_pr_job} declares a runs-on");
            assert!(
                per_pr.iter().any(|value| value.contains("devlab-dispatch")),
                "{per_pr_job} must actually be on the DevLab Dispatch pool, not just equal to \
                 {nightly_job}'s (equal-and-empty would pass the assertion below): {per_pr:?}"
            );
            assert_eq!(
                per_pr, nightly_values,
                "{nightly_job}'s runs-on must match {per_pr_job}'s exactly, so both \
                 target the same DevLab Dispatch pool"
            );
        }
    }

    #[test]
    fn every_nightly_strix_job_uses_the_shared_machine_tui_budget() {
        let nightly = read_workflow("nightly.yml");
        for job in [
            "e2e-gpu-nightly-strix",
            "e2e-gpu-nightly-strix-windows",
            "e2e-wsl-nightly",
        ] {
            let env = job_mapping(job_block(&nightly, job), "env");
            assert_eq!(
                env.get("E2E_TUI_TIMEOUT_SECS").map(String::as_str),
                Some("90"),
                "nightly Strix job {job} must use the shared-machine TUI wait budget"
            );
        }
    }

    /// Both self-hosted workflows that run GPU lanes, so a lane added to either is
    /// covered. `nightly-queue.yml` and `queue-run.yml` also run self-hosted but
    /// run no GPU lane; `assert_queue_workflow_holds_no_credential` covers them.
    fn self_hosted_workflows() -> [(&'static str, String); 2] {
        [
            ("e2e-selfhosted.yml", read_workflow("e2e-selfhosted.yml")),
            ("nightly.yml", read_workflow("nightly.yml")),
        ]
    }

    #[test]
    fn every_self_hosted_lane_waits_for_an_available_gpu() {
        // `e2e-gpu-nightly` shipped without one and nothing noticed: it hung to
        // the 90-minute job cap on a wedged driver instead of failing in ~90s,
        // while its own per-PR twin and every sibling failed fast. The preflight
        // is what turns "absent, wedged, or still held by a leftover serve" into
        // a named error rather than a timeout.
        //
        // Deliberately derived rather than listed, so a new lane is covered the
        // day it lands. Any lane that genuinely should not wait for a GPU needs
        // an exemption added here with the reason — which is the point: it
        // becomes a decision someone makes, not one a copy-paste makes for them.
        //
        // The step is looked up by NAME among the job's own `steps:` items, not
        // found as a substring of the job: the comments around these steps talk
        // about the preflight at length, and a comment — or another step's
        // script — that happened to carry the old `- name:` text would keep a
        // substring match satisfied after the step itself was gone. Presence
        // only: nothing here pins where in the job it runs.
        for (workflow, text) in self_hosted_workflows() {
            for (job, _) in self_hosted_e2e_jobs(&text) {
                let steps = job_steps(job_block(&text, &job))
                    .unwrap_or_else(|| panic!("{workflow} job `{job}` has no `steps:` list"));
                let Some((_, step)) = steps
                    .iter()
                    .find(|(name, _)| name.starts_with("GPU preflight"))
                else {
                    let names: Vec<&str> = steps
                        .iter()
                        .map(|(name, _)| name.as_str())
                        .filter(|name| !name.is_empty())
                        .collect();
                    panic!(
                        "{workflow} job `{job}` runs on self-hosted GPU hardware but has no \
                         step named `GPU preflight …`: on a wedged or occupied GPU it hangs \
                         to the job timeout instead of failing fast with a reason. Its named \
                         steps are: {names:?}"
                    );
                };
                assert!(
                    run_block(step).is_some_and(|body| body.iter().any(|l| !l.trim().is_empty())),
                    "{workflow} job `{job}` names a GPU preflight step but no non-empty \
                     block-scalar `run:` was found in it, so as far as this check can tell \
                     it waits for nothing. Only a block-scalar `run:` (`|`, `|-`, `>`, …) \
                     is read: a one-line `run:` script reads as missing here"
                );
            }
        }
    }

    /// Self-hosted E2E lanes that declare no usable GPU, each with the reason.
    /// Every other self-hosted lane must declare one.
    const NO_GPU_LANES: [(&str, &str); 2] = [
        (
            "e2e-wsl",
            "the WSL distro is deliberately left without ROCm's WSL driver bridge, \
             which `rocm install driver` installs under test",
        ),
        (
            "e2e-wsl-nightly",
            "the nightly twin of e2e-wsl, set up the same way",
        ),
    ];

    /// Whether a step's `run:` body invokes the E2E suite itself
    /// (`cargo xtask e2e`, not `e2e-prewarm` or `e2e-report`).
    fn runs_the_e2e_suite(step: &str) -> bool {
        run_block(step).is_some_and(|body| {
            body.iter().any(|line| {
                line.match_indices("cargo xtask e2e").any(|(at, m)| {
                    line[at + m.len()..]
                        .chars()
                        .next()
                        .is_none_or(char::is_whitespace)
                })
            })
        })
    }

    /// Every self-hosted E2E lane declares whether it has a GPU, so the harness
    /// can fail a GPU lane whose probe found none instead of passing it with
    /// every GPU scenario (`@requires-gpu` or `@requires-multi-gpu`) skipped.
    ///
    /// Derived from the workflows like the GPU-preflight check above, so a new
    /// lane is held to it the day it lands. The declaration is read from the
    /// job-level `env:` mapping: a step-level one would leave the other steps,
    /// and a reader of the job header, without it, and one on the step that
    /// runs the suite would override it there. A lane that runs the suite
    /// inside WSL must name the variable in every `WSLENV` it sets, and in one
    /// on the step that runs the suite, since `wsl.exe` passes nothing else
    /// into the guest.
    #[test]
    fn every_self_hosted_lane_declares_whether_it_has_a_gpu() {
        let name = e2e_report::EXPECT_GPU_ENV;
        let mut no_gpu_seen = Vec::new();
        for (workflow, text) in self_hosted_workflows() {
            for (job, _) in self_hosted_e2e_jobs(&text) {
                let block = job_block(&text, &job);
                let env = job_mapping(block, "env");
                let exempt = NO_GPU_LANES.iter().any(|(lane, _)| *lane == job);
                match env.get(name).map(String::as_str) {
                    Some("1") => assert!(
                        !exempt,
                        "{workflow} job `{job}` is listed in NO_GPU_LANES but declares \
                         {name}: \"1\"; drop it from the list"
                    ),
                    Some("0") => {
                        assert!(
                            exempt,
                            "{workflow} job `{job}` declares {name}: \"0\" but is not in \
                             NO_GPU_LANES; a self-hosted lane without a GPU needs its reason \
                             recorded there"
                        );
                        no_gpu_seen.push(job.clone());
                    }
                    other => panic!(
                        "{workflow} job `{job}` runs on self-hosted hardware but its job-level \
                         `env:` sets {name} to {other:?}; it must be \"1\" (a GPU lane) or \
                         \"0\" (listed in NO_GPU_LANES)"
                    ),
                }
                let why = NO_GPU_LANES
                    .iter()
                    .find(|(lane, _)| *lane == job)
                    .map_or_else(String::new, |(_, reason)| {
                        format!(" (a NO_GPU_LANES lane: {reason})")
                    });
                let names_it = |wslenv: &str| {
                    wslenv
                        .trim_matches(|c| c == '\'' || c == '"')
                        .split(':')
                        .any(|var| var.split('/').next() == Some(name))
                };
                for wslenv in block
                    .lines()
                    .filter_map(|line| line.trim().strip_prefix("$env:WSLENV = "))
                {
                    assert!(
                        names_it(wslenv),
                        "{workflow} job `{job}`{why} sets WSLENV without {name}, so the suite \
                         inside WSL reads the lane as undeclared: {wslenv}"
                    );
                }
                // The step that runs the suite is where the declaration has
                // to arrive: a step-level override there would replace the
                // job's value, and a WSL step that names it in no WSLENV of
                // its own leaves the guest without it, whatever other steps do.
                let steps = job_steps(block)
                    .unwrap_or_else(|| panic!("{workflow} job `{job}` has no `steps:` list"));
                let harness: Vec<&(String, String)> = steps
                    .iter()
                    .filter(|(_, step)| runs_the_e2e_suite(step))
                    .collect();
                assert!(
                    !harness.is_empty(),
                    "{workflow} job `{job}` has no step that runs `cargo xtask e2e`"
                );
                for (step_name, step) in harness {
                    assert!(
                        !step_env(step).contains_key(name),
                        "{workflow} job `{job}`{why}: step `{step_name}` sets {name} itself, \
                         overriding the job-level declaration"
                    );
                    if step.contains("Invoke-WslBash.ps1") {
                        assert!(
                            step.lines()
                                .filter_map(|line| line.trim().strip_prefix("$env:WSLENV = "))
                                .any(names_it),
                            "{workflow} job `{job}`{why}: step `{step_name}` runs the suite in \
                             WSL but sets no WSLENV naming {name}, so the guest reads the lane \
                             as undeclared"
                        );
                    }
                }
            }
        }
        for (lane, _) in NO_GPU_LANES {
            assert!(
                no_gpu_seen.iter().any(|seen| seen == lane),
                "NO_GPU_LANES lists `{lane}`, which no self-hosted workflow declares \
                 {name}: \"0\"; drop the stale entry"
            );
        }
        // The queue lanes run through this script, not a workflow job; every
        // queue lane is given a GPU.
        let script = std::fs::read_to_string(repo_root().join("scripts/run-e2e-lane.sh"))
            .expect("reading the lane script");
        let export = format!("export {name}=\"${{{name}-1}}\"");
        assert!(
            script.lines().any(|line| line.trim() == export),
            "scripts/run-e2e-lane.sh must declare its lanes' GPU with `{export}`"
        );
    }

    #[cfg(unix)]
    fn jq_available_or_skip(test: &str) -> bool {
        tool_available_or_skip("jq", test)
    }

    /// `false` (after a loud note) when `tool` is missing off CI; panics on CI,
    /// where a skip would read as a pass.
    #[cfg(unix)]
    pub(crate) fn tool_available_or_skip(tool: &str, test: &str) -> bool {
        let available = std::process::Command::new(tool)
            .arg("--version")
            .output()
            .is_ok_and(|out| out.status.success());
        if !available {
            assert!(
                std::env::var_os("CI").is_none(),
                "`{tool}` is not on PATH, so `{test}` cannot run; install it on this runner"
            );
            eprintln!("skipping {test}: no `{tool}` on PATH");
        }
        available
    }

    /// A job's `steps:` items as `(name, whole step)` pairs, in file order;
    /// `None` when the job has no `steps:` list. `block` is what `job_block`
    /// returns.
    ///
    /// Only the list's own items count — lines at exactly the item indent that
    /// open with `- ` — so a comment, or a `- name:` line inside some step's
    /// script, can never pass for a step. A step without a `name:` key is
    /// listed with an empty name.
    fn job_steps(block: &str) -> Option<Vec<(String, String)>> {
        let lines: Vec<&str> = block.lines().collect();
        let steps_at = lines
            .iter()
            .position(|l| strip_comment(l).trim() == "steps:")?;
        let steps_indent = indent_of(lines[steps_at]);
        let item_indent = lines[steps_at + 1..]
            .iter()
            .find(|l| !l.trim().is_empty() && !l.trim_start().starts_with('#'))
            .filter(|l| l.trim_start().starts_with("- "))
            .map(|l| indent_of(l))?;
        let mut steps = Vec::new();
        for (i, line) in lines.iter().enumerate().skip(steps_at + 1) {
            let trimmed = line.trim_start();
            if trimmed.is_empty() || trimmed.starts_with('#') {
                continue;
            }
            if indent_of(line) <= steps_indent {
                break;
            }
            if indent_of(line) != item_indent || !trimmed.starts_with("- ") {
                continue;
            }
            let step = step_block(&lines, i);
            steps.push((step_name(&step), step));
        }
        Some(steps)
    }

    /// The non-empty lines of the `key: |` block scalar in `block`, trimmed.
    fn block_scalar_lines(block: &str, key: &str) -> Vec<String> {
        let marker = format!("{key}: |");
        let mut lines = block.lines().skip_while(|line| line.trim() != marker);
        let head = lines
            .next()
            .unwrap_or_else(|| panic!("block defines `{marker}`"));
        let indent = indent_of(head);
        lines
            .take_while(|line| line.trim().is_empty() || indent_of(line) > indent)
            .map(str::trim)
            .filter(|line| !line.is_empty())
            .map(str::to_owned)
            .collect()
    }

    const REPORT_CHECK_STEP: &str = "- name: Check every lane that ran uploaded its report";

    /// The per-PR workflow's Instinct lane: the queue lane, decided by its own gate.
    const INSTINCT_LANES: &[&str] = &["e2e-gpu-queue"];

    /// A step block, found by its exact `- name:` line, including that line.
    fn named_step(block: &str, name_line: &str) -> String {
        let lines: Vec<&str> = block.lines().collect();
        let at = lines
            .iter()
            .position(|line| line.trim() == name_line)
            .unwrap_or_else(|| panic!("block has a step `{name_line}`"));
        let step_indent = indent_of(lines[at]);
        let mut step = format!("{}\n", lines[at]);
        for body in &lines[at + 1..] {
            if !body.trim().is_empty() && indent_of(body) <= step_indent {
                break;
            }
            step.push_str(body);
            step.push('\n');
        }
        step
    }

    /// The consolidated report job of each self-hosted workflow, with its
    /// missing-report check step.
    fn report_check_steps() -> Vec<(&'static str, String, &'static str, String)> {
        self_hosted_workflows()
            .into_iter()
            .map(|(workflow, text)| {
                let report_job = match workflow {
                    "e2e-selfhosted.yml" => "e2e-report",
                    "nightly.yml" => "e2e-report-nightly",
                    other => panic!("no consolidated report job known for {other}"),
                };
                let step = named_step(job_block(&text, report_job), REPORT_CHECK_STEP);
                (workflow, text, report_job, step)
            })
            .collect()
    }

    /// The report artifact(s) a lane's upload step names (`name:
    /// e2e-*-report`), comma-separated when the lane carries a `channel`
    /// axis: both the `release` and `nightly` leg must have uploaded, since
    /// either can independently die before writing its own report.
    fn uploaded_report_artifact(workflow: &str, text: &str, job: &str) -> String {
        // A lane with an `sdk_version` matrix (ROCMAI-430) uploads one artifact
        // per leg, each behind its own mutually exclusive `if:` — pair every
        // artifact name with the `if:` directly above it in the same step, then
        // pick the `current` leg to stand for the whole lane. (A channel axis,
        // unlike this `sdk_version` axis, is checked by requiring both its
        // `release` and `nightly` legs — see the doc comment above.)
        let mut last_if: Option<&str> = None;
        let mut candidates: Vec<(&str, Option<&str>)> = Vec::new();
        for line in job_block(text, job).lines() {
            let trimmed = line.trim();
            if let Some(cond) = trimmed.strip_prefix("if: ") {
                last_if = Some(cond);
            } else if let Some(name) = trimmed.strip_prefix("name: ")
                && name.starts_with("e2e-")
                && name.ends_with("-report")
            {
                candidates.push((name, last_if));
            }
        }
        let chosen = match candidates.as_slice() {
            [(name, _)] => *name,
            _ => {
                candidates
                    .iter()
                    .find(|(_, cond)| {
                        cond.is_some_and(|c| c.contains("matrix.sdk_version == 'current'"))
                    })
                    .unwrap_or_else(|| {
                        panic!(
                            "{workflow} job `{job}` should upload exactly one `e2e-*-report` \
                             artifact, or one `current`-leg one among an sdk_version matrix, \
                             found {candidates:?}"
                        )
                    })
                    .0
            }
        };
        // The report job has no `matrix` context, so a lane with a channel
        // axis is checked through each of its legs explicitly, read from the
        // lane's own `channel: [..]` list rather than assumed.
        if chosen.contains("${{ matrix.channel }}") {
            let channels = job_block(text, job)
                .lines()
                .find_map(|l| l.trim().strip_prefix("channel: ["))
                .and_then(|rest| rest.split_once(']'))
                .unwrap_or_else(|| {
                    panic!("{workflow} job `{job}` uses matrix.channel but has no `channel: [..]`")
                })
                .0;
            channels
                .split(',')
                .map(|c| chosen.replace("${{ matrix.channel }}", c.trim()))
                .collect::<Vec<_>>()
                .join(",")
        } else {
            chosen.to_string()
        }
    }

    #[test]
    fn every_lane_that_runs_is_checked_for_its_report_artifact() {
        // A lane that dies before writing report.json uploads nothing, and the
        // consolidated grid can only render reports that arrived, so the lane
        // drops out with no row and no FAIL. The lane's own job is red, but
        // nothing in the grid says which report is absent. The report job's
        // missing-report check is what names it, and it only knows a lane
        // through LANE_REPORTS.
        //
        // Derived from the lanes, like its siblings: a new lane fails here until
        // it is added to the map under the exact artifact name its upload step
        // uses — a misspelt name would flag the lane missing on every run, and
        // an absent one would leave it uncovered.
        let steps = report_check_steps();
        for (workflow, text, report_job, step) in &steps {
            let (workflow, report_job) = (*workflow, *report_job);
            let block = job_block(text, report_job);
            let mut lanes = self_hosted_e2e_jobs(text);
            // A pull request's queue gate runs on a GitHub-hosted runner, but it
            // is a lane all the same: it uploads a report, and can die without.
            lanes.extend(
                job_ids(text)
                    .into_iter()
                    .filter(|job| {
                        job_block(text, job).contains("gh workflow run queue-pr-step.yml")
                    })
                    .map(|job| (job, String::from("the queue"))),
            );
            // The gate is found by what it dispatches; a gate that stopped
            // dispatching would otherwise drop out of this check unseen.
            if workflow == "e2e-selfhosted.yml" {
                for lane in INSTINCT_LANES {
                    assert!(
                        lanes.iter().any(|(job, _)| job == lane),
                        "{workflow}: `{lane}` must be found as a lane"
                    );
                }
            }
            // The per-PR workflow's Instinct lane is decided by
            // `.github/scripts/instinct-gate.sh`, which also reads a lane that
            // skipped itself on purpose, so it is not in LANE_REPORTS (see
            // `instinct_requirement_is_met_by_the_queue_lane`).
            let gated: &[&str] = if workflow == "e2e-selfhosted.yml" {
                INSTINCT_LANES
            } else {
                &[]
            };
            let expected: Vec<String> = job_ids(text)
                .iter()
                .filter(|job| lanes.iter().any(|(lane, _)| lane == *job))
                .filter(|job| !gated.contains(&job.as_str()))
                .map(|job| format!("{job}={}", uploaded_report_artifact(workflow, text, job)))
                .collect();
            // Read from the step itself, so a LANE_REPORTS left elsewhere in the
            // job after the step is deleted cannot satisfy this.
            assert_eq!(
                block_scalar_lines(step, "LANE_REPORTS"),
                expected,
                "{workflow} `{report_job}`: LANE_REPORTS must map every self-hosted lane, \
                 in workflow order, to the artifact its upload step names"
            );
            // The nightly report job reads its lanes through `e2e-lanes-settled`
            // (see `nightly_report_reads_lanes_through_the_queue_deadline_job`),
            // not through `needs`: a lane in `needs` would hold the report for
            // as long as the lane sits queued.
            let reads_lanes_through_needs = workflow != "nightly.yml";
            if reads_lanes_through_needs {
                for (job, _) in &lanes {
                    assert!(
                        block.lines().any(|line| line.trim() == format!("- {job}")),
                        "{workflow} `{report_job}` must list `{job}` under needs, or the \
                         missing-report check cannot see whether it ran"
                    );
                }
            }
            assert!(
                block.lines().any(|line| line.trim() == "actions: read"),
                "{workflow} `{report_job}` needs `actions: read` to list the run's artifacts"
            );
            // `!cancelled()` rather than the implicit `success()`: the check has
            // to run precisely when an earlier step or a lane has failed.
            let step_lines: Vec<&str> = step.lines().map(str::trim).collect();
            let needs_env = if reads_lanes_through_needs {
                "NEEDS: ${{ toJSON(needs) }}"
            } else {
                "NEEDS: ${{ needs.e2e-lanes-settled.outputs.lane_results }}"
            };
            for required in [
                "if: ${{ !cancelled() }}",
                "GH_TOKEN: ${{ github.token }}",
                needs_env,
            ] {
                assert!(
                    step_lines.contains(&required),
                    "{workflow} `{report_job}`'s missing-report check must carry `{required}`"
                );
            }
        }
        // The script is copied into both workflows; a fix applied to one twin
        // must not silently miss the other.
        let bodies: Vec<String> = steps
            .iter()
            .map(|(_, _, _, step)| {
                dedent(&run_block(step).expect("the check step has a `run: |` block"))
                    .expect("the check step's script is not empty")
            })
            .collect();
        assert_eq!(
            bodies[0], bodies[1],
            "the missing-report check scripts in e2e-selfhosted.yml and nightly.yml have drifted"
        );
    }

    /// Plant the stub `gh` the missing-report check calls: it prints the file
    /// `$LISTING` when `lists_artifacts`, and otherwise fails the way an API
    /// outage does.
    #[cfg(unix)]
    fn write_gh_stub(stub: &std::path::Path, lists_artifacts: bool) {
        let body = if lists_artifacts {
            "#!/bin/sh\ncat \"$LISTING\"\n"
        } else {
            "#!/bin/sh\necho 'HTTP 502' >&2\nexit 1\n"
        };
        // Not `std::fs::write` plus a chmod: the stub is run straight away, which
        // races other threads' spawns (see `rocm_core::fake_executable`; its own
        // tests cover the helper, and the report-check tests run this stub).
        rocm_core::fake_executable::write_fake_executable(stub, body).expect("plant gh stub");
    }

    /// The job-level `if:` condition, flattened across folded (`>-`)
    /// continuation lines so a clause split over several lines cannot hide.
    ///
    /// Scoped to the indent-4 key, so a step-level `if:` (indent 8) can never
    /// be mistaken for the job's own gate.
    fn job_if(block: &str) -> String {
        let start = block
            .lines()
            .position(|line| indent_of(line) == 4 && line.trim_start().starts_with("if:"))
            .expect("job declares a job-level `if:`");
        let scoped = block.lines().skip(start).collect::<Vec<_>>().join("\n");
        let value = flattened_values(&scoped, "if")
            .into_iter()
            .next()
            .expect("job-level `if:` has an extractable value");
        // Drop the block-scalar indicator (`>-`, `|`, …) the folded form opens
        // with, so the condition reads the same however it was spelled.
        value
            .trim_start_matches(['>', '|', '-', '+'])
            .trim()
            .to_owned()
    }

    const E2E_VERDICT_STEP: &str = "- name: Require the required E2E tests job to have passed";

    /// The consolidated report job's verdict step, found by its exact name.
    fn e2e_verdict_step() -> String {
        let ci = read_workflow("ci.yml");
        named_step(job_block(&ci, "e2e-report"), E2E_VERDICT_STEP)
    }

    /// The job name the verdict step reads, from the step's own `env:`.
    fn e2e_verdict_required_job(step: &str) -> String {
        step.lines()
            .find_map(|line| line.trim().strip_prefix("REQUIRED_JOB:"))
            .expect("the verdict step names the job it reads in `REQUIRED_JOB`")
            .trim()
            .to_owned()
    }

    /// `E2E consolidated report` is a required merge check named after the
    /// `E2E tests` lane, so it has to be produced whenever that lane is and it
    /// has to carry the verdict of the lane's REQUIRED leg. Both halves failed
    /// silently before: a job-level `heavy` clause skipped the job on a light
    /// pull request (branch protection counts a skipped required check as
    /// satisfied), and rendering the HTML succeeded when every scenario failed.
    ///
    /// The verdict is deliberately not `needs.e2e.result`: `e2e` is a matrix
    /// over two Ubuntu images, the result aggregates both, and only the
    /// 24.04 leg (`E2E tests`) is a required check. Reading the aggregate would
    /// make the 26.04 leg block merges through this check.
    #[test]
    fn consolidated_e2e_report_cannot_be_skipped_and_carries_the_required_legs_verdict() {
        let ci = read_workflow("ci.yml");
        let lane = job_block(&ci, "e2e");
        let report = job_block(&ci, "e2e-report");
        let condition = job_if(report);

        assert!(
            !condition.contains("heavy"),
            "e2e-report's job-level `if:` is `{condition}`, which gates on the `heavy` path \
             filter: on a PR that matches no heavy path the job is SKIPPED, and branch \
             protection treats a skipped required check as satisfied, so the check silently \
             stops gating anything. Mirror the `e2e` job's condition instead and decide what \
             work happens at the step level."
        );
        assert_eq!(
            condition,
            job_if(lane),
            "e2e-report's job-level `if:` must mirror the `e2e` job's exactly, so the two are \
             produced and skipped as a pair; a clause on one side only skips a required check"
        );
        assert!(
            condition.contains("always()"),
            "e2e-report's job-level `if:` is `{condition}`, which lacks `always()`: without it \
             a failed `E2E tests` lane skips the report entirely, and those are the runs \
             worth rendering"
        );
        assert!(
            report.lines().any(|line| line.trim() == "- e2e"),
            "e2e-report must list `e2e` under needs: the verdict reads that job's conclusion \
             from the API, which is only final once the job has finished"
        );
        // Every job the condition reads must be listed under `needs:`. A
        // `needs.<job>` of a job that is not a need is not available, the
        // condition can never be true, and the job is skipped on every run,
        // which branch protection counts as satisfied.
        for referenced in condition
            .split("needs.")
            .skip(1)
            .filter_map(|rest| rest.split('.').next())
        {
            assert!(
                report
                    .lines()
                    .any(|line| line.trim() == format!("- {referenced}")),
                "e2e-report's job-level `if:` reads `needs.{referenced}`, so `{referenced}` must \
                 be listed under needs: otherwise the condition can never be true and the \
                 REQUIRED check is skipped on every run"
            );
        }
        // The exact set, not mere presence: job-level permissions replace the
        // workflow-wide set, so `contents: read` is repeated for checkout, the
        // verdict step's job listing needs `actions: read`, and nothing may be
        // added (a write scope would sit next to a job that runs repository code).
        assert_eq!(
            job_mapping(report, "permissions"),
            BTreeMap::from([
                ("actions".to_owned(), "read".to_owned()),
                ("contents".to_owned(), "read".to_owned()),
            ]),
            "e2e-report's permissions must be exactly `actions: read` (the verdict step lists \
             the run's jobs) and `contents: read` (checkout)"
        );
        assert_eq!(
            job_mapping(lane, "outputs").get("ran").map(String::as_str),
            Some("${{ steps.gate.outputs.run }}"),
            "the `e2e` job must publish its gate decision as `ran`; the report's download \
             and render steps read it"
        );

        // The verdict is the LAST step, so the report is still rendered for a
        // failing run, and it reads the required job rather than the aggregate.
        let steps: Vec<&str> = report
            .lines()
            .filter(|line| indent_of(line) == 6 && line.trim_start().starts_with("- "))
            .collect();
        assert_eq!(
            steps.last().map(|line| line.trim()),
            Some(E2E_VERDICT_STEP),
            "the verdict step must be the report job's last step"
        );
        // Every step that builds the report is gated on `ran`: when the lane's
        // gate decides not to run (a pull request touching no heavy path, a
        // `clippy` that did not succeed) it executes nothing, so an ungated
        // `cargo xtask e2e-report` (no checkout) or download would fail this
        // REQUIRED check where `E2E tests` itself passes. The condition is
        // compared EXACTLY: `always() || ran` or `ran || true` would contain the
        // gate and still run the step. The verdict step is the one that must NOT
        // be gated on it, or a lane that ran nothing could never be judged.
        let ran_gate = "needs.e2e.outputs.ran == 'true'";
        let mut blocks: Vec<Vec<&str>> = Vec::new();
        for line in report.lines().skip_while(|l| l.trim() != "steps:") {
            if indent_of(line) == 6 && line.trim_start().starts_with("- ") {
                blocks.push(Vec::new());
            }
            if let Some(block) = blocks.last_mut() {
                block.push(line);
            }
        }
        let verdict_block = blocks.pop().expect("the report job has steps");
        let step_if = |block: &[&str]| -> Option<String> {
            block.iter().find_map(|line| {
                (indent_of(line) == 8)
                    .then(|| line.trim().strip_prefix("if:").map(|v| v.trim().to_owned()))
                    .flatten()
            })
        };
        assert!(
            blocks.len() >= 5,
            "expected the checkout, toolchain, download, render and upload steps before the \
             verdict, found {}",
            blocks.len()
        );
        let gated = [ran_gate.to_owned(), format!("always() && {ran_gate}")];
        for block in &blocks {
            let condition = step_if(block);
            assert!(
                condition.as_ref().is_some_and(|c| gated.contains(c)),
                "every report-building step of e2e-report must be gated on exactly \
                 `{ran_gate}` (optionally behind `always() &&`), the `e2e` job's `ran` \
                 output: when the lane's gate decides not to run it executes nothing, so an \
                 ungated step runs without artifacts or a checkout and fails this required \
                 check. This step's `if:` is {condition:?}:\n{}",
                block.join("\n")
            );
        }
        assert!(
            step_if(&verdict_block).is_some_and(|c| !c.contains("ran")),
            "the verdict step must not be gated on `ran`: it is what judges a lane that ran \
             nothing"
        );
        let step = e2e_verdict_step();
        let step_lines: Vec<&str> = step.lines().map(str::trim).collect();
        for required in [
            "if: ${{ !cancelled() }}",
            "GH_TOKEN: ${{ github.token }}",
            "RAN: ${{ needs.e2e.outputs.ran }}",
        ] {
            assert!(
                step_lines.contains(&required),
                "the verdict step must carry `{required}`:\n{step}"
            );
        }
        assert!(
            !step.contains("needs.e2e.result"),
            "the verdict must not read `needs.e2e.result`: it aggregates the non-required \
             ubuntu-26.04 leg too, which would make that leg block merges:\n{step}"
        );

        // A failing verdict must fail the check: neither the job nor the step
        // may swallow it.
        for line in report.lines().filter(|l| !l.trim_start().starts_with('#')) {
            assert!(
                !line.contains("continue-on-error"),
                "e2e-report must not carry `continue-on-error`: it would turn a failing \
                 verdict into a pass: `{}`",
                line.trim()
            );
        }

        // The producer/consumer pair: the name the verdict looks for must be the
        // name the required 24.04 leg reports under, or the step fails closed on
        // every run (or, if loosened, reads the wrong leg). The whole expression
        // is compared, so the 26.04 arm cannot also produce the bare name: two
        // jobs would then match and the verdict would fail every run.
        let required = e2e_verdict_required_job(&step);
        let name_line = lane
            .lines()
            .find(|line| indent_of(line) == 4 && line.trim_start().starts_with("name:"))
            .expect("the `e2e` job has a name");
        assert_eq!(
            name_line.trim(),
            format!(
                "name: ${{{{ matrix.os == 'ubuntu-24.04' && '{required}' || \
                 format('{required} ({{0}})', matrix.os) }}}}"
            ),
            "REQUIRED_JOB (`{required}`) must be the bare name the `e2e` job gives its \
             ubuntu-24.04 leg and only that leg; the other leg is `{required} (<os>)`"
        );
    }

    /// Run the verdict step's real script under `bash -e`, as a `run:` step
    /// does, with a stub `gh` that records its arguments and answers each call
    /// as `outcomes` says (the last outcome repeats), and `ran` as the `e2e`
    /// job's `ran` output. An outcome is `ok` (print `listing`, exit 0), `fail`
    /// (exit 1 like an API outage) or `partial` (print `listing`, then exit 1,
    /// as `--paginate` does when a later page fails). Returns the exit code,
    /// everything the script logged, and the arguments of each `gh` call, one
    /// string per call.
    #[cfg(unix)]
    fn run_e2e_verdict_sequence(
        listing: &str,
        outcomes: &[&str],
        ran: &str,
    ) -> (i32, String, Vec<String>) {
        let dir = tempfile::tempdir().expect("temp dir");
        let script = dir.path().join("verdict.sh");
        let calls = dir.path().join("calls");
        let listing_path = dir.path().join("jobs.json");
        let step = e2e_verdict_step();
        std::fs::write(
            &script,
            dedent(&run_block(&step).expect("the verdict step has a `run: |` block"))
                .expect("the verdict step's script is not empty"),
        )
        .expect("write script");
        std::fs::write(&listing_path, listing).expect("write listing");
        // The nth call reads the nth word of OUTCOMES, or the last one.
        let body = "#!/bin/sh\n\
            echo \"$*\" >> \"$CALLS\"\n\
            n=$(wc -l < \"$CALLS\" | tr -d ' ')\n\
            outcome=$(printf '%s\\n' $OUTCOMES | sed -n \"${n}p\")\n\
            [ -n \"$outcome\" ] || outcome=$(printf '%s\\n' $OUTCOMES | tail -n 1)\n\
            case \"$outcome\" in\n\
              ok) cat \"$LISTING\" ;;\n\
              partial) cat \"$LISTING\"; echo 'HTTP 502' >&2; exit 1 ;;\n\
              *) echo 'HTTP 502' >&2; exit 1 ;;\n\
            esac\n";
        rocm_core::fake_executable::write_fake_executable(&dir.path().join("gh"), body)
            .expect("plant gh stub");

        let path = format!(
            "{}:{}",
            dir.path().display(),
            std::env::var("PATH").unwrap_or_default()
        );
        let out = std::process::Command::new("bash")
            .arg("-e")
            .arg(&script)
            .env("PATH", path)
            .env("CALLS", &calls)
            .env("LISTING", &listing_path)
            .env("OUTCOMES", outcomes.join(" "))
            .env("REQUIRED_JOB", e2e_verdict_required_job(&step))
            .env("RAN", ran)
            .env("RETRY_DELAY_SECS", "0")
            .env("GITHUB_REPOSITORY", "owner/repo")
            .env("GITHUB_RUN_ID", "1")
            .output()
            .expect("running the verdict script");
        let mut log = String::from_utf8_lossy(&out.stdout).into_owned();
        log.push_str(&String::from_utf8_lossy(&out.stderr));
        let made = std::fs::read_to_string(&calls)
            .map(|text| text.lines().map(str::to_owned).collect())
            .unwrap_or_default();
        (
            out.status
                .code()
                .expect("verdict exited with a status code"),
            log,
            made,
        )
    }

    /// As [`run_e2e_verdict_sequence`] for the two steady cases: every call
    /// prints `listing`, or (when it is `None`) every call fails.
    #[cfg(unix)]
    fn run_e2e_verdict(listing: Option<&str>, ran: &str) -> (i32, String, Vec<String>) {
        match listing {
            Some(text) => run_e2e_verdict_sequence(text, &["ok"], ran),
            None => run_e2e_verdict_sequence("", &["fail"], ran),
        }
    }

    /// One page of the run's job list, as `gh api` prints it.
    #[cfg(unix)]
    fn jobs_page(jobs: &[(&str, Option<&str>)]) -> String {
        let jobs: Vec<serde_json::Value> = jobs
            .iter()
            .map(|(name, conclusion)| serde_json::json!({ "name": name, "conclusion": conclusion }))
            .collect();
        serde_json::json!({ "total_count": jobs.len(), "jobs": jobs }).to_string()
    }

    #[test]
    #[cfg(unix)]
    fn e2e_verdict_follows_the_required_leg_and_fails_closed() {
        // The contract test above pins the step's inputs; this runs its logic,
        // so a verdict that never fails (or always does) cannot pass for one.
        if !jq_available_or_skip("e2e_verdict_follows_the_required_leg_and_fails_closed") {
            return;
        }
        let step = e2e_verdict_step();
        let required = e2e_verdict_required_job(&step);
        let other_leg = format!("{required} (ubuntu-26.04)");
        let other = other_leg.as_str();

        // Every verdict states its reason, so a pass and a failure cannot be
        // told apart by the exit code alone.
        let verdict = |listing: Option<&str>, code: i32, said: &str| {
            let (got, log, _) = run_e2e_verdict(listing, "true");
            assert_eq!(got, code, "wanted exit {code} saying `{said}`; got:\n{log}");
            assert!(log.contains(said), "wanted `{said}` in:\n{log}");
        };

        // The required leg decides, whatever the other leg did.
        verdict(
            Some(&jobs_page(&[
                (&required, Some("success")),
                (other, Some("success")),
            ])),
            0,
            "concluded success",
        );
        verdict(
            Some(&jobs_page(&[
                (&required, Some("success")),
                (other, Some("failure")),
            ])),
            0,
            "concluded success",
        );
        verdict(
            Some(&jobs_page(&[
                (&required, Some("failure")),
                (other, Some("success")),
            ])),
            1,
            "concluded 'failure'",
        );
        // Anything but a success is a failure, including a job that has not
        // concluded or never ran.
        for conclusion in [Some("cancelled"), Some("skipped"), Some("timed_out"), None] {
            let shown = conclusion.unwrap_or("none");
            verdict(
                Some(&jobs_page(&[(&required, conclusion)])),
                1,
                &format!("concluded '{shown}'"),
            );
        }
        // The job list is paginated: `gh api --paginate` prints one document per
        // page, and the required job can be on any of them.
        let paged = format!(
            "{}\n{}",
            jobs_page(&[("build-and-test", Some("success"))]),
            jobs_page(&[(&required, Some("success"))])
        );
        verdict(Some(&paged), 0, "concluded success");
        let paged_failure = format!(
            "{}\n{}",
            jobs_page(&[("build-and-test", Some("success"))]),
            jobs_page(&[(&required, Some("failure"))])
        );
        verdict(Some(&paged_failure), 1, "concluded 'failure'");

        // Fail CLOSED where no verdict can be established.
        verdict(
            Some(&jobs_page(&[
                (other, Some("success")),
                ("clippy", Some("success")),
            ])),
            1,
            "expected exactly one job named",
        );
        verdict(
            Some(&jobs_page(&[
                (&required, Some("success")),
                (&required, Some("success")),
            ])),
            1,
            "expected exactly one job named",
        );
        verdict(Some(&jobs_page(&[])), 1, "expected exactly one job named");
        verdict(
            Some("<html>not json</html>"),
            1,
            "could not read this run's job list",
        );
        verdict(None, 1, "could not list this run's jobs");
        // An outage is retried before it is believed, and the retries are
        // bounded.
        let listing_call = "api --paginate \
            repos/owner/repo/actions/runs/1/jobs?filter=latest&per_page=100";
        let (_, _, calls) = run_e2e_verdict(None, "true");
        assert_eq!(
            calls, [listing_call; 3],
            "a failing job listing is tried three times, no more"
        );
        // The request itself is pinned: `--paginate` (the required job can be on
        // any page), `filter=latest` (a re-run's latest attempt, not an earlier
        // one) and this run's id.
        let (_, _, calls) =
            run_e2e_verdict(Some(&jobs_page(&[(&required, Some("success"))])), "true");
        assert_eq!(
            calls,
            [listing_call],
            "a job listing that works is read once, with the paginated latest-attempt request"
        );

        // Recovery: an outage that clears is believed once it has cleared, and a
        // listing that failed part-way is never read as a complete one.
        let good = jobs_page(&[(&required, Some("success"))]);
        for outcomes in [
            &["fail", "fail", "ok"][..],
            &["fail", "ok"][..],
            &["partial", "ok"][..],
        ] {
            let (code, log, calls) = run_e2e_verdict_sequence(&good, outcomes, "true");
            assert_eq!(code, 0, "outcomes {outcomes:?} must recover:\n{log}");
            assert_eq!(
                calls.len(),
                outcomes.len(),
                "outcomes {outcomes:?}: the first success ends the retries, it is neither \
                 discarded nor followed by another call"
            );
        }
        // A success is final: a failing call after it is never made, so it
        // cannot undo the verdict (this is what the `break` is for).
        let (code, log, calls) = run_e2e_verdict_sequence(&good, &["fail", "ok", "fail"], "true");
        assert_eq!(code, 0, "{log}");
        assert_eq!(calls.len(), 2, "the retries stop at the first success");
        // `--paginate` prints the pages it has read and then exits non-zero when
        // a later page fails. That output must not survive as the job list: here
        // it would even read as a passing verdict.
        let (code, log, calls) = run_e2e_verdict_sequence(&good, &["partial"], "true");
        assert_eq!(
            code, 1,
            "a listing that failed part-way is not a listing:\n{log}"
        );
        assert_eq!(calls.len(), 3);
        assert!(
            log.contains("could not list this run's jobs") && !log.contains("concluded"),
            "{log}"
        );

        // A lane that ran nothing: `E2E tests` concluded success without
        // executing a scenario (its gate decided not to run), so the verdict
        // reports success and says no scenario ran. The `e2e` job's `ran` output
        // is `true` or `false` in production, so `false` is the no-op value.
        let (code, log, _) =
            run_e2e_verdict(Some(&jobs_page(&[(&required, Some("success"))])), "false");
        assert_eq!(code, 0, "{log}");
        assert!(
            log.contains("without running any scenario"),
            "a verdict over a no-op lane must say no scenario ran:\n{log}"
        );
        let (code, log, _) =
            run_e2e_verdict(Some(&jobs_page(&[(&required, Some("success"))])), "true");
        assert_eq!(code, 0, "{log}");
        assert!(
            !log.contains("without running any scenario"),
            "a lane that ran its scenarios must not be reported as a no-op:\n{log}"
        );
    }

    /// Run a report job's missing-report check script under `bash -e`, as a
    /// `run:` step does, with a stub `gh` that lists `uploaded` (or fails when
    /// `uploaded` is `None`) and a `needs` context of `results`.
    #[cfg(unix)]
    fn run_report_check(
        step: &str,
        results: &[(&str, &str)],
        uploaded: Option<&[&str]>,
    ) -> (i32, String, String) {
        let dir = tempfile::tempdir().expect("temp dir");
        let script = dir.path().join("check.sh");
        let listing = dir.path().join("artifacts.txt");
        let summary = dir.path().join("summary.md");
        let stub = dir.path().join("gh");
        std::fs::write(
            &script,
            dedent(&run_block(step).expect("the check step has a `run: |` block"))
                .expect("the check step's script is not empty"),
        )
        .expect("write script");
        std::fs::write(&summary, "").expect("write summary");
        if let Some(names) = uploaded {
            std::fs::write(&listing, names.join("\n") + "\n").expect("write listing");
        }
        write_gh_stub(&stub, uploaded.is_some());

        let needs: serde_json::Map<String, serde_json::Value> = results
            .iter()
            .map(|(job, result)| ((*job).to_owned(), serde_json::json!({ "result": result })))
            .collect();
        let path = format!(
            "{}:{}",
            dir.path().display(),
            std::env::var("PATH").unwrap_or_default()
        );
        let out = std::process::Command::new("bash")
            .arg("-e")
            .arg(&script)
            .env("PATH", path)
            .env("LISTING", &listing)
            .env("NEEDS", serde_json::Value::Object(needs).to_string())
            // A `|` block scalar ends in a newline, as GitHub passes it, so the
            // script's read loop sees a trailing empty line it must skip.
            .env(
                "LANE_REPORTS",
                block_scalar_lines(step, "LANE_REPORTS").join("\n") + "\n",
            )
            .env("GITHUB_REPOSITORY", "owner/repo")
            .env("GITHUB_RUN_ID", "1")
            .env("GITHUB_STEP_SUMMARY", &summary)
            .output()
            .expect("running the check script");
        let mut log = String::from_utf8_lossy(&out.stdout).into_owned();
        log.push_str(&String::from_utf8_lossy(&out.stderr));
        (
            out.status.code().expect("check exited with a status code"),
            log,
            std::fs::read_to_string(&summary).expect("read summary"),
        )
    }

    #[test]
    #[cfg(unix)]
    fn missing_report_check_flags_only_lanes_that_ran_without_a_report() {
        // The contract test above pins the check's inputs; this runs its logic,
        // so a check that never fails (or always does) cannot pass for one.
        if !jq_available_or_skip("missing_report_check_flags_only_lanes_that_ran_without_a_report")
        {
            return;
        }
        let (.., step) = report_check_steps()
            .into_iter()
            .find(|(workflow, ..)| *workflow == "e2e-selfhosted.yml")
            .expect("the per-PR workflow has a report check");
        let lanes: Vec<(String, String)> = block_scalar_lines(&step, "LANE_REPORTS")
            .iter()
            .map(|line| {
                let (job, artifact) = line.split_once('=').expect("`job=artifact`");
                (job.to_owned(), artifact.to_owned())
            })
            .collect();
        let jobs: Vec<&str> = lanes.iter().map(|(job, _)| job.as_str()).collect();
        // A channel-axis lane's value is comma-joined (its `release` and
        // `nightly` legs); flatten to the individual artifact names the real
        // upload steps would produce, matching what `gh api` would list.
        let every_artifact: Vec<&str> = lanes.iter().flat_map(|(_, a)| a.split(',')).collect();
        // A lane with one artifact: the channel-axis lanes list two, and removing
        // one of them is a different case from the lane uploading nothing.
        let (victim, victim_artifact) = lanes
            .iter()
            .find(|(_, artifact)| !artifact.contains(','))
            .map(|(job, artifact)| (job, artifact))
            .expect("a lane with a single report artifact");
        let victim_at = lanes.iter().position(|(job, _)| job == victim).unwrap();
        let all = |result: &'static str| -> Vec<(&str, &str)> {
            jobs.iter().map(|job| (*job, result)).collect()
        };
        let without_victim: Vec<&str> = every_artifact
            .iter()
            .copied()
            .filter(|a| a != victim_artifact)
            .collect();
        let mut with_changes = all("success");
        with_changes.push(("changes", "success"));

        let (code, log, summary) = run_report_check(&step, &with_changes, Some(&every_artifact));
        assert_eq!(
            code, 0,
            "every lane reported, so nothing is missing:\n{log}"
        );
        assert!(
            summary.is_empty(),
            "nothing missing, nothing summarised: {summary}"
        );

        let mut failed = all("success");
        failed[victim_at].1 = "failure";
        let (code, log, summary) = run_report_check(&step, &failed, Some(&without_victim));
        assert_eq!(
            code, 1,
            "a lane that ran and uploaded nothing must fail:\n{log}"
        );
        assert!(
            log.contains(&format!("::error::lane {victim} ran")) && log.contains(victim_artifact),
            "the annotation must name the lane and its artifact:\n{log}"
        );
        assert!(
            summary.contains(victim.as_str()),
            "the summary must name the lane: {summary}"
        );

        // The `needs` result does not say which leg failed to upload, and a
        // masked lane (which `e2e_lanes_do_not_mask_failures_with_continue_on_error`
        // forbids) would read `success`; the missing artifact alone has to be
        // enough.
        let (code, log, _) = run_report_check(&step, &all("success"), Some(&without_victim));
        assert_eq!(
            code, 1,
            "a missing report fails whatever the needs result:\n{log}"
        );

        let mut skipped = all("success");
        skipped[victim_at].1 = "skipped";
        let (code, log, _) = run_report_check(&step, &skipped, Some(&without_victim));
        assert_eq!(
            code, 0,
            "a skipped lane uploads nothing and is not missing:\n{log}"
        );

        // A single-platform dispatch skips most lanes. Skipping one must move
        // on to the next lane, not stop checking: skip a middle lane while the
        // last one is missing.
        assert!(
            lanes.len() >= 3,
            "these cases need a first, middle and last lane"
        );
        let (middle_artifact, (last, last_artifact)) = (&lanes[1].1, lanes.last().unwrap());
        let mut skip_middle = all("success");
        skip_middle[1].1 = "skipped";
        // A lane's value may be comma-joined (channel legs), so match each name.
        let belongs_to = |lane_artifacts: &str, a: &str| lane_artifacts.split(',').any(|m| m == a);
        let after_skip: Vec<&str> = every_artifact
            .iter()
            .copied()
            .filter(|a| !belongs_to(middle_artifact, a) && !belongs_to(last_artifact, a))
            .collect();
        let (code, log, _) = run_report_check(&step, &skip_middle, Some(&after_skip));
        assert_eq!(
            code, 1,
            "lanes after a skipped one must still be checked:\n{log}"
        );
        assert!(
            log.contains(&format!("::error::lane {last} ran")),
            "the missing lane after the skipped one must be named:\n{log}"
        );

        // Every missing lane is reported, not just the first one found.
        let two_missing: Vec<&str> = without_victim
            .iter()
            .copied()
            .filter(|a| !belongs_to(last_artifact, a))
            .collect();
        let (code, log, summary) = run_report_check(&step, &all("success"), Some(&two_missing));
        assert_eq!(code, 1, "two lanes missing must fail:\n{log}");
        for lane in [victim, last] {
            assert!(
                log.contains(&format!("::error::lane {lane} ran"))
                    && summary.contains(lane.as_str()),
                "every missing lane must be named, including `{lane}`:\n{log}\n{summary}"
            );
        }

        // A channel-axis lane's legs are checked independently: missing any one
        // of them must still fail, naming only that leg, not the lane's other
        // (present) ones. Each leg takes a turn as the missing one, so a loop
        // that silently stops checking one of them is caught.
        let (channel_job, channel_artifacts) = lanes
            .iter()
            .find(|(_, a)| a.contains(','))
            .expect("e2e-selfhosted.yml has a channel-matrixed lane");
        let legs: Vec<&str> = channel_artifacts.split(',').collect();
        for missing_leg in &legs {
            let one_leg_missing: Vec<&str> = every_artifact
                .iter()
                .copied()
                .filter(|a| a != missing_leg)
                .collect();
            let (code, log, _) = run_report_check(&step, &all("success"), Some(&one_leg_missing));
            assert_eq!(
                code, 1,
                "a channel lane missing `{missing_leg}` must still fail:\n{log}"
            );
            assert!(
                log.contains(&format!("::error::lane {channel_job} ran"))
                    && log.contains(&format!("uploaded no {missing_leg}")),
                "the annotation must name the missing leg `{missing_leg}`:\n{log}"
            );
            for present_leg in legs.iter().filter(|l| *l != missing_leg) {
                assert!(
                    !log.contains(&format!("uploaded no {present_leg}")),
                    "the present leg `{present_leg}` must not be flagged as missing:\n{log}"
                );
            }
        }

        // A lane absent from `needs` has no result to say it was skipped, so
        // it is checked rather than waved through.
        let mut victim_not_in_needs = all("success");
        victim_not_in_needs.remove(victim_at);
        let (code, log, _) = run_report_check(&step, &victim_not_in_needs, Some(&without_victim));
        assert_eq!(
            code, 1,
            "a lane missing from `needs` must not pass unchecked:\n{log}"
        );
        assert!(
            log.contains("needs result: absent"),
            "the annotation must show the lane had no `needs` entry:\n{log}"
        );

        // `cancelled` is what a lane cut off by its timeout reports: it is
        // checked like any lane that ran, and passes only if it still uploaded.
        let mut timed_out = all("success");
        timed_out[victim_at].1 = "cancelled";
        let (code, log, _) = run_report_check(&step, &timed_out, Some(&without_victim));
        assert_eq!(
            code, 1,
            "a timed-out lane that uploaded nothing is missing:\n{log}"
        );
        let (code, log, _) = run_report_check(&step, &timed_out, Some(&every_artifact));
        assert_eq!(
            code, 0,
            "a timed-out lane that still uploaded is not missing:\n{log}"
        );

        let mut near_miss = without_victim.clone();
        let stale = format!("{victim_artifact}-old");
        near_miss.push(&stale);
        let (code, log, _) = run_report_check(&step, &all("success"), Some(&near_miss));
        assert_eq!(
            code, 1,
            "only the exact artifact name satisfies the check:\n{log}"
        );

        let (code, log, _) = run_report_check(&step, &all("success"), None);
        assert_eq!(code, 1, "an unlistable run must not pass unchecked:\n{log}");
        assert!(
            log.contains("could not list this run's artifacts"),
            "an API failure must say so rather than fail silently:\n{log}"
        );
    }

    /// A job's `needs:` entries, in any of the three YAML spellings the workflows
    /// use: a block list (`needs:` then `- item` lines), a flow list
    /// (`needs: [a, b]`) and a scalar (`needs: a`). A spelling this misses reads
    /// as "needs nothing", which would let a guard over `needs` pass for the job
    /// it was meant to check.
    fn job_needs(block: &str) -> Vec<String> {
        let mut lines = block.lines();
        while let Some(line) = lines.next() {
            let Some(rest) = line.strip_prefix("    needs:") else {
                continue;
            };
            let rest = strip_comment(rest).trim();
            if !rest.is_empty() {
                return flattened_list_items(rest);
            }
            return lines
                .take_while(|line| line.starts_with("      - "))
                .map(|line| {
                    strip_comment(line)
                        .trim_start_matches([' ', '-'])
                        .trim()
                        .to_owned()
                })
                .collect();
        }
        Vec::new()
    }

    #[test]
    fn job_needs_reads_every_spelling_of_needs() {
        let block = |needs: &str| format!("    name: x\n    runs-on: y\n{needs}    if: z\n");
        assert_eq!(job_needs(&block("    needs: a\n")), ["a"]);
        assert_eq!(job_needs(&block("    needs: a # why\n")), ["a"]);
        assert_eq!(job_needs(&block("    needs: [a, b]\n")), ["a", "b"]);
        assert_eq!(
            job_needs(&block("    needs:\n      - a\n      - b # why\n")),
            ["a", "b"]
        );
        assert!(job_needs(&block("")).is_empty());
        // The scalar spelling is real: three nightly jobs use it, and the
        // lane-wait guard reads them through this helper.
        let nightly = read_workflow("nightly.yml");
        assert_eq!(
            job_needs(job_block(&nightly, "windows-nightly")),
            ["nightly"],
            "a scalar `needs:` must be read, or the guard over lane dependencies skips the job"
        );
        assert_eq!(
            job_needs(job_block(&nightly, "publish-nightly")),
            ["nightly", "windows-nightly", "stage-nightly"]
        );
    }

    /// A step env value, e.g. `QUEUE_DEADLINE_MINUTES: "120"`, as the bare value.
    fn env_value(block: &str, key: &str) -> String {
        let prefix = format!("{key}:");
        block
            .lines()
            .find_map(|line| line.trim().strip_prefix(&prefix))
            .unwrap_or_else(|| panic!("block sets `{key}`"))
            .trim()
            .trim_matches('"')
            .to_owned()
    }

    const INSTINCT_GATE_STEP: &str = "- name: Check the Instinct GPU requirement (queue lane)";

    #[test]
    fn instinct_requirement_is_met_by_the_queue_lane() {
        // A pull request's Instinct GPU requirement is its queue lane, the only
        // Instinct lane: there is no self-hosted MI300X lane to wait for, settle or cancel.
        let sh = read_workflow("e2e-selfhosted.yml");
        let report = job_block(&sh, "e2e-report");
        let needs = job_needs(report);
        assert!(
            needs.contains(&"e2e-gpu-queue".to_owned()),
            "`e2e-report` must need `e2e-gpu-queue`"
        );
        for retired in ["e2e-gpu", "e2e-gpu-settled", "cancel-stale-run"] {
            assert!(
                !job_ids(&sh).contains(&retired.to_owned()),
                "the self-hosted MI300X lane is retired: `{retired}` must not come back"
            );
        }
        assert!(
            !runs_on_values(&sh).iter().any(|v| v.contains("mi300x")),
            "no job targets the retired `mi300x` runners"
        );
        assert!(
            !runs_on_values(&read_workflow("nightly.yml"))
                .iter()
                .any(|v| v.contains("mi300x")),
            "no nightly job targets the retired `mi300x` runners"
        );

        // The gate step reads the lane and runs even when it failed.
        let step = named_step(report, INSTINCT_GATE_STEP);
        let lines: Vec<&str> = step.lines().map(str::trim).collect();
        for required in [
            "if: ${{ !cancelled() }}",
            "QUEUE_RESULT: ${{ needs.e2e-gpu-queue.result }}",
            "QUEUE_SKIPPED: ${{ needs.e2e-gpu-queue.outputs.skipped }}",
            "QUEUE_MODEL: ${{ needs.e2e-gpu-queue.outputs.model }}",
            "QUEUE_GFX: ${{ needs.e2e-gpu-queue.outputs.gfx }}",
            "bash .github/scripts/instinct-gate.sh",
            "export ARTIFACTS",
            "GH_TOKEN: ${{ github.token }}",
        ] {
            assert!(
                lines.contains(&required),
                "the Instinct gate step must carry `{required}`:\n{step}"
            );
        }
        // A failed artifact listing fails the check, rather than reading as a run
        // with no artifacts, and the listing follows every page.
        for required in ["--paginate \\", "exit 1"] {
            assert!(
                step.contains(required),
                "the Instinct gate step must carry `{required}`:\n{step}"
            );
        }
        // The artifact name is the lane's own upload step's.
        assert_eq!(
            env_value(&step, "QUEUE_ARTIFACT"),
            uploaded_report_artifact("e2e-selfhosted.yml", &sh, "e2e-gpu-queue")
        );
        // Required only of a pull request the queue lane takes: the pull request
        // half of its own `if`.
        let required = env_value(&step, "INSTINCT_REQUIRED");
        for part in [
            "github.event_name == 'pull_request'",
            "needs.changes.outputs.serve == 'true'",
            "github.event.pull_request.head.repo.full_name == github.repository",
            "github.actor != 'dependabot[bot]'",
        ] {
            assert!(
                required.contains(part) && job_block(&sh, "e2e-gpu-queue").contains(part),
                "INSTINCT_REQUIRED must mirror the queue lane's `if`; missing `{part}`"
            );
        }
        assert_eq!(
            required,
            "${{ github.event_name == 'pull_request' && needs.changes.outputs.serve == 'true' \
             && github.event.pull_request.head.repo.full_name == github.repository \
             && github.actor != 'dependabot[bot]' }}",
            "INSTINCT_REQUIRED must hold the queue lane's pull request conditions, joined by `&&`"
        );
    }

    /// Run `instinct-gate.sh` on an MI325X (gfx942) and return its exit code, log
    /// and step summary. `queue` is the lane's `result`, or `success+skipped` for
    /// a lane that skipped itself on purpose; `uploaded` names the artifacts the
    /// run holds.
    #[cfg(unix)]
    fn run_instinct_gate(required: bool, queue: &str, uploaded: &[&str]) -> (i32, String, String) {
        run_instinct_gate_on(required, queue, uploaded, "mi325x", "gfx942")
    }

    /// `run_instinct_gate` for the GPU `model` and `gfx` target the lane recorded.
    #[cfg(unix)]
    fn run_instinct_gate_on(
        required: bool,
        queue: &str,
        uploaded: &[&str],
        model: &str,
        gfx: &str,
    ) -> (i32, String, String) {
        let dir = tempfile::tempdir().expect("temp dir");
        let summary = dir.path().join("summary.md");
        std::fs::write(&summary, "").expect("write summary");
        let (queue, queue_skipped) = queue.split_once('+').unwrap_or((queue, ""));
        let out = std::process::Command::new("bash")
            .arg(repo_root().join(".github/scripts/instinct-gate.sh"))
            .env("INSTINCT_REQUIRED", required.to_string())
            .env("QUEUE_MODEL", model)
            .env("QUEUE_GFX", gfx)
            .env("QUEUE_RESULT", queue)
            .env(
                "QUEUE_SKIPPED",
                if queue_skipped.is_empty() { "" } else { "true" },
            )
            .env("QUEUE_ARTIFACT", "e2e-gpu-report")
            .env("ARTIFACTS", uploaded.join("\n") + "\n")
            .env("GITHUB_STEP_SUMMARY", &summary)
            .output()
            .expect("running the Instinct gate");
        let mut log = String::from_utf8_lossy(&out.stdout).into_owned();
        log.push_str(&String::from_utf8_lossy(&out.stderr));
        (
            out.status
                .code()
                .expect("the gate exited with a status code"),
            log,
            std::fs::read_to_string(&summary).expect("read summary"),
        )
    }

    #[test]
    #[cfg(unix)]
    fn instinct_gate_passes_only_on_a_queue_lane_with_a_report() {
        const Q: &str = "e2e-gpu-report";
        // (queue, artifacts, expected exit, why)
        let cases: &[(&str, &[&str], i32, &str)] = &[
            ("success", &[Q], 0, "the queue lane passed with a report"),
            // A skipped lane, or one with no exported report, is never a pass.
            ("skipped", &[], 1, "the queue lane was skipped"),
            ("success+skipped", &[], 1, "the queue lane skipped itself"),
            (
                "success+skipped",
                &[Q],
                1,
                "the queue lane skipped itself, stray report is no pass",
            ),
            ("success", &[], 1, "the queue lane exported no report"),
            ("cancelled", &[], 1, "the queue lane was cancelled"),
            ("", &[], 1, "the queue lane is not in the run"),
            ("failure", &[Q], 1, "the queue lane ran and failed"),
            (
                "timed_out",
                &[Q],
                1,
                "the queue lane timed out while running",
            ),
            (
                "something-new",
                &[Q],
                1,
                "an unknown result is not read as absent",
            ),
            (
                "success",
                &["x-e2e-gpu-report"],
                1,
                "a substring is not the artifact",
            ),
        ];
        for (queue, uploaded, want, why) in cases {
            let (code, log, summary) = run_instinct_gate(true, queue, uploaded);
            assert_eq!(code, *want, "{why} (required):\n{log}");
            let mark = if *want == 0 {
                ":white_check_mark:"
            } else {
                ":x:"
            };
            assert!(
                summary.contains(&format!("Instinct GPU: {mark}")),
                "{why}: the verdict mark is said in the summary: {summary}"
            );
            // The reason the log and summary give is the true one: a lane that ran
            // and failed (a result nobody reasoned about included) is not told to
            // re-run as if it had not run, and a lane that proved nothing is not
            // said to have failed.
            let reason = if *want == 0 {
                "the queue lane passed with a report"
            } else if matches!(*queue, "failure" | "timed_out" | "something-new") {
                "the queue lane ran and failed"
            } else {
                "the queue lane produced no passing report"
            };
            assert!(
                log.contains(reason) && summary.contains(reason),
                "{why}: the reason must be `{reason}`:\n{log}\n{summary}"
            );
            assert_eq!(
                summary.contains("a skipped lane is never a pass"),
                matches!(*queue, "skipped" | "success+skipped" | "cancelled" | ""),
                "{why}: the re-run advice belongs to a lane that did not run:\n{summary}"
            );
        }
        // `::error::` is emitted when the requirement is not met, and the summary
        // says a skipped lane is never a pass.
        let (code, log, summary) = run_instinct_gate(true, "skipped", &[]);
        assert_eq!(code, 1);
        assert!(
            log.contains("::error::Instinct GPU requirement not met"),
            "{log}"
        );
        assert!(
            summary.contains("a skipped lane is never a pass"),
            "{summary}"
        );
    }

    #[test]
    #[cfg(unix)]
    fn instinct_gate_accepts_a_green_report_from_any_instinct_gpu_and_names_it() {
        const Q: &str = "e2e-gpu-report";
        // Every Instinct target the queue's GPUs carry passes, and the gate says
        // which model and gfx target it got, in its log and its summary.
        for (model, gfx) in [
            ("mi325x", "gfx942"),
            ("mi300x", "gfx942"),
            ("mi350x", "gfx950"),
            ("mi355x", "gfx950"),
            ("mi350p", "gfx950"),
            ("mi250x", "gfx90a"),
            ("mi250", "gfx90a"),
            ("mi210", "gfx90a"),
            ("mi300a", "gfx942"),
            ("mi100", "gfx908"),
        ] {
            let (code, log, summary) = run_instinct_gate_on(true, "success", &[Q], model, gfx);
            assert_eq!(code, 0, "{model} ({gfx}) must pass:\n{log}");
            let gpu = format!("{model} ({gfx})");
            assert!(
                log.contains(&gpu) && summary.contains(&gpu),
                "{model}: the log and summary must name the GPU `{gpu}`:\n{log}\n{summary}"
            );
            assert!(
                summary.contains(&format!("GPU model: `{model}` · gfx target: `{gfx}`")),
                "{model}: the summary must carry the model and gfx target:\n{summary}"
            );
            assert!(
                !log.contains("gfx942 requirement") && !summary.contains("MI325X"),
                "nothing may claim gfx942 or an MI325X for {gpu}:\n{log}\n{summary}"
            );
        }
        // A green report from a GPU that is not an Instinct one, or whose target
        // the report did not say, is not what is required.
        for (model, gfx) in [
            ("w7900", "gfx1100"),
            ("strix", "gfx1151"),
            ("mi325x", "unknown"),
            ("mi325x", ""),
            // A TheRock family name, not a target the probe writes.
            ("mi350x", "gfx950-dcgpu"),
            // The gfx target is the lane's own report's, which the pull request's
            // code writes: it decides nothing alone. A model the queue does not
            // carry as an Instinct one fails whatever its report says...
            ("w7900", "gfx942"),
            ("strix", "gfx950"),
            // ...and a report that names another Instinct target than the one the
            // queue's model has disagrees with the queue.
            ("mi325x", "gfx950"),
            ("mi350x", "gfx942"),
            ("mi325x", "gfx1100"),
            ("unknown", "unknown"),
        ] {
            let (code, log, summary) = run_instinct_gate_on(true, "success", &[Q], model, gfx);
            assert_eq!(code, 1, "{model} ({gfx}) must not pass:\n{log}");
            assert!(
                log.contains("::error::Instinct GPU requirement not met")
                    && summary.contains("Instinct GPU: :x:"),
                "{model} ({gfx}): a refusal is an error and a red summary:\n{log}\n{summary}"
            );
        }
        // A report with no readable target says so, rather than naming a target
        // it does not have; an unknown model says where to add it.
        let (_, log, _) = run_instinct_gate_on(true, "success", &[Q], "mi325x", "unknown");
        assert!(log.contains("names no gfx target"), "{log}");
        let (_, log, _) = run_instinct_gate_on(true, "success", &[Q], "mi999x", "gfx942");
        assert!(log.contains("instinct_target"), "{log}");
        // A lane that ran and failed names the GPU it failed on.
        let (code, log, summary) = run_instinct_gate_on(true, "failure", &[Q], "mi355x", "gfx950");
        assert_eq!(code, 1, "{log}");
        assert!(
            log.contains("the queue lane ran and failed on mi355x (gfx950)")
                && summary.contains("GPU model: `mi355x` · gfx target: `gfx950`"),
            "{log}\n{summary}"
        );
        // Not required (a push, a dispatch): the gate does not judge the target.
        let (code, log, _) = run_instinct_gate_on(false, "success", &[Q], "w7900", "gfx1100");
        assert_eq!(code, 0, "{log}");
        // Odd text from the queue side is read as unknown, never printed as is,
        // and a model that is unknown is not an Instinct one.
        let (code, log, summary) =
            run_instinct_gate_on(true, "success", &[Q], "MI325X`; echo hi", "gfx942");
        assert_eq!(code, 1, "{log}");
        assert!(
            summary.contains("GPU model: `unknown`") && !summary.contains("echo hi"),
            "{summary}"
        );
    }

    #[test]
    fn the_queue_lane_is_not_named_for_one_gpu_and_hands_its_model_to_the_gate() {
        let sh = read_workflow("e2e-selfhosted.yml");
        let lane = job_block(&sh, "e2e-gpu-queue");
        assert!(
            lane.contains("name: E2E tests (Instinct, queue)"),
            "the lane's name must not say one GPU model: any Instinct GPU may take it"
        );
        for output in [
            "model: ${{ steps.queue.outputs.model }}",
            "gfx: ${{ steps.queue.outputs.gfx }}",
        ] {
            assert!(
                lane.contains(output),
                "the queue lane must expose `{output}` for the gate"
            );
        }
        for written in [
            "echo \"model=${model_label}\" >> \"$GITHUB_OUTPUT\"",
            "echo \"gfx=${gfx}\" >> \"$GITHUB_OUTPUT\"",
        ] {
            assert!(
                lane.contains(written),
                "the queue step must write `{written}`"
            );
        }
        assert!(
            !job_block(&sh, "e2e-report").contains("gfx942-gate"),
            "the gate script is `instinct-gate.sh`"
        );
    }

    #[test]
    #[cfg(unix)]
    fn instinct_gate_off_a_required_run_judges_the_lane_as_the_missing_report_check_does() {
        // A push or a dispatch (and a fork's pull request, which has no queue lane)
        // does not require an Instinct GPU. A lane that ran fails if it exported no report,
        // whatever its result (a lane cut off by its timeout reports `cancelled`),
        // and a lane that did not run is not an error.
        const Q: &str = "e2e-gpu-report";
        // (queue, artifacts, expected exit, why)
        let cases: &[(&str, &[&str], i32, &str)] = &[
            ("skipped", &[], 0, "nothing ran"),
            ("", &[], 0, "the queue lane is not in the run"),
            (
                "failure",
                &[Q],
                0,
                "a failing suite is the report's to show",
            ),
            (
                "failure",
                &[],
                1,
                "the queue lane failed and exported nothing",
            ),
            ("success", &[], 1, "the queue lane ran and exported nothing"),
            ("cancelled", &[], 1, "the queue lane was cut off, no report"),
            (
                "cancelled",
                &[Q],
                0,
                "the queue lane was cut off but uploaded",
            ),
            ("success", &[Q], 0, "the queue lane passed"),
            (
                "success+skipped",
                &[],
                0,
                "the queue lane skipped itself on purpose (its branch moved on)",
            ),
            (
                "success",
                &["x-e2e-gpu-report"],
                1,
                "a substring is not the artifact",
            ),
        ];
        for (queue, uploaded, want, why) in cases {
            let (code, log, summary) = run_instinct_gate(false, queue, uploaded);
            assert_eq!(code, *want, "{why} (not required):\n{log}");
            // Not required: an informational mark when it passes, a red one only
            // when a lane ran without a report, and the reason says which.
            let (mark, reason) = if *want == 0 {
                (
                    ":information_source:",
                    "an Instinct GPU is not required of this run",
                )
            } else {
                (":x:", "the queue lane ran and exported no report")
            };
            assert!(
                summary.contains(&format!("Instinct GPU: {mark} {reason}")),
                "{why}: the summary must say `{mark} {reason}`: {summary}"
            );
        }
        // A lane cut off with no report is named as that, not as an absent one,
        // whether or not an Instinct GPU is required of the run (the exit code is the same
        // either way: `instinct_gate_passes_only_on_a_queue_lane_with_a_report`).
        let (code, log, summary) = run_instinct_gate(false, "cancelled", &[]);
        assert_eq!(code, 1, "{log}");
        assert!(
            summary.contains("(`e2e-gpu-queue`): cut off, no report (result: cancelled)"),
            "{summary}"
        );
        assert!(log.contains("queue: cut off, no report"), "{log}");
        let (code, log, summary) = run_instinct_gate(true, "cancelled", &[]);
        assert_eq!(code, 1, "{log}");
        assert!(
            summary.contains("(`e2e-gpu-queue`): cut off, no report (result: cancelled)")
                && !summary.contains("absent (result"),
            "{summary}"
        );
        assert!(log.contains("queue: cut off, no report"), "{log}");
        // A lane that did not run at all stays absent, required or not.
        for required in [true, false] {
            let (_, _, summary) = run_instinct_gate(required, "skipped", &[]);
            assert!(
                summary.contains("(`e2e-gpu-queue`): absent (result: skipped)"),
                "{summary}"
            );
        }
    }

    #[test]
    fn nightly_report_reads_lanes_through_the_queue_deadline_job() {
        // GitHub cannot time a job out while it waits for a runner, so a lane in
        // the `needs` of any job that publishes a report holds that report back
        // until the 24h limit when its runner pool is offline. The lanes are
        // reached through `e2e-lanes-settled`, which gives up on a lane that
        // never started; the run is then ended by `cancel-abandoned-e2e-lanes`.
        let nightly = read_workflow("nightly.yml");
        let lanes = self_hosted_e2e_jobs(&nightly);
        assert!(!lanes.is_empty(), "nightly.yml has self-hosted lanes");

        // No job may wait on a lane directly.
        for job in job_ids(&nightly) {
            let needs = job_needs(job_block(&nightly, &job));
            for (lane, _) in &lanes {
                assert!(
                    !needs.contains(lane),
                    "nightly.yml job `{job}` lists lane `{lane}` under needs, so a lane that is \
                     queued on an offline pool would hold `{job}` for 24 hours; read the lane \
                     through `e2e-lanes-settled`"
                );
            }
        }
        assert!(
            job_needs(job_block(&nightly, "e2e-report-nightly"))
                .contains(&"e2e-lanes-settled".to_owned()),
            "the nightly report job must wait on `e2e-lanes-settled`"
        );

        // The settle job knows every lane, by the display name the API reports.
        let settle = job_block(&nightly, "e2e-lanes-settled");
        let expected: Vec<String> = lanes
            .iter()
            .map(|(job, _)| {
                let name = job_scalar(job_block(&nightly, job), "name");
                format!("{job}={name}")
            })
            .collect();
        assert_eq!(
            block_scalar_lines(settle, "LANES"),
            expected,
            "`e2e-lanes-settled` LANES must list every self-hosted nightly lane, in workflow \
             order, as `job id=display name`; a lane missing here is never waited for and a \
             misspelt name reads as `absent`"
        );

        // The deadlines are ordered, and the job's own cap lets the script stop
        // itself rather than being killed mid-wait.
        // The value is `${{ inputs.queue_deadline_minutes || '60' }}`: the
        // default after `||` is what a scheduled run uses.
        let queue_expr = env_value(settle, "QUEUE_DEADLINE_MINUTES");
        let queue: u32 = queue_expr
            .rsplit('\'')
            .nth(1)
            .and_then(|default| default.parse().ok())
            .unwrap_or_else(|| {
                panic!("QUEUE_DEADLINE_MINUTES has a numeric default: {queue_expr}")
            });
        let hard: u32 = env_value(settle, "HARD_DEADLINE_MINUTES").parse().unwrap();
        let cap: u32 = job_scalar(settle, "timeout-minutes").parse().unwrap();
        let longest_lane = lanes
            .iter()
            .map(|(job, _)| {
                job_scalar(job_block(&nightly, job), "timeout-minutes")
                    .parse::<u32>()
                    .unwrap_or_else(|_| panic!("lane `{job}` has a numeric timeout-minutes"))
            })
            .max()
            .unwrap();
        let lane_run: u32 = env_value(settle, "LANE_RUN_MINUTES").parse().unwrap();
        assert!(
            lane_run >= longest_lane,
            "LANE_RUN_MINUTES ({lane_run}) must cover the longest lane's timeout-minutes \
             ({longest_lane}), or the script's bound on the queue deadline is too loose"
        );
        assert!(
            queue + longest_lane <= hard,
            "a lane that starts just before the queue deadline ({queue}m) must finish \
             ({longest_lane}m) before the hard deadline ({hard}m)"
        );
        assert!(
            hard < cap,
            "the script's hard deadline ({hard}m) must come before the job's timeout ({cap}m)"
        );

        // The canceller runs last, after every other job, or it would cancel a
        // job that is still producing a report.
        let cancel = job_block(&nightly, "cancel-abandoned-e2e-lanes");
        let mut others: Vec<String> = job_ids(&nightly)
            .into_iter()
            .filter(|job| job != "cancel-abandoned-e2e-lanes")
            .filter(|job| !lanes.iter().any(|(lane, _)| lane == job))
            .collect();
        let mut needs = job_needs(cancel);
        others.sort();
        needs.sort();
        assert_eq!(
            needs, others,
            "`cancel-abandoned-e2e-lanes` must need every job except the lanes it cancels"
        );
        assert!(
            cancel.lines().any(|line| line.trim() == "actions: write"),
            "cancelling a run needs `actions: write`"
        );
        assert!(
            cancel.contains("gh run cancel \"$GITHUB_RUN_ID\""),
            "the canceller must cancel this run"
        );
        let condition = job_scalar(cancel, "if");
        assert!(
            condition.starts_with("${{ always()")
                && condition.contains("abandoned_count")
                && condition.contains("needs.e2e-lanes-settled.result == 'failure'")
                && condition.contains("needs.e2e-lanes-settled.result == 'cancelled'"),
            "the canceller must run even after a failed job, and only when a lane was given up \
             on or the settle job itself failed or was cancelled (a job killed by its own \
             timeout-minutes reports `cancelled`, and nothing else bounds the wait then): \
             {condition}"
        );
    }

    #[test]
    fn a_skip_build_dispatch_never_builds_or_publishes_a_release() {
        // `skip_build` exists so a change to the lane, report and readiness jobs
        // can be dispatched from a branch. Anything that builds or publishes a
        // release under that input would put a branch's binaries on the public
        // `nightly` release, so the guard is pinned on every such job.
        let nightly = read_workflow("nightly.yml");
        assert!(
            top_level_block(&nightly, "on").contains("skip_build:"),
            "workflow_dispatch must offer a `skip_build` input"
        );

        let build = job_block(&nightly, "nightly");
        let steps = job_steps(build).expect("the nightly job has steps");
        let check_at = steps
            .iter()
            .position(|(name, _)| name == "Check for changes since last nightly")
            .expect("the nightly job decides whether to skip in a named step");
        let check = &steps[check_at].1;
        assert!(
            check.contains("SKIP_BUILD: ${{ inputs.skip_build }}")
                && check.contains("echo \"skip=true\" >> \"$GITHUB_OUTPUT\""),
            "the check step must set skip=true when skip_build is set:\n{check}"
        );
        // The check's own early exit comes first; every later step must honour it.
        for (name, step) in &steps[check_at + 1..] {
            assert!(
                step.contains("steps.check.outputs.skip != 'true'"),
                "nightly step `{name}` runs after the skip decision and must be gated on it, or \
                 a skip_build dispatch builds and stages a release:\n{step}"
            );
        }

        // Every other job that can write a release waits on that decision too.
        // The wiki publishers also hold `contents: write` (a wiki push, not a
        // release) and are limited to `main` by their own condition instead.
        for job in job_ids(&nightly) {
            let block = job_block(&nightly, &job);
            let writes_contents = block.lines().any(|line| line.trim() == "contents: write");
            if job == "nightly" || !writes_contents {
                continue;
            }
            let condition = job_scalar(block, "if");
            if condition.contains("github.ref == 'refs/heads/main'") {
                continue;
            }
            assert!(
                condition.contains("needs.nightly.outputs.skip != 'true'"),
                "job `{job}` has `contents: write` and must be gated on \
                 `needs.nightly.outputs.skip != 'true'`, or a skip_build dispatch publishes"
            );
        }
    }

    /// Run `.github/scripts/settle-e2e-lanes.sh` against canned job listings.
    ///
    /// `listings[n]` is what the `n`th `gh api` call returns (the last one
    /// repeats; `FAIL` makes the call fail like an API outage). `minutes_since_created`
    /// is "now" relative to every job's `created_at`. Returns the exit code,
    /// the log, the `GITHUB_OUTPUT` file, the step summary and the call count.
    #[cfg(unix)]
    fn run_settle(
        listings: &[&str],
        minutes_since_created: u64,
    ) -> (i32, String, String, String, u32) {
        run_settle_with(
            listings,
            minutes_since_created,
            "lane-a=Lane A (gpu)\nlane-b=Lane B (gpu)\n",
            "120",
        )
    }

    /// [`run_settle`] with the lane list and the queue deadline (minutes) chosen.
    #[cfg(unix)]
    fn run_settle_with(
        listings: &[&str],
        minutes_since_created: u64,
        lanes: &str,
        queue_minutes: &str,
    ) -> (i32, String, String, String, u32) {
        const CREATED: u64 = 1_767_225_600; // 2026-01-01T00:00:00Z
        let dir = tempfile::tempdir().expect("temp dir");
        let stub = dir.path().join("gh");
        rocm_core::fake_executable::write_fake_executable(
            &stub,
            "#!/bin/sh\n\
             n=$(cat \"$STUB_DIR/count\" 2>/dev/null || echo 0)\n\
             n=$((n+1))\n\
             echo $n > \"$STUB_DIR/count\"\n\
             f=\"$STUB_DIR/call.$n\"\n\
             [ -f \"$f\" ] || f=\"$STUB_DIR/call.last\"\n\
             if grep -qx FAIL \"$f\"; then echo 'HTTP 502' >&2; exit 1; fi\n\
             cat \"$f\"\n",
        )
        .expect("plant gh stub");
        for (n, listing) in listings.iter().enumerate() {
            std::fs::write(dir.path().join(format!("call.{}", n + 1)), listing)
                .expect("write listing");
        }
        std::fs::write(
            dir.path().join("call.last"),
            listings.last().expect("at least one listing"),
        )
        .expect("write last listing");
        let (output, summary) = (dir.path().join("output"), dir.path().join("summary"));
        std::fs::write(&output, "").expect("write output");
        std::fs::write(&summary, "").expect("write summary");
        let path = format!(
            "{}:{}",
            dir.path().display(),
            std::env::var("PATH").unwrap_or_default()
        );
        let script = repo_root().join(".github/scripts/settle-e2e-lanes.sh");
        // `timeout`: a script that never settles must fail this test, not hang it.
        let out = std::process::Command::new("timeout")
            .arg("60")
            .arg("bash")
            .arg(script)
            .env("PATH", path)
            .env("STUB_DIR", dir.path())
            .env("LANES", lanes)
            .env("QUEUE_DEADLINE_MINUTES", queue_minutes)
            .env("HARD_DEADLINE_MINUTES", "300")
            .env("LANE_RUN_MINUTES", "120")
            .env("POLL_SECS", "0")
            .env(
                "SETTLE_NOW_EPOCH",
                (CREATED + minutes_since_created * 60).to_string(),
            )
            .env("GITHUB_REPOSITORY", "owner/repo")
            .env("GITHUB_RUN_ID", "1")
            .env("GITHUB_OUTPUT", &output)
            .env("GITHUB_STEP_SUMMARY", &summary)
            .output()
            .expect("running the settle script");
        let mut log = String::from_utf8_lossy(&out.stdout).into_owned();
        log.push_str(&String::from_utf8_lossy(&out.stderr));
        (
            out.status.code().expect("settle exited with a status code"),
            log,
            std::fs::read_to_string(&output).expect("read output"),
            std::fs::read_to_string(&summary).expect("read summary"),
            std::fs::read_to_string(dir.path().join("count"))
                .expect("gh was called")
                .trim()
                .parse()
                .expect("call count"),
        )
    }

    /// One line of a jobs listing, as `gh api --jq '.jobs[]'` prints it.
    #[cfg(unix)]
    fn listed_job(name: &str, status: &str, conclusion: Option<&str>) -> String {
        serde_json::json!({
            "name": name,
            "status": status,
            "conclusion": conclusion,
            "created_at": "2026-01-01T00:00:00Z",
        })
        .to_string()
            + "\n"
    }

    /// Both legs of a lane in one state, plus an unrelated job the script must ignore.
    #[cfg(unix)]
    fn lane_legs(lane: &str, status: &str, conclusion: Option<&str>) -> String {
        listed_job(&format!("{lane} (release)"), status, conclusion)
            + &listed_job(&format!("{lane} (nightly)"), status, conclusion)
    }

    #[cfg(unix)]
    fn settle_results(output: &str) -> serde_json::Value {
        let line = output
            .lines()
            .find_map(|line| line.strip_prefix("lane_results="))
            .unwrap_or_else(|| panic!("no lane_results in {output:?}"));
        serde_json::from_str(line).expect("lane_results is JSON")
    }

    #[cfg(unix)]
    fn settle_has_jq() -> bool {
        let has_jq = std::process::Command::new("jq")
            .arg("--version")
            .output()
            .is_ok_and(|out| out.status.success());
        if !has_jq {
            // As in the missing-report check's test: a skip reads as a pass, so
            // on CI a missing `jq` must fail loudly.
            assert!(
                std::env::var_os("CI").is_none(),
                "`jq` is not on PATH, so the settle script's logic cannot be exercised; \
                 install it on this runner"
            );
            eprintln!("skipping: no `jq` on PATH");
        }
        has_jq
    }

    #[test]
    #[cfg(unix)]
    fn settle_reports_finished_lanes_and_gives_up_only_on_lanes_that_never_started() {
        if !settle_has_jq() {
            return;
        }
        let other = listed_job("Build Linux nightly assets", "queued", None);

        // Everything finished: the results carry through in the `needs` shape.
        let done = lane_legs("Lane A (gpu)", "completed", Some("success"))
            + &lane_legs("Lane B (gpu)", "completed", Some("failure"))
            + &other;
        let (code, log, output, summary, _) = run_settle(&[&done], 10);
        assert_eq!(code, 0, "{log}");
        let results = settle_results(&output);
        assert_eq!(results["lane-a"]["result"], "success", "{results}");
        assert_eq!(results["lane-b"]["result"], "failure", "{results}");
        assert!(output.contains("abandoned_count=0"), "{output}");
        assert!(summary.is_empty(), "nothing given up on: {summary}");

        // A lane still queued past the deadline is given up on, by name, while
        // the lane that finished keeps its own result. This is the stuck-nightly
        // case: it must settle instead of waiting for a runner that never comes.
        let stuck = lane_legs("Lane A (gpu)", "completed", Some("success"))
            + &lane_legs("Lane B (gpu)", "queued", None)
            + &other;
        let (code, log, output, summary, calls) = run_settle(&[&stuck], 121);
        assert_eq!(
            code, 0,
            "a queued lane past the deadline must not hang:\n{log}"
        );
        assert_eq!(calls, 1, "nothing left to wait for");
        let results = settle_results(&output);
        assert_eq!(results["lane-a"]["result"], "success", "{results}");
        assert_eq!(results["lane-b"]["result"], "abandoned", "{results}");
        assert!(output.contains("abandoned_count=2"), "both legs: {output}");
        assert!(
            summary.contains("Lane B (gpu) (release)")
                && summary.contains("Lane B (gpu) (nightly)"),
            "the summary must name each leg given up on: {summary}"
        );
        assert!(
            !summary.contains("Lane A"),
            "a finished lane is not given up on: {summary}"
        );

        // Within the deadline a queued lane is waited for, and its result is
        // used once it runs.
        let queued = lane_legs("Lane A (gpu)", "completed", Some("success"))
            + &lane_legs("Lane B (gpu)", "queued", None);
        let finished = lane_legs("Lane A (gpu)", "completed", Some("success"))
            + &lane_legs("Lane B (gpu)", "completed", Some("success"));
        let (code, log, output, _, calls) = run_settle(&[&queued, &queued, &finished], 119);
        assert_eq!(code, 0, "{log}");
        assert_eq!(calls, 3, "must keep polling while a lane can still start");
        assert_eq!(settle_results(&output)["lane-b"]["result"], "success");
        assert!(output.contains("abandoned_count=0"), "{output}");
    }

    #[test]
    #[cfg(unix)]
    fn settle_waits_for_a_lane_that_started_but_not_past_the_hard_deadline() {
        if !settle_has_jq() {
            return;
        }
        let running = lane_legs("Lane A (gpu)", "completed", Some("success"))
            + &lane_legs("Lane B (gpu)", "in_progress", None);
        let finished = lane_legs("Lane A (gpu)", "completed", Some("success"))
            + &lane_legs("Lane B (gpu)", "completed", Some("success"));

        // Started before the queue deadline and still running past it: a slow
        // lane is waited for, since cutting it off would drop a partial report
        // that is about to exist.
        let (code, log, output, _, calls) = run_settle(&[&running, &finished], 200);
        assert_eq!(code, 0, "{log}");
        assert_eq!(calls, 2, "a started lane must be waited for");
        assert_eq!(settle_results(&output)["lane-b"]["result"], "success");
        assert!(output.contains("abandoned_count=0"), "{output}");

        // But not forever: a runner that hangs is given up on at the hard deadline.
        let (code, log, output, _, calls) = run_settle(&[&running], 301);
        assert_eq!(code, 0, "a hung lane must not hang the wait:\n{log}");
        assert_eq!(calls, 1, "{log}");
        assert_eq!(settle_results(&output)["lane-b"]["result"], "abandoned");
        assert!(output.contains("abandoned_count=2"), "{output}");
    }

    #[test]
    #[cfg(unix)]
    fn settle_does_not_abandon_a_leg_queued_behind_its_started_sibling() {
        if !settle_has_jq() {
            return;
        }
        // A single-runner pool: the `release` leg runs while the `nightly` leg
        // waits for the same runner. Past the queue deadline the queued leg is
        // waiting its turn, not unserved, so it is not abandoned.
        let serial = listed_job("Lane A (gpu) (release)", "in_progress", None)
            + &listed_job("Lane A (gpu) (nightly)", "queued", None);
        let finished = lane_legs("Lane A (gpu)", "completed", Some("success"));
        let (code, log, output, _, calls) =
            run_settle_with(&[&serial, &finished], 130, "lane-a=Lane A (gpu)\n", "120");
        assert_eq!(code, 0, "{log}");
        assert_eq!(calls, 2, "the queued leg must be waited for: {log}");
        assert_eq!(settle_results(&output)["lane-a"]["result"], "success");
        assert!(output.contains("abandoned_count=0"), "{output}");

        // A sibling that already finished counts as started too.
        let after_first = listed_job("Lane A (gpu) (release)", "completed", Some("success"))
            + &listed_job("Lane A (gpu) (nightly)", "queued", None);
        let (code, log, _, _, calls) = run_settle_with(
            &[&after_first, &finished],
            130,
            "lane-a=Lane A (gpu)\n",
            "120",
        );
        assert_eq!(code, 0, "{log}");
        assert_eq!(calls, 2, "{log}");

        // The hard deadline still ends the wait on a queued leg whose sibling hung.
        let (code, log, output, _, calls) =
            run_settle_with(&[&serial], 301, "lane-a=Lane A (gpu)\n", "120");
        assert_eq!(code, 0, "{log}");
        assert_eq!(calls, 1, "{log}");
        assert_eq!(settle_results(&output)["lane-a"]["result"], "abandoned");
    }

    #[test]
    #[cfg(unix)]
    fn settle_reports_skipped_cancelled_and_unknown_lanes_distinctly() {
        if !settle_has_jq() {
            return;
        }
        // `skipped` is the one result the missing-report check waves through, so
        // it must mean every leg was skipped; `absent` is what a renamed lane
        // reads as, and the check flags it.
        let listing = lane_legs("Lane A (gpu)", "completed", Some("skipped"));
        let (code, log, output, _, _) = run_settle(&[&listing], 5);
        assert_eq!(code, 0, "{log}");
        let results = settle_results(&output);
        assert_eq!(results["lane-a"]["result"], "skipped", "{results}");
        assert_eq!(results["lane-b"]["result"], "absent", "{results}");

        let mixed = listed_job("Lane A (gpu) (release)", "completed", Some("skipped"))
            + &listed_job("Lane A (gpu) (nightly)", "completed", Some("cancelled"))
            + &lane_legs("Lane B (gpu)", "completed", Some("success"));
        let (_, _, output, _, _) = run_settle(&[&mixed], 5);
        assert_eq!(
            settle_results(&output)["lane-a"]["result"],
            "cancelled",
            "one skipped leg does not make the lane skipped"
        );

        // A lane whose name merely starts with another lane's is not its leg.
        let prefix = lane_legs("Lane A (gpu)", "completed", Some("success"))
            + &lane_legs("Lane A (gpu, extra)", "queued", None)
            + &lane_legs("Lane B (gpu)", "completed", Some("success"));
        let (code, log, output, _, calls) = run_settle(&[&prefix], 5);
        assert_eq!(code, 0, "{log}");
        assert_eq!(calls, 1, "the look-alike lane is not Lane A's leg");
        assert_eq!(settle_results(&output)["lane-a"]["result"], "success");
    }

    #[test]
    #[cfg(unix)]
    fn settle_reads_a_leading_zero_deadline_as_decimal() {
        if !settle_has_jq() {
            return;
        }
        // Bash arithmetic reads `060` as octal 48, so a 60-minute deadline
        // silently became 48, and `008` is an error. A leg queued for 50
        // minutes is still inside a 60-minute deadline.
        let queued = lane_legs("Lane A (gpu)", "completed", Some("success"))
            + &lane_legs("Lane B (gpu)", "queued", None);
        let finished = lane_legs("Lane A (gpu)", "completed", Some("success"))
            + &lane_legs("Lane B (gpu)", "completed", Some("success"));
        let lanes = "lane-a=Lane A (gpu)\nlane-b=Lane B (gpu)\n";
        let (code, log, output, _, calls) =
            run_settle_with(&[&queued, &finished], 50, lanes, "060");
        assert_eq!(code, 0, "{log}");
        assert_eq!(
            calls, 2,
            "`060` is 60 minutes, so a leg queued for 50 is still waited for"
        );
        assert!(output.contains("abandoned_count=0"), "{output}");

        // And `008` is 8 minutes, not an arithmetic error.
        let (code, log, output, _, _) = run_settle_with(&[&finished], 5, lanes, "008");
        assert_eq!(code, 0, "`008` must not crash the script:\n{log}");
        assert!(output.contains("abandoned_count=0"), "{output}");
        let (code, _, output, _, _) = run_settle_with(&[&queued], 9, lanes, "008");
        assert_eq!(code, 0);
        assert!(
            output.contains("abandoned_count=2"),
            "a leg queued for 9 minutes is past an 8-minute deadline: {output}"
        );
    }

    #[test]
    #[cfg(unix)]
    fn settle_refuses_a_queue_deadline_that_leaves_no_room_to_run() {
        // The dispatch input is free text. A queue deadline above the hard
        // deadline minus the longest lane would abandon, and then cancel the run
        // under, a lane that started in time and is still inside its own timeout.
        let script = repo_root().join(".github/scripts/settle-e2e-lanes.sh");
        // An accepted deadline goes on to poll the API; a `gh` that always fails
        // keeps that off the network, and `timeout` ends the poll loop.
        let dir = tempfile::tempdir().expect("temp dir");
        write_gh_stub(&dir.path().join("gh"), false);
        let path = format!(
            "{}:{}",
            dir.path().display(),
            std::env::var("PATH").unwrap_or_default()
        );
        let run = |queue: &str| {
            let out = std::process::Command::new("timeout")
                .arg("5")
                .arg("bash")
                .arg(&script)
                .env("PATH", &path)
                .env("POLL_SECS", "1")
                .env("LANES", "lane-a=Lane A\n")
                .env("QUEUE_DEADLINE_MINUTES", queue)
                .env("HARD_DEADLINE_MINUTES", "240")
                .env("LANE_RUN_MINUTES", "120")
                .env("GITHUB_REPOSITORY", "owner/repo")
                .env("GITHUB_RUN_ID", "1")
                .output()
                .expect("running the settle script");
            (
                out.status.code(),
                String::from_utf8_lossy(&out.stdout).into_owned()
                    + &String::from_utf8_lossy(&out.stderr),
            )
        };
        let (code, log) = run("121");
        assert_eq!(
            code,
            Some(1),
            "121 + 120 passes 240 and must be refused:\n{log}"
        );
        assert!(log.contains("hard deadline"), "say why:\n{log}");
        // 120 + 120 fits exactly. This case never gets as far as the API (no gh
        // on this PATH would be needed to refuse), so only check that the
        // refusal is not what stops it: it must not mention the hard deadline.
        let (_, log) = run("120");
        assert!(
            !log.contains("hard deadline"),
            "120 + 120 fits in 240 and must be accepted:\n{log}"
        );
    }

    #[test]
    #[cfg(unix)]
    fn settle_gives_each_job_to_the_lane_with_the_longest_matching_name() {
        if !settle_has_jq() {
            return;
        }
        // `Build` is a prefix of `Build (extra)`'s legs, so a plain prefix match
        // hands the second lane's jobs to the first. Each job belongs to the
        // lane with the longest name it matches.
        let lanes = "lane-1=Build\nlane-2=Build (extra)\n";
        let listing = lane_legs("Build", "completed", Some("success"))
            + &lane_legs("Build (extra)", "completed", Some("failure"));
        let (code, log, output, _, _) = run_settle_with(&[&listing], 5, lanes, "120");
        assert_eq!(code, 0, "{log}");
        let results = settle_results(&output);
        assert_eq!(results["lane-1"]["result"], "success", "{results}");
        assert_eq!(results["lane-2"]["result"], "failure", "{results}");

        // The longer lane's absence must not be papered over by the shorter
        // lane's matching jobs: `Build (extra)` has no jobs here.
        let only_first = lane_legs("Build", "completed", Some("success"));
        let (_, _, output, _, _) = run_settle_with(&[&only_first], 5, lanes, "120");
        let results = settle_results(&output);
        assert_eq!(results["lane-1"]["result"], "success", "{results}");
        assert_eq!(results["lane-2"]["result"], "absent", "{results}");
    }

    #[test]
    #[cfg(unix)]
    fn settle_does_not_let_a_cancelled_leg_hide_a_failed_one() {
        if !settle_has_jq() {
            return;
        }
        // `cancel-abandoned-e2e-lanes` can cancel a run after one leg has
        // already failed; the lane must still read as failed.
        let listing = listed_job("Lane A (gpu) (release)", "completed", Some("failure"))
            + &listed_job("Lane A (gpu) (nightly)", "completed", Some("cancelled"))
            + &lane_legs("Lane B (gpu)", "completed", Some("success"));
        let (code, log, output, _, _) = run_settle(&[&listing], 5);
        assert_eq!(code, 0, "{log}");
        assert_eq!(settle_results(&output)["lane-a"]["result"], "failure");
    }

    #[test]
    #[cfg(unix)]
    fn settle_fails_itself_when_the_job_list_stays_unreadable() {
        // Unreadable listings used to be retried for ever, leaving the job's own
        // timeout-minutes (reported as `cancelled`, which the canceller did not
        // match) as the only way out: the 24h hang this job exists to prevent.
        let script = repo_root().join(".github/scripts/settle-e2e-lanes.sh");
        let dir = tempfile::tempdir().expect("temp dir");
        write_gh_stub(&dir.path().join("gh"), false);
        let path = format!(
            "{}:{}",
            dir.path().display(),
            std::env::var("PATH").unwrap_or_default()
        );
        // A one-minute hard deadline with no poll delay is one 60s attempt, so
        // the script gives up after the first failed listing.
        let out = std::process::Command::new("timeout")
            .arg("20")
            .arg("bash")
            .arg(&script)
            .env("PATH", path)
            .env("POLL_SECS", "0")
            .env("LANES", "lane-a=Lane A\n")
            .env("QUEUE_DEADLINE_MINUTES", "0")
            .env("HARD_DEADLINE_MINUTES", "1")
            .env("LANE_RUN_MINUTES", "0")
            .env("GITHUB_REPOSITORY", "owner/repo")
            .env("GITHUB_RUN_ID", "1")
            .output()
            .expect("running the settle script");
        let log = String::from_utf8_lossy(&out.stdout).into_owned()
            + &String::from_utf8_lossy(&out.stderr);
        assert_eq!(
            out.status.code(),
            Some(1),
            "a sustained failure to list jobs must fail the job (124 means it hung):\n{log}"
        );
        assert!(
            log.contains("giving up so the run can be ended"),
            "say why the job failed:\n{log}"
        );
    }

    #[test]
    #[cfg(unix)]
    fn settle_does_not_wait_on_a_hung_job_list_request() {
        // A request that never returns would defeat the bound on failed
        // listings, because no failure is ever counted. Each request is given a
        // timeout, so a hung one counts as a failure like any other.
        let script = repo_root().join(".github/scripts/settle-e2e-lanes.sh");
        let dir = tempfile::tempdir().expect("temp dir");
        rocm_core::fake_executable::write_fake_executable(
            &dir.path().join("gh"),
            "#!/bin/sh\nexec sleep 30\n",
        )
        .expect("plant gh stub");
        let path = format!(
            "{}:{}",
            dir.path().display(),
            std::env::var("PATH").unwrap_or_default()
        );
        // A zero-minute hard deadline allows no failed listing, so the first
        // request that times out ends the script.
        let out = std::process::Command::new("timeout")
            .arg("15")
            .arg("bash")
            .arg(&script)
            .env("PATH", path)
            .env("POLL_SECS", "0")
            .env("SETTLE_CALL_TIMEOUT_SECS", "1")
            .env("LANES", "lane-a=Lane A\n")
            .env("QUEUE_DEADLINE_MINUTES", "0")
            .env("HARD_DEADLINE_MINUTES", "0")
            .env("LANE_RUN_MINUTES", "0")
            .env("GITHUB_REPOSITORY", "owner/repo")
            .env("GITHUB_RUN_ID", "1")
            .output()
            .expect("running the settle script");
        let log = String::from_utf8_lossy(&out.stdout).into_owned()
            + &String::from_utf8_lossy(&out.stderr);
        assert_eq!(
            out.status.code(),
            Some(1),
            "a request that hangs must time out and fail the job (124 means it hung):\n{log}"
        );
    }

    #[test]
    #[cfg(unix)]
    fn settle_refuses_a_deadline_that_is_not_a_whole_number() {
        // The queue deadline is a dispatch input, and bash arithmetic reads a
        // non-number as 0: unchecked, `abc` would give up on every lane at once.
        let script = repo_root().join(".github/scripts/settle-e2e-lanes.sh");
        for bad in ["abc", "1.5", "-5", "60 "] {
            // `timeout`: with the check gone the script would poll the API for
            // ever, and a broken check must fail this test, not hang it.
            let out = std::process::Command::new("timeout")
                .arg("20")
                .arg("bash")
                .arg(&script)
                .env("LANES", "lane-a=Lane A\n")
                .env("QUEUE_DEADLINE_MINUTES", bad)
                .env("HARD_DEADLINE_MINUTES", "240")
                .env("LANE_RUN_MINUTES", "120")
                .env("GITHUB_REPOSITORY", "owner/repo")
                .env("GITHUB_RUN_ID", "1")
                .output()
                .expect("running the settle script");
            let log = String::from_utf8_lossy(&out.stdout).into_owned()
                + &String::from_utf8_lossy(&out.stderr);
            assert_eq!(
                out.status.code(),
                Some(1),
                "deadline {bad:?} must be refused:\n{log}"
            );
            assert!(
                log.contains("must be whole numbers"),
                "the refusal must say why for {bad:?}:\n{log}"
            );
        }
    }

    #[test]
    #[cfg(unix)]
    fn settle_survives_a_failed_api_call() {
        if !settle_has_jq() {
            return;
        }
        let done = lane_legs("Lane A (gpu)", "completed", Some("success"))
            + &lane_legs("Lane B (gpu)", "completed", Some("success"));
        // A failed listing must neither settle (the lanes would read as absent)
        // nor abort the job.
        let (code, log, output, _, calls) = run_settle(&["FAIL\n", &done], 5);
        assert_eq!(code, 0, "{log}");
        assert_eq!(calls, 2, "{log}");
        assert!(log.contains("could not list this run's jobs"), "{log}");
        assert_eq!(settle_results(&output)["lane-a"]["result"], "success");
    }

    /// The `name:` of `step`, a block as `step_block` returns it (its first
    /// line is the step's `- ` item line); empty when the step has none.
    ///
    /// A block scalar (`name: >`, `name: |-`, …) is read from the
    /// more-indented lines that follow, joined with single spaces, so a
    /// wrapped name is not mistaken for the indicator.
    /// That only approximates YAML, which keeps a `|` name's line breaks and
    /// folds a blank line in a `>` one to a newline; callers only match a
    /// name's prefix or print it.
    fn step_name(step: &str) -> String {
        let Some((at, value)) = step_key_line(step, "name") else {
            return String::new();
        };
        let value = strip_comment(value).trim();
        if !value.starts_with(['>', '|']) {
            return strip_quotes(value);
        }
        let key_indent = step.lines().next().map_or(0, indent_of) + 2;
        step.lines()
            .skip(at + 1)
            .take_while(|l| l.trim().is_empty() || indent_of(l) > key_indent)
            .map(str::trim)
            .filter(|l| !l.is_empty())
            .collect::<Vec<_>>()
            .join(" ")
    }

    /// The one-line value of `step`'s own `{key}:`, unquoted and without a
    /// trailing comment; empty when the step has no such key.
    fn step_key(step: &str, key: &str) -> String {
        step_key_line(step, key)
            .map(|(_, value)| strip_quotes(strip_comment(value).trim()))
            .unwrap_or_default()
    }

    /// Where `step`'s own `{key}:` is: the index of its line within `step`,
    /// and the raw text after the colon.
    ///
    /// The key is either the item's own first key (`- name: …`) or one of
    /// its sibling keys, two columns in from the dash. Keys any deeper — a
    /// `with:` input called `name`, a `name:` line inside the step's script —
    /// are not the step's.
    fn step_key_line<'a>(step: &'a str, key: &str) -> Option<(usize, &'a str)> {
        let marker = format!("{key}:");
        let item_indent = step.lines().next().map_or(0, indent_of);
        step.lines().enumerate().find_map(|(at, l)| {
            let key_line = if indent_of(l) == item_indent {
                l.trim_start().strip_prefix("- ")?
            } else if indent_of(l) == item_indent + 2 {
                l.trim_start()
            } else {
                return None;
            };
            Some((at, key_line.strip_prefix(&marker)?))
        })
    }

    /// Every `GPU preflight` step block in `text`, in file order: each job's
    /// `steps:` items whose name starts `GPU preflight`, jobs in file order.
    ///
    /// Found through `job_steps`/`step_name`, the parser the preflight presence
    /// check uses, so the two cannot disagree about what a step is: a name
    /// wrapped into a block scalar (`name: >-`) is found exactly like a one-line
    /// one, and a `- name: GPU preflight` line in a comment or some step's
    /// script is not a step. A job with no `steps:` list contributes nothing.
    fn gpu_preflight_steps(text: &str) -> Vec<String> {
        job_ids(text)
            .into_iter()
            .flat_map(|job| job_steps(job_block(text, &job)).unwrap_or_default())
            .filter(|(name, _)| name.starts_with("GPU preflight"))
            .map(|(_, step)| step)
            .collect()
    }

    /// The whole step whose `- name:` line is `lines[at]`: that line and every
    /// line below it until a non-blank one is indented no deeper than it.
    ///
    /// Blank lines never end a block, however they are indented — a `run: |`
    /// body can contain them — so the blank separator before the next step is
    /// carried along too. `run_block` drops it again.
    fn step_block(lines: &[&str], at: usize) -> String {
        let step_indent = indent_of(lines[at]);
        let mut step = format!("{}\n", lines[at]);
        for body in &lines[at + 1..] {
            if !body.trim().is_empty() && indent_of(body) <= step_indent {
                break;
            }
            step.push_str(body);
            step.push('\n');
        }
        step
    }

    /// The lines of a step's block-scalar `run:` (`run: |`, `|-`, `>`, `>-`,
    /// …), still indented and, for a folded `>` block, not yet folded: see
    /// [`run_script`] for the script the shell is handed.
    ///
    /// Every block-scalar header is recognised (see [`run_block_header`]), but a
    /// one-line `run: cmd` reads as no block, so a check that asserts a step
    /// *has* a script relies on every such step in this repo using a block
    /// scalar, and has to say so in its failure message rather than claim the
    /// step is empty.
    ///
    /// Trailing blank lines are dropped: they are the separator `step_block`
    /// lets through, not part of the script, and keeping them would make two
    /// identical scripts compare unequal over the spacing between steps.
    fn run_block(step: &str) -> Option<Vec<&str>> {
        let lines: Vec<&str> = step.lines().collect();
        let (run_at, run_indent, _, _) = run_block_header(&lines)?;
        let mut body: Vec<&str> = lines[run_at + 1..]
            .iter()
            .take_while(|l| l.trim().is_empty() || indent_of(l) > run_indent)
            .copied()
            .collect();
        while body.last().is_some_and(|l| l.trim().is_empty()) {
            body.pop();
        }
        Some(body)
    }

    /// Where a step's block-scalar `run:` opens: the index of its `run:` line
    /// in `lines`, the column of the `run` key, whether the block is folded
    /// (`>`) rather than literal (`|`), and its indentation indicator, if it
    /// has one. The key may be the step's first (`- run: |`), two columns in
    /// from the dash.
    ///
    /// Any block-scalar header counts — `|` or `>`, with or without a
    /// chomping (`-`/`+`) or indentation (digit) indicator, and with or
    /// without a trailing comment — since every one of them hands the step a
    /// multi-line script.
    ///
    /// The first `run:` key at any depth is taken, so a `run:` nested under
    /// some other key (an action's `with:` input) would be read as the
    /// step's script. No workflow here has one; a step that does would need
    /// this to match only at the step's own key column.
    fn run_block_header(lines: &[&str]) -> Option<(usize, usize, bool, Option<usize>)> {
        lines.iter().enumerate().find_map(|(at, line)| {
            let code = strip_comment(line).trim();
            let (key, key_column) = match code.strip_prefix("- ") {
                Some(rest) => (rest.trim_start(), indent_of(line) + 2),
                None => (code, indent_of(line)),
            };
            let (folded, indent) = block_scalar_header(key.strip_prefix("run:")?.trim())?;
            Some((at, key_column, folded, indent))
        })
    }

    /// Whether `token` is a block-scalar header — `|` or `>`, followed only by
    /// chomping (`-`/`+`) and indentation (digit) indicators — and if so,
    /// whether it folds (`>`) and the indentation digit it names.
    fn block_scalar_header(token: &str) -> Option<(bool, Option<usize>)> {
        let folded = match token.chars().next()? {
            '|' => false,
            '>' => true,
            _ => return None,
        };
        let modifiers = &token[1..];
        if !modifiers
            .chars()
            .all(|c| c == '-' || c == '+' || c.is_ascii_digit())
        {
            return None;
        }
        let indent = modifiers
            .chars()
            .find_map(|c| c.to_digit(10))
            .map(|digit| digit as usize);
        Some((folded, indent))
    }

    /// The script a step's block-scalar `run:` hands its shell, one entry per
    /// line: [`run_block`]'s lines, folded the way YAML folds a `>` block.
    ///
    /// In a folded block a line break between two lines at the block's own
    /// indent becomes a space, so two such lines are ONE line of script; a
    /// blank line ends the line, and a more-indented line keeps the breaks
    /// around it. A literal `|` block is the script as written.
    ///
    /// The block's indent is the `run` key's column plus its indentation
    /// indicator (`>2`) when it has one, as YAML reads it; otherwise the
    /// indent of its first non-blank line.
    fn run_script(step: &str) -> Option<Vec<String>> {
        let lines: Vec<&str> = step.lines().collect();
        let (_, run_indent, folded, indicator) = run_block_header(&lines)?;
        let body = run_block(step)?;
        if !folded {
            return Some(body.iter().map(|line| (*line).to_owned()).collect());
        }
        let indent = indicator.map_or_else(
            || {
                body.iter()
                    .find(|line| !line.trim().is_empty())
                    .map_or(0, |line| indent_of(line))
            },
            |digit| run_indent + digit,
        );
        let mut script: Vec<String> = Vec::new();
        let mut folds_onto_last = false;
        for line in body {
            if line.trim().is_empty() {
                script.push(String::new());
                folds_onto_last = false;
                continue;
            }
            let at_block_indent = indent_of(line) == indent;
            match script.last_mut() {
                Some(last) if at_block_indent && folds_onto_last => {
                    last.push(' ');
                    last.push_str(line.trim_start());
                }
                _ => script.push(line.to_owned()),
            }
            folds_onto_last = at_block_indent;
        }
        Some(script)
    }

    /// The non-comment lines of a step's block-scalar `run:`, joined.
    ///
    /// A preflight step's body is the only place a lane can still spell its own
    /// floor (the WSL `${…:-8}` default, the PowerShell `else { 8 }`), and a
    /// substring search over the raw body matches those spellings inside a
    /// comment that merely discusses them. `#` opens a comment in both bash and
    /// PowerShell, so one filter serves every shape here.
    fn preflight_body_code(step: &str) -> String {
        run_block(step)
            .map(|body| {
                body.iter()
                    .filter(|l| !l.trim_start().starts_with('#'))
                    .copied()
                    .collect::<Vec<_>>()
                    .join("\n")
            })
            .unwrap_or_default()
    }

    /// A step's `env:` mapping, parsed as KEY AND VALUE rather than searched
    /// for as a substring.
    ///
    /// Both halves matter and both were wrong when this was a `contains`:
    /// `GPU_PREFLIGHT_MIN_FREE_GIB: 16` is a substring of `…: 160`, so a floor
    /// ten times too high satisfied a test asserting the floor; and the search
    /// ran over the whole step, so commenting the key out — `# GPU_PREFLIGHT_
    /// MIN_FREE_GIB: 8`, which leaves the lane running at the script's 16 GiB
    /// default — satisfied it too. That default on an APU lane is verbatim the
    /// thing the assertion message says it prevents.
    ///
    /// Comment and blank lines are skipped, and only scalar `key: value`
    /// entries are returned; our workflows spell step `env:` no other way.
    fn step_env(step: &str) -> BTreeMap<String, String> {
        let lines: Vec<&str> = step.lines().collect();
        let mut env = BTreeMap::new();
        let Some(env_at) = lines.iter().position(|l| l.trim() == "env:") else {
            return env;
        };
        let env_indent = indent_of(lines[env_at]);
        for line in &lines[env_at + 1..] {
            if line.trim().is_empty() {
                continue;
            }
            if indent_of(line) <= env_indent {
                break;
            }
            let entry = line.trim_start();
            if entry.starts_with('#') {
                continue;
            }
            let Some((key, value)) = entry.split_once(':') else {
                continue;
            };
            env.insert(
                key.trim().to_string(),
                strip_quotes(strip_comment(value).trim()),
            );
        }
        env
    }

    /// The floor a step sets through its `env:` mapping, if it sets one.
    fn preflight_floor(step: &str) -> Option<String> {
        step_env(step).get("GPU_PREFLIGHT_MIN_FREE_GIB").cloned()
    }

    /// A step's top-level keys, in file order — `name`, `env`, `run` and
    /// anything a lane has grown beyond them.
    ///
    /// `continue-on-error: true` on one preflight turns a required gate into an
    /// advisory one; `if: false` removes it outright. Neither touches the `run:`
    /// body, so neither is visible to a test that compares bodies.
    fn step_keys(step: &str) -> Vec<String> {
        let lines: Vec<&str> = step.lines().collect();
        let Some(first) = lines.first() else {
            return Vec::new();
        };
        // Past the `- ` that opens the list item: the step's keys all sit at
        // that column, including the `name:` sharing the first line.
        let key_indent = indent_of(first) + 2;
        lines
            .iter()
            .enumerate()
            .filter_map(|(i, line)| {
                let entry = if i == 0 {
                    line.trim_start().strip_prefix("- ")?
                } else if indent_of(line) == key_indent && !line.trim_start().starts_with('#') {
                    line.trim_start()
                } else {
                    return None;
                };
                entry.split_once(':').map(|(key, _)| key.trim().to_string())
            })
            .collect()
    }

    /// Everything in a step EXCEPT its `run:` body: the shape the body travels
    /// in, dedented so two lanes in differently-indented files compare.
    ///
    /// The per-lane floor's VALUE is replaced rather than dropped, because 8 and
    /// 16 are the one difference between these steps that is intended — while
    /// losing the key altogether is not, and still shows up as a difference.
    fn preflight_step_shape(step: &str) -> String {
        let lines: Vec<&str> = step.lines().collect();
        let Some(first) = lines.first() else {
            return String::new();
        };
        let pad = indent_of(first);
        let run_at = lines.iter().position(|l| l.trim() == "run: |");
        let run_indent = run_at.map(|at| indent_of(lines[at]));
        let mut shape = Vec::new();
        for (i, line) in lines.iter().enumerate() {
            if line.trim().is_empty() || line.trim_start().starts_with('#') {
                continue;
            }
            // Drop the body, keep the `run: |` key that introduces it: the
            // bodies are compared to each other separately.
            if let (Some(at), Some(run_indent)) = (run_at, run_indent)
                && i > at
                && indent_of(line) > run_indent
            {
                continue;
            }
            let line = if line.len() > pad {
                &line[pad..]
            } else {
                line.trim_start()
            };
            match line.split_once(':') {
                Some((key, _)) if key.trim() == "GPU_PREFLIGHT_MIN_FREE_GIB" => {
                    shape.push(format!("{key}: <per-lane floor>"));
                }
                _ => shape.push(line.to_string()),
            }
        }
        shape.join("\n")
    }

    /// Where two line-oriented texts first differ, phrased for a failure
    /// message and naming which file each side came from; `None` when they
    /// are equal.
    fn first_line_difference(a_name: &str, a: &str, b_name: &str, b: &str) -> Option<String> {
        if a == b {
            return None;
        }
        let a_lines: Vec<&str> = a.lines().collect();
        let b_lines: Vec<&str> = b.lines().collect();
        Some(
            match a_lines.iter().zip(&b_lines).position(|(x, y)| x != y) {
                Some(i) => format!(
                    "first difference at body line {}:\n  {a_name}: {:?}\n  {b_name}: {:?}",
                    i + 1,
                    a_lines[i],
                    b_lines[i]
                ),
                None if a_lines.len() != b_lines.len() => format!(
                    "every shared line matches, but {a_name} has {} lines and {b_name} has {}",
                    a_lines.len(),
                    b_lines.len()
                ),
                None => "the bodies differ only in line endings".to_string(),
            },
        )
    }

    fn dedent(body: &[&str]) -> Option<String> {
        let pad = body
            .iter()
            .filter(|l| !l.trim().is_empty())
            .map(|l| indent_of(l))
            .min()?;
        let dedented: Vec<&str> = body
            .iter()
            .map(|l| if l.len() > pad { &l[pad..] } else { l.trim() })
            .collect();
        Some(dedented.join("\n") + "\n")
    }

    /// The POSIX-shell body a preflight step actually runs, dedented.
    ///
    /// Two shapes carry shell: a plain `run: |` step, and the WSL lanes, which
    /// hand a here-string to `Invoke-WslBash.ps1`. A step that is PowerShell end
    /// to end yields `None`; `preflight_powershell_script` carries those. Like
    /// every caller of [`run_block`], only a block-scalar `run:` is read, and a
    /// folded `>` one line by line, without folding.
    fn preflight_shell_script(step: &str) -> Option<String> {
        let body = run_block(step)?;
        let body = match body
            .iter()
            .position(|l| l.trim_end().ends_with("-Script @'"))
        {
            Some(open) => {
                let close = body.iter().position(|l| l.trim() == "'@")?;
                body[open + 1..close].to_vec()
            }
            None if step.contains("shell: powershell") => return None,
            None => body,
        };
        dedent(&body)
    }

    /// The PowerShell body a preflight step runs, for the steps that are
    /// PowerShell end to end.
    ///
    /// The WSL lanes are excluded deliberately: their PowerShell is a wrapper
    /// around a bash here-string that `preflight_shell_script` already carries.
    /// Without this the Windows-native blocks are invisible to the drift check
    /// below — reproducing, on the test side, the very gap that let one of the
    /// six production blocks sit un-converted.
    fn preflight_powershell_script(step: &str) -> Option<String> {
        if !step.contains("shell: powershell") || step.contains("-Script @'") {
            return None;
        }
        dedent(&run_block(step)?)
    }

    /// The shell options a lane's body actually runs under in CI.
    ///
    /// Driving a lane under the wrong ones tests a shell production never uses,
    /// which is how a script can pass here and abort on a runner.
    #[cfg(unix)]
    #[derive(Clone, Copy)]
    enum PreflightShell {
        /// A plain `run:` step, which GitHub runs as `bash -e {0}` — `-e` but,
        /// unlike an explicit `shell: bash`, no pipefail.
        DefaultRunStep,
        /// The WSL lanes pass their body to `Invoke-WslBash.ps1` *without*
        /// `-PipeFail`, which execs a bare `bash <file>`: no `-e` either.
        WslBareBash,
    }

    /// The shared bash preflight every native Linux lane delegates to (#446,
    /// #294), as the workflows name it.
    const SHARED_PREFLIGHT: &str = ".github/scripts/gpu-preflight.sh";

    /// The host baseline the shared preflight runs first, as it names it.
    const HOST_BASELINE: &str = ".github/scripts/host-baseline.sh";

    /// That script's source.
    fn shared_preflight_script() -> String {
        let p = repo_root().join(SHARED_PREFLIGHT);
        std::fs::read_to_string(&p).unwrap_or_else(|e| panic!("reading {}: {e}", p.display()))
    }

    /// Whether this preflight guards an APU lane (the 8 GiB floor) rather than a
    /// discrete card (16 GiB).
    ///
    /// Three spellings, because the floor reaches the three surviving block
    /// shapes differently: a step-level `env:` key on the lanes that delegate to
    /// the shared script, a `${…:-8}` default in the WSL advisory bodies, and a
    /// PowerShell `else { 8 }` on the Windows-native ones.
    ///
    /// None of the three is a substring search over the raw step any more. The
    /// `env:` one is a parsed lookup compared EXACTLY, and the other two run
    /// over the body with comments stripped — a step whose floor is commented
    /// out is not an APU lane that set 8, it is a lane running the script's
    /// discrete 16 GiB default on hardware that can never clear it.
    fn is_apu_preflight(step: &str) -> bool {
        if let Some(floor) = preflight_floor(step) {
            return floor == "8";
        }
        let body = preflight_body_code(step);
        body.contains("GPU_PREFLIGHT_MIN_FREE_GIB:-8") || body.contains("else { 8 }")
    }

    /// `CARVEOUT_MAX_MIB` in MiB, read from the harness source as text.
    ///
    /// Read as text rather than imported: `xtask` has no edge to `e2e-cucumber`
    /// and this check is not a reason to add one. Only the two spellings the
    /// constant can reasonably take are understood, `<n> * 1024` and a bare
    /// number, and anything else fails loudly instead of guessing.
    fn carveout_max_mib(source: &str) -> u64 {
        let line = source
            .lines()
            .find(|l| {
                l.trim_start()
                    .starts_with("pub const CARVEOUT_MAX_MIB: u64 =")
            })
            .expect("device_memory.rs declares `pub const CARVEOUT_MAX_MIB: u64 = ...;`");
        let expr = line
            .split_once('=')
            .and_then(|(_, rhs)| rhs.split_once(';'))
            .map(|(expr, _)| expr.trim().replace('_', ""))
            .expect("the constant's value ends in a semicolon");
        let number = |s: &str| {
            s.trim()
                .parse::<u64>()
                .unwrap_or_else(|_| panic!("cannot read {s:?} in `{expr}` as a number"))
        };
        match expr.split_once('*') {
            Some((a, b)) => number(a) * number(b),
            None => number(&expr),
        }
    }

    #[test]
    fn carveout_max_mib_reads_both_spellings() {
        let spelled = |v: &str| format!("/// doc\npub const CARVEOUT_MAX_MIB: u64 = {v};\n");
        assert_eq!(carveout_max_mib(&spelled("8 * 1024")), 8192);
        assert_eq!(carveout_max_mib(&spelled("8192")), 8192);
        assert_eq!(carveout_max_mib(&spelled("8_192")), 8192);
    }

    #[test]
    fn the_serve_drain_carveout_limit_is_the_apu_lanes_preflight_floor() {
        // The serve drain wait (`tests/e2e-cucumber/src/device_memory.rs`) treats
        // a VRAM total under `CARVEOUT_MAX_MIB` as an APU's BIOS carveout and
        // judges GTT instead. Its doc says that limit is the floor the APU lanes
        // pass as `GPU_PREFLIGHT_MIN_FREE_GIB`, and nothing tied the two together:
        // moving either one left the other quietly wrong, with every unit test
        // green. A raised limit would send a small discrete card to GTT; a lowered
        // floor with the limit left behind would judge a real carveout by VRAM.
        //
        // The APU floor is the smallest one any lane sets (the discrete lanes set
        // a larger one), so this follows the lanes rather than a copy of 8.
        let mut floors_gib = Vec::new();
        for (_, text) in self_hosted_workflows() {
            for step in gpu_preflight_steps(&text) {
                if let Some(floor) = preflight_floor(&step) {
                    floors_gib.push(floor.parse::<u64>().unwrap_or_else(|_| {
                        panic!("a preflight floor of {floor:?} is not a whole number of GiB")
                    }));
                }
            }
        }
        let apu_floor_gib = *floors_gib
            .iter()
            .min()
            .expect("the self-hosted lanes set a preflight floor");
        let source =
            std::fs::read_to_string(repo_root().join("tests/e2e-cucumber/src/device_memory.rs"))
                .expect("reading tests/e2e-cucumber/src/device_memory.rs");
        assert_eq!(
            carveout_max_mib(&source),
            apu_floor_gib * 1024,
            "CARVEOUT_MAX_MIB no longer equals the APU lanes' GPU_PREFLIGHT_MIN_FREE_GIB \
             ({apu_floor_gib} GiB); change them together, or the serve drain wait picks \
             the wrong memory pool"
        );
    }

    #[test]
    fn every_apu_preflight_block_measures_the_gtt_pool() {
        // A gfx1151 APU reports its BIOS carveout as VRAM total — 512 MiB on the
        // hosts these lanes run on — while the engine allocates from GTT-backed
        // system RAM. A floor applied to VRAM there can never be cleared, so the
        // lane fails on every healthy host. Six blocks guard that hardware class
        // and one was missed when the other five were converted; this is what
        // makes the next copy-paste fail loudly rather than months later.
        //
        // A block satisfies this either by querying both pools itself or by
        // delegating to the shared script, which is then asserted to query them.
        // Delegation is accepted rather than waived: the one-line lanes carry no
        // query to inspect, and demanding the literal there would have forced
        // the shared script's extraction to leave the text behind as a comment —
        // a string this test would then happily match in a lane that does
        // nothing.
        let mut checked = 0;
        let mut delegating = 0;
        for (workflow, text) in self_hosted_workflows() {
            for step in gpu_preflight_steps(&text)
                .iter()
                .filter(|s| is_apu_preflight(s))
            {
                if step.contains(SHARED_PREFLIGHT) {
                    delegating += 1;
                } else {
                    assert!(
                        step.contains("showmeminfo vram gtt"),
                        "{workflow}: an APU-class GPU preflight neither queries both pools \
                         nor delegates to {SHARED_PREFLIGHT}; on a small-carveout gfx1151 \
                         host it can never clear its own floor"
                    );
                }
                checked += 1;
            }
        }
        assert!(
            delegating >= 2,
            "no APU lane delegates to {SHARED_PREFLIGHT} any more ({delegating} found) — if \
             that was deliberate this test is now checking a shape nothing uses"
        );
        assert!(
            shared_preflight_script().contains("showmeminfo vram gtt"),
            "{SHARED_PREFLIGHT} no longer queries the GTT pool, so every lane delegating to \
             it fails on a small-carveout gfx1151 host"
        );
        assert!(
            checked >= 6,
            "expected at least six APU-class preflight blocks, found {checked} — if a lane \
             was removed update this floor, otherwise the extractor has stopped matching"
        );
    }

    #[test]
    fn every_native_linux_preflight_delegates_to_the_shared_script() {
        // What the deduplication (#294) actually bought, and the only thing
        // keeping the next #446 from landing seven times: the seven native Linux
        // preflights are now one script plus a floor. The drift test below can no
        // longer catch a block left behind, because a block left behind would
        // carry its own body and simply not be compared against anything.
        //
        // Derived from the lanes rather than listed, so a new one is covered the
        // day it lands. The two WSL advisory bodies are excluded by name: they
        // warn where these fail, which is a different contract, not a copy. The
        // two Windows-native blocks are PowerShell and have no bash to run.
        let mut delegating = 0;
        for (workflow, text) in self_hosted_workflows() {
            for step in gpu_preflight_steps(&text) {
                if preflight_powershell_script(&step).is_some() || step.contains("-Script @'") {
                    continue;
                }
                assert!(
                    step.contains(SHARED_PREFLIGHT),
                    "{workflow} has a native Linux GPU preflight with its own inline body \
                     instead of delegating to {SHARED_PREFLIGHT}; that is the duplication \
                     #294 removed, and a fix to the gate will now miss this lane"
                );
                // Compared as a PARSED VALUE, not found as a substring. `16` is
                // a substring of `160`, and a search over the whole step is
                // satisfied by `# GPU_PREFLIGHT_MIN_FREE_GIB: 8` — a commented
                // key, which leaves the lane on the script's 16 GiB default.
                // Both mutations passed this assertion while producing exactly
                // the state its message says cannot happen.
                let floor = preflight_floor(&step);
                assert!(
                    matches!(floor.as_deref(), Some("8" | "16")),
                    "{workflow} delegates to {SHARED_PREFLIGHT} without naming its own \
                     floor in `env:` (found {floor:?}, expected the APU's 8 or a \
                     discrete card's 16); the lane would then silently inherit the \
                     script's default rather than the value its hardware was sized for"
                );
                delegating += 1;
            }
        }
        assert_eq!(
            delegating, 2,
            "expected the two native Linux preflight lanes to delegate to \
             {SHARED_PREFLIGHT} — if a lane was added or removed, update this count"
        );
    }

    #[test]
    fn every_native_linux_preflight_delegates_in_the_same_shape() {
        // The test above asks whether each lane MENTIONS the shared script; this
        // asks whether that is all it does. The gap between the two is exactly
        // where re-inlining drift grows back: a lane that keeps the delegation
        // and adds a line of its own above it — one more `pkill -f`, a lane-local
        // retry, a second floor — satisfies `step.contains(SHARED_PREFLIGHT)`
        // and the floor check and leaves that test green, while the seven bodies
        // are no longer one body. That is how the original six inline copies
        // diverged from their PowerShell mirrors: nothing compared them to each
        // other, only to a substring.
        //
        // So compare the bodies to EACH OTHER, the way `apu_preflight_twins_do_
        // not_drift` and `both_wsl_lanes_settle_the_clock_before_running_the_
        // suite` pin their pairs, and then pin the shape they agree on: a single
        // `bash <script>` line and nothing else. Equality alone would be
        // satisfied by seven identically re-inlined copies; the shape assertion
        // alone would not notice six of seven.
        //
        // The per-lane floor's VALUE is deliberately not part of this
        // comparison — 8 and 16 are the one intended difference — but
        // everything else outside the body IS. Comparing only the `run:` body
        // leaves the whole rest of the step free to drift, and the drift that
        // fits there is worse than the drift that fits in the body: measured,
        // each of `continue-on-error: true`, `if: false` and a second
        // `GPU_PREFLIGHT_CEILING_SECS: 1` env key on ONE lane left the
        // body-only comparison green. The first turns a required gate into an
        // advisory one — the gate still runs, still goes red, and the job
        // carries on — which is indistinguishable from deleting it.
        let mut bodies: Vec<(String, String)> = Vec::new();
        let mut shapes: Vec<(String, String)> = Vec::new();
        for (workflow, text) in self_hosted_workflows() {
            for (i, step) in gpu_preflight_steps(&text).iter().enumerate() {
                if preflight_powershell_script(step).is_some() || step.contains("-Script @'") {
                    continue;
                }
                let name = format!("{workflow} GPU preflight #{i}");
                let body = preflight_shell_script(step)
                    .unwrap_or_else(|| panic!("{name} carries no `run: |` body"));
                // Pinned per lane as well as compared across them: seven lanes
                // that ALL grew `continue-on-error: true` would still agree
                // with each other.
                assert_eq!(
                    step_keys(step),
                    ["name", "env", "run"],
                    "{name} is no longer just a named, floor-carrying delegation: a \
                     preflight that also sets `if:` or `continue-on-error:` is a gate \
                     the job can skip or survive, which is the one failure mode a \
                     required gate has"
                );
                assert_eq!(
                    step_env(step).keys().collect::<Vec<_>>(),
                    ["GPU_PREFLIGHT_MIN_FREE_GIB"],
                    "{name} sets step environment beyond its floor; a lane-local \
                     ceiling or marker is a second gate configured where the shared \
                     script cannot see it, and the next fix to it lands seven times again"
                );
                shapes.push((name.clone(), preflight_step_shape(step)));
                bodies.push((name, body));
            }
        }
        assert_eq!(
            bodies.len(),
            2,
            "expected two native Linux preflight bodies to compare, found {} — \
             if a lane was added or removed, update this count",
            bodies.len()
        );
        let (first_name, first) = bodies
            .first()
            .expect("at least one native preflight")
            .clone();
        for (name, body) in &bodies[1..] {
            if let Some(diff) = first_line_difference(&first_name, &first, name, body) {
                panic!(
                    "the native Linux GPU preflights no longer invoke \
                     {SHARED_PREFLIGHT} identically — a lane has grown a body of its \
                     own again, which is the duplication #294 removed and the drift \
                     #446 was caused by; {diff}"
                );
            }
        }
        assert_eq!(
            first.trim_end(),
            format!("bash {SHARED_PREFLIGHT}"),
            "the native Linux GPU preflight bodies agree with each other but are no \
             longer a lone delegation to {SHARED_PREFLIGHT}; whatever they now also \
             do is a second gate living in the workflows, where the next fix to it \
             has to land seven times again"
        );
        let (first_name, first) = shapes
            .first()
            .expect("at least one native preflight")
            .clone();
        for (name, shape) in &shapes[1..] {
            if let Some(diff) = first_line_difference(&first_name, &first, name, shape) {
                panic!(
                    "the native Linux GPU preflights agree on their bodies but no longer \
                     on the step AROUND the body — one lane runs {SHARED_PREFLIGHT} under \
                     conditions, error handling or environment the other seven do not, so \
                     the seven are one gate in name only; {diff}"
                );
            }
        }
    }

    #[test]
    fn the_shared_preflight_asserts_no_leaked_engine_process_survives() {
        // #446: the free-memory floor is a fixed 8/16 GiB against pools of ~62
        // and 192 GiB, so it only trips near exhaustion — a leftover
        // llama-server holding 10-20 GiB clears every lane. The process
        // assertion is what actually catches that, and it is one line in one
        // file: deleting it leaves every other test here green, because they all
        // drive memory readings.
        //
        // The shape is pinned here; `apu_preflight_gates_on_the_pool_the_engine
        // _uses` drives it against a reclaim stub that reports survivors, which
        // is what proves it can fail.
        //
        // MATCHED ON THE CALL, not on the flag's name anywhere in the file, and
        // this is the second time round on exactly that distinction. Filtering
        // comments was the first fix: the script's header explains the mode by
        // name, so a whole-file `contains("--assert-clear")` stayed satisfied
        // after the call was gone. Then the timeout fix added a NON-comment
        // `echo "::error::… (reclaim-gpu.sh --assert-clear) did not finish…"`,
        // which contains the flag too — and the filtered search could not fail
        // again. Prose about a call is not a call; the only thing worth
        // asserting is the invocation, so that is what is matched.
        let script = shared_preflight_script();
        let code_lines: Vec<&str> = script
            .lines()
            .filter(|l| !l.trim_start().starts_with('#'))
            .collect();
        let calls: Vec<&str> = code_lines
            .iter()
            .map(|l| l.trim())
            .filter(|l| l.contains(r#"bash "${RECLAIM_SCRIPT}" --assert-clear"#))
            .collect();
        assert!(
            !calls.is_empty(),
            "{SHARED_PREFLIGHT} no longer RUNS `reclaim-gpu.sh --assert-clear` (it may still \
             describe it, and its own error message quotes the flag); the gate is back to a \
             fixed free-memory floor, which on these pools only trips near exhaustion (#446)"
        );
        let code: String = code_lines.join("\n");
        // The floor is a BACKSTOP, not a thing the process check replaced: it is
        // the only one of the two that can see a non-E2E tenant exhausting a
        // shared host. Losing it silently would be the opposite half of #446.
        assert!(
            code.contains("never dropped below the floor"),
            "{SHARED_PREFLIGHT} no longer applies a free-memory floor; the process \
             assertion cannot see a non-E2E tenant exhausting a shared host (#446)"
        );
        // The gate must be BOUNDED, like every rocm-smi call in this script. Its
        // scan reads /proc/<pid>/cmdline for every process, and a holder wedged
        // in uninterruptible sleep can block that read — the same condition the
        // gate fires on, so the hang risk is correlated with the detection.
        // Unbounded, the one step added to stop a job hanging to its cap is the
        // step that hangs to it. `preflight_bounds_the_leaked_process_scan`
        // drives this for real; this names the loss immediately rather than by
        // a case that takes a minute to go red.
        assert!(
            calls.iter().all(|l| l.starts_with("timeout 15 bash")),
            "{SHARED_PREFLIGHT} does not invoke `reclaim-gpu.sh --assert-clear` as a plain, \
             `timeout 15`-bounded command — it is either unbounded, in which case a stalled \
             /proc scan rides to the job's own cap instead of failing fast, or guarded by \
             something that can skip it. Found: {calls:?}"
        );
        // …and the bound must FAIL the gate. `timeout` reports expiry as 124,
        // and a scan that could not finish is not evidence of a clear host.
        // Without this, `|| true`-ing the call away would still satisfy the
        // check above while turning every hang into a silent pass.
        assert!(
            code.contains(r#""${assert_rc}" -eq 124"#),
            "{SHARED_PREFLIGHT} bounds the leaked-process scan but does not handle \
             `timeout`'s expiry code (124) distinctly; a scan that never finished must \
             fail the gate with its own reason, not pass or be reported as a survivor"
        );
        // …and so must every OTHER non-zero code. 1 is the only one that means
        // the scan ran and named somebody; 127 (no such script) and 2 (a flag
        // reclaim-gpu.sh does not dispatch — what deleting its `--assert-clear`
        // arm produces) are not survivors and must not be reported as one.
        // `preflight_distinguishes_a_scan_that_never_ran_from_a_survivor` drives
        // both for real.
        assert!(
            code.contains(r#""${assert_rc}" -eq 1"#),
            "{SHARED_PREFLIGHT} treats every non-124 failure of the leaked-process scan as \
             a surviving process; a missing script or an undispatched flag then fails the \
             lane with 'a leaked E2E engine process is still holding it (listed above)' \
             and nothing listed above"
        );
    }

    /// Both WSL2 lanes must settle the clock before anything times a scenario.
    ///
    /// cucumber measures scenario durations by subtracting `SystemTime` stamps, so
    /// a guest whose clock steps backwards mid-run kills the suite (#455 makes that
    /// survivable; this keeps the durations real). The hazard is invisible: the
    /// step's absence breaks nothing that any other test here observes: a clock
    /// that never steps backwards on a given night passes the lane either way.
    ///
    /// Steps are matched as WHOLE LINES, not found as substrings of the job: the
    /// surrounding comments discuss the clock at length, and a comment line that
    /// happened to embed the step's text would otherwise keep this satisfied after
    /// the step itself was deleted — exactly the failure this pins.
    ///
    /// The two copies' `run:` bodies are also compared byte for byte, after
    /// dedenting. They are kept in sync by hand until the lanes are deduplicated
    /// (#294), and presence and order say nothing about what each copy runs —
    /// the same drift `apu_preflight_twins_do_not_drift` once caught too late.
    /// Equality pins only that the two lanes agree, not that either body still
    /// does the work: both gutted to an identical `echo hi` would pass.
    #[test]
    fn both_wsl_lanes_settle_the_clock_before_running_the_suite() {
        const STEP: &str = "      - name: Settle the clock before anything times a scenario";
        let mut bodies = Vec::new();
        for (workflow, job, suite_step) in [
            (
                "e2e-selfhosted.yml",
                "  e2e-wsl:",
                "      - name: Run E2E tests on Strix Halo WSL2",
            ),
            (
                "nightly.yml",
                "  e2e-wsl-nightly:",
                "      - name: Run E2E tests on Strix Halo WSL2 (incl. nightly-only)",
            ),
        ] {
            let job_block = nested_block(&read_workflow(workflow), job);
            let lines: Vec<&str> = job_block.lines().collect();
            let settle = lines.iter().position(|l| *l == STEP).unwrap_or_else(|| {
                panic!(
                    "{workflow}'s `{job}` has no clock-settling step — a fresh WSL2 guest \
                     steps its clock backwards mid-run and cucumber subtracts SystemTime \
                     stamps, so the durations that lane reports become fiction"
                )
            });
            let suite = lines
                .iter()
                .position(|l| *l == suite_step)
                .unwrap_or_else(|| panic!("{workflow}'s `{job}` no longer runs `{suite_step}`"));
            assert!(
                settle < suite,
                "{workflow}'s `{job}` settles the clock AFTER starting the suite — the \
                 correction has to land while nothing is being timed"
            );
            let step = step_block(&lines, settle);
            let body = run_block(&step)
                .and_then(|block| dedent(&block))
                .unwrap_or_else(|| {
                    panic!(
                        "{workflow}'s clock-settling step has no block-scalar `run:` body \
                         (`run: |`, `run: >` and the like are read; a one-line `run:` is not)"
                    )
                });
            bodies.push((workflow, body));
        }
        let [(first, first_body), (second, second_body)] = bodies.as_slice() else {
            unreachable!("exactly two lanes are checked above");
        };
        if let Some(difference) = first_line_difference(first, first_body, second, second_body) {
            panic!(
                "the clock-settling step has drifted between {first} and {second} — the \
                 copies are kept in sync by hand until the lanes are deduplicated (#294); \
                 {difference}"
            );
        }
    }

    #[test]
    fn apu_preflight_twins_do_not_drift() {
        // The nightly lanes are copies of their per-PR twins. One was left on the
        // pre-GTT script while the other five were converted and nothing failed,
        // because every contract test here asserts step names, env keys and
        // labels — never the script body.
        //
        // What this still buys after #446 extracted the native bodies into
        // `.github/scripts/gpu-preflight.sh`: the PowerShell pair, which is
        // genuinely two hand-maintained copies, and the WSL advisory pair, which
        // is another. The native pair now compares two identical one-line
        // delegations, so equality there is trivially true and proves nothing —
        // `every_native_linux_preflight_delegates_to_the_shared_script` is what
        // carries that case, by asserting the delegation rather than the
        // agreement.
        type Extract = fn(&str) -> Option<String>;
        let scripts = |name: &str, extract: Extract| -> Vec<String> {
            gpu_preflight_steps(&read_workflow(name))
                .iter()
                .filter(|s| is_apu_preflight(s))
                .filter_map(|s| extract(s))
                .collect()
        };
        // Both languages, or the check reproduces the bug it exists to catch:
        // the Windows blocks are PowerShell end to end, and an edit landing in
        // only one of the two files would otherwise go unnoticed.
        for (language, extract, want) in [
            ("shell", preflight_shell_script as Extract, 2),
            ("PowerShell", preflight_powershell_script as Extract, 1),
        ] {
            let per_pr = scripts("e2e-selfhosted.yml", extract);
            let nightly = scripts("nightly.yml", extract);
            assert_eq!(
                per_pr.len(),
                want,
                "expected {want} {language} APU preflight block(s) in e2e-selfhosted.yml"
            );
            assert_eq!(
                per_pr.len(),
                nightly.len(),
                "{language} APU preflight count differs"
            );
            for (i, (a, b)) in per_pr.iter().zip(nightly.iter()).enumerate() {
                if let Some(difference) =
                    first_line_difference("e2e-selfhosted.yml", a, "nightly.yml", b)
                {
                    panic!(
                        "{language} APU preflight script #{i} has drifted between \
                         e2e-selfhosted.yml and nightly.yml; {difference}"
                    );
                }
            }
        }
    }

    #[cfg(unix)]
    fn smi_fixture(vram_total: u64, vram_used: u64, gtt: Option<(u64, u64)>) -> String {
        use std::fmt::Write as _;

        let mut s = String::from("===== ROCm System Management Interface =====\n");
        let _ = writeln!(s, "GPU[0]\t\t: VRAM Total Memory (B): {vram_total}");
        let _ = writeln!(s, "GPU[0]\t\t: VRAM Total Used Memory (B): {vram_used}");
        if let Some((total, used)) = gtt {
            let _ = writeln!(s, "GPU[0]\t\t: GTT Total Memory (B): {total}");
            let _ = writeln!(s, "GPU[0]\t\t: GTT Total Used Memory (B): {used}");
        }
        s
    }

    /// A `rocm-smi` stub that answers each `--showmeminfo` shape the preflight
    /// uses: both pools at once, GTT alone, VRAM alone.
    ///
    /// `REJECT_COMBINED` fails the two-pool form the way an older build does —
    /// the case that must still reach GTT through the single-pool query.
    /// `FAIL_GTT` fails the GTT-alone query, which has to stay distinguishable
    /// from a host that answers and simply has no GTT pool (hence the `|| true`
    /// on the `grep`: an absent pool is an empty answer, not a failed call).
    /// `GOOD_CALLS` degrades the tool after N calls, for the polls that have to
    /// survive a reading going away mid-wait.
    #[cfg(unix)]
    const SMI_STUB: &str = r#"#!/bin/sh
n=$(cat "$COUNTER" 2>/dev/null || echo 0)
n=$((n + 1))
echo "$n" > "$COUNTER"
if [ -n "${GOOD_CALLS:-}" ] && [ "$n" -gt "$GOOD_CALLS" ]; then exit 1; fi
case "$*" in
  *vram*gtt*)
    [ "${REJECT_COMBINED:-0}" = 1 ] && exit 1
    cat "$FIXTURE" ;;
  *gtt*)
    [ "${FAIL_GTT:-0}" = 1 ] && exit 1
    grep GTT "$FIXTURE" || true ;;
  *)
    grep -v GTT "$FIXTURE" || true ;;
esac
"#;

    /// Stands in for `scripts/reclaim-gpu.sh`, which a native lane runs with
    /// `--report-holders` when it gives up, and with `--assert-clear` when the
    /// memory floor is satisfied. Without it the call resolves against whatever
    /// directory the test runs from, fails, and neither path is exercised.
    ///
    /// `RECLAIM_ASSERT_FAILS` makes `--assert-clear` report a survivor, the way
    /// the real script does when a leaked engine process outlived the reclaim.
    /// A gate that cannot be driven into its failing state is not tested by any
    /// number of passing cases: without this the preflight's process assertion
    /// could be deleted outright with every case below still green.
    ///
    /// `RECLAIM_ASSERT_HANGS` makes the scan never return, which is the case the
    /// `timeout` bound on that call exists for: `select_leaked` reads
    /// /proc/<pid>/cmdline for every process, and a holder wedged in
    /// uninterruptible sleep can block that read — the very state this gate
    /// fires on.
    ///
    /// `exec`, not a plain `sleep`: the bound's SIGTERM must land on the sleep
    /// itself. Forked, it would be orphaned still holding the captured stdout
    /// pipe, and the harness would block reading it for the full 60s no matter
    /// when the preflight exited — timing the stub instead of the bound.
    #[cfg(unix)]
    const RECLAIM_STUB: &str = r#"#!/bin/sh
echo "reclaim-gpu.sh stub called: $*"
if [ "$1" = "--report-holders" ] && [ "${RECLAIM_HOLDERS_HANGS:-0}" = 1 ]; then
  exec sleep 60
fi
if [ "$1" = "--assert-clear" ] && [ "${RECLAIM_ASSERT_HANGS:-0}" = 1 ]; then
  exec sleep 60
fi
if [ "$1" = "--assert-clear" ] && [ "${RECLAIM_ASSERT_RC:-0}" != 0 ]; then
  exit "${RECLAIM_ASSERT_RC}"
fi
if [ "$1" = "--assert-clear" ] && [ "${RECLAIM_ASSERT_FAILS:-0}" = 1 ]; then
  echo "assert-clear: leaked E2E engine process(es) still holding the GPU:" >&2
  echo "  pid=4242 cmd=/e2e-prewarm/bin/llama-server" >&2
  exit 1
fi
"#;

    /// Stands in for `.github/scripts/host-baseline.sh`, which the shared
    /// preflight runs before either GPU gate. These cases are about the GPU
    /// gates, so it passes unless `HOST_BASELINE_RC` says otherwise; what the
    /// real script decides is `host_baseline_contract.rs`'s to drive.
    ///
    /// `BASELINE_COUNTER` names a file it appends one line to per call, so a
    /// case can count how often the preflight ran it. `HOST_BASELINE_HANGS`
    /// makes it never return, for the `timeout` bound on that call; `exec`
    /// for the reason `RECLAIM_STUB` gives.
    #[cfg(unix)]
    const HOST_BASELINE_STUB: &str = r#"#!/bin/sh
echo "host-baseline.sh stub called"
if [ -n "${BASELINE_COUNTER:-}" ]; then echo call >> "$BASELINE_COUNTER"; fi
if [ "${HOST_BASELINE_HANGS:-0}" = 1 ]; then exec sleep 60; fi
rc="${HOST_BASELINE_RC:-0}"
if [ "$rc" != 0 ]; then
  echo "::error::host baseline not met: stubbed shortfall"
fi
exit "$rc"
"#;

    /// What a lane logs when it reached the step that names what holds the GPU.
    #[cfg(unix)]
    const REPORTED_HOLDERS: &str = "reclaim-gpu.sh stub called: --report-holders";

    /// A preflight's exit code, or a panic naming the signal that killed it:
    /// `code()` is `None` exactly when there is no code to report.
    #[cfg(unix)]
    fn exit_code(status: std::process::ExitStatus, what: &str) -> i32 {
        use std::os::unix::process::ExitStatusExt;

        status.code().unwrap_or_else(|| {
            panic!(
                "{what} exited with no status code: killed by signal {:?}",
                status.signal()
            )
        })
    }

    /// Run a preflight script against fixture `rocm-smi` output, returning its
    /// exit code and everything it logged. `rocm-smi` is stubbed on `PATH`;
    /// nothing touches a real GPU.
    ///
    /// `shell` decides how the body is invoked, so each lane is driven the way
    /// CI drives it rather than under whichever options happen to be stricter.
    #[cfg(unix)]
    fn run_preflight(
        script: &str,
        shell: PreflightShell,
        fixture: &str,
        env: &[(&str, &str)],
    ) -> (i32, String) {
        run_preflight_with_reclaim(script, shell, fixture, env, RECLAIM_STUB)
    }

    /// As `run_preflight`, but with the `scripts/reclaim-gpu.sh` the preflight
    /// finds supplied by the caller.
    ///
    /// Every case but one plants `RECLAIM_STUB`, which is what makes the gate's
    /// outcomes drivable. `preflight_runs_the_real_reclaim_assert_clear` plants
    /// the REAL script instead, because a stub cannot show that the two agree
    /// about how the mode is spelled, what it exits, or that the dispatch arm
    /// for it exists at all.
    #[cfg(unix)]
    fn run_preflight_with_reclaim(
        script: &str,
        shell: PreflightShell,
        fixture: &str,
        env: &[(&str, &str)],
        reclaim: &str,
    ) -> (i32, String) {
        run_preflight_with_scripts(
            script,
            shell,
            fixture,
            env,
            reclaim,
            Some(HOST_BASELINE_STUB),
        )
    }

    /// As `run_preflight_with_reclaim`, but with the
    /// `.github/scripts/host-baseline.sh` the preflight finds supplied by the
    /// caller too, or left out entirely with `None`.
    ///
    /// Three cases call it directly:
    /// `preflight_fails_when_the_host_baseline_could_not_be_run` leaves the
    /// script out, so the "missing script" exit is the real one, and
    /// `preflight_runs_the_real_host_baseline` and
    /// `preflight_stops_on_the_real_host_baseline_below_the_floor` plant the
    /// real script, so the two are shown to agree about how it is invoked and
    /// what it exits, on a host that meets the floor and one below it.
    #[cfg(unix)]
    fn run_preflight_with_scripts(
        script: &str,
        shell: PreflightShell,
        fixture: &str,
        env: &[(&str, &str)],
        reclaim: &str,
        baseline: Option<&str>,
    ) -> (i32, String) {
        use rocm_core::fake_executable::write_fake_executable;

        let dir = tempfile::tempdir().expect("temp dir");
        let fixture_path = dir.path().join("smi.txt");
        let script_path = dir.path().join("preflight.sh");
        let stub = dir.path().join("rocm-smi");
        std::fs::write(&fixture_path, fixture).expect("write fixture");
        std::fs::write(&script_path, script).expect("write script");
        write_fake_executable(&stub, SMI_STUB)
            .expect("plant the fake rocm-smi for the bash/sh preflight");
        // The lanes name `scripts/reclaim-gpu.sh` relative to the checkout, so
        // run from a directory that has one.
        std::fs::create_dir(dir.path().join("scripts")).expect("scripts dir");
        std::fs::write(dir.path().join("scripts/reclaim-gpu.sh"), reclaim)
            .expect("write reclaim-gpu.sh");
        // …and the host baseline the shared script runs first, named the same
        // way.
        if let Some(baseline) = baseline {
            std::fs::create_dir_all(dir.path().join(".github/scripts")).expect("baseline dir");
            std::fs::write(dir.path().join(HOST_BASELINE), baseline)
                .expect("write host-baseline.sh");
        }

        let path = format!(
            "{}:{}",
            dir.path().display(),
            std::env::var("PATH").unwrap_or_default()
        );
        let mut cmd = std::process::Command::new("bash");
        if matches!(shell, PreflightShell::DefaultRunStep) {
            cmd.arg("-e");
        }
        let out = cmd
            .arg(&script_path)
            .current_dir(dir.path())
            .env("PATH", path)
            .env("FIXTURE", &fixture_path)
            .env("COUNTER", dir.path().join("calls"))
            // One poll, then the script's own 5s backoff ends the loop. Cases
            // that need a second poll raise this.
            .env("GPU_PREFLIGHT_CEILING_SECS", "1")
            // The APU floor, which the two advisory bodies default to and the
            // shared script does not: it defaults to the discrete 16 and the APU
            // lanes set this. Supplied here so all three are driven at the same
            // floor and a case's expectations mean one thing; a case needing the
            // discrete floor overrides it through `env`.
            .env("GPU_PREFLIGHT_MIN_FREE_GIB", "8")
            .envs(env.iter().copied())
            .output()
            .expect("running the preflight script");
        let mut log = String::from_utf8_lossy(&out.stdout).into_owned();
        log.push_str(&String::from_utf8_lossy(&out.stderr));
        (exit_code(out.status, "preflight"), log)
    }

    /// The two hard-failing shell bodies an APU lane can run: the shared script
    /// every native Linux lane delegates to, and `e2e-selfhosted.yml`'s advisory
    /// WSL body.
    ///
    /// The native side is read from the FILE rather than extracted from the
    /// workflow, because since #446 the step's own body is one line that runs
    /// it. Driving that line from a scratch tree would test the delegation and
    /// nothing else;
    /// `every_native_linux_preflight_delegates_to_the_shared_script` pins the
    /// delegation, and this pins what it delegates to.
    #[cfg(unix)]
    fn apu_lanes() -> (String, String) {
        let steps = gpu_preflight_steps(&read_workflow("e2e-selfhosted.yml"));
        let native = shared_preflight_script();
        let advisory = steps
            .iter()
            .filter(|s| s.contains("advisory"))
            .find_map(|s| preflight_shell_script(s))
            .expect("advisory APU preflight shell script");
        (native, advisory)
    }

    /// The Windows-native APU preflight body, which is PowerShell end to end.
    #[cfg(unix)]
    fn windows_apu_lane() -> String {
        gpu_preflight_steps(&read_workflow("e2e-selfhosted.yml"))
            .iter()
            .filter(|s| is_apu_preflight(s))
            .find_map(|s| preflight_powershell_script(s))
            .expect("Windows APU preflight PowerShell script")
    }

    /// Whether GNU `timeout` — which every shell lane wraps `rocm-smi` in — is
    /// available to drive these scripts at all.
    #[cfg(unix)]
    fn has_timeout() -> bool {
        std::process::Command::new("timeout")
            .arg("--version")
            .output()
            .is_ok()
    }

    #[cfg(unix)]
    fn has_pwsh() -> bool {
        std::process::Command::new("pwsh")
            .arg("--version")
            .output()
            .is_ok()
    }

    /// Run the Windows preflight body under `pwsh`, stubbing `rocm-smi` on
    /// `PATH` exactly as the shell lanes do.
    ///
    /// Unix-only because the stub is a `/bin/sh` script; on Windows CI this
    /// block is still covered by the drift and shape checks. `pwsh` ships on
    /// GitHub's Ubuntu images, so this normally runs rather than skips.
    #[cfg(unix)]
    fn run_preflight_pwsh(script: &str, fixture: &str, env: &[(&str, &str)]) -> (i32, String) {
        use rocm_core::fake_executable::write_fake_executable;

        let dir = tempfile::tempdir().expect("temp dir");
        let fixture_path = dir.path().join("smi.txt");
        let script_path = dir.path().join("preflight.ps1");
        let stub = dir.path().join("rocm-smi");
        std::fs::write(&fixture_path, fixture).expect("write fixture");
        std::fs::write(&script_path, script).expect("write script");
        write_fake_executable(&stub, SMI_STUB)
            .expect("plant the fake rocm-smi for the pwsh preflight");

        let path = format!(
            "{}:{}",
            dir.path().display(),
            std::env::var("PATH").unwrap_or_default()
        );
        let out = std::process::Command::new("pwsh")
            .args(["-NoProfile", "-File"])
            .arg(&script_path)
            .env("PATH", path)
            .env("FIXTURE", &fixture_path)
            .env("COUNTER", dir.path().join("calls"))
            .env("GPU_PREFLIGHT_CEILING_SECS", "1")
            .envs(env.iter().copied())
            .output()
            .expect("running the preflight script under pwsh");
        let mut log = String::from_utf8_lossy(&out.stdout).into_owned();
        log.push_str(&String::from_utf8_lossy(&out.stderr));
        (exit_code(out.status, "pwsh preflight"), log)
    }

    /// One host reading, and what each lane must make of it.
    #[cfg(unix)]
    struct GateCase {
        label: &'static str,
        fixture: String,
        env: Vec<(&'static str, &'static str)>,
        /// Exit code, plus phrases the log must carry, for the native lane…
        native: (i32, &'static [&'static str]),
        /// …and for the advisory one.
        advisory: (i32, &'static [&'static str]),
        /// The Windows-native block's verdict, when it differs from `native`.
        ///
        /// `None` means "the same as `native`", which is the usual case: it
        /// guards the same hardware class with the same floor. It is set only
        /// where the two blocks genuinely diverge — the process assertion #446
        /// added, which the PowerShell copy has no bash to run. Stated as an
        /// expectation rather than skipped, so the gap is pinned: if that block
        /// ever grows an equivalent, this case fails and names the reason.
        windows: Option<(i32, &'static [&'static str])>,
    }

    #[cfg(unix)]
    fn assert_gate(lane: &str, case: &str, got: (i32, String), want: (i32, &[&str])) {
        let (code, log) = got;
        assert_eq!(code, want.0, "{lane} preflight, {case} — logged:\n{log}");
        for phrase in want.1 {
            assert!(
                log.contains(phrase),
                "{lane} preflight, {case}: expected {phrase:?} in the log, got:\n{log}"
            );
        }
    }

    #[cfg(unix)]
    #[test]
    fn apu_preflight_gates_on_the_pool_the_engine_uses() {
        const GIB: u64 = 1024 * 1024 * 1024;
        const MIB: u64 = 1024 * 1024;

        // The shape tests above cannot tell a working gate from a broken one:
        // they all pass with the production logic reverted. This drives the real
        // script against fixture tool output instead, which is what distinguishes
        // "measures the right pool" from "passes whenever any pool looks free".
        //
        // Each case pins the reason as well as the exit code. Several branches
        // here exist ONLY to produce an honest reason: deleting the "no GTT
        // pool" bail leaves every exit code untouched and swaps the message back
        // to the false "a serve is likely still holding the GPU" this change
        // exists to stop — invisible to an exit-code-only assertion.
        //
        // All three hard-failing lanes are driven, the Windows one included: it
        // is a third copy of the same logic in another language, and the bug
        // that prompted this work was one copy left behind.
        if !has_timeout() {
            eprintln!("skipping: no `timeout` on PATH (GNU coreutils)");
            return;
        }
        let windows = has_pwsh().then(windows_apu_lane);
        if windows.is_none() {
            eprintln!("skipping the Windows lane: no `pwsh` on PATH");
        }

        let cases = vec![
            GateCase {
                label: "carveout with a free aperture",
                fixture: smi_fixture(512 * MIB, 200 * MIB, Some((62 * GIB, GIB))),
                env: vec![],
                native: (0, &["GPU ready: 61 GiB GTT free"]),
                advisory: (0, &["GPU ready: 61 GiB GTT free"]),
                windows: None,
            },
            // An older rocm-smi rejects `--showmeminfo vram gtt` outright. The
            // single-pool fallback carries no GTT rows, so without a dedicated
            // GTT query this healthy APU would fail as "no GTT pool" — the very
            // false low-memory report this gate exists to stop producing. The
            // separate-query line must appear too: the pool line printed earlier
            // necessarily said `GTT n/a/n/a`, and a log that stops there
            // contradicts the verdict.
            GateCase {
                label: "carveout where rocm-smi rejects the two-pool query",
                fixture: smi_fixture(512 * MIB, 200 * MIB, Some((62 * GIB, GIB))),
                env: vec![("REJECT_COMBINED", "1")],
                native: (
                    0,
                    &[
                        "rocm-smi GTT pool (separate query):",
                        "GPU ready: 61 GiB GTT free",
                    ],
                ),
                advisory: (
                    0,
                    &[
                        "rocm-smi GTT pool (separate query):",
                        "GPU ready: 61 GiB GTT free",
                    ],
                ),
                windows: None,
            },
            GateCase {
                label: "carveout with the aperture pinned by a leftover serve",
                fixture: smi_fixture(512 * MIB, 200 * MIB, Some((62 * GIB, 61 * GIB))),
                env: vec![],
                native: (1, &["GTT never dropped below the floor"]),
                advisory: (1, &["GTT never dropped below the floor"]),
                windows: None,
            },
            GateCase {
                label: "discrete card with VRAM free",
                fixture: smi_fixture(192 * GIB, 10 * GIB, None),
                env: vec![],
                native: (0, &["GPU ready: 182 GiB VRAM free"]),
                advisory: (0, &["GPU ready: 182 GiB VRAM free"]),
                windows: None,
            },
            GateCase {
                label: "discrete card with VRAM held",
                fixture: smi_fixture(192 * GIB, 191 * GIB, None),
                env: vec![],
                native: (1, &["VRAM never dropped below the floor"]),
                advisory: (1, &["VRAM never dropped below the floor"]),
                windows: None,
            },
            // The simplification #446's extraction rests on: ONE script serves
            // both the discrete and the APU lanes because the APU body is a
            // strict superset — a discrete card's VRAM total is far above any
            // floor, so the carveout branch is never entered, and the two-pool
            // query it opens with degrades to the single-pool call the discrete
            // lanes always made. The two cases above cover a rocm-smi that
            // ACCEPTS the two-pool form on a discrete card; this covers one that
            // rejects it, which is the arm that has to fall back. Without it,
            // the degradation is only ever exercised on a carveout fixture and
            // an fallback that mishandled a full-size pool would ship green.
            GateCase {
                label: "discrete card where rocm-smi rejects the two-pool query",
                fixture: smi_fixture(192 * GIB, 10 * GIB, None),
                env: vec![("REJECT_COMBINED", "1")],
                native: (0, &["GPU ready: 182 GiB VRAM free"]),
                advisory: (0, &["GPU ready: 182 GiB VRAM free"]),
                windows: None,
            },
            // The script's 16 GiB default for a discrete card (no workflow lane
            // sets it now; a discrete lane would), driven across its own boundary.
            //
            // Every other discrete fixture here clears or misses the floor by
            // well over a hundred GiB, so the NUMBER never decides anything:
            // change the default of 16 to 8, or to 64, and all of them keep
            // their verdicts. This pair is the only place the value is
            // load-bearing — at 15 GiB free the lane must fail and at 8 it
            // would pass, so a floor that quietly shrank is caught here and
            // nowhere else.
            //
            // Run at the DISCRETE floor, which `run_preflight` does not default
            // to: it supplies the APU's 8 so the three lanes are driven alike,
            // and a case wanting 16 overrides it, as here.
            GateCase {
                label: "discrete card one GiB under the 16 GiB floor",
                fixture: smi_fixture(192 * GIB, 177 * GIB, None),
                env: vec![("GPU_PREFLIGHT_MIN_FREE_GIB", "16")],
                native: (
                    1,
                    &["VRAM never dropped below the floor: only 15 GiB free (< 16 GiB)"],
                ),
                advisory: (
                    1,
                    &[
                        "waiting: 15 GiB VRAM free (< 16 GiB)",
                        "VRAM never dropped below the floor",
                    ],
                ),
                windows: None,
            },
            // The other side of the same boundary, one GiB up. Pins the
            // comparison as `>=` rather than `>`: a card holding exactly the
            // floor satisfies it. Off by that one step the lanes would burn the
            // full ceiling and fail a GPU that is, by their own stated rule,
            // ready — and no fixture above would notice, because none of them
            // land on the number.
            GateCase {
                label: "discrete card exactly at the 16 GiB floor",
                fixture: smi_fixture(192 * GIB, 176 * GIB, None),
                env: vec![("GPU_PREFLIGHT_MIN_FREE_GIB", "16")],
                native: (0, &["GPU ready: 16 GiB VRAM free (>= 16 GiB)"]),
                advisory: (0, &["GPU ready: 16 GiB VRAM free (>= 16 GiB)"]),
                windows: None,
            },
            // A wedged driver must not be read as "this is an APU" and waved
            // through on whatever the other pool reports.
            GateCase {
                label: "zero VRAM total against a healthy aperture",
                fixture: smi_fixture(0, 0, Some((62 * GIB, GIB))),
                env: vec![],
                native: (1, &["reported a VRAM total of 0"]),
                advisory: (0, &["no VRAM figures under WSL"]),
                windows: None,
            },
            // The same defect one pool over: a GTT total that parses as zero is
            // a failed reading, not an exhausted aperture. Unguarded it produced
            // `0 GiB free … a serve is likely still holding the GPU` — verbatim
            // the report this change exists to eliminate — and hard-failed the
            // one lane specified never to fail on a host it cannot read.
            GateCase {
                label: "carveout with a GTT total of zero",
                fixture: smi_fixture(512 * MIB, 200 * MIB, Some((0, 0))),
                env: vec![],
                native: (1, &["reported a GTT total of 0"]),
                advisory: (0, &["no usable GTT pool"]),
                windows: None,
            },
            // Nothing measurable: the native lane fails, the advisory lane warns.
            GateCase {
                label: "carveout with no GTT pool reported",
                fixture: smi_fixture(512 * MIB, 200 * MIB, None),
                env: vec![],
                native: (1, &["reported no GTT pool"]),
                advisory: (0, &["no usable GTT pool"]),
                windows: None,
            },
            // A query that failed is not a host without the pool. The aperture
            // is right there in the fixture; only the call for it broke, and
            // saying "no GTT pool" here would report a flake as a hardware fact.
            GateCase {
                label: "carveout where the GTT query itself fails",
                fixture: smi_fixture(512 * MIB, 200 * MIB, Some((62 * GIB, GIB))),
                env: vec![("REJECT_COMBINED", "1"), ("FAIL_GTT", "1")],
                native: (1, &["the GTT query itself failed"]),
                advisory: (0, &["no usable GTT pool"]),
                windows: None,
            },
            // #446. A healthy, nearly-empty aperture — every memory reading in
            // this case says the GPU is free, and the floor passes on the first
            // poll. What is NOT free is the card: a leftover llama-server
            // survived the reclaim step. A fixed 8 GiB floor against 62 GiB
            // cannot express that, and a 10-20 GiB serve clears it on every
            // lane; the process assertion is the only thing here that fails,
            // which is the whole point of adding it.
            //
            // This is also the only case that drives the reclaim stub into its
            // failing state. Delete the `--assert-clear` call from the shared
            // script and every other case below stays green.
            GateCase {
                label: "free aperture but a leaked engine process survived the reclaim",
                fixture: smi_fixture(512 * MIB, 200 * MIB, Some((62 * GIB, GIB))),
                env: vec![("RECLAIM_ASSERT_FAILS", "1")],
                native: (
                    1,
                    &[
                        // The floor WAS satisfied, so this failure cannot be
                        // mistaken for the memory gate firing.
                        "GPU ready: 61 GiB GTT free",
                        "a leaked E2E engine process is still holding it",
                        "pid=4242",
                    ],
                ),
                // The advisory WSL body has no process assertion either, and is
                // specified never to hard-fail; it passes on the reading.
                advisory: (0, &["GPU ready: 61 GiB GTT free"]),
                // The documented Windows gap: memory-only, so it clears a card
                // that is still held. Pinned, not hidden — see the field's doc.
                windows: Some((0, &["GPU ready: 61 GiB GTT free"])),
            },
        ];

        let (native, advisory) = apu_lanes();
        std::thread::scope(|scope| {
            let handles: Vec<_> = cases
                .iter()
                .map(|case| {
                    let (native, advisory, windows) = (&native, &advisory, &windows);
                    scope.spawn(move || {
                        (
                            case,
                            run_preflight(
                                native,
                                PreflightShell::DefaultRunStep,
                                &case.fixture,
                                &case.env,
                            ),
                            run_preflight(
                                advisory,
                                PreflightShell::WslBareBash,
                                &case.fixture,
                                &case.env,
                            ),
                            windows
                                .as_ref()
                                .map(|w| run_preflight_pwsh(w, &case.fixture, &case.env)),
                        )
                    })
                })
                .collect();
            for handle in handles {
                let (case, native, advisory, windows) =
                    handle.join().expect("preflight case thread");
                // A native lane that gives up must also say what holds the card.
                if case.native.0 == 1 {
                    assert!(
                        native.1.contains(REPORTED_HOLDERS),
                        "native preflight, {}: failed without reporting the GPU's \
                         holders, logged:\n{}",
                        case.label,
                        native.1
                    );
                }
                assert_gate("native", case.label, native, case.native);
                assert_gate("advisory", case.label, advisory, case.advisory);
                // The Windows block guards the same hardware class with the
                // same floor, so it owes the same verdicts as the native lane —
                // except where it has been stated not to.
                if let Some(windows) = windows {
                    assert_gate(
                        "Windows",
                        case.label,
                        windows,
                        case.windows.unwrap_or(case.native),
                    );
                }
            }
        });
    }

    /// A scan that never finishes must fail the gate AT THE BOUND.
    ///
    /// The shape test pins that the `timeout` and its 124 branch are present;
    /// only running it shows the bound actually fires, with the reason it is
    /// supposed to give. A timeout nobody has exercised is a timeout nobody
    /// knows works — and this one can never be exercised on live hardware from
    /// per-PR CI, since the lanes that run `--assert-clear` for real are
    /// self-hosted and nightly.
    ///
    /// The stub sleeps 60s against a 15s bound, so the elapsed time separates
    /// "the bound cut it short" from "the scan happened to return": unbounded,
    /// this case takes a full minute AND passes the gate, because the stub then
    /// exits 0. Both halves are asserted.
    ///
    /// Only the native lane is driven. The advisory WSL body and the Windows
    /// block have no process assertion to bound — a gap
    /// `apu_preflight_gates_on_the_pool_the_engine_uses` already pins.
    #[cfg(unix)]
    #[test]
    fn preflight_bounds_the_leaked_process_scan() {
        const GIB: u64 = 1024 * 1024 * 1024;
        const MIB: u64 = 1024 * 1024;

        if !has_timeout() {
            eprintln!("skipping: no `timeout` on PATH (GNU coreutils)");
            return;
        }
        // A healthy, nearly-empty aperture: the memory floor passes on the
        // first poll, so the only thing that can decide this run is the gate.
        let fixture = smi_fixture(512 * MIB, 200 * MIB, Some((62 * GIB, GIB)));
        let started = std::time::Instant::now();
        let (code, log) = run_preflight(
            &shared_preflight_script(),
            PreflightShell::DefaultRunStep,
            &fixture,
            &[("RECLAIM_ASSERT_HANGS", "1")],
        );
        let elapsed = started.elapsed();
        assert_eq!(
            code, 1,
            "a leaked-process scan that never returned must FAIL the preflight: it is not \
             evidence the host is clear. Logged:\n{log}"
        );
        assert!(
            log.contains("GPU ready: 61 GiB GTT free"),
            "the memory floor should have passed before the gate ran, so this failure \
             cannot be confused with the floor firing; logged:\n{log}"
        );
        assert!(
            log.contains("did not finish within 15s"),
            "the preflight failed on a stalled scan but did not say so — a timeout \
             reported as a survivor, or as a generic failure, sends the next reader \
             hunting for a process that was never named. Logged:\n{log}"
        );
        assert!(
            log.contains(REPORTED_HOLDERS),
            "a bounded-out scan still has to name what it could see holding the card; \
             logged:\n{log}"
        );
        assert!(
            elapsed < std::time::Duration::from_secs(45),
            "the preflight took {elapsed:?} against a 15s bound and a stub that sleeps \
             60s: the bound did not cut the scan short"
        );
    }

    /// Whether this host has the procfs `--assert-clear` walks.
    ///
    /// macOS is a `cfg(unix)` target with no `/proc`, where the scan's glob
    /// expands to nothing and every host looks clear. A case driving the real
    /// script has to know the difference between "found no survivor" and "could
    /// not have found one".
    #[cfg(unix)]
    fn has_procfs() -> bool {
        Path::new("/proc/self/cmdline").exists()
    }

    /// Starts a stand-in engine process whose command line begins with
    /// `argv0`, and returns it only once it is seen alive under that name.
    ///
    /// The rule `--assert-clear` applies reads `/proc/<pid>/cmdline`, so the
    /// decoy only has to present the path there. It is `/bin/sh` run under that
    /// argv[0], parked in the `read` builtin on a pipe this test holds.
    ///
    /// Nothing is copied, so nothing depends on how coreutils is built. A copy
    /// of `/bin/sleep` named `llama-server` exits at once on ubuntu-26.04, whose
    /// `/bin/sleep` is the uutils multicall binary (`coreutils: unknown program
    /// 'llama-server'`); and `CommandExt::arg0` on the real `sleep` is no way
    /// out, because uutils dispatches on argv[0] on some targets and on the
    /// executed path on others. Ubuntu's `/bin/sh` is dash, which ignores its
    /// argv[0].
    ///
    /// `read` is a builtin, so the shell forks nothing and killing this one
    /// pid leaves no orphan. If the test dies before killing it, dropping the
    /// `Child` closes the pipe, `read` sees end of file, and the shell exits on
    /// its own.
    #[cfg(unix)]
    fn spawn_decoy_engine(argv0: &Path) -> std::process::Child {
        use std::os::unix::process::CommandExt;
        use std::process::{Command, Stdio};

        let mut child = Command::new("/bin/sh")
            .arg0(argv0)
            .args(["-c", "read -r _"])
            .stdin(Stdio::piped())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .expect("spawn the decoy engine process");
        // Long enough for a decoy that cannot run under this name to have
        // exited: the multicall `sleep` above is gone in a few milliseconds.
        std::thread::sleep(std::time::Duration::from_millis(250));
        let pid = child.id();
        let mut exited = child.try_wait().expect("poll the decoy engine process");
        let cmdline = std::fs::read(format!("/proc/{pid}/cmdline")).unwrap_or_default();
        let named = cmdline
            .split(|&b| b == 0)
            .next()
            .is_some_and(|first| first == argv0.as_os_str().as_encoded_bytes());
        // Polled again when the name is wrong: a decoy that exited between the
        // poll above and the read has an empty command line, and must be
        // reported as having exited rather than as running under another name.
        if exited.is_none() && !named {
            exited = child.try_wait().expect("poll the decoy engine process");
        }
        if exited.is_some() || !named {
            let _ = child.kill();
            let _ = child.wait();
        }
        if let Some(status) = exited {
            panic!(
                "the decoy engine process (pid={pid}) exited at spawn ({status}), so there \
                 is nothing for --assert-clear to find; the runner's `/bin/sh` cannot run \
                 under argv[0] {}. This is the fixture failing, not the gate",
                argv0.display()
            );
        }
        assert!(
            named,
            "the decoy engine process (pid={pid}) is alive but its command line does not \
             start with {}, so the rule cannot match it; read: {:?}",
            argv0.display(),
            String::from_utf8_lossy(&cmdline)
        );
        child
    }

    /// The preflight must run the REAL `reclaim-gpu.sh --assert-clear`, the way
    /// it runs it in CI, in both directions.
    ///
    /// Everything else here plants a stub, and the script's own self-test calls
    /// `assert_clear` as a bash function — so between them nothing crossed the
    /// process boundary the lane actually crosses. Measured: with the
    /// `--assert-clear` arm DELETED from `reclaim-gpu.sh`'s `main`, the entire
    /// suite and the whole self-test stayed green. The script then falls through
    /// to its `unknown argument` arm and exits 2, which the preflight reported
    /// as "a leaked E2E engine process is still holding it (listed above)" with
    /// nothing listed above — a gate that fails every lane, for a reason that is
    /// not true, naming a process that does not exist.
    ///
    /// `RECLAIM_SELFTEST_SCOPE` confines the scan to a decoy under a temp dir,
    /// exactly as the script's own self-test confines its decoys, so this can
    /// run on a shared machine without seeing anybody else's processes — and,
    /// in the clear direction, cannot be satisfied by a host that merely has no
    /// engine running.
    #[cfg(unix)]
    #[test]
    fn preflight_runs_the_real_reclaim_assert_clear() {
        const GIB: u64 = 1024 * 1024 * 1024;
        const MIB: u64 = 1024 * 1024;

        if !has_timeout() {
            eprintln!("skipping: no `timeout` on PATH (GNU coreutils)");
            return;
        }
        if !has_procfs() {
            eprintln!("skipping: no /proc, so `--assert-clear` cannot see any process here");
            return;
        }
        let reclaim_path = repo_root().join("scripts/reclaim-gpu.sh");
        let reclaim = std::fs::read_to_string(&reclaim_path)
            .unwrap_or_else(|e| panic!("reading {}: {e}", reclaim_path.display()));
        // A healthy, nearly-empty aperture: the floor passes on the first poll,
        // so the gate is the only thing that can decide either run.
        let fixture = smi_fixture(512 * MIB, 200 * MIB, Some((62 * GIB, GIB)));
        let scope = tempfile::tempdir().expect("decoy scope dir");
        let scope_arg = scope.path().to_str().expect("utf-8 temp path").to_owned();
        let env = [("RECLAIM_SELFTEST_SCOPE", scope_arg.as_str())];

        let (code, log) = run_preflight_with_reclaim(
            &shared_preflight_script(),
            PreflightShell::DefaultRunStep,
            &fixture,
            &env,
            &reclaim,
        );
        // The scan forks once per /proc entry, so a heavily loaded host can
        // genuinely exceed the 15s bound (measured: ~4s at 2400 pids). That is
        // the bound doing its job, not this contract failing; say so and stop
        // rather than report a slow machine as a broken gate.
        if log.contains("did not finish within 15s") {
            eprintln!("skipping: the real /proc scan did not finish inside the gate's 15s bound");
            return;
        }
        assert_eq!(
            code, 0,
            "the preflight ran the real `reclaim-gpu.sh --assert-clear` against a scope \
             holding nothing and still failed; logged:\n{log}"
        );
        assert!(
            log.contains("assert-clear: no leaked E2E engine processes are running"),
            "the preflight passed without the real script reporting a clear scan — the \
             two disagree about how this mode is spelled or what it prints; logged:\n{log}"
        );

        // argv[0] names an E2E root and an engine marker, which is what the
        // rule matches, and sits under the scope so nothing else can.
        let decoy = scope.path().join("e2e-prewarm/bin/llama-server");
        let mut child = spawn_decoy_engine(&decoy);
        let decoy_pid = child.id();
        let got = run_preflight_with_reclaim(
            &shared_preflight_script(),
            PreflightShell::DefaultRunStep,
            &fixture,
            &env,
            &reclaim,
        );
        // Asked before the kill: a decoy that died during the scan would make
        // a clear verdict correct, and the assertion below would blame the gate.
        let alive_after_scan = matches!(child.try_wait(), Ok(None));
        // Reaped before any assertion: a panic here must not leave the decoy
        // behind on a self-hosted runner, of all things.
        let _ = child.kill();
        let _ = child.wait();
        let (code, log) = got;
        if log.contains("did not finish within 15s") {
            eprintln!("skipping: the real /proc scan did not finish inside the gate's 15s bound");
            return;
        }
        assert!(
            alive_after_scan,
            "the decoy engine process (pid={decoy_pid}) exited while the preflight was \
             scanning, so its verdict says nothing about the gate; logged:\n{log}"
        );
        assert_eq!(
            code, 1,
            "a real leaked engine process was running and the preflight passed; logged:\n{log}"
        );
        assert!(
            log.contains("a leaked E2E engine process is still holding it"),
            "the preflight failed with a survivor present but did not report it as one — \
             which is what any non-zero exit from a script that never ran this mode looks \
             like; logged:\n{log}"
        );
        assert!(
            log.contains(&format!("pid={decoy_pid} ")),
            "the preflight did not name the surviving process (pid={decoy_pid}); an \
             unnamed survivor is the report this gate exists to replace; logged:\n{log}"
        );
    }

    /// An `--assert-clear` that never ran must not be reported as one that
    /// found somebody.
    ///
    /// `timeout` passes the command's own status through, so the preflight sees
    /// 127 for a missing or unreadable `reclaim-gpu.sh` and 2 for a flag the two
    /// scripts disagree about — both of which it used to report as "a leaked
    /// E2E engine process is still holding it (listed above)", with nothing
    /// listed above. Deleting the `--assert-clear` arm from `reclaim-gpu.sh`
    /// produces exactly the 2.
    #[cfg(unix)]
    #[test]
    fn preflight_distinguishes_a_scan_that_never_ran_from_a_survivor() {
        const GIB: u64 = 1024 * 1024 * 1024;
        const MIB: u64 = 1024 * 1024;

        if !has_timeout() {
            eprintln!("skipping: no `timeout` on PATH (GNU coreutils)");
            return;
        }
        let fixture = smi_fixture(512 * MIB, 200 * MIB, Some((62 * GIB, GIB)));
        for rc in ["2", "127"] {
            let (code, log) = run_preflight(
                &shared_preflight_script(),
                PreflightShell::DefaultRunStep,
                &fixture,
                &[("RECLAIM_ASSERT_RC", rc)],
            );
            assert_eq!(
                code, 1,
                "a scan that could not be run is not evidence of a clear host, so the \
                 preflight must fail (reclaim exited {rc}); logged:\n{log}"
            );
            assert!(
                log.contains("could not be run") && log.contains(&format!("exited {rc}")),
                "reclaim exited {rc} — neither clear, nor a survivor, nor the bound — and \
                 the preflight did not say so; logged:\n{log}"
            );
            assert!(
                !log.contains("is still holding it"),
                "reclaim exited {rc} without naming anybody, and the preflight claimed a \
                 leaked process was holding the GPU and 'listed above'; nothing is listed \
                 above, so the lane fails pointing at a process that was never found. \
                 Logged:\n{log}"
            );
        }
    }

    /// A runner below the product's glibc/libstdc++ floor fails the shared
    /// preflight at once, before `rocm-smi` is asked anything.
    ///
    /// The GPU here is healthy and empty, so nothing but the baseline can fail
    /// this run. The passing half shows the baseline runs FIRST, ahead of the
    /// first GPU reading, rather than merely somewhere. That it is not retried
    /// is `preflight_runs_the_host_baseline_once_however_many_polls_it_takes`.
    #[cfg(unix)]
    #[test]
    fn preflight_fails_a_host_below_the_baseline_without_querying_the_gpu() {
        const GIB: u64 = 1024 * 1024 * 1024;
        const MIB: u64 = 1024 * 1024;

        if !has_timeout() {
            eprintln!("skipping: no `timeout` on PATH (GNU coreutils)");
            return;
        }
        let fixture = smi_fixture(512 * MIB, 200 * MIB, Some((62 * GIB, GIB)));
        let dir = tempfile::tempdir().expect("counter dir");
        let counter = dir.path().join("smi-calls");
        let counter_arg = counter.to_str().expect("utf-8 temp path").to_owned();

        let (code, log) = run_preflight(
            &shared_preflight_script(),
            PreflightShell::DefaultRunStep,
            &fixture,
            &[("HOST_BASELINE_RC", "1"), ("COUNTER", counter_arg.as_str())],
        );
        assert_eq!(code, 1, "a host below the baseline passed; logged:\n{log}");
        assert!(
            log.contains("::error::host baseline not met: stubbed shortfall"),
            "the baseline's own verdict is missing from the log:\n{log}"
        );
        assert!(
            !counter.exists(),
            "the preflight queried rocm-smi {} time(s) after the host baseline failed; \
             it must stop at once. Logged:\n{log}",
            std::fs::read_to_string(&counter).unwrap_or_default().trim()
        );
        assert!(
            !log.contains("could not be run"),
            "a baseline that ran and said no was reported as one that never ran:\n{log}"
        );

        let (code, log) = run_preflight(
            &shared_preflight_script(),
            PreflightShell::DefaultRunStep,
            &fixture,
            &[],
        );
        assert_eq!(
            code, 0,
            "a host meeting the baseline failed; logged:\n{log}"
        );
        let baseline = log.find("host-baseline.sh stub called");
        let pools = log.find("rocm-smi pools (used/total bytes)");
        assert!(
            matches!((baseline, pools), (Some(b), Some(p)) if b < p),
            "the host baseline must run before the first GPU reading; logged:\n{log}"
        );
    }

    /// The baseline runs once per preflight, however long the GPU wait goes
    /// on: the floor describes the host, not the moment, so re-asking it each
    /// poll would only spend the ceiling.
    ///
    /// The GPU stays busy (1 GiB of GTT free against the 8 GiB floor) for the
    /// whole 7s ceiling, so the loop polls at least twice — the ceiling
    /// arithmetic is that of
    /// `apu_preflight_verdict_reflects_the_last_completed_reading` — and a
    /// baseline moved inside the loop would be counted once per poll. The
    /// poll count is asserted too, so a ceiling that stopped buying a second
    /// poll fails here instead of passing vacuously.
    #[cfg(unix)]
    #[test]
    fn preflight_runs_the_host_baseline_once_however_many_polls_it_takes() {
        const GIB: u64 = 1024 * 1024 * 1024;
        const MIB: u64 = 1024 * 1024;

        if !has_timeout() {
            eprintln!("skipping: no `timeout` on PATH (GNU coreutils)");
            return;
        }
        let fixture = smi_fixture(512 * MIB, 200 * MIB, Some((62 * GIB, 61 * GIB)));
        let dir = tempfile::tempdir().expect("counter dir");
        let baseline_counter = dir.path().join("baseline-calls");
        let (code, log) = run_preflight(
            &shared_preflight_script(),
            PreflightShell::DefaultRunStep,
            &fixture,
            &[
                (
                    "BASELINE_COUNTER",
                    baseline_counter.to_str().expect("utf-8 temp path"),
                ),
                ("GPU_PREFLIGHT_CEILING_SECS", "7"),
            ],
        );
        assert_eq!(code, 1, "a GPU that never freed up passed; logged:\n{log}");
        let polls = log.matches("waiting: 1 GiB GTT free (< 8 GiB)").count();
        assert!(
            polls >= 2,
            "the wait polled {polls} time(s); this case needs two or more to show anything. \
             Logged:\n{log}"
        );
        let baseline_calls = std::fs::read_to_string(&baseline_counter)
            .unwrap_or_default()
            .lines()
            .count();
        assert_eq!(
            baseline_calls, 1,
            "the host baseline ran {baseline_calls} time(s) across {polls} polls; it must run \
             exactly once. Logged:\n{log}"
        );
    }

    /// A baseline check that never returns is cut off at its 15s bound and
    /// fails the preflight, naming the bound.
    ///
    /// The bound is pinned in the source first, as the reclaim gate's is in
    /// `the_shared_preflight_asserts_no_leaked_engine_process_survives`, so a raised
    /// bound goes red without a run. The run then shows it takes effect: the
    /// stub sleeps 60s, and an elapsed time under 25s separates "the 15s bound
    /// cut it short" from "it happened to return" or from a bound twice as
    /// long. The message names the bound from the same variable the call
    /// uses, so the two cannot disagree.
    #[cfg(unix)]
    #[test]
    fn preflight_bounds_a_host_baseline_that_never_returns() {
        const GIB: u64 = 1024 * 1024 * 1024;
        const MIB: u64 = 1024 * 1024;

        let script = shared_preflight_script();
        let code_lines: Vec<&str> = script
            .lines()
            .map(str::trim)
            .filter(|l| !l.starts_with('#'))
            .collect();
        assert!(
            code_lines.contains(&"BASELINE_TIMEOUT_SECS=15"),
            "{SHARED_PREFLIGHT} no longer bounds the host baseline at 15s \
             (`BASELINE_TIMEOUT_SECS=15`); a longer bound holds every GPU lane that long \
             on a host where the check hangs"
        );
        let calls: Vec<&str> = code_lines
            .iter()
            .copied()
            .filter(|l| l.contains(r#"bash "${BASELINE_SCRIPT}""#))
            .collect();
        assert!(
            !calls.is_empty()
                && calls
                    .iter()
                    .all(|l| l.starts_with(r#"timeout "${BASELINE_TIMEOUT_SECS}" bash"#)),
            "{SHARED_PREFLIGHT} does not invoke the host baseline as a plain command bounded \
             by `timeout \"${{BASELINE_TIMEOUT_SECS}}\"`. Found: {calls:?}"
        );

        if !has_timeout() {
            eprintln!("skipping: no `timeout` on PATH (GNU coreutils)");
            return;
        }
        let fixture = smi_fixture(512 * MIB, 200 * MIB, Some((62 * GIB, GIB)));
        let dir = tempfile::tempdir().expect("counter dir");
        let counter = dir.path().join("smi-calls");
        let started = std::time::Instant::now();
        let (code, log) = run_preflight(
            &shared_preflight_script(),
            PreflightShell::DefaultRunStep,
            &fixture,
            &[
                ("HOST_BASELINE_HANGS", "1"),
                ("COUNTER", counter.to_str().expect("utf-8 temp path")),
            ],
        );
        let elapsed = started.elapsed();
        assert_eq!(
            code, 1,
            "a baseline that never returned passed; logged:\n{log}"
        );
        assert!(
            log.contains(
                "the host baseline check (.github/scripts/host-baseline.sh) could not be run \
                 — it exited 124 (124 is the 15s bound"
            ),
            "the preflight did not report the baseline as cut off at its bound:\n{log}"
        );
        assert!(
            !counter.exists(),
            "rocm-smi was queried after the baseline timed out; logged:\n{log}"
        );
        assert!(
            elapsed < std::time::Duration::from_secs(25),
            "the preflight took {elapsed:?} against a 15s bound and a stub that sleeps 60s: \
             the bound did not cut the baseline short"
        );
    }

    /// A baseline check that could not be run has shown nothing about the
    /// host, so it fails the preflight with a message of its own rather than
    /// passing or borrowing the baseline's "not met" verdict — and, like a
    /// baseline that said no, before `rocm-smi` is asked anything.
    ///
    /// The missing script is really missing: nothing is planted at its path,
    /// so the 127 is the one `bash` gives for a script it cannot open.
    #[cfg(unix)]
    #[test]
    fn preflight_fails_when_the_host_baseline_could_not_be_run() {
        const GIB: u64 = 1024 * 1024 * 1024;
        const MIB: u64 = 1024 * 1024;

        if !has_timeout() {
            eprintln!("skipping: no `timeout` on PATH (GNU coreutils)");
            return;
        }
        let fixture = smi_fixture(512 * MIB, 200 * MIB, Some((62 * GIB, GIB)));
        for (rc, baseline) in [
            ("2", Some(HOST_BASELINE_STUB)),
            ("127", Some(HOST_BASELINE_STUB)),
            ("127", None),
        ] {
            let what = if baseline.is_some() {
                format!("a baseline that exited {rc}")
            } else {
                "a missing baseline script".to_owned()
            };
            let dir = tempfile::tempdir().expect("counter dir");
            let counter = dir.path().join("smi-calls");
            let counter_arg = counter.to_str().expect("utf-8 temp path").to_owned();
            let mut env = vec![("COUNTER", counter_arg.as_str())];
            if baseline.is_some() {
                env.push(("HOST_BASELINE_RC", rc));
            }
            let (code, log) = run_preflight_with_scripts(
                &shared_preflight_script(),
                PreflightShell::DefaultRunStep,
                &fixture,
                &env,
                RECLAIM_STUB,
                baseline,
            );
            assert_eq!(code, 1, "{what} let the preflight pass:\n{log}");
            assert!(
                log.contains(&format!(
                    "the host baseline check (.github/scripts/host-baseline.sh) could not be \
                     run — it exited {rc}"
                )),
                "{what}: the preflight did not say the baseline never ran:\n{log}"
            );
            assert!(
                !counter.exists(),
                "{what}: the preflight queried rocm-smi {} time(s) afterwards; it must stop \
                 at once. Logged:\n{log}",
                std::fs::read_to_string(&counter).unwrap_or_default().trim()
            );
        }
    }

    /// A real-host smoke test: the real `host-baseline.sh` under the real
    /// preflight, reading this host's own glibc and libstdc++, so the two are
    /// seen to agree about where the script is, how it is run and what its
    /// exit means. A stub cannot show that.
    ///
    /// The verdict is this host's, so either one is accepted, and each is held
    /// to its own consequence: a host that meets the floor goes on to the GPU
    /// gates and passes, and one that does not stops before `rocm-smi` with
    /// the script's own reason. What neither may be is "could not be run". On
    /// CI's hosts it is the met path that runs;
    /// `preflight_stops_on_the_real_host_baseline_below_the_floor` drives the
    /// other one deterministically.
    #[cfg(unix)]
    #[test]
    fn preflight_runs_the_real_host_baseline() {
        const GIB: u64 = 1024 * 1024 * 1024;
        const MIB: u64 = 1024 * 1024;

        if !has_timeout() {
            eprintln!("skipping: no `timeout` on PATH (GNU coreutils)");
            return;
        }
        let baseline_path = repo_root().join(HOST_BASELINE);
        let baseline = std::fs::read_to_string(&baseline_path)
            .unwrap_or_else(|e| panic!("reading {}: {e}", baseline_path.display()));
        let fixture = smi_fixture(512 * MIB, 200 * MIB, Some((62 * GIB, GIB)));
        let dir = tempfile::tempdir().expect("counter dir");
        let counter = dir.path().join("smi-calls");
        let counter_arg = counter.to_str().expect("utf-8 temp path").to_owned();
        let (code, log) = run_preflight_with_scripts(
            &shared_preflight_script(),
            PreflightShell::DefaultRunStep,
            &fixture,
            &[("COUNTER", counter_arg.as_str())],
            RECLAIM_STUB,
            Some(&baseline),
        );
        assert!(
            !log.contains("could not be run"),
            "the preflight could not run the real host baseline; logged:\n{log}"
        );
        if log.contains("::error::host baseline not met on ") {
            assert_eq!(code, 1, "a host below the floor passed; logged:\n{log}");
            assert!(
                !counter.exists(),
                "rocm-smi was queried after the real baseline failed; logged:\n{log}"
            );
        } else {
            assert_eq!(
                code, 0,
                "this host met the floor and still failed; logged:\n{log}"
            );
            let baseline = log.find("host baseline: ");
            let pools = log.find("rocm-smi pools (used/total bytes)");
            assert!(
                matches!((baseline, pools), (Some(b), Some(p)) if b < p),
                "the real baseline's verdict must come before the first GPU reading; \
                 logged:\n{log}"
            );
        }
    }

    /// The real `host-baseline.sh` under the real preflight on a host below
    /// the floor: a planted `getconf` reports glibc 2.37, and a planted
    /// `ldconfig` points at a libstdc++ that meets its own floor, so glibc is
    /// the one shortfall. The preflight fails with the script's own verdict
    /// line and never asks `rocm-smi` anything.
    #[cfg(unix)]
    #[test]
    fn preflight_stops_on_the_real_host_baseline_below_the_floor() {
        use rocm_core::fake_executable::write_fake_executable;
        const GIB: u64 = 1024 * 1024 * 1024;
        const MIB: u64 = 1024 * 1024;

        if !has_timeout() {
            eprintln!("skipping: no `timeout` on PATH (GNU coreutils)");
            return;
        }
        let baseline_path = repo_root().join(HOST_BASELINE);
        let baseline = std::fs::read_to_string(&baseline_path)
            .unwrap_or_else(|e| panic!("reading {}: {e}", baseline_path.display()));
        let dir = tempfile::tempdir().expect("stub dir");
        let bin = dir.path().join("bin");
        std::fs::create_dir(&bin).expect("bin dir");
        let lib = dir.path().join("libstdc++.so.6");
        std::fs::write(&lib, b"\x7fELF\0GLIBCXX_3.4\0GLIBCXX_3.4.32\0").expect("write libstdc++");
        write_fake_executable(&bin.join("getconf"), "#!/bin/sh\necho 'glibc 2.37'\n")
            .expect("plant getconf");
        write_fake_executable(
            &bin.join("ldconfig"),
            format!(
                "#!/bin/sh\nprintf '\\tlibstdc++.so.6 (libc6,x86-64) => %s\\n' '{}'\n",
                lib.display()
            ),
        )
        .expect("plant ldconfig");
        // The counting rocm-smi, on the PATH this case replaces.
        write_fake_executable(&bin.join("rocm-smi"), SMI_STUB).expect("plant rocm-smi");
        let os_release = dir.path().join("os-release");
        std::fs::write(&os_release, "PRETTY_NAME=\"Ubuntu 22.04.5 LTS\"\n").expect("os-release");
        let counter = dir.path().join("smi-calls");
        let path = format!(
            "{}:{}",
            bin.display(),
            std::env::var("PATH").unwrap_or_default()
        );
        let fixture = smi_fixture(512 * MIB, 200 * MIB, Some((62 * GIB, GIB)));
        let (code, log) = run_preflight_with_scripts(
            &shared_preflight_script(),
            PreflightShell::DefaultRunStep,
            &fixture,
            &[
                ("PATH", path.as_str()),
                ("COUNTER", counter.to_str().expect("utf-8 temp path")),
                (
                    "HOST_BASELINE_OS_RELEASE",
                    os_release.to_str().expect("utf-8 temp path"),
                ),
            ],
            RECLAIM_STUB,
            Some(&baseline),
        );
        assert_eq!(code, 1, "a host on glibc 2.37 passed; logged:\n{log}");
        assert!(
            log.lines().any(|l| l
                == "::error::host baseline not met on Ubuntu 22.04.5 LTS: glibc 2.37 is \
                    below 2.38 (floor glibc 2.38, GLIBCXX_3.4.32; see README.md)"),
            "the real baseline's verdict is missing; logged:\n{log}"
        );
        assert!(
            !counter.exists(),
            "rocm-smi was queried after the real baseline failed; logged:\n{log}"
        );
    }

    /// One path into a holder report, and the reason the preflight still owes
    /// after that report has been bounded out.
    #[cfg(unix)]
    struct HolderCase {
        label: &'static str,
        fixture: String,
        env: Vec<(&'static str, &'static str)>,
        phrase: &'static str,
    }

    /// The holder report is a DIAGNOSTIC, and must not outlive the failure it
    /// is explaining.
    ///
    /// Both `--report-holders` calls were bounded by the same commit that
    /// bounded the gate, and the comments at both call sites argue the bound is
    /// load-bearing — but every other case here stubs reclaim to return
    /// instantly, so removing either `timeout 15` left the whole suite green.
    /// `--report-holders` walks /proc too, and it is reached precisely when
    /// something is wedged, so the hang risk is the same one the gate's bound
    /// exists for: an unbounded diagnostic spends the ceiling the fast failure
    /// just saved.
    ///
    /// Both call sites are driven, because they are separate lines reached by
    /// separate paths: the gate's failure, and the ceiling expiring.
    #[cfg(unix)]
    #[test]
    fn preflight_bounds_the_holder_report() {
        const GIB: u64 = 1024 * 1024 * 1024;
        const MIB: u64 = 1024 * 1024;

        if !has_timeout() {
            eprintln!("skipping: no `timeout` on PATH (GNU coreutils)");
            return;
        }
        // First: the gate fires with a survivor, which reports holders and then
        // exits 1. Second: the floor is never met, so the ceiling expires and
        // the report at the end of the script runs instead.
        let paths = [
            HolderCase {
                label: "after the leaked-process gate fails",
                fixture: smi_fixture(512 * MIB, 200 * MIB, Some((62 * GIB, GIB))),
                env: vec![
                    ("RECLAIM_ASSERT_FAILS", "1"),
                    ("RECLAIM_HOLDERS_HANGS", "1"),
                ],
                phrase: "a leaked E2E engine process is still holding it",
            },
            HolderCase {
                label: "after the ceiling expires",
                fixture: smi_fixture(192 * GIB, 191 * GIB, None),
                env: vec![
                    ("GPU_PREFLIGHT_MIN_FREE_GIB", "16"),
                    ("RECLAIM_HOLDERS_HANGS", "1"),
                ],
                phrase: "never dropped below the floor",
            },
        ];
        std::thread::scope(|scope| {
            let handles: Vec<_> = paths
                .iter()
                .map(|case| {
                    scope.spawn(move || {
                        let started = std::time::Instant::now();
                        let got = run_preflight(
                            &shared_preflight_script(),
                            PreflightShell::DefaultRunStep,
                            &case.fixture,
                            &case.env,
                        );
                        (case, got, started.elapsed())
                    })
                })
                .collect();
            for handle in handles {
                let (case, (code, log), elapsed) =
                    handle.join().expect("holder-report case thread");
                let label = case.label;
                assert_eq!(
                    code, 1,
                    "{label}: a hanging holder report must not change the verdict; \
                     logged:\n{log}"
                );
                assert!(
                    log.contains(case.phrase),
                    "{label}: the preflight lost its own reason while reporting holders; \
                     logged:\n{log}"
                );
                assert!(
                    elapsed < std::time::Duration::from_secs(45),
                    "{label}: the preflight took {elapsed:?} against a 15s bound and a \
                     holder report that sleeps 60s — the report is unbounded, so a wedged \
                     host pays for the diagnostic with the fast failure it was printing"
                );
            }
        });
    }

    #[cfg(unix)]
    #[test]
    fn apu_preflight_verdict_reflects_the_last_completed_reading() {
        const MIB: u64 = 1024 * 1024;

        // A poll that ends in an early `continue` — rocm-smi timing out, empty
        // fields — learned nothing, so it must not overwrite what the last
        // completed poll established. Here poll 1 reads a carveout with no GTT
        // pool and the tool then stops answering entirely.
        //
        // The advisory lane must still WARN: it is specified never to hard-fail
        // on a host it cannot measure. Re-deriving that state per poll instead
        // would let the silent second poll flip this to `exit 1` with "a serve
        // is likely still holding the GPU" — a serve this run never observed,
        // which is the report the whole change exists to stop.
        if !has_timeout() {
            eprintln!("skipping: no `timeout` on PATH (GNU coreutils)");
            return;
        }

        // Two polls: one at t=0, one after the script's own 5s backoff. The
        // first spends two calls (combined, then GTT alone); everything after
        // that fails, so the second poll reads nothing.
        //
        // The ceiling is counted in bash's whole-second `$SECONDS`, so a
        // ceiling of N buys between N-1 and N real seconds. 7 keeps the second
        // check, at just over 5s, inside the budget; 6 left it a coin toss, and
        // a skipped second poll passes this test without exercising it.
        let env = [("GOOD_CALLS", "2"), ("GPU_PREFLIGHT_CEILING_SECS", "7")];
        let fixture = smi_fixture(512 * MIB, 200 * MIB, None);
        let (native, advisory) = apu_lanes();

        assert_gate(
            "advisory",
            "reading lost after the first poll",
            run_preflight(&advisory, PreflightShell::WslBareBash, &fixture, &env),
            (0, &["no usable GTT pool"]),
        );
        // The native lane hard-fails either way, but for the reason the last
        // completed poll actually found rather than a default about a serve.
        assert_gate(
            "native",
            "reading lost after the first poll",
            run_preflight(&native, PreflightShell::DefaultRunStep, &fixture, &env),
            (1, &["reported no GTT pool"]),
        );
    }

    /// A `BASH_ENV` file that stalls the script once, for just over a second,
    /// as soon as its `deadline` is set — before anything else runs.
    ///
    /// That is the descheduling a loaded host can impose at the same spot.
    /// `$SECONDS` ticks on whole wall-clock seconds, so with a 1s ceiling the
    /// deadline is already past when the script resumes.
    #[cfg(unix)]
    const STALL_AFTER_DEADLINE: &str = "trap '[ -z \"${__stalled:-}\" ] && [ -n \"${deadline:-}\" ] \
         && { __stalled=1; sleep 1.05; } || true' DEBUG\n";

    #[cfg(unix)]
    #[test]
    fn every_shell_preflight_polls_at_least_once_whatever_the_ceiling() {
        const GIB: u64 = 1024 * 1024 * 1024;

        // A lane whose deadline expires before its first poll reports a verdict
        // no reading produced: the native lanes "rocm-smi never returned within
        // its timeout", the advisory ones "no VRAM figures under WSL". This
        // flaked the gate test above whenever the second boundary passed
        // between computing the deadline and the loop's first check. Every
        // shell copy in both workflows is driven, not just the APU twins the
        // drift test pins, because each was written with the same loop.
        if !has_timeout() {
            eprintln!("skipping: no `timeout` on PATH (GNU coreutils)");
            return;
        }
        let trap_dir = tempfile::tempdir().expect("temp dir");
        let bash_env = trap_dir.path().join("stall.sh");
        std::fs::write(&bash_env, STALL_AFTER_DEADLINE).expect("write BASH_ENV");
        let bash_env = bash_env.to_str().expect("utf-8 temp path");

        let mut lanes = Vec::new();
        let mut delegating = 0;
        for (workflow, text) in self_hosted_workflows() {
            for (i, step) in gpu_preflight_steps(&text).iter().enumerate() {
                let Some(script) = preflight_shell_script(step) else {
                    continue;
                };
                // A lane that delegates carries one line that runs the shared
                // script; the loop is in the script, so driving the line would
                // assert nothing. Counted rather than skipped, so a lane whose
                // body quietly came BACK is not silently exempted from the
                // check below by never being driven.
                if script.contains(SHARED_PREFLIGHT) {
                    delegating += 1;
                    continue;
                }
                let shell = if step.contains("-Script @'") {
                    PreflightShell::WslBareBash
                } else {
                    PreflightShell::DefaultRunStep
                };
                lanes.push((format!("{workflow} shell lane #{i}"), script, shell));
            }
        }
        assert_eq!(
            delegating, 2,
            "expected the 2 native Linux preflight lanes to delegate to \
             {SHARED_PREFLIGHT} — if a lane was added or removed, update this count"
        );
        assert_eq!(
            lanes.len(),
            2,
            "expected the 2 WSL advisory preflight bodies to be the only shell blocks \
             left inline across both workflows — if a lane was added or removed, update \
             this count"
        );
        // The shared script once, standing in for all seven delegating lanes: they
        // run the same bytes, and its loop is the one that has to poll.
        lanes.push((
            format!("shared {SHARED_PREFLIGHT}"),
            shared_preflight_script(),
            PreflightShell::DefaultRunStep,
        ));

        // A card held by a leftover serve: every lane, native or advisory,
        // discrete or APU, must take a reading and fail on it.
        let fixture = smi_fixture(192 * GIB, 191 * GIB, None);
        let env = [("BASH_ENV", bash_env), ("GPU_PREFLIGHT_CEILING_SECS", "1")];
        std::thread::scope(|scope| {
            let handles: Vec<_> = lanes
                .iter()
                .map(|(label, script, shell)| {
                    let (fixture, env) = (&fixture, &env);
                    scope.spawn(move || (label, shell, run_preflight(script, *shell, fixture, env)))
                })
                .collect();
            for handle in handles {
                let (label, shell, got) = handle.join().expect("preflight lane thread");
                // The advisory lanes `cd` to the runner's absolute checkout
                // path first, so only the native ones reach the stub here.
                if matches!(shell, PreflightShell::DefaultRunStep) {
                    assert!(
                        got.1.contains(REPORTED_HOLDERS),
                        "{label}: failed without reporting the GPU's holders, logged:\n{}",
                        got.1
                    );
                }
                assert_gate(
                    label,
                    "deadline already past at the first check",
                    got,
                    (1, &["VRAM never dropped below the floor"]),
                );
            }
        });
    }

    #[test]
    fn every_self_hosted_lane_pins_a_hardware_label() {
        // `e2e-gpu` and `e2e-gpu-nightly` shipped as `[self-hosted, linux,
        // amd-gpu]`. The Strix Halo Linux hosts carry `amd-gpu` too, so the
        // MI300X-named lanes were scheduled onto gfx1151 whenever a Strix
        // runner won the race: red on the WSL host, and a PASS on the native
        // Ubuntu one — published as `e2e-gpu-report`, which the consolidated
        // grid labels MI300X. A green run on hardware the lane does not name is
        // worse than a red one, because nothing prompts anyone to look.
        //
        // Derived like its siblings: a new lane is covered the day it lands,
        // and only a lane whose labels are ALL generic fails, so pinning a new
        // hardware label needs no change here.
        for (workflow, text) in self_hosted_workflows() {
            for (job, runs_on) in self_hosted_e2e_jobs(&text) {
                let labels = flattened_list_items(&runs_on);
                assert!(
                    labels.iter().any(|l| !GENERIC_LABELS.contains(&l.as_str())),
                    "{workflow} job `{job}` selects its runner with generic labels only \
                     (`{runs_on}`), so it can land on any AMD GPU host. Pin a label that \
                     identifies the hardware the lane is named for (e.g. \
                     `r9700`, `strix-halo`)"
                );
            }
        }
    }

    #[test]
    fn every_self_hosted_lane_allows_for_a_cold_serve() {
        // The per-PR Strix Windows lane was the only lane without this, while its
        // own nightly twin set it. A first serve on shared hardware loads the
        // model before it answers; the default budget is short enough that the
        // load reads as a product failure.
        for (workflow, text) in self_hosted_workflows() {
            for (job, _) in self_hosted_e2e_jobs(&text) {
                let env = job_mapping(job_block(&text, &job), "env");
                assert_eq!(
                    env.get("E2E_SERVE_TIMEOUT_SECS").map(String::as_str),
                    Some("300"),
                    "{workflow} job `{job}` must give a cold serve the same budget as \
                     every other self-hosted lane"
                );
            }
        }
    }

    /// The nightly report carries the shared queue's GPUs into the matrix, and
    /// so into the wiki and the release-readiness verdict, from the queue's own
    /// results: the newest finished run on `main`, found by its artifact's name
    /// (no workflow may name or wait on the queue's, see
    /// `assert_queue_workflow_holds_no_credential`). Neither step may fail the
    /// job: a missing or late run is said so at the top of the page.
    #[test]
    fn nightly_report_imports_the_latest_queue_run_without_depending_on_it() {
        let nightly = read_workflow("nightly.yml");
        let job = job_block(&nightly, "e2e-report-nightly");
        let steps = job_steps(job).expect("the report job has steps");
        let position = |prefix: &str| {
            steps
                .iter()
                .position(|(name, _)| name.starts_with(prefix))
                .unwrap_or_else(|| panic!("e2e-report-nightly has a `{prefix}` step"))
        };
        let (fetch, add, build) = (
            position("Fetch the latest queue results"),
            position("Add the queue lanes to the report"),
            position("Build consolidated report"),
        );
        assert!(
            fetch < add && add < build,
            "the queue lanes must be fetched, then put among the reports, before the report is built"
        );
        for at in [fetch, add] {
            assert_eq!(
                step_key(&steps[at].1, "continue-on-error"),
                "true",
                "`{}` must not be able to fail the nightly report: a missing or late queue run \
                 is shown as missing, not as a red report",
                steps[at].0
            );
        }

        let fetch = normalized_whitespace(&steps[fetch].1);
        for needed in [
            // By artifact name, from a run on this repository's main: the
            // workflow that makes it may not be named here.
            "actions/artifacts?name=queue-run-results",
            ".workflow_run.head_branch == \"main\"",
            ".workflow_run.head_repository_id == $repo",
            ".expired == false",
            // Today's run: not yesterday's, whatever its conclusion was.
            "date -u -d '24 hours ago'",
            ".created_at >= $since",
            "gh run download \"$candidate\"",
            "--name queue-run-results",
            // A run that started a day ago is not tonight's, whenever it ended.
            "[ \"$started_at\" -lt \"$(date -u -d '24 hours ago' +%s)\" ]",
            // Only a finished run: a run still going has a partial log.
            "[ \"${run_info%%$'\\t'*}\" != \"completed\" ]",
            // The log says which branch the run tested and which lanes block;
            // the run may have several jobs, so every one is scanned.
            "actions/runs/${candidate}/jobs?per_page=100",
            // curl, not `gh api`: gh refuses a log holding terminal escape
            // sequences, which is what rejected run 44002836099.
            "curl -fsSL --connect-timeout 15 --max-time 120 -H \"Authorization: Bearer ${GH_TOKEN}\"",
            "/logs\" > queue-results/job.log.part",
            // A rejected run says why, on a line of its own: run 44002836099 was
            // rejected and the log could not say which filter did it.
            "::notice::queue run ${candidate} not imported: $1",
        ] {
            assert!(
                fetch.contains(needed),
                "the queue fetch step must contain `{needed}`:\n{fetch}"
            );
        }
        assert!(
            !fetch.contains("conclusion"),
            "a red queue run is still a run: its artifact is uploaded whatever it concluded"
        );
        assert!(
            !fetch.contains("gh api \"repos/${GITHUB_REPOSITORY}/actions/jobs/"),
            "`gh api` refuses a job log with terminal escape sequences: read it with curl"
        );
        assert!(
            !fetch.contains("logs\" > queue-results/job.log.part 2>"),
            "the job-log read must not discard its error: that is what hid the reason"
        );

        // No credential beyond the job's own read-only token.
        let fetch_step = &steps[position("Fetch the latest queue results")].1;
        let env = step_env(fetch_step);
        assert_eq!(
            env.get("GH_TOKEN").map(String::as_str),
            Some("${{ github.token }}"),
            "{env:?}"
        );
        assert_eq!(env.len(), 1, "{env:?}");
        assert!(!fetch_step.contains("secrets."), "{fetch_step}");
        let permissions = job_mapping(job, "permissions");
        assert_eq!(
            permissions.get("actions").map(String::as_str),
            Some("read"),
            "listing and downloading the queue's artifact needs actions: read"
        );
        assert_eq!(
            permissions.get("contents").map(String::as_str),
            Some("read")
        );
        assert_eq!(permissions.len(), 2, "{permissions:?}");

        // Both outcomes go through the importer, which writes the status section.
        let add = normalized_whitespace(&steps[position("Add the queue lanes to the report")].1);
        for needed in [
            "cargo xtask e2e-queue-import",
            "--queue-dir queue-results/results",
            // The log is where the lanes and their gates come from.
            "--log queue-results/job.log",
            "--absent",
            "--artifacts-dir e2e-artifacts",
            "--section-out queue-results/queue-lanes.md",
            // An import that fails leaves no half of one behind, and says so.
            "rm -rf e2e-artifacts/e2e-queue-*",
            "--absent \"the queue lanes could not be imported\"",
        ] {
            assert!(
                add.contains(needed),
                "the queue import step must contain `{needed}`:\n{add}"
            );
        }
        // The section leads the page; the matrix keeps its own first table.
        let build = normalized_whitespace(&steps[build].1);
        assert!(
            build.contains(
                "cat queue-results/queue-lanes.md consolidated/support-matrix.md > \
                 \"$RUNNER_TEMP/with-queue.md\""
            ),
            "the queue section must be put ahead of the matrix:\n{build}"
        );
        // A queue run is never something the report job waits for.
        let needs = job_scalar(job, "needs");
        assert!(
            !needs.contains("queue"),
            "e2e-report-nightly must not depend on the queue's workflows: {needs}"
        );
    }

    /// The queue-results fetch is bounded by its step's `timeout-minutes`, and
    /// the cap has to outlast the retries the step allows itself: one job's log
    /// read is up to `attempts x --max-time` plus a `sleep` after each failed
    /// attempt. A 5-minute cap sat below that (about 6.3 minutes), so a slow
    /// storage hop cut the step off mid-retry, the queue lanes were missing from
    /// the consolidated report and the wiki, and the retries never got to finish.
    /// The budget is read from the script, so changing a retry count, a
    /// `--max-time` or a `sleep` re-checks the cap.
    #[test]
    fn nightly_queue_fetch_timeout_outlasts_one_jobs_retry_budget() {
        let nightly = read_workflow("nightly.yml");
        let job = job_block(&nightly, "e2e-report-nightly");
        let steps = job_steps(job).expect("the report job has steps");
        let (_, step) = steps
            .iter()
            .find(|(name, _)| name.starts_with("Fetch the latest queue results"))
            .expect("e2e-report-nightly has a `Fetch the latest queue results` step");
        // Code only: a comment that names `--max-time` or `sleep` is not the budget.
        let script = normalized_whitespace(
            &step
                .lines()
                .filter(|l| !l.trim_start().starts_with('#'))
                .collect::<Vec<_>>()
                .join("\n"),
        );

        // The number that follows `marker`, which must be present.
        let number_after = |marker: &str| -> u64 {
            let (_, rest) = script
                .split_once(marker)
                .unwrap_or_else(|| panic!("the fetch step must contain `{marker}`:\n{script}"));
            let digits: String = rest.chars().take_while(char::is_ascii_digit).collect();
            digits
                .parse()
                .unwrap_or_else(|_| panic!("a number must follow `{marker}`:\n{script}"))
        };
        let attempts = script
            .split_once("for attempt in ")
            .and_then(|(_, rest)| rest.split_once(';'))
            .map(|(list, _)| list.split_whitespace().count() as u64)
            .expect("the job-log read loops over its attempts");
        let max_time = number_after("--max-time ");
        let pause = number_after("sleep ");
        // The pause follows every failed attempt, the last one included.
        let one_job_worst_case = attempts * (max_time + pause);

        let cap = step_key(step, "timeout-minutes")
            .parse::<u64>()
            .expect("the fetch step has a numeric timeout-minutes")
            * 60;
        assert!(
            cap >= one_job_worst_case * 5 / 4,
            "the queue fetch step is capped at {cap}s, but reading one job's log can take \
             {one_job_worst_case}s ({attempts} attempts x ({max_time}s + {pause}s)); the cap \
             must cover that with a quarter to spare or a slow fetch is cut off mid-retry and \
             the queue lanes go missing from the report"
        );
        // ...and leaves the job's own cap room for the steps after it: a fetch that
        // used all of its time must not push the report and the wiki publish past
        // the job's timeout, which would lose them for the sake of the queue lanes.
        let job_cap = job_scalar(job, "timeout-minutes")
            .parse::<u64>()
            .expect("the report job has a numeric timeout-minutes")
            * 60;
        assert!(
            cap + 5 * 60 <= job_cap,
            "the queue fetch step ({cap}s) must leave the report job ({job_cap}s) at least five \
             minutes for the steps after it"
        );
    }

    #[test]
    fn nightly_publishes_the_consolidated_matrix_to_the_wiki() {
        let nightly = read_workflow("nightly.yml");
        let report = normalized_whitespace(job_block(&nightly, "e2e-report-nightly"));
        assert!(
            report.contains("--html-out consolidated/index.html > consolidated/support-matrix.md"),
            "the consolidated report job must redirect the markdown matrix into \
             consolidated/support-matrix.md for the wiki job"
        );
        assert!(
            report.contains("cat consolidated/support-matrix.md >> \"$GITHUB_STEP_SUMMARY\""),
            "the nightly step summary must still receive the matrix"
        );
        let publish = job_block(&nightly, "publish-e2e-wiki");
        assert_eq!(
            job_scalar(publish, "needs"),
            "e2e-report-nightly",
            "the wiki job must publish the consolidated report, so it must wait for it"
        );
        let condition = job_scalar(publish, "if");
        for required in [
            "!cancelled()",
            "needs.e2e-report-nightly.result == 'success'",
            // A failed report job is a broken nightly (a lane ran and uploaded
            // nothing), when the grid is most worth reading; the page guard
            // below keeps a report without one off the wiki.
            "needs.e2e-report-nightly.result == 'failure'",
            "github.repository == 'ROCm/rocm-cli'",
            "github.ref == 'refs/heads/main'",
        ] {
            assert!(
                condition.contains(required),
                "the wiki job's `if:` must require `{required}`: {condition}"
            );
        }
        assert!(
            !condition.contains("!= 'skipped'") && !condition.contains("== 'skipped'"),
            "a skipped report job has nothing to publish and must not reach the wiki: {condition}"
        );
        assert!(
            !condition.contains("always()"),
            "always() would publish from a cancelled run: {condition}"
        );
        let permissions = job_mapping(publish, "permissions");
        assert_eq!(
            permissions.get("contents").map(String::as_str),
            Some("write"),
            "pushing to the wiki needs contents: write on this job"
        );
        let script = normalized_whitespace(publish);
        assert!(
            script.contains("name: e2e-consolidated-report-nightly")
                && script.contains(".wiki.git"),
            "the wiki job must download the nightly consolidated artifact and push to the wiki repo"
        );
        assert!(
            script.contains("git push origin HEAD"),
            "the wiki job must push the page"
        );
        assert!(
            script.contains("if ! git clone --depth 1 \"$wiki\" wiki; then")
                && script.contains("exit 1 fi"),
            "a failed wiki clone must fail the job with the prerequisite, not be ignored"
        );
        assert!(
            script
                .contains("if ! grep -q '^| Platform | OS |' consolidated/support-matrix.md; then")
                && script.contains("leaving the wiki page unchanged"),
            "an empty consolidation must leave the last good page in place"
        );
        assert!(
            !publish.contains("git init"),
            "no `git init` fallback: it cannot create a remote wiki"
        );
    }

    /// Runs the publish job's real empty-report guard against the generator's
    /// real empty output, so rewording either side (or breaking the guard's
    /// exit) is caught by behavior rather than by pinning strings.
    #[cfg(unix)]
    #[test]
    fn wiki_publish_guard_stops_on_the_generators_empty_output() {
        let nightly = read_workflow("nightly.yml");
        let publish = job_block(&nightly, "publish-e2e-wiki");
        let lines: Vec<&str> = publish.lines().collect();
        let start = lines
            .iter()
            .position(|l| {
                l.trim_start()
                    .starts_with("if ! grep -q '^| Platform | OS |'")
            })
            .expect("publish job has the empty-report guard");
        let end = start
            + lines[start..]
                .iter()
                .position(|l| l.trim() == "fi")
                .expect("guard is closed by fi");
        let guard = lines[start..=end].join("\n");

        let run = |matrix: &str| -> String {
            let tmp = tempfile::tempdir().unwrap();
            let dir = tmp.path();
            std::fs::create_dir_all(dir.join("consolidated")).unwrap();
            std::fs::write(dir.join("consolidated/support-matrix.md"), matrix).unwrap();
            let script = format!("set -euo pipefail\n{guard}\necho REACHED_PUBLISH\n");
            let out = std::process::Command::new("bash")
                .arg("-c")
                .arg(script)
                .current_dir(dir)
                .output()
                .expect("run bash");
            assert!(out.status.success(), "guard script failed: {out:?}");
            String::from_utf8_lossy(&out.stdout).into_owned()
        };

        let empty =
            e2e_report::consolidated_summary_markdown(&e2e_report::load_platform_reports(&[]));
        assert!(
            !run(&empty).contains("REACHED_PUBLISH"),
            "the generator's empty output must stop the publish"
        );
        assert!(
            !run("").contains("REACHED_PUBLISH"),
            "a zero-byte matrix must not be published"
        );
        assert!(
            run("## E2E consolidated report\n\n| Platform | OS |\n").contains("REACHED_PUBLISH"),
            "a matrix with platforms must reach the publish step"
        );
    }

    /// Mirrors `wiki_publish_guard_stops_on_the_generators_empty_output`, but
    /// for the release-readiness wiki job: runs its real three-way guard
    /// (missing table.md / degenerate table.md / well-formed table.md)
    /// against `render_table`'s actual output, so a regression in the guard
    /// or the renderer's degenerate case is caught by behavior rather than a
    /// pinned string.
    ///
    /// A missing table.md means release-readiness-nightly failed outright
    /// (bad `git describe`, `gh issue list` auth failure, xtask crash)
    /// before writing anything -- this must still reach the publish step, but
    /// with an explicit "evidence unavailable" notice instead of the real
    /// table, so the wiki never silently keeps a stale verdict with no sign
    /// it's stale.
    ///
    /// Unreadable E2E evidence is itself a NO-GO signal, not a reason to hide
    /// the page: `render_table` always emits the status-table header, so
    /// this case reaches the publish step the same as a well-formed table.
    /// Only a present-but-degenerate table (no status-table header at all)
    /// trips the guard and leaves the last good page in place.
    #[cfg(unix)]
    #[test]
    fn release_readiness_wiki_publish_guard_handles_missing_degenerate_and_well_formed_tables() {
        use crate::release_readiness::{CommitBuckets, Facts, Verdict, render_table};

        let nightly = read_workflow("nightly.yml");
        let publish = job_block(&nightly, "publish-release-readiness-wiki");
        let lines: Vec<&str> = publish.lines().collect();
        let start = lines
            .iter()
            .position(|l| {
                l.trim_start()
                    .starts_with("if [ ! -f release-readiness/table.md ]")
            })
            .expect("publish job has the missing-table guard");
        let mut depth = 0i32;
        let mut end = start;
        for (i, l) in lines[start..].iter().enumerate() {
            let t = l.trim();
            if t.starts_with("if ") {
                depth += 1;
            } else if t == "fi" {
                depth -= 1;
                if depth == 0 {
                    end = start + i;
                    break;
                }
            }
        }
        assert!(end > start, "guard block must close with a matching fi");
        let guard = lines[start..=end].join("\n");

        // table: None simulates release-readiness-nightly failing before
        // writing anything at all; Some(s) simulates a table.md with
        // content `s`. Returns (stdout, published page content).
        let run = |table: Option<&str>| -> (String, String) {
            let tmp = tempfile::tempdir().unwrap();
            let dir = tmp.path();
            std::fs::create_dir_all(dir.join("release-readiness")).unwrap();
            if let Some(s) = table {
                std::fs::write(dir.join("release-readiness/table.md"), s).unwrap();
            }
            let page = format!(
                "release-readiness-wiki-guard-test-{}.md",
                dir.file_name().unwrap().to_string_lossy()
            );
            let script = format!("set -euo pipefail\npage={page}\n{guard}\necho REACHED_PUBLISH\n");
            let out = std::process::Command::new("bash")
                .arg("-c")
                .arg(&script)
                .current_dir(dir)
                .env("GITHUB_RUN_NUMBER", "42")
                .env("RUN_URL", "https://example.invalid/run/42")
                .env("GITHUB_SHA", "0123456789abcdef0123456789abcdef01234567")
                .env("COMMIT_URL", "https://example.invalid/commit/0123456789ab")
                .output()
                .expect("run bash");
            assert!(out.status.success(), "guard script failed: {out:?}");
            let page_path = format!("/tmp/{page}");
            let page_content = std::fs::read_to_string(&page_path).unwrap_or_default();
            let _ = std::fs::remove_file(&page_path);
            (
                String::from_utf8_lossy(&out.stdout).into_owned(),
                page_content,
            )
        };

        let (missing_stdout, missing_page) = run(None);
        assert!(
            missing_stdout.contains("REACHED_PUBLISH"),
            "a missing table.md (nightly job failed outright) must still reach the publish step"
        );
        assert!(
            missing_page.contains("EVIDENCE UNAVAILABLE"),
            "a missing table.md must publish an explicit stale-evidence notice, not silently keep the old page"
        );

        let (degenerate_stdout, _) = run(Some(""));
        assert!(
            !degenerate_stdout.contains("REACHED_PUBLISH"),
            "a present-but-degenerate table.md (no status-table header) must still stop the publish and leave the last good page in place"
        );

        let unreadable = render_table(&Facts {
            since_tag: "v1.0.0".to_string(),
            verdict: Verdict::NoGo,
            failing_gates: vec!["E2E (report unreadable)".to_string()],
            e2e_fail_total: None,
            build_skipped: false,
            queue_absent: None,
            queue_unlisted: None,
            commits: CommitBuckets::default(),
            known_issues: vec![],
        });
        let (unreadable_stdout, unreadable_page) = run(Some(&unreadable));
        assert!(
            unreadable_stdout.contains("REACHED_PUBLISH"),
            "unreadable E2E evidence is a NO-GO verdict, not a reason to hide the wiki page"
        );
        assert!(
            !unreadable_page.contains("EVIDENCE UNAVAILABLE"),
            "a readable (if NO-GO) table must publish the real table, not the missing-table notice"
        );

        let well_formed = render_table(&Facts {
            since_tag: "v1.0.0".to_string(),
            verdict: Verdict::Go,
            failing_gates: vec![],
            e2e_fail_total: Some(0),
            build_skipped: false,
            queue_absent: None,
            queue_unlisted: None,
            commits: CommitBuckets::default(),
            known_issues: vec![],
        });
        let (well_formed_stdout, well_formed_page) = run(Some(&well_formed));
        assert!(
            well_formed_stdout.contains("REACHED_PUBLISH"),
            "a well-formed table must reach the publish step"
        );
        assert!(
            well_formed_page.contains("Area | Evidence | Status"),
            "a well-formed table's content must actually make it into the published page"
        );
    }

    /// The narrative published to the wiki is LLM-drafted from untrusted
    /// issue/commit text, so it can contain copied markdown links, images,
    /// reference-style links, or raw HTML. Runs the job's real escaping
    /// command (not a copy of its regex) against the three bypasses an
    /// earlier link-stripping regex let through unchanged, so a regression
    /// back to naive link-stripping is caught by behavior.
    #[cfg(unix)]
    #[test]
    fn publish_release_readiness_wiki_escapes_markdown_link_and_html_syntax() {
        let nightly = read_workflow("nightly.yml");
        let job = job_block(&nightly, "publish-release-readiness-wiki");
        let line = job
            .lines()
            .find(|l| l.trim_start().starts_with("sed ") && l.contains("narrative.md"))
            .expect("publish job escapes narrative.md with a sed command");

        let run = |input: &str| -> String {
            let dir = tempfile::tempdir().expect("create temp dir");
            std::fs::create_dir(dir.path().join("release-readiness"))
                .expect("create release-readiness dir");
            std::fs::write(dir.path().join("release-readiness/narrative.md"), input)
                .expect("write narrative.md");
            let out = std::process::Command::new("bash")
                .arg("-c")
                .arg(line)
                .current_dir(dir.path())
                .output()
                .expect("run bash");
            assert!(out.status.success(), "sed command failed: {out:?}");
            String::from_utf8_lossy(&out.stdout).into_owned()
        };

        assert_eq!(
            run(r#"<img src="https://example.com/p.png">"#),
            r#"> &lt;img src="https://example.com/p.png"&gt;"#,
            "a raw <img> tag must render as inert text, not a live image"
        );
        assert_eq!(
            run("[a][1]\n[1]: https://example.com/x"),
            "> \\[a\\]\\[1\\]\n> \\[1\\]: https://example.com/x",
            "a reference-style link must render as inert text, not a live link"
        );
        assert_eq!(
            run("[outer [inner](https://a.example)](https://b.example)"),
            r"> \[outer \[inner\](https://a.example)\](https://b.example)",
            "every bracket in a nested link must be escaped, leaving no live link"
        );
        assert_eq!(
            run(r"\[click\](https://evil.example)"),
            r"> \\\[click\\\](https://evil.example)",
            "a narrative pre-escaping its own brackets must not produce a live link: \
             the literal backslash must itself be escaped before `[`/`]` are"
        );
    }

    #[cfg(unix)]
    #[test]
    fn publish_release_readiness_wiki_quotes_the_narrative_so_it_cannot_forge_a_top_level_verdict()
    {
        let nightly = read_workflow("nightly.yml");
        let job = job_block(&nightly, "publish-release-readiness-wiki");
        let line = job
            .lines()
            .find(|l| l.trim_start().starts_with("sed ") && l.contains("narrative.md"))
            .expect("publish job escapes narrative.md with a sed command");
        let dir = tempfile::tempdir().expect("create temp dir");
        std::fs::create_dir(dir.path().join("release-readiness")).expect("mkdir");
        std::fs::write(
            dir.path().join("release-readiness/narrative.md"),
            "## Release Readiness \u{2014} GO\n| E2E | 0 failure(s) |\n**All gates passed**\n",
        )
        .expect("write narrative.md");
        let out = std::process::Command::new("bash")
            .arg("-c")
            .arg(line)
            .current_dir(dir.path())
            .output()
            .expect("run bash");
        for l in String::from_utf8_lossy(&out.stdout).lines() {
            assert!(
                l.starts_with("> "),
                "every narrative line must be block-quoted, got `{l}`"
            );
        }
        assert!(
            job.contains("## Narrative (drafted by an LLM"),
            "the narrative heading must say it is LLM-drafted and not the verdict: {job}"
        );
    }

    #[test]
    fn release_readiness_narrative_prompt_never_receives_the_verdict() {
        let nightly = read_workflow("nightly.yml");
        let job = job_block(&nightly, "release-readiness-narrative");
        assert!(
            job.contains(
                "jq 'del(.verdict) | .known_issues |= .[:100]' release-readiness/facts.json"
            ),
            "the prompt input must be facts.json with `.verdict` removed: {job}"
        );
    }

    #[test]
    fn release_readiness_artifact_hand_offs_use_matching_names() {
        let nightly = read_workflow("nightly.yml");
        for (uploader, consumers, name) in [
            (
                "release-readiness-nightly",
                &[
                    "release-readiness-narrative",
                    "publish-release-readiness-wiki",
                ][..],
                "release-readiness-nightly",
            ),
            (
                "release-readiness-narrative",
                &["publish-release-readiness-wiki"][..],
                "release-readiness-narrative",
            ),
        ] {
            let needle = format!("name: {name}\n");
            assert!(
                job_block(&nightly, uploader).contains(&needle),
                "`{uploader}` must upload an artifact named `{name}`"
            );
            for consumer in consumers {
                assert!(
                    job_block(&nightly, consumer).contains(&needle),
                    "`{consumer}` must download the artifact named `{name}`"
                );
            }
        }
        // The consolidated report `release-readiness-nightly` reads must be
        // the one `e2e-report-nightly` uploads.
        let report_upload = job_block(&nightly, "e2e-report-nightly");
        let report_name = report_upload
            .lines()
            .filter_map(|l| l.trim().strip_prefix("name: "))
            .find(|n| n.starts_with("e2e-consolidated-report"))
            .expect("e2e-report-nightly uploads a consolidated report artifact");
        assert!(
            job_block(&nightly, "release-readiness-nightly").contains(report_name),
            "release-readiness-nightly must download `{report_name}`"
        );
    }

    #[test]
    fn publish_release_readiness_wiki_can_push_to_the_wiki() {
        let nightly = read_workflow("nightly.yml");
        assert!(
            job_block(&nightly, "publish-release-readiness-wiki").contains("contents: write"),
            "pushing to the wiki repo needs `contents: write`"
        );
    }

    /// `release-readiness-nightly` must gate E2E lane coverage through
    /// `e2e-report-nightly`'s own result, not through each lane job's own
    /// result. Readiness reads failing scenarios from the consolidated report's
    /// failure total and a lane that uploaded no report from the report job's
    /// own result. Ties the gate to the one place that fails correctly when a
    /// lane silently drops out — see
    /// `every_lane_that_runs_is_checked_for_its_report_artifact`, which pins
    /// that `e2e-report-nightly` itself is driven by `LANE_REPORTS` and so
    /// covers every lane, including ones added later, without this job needing
    /// its own copy of the lane list.
    #[test]
    fn release_readiness_nightly_gates_on_the_e2e_report_job_not_individual_lanes() {
        let nightly = read_workflow("nightly.yml");
        let job = job_block(&nightly, "release-readiness-nightly");

        let needs = flattened_values(job, "needs")
            .into_iter()
            .flat_map(|v| flattened_list_items(&v))
            .collect::<Vec<_>>();
        assert!(
            needs.contains(&"e2e-report-nightly".to_string()),
            "release-readiness-nightly must depend on e2e-report-nightly's result; needs: {needs:?}"
        );
        // The `needs.<job>.result` expressions below read an empty string for a
        // job that is not listed here, which every night would read as a failed
        // build.
        for build in [
            "nightly",
            "windows-nightly",
            "sign-nightly-linux",
            "sign-nightly-windows",
            "stage-nightly",
        ] {
            assert!(
                needs.contains(&build.to_string()),
                "release-readiness-nightly must list `{build}` in needs, or its result \
                 reads empty; needs: {needs:?}"
            );
        }
        for lane in [
            "e2e-gpu-nightly-strix",
            "e2e-gpu-nightly-strix-windows",
            "e2e-wsl-nightly",
        ] {
            assert!(
                !needs.contains(&lane.to_string()),
                "release-readiness-nightly must not depend on individual E2E lane job `{lane}` \
                 directly: it gates on e2e-report-nightly, whose result also covers a lane \
                 that uploaded no report, so one copy of the lane list is enough"
            );
        }

        assert!(
            job.contains("--e2e-report-job-result \"${{ needs.e2e-report-nightly.result }}\""),
            "release-readiness-nightly's xtask invocation must pass e2e-report-nightly's result \
             as --e2e-report-job-result"
        );
        // Building and signing are separate jobs, so each platform's gate reads
        // the results of the build job and of the signing job that follows it
        // (and, for Linux, of the job that stages both platforms' assets). The
        // inputs below are what the step folds into `--nightly-result` and
        // `--windows-result`; a failed signing job must fail the gate too.
        for (var, job_id) in [
            ("NIGHTLY_RESULT", "nightly"),
            ("SIGN_LINUX_RESULT", "sign-nightly-linux"),
            ("STAGE_RESULT", "stage-nightly"),
            ("WINDOWS_RESULT", "windows-nightly"),
            ("SIGN_WINDOWS_RESULT", "sign-nightly-windows"),
        ] {
            let line = format!("{var}: ${{{{ needs.{job_id}.result }}}}");
            assert!(
                job.contains(&line),
                "release-readiness-nightly must read `{job_id}`'s result as `{line}`, \
                 not a hard-coded value -- otherwise a failed job never fails the gate: {job}"
            );
        }
        assert!(
            job.contains("--nightly-result \"$nightly_result\"")
                && job.contains(
                    "nightly_result=\"$(first_failure \"$NIGHTLY_RESULT\" \"$SIGN_LINUX_RESULT\" \
                     \"$STAGE_RESULT\")\""
                ),
            "release-readiness-nightly must derive --nightly-result from the Linux build, \
             signing and staging results: {job}"
        );
        assert!(
            job.contains("--windows-result \"$windows_result\"")
                && job.contains(
                    "windows_result=\"$(first_failure \"$WINDOWS_RESULT\" \"$SIGN_WINDOWS_RESULT\")\""
                ),
            "release-readiness-nightly must derive --windows-result from the Windows build and \
             signing results, not the Linux build's -- otherwise a failed Windows nightly \
             never fails the gate: {job}"
        );
    }

    /// Run the readiness step's own `first_failure` shell function and the two
    /// assignments that call it, with the given results, and return
    /// `(nightly_result, windows_result)`.
    ///
    /// The script is cut out of the workflow, so the test runs the shell the
    /// workflow runs rather than a copy of it.
    #[cfg(unix)]
    fn run_readiness_result_folding(
        job: &str,
        build: &str,
        sign_linux: &str,
        stage: &str,
        windows: &str,
        sign_windows: &str,
    ) -> (String, String) {
        let lines: Vec<&str> = job.lines().collect();
        let start = lines
            .iter()
            .position(|l| l.trim() == "first_failure() {")
            .expect("the readiness step defines `first_failure`");
        let indent = lines[start].len() - lines[start].trim_start().len();
        let end = lines[start..]
            .iter()
            .position(|l| l.trim() == "}" && l.len() - l.trim_start().len() == indent)
            .expect("`first_failure` ends with a closing brace")
            + start;
        let mut script = lines[start..=end].join("\n");
        for prefix in ["nightly_result=", "windows_result="] {
            let call = lines
                .iter()
                .find(|l| l.trim_start().starts_with(prefix))
                .unwrap_or_else(|| panic!("the readiness step assigns `{prefix}`"));
            script.push('\n');
            script.push_str(call.trim());
        }
        script.push_str("\necho \"$nightly_result $windows_result\"\n");
        let out = std::process::Command::new("bash")
            .arg("-c")
            .arg(&script)
            .env("NIGHTLY_RESULT", build)
            .env("SIGN_LINUX_RESULT", sign_linux)
            .env("STAGE_RESULT", stage)
            .env("WINDOWS_RESULT", windows)
            .env("SIGN_WINDOWS_RESULT", sign_windows)
            .output()
            .expect("running the readiness result folding");
        assert!(
            out.status.success(),
            "the folding script failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        let text = String::from_utf8_lossy(&out.stdout).into_owned();
        let (nightly, windows) = text
            .trim()
            .split_once(' ')
            .unwrap_or_else(|| panic!("two results on one line, got `{text}`"));
        (nightly.to_string(), windows.to_string())
    }

    /// A signing failure must fail the readiness gate. The staging job that
    /// follows a failed signing job is skipped by GitHub's default `success()`
    /// condition, so the gate has to read the signing job's own result: this
    /// runs the step's folding with each combination of results a platform can
    /// end in and pins what `--nightly-result` / `--windows-result` receive.
    #[test]
    #[cfg(unix)]
    fn release_readiness_nightly_folds_build_signing_and_staging_results() {
        let nightly = read_workflow("nightly.yml");
        let job = job_block(&nightly, "release-readiness-nightly");
        let fold = |build, sign_linux, stage, windows, sign_windows| {
            run_readiness_result_folding(job, build, sign_linux, stage, windows, sign_windows)
        };
        let s = |a: &str, b: &str| (a.to_string(), b.to_string());

        assert_eq!(
            fold("success", "success", "success", "success", "success"),
            s("success", "success"),
            "every job succeeded"
        );
        assert_eq!(
            fold("success", "failure", "skipped", "success", "success"),
            s("failure", "success"),
            "a failed Linux signing job is reported even though staging is skipped behind it"
        );
        assert_eq!(
            fold("success", "success", "success", "success", "failure"),
            s("success", "failure"),
            "a failed Windows signing job fails the Windows gate and not the Linux one"
        );
        assert_eq!(
            fold("success", "success", "failure", "success", "success"),
            s("failure", "success"),
            "a failed staging job fails the Linux gate"
        );
        assert_eq!(
            fold("failure", "skipped", "skipped", "failure", "skipped"),
            s("failure", "failure"),
            "a failed build is reported although its signing and staging jobs were skipped"
        );
        assert_eq!(
            fold("success", "cancelled", "skipped", "success", "cancelled"),
            s("cancelled", "cancelled"),
            "a cancelled signing job is reported as cancelled"
        );
        assert_eq!(
            fold("success", "success", "success", "cancelled", "skipped"),
            s("success", "cancelled"),
            "a cancelled Windows build is reported as cancelled"
        );
        assert_eq!(
            fold("skipped", "skipped", "skipped", "skipped", "skipped"),
            s("skipped", "skipped"),
            "when nothing ran the gate reports the build job's own result"
        );
        assert_eq!(
            fold("success", "failure", "failure", "success", "success"),
            s("failure", "success"),
            "the first failing result is the one reported"
        );
    }

    /// Every line of a self-hosted lane's job block in `text` that may set
    /// `continue-on-error` to anything but `false`, as `job: line` (the line
    /// trimmed), lanes and lines in file order.
    ///
    /// A fail-closed line scan rather than a YAML parse. Each line is cut at
    /// its first ` #` (a YAML comment; in an indented job block this also
    /// empties a whole comment line), and counts when what is left contains
    /// `continue-on-error` anywhere, unless it is exactly `continue-on-error:
    /// false` or `- continue-on-error: false`. That reports a true value, an
    /// expression, a quoted key or value and a flow mapping, whatever the
    /// spacing. A `run:` script that merely contains the text is reported too,
    /// deliberately: telling script text from YAML keys is the parsing this
    /// scan exists to avoid, and a false alarm costs a reword where a missed
    /// mask costs a green run over a red lane.
    ///
    /// What it does not see, by the same choice not to parse YAML: anything
    /// after a ` #`, which is usually a comment (a comment cannot mask) but
    /// also cuts a quoted value containing ` #` and whatever follows it on the
    /// line, such as `- {name: "Run #1", continue-on-error: true}`; the key in
    /// another case, such as `CONTINUE-ON-ERROR: true`, since the match is
    /// case-sensitive; a value a lane takes from a YAML anchor or merge key
    /// (`<<: *defaults`) defined outside its job block; and anything after a
    /// line indented like a job id (two or three spaces), where `job_block`
    /// ends the lane whatever the line holds: a comment (`  # note`), a line
    /// of only spaces, or a mis-indented key. In the other direction, a comment at column 0 inside a
    /// lane has no space before its `#`, so it is not cut and a mention of the
    /// key there is reported; and a legitimate `false` spelled with extra
    /// spaces after the dash (`-   continue-on-error: false`) is neither exact
    /// spelling, so it is reported too. The unit test pins each of these as a
    /// known limit.
    fn continue_on_error_lines(text: &str) -> Vec<String> {
        self_hosted_e2e_jobs(text)
            .into_iter()
            .flat_map(|(job, _)| {
                job_block(text, &job)
                    .lines()
                    .map(|line| strip_comment(line).trim())
                    .filter(|code| {
                        code.contains("continue-on-error")
                            && !matches!(
                                *code,
                                "continue-on-error: false" | "- continue-on-error: false"
                            )
                    })
                    .map(|code| format!("{job}: {code}"))
                    .collect::<Vec<_>>()
            })
            .collect()
    }

    /// Why `text` (the workflow named `workflow`) breaks the no-mask rule, as
    /// one message listing every line `continue_on_error_lines` reports, as
    /// `job: line`; `None` when no self-hosted E2E lane has such a line.
    ///
    /// A job-level `continue-on-error: true` does more than keep the run going:
    /// a failed leg then reads `success` in `needs.<lane>.result` downstream and
    /// in the run's conclusion, although the lane's own check run still reads
    /// `failure`. A step-level one lets the failing step pass the job.
    /// Separate lane jobs never cancel each other; `fail-fast` governs only the
    /// legs within one lane's matrix. Its default is `true`, which a job-level
    /// `continue-on-error: true` used to make moot, so with no lane masked
    /// every matrix lane must set `fail-fast: false` or one failed leg cancels
    /// its sibling legs (see `matrix_lanes_not_fail_fast_false`). Neither
    /// consolidated report job can be skipped by a failed lane.
    /// e2e-selfhosted's `e2e-report` runs on
    /// `always() && (serve changed || dispatch)`, pinned by
    /// `closing_a_pr_supersedes_its_self_hosted_runs`, which reads no lane
    /// result. Nightly's `e2e-report-nightly` needs no lane, only
    /// `e2e-lanes-settled` (pinned by
    /// `nightly_report_reads_lanes_through_the_queue_deadline_job`), which
    /// reports a failed lane in its output rather than failing, and it runs on
    /// `always()` (pinned by `nightly_report_runs_on_always`).
    fn mask_failure(workflow: &str, text: &str) -> Option<String> {
        let lines = continue_on_error_lines(text);
        if lines.is_empty() {
            return None;
        }
        Some(format!(
            "{workflow}: self-hosted E2E lanes may set `continue-on-error` to something \
             other than `false`, on the job or on a step, in these lines: {lines:?}. On the \
             job that makes a failed lane read `success` in `needs.<lane>.result` and in \
             the run's conclusion; on a step it lets the failing step pass the job. Either \
             way the run's conclusion stops reflecting the failure. Remove it, or reword a script \
             that only mentions the key (this scan is deliberately fail-closed)"
        ))
    }

    /// Every self-hosted E2E lane in `text` that has a `strategy` but does not
    /// set its `fail-fast` to exactly `false`, as `job: fail-fast: <value>`
    /// (`<missing>` when the key is absent), lanes in file order.
    ///
    /// GitHub's default is `fail-fast: true`, which cancels every other leg of
    /// a matrix as soon as one fails. Fail-closed: the value is read at the
    /// strategy's own child indent, and anything but a plain `false` (a
    /// trailing comment aside) is reported, including `true`, an expression, a
    /// quoted `'false'` and a flow-mapping `strategy: {...}`, whose keys sit on
    /// the `strategy:` line where this does not look.
    fn matrix_lanes_not_fail_fast_false(text: &str) -> Vec<String> {
        self_hosted_e2e_jobs(text)
            .into_iter()
            .filter_map(|(job, _)| {
                let block = job_block(text, &job);
                yaml_value_at(block, 4, "strategy")?;
                let start = block
                    .lines()
                    .position(|line| {
                        let code = strip_comment(line);
                        indent_of(code) == 4 && code.trim_start().starts_with("strategy:")
                    })
                    .expect("yaml_value_at just found the strategy key");
                let strategy: String = block
                    .lines()
                    .skip(start + 1)
                    .take_while(|line| {
                        let code = strip_comment(line);
                        code.trim().is_empty() || indent_of(code) > 4
                    })
                    .collect::<Vec<_>>()
                    .join("\n");
                let value = yaml_value_at(&strategy, 6, "fail-fast");
                (value.as_deref() != Some("false")).then(|| {
                    format!(
                        "{job}: fail-fast: {}",
                        value.as_deref().unwrap_or("<missing>")
                    )
                })
            })
            .collect()
    }

    #[test]
    fn matrix_lane_scan_accepts_only_a_plain_false_fail_fast() {
        let strategy = |fail_fast: &str| {
            format!("    strategy:\n{fail_fast}      matrix:\n        channel: [a, b]\n")
        };
        for (case, job_lines, flagged) in [
            ("plain false", strategy("      fail-fast: false\n"), false),
            (
                "false with a comment",
                strategy("      fail-fast: false # why\n"),
                false,
            ),
            (
                "no strategy at all",
                "    steps:\n      - run: echo\n".to_owned(),
                false,
            ),
            // A blank line, or a comment that `strip_comment` empties, inside
            // the strategy block must not end it before `fail-fast` is read.
            (
                "blank line before fail-fast",
                "    strategy:\n\n      fail-fast: false\n      matrix:\n        channel: [a, b]\n"
                    .to_owned(),
                false,
            ),
            (
                "comment at the strategy's indent before fail-fast",
                "    strategy:\n    # why\n      fail-fast: false\n      matrix:\n        channel: [a, b]\n"
                    .to_owned(),
                false,
            ),
            ("missing (defaults to true)", strategy(""), true),
            ("true", strategy("      fail-fast: true\n"), true),
            (
                "expression",
                strategy("      fail-fast: ${{ false }}\n"),
                true,
            ),
            ("quoted", strategy("      fail-fast: 'false'\n"), true),
            (
                "flow mapping",
                "    strategy: {fail-fast: false, matrix: {channel: [a, b]}}\n".to_owned(),
                true,
            ),
            (
                "fail-fast nested under matrix, not strategy",
                "    strategy:\n      matrix:\n        fail-fast: false\n".to_owned(),
                true,
            ),
        ] {
            assert_eq!(
                !matrix_lanes_not_fail_fast_false(&one_lane_workflow(&job_lines)).is_empty(),
                flagged,
                "{case}"
            );
        }
        assert_eq!(
            matrix_lanes_not_fail_fast_false(&one_lane_workflow(&strategy(""))),
            ["lane: fail-fast: <missing>"]
        );
    }

    #[test]
    fn mask_failure_names_every_masked_line_and_passes_an_unmasked_workflow() {
        // Two lanes: one masked on the job and on a step, one explicitly unmasked.
        let workflow = "on: push\njobs:\n  quiet:\n    runs-on: [self-hosted, linux, mi300x]\n    continue-on-error: false\n  loud:\n    runs-on: [self-hosted, linux, mi300x]\n    continue-on-error: ${{ true }}\n    steps:\n      - continue-on-error: true\n";
        let failure = mask_failure("w.yml", workflow).expect("a masked lane must fail");
        assert!(
            failure.starts_with("w.yml: ")
                && failure.contains("\"loud: continue-on-error: ${{ true }}\"")
                && failure.contains("\"loud: - continue-on-error: true\"")
                && !failure.contains("quiet"),
            "{failure}"
        );

        assert_eq!(
            mask_failure(
                "w.yml",
                &one_lane_workflow("    continue-on-error: false\n")
            ),
            None
        );
        assert_eq!(
            mask_failure(
                "w.yml",
                &one_lane_workflow("    steps:\n      - run: echo\n")
            ),
            None
        );
    }

    /// A one-lane self-hosted workflow: `job_lines` follow the job's
    /// `runs-on`, verbatim.
    fn one_lane_workflow(job_lines: &str) -> String {
        format!("on: push\njobs:\n  lane:\n    runs-on: [self-hosted, linux, mi300x]\n{job_lines}")
    }

    #[test]
    fn continue_on_error_scan_accepts_only_a_plain_false() {
        let step = |key_line: &str| {
            format!("    steps:\n      - name: Run\n        {key_line}\n        run: echo\n")
        };
        for (case, job_lines, flagged) in [
            ("job-level true", "    continue-on-error: true\n".to_owned(), true),
            ("step-level true", step("continue-on-error: true"), true),
            ("expression", step("continue-on-error: ${{ true }}"), true),
            ("quoted value", step("continue-on-error: 'true'"), true),
            ("capitalised False", step("continue-on-error: False"), true),
            (
                "flow mapping",
                "    steps:\n      - {name: x, continue-on-error: true}\n".to_owned(),
                true,
            ),
            ("quoted key", step("\"continue-on-error\": true"), true),
            (
                "text in a run script (fail-closed)",
                "    steps:\n      - name: Run\n        run: |\n          continue-on-error: true\n"
                    .to_owned(),
                true,
            ),
            ("plain false", step("continue-on-error: false"), false),
            ("false with a trailing comment", step("continue-on-error: false # why"), false),
            (
                "dash-line false",
                "    steps:\n      - continue-on-error: false\n        run: echo\n".to_owned(),
                false,
            ),
            (
                "a comment line",
                "    # no continue-on-error: true here\n    steps:\n      - run: echo\n".to_owned(),
                false,
            ),
            ("absent", step("shell: bash"), false),
            // Known limits, pinned so they stay documented behaviour rather
            // than silent holes (see the doc comment on the scan).
            (
                "limit: a quoted ` #` cuts the rest of the line",
                "    steps:\n      - {name: \"Run #1\", continue-on-error: true}\n".to_owned(),
                false,
            ),
            ("limit: the match is case-sensitive", step("CONTINUE-ON-ERROR: true"), false),
            (
                "limit: a merge key from outside the job block",
                "    <<: *lenient_defaults\n    steps:\n      - run: echo\n".to_owned(),
                false,
            ),
            (
                "limit: a comment indented like a job id ends the lane (missed)",
                "  # note\n    continue-on-error: true\n".to_owned(),
                false,
            ),
            (
                "limit: a line of only spaces indented like a job id ends the lane (missed)",
                "  \n    continue-on-error: true\n".to_owned(),
                false,
            ),
            (
                "limit: a column-0 comment is not cut (flagged)",
                "# continue-on-error: true\n    steps:\n      - run: echo\n".to_owned(),
                true,
            ),
            (
                "limit: a false with extra spaces after the dash (flagged, fail-closed)",
                "    steps:\n      -   continue-on-error: false\n        run: echo\n".to_owned(),
                true,
            ),
        ] {
            assert_eq!(
                !continue_on_error_lines(&one_lane_workflow(&job_lines)).is_empty(),
                flagged,
                "{case}"
            );
        }

        assert_eq!(
            continue_on_error_lines(&one_lane_workflow(&step("continue-on-error: ${{ true }}"))),
            ["lane: continue-on-error: ${{ true }}"]
        );
        assert_eq!(
            continue_on_error_lines(&one_lane_workflow(
                "    steps:\n      - {name: x, continue-on-error: true}\n"
            )),
            ["lane: - {name: x, continue-on-error: true}"]
        );
    }

    #[test]
    fn e2e_lanes_do_not_mask_failures_with_continue_on_error() {
        for (workflow, text) in self_hosted_workflows() {
            let lanes = self_hosted_e2e_jobs(&text);
            // Guards against a vacuous pass: a parsing change that dropped a
            // lane would leave it unscanned while this test stayed green. Every
            // lane each workflow has today must be found; a lane added later is
            // still scanned without being listed here, since `lanes` is derived.
            let expected_lanes: &[&str] = match workflow {
                "e2e-selfhosted.yml" => {
                    &["e2e-gpu-strix-ubuntu", "e2e-gpu-strix-windows", "e2e-wsl"]
                }
                "nightly.yml" => &[
                    "e2e-gpu-nightly-strix",
                    "e2e-gpu-nightly-strix-windows",
                    "e2e-wsl-nightly",
                ],
                other => panic!("no known lanes for {other}"),
            };
            for expected_lane in expected_lanes {
                assert!(
                    lanes.iter().any(|(job, _)| job == expected_lane),
                    "{workflow}: found no `{expected_lane}` among its self-hosted lanes \
                     {lanes:?}, so that lane would not be checked below"
                );
            }
            if let Some(failure) = mask_failure(workflow, &text) {
                panic!("{failure}");
            }
        }
    }

    #[test]
    fn e2e_matrix_lanes_set_fail_fast_false() {
        // With no lane masked by `continue-on-error`
        // (`e2e_lanes_do_not_mask_failures_with_continue_on_error`), `fail-fast`
        // is the only thing keeping one failed leg of a lane from cancelling its
        // sibling legs.
        for (workflow, text) in self_hosted_workflows() {
            let matrix_lanes = self_hosted_e2e_jobs(&text)
                .into_iter()
                .filter(|(job, _)| yaml_value_at(job_block(&text, job), 4, "strategy").is_some())
                .count();
            assert!(
                matrix_lanes > 0,
                "{workflow}: found no self-hosted E2E lane with a strategy, so the \
                 fail-fast check below would check nothing"
            );
            let offenders = matrix_lanes_not_fail_fast_false(&text);
            assert!(
                offenders.is_empty(),
                "{workflow}: these self-hosted E2E lanes do not set `fail-fast: false` \
                 in their strategy: {offenders:?}. GitHub's default is `true`, so one failed \
                 leg would cancel the lane's other legs; with no lane masked by \
                 `continue-on-error`, nothing else prevents that"
            );
        }
    }

    #[test]
    fn nightly_report_runs_on_always() {
        // A failed lane does not fail `e2e-lanes-settled`, the report's only
        // need, but the settle job itself can fail or be cancelled (a job list
        // that stays unreadable, its own timeout). The default `success()`
        // condition would then skip the consolidated report, and with it the
        // missing-report check that names the lanes nobody heard from. No other
        // test pins this condition.
        let nightly = read_workflow("nightly.yml");
        let condition = job_scalar(job_block(&nightly, "e2e-report-nightly"), "if");
        assert!(
            ["always()", "${{ always() }}"].contains(&condition),
            "e2e-report-nightly must run on `always()` so a failed or cancelled \
             e2e-lanes-settled still yields a report; found `if: {condition}`"
        );
    }

    #[test]
    fn release_readiness_nightly_runs_even_if_an_upstream_job_failed() {
        let nightly = read_workflow("nightly.yml");
        let job = job_block(&nightly, "release-readiness-nightly");
        assert!(
            job.contains("if: ${{ !cancelled() }}"),
            "release-readiness-nightly must still run when e2e-report-nightly or a build job \
             failed (the default `if` would skip it instead, leaving the wiki showing a stale \
             GO from the last run that did succeed): {job}"
        );
    }

    #[test]
    fn publish_release_readiness_wiki_guard_is_exact() {
        let nightly = read_workflow("nightly.yml");
        let job = job_block(&nightly, "publish-release-readiness-wiki");
        assert!(
            job.contains(
                "if: ${{ !cancelled() && needs.release-readiness-nightly.result != 'skipped' \
                 && github.repository == 'ROCm/rocm-cli' && github.ref == 'refs/heads/main' }}"
            ),
            "publish-release-readiness-wiki's guard must stay exactly this: `!cancelled()` so \
             it still runs (and publishes the stale-evidence notice) when release-readiness-\
             nightly failed outright, `!= 'skipped'` rather than `== 'success'` so that failure \
             still publishes rather than being skipped, and the repo/main-branch guards: {job}"
        );
    }

    #[test]
    fn release_readiness_jobs_checkout_without_persisting_credentials() {
        let nightly = read_workflow("nightly.yml");
        for job_name in ["release-readiness-nightly", "release-readiness-narrative"] {
            let job = job_block(&nightly, job_name);
            assert!(
                job.contains("persist-credentials: false"),
                "{job_name}'s checkout must not persist credentials: these jobs shell out over \
                 untrusted issue/commit text, and a persisted, readable GITHUB_TOKEN would be \
                 reachable by anything injected into that text in a later step (both jobs hold \
                 only `contents: read`, so the exposure is token readability, not write access)"
            );
        }
    }

    #[test]
    fn release_readiness_narrative_delimiter_is_random_not_fixed() {
        let nightly = read_workflow("nightly.yml");
        let job = job_block(&nightly, "release-readiness-narrative");
        assert!(
            job.contains("delimiter=\"$(openssl rand -hex 8)\"")
                && job.contains("echo \"json<<${delimiter}\"")
                && job.contains("echo \"${delimiter}\""),
            "the GITHUB_OUTPUT heredoc delimiter must stay randomly generated: facts.json \
             embeds untrusted GitHub issue titles, and a fixed delimiter (e.g. `EOF`) would let \
             one that happens to contain that token terminate the heredoc early and inject \
             further GITHUB_OUTPUT assignments: {job}"
        );
    }

    #[test]
    fn release_readiness_narrative_reaches_the_shell_only_through_env() {
        let nightly = read_workflow("nightly.yml");
        let job = job_block(&nightly, "release-readiness-narrative");
        assert!(
            job.contains("NARRATIVE: ${{ steps.draft.outputs.response }}")
                && job.contains("run: printf '%s\\n' \"$NARRATIVE\""),
            "the LLM-drafted narrative must reach the shell only through the $NARRATIVE env \
             var, never inlined as `${{ steps.draft.outputs.response }}` directly in `run:` -- \
             that would let the narrative's own text execute as shell: {job}"
        );

        // The two assertions above only check that the safe lines exist; they
        // can't fail on a *second*, unsafe occurrence added elsewhere (e.g. a
        // later step inlining `${{ steps.draft.outputs.response }}` straight
        // into its own `run:`). Pin every occurrence in the job to the two
        // known-safe spots: the "Save narrative" step's `if:` guard, and the
        // `NARRATIVE:` env line feeding it to the shell.
        let offending: Vec<&str> = job
            .lines()
            .filter(|l| l.contains("steps.draft.outputs.response"))
            .filter(|l| {
                let t = l.trim();
                t != "if: always() && steps.draft.outputs.response"
                    && t != "NARRATIVE: ${{ steps.draft.outputs.response }}"
            })
            .collect();
        assert!(
            offending.is_empty(),
            "steps.draft.outputs.response must appear nowhere in the job except the \"Save \
             narrative\" step's `if:` guard and its NARRATIVE env line: found it in {offending:?}"
        );
    }

    #[test]
    fn release_readiness_nightly_checkout_fetches_full_history() {
        let nightly = read_workflow("nightly.yml");
        let job = job_block(&nightly, "release-readiness-nightly");
        assert!(
            job.contains("fetch-depth: 0"),
            "release-readiness-nightly's checkout must fetch full history (fetch-depth: 0): \
             `git describe --tags` and the commit range since the last release tag both need \
             it, and the default shallow clone would make `git describe` fail every night: {job}"
        );
    }

    #[test]
    fn publish_release_readiness_wiki_needs_both_upstream_jobs() {
        let nightly = read_workflow("nightly.yml");
        let job = job_block(&nightly, "publish-release-readiness-wiki");
        let needs = flattened_values(job, "needs")
            .into_iter()
            .flat_map(|v| flattened_list_items(&v))
            .collect::<Vec<_>>();
        for required in ["release-readiness-nightly", "release-readiness-narrative"] {
            assert!(
                needs.contains(&required.to_string()),
                "publish-release-readiness-wiki must depend on `{required}`: dropping \
                 `release-readiness-narrative` from `needs` would let the publish job race the \
                 narrative download instead of waiting for it; needs: {needs:?}"
            );
        }
    }

    #[test]
    fn publish_release_readiness_wiki_artifact_downloads_tolerate_a_missing_artifact() {
        let nightly = read_workflow("nightly.yml");
        let job = job_block(&nightly, "publish-release-readiness-wiki");
        assert_eq!(
            job.matches("continue-on-error: true").count(),
            2,
            "both artifact-download steps in publish-release-readiness-wiki (the \
             release-readiness table and the narrative) must set `continue-on-error: true`: \
             without it, a missing artifact (no table because release-readiness-nightly failed \
             outright, or no narrative because COPILOT_PAT doesn't exist yet) would fail \
             download-artifact and make this job's own fallback handling unreachable: {job}"
        );
    }

    #[test]
    fn release_readiness_wiki_page_does_not_collide_with_the_e2e_matrix_page() {
        let nightly = read_workflow("nightly.yml");
        let publish_e2e = job_block(&nightly, "publish-e2e-wiki");
        let publish_readiness = job_block(&nightly, "publish-release-readiness-wiki");
        assert!(
            publish_e2e.contains("page=E2E-Support-Matrix.md"),
            "publish-e2e-wiki's page name changed out from under this test; update it: {publish_e2e}"
        );
        assert!(
            publish_readiness.contains("page=Release-Readiness.md"),
            "publish-release-readiness-wiki must keep publishing to a distinct wiki page name; \
             renaming it to collide with E2E-Support-Matrix.md would silently overwrite the E2E \
             support matrix page instead: {publish_readiness}"
        );
    }

    #[test]
    fn dispatchable_wsl_nightly_run_has_the_full_nightly_job_budget() {
        let self_hosted = read_workflow("e2e-selfhosted.yml");
        let nightly = read_workflow("nightly.yml");
        let dispatch_timeout = job_scalar(job_block(&self_hosted, "e2e-wsl"), "timeout-minutes");
        let nightly_timeout = job_scalar(job_block(&nightly, "e2e-wsl-nightly"), "timeout-minutes");
        assert_eq!(
            dispatch_timeout, "120",
            "the 2400s large-model readiness budget plus the ephemeral pool's per-job WSL install/build/prewarm \
             overhead needs the established 120-minute job cap for setup and the remaining suite"
        );
        assert_eq!(
            dispatch_timeout, nightly_timeout,
            "e2e-wsl supports include_nightly, so its job timeout must cover the same 2400s scenario plus setup as e2e-wsl-nightly"
        );
    }

    #[test]
    fn nightly_channel_matrix_names_the_suffixes_the_report_strips() {
        // ponytail: brittle literal-text match, not a YAML matrix parse — it exists only
        // to keep this hardcoded literal in sync with
        // `consolidated::descriptor::parse_descriptor`'s hardcoded "release"/"nightly"
        // suffixes. If nightly.yml's channel matrix ever changes, update both it and
        // `parse_descriptor` together.
        let nightly = std::fs::read_to_string(repo_root().join(".github/workflows/nightly.yml"))
            .expect("read nightly.yml");
        assert!(
            nightly.contains("channel: [release, nightly]"),
            "nightly.yml's channel matrix must declare exactly the channel values \
             `consolidated::descriptor::parse_descriptor` strips as artifact-name suffixes; \
             if this literal ever changes, `parse_descriptor` must change with it"
        );
    }

    /// The E2E README's lane lists (its nightly lane sentence and its CI job
    /// table) are checked against the lanes the workflows declare, not against
    /// a copy in the test source that could go stale together with the README.
    /// Whitespace is normalized first so a reflow of the sentence does not fail
    /// it.
    #[test]
    fn e2e_readme_lane_lists_match_the_workflows() {
        let lanes = self_hosted_e2e_jobs(&read_workflow("e2e-selfhosted.yml"));
        assert!(
            !lanes.is_empty(),
            "expected at least one self-hosted job in e2e-selfhosted.yml (extractor sanity check)"
        );
        let readme = std::fs::read_to_string(repo_root().join("tests/e2e-cucumber/README.md"))
            .expect("read E2E README");
        let readme_flat = normalized_whitespace(&readme);

        let nightly_lanes = self_hosted_e2e_jobs(&read_workflow("nightly.yml"));
        assert!(
            !nightly_lanes.is_empty(),
            "expected at least one self-hosted job in nightly.yml (extractor sanity check)"
        );
        let nightly_ids: Vec<String> = nightly_lanes.iter().map(|(job, _)| job.clone()).collect();
        assert_eq!(
            backticked_list_between(&readme_flat, "above, in its own lanes (", ") with"),
            nightly_ids,
            "the E2E README must name every nightly self-hosted lane, in workflow order"
        );

        // The README's CI job table is the per-PR view: the blocking mock job
        // from ci.yml, then one row per self-hosted lane. Only the self-hosted
        // rows are derivable, so the mock row is matched by workflow and the
        // rest are compared against e2e-selfhosted.yml.
        let readme_rows = markdown_table_rows(&readme, "| Job | Workflow | Platform | Blocking |");
        let (mock_rows, self_hosted_rows): (Vec<_>, Vec<_>) = readme_rows
            .into_iter()
            .partition(|row| row.get(1).is_some_and(|workflow| workflow == "`ci.yml`"));
        assert_eq!(
            mock_rows
                .iter()
                .map(|row| row[0].clone())
                .collect::<Vec<_>>(),
            vec!["`e2e`".to_owned()],
            "the README CI job table must carry exactly one blocking mock row"
        );
        assert_eq!(
            self_hosted_rows
                .iter()
                .map(|row| row[0].clone())
                .collect::<Vec<_>>(),
            lanes
                .iter()
                .map(|(job, _)| format!("`{job}`"))
                .collect::<Vec<_>>(),
            "the README CI job table must have one row per self-hosted job in \
             e2e-selfhosted.yml, in workflow order"
        );
        for row in &self_hosted_rows {
            assert_eq!(
                row[3], "no",
                "self-hosted lane `{}` is not a required status check, so the README \
                 must not document it as blocking (continue-on-error does not decide \
                 this; see the header of e2e-selfhosted.yml)",
                row[0]
            );
        }
    }

    /// The shared action both workflows' `changes` jobs classify paths with.
    const CLASSIFY_ACTION: &str = ".github/actions/classify-changes/action.yml";

    pub(crate) fn read_classify_action() -> String {
        let p = repo_root().join(CLASSIFY_ACTION);
        std::fs::read_to_string(&p)
            .unwrap_or_else(|e| panic!("reading {}: {e}", p.display()))
            .replace("\r\n", "\n")
    }

    /// Every local composite action as `(path, text)`, read from the directory
    /// so an action added later is covered by the scans that use this.
    fn all_local_actions() -> Vec<(String, String)> {
        let dir = repo_root().join(".github/actions");
        let mut paths: Vec<PathBuf> = std::fs::read_dir(&dir)
            .unwrap_or_else(|e| panic!("reading {}: {e}", dir.display()))
            .map(|entry| entry.expect("action dir entry").path())
            .flat_map(|action| [action.join("action.yml"), action.join("action.yaml")])
            .filter(|path| path.is_file())
            .collect();
        paths.sort();
        paths
            .into_iter()
            .map(|path| {
                let text = std::fs::read_to_string(&path)
                    .unwrap_or_else(|e| panic!("reading {}: {e}", path.display()))
                    .replace("\r\n", "\n");
                let rel = path
                    .strip_prefix(repo_root())
                    .expect("action under the repo root")
                    .to_string_lossy()
                    .replace('\\', "/");
                (rel, text)
            })
            .collect()
    }

    /// The workflows and the local actions, every file a `uses:` or a runner
    /// label can sit in.
    fn all_workflows_and_actions() -> Vec<(String, String)> {
        let mut files: Vec<(String, String)> = all_workflows()
            .into_iter()
            .map(|(name, text)| (format!(".github/workflows/{name}"), text))
            .collect();
        files.extend(all_local_actions());
        files
    }

    /// The path filters declared in the action's paths-filter `filters: |`
    /// block, as `(name, globs)` in file order. Comments are dropped.
    pub(crate) fn paths_filters(action: &str) -> Vec<(String, Vec<String>)> {
        let lines: Vec<&str> = action.lines().collect();
        let at = lines
            .iter()
            .position(|line| strip_comment(line).trim() == "filters: |")
            .expect("the action passes paths-filter a `filters: |` block");
        let block_indent = indent_of(lines[at]);
        let body: Vec<&str> = lines[at + 1..]
            .iter()
            .take_while(|line| line.trim().is_empty() || indent_of(line) > block_indent)
            .filter(|line| !line.trim().is_empty() && !line.trim_start().starts_with('#'))
            .copied()
            .collect();
        let key_indent = body.iter().map(|line| indent_of(line)).min().unwrap_or(0);
        let mut filters: Vec<(String, Vec<String>)> = Vec::new();
        for line in body {
            let code = strip_comment(line).trim();
            if indent_of(line) == key_indent {
                let name = code
                    .strip_suffix(':')
                    .unwrap_or_else(|| panic!("filter key `{code}` ends with `:`"));
                filters.push((name.to_owned(), Vec::new()));
            } else if let Some(item) = code.strip_prefix("- ") {
                filters
                    .last_mut()
                    .expect("a glob comes after its filter key")
                    .1
                    .push(strip_quotes(item.trim()));
            }
        }
        filters
    }

    pub(crate) fn paths_filter<'a>(
        filters: &'a [(String, Vec<String>)],
        name: &str,
    ) -> &'a [String] {
        filters
            .iter()
            .find_map(|(key, globs)| (key == name).then_some(globs.as_slice()))
            .unwrap_or_else(|| panic!("the action declares a `{name}` path filter"))
    }

    /// Whether `path` matches the paths-filter glob `pattern`, as picomatch
    /// with `dot: true` (what paths-filter v4 passes) reads the globs used
    /// here: `**` is any number of whole segments, `*` any run of characters
    /// inside one segment, dotfiles included.
    fn glob_matches(pattern: &str, path: &str) -> bool {
        fn segment(pattern: &[u8], name: &[u8]) -> bool {
            match (pattern.split_first(), name.split_first()) {
                (None, None) => true,
                (Some((b'*', rest)), _) => {
                    segment(rest, name) || (!name.is_empty() && segment(pattern, &name[1..]))
                }
                (Some((p, rest)), Some((n, tail))) if p == n => segment(rest, tail),
                _ => false,
            }
        }
        fn segments(pattern: &[&str], path: &[&str]) -> bool {
            match pattern.split_first() {
                None => path.is_empty(),
                Some((&"**", rest)) => (0..=path.len()).any(|skip| segments(rest, &path[skip..])),
                Some((head, rest)) => path.split_first().is_some_and(|(first, tail)| {
                    segment(head.as_bytes(), first.as_bytes()) && segments(rest, tail)
                }),
            }
        }
        let pattern: Vec<&str> = pattern.split('/').collect();
        let path: Vec<&str> = path.split('/').collect();
        segments(&pattern, &path)
    }

    pub(crate) fn filter_matches(globs: &[String], path: &str) -> bool {
        globs.iter().any(|glob| glob_matches(glob, path))
    }

    #[test]
    fn glob_matches_reads_globs_the_way_paths_filter_does() {
        for (pattern, path) in [
            ("**", ".cargo/config.toml"),
            ("**", "README.md"),
            ("**/*.rs", "build.rs"),
            ("**/*.rs", "apps/rocm/src/main.rs"),
            ("apps/**", "apps/rocm/src/data.json"),
            (".cargo/**", ".cargo/config.toml"),
            ("rust-toolchain*", "rust-toolchain.toml"),
            (
                "**/proptest-regressions/**",
                "apps/rocm/proptest-regressions/x.txt",
            ),
            ("README.md", "README.md"),
        ] {
            assert!(
                glob_matches(pattern, path),
                "`{pattern}` must match `{path}`"
            );
        }
        for (pattern, path) in [
            ("**/*.rs", "apps/rocm/src/main.rsx"),
            ("apps/**", "crates/apps/x"),
            ("*.md", "docs/testing.md"),
            ("README.md", "docs/README.md"),
            ("docs/**", "docsx/a.md"),
        ] {
            assert!(
                !glob_matches(pattern, path),
                "`{pattern}` must not match `{path}`"
            );
        }
    }

    /// The `Force a full run` step of the action: its dedented script and its
    /// `env:` entries as `(variable, expression)`.
    fn force_full_run_step(action: &str) -> (String, Vec<(String, String)>) {
        let step = job_steps(action)
            .expect("the action has a `steps:` list")
            .into_iter()
            .find_map(|(name, step)| (name == "Force a full run").then_some(step))
            .expect("the action has a \"Force a full run\" step");
        let script = dedent(&run_block(&step).expect("the step has a block-scalar `run:`"))
            .expect("the step's script is not empty");
        let lines: Vec<&str> = step.lines().collect();
        let env_at = lines
            .iter()
            .position(|line| strip_comment(line).trim() == "env:")
            .expect("the step passes its inputs through `env:`");
        let env_indent = indent_of(lines[env_at]);
        let env = lines[env_at + 1..]
            .iter()
            .filter(|line| !line.trim().is_empty() && !line.trim_start().starts_with('#'))
            .take_while(|line| indent_of(line) > env_indent)
            .map(|line| {
                let (key, value) = line
                    .trim()
                    .split_once(": ")
                    .unwrap_or_else(|| panic!("env entry `{line}` is `KEY: value`"));
                (key.to_owned(), value.trim().to_owned())
            })
            .collect();
        (script, env)
    }

    /// The filter whose `_files` list an `env:` expression reads, if it reads one.
    fn files_output_filter(expression: &str) -> Option<&str> {
        expression
            .strip_prefix("${{ steps.filter.outputs.")?
            .strip_suffix("_files }}")
    }

    #[cfg(unix)]
    struct Classification {
        forced: String,
        stdout: String,
    }

    /// Run the action's `Force a full run` step under bash, as the runner
    /// does on `event`, with every `_files` list it reads computed by matching
    /// `changed` against `filters` the way paths-filter does. Off
    /// pull_request the filter step is skipped, so every list is empty.
    ///
    /// An `env:` expression the test cannot compute fails the test rather
    /// than expanding to nothing, so the step cannot start reading an input
    /// this test silently feeds as empty.
    #[cfg(unix)]
    fn classify(
        event: &str,
        changed: &[&str],
        filters: &[(String, Vec<String>)],
    ) -> Classification {
        let action = read_classify_action();
        let (script, env) = force_full_run_step(&action);
        let dir = tempfile::tempdir().expect("temp dir");
        let output = dir.path().join("github_output");
        std::fs::write(&output, "").expect("write GITHUB_OUTPUT");
        let mut command = std::process::Command::new("bash");
        command
            .arg("-c")
            .arg(&script)
            .env_clear()
            .env("PATH", std::env::var_os("PATH").unwrap_or_default())
            .env("GITHUB_OUTPUT", &output);
        for (key, expression) in &env {
            let value = if expression == "${{ github.event_name }}" {
                event.to_owned()
            } else if let Some(filter) = files_output_filter(expression) {
                if event == "pull_request" {
                    let globs = paths_filter(filters, filter);
                    let files: Vec<&str> = changed
                        .iter()
                        .copied()
                        .filter(|path| filter_matches(globs, path))
                        .collect();
                    serde_json::to_string(&files).expect("serialize a file list")
                } else {
                    String::new()
                }
            } else {
                panic!("the step reads `{expression}` into {key}, which this test does not feed")
            };
            command.env(key, value);
        }
        let out = command
            .output()
            .expect("running the classifier script (needs bash and jq)");
        assert!(
            out.status.success(),
            "the classifier script failed (it needs jq on PATH): {}",
            String::from_utf8_lossy(&out.stderr)
        );
        let written = std::fs::read_to_string(&output).expect("read GITHUB_OUTPUT");
        let forced: Vec<&str> = written
            .lines()
            .filter_map(|line| line.strip_prefix("forced="))
            .collect();
        assert_eq!(
            forced.len(),
            1,
            "the classifier writes `forced=` exactly once; wrote {written:?}"
        );
        Classification {
            forced: forced[0].to_owned(),
            stdout: String::from_utf8_lossy(&out.stdout).into_owned(),
        }
    }

    /// A pull request whose only change is a file no category names runs
    /// everything, and says which file did it. Before the catch-all, a
    /// `.cargo/config.toml`-only change matched no category, so every gated
    /// job skipped and the required checks went green on an untested change.
    /// Here every category is emptied so the file is unclassified whatever
    /// the real globs say; the real globs are exercised below.
    #[cfg(unix)]
    #[test]
    fn a_pull_request_changing_an_unclassified_file_forces_a_full_run() {
        if !jq_available_or_skip("a_pull_request_changing_an_unclassified_file_forces_a_full_run") {
            return;
        }
        let action = read_classify_action();
        let empty: Vec<(String, Vec<String>)> = paths_filters(&action)
            .into_iter()
            .map(|(name, globs)| {
                let globs = if name == "all" { globs } else { Vec::new() };
                (name, globs)
            })
            .collect();
        let outcome = classify("pull_request", &[".cargo/config.toml"], &empty);
        assert_eq!(outcome.forced, "true");
        let notice: Vec<&str> = outcome
            .stdout
            .lines()
            .filter(|line| line.starts_with("::notice"))
            .collect();
        assert_eq!(notice.len(), 1, "one notice: {}", outcome.stdout);
        assert!(
            notice[0].contains(r#"[".cargo/config.toml"]"#),
            "the notice names the unclassified file: {}",
            notice[0]
        );

        // The same with the real globs: a new kind of top-level file.
        let real = paths_filters(&action);
        let outcome = classify(
            "pull_request",
            &["apps/rocm/src/main.rs", "a-new-tool.cfg"],
            &real,
        );
        assert_eq!(outcome.forced, "true");
        assert!(
            outcome
                .stdout
                .contains("::notice title=Unclassified files force a full run::")
                && outcome.stdout.contains(r#"["a-new-tool.cfg"]"#),
            "the notice names only the unclassified file: {}",
            outcome.stdout
        );
    }

    /// A pull request whose every file is in some category, or inert, is not
    /// forced: each job still skips unless its own category matched.
    #[cfg(unix)]
    #[test]
    fn a_pull_request_whose_files_are_all_classified_is_not_forced() {
        if !jq_available_or_skip("a_pull_request_whose_files_are_all_classified_is_not_forced") {
            return;
        }
        let filters = paths_filters(&read_classify_action());
        for changed in [
            &[][..],
            &[
                "apps/rocm/src/main.rs",
                "crates/rocm-core/src/model_catalog.json",
                ".cargo/config.toml",
                "docs/testing.md",
                "README.md",
                "skills/rocm-doctor/SKILL.md",
                "about.toml",
                "ruff.toml",
                ".readthedocs.yaml",
                "install.sh",
                "LICENSE.TXT",
                ".github/workflows/ci.yml",
                ".github/actions/classify-changes/action.yml",
            ][..],
            &["CODE_OF_CONDUCT.md", ".github/ISSUE_TEMPLATE/bug_report.md"][..],
        ] {
            let outcome = classify("pull_request", changed, &filters);
            assert_eq!(outcome.forced, "false", "{changed:?}");
            assert!(
                !outcome.stdout.contains("::notice"),
                "no notice when nothing is unclassified ({changed:?}): {}",
                outcome.stdout
            );
        }
    }

    /// Off pull_request nothing is narrowed: the filter step is skipped, and
    /// every category is forced on, so the merge queue and `main` run the
    /// full suite.
    #[cfg(unix)]
    #[test]
    fn every_event_but_pull_request_forces_a_full_run() {
        let filters = paths_filters(&read_classify_action());
        for event in ["push", "merge_group", "workflow_dispatch", "schedule"] {
            assert_eq!(
                classify(event, &["README.md"], &filters).forced,
                "true",
                "{event}"
            );
        }
    }

    /// The catch-all subtracts every category's `_files` list from the
    /// changed files. A category whose list it does not read counts all of
    /// its files as unclassified, so a filter added without wiring it here
    /// would force a full run on every pull request touching it. The lists
    /// hold names an author chose, so they reach the script through `env:`
    /// only, never as a `${{ }}` inside `run:`.
    #[test]
    fn changes_classifier_reads_every_filter() {
        let action = read_classify_action();
        assert!(
            action
                .lines()
                .any(|line| strip_comment(line).trim() == "list-files: json"),
            "paths-filter must publish its file lists as JSON (`list-files: json`)"
        );
        let filters = paths_filters(&action);
        assert_eq!(
            paths_filter(&filters, "all"),
            ["**"],
            "the `all` filter lists every changed file"
        );
        let (script, env) = force_full_run_step(&action);
        assert!(
            !script.contains("${{"),
            "the catch-all script must read its inputs from `env:`, not `${{{{ }}}}`:\n{script}"
        );
        let read: BTreeMap<&str, &str> = env
            .iter()
            .filter_map(|(key, expression)| Some((files_output_filter(expression)?, key.as_str())))
            .collect();
        assert_eq!(read.get("all"), Some(&"ALL_FILES"), "env: {env:?}");
        for (name, _) in &filters {
            if name == "all" {
                continue;
            }
            let key = read.get(name.as_str()).unwrap_or_else(|| {
                panic!(
                    "the `{name}` filter's `_files` list is not in the catch-all's env:, so \
                     every file only it matches would count as unclassified"
                )
            });
            assert!(
                key.starts_with("CLASSIFIED_"),
                "`{name}_files` must be read as a CLASSIFIED_* variable, which the script \
                 subtracts; it is read as {key}"
            );
        }
        for filter in read.keys() {
            assert!(
                filters.iter().any(|(name, _)| name == filter),
                "the catch-all reads `{filter}_files`, but no `{filter}` filter is declared"
            );
        }
    }

    /// For every path category, paths it must match: one per glob, each
    /// matched by that glob and by no other glob of the category, so
    /// dropping any glob fails `every_path_category_glob_is_pinned_by_a_sample`.
    const CATEGORY_SAMPLES: &[(&str, &[&str])] = &[
        (
            "rust",
            &[
                "examples/tool.rs",
                "Cargo.toml",
                "Cargo.lock",
                "rust-toolchain.toml",
                "clippy.toml",
                ".cargo/config.toml",
                "apps/rocm/assets/data.json",
                "crates/rocm-core/src/model_catalog.json",
                "engines/vllm/worker/settings.toml",
                "xtask/assets/data.json",
                "tests/install-sh/run.sh",
                "fixtures/proptest-regressions/seed.txt",
                "README.md",
                "docs/testing.md",
                "skills/rocm-cli-assistant/SKILL.md",
                "MANIFEST.md",
                "coverage-floors.toml",
                "duplicate-helpers.toml",
                "runtimes/mise.toml",
                "doctor-catalog.json",
                "lychee.toml",
                "scripts/run-e2e-lane.sh",
                "install.sh",
                ".github/scripts/gpu-preflight.sh",
                ".github/dependabot.yml",
                ".pre-commit-config.yaml",
                ".github/workflows/ci.yml",
                ".github/actions/classify-changes/action.yml",
            ],
        ),
        (
            "heavy",
            &[
                "build.rs",
                "Cargo.toml",
                "Cargo.lock",
                "rust-toolchain.toml",
                ".cargo/config.toml",
                "clippy.toml",
                "runtimes/mise.toml",
                "scripts/README.txt",
                "xtask/assets/data.json",
                "engines/vllm/worker/settings.toml",
                "apps/rocm/assets/data.json",
                "crates/rocm-core/src/model_catalog.json",
                "tool.py",
                ".github/scripts/gpu-preflight.sh",
                ".github/scripts/Invoke-WslBash.ps1",
                "smoke.feature",
                "tests/e2e-cucumber/fixtures/data.json",
                "tests/remote-ssh/Dockerfile",
                "skills/rocm-doctor/reference.md",
                "install.cmd",
                "LICENSE.TXT",
                "docs/keys/rocm-cli-release-current-public.pem",
                ".github/prompts/issue-triage.txt",
                ".github/workflows/ci.yml",
                ".github/actions/classify-changes/action.yml",
            ],
        ),
        (
            "tpn",
            &[
                "Cargo.lock",
                "apps/rocm/Cargo.toml",
                "about.toml",
                "about.hbs",
                "THIRD_PARTY_NOTICES.txt",
                "xtask/src/tpn.rs",
                ".github/workflows/ci.yml",
                ".github/actions/classify-changes/action.yml",
            ],
        ),
        (
            "lint",
            &[
                "scripts/README.txt",
                "engines/vllm/worker/settings.toml",
                "tool.py",
                "tool.sh",
                "tool.ps1",
                "ruff.toml",
                "PSScriptAnalyzerSettings.psd1",
                ".github/workflows/ci.yml",
                ".github/actions/classify-changes/action.yml",
            ],
        ),
        (
            "docs",
            &[
                "docs/rocm-docs/index.md",
                "README.md",
                "CONTRIBUTING.md",
                "docs/vllm.md",
                "docs/wsl.md",
                ".readthedocs.yaml",
                ".github/workflows/ci.yml",
                ".github/actions/classify-changes/action.yml",
            ],
        ),
        (
            "skills",
            &[
                "skills/rocm-doctor/SKILL.md",
                ".github/workflows/ci.yml",
                ".github/actions/classify-changes/action.yml",
            ],
        ),
        (
            "serve",
            &[
                "engines/vllm/Cargo.toml",
                "runtimes/mise.toml",
                "crates/rocm-core/src/lib.rs",
                "crates/rocm-engine-protocol/src/lib.rs",
                "apps/rocm/src/main.rs",
                "apps/rocmd/src/main.rs",
                "tests/e2e-cucumber/README.md",
                "crates/e2e-report/src/lib.rs",
                "xtask/src/main.rs",
                "smoke.feature",
                "scripts/run-e2e-lane.sh",
                ".github/scripts/gpu-preflight.sh",
                "Cargo.toml",
                "Cargo.lock",
                "rust-toolchain.toml",
                ".cargo/config.toml",
                ".github/workflows/e2e-selfhosted.yml",
                ".github/actions/classify-changes/action.yml",
            ],
        ),
        (
            "runtimes",
            &[
                "runtimes/mise.toml",
                "xtask/src/deps/mod.rs",
                "crates/rocm-deps/src/pins_gen.rs",
            ],
        ),
        (
            "inert",
            &[
                "AGENTS.md",
                "CODE_OF_CONDUCT.md",
                "SECURITY.md",
                ".github/CODEOWNERS",
                ".github/ISSUE_TEMPLATE/bug_report.md",
                ".github/pull_request_template.md",
                ".github/copilot-instructions.md",
                ".github/prompts/release-readiness-narrative.txt",
                ".github/triage-maintainers.txt",
                ".github/scan_tools_configs/zizmor.yml",
            ],
        ),
    ];

    /// Every glob of every path category is held in place by a sample path
    /// that only it matches: removing a glob fails here, and so does
    /// narrowing one until it no longer matches its sample, but a narrowing
    /// that keeps the sample (`tests/remote-ssh/**` cut down to the sample
    /// `tests/remote-ssh/Dockerfile`) passes. A new glob or category needs its
    /// sample added above. The serve matrix deliberately leaves out the dash
    /// crates.
    #[test]
    fn every_path_category_glob_is_pinned_by_a_sample() {
        let filters = paths_filters(&read_classify_action());
        for (category, globs) in &filters {
            if category == "all" {
                continue;
            }
            let samples = CATEGORY_SAMPLES
                .iter()
                .find_map(|(name, samples)| (name == category).then_some(*samples))
                .unwrap_or_else(|| {
                    panic!("the `{category}` category has no entry in CATEGORY_SAMPLES")
                });
            for sample in samples {
                assert!(
                    filter_matches(globs, sample),
                    "`{sample}` must be in the `{category}` category"
                );
            }
            for glob in globs {
                assert!(
                    samples.iter().any(|sample| {
                        glob_matches(glob, sample)
                            && globs
                                .iter()
                                .filter(|other| *other != glob)
                                .all(|other| !glob_matches(other, sample))
                    }),
                    "no sample in CATEGORY_SAMPLES for `{category}` is matched by `{glob}` \
                     alone, so removing the glob would go unnoticed"
                );
            }
        }
        for (category, _) in CATEGORY_SAMPLES {
            assert!(
                filters.iter().any(|(name, _)| name == category),
                "CATEGORY_SAMPLES names `{category}`, which the action does not declare"
            );
        }
        let serve = paths_filter(&filters, "serve");
        for path in [
            "crates/rocm-dash-tui/src/lib.rs",
            "crates/rocm-dash-tui/Cargo.toml",
        ] {
            assert!(
                !filter_matches(serve, path),
                "`{path}` cannot change serve behaviour and must stay out of `serve`"
            );
        }
    }

    /// Cargo's configuration is in every category that compiles, and the files
    /// the builds and tests read (crate data, fixtures, docs) are in `rust`. A
    /// file in none of them used to skip every gated job.
    /// [`every_path_category_glob_is_pinned_by_a_sample`] pins each glob.
    #[test]
    fn cargo_config_crate_data_and_docs_are_classified() {
        let filters = paths_filters(&read_classify_action());
        for category in ["rust", "heavy", "serve"] {
            assert!(
                filter_matches(paths_filter(&filters, category), ".cargo/config.toml"),
                "`.cargo/config.toml` must be in the `{category}` category"
            );
        }
        let rust = paths_filter(&filters, "rust");
        for path in [
            "crates/rocm-core/src/model_catalog.json",
            "apps/rocm/assets/x.json",
            "engines/vllm/worker/x.toml",
            "tests/e2e-cucumber/fixtures/x.ps1",
            "tests/remote-ssh/examination.json",
            "README.md",
            "docs/nightly-on-the-queue.md",
            "docs/architecture.md",
            "skills/rocm-cli-assistant/SKILL.md",
            "doctor-catalog.json",
            "Cargo.lock",
            "Cargo.toml",
            "apps/rocm/Cargo.toml",
            "rust-toolchain.toml",
            "xtask/assets/data.json",
            "fixtures/proptest-regressions/seed.txt",
            "runtimes/mise.toml",
        ] {
            assert!(
                filter_matches(rust, path),
                "`{path}` must be in the `rust` category"
            );
        }
        // CI's own definition, workflow or action, re-runs whatever it gates.
        for (name, globs) in &filters {
            assert_eq!(
                filter_matches(globs, ".github/workflows/ci.yml"),
                filter_matches(globs, ".github/actions/classify-changes/action.yml"),
                "the `{name}` category must hold `.github/actions/**` exactly when it holds \
                 `.github/workflows/**`"
            );
        }
    }

    /// The repository files a job's own lines name: a local action it `uses:`
    /// (`./x` stands for `x/action.yml`) and every path under `.github/`,
    /// `scripts/`, `tests/` or an `install*` file at the root that a `run:`,
    /// `with:` or `env:` line spells out and that exists in the tree, written
    /// from the root or from the workspace variable. A path built at run time
    /// or written relative to another directory is not seen.
    fn job_file_refs(block: &str) -> std::collections::BTreeSet<String> {
        const ROOTS: [&str; 4] = [".github/", "scripts/", "tests/", "install"];
        let root = repo_root();
        let mut refs = std::collections::BTreeSet::new();
        for line in block.lines() {
            if line.trim_start().starts_with('#') {
                continue;
            }
            let code = strip_comment(line);
            let trimmed = code.trim().trim_start_matches("- ").trim();
            if let Some(action) = trimmed.strip_prefix("uses:") {
                if let Some(dir) = strip_quotes(action.trim()).strip_prefix("./") {
                    refs.insert(format!("{}/action.yml", dir.trim_end_matches('/')));
                }
                continue;
            }
            let is_path_char =
                |c: char| c.is_ascii_alphanumeric() || matches!(c, '_' | '-' | '.' | '/' | '\\');
            for token in code.split(|c: char| !is_path_char(c)) {
                let token = token.replace('\\', "/");
                // `$env:GITHUB_WORKSPACE\x` and `${{ github.workspace }}/x`
                // name `x` from the root.
                let token = token.strip_prefix("GITHUB_WORKSPACE").unwrap_or(&token);
                let token = token
                    .trim_start_matches("./")
                    .trim_start_matches('/')
                    .trim_end_matches(['.', '/']);
                if ROOTS.iter().any(|r| token.starts_with(r)) && root.join(token).is_file() {
                    refs.insert(token.to_owned());
                }
            }
        }
        refs
    }

    #[test]
    fn job_file_refs_finds_run_paths_and_local_actions() {
        let block = "    steps:\n\
                     \x20     - uses: ./.github/actions/classify-changes\n\
                     \x20     - run: bash .github/scripts/gpu-preflight.sh\n\
                     \x20     - run: python .\\scripts\\triage_issue.py --self-test\n\
                     \x20       & \"$env:GITHUB_WORKSPACE\\.github\\scripts\\Invoke-WslBash.ps1\" -Script\n\
                     \x20       bash ${{ github.workspace }}/scripts/run-e2e-lane.sh\n\
                     \x20     # bash scripts/reclaim-gpu.sh\n\
                     \x20     - run: echo tests/no/such/file.sh\n";
        let refs: Vec<String> = job_file_refs(block).into_iter().collect();
        assert_eq!(
            refs,
            [
                ".github/actions/classify-changes/action.yml",
                ".github/scripts/Invoke-WslBash.ps1",
                ".github/scripts/gpu-preflight.sh",
                "scripts/run-e2e-lane.sh",
                "scripts/triage_issue.py",
            ]
        );
    }

    /// A job gated on a path category runs only when that category matches, so
    /// every file the job runs or reads must be in it: otherwise a pull request
    /// that changes only that file skips the job that uses it. A changed file
    /// that matches some category is not forced to a full run, so being in
    /// another category does not help. Checked for every job of both
    /// workflows that read `changes` outputs, against every path category the
    /// job reads (a step-level gate counts as the job's). "Every file" means
    /// every file [`job_file_refs`] finds: a local action, or a path under
    /// `.github/`, `scripts/`, `tests/` or `install*` spelled out in the job.
    /// Each workflow must yield at least one gated job and one such file, so a
    /// workflow whose gates or paths stop being recognised fails instead of
    /// passing with nothing checked.
    #[test]
    fn every_file_a_gated_job_uses_is_in_its_gating_category() {
        let filters = paths_filters(&read_classify_action());
        let mut problems = Vec::new();
        for workflow in ["ci.yml", "e2e-selfhosted.yml"] {
            let text = read_workflow(workflow);
            let mut gated_jobs = 0usize;
            let mut checked = 0usize;
            for (job, block) in ci_jobs(&text) {
                let gates: Vec<&(String, Vec<String>)> = changes_output_reads(&block)
                    .into_iter()
                    .filter_map(|name| filters.iter().find(|(f, _)| *f == name))
                    .collect();
                if gates.is_empty() {
                    continue;
                }
                gated_jobs += 1;
                for file in job_file_refs(&block) {
                    checked += 1;
                    for (category, globs) in &gates {
                        if !filter_matches(globs, &file) {
                            problems.push(format!(
                                "{workflow} job `{job}` uses {file}, which its gate \
                                 `{category}` does not match"
                            ));
                        }
                    }
                }
            }
            assert!(
                gated_jobs > 0,
                "found no job in {workflow} gated on a path category"
            );
            assert!(checked > 0, "found no file a gated job in {workflow} uses");
        }
        assert!(problems.is_empty(), "{}", problems.join("\n"));
    }

    /// A file a test reads from outside its crate selects the reader in
    /// `cargo xtask affected` ([`crate::cross_crate_reads::CROSS_CRATE_READS`],
    /// [`crate::affected::XTASK_READ_DOCS`]). If the `rust` category did not
    /// also match it, `needs.changes.outputs.rust` would stay false for a pull
    /// request that touches only that file, and the `test` job's every step —
    /// including the `cargo nextest run` that would run the reader — would
    /// skip. None of them may be `inert` either.
    #[test]
    fn every_cross_crate_read_is_in_the_rust_filter() {
        let filters = paths_filters(&read_classify_action());
        let rust = paths_filter(&filters, "rust");
        let inert = paths_filter(&filters, "inert");
        // A path each table pattern matches: `*.rs` is a file-name suffix, a
        // trailing `/` a directory prefix, anything else an exact path.
        let samples = |pattern: &str| -> Vec<String> {
            if let Some(suffix) = pattern.strip_prefix('*') {
                vec![format!("x{suffix}"), format!("some/dir/x{suffix}")]
            } else if pattern.ends_with('/') {
                vec![format!("{pattern}x.md"), format!("{pattern}sub/x.json")]
            } else {
                vec![pattern.to_owned()]
            }
        };
        let paths: Vec<String> = crate::cross_crate_reads::CROSS_CRATE_READS
            .iter()
            .flat_map(|(pattern, _)| samples(pattern))
            .chain(
                crate::affected::XTASK_READ_DOCS
                    .iter()
                    .map(ToString::to_string),
            )
            .collect();
        for path in paths {
            assert!(
                filter_matches(rust, &path),
                "`{path}` is read by a test from outside its crate, but the `rust` category \
                 in {CLASSIFY_ACTION} does not match it, so an edit to it alone skips the \
                 rust-gated jobs instead of running the test that reads it"
            );
            assert!(
                !filter_matches(inert, &path),
                "`{path}` is read by a test, so it cannot be `inert`"
            );
        }
    }

    /// Both workflows classify paths through the one action: neither keeps a
    /// private copy of the filters to drift from the other (the self-hosted
    /// copy of `heavy` had already lost `runtime-deps.toml`). The local action
    /// is read from the workspace, so the job checks out first.
    #[test]
    fn both_change_jobs_classify_through_the_shared_action() {
        for workflow in ["ci.yml", "e2e-selfhosted.yml"] {
            let text = read_workflow(workflow);
            let block = job_block(&text, "changes");
            let steps = job_steps(block).expect("the `changes` job has steps");
            let uses = |step: &str| {
                step.lines()
                    .filter_map(|line| {
                        strip_comment(line)
                            .trim()
                            .trim_start_matches("- ")
                            .strip_prefix("uses: ")
                    })
                    .map(str::trim)
                    .next()
                    .map(str::to_owned)
            };
            let classify_at = steps
                .iter()
                .position(|(_, step)| {
                    uses(step).as_deref() == Some("./.github/actions/classify-changes")
                })
                .unwrap_or_else(|| {
                    panic!("{workflow}'s `changes` job must use ./.github/actions/classify-changes")
                });
            assert!(
                steps[..classify_at]
                    .iter()
                    .any(|(_, step)| uses(step).is_some_and(|u| u.starts_with("actions/checkout@"))),
                "{workflow}'s `changes` job must check out before using the local action"
            );
            assert_eq!(
                steps[classify_at]
                    .1
                    .lines()
                    .find_map(|line| strip_comment(line).trim().strip_prefix("id: ")),
                Some("classify"),
                "{workflow}: the classify step's id is `classify`, which the outputs read"
            );
            // paths-filter reads a pull request's files from the API.
            // Exactly these: `contents: read` to check out, `pull-requests:
            // read` for paths-filter, and no write scope.
            let permissions = job_mapping(block, "permissions");
            let want: BTreeMap<String, String> = [("contents", "read"), ("pull-requests", "read")]
                .into_iter()
                .map(|(scope, level)| (scope.to_owned(), level.to_owned()))
                .collect();
            assert_eq!(permissions, want, "{workflow}'s `changes` job permissions");
        }
        // The filter step runs on pull requests only: anywhere else there is
        // no pull request to list, and the catch-all forces every category.
        let action = read_classify_action();
        let filter_step = job_steps(&action)
            .expect("the action has steps")
            .into_iter()
            .find_map(|(_, step)| step.contains("dorny/paths-filter@").then_some(step))
            .expect("the action runs paths-filter");
        let lines: Vec<&str> = filter_step.lines().collect();
        assert!(
            lines
                .iter()
                .any(|line| strip_comment(line).trim() == "id: filter"),
            "the paths-filter step's id is `filter`, which the outputs read"
        );
        assert!(
            lines.iter().any(
                |line| strip_comment(line).trim() == "if: github.event_name == 'pull_request'"
            ),
            "the paths-filter step must be gated on `github.event_name == 'pull_request'`"
        );
        for (path, text) in all_workflows_and_actions() {
            if path == CLASSIFY_ACTION {
                continue;
            }
            assert!(
                !text.contains("dorny/paths-filter"),
                "{path} runs paths-filter itself; classify through {CLASSIFY_ACTION} instead"
            );
        }
    }

    /// The `value:` of every output the action declares.
    fn action_outputs(action: &str) -> BTreeMap<String, String> {
        let block = top_level_block(action, "outputs");
        let mut outputs = BTreeMap::new();
        let mut current: Option<String> = None;
        for line in block.lines() {
            let code = strip_comment(line);
            if code.trim().is_empty() {
                continue;
            }
            if indent_of(code) == 2 {
                current = code.trim().strip_suffix(':').map(str::to_owned);
            } else if let (Some(name), Some(value)) =
                (&current, code.trim().strip_prefix("value: "))
            {
                outputs.insert(name.clone(), value.trim().to_owned());
            }
        }
        outputs
    }

    /// The `changes` outputs a workflow reads: every whole
    /// `needs.changes.outputs.<name>` reference outside a YAML comment. The
    /// name runs to the end of the identifier, so `rust_x` is not a read of
    /// `rust`, and a reference preceded by an identifier character is not one.
    fn changes_output_reads(text: &str) -> std::collections::BTreeSet<String> {
        const PREFIX: &str = "needs.changes.outputs.";
        let is_ident = |c: char| c.is_ascii_alphanumeric() || c == '_' || c == '-';
        let mut reads = std::collections::BTreeSet::new();
        for line in text.lines() {
            let code = if line.trim_start().starts_with('#') {
                ""
            } else {
                strip_comment(line)
            };
            for (at, _) in code.match_indices(PREFIX) {
                if code[..at]
                    .chars()
                    .next_back()
                    .is_some_and(|c| is_ident(c) || c == '.')
                {
                    continue;
                }
                let name: String = code[at + PREFIX.len()..]
                    .chars()
                    .take_while(|c| is_ident(*c))
                    .collect();
                reads.insert(name);
            }
        }
        reads
    }

    #[test]
    fn changes_output_reads_skips_comments_and_longer_names() {
        let text = "\
    if: needs.changes.outputs.rust == 'true'
    # needs.changes.outputs.lint == 'true'
# needs.changes.outputs.e2e == 'true'
    if: x # needs.changes.outputs.docs
    if: needs.changes.outputs.heavy_x == 'true'
    if: xneeds.changes.outputs.tpn == 'true'
";
        let reads: Vec<String> = changes_output_reads(text).into_iter().collect();
        assert_eq!(reads, ["heavy_x", "rust"]);
    }

    /// Every output is a comparison with the string 'true'. paths-filter sets
    /// a filter's output to the string 'false' when it does not match, and
    /// 'false' is truthy in an expression, so the old
    /// `steps.filter.outputs.X || steps.all.outputs.forced` never let a forced
    /// run win on a pull request.
    #[test]
    fn change_outputs_compare_with_the_string_true() {
        let action = read_classify_action();
        let outputs = action_outputs(&action);
        let filters = paths_filters(&action);
        for (name, _) in &filters {
            if name == "all" || name == "inert" {
                continue;
            }
            // `runtimes` is deliberately never forced: see its own output
            // description and `runtime_locks_job_is_read_only_and_runs_only_for_runtime_changes`.
            if name == "runtimes" {
                assert_eq!(
                    outputs.get(name).map(String::as_str),
                    Some("${{ steps.filter.outputs.runtimes == 'true' }}"),
                    "the action's `runtimes` output must not fold in the forced fallback"
                );
                continue;
            }
            assert_eq!(
                outputs.get(name).map(String::as_str),
                Some(
                    format!(
                        "${{{{ steps.filter.outputs.{name} == 'true' || \
                         steps.all.outputs.forced == 'true' }}}}"
                    )
                    .as_str()
                ),
                "the action's `{name}` output"
            );
        }
        for name in outputs.keys() {
            assert!(
                filters.iter().any(|(filter, _)| filter == name),
                "the action's `{name}` output is not a path category"
            );
        }
        let mut read_outputs = std::collections::BTreeSet::new();
        // Outputs that are not a path category, each read by its workflow.
        let not_categories = [
            ("ci.yml", "windows"),
            ("e2e-selfhosted.yml", "sdk_version_matrix"),
            ("e2e-selfhosted.yml", "sdk_pins"),
        ];
        for workflow in ["ci.yml", "e2e-selfhosted.yml"] {
            let text = read_workflow(workflow);
            let job = job_mapping(job_block(&text, "changes"), "outputs");
            let reads = changes_output_reads(&text);
            for (key, value) in &job {
                assert!(
                    reads.contains(key),
                    "{workflow}'s `changes` job exports `{key}`, which no job reads"
                );
                if not_categories.contains(&(workflow, key.as_str())) {
                    continue;
                }
                assert_eq!(
                    value,
                    &format!("${{{{ steps.classify.outputs.{key} == 'true' }}}}"),
                    "{workflow}'s `changes` output `{key}`"
                );
                assert!(
                    outputs.contains_key(key),
                    "the action has no `{key}` output"
                );
                read_outputs.insert(key.clone());
            }
            // Every category a job reads is exported.
            for name in &reads {
                assert!(
                    job.contains_key(name),
                    "{workflow} reads `needs.changes.outputs.{name}`, which `changes` does not export"
                );
            }
        }
        for name in outputs.keys() {
            assert!(
                read_outputs.contains(name),
                "the action's `{name}` output is exported by no `changes` job"
            );
        }
    }

    /// Dependabot's github-actions updater reads `.github/workflows` from `/`
    /// but does not follow a local `uses: ./...` into a composite action, so
    /// each local action's directory is listed by name, or its pins (the
    /// paths-filter one in classify-changes) are never bumped. The list is
    /// compared both ways, so an entry left behind by a removed action fails
    /// too.
    #[test]
    fn dependabot_bumps_the_pins_in_every_local_action() {
        let config = std::fs::read_to_string(repo_root().join(".github/dependabot.yml"))
            .expect("reading .github/dependabot.yml")
            .replace("\r\n", "\n");
        let start = config
            .find("  - package-ecosystem: github-actions\n")
            .expect("dependabot.yml has a github-actions entry");
        let rest = &config[start + 1..];
        let entry = &rest[..rest.find("\n  - package-ecosystem:").unwrap_or(rest.len())];
        assert!(
            !entry
                .lines()
                .any(|line| line.trim().starts_with("directory:")),
            "the github-actions entry lists `directories:`; Dependabot rejects `directory:` \
             alongside it"
        );
        let lines: Vec<&str> = entry.lines().collect();
        let at = lines
            .iter()
            .position(|line| line.trim() == "directories:")
            .expect("the github-actions entry has a `directories:` list");
        let indent = indent_of(lines[at]);
        let directories: Vec<String> = lines[at + 1..]
            .iter()
            .filter(|line| !line.trim().is_empty() && !line.trim_start().starts_with('#'))
            .take_while(|line| indent_of(line) > indent)
            .filter_map(|line| strip_comment(line).trim().strip_prefix("- "))
            .map(|item| strip_quotes(item.trim()))
            .collect();
        let mut wanted = vec!["/".to_owned()];
        for (path, _) in all_local_actions() {
            let dir = path
                .rsplit_once('/')
                .expect("an action file sits in a directory")
                .0;
            wanted.push(format!("/{dir}"));
        }
        let mut listed = directories;
        listed.sort();
        wanted.sort();
        assert_eq!(
            listed, wanted,
            "dependabot.yml's github-actions `directories:` must list `/` and every local \
             action's directory, and nothing else (a stale entry names a removed action)"
        );
    }

    /// Every third-party action, in a workflow or a local action, is pinned to
    /// a full commit SHA with the version in a trailing comment: a moving tag
    /// lets a retagged or compromised action into CI silently.
    #[test]
    fn every_action_reference_is_pinned_to_a_full_commit_sha() {
        let mut checked = 0;
        for (path, text) in all_workflows_and_actions() {
            for line in text.lines() {
                let Some(reference) = line.trim().trim_start_matches("- ").strip_prefix("uses: ")
                else {
                    continue;
                };
                if reference.starts_with("./") {
                    continue;
                }
                checked += 1;
                let (target, comment) = reference.split_once(" # ").unwrap_or_else(|| {
                    panic!("{path}: `{reference}` has no `# <version>` comment")
                });
                let sha = target
                    .rsplit_once('@')
                    .unwrap_or_else(|| panic!("{path}: `{reference}` has no `@<sha>`"))
                    .1;
                assert!(
                    sha.len() == 40 && sha.bytes().all(|b| b.is_ascii_hexdigit()),
                    "{path}: `{reference}` is not pinned to a full commit SHA"
                );
                assert!(!comment.trim().is_empty(), "{path}: `{reference}`");
            }
        }
        assert!(checked > 0, "found no `uses:` to check");
    }

    /// `clippy.toml` sets which lints fire, so a change to it alone must still
    /// run clippy: in CI through the classify-changes action's `rust` category
    /// (the `clippy` job) and `heavy` category (the Windows lane's clippy
    /// steps), and before a push through the two clippy hooks' `files:`
    /// patterns. An unclassified file would force a full run anyway; naming it
    /// in both categories keeps that from depending on nobody marking it inert.
    #[test]
    fn a_clippy_toml_only_change_still_runs_clippy() {
        let filters = paths_filters(&read_classify_action());
        for category in ["rust", "heavy"] {
            assert!(
                filter_matches(paths_filter(&filters, category), "clippy.toml"),
                "the classify-changes action's `{category}` category must match \
                 `clippy.toml`, or an edit to it alone skips the clippy it configures"
            );
        }
        let config = std::fs::read_to_string(repo_root().join(".pre-commit-config.yaml"))
            .expect("reading .pre-commit-config.yaml")
            .replace("\r\n", "\n");
        for id in ["cargo-clippy", "cargo-clippy-e2e"] {
            let block = hook_block(&config, id);
            let files = block
                .lines()
                .find_map(|line| strip_comment(line).trim().strip_prefix("files:"))
                .map_or_else(
                    || panic!("hook `{id}` sets a `files:` pattern:\n{block}"),
                    |value| strip_quotes(value.trim()),
                );
            let pattern = regex::Regex::new(&files).expect("the `files:` pattern compiles");
            for path in ["clippy.toml", "crates/rocm-core/src/lib.rs"] {
                assert!(
                    pattern.is_match(path),
                    "hook `{id}`'s `files: {files}` must match `{path}`"
                );
            }
        }
    }

    /// Every script under `scripts/` or `.github/scripts/` that an xtask
    /// source names, in a test or a const such as `SHARED_PREFLIGHT`, and that
    /// exists, sits in the `rust` category of the classify-changes action and not in
    /// `inert`, and sends `cargo xtask affected` to the whole workspace. No
    /// crate owns those scripts; without the category the rust-gated jobs skip
    /// on a pull request that edits only the script, and the tests that read or
    /// drive it never run there. `every_cross_crate_read_selects_its_reader`
    /// cannot see these reads, because the path is held in a const or a string
    /// rather than written out at a `repo_root().join(...)` call.
    #[test]
    fn scripts_xtask_tests_read_are_in_the_rust_filter() {
        use std::collections::BTreeSet;

        let filters = paths_filters(&read_classify_action());
        let rust = paths_filter(&filters, "rust");
        let inert = paths_filter(&filters, "inert");
        let named_pattern =
            regex::Regex::new(r#""((?:\.github/)?scripts/[A-Za-z0-9_./-]+\.[a-z0-9]+)""#)
                .expect("script path pattern compiles");
        let mut named = BTreeSet::new();
        for entry in std::fs::read_dir(repo_root().join("xtask/src")).expect("xtask/src") {
            let path = entry.expect("dir entry").path();
            if path.extension().is_none_or(|e| e != "rs") {
                continue;
            }
            let text = std::fs::read_to_string(&path).expect("read xtask source");
            for c in named_pattern.captures_iter(&text) {
                named.insert(c[1].to_owned());
            }
        }
        // The names come from the consts the preflight tests read through,
        // not from literals here: this file is scanned too, so a literal in
        // this assertion would be found by the scan it is meant to check.
        assert!(
            named.contains(SHARED_PREFLIGHT) && named.contains(HOST_BASELINE),
            "the scan must find the scripts the preflight contract tests read; found {named:?}"
        );
        let graph = crate::affected::load_graph().expect("read the workspace graph");
        // A name with no file behind it is a sample path a classification
        // test feeds the filters (`scripts/README.txt`), not a read.
        for script in named.iter().filter(|s| repo_root().join(s).is_file()) {
            assert!(
                filter_matches(rust, script),
                "xtask names `{script}`, but the `rust` category in {CLASSIFY_ACTION} does \
                 not match it, so an edit to it alone skips the tests that read it"
            );
            assert!(
                !filter_matches(inert, script),
                "xtask names `{script}`, so it cannot be `inert`"
            );
            assert_eq!(
                crate::affected::select_with_readers(std::slice::from_ref(script), &graph),
                crate::affected::Selection::Workspace,
                "`{script}` gates the rust jobs on, but `cargo xtask affected` would not run \
                 the whole workspace for it"
            );
        }
    }

    #[test]
    fn workflows_use_distinct_concurrency_groups() {
        // Isolation comes from the group KEY differing per workflow. Extract the
        // actual concurrency.group value from each and assert (a) ci.yml keeps
        // supersession (e2e-selfhosted.yml scopes it to pull_request, see
        // `self_hosted_supersession_is_scoped_to_pull_requests`), (b) both key on
        // github.workflow, and (c) the two group expressions and workflow names differ — so at runtime the groups are
        // distinct and an offline-runner stall in one can't hold the other.
        let ci = read_workflow("ci.yml");
        let sh = read_workflow("e2e-selfhosted.yml");
        let ci_group = concurrency_group(&ci);
        let sh_group = concurrency_group(&sh);

        for (label, group) in [("ci.yml", &ci_group), ("e2e-selfhosted.yml", &sh_group)] {
            assert!(
                group.contains("github.workflow"),
                "{label} concurrency.group must be namespaced by github.workflow \
                 (got `{group}`) (EAI-7548)"
            );
        }
        // Both keep supersession; e2e-selfhosted.yml narrows it to pull_request
        // (see `self_hosted_supersession_is_scoped_to_pull_requests`).
        assert!(
            ci.contains("cancel-in-progress: true"),
            "ci.yml must keep cancel-in-progress: true"
        );
        // The github.workflow-keyed groups resolve via the workflow `name:`; those
        // names must differ for the runtime groups to be distinct.
        assert_ne!(
            workflow_name(&ci),
            workflow_name(&sh),
            "the two workflows must have different `name:` values so their \
             github.workflow-keyed concurrency groups are distinct (EAI-7548)"
        );
    }

    #[test]
    fn self_hosted_prebuilt_e2e_lanes_export_rocmd() {
        let workflow = read_workflow("e2e-selfhosted.yml");
        assert_prebuilt_e2e_lanes_export_rocmd("e2e-selfhosted.yml", &workflow);
    }

    #[test]
    fn nightly_prebuilt_e2e_lanes_export_rocmd() {
        let workflow = read_workflow("nightly.yml");
        assert_prebuilt_e2e_lanes_export_rocmd("nightly.yml", &workflow);
    }

    #[test]
    fn self_hosted_prebuilt_e2e_lanes_enable_test_hooks() {
        let workflow = read_workflow("e2e-selfhosted.yml");
        assert_prebuilt_e2e_lanes_enable_test_hooks("e2e-selfhosted.yml", &workflow);
    }

    #[test]
    fn nightly_prebuilt_e2e_lanes_enable_test_hooks() {
        let workflow = read_workflow("nightly.yml");
        assert_prebuilt_e2e_lanes_enable_test_hooks("nightly.yml", &workflow);
    }

    #[test]
    fn gpu_prewarm_caches_are_namespaced_by_source_layout() {
        // The shared tree survives `git clean` and every branch on the runner.
        // A branch that composes runtimes under a new source layout would
        // otherwise leave keys and manifests in that tree which code on the
        // previous layout cannot read, poisoning the lanes it never touched.
        for workflow_name in ["e2e-selfhosted.yml", "nightly.yml"] {
            let workflow = read_workflow(workflow_name);
            assert!(
                workflow.contains("e2e-prewarm-multi-arch-v2"),
                "{workflow_name} must isolate the canonical multi-arch runtime tree"
            );
            assert!(
                !workflow.lines().any(|line| {
                    line.trim_end().ends_with("e2e-prewarm\"")
                        || line.trim_end().ends_with("e2e-prewarm'")
                }),
                "{workflow_name} still uses the generation-agnostic pre-warm tree"
            );
        }
    }

    /// The Windows lane must hand its lifecycle E2E run the release binaries the
    /// Build step already produced.
    ///
    /// Without `ROCM_CLI_BINARY`, `cargo xtask e2e` builds `rocm`/`rocmd` for
    /// itself WITH `--features rocm/e2e-test-hooks`. That is a different feature
    /// resolution than the Build step's, so cargo rebuilds the entire release
    /// graph instead of reusing it — a second 3-4 minute release build on a job
    /// that sits on the critical path of CI wall clock.
    ///
    /// Note this is the mirror image of
    /// [`assert_prebuilt_e2e_lanes_enable_test_hooks`]: lanes running the FULL
    /// suite must build WITH the hooks, while this lifecycle-only lane must build
    /// WITHOUT them. `E2E_ONLY_LIFECYCLE` keeps it to @lifecycle scenarios, none
    /// of which use a scripted seam, and the lane packages and installs the
    /// binary through the real installer — so it must ship what a release ships.
    #[test]
    fn ci_windows_lifecycle_lane_reuses_the_binaries_it_built() {
        let ci = read_workflow("ci.yml");
        let windows = job_block(&ci, "windows-release");

        assert!(
            windows.contains("cargo build --release -p rocm -p rocmd"),
            "the Windows lane must pre-build the release binaries"
        );

        assert!(
            windows.contains("cargo xtask e2e"),
            "the Windows lane must run the lifecycle E2E suite"
        );

        // A bare `run: cargo xtask e2e` is exactly the regression this guards:
        // no run block can export the binaries, so xtask rebuilds them itself.
        let lifecycle = multiline_run_blocks(windows)
            .into_iter()
            .find(|block| invokes_e2e(block))
            .unwrap_or_else(|| "<no multiline run block invoking `cargo xtask e2e`>".to_owned());

        for var in ["ROCM_CLI_BINARY", "ROCM_CLI_ROCMD_BINARY"] {
            assert!(
                lifecycle.contains(var),
                "the Windows lifecycle lane must export {var} so `cargo xtask e2e` \
                 reuses the already-built release binaries instead of recompiling \
                 the whole release graph under a different feature set:\n{lifecycle}"
            );
        }

        // Naming the variables is not enough: pointing them at `target\debug\`
        // would satisfy the check above while defeating the reuse this test is
        // named for. Pin the whole assignment for BOTH, so neither can drift to a
        // debug or stale target dir. `assert_prebuilt_e2e_lanes_export_rocmd` pins
        // only `rocmd` for the other PowerShell prebuilt lanes; closing that half
        // of the mirror belongs with the shared helper, not here.
        for (var, exe) in [
            ("ROCM_CLI_BINARY", "rocm.exe"),
            ("ROCM_CLI_ROCMD_BINARY", "rocmd.exe"),
        ] {
            assert!(
                lifecycle.contains(&format!("$env:{var} = \"$targetDir\\release\\{exe}\"")),
                "the Windows lifecycle lane must export the RELEASE {exe} path — the \
                 binaries the Build step produced, not a debug or stale target dir:\n{lifecycle}"
            );
        }

        // The fail-fast guard is a deliberate part of this lane: without it a
        // missing binary surfaces as a `failed to run` deep in the suite. Nothing
        // else here references it, so without this assertion the whole
        // `Test-Path`/`throw` block can be deleted with every test still green.
        assert!(
            lifecycle.contains("Test-Path -LiteralPath")
                && lifecycle.contains("throw \"expected the Build step to have produced"),
            "the Windows lifecycle lane must fail fast, naming the missing binary, \
             when the Build step did not produce it:\n{lifecycle}"
        );

        assert!(
            !lifecycle.contains("e2e-test-hooks"),
            "the lifecycle-only lane packages and installs what a release ships, \
             so it must NOT carry the test hooks:\n{lifecycle}"
        );
    }

    /// The hermetic comfyui-01/02/03 scenarios and the native-Windows vLLM
    /// refusal scenarios serve-33/34/35 (no GPU, no network, no
    /// `release.yml` must build the shipped binaries with no feature flags, so a
    /// test-only feature cannot reach a release artefact.
    ///
    /// Scoped to `release.yml` deliberately, and that scope is narrower than
    /// "nothing shipped" — stated here rather than implied, so this guard is not
    /// read as a guarantee it does not make. `nightly.yml` also builds
    /// `-p rocm -p rocmd` and publishes the result (`gh release create
    /// --prerelease`), and nothing here checks those builds. They carry no
    /// features today. A wholesale scan of `nightly.yml` cannot be the fix:
    /// that file legitimately builds `--features rocm/e2e-test-hooks` for its
    /// E2E lanes, so covering it needs a check aimed at the publishing jobs
    /// alone.
    ///
    /// Shape-based rather than a deny-list of feature names: a deny-list only
    /// catches the features that existed when it was written. The pre-existing
    /// guard spells `e2e-test-hooks` literally, which does not match the
    /// substring `e2e-oom-fault-injection`, so a release build carrying only
    /// the new one would have passed.
    ///
    /// Matches `--features`, `--all-features` and `-F` in both its spellings,
    /// because `--features` alone misses the rest: `--all-features` does not
    /// contain the substring `--features` and would compile in every test-only
    /// feature at once, and cargo accepts the short flag detached (`-F name`)
    /// or compact (`-Fname`). It joins `\` continuations first, because a
    /// release build is wrapped across lines and matching physical lines would
    /// see the `cargo build` and the `--features` on its continuation as two
    /// unrelated lines — counting the build while finding no offender. Asserts
    /// a build was actually found, so a renamed or deleted build step fails
    /// loudly instead of passing vacuously.
    #[test]
    fn the_release_workflow_builds_no_feature_gated_binaries() {
        let release = read_workflow("release.yml");
        let (builds, offenders) = release_feature_offenders(&release);
        assert!(
            builds > 0,
            "release.yml has no `cargo build` step for this guard to check; if the build moved, \
             point this test at it rather than letting it pass vacuously"
        );
        assert!(
            offenders.is_empty(),
            "release.yml must build the shipped binaries with no feature flags, so a test-only \
             feature cannot reach a release artefact; found:\n{offenders:#?}"
        );
    }

    /// Join `\` continuations so each entry is one shell command.
    ///
    /// A build wrapped across lines is one command to the shell but several to
    /// `str::lines`, and a guard reading physical lines sees the `cargo build`
    /// without the flags that follow it.
    fn logical_commands(block: &str) -> Vec<String> {
        let mut commands = Vec::new();
        let mut current = String::new();
        for line in block.lines().map(str::trim) {
            if let Some(head) = line.strip_suffix('\\') {
                current.push_str(head.trim_end());
                current.push(' ');
                continue;
            }
            current.push_str(line);
            commands.push(std::mem::take(&mut current));
        }
        if !current.trim().is_empty() {
            commands.push(current);
        }
        commands
    }

    /// Whether a cargo invocation turns any feature on.
    ///
    /// `-F` has two spellings: detached (`-F name`) and compact (`-Fname`).
    /// Comparing whole tokens to `-F` only catches the first, so the compact
    /// form -- which is what someone squeezing a flag onto a wrapped line is
    /// most likely to write -- would pass.
    fn command_enables_a_feature(command: &str) -> bool {
        command.contains("--features")
            || command.contains("--all-features")
            || command
                .split_whitespace()
                .any(|word| word == "-F" || (word.starts_with("-F") && word.len() > 2))
    }

    /// Every `cargo build` in `source`, and which of them turn a feature on.
    ///
    /// This is *the* guard: `the_release_workflow_builds_no_feature_gated_binaries`
    /// runs it over `release.yml`, and
    /// `the_release_feature_guard_catches_every_spelling` runs the same function
    /// over one-line fixtures. Sharing the body is the point rather than tidiness.
    /// The spelling test used to re-state the predicate in its own closure, so it
    /// was testing a copy: breaking the real loop (making the `offenders.push`
    /// below a no-op) left both tests green while a feature-carrying release
    /// build sailed through. With one function there is nothing left to drift.
    ///
    /// A bare command string is a valid `source`: `multiline_run_blocks` finds no
    /// `run: |` block in it, and the `chain` below feeds the whole input through
    /// `logical_commands` anyway — the same path that lets the workflow-level
    /// check see builds written outside a multiline block.
    fn release_feature_offenders(source: &str) -> (usize, Vec<String>) {
        let mut builds = 0usize;
        let mut offenders: Vec<String> = Vec::new();
        for block in multiline_run_blocks(source)
            .into_iter()
            .chain(std::iter::once(source.to_owned()))
        {
            for command in logical_commands(&block) {
                if !command.contains("cargo build") {
                    continue;
                }
                builds += 1;
                if command_enables_a_feature(&command) {
                    offenders.push(command);
                }
            }
        }
        (builds, offenders)
    }

    /// The guard must catch every spelling that enables a feature, and must not
    /// fire on a clean release build. Each case is a shape that previously
    /// slipped through: a flag on a `\` continuation, and a compact `-Fname`.
    ///
    /// `caught` calls [`release_feature_offenders`] — the function the
    /// `release.yml` check itself runs — so breaking that loop fails this test
    /// too.
    #[test]
    fn the_release_feature_guard_catches_every_spelling() {
        let caught = |command: &str| !release_feature_offenders(command).1.is_empty();
        // The fixtures below are all builds, so the guard must also see them as
        // builds; otherwise `caught` could return false for the wrong reason and
        // the negative cases would pass vacuously.
        assert!(
            release_feature_offenders("cargo build --release -p rocm").0 > 0,
            "the shared guard must count a plain `cargo build` fixture as a build"
        );

        assert!(caught(
            "cargo build --release -p rocm --features rocm/e2e-test-hooks"
        ));
        assert!(caught("cargo build --release -p rocm --all-features"));
        assert!(caught(
            "cargo build --release -p rocm -F rocm/e2e-test-hooks"
        ));
        // Compact short flag: one token, so a whole-token `== "-F"` test misses it.
        assert!(
            caught("cargo build --release -p rocm -Frocm/e2e-oom-fault-injection"),
            "a compact -Fname must count as enabling a feature"
        );
        // Wrapped across a `\` continuation, which is how the real release
        // build is written: the flag is not on the `cargo build` line at all.
        assert!(
            caught(
                "cargo build --release -p rocm -p rocmd \\\n  --features rocm/e2e-oom-fault-injection"
            ),
            "a feature flag on a continuation line must still be attributed to its build"
        );
        // ...and the shape the release workflow actually uses stays clean, so
        // the guard is not simply matching everything.
        assert!(!caught("cargo build --release -p rocm -p rocmd"));
        assert!(!caught(
            "cargo build --release -p rocm -p rocmd \\\n  --locked"
        ));
        // `-F` must not be confused with other short flags.
        assert!(!caught("cargo build --release -p rocm --frozen"));
    }

    /// `install.sh` fish setup is exercised by a hermetic shell script ahead of
    /// the lifecycle E2E. The Linux build job must run that script: it fails
    /// when a bash, zsh, or ksh login shell skips fish, and when a bash home
    /// with no fish install grows a fish config.
    ///
    /// The step itself is checked, not the job's text: a commented-out step, a
    /// mention in a comment, `if: false`, or `continue-on-error: true` would
    /// all leave `tests/install-sh/run.sh` somewhere in the job while nothing
    /// runs it as a gate.
    #[test]
    fn ci_linux_build_and_test_runs_the_install_sh_fish_checks() {
        let ci = read_workflow("ci.yml");
        let linux = job_block(&ci, "build-and-test");
        let lines: Vec<&str> = linux.lines().collect();
        let at = lines
            .iter()
            .position(|line| line.trim_start() == "- name: Installer fish profile checks")
            .expect(
                "build-and-test must have an `Installer fish profile checks` step so a \
                 bash login shell that skips fish fails in required CI",
            );
        let step = step_block(&lines, at);
        assert_eq!(
            step_key(&step, "run"),
            "sh tests/install-sh/run.sh",
            "the fish profile step must run tests/install-sh/run.sh:\n{step}"
        );
        assert_eq!(
            step_key(&step, "if"),
            "needs.changes.outputs.heavy == 'true'",
            "the fish profile step must run whenever the job's other heavy checks do:\n{step}"
        );
        assert_eq!(
            step_keys(&step),
            ["name", "if", "run"],
            "the fish profile step must not grow keys such as continue-on-error \
             that turn it into an advisory check:\n{step}"
        );
    }

    /// The `pr-<number>` channel of `install.sh` is exercised by a hermetic
    /// shell script with a stub `gh`. The Linux build job must run it as a
    /// gate, for the same reasons as the fish checks above: the step is
    /// checked, not the job's text, so a commented-out step, `if: false` or
    /// `continue-on-error: true` cannot leave the script mentioned while
    /// nothing runs it.
    #[test]
    fn ci_linux_build_and_test_runs_the_install_sh_pr_channel_checks() {
        let ci = read_workflow("ci.yml");
        let linux = job_block(&ci, "build-and-test");
        let lines: Vec<&str> = linux.lines().collect();
        let at = lines
            .iter()
            .position(|line| line.trim_start() == "- name: Installer PR channel checks")
            .expect(
                "build-and-test must have an `Installer PR channel checks` step so a \
                 pr-<number> install that trusts the wrong run or key fails in required CI",
            );
        let step = step_block(&lines, at);
        assert_eq!(
            step_key(&step, "run"),
            "sh tests/install-sh/pr_channel.sh",
            "the PR channel step must run tests/install-sh/pr_channel.sh:\n{step}"
        );
        assert_eq!(
            step_key(&step, "if"),
            "needs.changes.outputs.heavy == 'true'",
            "the PR channel step must run whenever the job's other heavy checks do:\n{step}"
        );
        assert_eq!(
            step_keys(&step),
            ["name", "if", "run"],
            "the PR channel step must not grow keys such as continue-on-error \
             that turn it into an advisory check:\n{step}"
        );
    }

    /// The hermetic non-`@lifecycle` scenarios this otherwise-`@lifecycle`-only
    /// Windows lane selects through `E2E_ALSO_RUN_IDS` (#689): comfyui-01/02/03
    /// (Windows-portable since #637), the native-Windows vLLM refusal
    /// serve-33/34/35, and the side-by-side runtime scenarios
    /// runtime-lifecycle-19/20/21. None needs a GPU, the network or
    /// `e2e-test-hooks`, and this is required CI, unlike the self-hosted lane
    /// that otherwise runs them. This checks the whole step (not just the
    /// `run: |` body, since the selection lives in `env:`) and pins the id list
    /// exactly, so dropping the env var, narrowing the list or growing it
    /// without updating this test fails here. It also holds the PowerShell
    /// copy of the list in tests/e2e-cucumber/README.md equal to the ci.yml
    /// one; the "19/20/21"-style shorthand in that README's prose is not
    /// checked.
    #[test]
    fn ci_windows_lifecycle_lane_also_selects_exactly_the_hermetic_non_lifecycle_scenarios() {
        let ci = read_workflow("ci.yml");
        let windows = job_block(&ci, "windows-release");
        let lines: Vec<&str> = windows.lines().collect();
        let at = lines
            .iter()
            .position(|line| line.trim_start() == "- name: Acceptance install lifecycle")
            .expect("windows-release must have an Acceptance install lifecycle step");
        let step = step_block(&lines, at);

        // `flattened_values` strips comments before matching the key, so a
        // mention of `E2E_ALSO_RUN_IDS` in the explanatory comment above the
        // `env:` block (there to say why these ids are selected here) cannot
        // satisfy this on its own — only the real `env:` entry can.
        let also_run_ids = flattened_values(&step, "E2E_ALSO_RUN_IDS");
        assert_eq!(
            also_run_ids.len(),
            1,
            "the Windows lifecycle lane must set env.E2E_ALSO_RUN_IDS exactly \
             once to additionally select the hermetic comfyui, vLLM-refusal and \
             side-by-side runtime scenarios, so they get required-CI Windows \
             coverage (#689):\n{step}"
        );
        let selected: Vec<&str> = also_run_ids[0]
            .trim_matches('"')
            .split(',')
            .map(str::trim)
            .collect();
        assert_eq!(
            selected,
            [
                "comfyui-uv-install-failure-names-log",
                "comfyui-uv-install-progress-streamed",
                "comfyui-ambiguous-runtime-actionable",
                // The native-Windows vLLM refusal (serve-33/34/35) is
                // `@requires-os:windows` and hermetic, so this is its required lane.
                "serve-vllm-refused-on-native-windows",
                "serve-vllm-install-refused-on-native-windows",
                "serve-vllm-install-with-runtime-refused-on-native-windows",
                // runtime-lifecycle-19/20/21: planted side-by-side runtimes,
                // hermetic, whose Windows paths only this lane exercises.
                "runtime-lifecycle-side-by-side-across-packaging-change",
                "runtime-lifecycle-side-by-side-uninstall-keeps-the-others",
                "runtime-lifecycle-side-by-side-shared-name-refused",
            ],
            "the Windows lifecycle lane's env.E2E_ALSO_RUN_IDS must select exactly the \
             hermetic comfyui-01/02/03, serve-33/34/35 and runtime-lifecycle-19/20/21 \
             scenarios; update this list and tests/e2e-cucumber/README.md \
             together with ci.yml:\n{step}"
        );

        // tests/e2e-cucumber/README.md shows the same selection as a
        // PowerShell line to run the lane locally; it must not drift from what
        // CI selects.
        let readme = std::fs::read_to_string(repo_root().join("tests/e2e-cucumber/README.md"))
            .expect("tests/e2e-cucumber/README.md must be readable")
            .replace("\r\n", "\n");
        let documented: Vec<&str> = readme
            .lines()
            .filter_map(|line| line.trim().strip_prefix("$env:E2E_ALSO_RUN_IDS = "))
            .collect();
        assert_eq!(
            documented.len(),
            1,
            "tests/e2e-cucumber/README.md must show the Windows lane's E2E_ALSO_RUN_IDS once"
        );
        let documented: Vec<&str> = documented[0]
            .trim_matches('"')
            .split(',')
            .map(str::trim)
            .collect();
        assert_eq!(
            documented, selected,
            "tests/e2e-cucumber/README.md's $env:E2E_ALSO_RUN_IDS line must list exactly the ids \
             ci.yml's Windows lifecycle lane selects, in the same order"
        );
    }

    /// Every job in `ci.yml` as `(id, block)`, in file order. Unlike [`job_block`]
    /// it tolerates a trailing comment on the id line. The comment block and
    /// blank lines between two jobs describe the job that follows, so they are
    /// dropped rather than left on the end of the job before it.
    fn ci_jobs(ci: &str) -> Vec<(String, String)> {
        let mut jobs: Vec<(String, String)> = Vec::new();
        let mut between = String::new();
        for line in top_level_block(ci, "jobs").lines() {
            let job_level_comment = indent_of(line) == 2 && line.trim_start().starts_with('#');
            if line.trim().is_empty() || job_level_comment {
                between.push_str(line);
                between.push('\n');
                continue;
            }
            if indent_of(line) == 2
                && let Some(id) = strip_comment(line).trim().strip_suffix(':')
            {
                between.clear();
                jobs.push((id.to_owned(), String::new()));
                continue;
            }
            if let Some((_, block)) = jobs.last_mut() {
                block.push_str(&between);
                block.push_str(line);
                block.push('\n');
            }
            between.clear();
        }
        jobs
    }

    fn ci_job(ci: &str, id: &str) -> String {
        ci_jobs(ci)
            .into_iter()
            .find_map(|(job, block)| (job == id).then_some(block))
            .unwrap_or_else(|| panic!("ci.yml defines job `{id}`"))
    }

    /// A comment above a job describes the job that follows, not the one before
    /// it, so it is left out of the previous job's block (as [`job_block`] does)
    /// instead of being read as that job's own content. Comments nested inside a
    /// job stay, including one that is the last line of its block.
    #[test]
    fn ci_jobs_drops_the_comment_between_jobs_instead_of_keeping_it_on_the_job_before() {
        let ci = "name: x\n\
                  jobs:\n\
                  \x20 first:\n\
                  \x20   runs-on: ubuntu-latest\n\
                  \x20   steps:\n\
                  \x20     - run: a\n\
                  \n\
                  \x20     # inside first\n\
                  \x20     - run: b\n\
                  \n\
                  \x20     # last of first\n\
                  \n\
                  \x20 # About second: mentions always() and continue-on-error.\n\
                  \x20 #\n\
                  \x20 second: # trailing\n\
                  \x20   runs-on: windows-latest\n";
        let jobs = ci_jobs(ci);
        let ids: Vec<&str> = jobs.iter().map(|(id, _)| id.as_str()).collect();
        assert_eq!(ids, ["first", "second"]);
        assert_eq!(
            jobs[0].1,
            "    runs-on: ubuntu-latest\n    steps:\n      - run: a\n\n      # inside first\n      - run: b\n\n      # last of first\n",
            "first keeps its own comments and blank line and nothing from second"
        );
        assert_eq!(jobs[1].1, "    runs-on: windows-latest\n");
    }

    /// Jobs that are NOT part of the Windows build-and-test lane even though they
    /// are not on a Linux runner: each is a check of its own, so the aggregator
    /// does not (and must not have to) wait on it.
    const JOBS_OUTSIDE_THE_WINDOWS_LANE: &[&str] = &["powershell-lint"];

    /// Every job in the Windows lane, other than the `windows-build-and-test`
    /// aggregator: any job not shown to run on `ubuntu-*` runners only, bar the
    /// ones listed above. A job is presumed to be Windows unless it is shown to be
    /// Linux, so a self-hosted label list, a matrix expression over anything but
    /// a plain list of `ubuntu-*` images, or anything else cannot slip past the
    /// aggregator tests. A new such job fails them until it is either awaited by
    /// the aggregator or listed above on purpose.
    fn windows_work_jobs(ci: &str) -> Vec<(String, String)> {
        ci_jobs(ci)
            .into_iter()
            .filter(|(id, block)| {
                id != "windows-build-and-test"
                    && !JOBS_OUTSIDE_THE_WINDOWS_LANE.contains(&id.as_str())
                    && !runs_only_on_ubuntu(block)
            })
            .collect()
    }

    /// Whether a job is shown to run on hosted Ubuntu only: a literal `ubuntu-*`
    /// runner, or `runs-on: ${{ matrix.os }}` over a single `os` axis whose every
    /// image is `ubuntu-*` (the LTS split jobs). A matrix `include:`, which can
    /// add images of its own, or a second `os` key makes it unproven.
    fn runs_only_on_ubuntu(block: &str) -> bool {
        let Some(runner) = yaml_value_at(block, 4, "runs-on") else {
            return false;
        };
        if runner.starts_with("ubuntu-") {
            return true;
        }
        if runner.trim() != "${{ matrix.os }}" {
            return false;
        }
        if block
            .lines()
            .any(|line| strip_comment(line).trim_start().starts_with("include:"))
        {
            return false;
        }
        let os = flattened_values(block, "os");
        let [axis] = os.as_slice() else {
            return false;
        };
        let images = flattened_list_items(axis);
        !images.is_empty() && images.iter().all(|image| image.starts_with("ubuntu-"))
    }

    /// `text` with every YAML or shell comment removed, one output line per input
    /// line (a comment-only line becomes blank), so callers can still split it.
    fn code_only(text: &str) -> String {
        text.lines()
            .map(strip_comment)
            .collect::<Vec<_>>()
            .join("\n")
    }

    /// The value of the `{key}:` that sits exactly `indent` columns in, with any
    /// continuation lines folded in and a leading block-scalar header (as
    /// [`block_scalar_header`] reads one) dropped; `None` when there is no such
    /// key. Job-level keys sit at 4, and a
    /// step's own keys at the step's dash column plus 2.
    fn yaml_value_at(block: &str, indent: usize, key: &str) -> Option<String> {
        let marker = format!("{key}:");
        let lines: Vec<&str> = block.lines().collect();
        let at = lines.iter().position(|line| {
            let code = strip_comment(line);
            indent_of(code) == indent && code.trim_start().starts_with(&marker)
        })?;
        let mut value = strip_comment(lines[at]).trim_start()[marker.len()..]
            .trim()
            .to_owned();
        for cont in &lines[at + 1..] {
            let code = strip_comment(cont);
            if code.trim().is_empty() {
                continue;
            }
            if indent_of(code) <= indent {
                break;
            }
            value.push(' ');
            value.push_str(code.trim());
        }
        // The header is the value's first word, which the folded first line
        // follows after a space; a `|` or `>` with other text attached is not one.
        let value = value.trim();
        let (head, rest) = value.split_once(' ').unwrap_or((value, ""));
        let body = if block_scalar_header(head).is_some() {
            rest
        } else {
            value
        };
        Some(body.trim().to_owned())
    }

    /// `yaml_value_at` drops a block-scalar header of every form the step
    /// readers accept, including one with nothing after it, and keeps a plain
    /// value and a `|` or `>` with text attached, neither of which is a header.
    /// `run_block_header` shares the recogniser and rejects a plain `run:`.
    #[test]
    fn yaml_value_at_drops_only_a_block_scalar_header() {
        let value = |text: &str| {
            yaml_value_at(&format!("    key: {text}\n"), 4, "key").expect("the key is there")
        };
        for header in ["|", ">", "|-", ">-", "|+", ">+", "|2", ">2-", "|+2"] {
            assert_eq!(
                value(&format!("{header}\n      a b\n      c")),
                "a b c",
                "{header}"
            );
            assert_eq!(value(header), "", "{header} with no lines after it");
        }
        assert_eq!(value("plain text"), "plain text");
        assert_eq!(value("|cmd"), "|cmd");
        assert_eq!(value(">x y"), ">x y");
        assert_eq!(value("|2x\n      a"), "|2x a");
        assert_eq!(value("x y"), "x y");
        assert_eq!(value("\n      - a\n      - b"), "- a - b");
        assert!(run_block_header(&["      - run: x"]).is_none());
    }

    /// The aggregator's one step, as a step block. Panics unless it is the only
    /// step, so no other step can fail the job or let it pass.
    fn aggregator_step(aggregator: &str) -> String {
        let steps = job_steps(aggregator).expect("the aggregator has steps");
        assert_eq!(
            steps.len(),
            1,
            "the aggregator is exactly one step, so no other step can fail it or skip it"
        );
        steps.into_iter().next().expect("one step").1
    }

    /// The one variable the aggregator's step binds to `expr` in its `env:`;
    /// panics unless it is exactly one.
    fn aggregator_var(step: &str, expr: &str) -> String {
        let env = step_env(step);
        let vars: Vec<&str> = env
            .iter()
            .filter(|(_, value)| value.as_str() == expr)
            .map(|(key, _)| key.as_str())
            .collect();
        assert_eq!(
            vars.len(),
            1,
            "the aggregator must bind exactly one env variable to `{expr}`, found {vars:?} in {env:?}"
        );
        vars[0].to_owned()
    }

    // The next five tests cover `code_only` (used by the share-setup and
    // gating-step tests), `aggregator_step` and `aggregator_var` (used by the
    // aggregator tests), so that weakening one cannot hide a break in `ci.yml`.
    #[test]
    fn code_only_drops_a_command_that_only_a_comment_mentions() {
        let step =
            "      - name: s\n        # cargo xtask e2e\n        run: echo hi # cargo xtask e2e\n";
        let code = code_only(step);
        assert!(!code.contains("cargo xtask e2e"), "{code}");
        assert!(code.contains("echo hi"), "{code}");
        assert_eq!(code.lines().count(), 3, "one output line per input line");
    }

    #[test]
    #[should_panic(expected = "exactly one step")]
    fn aggregator_step_rejects_a_second_step() {
        aggregator_step(
            "    steps:\n      - name: a\n        run: x\n      - name: b\n        run: y\n",
        );
    }

    #[test]
    fn aggregator_var_finds_the_one_variable_bound_to_an_expression() {
        // `C` is a decoy whose value merely contains the expression.
        let step = "      - name: s\n        env:\n          A: ${{ needs.x.result }}\n          B: ${{ needs.y.result }}\n          C: ${{ needs.y.result }} == 'x'\n        run: true\n";
        assert_eq!(aggregator_var(step, "${{ needs.y.result }}"), "B");
    }

    #[test]
    #[should_panic(expected = "exactly one env variable")]
    fn aggregator_var_rejects_two_variables_bound_to_one_expression() {
        let step = "      - name: s\n        env:\n          A: ${{ needs.x.result }}\n          B: ${{ needs.x.result }}\n        run: true\n";
        aggregator_var(step, "${{ needs.x.result }}");
    }

    #[test]
    #[should_panic(expected = "exactly one env variable")]
    fn aggregator_var_rejects_an_expression_nothing_is_bound_to() {
        let step = "      - name: s\n        env:\n          A: ${{ needs.x.result }}\n        run: true\n";
        aggregator_var(step, "${{ needs.y.result }}");
    }

    /// `windows-build-and-test` is the one Windows check branch protection knows
    /// by name. The work is split across other jobs, which are NOT required checks
    /// themselves, so a work job the aggregator does not wait on can fail and still
    /// let a merge through. Every job in the Windows lane must therefore be named in
    /// the aggregator's `needs:`, bound to a variable by its own `needs.<job>.result`,
    /// and have that variable checked by the script. The job and its one step carry
    /// nothing that could skip it or hide a failure.
    #[test]
    fn ci_windows_aggregator_requires_every_windows_job() {
        let ci = read_workflow("ci.yml");
        let workers = windows_work_jobs(&ci);
        assert!(
            workers.len() >= 2,
            "expected the Windows lane split into at least two jobs, found {:?}",
            workers.iter().map(|(id, _)| id).collect::<Vec<_>>()
        );

        let aggregator = ci_job(&ci, "windows-build-and-test");
        let needs = yaml_value_at(&aggregator, 4, "needs")
            .expect("windows-build-and-test declares `needs:`");
        let needed = flattened_list_items(&needs);
        let step = aggregator_step(&aggregator);
        let script = preflight_body_code(&step);
        for (job, _) in &workers {
            assert!(
                needed.iter().any(|n| n == job),
                "windows-build-and-test must `need` {job}, or {job} can fail without \
                 failing the required check (needs: {needed:?})"
            );
            let var = aggregator_var(&step, &format!("${{{{ needs.{job}.result }}}}"));
            assert!(
                script.contains(&format!("check {job} \"${var}\" ")),
                "the aggregator script must check {job}'s result through ${var}:\n{script}"
            );
        }
        assert!(
            needed.iter().any(|n| n == "changes"),
            "the aggregator must also need `changes`: a failed `changes` skips every \
             work job, and a skipped required check reads as passing"
        );
        let changes_var = aggregator_var(&step, "${{ needs.changes.result }}");
        assert!(
            script.contains(&format!("check changes \"${changes_var}\" success")),
            "the aggregator script must require `changes` to have succeeded through \
             ${changes_var}:\n{script}"
        );

        assert_eq!(
            yaml_value_at(&aggregator, 4, "if").as_deref(),
            Some("${{ !cancelled() }}"),
            "the aggregator runs unless the run is cancelled, so a run superseded by a \
             new commit still cancels it, and no other condition can skip it: a skipped \
             required check reads as passing"
        );
        assert_eq!(
            yaml_value_at(&aggregator, 4, "runs-on").as_deref(),
            Some("ubuntu-24.04"),
            "the aggregator must run on a Linux runner so the script's `bash` is the one \
             the script test executes"
        );

        // Exact key lists, so a key spelled in any position is seen, including on
        // the step's `- ` line.
        let job_keys: Vec<&str> = aggregator
            .lines()
            .filter(|line| {
                indent_of(line) == 4 && !line.trim().is_empty() && !line.trim().starts_with('#')
            })
            .filter_map(|line| line.trim().split_once(':').map(|(key, _)| key.trim()))
            .collect();
        assert_eq!(
            job_keys,
            ["runs-on", "timeout-minutes", "needs", "if", "steps"],
            "the aggregator job sets exactly these keys. A `name:` would rename the \
             check context branch protection matches, so the required check would never \
             report; `continue-on-error`, `strategy` or `permissions` would change \
             whether it can fail. Change this list only with the ruleset"
        );
        assert_eq!(
            step_keys(&step),
            ["name", "env", "run"],
            "the aggregator's step sets exactly these keys: an `if`, `continue-on-error` \
             or `shell` would change when it runs or whether its failure counts:\n{step}"
        );
    }

    /// The jobs the aggregator must wait on are found by runner, with anything not
    /// shown to be Linux presumed Windows, so a `runs-on` the helper cannot read
    /// cannot slip a job past the aggregator tests.
    #[test]
    fn windows_work_jobs_presumes_windows_unless_shown_to_be_linux() {
        let ci = "jobs:\n\
                  \x20 lint:\n\
                  \x20   runs-on: ubuntu-latest\n\
                  \x20 pinned:\n\
                  \x20   runs-on: ubuntu-24.04\n\
                  \x20 matrix:\n\
                  \x20   runs-on: ${{ matrix.os }}\n\
                  \x20 lts:\n\
                  \x20   strategy:\n\
                  \x20     matrix:\n\
                  \x20       os: [ubuntu-24.04, ubuntu-26.04]\n\
                  \x20   runs-on: ${{ matrix.os }}\n\
                  \x20 mixed:\n\
                  \x20   strategy:\n\
                  \x20     matrix:\n\
                  \x20       os: [ubuntu-24.04, windows-latest]\n\
                  \x20   runs-on: ${{ matrix.os }}\n\
                  \x20 included:\n\
                  \x20   strategy:\n\
                  \x20     matrix:\n\
                  \x20       os: [ubuntu-24.04]\n\
                  \x20       include:\n\
                  \x20         - os: windows-latest\n\
                  \x20   runs-on: ${{ matrix.os }}\n\
                  \x20 selfhosted:\n\
                  \x20   runs-on: [self-hosted, linux]\n\
                  \x20 windows:\n\
                  \x20   runs-on: windows-latest\n\
                  \x20 powershell-lint:\n\
                  \x20   runs-on: windows-latest\n\
                  \x20 windows-build-and-test:\n\
                  \x20   runs-on: ubuntu-latest\n";
        let ids: Vec<String> = windows_work_jobs(ci)
            .into_iter()
            .map(|(id, _)| id)
            .collect();
        assert_eq!(
            ids,
            ["matrix", "mixed", "included", "selfhosted", "windows"]
        );
    }

    /// Whether the Windows jobs run is decided once, as the `changes` job's
    /// `windows` output. Both work jobs gate on it and the aggregator's
    /// `EXPECT_SKIPPED` is derived from it, so the aggregator cannot expect a skip
    /// the jobs did not make, nor accept one they did by accident. Each of those
    /// spellings is pinned exactly, together with the decision itself: a change to
    /// any of them is a change to when the Windows gate runs, and should be read as
    /// one.
    ///
    /// Also pinned, because nothing else reads them: each work job needs only
    /// `changes` (`clippy` and `prek` skip themselves on a manual dispatch, so
    /// waiting on them would skip the job there even when binaries were requested),
    /// runs on a Windows runner, and — like the aggregator — has no job-level
    /// `continue-on-error`, which would let a failing job read as `success` to the
    /// jobs that need it.
    #[test]
    fn ci_windows_work_jobs_run_exactly_when_the_aggregator_expects() {
        let ci = read_workflow("ci.yml");
        let changes = ci_job(&ci, "changes");
        let aggregator = ci_job(&ci, "windows-build-and-test");

        let decision = yaml_value_at(&changes, 6, "windows")
            .expect("the `changes` job exports a `windows` output");
        assert_eq!(
            normalized_whitespace(&decision),
            "${{ github.event_name != 'workflow_dispatch' || github.event.inputs.build_binaries == 'true' }}",
            "the Windows jobs run on every event except a manual dispatch that did not \
             ask for binaries"
        );

        let expect_skipped = flattened_values(&aggregator, "EXPECT_SKIPPED");
        assert_eq!(
            expect_skipped
                .iter()
                .map(|value| normalized_whitespace(value))
                .collect::<Vec<_>>(),
            ["${{ needs.changes.outputs.windows != 'true' }}"],
            "the aggregator must derive its expected skip from the `windows` output"
        );
        assert!(
            yaml_value_at(&aggregator, 4, "continue-on-error").is_none(),
            "the aggregator must not set continue-on-error"
        );

        for (job, block) in windows_work_jobs(&ci) {
            assert_eq!(
                yaml_value_at(&block, 4, "needs").as_deref(),
                Some("changes"),
                "{job} must need `changes` and nothing else"
            );
            assert_eq!(
                yaml_value_at(&block, 4, "runs-on").as_deref(),
                Some("windows-latest"),
                "{job} must run on a Windows runner"
            );
            assert_eq!(
                yaml_value_at(&block, 4, "if").as_deref(),
                Some("needs.changes.outputs.windows == 'true'"),
                "{job} must gate on the `windows` output and nothing else"
            );
            assert!(
                yaml_value_at(&block, 4, "continue-on-error").is_none(),
                "{job} must not set continue-on-error"
            );
        }
    }

    /// The Linux lane runs the no-fallback smoke gate as a step that can fail
    /// the job. `ci_windows_jobs_keep_every_gating_step_enabled` pins the
    /// Windows lane's copy; without this, the Linux step could be dropped,
    /// renamed, set to `continue-on-error`, or pointed back at a script, and
    /// no test would notice. A shell `||` in the step would swallow the gate's
    /// exit status the same way, so it is refused too. That the step runs after
    /// the build `--skip-build` relies on is not checked here; running it first
    /// fails loudly on the missing binaries.
    #[test]
    fn ci_build_and_test_keeps_the_smoke_gate_enabled() {
        let ci = read_workflow("ci.yml");
        let steps = job_steps(&ci_job(&ci, "build-and-test")).expect("build-and-test has steps");
        let matching: Vec<&String> = steps
            .iter()
            .filter(|(name, _)| name == "Local no-fallback smoke")
            .map(|(_, step)| step)
            .collect();
        assert_eq!(
            matching.len(),
            1,
            "build-and-test must have exactly one `Local no-fallback smoke` step"
        );
        let step = matching[0];
        let code = code_only(step);
        assert!(
            code.contains("cargo xtask smoke --skip-build"),
            "build-and-test's smoke step must run `cargo xtask smoke --skip-build`:\n{step}"
        );
        assert!(
            !code.contains("||"),
            "build-and-test's smoke step must not swallow the gate's failure with `||`:\n{step}"
        );
        assert!(
            !step_keys(step).iter().any(|key| key == "continue-on-error"),
            "build-and-test's smoke step must not set continue-on-error:\n{step}"
        );
        let item_indent = indent_of(step.lines().next().expect("a step has a first line"));
        assert_eq!(
            yaml_value_at(step, item_indent + 2, "if").as_deref(),
            Some("needs.changes.outputs.heavy == 'true'"),
            "build-and-test's smoke step must keep its exact `if:`"
        );
    }

    /// `build-and-test` heads the Linux critical path (build, then the mock E2E
    /// lane that needs it), so it waits for `prek`, the cheap hygiene gate, but not
    /// for `clippy`: the two run in parallel and `clippy` stays a required check of
    /// its own. Putting `clippy` back in `needs:` would silently add its whole
    /// runtime to every run, so the list is pinned exactly. The `clippy` job must
    /// still exist, otherwise dropping it from `needs:` would have dropped the check.
    #[test]
    fn ci_build_and_test_waits_for_prek_but_not_clippy() {
        let ci = read_workflow("ci.yml");
        let needs = yaml_value_at(&ci_job(&ci, "build-and-test"), 4, "needs")
            .expect("build-and-test declares `needs:`");
        assert_eq!(
            flattened_list_items(&needs),
            ["changes", "prek"],
            "build-and-test must need `changes` and `prek` and not `clippy`, which runs \
             alongside it; a lint failure is still caught by the required `clippy` check"
        );
        ci_job(&ci, "clippy");
    }

    /// The other half of the ordering above: with `clippy` no longer ahead of
    /// `build-and-test`, a clippy-red run reaches the E2E job, so what keeps a
    /// lint-red, failed or skipped run from being read as a pass is the E2E job's
    /// own gate. The job must need `clippy` and `build-and-test`, the two results
    /// the gate reads, and every step after the gate step must follow the gate's
    /// decision. What the gate decides is checked by
    /// `ci_e2e_gate_opens_only_once_build_and_test_ran_to_a_verdict` and
    /// `e2e_gate_skips_scenarios_unless_clippy_passed`.
    #[test]
    fn ci_e2e_steps_after_the_gate_follow_its_decision() {
        let ci = read_workflow("ci.yml");
        let e2e = ci_job(&ci, "e2e");
        let needs = yaml_value_at(&e2e, 4, "needs").expect("e2e declares `needs:`");
        assert_eq!(
            flattened_list_items(&needs),
            ["changes", "clippy", "build-and-test"],
            "the e2e job must need `clippy` and `build-and-test`, which its gate reads; \
             without `clippy` in `needs:` the gate's clippy result is empty and a lint-red \
             run would be skipped, or run, by accident"
        );
        let steps = job_steps(&e2e).expect("e2e has steps");
        let gate_at = steps
            .iter()
            .position(|(name, _)| name == "Decide whether to run")
            .expect("e2e has a gate step named `Decide whether to run`");
        assert!(
            steps.len() > gate_at + 1,
            "the e2e job has steps after its gate"
        );
        for (name, step) in &steps[gate_at + 1..] {
            assert!(
                step_key(step, "if").contains("steps.gate.outputs.run == 'true'"),
                "the e2e step `{name}` must follow the gate's decision, or a failed \
                 build-and-test would still run it"
            );
        }
    }

    /// Run the e2e gate's own script through `run_e2e_gate`, the way GitHub runs
    /// a step with no `shell:` (`bash -e`), over every event and every
    /// `build-and-test` result. The gate
    /// opens once `build-and-test` ran to a verdict, `success` or `failure`: it is
    /// a matrix over both images and its result is the aggregate, so a failure on
    /// one image must not skip the other's E2E. A `skipped` or `cancelled` build
    /// never ran to a verdict, so it must not open the work on a push, a pull
    /// request or a merge group; only a manual dispatch, which skips
    /// `build-and-test` on purpose, opens it without one.
    #[cfg(unix)]
    #[test]
    fn ci_e2e_gate_opens_only_once_build_and_test_ran_to_a_verdict() {
        // The gate is driven through `run_e2e_gate`, which owns the `${{ }}`
        // substitution, so a context the gate starts reading is added there once.
        // `clippy` passed throughout, so the clippy notice must never print;
        // `e2e_gate_skips_scenarios_unless_clippy_passed` varies it.
        for event in ["push", "pull_request", "merge_group"] {
            for ran in ["success", "failure"] {
                // A build that ran to a verdict opens the E2E work.
                assert_e2e_gate(event, "success", ran, "true", "true", None);
                // ... but with no heavy change there is no E2E work.
                assert_e2e_gate(event, "success", ran, "false", "false", None);
            }
            // A build that never ran to a verdict must not open the E2E work.
            for bad in ["skipped", "cancelled"] {
                assert_e2e_gate(event, "success", bad, "true", "false", None);
            }
        }
        // build-and-test and clippy are both skipped on a dispatch, so the
        // dispatch opens the gate without them; the job-level platform gate
        // decides whether the job runs.
        for build in ["success", "skipped", "failure"] {
            assert_e2e_gate("workflow_dispatch", "skipped", build, "", "true", None);
        }
    }

    /// Drive the aggregator's script the way GitHub runs a step with no `shell:`
    /// (`bash -e`) over every result a work job can finish with. A skipped
    /// required check counts as passing, so the dangerous outcomes are the ones
    /// that look like a pass: `skipped`, and `cancelled`.
    #[cfg(unix)]
    #[test]
    fn ci_windows_aggregator_passes_only_when_every_job_succeeded() {
        let ci = read_workflow("ci.yml");
        let step = aggregator_step(&ci_job(&ci, "windows-build-and-test"));
        let script = preflight_body_code(&step);
        // The variable names come from the workflow's own bindings, so a binding
        // that feeds the script the wrong job's result is run as written.
        let changes_var = aggregator_var(&step, "${{ needs.changes.result }}");
        let debug_var = aggregator_var(&step, "${{ needs.windows-debug.result }}");
        let release_var = aggregator_var(&step, "${{ needs.windows-release.result }}");

        let run = |changes: &str, debug: &str, release: &str, expect_skipped: &str| -> i32 {
            let out = std::process::Command::new("bash")
                .args(["-e", "-c", &script])
                .env(&changes_var, changes)
                .env(&debug_var, debug)
                .env(&release_var, release)
                .env("EXPECT_SKIPPED", expect_skipped)
                .output()
                .expect("running the aggregator script");
            exit_code(out.status, "the Windows aggregator script")
        };

        // Every result a job reports, against both expectations.
        assert_eq!(run("success", "success", "success", "false"), 0);
        for bad in ["failure", "cancelled", "skipped"] {
            assert_eq!(
                run("success", bad, "success", "false"),
                1,
                "a {bad} windows-debug must fail the required check"
            );
            assert_eq!(
                run("success", "success", bad, "false"),
                1,
                "a {bad} windows-release must fail the required check"
            );
            assert_eq!(
                run(bad, "skipped", "skipped", "false"),
                1,
                "a {bad} `changes` (which skips both work jobs) must fail the required check"
            );
        }
        assert_eq!(run("success", "failure", "failure", "false"), 1);

        // A dispatch that did not ask for binaries skips both jobs on purpose, and
        // each job is held to that expectation on its own.
        assert_eq!(run("success", "skipped", "skipped", "true"), 0);
        for bad in ["failure", "cancelled", "success"] {
            assert_eq!(
                run("success", bad, "skipped", "true"),
                1,
                "{bad} windows-debug is not the expected skip"
            );
            assert_eq!(
                run("success", "skipped", bad, "true"),
                1,
                "{bad} windows-release is not the expected skip"
            );
        }
        // Where the expected skip would otherwise hide a broken `changes`: both
        // work jobs look exactly as intended, so only the `changes` check can fail it.
        for bad in ["failure", "cancelled", "skipped"] {
            assert_eq!(
                run(bad, "skipped", "skipped", "true"),
                1,
                "a {bad} `changes` must fail the required check even when the work jobs are meant to skip"
            );
        }
    }

    /// The work jobs reach the same cache and toolchain through the same steps. A
    /// drift between them is silent: one job would cold-start, or compile with a
    /// different toolchain than the one that gates the merge, while the other still
    /// looked fine. Compared are the job's whole `env:` mapping and every step up
    /// to and including the one that installs the toolchain, each with its
    /// comments removed (they change no behaviour).
    #[test]
    fn ci_windows_jobs_share_one_cache_and_toolchain_setup() {
        let ci = read_workflow("ci.yml");
        let workers = windows_work_jobs(&ci);
        assert!(
            workers.len() >= 2,
            "expected at least two Windows work jobs to compare"
        );
        let region = |job: &str, block: &str| {
            let env = job_mapping(block, "env");
            let steps = job_steps(block).unwrap_or_else(|| panic!("{job} has steps"));
            let through_toolchain = steps
                .iter()
                .position(|(_, step)| {
                    step_key(step, "uses").starts_with("actions-rust-lang/setup-rust-toolchain@")
                })
                .unwrap_or_else(|| panic!("{job} sets up the Rust toolchain"));
            let setup = steps[..=through_toolchain]
                .iter()
                .flat_map(|(_, step)| {
                    code_only(step)
                        .lines()
                        .map(str::to_owned)
                        .collect::<Vec<_>>()
                })
                .filter(|line| !line.trim().is_empty())
                .collect::<Vec<_>>()
                .join("\n");
            format!("{env:#?}\n--- setup ---\n{setup}")
        };
        let (first, first_block) = &workers[0];
        let reference = region(first, first_block);
        for (job, block) in &workers[1..] {
            if let Some(diff) = first_line_difference(first, &reference, job, &region(job, block)) {
                panic!("{job}'s env/setup drifted from {first}: {diff}");
            }
        }
    }

    /// Splitting the lane moved steps between jobs, so each step the Windows gate
    /// depends on is pinned by name: it must still exist exactly once, still
    /// contain its command, carry an exact `if:` (no weaker than the `heavy` gate,
    /// and never an extra `||`), and set no `continue-on-error`.
    ///
    /// What this does NOT check: the command is matched as a substring, so a flag
    /// or a trailing `|| true` added to it passes; the `NOT_GATING` steps are
    /// exempt by name with their content unchecked; and an unnamed step is
    /// accepted if it `uses` the checkout or setup-rust-toolchain action, has no
    /// key beyond `uses`, `with` and `if`, and has an `if` that is absent or the
    /// `heavy` gate, in any number and at any position in the job. It catches a
    /// step being dropped, renamed, moved to the other job, skipped, or made
    /// advisory with `continue-on-error`, and a new named step, or unnamed step
    /// using another action or a `run:`, appearing in either job.
    #[test]
    fn ci_windows_jobs_keep_every_gating_step_enabled() {
        const HEAVY: &str = "needs.changes.outputs.heavy == 'true'";
        // The PR-bundle steps additionally skip on push and in the merge queue.
        const BUNDLE: &str = "needs.changes.outputs.heavy == 'true' && (github.event_name == 'pull_request' || github.event.inputs.build_binaries == 'true')";
        // (job, step name, text the step must contain, text it must not, exact `if:`)
        type Gating = (
            &'static str,
            &'static str,
            &'static [&'static str],
            &'static [&'static str],
            &'static str,
        );
        const GATING: &[Gating] = &[
            (
                "windows-debug",
                "Clippy (Windows targets)",
                &["cargo clippy --locked --workspace --all-targets -- -D warnings"],
                &[],
                HEAVY,
            ),
            (
                "windows-debug",
                "Clippy (Windows, e2e harness + steps)",
                &["cargo clippy --locked -p e2e-cucumber --test e2e -- -D warnings"],
                &[],
                HEAVY,
            ),
            (
                "windows-debug",
                "Build",
                &["cargo build --workspace --all-targets"],
                &[],
                HEAVY,
            ),
            (
                "windows-debug",
                "Test",
                &["cargo test --workspace --all-targets"],
                &["--no-run"],
                HEAVY,
            ),
            (
                "windows-debug",
                "Local no-fallback smoke",
                &["cargo xtask smoke --skip-build"],
                &[],
                HEAVY,
            ),
            (
                "windows-debug",
                "Acceptance harness self-test (local assistant)",
                &["local_assistant_therock_gpu_test.py --self-test"],
                &[],
                HEAVY,
            ),
            (
                "windows-debug",
                "Bootstrap mise through the Windows launcher",
                &[
                    "call runtimes\\bin\\mise.cmd --version > \"%RUNNER_TEMP%\\mise-version.txt\" || exit /b 1",
                    // From the closing quote of the version on, which only
                    // the `findstr` line has.
                    " \" \"%RUNNER_TEMP%\\mise-version.txt\" || exit /b 1",
                ],
                &[],
                HEAVY,
            ),
            (
                "windows-release",
                "Build (release)",
                &["cargo build --release -p rocm -p rocmd"],
                &[],
                HEAVY,
            ),
            (
                "windows-release",
                "Pinned key consistency check",
                &["cargo xtask verify-pinned-keys"],
                &[],
                HEAVY,
            ),
            (
                "windows-release",
                "Check PowerShell installer syntax",
                &["[scriptblock]::Create"],
                &[],
                HEAVY,
            ),
            (
                "windows-release",
                "Acceptance install lifecycle",
                &["cargo xtask e2e"],
                &[],
                HEAVY,
            ),
            (
                "windows-release",
                "Package PR bundle",
                &["cargo xtask package rocm-cli-pr-windows-amd64"],
                &[],
                BUNDLE,
            ),
            (
                "windows-release",
                "Add install instructions to job summary",
                &["GITHUB_STEP_SUMMARY"],
                &[],
                BUNDLE,
            ),
            (
                "windows-release",
                "Upload PR bundle",
                &["actions/upload-artifact@", "if-no-files-found: error"],
                &[],
                BUNDLE,
            ),
        ];
        // Setup and reporting steps that do not check the change itself. Only
        // their names are checked.
        const NOT_GATING: &[&str] = &[
            "Set up sccache",
            "Probe sccache cache backend",
            "sccache stats",
        ];

        let ci = read_workflow("ci.yml");
        for &(job, name, required, forbidden, expected_if) in GATING {
            let block = ci_job(&ci, job);
            let steps = job_steps(&block).unwrap_or_else(|| panic!("{job} has steps"));
            let matching: Vec<&String> = steps
                .iter()
                .filter(|(step_name, _)| step_name == name)
                .map(|(_, step)| step)
                .collect();
            assert_eq!(
                matching.len(),
                1,
                "{job} must have exactly one step named `{name}`"
            );
            let step = matching[0];
            let code = code_only(step);
            for needle in required {
                assert!(
                    code.contains(needle),
                    "{job} step `{name}` must still contain `{needle}`:\n{step}"
                );
            }
            for needle in forbidden {
                assert!(
                    !code.contains(needle),
                    "{job} step `{name}` must not contain `{needle}`:\n{step}"
                );
            }
            assert!(
                !step_keys(step).iter().any(|key| key == "continue-on-error"),
                "{job} step `{name}` must not set continue-on-error, or it cannot fail the job"
            );
            let item_indent = indent_of(step.lines().next().expect("a step has a first line"));
            assert_eq!(
                yaml_value_at(step, item_indent + 2, "if").as_deref(),
                Some(expected_if),
                "{job} step `{name}` must keep its exact `if:`"
            );
        }

        // A step added to either job later is not pinned by the table above, so
        // every step must be either in it or in `NOT_GATING`. An unnamed step must
        // `use` the checkout or setup-rust-toolchain action, with no key beyond
        // `uses`, `with` and an `if:` that is absent or the `heavy` gate; how many
        // there are and where they sit is not checked. Which commit they pin and
        // what `with` passes are not checked here either;
        // `ci_windows_jobs_share_one_cache_and_toolchain_setup` only keeps the two
        // jobs identical to each other, up to the first toolchain step.
        for job in ["windows-debug", "windows-release"] {
            let steps = job_steps(&ci_job(&ci, job)).unwrap_or_else(|| panic!("{job} has steps"));
            for (name, step) in &steps {
                let accounted_for = if name.is_empty() {
                    let uses = step_key(step, "uses");
                    [
                        "actions/checkout@",
                        "actions-rust-lang/setup-rust-toolchain@",
                    ]
                    .iter()
                    .any(|action| uses.starts_with(action))
                        && step_keys(step)
                            .iter()
                            .all(|key| matches!(key.as_str(), "uses" | "with" | "if"))
                        && matches!(step_key(step, "if").as_str(), "" | HEAVY)
                } else {
                    NOT_GATING.contains(&name.as_str())
                        || GATING.iter().any(|&(j, n, ..)| j == job && n == name)
                };
                assert!(
                    accounted_for,
                    "{job} has a step this test does not pin:\n{step}\nAdd it to GATING \
                     (with its command and exact `if:`) or, if it cannot fail the job, to \
                     NOT_GATING"
                );
            }
        }
    }

    /// Extract the version token right after `marker` in `line`, up to the
    /// next whitespace. With marker `"cargo-about@"`,
    /// `cargo install cargo-about@0.9.1 --locked` yields `0.9.1`.
    ///
    /// A pin mentioned only inside a trailing `# ...` comment must not satisfy
    /// a check meant for the real line beside it, so the comment is stripped
    /// first. Compared for exact equality (not `contains`) so neither a stale
    /// duplicate pin nor a version sharing a prefix (`0.9.10` satisfying a
    /// check for `0.9.1`) can false-pass.
    fn pin_token<'a>(line: &'a str, marker: &str) -> Option<&'a str> {
        let (_, rest) = strip_comment(line).split_once(marker)?;
        Some(rest.split_whitespace().next().unwrap_or(rest))
    }

    /// Every `marker` occurrence on its own line — not just the first line
    /// that has one — must pin exactly `expected`: a stale duplicate left
    /// behind by a previous bump must not go unnoticed. (`pin_token` itself
    /// only reads the first occurrence within a single line; today's pins
    /// are each one per line, so this doesn't miss anything in practice.)
    fn assert_pins_match(marker: &str, expected: &str, path: &Path, text: &str) {
        let mut found = false;
        for line in text.lines() {
            let Some(token) = pin_token(line, marker) else {
                continue;
            };
            found = true;
            assert_eq!(
                token,
                expected,
                "{} pins `{marker}{token}`, which does not match the pinned version \
                 `{expected}`:\n{line}",
                path.display()
            );
        }
        assert!(
            found,
            "{} has no `{marker}` pin; expected `{marker}{expected}`",
            path.display()
        );
    }

    /// The cargo-about version `ci.yml` and `dependabot-manifests.yml` install
    /// must match the `ABOUT_VERSION` constant in `tpn.rs`, which is what
    /// `cargo xtask tpn` itself builds against: a mismatch lets CI install a
    /// cargo-about that `tpn --check` does not enforce, or the reverse.
    ///
    /// A cargo-about bump needs five edits across three files: `ABOUT_VERSION`
    /// itself, plus four mirror pins — the two `cargo-about@` install lines
    /// and the two `cargo-about-<version>` cache keys (for example
    /// `${{ runner.os }}-ubuntu-24.04-cargo-about-0.9.1`) in ci.yml and
    /// dependabot-manifests.yml — and this test guards all four mirrors
    /// against the `ABOUT_VERSION` canonical: the cache keys use a `-`
    /// instead of `@`, so the loop below checks each workflow for both
    /// markers. A forgotten cache-key bump would otherwise cache-hit the OLD
    /// binary while `tpn --check` enforces the NEW version, failing loudly but
    /// in a confusing place.
    ///
    /// One loop, one check: a new file that mentions cargo-about is added to
    /// the `workflows` array below rather than getting another ~30-line test.
    #[test]
    fn cargo_about_pins_in_workflows_match_tpn_about_version() {
        let about_version = crate::tpn::ABOUT_VERSION;
        let root = repo_root();
        let ci = read_workflow("ci.yml");
        let dependabot = read_workflow("dependabot-manifests.yml");
        let workflows: [(&str, &str); 2] = [
            (".github/workflows/ci.yml", &ci),
            (".github/workflows/dependabot-manifests.yml", &dependabot),
        ];

        for marker in ["cargo-about@", "cargo-about-"] {
            for (file, text) in workflows {
                assert_pins_match(marker, about_version, &root.join(file), text);
            }
        }
    }

    /// The CI installs of cargo-about (`ci.yml`'s `third-party-notices` job,
    /// `dependabot-manifests.yml`'s `generate` job) run after a
    /// setup-rust-toolchain step whose rust-cache restores `~/.cargo/bin`
    /// (its `cache-bin` input defaults on), and are gated on a miss of their
    /// own `Cache cargo-about` key. When that key misses but the rust-cache
    /// restore (`cache-bin`) or an earlier step left a cargo-about in
    /// `~/.cargo/bin`, a plain `cargo install` can fail the job with "binary
    /// `cargo-about` already exists in destination", so each install line
    /// carries `--force`. Every workflow and local action is read, so a new
    /// install site is covered when it is spelled on one line as
    /// `cargo install cargo-about@...`. Flags before the crate name, a command
    /// wrapped over several lines, `cargo +toolchain install` and
    /// `cargo binstall` are not seen. At least one install must be found, or
    /// the check would pass with nothing left to check.
    #[test]
    fn every_ci_cargo_about_install_overwrites_a_restored_binary() {
        let mut installs = 0;
        for (path, text) in all_workflows_and_actions() {
            for line in text.lines() {
                let code = strip_comment(line);
                if !code.contains("cargo install cargo-about@") {
                    continue;
                }
                installs += 1;
                assert!(
                    code.split_whitespace().any(|word| word == "--force"),
                    "{path} installs cargo-about without `--force`; a cargo-about that \
                     rust-cache left in ~/.cargo/bin can fail the install:\n{line}"
                );
            }
        }
        assert!(
            installs > 0,
            "no workflow or local action runs `cargo install cargo-about@`; \
             update this test if the install moved"
        );
    }

    /// Extract one prek hook's complete YAML block by its `- id:` value, up
    /// to the next line at or above this hook's own `- id:` indent — the
    /// same indent-based termination `job_block` and `nested_block` already
    /// use, rather than two needles hardcoded to the exact text that
    /// happens to follow today (`- id:`/`- repo:`). Hooks inside one
    /// `repo:` block sit back to back with no blank line between them (see
    /// `.pre-commit-config.yaml`'s `cargo-fmt`/`cargo-clippy`/... run), so a
    /// blank-line-anchored end would silently fold a following sibling
    /// hook's lines into this one's block whenever this hook is not the
    /// last in its `repo:` block — and a needle that fails to match (e.g. a
    /// reformat, or this hook ending up last with only a trailing comment
    /// after it) would silently run the block to the end of the file
    /// instead of failing loudly. A comment line at or below the hook's own
    /// indent doesn't end the block by itself: it only does when it turns
    /// out to head the next sibling, i.e. nothing deeper follows it before
    /// the next such line — a comment with real indent-8 content still
    /// after it (`hook_block_does_not_end_at_a_comment_only_line`) is just
    /// an annotation inside this hook's own mapping, not a boundary, while
    /// one immediately followed by the next `- id:`/`- repo:` (as
    /// `.pre-commit-config.yaml` has between `license-headers` and the
    /// `cargo-fmt` repo block today) is the next block's header comment and
    /// must not be folded into this one's.
    fn hook_block<'a>(text: &'a str, id: &str) -> &'a str {
        let marker = format!("- id: {id}\n");
        let start = text
            .find(&marker)
            .unwrap_or_else(|| panic!(".pre-commit-config.yaml defines hook `{id}`"));
        let line_start = text[..start].rfind('\n').map_or(0, |i| i + 1);
        let marker_indent = indent_of(&text[line_start..start]);
        let rest = &text[start + marker.len()..];

        let mut offset = 0usize;
        let mut pending_comment: Option<usize> = None;
        for line in rest.split_inclusive('\n') {
            let content = line.strip_suffix('\n').unwrap_or(line);
            let trimmed = content.trim_start();
            if trimmed.is_empty() {
                offset += line.len();
                continue;
            }
            if indent_of(content) > marker_indent {
                // Real content deeper than the hook's own indent proves any
                // dedented comment seen so far was just an annotation inside
                // this hook's mapping, not a sibling's header.
                pending_comment = None;
                offset += line.len();
                continue;
            }
            if trimmed.starts_with('#') {
                pending_comment.get_or_insert(offset);
                offset += line.len();
                continue;
            }
            return &rest[..pending_comment.unwrap_or(offset)];
        }
        rest
    }

    /// True if `block` has a line that, after stripping any trailing `#`
    /// comment, is exactly `flag` once trimmed — so `flag` mentioned only
    /// inside a comment, or commented out with the real line changed to
    /// something else, can't satisfy the check.
    fn hook_block_sets(block: &str, flag: &str) -> bool {
        block.lines().any(|line| strip_comment(line).trim() == flag)
    }

    /// True when `word` appears in the hook block outside comments, so a comment
    /// that merely mentions a key (for example "no `files:` filter here") does not
    /// count as setting it.
    fn hook_block_mentions(block: &str, word: &str) -> bool {
        block.lines().any(|line| strip_comment(line).contains(word))
    }

    /// The hooks that only read the tree. Only these may share a `priority`, which
    /// makes prek run them at the same time; a hook missing from this list is
    /// treated as one that writes, so it needs a priority of its own.
    const READ_ONLY_HOOKS: &[&str] = &[
        "check-yaml",
        "check-merge-conflict",
        "shellcheck",
        "commit-signing-configured",
        "verify-commits",
        "license-headers",
        "lychee",
        "cargo-fmt",
        "powershell-script-analyzer",
        "cargo-module-size",
        "cargo-duplicate-helpers",
    ];

    /// The hooks that rewrite source files. Each runs before every read-only
    /// hook, so a check sees the file as the fixer left it, as it did when the
    /// hooks ran one after another in file order.
    const SOURCE_REWRITING_HOOKS: &[&str] = &[
        "trailing-whitespace",
        "end-of-file-fixer",
        "mixed-line-ending",
        "ruff-check",
        "ruff-format",
    ];

    /// Every hook id in `.pre-commit-config.yaml`, in file order.
    fn hook_ids(config: &str) -> Vec<&str> {
        config
            .lines()
            .filter_map(|line| strip_comment(line).trim().strip_prefix("- id:"))
            .map(str::trim)
            .collect()
    }

    /// The `priority:` a hook's block sets, or `None` when it sets none.
    fn hook_priority(config: &str, id: &str) -> Option<u32> {
        hook_block(config, id).lines().find_map(|line| {
            let value = strip_comment(line).trim().strip_prefix("priority:")?;
            Some(value.trim().parse().unwrap_or_else(|_| {
                panic!("hook `{id}`'s `priority:` is not a non-negative integer: {value}")
            }))
        })
    }

    /// prek gives a hook with no `priority` its position in the file, which would
    /// interleave with the numbers the others set, and it runs hooks that share a
    /// priority at the same time. So every hook sets one, and a hook shares its
    /// priority only with hooks that never write to the tree: a hook that
    /// rewrites a file while another reads it makes the second one's answer
    /// depend on timing, and prek cannot say which hook of a group changed a
    /// file. Source-rewriting hooks also have to come before the read-only
    /// ones, or a check would judge the file as it was before the fixer ran.
    #[test]
    fn every_hook_sets_a_priority_and_only_read_only_hooks_share_one() {
        let config = std::fs::read_to_string(repo_root().join(".pre-commit-config.yaml"))
            .expect("reading .pre-commit-config.yaml")
            .replace("\r\n", "\n");
        let ids = hook_ids(&config);
        assert!(!ids.is_empty(), "no hook ids were found in the config");
        let hook_indent = config
            .lines()
            .find(|line| strip_comment(line).trim().starts_with("- id:"))
            .map(indent_of)
            .expect("a hook id was found above");
        let items = config
            .lines()
            .filter(|line| {
                indent_of(line) == hook_indent && strip_comment(line).trim().starts_with("- ")
            })
            .count();
        assert_eq!(
            items,
            ids.len(),
            "a hook item does not start with `- id:`, so this test cannot see its id or \
             priority; write the id first"
        );
        for listed in READ_ONLY_HOOKS.iter().chain(SOURCE_REWRITING_HOOKS) {
            assert!(
                ids.contains(listed),
                "`{listed}` is listed in this test but is not a hook in \
                 .pre-commit-config.yaml; it was renamed or removed, so update the list"
            );
        }

        let mut by_priority = std::collections::BTreeMap::<u32, Vec<&str>>::new();
        for id in &ids {
            let priority = hook_priority(&config, id).unwrap_or_else(|| {
                panic!(
                    "hook `{id}` sets no `priority:`; without one prek uses the hook's position \
                     in the file, which interleaves with the explicit numbers"
                )
            });
            by_priority.entry(priority).or_default().push(id);
        }
        for (priority, group) in &by_priority {
            if group.len() < 2 {
                continue;
            }
            for id in group {
                assert!(
                    READ_ONLY_HOOKS.contains(id),
                    "hook `{id}` shares priority {priority} with {group:?}, so prek would run \
                     it at the same time as them, but it is not in READ_ONLY_HOOKS. Give it a \
                     priority of its own, or add it to the list if it never writes to the tree"
                );
            }
        }

        let first_read_only = READ_ONLY_HOOKS
            .iter()
            .map(|id| hook_priority(&config, id).expect("checked above"))
            .min()
            .expect("READ_ONLY_HOOKS is not empty");
        for id in SOURCE_REWRITING_HOOKS {
            let priority = hook_priority(&config, id).expect("checked above");
            assert!(
                priority < first_read_only,
                "source-rewriting hook `{id}` has priority {priority}, which is not before \
                 the first read-only hook ({first_read_only}), so a check could read a file \
                 before the fixer has rewritten it"
            );
        }
    }

    /// The command a hook's `entry:` runs when it starts with `launcher` (for
    /// example `cargo hooks`), and `None` when it uses another launcher.
    fn hook_entry_command(block: &str, launcher: &str) -> Option<String> {
        let entry = block
            .lines()
            .find_map(|line| strip_comment(line).trim().strip_prefix("entry:"))?
            .trim();
        let rest = entry.strip_prefix(launcher)?;
        if !rest.starts_with(char::is_whitespace) {
            return None;
        }
        Some(rest.split_whitespace().next()?.to_owned())
    }

    /// A hook that runs a command `xtask-hooks` offers runs it through `cargo
    /// hooks`. `cargo xtask` would do the same work but links `rocm-core`, so a
    /// change there, or to an `xtask` file the command never reads, rebuilds the
    /// release `xtask` before the hook can start, which took minutes. A hook
    /// whose command only the full binary has (`catalog`, `pre-push-check`)
    /// keeps `cargo xtask`.
    #[test]
    fn hooks_run_the_commands_both_binaries_share_through_the_slim_one() {
        let config = std::fs::read_to_string(repo_root().join(".pre-commit-config.yaml"))
            .expect("reading .pre-commit-config.yaml")
            .replace("\r\n", "\n");
        let names = crate::hook_commands::command_names();
        assert!(
            names.iter().any(|name| name == "check-module-size"),
            "the shared commands were not read from `HookCommand`: {names:?}"
        );
        let mut through_slim = 0;
        for id in hook_ids(&config) {
            let block = hook_block(&config, id);
            if let Some(command) = hook_entry_command(block, "cargo xtask") {
                assert!(
                    !names.contains(&command),
                    "hook `{id}` runs `cargo xtask {command}`, which `cargo hooks` also \
                     offers: run it as `cargo hooks {command}`, so that a change to `rocm-core` \
                     does not rebuild the release `xtask` before the hook can start"
                );
            }
            if let Some(command) = hook_entry_command(block, "cargo hooks") {
                assert!(
                    names.contains(&command),
                    "hook `{id}` runs `cargo hooks {command}`, which is not one of the \
                     commands `xtask-hooks` has: {names:?}"
                );
                through_slim += 1;
            }
        }
        assert!(
            through_slim > 0,
            "no hook runs `cargo hooks`, so every hook still builds the full `xtask`"
        );
    }

    /// Not linking `rocm-core` is what the `xtask-hooks` binary is for: a change
    /// there would otherwise rebuild the release binary before the first hook can
    /// run. `rocm-core` is linked only when the `full` feature turns it on, so it
    /// has to stay an optional dependency that `full` names.
    #[test]
    fn rocm_core_is_linked_into_xtask_only_by_the_full_feature() {
        let manifest: toml::Table = std::fs::read_to_string(repo_root().join("xtask/Cargo.toml"))
            .expect("reading xtask/Cargo.toml")
            .parse()
            .expect("xtask/Cargo.toml is TOML");
        let optional = manifest["dependencies"]["rocm-core"]
            .get("optional")
            .and_then(toml::Value::as_bool);
        assert_eq!(
            optional,
            Some(true),
            "`rocm-core` must be `optional = true` in xtask/Cargo.toml, or every `cargo hooks` \
             run rebuilds it"
        );
        let full = manifest["features"]["full"]
            .as_array()
            .expect("xtask/Cargo.toml defines a `full` feature");
        assert!(
            full.iter()
                .any(|entry| entry.as_str() == Some("dep:rocm-core")),
            "the `full` feature must turn `rocm-core` on, or `cargo xtask` cannot use it"
        );
    }

    /// Regression guard: the `license-headers` hook once had a `types_or`
    /// filter (`types_or: [rust, python, shell]`) that let a
    /// `licenserc.toml`- or Markdown-only commit skip it entirely, while
    /// CI's hawkeye check still enforced it. `always_run: true` is what
    /// actually closes that gap: it fires the hook on every commit/push
    /// regardless of any file-type filter, and hawkeye then scans the
    /// whole repo per `licenserc.toml` (`pass_filenames: false`) however
    /// it was triggered. The filter-key checks below guard the next step:
    /// `always_run: true` already makes any of them inert, so none of
    /// these alone can reopen the gap, but leaving one in place is
    /// misleading maintenance debt that could let a later edit drop
    /// `always_run` while assuming the filter still gates correctly.
    #[test]
    fn license_headers_hook_has_no_file_type_filter() {
        // CRLF-normalize: `.pre-commit-config.yaml` isn't forced to `eol=lf` in
        // .gitattributes, so a Windows checkout can give `\r\n` line endings,
        // which `hook_block`'s `\n`-anchored marker would otherwise miss.
        let config = std::fs::read_to_string(repo_root().join(".pre-commit-config.yaml"))
            .expect("reading .pre-commit-config.yaml")
            .replace("\r\n", "\n");
        let block = hook_block(&config, "license-headers");
        assert!(
            hook_block_sets(block, "always_run: true"),
            "license-headers hook must set `always_run: true`:\n{block}"
        );
        assert!(
            hook_block_sets(block, "pass_filenames: false"),
            "license-headers hook must set `pass_filenames: false` — hawkeye scans \
             the whole repo per `licenserc.toml` regardless of trigger only because \
             of this flag; without it, pre-commit would narrow the scan to changed \
             files instead:\n{block}"
        );
        for filter_key in ["types:", "types_or:", "files:", "exclude:"] {
            assert!(
                !block.contains(filter_key),
                "license-headers hook must not have a file-type filter (`{filter_key}`) — \
                 `always_run: true` above already makes it inert, but leaving one in place \
                 is misleading maintenance debt that could let a later edit drop \
                 `always_run` while assuming the filter still gates correctly:\n{block}"
            );
        }
    }

    /// hawkeye reports an included file that has no comment-style rule as
    /// `unsupported` and still exits 0, so a new `includes` glob without a
    /// matching `[[rules]]` entry, or a deleted rules block, would stop
    /// enforcing headers on that file type with every check green.
    /// `--fail-on-unknown` turns that into a failure, so both the local hook
    /// and the CI step must pass it.
    #[test]
    fn license_header_checks_fail_on_files_hawkeye_cannot_check() {
        let flag = "--fail-on-unknown";
        let config = std::fs::read_to_string(repo_root().join(".pre-commit-config.yaml"))
            .expect("reading .pre-commit-config.yaml")
            .replace("\r\n", "\n");
        let entry = hook_block(&config, "license-headers")
            .lines()
            .map(strip_comment)
            .find_map(|line| line.trim().strip_prefix("entry:"))
            .expect("the license-headers hook has an `entry:`");
        let words: Vec<&str> = entry.split_whitespace().collect();
        assert!(
            words.contains(&"hawkeye") && words.contains(&"check") && words.contains(&flag),
            "the license-headers hook's `entry:` is `{entry}`, which must run `hawkeye check \
             {flag}`: without it hawkeye exits 0 for an included file type it has no rule for"
        );

        let ci = read_workflow("ci.yml");
        let step = named_step(
            job_block(&ci, "license-headers"),
            "- name: Check license headers",
        );
        let code: Vec<&str> = step.lines().map(strip_comment).collect();
        assert!(
            code.iter().any(|line| {
                line.contains("hawkeye")
                    && line.contains(" check ")
                    && line.split_whitespace().any(|word| word == flag)
            }),
            "the CI `Check license headers` step must run `hawkeye check {flag}`, or a file \
             type hawkeye has no rule for is skipped with the job green:\n{step}"
        );
        assert!(
            !code
                .iter()
                .any(|line| line.contains("|| true") || line.contains("continue-on-error")),
            "the CI `Check license headers` step must not swallow hawkeye's exit status \
             (`|| true`, `continue-on-error`), or the flag above cannot fail the job:\n{step}"
        );
    }

    /// The `cargo-module-size` hook is the local mirror of the module-size step in
    /// the `clippy` CI job, and it only stops a commit if it runs the strict
    /// command itself: the `check-module-size-advisory` wrapper it used to run
    /// exits 0 on an offender. The entry is exact, so a wrapper (or any flag that
    /// changes the exit status) fails here. The check takes no file arguments
    /// (clap rejects them), so prek must not append the staged filenames
    /// (`pass_filenames: false`); and it runs only when Rust source is staged
    /// (`types: [rust]`, with no `files:` or `exclude:` filter narrowing that).
    #[test]
    fn module_size_hook_runs_the_strict_check_at_pre_commit() {
        let config = std::fs::read_to_string(repo_root().join(".pre-commit-config.yaml"))
            .expect("reading .pre-commit-config.yaml")
            .replace("\r\n", "\n");
        let block = hook_block(&config, "cargo-module-size");
        assert!(
            hook_block_sets(block, "entry: cargo hooks check-module-size"),
            "cargo-module-size hook must run exactly `cargo hooks check-module-size`, which \
             exits non-zero on an offender; a wrapper that always succeeds cannot stop a \
             commit:\n{block}"
        );
        assert!(
            hook_block_sets(block, "stages: [pre-commit]"),
            "cargo-module-size hook must run at pre-commit, like the other xtask checks:\n{block}"
        );
        assert!(
            hook_block_sets(block, "pass_filenames: false"),
            "cargo-module-size hook must set `pass_filenames: false`: the check takes no \
             file arguments, so appending the staged filenames would make it fail on every \
             commit:\n{block}"
        );
        assert!(
            hook_block_sets(block, "language: system"),
            "cargo-module-size hook must run its entry as a system command:\n{block}"
        );
        assert!(
            hook_block_sets(block, "types: [rust]"),
            "cargo-module-size hook must be triggered by Rust source:\n{block}"
        );
        for filter_key in ["files:", "exclude:", "types_or:"] {
            assert!(
                !hook_block_mentions(block, filter_key),
                "cargo-module-size hook must not narrow `types: [rust]` with `{filter_key}`, \
                 or a commit that stages Rust source could skip it:\n{block}"
            );
        }
        assert!(
            !block
                .lines()
                .any(|line| strip_comment(line).contains("advisory")),
            "the cargo-module-size hook's name and entry must not say advisory:\n{block}"
        );
    }

    /// `check-duplicate-helpers` only stops a copy if the pre-commit hook and
    /// the `clippy` job's step both run the strict command. The check
    /// takes no file arguments, so the hook sets `pass_filenames: false`, and
    /// `files:` alone decides when it fires: the Rust sources, and the baseline
    /// `duplicate-helpers.toml`, so a commit that edits only the baseline runs it
    /// too. The CI step is gated on the `rust` category like the other xtask
    /// checks in that job and must not swallow the exit status.
    #[test]
    fn duplicate_helpers_check_runs_in_the_hook_and_in_ci() {
        let config = std::fs::read_to_string(repo_root().join(".pre-commit-config.yaml"))
            .expect("reading .pre-commit-config.yaml")
            .replace("\r\n", "\n");
        let block = hook_block(&config, "cargo-duplicate-helpers");
        assert!(
            hook_block_sets(block, "entry: cargo hooks check-duplicate-helpers"),
            "cargo-duplicate-helpers hook must run exactly `cargo hooks check-duplicate-helpers`, \
             which exits non-zero on a new or stale group:\n{block}"
        );
        for (flag, why) in [
            (
                "stages: [pre-commit]",
                "it is the commit-time mirror of a CI step",
            ),
            (
                "pass_filenames: false",
                "the check takes no file arguments, so appending the staged filenames would \
                 make it fail on every commit",
            ),
            ("language: system", "it runs the local cargo"),
            (
                "groups: [local-tools]",
                "it compiles xtask, and the CI job that runs prek with `--no-group local-tools` \
                 would otherwise compile it too (see the header of .pre-commit-config.yaml)",
            ),
        ] {
            assert!(
                hook_block_sets(block, flag),
                "cargo-duplicate-helpers hook must set `{flag}`: {why}:\n{block}"
            );
        }
        for filter_key in ["types:", "types_or:", "exclude:", "always_run:"] {
            assert!(
                !hook_block_mentions(block, filter_key),
                "cargo-duplicate-helpers hook must not set `{filter_key}`: `files:` alone \
                 decides when it fires, and the samples below check only `files:`:\n{block}"
            );
        }
        let files = strip_quotes(
            block
                .lines()
                .find_map(|line| strip_comment(line).trim().strip_prefix("files: "))
                .unwrap_or_else(|| {
                    panic!("cargo-duplicate-helpers hook must set a `files:` filter:\n{block}")
                }),
        );
        let filter = regex::Regex::new(&files)
            .unwrap_or_else(|e| panic!("cargo-duplicate-helpers `files:` is not a regex: {e}"));
        for path in [
            "apps/rocm/src/main.rs",
            "crates/rocm-core/src/lib.rs",
            "engines/vllm/src/state.rs",
            "xtask/src/duplicate_helpers.rs",
            "duplicate-helpers.toml",
        ] {
            assert!(
                filter.is_match(path),
                "cargo-duplicate-helpers `files:` filter {files:?} must match {path}"
            );
        }
        for path in [
            "README.md",
            "docs/architecture.md",
            "vendor/duplicate-helpers.toml",
            "duplicate-helpers.toml.orig",
        ] {
            assert!(
                !filter.is_match(path),
                "cargo-duplicate-helpers `files:` filter {files:?} must not match {path}, or \
                 the hook compiles xtask on commits it has nothing to say about"
            );
        }

        let ci = read_workflow("ci.yml");
        let step = named_step(
            job_block(&ci, "clippy"),
            "- name: Helper functions are not duplicated beyond duplicate-helpers.toml",
        );
        let code: Vec<&str> = step.lines().map(strip_comment).map(str::trim).collect();
        assert!(
            code.contains(&"run: cargo xtask check-duplicate-helpers"),
            "the clippy job's duplicate-helpers step must run the strict check:\n{step}"
        );
        assert!(
            code.contains(&"if: needs.changes.outputs.rust == 'true'"),
            "the duplicate-helpers step must be gated on `needs.changes.outputs.rust == \
             'true'`, like the other xtask checks in the clippy job:\n{step}"
        );
        assert!(
            !code.iter().any(|line| line.contains("continue-on-error")),
            "the duplicate-helpers step must not swallow the exit status:\n{step}"
        );

        let filters = paths_filters(&read_classify_action());
        assert!(
            filter_matches(paths_filter(&filters, "rust"), "duplicate-helpers.toml"),
            "the `rust` path filter must include duplicate-helpers.toml, so a pull request that \
             edits only the baseline re-runs the check"
        );
    }

    /// The `cargo-fmt` hook checks the files prek passes with rustfmt itself, and
    /// rustfmt does not read Cargo.toml, so the edition on its command line is the
    /// only thing that decides which style it enforces. It must be the workspace
    /// edition (the one `cargo fmt` used to pick up per crate), and every member
    /// crate must inherit that edition: a crate on another one would be formatted
    /// under the wrong style, silently. The hook keeps prek's filename passing (no
    /// `pass_filenames: false`), has no `files:`/`exclude:` filter so every Rust
    /// file is checked, and sets no `stages:` so it still runs at both pre-commit
    /// and pre-push.
    #[test]
    fn rustfmt_hook_checks_the_files_prek_passes_under_the_workspace_edition() {
        let config = std::fs::read_to_string(repo_root().join(".pre-commit-config.yaml"))
            .expect("reading .pre-commit-config.yaml")
            .replace("\r\n", "\n");
        let block = hook_block(&config, "cargo-fmt");

        let manifest: toml::Table = std::fs::read_to_string(repo_root().join("Cargo.toml"))
            .expect("reading Cargo.toml")
            .parse()
            .expect("Cargo.toml parses");
        let edition = manifest["workspace"]["package"]["edition"]
            .as_str()
            .expect("[workspace.package] sets an edition")
            .to_owned();
        let expected = format!("entry: rustfmt --check --edition {edition}");
        assert!(
            hook_block_sets(block, &expected),
            "cargo-fmt hook must run exactly `{expected}`; rustfmt does not read Cargo.toml, \
             so a different `--edition` formats under a different style than the crates \
             build with:\n{block}"
        );

        let members = manifest["workspace"]["members"]
            .as_array()
            .expect("[workspace] lists its members");
        assert!(!members.is_empty(), "[workspace] lists no members");
        for member in members {
            let member = member.as_str().expect("a member is a path");
            let path = repo_root().join(member).join("Cargo.toml");
            let crate_manifest: toml::Table = std::fs::read_to_string(&path)
                .unwrap_or_else(|e| panic!("reading {}: {e}", path.display()))
                .parse()
                .unwrap_or_else(|e| panic!("{} parses: {e}", path.display()));
            assert_eq!(
                crate_manifest["package"]["edition"]["workspace"].as_bool(),
                Some(true),
                "{member}/Cargo.toml must set `edition.workspace = true`: the cargo-fmt hook \
                 formats every crate under the one `--edition {edition}`"
            );
        }

        for (flag, why) in [
            ("language: system", "it runs the toolchain's rustfmt"),
            ("types: [rust]", "it is triggered by Rust files"),
        ] {
            assert!(
                hook_block_sets(block, flag),
                "cargo-fmt hook must set `{flag}`: {why}:\n{block}"
            );
        }
        for (key, why) in [
            (
                "pass_filenames:",
                "the files prek passes are what it checks; without them rustfmt has nothing \
                 to format and passes having checked nothing",
            ),
            (
                "files:",
                "a filter could let a staged Rust file skip the check CI runs on every file",
            ),
            ("exclude:", "same as `files:`"),
            (
                "stages:",
                "it runs at pre-commit and at pre-push, which covers a commit made with \
                 --no-verify",
            ),
            (
                "always_run:",
                "it has nothing to check when no Rust file is passed",
            ),
        ] {
            assert!(
                !hook_block_mentions(block, key),
                "cargo-fmt hook must not set `{key}`: {why}:\n{block}"
            );
        }
    }

    /// The `feature-naming` hook runs the e2e suite's naming guard at commit time,
    /// so a mis-numbered scenario or a missing `@id:` fails the commit that stages
    /// it instead of a CI run. Its entry names a test target by file name, so the
    /// target must still exist. Its `files:` filter is checked against fixed
    /// sample paths: it must match a `.feature` file directly under
    /// `tests/e2e-cucumber/features/` and the guard itself, and must not match a
    /// `.feature` file under a directory that only contains that path further
    /// down (which the `^` anchor rules out), a name that continues past
    /// `.feature` (which the `$` anchor rules out), or a `.feature` file or
    /// README elsewhere in the crate. It stays at pre-commit and in `local-tools`,
    /// and sets none of `types:`, `types_or:`, `exclude:` or `always_run:`, so
    /// `files:` alone decides when it fires.
    #[test]
    fn feature_naming_hook_runs_the_naming_guard_when_a_feature_file_is_staged() {
        let config = std::fs::read_to_string(repo_root().join(".pre-commit-config.yaml"))
            .expect("reading .pre-commit-config.yaml")
            .replace("\r\n", "\n");
        let block = hook_block(&config, "feature-naming");
        assert!(
            hook_block_sets(
                block,
                "entry: cargo test -p e2e-cucumber --test feature_naming"
            ),
            "feature-naming hook must run exactly the `feature_naming` test target:\n{block}"
        );
        assert!(
            repo_root()
                .join("tests/e2e-cucumber/tests/feature_naming.rs")
                .is_file(),
            "the feature-naming hook's entry names tests/e2e-cucumber/tests/feature_naming.rs, \
             which no longer exists"
        );
        for (flag, why) in [
            (
                "stages: [pre-commit]",
                "it is the commit-time mirror of a CI test",
            ),
            (
                "pass_filenames: false",
                "cargo would read one appended filename as a test-name filter that \
                 matches no test, so the hook would pass having run nothing",
            ),
            ("language: system", "it runs the local cargo"),
            (
                "groups: [local-tools]",
                "it compiles e2e-cucumber, and `local-tools` is the group for hooks \
                 that need a full Rust compile",
            ),
        ] {
            assert!(
                hook_block_sets(block, flag),
                "feature-naming hook must set `{flag}`: {why}:\n{block}"
            );
        }
        for filter_key in ["types:", "types_or:", "exclude:", "always_run:"] {
            assert!(
                !hook_block_mentions(block, filter_key),
                "feature-naming hook must not set `{filter_key}`: `files:` alone decides \
                 when it fires, and the samples below check only `files:`:\n{block}"
            );
        }

        let files = strip_quotes(
            block
                .lines()
                .find_map(|line| strip_comment(line).trim().strip_prefix("files: "))
                .unwrap_or_else(|| {
                    panic!("feature-naming hook must set a `files:` filter:\n{block}")
                }),
        );
        let filter = regex::Regex::new(&files)
            .unwrap_or_else(|e| panic!("feature-naming `files:` is not a valid regex: {e}"));
        for path in [
            "tests/e2e-cucumber/features/chat.feature",
            "tests/e2e-cucumber/features/new_area.feature",
            "tests/e2e-cucumber/tests/feature_naming.rs",
        ] {
            assert!(
                filter.is_match(path),
                "feature-naming `files:` filter {files:?} must match {path}"
            );
        }
        for path in [
            "vendor/tests/e2e-cucumber/features/x.feature",
            "tests/e2e-cucumber/features/x.feature.orig",
            "tests/e2e-cucumber/src/x.feature",
            "tests/e2e-cucumber/README.md",
        ] {
            assert!(
                !filter.is_match(path),
                "feature-naming `files:` filter {files:?} must not match {path}, or the \
                 hook compiles e2e-cucumber on commits it has nothing to say about"
            );
        }
    }

    // Extractor guards: prove the helpers above actually parse the shapes they
    // claim to — multiline hook blocks, comment-stripping, and single-line pin
    // tokens alike — so the contract tests above can't silently false-pass on a
    // shape they don't handle.
    #[test]
    fn hook_block_stops_at_next_hook_in_the_same_repo_block() {
        // license-headers is NOT last in its `hooks:` list here, unlike in the
        // real file today — this is exactly the shape that let a sibling
        // hook's `always_run: true` leak into license-headers' block.
        let yaml = "\
  - repo: local
    hooks:
      - id: license-headers
        name: license header check (hawkeye)
        pass_filenames: false
      - id: cargo-fmt
        name: cargo fmt
        always_run: true
";
        let block = hook_block(yaml, "license-headers");
        assert!(
            !block.contains("always_run"),
            "hook_block leaked into the next hook's lines:\n{block}"
        );
    }

    #[test]
    fn hook_block_stops_at_the_next_repo_entry() {
        let yaml = "\
  - repo: local
    hooks:
      - id: license-headers
        name: license header check (hawkeye)
        pass_filenames: false
  - repo: local
    hooks:
      - id: cargo-fmt
        always_run: true
";
        let block = hook_block(yaml, "license-headers");
        assert!(
            !block.contains("always_run"),
            "hook_block leaked into the next repo block:\n{block}"
        );
    }

    #[test]
    fn hook_block_does_not_end_at_a_comment_only_line() {
        // The comment sits at the hook's own `- id:` indent — exactly the
        // indent that used to end the block — with a real filter key after
        // it. A reformat could leave a repo looking like this; the filter
        // key must still be visible to the contract test above.
        let yaml = "\
  - repo: local
    hooks:
      - id: license-headers
        name: license header check (hawkeye)
      # a comment at the hook's own indent must not end the block
        types_or: [rust]
      - id: cargo-fmt
        always_run: true
";
        let block = hook_block(yaml, "license-headers");
        assert!(
            block.contains("types_or:"),
            "hook_block ended at a comment-only line, hiding a types_or filter that \
             comes after it:\n{block}"
        );
        assert!(
            !block.contains("cargo-fmt") && !block.contains("always_run"),
            "hook_block still must not leak into the next hook's lines:\n{block}"
        );
    }

    #[test]
    fn hook_block_stops_at_a_dedented_comment_heading_the_next_repo_block() {
        // Unlike the comment in the test above, this one sits right before the
        // next `repo:` entry with nothing deeper in between — it heads that
        // entry rather than annotating `license-headers`' own mapping, exactly
        // the shape `.pre-commit-config.yaml` has between `license-headers`
        // and the `cargo-fmt` repo block today.
        let yaml = "\
  - repo: local
    hooks:
      - id: license-headers
        name: license header check (hawkeye)
        pass_filenames: false

  # Rust + PowerShell: mirror the CI checks using the local toolchain.
  - repo: local
    hooks:
      - id: cargo-fmt
        always_run: true
";
        let block = hook_block(yaml, "license-headers");
        assert!(
            !block.contains("Rust + PowerShell") && !block.contains("always_run"),
            "hook_block folded the next repo block's header comment into this hook's \
             block:\n{block}"
        );
    }

    #[test]
    fn hook_block_stops_at_the_first_of_several_header_comment_lines() {
        // A multi-line header comment, still heading the next repo block (nothing
        // deeper follows before it). The boundary must be the FIRST of these
        // lines, not the last: `pending_comment` has to keep the earliest offset
        // it saw, because every line in the run belongs to the next sibling's
        // header, not to `license-headers`' own block. Keeping the last offset
        // instead would fold every comment line but the last into this block —
        // undetectable with only one header-comment line, which is why this test
        // needs at least two.
        let yaml = "\
  - repo: local
    hooks:
      - id: license-headers
        name: license header check (hawkeye)
        pass_filenames: false

  # First header line: types_or: [rust]
  # Second header line, right before the next repo entry.
  - repo: local
    hooks:
      - id: cargo-fmt
        always_run: true
";
        let block = hook_block(yaml, "license-headers");
        assert!(
            !block.contains("First header line") && !block.contains("Second header line"),
            "hook_block folded a multi-line header comment into this hook's block:\n{block}"
        );
    }

    #[test]
    fn hook_block_sets_rejects_comment_only_and_falsified_mentions() {
        assert!(hook_block_sets(
            "        always_run: true",
            "always_run: true"
        ));
        // Trailing comment after the real value is still read.
        assert!(hook_block_sets(
            "        always_run: true  # hawkeye ignores pass_filenames",
            "always_run: true"
        ));
        // The flag mentioned only inside a comment, with the real line
        // changed to something else, must not satisfy the check.
        assert!(!hook_block_sets(
            "        # always_run: true\n        always_run: false",
            "always_run: true"
        ));
    }

    #[test]
    fn hook_block_mentions_ignores_comments_but_reads_real_keys() {
        // A comment, whole-line or trailing, that names a filter key is not a filter.
        assert!(!hook_block_mentions(
            "        # no files: or exclude: filter here\n        types: [rust]  # not types_or:",
            "files:"
        ));
        assert!(!hook_block_mentions(
            "        # no files: or exclude: filter here\n        types: [rust]  # not types_or:",
            "types_or:"
        ));
        // The real key still counts, with or without a trailing comment.
        assert!(hook_block_mentions(
            "        files: '^src/'  # narrows the hook",
            "files:"
        ));
        assert!(hook_block_mentions("        exclude: '^x/'", "exclude:"));
    }

    #[test]
    fn pin_token_rejects_prefixes_and_comment_only_mentions() {
        assert_eq!(
            pin_token("cargo install cargo-about@0.9.1 --locked", "cargo-about@"),
            Some("0.9.1")
        );
        // A version sharing a prefix must not compare equal to the one it shares
        // a prefix with — `contains` would wrongly let this satisfy `"0.9.1"`.
        assert_eq!(
            pin_token("cargo install cargo-about@0.9.10 --locked", "cargo-about@"),
            Some("0.9.10")
        );
        // A pin mentioned only after a trailing ` #` comment (the real line
        // changed to something else) must not be seen.
        assert_eq!(
            pin_token(
                "cargo install cargo-about --version 0.9.0  # was cargo-about@0.9.1",
                "cargo-about@",
            ),
            None
        );
    }

    #[test]
    #[should_panic(expected = "pins `cargo-about@0.8.0`")]
    fn assert_pins_match_flags_a_stale_duplicate_pin() {
        let text = "cargo install cargo-about@0.9.1 --locked\n\
                     cargo install cargo-about@0.8.0 --locked\n";
        assert_pins_match("cargo-about@", "0.9.1", Path::new("fixture"), text);
    }

    #[test]
    #[should_panic(expected = "pins `cargo-about@0.9.10`, which does not match")]
    fn assert_pins_match_flags_a_version_sharing_a_prefix() {
        // The property `pin_token` guarantees — `0.9.10` must not satisfy a
        // check for `0.9.1` — proven end to end through the real comparison
        // path, not just through extraction.
        let text = "cargo install cargo-about@0.9.10 --locked\n";
        assert_pins_match("cargo-about@", "0.9.1", Path::new("fixture"), text);
    }

    #[test]
    #[should_panic(expected = "has no `cargo-about@` pin")]
    fn assert_pins_match_flags_a_marker_with_no_pin_at_all() {
        // A file whose pin was reworded out of the marker's shape (e.g. split
        // onto `--version` instead of `cargo-about@<version>`) must not
        // silently drop out of the drift guard — deleting the `found` check
        // this fixture pins would otherwise leave every other test green.
        let text = "cargo install cargo-about --version 0.9.1 --locked\n";
        assert_pins_match("cargo-about@", "0.9.1", Path::new("fixture"), text);
    }

    #[test]
    fn runs_on_extractor_flattens_multiline_forms() {
        let yaml = "\
jobs:
  a:
    runs-on: ubuntu-latest
  b:
    runs-on:
      - self-hosted
      - linux
      - amd-gpu
  c:
    runs-on: [self-hosted, windows,
      strix-halo, native]
";
        let vals = runs_on_values(yaml);
        assert_eq!(vals.len(), 3);
        assert!(vals[0].contains("ubuntu-latest"));
        assert!(vals[1].contains("self-hosted") && vals[1].contains("amd-gpu"));
        // The flow list split across lines must be joined so `strix-halo` is seen.
        assert!(vals[2].contains("self-hosted") && vals[2].contains("strix-halo"));
    }

    #[test]
    fn self_hosted_jobs_extractor_reads_ids_from_the_jobs_block_only() {
        let yaml = "\
name: X

on:
  push:
    branches: [main]
  workflow_dispatch:

concurrency:
  group: x

jobs:
  # A comment sits at job indent and is not a job id.
  hosted:
    runs-on: ubuntu-latest
  gpu:
    runs-on: [self-hosted, linux, amd-gpu]
    steps:
      - name: irrelevant
        run: echo hi
  strix:
    runs-on:
      - self-hosted
      - windows
      - strix-halo
  reusable:
    uses: ./.github/workflows/other.yml
";
        assert_eq!(
            self_hosted_e2e_jobs(yaml),
            vec![
                ("gpu".to_owned(), "[self-hosted, linux, amd-gpu]".to_owned()),
                (
                    "strix".to_owned(),
                    "- self-hosted - windows - strix-halo".to_owned()
                ),
            ],
            "only jobs are considered (not `push:`/`group:` at the same indent), only \
             self-hosted runs-on values are kept, and both list spellings are flattened"
        );
        assert_eq!(
            flattened_list_items("- self-hosted - windows - strix-halo"),
            flattened_list_items("[self-hosted, windows, strix-halo]"),
            "the two sequence spellings must compare equal"
        );
    }

    /// Extract the top-level `concurrency.cancel-in-progress` value.
    fn concurrency_cancel_in_progress(text: &str) -> String {
        top_level_block(text, "concurrency")
            .lines()
            .map(strip_comment)
            .find_map(|line| line.trim().strip_prefix("cancel-in-progress:"))
            .map(|value| value.trim().to_owned())
            .expect("concurrency block has a cancel-in-progress: key")
    }

    #[test]
    fn self_hosted_supersession_is_scoped_to_pull_requests() {
        // With a limited number of runners, a superseded PR run left in the queue
        // delays every run behind it, so a new push must cancel the PR's older
        // run. The same must NOT hold for the other triggers: a push or a
        // merge_group run records a commit that landed, and a dispatch is
        // deliberate, so none may cancel another or share a group with a PR run.
        let sh = read_workflow("e2e-selfhosted.yml");
        let group = concurrency_group(&sh);
        assert!(
            group.contains("${{ github.workflow }}-${{ github.event_name }}-"),
            "the group must carry the event name so runs of different triggers never \
             share a group (got `{group}`)"
        );
        // The key is an `A && x || B && y || z` chain, so the ORDER of the arms
        // decides behaviour (`format()` is always truthy: moved first, it would
        // give every PR run a unique group and silently stop supersession).
        // Pin the whole expression, not each arm, so a reorder fails.
        // PR number: a new push to the PR supersedes its older run. Dispatch:
        // unique per run. Ref AND commit for everything else: GitHub replaces a
        // still-pending run in a shared group even with cancel-in-progress off,
        // so a ref-only key would let a second push to `main` drop the first.
        assert_eq!(
            normalized_whitespace(&group).trim_start_matches(">- "),
            "${{ github.workflow }}-${{ github.event_name }}-${{ \
             github.event_name == 'pull_request' && github.event.pull_request.number \
             || github.event_name == 'workflow_dispatch' && github.run_id \
             || format('{0}-{1}', github.ref, github.sha) }}",
            "the concurrency group must be exactly: event name, then PR number \
             (pull_request), run id (workflow_dispatch), ref and commit (all else), \
             in that order"
        );
        assert_eq!(
            concurrency_cancel_in_progress(&sh),
            "${{ github.event_name == 'pull_request' }}",
            "only pull_request runs may be cancelled by a newer run"
        );
    }

    /// `text` with every comment removed, so a match cannot come from prose.
    fn yaml_without_comments(text: &str) -> String {
        text.lines()
            .map(strip_comment)
            .collect::<Vec<_>>()
            .join("\n")
    }

    /// A job's block with comments removed.
    fn uncommented_job_block(text: &str, job: &str) -> String {
        yaml_without_comments(job_block(text, job))
    }

    /// The job-level `if:` of an already uncommented job block, with a folded
    /// (`>-`) condition joined onto one line. Empty when the job has none.
    fn job_level_if(block: &str) -> String {
        let mut lines = block.lines();
        let Some(first) = lines.find(|l| l.starts_with("    if:")) else {
            return String::new();
        };
        let mut parts = vec![first.trim_start_matches("    if:").trim().to_owned()];
        // Continuation lines are indented deeper than the 4-space job keys.
        parts.extend(
            lines
                .take_while(|l| l.starts_with("      "))
                .map(|l| l.trim().to_owned()),
        );
        normalized_whitespace(&parts.join(" "))
            .trim_start_matches(">- ")
            .to_owned()
    }

    /// The `if` a job must carry so it skips on a closed PR, and whether the job
    /// is a matrix lane (and so must also read its matrix through `MATRIX_EXPR`).
    struct PinnedIf {
        job: &'static str,
        condition: String,
        matrix_lane: bool,
    }

    /// How every matrix lane must read its matrix: the placeholder only when
    /// `changes` was skipped (a closed PR), the real output otherwise.
    const MATRIX_EXPR: &str = "fromJSON(needs.changes.result == 'skipped' && '[\"current\"]' \
                                || needs.changes.outputs.sdk_version_matrix)";

    #[test]
    fn closing_a_pr_supersedes_its_self_hosted_runs() {
        // A merged or closed PR's queued GPU run is dead work that still takes a
        // runner. `closed` is not a default `pull_request` activity type, so it
        // must be listed; the run it starts joins the PR's group (same key as the
        // opened/synchronize runs) and so cancels the earlier one. It must run
        // nothing but the no-op job: `changes` skips, and with it every lane.
        // Every assertion reads one job's comment-free block, so prose or another
        // job cannot satisfy it.
        let sh = read_workflow("e2e-selfhosted.yml");
        let on = normalized_whitespace(&yaml_without_comments(&top_level_block(&sh, "on")));
        assert!(
            on.contains("types: [opened, synchronize, reopened, closed]"),
            "pull_request must list `closed` next to the default types, got `{on}`"
        );

        let changes = uncommented_job_block(&sh, "changes");
        assert_eq!(
            job_level_if(&changes),
            "github.event_name != 'pull_request' || github.event.action != 'closed'",
            "the `changes` job must skip on `closed`, or every GPU lane would run for a closed PR"
        );

        let closed = uncommented_job_block(&sh, "pr-closed");
        assert_eq!(
            job_level_if(&closed),
            "github.event_name == 'pull_request' && github.event.action == 'closed'",
            "`pr-closed` must run on `closed` and on nothing else"
        );
        assert!(
            closed.contains("    runs-on: ubuntu-24.04\n"),
            "`pr-closed` must run on a GitHub-hosted runner, never queue for a GPU:\n{closed}"
        );
        assert!(
            closed.contains("    permissions: {}\n"),
            "`pr-closed` must hold no token permissions:\n{closed}"
        );
        for forbidden in ["uses:", "needs:", "secrets", "checkout"] {
            assert!(
                !closed.contains(forbidden),
                "`pr-closed` is a no-op and must not contain `{forbidden}`:\n{closed}"
            );
        }

        // Every other job must skip when `changes` skips. Each `if` is pinned in
        // full, not by prefix: an `||` arm appended to a lane's condition (as
        // `&&` binds tighter than `||`) would make it true whatever `changes`
        // did, while a prefix check still passed. A new job has no entry here
        // and fails until it is added, which is the point: someone must decide
        // how it behaves on `closed`.
        // `extra` gates the whole lane; `inner` sits in the non-dispatch branch,
        // where a lane that skips `pull_request` keeps the exclusion (see
        // `the_queue_lane_is_skipped_in_the_merge_queue`).
        let lane_if = |extra: &str, inner: &str, platform: &str| {
            format!(
                "always() && needs.changes.result == 'success' && {extra}\
                 ( (github.event_name != 'workflow_dispatch' && {inner}\
                 needs.changes.outputs.serve == 'true') \
                 || (github.event_name == 'workflow_dispatch' \
                 && (inputs.platform == 'all' || inputs.platform == '{platform}')) )"
            )
        };
        let lane = |job, extra: &str, platform: &str| PinnedIf {
            job,
            condition: lane_if(extra, "", platform),
            matrix_lane: true,
        };
        // Strix Ubuntu is off `pull_request` and `merge_group`.
        let off_pr_lane = |job, platform: &str| PinnedIf {
            job,
            condition: lane_if(
                "",
                "github.event_name != 'pull_request' \
                 && github.event_name != 'merge_group' && ",
                platform,
            ),
            matrix_lane: true,
        };
        let expected = vec![
            // The Instinct queue lane: a `pull_request` from this repository (never
            // on `closed`, which skips `changes` and so it), a push to a branch,
            // or a dispatch from a branch that selects it; never merge_group.
            PinnedIf {
                job: "e2e-gpu-queue",
                condition: "needs.changes.result == 'success' \
                            && needs.changes.outputs.serve == 'true' \
                            && github.actor != 'dependabot[bot]' \
                            && ( (github.event_name == 'pull_request' \
                            && github.event.action != 'closed' \
                            && github.event.pull_request.head.repo.full_name \
                            == github.repository) \
                            || (github.event_name == 'push' \
                            && github.ref_type == 'branch') \
                            || (github.event_name == 'workflow_dispatch' \
                            && github.ref_type == 'branch' \
                            && (inputs.platform == 'all' \
                            || inputs.platform == 'instinct-queue')) )"
                    .to_owned(),
                matrix_lane: false,
            },
            off_pr_lane("e2e-gpu-strix-ubuntu", "strix-ubuntu"),
            lane("e2e-gpu-strix-windows", "", "strix-windows"),
            lane("e2e-wsl", "", "strix-wsl"),
            // Skips because the `serve` output of a skipped `changes` is empty.
            PinnedIf {
                job: "e2e-report",
                condition: "always() && (needs.changes.outputs.serve == 'true' \
                            || github.event_name == 'workflow_dispatch')"
                    .to_owned(),
                matrix_lane: false,
            },
        ];
        let ids = job_ids(&sh);
        for id in ids
            .iter()
            .filter(|id| !["changes", "pr-closed"].contains(&id.as_str()))
        {
            let pinned = expected
                .iter()
                .find(|pinned| pinned.job == id)
                .unwrap_or_else(|| {
                    panic!(
                        "job `{id}` has no pinned `if`: add it, deciding how it behaves on `closed`"
                    )
                });
            let block = uncommented_job_block(&sh, id);
            assert_eq!(
                job_level_if(&block),
                pinned.condition,
                "job `{id}` must skip when `changes` is skipped (a closed PR)"
            );
            // Only a job pinned as a matrix lane reads the matrix, so a future
            // non-matrix helper is not forced to carry it.
            if pinned.matrix_lane {
                // `changes` is skipped on `closed`, so its matrix output is empty.
                // The placeholder applies only then (`&&` yields the string when
                // the result is `skipped`, else `false`, so `||` falls through to
                // the output): a missing output after `changes` succeeded still
                // makes `fromJSON('')` fail instead of quietly running `current`.
                assert!(
                    block.contains(MATRIX_EXPR),
                    "lane `{id}` must read its matrix as `{MATRIX_EXPR}`:\n{block}"
                );
                assert_eq!(
                    block.matches("sdk_version_matrix").count(),
                    1,
                    "lane `{id}` must read `sdk_version_matrix` only through that guarded \
                     expression:\n{block}"
                );
            }
        }
        for pinned in &expected {
            assert!(
                ids.iter().any(|id| id == pinned.job),
                "pinned job `{}` is gone",
                pinned.job
            );
        }
    }

    #[test]
    fn the_queue_lane_is_skipped_in_the_merge_queue() {
        // The Instinct queue check is not required for merging, so a merge_group
        // run's job is never waited for and, behind the queue's limited lanes,
        // outlives the PR it was queued for. The other lanes are unaffected.
        let sh = read_workflow("e2e-selfhosted.yml");
        // The sibling lanes' "keep running in the queue" check below is vacuous
        // if the workflow stops triggering on merge_group at all.
        let triggers = normalized_whitespace(
            &top_level_block(&sh, "on")
                .lines()
                .map(strip_comment)
                .collect::<Vec<_>>()
                .join("\n"),
        );
        assert!(
            triggers.contains("merge_group: branches: [main] types: [checks_requested]"),
            "e2e-selfhosted.yml must still trigger on merge_group (checks_requested on main) \
             so the lanes that stay in the merge queue actually run (got `{triggers}`)"
        );
        let gate = |job: &str| {
            let block = job_block(&sh, job);
            let start = block
                .find("    if: >-\n")
                .unwrap_or_else(|| panic!("`{job}` has a folded `if:` gate"));
            block[start..]
                .lines()
                .skip(1)
                .take_while(|line| indent_of(line) > 4)
                .collect::<Vec<_>>()
                .join(" ")
        };
        // Whichever events the queue lane names, merge_group is not one of them,
        // and an `if` that names none of them would run on it.
        let queue_gate = normalized_whitespace(&gate("e2e-gpu-queue"));
        assert!(
            queue_gate.contains("github.event_name == 'pull_request'")
                && queue_gate.contains("github.event_name == 'push'")
                && queue_gate.contains("github.event_name == 'workflow_dispatch'")
                && !queue_gate.contains("merge_group"),
            "e2e-gpu-queue must run only on the events it names, never merge_group: {queue_gate}"
        );
        assert!(
            !job_block(&sh, "e2e-gpu-queue").contains("E2E_MERGE_QUEUE"),
            "the queue lane never runs in the merge queue, so it must not opt into @merge-queue \
             scenarios"
        );
        for job in ["e2e-gpu-strix-windows", "e2e-wsl"] {
            // Only the dispatch split may look at the event: any other event
            // condition could silently keep the lane out of the merge queue.
            let gate = normalized_whitespace(&gate(job));
            assert!(
                !gate.contains("merge_group") && !gate.contains("'pull_request'"),
                "`{job}` must keep running in the merge queue (gate: `{gate}`)"
            );
            // And its job-level `E2E_MERGE_QUEUE` env must opt into the
            // @merge-queue scenarios for merge_group only.
            assert_eq!(
                job_mapping(job_block(&sh, job), "env")
                    .get("E2E_MERGE_QUEUE")
                    .map(String::as_str),
                Some("${{ github.event_name == 'merge_group' && '1' || '' }}"),
                "`{job}` must set E2E_MERGE_QUEUE for merge_group events only"
            );
        }
        // A pull request runs one Linux node (the Instinct queue lane) and one Windows
        // pool (the Strix Halo pool). Strix Ubuntu is off pull_request AND merge_group (35%
        // of its merge-queue jobs hit the 45 min cap; the check is not required
        // and the queue does not wait for it) but still runs on push and dispatch.
        // Pin the WHOLE gate, not a substring: the event exclusions must sit in the
        // non-dispatch branch (so a dispatch can still select the lane) and nothing
        // else about the event may be named, so a gate that dropped push some other
        // way fails too.
        let (job, platform) = ("e2e-gpu-strix-ubuntu", "strix-ubuntu");
        let expected = format!(
            "always() && needs.changes.result == 'success' && ( \
             (github.event_name != 'workflow_dispatch' \
             && github.event_name != 'pull_request' \
             && github.event_name != 'merge_group' \
             && needs.changes.outputs.serve == 'true') \
             || (github.event_name == 'workflow_dispatch' \
             && (inputs.platform == 'all' || inputs.platform == '{platform}')) )"
        );
        assert_eq!(
            normalized_whitespace(&gate(job)),
            normalized_whitespace(&expected),
            "`{job}` has the wrong event gate (pull_request and merge_group excluded in \
             the non-dispatch branch only)"
        );
        assert!(
            !job_block(&sh, job).contains("E2E_MERGE_QUEUE"),
            "{job} never runs in the merge queue, so it must not opt into @merge-queue scenarios"
        );
    }

    /// The nightly Strix Ubuntu lane moved from a static host (HOME, CARGO_HOME,
    /// RUSTUP_HOME, TMPDIR and PIP_CACHE_DIR pointed at `/home/ubuntu/actions-runner`)
    /// to the DevLab Dispatch pool. A pool host has none of those paths, so the job
    /// must not name the static tree, must not read one of those four variables it
    /// does not set (an unset variable is empty, not defaulted), and may read
    /// `$HOME` only for the Rust bootstrap under `$HOME/.cargo/bin`. This is a
    /// textual guard over the job's non-comment lines, not proof the job runs.
    #[test]
    fn nightly_strix_ubuntu_job_holds_no_static_host_paths() {
        let nightly = read_workflow("nightly.yml");
        let block = job_block(&nightly, "e2e-gpu-nightly-strix");
        let env = job_mapping(block, "env");
        let uncommented: String = block
            .lines()
            .filter(|line| !line.trim_start().starts_with('#'))
            .collect::<Vec<_>>()
            .join("\n");
        assert!(
            !uncommented.contains("actions-runner"),
            "the pool host has no /home/ubuntu/actions-runner tree"
        );
        // Whole-word match, so a future `HF_TMPDIR` is not read as `TMPDIR`.
        let is_word = |c: char| c.is_ascii_alphanumeric() || c == '_';
        for var in ["CARGO_HOME", "RUSTUP_HOME", "TMPDIR", "PIP_CACHE_DIR"] {
            let read = uncommented.match_indices(var).any(|(index, _)| {
                let before = uncommented[..index].chars().next_back();
                let after = uncommented[index + var.len()..].chars().next();
                !before.is_some_and(is_word) && !after.is_some_and(is_word)
            });
            assert!(
                env.contains_key(var) || !read,
                "e2e-gpu-nightly-strix reads {var} but no longer sets it"
            );
        }
        for (index, _) in uncommented
            .match_indices("$HOME")
            .chain(uncommented.match_indices("${HOME"))
        {
            let rest = &uncommented[index..];
            assert!(
                rest.starts_with("$HOME/.cargo/bin"),
                "e2e-gpu-nightly-strix reads $HOME outside the Rust bootstrap, which a pool \
                 host does not provision: `{}`",
                rest.lines().next().unwrap_or_default().trim()
            );
        }
    }

    #[test]
    fn concurrency_group_extractor_reads_folded_value() {
        let yaml = "\
name: X

concurrency:
  # a comment mentioning github.workflow that must NOT count
  group: >-
    ${{ github.workflow }}-${{ github.ref }}-${{
      github.event_name == 'workflow_dispatch' && github.run_id || 'shared' }}
  cancel-in-progress: true

permissions:
  contents: read
";
        let g = concurrency_group(yaml);
        assert!(g.contains("github.workflow"));
        assert!(g.contains("github.run_id"));
        // Must stop at the next key, not swallow permissions.
        assert!(!g.contains("permissions"));
    }

    #[test]
    fn job_mapping_extractor_ignores_nested_step_env() {
        let block = "    env:\n      TOP_LEVEL: \"expected\"\n    steps:\n      - name: nested\n        env:\n          E2E_MERGE_QUEUE: wrong\n";
        let env = job_mapping(block, "env");
        assert_eq!(env.get("TOP_LEVEL").map(String::as_str), Some("expected"));
        assert!(!env.contains_key("E2E_MERGE_QUEUE"));
    }

    #[test]
    fn job_mapping_extractor_ignores_blank_and_full_line_comments() {
        let block = "    env:\n      BEFORE: one\n\n# a YAML comment may be less indented than the mapping\n      # or aligned with its entries\n      AFTER: two\n    steps:\n";
        let env = job_mapping(block, "env");
        assert_eq!(env.get("BEFORE").map(String::as_str), Some("one"));
        assert_eq!(env.get("AFTER").map(String::as_str), Some("two"));
    }

    #[test]
    #[should_panic(expected = "mapping entry has a scalar value")]
    fn job_mapping_extractor_rejects_malformed_non_comment_rows() {
        let block = "    env:\n      VALID: one\n      MALFORMED\n    steps:\n";
        let _ = job_mapping(block, "env");
    }

    /// The E2E-owned roots declared in `scripts/reclaim-gpu.sh`.
    ///
    /// Parsed rather than duplicated: a copy here would drift the same way the
    /// PowerShell mirrors can, which is the defect this test exists to prevent.
    fn reclaim_script_roots() -> Vec<String> {
        let p = repo_root().join("scripts/reclaim-gpu.sh");
        let text = std::fs::read_to_string(&p)
            .unwrap_or_else(|e| panic!("reading {}: {e}", p.display()))
            .replace("\r\n", "\n");
        parse_e2e_roots(&text, &p.display().to_string())
    }

    /// The parsing half of [`reclaim_script_roots`], split out so every spelling
    /// it must cope with is a standing test rather than a mutation somebody has
    /// to remember to run by hand against the tracked script.
    ///
    /// That split is the point. The previous version of this parser could only
    /// be exercised by editing `scripts/reclaim-gpu.sh` itself, so three legal
    /// spellings of the same array reached review unnoticed — and the failure
    /// they produced blamed the PowerShell mirrors, advising a maintainer to
    /// delete a real root from Windows.
    fn parse_e2e_roots(text: &str, origin: &str) -> Vec<String> {
        // Comments come off BEFORE anything is located — before the array's
        // START as well as its closing `)`. Two distinct mis-parses, one fix:
        //
        //   - an inline comment containing a `)` — `'/tmp/rocm-e2e'  # see docs
        //     (section 3)` — closes the array at that paren, so every root below
        //     it vanishes from the parse. The test then fails in the
        //     mirror->script direction naming a root that is plainly still in
        //     the script, and a maintainer who follows that message deletes a
        //     real root from both PowerShell mirrors. Measured: that spelling
        //     made this test demand the deletion of `e2e-prewarm`, the root this
        //     whole change exists to add.
        //   - a comment ABOVE the array that merely quotes the literal text
        //     `E2E_ROOTS=(` would otherwise anchor the search inside that
        //     sentence rather than at the declaration. This file already quotes
        //     bash array syntax in prose (`E2E_ROOTS+=(` appears in a comment),
        //     so that is a spelling a future header edit can reach.
        let decommented = text
            .lines()
            .map(|l| {
                if l.trim_start().starts_with('#') {
                    ""
                } else {
                    strip_comment(l)
                }
            })
            .collect::<Vec<_>>()
            .join("\n");
        let body = decommented
            .split_once("E2E_ROOTS=(")
            .unwrap_or_else(|| panic!("{origin} must declare E2E_ROOTS=("))
            .1
            .split_once(')')
            .unwrap_or_else(|| panic!("{origin} has an unterminated E2E_ROOTS array"))
            .0;

        // Every non-empty line inside the array must parse into exactly one
        // root. This is the load-bearing half: without it an unrecognised
        // spelling is silently DROPPED, and a dropped root is indistinguishable
        // from mirror drift downstream — so the failure arrives as a confident
        // wrong remedy rather than as "this parser did not understand the
        // array". A checker that converts a formatting change into advice that
        // removes Windows coverage is worse than no checker on that axis.
        //
        // Deliberately NOT tokenised on whitespace: that would silently split a
        // future root containing a space into two bogus roots, which is this
        // same defect class in a new place.
        let mut roots: Vec<String> = Vec::new();
        for line in body.lines() {
            let line = line.trim();
            if line.is_empty() {
                continue;
            }
            // Both bash quotings are accepted. A quoted root can never contain
            // its OWN delimiter, so requiring that is what rejects the whole
            // array folded onto one line — `E2E_ROOTS=('a' 'b')` parses as the
            // single bogus root `a' 'b` under a prefix/suffix strip alone, and
            // then fails script->mirror naming a root nobody wrote.
            let parsed = ['\'', '"'].into_iter().find_map(|q| {
                line.strip_prefix(q)
                    .and_then(|l| l.strip_suffix(q))
                    .filter(|inner| !inner.contains(q))
            });
            let Some(root) = parsed else {
                // `strip_comment` splits on a literal " #" with no quote
                // awareness, so a root whose VALUE contains that sequence —
                // `'/tmp/e2e root #2'`, which bash itself accepts, since `#` is
                // inert inside single quotes — arrives here already truncated
                // and unterminated. Named in the message rather than fixed:
                // this lands as a loud false failure, never a silent miss, and
                // making the shared helper quote-aware for a spelling no root
                // uses would be untested code on a path every other caller
                // depends on.
                panic!(
                    "{origin}: E2E_ROOTS line `{line}` is not a single quoted root. This \
                     test's parser did not understand it — that is NOT drift against the \
                     PowerShell mirrors, so do not remove anything from them. Restore one \
                     quoted root per line, or teach this parser the new spelling. Note the \
                     line is shown after comment-stripping, so a root whose value contains \
                     \" #\" appears truncated here (EAI-8751)"
                );
            };
            roots.push(root.to_owned());
        }
        assert!(
            !roots.is_empty(),
            "{origin} declared no E2E_ROOTS entries — the parser or the array shape changed"
        );
        roots
    }

    /// An `E2E_ROOTS` array spelled the way the script spells it today, with
    /// enough surrounding file to exercise the comment handling.
    #[cfg(test)]
    fn roots_fixture(body: &str) -> String {
        format!(
            "#!/usr/bin/env bash\n# a header comment\nset -euo pipefail\nE2E_ROOTS=(\n{body})\nENGINE_MARKERS=(\n  'llama-server'\n)\n"
        )
    }

    /// Every spelling this parser must cope with, as a test rather than as a
    /// mutation of the tracked script. Each of these was found by editing
    /// `scripts/reclaim-gpu.sh` by hand during review; none of them could fail
    /// CI afterwards, which is the gap this closes.
    #[test]
    fn e2e_roots_parser_accepts_legal_respellings_of_the_same_array() {
        let canonical = vec!["/tmp/rocm-e2e".to_owned(), "e2e-shared".to_owned()];

        // As written today.
        assert_eq!(
            parse_e2e_roots(
                &roots_fixture("  '/tmp/rocm-e2e'\n  'e2e-shared'\n"),
                "fixture"
            ),
            canonical
        );

        // An inline comment containing a `)`. This closed the array early and
        // made the test demand the deletion of a real root from Windows.
        assert_eq!(
            parse_e2e_roots(
                &roots_fixture("  '/tmp/rocm-e2e'  # see docs (section 3)\n  'e2e-shared'\n"),
                "fixture"
            ),
            canonical
        );

        // Double quotes, and a mix of both. Silently dropped the entry before.
        assert_eq!(
            parse_e2e_roots(
                &roots_fixture("  \"/tmp/rocm-e2e\"\n  'e2e-shared'\n"),
                "fixture"
            ),
            canonical
        );

        // A full-line comment inside the array, indented or at column 0, and a
        // blank line. All three are skipped rather than failing completeness.
        assert_eq!(
            parse_e2e_roots(
                &roots_fixture("  '/tmp/rocm-e2e'\n# flush left\n  # indented\n\n  'e2e-shared'\n"),
                "fixture"
            ),
            canonical
        );

        // A comment ABOVE the array quoting the declaration's own text. The
        // anchor must find the declaration, not the sentence about it.
        let text = "#!/usr/bin/env bash\n# see how E2E_ROOTS=( is declared below\nE2E_ROOTS=(\n  '/tmp/rocm-e2e'\n  'e2e-shared'\n)\n";
        assert_eq!(parse_e2e_roots(text, "fixture"), canonical);

        // A root containing a space is preserved whole, which is what rules out
        // tokenising the body on whitespace.
        assert_eq!(
            parse_e2e_roots(&roots_fixture("  '/tmp/rocm e2e'\n"), "fixture"),
            vec!["/tmp/rocm e2e".to_owned()]
        );
    }

    /// The other half: spellings the parser must REJECT, and reject as its own
    /// misunderstanding rather than as drift against the PowerShell mirrors —
    /// because the mirror-drift message tells a maintainer to delete a root
    /// from Windows, and following it on a false positive is what makes this
    /// worse than having no checker.
    #[test]
    fn e2e_roots_parser_rejects_unparsable_lines_without_blaming_the_mirrors() {
        for (label, body) in [
            (
                "array folded onto one line",
                "  '/tmp/rocm-e2e' 'e2e-shared'\n",
            ),
            ("unquoted entry", "  e2e-shared\n"),
            ("unterminated quote", "  '/tmp/rocm-e2e\n"),
            // `strip_comment` is not quote-aware, so this arrives truncated.
            // Rejected loudly, never silently dropped.
            ("value containing \" #\"", "  '/tmp/rocm e2e #2'\n"),
        ] {
            let text = roots_fixture(body);
            let err = std::panic::catch_unwind(|| parse_e2e_roots(&text, "fixture"))
                .expect_err(&format!("{label} must not parse"));
            let msg = err
                .downcast_ref::<String>()
                .map(String::as_str)
                .or_else(|| err.downcast_ref::<&str>().copied())
                .unwrap_or("");
            assert!(
                msg.contains("did not understand"),
                "{label} failed with the wrong message — it must not read as mirror drift: {msg}"
            );
            assert!(
                msg.contains("do not remove anything from them"),
                "{label} must tell the reader NOT to edit the mirrors: {msg}"
            );
        }
    }

    /// An empty array is a parser/shape change, not zero roots — and must not
    /// sail through as "no roots declared, nothing to compare".
    #[test]
    fn e2e_roots_parser_rejects_an_empty_array() {
        let err = std::panic::catch_unwind(|| parse_e2e_roots(&roots_fixture(""), "fixture"))
            .expect_err("an empty E2E_ROOTS must not parse as success");
        let msg = err
            .downcast_ref::<String>()
            .map(String::as_str)
            .or_else(|| err.downcast_ref::<&str>().copied())
            .unwrap_or("");
        assert!(msg.contains("declared no E2E_ROOTS entries"), "got: {msg}");
    }

    /// The root half of each PowerShell reclaim: the FIRST `-match '…'`
    /// alternation on the `Where-Object` line.
    ///
    /// This cannot tell the reclaim's own matcher from any other
    /// `Where-Object … -match` line. Each of these workflows has exactly one
    /// today, so every alternation returned IS a reclaim matcher; add a second,
    /// unrelated one and the caller's assertions would be applied to it too.
    ///
    /// Extracted rather than substring-matched against the whole file for the
    /// reason this module's header gives: every root ALSO appears in these
    /// workflows as an env var and in prose, so a `text.contains(root)` check
    /// passes even when the alternation itself has lost that root. Confirmed by
    /// mutation — deleting `e2e-prewarm` from the alternation left the
    /// whole-file form of this test green.
    fn powershell_reclaim_root_alternations(text: &str) -> Vec<String> {
        text.lines()
            .filter(|l| l.contains("Where-Object") && l.contains("-match"))
            .map(|l| {
                let after = l.split_once("-match").expect("filtered on -match").1;
                let body = after
                    .split_once('\'')
                    .unwrap_or_else(|| panic!("no opening quote in matcher line: {l}"))
                    .1;
                body.split_once('\'')
                    .unwrap_or_else(|| panic!("unterminated matcher literal: {l}"))
                    .0
                    .to_owned()
            })
            .collect()
    }

    /// EAI-8751: native Windows has no bash, so the two PowerShell reclaim steps
    /// restate the bash rule instead of sharing it. Nothing else in CI compares
    /// the two, so a root added to the script — as `e2e-prewarm` was, to fix a
    /// leak that held the card for 16 consecutive jobs — can silently miss the
    /// Windows lanes.
    ///
    /// Only the ROOT half is pinned. The engine half is knowingly divergent on
    /// Windows (EAI-8815), so asserting parity there would fail on a difference
    /// that is recorded rather than accidental.
    #[test]
    fn reclaim_roots_are_mirrored_in_the_powershell_reclaims() {
        let roots = reclaim_script_roots();
        for workflow in ["e2e-selfhosted.yml", "nightly.yml"] {
            let text = read_workflow(workflow);
            assert!(
                text.contains("Get-CimInstance Win32_Process"),
                "{workflow} must keep a PowerShell reclaim step (EAI-8751)"
            );
            let alternations = powershell_reclaim_root_alternations(&text);
            assert!(
                !alternations.is_empty(),
                "{workflow} has a PowerShell reclaim but no parsable `-match` alternation \
                 — the step's shape changed and this guard went blind (EAI-8751)"
            );
            // The scenario root is compared on its portable segment, and that
            // asymmetry is deliberate rather than cosmetic.
            //
            // bash anchors it to an absolute path (`/tmp/rocm-e2e`, plus a
            // TMPDIR-derived form appended at run time) because its roots are
            // matched as unanchored substrings of a whole command line: the
            // bare segment would also match an ARGUMENT naming it, and kill a
            // hand-run serve the script promises to spare. The PowerShell
            // mirrors carry the bare segment and so do have that exposure —
            // pre-existing, and not something this test can fix by failing.
            //
            // That anchoring gap is NOT what EAI-8815 tracks. That ticket is
            // scoped to the engine-marker divergence (`rocm.exe daemon`
            // unmatched; `__engine-serve-http` sitting in the root alternation
            // rather than the engine one), and closing it would leave the
            // substring exposure untouched. The anchoring gap is untracked on
            // the Windows side — said plainly here, so that closing EAI-8815
            // cannot be misread as closing this as well.
            //
            // What it still pins is the part that matters here: that every root
            // the script knows about is named in both mirrors, so a root added
            // to one side cannot silently miss the Windows lanes.
            //
            // CAVEAT: the `/tmp/` prefix below is the only absolute prefix this
            // mapping knows. A future root anchored under any other one — say
            // `/var/tmp/rocm-e2e` — would be compared to the mirrors verbatim,
            // fail against their bare segment, and need this line edited by
            // hand: the manual sync this test exists to remove, reappearing one
            // level up. Named rather than generalised, because there is exactly
            // one anchored root today and a speculative prefix list would be
            // untested code.
            let expected: Vec<&str> = roots
                .iter()
                .map(|r| r.strip_prefix("/tmp/").unwrap_or(r))
                .collect();

            // Pinned at one, which is what lets the exemption below be tracked
            // per WORKFLOW rather than per alternation. Requiring EVERY
            // alternation to name the exempted marker would fail spuriously the
            // moment an unrelated `Where-Object … -match` line appeared — the
            // case `powershell_reclaim_root_alternations` warns it cannot
            // distinguish — but relaxing it to "some alternation" would stop
            // catching a second matcher that copies every root and drops the
            // marker. While there is exactly one, the two readings coincide;
            // this assertion is what keeps that true, and fails loudly with
            // something to decide if a second one is ever added.
            assert_eq!(
                alternations.len(),
                1,
                "{workflow} now has {} PowerShell reclaim matcher alternations; the \
                 divergence-exemption check below assumes exactly one, and must be \
                 re-read per alternation before this count changes (EAI-8751)",
                alternations.len()
            );
            let mut divergence_seen = false;
            for alternation in &alternations {
                let present: Vec<&str> = alternation.split('|').collect();

                // Script -> mirror: a root added to the script must reach Windows.
                for needle in &expected {
                    assert!(
                        present.contains(needle),
                        "{workflow}'s PowerShell reclaim matcher `{alternation}` does not name \
                         the E2E root `{needle}` declared in scripts/reclaim-gpu.sh (EAI-8751)"
                    );
                }

                // Mirror -> script: and a root REMOVED from the script must not be
                // left behind here. Without this direction the guard is one-way,
                // which is how the lists drifted in the first place.
                for token in &present {
                    // Known divergence, not drift: `__engine-serve-http` is an
                    // ENGINE marker that sits in this root alternation, so on
                    // Windows it over-matches. Tracked in EAI-8815 — when that is
                    // fixed, delete this arm and the assertion below will hold.
                    if *token == "__engine-serve-http" {
                        divergence_seen = true;
                        continue;
                    }
                    assert!(
                        expected.contains(token),
                        "{workflow}'s PowerShell reclaim matcher `{alternation}` names `{token}`, \
                         which is not an E2E root in scripts/reclaim-gpu.sh — remove it here too, \
                         or add it there (EAI-8751)"
                    );
                }
            }

            // An exemption nothing asserts is an exemption that rots: once
            // EAI-8815 moves `__engine-serve-http` out of the root alternation,
            // the arm above stops firing and would sit here forever as dead
            // code exempting nothing. Fail instead, so the fix is told to
            // finish the job.
            assert!(
                divergence_seen,
                "no PowerShell reclaim matcher in {workflow} names `__engine-serve-http`, so the \
                 EAI-8815 divergence looks fixed — delete the exemption arm in this test, which \
                 is now dead code (EAI-8751)"
            );
        }
    }

    /// Every `shell: pwsh` step in `text` as `(name, step block)`.
    ///
    /// The step is found from its `shell: pwsh` line: that line itself when
    /// `shell:` is the step's first key (`- shell: pwsh`), and otherwise by
    /// walking up to the nearest `- ` item shallower than it, so the key order
    /// inside the step does not matter.
    fn pwsh_steps(text: &str) -> Vec<(String, String)> {
        let lines: Vec<&str> = text.lines().collect();
        let mut steps = Vec::new();
        for (at, line) in lines.iter().enumerate() {
            let code = strip_comment(line).trim();
            let (key, is_item) = match code.strip_prefix("- ") {
                Some(rest) => (rest.trim_start(), true),
                None => (code, false),
            };
            if key
                .strip_prefix("shell:")
                .is_none_or(|shell| strip_quotes(shell.trim()) != "pwsh")
            {
                continue;
            }
            let shell_indent = indent_of(line);
            let start = if is_item {
                Some(at)
            } else {
                (0..at).rev().find(|&i| {
                    indent_of(lines[i]) < shell_indent && lines[i].trim_start().starts_with("- ")
                })
            };
            let Some(start) = start else {
                continue;
            };
            let step = step_block(&lines, start);
            steps.push((step_name(&step), step));
        }
        steps
    }

    /// PowerShell words that open a statement but are not a program to run.
    ///
    /// Every entry is a keyword to pwsh's own tokenizer
    /// (`TokenTraits::HasTrait(kind, TokenFlags::Keyword)`), so none can name
    /// a program at the start of a statement.
    const PWSH_KEYWORDS: [&str; 22] = [
        "if", "elseif", "else", "foreach", "for", "while", "do", "switch", "function", "try",
        "catch", "finally", "throw", "exit", "return", "break", "continue", "begin", "process",
        "end", "param", "trap",
    ];

    /// Whether a trimmed, comment-free pwsh statement runs an external
    /// program: `python …`, `cargo …`, `gh …`, `.\tool.exe`, `& $exe …`.
    ///
    /// Deliberately rough, and erring towards "native": assignments and
    /// variables (`$x = …`), keywords, braces, string literals piped
    /// somewhere (`"k=v" | Out-File …`) and cmdlets (`Verb-Noun`, which start
    /// upper-case) are not; a lower-case first word that is not a keyword is.
    fn is_native_command_line(line: &str) -> bool {
        let line = line.trim();
        if line.starts_with('&') {
            return true;
        }
        let first = line
            .split(|c: char| c.is_whitespace() || c == '(' || c == '{')
            .next()
            .unwrap_or_default();
        let Some(lead) = first.chars().next() else {
            return false;
        };
        (lead.is_ascii_lowercase() || lead == '.')
            && !PWSH_KEYWORDS.contains(&first.to_ascii_lowercase().as_str())
    }

    /// The statements of a pwsh `run:` script, in order.
    ///
    /// A line is split at its top-level `;`s (see
    /// [`split_top_level_statements`]), so `Write-Output 'ok'; sccache
    /// --start-server` is two statements. A backtick continuation is joined
    /// onto the line it continues. A here-string (`@'`/`@"` … `'@`/`"@`)
    /// stands in as `@'…'@` for the statement it opens, and whatever follows
    /// the closing marker on its line is analysed as the rest of that
    /// statement: `'@ | Out-File x; cargo build` still yields `cargo build`.
    /// Comments and blank lines are dropped.
    fn pwsh_statements(body: &[&str]) -> Vec<String> {
        let mut statements = Vec::new();
        // The logical line built so far: a line plus any continuation and
        // here-string it carries on into.
        let mut pending = String::new();
        let mut here_string_close: Option<&str> = None;
        for raw in body {
            let line = raw.trim();
            if let Some(close) = here_string_close {
                // Only a line that starts with the opener's own closing
                // marker ends a here-string; anything else is its text.
                let Some(rest) = line.strip_prefix(close) else {
                    continue;
                };
                here_string_close = None;
                pending.push('…');
                pending.push_str(close);
                pending.push_str(rest);
            } else {
                if pending.is_empty() && (line.is_empty() || line.starts_with('#')) {
                    continue;
                }
                if !pending.is_empty() {
                    pending.push(' ');
                }
                pending.push_str(line);
            }
            if let Some(continued) = pending.strip_suffix('`') {
                pending = continued.trim_end().to_owned();
                continue;
            }
            if pending.ends_with("@'") {
                here_string_close = Some("'@");
                continue;
            }
            if pending.ends_with("@\"") {
                here_string_close = Some("\"@");
                continue;
            }
            statements.extend(split_top_level_statements(&pending));
            pending.clear();
        }
        statements.extend(split_top_level_statements(&pending));
        statements
    }

    /// One logical pwsh line split at each `;` that ends a statement: those
    /// outside quotes, outside `(…)`/`{…}` (script blocks, hashtables,
    /// subexpressions — `@{ a = 1; b = 2 }` is one statement), not escaped
    /// with a backtick, and before any `#` comment, which is dropped. Each
    /// statement comes back trimmed; empty ones are skipped.
    fn split_top_level_statements(line: &str) -> Vec<String> {
        let mut statements = Vec::new();
        let mut current = String::new();
        let mut depth = 0usize;
        let mut quote: Option<char> = None;
        // A `#` opens a comment only where a token can start.
        let mut at_token_start = true;
        let mut chars = line.chars();
        while let Some(c) = chars.next() {
            match (quote, c) {
                // Inside '…' nothing is special; `''` is two adjacent strings
                // as far as splitting is concerned, which is the same thing.
                (Some('\''), '\'') | (Some('"'), '"') => quote = None,
                (Some('"') | None, '`') => {
                    current.push(c);
                    if let Some(escaped) = chars.next() {
                        current.push(escaped);
                    }
                    at_token_start = false;
                    continue;
                }
                (Some(_), _) => {}
                (None, '\'' | '"') => quote = Some(c),
                (None, '#') if at_token_start => break,
                (None, '(' | '{') => depth += 1,
                (None, ')' | '}') => depth = depth.saturating_sub(1),
                (None, ';') if depth == 0 => {
                    statements.push(std::mem::take(&mut current));
                    at_token_start = true;
                    continue;
                }
                (None, _) => {}
            }
            current.push(c);
            at_token_start = quote.is_none() && (c.is_whitespace() || "({;|".contains(c));
        }
        statements.push(current);
        statements
            .into_iter()
            .map(|statement| statement.trim().to_owned())
            .filter(|statement| !statement.is_empty())
            .collect()
    }

    /// The native-command statements in a pwsh body whose exit status
    /// nothing reads (see [`exit_status_is_read`]).
    fn unchecked_native_commands(body: &[&str]) -> Vec<String> {
        let statements = pwsh_statements(body);
        statements
            .iter()
            .enumerate()
            .filter(|(i, line)| {
                is_native_command_line(line) && !exit_status_is_read(&statements[i + 1..])
            })
            .map(|(_, line)| line.clone())
            .collect()
    }

    /// Whether a native command's exit status is still in `$LASTEXITCODE`
    /// when something reads it, given the statements that follow it.
    ///
    /// The statements are walked in order:
    ///
    /// - one that assigns `$LASTEXITCODE` overwrites the status: unread;
    /// - one that otherwise mentions `$LASTEXITCODE` reads it: read;
    /// - one that [leaves it alone](leaves_last_exit_code_alone) is passed
    ///   over;
    /// - anything else might run another program, or leave the script, before
    ///   the status is read: unread.
    ///
    /// Running off the end is a read: GitHub's pwsh wrapper appends
    /// `if ((Test-Path -LiteralPath variable:\LASTEXITCODE)) { exit $LASTEXITCODE }`,
    /// so the step itself exits with the status.
    fn exit_status_is_read(after: &[String]) -> bool {
        for statement in after {
            if assigns_last_exit_code(statement) {
                return false;
            }
            if reads_last_exit_code(statement) {
                return true;
            }
            if !leaves_last_exit_code_alone(statement) {
                return false;
            }
        }
        true
    }

    /// Whether a pwsh statement assigns `$LASTEXITCODE` (`= 0`, `+= 1`, with
    /// or without a `global:`/`script:`/`local:` scope), so the status it
    /// held is gone.
    fn assigns_last_exit_code(statement: &str) -> bool {
        let lower = statement.trim().to_ascii_lowercase();
        let Some(variable) = lower.strip_prefix('$') else {
            return false;
        };
        let variable = ["global:", "script:", "local:"]
            .iter()
            .find_map(|scope| variable.strip_prefix(scope))
            .unwrap_or(variable);
        variable.strip_prefix("lastexitcode").is_some_and(|rest| {
            let rest = rest.trim_start();
            ["=", "+=", "-=", "*=", "/=", "%=", "??="]
                .iter()
                .any(|operator| rest.starts_with(operator))
        })
    }

    /// Cmdlets that only write output, a stream or a file: none of them runs
    /// a program or sets `$LASTEXITCODE`.
    const PWSH_INERT_CMDLETS: [&str; 11] = [
        "Write-Output",
        "Write-Host",
        "Write-Information",
        "Write-Verbose",
        "Write-Debug",
        "Write-Warning",
        "Out-File",
        "Out-Null",
        "Out-Host",
        "Add-Content",
        "Set-Content",
    ];

    /// Whether a pwsh statement can neither run a program nor touch
    /// `$LASTEXITCODE`, so a native command's status survives it.
    ///
    /// Deliberately narrow, and erring towards "might": every quote in the
    /// statement closes, and outside single quotes, which are literal, it
    /// has no `(` (a subexpression
    /// `$(…)` or a `(…)` argument runs a command, even inside double quotes),
    /// no `{` (a script block), no `&` (the call operator, `&&`) and no
    /// expanding `@"` here-string. What is left is a pipeline whose first
    /// element is a value — a variable, a string or a number — or an
    /// assignment of one, or one of [`PWSH_INERT_CMDLETS`], and whose every
    /// later element is one of those cmdlets. Anything else, a keyword
    /// (`exit`, a loop's closing `}`) or a function call included, is not.
    fn leaves_last_exit_code_alone(statement: &str) -> bool {
        let Some(code) = without_single_quoted_text(statement) else {
            return false;
        };
        if code.contains(['(', '{', '&']) || code.contains("@\"") {
            return false;
        }
        code.split('|').enumerate().all(|(at, element)| {
            let element = element.trim();
            let first = element.split_whitespace().next().unwrap_or_default();
            PWSH_INERT_CMDLETS
                .iter()
                .any(|cmdlet| cmdlet.eq_ignore_ascii_case(first))
                || (at == 0 && is_value_or_assignment(element))
        })
    }

    /// Whether a pipeline element is a plain value (`$x`, `"text"`, `'text'`,
    /// `42`, a literal here-string) or `$name = …` of one, with a target other
    /// than `$LASTEXITCODE`. A `+=`-style operator counts as `=`.
    fn is_value_or_assignment(element: &str) -> bool {
        let value = match element.split_once('=') {
            Some((target, value)) if element.starts_with('$') => {
                let target = target
                    .trim_end()
                    .trim_end_matches(['+', '-', '*', '/', '%', '?'])
                    .trim_end();
                let name = target.trim_start_matches('$');
                if name.is_empty()
                    || !name
                        .chars()
                        .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == ':')
                    || assigns_last_exit_code(element)
                {
                    return false;
                }
                // `$a = $b = cargo …` chains: the value must pass in turn.
                return is_value_or_assignment(value.trim());
            }
            _ => element,
        };
        value.starts_with(['$', '"', '\''])
            || value.starts_with("@'")
            || value.starts_with(|c: char| c.is_ascii_digit())
    }

    /// `statement` with the text inside its single-quoted strings removed:
    /// that text is literal, so nothing in it can run. Double-quoted strings
    /// are kept whole, since `$(…)` inside one does run, and a `'` inside one
    /// is just a character.
    ///
    /// `None` when a quote is still open at the end: what it hides cannot be
    /// told from literal text, so the caller must assume the worst. A stray
    /// `'@ | git …` would otherwise reduce to a lone `'`, a plain value.
    fn without_single_quoted_text(statement: &str) -> Option<String> {
        let mut kept = String::new();
        let mut quote: Option<char> = None;
        let mut chars = statement.chars();
        while let Some(c) = chars.next() {
            match (quote, c) {
                (Some('\''), '\'') | (Some('"'), '"') => {
                    quote = None;
                    kept.push(c);
                }
                (Some('\''), _) => {}
                (_, '`') => {
                    kept.push(c);
                    if let Some(escaped) = chars.next() {
                        kept.push(escaped);
                    }
                }
                (None, '\'' | '"') => {
                    quote = Some(c);
                    kept.push(c);
                }
                _ => kept.push(c),
            }
        }
        quote.is_none().then_some(kept)
    }

    /// Whether a pwsh statement mentions `$LASTEXITCODE`. PowerShell variable
    /// names are case-insensitive, so `$LastExitCode` and `$lastexitcode` are
    /// the same variable and count just the same.
    ///
    /// Only a mention outside single quotes counts (`'$LASTEXITCODE'` is
    /// literal text), and only of the whole name (`$LASTEXITCODEX` is another
    /// variable). A statement with a quote left open reads nothing.
    fn reads_last_exit_code(statement: &str) -> bool {
        let Some(code) = without_single_quoted_text(statement) else {
            return false;
        };
        let code = code.to_ascii_lowercase();
        code.match_indices("$lastexitcode").any(|(at, name)| {
            !code[at + name.len()..].starts_with(|c: char| c.is_ascii_alphanumeric() || c == '_')
        })
    }

    /// [`unchecked_native_commands`] over a pwsh step's script: its
    /// block-scalar `run:` (`|`, `|-`, `>`, `>-`, …, folded as YAML folds it),
    /// or its one-line `run:` value, which can chain statements with `;` just
    /// the same.
    fn unchecked_native_commands_in_step(step: &str) -> Vec<String> {
        match run_script(step) {
            Some(script) => {
                unchecked_native_commands(&script.iter().map(String::as_str).collect::<Vec<_>>())
            }
            None => unchecked_native_commands(&[step_key(step, "run").as_str()]),
        }
    }

    /// pwsh steps allowed to run a native command whose status is unread,
    /// keyed by `(workflow, step name)`, each with the reason it is safe.
    const PWSH_UNCHECKED_NATIVE_ALLOWED: [(&str, &str, &str); 3] = [
        (
            "ci.yml",
            "Probe sccache cache backend",
            "the probe decides for itself and ends in `exit 0`; the one unread \
             status is a best-effort `sccache --stop-server` cleanup",
        ),
        (
            "nightly.yml",
            "Package Windows bundle",
            "a failed `cargo xtask package` leaves no zip or signature, so the \
             `Copy-Item`/`throw` on its outputs stops the step under the runner's \
             `$ErrorActionPreference = 'stop'`",
        ),
        (
            "release.yml",
            "Package Windows bundle",
            "a failed `cargo xtask package` leaves no zip or signature, so the \
             `Copy-Item`/`throw` on its outputs stops the step under the runner's \
             `$ErrorActionPreference = 'stop'`",
        ),
    ];

    /// GitHub runs a `shell: pwsh` body with `$ErrorActionPreference = 'stop'`
    /// and then `exit $LASTEXITCODE`. A failing *cmdlet* stops the step, but a
    /// failing *native command* does not: the script carries on, and only the
    /// last native command's status decides the step. So in
    ///
    /// ```text
    /// python a.py --self-test   # exits 1
    /// python b.py --self-test   # exits 0
    /// ```
    ///
    /// the step is green. Every native command must therefore have its
    /// `$LASTEXITCODE` read before anything that could run another program or
    /// reset it (see [`exit_status_is_read`]; the end of the body counts as a
    /// read), or be split into its own step (#633), or be allow-listed above
    /// with the reason its failure still surfaces.
    #[test]
    fn no_pwsh_step_lets_a_failing_native_command_pass_unseen() {
        let dir = repo_root().join(".github/workflows");
        let mut workflows: Vec<String> = std::fs::read_dir(&dir)
            .unwrap_or_else(|e| panic!("reading {}: {e}", dir.display()))
            .map(|entry| entry.expect("workflow dir entry").path())
            .filter(|path| {
                path.extension().is_some_and(|ext| {
                    ext.eq_ignore_ascii_case("yml") || ext.eq_ignore_ascii_case("yaml")
                })
            })
            .map(|path| {
                path.file_name()
                    .expect("a read_dir entry has a file name")
                    .to_string_lossy()
                    .into_owned()
            })
            .collect();
        workflows.sort();

        let mut offenders = Vec::new();
        let mut allowed_seen = Vec::new();
        for workflow in &workflows {
            let text = read_workflow(workflow);
            for (name, step) in pwsh_steps(&text) {
                let unchecked = unchecked_native_commands_in_step(&step);
                if unchecked.is_empty() {
                    continue;
                }
                if PWSH_UNCHECKED_NATIVE_ALLOWED
                    .iter()
                    .any(|(w, n, _)| w == workflow && *n == name)
                {
                    allowed_seen.push((workflow.clone(), name));
                    continue;
                }
                offenders.push(format!("{workflow} step {name:?}: {unchecked:?}"));
            }
        }
        assert!(
            offenders.is_empty(),
            "these `shell: pwsh` steps run a native command whose failure the step \
             would not report, because pwsh carries on and the step takes only the last \
             command's exit code — split each into its own step, or check \
             `$LASTEXITCODE` before anything that could run another program or \
             reset it:\n  {}",
            offenders.join("\n  ")
        );
        // An allow-list entry that no longer matches anything exempts nothing
        // and would quietly cover the next step to take that name.
        for (workflow, name, _) in PWSH_UNCHECKED_NATIVE_ALLOWED {
            assert!(
                allowed_seen.iter().any(|(w, n)| w == workflow && n == name),
                "{workflow} step {name:?} is allow-listed in \
                 PWSH_UNCHECKED_NATIVE_ALLOWED but no longer has an unchecked native \
                 command; drop the entry"
            );
        }
    }

    /// The masking shape #633 removed is still caught, and the shapes that
    /// read the status are not.
    #[test]
    fn unchecked_native_commands_finds_the_masking_shape() {
        let merged = [
            "python .\\scripts\\first_check.py --self-test",
            "python .\\scripts\\second_check.py --self-test",
            "python .\\scripts\\last_check.py --self-test",
        ];
        assert_eq!(unchecked_native_commands(&merged), merged[..2].to_vec());

        let checked = [
            "$targetDir = if ($env:X) { $env:X } else { \"target\" }",
            "# a comment",
            "sccache --start-server",
            "if ($LASTEXITCODE -ne 0) {",
            "  Write-Output \"::warning::no cache\"",
            "}",
            "@'",
            "cargo build   # inside a here-string, not a command",
            "'@ | Out-File -FilePath $env:GITHUB_STEP_SUMMARY",
            "cargo xtask e2e",
            "if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }",
            "cargo xtask verify-dist `",
            "  --dist dist",
        ];
        assert!(
            unchecked_native_commands(&checked).is_empty(),
            "{:?}",
            unchecked_native_commands(&checked)
        );
    }

    /// A `;` ends a statement, so a native command chained before another
    /// statement on one line is checked like one on a line of its own — but
    /// only a top-level `;`: not one in a string, a hashtable or script
    /// block, a comment, or escaped with a backtick.
    #[test]
    fn unchecked_native_commands_splits_statements_at_top_level_semicolons() {
        let chained = [
            "Write-Output 'ok'; sccache --start-server",
            "cargo xtask e2e",
        ];
        assert_eq!(
            unchecked_native_commands(&chained),
            ["sccache --start-server"]
        );
        assert_eq!(
            unchecked_native_commands(&["cargo build; cargo test"]),
            ["cargo build"]
        );
        assert!(
            unchecked_native_commands(&["cargo build; if ($LASTEXITCODE -ne 0) { exit 1 }"])
                .is_empty()
        );

        // Each of these is ONE statement; splitting it would leave a
        // lower-case fragment (`cargo`, `b`, `then`) that reads as a native
        // command and, followed by `cargo xtask e2e`, as an unchecked one.
        for line in [
            "Write-Output \"done; cargo is next\"",
            "Write-Output 'done; cargo is next'",
            "Write-Output \"it`\"s done; cargo is next\"",
            "$h = @{ a = 1; b = 2 }",
            "$v = $(Get-Date; Get-Location)",
            "Write-Output done # then; cargo",
            "Write-Output done`; then",
        ] {
            let body = [line, "cargo xtask e2e"];
            assert!(
                unchecked_native_commands(&body).is_empty(),
                "{line:?} split into {:?}",
                pwsh_statements(&body)
            );
        }

        // A one-line `run:` chains statements just the same.
        let step = "      - name: Lint\n        shell: pwsh\n        \
                    run: cargo fmt --check; cargo clippy  # both\n";
        assert_eq!(
            unchecked_native_commands_in_step(step),
            ["cargo fmt --check"]
        );
    }

    /// Only the closing marker of a here-string is skipped: the rest of its
    /// line is the tail of the statement the here-string opened, and any
    /// statement chained after it is checked.
    #[test]
    fn unchecked_native_commands_reads_on_past_a_here_string_close() {
        let body = [
            "@'",
            "## Summary",
            "'@ | Out-File -FilePath $env:GITHUB_STEP_SUMMARY; sccache --start-server",
            "cargo xtask e2e",
        ];
        assert_eq!(
            pwsh_statements(&body),
            [
                "@'…'@ | Out-File -FilePath $env:GITHUB_STEP_SUMMARY",
                "sccache --start-server",
                "cargo xtask e2e",
            ]
        );
        assert_eq!(unchecked_native_commands(&body), ["sccache --start-server"]);

        // A here-string inside the statement that reads the status leaves
        // that statement whole: `if ($LASTEXITCODE …) { throw @"…"@ }`.
        let checked = [
            "cargo build",
            "if ($LASTEXITCODE -ne 0) { throw @\"",
            "build failed",
            "\"@ }",
            "cargo xtask e2e",
        ];
        assert!(
            unchecked_native_commands(&checked).is_empty(),
            "{:?}",
            pwsh_statements(&checked)
        );

        // `"@` does not close a `@'` here-string: its text runs on to `'@`.
        let mismatched = [
            "@'",
            "\"@; cargo inside the text",
            "'@ | Out-File x",
            "cargo xtask e2e",
        ];
        assert!(
            unchecked_native_commands(&mismatched).is_empty(),
            "{:?}",
            pwsh_statements(&mismatched)
        );
    }

    /// A wrapped step name must not read as its block-scalar indicator: with
    /// `name: >` taken literally, the GPU-preflight lookup would report the
    /// step missing from a job that has it. A blank line among or after the
    /// wrapped lines does not end the name. This parser joins the lines with
    /// single spaces, so `Spaced out` is its reading where YAML would fold the
    /// blank line to a newline; callers only match a name's prefix.
    #[test]
    fn a_block_scalar_step_name_is_read_from_its_wrapped_lines() {
        let block = "    steps:\n\
                     \x20     - name: >-\n\
                     \x20         GPU preflight\n\
                     \x20         (bounded wait)\n\
                     \x20       run: |\n\
                     \x20         echo wait\n\
                     \x20     - name: >-\n\
                     \x20         Spaced\n\
                     \n\
                     \x20         out\n\
                     \n\
                     \x20       run: |\n\
                     \x20         echo spaced\n\
                     \x20     - uses: actions/checkout@v4\n\
                     \x20       name: |\n\
                     \x20         Check out\n\
                     \x20     - name: Plain # trailing comment\n\
                     \x20       run: |\n\
                     \x20         echo plain\n";
        let names: Vec<String> = job_steps(block)
            .expect("the block has a steps: list")
            .into_iter()
            .map(|(name, _)| name)
            .collect();
        assert_eq!(
            names,
            [
                "GPU preflight (bounded wait)",
                "Spaced out",
                "Check out",
                "Plain"
            ]
        );
    }

    /// The preflight lookup every script check reads from must see a wrapped
    /// name exactly like a one-line one. Matched on the raw `- name:` text, a
    /// preflight named through `name: >-` is not found, and the checks that
    /// read the lookup then fail on a block count or an `.expect` that points
    /// at a removed lane or the extractor, not at the name's form.
    ///
    /// It must return only preflight steps, and only real ones: a step with
    /// another name, a commented-out preflight, and a `- name: GPU preflight`
    /// line inside some step's script are all left out, and a job with no
    /// `steps:` list (one that only `uses:` a reusable workflow) adds nothing.
    #[test]
    fn a_gpu_preflight_with_a_block_scalar_name_is_still_found() {
        let workflow = "on: push\n\
                        jobs:\n\
                        \x20 wrapped:\n\
                        \x20   runs-on: [self-hosted]\n\
                        \x20   steps:\n\
                        \x20     - uses: actions/checkout@v4\n\
                        \x20   # a comment at the steps: indent does not end them\n\
                        \x20     - name: >-\n\
                        \x20         GPU preflight\n\
                        \n\
                        \x20         (bounded wait)\n\
                        \x20       run: |\n\
                        \x20         echo wrapped\n\
                        \x20     # - name: GPU preflight (disabled)\n\
                        \x20     - name: Generate the report\n\
                        \x20       run: |\n\
                        \x20         cat <<'YAML'\n\
                        \x20         - name: GPU preflight (inside a script)\n\
                        \x20         YAML\n\
                        \x20 reusable:\n\
                        \x20   uses: ./.github/workflows/other.yml\n\
                        \x20 plain:\n\
                        \x20   runs-on: [self-hosted]\n\
                        \x20   steps:\n\
                        \x20     - name: GPU preflight (bounded wait)\n\
                        \x20       run: |\n\
                        \x20         echo plain\n\
                        \x20     - name: Run the suite\n\
                        \x20       run: |\n\
                        \x20         echo suite\n";
        let scripts: Vec<String> = gpu_preflight_steps(workflow)
            .iter()
            .map(|step| {
                run_block(step)
                    .expect("every preflight step here has a `run: |` block")
                    .join("\n")
                    .trim()
                    .to_owned()
            })
            .collect();
        assert_eq!(scripts, ["echo wrapped", "echo plain"]);
    }

    /// The pwsh contract keys its allow-list on a step's name, so a pwsh step
    /// whose name is wrapped into a block scalar must come back under its
    /// wrapped text, not as `>-`: read literally, every such step would share
    /// the one name `>-`, and an allow-list entry could never match it.
    #[test]
    fn a_pwsh_step_with_a_block_scalar_name_is_read_from_its_wrapped_lines() {
        let workflow = "jobs:\n\
                        \x20 win:\n\
                        \x20   runs-on: windows-latest\n\
                        \x20   steps:\n\
                        \x20     - name: >-\n\
                        \x20         Package Windows\n\
                        \x20         bundle\n\
                        \x20       shell: pwsh\n\
                        \x20       run: |\n\
                        \x20         cargo xtask package\n\
                        \x20     - name: Plain\n\
                        \x20       shell: pwsh\n\
                        \x20       run: cargo test\n";
        let names: Vec<String> = pwsh_steps(workflow)
            .into_iter()
            .map(|(name, _)| name)
            .collect();
        assert_eq!(names, ["Package Windows bundle", "Plain"]);
    }

    /// PowerShell variable names are case-insensitive: a check spelled
    /// `$LastExitCode` reads the same variable as `$LASTEXITCODE`.
    #[test]
    fn unchecked_native_commands_reads_last_exit_code_in_any_case() {
        for check in [
            "if ($LastExitCode -ne 0) { exit $LastExitCode }",
            "if ($lastexitcode -ne 0) { exit 1 }",
        ] {
            let body = ["cargo build", check, "cargo xtask e2e"];
            assert!(
                unchecked_native_commands(&body).is_empty(),
                "{check:?} reads the status: {:?}",
                unchecked_native_commands(&body)
            );
        }
    }

    /// A statement that opens with a PowerShell keyword runs no program, so
    /// it is not a native command left unchecked before `cargo xtask e2e`.
    #[test]
    fn a_statement_opening_with_a_pwsh_keyword_is_not_a_native_command() {
        for statement in [
            "break",
            "continue",
            "begin {",
            "process {",
            "end {",
            "param([string] $Target)",
            "trap { Write-Output 'trapped' }",
        ] {
            assert!(
                !is_native_command_line(statement),
                "{statement:?} reads as a native command"
            );
            assert!(
                unchecked_native_commands(&[statement, "cargo xtask e2e"]).is_empty(),
                "{statement:?}"
            );
        }
    }

    /// Every block-scalar form of `run:` hands a pwsh step a script, so every
    /// form is checked. Read only as `run: |`, a `run: |-`, `run: >` or
    /// `run: >-` step fell through to the one-line reading, whose value is the
    /// bare indicator, and so escaped the contract whatever its script did.
    #[test]
    fn unchecked_native_commands_reads_every_block_scalar_run_form() {
        // Literal forms: each line is a line of script.
        for header in ["run: |", "run: |-", "run: |+", "run: |2", "run: |-  # note"] {
            let step = format!(
                "      - name: Self-tests\n        shell: pwsh\n        {header}\n          \
                 python a.py --self-test\n          python b.py --self-test\n"
            );
            assert_eq!(
                unchecked_native_commands_in_step(&step),
                ["python a.py --self-test"],
                "{header}"
            );
        }
        // Folded forms: a blank line separates two lines of script.
        for header in ["run: >", "run: >-", "run: >+"] {
            let step = format!(
                "      - name: Self-tests\n        shell: pwsh\n        {header}\n          \
                 python a.py --self-test\n\n          python b.py --self-test\n"
            );
            assert_eq!(
                unchecked_native_commands_in_step(&step),
                ["python a.py --self-test"],
                "{header}"
            );
        }
    }

    /// A folded `run: >` block is read as YAML folds it: lines at the block's
    /// indent join with a space into one line of script, a blank line starts
    /// a new one, and a more-indented line keeps its own line. Taken line by
    /// line instead, the first two lines below would read as two commands and
    /// the first as unchecked, where pwsh is handed one `cargo` command.
    #[test]
    fn a_folded_run_block_is_read_as_yaml_folds_it() {
        let step = "      - shell: pwsh\n        name: Build\n        run: >-\n          \
                    cargo build\n          --locked\n\n          if ($LASTEXITCODE) {\n            \
                    exit 1\n          }\n";
        assert_eq!(
            run_script(step).expect("the step has a block-scalar run"),
            [
                "          cargo build --locked",
                "",
                "          if ($LASTEXITCODE) {",
                "            exit 1",
                "          }",
            ]
        );
        assert!(unchecked_native_commands_in_step(step).is_empty());
    }

    /// A folded block with an indentation indicator (`>2`) sets its own
    /// indent: the run key's column plus the digit, not the indent of its
    /// first line. Here the first line is more indented than that, so it
    /// keeps its own line, and the two lines at the block's indent fold into
    /// one. PyYAML reads both fixtures this way.
    #[test]
    fn a_folded_run_block_honours_its_indentation_indicator() {
        let step = "      - shell: pwsh\n        name: Build\n        run: >2\n            \
                    python a.py --self-test\n          python b.py --self-test\n          \
                    python c.py\n";
        assert_eq!(
            run_script(step).expect("the step has a block-scalar run"),
            [
                "            python a.py --self-test",
                "          python b.py --self-test python c.py",
            ]
        );
        assert_eq!(
            unchecked_native_commands_in_step(step),
            ["python a.py --self-test"]
        );
        // `run:` as the step's first key: the key, not the dash, sets the
        // column the digit counts from.
        let step =
            "      - run: >2\n            a1\n          b\n          c\n        shell: pwsh\n";
        assert_eq!(
            run_script(step).expect("the step has a block-scalar run"),
            ["            a1", "          b c"]
        );
    }

    /// `shell:` and `run:` can each be a step's first key, on its `- ` line;
    /// the step is pwsh, and its script checked, just the same. Matched only
    /// as sibling keys, `- shell: pwsh` was never found as a pwsh step and
    /// `- run: |` read as no script at all.
    #[test]
    fn a_pwsh_step_is_checked_whichever_key_comes_first() {
        let script = "            python a.py --self-test\n            \
                      python b.py --self-test\n";
        for step in [
            format!("      - shell: pwsh\n        name: Self-tests\n        run: |\n{script}"),
            format!("      - shell: 'pwsh'\n        name: Self-tests\n        run: |\n{script}"),
            format!("      - run: |\n{script}        shell: pwsh\n        name: Self-tests\n"),
        ] {
            let text = format!("jobs:\n  win:\n    runs-on: windows-latest\n    steps:\n{step}");
            let found: Vec<(String, Vec<String>)> = pwsh_steps(&text)
                .into_iter()
                .map(|(name, step)| (name, unchecked_native_commands_in_step(&step)))
                .collect();
            assert_eq!(
                found,
                [(
                    "Self-tests".to_owned(),
                    vec!["python a.py --self-test".to_owned()]
                )],
                "{step}"
            );
        }
    }

    /// A `$LASTEXITCODE` check need not be the very next statement: what
    /// sits between may only be statements that can neither run a program
    /// nor touch `$LASTEXITCODE`. Each case below was run through pwsh after
    /// a native command exiting 3, under GitHub's wrapper: in every accepted
    /// case the check still saw 3.
    #[test]
    fn a_later_last_exit_code_check_counts_when_nothing_between_can_reset_it() {
        let check = "if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }";
        for between in [
            &["Write-Output 'built'"][..],
            &["Write-Host \"built $target\""],
            &["$artifact = 'dist/rocm.zip'"],
            &["$env:RESULT = $artifact", "$count += 1"],
            &["\"k=v\" | Out-File -FilePath $env:GITHUB_OUTPUT -Append"],
            &[
                "@'",
                "## Summary (cargo build; git status)",
                "'@ | Add-Content $env:GITHUB_STEP_SUMMARY",
            ],
            &["Write-Output 'one'", "$x = 'two'", "Write-Host $x"],
            &["Write-Output 'done (all targets) & {more}'"],
        ] {
            let body: Vec<&str> = std::iter::once("cargo build")
                .chain(between.iter().copied())
                .chain([check, "cargo xtask e2e"])
                .collect();
            assert!(
                unchecked_native_commands(&body).is_empty(),
                "{between:?} leaves the status for the check: {:?}",
                unchecked_native_commands(&body)
            );
        }
        // The end of the body is a read too: GitHub's wrapper exits with
        // `$LASTEXITCODE`, which a trailing cmdlet leaves alone.
        assert!(unchecked_native_commands(&["cargo build", "Write-Output 'done'"]).is_empty());
    }

    /// The other side of the rule: a statement that can run a program, leave
    /// the script, or set `$LASTEXITCODE` between a native command and the
    /// check leaves that command unchecked. Run through pwsh after a native
    /// command exiting 3 (`.\scripts\collect.ps1` standing for a script
    /// that ends `exit 0`), each of these lost the 3 before the check —
    /// another status took its place, or the step left first — except the
    /// two marked: one this check cannot tell from a statement that does,
    /// and a loop's closing brace, which is not a statement on its own.
    #[test]
    fn a_later_last_exit_code_check_does_not_count_past_a_statement_that_can_reset_it() {
        let check = "if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }";
        for between in [
            &["git rev-parse HEAD"][..],
            &["Write-Output (git rev-parse HEAD)"],
            &["Write-Output \"sha: $(git rev-parse HEAD)\""],
            &["Write-Output \"it's $(git rev-parse HEAD)\""],
            &["& .\\scripts\\collect.ps1"],
            &["$LASTEXITCODE = 0"],
            &["$global:LastExitCode = 0"],
            &["$sha = git rev-parse HEAD"],
            &["$a = $b = git rev-parse HEAD"],
            &["Write-Output 'x' | git hash-object --stdin"],
            // Conservative: runs git only if Write-Output fails.
            &["Write-Output 'x' || git rev-parse HEAD"],
            &["@\"", "$(git rev-parse HEAD)", "\"@ | Out-File summary.md"],
            &["Invoke-Expression 'git rev-parse HEAD'"],
            &["Write-Output 'x' && git rev-parse HEAD"],
            // A hashtable value is a statement, and runs.
            &["Write-Output @{ sha = git rev-parse HEAD }"],
            &["Write-Output @\"", "$(git rev-parse HEAD)", "\"@"],
            &["exit 0"],
            // A loop's closing brace: the check reads the last pass only.
            &["}"],
            &["Write-Output 'fine'", "git rev-parse HEAD"],
            // An unclosed `'` hides the rest of the statement, so the
            // statement is not known to be inert: here a stray closing
            // marker would leave just `'`, which reads as a plain value.
            &["'@ | git hash-object --stdin"],
            &["Write-Output 'open | git hash-object --stdin"],
            // `$LASTEXITCODE` inside single quotes is literal text, and
            // `$LASTEXITCODEX` is another variable: neither reads the status.
            &["git log --grep '$LASTEXITCODE'"],
            &["Invoke-Thing $LASTEXITCODEX"],
        ] {
            let body: Vec<&str> = std::iter::once("cargo build")
                .chain(between.iter().copied())
                .chain([check, "cargo xtask e2e"])
                .collect();
            assert!(
                unchecked_native_commands(&body).contains(&"cargo build".to_owned()),
                "{between:?} can reset the status, yet `cargo build` reads as checked"
            );
        }
        assert_eq!(
            unchecked_native_commands(&["cargo build", "exit 0"]),
            ["cargo build"]
        );
    }

    /// The workflows that may run on the queue-report runner.
    const QUEUE_WORKFLOWS: [&str; 4] = [
        "nightly-queue.yml",
        "queue-pr-run.yml",
        "queue-pr-step.yml",
        "queue-run.yml",
    ];

    /// The workflows that may dispatch `queue-pr-step.yml`, on a GitHub-hosted
    /// runner: a pull request's gate job. Naming it is all they may do of the
    /// queue's; the runner's label and the other workflows stay refused.
    const QUEUE_PR_STEP_CALLERS: [&str; 1] = ["e2e-selfhosted.yml"];

    #[test]
    fn queue_nightly_publisher_holds_no_credential() {
        assert_queue_workflow_holds_no_credential(
            "nightly-queue.yml",
            &["${{inputs.request_id}}", "${{runner.temp}}"],
            &["workflow_dispatch:"],
        );
    }

    #[test]
    fn queue_pr_run_holds_no_credential() {
        // The branch and the caller's run reach it as inputs: the branch only
        // through `env:` into the publisher, the caller only into the run's
        // title.
        assert_queue_workflow_holds_no_credential(
            "queue-pr-run.yml",
            &[
                "${{inputs.branch}}",
                "${{inputs.caller}}",
                "${{runner.temp}}",
            ],
            &["workflow_dispatch:"],
        );
    }

    #[test]
    fn queue_pr_step_holds_no_credential() {
        // The step, the branch, the pull request's number and the request id
        // reach it as inputs, only through `env:` into the publisher; the step
        // and the caller also name the run in its title.
        assert_queue_workflow_holds_no_credential(
            "queue-pr-step.yml",
            &[
                "${{inputs.step}}",
                "${{inputs.caller}}",
                "${{inputs.branch}}",
                "${{inputs.pr}}",
                "${{inputs.request}}",
                "${{runner.temp}}",
            ],
            &["workflow_dispatch:"],
        );
    }

    /// Anyone who can dispatch names the branch, not only the gate, so the
    /// workflow on main checks it before the publisher sees it: a plain branch
    /// name, which cannot start with a dash and be read as an option.
    #[test]
    fn queue_pr_run_checks_the_branch_name_before_it_is_published() {
        let text = read_workflow("queue-pr-run.yml");
        let check = text
            .find("      - name: Check the branch name")
            .expect("queue-pr-run.yml checks the branch name");
        let publish = text
            .find("      - name: Run on the queue and publish")
            .expect("queue-pr-run.yml publishes the run");
        assert!(check < publish, "the check must come first");
        assert!(
            text.contains("=~ ^[A-Za-z0-9_][A-Za-z0-9._/-]{0,199}$ ]]"),
            "the check must accept only a plain branch name"
        );
    }

    /// The same for the steps: every input that reaches the publisher is checked
    /// on main first, each against the shape the queue side takes, and only the
    /// three steps the queue side has are run.
    #[test]
    fn queue_pr_step_checks_its_inputs_before_they_are_published() {
        let text = read_workflow("queue-pr-step.yml");
        let script = without_comments(&text);
        let first_publish = script
            .find("/opt/queue/bin/queue-publish")
            .expect("queue-pr-step.yml runs the publisher");
        for (check, what) in [
            (
                "[[ \"${BRANCH}\" =~ ^[A-Za-z0-9_][A-Za-z0-9._/-]{0,199}$ ]]",
                "a plain branch name",
            ),
            (
                "[[ \"${PR}\" =~ ^[1-9][0-9]{0,8}$ ]]",
                "a pull request's number",
            ),
            (
                "[[ \"${REQUEST}\" =~ ^[a-z0-9]([a-z0-9-]{0,38}[a-z0-9])?$ ]]",
                "a request id",
            ),
        ] {
            assert!(
                script.contains(check),
                "queue-pr-step.yml must accept only {what}: {check}"
            );
        }
        // The branch is checked before any call; the number and the request id
        // before the calls that pass them.
        let branch_check = script.find("=~ ^[A-Za-z0-9_]").expect("the branch check");
        assert!(
            branch_check < first_publish,
            "the branch check must come first"
        );
        let pr_check = script.find("=~ ^[1-9]").expect("the number check");
        let pr_use = script.find("--pr \"${PR}\"").expect("the number is passed");
        assert!(
            pr_check < pr_use,
            "the number must be checked before it is passed"
        );
        let request_check = script.find("=~ ^[a-z0-9]").expect("the request id check");
        let request_use = script
            .find("\"--${STEP}\" \"${REQUEST}\"")
            .expect("the request id is passed");
        assert!(
            request_check < request_use,
            "the request id must be checked before it is passed"
        );
        // A step is one of the queue side's three, checked before `--${STEP}`.
        for step in ["= start ]", "!= status ]", "!= finish ]"] {
            let at = script
                .find(step)
                .unwrap_or_else(|| panic!("queue-pr-step.yml must compare the step `{step}`"));
            assert!(at < request_use, "`{step}` must be checked before the call");
        }
        assert!(
            script.contains("--kind pr --detach"),
            "the start must be a pull request's, detached: the gate does the waiting"
        );
        // "Ask again later" is the step's answer, not a failure: the gate reads
        // pending.txt; every other status stands.
        assert!(
            script.contains("if [ \"${rc}\" = 4 ]; then\n            exit 0\n          fi\n          exit \"${rc}\""),
            "queue-pr-step.yml must end green on 4 alone and keep every other status"
        );
    }

    /// What the pull request's gate job may and may not do: it holds no queue
    /// credential, dispatches the step workflow as it is on main, and publishes
    /// only the queue run's release report as the Instinct one.
    #[test]
    fn the_pull_request_gate_dispatches_the_workflow_on_main_and_nothing_else() {
        let text = read_workflow("e2e-selfhosted.yml");
        let gate = job_block(&text, "e2e-gpu-queue");
        // GitHub-hosted: it needs no runner of the queue's, and no label of it.
        assert_eq!(runs_on_values(gate), ["ubuntu-24.04"]);
        // The one permission it needs, to dispatch: no contents, no token to push.
        assert_eq!(
            gate.matches("permissions:").count(),
            1,
            "the gate declares its permissions once"
        );
        // The whole mapping, so a second permission written beside it fails here:
        // every line indented under `permissions:` must be exactly this one.
        let permissions: Vec<&str> = gate
            .lines()
            .skip_while(|line| *line != "    permissions:")
            .skip(1)
            .take_while(|line| line.starts_with("      "))
            .collect();
        assert_eq!(
            permissions,
            ["      actions: write"],
            "the gate's only permission is `actions: write`"
        );
        // A job whose `if` stays true through a cancellation is not cancelled,
        // and a superseded gate would follow its queue run for hours.
        let condition = job_level_if(&uncommented_job_block(&text, "e2e-gpu-queue"));
        assert!(
            !condition.contains("always()"),
            "the gate's `if` must not hold `always()`: {condition}"
        );
        assert!(
            gate.contains("if: failure() || cancelled()") && gate.contains("gh run cancel"),
            "the gate must cancel the queue step it started when it fails or is cancelled"
        );
        // A push's run is never superseded, so its gates go one at a time per
        // ref, every waiting one kept (`queue: max`: none is cancelled unstarted,
        // which the report would read as a lane that ran with no report); a pull
        // request's gate and a dispatch's are each in a group of their own run.
        assert!(
            gate.contains(
                "    concurrency:\n      group: ${{ github.event_name == 'push' && format('e2e-gpu-queue-push-{0}', github.ref) || format('e2e-gpu-queue-run-{0}', github.run_id) }}\n      cancel-in-progress: false\n      queue: max\n"
            ),
            "the gate must run one at a time per pushed ref, keeping every waiting one"
        );
        // From main, never from the pull request's own copy of the workflow: the
        // runner runs only the file as it is on main.
        assert!(
            gate.contains(
                "gh workflow run queue-pr-step.yml --ref main -f \"caller=${caller}\" \"$@\""
            ),
            "the gate must dispatch queue-pr-step.yml on main"
        );
        assert!(
            gate.contains("step -f step=start -f \"branch=${HEAD_REF}\" -f \"pr=${PR_NUMBER}\"")
                && gate.contains("step -f step=start -f \"branch=${HEAD_REF}\"\n"),
            "the gate must start the run with the PR's branch, and its number when it has one"
        );
        assert!(
            gate.contains("outputs:\n      skipped: ${{ steps.queue.outputs.skipped }}"),
            "the gate must expose `skipped` for the Instinct check in instinct-gate.sh"
        );
        // Only a pull request from this repository: a fork cannot dispatch.
        for needed in [
            "github.event_name == 'pull_request'",
            "github.event.action != 'closed'",
            "github.event.pull_request.head.repo.full_name == github.repository",
            // Dependabot's token is read-only whatever `permissions:` says.
            "github.actor != 'dependabot[bot]'",
        ] {
            assert!(
                gate.contains(needed),
                "the gate must only run when {needed}"
            );
        }
        // A push or a dispatch from a branch of this repository runs it too, never
        // from a tag, and a dispatch only when it selects the lane.
        for needed in [
            "github.event_name == 'push'",
            "github.event_name == 'workflow_dispatch'",
            "github.ref_type == 'branch'",
            "inputs.platform == 'all' || inputs.platform == 'instinct-queue'",
        ] {
            assert!(
                gate.contains(needed),
                "the gate must also run when {needed}"
            );
        }
        assert!(
            !gate.contains("merge_group"),
            "the gate never runs in the merge queue"
        );
        // The branch name (the PR author's, or the ref a push or dispatch names)
        // reaches the script through the environment, never as text of it, and is
        // checked before it is used. So do the commit a push or dispatch run was
        // started for, which the script compares with the branch tip, and the
        // pull request's number.
        for needed in [
            "HEAD_REF: ${{ github.event.pull_request.head.ref || github.ref_name }}",
            "STARTED_FOR_SHA: ${{ github.event_name != 'pull_request' && github.sha || '' }}",
            "PR_NUMBER: ${{ github.event.pull_request.number }}",
            "BASE_REF: ${{ github.event.pull_request.base.ref }}",
        ] {
            assert!(
                gate.contains(needed),
                "the gate must take through env: {needed}"
            );
        }
        // Only the first step's script: stop at the next step, whose `with:` block
        // may legitimately hold an expression.
        let script: Vec<&str> = gate
            .lines()
            .skip_while(|line| !line.trim_start().starts_with("run: |"))
            .enumerate()
            .take_while(|(i, line)| *i == 0 || !line.starts_with("      - name:"))
            .map(|(_, line)| line)
            .collect();
        assert!(
            !script.iter().any(|line| line.contains("${{")),
            "no expression may sit inside the gate's script"
        );
        // The gate's own skips (the switch is off, the branch moved on, the branch
        // adds the workflow) come before it dispatches anything: no line after the dispatch writes
        // `skipped=true` or is a bare `exit 0`. The one later skip is the
        // branch-tip check, which a start sent again after a busy refusal runs
        // once more: a refused start took no run, and `check_tip` is its only
        // call after the dispatch. That a refusal ends red whatever its reason
        // is pinned by running the script, in
        // `queue_gate_script_fails_on_every_refusal_the_nightly_included`.
        let code: Vec<&str> = script
            .iter()
            .map(|line| strip_comment(line))
            .filter(|line| !line.trim_start().starts_with('#'))
            .collect();
        let dispatch_at = code
            .iter()
            .position(|line| line.contains("gh workflow run queue-pr-step.yml"))
            .expect("the gate's script dispatches queue-pr-step.yml");
        let late: Vec<&&str> = code[dispatch_at..]
            .iter()
            .filter(|line| line.contains("skipped=true") || line.trim() == "exit 0")
            .collect();
        assert!(
            late.is_empty(),
            "no `skipped=true` or bare `exit 0` may follow the gate's dispatch: {late:?}"
        );
        assert_eq!(
            code[dispatch_at..]
                .iter()
                .filter(|line| line.trim() == "check_tip")
                .count(),
            1,
            "the busy wait checks the branch tip again, once, and nothing else may skip after the dispatch"
        );
        assert!(
            gate.contains("=~ ^[A-Za-z0-9_][A-Za-z0-9._/-]{0,199}$"),
            "the branch name must be checked before it is passed on"
        );
        // Its one report, the Instinct cell the queue's run stands for.
        assert_eq!(
            uploaded_report_artifact("e2e-selfhosted.yml", &text, "e2e-gpu-queue"),
            "e2e-gpu-report"
        );
        // And no other job dispatches or names the queue's workflows.
        for job in job_ids(&text) {
            if job != "e2e-gpu-queue" {
                let block = without_comments(job_block(&text, &job));
                assert!(
                    !block.contains("queue-pr-run") && !block.contains("queue-pr-step"),
                    "job `{job}` names the queue's pull request workflows: only the gate may"
                );
            }
        }
    }

    /// The queue side's half of the gate's contract, as the gate reads it: the
    /// lane's release report sits at `<model>/release/results/report.json` of
    /// the finish step's `queue-pr-run-results` artifact, the model being the
    /// one that took the lane's claim by GPU family; this is one such path. The queue side is not in this
    /// repository: these are the gate's half, shared by the runs built from
    /// `Gate::default`; other runs write their own paths, some for a model or
    /// channel of their own. Only the runs built from `Gate::default` use it,
    /// and `Gate`, its `Default` impl and the test that names it are
    /// `cfg(unix)`, so it is too.
    #[cfg(unix)]
    const QUEUE_REPORT_PATH: &str = "mi325x/release/results/report.json";
    /// The files the steps leave, one line each: the start's request id, the
    /// status, and a finish's (or a status's) "ask again later".
    const QUEUE_STEP_FILES: [&str; 4] = ["refused.txt", "request.txt", "status.txt", "pending.txt"];

    /// One run of the gate's script against a mock `gh`: what to answer and what
    /// each step left.
    #[cfg(unix)]
    struct Gate<'a> {
        /// `queue-pr-step.yml` on main: "present", "absent" (HTTP 404), else an error.
        main: &'a str,
        /// The same file on the pull request's branch: "present" or "absent".
        head: &'a str,
        head_ref: &'a str,
        /// `PR_NUMBER`: empty for a push or a dispatch.
        pr_number: &'a str,
        /// `BASE_REF`: empty for a push or a dispatch.
        base_ref: &'a str,
        /// What the compare of the branch with its base answers for `behind_by`:
        /// a number, or "error" for a failed call. Any answer that is empty or
        /// not a plain non-negative integer ("null", "-1") is not read as a
        /// distance, and the gate says nothing about the branch.
        behind: &'a str,
        /// `STARTED_FOR_SHA`: empty for a pull request, else the commit a push or
        /// dispatch run was started for; `tip` is what the branch's ref answers
        /// ("error" is a failed call).
        started_for: &'a str,
        tip: &'a str,
        /// What the branch's ref answers once the first start was dispatched,
        /// when that is not `tip`: a push that lands while the gate waits.
        tip_after_start: &'a str,
        /// Calls of `gh workflow run` that fail without dispatching anything,
        /// and then calls that dispatch the step but fail all the same (the
        /// answer lost on the way back).
        dispatch_fail: u32,
        dispatch_lost: u32,
        /// Calls of `gh run list` that fail before one answers.
        list_fail: u32,
        /// How many calls of `gh run list` after its dispatch a step run is
        /// not yet in the list.
        list_lag: u32,
        /// Whether the dispatched step runs are in the list at all.
        listed: bool,
        /// Calls of `gh run view` that fail, in all; then, for each step run,
        /// how many say it waits for a runner, and then that it is going.
        view_fail: u32,
        view_queued: u32,
        view_running: u32,
        /// Calls of `gh run view`, in all, by position: `F` fails, `E` says
        /// completed with no conclusion yet; any other character, or past
        /// its end, answers as above.
        view_pattern: &'a str,
        /// Calls of `gh run download` of a step that left files that fail
        /// before one answers, from the step run of this count on (1: the start).
        download_fail: u32,
        download_fail_from: u32,
        /// What the start step left, `(path, content)`, and its conclusion.
        start: Vec<(&'a str, &'a str)>,
        start_conclusion: &'a str,
        /// How many starts, from the first, the queue refuses as busy (HTTP
        /// 409, a failed step with `refused.txt`) before one answers as `start`.
        busy_starts: u32,
        /// The status steps' answers in order, the last repeated: `running`,
        /// `ready` or `done` (status.txt), `unanswered` (pending.txt),
        /// `nothing` (no file, a failed step) or `cancelled` (no file, a step
        /// that never ran to an end).
        statuses: Vec<&'a str>,
        /// The finish steps' answers in order, the last repeated: `finishing`
        /// or `unanswered` (pending.txt), `nothing`, `cancelled`, or `publish`:
        /// `results`, with `conclusion`.
        finishes: Vec<&'a str>,
        conclusion: &'a str,
        results: Vec<(&'a str, &'a str)>,
        /// The repository variable `QUEUE_PR_GATE`.
        switch: &'a str,
        /// Run the step that cancels a step run instead of the main one, with
        /// the files the main step leaves in `RUNNER_TEMP`: the caller of a step
        /// it dispatched, and the run id it found, if it did.
        cancel_step: bool,
        caller_file: Option<&'a str>,
        run_id_file: Option<&'a str>,
    }

    #[cfg(unix)]
    impl Default for Gate<'_> {
        fn default() -> Self {
            Gate {
                main: "present",
                head: "present",
                head_ref: "ci/some-branch",
                pr_number: "42",
                base_ref: "main",
                behind: "0",
                started_for: "",
                tip: "",
                tip_after_start: "",
                dispatch_fail: 0,
                dispatch_lost: 0,
                list_fail: 0,
                list_lag: 0,
                listed: true,
                view_fail: 0,
                view_queued: 0,
                view_running: 0,
                view_pattern: "",
                download_fail: 0,
                download_fail_from: 1,
                start: vec![("request.txt", "gh-301-1\n")],
                start_conclusion: "success",
                busy_starts: 0,
                statuses: vec!["ready"],
                finishes: vec!["publish"],
                conclusion: "success",
                results: vec![(QUEUE_REPORT_PATH, "{}")],
                switch: "true",
                cancel_step: false,
                caller_file: None,
                run_id_file: None,
            }
        }
    }

    #[cfg(unix)]
    struct GateRun {
        code: i32,
        log: String,
        summary: String,
        output: String,
        /// Every `gh` and `sleep` call, one per line, in order.
        calls: Vec<String>,
        /// Files copied to `report/`.
        report: Vec<String>,
        /// At each dispatch and each look, the caller and run id the cancel
        /// step would find, one line each: `workflow caller=.. id=..`.
        files: Vec<String>,
        /// Whether either file is still there when the script ends.
        left_over: bool,
    }

    #[cfg(unix)]
    impl GateRun {
        fn calls_starting(&self, prefix: &str) -> usize {
            self.calls.iter().filter(|c| c.starts_with(prefix)).count()
        }

        /// The dispatches of one step, by its input.
        fn steps(&self, step: &str) -> usize {
            self.calls
                .iter()
                .filter(|c| {
                    c.starts_with("workflow run queue-pr-step.yml")
                        && c.contains(&format!(" -f step={step}"))
                })
                .count()
        }

        fn sleeps(&self, secs: u32) -> usize {
            let call = format!("sleep {secs}");
            self.calls.iter().filter(|c| **c == call).count()
        }
    }

    /// `queue-pr-step.yml`'s `run-name`, with each `${{ inputs.X }}` written
    /// `@X@` for the mock to fill in: the title the gate finds a step by.
    #[cfg(unix)]
    fn step_run_name() -> String {
        let text = read_workflow("queue-pr-step.yml");
        let line = text
            .lines()
            .find_map(|line| line.strip_prefix("run-name: "))
            .expect("queue-pr-step.yml has a run-name");
        let mut name = line.to_owned();
        for input in step_inputs() {
            name = name.replace(&format!("${{{{ inputs.{input} }}}}"), &format!("@{input}@"));
        }
        assert!(!name.contains("${{"), "run-name reads only inputs: {name}");
        name
    }

    /// The inputs `queue-pr-step.yml` declares, which are the only ones a
    /// dispatch may set.
    #[cfg(unix)]
    fn step_inputs() -> Vec<String> {
        let text = read_workflow("queue-pr-step.yml");
        text.lines()
            .skip_while(|line| *line != "    inputs:")
            .skip(1)
            .take_while(|line| line.is_empty() || line.starts_with("      "))
            .filter(|line| indent_of(line) == 6)
            .map(|line| line.trim().trim_end_matches(':').to_owned())
            .collect()
    }

    /// Run one of the gate's steps as `bash -e`, as a `run:` step does, in an
    /// empty directory with a mock `gh` and a `sleep` that does not sleep. Each
    /// dispatched step becomes run 300 + its count, listed under its caller among
    /// other jobs' steps, and leaves the files `Gate` gives it.
    #[cfg(unix)]
    fn run_gate_script(gate: &Gate) -> GateRun {
        let text = read_workflow("e2e-selfhosted.yml");
        let block = job_block(&text, "e2e-gpu-queue");
        let block = if gate.cancel_step {
            block
                .split_once("      - name: Cancel the queue step")
                .expect("the gate has a cancel step")
                .1
        } else {
            block
        };
        let script = dedent(&run_block(block).expect("the step has a `run: |` block"))
            .expect("the step's script is not empty");
        let dir = tempfile::tempdir().expect("temp dir");
        let bin = dir.path().join("bin");
        let state = dir.path().join("state");
        let work = dir.path().join("work");
        let fixtures = dir.path().join("fixtures");
        for d in [&bin, &state, &work, &fixtures] {
            std::fs::create_dir_all(d).expect("make dir");
        }
        std::fs::write(dir.path().join("gate.sh"), script).expect("write script");
        if let Some(caller) = gate.caller_file {
            std::fs::write(dir.path().join("queue-step-caller"), caller).expect("write caller");
        }
        if let Some(id) = gate.run_id_file {
            std::fs::write(dir.path().join("queue-step-run-id"), id).expect("write run id");
        }
        for f in ["output", "summary"] {
            std::fs::write(dir.path().join(f), "").expect("write file");
        }
        let plant = |name: &str, files: &[(&str, &str)]| {
            let root = fixtures.join(name);
            std::fs::create_dir_all(&root).expect("make fixture");
            for (path, content) in files {
                let target = root.join(path);
                std::fs::create_dir_all(target.parent().expect("a parent")).expect("make dir");
                std::fs::write(target, content).expect("write fixture");
            }
        };
        plant("start", &gate.start);
        plant(
            "busy",
            &[("refused.txt", "busy: 3 pull request runs are going\n")],
        );
        plant("publish", &gate.results);
        std::fs::write(state.join("statuses"), gate.statuses.join("\n") + "\n")
            .expect("write statuses");
        std::fs::write(state.join("finishes"), gate.finishes.join("\n") + "\n")
            .expect("write finishes");
        // Other jobs' steps, whose callers are near this job's: the gate must
        // pick its own by the whole caller.
        std::fs::write(
            state.join("listing.json"),
            r#"[{"databaseId":111,"displayTitle":"Pull request step status (caller 99-1-1; branch a)"},{"databaseId":112,"displayTitle":"Pull request step start (caller 7-1-100; branch c)"},{"databaseId":113,"displayTitle":"Pull request step start (caller 7-10-1; branch d)"},{"databaseId":114,"displayTitle":"Pull request step start (caller 17-1-1; branch e)"}]"#,
        )
        .expect("write listing");
        // `bump KEY` counts the calls of one kind; the answers below follow it.
        let gh = r#"#!/bin/sh
echo "$*" >> "$STATE/calls"
# What the cancel step would find right now, at each dispatch and each look.
case "$1 $2" in
  "workflow run" | "run view")
    echo "$1 caller=$(cat "$RUNNER_TEMP/queue-step-caller" 2>/dev/null) id=$(cat "$RUNNER_TEMP/queue-step-run-id" 2>/dev/null)" >> "$STATE/files" ;;
esac
bump() { n=$(cat "$STATE/$1" 2>/dev/null || echo 0); n=$((n + 1)); echo "$n" > "$STATE/$1"; echo "$n"; }
answer() { sed -n "$2p" "$STATE/$1" | grep . || tail -n 1 "$STATE/$1"; }
case "$1" in
api)
  case "$2" in
    *"/git/ref/heads/"*)
      if [ "$TIP" = error ]; then echo "HTTP 502: bad gateway" >&2; exit 1; fi
      if [ -n "$TIP_AFTER_START" ] && [ "$(cat "$STATE/start-calls" 2>/dev/null || echo 0)" -ge 1 ]; then
        echo "$TIP_AFTER_START"
      else
        echo "$TIP"
      fi ;;
    *"/compare/"*)
      if [ "$BEHIND" = error ]; then echo "HTTP 502: bad gateway" >&2; exit 1; fi
      echo "$BEHIND" ;;
    *"?ref=main")
      case "$MAIN" in
        present) echo queue-pr-step.yml ;;
        absent) echo "gh: Not Found (HTTP 404)" >&2; exit 1 ;;
        *) echo "HTTP 502: bad gateway" >&2; exit 1 ;;
      esac ;;
    *)
      if [ "$HEAD" = present ]; then echo queue-pr-step.yml; else echo "gh: Not Found (HTTP 404)" >&2; exit 1; fi ;;
  esac ;;
workflow)
  n=$(bump dispatch-calls)
  if [ "$n" -le "$DISPATCH_FAIL" ]; then echo "HTTP 502" >&2; exit 1; fi
  caller=""; step=""; branch=""
  while [ $# -gt 0 ]; do
    case "$1" in
      caller=*) caller="${1#caller=}" ;;
      step=*) step="${1#step=}" ;;
      branch=*) branch="${1#branch=}" ;;
    esac
    # An input queue-pr-step.yml does not declare is refused, as GitHub does.
    case "$1" in
      *=*) case " $INPUTS " in *" ${1%%=*} "*) ;; *) echo "HTTP 422: unexpected input ${1%%=*}" >&2; exit 1 ;; esac ;;
    esac
    shift
  done
  # The run's title as queue-pr-step.yml's run-name renders it.
  title=$(printf '%s' "$RUN_NAME" | sed -e "s|@step@|$step|g" -e "s|@caller@|$caller|g" -e "s|@branch@|$branch|g")
  id=$((300 + $(bump dispatch)))
  run="$STATE/runs/$id"
  mkdir -p "$run/files"
  conclusion=success
  case "$step" in
    start)
      if [ "$(bump start-calls)" -le "$BUSY_STARTS" ]; then
        cp -R "$FIXTURES/busy/." "$run/files"; conclusion=failure
      else
        cp -R "$FIXTURES/start/." "$run/files"; conclusion="$START_CONCLUSION"
      fi ;;
    status)
      a=$(answer statuses "$(bump status-steps)")
      case "$a" in
        running | ready | done) echo "$a" > "$run/files/status.txt" ;;
        unanswered) echo "unanswered: the submit service answered 502" > "$run/files/pending.txt" ;;
        cancelled) conclusion=cancelled ;;
        *) conclusion=failure ;;
      esac ;;
    finish)
      a=$(answer finishes "$(bump finish-steps)")
      case "$a" in
        finishing) echo "finishing: it is being finished" > "$run/files/pending.txt" ;;
        unanswered) echo "unanswered: the submit service could not be reached" > "$run/files/pending.txt" ;;
        publish) cp -R "$FIXTURES/publish/." "$run/files"; conclusion="$CONCLUSION" ;;
        cancelled) conclusion=cancelled ;;
        *) conclusion=failure ;;
      esac ;;
  esac
  echo "$conclusion" > "$run/conclusion"
  if [ "$LISTED" = true ]; then
    seen=$(cat "$STATE/list" 2>/dev/null || echo 0)
    # Listed after the neighbours, whose callers share a prefix with this
    # job's: only the whole caller may pick this run out.
    jq -c --argjson id "$id" --arg t "$title" \
      --argjson at "$((seen + LIST_LAG + 1))" \
      '. + [{databaseId: $id, displayTitle: $t, visibleAt: $at}]' "$STATE/listing.json" > "$STATE/listing.next"
    mv "$STATE/listing.next" "$STATE/listing.json"
  fi
  if [ "$n" -le $((DISPATCH_FAIL + DISPATCH_LOST)) ]; then echo "HTTP 502" >&2; exit 1; fi ;;
run)
  case "$2" in
    list)
      if [ "$3 $4" != "--workflow queue-pr-step.yml" ]; then echo "listed another workflow: $3 $4" >&2; exit 1; fi
      n=$(bump list)
      if [ "$n" -le "$LIST_FAIL" ]; then echo "HTTP 502" >&2; exit 1; fi
      jq -c --argjson n "$n" 'map(select((.visibleAt // 0) <= $n) | del(.visibleAt))' "$STATE/listing.json" ;;
    view)
      n=$(bump view)
      if [ "$n" -le "$VIEW_FAIL" ]; then echo "HTTP 502" >&2; exit 1; fi
      p=$(printf '%s' "$VIEW_PATTERN" | cut -c"$n")
      if [ "$p" = F ]; then echo "HTTP 502" >&2; exit 1; fi
      if [ "$p" = E ]; then printf '{"status":"completed","conclusion":""}' | jq -r "$7"; exit 0; fi
      m=$(bump "view-$3")
      if [ "$m" -le "$VIEW_QUEUED" ]; then
        printf '{"status":"queued","conclusion":""}' | jq -r "$7"
      elif [ "$m" -le $((VIEW_QUEUED + VIEW_RUNNING)) ]; then
        printf '{"status":"in_progress","conclusion":""}' | jq -r "$7"
      else
        printf '{"status":"completed","conclusion":"%s"}' "$(cat "$STATE/runs/$3/conclusion")" | jq -r "$7"
      fi ;;
    download)
      if [ "$4 $5" != "--name queue-pr-run-results" ]; then echo "downloaded another artifact: $4 $5" >&2; exit 1; fi
      if [ "$3" -ge $((300 + DOWNLOAD_FAIL_FROM)) ] && [ -n "$(ls -A "$STATE/runs/$3/files" 2>/dev/null)" ] && [ "$(bump download-fail)" -le "$DOWNLOAD_FAIL" ]; then
        echo "HTTP 502" >&2; exit 1
      fi
      if [ -n "$(ls -A "$STATE/runs/$3/files" 2>/dev/null)" ]; then
        cp -R "$STATE/runs/$3/files/." "$7"
      else
        echo "no artifact" >&2; exit 1
      fi ;;
  esac ;;
esac
"#;
        rocm_core::fake_executable::write_fake_executable(&bin.join("gh"), gh).expect("plant gh");
        rocm_core::fake_executable::write_fake_executable(
            &bin.join("sleep"),
            "#!/bin/sh\necho \"sleep $*\" >> \"$STATE/calls\"\necho \"$1\" >> \"$STATE/slept\"\n",
        )
        .expect("plant sleep");
        // The clock moves by what the script sleeps, so a wait bounded by time
        // ends in a mock run as it would in a real one.
        rocm_core::fake_executable::write_fake_executable(
            &bin.join("date"),
            "#!/bin/sh\ncat \"$STATE/slept\" 2>/dev/null | awk '{ s += $1 } END { print 1000000 + s }'\n",
        )
        .expect("plant date");

        let path = format!(
            "{}:{}",
            bin.display(),
            std::env::var("PATH").unwrap_or_default()
        );
        let mut child = std::process::Command::new("bash")
            .arg("-e")
            .arg(dir.path().join("gate.sh"))
            .current_dir(&work)
            .env("PATH", path)
            .env("STATE", &state)
            .env("FIXTURES", &fixtures)
            .env("MAIN", gate.main)
            .env("HEAD", gate.head)
            .env("DISPATCH_FAIL", gate.dispatch_fail.to_string())
            .env("DISPATCH_LOST", gate.dispatch_lost.to_string())
            .env("LIST_FAIL", gate.list_fail.to_string())
            .env("LIST_LAG", gate.list_lag.to_string())
            .env("RUN_NAME", step_run_name())
            .env("INPUTS", step_inputs().join(" "))
            .env("VIEW_PATTERN", gate.view_pattern)
            .env("DOWNLOAD_FAIL", gate.download_fail.to_string())
            .env("DOWNLOAD_FAIL_FROM", gate.download_fail_from.to_string())
            .env("LISTED", if gate.listed { "true" } else { "false" })
            .env("VIEW_FAIL", gate.view_fail.to_string())
            .env("VIEW_QUEUED", gate.view_queued.to_string())
            .env("VIEW_RUNNING", gate.view_running.to_string())
            .env("START_CONCLUSION", gate.start_conclusion)
            .env("BUSY_STARTS", gate.busy_starts.to_string())
            .env("CONCLUSION", gate.conclusion)
            .env("GH_REPO", "owner/repo")
            .env("HEAD_REF", gate.head_ref)
            .env("PR_NUMBER", gate.pr_number)
            .env("BASE_REF", gate.base_ref)
            .env("BEHIND", gate.behind)
            .env("STARTED_FOR_SHA", gate.started_for)
            .env("TIP", gate.tip)
            .env("TIP_AFTER_START", gate.tip_after_start)
            .env("QUEUE_PR_GATE", gate.switch)
            .env("GITHUB_RUN_ID", "7")
            .env("GITHUB_RUN_ATTEMPT", "1")
            .env("GITHUB_OUTPUT", dir.path().join("output"))
            .env("GITHUB_STEP_SUMMARY", dir.path().join("summary"))
            .env("RUNNER_TEMP", dir.path())
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped())
            .spawn()
            .expect("running the gate script");
        // A gate that loops forever must fail this test, not hold `cargo test`:
        // every mock run ends in well under a minute.
        let deadline = std::time::Instant::now() + std::time::Duration::from_mins(2);
        let out = loop {
            if child.try_wait().expect("polling the gate script").is_some() {
                break child.wait_with_output().expect("reading the gate script");
            }
            if std::time::Instant::now() > deadline {
                let _ = child.kill();
                let partial = child.wait_with_output().expect("reading the gate script");
                panic!(
                    "the gate script did not end within 120 s:\n{}",
                    String::from_utf8_lossy(&partial.stdout)
                );
            }
            std::thread::sleep(std::time::Duration::from_millis(50));
        };
        let mut log = String::from_utf8_lossy(&out.stdout).into_owned();
        log.push_str(&String::from_utf8_lossy(&out.stderr));
        let read = |p: std::path::PathBuf| std::fs::read_to_string(p).unwrap_or_default();
        let mut report: Vec<String> = std::fs::read_dir(work.join("report"))
            .map(|rd| {
                rd.filter_map(Result::ok)
                    .map(|e| e.file_name().to_string_lossy().into_owned())
                    .collect()
            })
            .unwrap_or_default();
        report.sort();
        GateRun {
            code: out
                .status
                .code()
                .expect("the gate exited with a status code"),
            log,
            summary: read(dir.path().join("summary")),
            output: read(dir.path().join("output")),
            calls: read(state.join("calls"))
                .lines()
                .map(str::to_owned)
                .collect(),
            report,
            files: read(state.join("files"))
                .lines()
                .map(str::to_owned)
                .collect(),
            left_over: dir.path().join("queue-step-caller").exists()
                || dir.path().join("queue-step-run-id").exists(),
        }
    }

    /// The mock runs read `jq`, as the gate does; on CI a missing one must fail
    /// loudly, as for the missing-report check, rather than skip the tests.
    #[cfg(unix)]
    fn jq_available() -> bool {
        let has_jq = std::process::Command::new("jq")
            .arg("--version")
            .output()
            .is_ok_and(|out| out.status.success());
        if !has_jq {
            assert!(
                std::env::var_os("CI").is_none(),
                "`jq` is not on PATH, so the gate script cannot be exercised; install it on this runner"
            );
            eprintln!("skipping: no `jq` on PATH");
        }
        has_jq
    }

    #[test]
    #[cfg(unix)]
    fn queue_gate_script_passes_a_green_run_and_publishes_its_release_report() {
        if !jq_available() {
            return;
        }
        let run = run_gate_script(&Gate {
            results: vec![
                (QUEUE_REPORT_PATH, "{}"),
                ("mi325x/release/results/platform.json", "{}"),
                // Another channel's files are not this job's.
                ("mi325x/nightly/results/report.json", "{}"),
            ],
            ..Gate::default()
        });
        assert_eq!(run.code, 0, "{}", run.log);
        assert_eq!(run.report, ["platform.json", "report.json"], "{}", run.log);
        assert!(!run.output.contains("skipped"), "{}", run.output);
        // The job says which model took the lane, first in its summary.
        assert!(
            run.summary.starts_with("## E2E on mi325x (unknown)\n"),
            "{}",
            run.summary
        );
        // Three steps, each dispatched from main with a caller of its own: the
        // start with the branch and the pull request's number, then the status
        // and the finish with the request id the start left.
        for (n, call) in [
            "-f step=start -f branch=ci/some-branch -f pr=42",
            "-f step=status -f request=gh-301-1",
            "-f step=finish -f request=gh-301-1",
        ]
        .iter()
        .enumerate()
        {
            let expected = format!(
                "workflow run queue-pr-step.yml --ref main -f caller=7-1-{} {call}",
                n + 1
            );
            assert!(run.calls.contains(&expected), "{expected}: {:?}", run.calls);
        }
        assert_eq!(run.calls_starting("workflow run"), 3, "{:?}", run.calls);
        // A status look waits its interval first; the finish is asked at once.
        assert_eq!(run.sleeps(300), 1, "{:?}", run.calls);
        assert_eq!(run.sleeps(120), 0, "{:?}", run.calls);
        // The runs followed are this job's own, by the whole caller: never a
        // neighbour's whose caller shares a prefix.
        for id in [301, 302, 303] {
            assert!(
                run.calls
                    .iter()
                    .any(|c| c.starts_with(&format!("run view {id} "))),
                "{id}: {:?}",
                run.calls
            );
        }
        for id in [111, 112, 113, 114] {
            assert!(
                !run.calls.iter().any(|c| c.contains(&format!(" {id} "))),
                "{id}: {:?}",
                run.calls
            );
        }
        assert!(
            run.calls.iter().any(|c| c.starts_with("run download 303 ")),
            "{:?}",
            run.calls
        );
        assert!(run.summary.contains("`gh-301-1`"), "{}", run.summary);
        assert!(
            run.summary
                .contains("Finish: https://github.com/owner/repo/actions/runs/303"),
            "{}",
            run.summary
        );
    }

    /// A push or a dispatch has no pull request number: its start carries none,
    /// so the queue side supersedes nothing for it.
    #[test]
    #[cfg(unix)]
    fn queue_gate_script_starts_without_a_number_when_there_is_none() {
        if !jq_available() {
            return;
        }
        let run = run_gate_script(&Gate {
            pr_number: "",
            ..Gate::default()
        });
        assert_eq!(run.code, 0, "{}", run.log);
        assert!(
            run.calls.contains(
                &"workflow run queue-pr-step.yml --ref main -f caller=7-1-1 -f step=start -f branch=ci/some-branch"
                    .to_owned()
            ),
            "{:?}",
            run.calls
        );
    }

    #[test]
    #[cfg(unix)]
    fn queue_gate_script_follows_the_runs_verdict_but_still_publishes_its_report() {
        if !jq_available() {
            return;
        }
        // A failing suite fails the gate, and its report is what the grid shows.
        let failed = run_gate_script(&Gate {
            conclusion: "failure",
            ..Gate::default()
        });
        assert_eq!(failed.code, 1, "{}", failed.log);
        assert_eq!(failed.report, ["report.json"], "{}", failed.log);
        // A run with no release report is red, whatever else it published.
        let none = run_gate_script(&Gate {
            results: vec![("mi325x/nightly/results/report.json", "{}")],
            ..Gate::default()
        });
        assert_eq!(none.code, 1, "{}", none.log);
        assert!(none.report.is_empty());
        assert!(
            none.log.contains("left no single release report"),
            "{}",
            none.log
        );
        // So is one with a report in more than one lane's directory: which
        // is this job's cannot be told.
        let two = run_gate_script(&Gate {
            results: vec![
                ("mi325x/release/results/report.json", "{}"),
                ("mi300x/release/results/report.json", "{}"),
            ],
            ..Gate::default()
        });
        assert_eq!(two.code, 1, "{}", two.log);
        assert!(two.report.is_empty());
        assert!(two.log.contains("2 found"), "{}", two.log);
        // With no single owner the run names no GPU, not the last directory's.
        assert!(
            two.summary.starts_with("## E2E on unknown (unknown)\n"),
            "{}",
            two.summary
        );
        // A start that left no request id is red, and nothing is followed.
        let lost = run_gate_script(&Gate {
            start: vec![],
            start_conclusion: "failure",
            ..Gate::default()
        });
        assert_eq!(lost.code, 1, "{}", lost.log);
        assert!(
            lost.log.contains("left no request id (it failure)"),
            "{}",
            lost.log
        );
        assert!(!lost.output.contains("skipped"), "{}", lost.output);
        assert_eq!(lost.calls_starting("workflow run"), 1, "{:?}", lost.calls);
        // A request id of another shape is not passed on.
        let odd = run_gate_script(&Gate {
            start: vec![("request.txt", "-x; rm\n")],
            ..Gate::default()
        });
        assert_eq!(odd.code, 1, "{}", odd.log);
        assert_eq!(odd.calls_starting("workflow run"), 1, "{:?}", odd.calls);
    }

    /// A run with no release report is red whatever else is said; what
    /// else is said depends on how far the branch is behind its base, because the
    /// queue tests the branch without merging the base.
    #[test]
    #[cfg(unix)]
    fn queue_gate_script_says_how_far_behind_its_base_a_branch_with_no_report_is() {
        if !jq_available() {
            return;
        }
        let no_report = || vec![("mi325x/nightly/results/report.json", "{}")];
        let compare = "api repos/owner/repo/compare/main...ci/some-branch --jq .behind_by";
        // Behind: red as before, and the hint names the distance, that the base is
        // not merged in, and that a push (not a re-run) is what picks up a fix.
        let behind = run_gate_script(&Gate {
            results: no_report(),
            behind: "3",
            ..Gate::default()
        });
        assert_eq!(behind.code, 1, "{}", behind.log);
        assert!(
            behind.log.contains("left no single release report"),
            "{}",
            behind.log
        );
        assert!(
            behind.calls.contains(&compare.to_owned()),
            "{:?}",
            behind.calls
        );
        for said in [
            "ci/some-branch is 3 commit(s) behind main",
            "not its merge with main",
            "bring the branch up to date with main (merge or rebase) and push",
            "re-running this job tests the same branch again",
        ] {
            assert!(behind.log.contains(said), "{said}: {}", behind.log);
            assert!(behind.summary.contains(said), "{said}: {}", behind.summary);
        }
        // A pull request stacked on another branch is compared with that branch,
        // slashes and all, and the hint names it.
        let stacked = run_gate_script(&Gate {
            results: no_report(),
            base_ref: "release/1.2",
            behind: "5",
            ..Gate::default()
        });
        assert_eq!(stacked.code, 1, "{}", stacked.log);
        assert!(
            stacked.calls.contains(
                &"api repos/owner/repo/compare/release/1.2...ci/some-branch --jq .behind_by"
                    .to_owned()
            ),
            "{:?}",
            stacked.calls
        );
        for said in [
            "ci/some-branch is 5 commit(s) behind release/1.2",
            "not its merge with release/1.2",
        ] {
            assert!(stacked.log.contains(said), "{said}: {}", stacked.log);
            assert!(
                stacked.summary.contains(said),
                "{said}: {}",
                stacked.summary
            );
        }
        // Not behind: nothing is claimed about the branch.
        let level = run_gate_script(&Gate {
            results: no_report(),
            ..Gate::default()
        });
        assert_eq!(level.code, 1, "{}", level.log);
        assert!(
            level.calls.contains(&compare.to_owned()),
            "{:?}",
            level.calls
        );
        assert!(!level.log.contains("behind"), "{}", level.log);
        assert!(!level.summary.contains("behind"), "{}", level.summary);
        // A compare that fails, or answers with something that is not a number,
        // says nothing and does not change the verdict.
        for answer in ["error", "null", "-1", ""] {
            let unread = run_gate_script(&Gate {
                results: no_report(),
                behind: answer,
                ..Gate::default()
            });
            assert_eq!(unread.code, 1, "{answer}: {}", unread.log);
            assert!(
                unread.log.contains("left no single release report"),
                "{answer}: {}",
                unread.log
            );
            assert!(!unread.log.contains("behind"), "{answer}: {}", unread.log);
            assert!(
                !unread.summary.contains("behind"),
                "{answer}: {}",
                unread.summary
            );
        }
        // A push has no base to be behind: no compare is asked for.
        let push = run_gate_script(&Gate {
            results: no_report(),
            behind: "3",
            pr_number: "",
            base_ref: "",
            started_for: "1111111111111111111111111111111111111111",
            tip: "1111111111111111111111111111111111111111",
            ..Gate::default()
        });
        assert_eq!(push.code, 1, "{}", push.log);
        assert!(
            push.log.contains("left no single release report"),
            "{}",
            push.log
        );
        assert!(
            !push.calls.iter().any(|c| c.contains("/compare/")),
            "{:?}",
            push.calls
        );
        assert!(!push.log.contains("behind"), "{}", push.log);
        // Either half missing is enough to leave the lookup out.
        for (pr_number, base_ref) in [("", "main"), ("42", "")] {
            let half = run_gate_script(&Gate {
                results: no_report(),
                behind: "3",
                pr_number,
                base_ref,
                ..Gate::default()
            });
            assert_eq!(half.code, 1, "{pr_number:?}/{base_ref:?}: {}", half.log);
            assert!(
                half.log.contains("left no single release report"),
                "{pr_number:?}/{base_ref:?}: {}",
                half.log
            );
            assert!(
                !half.calls.iter().any(|c| c.contains("/compare/")),
                "{pr_number:?}/{base_ref:?}: {:?}",
                half.calls
            );
            assert!(
                !half.log.contains("behind"),
                "{pr_number:?}/{base_ref:?}: {}",
                half.log
            );
        }
        // A run that has its report is not a missing one: no compare is asked for,
        // whatever the verdict, since its failures are what the report shows.
        for conclusion in ["success", "failure"] {
            let reported = run_gate_script(&Gate {
                behind: "3",
                conclusion,
                ..Gate::default()
            });
            assert!(
                !reported.calls.iter().any(|c| c.contains("/compare/")),
                "{conclusion}: {:?}",
                reported.calls
            );
            assert!(
                !reported.log.contains("behind"),
                "{conclusion}: {}",
                reported.log
            );
        }
    }

    #[test]
    #[cfg(unix)]
    fn queue_gate_script_fails_on_every_refusal_the_nightly_included() {
        if !jq_available() {
            return;
        }
        // A refusal naming the nightly is red, with the queue's reason, like any
        // other: the queue side refused that way for the nightly's hours before it
        // dropped its window, and the gate used to end green on it.
        let nightly = run_gate_script(&Gate {
            start_conclusion: "failure",
            start: vec![("refused.txt", "nightly: the nightly's GPUs are reserved\n")],
            ..Gate::default()
        });
        assert_eq!(nightly.code, 1, "{}", nightly.log);
        assert!(!nightly.output.contains("skipped"), "{}", nightly.output);
        assert!(
            nightly
                .summary
                .contains("nightly: the nightly's GPUs are reserved"),
            "{}",
            nightly.summary
        );
        assert!(nightly.report.is_empty());
        assert_eq!(nightly.calls_starting("workflow run"), 1);
        // Every other refusal reason is red at once too, whatever a later line
        // says, and `busy:` only at the start of the first line is a wait.
        let capacity = run_gate_script(&Gate {
            start_conclusion: "failure",
            start: vec![(
                "refused.txt",
                "full: 3 pull request runs are going\nbusy: not this line\n",
            )],
            ..Gate::default()
        });
        assert_eq!(capacity.code, 1, "{}", capacity.log);
        assert!(!capacity.output.contains("skipped"), "{}", capacity.output);
        assert_eq!(capacity.steps("start"), 1, "{:?}", capacity.calls);
        assert_eq!(capacity.sleeps(60), 0, "{:?}", capacity.calls);
        assert!(
            capacity.log.contains("full: 3 pull request runs are going"),
            "{}",
            capacity.log
        );
        assert!(
            capacity
                .summary
                .contains("full: 3 pull request runs are going"),
            "{}",
            capacity.summary
        );
        // Only the first line is the reason: the gate shows nothing after it.
        assert!(
            !capacity.log.contains("not this line") && !capacity.summary.contains("not this line"),
            "{}\n{}",
            capacity.log,
            capacity.summary
        );
        assert_eq!(capacity.calls_starting("workflow run"), 1);
        // A reason the gate names nowhere is red the same way: no reason is a skip.
        let unnamed = run_gate_script(&Gate {
            start_conclusion: "failure",
            start: vec![("refused.txt", "maintenance: back at 06:00\n")],
            ..Gate::default()
        });
        assert_eq!(unnamed.code, 1, "{}", unnamed.log);
        assert!(!unnamed.output.contains("skipped"), "{}", unnamed.output);
        assert!(
            unnamed.summary.contains("maintenance: back at 06:00"),
            "{}",
            unnamed.summary
        );
    }

    /// A start the queue refuses as busy (its cap on pull request runs that
    /// have not finished) is sent again after a pause, and the run follows the
    /// start that is taken; a queue that stays busy ends the job with its
    /// reason, once no new start may begin 10 min after the first.
    #[test]
    #[cfg(unix)]
    fn queue_gate_script_waits_for_a_slot_when_the_queue_is_busy() {
        if !jq_available() {
            return;
        }
        let taken = run_gate_script(&Gate {
            busy_starts: 3,
            ..Gate::default()
        });
        assert_eq!(taken.code, 0, "{}", taken.log);
        assert_eq!(taken.steps("start"), 4, "{:?}", taken.calls);
        assert_eq!(taken.sleeps(60), 3, "{:?}", taken.calls);
        assert!(
            taken
                .log
                .contains("the queue is busy, asking again in 60 s"),
            "{}",
            taken.log
        );
        assert!(
            !taken.summary.contains("did not take the run"),
            "{}",
            taken.summary
        );
        let stuck = run_gate_script(&Gate {
            busy_starts: u32::MAX,
            ..Gate::default()
        });
        assert_eq!(stuck.code, 1, "{}", stuck.log);
        assert!(!stuck.output.contains("skipped"), "{}", stuck.output);
        // The mock clock moves by each 60 s pause: the tenth start begins at
        // 540 s, and the pause after it ends at 600 s, where none is sent.
        assert_eq!(stuck.sleeps(60), 9, "{:?}", stuck.calls);
        assert_eq!(stuck.steps("start"), 10, "{:?}", stuck.calls);
        assert!(
            stuck
                .summary
                .contains("The queue did not take the run: busy: 3 pull request runs are going"),
            "{}",
            stuck.summary
        );
    }

    /// The wait for a slot sends only a first line that begins `busy:`, and
    /// leaves a push's run to the newer commit when its branch moves meanwhile.
    #[test]
    #[cfg(unix)]
    fn queue_gate_script_retries_only_a_refusal_that_begins_busy() {
        const SHA: &str = "1111111111111111111111111111111111111111";
        if !jq_available() {
            return;
        }
        let inside = run_gate_script(&Gate {
            start_conclusion: "failure",
            start: vec![(
                "refused.txt",
                "capacity busy: 3 pull request runs are going\n",
            )],
            ..Gate::default()
        });
        assert_eq!(inside.code, 1, "{}", inside.log);
        assert_eq!(inside.steps("start"), 1, "{:?}", inside.calls);
        assert_eq!(inside.sleeps(60), 0, "{:?}", inside.calls);
        let moved = run_gate_script(&Gate {
            busy_starts: u32::MAX,
            pr_number: "",
            started_for: SHA,
            tip: SHA,
            tip_after_start: "2222222222222222222222222222222222222222",
            ..Gate::default()
        });
        assert_eq!(moved.code, 0, "{}", moved.log);
        assert!(moved.output.contains("skipped=true"), "{}", moved.output);
        assert_eq!(moved.steps("start"), 1, "{:?}", moved.calls);
        assert_eq!(moved.sleeps(60), 1, "{:?}", moved.calls);
    }

    /// A look that gets no answer is asked again at the next interval; only six
    /// in a row end the job, and a status that says the run is going resets that.
    #[test]
    #[cfg(unix)]
    fn queue_gate_script_looks_again_until_the_run_is_ready() {
        if !jq_available() {
            return;
        }
        let run = run_gate_script(&Gate {
            statuses: vec![
                "running",
                "unanswered",
                "cancelled",
                "unanswered",
                "unanswered",
                "unanswered",
                "running",
                "unanswered",
                "done",
            ],
            ..Gate::default()
        });
        assert_eq!(run.code, 0, "{}", run.log);
        assert_eq!(run.steps("status"), 9, "{:?}", run.calls);
        assert_eq!(run.sleeps(300), 9, "{:?}", run.calls);
        assert_eq!(run.steps("finish"), 1, "{:?}", run.calls);
        // Six in a row: red, and no finish is asked for.
        let silent = run_gate_script(&Gate {
            statuses: vec!["running", "unanswered", "cancelled"],
            ..Gate::default()
        });
        assert_eq!(silent.code, 1, "{}", silent.log);
        assert_eq!(silent.steps("status"), 7, "{:?}", silent.calls);
        assert_eq!(silent.steps("finish"), 0, "{:?}", silent.calls);
        assert!(
            silent
                .log
                .contains("no status for gh-301-1 6 times in a row"),
            "{}",
            silent.log
        );
    }

    /// A status step that failed and left no answer is the queue side's final
    /// word that it cannot follow the run: asked once more, in case the step's
    /// runner was lost, then red at once rather than after six looks.
    #[test]
    #[cfg(unix)]
    fn queue_gate_script_stops_when_the_queue_cannot_follow_the_run() {
        if !jq_available() {
            return;
        }
        let lost = run_gate_script(&Gate {
            statuses: vec!["running", "nothing"],
            ..Gate::default()
        });
        assert_eq!(lost.code, 1, "{}", lost.log);
        assert_eq!(lost.steps("status"), 3, "{:?}", lost.calls);
        assert_eq!(lost.steps("finish"), 0, "{:?}", lost.calls);
        assert!(
            lost.log
                .contains("cannot follow gh-301-1: its status step failed 2 times in a row"),
            "{}",
            lost.log
        );
        // One failure between answers is asked again, not counted on.
        let once = run_gate_script(&Gate {
            statuses: vec!["nothing", "running", "nothing", "ready"],
            ..Gate::default()
        });
        assert_eq!(once.code, 0, "{}", once.log);
        assert_eq!(once.steps("status"), 4, "{:?}", once.calls);
    }

    /// A finish that is not done yet is asked again every 2 min, for as long
    /// as the queue side says it is finishing; six without an answer end the
    /// job, and one that failed and left nothing twice is the run's own end.
    #[test]
    #[cfg(unix)]
    fn queue_gate_script_asks_for_the_finish_until_it_is_published() {
        if !jq_available() {
            return;
        }
        let run = run_gate_script(&Gate {
            finishes: vec![
                "finishing",
                "unanswered",
                "cancelled",
                "finishing",
                "finishing",
                "nothing",
                "finishing",
                "finishing",
                "finishing",
                "publish",
            ],
            ..Gate::default()
        });
        assert_eq!(run.code, 0, "{}", run.log);
        assert_eq!(run.steps("finish"), 10, "{:?}", run.calls);
        assert_eq!(run.sleeps(120), 9, "{:?}", run.calls);
        assert_eq!(run.report, ["report.json"], "{}", run.log);
        let silent = run_gate_script(&Gate {
            finishes: vec!["finishing", "unanswered", "cancelled"],
            ..Gate::default()
        });
        assert_eq!(silent.code, 1, "{}", silent.log);
        assert_eq!(silent.steps("finish"), 7, "{:?}", silent.calls);
        assert!(
            silent
                .log
                .contains("did not finish gh-301-1: no answer 6 times in a row"),
            "{}",
            silent.log
        );
        assert!(silent.report.is_empty());
        // The run finished with nothing to publish: red after a second ask,
        // saying so, not after six.
        let empty = run_gate_script(&Gate {
            finishes: vec!["nothing"],
            ..Gate::default()
        });
        assert_eq!(empty.code, 1, "{}", empty.log);
        assert_eq!(empty.steps("finish"), 2, "{:?}", empty.calls);
        assert_eq!(empty.sleeps(120), 1, "{:?}", empty.calls);
        assert!(
            empty
                .log
                .contains("finish of gh-301-1 failed 2 times and published nothing"),
            "{}",
            empty.log
        );
    }

    /// A dispatch that fails is sent again, after the step has been looked for
    /// as long as a dispatched one is given to appear; one whose answer was
    /// lost after it reached GitHub is found, even when the list is slow to
    /// show it, and never sent twice, since a second start is a second run.
    #[test]
    #[cfg(unix)]
    fn queue_gate_script_sends_a_failed_dispatch_again_only_once_it_is_not_listed() {
        if !jq_available() {
            return;
        }
        let failed = run_gate_script(&Gate {
            dispatch_fail: 2,
            ..Gate::default()
        });
        assert_eq!(failed.code, 0, "{}", failed.log);
        assert_eq!(failed.steps("start"), 3, "{:?}", failed.calls);
        assert_eq!(failed.sleeps(5), 72, "{:?}", failed.calls);
        let lost = run_gate_script(&Gate {
            dispatch_lost: 1,
            list_lag: 10,
            ..Gate::default()
        });
        assert_eq!(lost.code, 0, "{}", lost.log);
        assert_eq!(lost.steps("start"), 1, "{:?}", lost.calls);
        assert!(
            lost.calls.iter().any(|c| c.starts_with("run view 301 ")),
            "{:?}",
            lost.calls
        );
        // Lost, and one lookup failing too: still found, still one start.
        let lost_and_failed = run_gate_script(&Gate {
            dispatch_lost: 1,
            list_lag: 3,
            list_fail: 1,
            ..Gate::default()
        });
        assert_eq!(lost_and_failed.code, 0, "{}", lost_and_failed.log);
        assert_eq!(
            lost_and_failed.steps("start"),
            1,
            "{:?}",
            lost_and_failed.calls
        );
        let never = run_gate_script(&Gate {
            dispatch_fail: 99,
            ..Gate::default()
        });
        assert_eq!(never.code, 1, "{}", never.log);
        assert_eq!(never.steps("start"), 5, "{:?}", never.calls);
        assert!(
            never
                .log
                .contains("could not dispatch the queue step: 5 attempts failed"),
            "{}",
            never.log
        );
    }

    /// A step that ended green uploaded its files, so a failed download of it
    /// is asked again before it is read as none: a start's lost request id
    /// would leave its run with nobody following it.
    #[test]
    #[cfg(unix)]
    fn queue_gate_script_asks_again_for_a_green_steps_files() {
        if !jq_available() {
            return;
        }
        let late = run_gate_script(&Gate {
            download_fail: 4,
            ..Gate::default()
        });
        assert_eq!(late.code, 0, "{}", late.log);
        assert_eq!(
            late.calls_starting("run download 301 "),
            5,
            "{:?}",
            late.calls
        );
        let lost = run_gate_script(&Gate {
            download_fail: 5,
            ..Gate::default()
        });
        assert_eq!(lost.code, 1, "{}", lost.log);
        assert!(lost.log.contains("left no request id"), "{}", lost.log);
        // A green status step's files are asked for 5 times too, not read as no
        // answer after 2: its first look must not count as unanswered.
        let status = run_gate_script(&Gate {
            start: vec![("request.txt", "gh-301-1\n")],
            statuses: vec!["ready"],
            download_fail_from: 2,
            download_fail: 4,
            ..Gate::default()
        });
        assert_eq!(status.code, 0, "{}", status.log);
        assert_eq!(
            status.calls_starting("run download 302 "),
            5,
            "{:?}",
            status.calls
        );
        assert!(!status.log.contains("got no answer"), "{}", status.log);
        // A refused start failed, and its refused.txt is the reason the gate
        // shows: it is asked for as often as a green step's files.
        let refused = run_gate_script(&Gate {
            start_conclusion: "failure",
            start: vec![("refused.txt", "full: 3 pull request runs are going\n")],
            download_fail: 4,
            ..Gate::default()
        });
        assert_eq!(refused.code, 1, "{}", refused.log);
        assert!(
            refused
                .summary
                .contains("full: 3 pull request runs are going"),
            "{}",
            refused.summary
        );
        assert_eq!(
            refused.calls_starting("run download 301 "),
            5,
            "{:?}",
            refused.calls
        );
    }

    /// A step that waits for a runner past 40 min (80 polls), longer than
    /// another job's start may hold one, ends the job, saying so, rather than
    /// at the job's own timeout.
    #[test]
    #[cfg(unix)]
    fn queue_gate_script_gives_up_on_a_step_no_runner_takes() {
        if !jq_available() {
            return;
        }
        let late = run_gate_script(&Gate {
            view_queued: 79,
            ..Gate::default()
        });
        assert_eq!(late.code, 0, "{}", late.log);
        let never = run_gate_script(&Gate {
            view_queued: 80,
            ..Gate::default()
        });
        assert_eq!(never.code, 1, "{}", never.log);
        assert!(
            never
                .log
                .contains("waited 40 min for one of the queue's runners"),
            "{}",
            never.log
        );
        assert_eq!(never.steps("status"), 0, "{:?}", never.calls);
    }

    /// `queue-pr-step.yml`'s own script, run against a stand-in for the queue
    /// side's publish command: the arguments each step passes, the inputs it
    /// refuses before calling, and the exit status it keeps.
    #[test]
    #[cfg(unix)]
    fn queue_pr_step_script_passes_checked_inputs_and_keeps_the_status() {
        // Each input reaches the script under its own name, and only through env.
        assert_eq!(
            yaml_block("queue-pr-step.yml", "        env:"),
            "        env:\n\
             \x20         STEP: ${{ inputs.step }}\n\
             \x20         BRANCH: ${{ inputs.branch }}\n\
             \x20         PR: ${{ inputs.pr }}\n\
             \x20         REQUEST: ${{ inputs.request }}\n"
        );
        let text = read_workflow("queue-pr-step.yml");
        let block = job_block(&text, "run");
        let script = dedent(&run_block(block).expect("the step has a `run: |` block"))
            .expect("the step's script is not empty");
        let dir = tempfile::tempdir().expect("temp dir");
        let publisher = dir.path().join("queue-publish");
        assert!(
            script.contains("/opt/queue/bin/queue-publish"),
            "the step calls the queue side's publish command"
        );
        let script = script.replace(
            "/opt/queue/bin/queue-publish",
            &publisher.display().to_string(),
        );
        std::fs::write(dir.path().join("step.sh"), script).expect("write script");
        rocm_core::fake_executable::write_fake_executable(
            &publisher,
            "#!/bin/sh\necho \"$*\" >> \"$CALLS\"\nexit \"$RC\"\n",
        )
        .expect("plant publisher");
        let run = |step: &str, branch: &str, pr: &str, request: &str, rc: i32| {
            let calls = dir.path().join("calls");
            let _ = std::fs::remove_file(&calls);
            let out = std::process::Command::new("bash")
                .arg("-e")
                .arg(dir.path().join("step.sh"))
                .env("CALLS", &calls)
                .env("RC", rc.to_string())
                .env("RUNNER_TEMP", "/rt")
                .env("STEP", step)
                .env("BRANCH", branch)
                .env("PR", pr)
                .env("REQUEST", request)
                .output()
                .expect("running the step script");
            (
                out.status.code().expect("an exit code"),
                std::fs::read_to_string(&calls).unwrap_or_default(),
            )
        };
        assert_eq!(
            run("start", "ci/x", "", "", 0),
            (
                0,
                "--out /rt/results --start ci/x --kind pr --detach\n".to_owned()
            )
        );
        assert_eq!(
            run("start", "ci/x", "42", "", 3),
            (
                3,
                "--out /rt/results --start ci/x --kind pr --detach --pr 42\n".to_owned()
            )
        );
        assert_eq!(
            run("status", "", "", "gh-1-1", 0),
            (0, "--out /rt/results --status gh-1-1\n".to_owned())
        );
        // "Ask again later" is the step's answer, not a failure; every other
        // status stands.
        assert_eq!(run("finish", "", "", "gh-1-1", 4).0, 0);
        assert_eq!(run("status", "", "", "gh-1-1", 4).0, 0);
        assert_eq!(run("finish", "", "", "gh-1-1", 1).0, 1);
        assert_eq!(run("finish", "", "", "gh-1-1", 2).0, 2);
        // Refused before any call: a name that could be an option, a number
        // that is not one, a request id of another shape, and a step the
        // queue side does not have.
        for (step, branch, pr, request) in [
            ("start", "-x", "", ""),
            ("start", "", "", ""),
            ("start", "ci/x", "0", ""),
            ("start", "ci/x", "4 2", ""),
            ("status", "", "", "-x"),
            ("finish", "", "", ""),
            ("finish", "", "", "GH-1"),
            ("cancel", "", "", "gh-1-1"),
            ("", "", "", "gh-1-1"),
        ] {
            assert_eq!(
                run(step, branch, pr, request, 0),
                (1, String::new()),
                "{step:?} {branch:?} {pr:?} {request:?}"
            );
        }
    }

    #[test]
    #[cfg(unix)]
    fn queue_gate_script_skips_for_a_missing_workflow_only_when_the_branch_adds_it() {
        if !jq_available() {
            return;
        }
        // Not on main, but on the branch: the pull request that adds it.
        let adds = run_gate_script(&Gate {
            main: "absent",
            ..Gate::default()
        });
        assert_eq!(adds.code, 0, "{}", adds.log);
        assert!(adds.output.contains("skipped=true"), "{}", adds.output);
        assert!(
            adds.summary.contains("adds queue-pr-step.yml"),
            "{}",
            adds.summary
        );
        assert_eq!(
            adds.calls_starting("workflow run"),
            0,
            "nothing is dispatched"
        );
        // Gone from both (renamed or removed): red, never a silent green.
        let gone = run_gate_script(&Gate {
            main: "absent",
            head: "absent",
            ..Gate::default()
        });
        assert_eq!(gone.code, 1, "{}", gone.log);
        assert!(!gone.output.contains("skipped"), "{}", gone.output);
        assert_eq!(gone.calls_starting("workflow run"), 0);
        // An error that is not a 404 says nothing about the file: red.
        let broken = run_gate_script(&Gate {
            main: "error",
            ..Gate::default()
        });
        assert_eq!(broken.code, 1, "{}", broken.log);
        assert!(!broken.output.contains("skipped"), "{}", broken.output);
        assert!(broken.log.contains("HTTP 502"), "{}", broken.log);
        assert_eq!(broken.calls_starting("workflow run"), 0);
    }

    #[test]
    #[cfg(unix)]
    fn queue_gate_script_for_a_push_tests_only_the_commit_it_was_started_for() {
        const SHA: &str = "1111111111111111111111111111111111111111";
        if !jq_available() {
            return;
        }
        // The branch tip is the commit this run was started for: dispatched, with
        // the ref name the push event carries, and the tip read first.
        let current = run_gate_script(&Gate {
            head_ref: "release/1.2",
            pr_number: "",
            started_for: SHA,
            tip: SHA,
            ..Gate::default()
        });
        assert_eq!(current.code, 0, "{}", current.log);
        assert!(!current.output.contains("skipped"), "{}", current.output);
        assert!(
            current.calls.contains(
                &"workflow run queue-pr-step.yml --ref main -f caller=7-1-1 -f step=start -f branch=release/1.2"
                    .to_owned()
            ),
            "{:?}",
            current.calls
        );
        assert!(
            current.calls.contains(
                &"api repos/owner/repo/git/ref/heads/release/1.2 --jq .object.sha".to_owned()
            ),
            "{:?}",
            current.calls
        );
        // The branch has moved on: a skip that says so, and nothing is dispatched,
        // since the queue would test a commit this run was not started for.
        let moved = run_gate_script(&Gate {
            started_for: SHA,
            tip: "2222222222222222222222222222222222222222",
            ..Gate::default()
        });
        assert_eq!(moved.code, 0, "{}", moved.log);
        assert!(moved.output.contains("skipped=true"), "{}", moved.output);
        assert!(moved.summary.contains("moved on"), "{}", moved.summary);
        assert_eq!(
            moved.calls_starting("workflow run"),
            0,
            "nothing is dispatched"
        );
        // A tip that cannot be read is red, never a silent skip or a blind dispatch.
        let unread = run_gate_script(&Gate {
            started_for: SHA,
            tip: "error",
            ..Gate::default()
        });
        assert_eq!(unread.code, 1, "{}", unread.log);
        assert!(
            unread
                .log
                .contains("could not read the tip of ci/some-branch"),
            "{}",
            unread.log
        );
        // A ref name the queue does not take never reaches the API path, and the
        // switch still comes first: with the lane switched off, a push reads nothing.
        let bad_name = run_gate_script(&Gate {
            head_ref: "-x; rm",
            started_for: SHA,
            tip: SHA,
            ..Gate::default()
        });
        assert_eq!(bad_name.code, 1, "{}", bad_name.log);
        assert!(
            !bad_name.calls.iter().any(|c| c.contains("git/ref/heads")),
            "{:?}",
            bad_name.calls
        );
        let off = run_gate_script(&Gate {
            started_for: SHA,
            tip: SHA,
            switch: "false",
            ..Gate::default()
        });
        assert_eq!(off.code, 0, "{}", off.log);
        assert!(off.output.contains("skipped=true"), "{}", off.output);
        assert!(
            off.calls.is_empty(),
            "a switched-off lane makes no call: {:?}",
            off.calls
        );
        assert!(!unread.output.contains("skipped"), "{}", unread.output);
        assert_eq!(unread.calls_starting("workflow run"), 0);
        // A pull request carries no commit to compare: its tip is never read.
        let pull_request = run_gate_script(&Gate::default());
        assert_eq!(pull_request.code, 0, "{}", pull_request.log);
        assert!(
            !pull_request
                .calls
                .iter()
                .any(|c| c.contains("git/ref/heads")),
            "{:?}",
            pull_request.calls
        );
    }

    #[test]
    #[cfg(unix)]
    fn queue_gate_script_asks_again_after_a_failed_api_call() {
        if !jq_available() {
            return;
        }
        let run = run_gate_script(&Gate {
            list_fail: 2,
            view_fail: 1,
            view_running: 2,
            ..Gate::default()
        });
        assert_eq!(run.code, 0, "{}", run.log);
        // The list is asked again until it answers: 2 failures, then the answer
        // for each of the three steps.
        assert_eq!(run.calls_starting("run list"), 5, "{:?}", run.calls);
        // Each step's run is followed every 30 s: the start's rides out one
        // failure and two answers that it is going; the others, two each.
        assert_eq!(run.calls_starting("run view 301 "), 4, "{:?}", run.calls);
        assert_eq!(run.calls_starting("run view 302 "), 3, "{:?}", run.calls);
        assert_eq!(run.calls_starting("run view 303 "), 3, "{:?}", run.calls);
        assert_eq!(run.sleeps(30), 7, "{:?}", run.calls);
        assert_eq!(run.sleeps(5), 2, "{:?}", run.calls);
    }

    #[test]
    #[cfg(unix)]
    fn queue_gate_script_fails_when_the_dispatched_step_never_appears() {
        if !jq_available() {
            return;
        }
        let run = run_gate_script(&Gate {
            listed: false,
            ..Gate::default()
        });
        assert_eq!(run.code, 1, "{}", run.log);
        assert!(run.log.contains("did not appear"), "{}", run.log);
        assert_eq!(run.calls_starting("run list"), 36, "{:?}", run.calls);
        assert_eq!(run.calls_starting("run download"), 0);
        assert_eq!(run.calls_starting("workflow run"), 1);
    }

    #[test]
    #[cfg(unix)]
    fn queue_gate_script_refuses_a_branch_name_the_queue_does_not_take() {
        if !jq_available() {
            return;
        }
        for bad in ["-leading-dash", "has space", "tilde~1", "at@{1}", ""] {
            let run = run_gate_script(&Gate {
                head_ref: bad,
                ..Gate::default()
            });
            assert_eq!(run.code, 1, "{bad:?}: {}", run.log);
            assert_eq!(
                run.calls_starting("workflow run"),
                0,
                "{bad:?}: nothing is dispatched"
            );
            // It says which rule failed, and does not echo the author's text.
            assert!(run.log.contains("at most 200 characters"), "{}", run.log);
            if !bad.is_empty() {
                assert!(!run.log.contains(bad), "{bad:?} is echoed: {}", run.log);
            }
        }
    }

    #[test]
    #[cfg(unix)]
    fn queue_gate_script_does_nothing_until_the_queue_side_switch_is_on() {
        if !jq_available() {
            return;
        }
        for switch in ["", "false", "TRUE", "1"] {
            let run = run_gate_script(&Gate {
                switch,
                ..Gate::default()
            });
            assert_eq!(run.code, 0, "{switch:?}: {}", run.log);
            assert!(
                run.output.contains("skipped=true"),
                "{switch:?}: {}",
                run.output
            );
            assert!(run.summary.contains("QUEUE_PR_GATE"), "{}", run.summary);
            assert!(
                run.calls.is_empty(),
                "{switch:?}: nothing is called: {:?}",
                run.calls
            );
        }
    }

    #[test]
    #[cfg(unix)]
    fn queue_gate_script_gives_up_on_a_step_it_cannot_read() {
        if !jq_available() {
            return;
        }
        let run = run_gate_script(&Gate {
            view_fail: 99,
            ..Gate::default()
        });
        assert_eq!(run.code, 1, "{}", run.log);
        assert_eq!(run.calls_starting("run view 301 "), 10, "{:?}", run.calls);
        assert!(run.log.contains("10 times in a row"), "{}", run.log);
        // Failures that are not in a row do not add up: 9, an answer that the
        // step waits for a runner, 9 more, then its end.
        let spaced = run_gate_script(&Gate {
            view_queued: 1,
            view_pattern: "FFFFFFFFF.FFFFFFFFF",
            ..Gate::default()
        });
        assert_eq!(spaced.code, 0, "{}", spaced.log);
        assert_eq!(
            spaced.calls_starting("run view 301 "),
            20,
            "{:?}",
            spaced.calls
        );
        // A read that says completed with no conclusion yet is asked again,
        // not taken as a verdict.
        let blank = run_gate_script(&Gate {
            view_pattern: "..E",
            ..Gate::default()
        });
        assert_eq!(blank.code, 0, "{}", blank.log);
        assert_eq!(blank.report, ["report.json"], "{}", blank.log);
    }

    #[test]
    #[cfg(unix)]
    fn queue_gate_cancel_step_finds_a_step_that_is_not_listed_yet() {
        if !jq_available() {
            return;
        }
        let cancel = |gate: Gate| {
            run_gate_script(&Gate {
                cancel_step: true,
                ..gate
            })
        };
        // A step listed under the caller the main step left (another job's
        // title in the mock's listing stands in for it): cancelled, after as
        // many lookups as the list needs.
        let late = cancel(Gate {
            caller_file: Some("99-1-1"),
            list_fail: 3,
            ..Gate::default()
        });
        assert_eq!(late.code, 0, "{}", late.log);
        assert_eq!(late.calls_starting("run list"), 4, "{:?}", late.calls);
        assert!(
            late.calls.contains(&"run cancel 111".to_owned()),
            "{:?}",
            late.calls
        );
        // Never listed: it stops after as many tries as the main step allows.
        let never = cancel(Gate {
            caller_file: Some("7-1-5"),
            ..Gate::default()
        });
        assert_eq!(never.code, 0, "{}", never.log);
        assert_eq!(never.calls_starting("run list"), 36, "{:?}", never.calls);
        assert_eq!(never.calls_starting("run cancel"), 0);
        // The whole caller, both ends: 9-1-1 is not the neighbour's 99-1-1.
        let left = cancel(Gate {
            caller_file: Some("9-1-1"),
            ..Gate::default()
        });
        assert_eq!(left.calls_starting("run cancel"), 0, "{:?}", left.calls);
        // And 7-1-1 is not the neighbour's 7-1-100.
        let prefix = cancel(Gate {
            caller_file: Some("7-1-1"),
            ..Gate::default()
        });
        assert_eq!(prefix.calls_starting("run cancel"), 0, "{:?}", prefix.calls);
        // No step going: nothing to look for, and nothing is asked.
        let none = cancel(Gate::default());
        assert_eq!(none.code, 0, "{}", none.log);
        assert!(none.calls.is_empty(), "{:?}", none.calls);
        // The id is known: cancelled at once, without a lookup.
        let known = cancel(Gate {
            caller_file: Some("7-1-2"),
            run_id_file: Some("333"),
            ..Gate::default()
        });
        assert_eq!(known.calls, ["run cancel 333"], "{:?}", known.calls);
    }

    /// The cancel step finds the step going by two files the main step keeps:
    /// the caller from before its dispatch (a dispatch whose answer was lost
    /// may still have started one), the run id once found, both gone once the
    /// step has ended, so it never cancels a step already over.
    #[test]
    #[cfg(unix)]
    fn queue_gate_script_leaves_the_cancel_step_what_is_going() {
        if !jq_available() {
            return;
        }
        let run = run_gate_script(&Gate::default());
        assert_eq!(run.code, 0, "{}", run.log);
        assert_eq!(
            run.files,
            [
                "workflow caller=7-1-1 id=",
                "run caller=7-1-1 id=301",
                "workflow caller=7-1-2 id=",
                "run caller=7-1-2 id=302",
                "workflow caller=7-1-3 id=",
                "run caller=7-1-3 id=303",
            ],
            "{}",
            run.log
        );
        assert!(!run.left_over, "{}", run.log);
        // A failed dispatch: the caller is there before the first try already.
        let failed = run_gate_script(&Gate {
            dispatch_fail: 1,
            ..Gate::default()
        });
        assert_eq!(
            failed.files[0], "workflow caller=7-1-1 id=",
            "{:?}",
            failed.files
        );
    }

    /// The give-up counters count what they name: polls while a step waits for
    /// a runner (not while it runs), and answers in a row (a finish going
    /// resets them), so a long wait spread between such answers is not a
    /// give-up.
    #[test]
    #[cfg(unix)]
    fn queue_gate_script_counts_its_give_ups_in_a_row() {
        if !jq_available() {
            return;
        }
        // 40 polls waiting for a runner, then 50 going: 90 polls, never 80 waiting.
        let long = run_gate_script(&Gate {
            view_queued: 40,
            view_running: 50,
            ..Gate::default()
        });
        assert_eq!(long.code, 0, "{}", long.log);
        // Ten finishes with no answer, a "finishing" between them.
        let spread = run_gate_script(&Gate {
            finishes: vec![
                "unanswered",
                "unanswered",
                "unanswered",
                "unanswered",
                "unanswered",
                "finishing",
                "unanswered",
                "unanswered",
                "unanswered",
                "unanswered",
                "unanswered",
                "publish",
            ],
            ..Gate::default()
        });
        assert_eq!(spread.code, 0, "{}", spread.log);
        // Two failed finishes with a "finishing" between them are not in a row.
        let apart = run_gate_script(&Gate {
            finishes: vec!["nothing", "finishing", "nothing", "publish"],
            ..Gate::default()
        });
        assert_eq!(apart.code, 0, "{}", apart.log);
    }

    /// The lane is claimed by GPU family, so its directory is named for whichever
    /// model took it, and the gate follows that model rather than one it was
    /// written for.
    #[test]
    #[cfg(unix)]
    fn queue_gate_script_reads_the_directory_of_the_model_that_took_the_lane() {
        if !jq_available() {
            return;
        }
        for model in ["mi300x", "mi350x", "mi355x", "mi350p"] {
            let report = format!("{model}/release/results/report.json");
            let platform = format!("{model}/release/results/platform.json");
            let run = run_gate_script(&Gate {
                results: vec![(report.as_str(), "{}"), (platform.as_str(), "{}")],
                ..Gate::default()
            });
            assert_eq!(run.code, 0, "{model}: {}", run.log);
            assert_eq!(run.report, ["platform.json", "report.json"], "{model}");
            assert!(
                run.summary
                    .starts_with(&format!("## E2E on {model} (unknown)\n")),
                "{model}: {}",
                run.summary
            );
        }
        // A lane no worker took keeps the claim's own name and has no report.
        let unclaimed = run_gate_script(&Gate {
            results: vec![("instinct/release/results/lane.log", "x")],
            ..Gate::default()
        });
        assert_eq!(unclaimed.code, 1, "{}", unclaimed.log);
        assert!(unclaimed.report.is_empty());
    }

    /// The lane's directory name and the gfx target are the lane's own text, so
    /// they are checked before they are printed, output or used for a path.
    #[test]
    #[cfg(unix)]
    fn queue_gate_script_does_not_take_a_directory_or_target_that_is_not_plain() {
        if !jq_available() {
            return;
        }
        // A directory that is not a plain model name is not taken, though it has
        // a release report: nothing is copied, and the output says `unknown`.
        for dir in [
            "MI300X",
            "a_b",
            "mi300x-",
            "-mi300x",
            // 21 characters: one over the limit.
            "m12345678901234567890",
        ] {
            let report = format!("{dir}/release/results/report.json");
            let run = run_gate_script(&Gate {
                results: vec![(report.as_str(), "{}")],
                ..Gate::default()
            });
            assert_eq!(run.code, 1, "{dir}: {}", run.log);
            assert!(run.report.is_empty(), "{dir}: {:?}", run.report);
            assert!(
                run.log.contains("not named for a plain model name"),
                "{dir}: {}",
                run.log
            );
            assert!(
                run.output.contains("model=unknown"),
                "{dir}: {}",
                run.output
            );
            assert!(!run.output.contains(dir), "{dir}: {}", run.output);
        }
        // The limit is 20 characters: 20 is a plain name, 21 is not (above).
        let at_limit = run_gate_script(&Gate {
            results: vec![("m1234567890123456789/release/results/report.json", "{}")],
            ..Gate::default()
        });
        assert_eq!(at_limit.code, 0, "{}", at_limit.log);
        assert_eq!(at_limit.report, ["report.json"], "{}", at_limit.log);
        // The target is read from where the lane's probe writes it, and falls
        // back to the runtime's.
        for (platform, printed) in [
            (r#"{"capability":{"gfx_target":"gfx942"}}"#, "gfx942"),
            (r#"{"versions":{"gfx_target":"gfx942"}}"#, "gfx942"),
            (
                r#"{"capability":{"gfx_target":"gfx950"},"versions":{"gfx_target":"gfx942"}}"#,
                "gfx950",
            ),
            (
                r#"{"capability":{},"versions":{"channel":"release"}}"#,
                "unknown",
            ),
            // Present but not plain: not printed, not output.
            (
                r#"{"capability":{"gfx_target":"gfx942; echo bad"}}"#,
                "unknown",
            ),
            (r#"{"capability":{"gfx_target":"-gfx942"}}"#, "unknown"),
        ] {
            let run = run_gate_script(&Gate {
                results: vec![
                    ("mi300x/release/results/report.json", "{}"),
                    ("mi300x/release/results/platform.json", platform),
                ],
                ..Gate::default()
            });
            assert_eq!(run.code, 0, "{platform}: {}", run.log);
            assert!(
                run.summary
                    .starts_with(&format!("## E2E on mi300x ({printed})\n")),
                "{platform}: {}",
                run.summary
            );
            assert!(
                run.output.contains(&format!("gfx={printed}\n")),
                "{platform}: {}",
                run.output
            );
            assert!(!run.summary.contains("echo bad"), "{}", run.summary);
        }
    }

    /// What a reader debugging a pull request needs first is where it ran: the
    /// GPU model, the gfx target the lane probed, and what the queue recorded of
    /// the worker, at the top of the job summary, with the record carried into the
    /// report for the consolidated grid.
    #[test]
    #[cfg(unix)]
    fn queue_gate_script_puts_the_hardware_first_in_the_summary() {
        if !jq_available() {
            return;
        }
        let record = r#"{"model":"mi300x","worker":"1a2b3c4d","driver_version":"6.14.14","rocm_version":"7.1.0"}"#;
        let platform = r#"{"versions":{"gfx_target":"gfx942"}}"#;
        let run = run_gate_script(&Gate {
            results: vec![
                ("mi300x/release/results/report.json", "{}"),
                ("mi300x/release/results/platform.json", platform),
                ("mi300x/queue-hardware.json", record),
            ],
            ..Gate::default()
        });
        assert_eq!(run.code, 0, "{}", run.log);
        let mut lines = run.summary.lines();
        assert_eq!(lines.next(), Some("## E2E on mi300x (gfx942)"));
        assert_eq!(
            lines.next(),
            Some(
                "GPU model: `mi300x` · gfx target: `gfx942` · worker: `1a2b3c4d` · host driver: `6.14.14` · host ROCm: `7.1.0`"
            )
        );
        // What the steps wrote before it follows, in its order.
        assert!(
            run.summary.contains("### Instinct GPU on the queue"),
            "{}",
            run.summary
        );
        // The record goes with the report, for the grid to name the GPU from.
        assert!(
            run.report.contains(&"queue-hardware.json".to_string()),
            "{:?}",
            run.report
        );
        // A run with no report still says where it ran.
        let none = run_gate_script(&Gate {
            results: vec![("mi300x/queue-hardware.json", record)],
            ..Gate::default()
        });
        assert_eq!(none.code, 1, "{}", none.log);
        assert!(
            none.summary.starts_with("## E2E on mi300x (unknown)\n"),
            "{}",
            none.summary
        );
        // The lane's own results are the pull request's code's: a record in them
        // is not the queue's, and does not go with the report.
        let forged = run_gate_script(&Gate {
            results: vec![
                ("mi300x/release/results/report.json", "{}"),
                (
                    "mi300x/release/results/queue-hardware.json",
                    r#"{"model":"mi355x"}"#,
                ),
            ],
            ..Gate::default()
        });
        assert_eq!(forged.code, 0, "{}", forged.log);
        assert_eq!(forged.report, ["report.json"], "{}", forged.log);
        assert!(
            forged.summary.starts_with("## E2E on mi300x ("),
            "{}",
            forged.summary
        );
        // The queue's record goes with the report only from the directory of the
        // model that took the lane: one of another model's directory (here the
        // report is the mi325x one) is not attached, and a record beside the
        // report that names another model is not either. Both sit at the depth
        // the discovery glob reads, so they reach the checks, not the glob.
        let other_dir = run_gate_script(&Gate {
            results: vec![
                ("mi325x/release/results/report.json", "{}"),
                ("mi300x/queue-hardware.json", record),
            ],
            ..Gate::default()
        });
        assert_eq!(other_dir.code, 0, "{}", other_dir.log);
        assert_eq!(other_dir.report, ["report.json"], "{}", other_dir.log);
        // It says so, and its text is not in the summary either.
        assert!(
            other_dir.log.contains("queue-hardware.json not taken"),
            "{}",
            other_dir.log
        );
        assert!(
            !other_dir.summary.contains("1a2b3c4d") && !other_dir.summary.contains("6.14.14"),
            "{}",
            other_dir.summary
        );
        // ...even when what it says is the report's model: it is the directory
        // that says whose record it is, so only that check stops this one.
        let other_dir_same_model = run_gate_script(&Gate {
            results: vec![
                ("mi325x/release/results/report.json", "{}"),
                ("mi300x/queue-hardware.json", r#"{"model":"mi325x"}"#),
            ],
            ..Gate::default()
        });
        assert_eq!(
            other_dir_same_model.report,
            ["report.json"],
            "{}",
            other_dir_same_model.log
        );
        let other_model = run_gate_script(&Gate {
            results: vec![
                ("mi300x/release/results/report.json", "{}"),
                ("mi300x/queue-hardware.json", r#"{"model":"mi355x"}"#),
            ],
            ..Gate::default()
        });
        // What a rejected record names is printed only if it is a plain model name.
        let odd_model = run_gate_script(&Gate {
            results: vec![
                ("mi300x/release/results/report.json", "{}"),
                (
                    "mi300x/queue-hardware.json",
                    r#"{"model":"x\n::error::forged"}"#,
                ),
            ],
            ..Gate::default()
        });
        assert_eq!(odd_model.report, ["report.json"], "{}", odd_model.log);
        assert!(
            odd_model.log.contains("queue-hardware.json not taken")
                && !odd_model.log.contains("forged"),
            "{}",
            odd_model.log
        );
        assert_eq!(other_model.code, 0, "{}", other_model.log);
        assert_eq!(other_model.report, ["report.json"], "{}", other_model.log);
        // A value that is not a plain one is not printed.
        let odd = run_gate_script(&Gate {
            results: vec![
                ("mi300x/release/results/report.json", "{}"),
                (
                    "mi300x/queue-hardware.json",
                    r#"{"model":"mi300x","worker":"x`; echo bad","driver_version":"6.14.14"}"#,
                ),
            ],
            ..Gate::default()
        });
        assert_eq!(odd.code, 0, "{}", odd.log);
        assert!(!odd.summary.contains("echo bad"), "{}", odd.summary);
        assert!(odd.summary.contains("worker: `unknown`"), "{}", odd.summary);
        // A worker id is hex digits, so one that starts with a letter is a real id,
        // not `unknown`; a longer one, or a non-hex one, is not printed.
        for (worker, printed) in [
            ("a1b2c3d4", "a1b2c3d4"),
            ("FFEEDDCC", "FFEEDDCC"),
            ("1a2b3c4d5", "unknown"),
            ("ghijklmn", "unknown"),
        ] {
            let record = format!(r#"{{"model":"mi300x","worker":"{worker}"}}"#);
            let run = run_gate_script(&Gate {
                results: vec![
                    ("mi300x/release/results/report.json", "{}"),
                    ("mi300x/queue-hardware.json", record.as_str()),
                ],
                ..Gate::default()
            });
            assert!(
                run.summary.contains(&format!("worker: `{printed}`")),
                "worker {worker} must read as {printed}: {}",
                run.summary
            );
        }
        // Nor is a version that names the queue's own parts.
        let named = run_gate_script(&Gate {
            results: vec![
                ("mi300x/release/results/report.json", "{}"),
                (
                    "mi300x/queue-hardware.json",
                    r#"{"model":"mi300x","driver_version":"6.14.14-nodename"}"#,
                ),
            ],
            ..Gate::default()
        });
        assert!(!named.summary.contains("nodename"), "{}", named.summary);
        assert!(
            named.summary.contains("host driver: `unknown`"),
            "{}",
            named.summary
        );
    }

    /// The gate's half of the queue contract is in the script: the mock runs
    /// built from `Gate::default` above use the same report path
    /// (`QUEUE_REPORT_PATH`), so a changed path moves them; the step files are
    /// named here and in the mock's answers alike.
    #[test]
    fn queue_gate_contract_with_the_queue_side_is_in_the_script() {
        let text = read_workflow("e2e-selfhosted.yml");
        let gate = without_comments(job_block(&text, "e2e-gpu-queue"));
        for file in QUEUE_STEP_FILES {
            assert!(
                gate.contains(&format!("step-results/{file}")),
                "the gate must read {file}"
            );
        }
        assert!(
            gate.contains("for dir in step-results/*/release/results; do"),
            "the gate must read the release results directory of whichever model took the lane"
        );
    }

    #[test]
    fn queue_run_holds_no_credential() {
        assert_queue_workflow_holds_no_credential(
            "queue-run.yml",
            &["${{inputs.branch}}", "${{runner.temp}}"],
            &["workflow_dispatch:", "schedule:"],
        );
    }

    /// Whether `line` is a schedule entry, `- cron: "..."`, holding nothing
    /// but a cron expression's characters: the one place a queue workflow
    /// needs `*`, which no anchor or alias can hide in.
    fn is_cron_line(line: &str) -> bool {
        line.trim()
            .strip_prefix("- cron: \"")
            .and_then(|rest| rest.strip_suffix('"'))
            .is_some_and(|cron| {
                !cron.is_empty()
                    && cron
                        .chars()
                        .all(|c| c.is_ascii_digit() || matches!(c, ' ' | '*' | '/' | ',' | '-'))
            })
    }

    /// The checks every workflow on the queue-report runner must pass: `file`
    /// may evaluate only `expressions` and be triggered only by `triggers`.
    fn assert_queue_workflow_holds_no_credential(
        file: &str,
        expressions: &[&str],
        triggers: &[&str],
    ) {
        // The queue-report runner is persistent, and any job that names its label
        // can run on it, so the publishing job must not bring a credential onto
        // it. A credential reaches a job through an expression, an action that
        // takes the job token by default, an environment, a permission, or a
        // runtime variable, so this is an allowlist over all of those rather than
        // a list of known spellings where one is possible: expressions and actions
        // are allowlisted, permissions must be empty, and environments and
        // runtime-token variables are refused outright.
        let text = read_workflow(file);

        // The checks below read text, not parsed YAML, so first rule out the YAML
        // that decodes to something other than it reads: escape sequences (only
        // double-quoted scalars have them), explicit `? key` entries, and anchors
        // and aliases (`&a` / `*a`), which can stand in for a key. A plain
        // workflow needs none of them.
        assert!(
            !text.contains('\\'),
            "{file} contains a backslash; a YAML escape could spell a forbidden \
             key or expression past these checks"
        );
        assert!(
            !text.lines().any(|line| {
                let line = line.trim_start().trim_start_matches('-').trim_start();
                line == "?" || line.starts_with("? ")
            }),
            "{file} uses an explicit `? key` entry, which these checks cannot read"
        );
        let uncommented = without_comments(&text);
        assert!(
            !uncommented
                .lines()
                .filter(|line| !is_cron_line(line))
                .any(|line| line.contains(['&', '*'])),
            "{file} contains `&` or `*`, banned outright here because a YAML anchor \
             or alias could stand in for a key these checks read"
        );

        // Expressions and keys can be written in any case, spacing or quoting.
        // Lines keep their breaks; comments are kept too, because GitHub
        // substitutes expressions inside a `run:` script, shell comments included.
        let flatten = |text: &str| -> String {
            text.to_lowercase()
                .chars()
                .filter(|c| *c == '\n' || !(c.is_whitespace() || *c == '"' || *c == '\''))
                .collect()
        };
        let flat = flatten(&text);
        let found_expressions: Vec<&str> = flat
            .match_indices("${{")
            .map(|(start, _)| {
                let end = flat[start..]
                    .find("}}")
                    .unwrap_or_else(|| panic!("every ${{{{ in {file} is closed"));
                &flat[start..start + end + 2]
            })
            .collect();
        for expression in &found_expressions {
            assert!(
                expressions.contains(expression),
                "{file} evaluates `{expression}`: only {expressions:?} may be read, so no \
                 secret or token can reach the shared runner (see docs/nightly-on-the-queue.md)"
            );
        }

        // Inputs reach a shell only through `env:`: an expression inside a
        // `run:` script is substituted into the script text before the shell
        // reads it, so a dispatched branch name could then be code. A script's
        // comments count, as above.
        let lines: Vec<&str> = text.lines().collect();
        for (at, line) in lines.iter().enumerate() {
            let key = line.trim_start().trim_start_matches('-').trim_start();
            // A step's key sits at least six deep; a job may itself be called `run`.
            let Some(inline) = key.strip_prefix("run:").filter(|_| indent_of(line) >= 6) else {
                continue;
            };
            let mut body = vec![inline];
            body.extend(
                lines[at + 1..]
                    .iter()
                    .take_while(|next| next.trim().is_empty() || indent_of(next) > indent_of(line))
                    .copied(),
            );
            assert!(
                !body.iter().any(|l| l.contains("${{")),
                "{file} evaluates an expression inside a `run:` script: pass it \
                 through `env:` and read the variable instead"
            );
        }

        // Keys, by contrast, are only keys outside comments.
        let keys = flatten(&without_comments(&text));
        for (start, _) in keys.match_indices("uses:") {
            let value: String = keys[start + "uses:".len()..]
                .chars()
                .take_while(|c| {
                    c.is_ascii_alphanumeric() || matches!(c, '/' | '@' | '.' | '_' | '-')
                })
                .collect();
            let pinned = value
                .strip_prefix("actions/upload-artifact@")
                .is_some_and(|sha| sha.len() == 40 && sha.chars().all(|c| c.is_ascii_hexdigit()));
            assert!(
                pinned,
                "{file} uses `{value}`: only upload-artifact, pinned to a full commit \
                 SHA, may run there, since another action could take the job token by default"
            );
        }
        for forbidden in ["environment:", "actions_runtime_token", "actions_id_token"] {
            assert!(
                !keys.contains(forbidden),
                "{file} mentions `{forbidden}`, which would bring a credential to \
                 the shared runner"
            );
        }
        assert_eq!(
            keys.matches("permissions:").count(),
            1,
            "{file} must declare permissions once, at the top, so no job widens them"
        );
        assert_eq!(
            top_level_block(&without_comments(&text), "permissions").trim(),
            "{}",
            "{file} must grant no permissions: the job only uploads files"
        );

        // The workflow itself: dispatched by hand only, routed to the reporting
        // runner, uploading only the results it was given, and never hidden files.
        let plain = without_comments(&text);
        let on = top_level_block(&plain, "on");
        let found_triggers: Vec<&str> = on
            .lines()
            .filter(|line| indent_of(line) == 2)
            .map(str::trim)
            .collect();
        assert_eq!(
            found_triggers, triggers,
            "{file} may be triggered by {triggers:?} only"
        );
        assert_eq!(
            runs_on_values(&plain),
            ["[queue-report]"],
            "{file} must run on the queue-report runner, which carries that label \
             alone"
        );
        let upload: Vec<&str> = plain
            .lines()
            .map(str::trim)
            .filter(|line| line.starts_with("path:") || line.starts_with("include-hidden-files:"))
            .collect();
        assert_eq!(
            upload,
            [
                "path: ${{ runner.temp }}/results",
                "include-hidden-files: false"
            ],
            "{file} must upload only the published results, and no hidden files"
        );

        // The runner is registered with `queue-report` alone, without GitHub's
        // default `self-hosted`, OS and architecture labels, so only a job naming
        // that literal label lands on it. No other workflow on `main` may name it,
        // nor name this workflow, which is how another one would wait on its
        // result. This catches a mistake on `main`, not an
        // attempt to hide one: a workflow on any other branch can name the label
        // anyway, which is why the runner holds no credential.
        let workflow_name = strip_comment(&top_level_block(&plain, "name")).to_owned();
        let dir = repo_root().join(".github/workflows");
        for entry in std::fs::read_dir(&dir).expect("reading .github/workflows") {
            let name = entry.expect("workflow dir entry").file_name();
            let name = name.to_string_lossy();
            if QUEUE_WORKFLOWS.contains(&name.as_ref())
                || !(name.ends_with(".yml") || name.ends_with(".yaml"))
            {
                continue;
            }
            let mut found = queue_runner_references(&read_workflow(&name), &workflow_name);
            if QUEUE_PR_STEP_CALLERS.contains(&name.as_ref()) {
                found.retain(|word| word != "queue-pr-step");
            }
            assert!(
                found.is_empty(),
                "{name} names {found:?}: only {QUEUE_WORKFLOWS:?} may use the queue-report \
                 runner, and no workflow may name a queue workflow to wait on its \
                 result (the comment above this loop says what each rule catches)"
            );
        }
    }

    /// What in `workflow` would route a job to the queue-report runner or make
    /// it depend on the workflow named `queue_workflow_name`: the runner's
    /// label, the workflow's file stem, or its name. Whole-line comments do not
    /// count (a trailing `# ...` after content does). The
    /// label and the file stems are matched as whole words (case and quotes
    /// ignored), so `queue-runner` is not `queue-run`; only the workflow's name
    /// is matched with whitespace removed too (line breaks included), so a name
    /// split across lines still counts.
    fn queue_runner_references(workflow: &str, queue_workflow_name: &str) -> Vec<String> {
        let squeeze = |text: &str| -> String {
            text.to_lowercase()
                .chars()
                .filter(|c| !(c.is_whitespace() || *c == '"' || *c == '\''))
                .collect()
        };
        let uncommented = without_comments(workflow);
        let squeezed = squeeze(&uncommented);
        // The label and the file stems are whole words, so `queue-runner` is
        // not a reference to `queue-run`; the workflow's name may be split
        // across lines and is matched squeezed.
        let lowered = uncommented.to_lowercase().replace(['"', '\''], "");
        let word_char = |c: char| c.is_alphanumeric() || c == '-' || c == '_';
        let names_word = |word: &str| {
            lowered.match_indices(word).any(|(at, _)| {
                !lowered[..at].chars().next_back().is_some_and(word_char)
                    && !lowered[at + word.len()..]
                        .chars()
                        .next()
                        .is_some_and(word_char)
            })
        };
        let mut found: Vec<String> = [
            "queue-report",
            "nightly-queue",
            "queue-run",
            "queue-pr-run",
            "queue-pr-step",
        ]
        .into_iter()
        .filter(|word| names_word(word))
        .map(str::to_owned)
        .collect();
        let name = squeeze(queue_workflow_name);
        if squeezed.contains(name.as_str()) {
            found.push(name);
        }
        found
    }

    #[test]
    fn queue_runner_references_catches_each_way_of_naming_the_queue() {
        let name = r#""Nightly E2E (queue)""#;
        let job = |body: &str| format!("jobs:\n  build:\n{body}\n");
        for (workflow, expected) in [
            (job("    runs-on: [queue-report]"), vec!["queue-report"]),
            (
                job("    runs-on: [self-hosted, Queue-Report]"),
                vec!["queue-report"],
            ),
            (job("    runs-on: \"queue-report\""), vec!["queue-report"]),
            (
                "on:\n  workflow_run:\n    workflows: [\"Nightly E2E (queue)\"]\n".to_owned(),
                vec!["nightlye2e(queue)"],
            ),
            (
                "on:\n  workflow_run:\n    workflows:\n      - Nightly E2E\n        (queue)\n"
                    .to_owned(),
                vec!["nightlye2e(queue)"],
            ),
            (
                job("    uses: ./.github/workflows/nightly-queue.yml"),
                vec!["nightly-queue"],
            ),
            (
                job("    uses: ./.github/workflows/queue-run.yml"),
                vec!["queue-run"],
            ),
            (
                job("    run: gh workflow run queue-pr-run.yml --ref main"),
                vec!["queue-pr-run"],
            ),
            (
                job("    run: gh workflow run queue-pr-step.yml --ref main"),
                vec!["queue-pr-step"],
            ),
            (job("    needs: [queue-run]"), vec!["queue-run"]),
            (
                job("    needs:\n      - queue-run\n      - lint"),
                vec!["queue-run"],
            ),
            // Whole words only: these are other names.
            (
                job("    uses: ./.github/workflows/queue-runner.yml"),
                vec![],
            ),
            (job("    runs-on: [queue-reporter]"), vec![]),
            (job("    runs-on: ubuntu-latest"), vec![]),
            (job("    runs-on: [self-hosted, linux, mi300x]"), vec![]),
            (
                job("    runs-on: ubuntu-latest\n    # moved off queue-report and nightly-queue"),
                vec![],
            ),
        ] {
            assert_eq!(
                queue_runner_references(&workflow, name),
                expected,
                "references found in:\n{workflow}"
            );
        }
    }

    /// The block a line of `file` opens: that line, and every line after it
    /// indented deeper, blank lines included, up to the first that is not. So a
    /// step's or an input's own keys, and nothing of the next one.
    fn yaml_block(file: &str, header: &str) -> String {
        let text = read_workflow(file);
        let indent = |line: &str| line.len() - line.trim_start().len();
        let mut lines = text.lines().skip_while(|line| *line != header);
        let first = lines
            .next()
            .unwrap_or_else(|| panic!("{file} has a line `{header}`"));
        let mut block = vec![first];
        block.extend(
            lines.take_while(|line| line.trim().is_empty() || indent(line) > indent(first)),
        );
        block.join("\n").trim_end().to_owned() + "\n"
    }

    /// What every queue workflow must keep, beside holding no credential: a
    /// failed run fails the job, a run is never cancelled for a newer one, and
    /// the lanes' files are uploaded whatever the verdict.
    #[test]
    fn each_queue_workflow_fails_when_its_run_does_and_cancels_nothing() {
        for (file, group) in [
            ("queue-run.yml", "queue-run"),
            ("nightly-queue.yml", "nightly-queue"),
            // Per branch, so pull requests' runs go side by side (the queue
            // side limits how many); GitHub keeps one waiting per group.
            ("queue-pr-run.yml", "queue-pr-run-${{ inputs.branch }}"),
        ] {
            let text = read_workflow(file);
            // A publisher that may fail without failing the job reports a
            // failed run as green.
            assert!(
                !without_comments(&text).contains("continue-on-error"),
                "{file} must not let a step fail quietly"
            );
            // Cancelling a waiting job for a newer one is GitHub's to do; a
            // running one holds the runner for the run it started.
            assert_eq!(
                yaml_block(file, "concurrency:"),
                format!("concurrency:\n  group: {group}\n  cancel-in-progress: false\n"),
                "{file}"
            );
        }
        // The steps have no group at all: GitHub would cancel a step still
        // pending when another gate's step of the same group was dispatched.
        let text = read_workflow("queue-pr-step.yml");
        let plain = without_comments(&text);
        assert!(
            !plain.contains("continue-on-error"),
            "queue-pr-step.yml must not let a step fail quietly"
        );
        assert!(
            !plain.contains("concurrency"),
            "queue-pr-step.yml must not join a concurrency group"
        );
    }

    #[test]
    // `${BRANCH:-main}` is the step's shell, not a format argument.
    #[allow(clippy::literal_string_with_formatting_args)]
    fn queue_run_starts_the_dispatched_branch_and_publishes_it() {
        let step = yaml_block(
            "queue-run.yml",
            "      - name: Run on the queue and publish",
        );
        // Empty when scheduled, hence the default.
        assert_eq!(
            step,
            "      - name: Run on the queue and publish\n\
             \x20       env:\n\
             \x20         # Empty when scheduled.\n\
             \x20         BRANCH: ${{ inputs.branch }}\n\
             \x20       # One line: the workflow contract forbids backslashes in this file.\n\
             \x20       run: /opt/queue/bin/queue-publish --out \"${RUNNER_TEMP}/results\" \
             --start \"${BRANCH:-main}\"\n",
            "queue-run.yml must start a run of the dispatched branch and publish it"
        );
        assert_eq!(
            yaml_block("queue-run.yml", "  schedule:"),
            "  schedule:\n    - cron: \"17 2 * * *\"\n"
        );
    }

    #[test]
    fn nightly_queue_publishes_only_the_named_run() {
        let step = yaml_block("nightly-queue.yml", "      - name: Publish the run");
        assert_eq!(
            step,
            "      - name: Publish the run\n\
             \x20       env:\n\
             \x20         REQUEST_ID: ${{ inputs.request_id }}\n\
             \x20       # One line: the workflow contract forbids backslashes in this file.\n\
             \x20       run: /opt/queue/bin/queue-publish --out \"${RUNNER_TEMP}/results\" \
             --request \"${REQUEST_ID}\"\n",
            "nightly-queue.yml must publish the run it was given"
        );
        // No default: a run that did not happen cannot be published in its place.
        assert_eq!(
            yaml_block("nightly-queue.yml", "      request_id:"),
            "      request_id:\n\
             \x20       description: \"The id of the finished run to publish\"\n\
             \x20       type: string\n\
             \x20       required: true\n"
        );
    }

    /// The most seconds the publish command asks for a run and follows it, for
    /// lanes that wait at most `wait_secs` to be started and run at most
    /// `run_secs`. The command is kept with the queue side, outside this
    /// repository, so its constants are written out here, and this is the one
    /// place that sums them: the start asked again for 3600 s, a pause
    /// of 30 s and one last start call of 600 s; the wait for the run (the two
    /// limits, 120 s for a cancelled lane to stop, 600 s for a passed lane's
    /// files, one poll of 60 s and one finish of 1800 s); then one more poll, one
    /// status call (60 s each) and a last finish. These bounds and the figures in
    /// `QUEUE_PR_WAIT_SECS`, `QUEUE_PR_RUN_SECS`, `QUEUE_NIGHTLY_WAIT_SECS`,
    /// `QUEUE_NIGHTLY_RUN_SECS`, `STEP_START_SECS`, `STEP_OVERHEAD_SECS` and
    /// `STEP_FINISH_CALL_SECS` below are copies of the queue side's: a change there
    /// is not seen here until it is edited here, and the job timeouts that
    /// `the_queue_job_timeouts_cover_the_publish_commands_bound` derives from
    /// them follow only then. `STEP_BUSY_WAIT_SECS` and `STEP_INTERVAL_SECS` are
    /// the gate's own: that test pins the first to the `busy_until` in
    /// `e2e-selfhosted.yml`, and the second matches the `sleep 300` of its status
    /// loop but nothing pins it.
    fn publish_bound_secs(wait_secs: u64, run_secs: u64) -> u64 {
        PUBLISH_START_SECS + publish_follow_secs(wait_secs, run_secs) + 60 + 60 + 1800
    }

    /// The start, asked again for 3600 s, a pause of 30 s and one last call of 600 s.
    const PUBLISH_START_SECS: u64 = 3600 + 30 + 600;

    /// The wait for a run, in the sum above.
    fn publish_follow_secs(wait_secs: u64, run_secs: u64) -> u64 {
        wait_secs + run_secs + 120 + 600 + 60 + 1800
    }

    /// The `timeout-minutes` of the one job block it is given.
    fn job_timeout_minutes(block: &str) -> u64 {
        job_scalar(block, "timeout-minutes")
            .parse()
            .expect("timeout-minutes is a number")
    }

    /// A job that waits on the queue side must outlast the publish command: past
    /// its time limit GitHub cuts the job off, the lane reads as cancelled and
    /// nothing is published. Each run job's limit is the command's bound, rounded
    /// up to a minute, plus the 20 minutes its comment names for the runner's own
    /// delays. The gate job follows a pull request's run by its steps: its limit
    /// is their bound plus room for looks that get no answer, and a
    /// GitHub-hosted job ends at 360 minutes whatever it says.
    #[test]
    fn the_queue_job_timeouts_cover_the_publish_commands_bound() {
        let margin = 20;
        for (file, wait_secs, run_secs) in [
            (
                "queue-run.yml",
                QUEUE_NIGHTLY_WAIT_SECS,
                QUEUE_NIGHTLY_RUN_SECS,
            ),
            ("queue-pr-run.yml", QUEUE_PR_WAIT_SECS, QUEUE_PR_RUN_SECS),
        ] {
            let bound_secs = publish_bound_secs(wait_secs, run_secs);
            let bound = bound_secs.div_ceil(60);
            let timeout = bound + margin;
            let text = read_workflow(file);
            assert_eq!(
                job_timeout_minutes(job_block(&text, "run")),
                timeout,
                "{file}: timeout-minutes must be the publish command's {bound_secs} s bound ({bound} min) plus {margin} min"
            );
            // The comment's words, joined past the line breaks: the totals it
            // gives are the derived ones, and the second stretch ends at
            // `timeout-minutes`, so a stale total cannot sit in what the test
            // reads. What stands between the two stretches (the comment's
            // pointer to where the sums are) is not read.
            let comment = text
                .lines()
                .map(|line| line.trim().trim_start_matches("# "))
                .collect::<Vec<_>>()
                .join(" ");
            for needed in [
                format!("the publish command gives up after {bound} min at the latest"),
                format!(
                    "{margin} min are margin for the runner's own delays and the upload: {timeout} min. timeout-minutes: {timeout}"
                ),
            ] {
                assert!(
                    comment.contains(&needed),
                    "{file}: the comment above timeout-minutes must say: {needed}"
                );
            }
        }
        // The gate follows a pull request's run by its steps (queue-pr-step.yml),
        // whose bound is the queue side's figure for the preset it runs now.
        let (wait, run) = (QUEUE_PR_WAIT_SECS, QUEUE_PR_RUN_SECS);
        let bound_secs = steps_bound_secs(wait, run);
        let bound = bound_secs.div_ceil(60);
        let selfhosted = read_workflow("e2e-selfhosted.yml");
        let gate = job_timeout_minutes(job_block(&selfhosted, "e2e-gpu-queue"));
        // The busy wait the bound holds is the one the gate's script has.
        assert!(
            job_block(&selfhosted, "e2e-gpu-queue").contains(&format!(
                "busy_until=$(($(date +%s) + {STEP_BUSY_WAIT_SECS}))"
            )),
            "the gate's wait for a slot must be {STEP_BUSY_WAIT_SECS} s, which the steps' bound holds"
        );
        let margin = gate.checked_sub(bound).unwrap_or_else(|| {
            panic!("e2e-gpu-queue's timeout-minutes {gate} is below the steps' {bound} min")
        });
        assert!(
            margin >= STEP_START_SECS.div_ceil(60),
            "e2e-gpu-queue's margin over the steps' {bound} min must cover at least one look \
             queued behind another job's start ({STEP_START_SECS} s): {margin} min"
        );
        assert!(
            gate <= 360,
            "e2e-gpu-queue runs on a GitHub-hosted runner, which ends a job at 360 min: {gate} would never be reached"
        );
        // Both workflows' comments give that start bound as it is.
        for (what, text) in [
            ("e2e-selfhosted.yml", selfhosted.clone()),
            ("queue-pr-step.yml", read_workflow("queue-pr-step.yml")),
        ] {
            assert!(
                text.contains(&format!("{STEP_START_SECS} s")),
                "{what} must give a start's bound as {STEP_START_SECS} s"
            );
        }
        // One step's job: a start asked again for STEP_START_SECS at most, then
        // the upload.
        let step = job_timeout_minutes(job_block(&read_workflow("queue-pr-step.yml"), "run"));
        assert_eq!(
            step,
            STEP_START_SECS.div_ceil(60) + 9,
            "queue-pr-step.yml's timeout-minutes is a start's {STEP_START_SECS} s and 9 min for the upload"
        );
        // The gate gives up on a step that waits for a runner after 80 polls 30 s
        // apart: longer than another job's start holds one, and its upload.
        let gate_script = job_block(&selfhosted, "e2e-gpu-queue");
        assert!(
            gate_script.contains("[ \"$waiting\" -ge 80 ]") && gate_script.contains("sleep 30\n"),
            "the gate's runner wait is 80 polls of 30 s"
        );
        const {
            assert!(
                80 * 30 >= STEP_START_SECS + 5 * 60,
                "the gate's runner wait must outlast a start's bound and its upload"
            );
        }
    }

    /// A pull request's run as the queue side's preset gives it now: at most
    /// this long to be started, and this long to run. These and the nightly's
    /// figures below are the queue side's, which this repository cannot read:
    /// what the contract holds is that each job's timeout follows from them.
    const QUEUE_PR_WAIT_SECS: u64 = 6000;
    const QUEUE_PR_RUN_SECS: u64 = 4500;
    /// The nightly's run as the queue side limits it: at most this long (4 h
    /// 10 min) for a lane to be started, and this long (3 h) for a started
    /// lane to run, counted from its start.
    const QUEUE_NIGHTLY_WAIT_SECS: u64 = 15000;
    const QUEUE_NIGHTLY_RUN_SECS: u64 = 10800;
    /// The steps' figures, kept with the queue side's publish command
    /// (`steps_job_seconds` there): a start asked again for 1200 s, a pause of
    /// 30 s and one last call of 600 s; a dispatch found and its files read
    /// within 300 s; a look every 300 s; a status call of 60 s and a finish call
    /// of 120 s; and the run's cancel grace (120 s), export wait (600 s) and
    /// finish bound (1800 s).
    const STEP_START_SECS: u64 = 1200 + 30 + 600;
    /// The gate's own wait before its start is taken: no new start begins
    /// this long after the first, while the queue refuses it as busy.
    const STEP_BUSY_WAIT_SECS: u64 = 600;
    const STEP_OVERHEAD_SECS: u64 = 300;
    const STEP_INTERVAL_SECS: u64 = 300;
    const STEP_FINISH_CALL_SECS: u64 = 120;

    /// The longest a gate following a run by its steps waits: the busy wait, the start step,
    /// the run's budgets, four looks each up to an interval late, the grace,
    /// the export wait and the finish's bound between them, and the last finish
    /// step.
    fn steps_bound_secs(wait_secs: u64, run_secs: u64) -> u64 {
        let look = STEP_INTERVAL_SECS + STEP_OVERHEAD_SECS + STEP_FINISH_CALL_SECS.max(60);
        STEP_BUSY_WAIT_SECS
            + STEP_OVERHEAD_SECS
            + STEP_START_SECS
            + wait_secs
            + run_secs
            + 4 * look
            + 120
            + 600
            + 1800
            + STEP_OVERHEAD_SECS
            + STEP_FINISH_CALL_SECS
    }

    /// Each queue workflow uploads its lanes' files whatever the run's verdict,
    /// under the artifact name its consumers read: `queue-run-results` is the
    /// name `nightly.yml`'s fetch step downloads (the consumer half is pinned
    /// in `nightly_report_imports_the_latest_queue_run_without_depending_on_it`),
    /// and a pull request's steps and whole-run form share
    /// `queue-pr-run-results`, which the gate downloads.
    #[test]
    fn each_queue_workflow_uploads_its_results_artifact_whatever_the_verdict() {
        for (file, artifact) in [
            ("queue-run.yml", "queue-run-results"),
            ("nightly-queue.yml", "nightly-queue-results"),
            ("queue-pr-run.yml", "queue-pr-run-results"),
            // Its finish step's files are what queue-pr-run.yml's run uploads.
            ("queue-pr-step.yml", "queue-pr-run-results"),
        ] {
            let upload = yaml_block(file, "      - name: Upload lane results");
            // Uploaded whatever the run's verdict: a failed run's files are
            // what someone needs.
            assert!(
                upload.contains("\n        if: always()\n"),
                "{file}:\n{upload}"
            );
            assert!(
                upload.contains(&format!("\n          name: {artifact}\n")),
                "{file} must upload {artifact}:\n{upload}"
            );
        }
    }

    /// What `scripts/run-e2e-lane.sh` needs from a lane image, linked into a
    /// directory that becomes the whole `PATH`, so a test decides what is
    /// missing.
    #[cfg(unix)]
    const LANE_TOOLS: [&str; 7] = ["bash", "dirname", "mkdir", "cp", "cat", "rm", "chmod"];

    /// One run of the lane script against stubbed tools: how often
    /// `apt-get update` and `apt-get install` fail first, how often the
    /// rustup-init download and the crate fetch do, what the suite exits with
    /// (on the nightly channel too, unless `nightly_rc` says otherwise), the
    /// channels asked for, whether cargo is already installed, and whether the
    /// out directory cannot be written.
    #[cfg(unix)]
    struct LaneCase {
        apt_failures: u32,
        apt_install_failures: u32,
        curl_failures: u32,
        /// How often `cargo --version` (the toolchain download) and
        /// `cargo fetch --locked --target <host>` fail first, each with
        /// status 7.
        version_failures: u32,
        fetch_failures: u32,
        /// Whether `cargo -vV` prints a `host:` line.
        host_line: bool,
        /// A `CARGO_BUILD_TARGET` in the lane's environment, if any.
        build_target: Option<&'static str>,
        suite_rc: i32,
        nightly_rc: Option<i32>,
        channels: Option<&'static str>,
        /// What `uname -m` says, and whether the downloaded rustup-init
        /// matches the sum the script records.
        machine: &'static str,
        checksum_ok: bool,
        cargo_installed: bool,
        out_blocked: bool,
        /// The preflight call (1-based) that fails, if any.
        preflight_fails_on: Option<u32>,
    }

    #[cfg(unix)]
    impl Default for LaneCase {
        fn default() -> Self {
            Self {
                apt_failures: 0,
                apt_install_failures: 0,
                curl_failures: 0,
                version_failures: 0,
                fetch_failures: 0,
                host_line: true,
                build_target: None,
                suite_rc: 0,
                nightly_rc: None,
                channels: None,
                machine: "x86_64",
                checksum_ok: true,
                cargo_installed: true,
                out_blocked: false,
                preflight_fails_on: None,
            }
        }
    }

    /// What a run of the lane script left: its exit code, its log, the out
    /// directory, and the scratch directory holding the stubs' records.
    #[cfg(unix)]
    struct LaneRun {
        rc: i32,
        log: String,
        out: PathBuf,
        dir: tempfile::TempDir,
    }

    /// Run a copy of the lane script in a scratch checkout with every tool it
    /// calls stubbed. Each stub logs how it was called: the preflight, `sleep`,
    /// `curl` (whose output is a stand-in for rustup's installer), `apt-get` (to
    /// a file), and cargo, which also logs the environment the pre-warm and the
    /// suite get; the suite leaves a result file and exits `suite_rc`. Without
    /// `cargo_installed`, cargo is reachable only once that installer has run.
    #[cfg(unix)]
    fn run_lane(case: &LaneCase) -> LaneRun {
        use rocm_core::fake_executable::write_fake_executable;

        let dir = tempfile::tempdir().expect("temp dir");
        let root = dir.path().join("checkout");
        let tools = dir.path().join("tools");
        let out = dir.path().join("out");
        for sub in ["scripts", ".github/scripts"] {
            std::fs::create_dir_all(root.join(sub)).expect("scratch checkout");
        }
        std::fs::create_dir(&tools).expect("tools dir");
        std::fs::copy(
            repo_root().join("scripts/run-e2e-lane.sh"),
            root.join("scripts/run-e2e-lane.sh"),
        )
        .expect("copy the lane script");
        std::fs::write(
            root.join(".github/scripts/gpu-preflight.sh"),
            format!(
                "echo \"preflight ran\"\n\
                 n=0; [ -f \"{counter}\" ] && read -r n < \"{counter}\"\n\
                 n=$((n + 1)); echo \"$n\" > \"{counter}\"\n\
                 [ \"$n\" -ne {fails_on} ]\n",
                counter = dir.path().join("preflight-calls").display(),
                fails_on = case.preflight_fails_on.unwrap_or(0),
            ),
        )
        .expect("stub the preflight");
        if case.out_blocked {
            std::fs::write(&out, "a file where the out directory goes\n").expect("block out");
        }
        let host_tool = |tool: &str| {
            ["/usr/bin", "/bin"]
                .iter()
                .map(|d| Path::new(d).join(tool))
                .find(|p| p.exists())
                .unwrap_or_else(|| panic!("{tool} on this host"))
        };
        for tool in LANE_TOOLS.iter().chain(&["sh"]) {
            std::os::unix::fs::symlink(host_tool(tool), tools.join(tool)).expect("link a tool");
        }
        // Shell that counts its own calls in a file and fails the first
        // `failures` of them, so a stub can fail a fetch a set number of times
        // and then succeed.
        // The status a failure exits with is the caller's to choose, so a test
        // can tell the status the script reports from a constant.
        let fail_first = |name: &str, failures: u32, status: i32| {
            let counter = dir.path().join(format!("{name}-count"));
            format!(
                "n=0; [ -f {counter} ] && read -r n < {counter}\n\
                 n=$((n + 1)); echo \"$n\" > {counter}\n\
                 [ \"$n\" -gt {failures} ] || exit {status}\n",
                counter = counter.display(),
            )
        };
        let calls = dir.path().join("apt-calls");
        write_fake_executable(
            &tools.join("apt-get"),
            format!(
                "#!/bin/bash\necho \"apt-get $*\" >> {calls}\n\
                 case \"$1\" in\n\
                 update) {update};;\n\
                 install) {install};;\n\
                 esac\n\
                 exit 0\n",
                calls = calls.display(),
                update = fail_first("apt-update", case.apt_failures, 1).replace('\n', "; "),
                install =
                    fail_first("apt-install", case.apt_install_failures, 1).replace('\n', "; "),
            ),
        )
        .expect("stub apt-get");
        write_fake_executable(&tools.join("sleep"), "#!/bin/sh\necho \"sleep $*\"\n")
            .expect("stub sleep");
        // Where cargo is: on PATH, or where the rustup installer puts it.
        let home = dir.path().join("home");
        let cargo_bin = if case.cargo_installed {
            tools.clone()
        } else {
            home.join(".cargo/bin")
        };
        std::fs::create_dir_all(&cargo_bin).expect("cargo's directory");
        // What rustup's installer would do: install cargo, and write the env
        // file the script sources. It logs the arguments the script gave it.
        write_fake_executable(
            &tools.join("curl"),
            format!(
                "#!/bin/bash\necho \"curl $*\" >&2\n\
                 {fail}\
                 while [ $# -gt 0 ]; do [ \"$1\" = -o ] && {{ dest=$2; shift; }}; shift; done\n\
                 printf '%s\\n' '#!/bin/bash' \
                 'echo \"rustup-init $*\"; mkdir -p \"$HOME/.cargo\"; \
                 echo \"export PATH={bin}:\\$PATH\" > \"$HOME/.cargo/env\"' > \"$dest\"\n",
                fail = fail_first("curl", case.curl_failures, 1),
                bin = home.join(".cargo/bin").display()
            ),
        )
        .expect("stub curl");
        write_fake_executable(
            &tools.join("uname"),
            format!("#!/bin/sh\necho {}\n", case.machine),
        )
        .expect("stub uname");
        // Logs the line it is asked to check, which holds the recorded sum.
        write_fake_executable(
            &tools.join("sha256sum"),
            format!(
                "#!/bin/bash\nread -r line\necho \"sha256sum $* <<< $line\" >&2\n{}\n",
                if case.checksum_ok { "exit 0" } else { "exit 1" }
            ),
        )
        .expect("stub sha256sum");
        let host_triple = format!("{}-unknown-linux-gnu", case.machine);
        let host_reply = if case.host_line {
            format!("echo \"host: {host_triple}\"")
        } else {
            "echo \"release: 1.96.0\"".to_owned()
        };
        write_fake_executable(
            &cargo_bin.join("cargo"),
            format!(
                "#!/bin/bash\necho \"cargo $*\"\n\
                 case \"$*\" in\n\
                 \"--version\") {version};;\n\
                 \"-vV\") {host};;\n\
                 \"fetch --locked --target {triple}\") {fetch};;\n\
                 \"xtask e2e-prewarm\"*) echo \"prewarm HF_HOME=$HF_HOME UV_CACHE_DIR=$UV_CACHE_DIR\";;\n\
                 \"xtask e2e\")\n\
                 echo \"suite E2E_INCLUDE_NIGHTLY=${{E2E_INCLUDE_NIGHTLY-unset}} \
                 ROCM_CLI_BINARY=$ROCM_CLI_BINARY\"\n\
                 echo \"suite runtimes=$E2E_SHARED_RUNTIMES_DIR\"\n\
                 [ -d tests/e2e-cucumber/results ] && echo \"stale results\"\n\
                 mkdir -p tests/e2e-cucumber/results\n\
                 echo \"suite $E2E_SHARED_RUNTIMES_DIR\" > tests/e2e-cucumber/results/junit.xml\n\
                 case \"$E2E_SHARED_RUNTIMES_DIR\" in\n\
                 *prewarm-nightly*) exit {nightly};;\n\
                 *) exit {rc};;\n\
                 esac;;\n\
                 esac\n",
                // Not 1, so a test sees the script report the failing command's
                // own status.
                version = fail_first("cargo-version", case.version_failures, 7).replace('\n', "; "),
                fetch = fail_first("cargo-fetch", case.fetch_failures, 7).replace('\n', "; "),
                triple = host_triple,
                host = host_reply,
                rc = case.suite_rc,
                nightly = case.nightly_rc.unwrap_or(case.suite_rc)
            ),
        )
        .expect("stub cargo");

        let mut lane = std::process::Command::new(tools.join("bash"));
        lane.arg(root.join("scripts/run-e2e-lane.sh"))
            .env_clear()
            .env("PATH", &tools)
            .env("HOME", &home)
            .env("LANE_OUT", &out)
            .env("E2E_LANE_WORK", dir.path().join("work"));
        if let Some(channels) = case.channels {
            lane.env("E2E_CHANNELS", channels);
        }
        if let Some(target) = case.build_target {
            lane.env("CARGO_BUILD_TARGET", target);
        }
        let output = lane.output().expect("running the lane script");
        let mut log = String::from_utf8_lossy(&output.stdout).into_owned();
        log.push_str(&String::from_utf8_lossy(&output.stderr));
        LaneRun {
            rc: exit_code(output.status, "lane"),
            log,
            out,
            dir,
        }
    }

    #[cfg(unix)]
    #[test]
    fn a_lane_runs_the_nightly_job_and_exits_with_the_suites_status() {
        for suite_rc in [0, 1, 3] {
            let LaneRun { rc, log, out, dir } = run_lane(&LaneCase {
                suite_rc,
                ..LaneCase::default()
            });
            let work = dir.path().join("work");
            assert_eq!(rc, suite_rc, "{log}");
            // Each channel's results in a directory of its own, and each the
            // run of its own runtimes: nothing of one in the other.
            for channel in ["release", "nightly"] {
                assert_eq!(
                    std::fs::read_to_string(out.join(channel).join("results/junit.xml"))
                        .ok()
                        .as_deref(),
                    Some(
                        format!("suite {}/prewarm-{channel}/data/runtimes\n", work.display())
                            .as_str()
                    ),
                    "the {channel} suite's results must reach the lane's out directory:\n{log}"
                );
            }
            assert!(
                !out.join("results").exists(),
                "results sit under their channel:\n{log}"
            );
            assert!(!log.contains("stale results"), "{log}");
            // In this order, as the nightly jobs run them: one build, then
            // each channel's pre-warm and full suite, nightly scenarios
            // included.
            let mut steps = vec![
                "preflight ran\n".to_owned(),
                // The toolchain and the crates, fetched before the build.
                "cargo --version\n".to_owned(),
                // `cargo -vV` answers the host triple to the script, so it is not logged.
                "cargo fetch --locked --target x86_64-unknown-linux-gnu\n".to_owned(),
                "cargo build --release -p rocm -p rocmd --features rocm/e2e-test-hooks\n"
                    .to_owned(),
            ];
            for channel in ["release", "nightly"] {
                // The first channel's preflight is the one before the build.
                if channel == "nightly" {
                    steps.push("preflight ran\n".to_owned());
                }
                steps.extend([
                    format!(
                        "cargo xtask e2e-prewarm --channel {channel} --prewarm-dir {}/prewarm-{channel}\n",
                        work.display()
                    ),
                    // The pre-warm's caches on the same mount as the runtimes.
                    format!(
                        "prewarm HF_HOME={w}/shared/huggingface UV_CACHE_DIR={w}/uv-cache\n",
                        w = work.display()
                    ),
                    format!(
                        "suite E2E_INCLUDE_NIGHTLY=1 ROCM_CLI_BINARY={}/target/release/rocm\n",
                        work.display()
                    ),
                ]);
            }
            let mut from = 0;
            for step in &steps {
                let at = log[from..]
                    .find(step.as_str())
                    .unwrap_or_else(|| panic!("`{step}` missing or out of order in:\n{log}"));
                from += at + step.len();
            }
            assert_eq!(log.matches("cargo build").count(), 1, "{log}");
            // One preflight per channel, never two for the same one.
            assert_eq!(log.matches("preflight ran").count(), 2, "{log}");
            assert!(!log.contains("curl"), "cargo was there already:\n{log}");
        }
    }

    #[cfg(unix)]
    #[test]
    fn a_failing_channel_does_not_hide_the_other() {
        // Nightly fails, release passes: both ran and reported, and the lane
        // is red.
        let LaneRun {
            rc,
            log,
            out,
            dir: _dir,
        } = run_lane(&LaneCase {
            nightly_rc: Some(3),
            ..LaneCase::default()
        });
        assert_eq!(rc, 3, "{log}");
        assert!(out.join("release/results/junit.xml").is_file(), "{log}");
        assert!(out.join("nightly/results/junit.xml").is_file(), "{log}");
        assert!(log.contains("channel nightly failed (status 3)"), "{log}");
        assert!(!log.contains("channel release failed"), "{log}");

        // Release fails, nightly passes: the nightly channel still runs, and
        // the lane's status is the first failure's.
        let LaneRun {
            rc,
            log,
            out,
            dir: _dir,
        } = run_lane(&LaneCase {
            suite_rc: 1,
            nightly_rc: Some(0),
            ..LaneCase::default()
        });
        assert_eq!(rc, 1, "{log}");
        assert!(out.join("nightly/results/junit.xml").is_file(), "{log}");
        assert!(log.contains("channel release failed (status 1)"), "{log}");
    }

    #[cfg(unix)]
    #[test]
    fn a_channel_whose_preflight_fails_does_not_report_the_last_ones_results() {
        // The second preflight call is the second channel's. It fails, so that
        // channel never ran its suite: it must report nothing, not a copy of
        // the first channel's results, and the lane is red.
        let LaneRun {
            rc,
            log,
            out,
            dir: _dir,
        } = run_lane(&LaneCase {
            preflight_fails_on: Some(2),
            ..LaneCase::default()
        });
        assert_ne!(rc, 0, "{log}");
        assert!(out.join("release/results/junit.xml").is_file(), "{log}");
        assert!(!out.join("nightly/results/junit.xml").exists(), "{log}");
        assert!(log.contains("channel nightly failed"), "{log}");
    }

    #[cfg(unix)]
    #[test]
    fn a_lane_whose_first_preflight_fails_builds_and_runs_nothing() {
        // The first preflight is the lane's own, before the build: the script
        // is `set -e` there, so the lane stops, with the preflight's status,
        // before any channel runs or reports.
        let LaneRun {
            rc,
            log,
            out,
            dir: _dir,
        } = run_lane(&LaneCase {
            preflight_fails_on: Some(1),
            ..LaneCase::default()
        });
        assert_ne!(rc, 0, "{log}");
        assert!(!log.contains("cargo "), "{log}");
        assert!(!log.contains("== channel"), "{log}");
        assert!(!out.join("release").exists(), "{log}");
        assert!(!out.join("nightly").exists(), "{log}");
    }

    #[cfg(unix)]
    #[test]
    fn a_failing_lane_leaves_a_note_of_how_it_ended_beside_its_results() {
        // The suite fails on both channels: each keeps its results, and the
        // note names the status and both channels.
        let LaneRun {
            rc,
            log,
            out,
            dir: _dir,
        } = run_lane(&LaneCase {
            suite_rc: 3,
            ..LaneCase::default()
        });
        assert_eq!(rc, 3, "{log}");
        assert!(out.join("release/results/junit.xml").is_file(), "{log}");
        assert!(out.join("nightly/results/junit.xml").is_file(), "{log}");
        assert_eq!(
            std::fs::read_to_string(out.join("lane-status.txt")).expect("the status note"),
            "status=3\nchannels_failed=release nightly\n",
            "{log}"
        );

        // A lane that stops before any channel runs still leaves the note.
        let LaneRun {
            rc,
            log,
            out,
            dir: _dir,
        } = run_lane(&LaneCase {
            preflight_fails_on: Some(1),
            ..LaneCase::default()
        });
        assert_ne!(rc, 0, "{log}");
        let note = std::fs::read_to_string(out.join("lane-status.txt")).expect("the status note");
        assert!(note.starts_with(&format!("status={rc}\n")), "{note}");

        // A lane that passes writes none.
        let LaneRun {
            rc,
            log,
            out,
            dir: _dir,
        } = run_lane(&LaneCase::default());
        assert_eq!(rc, 0, "{log}");
        assert!(!out.join("lane-status.txt").exists(), "{log}");
    }

    #[cfg(unix)]
    #[test]
    fn a_lane_runs_only_the_channels_it_is_asked_for_and_refuses_others() {
        let LaneRun {
            rc,
            log,
            out,
            dir: _dir,
        } = run_lane(&LaneCase {
            channels: Some("nightly"),
            ..LaneCase::default()
        });
        assert_eq!(rc, 0, "{log}");
        assert!(out.join("nightly/results/junit.xml").is_file(), "{log}");
        assert!(!out.join("release").exists(), "{log}");
        assert!(!log.contains("--channel release"), "{log}");

        for channels in [
            "beta",
            "release  stable",
            "  ",
            "\t",
            "\n",
            " \t\n ",
            "release release",
            "nightly release\tnightly",
        ] {
            let LaneRun {
                rc,
                log,
                out,
                dir: _dir,
            } = run_lane(&LaneCase {
                channels: Some(channels),
                ..LaneCase::default()
            });
            assert_eq!(rc, 2, "{channels:?}: {log}");
            assert!(
                !log.contains("cargo"),
                "nothing is built for {channels:?}:\n{log}"
            );
            assert!(!out.exists(), "{channels:?}: {log}");
        }
    }

    #[cfg(unix)]
    #[test]
    fn a_lane_that_cannot_copy_its_results_keeps_the_suites_status() {
        for suite_rc in [0, 1] {
            let LaneRun { rc, log, .. } = run_lane(&LaneCase {
                suite_rc,
                out_blocked: true,
                ..LaneCase::default()
            });
            assert_eq!(rc, suite_rc, "{log}");
            assert!(
                log.contains("warning: could not copy the E2E results to"),
                "{log}"
            );
        }
    }

    #[cfg(unix)]
    #[test]
    fn a_lane_without_cargo_installs_rustup_and_leaves_the_toolchain_to_the_checkout() {
        // Bound, not `..`: the scratch directory goes when `_dir` does.
        let LaneRun {
            rc,
            log,
            out,
            dir: _dir,
        } = run_lane(&LaneCase {
            cargo_installed: false,
            ..LaneCase::default()
        });
        assert_eq!(rc, 0, "{log}");
        // A pinned rustup-init over TLS, not a script piped into a shell, and
        // checked against the sum recorded for this machine before it runs.
        assert!(
            log.contains(
                "curl --proto =https --tlsv1.2 -sSf -o "
            ) && log.contains(
                "https://static.rust-lang.org/rustup/archive/1.29.3/x86_64-unknown-linux-gnu/rustup-init"
            ),
            "{log}"
        );
        assert!(!log.contains("sh.rustup.rs"), "{log}");
        assert!(
            log.contains("b1c8cb14e30889e7e2999e6b69e62d9e9b9ffc0f4df8180564d306d9680e6c55  "),
            "{log}"
        );
        // No default toolchain: rust-toolchain.toml picks it.
        assert!(
            log.contains("rustup-init -y --profile minimal --default-toolchain none"),
            "{log}"
        );
        assert!(log.contains("cargo xtask e2e\n"), "{log}");
        assert!(out.join("release/results/junit.xml").is_file(), "{log}");
    }

    #[cfg(unix)]
    #[test]
    fn a_rustup_init_that_does_not_match_its_sum_is_never_run() {
        let LaneRun { rc, log, .. } = run_lane(&LaneCase {
            cargo_installed: false,
            checksum_ok: false,
            ..LaneCase::default()
        });
        assert_eq!(rc, 1, "{log}");
        assert!(log.contains("does not match its recorded SHA-256"), "{log}");
        assert!(!log.contains("rustup-init -y"), "{log}");
        assert!(!log.contains("cargo"), "nothing is built:\n{log}");
    }

    #[cfg(unix)]
    #[test]
    fn the_rustup_pin_follows_the_machine() {
        let LaneRun { rc, log, .. } = run_lane(&LaneCase {
            cargo_installed: false,
            machine: "aarch64",
            ..LaneCase::default()
        });
        assert_eq!(rc, 0, "{log}");
        assert!(
            log.contains("1.29.3/aarch64-unknown-linux-gnu/rustup-init"),
            "{log}"
        );
        assert!(
            log.contains("9f608c142e0e38a78957d0661ba1dfaf0b6fb37184cfaa4b9a0aa57af6184282  "),
            "{log}"
        );

        let LaneRun { rc, log, .. } = run_lane(&LaneCase {
            cargo_installed: false,
            machine: "riscv64",
            ..LaneCase::default()
        });
        assert_eq!(rc, 1, "{log}");
        assert!(log.contains("no pinned rustup-init for riscv64"), "{log}");
    }

    /// A failed `apt-get update` (a mirror mid-sync, a pocket without a Release
    /// file) is no failure: the lists that did load carry the packages, so the
    /// install decides, and only a failed install is run again.
    #[cfg(unix)]
    #[test]
    fn a_lane_goes_on_to_the_install_when_the_apt_update_fails() {
        for apt_failures in [1, 4] {
            let LaneRun { rc, log, dir, .. } = run_lane(&LaneCase {
                apt_failures,
                ..LaneCase::default()
            });
            assert_eq!(rc, 0, "{log}");
            let calls = std::fs::read_to_string(dir.path().join("apt-calls")).expect("apt-get ran");
            assert_eq!(calls.matches("apt-get update").count(), 1, "{calls}");
            assert_eq!(calls.matches("apt-get install").count(), 1, "{calls}");
            assert!(
                log.contains("apt-get update failed; trying the install"),
                "{log}"
            );
            assert_eq!(log.matches("sleep 60\n").count(), 0, "{log}");
        }
    }

    /// `apt-get install` fails on a dropped connection or a pool that moved
    /// since the update, which is what a mirror mid-sync does to it. Only a
    /// failed install is run again, and each attempt starts from fresh lists.
    #[cfg(unix)]
    #[test]
    fn a_lane_rides_out_an_apt_install_that_fails() {
        let LaneRun { rc, log, dir, .. } = run_lane(&LaneCase {
            apt_install_failures: 2,
            ..LaneCase::default()
        });
        assert_eq!(rc, 0, "{log}");
        let calls = std::fs::read_to_string(dir.path().join("apt-calls")).expect("apt-get ran");
        assert_eq!(calls.matches("apt-get update").count(), 3, "{calls}");
        assert_eq!(calls.matches("apt-get install").count(), 3, "{calls}");
        assert_eq!(log.matches("sleep 60\n").count(), 2, "{log}");

        let LaneRun {
            rc,
            log,
            out,
            dir: _dir,
        } = run_lane(&LaneCase {
            apt_install_failures: 4,
            ..LaneCase::default()
        });
        assert_eq!(rc, 1, "{log}");
        assert!(
            log.contains("apt_get_update_and_install failed after 4 attempts"),
            "{log}"
        );
        assert!(
            !log.contains("cargo"),
            "nothing is built after apt-get gave up:\n{log}"
        );
        assert!(!out.join("release").exists());
    }

    /// The rustup-init download is retried, and only the download: a file that
    /// does not match its sum is a refusal, not a transient failure.
    #[cfg(unix)]
    #[test]
    fn a_lane_rides_out_a_failed_rustup_init_download() {
        let LaneRun { rc, log, .. } = run_lane(&LaneCase {
            cargo_installed: false,
            curl_failures: 2,
            ..LaneCase::default()
        });
        assert_eq!(rc, 0, "{log}");
        // Each attempt is bounded in time as well, which `retry` cannot do for
        // a connection that stalls instead of failing.
        assert_eq!(
            log.matches(
                " --connect-timeout 30 --max-time 300 https://static.rust-lang.org/\
                 rustup/archive/1.29.3/x86_64-unknown-linux-gnu/rustup-init\n"
            )
            .count(),
            3,
            "{log}"
        );
        // A call's line ends with the URL; a retry's message ends with its delay.
        assert_eq!(log.matches("linux-gnu/rustup-init\n").count(), 3, "{log}");
        assert_eq!(log.matches("sleep 15\n").count(), 2, "{log}");
        assert_eq!(log.matches("sha256sum").count(), 1, "{log}");

        let LaneRun { rc, log, .. } = run_lane(&LaneCase {
            cargo_installed: false,
            curl_failures: 4,
            ..LaneCase::default()
        });
        assert_eq!(rc, 1, "{log}");
        assert_eq!(log.matches("linux-gnu/rustup-init\n").count(), 4, "{log}");
        assert!(log.contains("failed after 4 attempts (status 1)"), "{log}");
        assert!(!log.contains("sha256sum"), "nothing to check:\n{log}");
        assert!(!log.contains("rustup-init -y"), "{log}");
        assert!(!log.contains("cargo build"), "{log}");

        let LaneRun { rc, log, .. } = run_lane(&LaneCase {
            cargo_installed: false,
            checksum_ok: false,
            ..LaneCase::default()
        });
        assert_eq!(rc, 1, "{log}");
        assert_eq!(
            log.matches("linux-gnu/rustup-init\n").count(),
            1,
            "a bad sum is not retried:\n{log}"
        );
    }

    /// The toolchain and the crates are fetched ahead of the build and retried;
    /// the build itself runs once, and a failed fetch stops the lane before it
    /// with the failing command's own status.
    #[cfg(unix)]
    #[test]
    fn a_lane_rides_out_a_failed_toolchain_or_crate_fetch_and_never_builds_without_one() {
        for (fetch, command) in [
            ("version", "cargo --version"),
            (
                "fetch",
                "cargo fetch --locked --target x86_64-unknown-linux-gnu",
            ),
        ] {
            let case = |failures| LaneCase {
                version_failures: if fetch == "version" { failures } else { 0 },
                fetch_failures: if fetch == "fetch" { failures } else { 0 },
                ..LaneCase::default()
            };
            let LaneRun { rc, log, .. } = run_lane(&case(2));
            assert_eq!(rc, 0, "{command}: {log}");
            assert_eq!(log.matches(&format!("{command}\n")).count(), 3, "{log}");
            assert_eq!(log.matches("sleep 30\n").count(), 2, "{log}");
            assert_eq!(log.matches("cargo build").count(), 1, "{log}");

            let LaneRun {
                rc,
                log,
                out,
                dir: _dir,
            } = run_lane(&case(4));
            assert_eq!(rc, 7, "{command}: {log}");
            assert!(
                log.contains(&format!("{command} failed after 4 attempts (status 7)")),
                "{log}"
            );
            assert!(!log.contains("cargo build"), "{log}");
            assert!(!out.join("release").exists());
        }
    }

    /// A cargo that reports no host triple stops the lane before any fetch or
    /// build, rather than passing an empty `--target`.
    #[cfg(unix)]
    #[test]
    fn a_lane_stops_when_cargo_reports_no_host_triple() {
        let LaneRun {
            rc,
            log,
            out,
            dir: _dir,
        } = run_lane(&LaneCase {
            host_line: false,
            ..LaneCase::default()
        });
        assert_eq!(rc, 1, "{log}");
        assert!(
            log.contains("cargo did not report its host triple"),
            "{log}"
        );
        assert!(!log.contains("cargo fetch"), "{log}");
        assert!(!log.contains("cargo build"), "{log}");
        assert!(!out.join("release").exists());
    }

    /// The fetch covers only the host's crates, so a build target set from
    /// outside is refused up front, and a non-x86_64 host's triple is the one
    /// the fetch is scoped to.
    #[cfg(unix)]
    #[test]
    fn a_lane_refuses_a_build_target_and_scopes_the_fetch_to_the_reported_host() {
        let LaneRun {
            rc,
            log,
            out,
            dir: _dir,
        } = run_lane(&LaneCase {
            build_target: Some("aarch64-apple-darwin"),
            ..LaneCase::default()
        });
        assert_eq!(rc, 1, "{log}");
        assert!(log.contains("CARGO_BUILD_TARGET is set"), "{log}");
        assert!(!log.contains("cargo fetch"), "{log}");
        assert!(!out.exists(), "{log}");

        let LaneRun { rc, log, .. } = run_lane(&LaneCase {
            machine: "aarch64",
            ..LaneCase::default()
        });
        assert_eq!(rc, 0, "{log}");
        assert!(
            log.contains("cargo fetch --locked --target aarch64-unknown-linux-gnu\n"),
            "{log}"
        );
    }

    /// Test code that only an `e2e-test-hooks` build compiles, and the CI
    /// steps that must therefore lint it and run it with the feature on.
    ///
    /// No unit-test, nextest or clippy build in CI enables the feature except
    /// the steps pinned here (the e2e lanes build the binaries with it, but no
    /// unit tests), so a test behind it that no pinned step builds is not
    /// compiled by any CI test or lint: it cannot fail, and the hook it covers
    /// can break unnoticed.
    mod e2e_test_hooks_coverage {
        use std::collections::BTreeSet;

        use proc_macro2::{Delimiter, TokenStream, TokenTree};
        use quote::ToTokens;
        use syn::{ImplItem, Item, TraitItem};

        use super::{
            ci_job, indent_of, job_steps, read_workflow, repo_root, step_keys, yaml_value_at,
        };
        use crate::module_size::{
            ReachedPackage, attrs_are_test_gated, impl_item_attrs, item_attrs,
            reached_source_files, trait_item_attrs,
        };

        const FEATURE: &str = "e2e-test-hooks";

        /// The `if:` every feature-on test step carries: Rust changed, and the
        /// crate is in the affected selection or the whole workspace is. The
        /// trailing space stops `-p rocm-core` from satisfying a check for
        /// `-p rocm `.
        fn selection_gate(krate: &str) -> String {
            format!(
                "needs.changes.outputs.rust == 'true' && (steps.sel.outputs.sel == '--workspace' \
                 || contains(format('{{0}} ', steps.sel.outputs.sel), '-p {krate} '))"
            )
        }

        /// Whether `tokens` hold a `feature = "e2e-test-hooks"` term, in
        /// either polarity.
        fn names_feature(tokens: &TokenStream) -> bool {
            let (positive, negative) = feature_terms(tokens, false);
            positive || negative
        }

        /// The `feature = "e2e-test-hooks"` terms in `tokens`, a cfg predicate,
        /// as `(positive, negative)`: positive when one sits under an even
        /// number of `not(..)`s, so turning the feature on can make the
        /// predicate hold, negative when one sits under an odd number.
        /// `negated` says whether `tokens` are already under an odd number.
        fn feature_terms(tokens: &TokenStream, negated: bool) -> (bool, bool) {
            let trees: Vec<TokenTree> = tokens.clone().into_iter().collect();
            let (mut positive, mut negative) = (false, false);
            for (at, tree) in trees.iter().enumerate() {
                match tree {
                    TokenTree::Ident(ident) if ident == "feature" => {
                        let is_ours = matches!(
                            (trees.get(at + 1), trees.get(at + 2)),
                            (Some(TokenTree::Punct(eq)), Some(TokenTree::Literal(lit)))
                                if eq.as_char() == '=' && lit.to_string() == format!("\"{FEATURE}\"")
                        );
                        if is_ours {
                            if negated {
                                negative = true;
                            } else {
                                positive = true;
                            }
                        }
                    }
                    TokenTree::Group(group) => {
                        let flips = at > 0
                            && matches!(&trees[at - 1], TokenTree::Ident(ident) if ident == "not");
                        let (p, n) = feature_terms(&group.stream(), negated != flips);
                        positive |= p;
                        negative |= n;
                    }
                    _ => {}
                }
            }
            (positive, negative)
        }

        /// Whether `tokens` hold a cfg that the feature turns on: a
        /// `cfg(..)` attribute or `cfg!(..)` whose predicate has a positive
        /// feature term (see [`feature_terms`]), or any `cfg_attr(..)` naming
        /// the feature, since either polarity there changes which attributes
        /// (an `ignore`, say) the feature-on build sees. A `cfg(not(feature =
        /// ..))` alone does not count: what it gates is built with the feature
        /// off, which the plain steps already cover.
        fn feature_turns_on_code(tokens: &TokenStream) -> bool {
            let trees: Vec<TokenTree> = tokens.clone().into_iter().collect();
            for (at, tree) in trees.iter().enumerate() {
                let TokenTree::Group(group) = tree else {
                    continue;
                };
                if group.delimiter() == Delimiter::Parenthesis && at > 0 {
                    let head = if matches!(&trees[at - 1], TokenTree::Punct(bang) if bang.as_char() == '!')
                        && at > 1
                    {
                        &trees[at - 2]
                    } else {
                        &trees[at - 1]
                    };
                    if let TokenTree::Ident(ident) = head {
                        if ident == "cfg" && feature_terms(&group.stream(), false).0 {
                            return true;
                        }
                        if ident == "cfg_attr" && names_feature(&group.stream()) {
                            return true;
                        }
                    }
                }
                if feature_turns_on_code(&group.stream()) {
                    return true;
                }
            }
            false
        }

        /// `node`'s tokens — for an item, its outer attributes included; for a
        /// `syn::File`, its inner attributes and items — taken from the parsed
        /// node itself rather than by re-lexing the source slice its span
        /// covers, which breaks on CRLF line endings and a byte order mark.
        fn tokens_of(node: &impl ToTokens) -> TokenStream {
            node.to_token_stream()
        }

        /// Whether `source` holds test code that only the feature-on build
        /// compiles. `gated_file` is true when the file is reached through at
        /// least one test gate (a `#[cfg(test)] mod x;` elsewhere), and then
        /// everything in it is treated as test code: a feature-gated
        /// production item in such a file is counted as hooks-only test code,
        /// an over-report on the safe side.
        ///
        /// Test code is what `check-module-size` calls test-gated: an item
        /// under `#[test]`, `#[tokio::test]` or a test-only `#[cfg(..)]`, and
        /// everything inside one, macro bodies included. Inside it, any cfg the
        /// feature turns on counts, down to a single statement. Test code
        /// inside a non-test item that the feature turns on counts as well.
        /// An external `mod x;` the feature turns on counts without its file
        /// being read: the module walk records test gates only, so whether that
        /// file holds tests is not known here, and it is assumed that it does.
        fn has_hooks_only_test_code(source: &str, gated_file: bool) -> bool {
            let file = syn::parse_file(source).expect("source parses");
            let gated =
                gated_file || attrs_are_test_gated(&file.attrs).expect("file attributes parse");
            let in_feature = file
                .attrs
                .iter()
                .any(|attr| feature_turns_on_code(&tokens_of(attr)));
            items_have_hooks_only_test_code(&file.items, gated, in_feature)
        }

        fn items_have_hooks_only_test_code(items: &[Item], gated: bool, in_feature: bool) -> bool {
            items.iter().any(|item| {
                let attrs = item_attrs(item);
                let test = gated || attrs_are_test_gated(attrs).expect("attributes parse");
                if test {
                    return in_feature || feature_turns_on_code(&tokens_of(item));
                }
                let in_feature = in_feature
                    || attrs
                        .iter()
                        .any(|attr| feature_turns_on_code(&tokens_of(attr)));
                match item {
                    Item::Mod(module) => match &module.content {
                        Some((_, inner)) => {
                            items_have_hooks_only_test_code(inner, false, in_feature)
                        }
                        None => in_feature,
                    },
                    Item::Impl(imp) => imp.items.iter().any(|member: &ImplItem| {
                        attrs_are_test_gated(impl_item_attrs(member)).expect("attributes parse")
                            && (in_feature || feature_turns_on_code(&tokens_of(member)))
                    }),
                    Item::Trait(tr) => tr.items.iter().any(|member: &TraitItem| {
                        attrs_are_test_gated(trait_item_attrs(member)).expect("attributes parse")
                            && (in_feature || feature_turns_on_code(&tokens_of(member)))
                    }),
                    _ => false,
                }
            })
        }

        /// Every workspace package with test code only the feature-on build
        /// compiles, found by walking each package's module tree the way
        /// `check-module-size` does.
        fn crates_with_hooks_only_tests(packages: &[ReachedPackage]) -> BTreeSet<String> {
            packages
                .iter()
                .filter(|(_, files)| {
                    files.iter().any(|(file, gated)| {
                        let source = std::fs::read_to_string(file)
                            .unwrap_or_else(|e| panic!("reading {}: {e}", file.display()));
                        has_hooks_only_test_code(&source, *gated)
                    })
                })
                .map(|(name, _)| name.clone())
                .collect()
        }

        /// Every workspace package whose sources hold a cfg naming the feature
        /// in either polarity: its feature-on and feature-off builds compile
        /// different code, so both have to be linted.
        fn crates_with_hooks_seams(packages: &[ReachedPackage]) -> BTreeSet<String> {
            packages
                .iter()
                .filter(|(_, files)| {
                    files.iter().any(|(file, _)| {
                        let source = std::fs::read_to_string(file)
                            .unwrap_or_else(|e| panic!("reading {}: {e}", file.display()));
                        source_names_feature_in_a_cfg(&source)
                    })
                })
                .map(|(name, _)| name.clone())
                .collect()
        }

        /// Whether the Rust file `source` holds a `cfg(..)`, `cfg!(..)` or
        /// `cfg_attr(..)` naming the feature, in either polarity. It goes
        /// through `syn::parse_file`, as the item scanner does, so the two
        /// scanners accept the same input. Lexing the raw text would also drop
        /// a byte order mark; what differs is a shebang line, which
        /// `parse_file` drops and raw lexing fails on when it is not valid Rust
        /// tokens. `parse_file` is also stricter (it needs valid items), which
        /// costs nothing here: `reached_source_files` has already parsed every
        /// listed file with it.
        fn source_names_feature_in_a_cfg(source: &str) -> bool {
            names_feature_in_a_cfg(&tokens_of(&syn::parse_file(source).expect("source parses")))
        }

        /// Whether `tokens` hold a `cfg(..)`, `cfg!(..)` or `cfg_attr(..)`
        /// naming the feature, in either polarity.
        fn names_feature_in_a_cfg(tokens: &TokenStream) -> bool {
            let trees: Vec<TokenTree> = tokens.clone().into_iter().collect();
            trees.iter().enumerate().any(|(at, tree)| {
                let TokenTree::Group(group) = tree else {
                    return false;
                };
                let head = trees[..at].iter().rev().find(
                    |t| !matches!(t, TokenTree::Punct(bang) if bang.as_char() == '!'),
                );
                let is_cfg = group.delimiter() == Delimiter::Parenthesis
                    && matches!(head, Some(TokenTree::Ident(ident)) if ident == "cfg" || ident == "cfg_attr");
                (is_cfg && names_feature(&group.stream()))
                    || names_feature_in_a_cfg(&group.stream())
            })
        }

        /// The features `rocm`'s own `e2e-test-hooks` feature turns on in
        /// other packages, as `package/feature` entries.
        fn rocm_hooks_feature_entries() -> Vec<String> {
            let manifest = std::fs::read_to_string(repo_root().join("apps/rocm/Cargo.toml"))
                .expect("apps/rocm/Cargo.toml is readable");
            let manifest: toml::Table = manifest.parse().expect("apps/rocm/Cargo.toml parses");
            manifest["features"][FEATURE]
                .as_array()
                .expect("rocm defines an `e2e-test-hooks` feature list")
                .iter()
                .map(|entry| {
                    entry
                        .as_str()
                        .expect("a feature entry is a string")
                        .to_owned()
                })
                .collect()
        }

        /// The command that runs `krate`'s tests with the feature on, matched
        /// whole against a step's `run:` value, so an appended `|| true`, a
        /// `--no-run`, a filter that selects nothing or a narrower target
        /// fails the match. rocm-core's step names its own feature
        /// unqualified and passes `--lib`, so rocm-core's integration tests
        /// under `tests/` do not run with the feature. #510 added that step to
        /// run rocm-core's lib tests with the feature. Every other crate takes
        /// the plain form.
        fn hooks_test_command(krate: &str) -> String {
            match krate {
                "rocm-core" => {
                    format!("cargo nextest run --locked -p rocm-core --lib --features {FEATURE}")
                }
                _ => format!("cargo nextest run --locked -p {krate} --features {krate}/{FEATURE}"),
            }
        }

        /// The clippy command that lints the workspace with the feature on.
        fn hooks_clippy_command() -> String {
            format!(
                "cargo clippy --locked --workspace --all-targets --features rocm/{FEATURE} \
                 -- -D warnings"
            )
        }

        /// Whether `step`'s own `run:` value, comments removed and folded onto
        /// one line, is exactly `command`. Only the `run:` key is read, so a
        /// step whose name or comment quotes the command does not match, and a
        /// multi-line script folds into something longer than one command.
        fn runs_exactly(step: &str, command: &str) -> bool {
            let item_indent = indent_of(step.lines().next().expect("a step has a first line"));
            yaml_value_at(step, item_indent + 2, "run").as_deref() == Some(command)
        }

        /// A step's own `if:`, folded onto one line.
        fn step_if(step: &str) -> Option<String> {
            let item_indent = indent_of(step.lines().next().expect("a step has a first line"));
            yaml_value_at(step, item_indent + 2, "if")
        }

        /// Every crate with test code behind `e2e-test-hooks` has its tests
        /// run with the feature on, and the clippy job lints the workspace
        /// both with the feature off and with it on, reaching every crate that
        /// has a seam.
        ///
        /// A test step's `run:` must be exactly [`hooks_test_command`] for the
        /// crate, under exactly the selection gate the other affected-crate
        /// steps use, and must not be made advisory. The two clippy commands
        /// are matched whole against a step's `run:` the same way.
        ///
        /// The crates are found through each package's library, binary,
        /// proc-macro and build-script module trees, the ones
        /// `check-module-size` walks.
        /// Integration tests under a crate's `tests/` directory are not read,
        /// so a test there behind the feature is not checked.
        #[test]
        fn ci_lints_and_tests_every_crate_with_e2e_test_hooks_gated_tests() {
            let packages = reached_source_files().expect("the workspace module tree can be walked");
            let crates = crates_with_hooks_only_tests(&packages);
            for expected in ["rocm", "rocm-core"] {
                assert!(
                    crates.contains(expected),
                    "`{expected}` is missing from the crates with tests behind `{FEATURE}`, \
                     {crates:?}: either the scan has stopped seeing them (fix the scan) or the \
                     crate's last such test was removed (drop it from this list)"
                );
            }

            let ci = read_workflow("ci.yml");
            let test_steps = job_steps(&ci_job(&ci, "test")).expect("the test job has steps");
            for krate in &crates {
                let command = hooks_test_command(krate);
                let running: Vec<&(String, String)> = test_steps
                    .iter()
                    .filter(|(_, step)| runs_exactly(step, &command))
                    .collect();
                assert!(
                    !running.is_empty(),
                    "`{krate}` has tests that exist only with `{FEATURE}`, so the `test` job \
                     needs a step whose `run:` is exactly `{command}`; without one they are \
                     compiled by the feature-on clippy step but never run"
                );
                let gate = selection_gate(krate);
                assert!(
                    running.iter().any(|(_, step)| {
                        step_if(step).as_deref() == Some(gate.as_str())
                            && !step_keys(step).iter().any(|key| key == "continue-on-error")
                    }),
                    "a step running `{krate}`'s `{FEATURE}` tests must have exactly \
                     `if: {gate}` (so it runs whenever `{krate}` is affected) and no \
                     `continue-on-error`; found {:?}",
                    running.iter().map(|(name, _)| name).collect::<Vec<_>>()
                );
            }

            let clippy_steps = job_steps(&ci_job(&ci, "clippy")).expect("the clippy job has steps");
            for command in [
                "cargo clippy --locked --workspace --all-targets -- -D warnings".to_owned(),
                hooks_clippy_command(),
            ] {
                assert!(
                    clippy_steps.iter().any(|(_, step)| {
                        runs_exactly(step, &command)
                            && step_if(step).as_deref()
                                == Some("needs.changes.outputs.rust == 'true'")
                            && !step_keys(step).iter().any(|key| key == "continue-on-error")
                    }),
                    "the clippy job must run `{command}` whenever Rust changed, with no \
                     `continue-on-error`: the feature-off and feature-on runs each lint code the \
                     other never compiles"
                );
            }

            let seams = crates_with_hooks_seams(&packages);
            for expected in ["rocm", "rocm-core", "rocm-engine-lemonade"] {
                assert!(
                    seams.contains(expected),
                    "`{expected}` is missing from the crates with code behind `{FEATURE}`, \
                     {seams:?}: either the seam scan has stopped seeing it (fix the scan) or the \
                     crate's last such code was removed (drop it from this list)"
                );
            }
            let enabled = rocm_hooks_feature_entries();
            for krate in seams {
                assert!(
                    krate == "rocm" || enabled.contains(&format!("{krate}/{FEATURE}")),
                    "`{krate}` has code behind `{FEATURE}`, but `rocm/{FEATURE}` does not turn \
                     on `{krate}/{FEATURE}`, so the feature-on clippy step never lints it; add \
                     `{krate}/{FEATURE}` to rocm's `{FEATURE}` feature list, or, if rocm does not \
                     depend on `{krate}`, give the clippy job a feature-on run that reaches it and \
                     teach this check to accept that run"
                );
            }
        }

        fn test_code(source: &str) -> bool {
            has_hooks_only_test_code(source, false)
        }

        #[test]
        fn a_feature_gated_test_is_found() {
            assert!(test_code(
                "#[cfg(test)]\nmod tests {\n    #[cfg(feature = \"e2e-test-hooks\")]\n    #[test]\n    fn t() {}\n}\n"
            ));
            assert!(test_code(
                "#[cfg(all(feature = \"e2e-test-hooks\", target_os = \"linux\"))]\n#[tokio::test]\nasync fn t() {}\n"
            ));
        }

        #[test]
        fn a_test_gated_on_the_feature_being_off_is_not_found() {
            assert!(!test_code(
                "#[cfg(test)]\nmod tests {\n    #[cfg(not(feature = \"e2e-test-hooks\"))]\n    #[test]\n    fn t() {}\n}\n"
            ));
            assert!(!test_code(
                "#[cfg(test)]\nmod tests {\n    #[cfg(not(any(unix, feature = \"e2e-test-hooks\")))]\n    #[test]\n    fn t() {}\n}\n"
            ));
        }

        #[test]
        fn a_doubly_negated_feature_counts_as_on() {
            assert!(test_code(
                "#[cfg(not(not(feature = \"e2e-test-hooks\")))]\n#[test]\nfn t() {}\n"
            ));
        }

        /// A gated module, a gated statement inside an ungated test, a
        /// `cfg_attr` in either polarity, a `cfg!` and a gated helper inside
        /// the test module all change what the feature-on build tests.
        #[test]
        fn gating_below_or_around_the_test_fn_is_found() {
            for source in [
                "#[cfg(all(test, feature = \"e2e-test-hooks\"))]\nmod hooks {\n    #[test]\n    fn t() {}\n}\n",
                "#[cfg(feature = \"e2e-test-hooks\")]\nmod hooks {\n    #[cfg(test)]\n    mod tests {\n        #[test]\n        fn t() {}\n    }\n}\n",
                "#[cfg(test)]\nmod tests {\n    #[test]\n    fn t() {\n        #[cfg(feature = \"e2e-test-hooks\")]\n        {\n            assert!(true);\n        }\n    }\n}\n",
                "#[cfg(test)]\nmod tests {\n    #[cfg_attr(not(feature = \"e2e-test-hooks\"), ignore)]\n    #[test]\n    fn t() {}\n}\n",
                "#[cfg(test)]\nmod tests {\n    #[cfg_attr(feature = \"e2e-test-hooks\", ignore)]\n    #[test]\n    fn t() {}\n}\n",
                "#[test]\nfn t() {\n    if cfg!(feature = \"e2e-test-hooks\") {}\n}\n",
                "#[cfg(test)]\nmod tests {\n    #[cfg(feature = \"e2e-test-hooks\")]\n    use std::env;\n}\n",
                "#[cfg(feature = \"e2e-test-hooks\")]\nmod hooks;\n",
            ] {
                assert!(test_code(source), "not found in:\n{source}");
            }
        }

        /// Each shape below reaches feature-on test code through one branch of
        /// the scanner: a test-gated member of an impl or a trait that names
        /// the feature itself, a plain test member of an impl or a trait the
        /// feature gates, a file whose own `#![cfg(test)]` makes it test code,
        /// and a file whose own `#![cfg(feature = ..)]` puts every test in it
        /// behind the feature.
        #[test]
        fn impl_and_trait_members_and_inner_file_attributes_are_found() {
            for (branch, source) in [
                (
                    "impl member",
                    "struct S;\nimpl S {\n    #[cfg(all(test, feature = \"e2e-test-hooks\"))]\n    fn helper() {}\n}\n",
                ),
                (
                    "trait member",
                    "trait T {\n    #[cfg(all(test, feature = \"e2e-test-hooks\"))]\n    fn helper() {}\n}\n",
                ),
                (
                    "test member of a feature-gated impl",
                    "struct S;\n#[cfg(feature = \"e2e-test-hooks\")]\nimpl S {\n    #[cfg(test)]\n    fn helper() {}\n}\n",
                ),
                (
                    "test member of a feature-gated trait",
                    "#[cfg(feature = \"e2e-test-hooks\")]\ntrait T {\n    #[cfg(test)]\n    fn helper() {}\n}\n",
                ),
                (
                    "inner #![cfg(test)]",
                    "#![cfg(test)]\n#[cfg(feature = \"e2e-test-hooks\")]\npub fn plant() {}\n",
                ),
                (
                    "inner feature attribute",
                    "#![cfg(feature = \"e2e-test-hooks\")]\n#[cfg(test)]\nmod tests {\n    #[test]\n    fn t() {}\n}\n",
                ),
            ] {
                assert!(test_code(source), "{branch} not found in:\n{source}");
            }
        }

        /// A Windows checkout gives `xtask/` and `tests/` CRLF line endings,
        /// and a file can open with a byte order mark. Neither may make the
        /// item scanner, [`has_hooks_only_test_code`], panic or change its
        /// answer: a doc comment's span ends after the `\r` of its line
        /// ending, and `syn::parse_file` strips a BOM before it records
        /// offsets, so re-lexing a slice of the source by an item's span breaks
        /// on both.
        #[test]
        fn crlf_line_endings_and_a_byte_order_mark_do_not_change_the_answer() {
            let gated = "//! Inner docs.\n/// Outer docs.\nfn seam() {}\n#[cfg(test)]\nmod tests {\n    \
                         /// A test.\n    #[cfg(feature = \"e2e-test-hooks\")]\n    #[test]\n    fn t() {}\n}\n";
            let plain = gated.replace("#[cfg(feature = \"e2e-test-hooks\")]", "");
            for (source, expected) in [(gated.to_owned(), true), (plain, false)] {
                for variant in [
                    source.replace('\n', "\r\n"),
                    format!("\u{feff}{source}"),
                    format!("\u{feff}{}", source.replace('\n', "\r\n")),
                ] {
                    assert_eq!(test_code(&variant), expected, "{variant:?}");
                }
            }
        }

        /// Everything in a file only test builds reach is test code.
        #[test]
        fn a_gated_helper_in_a_test_only_file_is_found() {
            let source = "#[cfg(feature = \"e2e-test-hooks\")]\npub fn plant() {}\n";
            assert!(has_hooks_only_test_code(source, true));
            assert!(!has_hooks_only_test_code(source, false));
        }

        /// Production seams, the feature named in a string or a comment, and
        /// a different feature are not test code behind this one.
        #[test]
        fn production_seams_strings_and_other_features_are_not_found() {
            for source in [
                "#[cfg(feature = \"e2e-test-hooks\")]\nfn seam() {}\n",
                "#[cfg(test)]\nmod tests {\n    #[test]\n    fn t() {\n        let _ = \"#[cfg(feature = \\\"e2e-test-hooks\\\")]\";\n    }\n}\n",
                "#[cfg(test)]\nmod tests {\n    // #[cfg(feature = \"e2e-test-hooks\")]\n    #[test]\n    fn t() {}\n}\n",
                "#[cfg(test)]\nmod tests {\n    #[cfg(feature = \"other-hooks\")]\n    #[test]\n    fn t() {}\n}\n",
            ] {
                assert!(!test_code(source), "wrongly found in:\n{source}");
            }
        }

        #[test]
        fn the_seam_scan_sees_either_polarity_and_nothing_else() {
            let seam = source_names_feature_in_a_cfg;
            assert!(seam(
                "#[cfg(not(feature = \"e2e-test-hooks\"))]\nfn f() {}\n"
            ));
            assert!(seam(
                "fn f() -> bool { cfg!(feature = \"e2e-test-hooks\") }\n"
            ));
            assert!(seam(
                "#[cfg_attr(feature = \"e2e-test-hooks\", allow(dead_code))]\nfn f() {}\n"
            ));
            assert!(seam("#![cfg(feature = \"e2e-test-hooks\")]\nfn f() {}\n"));
            assert!(seam(
                "#![cfg_attr(not(feature = \"e2e-test-hooks\"), allow(dead_code))]\nfn f() {}\n"
            ));
            assert!(!seam(
                "fn f() -> &'static str { \"feature = e2e-test-hooks\" }\n"
            ));
            assert!(!seam(
                "#[doc = \"cfg(feature = \\\"e2e-test-hooks\\\")\"]\nfn f() {}\n"
            ));
        }

        /// The seam scan reads a file with CRLF line endings, a byte order mark,
        /// or a shebang line, and answers as it does for the plain text. Each
        /// variant is written to a file and handed to [`crates_with_hooks_seams`],
        /// so the test drives the same read-and-parse path the contract runs on
        /// the workspace. The shebang rows hold an unterminated `"`, which is
        /// not valid Rust tokens: they are the rows lexing the raw file would
        /// fail on. The CRLF and byte-order-mark rows pin parity with the item
        /// scanner, which reads the same variants.
        #[test]
        fn the_seam_scan_reads_crlf_bom_and_shebang_sources() {
            let seam =
                "//! Docs.\n/// Doc.\n#[cfg(not(feature = \"e2e-test-hooks\"))]\nfn f() {}\n";
            let plain = seam.replace("e2e-test-hooks", "other-hooks");
            let dir = tempfile::tempdir().expect("a scratch dir");
            for (source, expected) in [(seam.to_owned(), true), (plain, false)] {
                for variant in [
                    source.clone(),
                    source.replace('\n', "\r\n"),
                    format!("\u{feff}{source}"),
                    format!("\u{feff}{}", source.replace('\n', "\r\n")),
                    format!("#!/bin/sh -c \"x\n{source}"),
                ] {
                    let file = dir.path().join("lib.rs");
                    std::fs::write(&file, &variant).expect("write the fixture");
                    let packages: Vec<ReachedPackage> =
                        vec![("demo".to_owned(), vec![(file, false)])];
                    assert_eq!(
                        crates_with_hooks_seams(&packages).contains("demo"),
                        expected,
                        "{variant:?}"
                    );
                }
            }
        }

        /// A step named after `command`, with `run` as its `run:` line.
        fn step_named_for(command: &str, run: &str) -> String {
            format!(
                "      - name: {command}\n        # {command}\n        if: x\n        run: {run}\n"
            )
        }

        /// The test step matcher takes only the exact command as the whole
        /// `run:` value, and rejects every row below for not being that one
        /// command. Some rows would keep the step green while its tests do not
        /// run or a failure does not fail it (`|| true`, `--no-run`, an
        /// `echo`); a `-E` filter narrows which tests run, and `--lib` changes
        /// which targets are selected; the `set +e` script would still fail
        /// with the command, since a script's status is its last command's,
        /// but the check does not reason about scripts, so it accepts only the
        /// command on its own. The command is still accepted with a trailing
        /// comment, or alone under any block header.
        #[test]
        fn the_test_step_matcher_takes_only_the_exact_command() {
            let rocm = hooks_test_command("rocm");
            assert_eq!(
                rocm,
                "cargo nextest run --locked -p rocm --features rocm/e2e-test-hooks"
            );
            for run in [
                rocm.clone(),
                format!("{rocm} # why"),
                format!("|\n          {rocm}"),
                format!(">-\n          {rocm}"),
                format!("|-\n          {rocm}"),
                format!(">\n          {rocm}"),
                format!("|+\n          {rocm}"),
                format!("|2\n          {rocm}"),
                format!(">2-\n          {rocm}"),
            ] {
                assert!(
                    runs_exactly(&step_named_for(&rocm, &run), &rocm),
                    "rejected `run: {run}`"
                );
            }
            for run in [
                format!("{rocm} || true"),
                rocm.replace("run --locked", "run --no-run --locked"),
                format!("{rocm} -E 'not test(/./)'"),
                rocm.replace("-p rocm ", "-p rocm --lib "),
                "echo skipped".to_owned(),
                format!("echo {rocm}"),
                format!("|\n          set +e\n          {rocm}"),
            ] {
                assert!(
                    !runs_exactly(&step_named_for(&rocm, &run), &rocm),
                    "accepted `run: {run}`"
                );
            }
        }

        /// The clippy commands go through the same matcher: an appended
        /// `|| true`, an `echo` in place of the command, and a dropped
        /// `--features` are each rejected.
        #[test]
        fn the_clippy_step_matcher_takes_only_the_exact_command() {
            let clippy = hooks_clippy_command();
            assert!(runs_exactly(&step_named_for(&clippy, &clippy), &clippy));
            for run in [
                format!("{clippy} || true"),
                "echo skipped".to_owned(),
                clippy.replace(&format!(" --features rocm/{FEATURE}"), ""),
            ] {
                assert!(
                    !runs_exactly(&step_named_for(&clippy, &run), &clippy),
                    "accepted `run: {run}`"
                );
            }
        }

        #[test]
        fn the_selection_gate_is_the_rocm_core_steps() {
            let ci = read_workflow("ci.yml");
            let steps = job_steps(&ci_job(&ci, "test")).expect("the test job has steps");
            let (_, step) = steps
                .iter()
                .find(|(name, _)| name == "Test rocm-core with e2e-test-hooks")
                .expect("the rocm-core step exists");
            assert_eq!(step_if(step), Some(selection_gate("rocm-core")));
        }
    }
}
