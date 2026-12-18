<!--
Copyright © Advanced Micro Devices, Inc., or its affiliates.

SPDX-License-Identifier: MIT
-->

# Contributing to ROCm CLI

Thank you for your interest in contributing. This page covers how to get started, how work is tracked, and what to expect from the review process.

## Code of Conduct

By participating in this project you agree to abide by the [Code of Conduct](https://github.com/ROCm/rocm-cli/blob/main/CODE_OF_CONDUCT.md).

## Issue tracking

Bug reports and feature requests are tracked as [GitHub Issues](https://github.com/ROCm/rocm-cli/issues). Before opening a new issue, search existing ones to avoid duplicates.

## Branch and commit naming

Use [Conventional Commits](https://www.conventionalcommits.org/) for commit messages:

```text
feat: add support for vLLM multi-GPU serving
fix: correct VRAM probe when amd-smi is absent
docs: clarify GPU selection flag behavior
chore: bump rust-toolchain to 1.96
```

Branch names should be short and descriptive:

```text
feat/vllm-multi-gpu
fix/vram-probe-fallback
```

## Development setup

Prerequisites: Rust (see `rust-toolchain.toml` for the pinned version) and [uv](https://github.com/astral-sh/uv) (for `prek` and the scripts).

```bash
git clone https://github.com/ROCm/rocm-cli
cd rocm-cli
uv tool install prek        # alternative: cargo install --locked prek
prek install                # fast checks on every commit
prek install -t pre-push    # heavier checks on push (clippy + tests of the crates the push affects)
```

`prek` runs the same checks locally that CI enforces. `.pre-commit-config.yaml` says which hook runs at which stage, on which files and why, and CI is the gate: a hook is an early warning. `prek run --all-files` runs every commit-stage hook over the whole tree, not the pre-push hooks. Some hooks rewrite files, so start from a clean working tree and read the diff it leaves. A hook for a generated file (`MANIFEST.md`, `THIRD_PARTY_NOTICES.txt`, `doctor-catalog.json`) rewrites it, which stops the commit so you can re-stage the refreshed file.

`prek` shows a passing hook's output only when the hook is `verbose` or you run `prek run -v`. A hook that skips its check, for example because its tool is missing, still passes (the `license-headers` hook is the exception: its comment in `.pre-commit-config.yaml` says what it does without `hawkeye`). A hook that can skip is `verbose`, so the reason it skipped prints under its `Passed` line.

`prek` runs some hooks at the same time, so their results can arrive in a different order from the one in `.pre-commit-config.yaml`. The header of that file says how the order is set. Most hooks that run a repository check call `cargo hooks <command>`; the comment on the `hooks` alias in `.cargo/config.toml` says what that is, and `cargo xtask <command>` runs the same checks.

The pre-push hooks check only the crates your push affects, selected the way CI's `cargo xtask affected` does, and skip a step that already passed on the same tree. Each step prints the scope it chose and why, or why it skipped. The module docs of `xtask/src/prepush.rs` and `xtask/src/prepush_stamp.rs` say how. To see what a push would check without compiling anything (the steps are `clippy`, `clippy-e2e`, and `test`), run:

```bash
cargo xtask pre-push-check test --dry-run --base origin/main
```

The `clippy` and `cargo test` hooks build with the `e2e-test-hooks` feature off. CI's feature-on clippy and test steps run only in CI, or by hand with the commands of the steps in `.github/workflows/ci.yml` that name `e2e-test-hooks`.

Some hooks need a tool installed locally, which `prek` does not provision: `hawkeye` (license headers), `cargo-about` (`THIRD_PARTY_NOTICES.txt`), `lychee` (markdown links) and PowerShell with PSScriptAnalyzer (`.ps1` files). Install the version CI uses, so a local run applies the rules CI does:

- `hawkeye`: the version `HAWKEYE_VERSION` names in the `license-headers` job of `.github/workflows/ci.yml`. The comment beside it says how to install it. The comment on the `license-headers` hook in `.pre-commit-config.yaml` says what the hook does without the binary and which files it scans.
- `cargo-about`: `cargo xtask tpn` names the version and prints the install command when it is missing or another version.
- `lychee`: `cargo xtask lychee` does the same.
- PowerShell: the PSScriptAnalyzer version is the one pinned in the `powershell-lint` job of `.github/workflows/ci.yml`. `cargo xtask powershell-lint` says when it runs or skips and how to install the module.

To commit or push without a hook, for example while you iterate without its tool, name it: `SKIP=<hook id> git commit ...` or `SKIP=<hook id> git push`. The CI job for that check still enforces it.

### Workspace layout

The workspace contains these top-level components:

| Path | Description |
| --- | --- |
| `apps/rocm` | Main CLI binary |
| `apps/rocmd` | Background daemon |
| `crates/rocm-core` | Core library |
| `crates/rocm-dash-*` | Dashboard terminal user interface (TUI) libraries |
| `crates/rocm-engine-protocol` | Engine inter-process communication (IPC) protocol |
| `engines/` | Inference engine adapters (lemonade, vllm, aim) |

### Module organization

New subcommands and subsystems default to their own file from day one. Don't let them grow inside `main.rs`/`lib.rs` waiting for a future extraction pass. See [`docs/architecture.md`](https://github.com/ROCm/rocm-cli/blob/main/docs/architecture.md) for the two extraction patterns in use, the current module map, and the module-organization convention in full.

The `docs-links` job below checks the file links in that document, including every concrete file citation in the per-crate inventories. It checks that they resolve, not that the prose is accurate. Every production source file must also appear in it (see below). Its section headings and directory names stay bare and unchecked.

Crate-layering invariants, such as `rocmd` never depending on `rocm`, are enforced by `cargo xtask check-crate-edges` (`xtask/src/crate_edges.rs`). File size is checked by `cargo xtask check-module-size` (`xtask/src/module_size.rs`): no source file may exceed 1,500 production lines, test code excluded. A change that would cross the limit splits the file in the same change instead. The `clippy` CI job fails on a file over the limit. The `cargo-module-size` pre-commit hook is the local mirror of that CI step: it runs the same check and refuses the commit (it only runs if you installed the hooks).

The hook measures the working tree, so it also fails on a Rust file under a crate's `src/` that no `mod` declares, even an untracked scratch file. It also refuses every intermediate commit of a split spread over several commits; commit those steps with `SKIP=cargo-module-size git commit ...`. `docs/architecture.md` has the details.

Copies of a helper function are checked by `cargo xtask check-duplicate-helpers` (`xtask/src/duplicate_helpers.rs`), and `duplicate-helpers.toml` lists the groups that exist. The module doc of `xtask/src/duplicate_helpers.rs` says what the check sees and does not see; its failure names every location and says how to resolve it. It also runs as a pre-commit hook if you installed the hooks, and like the module-size hook it reads the working tree, so it refuses the first commit of a consolidation split over several commits; commit those steps with `SKIP=cargo-duplicate-helpers git commit ...`.

Every production source file, meaning a `.rs` file under `apps/*/src`, `crates/*/src` or `engines/*/src`, must have an entry in `docs/architecture.md`. So must every `.rs` file under `xtask/src`, `tests/e2e-cucumber/src` and `tests/e2e-cucumber/tests`. Out of scope are `build.rs` files and the `tests/` and `examples/` trees of the product crates. Test-only helpers (`test_support.rs`, `test_env.rs`, `*_proptests.rs`, `*_props.rs`, `*_properties.rs`) of those product crates need no entry; the `xtask` and `tests/e2e-cucumber` trees have no such exemption.

An entry is a relative markdown link to the file, and it has to render as a link. A path inside an HTML comment, a code block, or a code span does not count, and neither does a malformed link (such as one missing its `)`) or an image. Use an inline `[text](path)` link with its text on one line; reference-style links, a `?query` suffix, and root-relative paths are not recognized.

`cargo xtask check-architecture-doc` (`xtask/src/architecture_doc.rs`) enforces this in the `clippy` CI job and in the `architecture-doc` prek hook, which runs on every commit and every push, over the whole tree. A file with no entry fails it, and there is no exemption list. This is the opposite direction to the `lychee` check below, which only confirms that links already in the doc still resolve. The check does not read the prose of an entry, so keeping a description true when a file's role changes is still up to you.

Every local (relative-path) Markdown link and `#anchor` fragment in the repository (outside `docs/rocm-docs/`, which `docs-build` covers instead, and hidden directories such as `.github/`, which neither check walks) is checked by the `docs-links` CI job and by the `lychee` prek hook above, both configured by `lychee.toml` (which lists the current exclusions). Both run offline only, so they don't catch broken external `https://` links.

Because only links are checked, cite a specific repository file as a link relative to the citing file, `[fix.rs](../crates/rocm-core/src/fix.rs)` from `docs/`, instead of a bare backtick path, which nothing checks. The full rule, including the link forms that fail the check and the places it doesn't apply (`.github/`, links leaving a `skills/` folder, and `docs/rocm-docs/` along with this file and README.md, which it includes), is in [AGENTS.md](https://github.com/ROCm/rocm-cli/blob/main/AGENTS.md) section 5 ("Investigate rocm-cli Before Editing"); it applies to citations you add or edit.

The docs site also includes part of README.md, CONTRIBUTING.md, `docs/vllm.md` and `docs/wsl.md`: `{include}` directives under `docs/rocm-docs/` pull in a part of each, bounded by anchors that are each a phrase from the included file or an HTML comment marker in it. Search `docs/rocm-docs/` for a file's name to find the pages that include it. Rewording a sentence or heading that an anchor names, or moving a marker, needs the including page's edit in the same change. A dead anchor fails the docs-site build, so build the site before pushing; `.github/workflows/ci.yml` shows how.

### Updating the AIM catalog

AIM model entries are hand-maintained in `crates/rocm-core/src/model_catalog.json`; see [`docs/aim-catalog.md`](https://github.com/ROCm/rocm-cli/blob/main/docs/aim-catalog.md) for the refresh process and staleness warning.

### Test commands

Run the tests with these commands:

| Component | Command |
| --- | --- |
| Rust (all crates) | `cargo test` |
| Lint and format check | `prek run --all-files` |

See the [testing guide](https://github.com/ROCm/rocm-cli/blob/main/docs/testing.md) for how to write, run and check tests and the [manual testing guide](https://github.com/ROCm/rocm-cli/blob/main/docs/manual-testing.md) for manual QA steps. [AGENTS.md section 8](https://github.com/ROCm/rocm-cli/blob/main/AGENTS.md) says how hooks and CI gate a change, including the end-to-end scenarios that `cargo test` skips.

## Making changes

To contribute a change:

1. **Fork** the repository and create a branch from `main`.
2. **Make your changes.** Keep commits focused, with one logical change per commit.
3. **Add or update tests** for any new behavior.
4. **Install the hooks and run the tests relevant to your change** before opening a PR. CI gates the pull request ([AGENTS.md section 8](https://github.com/ROCm/rocm-cli/blob/main/AGENTS.md)).
5. **Open a pull request** against `main` with a clear title and description following the Conventional Commits format.

### Commit signing and sign-off

Commits must be both cryptographically **signed** and carry a Developer Certificate of Origin (DCO) **`Signed-off-by`** trailer. Use `git commit -s` to add the trailer automatically. The prek hooks and CI check both.

See [Commit signatures](https://github.com/ROCm/rocm-cli/blob/main/docs/commit-signatures.md) for how to set up SSH or GPG signing and register the key on GitHub so it shows as "Verified".

### Commit messages are public history

Once a pull request merges, its commit messages are public history that is not rewritten, so they are reviewed for accuracy on the same footing as the diff. AGENTS.md section 5 states the rule for contributors and section 11 for reviewers.

### What reviewers look for

Reviewers look for the following:

- Tests cover the new behavior
- No secrets, credentials, or internal hostnames in committed files
- Third-party dependencies recorded in `Cargo.lock`
- License headers on new source files (see `licenserc.toml`)

Reviewers also apply the rules in AGENTS.md section 11, and section 8 for a scenario moved out of an e2e run that gates a merge. The pre-flight checklist in section 13 points at the section that owns each of its items.

## Reporting security issues

Do **not** open a public GitHub Issue for security vulnerabilities. See [SECURITY.md](https://github.com/ROCm/rocm-cli/blob/main/SECURITY.md) for the responsible disclosure process.

## License

By contributing you agree that your contributions will be licensed under the [MIT License](https://github.com/ROCm/rocm-cli/blob/main/LICENSE.TXT).
