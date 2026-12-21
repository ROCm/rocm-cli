<!--
Copyright © Advanced Micro Devices, Inc., or its affiliates.

SPDX-License-Identifier: MIT
-->

# Commit Signatures and Sign-off

Every commit that lands in this repository must be:

1. **Cryptographically signed** — so authorship is verifiable and history
   cannot be silently forged or impersonated.
2. **Signed-off** — a DCO `Signed-off-by:` trailer, certifying you have the
   right to submit the change under the project license.

Both requirements are **enforced**, not advisory: local git hooks and a CI job
check them. This page is the walk-through for setting up signing and for
registering your key on GitHub; the sections below hold the steps. What each
check does, which flags it takes and where it runs are stated by the code and
config that run it:

- `cargo hooks verify-commits --help` (or `cargo xtask verify-commits --help`) and the module doc of
  [verify_commits.rs](../xtask/src/verify_commits.rs)
- the `commit-signatures` job in [ci.yml](../.github/workflows/ci.yml)
- the `commit-signing-configured` and `verify-commits` hooks in
  [.pre-commit-config.yaml](../.pre-commit-config.yaml), which
  [CONTRIBUTING.md](../CONTRIBUTING.md) says how to install

## Setting Up Signing

You can sign with SSH (simplest if you already have an SSH key) or GPG.

### SSH signing

```bash
git config --global gpg.format ssh
git config --global user.signingkey ~/.ssh/id_ed25519.pub
git config --global commit.gpgsign true
```

### GPG signing

```bash
git config --global gpg.format openpgp        # the default
git config --global user.signingkey <your-gpg-key-id>
git config --global commit.gpgsign true
```

With `commit.gpgsign true` set, commits are signed automatically. Add the
sign-off trailer with `-s`:

```bash
git commit -s -m "Your message"
```

To add sign-off to a range of existing commits:

```bash
git rebase --signoff <base>
```

## Registering Your Key on GitHub (required for CI)

CI uses **strict** verification: it asks GitHub whether each commit's signature
is `verified`. For GitHub to report a commit as **Verified** you must:

- Add your signing key under **Settings → SSH and GPG keys** (an SSH *signing*
  key, or your GPG public key).
- Ensure the email in your committer identity is a **verified email** on your
  GitHub account.

If either is missing, the signature exists but GitHub will not mark it
"Verified", and the CI gate will fail.

## Native GitHub Ruleset (Maintainers)

A maintainer can also require signed commits natively through a repository
ruleset, alongside the in-repo check. The "Why a check here beside GitHub's
signed-commits ruleset" section of the
[verify_commits.rs](../xtask/src/verify_commits.rs) module doc says what the
ruleset leaves open. To create one:

```bash
gh api -X POST /repos/<owner>/<repo>/rulesets \
  --input - <<'JSON'
{
  "name": "Require signed commits",
  "target": "branch",
  "enforcement": "active",
  "conditions": {
    "ref_name": { "include": ["~DEFAULT_BRANCH"], "exclude": [] }
  },
  "rules": [
    { "type": "required_signatures" }
  ]
}
JSON
```
