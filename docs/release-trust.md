<!--
Copyright © Advanced Micro Devices, Inc., or its affiliates.

SPDX-License-Identifier: MIT
-->

# Release Trust

rocm-cli release packages are protected in two layers:

1. Every bundle has a `.sha256` checksum, and installers verify it before
   activation.
2. Release packaging can emit detached RSA/SHA-256 `.sig` files, and release
   and nightly CI now require those signatures for every bundle archive they
   publish, the archives the installers download.

## Signing Inputs

Release packaging is produced by `cargo xtask package <dist-name>`, a
cross-platform command that builds the bundle (`.tar.gz` on Unix, `.zip` on
Windows), writes the `.sha256` sidecar, and emits the detached `.sig` when a
signing key is configured.

Set one of these secrets or environment variables before release packaging:

```text
ROCM_CLI_SIGNING_PRIVATE_KEY_PEM
ROCM_CLI_SIGNING_PRIVATE_KEY_PATH
```

Stable release and nightly CI set `ROCM_CLI_REQUIRE_SIGNATURE=1`, so packaging
fails if no signing key is configured or if the `.sig` file is not produced. The
packaging steps also stop if the `.sig` is missing and run the dist verifier
with `--require-signatures` before anything is uploaded, and the nightly publish
job verifies the combined asset set the same way before replacing the public
`nightly` release, so neither workflow publishes an unsigned bundle archive. The
nightly release's convenience assets, attached after those checks, carry no
sidecars (see
[Remaining Owner Step](#remaining-owner-step)).

Release CI also runs the cross-platform dist verifier before upload. Release
jobs name both the versioned archive and the generic installer-facing archive,
so CI fails if an installer asset alias is missing:

```bash
python scripts/release_readiness.py \
  --dist dist \
  --require-signatures \
  --require-rocm-asset-names \
  --require-exact-assets \
  --asset rocm-cli-v0.1.0-linux-amd64.tar.gz \
  --asset rocm-cli-linux-amd64.tar.gz
```

The verifier confirms each named archive has the required rocm-cli bundle
files, and confirms the `.sha256` sidecar matches the archive bytes and names
the archive being published.

`--require-signatures` requires signatures that *verify*, not merely exist: each
archive must have a non-empty `.sig` sidecar, and that signature must check out
against the release signing public key via `cargo xtask verify`. The key is
taken from `--public-key` when given, then from the key file named by
`ROCM_CLI_SIGNING_PUBLIC_KEY_PATH`, then from the inline
`ROCM_CLI_SIGNING_PUBLIC_KEY_PEM` that release and nightly CI wire from the
signing-key secret — the same path-before-PEM precedence `install.sh` applies to
the public key, and `cargo xtask package` to the private one. If none resolves,
the gate fails. It deliberately does
not fall back to checking that a `.sig` file is present: a sidecar produced by
the wrong key, truncated, or corrupted would pass such a check, and because an
unset GitHub secret expands to the empty string, the fallback would be reached
silently whenever the secret was removed or rotated away. The log line
`signature verification key:` names the key the run actually used, and is
printed as soon as the key resolves so that a run which then fails verification
still records which trust root it used.

Verification is driven by what the run asks for, not by what happens to be in
the environment: `--require-signatures`, `--require-production-trust` or an
explicit `--public-key` — or the environment equivalents of the first two,
`ROCM_CLI_REQUIRE_SIGNATURE` and `ROCM_CLI_REQUIRE_PRODUCTION_TRUST`. The
bundle-packaging steps set `ROCM_CLI_REQUIRE_SIGNATURE=1` on the step that runs
the gate — "Package release bundle" and "Package Windows bundle" in
[`release.yml`](../.github/workflows/release.yml), "Package nightly bundle" and
"Package Windows bundle" in [`nightly.yml`](../.github/workflows/nightly.yml) —
while production trust is set once at workflow level, from the
`ROCM_CLI_REQUIRE_PRODUCTION_TRUST` repository variable in each file's top-level
`env:` block. Note that exporting `ROCM_CLI_REQUIRE_SIGNATURE=1` for
packaging therefore also requires a resolvable signing key, where before it
needed only a `.sig`.
Previously a key present in
`ROCM_CLI_SIGNING_PUBLIC_KEY_PEM` was enough to opportunistically verify even
without those flags; that trigger was removed when the flags began to imply
verification, so a readiness run that asks for neither now checks neither
signature presence nor validity. Every `release.yml` and `nightly.yml`
invocation passes `--require-signatures`, so no workflow takes that path.

Release CI also enables `--require-rocm-asset-names`, which rejects branch-like,
path-like, or otherwise unsupported archive names before upload.

Release CI also enables `--require-exact-assets`. That rejects stale
publishable files in `dist`, including old `.tar.gz`/`.zip` archives and orphan
`.sha256` or `.sig` sidecars, unless they are explicitly named by `--asset` and
therefore verified before upload.

Release workflow uploads Linux and Windows assets into a draft GitHub release.
The draft is published only after both platform jobs pass their readiness
checks, so a failed Windows package does not publish a Linux-only stable
release by accident.

Nightly builds use the same readiness checks for both the timestamped nightly
archives and the generic installer-facing nightly aliases. Linux creates a
temporary staging release, Windows uploads to that staging release, and the
publish job downloads and re-verifies the combined Linux plus Windows asset set
before replacing the public `nightly` release. If Windows fails, the previous
public nightly remains available and the temporary staging release is removed.

The opt-in `@lifecycle` install-lifecycle E2E scenarios cover both path and PEM
signing inputs with generated local keys. Those keys are test material only;
they are not trust roots.

## Linux Build Inputs And The Build-Twice Check

The Linux release binaries are built in the "Build release binaries" step of
[release.yml](../.github/workflows/release.yml), inside the
`quay.io/pypa/manylinux2014_x86_64` container, with these inputs fixed:

- the container image is pinned by digest, not by tag;
- `cargo build --locked` builds `Cargo.lock` exactly as committed, with the
  toolchain [rust-toolchain.toml](../rust-toolchain.toml) names. Every other
  cargo command in the workflow passes `--locked` too: the `xtask` alias in
  [.cargo/config.toml](../.cargo/config.toml) does not, and a host-side
  `cargo xtask` run before the build would otherwise rewrite an out-of-date
  `Cargo.lock` that the container then builds. The test
  `release_cargo_commands_are_locked` in
  [workflow_contract.rs](../xtask/src/workflow_contract.rs) fails on one
  without it;
- `RUSTFLAGS` (the workflow's `-D warnings`) reaches the container and carries
  `--remap-path-prefix` for `CARGO_HOME` and `RUSTUP_HOME`, so the dependency
  and toolchain source paths compiled into the binaries (panic locations,
  debug info) read `/cargo-home` and `/rustup-home` wherever those directories
  really are;
- `SOURCE_DATE_EPOCH` is set to the commit time;
- the checkout is mounted at `/work` and built there, so the source path the
  compiler sees does not depend on where the runner checked it out.

[reproducible-build.yml](../.github/workflows/reproducible-build.yml) checks
that these inputs are enough. It runs the same container build twice, on two
runners, with `CARGO_HOME` and `RUSTUP_HOME` at different paths inside the
container (in one build `RUSTUP_HOME` is outside `CARGO_HOME`), and fails
unless `rocm` and `rocmd` have the same SHA-256 digest in both builds
([reproducible_build_check.py](../scripts/reproducible_build_check.py) compares
them). The source path is not varied: both builds, like the release, mount the
checkout at `/work`, so the different checkout directories on the two runners
are invisible to the compiler. It runs daily, on a manual dispatch, and on a
pull request that changes `release.yml`, the check itself or
`rust-toolchain.toml`. It is not a required check, so a dependency change that
breaks it shows up in the next daily run rather than on the pull request.

Two tests in [workflow_contract.rs](../xtask/src/workflow_contract.rs) keep
the check pointed at the release's build.
`reproducible_build_matches_the_release_build` fails if the two container
builds differ in the image, the variables passed in or their values (every
variable but `CARGO_HOME`, `RUSTUP_HOME` and `ROCM_CLI_RELEASE_REF` must be
passed bare, and its value from the step, job and workflow `env:` and from
any assignment before `docker run` must match), the source mount and working
directory, or the script run inside the container; and if the release build
loses `--locked`, the remaps or their order, or `SOURCE_DATE_EPOCH`.
`reproducible_build_layouts_differ` fails if the two matrix rows stop
differing in checkout directory, `CARGO_HOME` and `RUSTUP_HOME`, or if the
`release` row stops using release.yml's paths. Run them, and
`release_cargo_commands_are_locked`, with `cargo test -p xtask reproducible_build`
and `cargo test -p xtask release_cargo_commands_are_locked`. The comparator's
network-free self-test, which ci.yml runs, is
`python scripts/reproducible_build_check.py --self-test`. To repeat the check
by hand on a host with Docker, run the two builds the workflow's `build` job
runs, write a manifest from each with
`python scripts/reproducible_build_check.py manifest --bin-dir target/release --name rocm --name rocmd --out <layout>.sha256`,
and compare them with
`python scripts/reproducible_build_check.py compare --name rocm --name rocmd release.sha256 relocated.sha256`.

Where the check's builds differ from the release's on purpose or by
construction:

- each build starts from empty Cargo and rustup homes and installs rustup and
  the toolchain itself. The release mounts the runner's `~/.cargo` as
  `CARGO_HOME`, so it can reuse a rustup (and any toolchain under
  `~/.cargo/rustup`) the runner already has. The toolchain version is the one
  `rust-toolchain.toml` names either way;
- the release step first runs `yum install -y pkgconfig libcap-devel` in a
  separate `docker run --rm` container. That container is removed before the
  build container starts from the same image, so the packages never reach the
  build and the step has no effect on it; the check leaves it out. It is left
  in release.yml here rather than removed in a reproducibility change.

What the check does not cover:

- the Windows binaries, which are built natively on a hosted runner;
- the archive `cargo xtask package` writes around the binaries, and so its
  `.sha256` and `.sig`;
- a build outside that container image or with a different toolchain;
- a build with the source somewhere other than `/work`;
- a checkout other than the depth-1 one `actions/checkout` makes:
  [build.rs](../apps/rocm/build.rs) embeds `git rev-parse --short HEAD`, whose
  length grows with the number of objects in the clone, so a full clone
  embeds a longer hash than the release did;
- `xtask`, which the step builds but the release does not ship.

## Installer Verification

Installers always verify checksums, and while a release key is pinned they
verify the detached signature on every install whatever the channel, except
a `pr-<number>` channel (see [Pull request builds](#pull-request-builds)). The
release public key is pinned in both [install.sh](../install.sh) and
[install.ps1](../install.ps1) (canonical copy
[rocm-cli-release-current-public.pem](keys/rocm-cli-release-current-public.pem)),
so a key always resolves and a missing `.sig` sidecar fails the install (again
except on a `pr-<number>` channel, which empties the key list). An
unset or `0` `ROCM_CLI_REQUIRE_SIGNATURE` does not turn verification off. A key
supplied through `ROCM_CLI_SIGNING_PUBLIC_KEY_PATH` or
`ROCM_CLI_SIGNING_PUBLIC_KEY_PEM` (or `install.ps1`'s `-SigningPublicKeyPath` or
`-SigningPublicKeyPem`) replaces the pinned keys rather than adding to them, for
example for a private mirror signed with its own key. Were both pinned slots
emptied, an install with no key supplied would skip verification, unless
`ROCM_CLI_REQUIRE_SIGNATURE=1` (or `install.ps1`'s `-RequireSignature`) is set,
which makes it fail for want of a key.

The detached `.sig` sidecar is the raw RSASSA-PKCS#1 v1.5 signature over the
archive's SHA-256 digest, verified against the SubjectPublicKeyInfo
(`-----BEGIN PUBLIC KEY-----`) public key. The Linux installer verifies it with
`openssl`. The Windows installer (`install.ps1`) verifies it with the built-in
.NET RSA APIs and has no runtime dependency on `openssl`: it parses the public
key and calls `RSA.VerifyData` with SHA-256 and PKCS#1 v1.5 padding. This works
on both Windows PowerShell 5.1 (.NET Framework 4.6+, which the
`RSA.VerifyData` overload requires) and PowerShell 7+ (.NET).
`certutil`/`certreq` are not used, because they only verify certificate-backed
CMS/Authenticode blobs, not a raw detached signature checked against a bare
public key.

To verify against a different key:

Linux:

```bash
ROCM_CLI_SIGNING_PUBLIC_KEY_PATH=/path/to/rocm-cli-signing-public-key.pem \
sh ./install.sh release
```

Windows:

```powershell
.\install.ps1 release -SigningPublicKeyPath C:\path\to\rocm-cli-signing-public-key.pem
```

The `@lifecycle` install-lifecycle E2E scenarios cover public-key path and PEM
installer inputs, bad checksums, bad detached signatures, missing required
`.sig` sidecars, and an install with no public key supplied, which falls back to
the pinned release key and rejects the locally signed archive. On Linux two more
run without asking for a signature: with `ROCM_CLI_REQUIRE_SIGNATURE=0`, the
pinned key still rejects the locally signed archive when a specific version is
installed, and with the variable unset a missing `.sig` still fails a release
install. The Windows scenarios additionally run a full signed install over a
loopback HTTP download, proving `install.ps1` verifies with native .NET crypto.
All of those checks happen before activation. Run the current host's set with
`E2E_INCLUDE_LIFECYCLE=1 E2E_ONLY_LIFECYCLE=1 cargo xtask e2e` (see
[`tests/e2e-cucumber/features/install_lifecycle.feature`](../tests/e2e-cucumber/features/install_lifecycle.feature)).

### Pull request builds

The `pr-<number>` channel (`install.sh pr-1234`, or `ROCM_CLI_CHANNEL=pr-1234`
for `install.ps1`) installs the bundle CI built for a pull request. That bundle
is a workflow artifact, not a release asset: CI does not sign it, so the
pinned release keys are not applied and the install trusts the bundle's
`.sha256` sidecar alone, which guards the download but not its origin. The
installer says so when it installs. Asking for a signature anyway, with
`ROCM_CLI_REQUIRE_SIGNATURE=1` or a public key, fails instead of being skipped,
and `ROCM_CLI_DOWNLOAD_BASE` is refused with this channel by both installers,
`ROCM_CLI_ARCHIVE` and `ROCM_CLI_DOWNLOAD_ONLY` by `install.sh`, which is the
one that has them. These builds are for trying a pull request, never for a
release or an offline mirror.

## PyPI Wheel Channel

The release workflow builds a Python wheel for each platform from the binaries
it has just built and signed, and can publish them to PyPI. **Publishing is
off**: the `publish-pypi` job in [release.yml](../.github/workflows/release.yml)
runs only when the repository variable `ROCM_CLI_PUBLISH_PYPI` is `1` or `true`
(every other value, including unset, leaves it skipped), and the owner must
first register the `rocm-cli` project on PyPI, and on TestPyPI for a
rehearsal, and add this workflow and its `pypi` environment as the project's
Trusted Publisher. Until then the wheels are built, smoke-tested and kept as
workflow artifacts, nothing is uploaded, and the release asset set is
unchanged. Nothing in the user documentation tells anyone to
`pip install rocm-cli` for that reason.

A wheel is not covered by the detached `.sig` sidecar described above: PyPI
stores only the uploaded distribution, so a wheel consumer has nowhere to fetch
`<wheel>.sig` from and `pip` would not check it. Do not describe the wheel
channel as detached-signature verified. What it has instead:

- **Trusted Publishing (OIDC).** The publish job authenticates with a
  short-lived OpenID Connect token minted for this repository's release
  workflow and its `pypi` environment, so PyPI accepts `rocm-cli` uploads only
  from that identity. There is no long-lived upload token to leak or rotate.
- **PEP 740 attestations.** `pypa/gh-action-pypi-publish` publishes a signed
  attestation with each wheel, binding the file digest to the workflow that
  produced it; the publish steps do not opt out. `pip` does not verify
  attestations at install time, so for a plain `pip install` this is an
  auditable provenance record, not an install-time gate. It is served from
  PyPI's integrity API,
  `https://pypi.org/integrity/rocm-cli/<version>/<filename>/provenance`.
- **In-pipeline verification.** Each wheel is built in the job that packaged
  and signed the release archive, from the same `target/release` binaries, so
  its `rocm` and `rocmd` are byte-identical to the copies in the signed archive
  for that tag. The release job then installs the wheel into a throwaway
  environment and checks that the installed files are native executables,
  that `rocm --version` reports `rocm-cli X.Y.Z (<tag>, <hash>)` for this tag,
  that `rocmd --version` runs, and that `rocm uninstall --dry-run` leaves them
  alone. The Linux wheel's `manylinux_2_17` tag is read back from the
  binaries with a pinned `auditwheel` (`--check-manylinux` in
  [build_wheel.py](../scripts/build_wheel.py)). The publish job re-checks each
  wheel against its `.sha256` sidecar before upload; the sidecar travels in the
  same artifact, so that catches a file corrupted in storage, not a compromised
  builder that wrote both consistently. The control against that is the
  attestation's binding to the workflow identity.

Anyone who needs the detached signature as their trust root installs from the
release with `install.sh` or `install.ps1` and verifies there.

Before turning publishing on, restrict the `pypi` environment to `v*` tags and
add required reviewers: TestPyPI and PyPI share that one environment name, and a
manual dispatch with `pypi_repository` set to `pypi` would otherwise publish
irreversibly from any ref.

### Version mapping

[build_wheel.py](../scripts/build_wheel.py) maps the git tag onto a PEP 440
version: `vX.Y.Z` to `X.Y.Z`, `-alpha.N` and `-experimental.N` to `X.Y.ZaN`,
`-beta.N` to `X.Y.ZbN`, `-rc.N` to `X.Y.ZrcN`. The wheel's version is the
tag's; it is not compared with `[workspace.package] version`, which is shared by
every crate and not bumped per release. What ties the installed binaries to the
tag is the smoke test's check of `rocm --version`.

The release workflow accepts more tag shapes than PEP 440 can express, such as
`v0.1.0-preview.1`. For those the wheel step prints `wheel skipped: ...` and a
warning annotation, builds no wheel and the release carries on with its
archives; the publish job is skipped too.

While publishing is off, a wheel step that fails does not fail the release
either: those steps are `continue-on-error`, the failure shows on the step and
as a warning annotation, nothing is uploaded or staged, and the publish job
stays skipped. Remove `continue-on-error` from the wheel steps in
[release.yml](../.github/workflows/release.yml) when turning publishing on, so
that a wheel regression blocks the release again.

PyPI never lets a version be re-uploaded, even after deletion. Two consequences
bind the tagging policy: a botched release is yanked and superseded by a new
version rather than replaced, and because `-alpha.N` and `-experimental.N` both
map to `X.Y.ZaN`, only one of the two spellings may be used for a given serial.
Tagging both `v1.2.3-experimental.1` and `v1.2.3-alpha.1` makes the second
release fail at upload.

### What `rocm uninstall` does with a Python-installed binary

`rocm uninstall` removes the `rocm*` files beside the running executable.
Inside a Python environment those files are in the wheel's `RECORD`, so it
leaves them and names the matching `pip`, `pipx` or `uv tool` command instead;
[python_install.rs](../apps/rocm/src/python_install.rs) lists the layouts it
recognises (a `pyvenv.cfg`, or a `RECORD` listing the executable under the
`site-packages`/`dist-packages` folders of Linux, Debian, Fedora, Windows and
`pip install --user`) and resolves a tree it cannot read to "managed". It cannot
see a Windows `pipx` or `uv tool` install run from the launcher those tools copy
into `%USERPROFILE%\.local\bin`, which has no Python environment above it and
looks like an installer-managed binary: uninstall those with `pipx uninstall
rocm-cli` or `uv tool uninstall rocm-cli`.

## WSL ROCDXG Package Verification

The ROCDXG `.deb` is fetched over plain HTTPS from a release page and handed to
`apt-get install`, which runs its maintainer scripts as root. rocm-cli therefore
carries a SHA-256 digest for each published ROCDXG release and checks the
package against it before the install step; on a mismatch the plan stops before
the package's maintainer scripts run. The check is made on a copy root has
placed in `/var/cache/rocm-cli/rocdxg/`, which only root can write, and that
same file is what `apt-get install` reads, so no other local user can change
the package between the check and the install. Verification is on by default
and needs nothing set.

`ROCM_CLI_ROCDXG_SHA256` supplies a digest for a release rocm-cli has none for,
and overrides the pinned digest for one it does:

```bash
ROCM_CLI_ROCDXG_VERSION=<version> \
ROCM_CLI_ROCDXG_SHA256=<64-hex-sha256> rocm install driver --yes
```

A version with no pinned digest and no supplied one is refused: the plan is
built unsupported with no commands, so the failure mode of an unset variable is
a plan that will not run rather than an unauthenticated root install.

`ROCM_CLI_ROCDXG_ALLOW_UNVERIFIED=1` is the only route to an unverified install.
It is deliberately explicit, and the plan then carries a command that prints a
warning naming the version it is not checking, so the choice is visible in the
plan under review and in `state.json` rather than being inferred from a missing
variable. The value is matched against a fixed allowlist of affirmative
spellings — `1`, `true`, `TRUE`, `yes`, `YES`, `on`, `ON` — after trimming
surrounding whitespace; anything else, including `0` and `false`, leaves
verification on.

## Runtime Metadata Verification

The Rust metadata cache can verify detached metadata signatures when a metadata
public key is configured:

```text
ROCM_CLI_METADATA_PUBLIC_KEY_PATH
ROCM_CLI_METADATA_PUBLIC_KEY_PEM
ROCM_CLI_REQUIRE_METADATA_SIGNATURE
```

When verification is active, rocm-cli fetches `<metadata-url>.sig`, verifies the
cached body with `openssl dgst -sha256 -verify`, and records verification
details in the cache metadata. If `ROCM_CLI_REQUIRE_METADATA_SIGNATURE=1` is set
without a public key, or if the sidecar signature is missing or invalid, the
metadata fetch fails and does not use unsigned data.

Developer tests cover this path with generated local RSA keys and tampered
payload rejection:
`metadata_signature_verification_accepts_generated_key_and_rejects_tamper` in
[`apps/rocm/src/therock/fetch.rs`](../apps/rocm/src/therock/fetch.rs).

## Model Recipe Index Verification

rocm-cli can read an externally configured model recipe index only when it is
signed with a detached signature and a local public key is provided:

```text
ROCM_CLI_MODEL_RECIPE_INDEX_PATH
ROCM_CLI_MODEL_RECIPE_INDEX_SIGNATURE_PATH
ROCM_CLI_MODEL_RECIPE_INDEX_PUBLIC_KEY_PATH
ROCM_CLI_REQUIRE_MODEL_RECIPE_SIGNATURE
```

If `ROCM_CLI_MODEL_RECIPE_INDEX_PATH` is set, rocm-cli verifies the index with
`openssl dgst -sha256 -verify` before using it. The default signature path is
`<index>.sig`. If verification fails, model recipe loading fails loudly instead
of using the built-in registry for a configured-but-invalid external index.
Without an external index, rocm-cli uses the built-in offline recipe registry.

Developer tests cover signed-index loading with generated local RSA keys and
tampered payload rejection:
`model_recipe_index_signature_accepts_generated_key_and_rejects_tamper` in
[`crates/rocm-core/src/model_catalog.rs`](../crates/rocm-core/src/model_catalog.rs).

Signed recipe artifact records may also declare an optional `source_policy`
object. Supported policy names are:

- `direct_https_sha256`
- `huggingface_public`
- `huggingface_authenticated`
- `manual_only`

When present, rocm-cli validates the policy while loading the signed index,
shows it in `/model` as a download rule, and enforces it during restricted
artifact prefetch. A declared policy can require HTTPS, required source hosts,
sha256 and size metadata, Hugging Face host scoping, Hugging Face token
approval, or manual-only blocking. Existing signed indexes without
`source_policy` keep the older explicit-review behavior.

## TheRock Source Base Overrides

rocm-cli hardcodes the pip index and tarball catalog bases it resolves TheRock
SDK artifacts from. Eight of those bases can be overridden, for fixture-server
testing only:

```text
ROCM_CLI_THEROCK_RELEASE_PIP_BASE
ROCM_CLI_THEROCK_NIGHTLY_PIP_BASE
ROCM_CLI_THEROCK_RELEASE_TARBALL_BASE
ROCM_CLI_THEROCK_NIGHTLY_TARBALL_BASE
ROCM_CLI_THEROCK_NEXT_PIP_BASE
ROCM_CLI_THEROCK_NEXT_TARBALL_BASE
ROCM_CLI_THEROCK_NEXT_NIGHTLY_PIP_BASE
ROCM_CLI_THEROCK_NEXT_NIGHTLY_TARBALL_BASE
```

The first four address the canonical (earlier) layout, `repo.amd.com` and
`rocm.nightlies.amd.com`, which an install reads only when it pins a build that
exists only there: a ROCm 7 release, or a nightly built before 2026-08-23. The
last four address the newest layout, `stable.repo.amd.com` and
`nightly.repo.amd.com`, which an install with no pin reads, and which a stable
ROCm 10 or newer pin or a nightly built on or after 2026-08-23 reads too.

None of these take effect unless `ROCM_CLI_THEROCK_ALLOW_BASE_OVERRIDE` is also
set to a non-empty value. Without that gate, a stray override left in a
developer's shell environment cannot silently redirect a release install to an
untrusted host; rocm-cli always resolves the hardcoded default base instead.
Set the gate and the specific base variable together, and only in tests or
deliberate manual QA against a fixture server. The `therock-next` E2E scenarios
use exactly this pairing to exercise next-layout dispatch hermetically.

A wheel install records the pip index it resolved from, including an overridden
base, in the runtime's manifest as `index_url`. `rocm engines install vllm` reads
that value back for a ROCm 10.2 runtime and fetches the SDK's own torch stack from
it, without checking its scheme or host, so an override used for one install keeps
being used for that runtime's later vLLM installs, after the override is unset.
Remove and reinstall the runtime, or edit its manifest, to stop that.

## ComfyUI Source Archive Override

rocm-cli hardcodes the URL it downloads the ComfyUI source archive from. It
can be overridden, for fixture-server testing only, and only in builds
compiled with the `e2e-test-hooks` Cargo feature:

```text
ROCM_CLI_COMFYUI_SOURCE_ARCHIVE_URL_OVERRIDE
```

Unlike the TheRock base overrides above, this needs no separate "allow" gate:
the override *logic* does not exist at all in a build without
`e2e-test-hooks` — the accessor compiled in that configuration ignores the
environment entirely and unconditionally returns the hardcoded default URL, so
a stray environment variable can never redirect a production install.

## ComfyUI Default Address Port Override

This one is not about download integrity; it is listed here beside the other
`e2e-test-hooks` override. `rocm comfyui status` and the chat's status answer
check ComfyUI's default address when rocm-cli has no record of the ComfyUI it
started, or one it cannot parse; `rocm comfyui stop` checks it only for a record
it cannot parse. The port of that address can be overridden, only in builds
compiled with `e2e-test-hooks`, so an E2E scenario decides whether anything
answers there:

```text
ROCM_CLI_COMFYUI_DEFAULT_ADDRESS_PORT_OVERRIDE
```

A build without the feature ignores it. In a build with it, a value that is set
but is not a port number stops the command with a panic rather than probing the
real port.

## Dashboard Test Clock File

`rocm dash` checks for one test-only input that, unlike the override above, is
**not** compiled out of release builds:

```text
<data dir>/telemetry/test-clock-offset
```

When the file exists, the embedded telemetry daemon takes its observation clock
from the directive in it instead of wall time. That is deliberate: it lets the
E2E suite drive the dashboard across metric-validity boundaries
deterministically while testing the same binary that ships, rather than one
built with a test-only feature.

Nothing in rocm-cli creates this file; only the E2E harness plants it, inside
its own isolated data root. If one is found, `rocm dash` logs a WARN naming the
path. Its effect is not limited to displayed timestamps: the clock drives
generation throughput, latency averages and metric freshness, and the
timestamps written into persisted session records. To return to wall time,
remove the file **and restart `rocm dash`** — the path is resolved once per
launch, and deleting the file mid-run leaves the clock pinned at its last
directive.

The directive is an integer offset in seconds, `hold`, or `hold <int>`; it can
skew telemetry but cannot select code or redirect a download. The data directory it lives in
already holds the runtime registry and service records, so write access to it
is already trusted.

## Simulated Host Root

rocm-cli decides what hardware it is running on by reading fixed host paths:
`/dev/kfd`, the render nodes under `/dev/dri`, `/dev/dxg`, the
`/sys/class/kfd/kfd` class device and the KFD topology under it, the DRM cards
under `/sys/class/drm`, the amdgpu PCI driver directory
`/sys/bus/pci/drivers/amdgpu`, `/sys/module/amdgpu` and its `version` file,
`/proc/version`, `/proc/cpuinfo`, `/proc/meminfo`, `/proc/cmdline`,
`/proc/modules`, `/proc/1/cgroup`, the
container markers `/.dockerenv` and `/run/.containerenv`, the `/etc/os-release`
(falling back to `/usr/lib/os-release` when absent, per `os-release(5)`) behind
the distro fields and name `rocm examine --verbose` reports, the modprobe
configuration directories `/etc/modprobe.d`, `/usr/lib/modprobe.d` and
`/run/modprobe.d`, the WSL plumbing under `/usr/lib/wsl` (the `lib` directory and
`lib/libdxcore.so`), and the WSL ROCDXG capability check, which looks for
`lib/librocdxg.so` and `share/rocdxg/dids.conf` under `/opt/rocm` and under each
discovered ROCm install, and `lib/librocdxg.so` again in each directory on
`LD_LIBRARY_PATH`. The E2E suite can point those reads at a directory it populated with a
simulated host instead, but only in builds compiled with the `e2e-test-hooks`
Cargo feature:

```text
ROCM_CLI_TEST_HOST_ROOT
```

Same model as the ComfyUI source archive override above: in a build without
`e2e-test-hooks`, `rocm_core::host_path` is the identity function and never
reads the environment, so a release build always probes the real machine. The
re-rooting changes only where the probes read; the CLI still names the logical
path (`/dev/kfd`) when it reports a device. The dashboard test clock above is
read from a state file by the same binary that ships, while this seam is
compiled out; the difference is the one drawn there: the clock can skew
telemetry but cannot select code or redirect a download, whereas a re-rooted
hardware probe decides which plan runs against the real machine, so it must not
exist in a shipped build.

Some reads stay on the real machine even in a hook build:

- ROCm install discovery itself. Which installs exist, and the paths and
  versions `rocm examine --verbose` reports for them, always come from the real host: the
  CLI prints those paths and can write them into a shell rc file. The one
  re-rooted read under them is the ROCDXG file check above, which looks for its
  two files under each discovered install's path inside the simulated root.
- The `/usr/lib/wsl/lib` loader entry an engine is launched with, and programs
  the probes execute, such as `ldconfig`.
- Every package-manager plan, which reads the real `/etc/os-release` (with the
  same `/usr/lib/os-release` fallback): the OpenMPI, libatomic and libnuma
  install hints, and the driver, OpenMPI and runtime-library installs `rocm`
  runs before serving. Their commands run against the real machine, so a
  simulated host must not pick the distro they are built for.
- Process liveness under `/proc/<pid>` and `/dev/shm` sizing. Both describe
  this process's own environment, not the hardware.

One check is routed but keeps the real device as a veto: the `rocm dash`
pre-flight that decides whether to start `amd-smi`. Because it gates a real
process, `amd-smi` runs only when both the real `/dev/kfd` and the simulated
host's `/dev/kfd` are readable. A simulated host can hide the GPU from the
dashboard, but cannot start `amd-smi` on a machine without one. On WSL the
pre-flight still accepts the CLI's GPU-reachability verdict instead of a device
node, as it always has, so the veto does not apply there.

## Remaining Owner Step

The release signing key is published as
[rocm-cli-release-current-public.pem](keys/rocm-cli-release-current-public.pem)
and pinned in both installers. The release and nightly workflows sign every
archive the installers download with the matching private key and verify the
signature before upload, and the installers already enforce it (see
[Installer Verification](#installer-verification)). The nightly release also
carries convenience assets uploaded with neither a `.sig` nor a `.sha256` of
their own: `linux-binaries.tar.gz` and `windows-binaries.zip`, byte-identical
copies of the signed Linux and Windows nightly archives, and the standalone
`rocm` and `rocm.exe` binaries, extracted from those archives. No installer
downloads them; to check what you download, prefer the signed archives.

Two owner-controlled inputs are still not published:

- The runtime metadata signing key and the `.sig` sidecars for the metadata.
  Until they are, `PINNED_METADATA_PUBLIC_KEY_PEM` stays `""` and metadata
  signature verification stays opt-in through the
  `ROCM_CLI_METADATA_PUBLIC_KEY_PATH`/`_PEM` env vars.
- The model recipe index signing key, plus a hosted signed production recipe
  index and source-policy documents. The CLI pins no key for the index and reads
  one only from `ROCM_CLI_MODEL_RECIPE_INDEX_PUBLIC_KEY_PATH`.

Do not generate those production keys inside CI.

The trust-root slots are the `PINNED_RELEASE_PUBLIC_KEY_CURRENT`/`_NEXT` slots
in [install.sh](../install.sh), `$PinnedReleasePublicKeyCurrent`/`Next` in
[install.ps1](../install.ps1), and `PINNED_METADATA_PUBLIC_KEY_PEM` in
[fetch.rs](../apps/rocm/src/therock/fetch.rs). A slot holds a pinned copy of a
published key, and a slot whose key is not published yet (the `_NEXT`/`Next`
release slots and the metadata slot) must stay `""`, which
`cargo xtask verify-pinned-keys` enforces. It also fails when a pinned copy
differs from its canonical file under `docs/keys/` and, where CI configures a
signing public key (`ROCM_CLI_SIGNING_PUBLIC_KEY_PATH`, else
`ROCM_CLI_SIGNING_PUBLIC_KEY_PEM`), when that key differs from the canonical
current release key, so CI verifies against the key users pin. The release and
nightly workflows always run it; pull-request CI runs it when a
change matches the `heavy` path filter in
[classify-changes](../.github/actions/classify-changes/action.yml), which covers `docs/keys/`, the
installers, every Rust source and `xtask/`. It reads the one assignment
the installer actually uses, so each slot must be assigned exactly once as a
plain declaration, and `install.sh` must mark both of its slots `readonly`.
The full rules, and what a textual check cannot catch, are in
[verify_pinned_keys.rs](../xtask/src/verify_pinned_keys.rs).

Once the runtime metadata public key and the signed model recipe index (with
its public key) are published, release operators can add
`--require-production-trust` or set `ROCM_CLI_REQUIRE_PRODUCTION_TRUST=1` so the
dist verifier fails unless both are explicitly configured. The flag also checks
the release signing public key, which release and nightly CI already configure.
