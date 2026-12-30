<!--
Copyright © Advanced Micro Devices, Inc., or its affiliates.

SPDX-License-Identifier: MIT
-->

# Release Trust

rocm-cli release packages are protected in two layers:

1. Every bundle has a `.sha256` checksum, and installers verify it before
   activation.
2. Release packaging can emit detached RSA/SHA-256 `.sig` files, and release
   and nightly CI require those signatures for every bundle archive they
   publish, the archives the installers download.

## Signing Inputs

Release packaging is produced by `cargo xtask package <dist-name>`, which writes
the `.sha256` sidecar and emits the detached `.sig` when a signing key is
configured. Set one of these secrets or environment variables before release
packaging:

```text
ROCM_CLI_SIGNING_PRIVATE_KEY_PEM
ROCM_CLI_SIGNING_PRIVATE_KEY_PATH
```

Stable release and nightly CI set `ROCM_CLI_REQUIRE_SIGNATURE=1`, so packaging
fails if no signing key is configured or the `.sig` is not produced. They then
run the dist verifier, `cargo xtask verify-dist --require-signatures`, before
anything is uploaded, so neither workflow publishes an unsigned bundle archive.

In CI the private key is a secret of two GitHub environments, not of the
repository: `nightly-signing` (deployment branch `main`, no required reviewers,
because the nightly runs unattended) and `release-signing` (release tags and the
branches a release is dispatched from). Only the signing jobs read it
(`sign-nightly-linux`, `sign-nightly-windows`, `sign-release-linux` and
`sign-release-windows`), each declaring its environment and doing nothing but
packaging, signing and verifying the binaries the build jobs hand over as
workflow artifacts. The jobs that build, stage and publish never see it, and a
contract test in [workflow_contract.rs](../xtask/src/workflow_contract.rs) fails
if the key appears anywhere else.

Those four jobs, and the pull-request bundles (unsigned), run one definition of
that sequence: the [package-dist](../.github/actions/package-dist/action.yml)
action. It takes the artifact name, the version, the binaries and the key as
inputs, hands the key only to its packaging step, and passes the binaries to
`cargo xtask package` and `cargo xtask verify-dist` as `--binary` and the artifact
name to `verify-dist` as `--artifact-name`. The contract test holds the action to
the same duties as the job that runs it.

`--require-signatures` requires signatures that *verify*, not merely exist, and
it never falls back to checking that a `.sig` file is present: a sidecar made
with the wrong key, truncated or corrupted would pass that check. A run that
asks for signatures but resolves no key fails. The
[verify_dist_trust.rs](../xtask/src/verify_dist_trust.rs) module doc says how the
key is chosen and why a run fails closed, and
[verify_dist.rs](../xtask/src/verify_dist.rs) owns the other flags.

A release is uploaded as a draft and published only after both platform jobs
pass their readiness checks, so a failed platform job does not publish a partial
stable release. Nightly builds work the same way: the combined Linux and Windows
asset set is staged and verified before it replaces the public `nightly`
release, and if a platform job fails the previous public nightly stays.

## Installer Verification

Installers always verify checksums, and while a release key is pinned they
verify the detached signature on every install whatever the channel, except
a `pr-<number>` channel (see [Pull request builds](#pull-request-builds)). The
release public keys are pinned in both [install.sh](../install.sh) and
[install.ps1](../install.ps1), in two slots. The current slot (canonical copy
[rocm-cli-release-current-public.pem](keys/rocm-cli-release-current-public.pem))
holds the key that releases up to the signing-key rotation were signed with. The
next slot (canonical copy
[rocm-cli-release-next-public.pem](keys/rocm-cli-release-next-public.pem)) holds
the key that signs releases since. The installers trust both, so a release signed
with either verifies, a key always resolves, and a missing `.sig` sidecar fails
the install (again except on a `pr-<number>` channel, which empties the key
list). An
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
(`-----BEGIN PUBLIC KEY-----`) public key.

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


### Pull request builds

The `pr-<number>` channel (`install.sh pr-1234`, or `ROCM_CLI_CHANNEL=pr-1234`
for `install.ps1`) installs the bundle CI built for a pull request. That bundle
is a workflow artifact, not a release asset: CI does not sign it, so the
pinned release keys are not applied and the install trusts the bundle's
`.sha256` sidecar alone, which guards the download but not its origin. The
installer says so when it installs. Asking for a signature anyway, with
`ROCM_CLI_REQUIRE_SIGNATURE=1` (or `true`, `yes` or `on`, in any case) or a
public key, fails instead of being skipped, and `ROCM_CLI_DOWNLOAD_BASE` is refused with this channel by both installers,
`ROCM_CLI_ARCHIVE` and `ROCM_CLI_DOWNLOAD_ONLY` by `install.sh`, which is the
one that has them. These builds are for trying a pull request, never for a
release or an offline mirror.

## PyPI Wheel Channel

The release workflow builds a Python wheel for each platform from the binaries
it has just built and signed, and can publish them to PyPI. **Publishing is
off**: the `publish-pypi` job in [release.yml](../.github/workflows/release.yml)
runs only when the repository variable `ROCM_CLI_PUBLISH_PYPI` is `1` or `true`,
and the owner must first register the `rocm-cli` project on PyPI, and on TestPyPI
for a rehearsal, and add this workflow and its `pypi` environment as the
project's Trusted Publisher. Until then nothing is uploaded and the release asset
set is unchanged. Nothing in the user documentation tells anyone to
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
  produced it. `pip` does not verify attestations at install time, so for a
  plain `pip install` this is an auditable provenance record, not an
  install-time gate. It is served from PyPI's integrity API,
  `https://pypi.org/integrity/rocm-cli/<version>/<filename>/provenance`.

Anyone who needs the detached signature as their trust root installs from the
release with `install.sh` or `install.ps1` and verifies there.

Before turning publishing on, restrict the `pypi` environment to `v*` tags and
add required reviewers: TestPyPI and PyPI share that one environment name, and a
manual dispatch with `pypi_repository` set to `pypi` would otherwise publish
irreversibly from any ref.

### Re-uploads

PyPI never lets a version be re-uploaded, even after deletion, so a botched
release is yanked and superseded by a new version rather than replaced. Which tag
spellings map to the same wheel version is in `pep440_version_from_tag` in
[wheel.rs](../xtask/src/wheel.rs).

## WSL ROCDXG Package Verification

The ROCDXG `.deb` is fetched over plain HTTPS and handed to `apt-get install`,
which runs its maintainer scripts as root. rocm-cli therefore checks the package
against a pinned SHA-256 digest before the install step, and on a mismatch the
plan stops before the maintainer scripts run. Verification is on by default.
`ROCM_CLI_ROCDXG_SHA256` supplies a digest for a release rocm-cli has none for, and
a version with no digest is refused rather than installed unauthenticated.
`ROCM_CLI_ROCDXG_ALLOW_UNVERIFIED=1` is the only route to an unverified install,
and it is deliberately explicit so the choice is visible in the plan under
review. The digests, how a digest is chosen and the accepted spellings of the
opt-out are in [rocdxg.rs](../apps/rocm/src/driver_plan/rocdxg.rs)
(`ROCDXG_PINNED_DIGESTS` and `resolve_rocdxg_verification`).

## Runtime Metadata Verification

The Rust metadata cache verifies detached metadata signatures when a metadata
public key is configured:

```text
ROCM_CLI_METADATA_PUBLIC_KEY_PATH
ROCM_CLI_METADATA_PUBLIC_KEY_PEM
ROCM_CLI_REQUIRE_METADATA_SIGNATURE
```

When verification is active, a missing or invalid `.sig` sidecar fails the
metadata fetch, as does `ROCM_CLI_REQUIRE_METADATA_SIGNATURE=1` without a public
key, so rocm-cli never uses unsigned data. `MetadataSignaturePolicy` in
[fetch.rs](../apps/rocm/src/therock/fetch.rs) resolves the inputs through
`resolve_trust_keys` in [trust_key.rs](../crates/rocm-core/src/trust_key.rs),
the routine every signed file's key comes from.

## Model Recipe Index Verification

rocm-cli reads an externally configured model recipe index only when it is signed
with a detached signature and a local public key is provided:

```text
ROCM_CLI_MODEL_RECIPE_INDEX_PATH
ROCM_CLI_MODEL_RECIPE_INDEX_SIGNATURE_PATH
ROCM_CLI_MODEL_RECIPE_INDEX_PUBLIC_KEY_PATH
ROCM_CLI_REQUIRE_MODEL_RECIPE_SIGNATURE
```

A configured index that fails verification makes model recipe loading fail
loudly instead of falling back to the built-in registry. Without an external
index, rocm-cli uses the built-in offline recipe registry.
`load_model_recipe_registry` in
[model_catalog.rs](../crates/rocm-core/src/model_catalog.rs) owns the rest, and
resolves the key through the same routine as the metadata above.

## TheRock Source Base Overrides

rocm-cli hardcodes the pip index and tarball catalog bases it resolves TheRock
SDK artifacts from. They can be overridden for fixture-server testing only, and
no override takes effect unless `ROCM_CLI_THEROCK_ALLOW_BASE_OVERRIDE` is also
set. Without that gate, a stray override left in a
developer's shell cannot redirect a release install to an untrusted host. Set the
gate and the specific base variable together, and only in tests or deliberate
manual QA against a fixture server. The override variables are listed in
[environment-variables.md](rocm-docs/environment-variables.md), and
`therock_base_override_allowed` in
[source.rs](../apps/rocm/src/therock/source.rs) owns the gate.

An override is a deliberate trust decision, not a convenience.

## Test-Only Inputs

Some inputs exist for the end-to-end suite and fixture servers, and each is kept
from reaching a user in a different way:

- `ROCM_CLI_COMFYUI_SOURCE_ARCHIVE_URL_OVERRIDE`,
  `ROCM_CLI_COMFYUI_DEFAULT_ADDRESS_PORT_OVERRIDE` and `ROCM_CLI_TEST_HOST_ROOT`
  exist only in builds compiled with the `e2e-test-hooks` Cargo feature. A shipped
  build does not read them, so a stray environment variable cannot redirect a
  download or change what a release build believes about its hardware. See
  `comfyui_source_archive_url` in [comfyui.rs](../apps/rocm/src/comfyui.rs) and the
  module doc of [hardware_root.rs](../crates/rocm-core/src/hardware_root.rs).
- The dashboard clock file, `<data dir>/telemetry/test-clock-offset`, is read in
  every build, so the E2E suite tests the binary that ships. It can skew
  telemetry but cannot select code or redirect a download, and the data directory
  it lives in is already trusted. Nothing in rocm-cli creates it. See
  `dash_test_clock_file` in [paths.rs](../crates/rocm-core/src/paths.rs) and
  `dash_test_clock_offset_path` in [dash.rs](../apps/rocm/src/dash.rs).

## Key Rotation

The private half of the earlier release signing key was lost, so it can no
longer sign. Releases and nightlies signed from the rotation onward use the new
key, which is pinned in the next slot (see
[Installer Verification](#installer-verification)). The earlier key stays pinned
in the current slot, so installs of releases and nightlies published before the
rotation still verify. Nothing about an install changes for users: the
installers accept a release signed with either key.

## Remaining Owner Step

The release signing keys are published as
[rocm-cli-release-current-public.pem](keys/rocm-cli-release-current-public.pem)
and [rocm-cli-release-next-public.pem](keys/rocm-cli-release-next-public.pem)
and pinned in both installers. The release and nightly workflows sign every
archive the installers download with the private key of the key in use and
verify the signature before upload, and the installers already enforce it (see
[Installer Verification](#installer-verification)). The nightly release also
carries convenience assets uploaded with neither a `.sig` nor a `.sha256` of
their own: `linux-binaries.tar.gz` and `windows-binaries.zip`, byte-identical
copies of the signed Linux and Windows nightly archives, and the standalone
`rocm` and `rocm.exe` binaries, extracted from those archives. No installer
downloads them; to check what you download, prefer the signed archives.

Two owner-controlled inputs are still not published:

- The runtime metadata signing key and the `.sig` sidecars for the metadata.
  Until they are, the CLI pins no metadata key and metadata signature
  verification stays opt-in through the `ROCM_CLI_METADATA_PUBLIC_KEY_PATH`/`_PEM`
  env vars.
- The model recipe index signing key, plus a hosted signed production recipe
  index and source-policy documents. The index's pinned slots stay empty until
  then, so the CLI reads a key only from
  `ROCM_CLI_MODEL_RECIPE_INDEX_PUBLIC_KEY_PATH`.

Do not generate those production keys inside CI.

The trust-root slots are the `PINNED_RELEASE_PUBLIC_KEY_CURRENT`/`_NEXT` slots
in [install.sh](../install.sh), `$PinnedReleasePublicKeyCurrent`/`Next` in
[install.ps1](../install.ps1), and the
`PINNED_MODEL_INDEX_PUBLIC_KEY_CURRENT`/`_NEXT` slots in
[model_catalog.rs](../crates/rocm-core/src/model_catalog.rs), which
[trust_key.rs](../crates/rocm-core/src/trust_key.rs) resolves a key from, an
environment key replacing them. A slot holds a pinned copy of a published key,
and a slot whose key is not published yet (both index slots) must stay `""`.
`cargo xtask verify-pinned-keys` enforces that and compares each pinned copy
with its canonical file under `docs/keys/`. When CI supplies a signing public
key, the same check requires it to equal the current or the next release key.
The full rules, and what a textual check
cannot catch, are in
[verify_pinned_keys.rs](../xtask/src/verify_pinned_keys.rs).

Once the runtime metadata public key and the signed model recipe index (with
its public key) are published, release operators can add
`--require-production-trust` or set `ROCM_CLI_REQUIRE_PRODUCTION_TRUST=1` so the
dist verifier fails unless both are explicitly configured. The flag also checks
the release signing public key, which release and nightly CI already configure.
