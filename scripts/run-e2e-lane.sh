#!/usr/bin/env bash
# Copyright © Advanced Micro Devices, Inc., or its affiliates.
#
# SPDX-License-Identifier: MIT

# One lane of the nightly on the shared GPU queue: the full E2E suite, nightly
# scenarios included, on the one GPU the lane was given, once for each ROCm
# channel.
#
# It mirrors the self-hosted nightly jobs (`e2e-gpu-nightly-strix` in nightly.yml,
# a matrix over the release and nightly channels) from a cold start: the lane is a
# fresh container holding a checkout of the commit under test, with no
# toolchain, build or runtime cached from an earlier run. The build is shared;
# each channel gets its own runtimes, its own suite run, and its own directory
# under the lane's out, `<channel>/results`. Both channels always run, so one
# failing does not hide the other; the lane fails if either did. The queue side
# runs this from the checkout's root. What a lane must and must not write is in
# docs/nightly-on-the-queue.md.
#
# Inputs, all optional:
#   E2E_CHANNELS   the ROCm channels to run, in order: release, nightly, or
#                  both (default "release nightly")
#   E2E_LANE_WORK  where the build and runtimes go (default /var/tmp/e2e-lane)
#   LANE_OUT       where reported files go (default /out)
#   E2E_EXPECT_GPU whether the lane has a GPU (default 1: every queue lane is
#                  given one); the suite fails rather than passing with every
#                  GPU scenario skipped. Set but empty, it leaves the lane
#                  undeclared, which switches that check off. See
#                  tests/e2e-cucumber/README.md.

set -euo pipefail

cd "$(dirname "$0")/.."
out="${LANE_OUT:-/out}"
work="${E2E_LANE_WORK:-/var/tmp/e2e-lane}"
channels="${E2E_CHANNELS:-release nightly}"

# The lane fetches only the host's crates, so a build target set from outside
# would need crates it skips and meet the network without a retry. Refused
# before anything is installed. This covers the environment variable only.
if [[ -n "${CARGO_BUILD_TARGET:-}" ]]; then
  echo "CARGO_BUILD_TARGET is set; unset it: the lane fetches only the host's crates" >&2
  exit 1
fi

export E2E_INCLUDE_NIGHTLY="${E2E_INCLUDE_NIGHTLY-1}"
export E2E_EXPECT_GPU="${E2E_EXPECT_GPU-1}"
export E2E_SERVE_TIMEOUT_SECS="${E2E_SERVE_TIMEOUT_SECS:-300}"

# The channels are checked before anything is built, so a typo costs nothing.
# Each at most once: a repeat would rerun into the same pre-warm tree and
# overwrite that channel's results.
seen=" "
for channel in ${channels}; do
  case "${channel}" in
    release | nightly) ;;
    *)
      echo "E2E_CHANNELS: unknown channel '${channel}' (release or nightly)" >&2
      exit 2
      ;;
  esac
  if [[ "${seen}" == *" ${channel} "* ]]; then
    echo "E2E_CHANNELS: channel '${channel}' is named twice" >&2
    exit 2
  fi
  seen+="${channel} "
done
# Words, not characters: a tab or a newline alone is no channel either.
# shellcheck disable=SC2086
set -- ${channels}
if [[ "$#" -eq 0 ]]; then
  echo "E2E_CHANNELS names no channel" >&2
  exit 2
fi

# After each channel's run, so a failing suite still reports which scenarios
# failed. The lane's status stays the suite's: a failed copy only warns.
save_results() {
  local channel="$1"
  if [[ -d tests/e2e-cucumber/results ]]; then
    mkdir -p "${out}/${channel}/results" &&
      cp -R tests/e2e-cucumber/results/. "${out}/${channel}/results/" ||
      echo "warning: could not copy the E2E results to ${out}/${channel}" >&2
  fi
}

# A lane that exits non-zero after this point leaves a note of how it ended in
# `${out}/lane-status.txt`, so a failure that stops the script before the channel
# loop, or a channel that fails, still leaves something to read. The argument and channel checks above
# run first and write nothing. `lane.log` is the harness's, not written here.
# The lane's status stays the one it was ending with (the trap does not exit); a
# failed write only warns. A signal sent to the script itself writes no note:
# bash reports no status to the trap then.
channels_failed=""
# shellcheck disable=SC2329 # run by the EXIT trap, which shellcheck cannot follow
lane_end() {
  local rc=$?
  trap - EXIT
  if [[ "${rc}" -ne 0 ]]; then
    {
      mkdir -p "${out}" &&
        {
          echo "status=${rc}"
          echo "channels_failed=${channels_failed# }"
        } >"${out}/lane-status.txt" &&
        sync
    } 2>/dev/null ||
      echo "warning: could not write ${out}/lane-status.txt" >&2
  fi
}
trap lane_end EXIT

# One tree on one filesystem: uv only hardlinks out of its cache into a runtime
# on the same mount, and copies every file otherwise (see e2e-selfhosted.yml).
mkdir -p "${work}"
export CARGO_TARGET_DIR="${work}/target"
export E2E_SHARED_CACHE_DIR="${work}/shared"
export E2E_SHARED_UV_CACHE_DIR="${work}/uv-cache"
# A command that reaches the network, run again when it fails: a mirror
# mid-sync, a dropped connection, a node whose route out is down for a minute.
# A lane starts cold, so each of these steps stands in front of the whole suite
# and one failed fetch would cost the lane its night. For fetches only: a build
# or a test that fails is not run again. A failure that will not change (a 404,
# a lockfile out of date) is retried too, and costs the delays before the lane
# fails with the command's own status.
#   retry <attempts> <seconds between attempts> <command...>
retry() {
  local attempts="$1" delay="$2" attempt status
  shift 2
  for ((attempt = 1; ; attempt++)); do
    status=0
    "$@" || status=$?
    if [[ "${status}" -eq 0 ]]; then
      return 0
    fi
    if [[ "${attempt}" -ge "${attempts}" ]]; then
      echo "$* failed after ${attempt} attempts (status ${status})" >&2
      return "${status}"
    fi
    echo "$* failed (attempt ${attempt}, status ${status}); retrying in ${delay}s" >&2
    sleep "${delay}"
  done
}

# What a cold Ubuntu build needs, as the WSL lane in e2e-selfhosted.yml
# installs it; the ROCm dev images carry a compiler but not these. A failed
# install is retried together with the update that precedes it: a mirror
# mid-sync fails an install for a few minutes, and an install that fails on a
# pool that moved since the update needs fresh lists.
# shellcheck disable=SC2329 # run by `retry`, which shellcheck cannot follow
apt_get_update_and_install() {
  # A failed update is no failure: a pocket without a Release file
  # (security.ubuntu.com, 2026-12-10) makes it exit 100 though the lists that
  # did load carry these packages. The install decides, and `retry` runs both
  # again when it fails.
  apt-get update -qq || echo "apt-get update failed; trying the install" >&2
  DEBIAN_FRONTEND=noninteractive apt-get install -y -qq --no-install-recommends \
    pkg-config build-essential libcap-dev >/dev/null
}
if ! command -v pkg-config >/dev/null || [[ ! -e /usr/include/sys/capability.h ]]; then
  retry 4 60 apt_get_update_and_install
fi

if ! command -v cargo >/dev/null; then
  # A pinned rustup-init, checked against the SHA-256 recorded here, not a
  # script piped into a shell. To move to a newer rustup, replace the version
  # and both sums with those published beside its rustup-init.
  rustup_version="1.29.3"
  case "$(uname -m)" in
    x86_64)
      rustup_triple="x86_64-unknown-linux-gnu"
      rustup_sha256="b1c8cb14e30889e7e2999e6b69e62d9e9b9ffc0f4df8180564d306d9680e6c55"
      ;;
    aarch64 | arm64)
      rustup_triple="aarch64-unknown-linux-gnu"
      rustup_sha256="9f608c142e0e38a78957d0661ba1dfaf0b6fb37184cfaa4b9a0aa57af6184282"
      ;;
    *)
      echo "no pinned rustup-init for $(uname -m)" >&2
      exit 1
      ;;
  esac
  rustup_init="${work}/rustup-init"
  # Bounded in time as well: a stalled connection is no failure for `retry` to
  # act on.
  retry 4 15 curl --proto '=https' --tlsv1.2 -sSf -o "${rustup_init}" \
    --connect-timeout 30 --max-time 300 \
    "https://static.rust-lang.org/rustup/archive/${rustup_version}/${rustup_triple}/rustup-init"
  if ! echo "${rustup_sha256}  ${rustup_init}" | sha256sum -c --quiet -; then
    echo "rustup-init ${rustup_version} does not match its recorded SHA-256" >&2
    exit 1
  fi
  chmod +x "${rustup_init}"
  # No default toolchain: rust-toolchain.toml pins it, and the first cargo
  # call in this checkout installs that one.
  "${rustup_init}" -y --profile minimal --default-toolchain none
  # shellcheck source=/dev/null
  . "${HOME}/.cargo/env"
fi

bash .github/scripts/gpu-preflight.sh
preflight_done=0

# The two fetches in front of the build, each retried on its own. The first cargo
# call in this checkout downloads the toolchain rust-toolchain.toml names: that
# relies on rustup's proxy installing it on first call, and is a no-op where
# cargo is not rustup-managed. Then the crates are fetched, so the build below
# does not meet the network. Only the host's are: the build, the pre-warm and
# the suite all run on the host (see the CARGO_BUILD_TARGET check at the top).
retry 4 30 cargo --version
# Captured first, so a cargo that fails here aborts the lane with its own error.
cargo_info="$(cargo -vV)"
host=""
while read -r key value; do
  if [[ "${key}" == "host:" ]]; then host="${value}"; fi
done <<<"${cargo_info}"
if [[ -z "${host}" ]]; then
  echo "cargo did not report its host triple" >&2
  exit 1
fi
retry 4 30 cargo fetch --locked --target "${host}"

# The e2e-test-hooks feature is the floor a pre-built binary must carry (xtask
# builds a superset of it); see the e2e-gpu-strix-ubuntu job in e2e-selfhosted.yml.
cargo build --release -p rocm -p rocmd --features rocm/e2e-test-hooks
export ROCM_CLI_BINARY="${CARGO_TARGET_DIR}/release/rocm"
export ROCM_CLI_ROCMD_BINARY="${CARGO_TARGET_DIR}/release/rocmd"

# One channel: its runtimes, installed in place, never moved (install sdk bakes
# absolute paths into the runtime manifest; see `xtask e2e-prewarm`), in a tree
# of its own so the two channels' runtimes never meet; then the full suite on
# the build. A failure is returned, not fatal, so the next channel still runs.
run_channel() {
  local channel="$1"
  # The suite writes here, and a channel must not report the last one's files,
  # even when its own preflight fails below. Returned, not ignored: the
  # caller's `||` turns `set -e` off in here.
  rm -rf tests/e2e-cucumber/results || return $?
  # The first channel's preflight ran before the build. A later one runs after
  # the previous suite, which may have left a model server on the GPU, as each
  # channel's job in nightly.yml starts with its own.
  if [[ "${preflight_done}" == 1 ]]; then
    bash .github/scripts/gpu-preflight.sh || return $?
  fi
  preflight_done=1
  local prewarm="${work}/prewarm-${channel}"
  export E2E_SHARED_RUNTIMES_DIR="${prewarm}/data/runtimes"
  HF_HOME="${E2E_SHARED_CACHE_DIR}/huggingface" \
    UV_CACHE_DIR="${E2E_SHARED_UV_CACHE_DIR}" \
    cargo xtask e2e-prewarm --channel "${channel}" --prewarm-dir "${prewarm}" ||
    return $?
  cargo xtask e2e
}

status=0
for channel in ${channels}; do
  echo "== channel ${channel}"
  rc=0
  run_channel "${channel}" || rc=$?
  save_results "${channel}"
  if [[ "${rc}" -ne 0 ]]; then
    channels_failed+=" ${channel}"
    echo "channel ${channel} failed (status ${rc})" >&2
    [[ "${status}" -ne 0 ]] || status="${rc}"
  fi
done
exit "${status}"
