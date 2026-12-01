#!/usr/bin/env bash
# Copyright © Advanced Micro Devices, Inc., or its affiliates.
#
# SPDX-License-Identifier: MIT

# Turn one self-hosted Strix Halo lane's settled result into a pass or a fail.
#
# The lane itself cannot be a required check: its job is skipped on a change
# that does not touch `serve`, and a skipped matrix job reports under the
# unresolved name `... ${{ matrix.sdk_version }})`, so a required context named
# after the `current` leg would stay pending forever on that pull request. A job
# that always runs under a fixed name can be required, and this script is its
# verdict, fed by `settle-e2e-lanes.sh` (which gives up on a lane that never got
# a runner instead of waiting a day for one).
#
#   CHANGES_RESULT  `needs.changes.result`: the lane's own gate is the `changes`
#                   job, so a `changes` that did not succeed means nobody knows
#                   whether the lane should have run -> fail
#   SERVE           `needs.changes.outputs.serve`: `true` means the lane was due
#                   to run on this change; anything else means it skips by design
#   LANE_ID         the lane's id in LANE_RESULTS
#   LANE_RESULTS    the settle job's `lane_results` output,
#                   `{"<id>": {"result": "<result>"}}`
#
#   serve is `true`:  the lane must be `success`. `failure`, `cancelled`,
#                     `abandoned` (no runner took it before the deadline),
#                     `absent`, `unreadable`, `skipped` and `pending` all fail: a lane that
#                     was due and did not pass is not a pass.
#   serve is not true: the lane skipped by design, so it passes whatever it
#                     reports.
#
# Exits 0 to pass, 1 to fail; the reason is the last line printed.
set -euo pipefail

: "${CHANGES_RESULT:?CHANGES_RESULT is required}"
: "${LANE_ID:?LANE_ID is required}"
serve="${SERVE:-}"
lane_results="${LANE_RESULTS:-}"
[[ -n "${lane_results}" ]] || lane_results='{}'

if [[ "${CHANGES_RESULT}" != "success" ]]; then
  echo "::error::the \`changes\` job ended ${CHANGES_RESULT}, so it is unknown whether ${LANE_ID} was due to run"
  exit 1
fi

if [[ "${serve}" != "true" ]]; then
  echo "${LANE_ID} is not due on this change (serve=${serve:-unset}): passing"
  exit 0
fi

# `result` is read with `// "absent"` so a lane missing from the output (the
# settle job failed before writing it) reads as `absent` and fails below. Output
# that is not JSON reads as `unreadable` rather than letting jq's own exit code
# (5) end the script, so the exit code stays 0 or 1.
result=$(jq -r --arg id "${LANE_ID}" '.[$id].result // "absent"' <<<"${lane_results}" 2>/dev/null) ||
  result=unreadable

if [[ "${result}" == "success" ]]; then
  echo "${LANE_ID} passed"
  exit 0
fi

echo "::error::${LANE_ID} was due to run on this change and ended '${result}'"
exit 1
