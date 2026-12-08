#!/usr/bin/env bash
# Copyright © Advanced Micro Devices, Inc., or its affiliates.
#
# SPDX-License-Identifier: MIT

# Decide whether a pull request's gfx942 requirement is met.
#
# A pull request has one gfx942 lane: `e2e-gpu-queue`, an MI325X of the shared
# GPU queue. The lane is put in one class from its job result, its `skipped`
# output and whether its report artifact was uploaded:
#
#   passed     the lane succeeded AND uploaded its report
#   failed     the lane ran and failed (whatever it uploaded)
#   no-report  the lane succeeded but exported no report: ran, proved nothing
#   absent     skipped, cancelled, not in the run, or said it skipped itself on
#              purpose: no evidence either way
#
# When GFX942_REQUIRED is `true` (a pull request that the queue lane takes):
#
#   - the lane `passed`  -> pass
#   - anything else      -> fail: a lane that ran and failed, one that ran and
#                           proved nothing, and one that did not run are all
#                           missing evidence, and a skipped lane is never a pass
#
# Otherwise (a push, a dispatch, a pull request the queue lane does not take)
# gfx942 is not required of the run, and the lane, where it ran, is judged as the
# generic missing-report check judges every other lane: one that ran (succeeded,
# failed, or was cut off by its timeout, which GitHub reports as cancelled) and
# exported no report fails the check, while a skipped or missing one does not
# (a push whose branch moved on skips, and its newer commit has a run of its
# own). A lane that ran, failed and did export its report is the report's to
# show, as before.
#
# Inputs (environment):
#   GFX942_REQUIRED       `true` for the rule above.
#   QUEUE_RESULT          `e2e-gpu-queue`'s result: the `needs` vocabulary.
#   QUEUE_SKIPPED         `true` when the queue lane skipped itself on purpose.
#   QUEUE_ARTIFACT        the queue lane's report artifact name.
#   ARTIFACTS             the run's artifact names, one per line.
#   GITHUB_STEP_SUMMARY   as GitHub provides it.
set -euo pipefail

required="${GFX942_REQUIRED:-false}"
artifacts="${ARTIFACTS-}"
summary_file="${GITHUB_STEP_SUMMARY:-/dev/null}"

# classify <result> <skipped output> <artifact>
classify() {
  local result="$1" skipped="$2" artifact="$3"
  case "${result}" in
    success)
      if [[ "${skipped}" = true ]]; then
        echo absent
      elif grep -qxF -- "${artifact}" <<<"${artifacts}"; then
        echo passed
      else
        echo no-report
      fi
      ;;
    # Deliberately defensive: `needs.<job>.result` is only ever success, failure,
    # cancelled or skipped (a timeout reads as `cancelled`), so the workflow never
    # reaches `timed_out`, `absent` or the empty string; they keep the gate total
    # for a result of another shape. `gfx942_gate_passes_only_on_a_queue_lane_with_a_report`
    # (xtask/src/workflow_contract.rs) feeds `timed_out` and the empty string.
    failure | timed_out) echo failed ;;
    cancelled | skipped | absent | "") echo absent ;;
    # A result nobody here has reasoned about must not read as an absent lane.
    *) echo failed ;;
  esac
}

# ran_without_report <result> <skipped output> <artifact>: did the lane run to an
# end (or be cut off) and leave no report? As the generic missing-report check
# reads a lane: only a skipped or never-started one is excused.
ran_without_report() {
  local result="$1" skipped="$2" artifact="$3"
  case "${result}" in
    skipped | absent | "") return 1 ;;
    *) ;;
  esac
  [[ "${skipped}" = true ]] && return 1
  ! grep -qxF -- "${artifact}" <<<"${artifacts}"
}

queue=$(classify "${QUEUE_RESULT-}" "${QUEUE_SKIPPED-}" "${QUEUE_ARTIFACT:?QUEUE_ARTIFACT is required}")

verdict=0
if [[ "${required}" = true ]]; then
  if [[ "${queue}" = passed ]]; then
    reason="the queue lane passed with a report"
  elif [[ "${queue}" = failed ]]; then
    verdict=1
    reason="the queue lane ran and failed"
  else
    verdict=1
    reason="the queue lane produced no passing report"
  fi
elif ran_without_report "${QUEUE_RESULT-}" "${QUEUE_SKIPPED-}" "${QUEUE_ARTIFACT}"; then
  verdict=1
  reason="the queue lane ran and exported no report"
else
  reason="gfx942 is not required of this run; a lane that ran fails only if it exported no report"
fi

# A lane that ran, was cut off and left no report is not "absent": say so in the
# label, whether or not gfx942 is required of the run. Only the label differs: the
# verdict above is already set.
queue_label="${queue}"
if [[ "${queue}" = absent ]] &&
  ran_without_report "${QUEUE_RESULT-}" "${QUEUE_SKIPPED-}" "${QUEUE_ARTIFACT}"; then
  queue_label="cut off, no report"
fi

mark=":white_check_mark:"
[[ "${required}" = true ]] || mark=":information_source:"
[[ "${verdict}" = 0 ]] || mark=":x:"
{
  echo "### gfx942: ${mark} ${reason}"
  echo "- queue lane, MI325X (\`e2e-gpu-queue\`): ${queue_label} (result: ${QUEUE_RESULT:-absent})"
  if [[ "${queue}" = absent && "${required}" = true ]]; then
    echo "- The queue lane did not produce a report for this pull request (it was skipped, cancelled or absent: switched off, this branch adds queue-pr-step.yml, or cut off), and a skipped lane is never a pass: re-run once it can."
  fi
} >>"${summary_file}"
echo "gfx942 queue lane: ${queue_label}; ${reason}"
if [[ "${verdict}" != 0 ]]; then
  echo "::error::gfx942 requirement not met: ${reason} (queue: ${queue_label})"
fi
exit "${verdict}"
