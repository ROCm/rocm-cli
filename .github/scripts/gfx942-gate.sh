#!/usr/bin/env bash
# Copyright © Advanced Micro Devices, Inc., or its affiliates.
#
# SPDX-License-Identifier: MIT

# Decide whether a run's gfx942 requirement is met.
#
# A run has one gfx942 lane: `e2e-gpu-queue`, an MI325X of the shared GPU queue. The lane is put in one class from its job result, its `skipped`
# output and whether its report artifact was uploaded:
#
#   passed     the lane succeeded AND uploaded its report
#   failed     the lane ran and failed (whatever it uploaded), or ended with a
#              result nobody here has reasoned about
#   no-report  the lane succeeded but exported no report: ran, proved nothing
#   absent     skipped, cancelled, not in the run, or said it skipped itself on
#              purpose: no evidence either way
#
# When GFX942_REQUIRED is `true` (a run the queue lane takes: a pull request from
# this repository, a push, or a dispatch that selects it), the requirement is met only when the lane `passed`: a lane that failed, exported no
# report or did not finish fails the check, since a skipped lane is never a pass.
#
# Otherwise (a fork's pull request, a Dependabot-triggered run, a dispatch of
# other lanes, or the queue switched off by QUEUE_PR_GATE) there is no
# requirement, and the script only says so.
#
# Inputs (environment):
#   GFX942_REQUIRED       `true` for the requirement above.
#   QUEUE_RESULT          `e2e-gpu-queue`'s result: the `needs` vocabulary.
#   QUEUE_SKIPPED         `true` when the queue lane skipped itself on purpose.
#   QUEUE_ARTIFACT        the queue lane's report artifact name.
#   ARTIFACTS             the run's artifact names, one per line.
#   GITHUB_STEP_SUMMARY   as GitHub provides it.
set -euo pipefail

required="${GFX942_REQUIRED:-false}"
artifacts="${ARTIFACTS-}"
summary_file="${GITHUB_STEP_SUMMARY:-/dev/null}"
result="${QUEUE_RESULT-}"
skipped="${QUEUE_SKIPPED-}"
artifact="${QUEUE_ARTIFACT:?QUEUE_ARTIFACT is required}"

if [[ "${required}" != true ]]; then
  echo "### gfx942: :information_source: no gfx942 requirement for this run" >>"${summary_file}"
  echo "- queue lane, MI325X (\`e2e-gpu-queue\`): required on a pull request from this repository that touches serve paths, a push, or a dispatch that selects it, unless Dependabot triggered the run, while QUEUE_PR_GATE is on (result: ${result:-absent})" >>"${summary_file}"
  echo "gfx942: no requirement for this run (queue lane result: ${result:-absent})"
  exit 0
fi

case "${result}" in
  success)
    if [[ "${skipped}" = true ]]; then
      queue=absent
    elif grep -qxF -- "${artifact}" <<<"${artifacts}"; then
      queue=passed
    else
      queue=no-report
    fi
    ;;
  failure | timed_out) queue=failed ;;
  cancelled | skipped | "") queue=absent ;;
  # A result nobody here has reasoned about must not read as an absent lane.
  *) queue=failed ;;
esac

verdict=1
case "${queue}" in
  passed)
    verdict=0
    reason="the queue lane passed with a report"
    ;;
  failed) reason="the queue lane ran and failed" ;;
  no-report) reason="the queue lane exported no report" ;;
  *)
    if [[ "${result}" = success ]]; then
      reason="the queue lane skipped itself, and a skipped lane is never a pass"
    else
      reason="the queue lane did not finish (skipped or cancelled), and a lane that did not finish is never a pass"
    fi
    ;;
esac

mark=":white_check_mark:"
[[ "${verdict}" = 0 ]] || mark=":x:"
{
  echo "### gfx942: ${mark} ${reason}"
  echo "- queue lane, MI325X (\`e2e-gpu-queue\`): ${queue} (result: ${result:-absent})"
  if [[ "${queue}" = absent && "${result}" = cancelled ]]; then
    echo "- The queue lane was cancelled (cut off by its timeout, or its run was cancelled): re-run it."
  elif [[ "${queue}" = absent ]]; then
    echo "- The queue lane did not run for this push (refused for the nightly window, or skipped itself): re-run it once it can."
  fi
} >>"${summary_file}"
echo "gfx942 queue lane: ${queue}; ${reason}"
if [[ "${verdict}" != 0 ]]; then
  echo "::error::gfx942 requirement not met: ${reason} (queue: ${queue})"
fi
exit "${verdict}"
