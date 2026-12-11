#!/usr/bin/env bash
# Copyright © Advanced Micro Devices, Inc., or its affiliates.
#
# SPDX-License-Identifier: MIT

# Decide whether a pull request's Instinct GPU requirement is met.
#
# A pull request has one Instinct lane: `e2e-gpu-queue`, a GPU of the shared GPU
# queue. The queue claims it by GPU family, not by model, so a pull request's lane
# may run on any Instinct GPU (an MI325X, MI300X, MI350X, ...). The lane is put in
# one class from its job result, its `skipped` output and whether its report
# artifact was uploaded:
#
#   passed     the lane succeeded AND uploaded its report
#   failed     the lane ran and failed (whatever it uploaded)
#   no-report  the lane succeeded but exported no report: ran, proved nothing
#   absent     skipped, cancelled, not in the run, or said it skipped itself on
#              purpose: no evidence either way
#
# When INSTINCT_REQUIRED is `true` (a pull request that the queue lane takes):
#
#   - the lane `passed` on a GPU model the queue says it ran on that is an
#     Instinct one (see `instinct_target` below), and its report's gfx target is
#     the one that model has                                 -> pass, whichever
#                                                              Instinct GPU it was
#   - the lane `passed` on any other model, or the report's gfx target is another
#     one or cannot be read (QUEUE_GFX empty or `unknown`)   -> fail: a green
#     report from a GPU that is not an Instinct one, or whose own report
#     disagrees with the queue about it, is not what is required
#   - anything else      -> fail: a lane that ran and failed, one that ran and
#                           proved nothing, and one that did not run are all
#                           missing evidence, and a skipped lane is never a pass
#
# The model is the queue side's word: the name of the lane's directory in the
# queue's results, which the queue names for the beacon that took the lane. The
# gfx target is the lane's own report's (`platform.json`, written by the code
# under test, which a pull request controls), so it decides nothing alone: it is
# a cross-check that must agree with what the queue says the model is.
#
# The gate says the gfx target and the model it got in its message and in the job
# summary, so every pull request's result names the GPU it ran on.
#
# Otherwise (a push, a dispatch, a pull request the queue lane does not take)
# an Instinct GPU is not required of the run by this gate (a push's lane is pinned
# to gfx942 by the queue side, not here), and the lane, where it ran, is judged as
# the generic missing-report check judges every other lane: one that ran
# (succeeded, failed, or was cut off by its timeout, which GitHub reports as
# cancelled) and exported no report fails the check, while a skipped or missing
# one does not (a push whose branch moved on skips, and its newer commit has a run
# of its own). A lane that ran, failed and did export its report is the report's
# to show, as before.
#
# Inputs (environment):
#   INSTINCT_REQUIRED     `true` for the rule above.
#   QUEUE_RESULT          `e2e-gpu-queue`'s result: the `needs` vocabulary.
#   QUEUE_SKIPPED         `true` when the queue lane skipped itself on purpose.
#   QUEUE_ARTIFACT        the queue lane's report artifact name.
#   QUEUE_MODEL           the GPU model that took the lane (`mi325x`, `mi300x`, ...),
#                         from the queue's own directory name for the lane; empty
#                         or `unknown` when there is none.
#   QUEUE_GFX             the gfx target in the lane's report (`gfx942`, ...), as
#                         the lane wrote it: a cross-check only; empty or `unknown`
#                         when the report did not say.
#   ARTIFACTS             the run's artifact names, one per line.
#   GITHUB_STEP_SUMMARY   as GitHub provides it.
set -euo pipefail

required="${INSTINCT_REQUIRED:-false}"
model="${QUEUE_MODEL:-unknown}"
gfx="${QUEUE_GFX:-unknown}"
[[ "${model}" =~ ^[a-z0-9]([a-z0-9-]{0,18}[a-z0-9])?$ ]] || model=unknown
[[ "${gfx}" =~ ^[A-Za-z0-9][A-Za-z0-9._-]{0,31}$ ]] || gfx=unknown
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
    # for a result of another shape. `instinct_gate_passes_only_on_a_queue_lane_with_a_report`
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

# instinct_target <model>: the gfx target of an Instinct GPU model the queue
# carries (`gfx950`, as the lane's own probe writes it; `gfx950-dcgpu` is a TheRock
# family name, not a target); nothing for any other model. A new Instinct model
# is added here by hand, and until then its green run reads as a failure.
instinct_target() {
  case "$1" in
    mi100) echo gfx908 ;;
    mi210 | mi250 | mi250x) echo gfx90a ;;
    mi300a | mi300x | mi325x) echo gfx942 ;;
    mi350p | mi350x | mi355x) echo gfx950 ;;
    *) ;;
  esac
}

expected=$(instinct_target "${model}")

gpu="${model} (${gfx})"
verdict=0
if [[ "${required}" = true ]]; then
  if [[ "${queue}" = passed ]]; then
    if [[ -z "${expected}" ]]; then
      verdict=1
      reason="the queue lane passed with a report, but the queue does not show its GPU model to be an Instinct one (a new Instinct model is added to instinct_target in this script): ${gpu}"
    elif [[ "${gfx}" = unknown ]]; then
      verdict=1
      reason="the queue lane passed with a report, but the report names no gfx target (or an unreadable one), so it cannot be checked against the ${expected} that a ${model} has: ${gpu}"
    elif [[ "${gfx}" != "${expected}" ]]; then
      verdict=1
      reason="the queue lane passed with a report, but its report's gfx target is not the ${expected} that a ${model} has: ${gpu}"
    else
      reason="the queue lane passed with a report on an Instinct GPU: ${gpu}"
    fi
  elif [[ "${queue}" = failed ]]; then
    verdict=1
    reason="the queue lane ran and failed on ${gpu}"
  else
    verdict=1
    reason="the queue lane produced no passing report"
  fi
elif ran_without_report "${QUEUE_RESULT-}" "${QUEUE_SKIPPED-}" "${QUEUE_ARTIFACT}"; then
  verdict=1
  reason="the queue lane ran and exported no report"
else
  reason="an Instinct GPU is not required of this run; a lane that ran fails only if it exported no report"
fi

# A lane that ran, was cut off and left no report is not "absent": say so in the
# label, whether or not an Instinct GPU is required of the run. Only the label differs: the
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
  echo "### Instinct GPU: ${mark} ${reason}"
  echo "- queue lane (\`e2e-gpu-queue\`): ${queue_label} (result: ${QUEUE_RESULT:-absent})"
  echo "- GPU model: \`${model}\` · gfx target: \`${gfx}\` (the model is the queue's, the gfx target the lane's report's, checked against the model)"
  if [[ "${queue}" = absent && "${required}" = true ]]; then
    echo "- The queue lane did not produce a report for this pull request (it was skipped, cancelled or absent: switched off, this branch adds queue-pr-step.yml, or cut off), and a skipped lane is never a pass: re-run once it can."
  fi
} >>"${summary_file}"
echo "Instinct queue lane: ${queue_label}; GPU model ${model}, gfx target ${gfx}; ${reason}"
if [[ "${verdict}" != 0 ]]; then
  echo "::error::Instinct GPU requirement not met: ${reason} (queue: ${queue_label}, GPU model ${model}, gfx target ${gfx})"
fi
exit "${verdict}"
