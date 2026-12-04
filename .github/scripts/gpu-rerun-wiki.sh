#!/usr/bin/env bash
# Copyright © Advanced Micro Devices, Inc., or its affiliates.
#
# SPDX-License-Identifier: MIT

# Renders the merge-queue GPU-lane re-run measurement for the wiki. The
# measurement is the `--json` output of `cargo xtask gpu-rerun-rate`
# (xtask/src/gpu_rerun_rate.rs), made by nightly.yml's
# release-readiness-nightly job, which also calls `line` for its step summary;
# nightly.yml's publish-e2e-wiki job calls both subcommands.
#
#   gpu-rerun-wiki.sh line SUMMARY_JSON
#       Prints one markdown line for the E2E-Support-Matrix page. A missing or
#       unreadable measurement prints a "not measured" line instead. Exits 0
#       either way, so a failed measurement never stops the page.
#
#   gpu-rerun-wiki.sh history SUMMARY_JSON HISTORY_MD DATE RUN COMMIT
#       Adds one row for this run at the top of the HISTORY_MD table (creating
#       the file when there is none) and keeps the newest MAX_ROWS rows. A
#       missing or unreadable measurement leaves the file as it is and exits 0:
#       a run with no measurement is a gap, never a made-up row. A file whose
#       table header is not this script's (a hand edit, a changed column set)
#       is left as it is too, and the script exits 1, so a mismatch is never
#       resolved by dropping the rows already there. Line endings and trailing
#       spaces are ignored when comparing.
#
# Percentages are rounded down to one decimal, like `percent_tenths` in
# gpu_rerun_rate.rs, and the met/missed verdict is the measurement's own
# `under_target`, so the line can never disagree with the command.

set -euo pipefail

MAX_ROWS=400
HEADER='| Date (UTC) | Run | Commit | Window from | Entries | Re-run | Rate | Target | First-attempt GPU failures |'
SEPARATOR='|---|---|---|---|---|---|---|---|---|'
NOT_MEASURED='GPU-lane re-runs in the merge queue: not measured in this run (see the release-readiness-nightly job).'

# The fields this reads, with the types the command writes.
readable() {
  [[ -s "$1" ]] && jq -e '
    (.since | type == "string")
    and (.entries | type == "number")
    and (.entries_with_gpu_rerun | type == "number")
    and (.entries_with_first_attempt_gpu_failure | type == "number")
    and (.entries_in_progress | type == "number")
    and (.target_percent | type == "number")
    and (.under_target == null or (.under_target | type == "boolean"))
  ' "$1" >/dev/null 2>&1
}

# jq helpers: a share in tenths of a percent, rounded down, as "N.N".
# shellcheck disable=SC2016 # a jq program: its $ is jq's, not the shell's
JQ_DEFS='
  def pct(part; whole): ((part * 1000 / whole) | floor) as $t
    | "\(($t / 10) | floor).\($t % 10)";
  def verdict: if .under_target then "met" else "missed" end;
'

line() {
  local summary=$1
  if ! readable "${summary}"; then
    echo "${NOT_MEASURED}"
    return 0
  fi
  jq -r "${JQ_DEFS}"'
    if .entries == 0 then
      "GPU-lane re-runs in the merge queue since \(.since): no merge-queue entries, so no rate."
    else
      "GPU-lane re-runs in the merge queue since \(.since): "
      + "\(.entries_with_gpu_rerun)/\(.entries) entries = \(pct(.entries_with_gpu_rerun; .entries))% "
      + "(target under \(.target_percent)%: \(verdict)); "
      + "a GPU lane failed its first attempt in \(.entries_with_first_attempt_gpu_failure)/\(.entries) "
      + "= \(pct(.entries_with_first_attempt_gpu_failure; .entries))%"
      + (if .entries_in_progress > 0 then "; \(.entries_in_progress) still in progress" else "" end)
      + "."
    end
  ' "${summary}"
}

history() {
  local summary=$1 file=$2 date=$3 run=$4 commit=$5
  if ! readable "${summary}"; then
    echo "No readable measurement; leaving ${file} unchanged."
    return 0
  fi
  local row
  row=$(jq -r --arg date "${date}" --arg run "${run}" --arg commit "${commit}" "${JQ_DEFS}"'
    "| \($date) | \($run) | \($commit) | \(.since) | \(.entries) | \(.entries_with_gpu_rerun) | "
    + (if .entries == 0 then "- | - | - |"
       else "\(pct(.entries_with_gpu_rerun; .entries))% | under \(.target_percent)%: \(verdict) | "
         + "\(.entries_with_first_attempt_gpu_failure) (\(pct(.entries_with_first_attempt_gpu_failure; .entries))%) |"
       end)
  ' "${summary}")
  local old_rows=""
  if [[ -f "${file}" ]]; then
    # The rows already there: every table line after the separator, read
    # with carriage returns and trailing spaces removed.
    if ! old_rows=$(awk -v header="${HEADER}" -v sep="${SEPARATOR}" '
        { sub(/\r$/, ""); sub(/[ \t]+$/, "") }
        !found && $0 == header { found = 1; next }
        found == 1 && $0 == sep { found = 2; next }
        found == 2 && /^\| / { print }
        END { exit found == 2 ? 0 : 1 }
      ' "${file}"); then
      echo "${file} has no history table this script wrote; leaving it unchanged." >&2
      return 1
    fi
  fi
  local tmp="${file}.tmp"
  {
    echo "# GPU-lane re-runs in the merge queue (history)"
    echo
    echo "_One row per nightly run that published (a manual run adds one too), newest first, at most ${MAX_ROWS} rows. Written by the nightly workflow; do not edit by hand._"
    echo
    echo "Each row is what \`cargo xtask gpu-rerun-rate\` measured that night, over the merge-queue entries created from the *Window from* date on."
    echo
    echo "${HEADER}"
    echo "${SEPARATOR}"
    # No pipeline: under pipefail, `head` closing early would fail the script.
    local all=${row}
    if [[ -n "${old_rows}" ]]; then
      all="${row}"$'\n'"${old_rows}"
    fi
    awk -v max="${MAX_ROWS}" 'NR <= max' <<< "${all}"
  } > "${tmp}"
  mv "${tmp}" "${file}"
}

case "${1:-}" in
  line)
    [[ $# -eq 2 ]] || { echo "usage: $0 line SUMMARY_JSON" >&2; exit 2; }
    line "$2"
    ;;
  history)
    [[ $# -eq 6 ]] || { echo "usage: $0 history SUMMARY_JSON HISTORY_MD DATE RUN COMMIT" >&2; exit 2; }
    history "$2" "$3" "$4" "$5" "$6"
    ;;
  *)
    echo "usage: $0 line|history ..." >&2
    exit 2
    ;;
esac
