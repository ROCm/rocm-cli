#!/bin/sh
# Copyright © Advanced Micro Devices, Inc., or its affiliates.
#
# SPDX-License-Identifier: MIT

# Drive install.sh with a locally signed bundle and a stub `rocm`.
#
# The case that matters: a bash (or zsh) login shell on a machine where fish
# is installed must get the fish PATH block, fish completions, and an uninstall
# record for both. A bash login shell with no fish install must not grow a fish
# config. Re-running must not append a second PATH block. A `rocm` that cannot
# print completions, or a fish config that cannot be written, must not stop the
# install or be reported as done. Every install also gets the rocm(1) manual
# page beside the install folder, on the same terms as the completions.
# Download-only installs nothing, the manual page included.
#
# Usage: tests/install-sh/run.sh
# Set INSTALL_SH to test another copy of the installer (mutation checks).
# Requires: openssl, tar, sha256sum, and a POSIX sh. No network and no GPU.

set -eu

ROOT="$(CDPATH='' cd -- "$(dirname "$0")/../.." && pwd)"
INSTALLER="${INSTALL_SH:-${ROOT}/install.sh}"
# The installer executes the binary it just wrote. /tmp is often mounted
# noexec, so the scratch directory lives on this repo's filesystem.
mkdir -p "${ROOT}/.rocm-work"
WORK="$(mktemp -d "${ROOT}/.rocm-work/install-sh.XXXXXX")"
FAILURES=0

cleanup() {
  rm -rf "${WORK}"
}
trap cleanup EXIT INT TERM

fail() {
  echo "FAIL: $*" >&2
  FAILURES=$((FAILURES + 1))
}

pass() {
  echo "ok: $*"
}

need() {
  command -v "$1" >/dev/null 2>&1 || {
    echo "missing required command: $1" >&2
    exit 1
  }
}

for cmd in openssl tar gzip sha256sum awk grep sed find mktemp install; do
  need "${cmd}"
done

TOOLS="${WORK}/tools"
FISH_BIN="${WORK}/fish-bin"
mkdir -p "${TOOLS}" "${FISH_BIN}" "${WORK}/tmp"

link_tool() {
  target="$(command -v "$1")" || {
    echo "missing required command: $1" >&2
    exit 1
  }
  ln -s "${target}" "${TOOLS}/$1"
}

for cmd in sh cat awk sed grep rm mkdir mktemp tar gzip openssl sha256sum find head cp uname install dirname; do
  link_tool "${cmd}"
done

# A name on PATH is enough: the installer only tests `command -v fish`.
cat > "${FISH_BIN}/fish" <<'EOF'
#!/bin/sh
exit 0
EOF
chmod 755 "${FISH_BIN}/fish"

BUNDLE="${WORK}/bundle/rocm-cli-linux-amd64/bin"
mkdir -p "${BUNDLE}"
# Completions fail once when $HOME/.stub-completions says `fail-once`, and
# print nothing once when it says `empty-once`: the stub consumes the file, so
# the next run works, as a failure that clears by itself would. They also fail
# when the installer hands `rocm` its own stdin, which under `curl | sh` is the
# rest of the script. The manual page does the same with $HOME/.stub-man-page,
# which can also say `plan-once`: print a request plan and exit 0, as a rocm
# built before `__man-page` existed does; or `other-title-once`: print a roff
# page titled for another program, which the installer must not take for rocm's.
cat > "${BUNDLE}/rocm" <<'EOF'
#!/bin/sh
if [ "${1:-}" = "__man-page" ] && [ "$#" -eq 1 ]; then
  if IFS= read -r _line; then
    printf '%s\n' "rocm read the installer's stdin: ${_line}" >&2
    exit 1
  fi
  _mode="$(cat "${HOME}/.stub-man-page" 2>/dev/null || true)"
  rm -f "${HOME}/.stub-man-page"
  case "${_mode}" in
    fail-once) printf '%s\n' "stub manual page failure" >&2; exit 1 ;;
    empty-once) exit 0 ;;
    # A rocm built before the verb existed reads it as a request.
    plan-once)
      printf '%s\n' 'request plan' '  request: __man-page' '  note: No ROCm action matched this request.'
      exit 0
      ;;
    # Starts with `.TH ROCM`, but not with the `.TH ROCM 1 ` the installer
    # checks for.
    other-title-once)
      printf '%s\n' '.TH ROCMD 1 "" "rocmd stub" "ROCm CLI"' '.SH NAME' 'rocmd \- stub manual page'
      exit 0
      ;;
  esac
  printf '%s\n' '.TH ROCM 1 "" "rocm stub" "ROCm CLI"' '.SH NAME' 'rocm \- stub manual page'
  exit 0
fi
if [ "${1:-}" = "completions" ] && [ "${2:-}" = "fish" ]; then
  if IFS= read -r _line; then
    printf '%s\n' "rocm read the installer's stdin: ${_line}" >&2
    exit 1
  fi
  _mode="$(cat "${HOME}/.stub-completions" 2>/dev/null || true)"
  rm -f "${HOME}/.stub-completions"
  case "${_mode}" in
    fail-once) printf '%s\n' "stub completions failure" >&2; exit 1 ;;
    empty-once) exit 0 ;;
  esac
  printf '%s\n' 'complete -c rocm # stub completions'
  exit 0
fi
printf '%s\n' "unexpected rocm invocation: $*" >&2
exit 1
EOF
cat > "${BUNDLE}/rocmd" <<'EOF'
#!/bin/sh
exit 0
EOF
chmod 755 "${BUNDLE}/rocm" "${BUNDLE}/rocmd"

ARCHIVE="${WORK}/rocm-cli-linux-amd64.tar.gz"
tar -C "${WORK}/bundle" -czf "${ARCHIVE}" rocm-cli-linux-amd64
sha256sum "${ARCHIVE}" | awk '{print $1}' > "${ARCHIVE}.sha256"
openssl genpkey -algorithm RSA -pkeyopt rsa_keygen_bits:2048 -out "${WORK}/private.pem" 2>/dev/null
openssl pkey -in "${WORK}/private.pem" -pubout -out "${WORK}/public.pem"
openssl dgst -sha256 -sign "${WORK}/private.pem" -out "${ARCHIVE}.sig" "${ARCHIVE}"

BASE_PATH="${TOOLS}"
FISH_PATH="${FISH_BIN}:${TOOLS}"
MARKER='# >>> rocm-cli path >>>'
# Literal installer text, including the unexpanded $HOME and $PATH.
# shellcheck disable=SC2016
FISH_SNIPPET='if not contains -- "$HOME/.local/bin" $PATH'
# shellcheck disable=SC2016
POSIX_SNIPPET='case ":$PATH:" in'
COMPLETIONS_FIXTURE='complete -c rocm # stub completions'
# The line install.sh puts above the script so `rocm uninstall` can tell its
# own file from one the user or another install folder wrote.
COMPLETIONS_MARKER='# rocm-cli fish completions for '

# What install.sh writes to rocm.fish for an install under home $1.
installed_completions() {
  printf '%s%s\n%s' "${COMPLETIONS_MARKER}" "$1/.local/bin" "${COMPLETIONS_FIXTURE}"
}
# What the stub prints for `rocm __man-page`, and the line install.sh puts
# above it.
MAN_FIXTURE='.TH ROCM 1 "" "rocm stub" "ROCm CLI"
.SH NAME
rocm \- stub manual page'
MAN_MARKER='.\" rocm-cli manual page for '

# Where install.sh writes the manual page for an install under home $1.
man_page_path() {
  printf '%s\n' "$1/.local/share/man/man1/rocm.1"
}

# What install.sh writes to rocm.1 for an install under home $1.
installed_man_page() {
  printf '%s%s\n%s' "${MAN_MARKER}" "$1/.local/bin" "${MAN_FIXTURE}"
}

# How many `man` lines the uninstall record under home $1 holds.
man_record_count() {
  grep -c '^man ' "$1/.local/bin/.rocm-cli-path-edit" 2>/dev/null || true
}
# The installer's stdin: what `curl | sh` would still have to run.
STDIN_FIXTURE="${WORK}/installer-stdin"
printf '%s\n' 'echo the rest of the installer script' > "${STDIN_FIXTURE}"

install_failed() {
  fail "installer exited non-zero"
  echo "---- installer log ----" >&2
  cat "$1" >&2
}

# install_case <log> <home> <shell> <path> <update-shell-path> [NAME=value ...]
install_case() {
  log="$1"
  home="$2"
  shell="$3"
  path="$4"
  update="$5"
  shift 5
  mkdir -p "${home}"
  env -i \
    HOME="${home}" \
    SHELL="${shell}" \
    PATH="${path}" \
    TMPDIR="${WORK}/tmp" \
    ROCM_CLI_INSTALL_DIR="${home}/.local/bin" \
    ROCM_CLI_ARCHIVE="${ARCHIVE}" \
    ROCM_CLI_SIGNING_PUBLIC_KEY_PATH="${WORK}/public.pem" \
    ROCM_CLI_UPDATE_SHELL_PATH="${update}" \
    "$@" \
    "${INSTALL_SHELL:-${TOOLS}/sh}" "${INSTALLER}" release < "${STDIN_FIXTURE}" > "${log}" 2>&1 || install_failed "${log}"
}

marker_count() {
  if [ -f "$1" ]; then
    grep -F -c "${MARKER}" "$1" || true
  else
    printf '%s\n' 0
  fi
}

assert_contains() {
  file="$1"
  needle="$2"
  label="$3"
  if [ ! -f "${file}" ] || ! grep -F -q -- "${needle}" "${file}"; then
    fail "${label}"
    if [ -f "${file}" ]; then
      echo "---- ${file} ----" >&2
      cat "${file}" >&2
    else
      echo "---- ${file} (missing) ----" >&2
    fi
  fi
}

assert_absent_file() {
  if [ -e "$1" ]; then
    fail "$2"
    echo "---- $1 ----" >&2
    cat "$1" >&2 || true
  fi
}

assert_eq() {
  if [ "$2" != "$3" ]; then
    fail "$1: expected '$3', got '$2'"
  fi
}

assert_file_eq() {
  label="$1"
  file="$2"
  expected="$3"
  if [ ! -f "${file}" ]; then
    fail "${label}: missing ${file}"
    return
  fi
  actual="$(cat "${file}")"
  assert_eq "${label}" "${actual}" "${expected}"
}

assert_log_contains() {
  if ! grep -F -q -- "$2" "$1"; then
    fail "$3"
    echo "---- log ----" >&2
    cat "$1" >&2
  fi
}

assert_log_lacks() {
  if grep -F -q -- "$2" "$1"; then
    fail "$3"
    echo "---- log ----" >&2
    cat "$1" >&2
  fi
}

# Bash login shell, fish on PATH: both profiles, completions, and the record.
bash_home="${WORK}/homes/bash-fish"
install_case "${WORK}/bash-fish.log" "${bash_home}" /bin/bash "${FISH_PATH}" 1
bash_profile="${bash_home}/.bashrc"
fish_profile="${bash_home}/.config/fish/config.fish"
fish_completions="${bash_home}/.config/fish/completions/rocm.fish"
record="${bash_home}/.local/bin/.rocm-cli-path-edit"
assert_contains "${bash_profile}" "${POSIX_SNIPPET}" "bash profile missing the POSIX PATH block"
if grep -F -q -- "${FISH_SNIPPET}" "${bash_profile}"; then
  fail "bash profile received the fish PATH snippet"
fi
assert_contains "${fish_profile}" "${FISH_SNIPPET}" "fish config missing the fish PATH snippet when SHELL is bash"
if grep -F -q -- "${POSIX_SNIPPET}" "${fish_profile}"; then
  fail "fish config received the POSIX PATH snippet"
fi
assert_eq "bash marker count" "$(marker_count "${bash_profile}")" 1
assert_eq "fish marker count" "$(marker_count "${fish_profile}")" 1
assert_contains "${record}" "profile ${bash_profile}" "uninstall record missing the bash profile"
assert_contains "${record}" "profile ${fish_profile}" "uninstall record missing the fish profile"
# shellcheck disable=SC2016
assert_contains "${record}" 'path-expr $HOME/.local/bin' "uninstall record missing the path expression"
assert_contains "${record}" "completions ${fish_completions}" "uninstall record missing the fish completions"
assert_eq "completions file" "$(cat "${fish_completions}")" "$(installed_completions "${bash_home}")"
assert_log_contains "${WORK}/bash-fish.log" "shell profile updated:" "installer did not report a shell profile update"
assert_log_contains "${WORK}/bash-fish.log" "profile: ${fish_profile}" "installer did not report the fish profile"
assert_log_contains "${WORK}/bash-fish.log" "fish completions installed:" "installer did not report fish completions"
assert_log_contains "${WORK}/bash-fish.log" "${fish_completions}" "installer did not report the completions path"
if [ "${FAILURES}" -eq 0 ]; then
  pass "bash login shell also configures fish"
fi

# The manual page goes in share/man/man1 under the folder above the install
# folder, with the installer's marker naming the install folder, and is on the
# record for uninstall.
failures_before="${FAILURES}"
bash_man="$(man_page_path "${bash_home}")"
assert_file_eq "manual page" "${bash_man}" "$(installed_man_page "${bash_home}")"
assert_contains "${record}" "man ${bash_man}" "uninstall record missing the manual page"
assert_log_contains "${WORK}/bash-fish.log" "manual page installed:" "installer did not report the manual page"
assert_log_contains "${WORK}/bash-fish.log" "  ${bash_man}" "installer did not report the manual page path"
assert_log_contains "${WORK}/bash-fish.log" "man rocm" "installer did not suggest man rocm"
if [ -f "${bash_man}" ] && [ "$(find "${bash_man}" -perm 0644)" != "${bash_man}" ]; then
  fail "manual page is not mode 0644"
fi
# man-db finds the page from the install folder on PATH alone, with no
# MANPATH, as it does for a user whose new terminal has ~/.local/bin on PATH.
if man_bin="$(command -v man)"; then
  found="$(env -u MANPATH HOME="${bash_home}" PATH="${bash_home}/.local/bin:/usr/bin:/bin" "${man_bin}" -w rocm 2>&1 || true)"
  assert_eq "man -w rocm with the install folder on PATH" "${found}" "${bash_man}"
else
  echo "not checked: man is not installed, so lookup through PATH was not tried"
fi
if [ "${FAILURES}" -eq "${failures_before}" ]; then
  pass "the manual page is installed beside the install folder and recorded"
fi

# A second install must not append another marked block or another record line.
install_case "${WORK}/bash-fish-again.log" "${bash_home}" /bin/bash "${FISH_PATH}" 1
assert_eq "bash marker count after reinstall" "$(marker_count "${bash_profile}")" 1
assert_eq "fish marker count after reinstall" "$(marker_count "${fish_profile}")" 1
assert_eq "recorded bash profile lines" "$(grep -F -c "profile ${bash_profile}" "${record}" || true)" 1
assert_eq "recorded fish profile lines" "$(grep -F -c "profile ${fish_profile}" "${record}" || true)" 1
assert_eq "recorded completions lines" "$(grep -F -c "completions ${fish_completions}" "${record}" || true)" 1
assert_eq "completions file after reinstall" "$(cat "${fish_completions}")" "$(installed_completions "${bash_home}")"
assert_log_contains "${WORK}/bash-fish-again.log" "fish shell profile already configured:" "reinstall did not report the existing fish profile"
if [ "${FAILURES}" -eq 0 ]; then
  pass "reinstall does not duplicate the fish block"
fi
failures_before="${FAILURES}"
assert_file_eq "manual page after reinstall" "${bash_man}" "$(installed_man_page "${bash_home}")"
assert_eq "recorded manual page lines" "$(man_record_count "${bash_home}")" 1
assert_log_contains "${WORK}/bash-fish-again.log" "manual page installed:" "reinstall did not replace its own manual page"
# The reinstall finds the profile already configured, and that still counts as
# saved: a new terminal has the install folder on PATH, so man finds the page.
assert_log_contains "${WORK}/bash-fish-again.log" "read the manual, offline" "reinstall with the profile already configured did not suggest man rocm"
if [ "${FAILURES}" -eq "${failures_before}" ]; then
  pass "reinstall replaces its own manual page and records it once"
fi

# Bash, no fish binary and no fish config directory.
plain_home="${WORK}/homes/bash-plain"
install_case "${WORK}/bash-plain.log" "${plain_home}" /bin/bash "${BASE_PATH}" 1
assert_contains "${plain_home}/.bashrc" "${POSIX_SNIPPET}" "bash profile missing when fish is absent"
assert_absent_file "${plain_home}/.config/fish/config.fish" "bash user with no fish install grew a fish config"
assert_absent_file "${plain_home}/.config/fish/completions/rocm.fish" "bash user with no fish install grew fish completions"
if grep -F -q -- "config.fish" "${plain_home}/.local/bin/.rocm-cli-path-edit"; then
  fail "uninstall record names a fish profile that was not written"
fi
if [ "${FAILURES}" -eq 0 ]; then
  pass "bash without fish does not grow a fish config"
fi

# Fish config directory exists, but fish is not on PATH.
dir_home="${WORK}/homes/fish-dir"
mkdir -p "${dir_home}/.config/fish"
printf '%s\n' 'set -gx EDITOR vim' > "${dir_home}/.config/fish/config.fish"
install_case "${WORK}/fish-dir.log" "${dir_home}" /bin/bash "${BASE_PATH}" 1
assert_contains "${dir_home}/.config/fish/config.fish" "set -gx EDITOR vim" "existing fish config lost its own line"
assert_contains "${dir_home}/.config/fish/config.fish" "${FISH_SNIPPET}" "existing fish config was not given the PATH snippet"
assert_eq "fish marker count for an existing config dir" "$(marker_count "${dir_home}/.config/fish/config.fish")" 1
assert_contains "${dir_home}/.local/bin/.rocm-cli-path-edit" "profile ${dir_home}/.config/fish/config.fish" "uninstall record missing fish when only the config dir exists"
assert_eq "completions from a config dir" "$(cat "${dir_home}/.config/fish/completions/rocm.fish")" "$(installed_completions "${dir_home}")"
if [ "${FAILURES}" -eq 0 ]; then
  pass "an existing fish config dir is configured when fish is not on PATH"
fi

# A fish config that already puts the install folder on PATH with the user's
# own line is left alone and not recorded: uninstall must not go looking for a
# block the installer never wrote there.
own_home="${WORK}/homes/fish-own-line"
own_config="${own_home}/.config/fish/config.fish"
mkdir -p "${own_home}/.config/fish"
# shellcheck disable=SC2016
printf '%s\n' 'fish_add_path $HOME/.local/bin' > "${own_config}"
install_case "${WORK}/fish-own-line.log" "${own_home}" /bin/bash "${BASE_PATH}" 1
# shellcheck disable=SC2016
assert_eq "fish config with the user's own PATH line" "$(cat "${own_config}")" 'fish_add_path $HOME/.local/bin'
assert_log_contains "${WORK}/fish-own-line.log" "fish shell profile already configured:" "the user's own fish PATH line was not reported as configured"
if grep -F -q -- "profile ${own_config}" "${own_home}/.local/bin/.rocm-cli-path-edit"; then
  fail "a fish config holding only the user's own PATH line was recorded"
fi
assert_contains "${own_home}/.local/bin/.rocm-cli-path-edit" "profile ${own_home}/.bashrc" "the bash profile beside the user's own fish line was not recorded"
if [ "${FAILURES}" -eq 0 ]; then
  pass "a fish config with the user's own PATH line is not recorded"
fi

# Login shell is fish. The fish profile is the one the login-shell path writes,
# and completions are still installed. Bash is left alone.
fish_home="${WORK}/homes/fish-login"
install_case "${WORK}/fish-login.log" "${fish_home}" "${FISH_BIN}/fish" "${FISH_PATH}" 1
assert_contains "${fish_home}/.config/fish/config.fish" "${FISH_SNIPPET}" "fish login shell did not get the fish snippet"
assert_eq "fish login marker count" "$(marker_count "${fish_home}/.config/fish/config.fish")" 1
assert_absent_file "${fish_home}/.bashrc" "fish login shell also wrote a bash profile"
assert_eq "fish login completions" "$(cat "${fish_home}/.config/fish/completions/rocm.fish")" "$(installed_completions "${fish_home}")"
assert_contains "${fish_home}/.local/bin/.rocm-cli-path-edit" "profile ${fish_home}/.config/fish/config.fish" "fish login shell was not recorded"
# The login-shell step already reported config.fish; a second fish step would
# report it again as "already configured".
assert_log_lacks "${WORK}/fish-login.log" "fish shell profile" "fish login shell configured config.fish twice"
if [ "${FAILURES}" -eq 0 ]; then
  pass "fish login shell still configures fish once"
fi

# zsh keeps the POSIX snippet, and fish is configured beside it.
zsh_home="${WORK}/homes/zsh-fish"
install_case "${WORK}/zsh-fish.log" "${zsh_home}" /bin/zsh "${FISH_PATH}" 1
assert_contains "${zsh_home}/.zshrc" "${POSIX_SNIPPET}" "zsh profile missing the POSIX PATH block"
assert_contains "${zsh_home}/.config/fish/config.fish" "${FISH_SNIPPET}" "zsh login shell skipped fish"
assert_absent_file "${zsh_home}/.bashrc" "zsh login shell also wrote a bash profile"
assert_contains "${zsh_home}/.local/bin/.rocm-cli-path-edit" "profile ${zsh_home}/.zshrc" "uninstall record missing the zsh profile"
assert_contains "${zsh_home}/.local/bin/.rocm-cli-path-edit" "profile ${zsh_home}/.config/fish/config.fish" "uninstall record missing fish beside zsh"
if [ "${FAILURES}" -eq 0 ]; then
  pass "zsh login shell keeps its profile and also configures fish"
fi

# ksh keeps the POSIX snippet in .kshrc, and fish is configured beside it.
ksh_home="${WORK}/homes/ksh-fish"
install_case "${WORK}/ksh-fish.log" "${ksh_home}" /bin/ksh "${FISH_PATH}" 1
assert_contains "${ksh_home}/.kshrc" "${POSIX_SNIPPET}" "ksh profile missing the POSIX PATH block"
assert_contains "${ksh_home}/.config/fish/config.fish" "${FISH_SNIPPET}" "ksh login shell skipped fish"
assert_absent_file "${ksh_home}/.bashrc" "ksh login shell also wrote a bash profile"
assert_absent_file "${ksh_home}/.profile" "ksh login shell also wrote a generic profile"
assert_contains "${ksh_home}/.local/bin/.rocm-cli-path-edit" "profile ${ksh_home}/.kshrc" "uninstall record missing the ksh profile"
assert_contains "${ksh_home}/.local/bin/.rocm-cli-path-edit" "profile ${ksh_home}/.config/fish/config.fish" "uninstall record missing fish beside ksh"
if [ "${FAILURES}" -eq 0 ]; then
  pass "ksh login shell keeps its profile and also configures fish"
fi

# Opting out of shell profile updates writes neither profile.
skip_home="${WORK}/homes/skip"
install_case "${WORK}/skip.log" "${skip_home}" /bin/bash "${FISH_PATH}" 0
assert_absent_file "${skip_home}/.bashrc" "shell update opt-out still wrote bashrc"
assert_absent_file "${skip_home}/.config/fish/config.fish" "shell update opt-out still wrote fish config"
assert_absent_file "${skip_home}/.config/fish/completions/rocm.fish" "shell update opt-out still wrote fish completions"
assert_log_contains "${WORK}/skip.log" "shell profile update skipped" "opt-out did not report the skip"
if [ "${FAILURES}" -eq 0 ]; then
  pass "shell profile opt-out leaves fish unconfigured"
fi
# The manual page is no shell profile: the opt-out still installs it, but does
# not suggest `man rocm`, since nothing puts the install folder on PATH.
failures_before="${FAILURES}"
assert_file_eq "manual page with the shell profile opt-out" "$(man_page_path "${skip_home}")" "$(installed_man_page "${skip_home}")"
assert_eq "recorded manual page lines with the opt-out" "$(man_record_count "${skip_home}")" 1
assert_log_lacks "${WORK}/skip.log" "man rocm" "opt-out suggested man rocm without a PATH change"
if [ "${FAILURES}" -eq "${failures_before}" ]; then
  pass "shell profile opt-out still installs the manual page"
fi

# A profile the user named still receives the login-shell snippet, and fish
# still receives its own.
custom_home="${WORK}/homes/custom"
custom_profile="${custom_home}/dotfiles/rocm-path.sh"
install_case "${WORK}/custom.log" "${custom_home}" /bin/bash "${FISH_PATH}" 1 "ROCM_CLI_SHELL_PROFILE=${custom_profile}"
assert_contains "${custom_profile}" "${POSIX_SNIPPET}" "custom profile missing the POSIX PATH block"
assert_contains "${custom_home}/.config/fish/config.fish" "${FISH_SNIPPET}" "custom profile path skipped fish"
assert_absent_file "${custom_home}/.bashrc" "custom profile path also wrote bashrc"
assert_contains "${custom_home}/.local/bin/.rocm-cli-path-edit" "profile ${custom_profile}" "uninstall record missing the custom profile"
assert_contains "${custom_home}/.local/bin/.rocm-cli-path-edit" "profile ${custom_home}/.config/fish/config.fish" "uninstall record missing fish beside the custom profile"
if [ "${FAILURES}" -eq 0 ]; then
  pass "a chosen login profile and fish are both recorded"
fi

# fish reads $XDG_CONFIG_HOME/fish when that is an absolute path; the PATH
# block, completions, and record follow it there.
xdg_home="${WORK}/homes/xdg"
xdg_config="${xdg_home}/xdg-config"
mkdir -p "${xdg_config}/fish"
install_case "${WORK}/xdg.log" "${xdg_home}" /bin/bash "${BASE_PATH}" 1 "XDG_CONFIG_HOME=${xdg_config}"
assert_contains "${xdg_config}/fish/config.fish" "${FISH_SNIPPET}" "XDG fish config missing the fish PATH snippet"
assert_eq "XDG completions" "$(cat "${xdg_config}/fish/completions/rocm.fish" 2>/dev/null)" "$(installed_completions "${xdg_home}")"
assert_absent_file "${xdg_home}/.config/fish/config.fish" "XDG_CONFIG_HOME was ignored for the fish config"
assert_contains "${xdg_home}/.local/bin/.rocm-cli-path-edit" "profile ${xdg_config}/fish/config.fish" "uninstall record missing the XDG fish profile"
assert_contains "${xdg_home}/.local/bin/.rocm-cli-path-edit" "completions ${xdg_config}/fish/completions/rocm.fish" "uninstall record missing the XDG completions"
# A relative XDG_CONFIG_HOME names a different folder from each directory (fish
# resolves it against its own working directory), so the installer keeps
# ~/.config/fish for it.
rel_home="${WORK}/homes/xdg-relative"
mkdir -p "${rel_home}/.config/fish"
install_case "${WORK}/xdg-relative.log" "${rel_home}" /bin/bash "${BASE_PATH}" 1 "XDG_CONFIG_HOME=relative-config"
assert_contains "${rel_home}/.config/fish/config.fish" "${FISH_SNIPPET}" "a relative XDG_CONFIG_HOME moved the fish config away from ~/.config/fish"
if [ "${FAILURES}" -eq 0 ]; then
  pass "fish config follows an absolute XDG_CONFIG_HOME"
fi

# A rocm that cannot print completions, or prints nothing, still installs
# cleanly with the PATH block on record and writes no completion file. The
# failure here clears by itself (the stub works on its second run), and the
# printed advice, run as printed from a bare environment in a home whose name
# holds a space and a quote, then creates the file.
for mode in fail-once empty-once; do
  comp_home="${WORK}/homes/spaced it's home ${mode}"
  comp_log="${WORK}/completions-${mode}.log"
  comp_path="${comp_home}/.config/fish/completions/rocm.fish"
  comp_record="${comp_home}/.local/bin/.rocm-cli-path-edit"
  mkdir -p "${comp_home}"
  printf '%s\n' "${mode}" > "${comp_home}/.stub-completions"
  install_case "${comp_log}" "${comp_home}" /bin/bash "${FISH_PATH}" 1
  assert_absent_file "${comp_home}/.stub-completions" "completions (${mode}) were never attempted"
  assert_absent_file "${comp_path}" "completions (${mode}) left a completion file"
  assert_log_contains "${comp_log}" "note: could not install fish completions" "completions (${mode}) did not print the note"
  assert_log_lacks "${comp_log}" "fish completions installed:" "completions (${mode}) were reported installed"
  assert_contains "${comp_home}/.config/fish/config.fish" "${FISH_SNIPPET}" "completions (${mode}) lost the fish PATH block"
  assert_contains "${comp_record}" "profile ${comp_home}/.config/fish/config.fish" "completions (${mode}) lost the fish record"
  if grep -F -q -- "completions " "${comp_record}"; then
    fail "completions (${mode}) recorded a file that was not written"
  fi
  # The advice names the installed binary by its full path, so it works in a
  # terminal that does not have the install folder on PATH yet.
  assert_log_contains "${comp_log}" "to try again, run the installer again, or run:" "completions (${mode}) did not offer to run the installer again"
  advice="$(grep -F -A2 'to try again, run the installer again, or run:' "${comp_log}" | tail -n 2 | sed 's/^  //')"
  if [ -z "${advice}" ]; then
    fail "completions (${mode}) printed no advice"
  elif ! env -i HOME="${comp_home}" PATH="${TOOLS}" \
    "${TOOLS}/sh" -c "${advice}" < /dev/null; then
    fail "completions (${mode}) advice did not run"
  fi
  assert_eq "completions (${mode}) after the advice" "$(cat "${comp_path}" 2>/dev/null)" "${COMPLETIONS_FIXTURE}"
done
if [ "${FAILURES}" -eq 0 ]; then
  pass "completions that cannot be generated leave the PATH block and a working hint"
fi

# A rocm.fish that is already there and did not come from this installer is the
# user's: a regular file, a link to a dotfiles copy, and a dangling link are all
# left exactly as they are, not recorded, with a note saying why.
USERS_COMPLETIONS='complete -c rocm -l my-own-flag'
for kind in file link markedlink dangling; do
  own_home="${WORK}/homes/own-completions-${kind}"
  own_log="${WORK}/own-completions-${kind}.log"
  own_dir="${own_home}/.config/fish/completions"
  own_path="${own_dir}/rocm.fish"
  own_target="${own_home}/dotfiles/rocm.fish"
  mkdir -p "${own_dir}" "${own_home}/dotfiles"
  case "${kind}" in
    file) printf '%s\n' "${USERS_COMPLETIONS}" > "${own_path}" ;;
    link)
      printf '%s\n' "${USERS_COMPLETIONS}" > "${own_target}"
      ln -s "${own_target}" "${own_path}"
      ;;
    markedlink)
      # Even a target that carries the installer's marker is not written through.
      printf '%s\n%s\n' "${COMPLETIONS_MARKER}/opt/other/bin" "${USERS_COMPLETIONS}" > "${own_target}"
      ln -s "${own_target}" "${own_path}"
      ;;
    dangling) ln -s "${own_target}" "${own_path}" ;;
    *) fail "unknown rocm.fish kind ${kind}" ;;
  esac
  install_case "${own_log}" "${own_home}" /bin/bash "${FISH_PATH}" 1
  assert_log_contains "${own_log}" "note: fish completions not installed: ${own_path} already exists and was not written by this installer" "user's rocm.fish (${kind}) was not reported as left alone"
  assert_log_lacks "${own_log}" "fish completions installed:" "user's rocm.fish (${kind}) was reported replaced"
  case "${kind}" in
    file) assert_eq "user's rocm.fish (${kind})" "$(cat "${own_path}")" "${USERS_COMPLETIONS}" ;;
    link)
      [ -L "${own_path}" ] || fail "user's rocm.fish link was replaced"
      assert_eq "what the user's rocm.fish link points at" "$(cat "${own_target}")" "${USERS_COMPLETIONS}"
      ;;
    markedlink)
      [ -L "${own_path}" ] || fail "user's marked rocm.fish link was replaced"
      assert_eq "what the user's marked rocm.fish link points at" "$(tail -n 1 "${own_target}")" "${USERS_COMPLETIONS}"
      ;;
    dangling)
      [ -L "${own_path}" ] || fail "user's dangling rocm.fish link was replaced"
      assert_absent_file "${own_target}" "the installer wrote through the user's dangling rocm.fish link"
      ;;
    *) fail "unknown rocm.fish kind ${kind}" ;;
  esac
  if grep -F -q -- "completions " "${own_home}/.local/bin/.rocm-cli-path-edit"; then
    fail "user's rocm.fish (${kind}) was recorded for uninstall to remove"
  fi
  assert_contains "${own_home}/.config/fish/config.fish" "${FISH_SNIPPET}" "user's rocm.fish (${kind}) stopped the fish PATH block"
done
# A file another install folder of this installer wrote is replaced, and the
# new install records it.
mk_home="${WORK}/homes/marked-completions"
mkdir -p "${mk_home}/.config/fish/completions"
printf '%s\n%s\n' "${COMPLETIONS_MARKER}/opt/other/bin" "old script" > "${mk_home}/.config/fish/completions/rocm.fish"
install_case "${WORK}/marked-completions.log" "${mk_home}" /bin/bash "${FISH_PATH}" 1
assert_eq "an earlier installer's rocm.fish" "$(cat "${mk_home}/.config/fish/completions/rocm.fish")" "$(installed_completions "${mk_home}")"
assert_contains "${mk_home}/.local/bin/.rocm-cli-path-edit" "completions ${mk_home}/.config/fish/completions/rocm.fish" "a replaced installer rocm.fish was not recorded"
if [ "${FAILURES}" -eq 0 ]; then
  pass "a rocm.fish the installer did not write is left alone, and one it wrote is replaced"
fi

# A rocm that cannot print its manual page, or prints nothing, still installs
# cleanly, writes and records no page, and says so with a note that running
# the installer again tries again, and no `man rocm` hint. The stub fails only
# once, so running the installer again, as the note says, installs the page and
# records it. A failure on a reinstall leaves the page the earlier run
# installed exactly as it was, with its record line.
failures_before="${FAILURES}"
for mode in fail-once empty-once; do
  mp_home="${WORK}/homes/man-page-${mode}"
  mp_log="${WORK}/man-page-${mode}.log"
  mp_path="$(man_page_path "${mp_home}")"
  mkdir -p "${mp_home}"
  printf '%s\n' "${mode}" > "${mp_home}/.stub-man-page"
  install_case "${mp_log}" "${mp_home}" /bin/bash "${BASE_PATH}" 1
  assert_absent_file "${mp_home}/.stub-man-page" "manual page (${mode}) was never attempted"
  assert_absent_file "${mp_path}" "manual page (${mode}) left a file"
  [ -x "${mp_home}/.local/bin/rocm" ] || fail "manual page (${mode}) stopped the install"
  assert_contains "${mp_home}/.bashrc" "${POSIX_SNIPPET}" "manual page (${mode}) lost the PATH block"
  assert_log_contains "${mp_log}" "note: could not install the manual page" "manual page (${mode}) did not print the note"
  assert_log_contains "${mp_log}" "run the installer again to try again" "manual page (${mode}) did not say to run the installer again"
  assert_log_lacks "${mp_log}" "manual page installed:" "manual page (${mode}) was reported installed"
  assert_log_lacks "${mp_log}" "man rocm" "manual page (${mode}) suggested man rocm"
  assert_log_lacks "${mp_log}" "__man-page" "manual page (${mode}) printed a command to run"
  assert_eq "manual page (${mode}) record lines" "$(man_record_count "${mp_home}")" 0
  if find "$(dirname -- "${mp_path}")" -mindepth 1 2>/dev/null | grep -q .; then
    fail "manual page (${mode}) left files in $(dirname -- "${mp_path}")"
  fi
  # Running the installer again, as the note says, installs the page.
  install_case "${mp_log}.again" "${mp_home}" /bin/bash "${BASE_PATH}" 1
  assert_log_contains "${mp_log}.again" "manual page installed:" "manual page (${mode}) was not installed by running the installer again"
  assert_file_eq "manual page (${mode}) after running the installer again" "${mp_path}" "$(installed_man_page "${mp_home}")"
  assert_eq "manual page (${mode}) record lines after running the installer again" "$(man_record_count "${mp_home}")" 1
  # A reinstall whose rocm cannot print the page leaves the installed one.
  # The line added here would be gone if the reinstall wrote the page again.
  printf '%s\n' 'a page an earlier run installed' >> "${mp_path}"
  cp "${mp_path}" "${WORK}/man-page-${mode}.before"
  printf '%s\n' "${mode}" > "${mp_home}/.stub-man-page"
  install_case "${mp_log}.reinstall" "${mp_home}" /bin/bash "${BASE_PATH}" 1
  assert_absent_file "${mp_home}/.stub-man-page" "manual page (${mode}) reinstall was never attempted"
  cmp -s "${mp_path}" "${WORK}/man-page-${mode}.before" \
    || fail "manual page (${mode}) changed by a reinstall that could not print it"
  assert_eq "manual page (${mode}) record lines after a reinstall that could not print it" "$(man_record_count "${mp_home}")" 1
  assert_log_contains "${mp_log}.reinstall" "note: could not install the manual page" "manual page (${mode}) reinstall did not print the note"
  assert_log_contains "${mp_log}.reinstall" "run the installer again to try again" "manual page (${mode}) reinstall did not say to run the installer again"
  assert_log_lacks "${mp_log}.reinstall" "manual page installed:" "manual page (${mode}) reinstall was reported installed"
  assert_log_lacks "${mp_log}.reinstall" "man rocm" "manual page (${mode}) reinstall suggested man rocm"
done
if [ "${FAILURES}" -eq "${failures_before}" ]; then
  pass "a manual page that cannot be generated is not installed, and running the installer again installs it"
fi

# A page that rocm printed but that cannot be written, here because a regular
# file stands where the folder above man1 has to go, leaves the install and the
# note, and nothing on record and no `man rocm` hint.
failures_before="${FAILURES}"
wf_home="${WORK}/homes/unwritable-man"
wf_log="${WORK}/unwritable-man.log"
mkdir -p "${wf_home}/.local"
printf '%s\n' 'not a folder' > "${wf_home}/.local/share"
install_case "${wf_log}" "${wf_home}" /bin/bash "${BASE_PATH}" 1
assert_file_eq "the file in place of share" "${wf_home}/.local/share" 'not a folder'
[ -x "${wf_home}/.local/bin/rocm" ] || fail "an unwritable manual page folder stopped the install"
assert_contains "${wf_home}/.bashrc" "${POSIX_SNIPPET}" "an unwritable manual page folder lost the PATH block"
assert_log_contains "${wf_log}" "note: could not install the manual page" "an unwritable manual page folder did not print the note"
assert_log_contains "${wf_log}" "run the installer again to try again" "an unwritable manual page folder did not say to run the installer again"
assert_log_lacks "${wf_log}" "__man-page" "an unwritable manual page folder printed a command to run"
assert_log_lacks "${wf_log}" "manual page installed:" "an unwritable manual page folder was reported installed"
assert_log_lacks "${wf_log}" "man rocm" "an unwritable manual page folder suggested man rocm"
assert_eq "unwritable manual page folder record lines" "$(man_record_count "${wf_home}")" 0
if [ "${FAILURES}" -eq "${failures_before}" ]; then
  pass "a manual page that cannot be written leaves the install, the note and no record"
fi

# A rocm too old to have `__man-page` prints a request plan and exits 0. That
# is not a page: nothing is written or recorded, `man rocm` is not suggested,
# and no retry is offered, since running it again prints the same plan.
failures_before="${FAILURES}"
op_home="${WORK}/homes/old-rocm-man"
op_log="${WORK}/old-rocm-man.log"
op_path="$(man_page_path "${op_home}")"
mkdir -p "${op_home}"
printf '%s\n' plan-once > "${op_home}/.stub-man-page"
install_case "${op_log}" "${op_home}" /bin/bash "${BASE_PATH}" 1
assert_absent_file "${op_home}/.stub-man-page" "old rocm manual page was never attempted"
assert_absent_file "${op_path}" "a request plan was installed as the manual page"
[ -x "${op_home}/.local/bin/rocm" ] || fail "an old rocm's request plan stopped the install"
assert_contains "${op_home}/.bashrc" "${POSIX_SNIPPET}" "an old rocm's request plan lost the PATH block"
assert_log_contains "${op_log}" "note: manual page not installed: this version of rocm does not provide one" "an old rocm's request plan was not reported"
assert_log_lacks "${op_log}" "manual page installed:" "an old rocm's request plan was reported installed"
assert_log_lacks "${op_log}" "could not install the manual page" "an old rocm's request plan got the retry note"
assert_log_lacks "${op_log}" "run the installer again to try again" "an old rocm's request plan was told to run the installer again"
assert_log_lacks "${op_log}" "man rocm" "an old rocm's request plan suggested man rocm"
assert_eq "old rocm manual page record lines" "$(man_record_count "${op_home}")" 0
if [ "${FAILURES}" -eq "${failures_before}" ]; then
  pass "a rocm too old to print a manual page installs none and offers no retry"
fi

# Output that is roff but whose title is not exactly `.TH ROCM 1 ` is not
# rocm's page either: it is reported and not installed, the same as a request
# plan. This is what pins the whole prefix the installer checks.
failures_before="${FAILURES}"
ot_home="${WORK}/homes/other-title-man"
ot_log="${WORK}/other-title-man.log"
ot_path="$(man_page_path "${ot_home}")"
mkdir -p "${ot_home}"
printf '%s\n' other-title-once > "${ot_home}/.stub-man-page"
install_case "${ot_log}" "${ot_home}" /bin/bash "${BASE_PATH}" 1
assert_absent_file "${ot_home}/.stub-man-page" "the other-title manual page was never attempted"
assert_absent_file "${ot_path}" "a page titled for another program was installed as rocm's"
[ -x "${ot_home}/.local/bin/rocm" ] || fail "a page titled for another program stopped the install"
assert_log_contains "${ot_log}" "note: manual page not installed: this version of rocm does not provide one" "a page titled for another program was not reported"
assert_log_lacks "${ot_log}" "manual page installed:" "a page titled for another program was reported installed"
assert_eq "other-title manual page record lines" "$(man_record_count "${ot_home}")" 0
if [ "${FAILURES}" -eq "${failures_before}" ]; then
  pass "a page whose title is not rocm's section-1 title is not installed"
fi

# A rocm.1 that is already there and did not come from this installer is the
# user's: a regular file, links (even to a marked page) and a dangling link are
# left exactly as they are, not recorded, with a note saying why.
failures_before="${FAILURES}"
USERS_MAN_PAGE='.TH ROCM 1 "" "my own notes"'
for kind in file link markedlink dangling; do
  om_home="${WORK}/homes/own-man-${kind}"
  om_log="${WORK}/own-man-${kind}.log"
  om_path="$(man_page_path "${om_home}")"
  om_target="${om_home}/dotfiles/rocm.1"
  mkdir -p "${om_home}/.local/share/man/man1" "${om_home}/dotfiles"
  case "${kind}" in
    file) printf '%s\n' "${USERS_MAN_PAGE}" > "${om_path}" ;;
    link)
      printf '%s\n' "${USERS_MAN_PAGE}" > "${om_target}"
      ln -s "${om_target}" "${om_path}"
      ;;
    markedlink)
      printf '%s\n%s\n' "${MAN_MARKER}${om_home}/.local/bin" "${USERS_MAN_PAGE}" > "${om_target}"
      ln -s "${om_target}" "${om_path}"
      ;;
    dangling) ln -s "${om_target}" "${om_path}" ;;
    *) fail "unknown rocm.1 kind ${kind}" ;;
  esac
  install_case "${om_log}" "${om_home}" /bin/bash "${BASE_PATH}" 1
  assert_log_contains "${om_log}" "note: manual page not installed: ${om_path} already exists and was not written by this installer" "user's rocm.1 (${kind}) was not reported as left alone"
  assert_log_lacks "${om_log}" "manual page installed:" "user's rocm.1 (${kind}) was reported replaced"
  case "${kind}" in
    file) assert_file_eq "user's rocm.1 (${kind})" "${om_path}" "${USERS_MAN_PAGE}" ;;
    link | markedlink)
      [ -L "${om_path}" ] || fail "user's rocm.1 ${kind} was replaced"
      assert_eq "what the user's rocm.1 ${kind} points at" "$(tail -n 1 "${om_target}")" "${USERS_MAN_PAGE}"
      ;;
    dangling)
      [ -L "${om_path}" ] || fail "user's dangling rocm.1 link was replaced"
      assert_absent_file "${om_target}" "the installer wrote through the user's dangling rocm.1 link"
      ;;
    *) fail "unknown rocm.1 kind ${kind}" ;;
  esac
  assert_eq "user's rocm.1 (${kind}) record lines" "$(man_record_count "${om_home}")" 0
  [ -x "${om_home}/.local/bin/rocm" ] || fail "user's rocm.1 (${kind}) stopped the install"
done
# A page another install folder of this installer wrote is replaced, and the
# new install records it.
mm_home="${WORK}/homes/marked-man"
mkdir -p "${mm_home}/.local/share/man/man1"
printf '%s\n%s\n' "${MAN_MARKER}/opt/other/bin" "old page" > "$(man_page_path "${mm_home}")"
install_case "${WORK}/marked-man.log" "${mm_home}" /bin/bash "${BASE_PATH}" 1
assert_file_eq "an earlier installer's rocm.1" "$(man_page_path "${mm_home}")" "$(installed_man_page "${mm_home}")"
assert_eq "a replaced installer rocm.1 record lines" "$(man_record_count "${mm_home}")" 1
if [ "${FAILURES}" -eq "${failures_before}" ]; then
  pass "a rocm.1 the installer did not write is left alone, and one it wrote is replaced"
fi

# A relative install folder has no fixed folder above it, so the page is
# skipped with a note and the rest of the install goes ahead.
failures_before="${FAILURES}"
rl_home="${WORK}/homes/relative-install"
mkdir -p "${rl_home}/cwd"
(cd "${rl_home}/cwd" && install_case "${WORK}/relative-install.log" "${rl_home}" /bin/bash "${BASE_PATH}" 0 "ROCM_CLI_INSTALL_DIR=rel-bin")
[ -x "${rl_home}/cwd/rel-bin/rocm" ] || fail "a relative install folder stopped the install"
assert_log_contains "${WORK}/relative-install.log" "note: manual page not installed: the install folder rel-bin is not an absolute path" "a relative install folder did not explain the skipped manual page"
if find "${rl_home}" -name rocm.1 | grep -q .; then
  fail "a relative install folder still wrote a manual page"
fi
if grep -q '^man ' "${rl_home}/cwd/rel-bin/.rocm-cli-path-edit" 2>/dev/null; then
  fail "a relative install folder recorded a manual page"
fi
if [ "${FAILURES}" -eq "${failures_before}" ]; then
  pass "a relative install folder skips the manual page with a note"
fi

# Download-only fetches and verifies the bundle and stops: it installs nothing,
# so it writes, records and mentions no manual page. ROCM_CLI_ARCHIVE is
# emptied because the installer refuses it together with download-only, and the
# bundle is fetched over file:// with the host's curl instead.
if dl_curl="$(command -v curl)"; then
  failures_before="${FAILURES}"
  dl_home="${WORK}/homes/download-only"
  dl_log="${WORK}/download-only.log"
  mkdir -p "${WORK}/curl-bin"
  ln -s "${dl_curl}" "${WORK}/curl-bin/curl"
  install_case "${dl_log}" "${dl_home}" /bin/bash "${WORK}/curl-bin:${BASE_PATH}" 1 \
    "ROCM_CLI_ARCHIVE=" \
    "ROCM_CLI_DOWNLOAD_ONLY=1" \
    "ROCM_CLI_DOWNLOAD_BASE=file://${WORK}" \
    "ROCM_CLI_DOWNLOAD_DIR=${dl_home}/downloads" \
    "ROCM_CLI_TARGET_OS=Linux" \
    "ROCM_CLI_TARGET_ARCH=x86_64"
  [ -f "${dl_home}/downloads/rocm-cli-linux-amd64.tar.gz" ] || fail "download-only did not hand over the bundle"
  assert_log_contains "${dl_log}" "downloaded: ${dl_home}/downloads/rocm-cli-linux-amd64.tar.gz" "download-only did not report the bundle"
  assert_absent_file "${dl_home}/.local/bin/rocm" "download-only installed rocm"
  if find "${dl_home}" -name rocm.1 | grep -q .; then
    fail "download-only wrote a manual page"
  fi
  if find "${dl_home}" -name .rocm-cli-path-edit | grep -q .; then
    fail "download-only wrote an uninstall record"
  fi
  assert_log_lacks "${dl_log}" "manual page" "download-only mentioned the manual page"
  assert_log_lacks "${dl_log}" "man rocm" "download-only suggested man rocm"
  if [ "${FAILURES}" -eq "${failures_before}" ]; then
    pass "download-only writes, records and mentions no manual page"
  fi
else
  echo "not checked: download-only needs curl on the host"
fi

# The login shell's own profile is recorded only when it holds the installer's
# block: a PATH line the user wrote is theirs, and uninstall must not look for
# a block there.
ob_home="${WORK}/homes/bash-own-line"
mkdir -p "${ob_home}"
# shellcheck disable=SC2016
printf '%s\n' 'export PATH="$HOME/.local/bin:$PATH"' > "${ob_home}/.bashrc"
install_case "${WORK}/bash-own-line.log" "${ob_home}" /bin/bash "${BASE_PATH}" 1
assert_eq "bashrc with the user's own PATH line" "$(marker_count "${ob_home}/.bashrc")" 0
assert_log_contains "${WORK}/bash-own-line.log" "shell profile already configured:" "the user's own PATH line was not reported as configured"
if grep -F -q -- "profile ${ob_home}/.bashrc" "${ob_home}/.local/bin/.rocm-cli-path-edit" 2>/dev/null; then
  fail "a bash profile holding only the user's own PATH line was recorded"
fi
if [ "${FAILURES}" -eq 0 ]; then
  pass "the login profile is recorded only when it holds the installer's block"
fi

# A profile that cannot even be created (its folder's name is taken by a file)
# is reported as not saved, and not recorded. This works as root too.
bl_home="${WORK}/homes/profile-blocked"
mkdir -p "${bl_home}"
printf '%s\n' 'a file where a folder is needed' > "${bl_home}/blocker"
install_case "${WORK}/profile-blocked.log" "${bl_home}" /bin/bash "${BASE_PATH}" 1 "ROCM_CLI_SHELL_PROFILE=${bl_home}/blocker/profile"
assert_log_lacks "${WORK}/profile-blocked.log" "shell profile updated:" "an uncreatable profile was reported updated"
assert_log_contains "${WORK}/profile-blocked.log" "is not saved in your shell profile" "an uncreatable profile was not reported"
assert_absent_file "${bl_home}/blocker/profile" "a profile was written through a file"
# The page is installed, but a new terminal will not have the install folder on
# PATH, so man would not find it and `man rocm` is not suggested.
assert_file_eq "manual page with an unsaved profile" "$(man_page_path "${bl_home}")" "$(installed_man_page "${bl_home}")"
assert_log_lacks "${WORK}/profile-blocked.log" "man rocm" "an unsaved profile still suggested man rocm"
if grep -F -q -- "profile " "${bl_home}/.local/bin/.rocm-cli-path-edit" 2>/dev/null; then
  fail "an uncreatable profile was recorded"
fi
if [ "${FAILURES}" -eq 0 ]; then
  pass "a profile that cannot be created is reported, not recorded"
fi

# A profile that cannot be written is not reported as updated or recorded.
# Root writes through file permissions, so this case needs another user. bash
# runs it too: unlike dash, bash does not stop a function on a failed write
# when its caller tests the result, so only an explicit check catches it.
if [ "$(id -u)" -ne 0 ]; then
  for install_shell in "${TOOLS}/sh" "$(command -v bash || true)"; do
    [ -n "${install_shell}" ] || continue
    shell_label="${install_shell##*/}"
    ro_home="${WORK}/homes/read-only-fish-${shell_label}"
    ro_log="${WORK}/read-only-${shell_label}.log"
    ro_config="${ro_home}/.config/fish/config.fish"
    mkdir -p "${ro_home}/.config/fish"
    printf '%s\n' 'set -gx EDITOR vim' > "${ro_config}"
    chmod 0444 "${ro_config}"
    INSTALL_SHELL="${install_shell}" install_case "${ro_log}" "${ro_home}" /bin/bash "${FISH_PATH}" 1
    chmod 0644 "${ro_config}"
    assert_eq "read-only fish config (${shell_label})" "$(cat "${ro_config}")" "set -gx EDITOR vim"
    assert_log_lacks "${ro_log}" "fish shell profile updated:" "a read-only fish config was reported updated (${shell_label})"
    assert_log_contains "${ro_log}" "is not saved in your fish config" "a read-only fish config was not reported (${shell_label})"
    if grep -F -q -- "profile ${ro_config}" "${ro_home}/.local/bin/.rocm-cli-path-edit"; then
      fail "a read-only fish config was recorded (${shell_label})"
    fi
    assert_contains "${ro_home}/.bashrc" "${POSIX_SNIPPET}" "a read-only fish config stopped the bash profile (${shell_label})"

    # The login shell's own profile is held to the same rule.
    rb_home="${WORK}/homes/read-only-bashrc-${shell_label}"
    rb_log="${WORK}/read-only-bashrc-${shell_label}.log"
    mkdir -p "${rb_home}"
    printf '%s\n' 'export EDITOR=vim' > "${rb_home}/.bashrc"
    chmod 0444 "${rb_home}/.bashrc"
    INSTALL_SHELL="${install_shell}" install_case "${rb_log}" "${rb_home}" /bin/bash "${BASE_PATH}" 1
    chmod 0644 "${rb_home}/.bashrc"
    assert_eq "read-only bashrc (${shell_label})" "$(cat "${rb_home}/.bashrc")" "export EDITOR=vim"
    assert_log_lacks "${rb_log}" "shell profile updated:" "a read-only bashrc was reported updated (${shell_label})"
    assert_log_contains "${rb_log}" "is not saved in your shell profile" "a read-only bashrc was not reported (${shell_label})"
  done
  if [ "${FAILURES}" -eq 0 ]; then
    pass "a profile that cannot be written is reported, not recorded"
  fi
else
  echo "skip: read-only fish config case needs a non-root user"
fi

if [ "${FAILURES}" -ne 0 ]; then
  echo "${FAILURES} failed" >&2
  exit 1
fi
echo "all install.sh fish and manual page checks passed"
