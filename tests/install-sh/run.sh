#!/bin/sh
# Copyright © Advanced Micro Devices, Inc., or its affiliates.
#
# SPDX-License-Identifier: MIT

# Drive install.sh with a locally signed bundle and a stub `rocm`.
#
# It also checks the closing next-step hint: a new terminal is asked for only
# when the running shell does not already find rocm.
#
# The case that matters: a bash (or zsh) login shell on a machine where fish
# is installed must get the fish PATH block, fish completions, and an uninstall
# record for both. A bash login shell with no fish install must not grow a fish
# config. Re-running must not append a second PATH block. A `rocm` that cannot
# print completions, or a fish config that cannot be written, must not stop the
# install or be reported as done.
#
# A reinstall must also delete only what lies inside the install folder: a
# record entry with `..`, or one reaching out through a symlinked folder, is
# skipped with a warning and its target is left alone.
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
# rest of the script.
cat > "${BUNDLE}/rocm" <<'EOF'
#!/bin/sh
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

# What the installer says it wrote, said together with what is on disk.
bash_manifest="${bash_home}/.local/bin/.rocm-cli-manifest"
assert_log_contains "${WORK}/bash-fish.log" "install manifest: ${bash_manifest}" "installer did not list the install manifest"
[ -f "${bash_manifest}" ] || fail "the listed install manifest is not on disk"
assert_log_contains "${WORK}/bash-fish.log" "install record of these edits: ${record}" "installer did not name the record of its shell edits"
assert_log_contains "${WORK}/bash-fish.log" "signature verified: rocm-cli-linux-amd64.tar.gz against the key you supplied" "installer did not name the archive it verified"
assert_log_contains "${WORK}/bash-fish.log" "against the key you supplied" "installer did not say a supplied key was used"
assert_log_lacks "${WORK}/bash-fish.log" "pinned release key" "a supplied key was reported as the pinned release key"
assert_log_contains "${WORK}/bash-fish.log" "ROCm CLI keeps runtimes, engines, logs and caches in its data and cache folders (default: ~/.rocm)" "installer did not say where ROCm CLI keeps its files"
if [ "${FAILURES}" -eq 0 ]; then
  pass "installer lists its records and says what was verified"
fi

# A key given inline is still a key the user supplied.
pem_home="${WORK}/homes/bash-pem"
install_case "${WORK}/bash-pem.log" "${pem_home}" /bin/bash "${BASE_PATH}" 1 \
  ROCM_CLI_SIGNING_PUBLIC_KEY_PATH= \
  ROCM_CLI_SIGNING_PUBLIC_KEY_PEM="$(cat "${WORK}/public.pem")"
assert_log_contains "${WORK}/bash-pem.log" "against the key you supplied" "an inline key was not reported as supplied"
assert_log_lacks "${WORK}/bash-pem.log" "pinned release key" "an inline key was reported as the pinned release key"

# The line names the archive that was given, not the one the installer would
# have downloaded.
CUSTOM_ARCHIVE="${WORK}/my-custom-build.tar.gz"
cp "${ARCHIVE}" "${CUSTOM_ARCHIVE}"
cp "${ARCHIVE}.sha256" "${CUSTOM_ARCHIVE}.sha256"
cp "${ARCHIVE}.sig" "${CUSTOM_ARCHIVE}.sig"
custom_home="${WORK}/homes/custom-archive"
install_case "${WORK}/custom-archive.log" "${custom_home}" /bin/bash "${BASE_PATH}" 0 \
  ROCM_CLI_ARCHIVE="${CUSTOM_ARCHIVE}"
assert_log_contains "${WORK}/custom-archive.log" "signature verified: my-custom-build.tar.gz against the key you supplied" "the signature line did not name the archive that was given"

# A copy of the installer that pins this test's key as the release key: the
# one branch a real release install takes, and the only one a key the user
# supplied cannot reach. The pinned slots are readonly in the real installer,
# so the copy replaces the assignment, as install.ps1's fixture does.
PINNED_INSTALLER="${WORK}/install-pinned.sh"
awk -v keyfile="${WORK}/public.pem" '
  /^PINNED_RELEASE_PUBLIC_KEY_CURRENT="-----BEGIN/ {
    printf "PINNED_RELEASE_PUBLIC_KEY_CURRENT=\""
    sep = ""
    while ((getline line < keyfile) > 0) { printf "%s%s", sep, line; sep = "\n" }
    print "\""
    skipping = 1
    next
  }
  skipping { if ($0 ~ /-----END PUBLIC KEY-----"$/) { skipping = 0 } ; next }
  { print }
' "${INSTALLER}" > "${PINNED_INSTALLER}"
if ! grep -F -q -- "$(sed -n 2p "${WORK}/public.pem")" "${PINNED_INSTALLER}"; then
  fail "the pinned-key copy of the installer does not hold the test key"
fi
saved_installer="${INSTALLER}"
INSTALLER="${PINNED_INSTALLER}"
install_case "${WORK}/pinned.log" "${WORK}/homes/pinned" /bin/bash "${BASE_PATH}" 0 \
  ROCM_CLI_SIGNING_PUBLIC_KEY_PATH=
INSTALLER="${saved_installer}"
assert_log_contains "${WORK}/pinned.log" "signature verified: rocm-cli-linux-amd64.tar.gz against the pinned release key" "an install with no key supplied did not report the pinned release key"
assert_log_lacks "${WORK}/pinned.log" "the key you supplied" "a pinned install was reported as a supplied key"

# The real installer pins two release keys, the current slot and the next slot,
# and trusts a release signed with either. Both slots hold a parseable key and
# they are different keys, so the next slot is not a copy of the current one.
slot_pem() {
  awk -v slot="$2" '
    index($0, slot "=\"-----BEGIN") == 1 { sub("^[^\"]*\"", ""); inside = 1 }
    inside { sub("\"$", ""); print; if ($0 ~ /-----END PUBLIC KEY-----$/) { exit } }
  ' "$1"
}
slot_pem "${INSTALLER}" PINNED_RELEASE_PUBLIC_KEY_CURRENT > "${WORK}/slot-current.pem"
slot_pem "${INSTALLER}" PINNED_RELEASE_PUBLIC_KEY_NEXT > "${WORK}/slot-next.pem"
for slot_name in current next; do
  if ! openssl pkey -pubin -in "${WORK}/slot-${slot_name}.pem" -noout 2>/dev/null; then
    fail "the ${slot_name} release key slot does not hold a public key"
  fi
done
if cmp -s "${WORK}/slot-current.pem" "${WORK}/slot-next.pem"; then
  fail "the current and next release key slots hold the same key"
fi

# A copy of the installer with both release slots replaced by the given keys:
# the real slots are readonly, and the real keys have no private half here, so
# a test that signs an archive pins throwaway keys in their place.
pin_two_keys() {
  awk -v current="$2" -v next_key="$3" '
    function emit(name, file,   line, sep) {
      printf "%s=\"", name
      sep = ""
      while ((getline line < file) > 0) { printf "%s%s", sep, line; sep = "\n" }
      close(file)
      print "\""
    }
    /^PINNED_RELEASE_PUBLIC_KEY_CURRENT="-----BEGIN/ { emit("PINNED_RELEASE_PUBLIC_KEY_CURRENT", current); skipping = 1; next }
    /^PINNED_RELEASE_PUBLIC_KEY_NEXT="-----BEGIN/ { emit("PINNED_RELEASE_PUBLIC_KEY_NEXT", next_key); skipping = 1; next }
    skipping { if ($0 ~ /-----END PUBLIC KEY-----"$/) { skipping = 0 } ; next }
    { print }
  ' "${INSTALLER}" > "$1"
  if ! grep -F -q -- "$(sed -n 2p "$2")" "$1" || ! grep -F -q -- "$(sed -n 2p "$3")" "$1"; then
    fail "the two-key copy of the installer does not hold the test keys"
  fi
}
openssl genpkey -algorithm RSA -pkeyopt rsa_keygen_bits:2048 -out "${WORK}/other-private.pem" 2>/dev/null
openssl pkey -in "${WORK}/other-private.pem" -pubout -out "${WORK}/other-public.pem"
openssl genpkey -algorithm RSA -pkeyopt rsa_keygen_bits:2048 -out "${WORK}/third-private.pem" 2>/dev/null
openssl pkey -in "${WORK}/third-private.pem" -pubout -out "${WORK}/third-public.pem"

# install_pinned <log> <home> <installer>: an install with no key supplied, so
# the installer's own pinned keys decide. Succeeds when the install does.
install_pinned() {
  mkdir -p "$2"
  env -i \
    HOME="$2" \
    SHELL=/bin/bash \
    PATH="${BASE_PATH}" \
    TMPDIR="${WORK}/tmp" \
    ROCM_CLI_INSTALL_DIR="$2/.local/bin" \
    ROCM_CLI_ARCHIVE="${ARCHIVE}" \
    ROCM_CLI_UPDATE_SHELL_PATH=0 \
    "${TOOLS}/sh" "$3" release < "${STDIN_FIXTURE}" > "$1" 2>&1
}

# ${ARCHIVE} is signed with private.pem. It verifies when that key is pinned in
# the next slot (a release signed since the rotation) or in the current slot (a
# release signed before it), whichever slot the other key sits in.
pin_two_keys "${WORK}/install-next-slot.sh" "${WORK}/other-public.pem" "${WORK}/public.pem"
if install_pinned "${WORK}/next-slot.log" "${WORK}/homes/next-slot" "${WORK}/install-next-slot.sh"; then
  assert_log_contains "${WORK}/next-slot.log" "signature verified: rocm-cli-linux-amd64.tar.gz against the pinned release key" "an archive signed with the next slot's key did not verify against the pinned keys"
else
  install_failed "${WORK}/next-slot.log"
fi
pin_two_keys "${WORK}/install-current-slot.sh" "${WORK}/public.pem" "${WORK}/other-public.pem"
if install_pinned "${WORK}/current-slot.log" "${WORK}/homes/current-slot" "${WORK}/install-current-slot.sh"; then
  assert_log_contains "${WORK}/current-slot.log" "signature verified: rocm-cli-linux-amd64.tar.gz against the pinned release key" "an archive signed with the current slot's key did not verify against the pinned keys"
else
  install_failed "${WORK}/current-slot.log"
fi

# A signature from a key in neither slot is refused, and nothing is installed.
pin_two_keys "${WORK}/install-neither-slot.sh" "${WORK}/other-public.pem" "${WORK}/third-public.pem"
if install_pinned "${WORK}/neither-slot.log" "${WORK}/homes/neither-slot" "${WORK}/install-neither-slot.sh"; then
  fail "an archive signed with a key in neither release slot was installed"
else
  assert_log_contains "${WORK}/neither-slot.log" "signature verification failed" "an archive signed with a key in neither release slot was not refused for its signature"
  assert_absent_file "${WORK}/homes/neither-slot/.local/bin/rocm" "a refused archive left a rocm binary behind"
fi
if [ "${FAILURES}" -eq 0 ]; then
  pass "an archive signed with either pinned release key verifies, and any other key is refused"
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
# The record is still there from the first install, but this run added to it
# nothing, so it is not named as this run's edit.
assert_log_lacks "${WORK}/bash-fish-again.log" "install record of these edits" "a reinstall that made no edit named the record of edits"
if [ "${FAILURES}" -eq 0 ]; then
  pass "reinstall does not duplicate the fish block"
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
# No edit, no record to name.
assert_absent_file "${skip_home}/.local/bin/.rocm-cli-path-edit" "shell update opt-out still wrote an edit record"
assert_log_lacks "${WORK}/skip.log" "install record of these edits" "opt-out named a record of shell edits that was never written"
assert_log_contains "${WORK}/skip.log" "shell profile update skipped" "opt-out did not report the skip"
if [ "${FAILURES}" -eq 0 ]; then
  pass "shell profile opt-out leaves fish unconfigured"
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
# holds a space, then creates the file.
for mode in fail-once empty-once; do
  comp_home="${WORK}/homes/spaced home ${mode}"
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

# A reinstall deletes what the previous install recorded, and only inside the
# install folder. An entry that climbs out with `..`, or reaches outside through
# a symlinked folder, is skipped with a warning and its target is left alone,
# while an ordinary stale entry is still removed.
rec_home="${WORK}/homes/record"
rec_bin="${rec_home}/.local/bin"
install_case "${WORK}/record-first.log" "${rec_home}" /bin/bash "${BASE_PATH}" 0
rec_outside="${rec_home}/outside"
mkdir -p "${rec_outside}" "${rec_bin}/sub"
for victim in dotdot.txt dotdot-deep.txt nested.txt linked.txt; do
  printf '%s\n' "keep ${victim}" > "${rec_outside}/${victim}"
done
printf '%s\n' 'keep sibling' > "${rec_home}/.local/sibling.txt"
ln -s "${rec_outside}" "${rec_bin}/escape"
# A folder named like the install folder plus a newline resolves to the same
# text as the install folder once command substitution strips the newline.
rec_nl_outside="$(printf '%s\nx' "${rec_bin}")"
rec_nl_outside="${rec_nl_outside%x}"
mkdir -p "${rec_nl_outside}"
printf '%s\n' 'keep newline' > "${rec_nl_outside}/newline.txt"
ln -s "${rec_nl_outside}" "${rec_bin}/escape-newline"
printf '%s\n' stale > "${rec_bin}/rocm-engine-stale"
# Resolves to a file inside the install folder, so only the refusal by name
# keeps it.
printf '%s\n' 'keep by name' > "${rec_bin}/rocm-engine-kept"
# A symlink recorded as an entry is removed as a link, never followed.
printf '%s\n' 'keep link target' > "${rec_outside}/link-target.txt"
mkdir -p "${rec_outside}/link-target-dir"
printf '%s\n' 'keep dir target' > "${rec_outside}/link-target-dir/inner.txt"
ln -s "${rec_outside}/link-target.txt" "${rec_bin}/link-to-file"
ln -s "${rec_outside}/link-target-dir" "${rec_bin}/link-to-dir"
{
  printf '%s\n' "${rec_bin}/../sibling.txt"
  printf '%s\n' "${rec_bin}/../../outside/dotdot-deep.txt"
  printf '%s\n' "${rec_bin}/sub/../../../outside/nested.txt"
  printf '%s\n' "${rec_bin}/escape/linked.txt"
  printf '%s\n' "${rec_bin}/escape-newline/newline.txt"
  printf '%s\n' "${rec_bin}/.."
  printf '%s\n' "${rec_bin}/."
  printf '%s\n' "${rec_bin}/sub/"
  printf '%s\n' "${rec_bin}/sub"
  printf '%s\n' "${rec_bin}/sub/../rocm-engine-kept"
  printf '%s\n' "${rec_bin}/gone/"
  printf '%s\n' "${rec_bin}/link-to-file"
  printf '%s\n' "${rec_bin}/link-to-dir"
  printf '%s\n' relative/path.txt
  printf '%s\n' "${rec_bin}/rocm-engine-stale"
} >> "${rec_bin}/.rocm-cli-manifest"
install_case "${WORK}/record-second.log" "${rec_home}" /bin/bash "${BASE_PATH}" 0
assert_file_eq "entry with .. left alone" "${rec_home}/.local/sibling.txt" 'keep sibling'
assert_file_eq "entry with .. several levels up left alone" "${rec_outside}/dotdot-deep.txt" 'keep dotdot-deep.txt'
assert_file_eq "entry that dips into a folder before .. left alone" "${rec_outside}/nested.txt" 'keep nested.txt'
assert_file_eq "entry through a symlinked folder left alone" "${rec_outside}/linked.txt" 'keep linked.txt'
assert_file_eq "entry through a symlink to a folder named like the install folder plus a newline left alone" "${rec_nl_outside}/newline.txt" 'keep newline'
assert_absent_file "${rec_bin}/rocm-engine-stale" "a stale entry inside the install folder was not removed"
assert_file_eq "entry that resolves inside the folder but names .. left alone" "${rec_bin}/rocm-engine-kept" 'keep by name'
assert_log_contains "${WORK}/record-second.log" "skipping manifest entry that is not a file inside install dir: ${rec_bin}/sub/../rocm-engine-kept" "an entry with .. that resolves inside the folder was not reported as skipped"
assert_log_contains "${WORK}/record-second.log" "skipping manifest entry that is not a file inside install dir: ${rec_bin}/gone/" "an entry with a trailing slash was not reported as skipped"
assert_absent_file "${rec_bin}/link-to-file" "a symlink recorded as an entry was not removed"
assert_absent_file "${rec_bin}/link-to-dir" "a symlink to a folder recorded as an entry was not removed"
assert_file_eq "target of a recorded symlink to a file left alone" "${rec_outside}/link-target.txt" 'keep link target'
assert_file_eq "target of a recorded symlink to a folder left alone" "${rec_outside}/link-target-dir/inner.txt" 'keep dir target'
if [ ! -d "${rec_bin}/sub" ]; then
  fail "an entry naming a folder was removed"
fi
assert_log_contains "${WORK}/record-second.log" "skipping manifest entry that is not a file inside install dir: ${rec_bin}/sub" "an entry naming a folder without a trailing slash was not reported as skipped"
assert_log_contains "${WORK}/record-second.log" "skipping manifest entry that is not a file inside install dir: ${rec_bin}/../sibling.txt" "an entry with .. was not reported as skipped"
assert_log_contains "${WORK}/record-second.log" "skipping manifest entry that is not a file inside install dir: ${rec_bin}/escape/linked.txt" "an entry through a symlinked folder was not reported as skipped"
if [ ! -d "${rec_home}/.local" ] || [ ! -x "${rec_bin}/rocm" ]; then
  fail "the reinstall after a refused entry did not finish"
fi
if [ "${FAILURES}" -eq 0 ]; then
  pass "a reinstall removes nothing outside the install folder"
fi

# The install folder itself may be a symlink (a dotfiles setup, a bin folder
# kept on another disk). Entries are then recorded under the link, and a
# reinstall must still remove the stale ones there while refusing an escape.
lnk_home="${WORK}/homes/linked-install-dir"
lnk_real="${lnk_home}/real-bin"
lnk_dir="${lnk_home}/link-bin"
mkdir -p "${lnk_real}"
ln -s "${lnk_real}" "${lnk_dir}"
install_case "${WORK}/linked-first.log" "${lnk_home}" /bin/bash "${BASE_PATH}" 0 ROCM_CLI_INSTALL_DIR="${lnk_dir}"
printf '%s\n' keep > "${lnk_home}/outside.txt"
printf '%s\n' stale > "${lnk_real}/rocm-engine-stale"
{
  printf '%s\n' "${lnk_dir}/../outside.txt"
  printf '%s\n' "${lnk_dir}/rocm-engine-stale"
} >> "${lnk_dir}/.rocm-cli-manifest"
install_case "${WORK}/linked-second.log" "${lnk_home}" /bin/bash "${BASE_PATH}" 0 ROCM_CLI_INSTALL_DIR="${lnk_dir}"
assert_absent_file "${lnk_real}/rocm-engine-stale" "a stale entry was not removed when the install folder is a symlink"
assert_file_eq "entry with .. left alone when the install folder is a symlink" "${lnk_home}/outside.txt" keep
assert_log_lacks "${WORK}/linked-second.log" "inside install dir: ${lnk_dir}/rocm-engine-stale" "an ordinary entry was refused when the install folder is a symlink"
assert_log_contains "${WORK}/linked-second.log" "inside install dir: ${lnk_dir}/../outside.txt" "an entry with .. was not refused when the install folder is a symlink"
if [ "${FAILURES}" -eq 0 ]; then
  pass "a reinstall works when the install folder is a symlink"
fi

# The closing hint asks for a new terminal only when the running shell does not
# already find rocm. NEW_TERMINAL is the advice, NO_RESTART the line that
# replaces it. A hint that claims rocm is already on the PATH is held to that
# claim: `command -v rocm`, on a PATH that holds the install folder, finds the
# binary the installer wrote. The hint is chosen from what `rocm` resolves to on
# the PATH the installer started with, so a different `rocm` found first counts
# as not found (the cases after the opt-out one below).
NEW_TERMINAL="Open a new terminal, then run: rocm examine"
NO_RESTART="No restart needed: rocm is already on your PATH."

# assert_no_restart_needed <log> <home> <what>
assert_no_restart_needed() {
  assert_log_contains "$1" "${NO_RESTART}" "${3}: the installer did not say no restart is needed"
  assert_log_contains "$1" "Run: rocm examine" "${3}: the installer did not point at rocm examine"
  assert_log_lacks "$1" "${NEW_TERMINAL}" "${3}: the installer asked for a new terminal that is not needed"
  found="$(PATH="$2/.local/bin:${BASE_PATH}" command -v rocm || true)"
  assert_eq "${3}: rocm by name" "${found}" "$2/.local/bin/rocm"
}

# The reporter's case: the profile already holds the entry and this terminal
# already finds rocm.
pn_home="${WORK}/homes/path-already-has-dir-configured"
mkdir -p "${pn_home}"
# shellcheck disable=SC2016
printf '%s\n' 'export PATH="$HOME/.local/bin:$PATH"' > "${pn_home}/.bashrc"
install_case "${WORK}/path-has-dir-configured.log" "${pn_home}" /bin/bash "${pn_home}/.local/bin:${BASE_PATH}" 1
assert_log_contains "${WORK}/path-has-dir-configured.log" "shell profile already configured:" "the already configured profile was not reported"
assert_no_restart_needed "${WORK}/path-has-dir-configured.log" "${pn_home}" "profile already configured and rocm already on PATH"

# The profile is updated this run, but the running shell already has the folder.
pu_home="${WORK}/homes/path-already-has-dir-updated"
install_case "${WORK}/path-has-dir-updated.log" "${pu_home}" /bin/bash "${pu_home}/.local/bin:${BASE_PATH}" 1
assert_log_contains "${WORK}/path-has-dir-updated.log" "shell profile updated:" "the profile update was not reported"
assert_no_restart_needed "${WORK}/path-has-dir-updated.log" "${pu_home}" "profile updated and rocm already on PATH"

# rocm is not on the running shell's PATH: a new terminal is the right advice,
# whether this run wrote the profile (bash-fish.log) or the profile already held
# the entry (bash-own-line.log, the user's own PATH line).
for log in bash-fish.log bash-own-line.log; do
  assert_log_contains "${WORK}/${log}" "${NEW_TERMINAL}" "${log}: the installer did not ask for a new terminal when rocm was not on PATH"
  assert_log_lacks "${WORK}/${log}" "${NO_RESTART}" "${log}: the installer claimed rocm was on PATH when it was not"
done
# A new terminal is where the entry takes effect: a login shell reading the
# profile this run wrote finds rocm.
new_terminal_home="${WORK}/homes/bash-fish"
new_terminal_bash="$(command -v bash || true)"
if [ -n "${new_terminal_bash}" ]; then
  # shellcheck disable=SC2016
  new_terminal_path="$(HOME="${new_terminal_home}" PATH="${BASE_PATH}" "${new_terminal_bash}" -c '. "${HOME}/.bashrc" && printf %s "${PATH}"')"
  new_terminal_found="$(PATH="${new_terminal_path}" command -v rocm || true)"
  assert_eq "rocm found by a shell that reads the profile" "${new_terminal_found}" "${new_terminal_home}/.local/bin/rocm"
else
  echo "skip: reading the written profile needs bash"
fi

# A profile that could not be saved: a new terminal would not find rocm either,
# so the hint and the get-started examples name the binary by path instead.
assert_log_lacks "${WORK}/profile-blocked.log" "${NEW_TERMINAL}" "a profile that could not be saved still got the new terminal advice"
assert_log_contains "${WORK}/profile-blocked.log" "Run: ${bl_home}/.local/bin/rocm examine" "a profile that could not be saved did not get the full path hint"
assert_log_contains "${WORK}/profile-blocked.log" "  ${bl_home}/.local/bin/rocm install sdk" "a profile that could not be saved did not get full path examples"

# The same profile, but this terminal already finds rocm: rocm works here, so no
# restart is needed and the examples use the bare name; the "not saved" note
# above them is what tells the user new terminals will not.
bp_home="${WORK}/homes/profile-blocked-on-path"
mkdir -p "${bp_home}"
printf '%s\n' 'a file where a folder is needed' > "${bp_home}/blocker"
install_case "${WORK}/profile-blocked-on-path.log" "${bp_home}" /bin/bash "${bp_home}/.local/bin:${BASE_PATH}" 1 "ROCM_CLI_SHELL_PROFILE=${bp_home}/blocker/profile"
assert_log_contains "${WORK}/profile-blocked-on-path.log" "is not saved in your shell profile" "a profile that could not be saved was not reported"
assert_no_restart_needed "${WORK}/profile-blocked-on-path.log" "${bp_home}" "profile not saved but rocm already on PATH"
assert_log_contains "${WORK}/profile-blocked-on-path.log" "  rocm install sdk" "rocm already on PATH did not get bare name examples"

# Get-started examples follow the same choice in the cases above.
assert_log_contains "${WORK}/path-has-dir-configured.log" "  rocm install sdk" "rocm already on PATH did not get bare name examples"
assert_log_contains "${WORK}/bash-own-line.log" "  rocm install sdk" "a configured profile did not get bare name examples"

# Profile updating turned off keeps the full path hint, even where the
# folder is already on PATH.
po_home="${WORK}/homes/path-has-dir-opt-out"
install_case "${WORK}/path-has-dir-opt-out.log" "${po_home}" /bin/bash "${po_home}/.local/bin:${BASE_PATH}" 0
assert_log_contains "${WORK}/path-has-dir-opt-out.log" "Run: ${po_home}/.local/bin/rocm examine" "profile updating off did not get the full path hint"
assert_log_lacks "${WORK}/path-has-dir-opt-out.log" "${NEW_TERMINAL}" "profile updating off asked for a new terminal"
assert_log_lacks "${WORK}/path-has-dir-opt-out.log" "${NO_RESTART}" "profile updating off claimed no restart was needed"

# A different `rocm` earlier on PATH, or the install folder spelled with a
# trailing slash: the hint follows which binary `rocm` runs, not how the folder
# is written. A new terminal fixes the first case, because the profile entry puts
# the install folder first.
other_bin="${WORK}/other-bin"
mkdir -p "${other_bin}"
printf '#!/bin/sh\necho another rocm\n' > "${other_bin}/rocm"
chmod +x "${other_bin}/rocm"

sh_home="${WORK}/homes/other-rocm-first"
install_case "${WORK}/other-rocm-first.log" "${sh_home}" /bin/bash "${other_bin}:${sh_home}/.local/bin:${BASE_PATH}" 1
assert_log_contains "${WORK}/other-rocm-first.log" "${NEW_TERMINAL}" "another rocm found first did not get the new terminal advice"
assert_log_lacks "${WORK}/other-rocm-first.log" "${NO_RESTART}" "another rocm found first was reported as the installed one"

so_home="${WORK}/homes/other-rocm-no-dir"
install_case "${WORK}/other-rocm-no-dir.log" "${so_home}" /bin/bash "${other_bin}:${BASE_PATH}" 1
assert_log_contains "${WORK}/other-rocm-no-dir.log" "${NEW_TERMINAL}" "another rocm with the folder off PATH did not get the new terminal advice"
assert_log_lacks "${WORK}/other-rocm-no-dir.log" "${NO_RESTART}" "another rocm with the folder off PATH was reported as the installed one"

# The same install folder reached as an earlier run left it, spelled with a
# trailing slash: the shell finds the installed rocm, so no restart is needed.
ts_home="${WORK}/homes/path-trailing-slash"
mkdir -p "${ts_home}/.local/bin"
printf '#!/bin/sh\necho previous rocm\n' > "${ts_home}/.local/bin/rocm"
chmod +x "${ts_home}/.local/bin/rocm"
install_case "${WORK}/path-trailing-slash.log" "${ts_home}" /bin/bash "${ts_home}/.local/bin/:${BASE_PATH}" 1
assert_no_restart_needed "${WORK}/path-trailing-slash.log" "${ts_home}" "install folder on PATH with a trailing slash"

# The install folder reached through a symlink the shell has on PATH: the shell
# runs the installed rocm, so no restart is needed.
sl_home="${WORK}/homes/path-symlinked-dir"
mkdir -p "${sl_home}/.local/bin"
printf '#!/bin/sh\necho previous rocm\n' > "${sl_home}/.local/bin/rocm"
chmod +x "${sl_home}/.local/bin/rocm"
ln -s "${sl_home}/.local/bin" "${sl_home}/linked-bin"
install_case "${WORK}/path-symlinked-dir.log" "${sl_home}" /bin/bash "${sl_home}/linked-bin:${BASE_PATH}" 1
assert_log_contains "${WORK}/path-symlinked-dir.log" "${NO_RESTART}" "a symlinked install folder on PATH did not get the no restart line"
assert_log_lacks "${WORK}/path-symlinked-dir.log" "${NEW_TERMINAL}" "a symlinked install folder on PATH was asked to open a new terminal"
found="$(PATH="${sl_home}/linked-bin:${BASE_PATH}" command -v rocm || true)"
assert_eq "rocm by name through the symlinked folder" "${found}" "${sl_home}/linked-bin/rocm"

if [ "${FAILURES}" -eq 0 ]; then
  pass "the closing hint asks for a new terminal only when rocm is not already on the PATH"
fi

if [ "${FAILURES}" -ne 0 ]; then
  echo "${FAILURES} failed" >&2
  exit 1
fi
echo "all install.sh checks passed"
