#!/bin/sh
# Copyright © Advanced Micro Devices, Inc., or its affiliates.
#
# SPDX-License-Identifier: MIT

set -eu

REPO="${ROCM_CLI_GITHUB_REPO:-ROCm/rocm-cli}"
CHANNEL="${1:-release}"
INSTALL_DIR="${ROCM_CLI_INSTALL_DIR:-${HOME}/.local/bin}"

fail() {
  printf '%s\n' "${C_ERR}!!${C_RESET} rocm-cli installer: $*" >&2
  exit 1
}

need_cmd() {
  command -v "$1" >/dev/null 2>&1 || fail "missing required command: $1"
}

sha256_file() {
  file="$1"
  if command -v sha256sum >/dev/null 2>&1; then
    sha256sum "${file}" | awk '{print $1}'
  elif command -v shasum >/dev/null 2>&1; then
    shasum -a 256 "${file}" | awk '{print $1}'
  else
    fail "missing sha256sum or shasum for checksum verification"
  fi
}

# Boolean switches. Every one is read through this, so they all accept the same
# spellings, matched without regard to case and with surrounding spaces, tabs
# and line breaks ignored (only those four, spelled out so that the result does
# not depend on the locale or on what a shell's [:space:] holds): 1, true, yes
# or on turns a switch on; 0, false, no or off turns it
# off. An unset, empty or blank value is the switch's default. Anything else is
# refused rather than guessed at: a mistyped ROCM_CLI_REQUIRE_SIGNATURE that fell
# back to off would install an unverified bundle without saying so.
# install.ps1's Get-BoolSwitch accepts the same spellings and words the refusal
# the same way. The result is left in SWITCH_VALUE (1 or 0), not printed: the
# refusal has to stop the installer, and `exit` inside a command substitution
# would only end the substitution.
parse_switch() {
  switch_name="$1"
  switch_raw="${2:-}"
  switch_default="$3"
  switch_value="${switch_raw}"
  switch_tab="$(printf '\t')"
  switch_cr="$(printf '\r')"
  switch_nl='
'
  while :; do
    case "${switch_value}" in
      ' '*|"${switch_tab}"*|"${switch_cr}"*|"${switch_nl}"*) switch_value="${switch_value#?}" ;;
      *) break ;;
    esac
  done
  while :; do
    case "${switch_value}" in
      *' '|*"${switch_tab}"|*"${switch_cr}"|*"${switch_nl}") switch_value="${switch_value%?}" ;;
      *) break ;;
    esac
  done
  case "${switch_value}" in
    '') SWITCH_VALUE="${switch_default}" ;;
    1|[Tt][Rr][Uu][Ee]|[Yy][Ee][Ss]|[Oo][Nn]) SWITCH_VALUE=1 ;;
    0|[Ff][Aa][Ll][Ss][Ee]|[Nn][Oo]|[Oo][Ff][Ff]) SWITCH_VALUE=0 ;;
    *) fail "invalid value for ${switch_name}: '${switch_raw}' (use 1, true, yes or on to enable it; 0, false, no or off to disable it; case does not matter; only spaces, tabs and line breaks around the value are ignored)" ;;
  esac
}

use_color=0
# Both stdout and stderr must be TTYs: step()/ok() only ever color stdout
# and fail() only stderr, and gating on stdout alone would leak raw ANSI
# escapes into a redirected stderr (e.g. `sh install.sh 2>error.log`, stdout
# still attached to a terminal) — dropping color entirely is simpler and
# safer than tracking which fd each helper writes to.
if [ -t 1 ] && [ -t 2 ] && [ -z "${NO_COLOR:-}" ]; then
  use_color=1
fi
if [ "${use_color}" -eq 1 ]; then
  C_STEP=$(printf '\033[1;36m')
  C_OK=$(printf '\033[32m')
  C_ERR=$(printf '\033[31m')
  C_RESET=$(printf '\033[0m')
else
  C_STEP=""
  C_OK=""
  C_ERR=""
  C_RESET=""
fi

step() {
  printf '%s\n' "${C_STEP}==>${C_RESET} $*"
}

info() {
  printf '%s\n' "  $*"
}

ok() {
  printf '%s\n' "${C_OK}::${C_RESET} $*"
}

# Read every switch up front, so a bad value stops the installer before it
# downloads or changes anything, whichever path it would have taken.
parse_switch ROCM_CLI_UPDATE_SHELL_PATH "${ROCM_CLI_UPDATE_SHELL_PATH:-}" 1
UPDATE_SHELL_PATH="${SWITCH_VALUE}"
parse_switch ROCM_CLI_DOWNLOAD_ONLY "${ROCM_CLI_DOWNLOAD_ONLY:-}" 0
DOWNLOAD_ONLY="${SWITCH_VALUE}"
parse_switch ROCM_CLI_REQUIRE_SIGNATURE "${ROCM_CLI_REQUIRE_SIGNATURE:-}" 0
REQUIRE_SIGNATURE="${SWITCH_VALUE}"

# Width to draw a download progress bar at, or empty when no bar should be
# drawn. curl sizes its bar from COLUMNS whenever that variable parses to a
# sane number, in preference to asking the terminal, and then draws a line
# exactly that wide. A COLUMNS left over from a wider window, routine when a
# terminal is resized after the shell starts, therefore makes every refresh run
# past the right margin and wrap; the carriage return ending each frame then
# returns to the start of the wrapped row rather than the bar's, so each redraw
# paints a row lower and one download arrives as a stack of partial bars with
# its percentage torn across two rows. Measuring the terminal here and passing
# that width down puts the real one back in charge, and reserving the last
# column keeps the line clear of the margin if the measurement is off by one.
progress_bar_width() {
  width=""
  if command -v stty >/dev/null 2>&1; then
    # fd 2 is what fetch() gates the bar on, and the only descriptor still
    # attached to the terminal under `curl ... | sh`, where stdin is the pipe.
    width="$(stty size <&2 2>/dev/null | awk '{print $2}')"
  fi
  # A terminal whose window size was never set (a freshly opened pty, say)
  # reports 0. That means "unmeasured", not "extremely narrow", so fall through
  # to the other sources rather than treating it as a width and dropping the
  # bar that curl would otherwise have drawn at its own default.
  [ "${width}" = "0" ] && width=""
  if [ -z "${width}" ] && command -v tput >/dev/null 2>&1; then
    # Read fd 2 here too: tput otherwise sizes from its own stdin, which under
    # `curl ... | sh` is the pipe, making ncurses report its 80-column default
    # instead of the terminal. COLUMNS is blanked because ncurses consults it
    # first, and would hand back the stale value this function exists to escape.
    width="$(COLUMNS='' tput cols <&2 2>/dev/null || true)"
  fi
  [ "${width}" = "0" ] && width=""
  if [ -z "${width}" ]; then
    width="${COLUMNS:-80}"
  fi
  case "${width}" in
    "" | *[!0-9]*) width=80 ;;
    *) : ;;
  esac
  # Strip leading zeros. A zero-padded value such as 080 passes the digit check
  # above but is an octal literal to POSIX arithmetic, which dash rejects
  # outright ("Illegal number: 080"). bash's 10# prefix would force base 10 but
  # is not POSIX, and dash rejects that too, so do it by hand.
  while :; do
    case "${width}" in
      0[0-9]*) width="${width#0}" ;;
      *) break ;;
    esac
  done
  # A bare 0 reaching here came from the environment rather than a measurement,
  # so treat it as unmeasured like the terminal sources above.
  [ "${width}" = "0" ] && width=80
  # curl ignores a COLUMNS of 20 or less and sizes the bar itself, which would
  # reintroduce the overrun this function exists to prevent. Report no width so
  # the caller downloads quietly instead.
  if [ "${width}" -le 21 ]; then
    return 0
  fi
  printf '%s\n' "$((width - 1))"
}

# Set once the narrow-terminal notice below has been printed, so three
# downloads do not repeat it.
narrow_terminal_reported=0

fetch() {
  url="$1"
  output="$2"
  failure_message="${3:-failed to download ${url}}"
  if command -v curl >/dev/null 2>&1; then
    bar_width=""
    if [ -t 2 ]; then
      bar_width="$(progress_bar_width)"
      if [ -z "${bar_width}" ] && [ "${narrow_terminal_reported}" -eq 0 ]; then
        info "terminal too narrow for a progress bar, downloading quietly"
        narrow_terminal_reported=1
      fi
    fi
    if [ -n "${bar_width}" ]; then
      COLUMNS="${bar_width}" curl -fL --progress-bar "${url}" -o "${output}" || {
        rm -f "${output}"
        fail "${failure_message}"
      }
    else
      curl -fsSL "${url}" -o "${output}" || {
        rm -f "${output}"
        fail "${failure_message}"
      }
    fi
  elif command -v wget >/dev/null 2>&1; then
    if [ -t 2 ]; then
      # --show-progress alone leaves wget's full request logging in place, so
      # the bar is interleaved with resolver and redirect chatter. -nv drops
      # that chatter and keeps the bar, which wget already holds inside the
      # terminal width. Not -q, which would also swallow wget's reason for a
      # failure and leave only this script's generic message.
      wget -nv --show-progress -O "${output}" "${url}" || {
        rm -f "${output}"
        fail "${failure_message}"
      }
    else
      wget -qO "${output}" "${url}" || {
        rm -f "${output}"
        fail "${failure_message}"
      }
    fi
  else
    fail "missing curl or wget"
  fi
}

# Pinned production release signing public keys (trust roots). The CURRENT slot
# holds the key that releases up to the signing-key rotation were signed with,
# whose canonical copy is docs/keys/rocm-cli-release-current-public.pem; the NEXT
# slot holds the key that signs releases since, whose canonical copy is
# docs/keys/rocm-cli-release-next-public.pem. resolve_public_keys falls back to
# these keys whenever ROCM_CLI_SIGNING_PUBLIC_KEY_PATH and ROCM_CLI_SIGNING_PUBLIC_KEY_PEM
# are unset, so while a release key is pinned every install on any channel
# except a pr-<number> channel verifies the detached signature and a missing
# .sig sidecar fails it, whether ROCM_CLI_REQUIRE_SIGNATURE is unset or 0. A
# pr-<number> channel installs an unsigned CI bundle and empties this list. A key supplied through those env
# vars replaces these keys rather than adding to them. Two slots support
# zero-downtime key rotation: a release signed with either the current or the
# next key verifies, so releases published before the rotation keep verifying
# and the next key was trusted before its first use.
PINNED_RELEASE_PUBLIC_KEY_CURRENT="-----BEGIN PUBLIC KEY-----
MIIBIjANBgkqhkiG9w0BAQEFAAOCAQ8AMIIBCgKCAQEAxuyScR/BzV+kuXqWAHtE
+9xiPCWURUYnsio9MOrf2Xe01mBngP7qPcF13+5nrfT3EnuxOn5rSCYwjOndlS+c
KzOw6GZXJD/ZqeojnbXxxsxlftAQHHEke1WCtga5ZEFxOauTeB5nTV/IbjMAl2Xc
M4PaudpFFH/6j/E3gongDmt0hWdpMLbaCcd3i1vMTEsaHZooNoAbJ/dIAHR/dDNM
pScZAZoy0LL3Afhn5Hiv71trfbfnnboVSdhnCoMmisl6/sK55zR7VM8hWDTTowl3
ultUtiz4emTfXDCb2RptOgoydBA+mu9z6O4eVF8S5dVr/S834SK6dD2fWHNnT0dc
JwIDAQAB
-----END PUBLIC KEY-----"
PINNED_RELEASE_PUBLIC_KEY_NEXT="-----BEGIN PUBLIC KEY-----
MIIBIjANBgkqhkiG9w0BAQEFAAOCAQ8AMIIBCgKCAQEAwc0JnO8ZVa5ZXk33G/ws
E0M+njW09r4wKt5P/vYHAhd0gCn/WlDtYSJI19rNw/BYufQSzhbS7GCXrZ6Km8je
uErYy/nFRab0sybTFGegoZRjO9cpzkztKzXTqUZdVV798z+5gah70XQCfw/KK+nw
1q+MxOJ4CxlhJGOshQmfy/FDHkJfnWk4wmMUDO40686IquoyRKClzMeJILpBHwXT
/7fZGo47UdMD4WNIDDKsSaNrPYYOqcUjyryPyw016kyYEEOogNwB90ItfUy0jKdL
QvnuL8ASGvOn3tTig73gS+sN84Ks/cG/viwMMAuTXTadUNkzFOzH1qzWZNtXGppP
jQIDAQAB
-----END PUBLIC KEY-----"
# Keep each slot to the single assignment above: `cargo xtask verify-pinned-keys`
# compares exactly that assignment with docs/keys/ and requires this readonly
# line, which makes any later write fail instead of silently replacing the
# trust root.
readonly PINNED_RELEASE_PUBLIC_KEY_CURRENT PINNED_RELEASE_PUBLIC_KEY_NEXT

has_pinned_release_keys() {
  [ -n "${PINNED_RELEASE_PUBLIC_KEY_CURRENT}" ] || [ -n "${PINNED_RELEASE_PUBLIC_KEY_NEXT}" ]
}

# Where the signing key comes from: path or pem when the user named one, else
# pinned. resolve_public_keys, the pull request channel's key check and the
# signature line all decide from this, so none can disagree with the others.
signing_key_origin() {
  if [ -n "${ROCM_CLI_SIGNING_PUBLIC_KEY_PATH:-}" ]; then
    printf 'path\n'
  elif [ -n "${ROCM_CLI_SIGNING_PUBLIC_KEY_PEM:-}" ]; then
    printf 'pem\n'
  else
    printf 'pinned\n'
  fi
}

# Emit the candidate signing public keys as newline-separated file paths. An
# explicit env-provided key wins (an escape hatch for private mirrors); otherwise
# the pinned production trust roots are used. Requires ${tmp_dir} to exist.
resolve_public_keys() {
  case "$(signing_key_origin)" in
    path)
      printf '%s\n' "${ROCM_CLI_SIGNING_PUBLIC_KEY_PATH}"
      return 0
      ;;
    pem)
      key_path="${tmp_dir}/rocm-cli-signing-public-key.pem"
      printf '%s\n' "${ROCM_CLI_SIGNING_PUBLIC_KEY_PEM}" > "${key_path}"
      printf '%s\n' "${key_path}"
      return 0
      ;;
    *)
      # pinned: the keys below
      ;;
  esac

  pinned_index=0
  for pinned_pem in "${PINNED_RELEASE_PUBLIC_KEY_CURRENT}" "${PINNED_RELEASE_PUBLIC_KEY_NEXT}"; do
    [ -n "${pinned_pem}" ] || continue
    pinned_index=$((pinned_index + 1))
    key_path="${tmp_dir}/rocm-cli-pinned-key-${pinned_index}.pem"
    printf '%s\n' "${pinned_pem}" > "${key_path}"
    printf '%s\n' "${key_path}"
  done
}

# Verify ${signature} over ${archive} against any of the newline-separated public
# key file paths in ${keys}; succeed on the first match, fail if none verify.
verify_signature() {
  archive="$1"
  signature="$2"
  keys="$3"
  need_cmd openssl
  saved_ifs="${IFS}"
  IFS='
'
  for key in ${keys}; do
    IFS="${saved_ifs}"
    [ -n "${key}" ] || continue
    if openssl dgst -sha256 -verify "${key}" -signature "${signature}" "${archive}" >/dev/null 2>&1; then
      return 0
    fi
    IFS='
'
  done
  IFS="${saved_ifs}"
  fail "signature verification failed"
}

installer_config_dir() {
  if [ -n "${ROCM_CLI_CONFIG_DIR:-}" ]; then
    printf '%s\n' "${ROCM_CLI_CONFIG_DIR}"
  else
    [ -n "${HOME:-}" ] || fail "unable to determine the user home directory for rocm-cli config"
    printf '%s\n' "${HOME}/.rocm"
  fi
}

write_minimal_config_if_missing() {
  config_dir="$(installer_config_dir)"
  config_path="${config_dir}/config.json"
  if [ -f "${config_path}" ]; then
    info "config: existing ${config_path}"
    return
  fi

  mkdir -p "${config_dir}"
  config_tmp="${tmp_dir}/config.json"
  # Deliberately no "default_engine": the CLI picks the serving engine from the
  # host GPU (vLLM on Instinct data-center parts, Lemonade elsewhere). Seeding a
  # value here would be treated as an explicit user choice and short-circuit that
  # detection -- which is how every installed Instinct box ended up on Lemonade.
  cat > "${config_tmp}" <<'JSON'
{
  "telemetry": {
    "mode": "local"
  },
  "permissions": {
    "mode": "ask"
  },
  "setup": {
    "completed": false
  }
}
JSON
  install -m 0600 "${config_tmp}" "${config_path}"
  info "config: created ${config_path}"
}

need_cmd tar
need_cmd mkdir
need_cmd mktemp
need_cmd install
need_cmd rm
need_cmd grep
need_cmd sed

shell_name() {
  if [ -n "${ROCM_CLI_SHELL_NAME:-}" ]; then
    printf '%s\n' "${ROCM_CLI_SHELL_NAME}"
    return
  fi

  shell_path="${SHELL:-}"
  if [ -z "${shell_path}" ]; then
    printf '%s\n' "sh"
    return
  fi
  printf '%s\n' "${shell_path##*/}"
}

profile_path_for_shell() {
  if [ -n "${ROCM_CLI_SHELL_PROFILE:-}" ]; then
    printf '%s\n' "${ROCM_CLI_SHELL_PROFILE}"
    return
  fi

  case "$(shell_name)" in
    bash) printf '%s\n' "${HOME}/.bashrc" ;;
    zsh) printf '%s\n' "${HOME}/.zshrc" ;;
    fish) fish_config_path ;;
    ksh) printf '%s\n' "${HOME}/.kshrc" ;;
    *) printf '%s\n' "${HOME}/.profile" ;;
  esac
}

path_expr_for_profile() {
  path="$1"
  case "${path}" in
    "${HOME}")
      # Emit the literal string $HOME so the user's shell expands it later.
      # shellcheck disable=SC2016
      printf '%s\n' '$HOME'
      ;;
    "${HOME}"/*)
      printf '%s\n' "\$HOME/${path#"${HOME}"/}"
      ;;
    *)
      printf '%s\n' "${path}"
      ;;
  esac
}

escape_for_double_quotes() {
  printf '%s' "$1" | sed 's/\\/\\\\/g; s/"/\\"/g'
}

profile_has_path_entry() {
  profile="$1"
  path_expr="$2"
  [ -f "${profile}" ] || return 1
  grep -F "# >>> rocm-cli path >>>" "${profile}" >/dev/null 2>&1 && return 0
  grep -F "${path_expr}" "${profile}" >/dev/null 2>&1 && return 0
  grep -F "${INSTALL_DIR}" "${profile}" >/dev/null 2>&1 && return 0
  return 1
}

append_path_snippet() {
  profile="$1"
  shell_kind="$2"
  path_expr="$3"
  escaped_path_expr="$(escape_for_double_quotes "${path_expr}")"

  # A profile that cannot be created leaves nothing for the `cat >>` below to
  # append to, and that write returns non-zero before "updated" is printed, so
  # the caller reports that the folder is not saved instead of claiming it is.
  profile_dir="${profile%/*}"
  if [ "${profile_dir}" != "${profile}" ]; then
    mkdir -p "${profile_dir}" 2>/dev/null || true
  fi
  [ -f "${profile}" ] || { : > "${profile}"; } 2>/dev/null || true

  if profile_has_path_entry "${profile}" "${path_expr}"; then
    printf '%s\n' "unchanged:${profile}"
    return 0
  fi

  case "${shell_kind}" in
    fish)
      cat >> "${profile}" <<EOF || return 1

# >>> rocm-cli path >>>
if not contains -- "${escaped_path_expr}" \$PATH
    set -gx PATH "${escaped_path_expr}" \$PATH
end
# <<< rocm-cli path <<<
EOF
      ;;
    *)
      cat >> "${profile}" <<EOF || return 1

# >>> rocm-cli path >>>
case ":\$PATH:" in
  *:"${escaped_path_expr}":*) ;;
  *) export PATH="${escaped_path_expr}:\$PATH" ;;
esac
# <<< rocm-cli path <<<
EOF
      ;;
  esac

  printf '%s\n' "updated:${profile}"
}

# Whether profile $1 holds the installer's marked block for path expression $2,
# spelled the way append_path_snippet writes it, and closed by its end marker,
# as `rocm uninstall` requires before it removes one. A block for another
# folder, or a PATH line outside the markers, does not count.
profile_has_own_block() {
  [ -f "$1" ] || return 1
  escaped="$(escape_for_double_quotes "$2")"
  # Passed through the environment: awk -v would undo the escaping above.
  ROCM_CLI_BLOCK_QUOTED="\"${escaped}\"" ROCM_CLI_BLOCK_LISTED="\"${escaped}:" awk '
    { sub(/[ \t\r]+$/, "") }
    $0 == "# >>> rocm-cli path >>>" { inside = 1; hit = 0; next }
    $0 == "# <<< rocm-cli path <<<" { if (inside && hit) found = 1; inside = 0; next }
    inside && (index($0, ENVIRON["ROCM_CLI_BLOCK_QUOTED"]) || index($0, ENVIRON["ROCM_CLI_BLOCK_LISTED"])) { hit = 1 }
    END { exit found ? 0 : 1 }
  ' "$1"
}

path_edit_record_path() {
  printf '%s\n' "${INSTALL_DIR}/.rocm-cli-path-edit"
}

# Set when this run added a line to the record, so that the closing output
# names the record only for edits this run made, never for a file an earlier
# run left behind.
PATH_EDIT_RECORDED=0

# Add one line to the record of the PATH change this installer made, unless it
# is already there.
record_path_edit() {
  record="$(path_edit_record_path)"
  if [ -f "${record}" ] && grep -qxF "$1" "${record}"; then
    return 0
  fi
  printf '%s\n' "$1" >> "${record}"
  PATH_EDIT_RECORDED=1
}

# The folder fish reads its config from: $XDG_CONFIG_HOME/fish when that is
# set to an absolute path, else ~/.config/fish. fish would also take a relative
# XDG_CONFIG_HOME, but against its own working directory, so it names a
# different folder from each directory; the installer does not follow that.
fish_config_dir() {
  case "${XDG_CONFIG_HOME:-}" in
    /*) printf '%s\n' "${XDG_CONFIG_HOME}/fish" ;;
    *) printf '%s\n' "${HOME}/.config/fish" ;;
  esac
}

fish_config_path() {
  printf '%s\n' "$(fish_config_dir)/config.fish"
}

# Whether fish is set up on this machine, whatever the login shell is: the
# binary is on PATH, or the user already has a fish config directory. A bash
# login shell is common even for people who run fish interactively.
fish_is_installed() {
  command -v fish >/dev/null 2>&1 && return 0
  [ -d "$(fish_config_dir)" ] && return 0
  return 1
}

# Append the fish PATH block to fish's config.fish and record it so
# `rocm uninstall` can take it out again. The caller skips this when that file
# is the profile the login-shell step just wrote.
configure_fish_path() {
  fish_profile="$(fish_config_path)"
  fish_expr="$1"
  fish_result="$(append_path_snippet "${fish_profile}" fish "${fish_expr}")" || true
  if profile_has_own_block "${fish_profile}" "${fish_expr}"; then
    record_path_edit "profile ${fish_profile}"
    record_path_edit "path-expr ${fish_expr}"
  fi
  case "${fish_result}" in
    updated:*)
      ok "fish shell profile updated:"
      info "profile: ${fish_result#updated:}"
      ;;
    unchanged:*)
      info "fish shell profile already configured:"
      info "profile: ${fish_result#unchanged:}"
      ;;
    *)
      info "note: ${INSTALL_DIR} is not saved in your fish config"
      ;;
  esac
}

# The first line of the fish completion script this installer writes, followed
# by the install folder. `rocm uninstall` removes the script only when it still
# starts with this line naming its own folder, so a script the user wrote, or
# one another install folder wrote over this one, stays. Keep it in step with
# FISH_COMPLETIONS_MARKER in apps/rocm/src/uninstall.rs.
FISH_COMPLETIONS_MARKER='# rocm-cli fish completions for '

# Whether file $1 is a regular file this installer (any install folder) wrote:
# not a link, and starting with the marker line.
is_installer_completions() {
  [ -f "$1" ] && [ ! -L "$1" ] || return 1
  first_line=""
  IFS= read -r first_line < "$1" || [ -n "${first_line}" ] || return 1
  case "${first_line}" in
    "${FISH_COMPLETIONS_MARKER}"?*) return 0 ;;
    *) return 1 ;;
  esac
}

# Install fish completions from the binary that was just placed, so they match
# it, and record the file so `rocm uninstall` removes it with the binary. Best
# effort: a binary that cannot print them leaves the install intact. The binary
# reads nothing from stdin, which under `curl | sh` is the rest of this script.
#
# rocm.fish is one fixed path, so a file or link that is already there and did
# not come from this installer is the user's: it is left alone, never written
# through, and not recorded, so `rocm uninstall` leaves it too.
install_fish_completions() {
  completions_dir="$(fish_config_dir)/completions"
  completions_path="${completions_dir}/rocm.fish"
  completions_tmp="${tmp_dir}/rocm.fish"
  completions_marked="${tmp_dir}/rocm.fish.marked"
  if { [ -e "${completions_path}" ] || [ -L "${completions_path}" ]; } \
    && ! is_installer_completions "${completions_path}"; then
    info "note: fish completions not installed: ${completions_path} already exists and was not written by this installer"
    info "it is left as it is; remove it and run the installer again to replace it"
    return 0
  fi
  if "${INSTALL_DIR}/rocm" completions fish < /dev/null > "${completions_tmp}" \
    && [ -s "${completions_tmp}" ] \
    && { printf '%s%s\n' "${FISH_COMPLETIONS_MARKER}" "${INSTALL_DIR}" \
      && cat "${completions_tmp}"; } > "${completions_marked}" \
    && mkdir -p "${completions_dir}" \
    && install -m 0644 "${completions_marked}" "${completions_path}"; then
    record_path_edit "completions ${completions_path}"
    ok "fish completions installed:"
    info "${completions_path}"
  else
    info "note: could not install fish completions"
    info "to try again, run the installer again, or run:"
    info "mkdir -p '${completions_dir}'"
    info "'${INSTALL_DIR}/rocm' completions fish > '${completions_path}'"
    info "(a file written that way has no installer marker, so rocm uninstall leaves it)"
  fi
}

# Whether directory $2 is an entry of the colon-separated path list $1.
path_list_has_dir() {
  case ":$1:" in
    *:"$2":*) return 0 ;;
    *) return 1 ;;
  esac
}

ensure_installer_process_path() {
  if ! path_list_has_dir "${PATH}" "${INSTALL_DIR}"; then
    export PATH="${INSTALL_DIR}:${PATH}"
  fi
  return 0
}

# Whether the installer offers plain `rocm` in its closing output: shell
# profile updating is on, and either the running shell already runs the
# installed binary when asked for `rocm` or the login profile holds or mentions
# the install directory (a plain text match, see profile_has_path_entry). With
# profile updating off the full path is offered even where `rocm` already
# resolves, as before.
# Arguments: $1 is 1 when profile updating is on, $2 is 1 when `rocm` resolved
# to the installed binary on the PATH the installer started with, $3 is 1 when
# the login profile holds or mentions the install directory.
rocm_runs_by_name() {
  [ "$1" = "1" ] && { [ "$2" = "1" ] || [ "$3" = "1" ]; }
}

# The closing next-step line(s), from the same three values as
# rocm_runs_by_name, so the advice cannot disagree with whether plain `rocm`
# is offered: a new terminal is advised only when the running shell did not
# already run the installed `rocm` but the login profile holds or mentions the
# install directory (which it puts first on PATH).
next_step_hint() {
  if ! rocm_runs_by_name "$1" "$2" "$3"; then
    printf 'Run: %s/rocm examine\n' "${INSTALL_DIR}"
  elif [ "$2" = "1" ]; then
    printf '%s\n%s\n' \
      "No restart needed: rocm is already on your PATH." \
      "Run: rocm examine"
  else
    printf 'Open a new terminal, then run: rocm examine\n'
  fi
}

print_completion_banner() {
  cmd="$1"
  next_hint="$2"
  # The box-drawing art is only for an interactive terminal on a UTF-8 locale;
  # piped, logged, or non-UTF-8 output gets the plain "Get started" block only.
  if [ -t 1 ]; then
    case "${LC_ALL:-${LC_CTYPE:-${LANG:-}}}" in
      *[Uu][Tt][Ff]-8* | *[Uu][Tt][Ff]8*)
        printf '%s' "${C_STEP}"
        cat <<'ROCM_CLI_BANNER'
 ██████╗  ██████╗  ██████╗███╗   ███╗     ██████╗██╗     ██╗
 ██╔══██╗██╔═══██╗██╔════╝████╗ ████║    ██╔════╝██║     ██║
 ██████╔╝██║   ██║██║     ██╔████╔██║    ██║     ██║     ██║
 ██╔══██╗██║   ██║██║     ██║╚██╔╝██║    ██║     ██║     ██║
 ██║  ██║╚██████╔╝╚██████╗██║ ╚═╝ ██║    ╚██████╗███████╗██║
 ╚═╝  ╚═╝ ╚═════╝  ╚═════╝╚═╝     ╚═╝     ╚═════╝╚══════╝╚═╝

        Local AI on AMD GPUs — one binary, zero setup
ROCM_CLI_BANNER
        printf '%s\n' "${C_RESET}"
        ;;
      *) ;;
    esac
  fi
  echo "Get started:"
  printf '  %-20s # %s\n' "${cmd} install sdk" "set up a managed ROCm runtime"
  printf '  %-20s # %s\n' "${cmd} serve qwen" "serve a small built-in assistant model"
  printf '  %-20s # %s\n' "${cmd}" "open the launcher"
  echo
  echo "${next_hint}"
}

# Which machine the artifact is *for*. Normally this machine, but the target can
# be named explicitly so an artifact can be fetched here on behalf of a different
# one -- see ROCM_CLI_DOWNLOAD_ONLY below. Detection is the only thing that
# changes; naming a target does not relax any verification.
os="${ROCM_CLI_TARGET_OS:-$(uname -s)}"
arch="${ROCM_CLI_TARGET_ARCH:-$(uname -m)}"

case "${os}" in
  Linux|linux) platform_os="linux" ;;
  *)
    fail "unsupported OS: ${os} (installer currently supports Linux x86_64 only)"
    ;;
esac

case "${arch}" in
  x86_64|amd64) platform_arch="amd64" ;;
  *)
    fail "unsupported architecture: ${arch} (installer currently supports Linux x86_64 only)"
    ;;
esac

# Fetch and verify an artifact, then stop without installing it. Used to obtain a
# build for a machine that cannot reach the release host itself: this machine
# downloads it, verifies it, and hands the verified files over for delivery.
#
# The artifact is emitted with its checksum and signature sidecars so that
# whatever installs it later can repeat every check performed here. Nothing is
# skipped on either side -- this splits the trust chain across two machines, it
# does not shorten it.
DOWNLOAD_DIR="${ROCM_CLI_DOWNLOAD_DIR:-.}"

# Install from an artifact already on disk instead of downloading one. The
# receiving half of the split above. Its .sha256 sidecar is required, not
# optional: an artifact that arrived over the network is exactly the one whose
# integrity still has to be proven.
LOCAL_ARCHIVE="${ROCM_CLI_ARCHIVE:-}"
if [ -n "${LOCAL_ARCHIVE}" ] && [ "${DOWNLOAD_ONLY}" -eq 1 ]; then
  fail "ROCM_CLI_ARCHIVE and ROCM_CLI_DOWNLOAD_ONLY are mutually exclusive"
fi

# `pr-<number>` installs the bundle CI built for that pull request, which is a
# workflow artifact rather than a release asset: see fetch_pr_bundle below.
PR_NUMBER=""
case "${CHANNEL}" in
  pr-*)
    PR_NUMBER="${CHANNEL#pr-}"
    case "${PR_NUMBER}" in
      ''|*[!0-9]*) fail "invalid channel: ${CHANNEL} (a pull request channel is pr-<number>, for example pr-1234)" ;;
      *) ;;
    esac
    [ -z "${LOCAL_ARCHIVE}" ] || fail "ROCM_CLI_ARCHIVE cannot be combined with the ${CHANNEL} channel"
    [ -z "${ROCM_CLI_DOWNLOAD_BASE:-}" ] || fail "ROCM_CLI_DOWNLOAD_BASE cannot be combined with the ${CHANNEL} channel: the build comes from CI, not from release assets"
    # An unsigned bundle exported for another machine could not be installed
    # there: ROCM_CLI_ARCHIVE refuses this channel, and the release channels
    # demand a signature it does not have.
    [ "${DOWNLOAD_ONLY}" -eq 0 ] || fail "ROCM_CLI_DOWNLOAD_ONLY cannot be combined with the ${CHANNEL} channel: a pull request build is unsigned, so it cannot be installed from a download"
    ;;
  *) ;;
esac

case "${CHANNEL}" in
  pr-*)
    asset_base="rocm-cli-pr-${platform_os}-${platform_arch}.tar.gz"
    release_path=""
    ;;
  nightly)
    asset_base="rocm-cli-nightly-${platform_os}-${platform_arch}.tar.gz"
    release_path="releases/download/nightly"
    ;;
  release)
    asset_base="rocm-cli-${platform_os}-${platform_arch}.tar.gz"
    release_path="releases/latest/download"
    ;;
  *)
    asset_base="rocm-cli-${platform_os}-${platform_arch}.tar.gz"
    release_path="releases/download/${CHANNEL}"
    ;;
esac

download_base="${ROCM_CLI_DOWNLOAD_BASE:-https://github.com/${REPO}/${release_path}}"
archive_url="${download_base}/${asset_base}"
sha_url="${archive_url}.sha256"
sig_url="${archive_url}.sig"

tmp_dir="$(mktemp -d)"
cleanup() {
  rm -rf "${tmp_dir}"
}
trap cleanup EXIT INT TERM

manifest_path="${INSTALL_DIR}/.rocm-cli-manifest"

archive_path="${tmp_dir}/${asset_base}"
sha_path="${archive_path}.sha256"
sig_path="${archive_path}.sig"

# Resolve pull request ${PR_NUMBER} to the CI artifact built from its current
# head, download it, and point LOCAL_ARCHIVE at the bundle inside, so the checks
# and the install below run exactly as they do for any archive on disk.
#
# Artifacts are not public downloads, so this needs the GitHub CLI signed in
# (or GH_TOKEN set). The newest CI run for the head commit that still has its
# artifact wins. A run whose later jobs failed still uploads one, so the run's
# result is printed rather than required. gh reads nothing from stdin, which
# under `curl | sh` is the rest of this script.
fetch_pr_bundle() {
  need_cmd gh
  pr_artifact="rocm-cli-pr-${platform_os}-${platform_arch}"
  pr_head="$(gh pr view "${PR_NUMBER}" -R "${REPO}" --json headRefOid --jq .headRefOid < /dev/null)" \
    || fail "could not look up pull request #${PR_NUMBER} in ${REPO} (is gh signed in? try: gh auth login)"
  [ -n "${pr_head}" ] || fail "pull request #${PR_NUMBER} has no head commit"
  pr_short="$(printf '%.7s' "${pr_head}")"
  pr_runs="$(gh api "repos/${REPO}/actions/runs?head_sha=${pr_head}&event=pull_request&per_page=100" \
    --jq '.workflow_runs[] | select(.path == ".github/workflows/ci.yml") | "\(.id) \(.status) \(.conclusion // "-")"' < /dev/null)" \
    || fail "could not list CI runs for pull request #${PR_NUMBER}"
  [ -n "${pr_runs}" ] || fail "no CI run found for pull request #${PR_NUMBER} at ${pr_short}; CI may not have started (a first-time contributor's run waits for approval)"
  pr_run=""
  pr_run_state=""
  while read -r run_id run_status run_conclusion; do
    [ -n "${run_id}" ] || continue
    live="$(gh api "repos/${REPO}/actions/runs/${run_id}/artifacts?name=${pr_artifact}" \
      --jq '[.artifacts[] | select(.expired | not)] | length' < /dev/null)" || {
      live=0
      info "note: could not list the artifacts of CI run ${run_id}; trying the next run"
    }
    if [ "${live:-0}" -gt 0 ]; then
      pr_run="${run_id}"
      pr_run_state="${run_status}/${run_conclusion}"
      break
    fi
  done <<EOF_RUNS
${pr_runs}
EOF_RUNS
  [ -n "${pr_run}" ] || fail "no downloadable ${pr_artifact} build for pull request #${PR_NUMBER} at ${pr_short}; builds are kept for 7 days and only made for changes that touch code, so push a commit or re-run CI"
  info "pull request: #${PR_NUMBER} at ${pr_short}"
  info "CI run: ${pr_run} (${pr_run_state})"
  info "note: this is an unreviewed, unsigned build of the pull request; only its checksum is verified"
  pr_dir="${tmp_dir}/pr-artifact"
  mkdir -p "${pr_dir}"
  gh run download "${pr_run}" -R "${REPO}" -n "${pr_artifact}" -D "${pr_dir}" < /dev/null \
    || fail "failed to download the ${pr_artifact} artifact from run ${pr_run}"
  LOCAL_ARCHIVE="${pr_dir}/${asset_base}"
}

step "rocm-cli installer"
info "repo: ${REPO}"
info "channel: ${CHANNEL}"
info "platform: ${platform_os}-${platform_arch}"
if [ -n "${PR_NUMBER}" ]; then
  info "install_dir: ${INSTALL_DIR}"
  fetch_pr_bundle
  info "archive: ${LOCAL_ARCHIVE}"
elif [ -n "${LOCAL_ARCHIVE}" ]; then
  info "archive: ${LOCAL_ARCHIVE}"
elif [ "${DOWNLOAD_ONLY}" -eq 1 ]; then
  info "download_only: ${DOWNLOAD_DIR}"
  info "download: ${archive_url}"
else
  info "install_dir: ${INSTALL_DIR}"
  info "download: ${archive_url}"
fi

if [ -n "${LOCAL_ARCHIVE}" ]; then
  [ -f "${LOCAL_ARCHIVE}" ] || fail "archive not found: ${LOCAL_ARCHIVE}"
  [ -f "${LOCAL_ARCHIVE}.sha256" ] || fail "archive checksum not found: ${LOCAL_ARCHIVE}.sha256"
  cp "${LOCAL_ARCHIVE}" "${archive_path}"
  cp "${LOCAL_ARCHIVE}.sha256" "${sha_path}"
  if [ -f "${LOCAL_ARCHIVE}.sig" ]; then
    cp "${LOCAL_ARCHIVE}.sig" "${sig_path}"
  fi
else
  fetch "${archive_url}" "${archive_path}"
  fetch "${sha_url}" "${sha_path}"
fi

expected="$(awk '{print $1}' "${sha_path}" | head -n1)"
[ -n "${expected}" ] || fail "checksum file did not contain a sha256 digest"
actual="$(sha256_file "${archive_path}")"
[ "${expected}" = "${actual}" ] || fail "checksum verification failed"

public_keys="$(resolve_public_keys)"
# CI does not sign pull request bundles, so the pinned release keys do not
# apply to them: a key is used only when one was named explicitly or a
# signature was required, and then the missing .sig fails the install.
if [ -n "${PR_NUMBER}" ] && [ "$(signing_key_origin)" = "pinned" ]; then
  public_keys=""
fi

require_sig="${REQUIRE_SIGNATURE}"
# This floor changes no outcome while a release key is pinned:
# resolve_public_keys then always returns a key, and that alone makes the check
# below verify. If both pinned slots were emptied, has_pinned_release_keys is
# false and the floor does not fire either, so a release install with no key
# supplied would skip verification, unless ROCM_CLI_REQUIRE_SIGNATURE=1, which
# makes it fail for want of a key. The floor is left as it is on purpose: making
# a release install fail when no key resolves is tracked as ROCMAI-960. Use
# ROCM_CLI_SIGNING_PUBLIC_KEY_PATH/PEM to point at an alternate key (e.g. a
# private mirror).
if [ "${CHANNEL}" = "release" ] && has_pinned_release_keys; then
  require_sig=1
fi

if [ "${require_sig}" -eq 1 ] || [ -n "${public_keys}" ]; then
  if [ -z "${public_keys}" ]; then
    # Only a pull request channel gets here with a signature required and no
    # key by design; naming a key would send the user to a second failure,
    # since CI never signs these bundles.
    [ -z "${PR_NUMBER}" ] || fail "a signature cannot be required for the ${CHANNEL} channel: CI does not sign pull request builds"
    fail "signature verification requires ROCM_CLI_SIGNING_PUBLIC_KEY_PATH or ROCM_CLI_SIGNING_PUBLIC_KEY_PEM"
  fi
  if [ -n "${LOCAL_ARCHIVE}" ]; then
    # A locally-supplied archive has no URL to fall back on: the signature had to
    # travel with it. Refusing here is the point -- an artifact delivered out of
    # band is precisely the one whose provenance cannot be assumed.
    if [ -n "${PR_NUMBER}" ]; then
      # The bundle sits in a temporary directory; name the artifact file, not that path.
      [ -f "${sig_path}" ] || fail "required signature sidecar is missing from the pull request artifact: ${asset_base}.sig"
    fi
    [ -f "${sig_path}" ] || fail "required signature sidecar is missing: ${LOCAL_ARCHIVE}.sig"
  else
    fetch "${sig_url}" "${sig_path}" "required signature sidecar is missing or unavailable: ${sig_url}"
  fi
  verify_signature "${archive_path}" "${sig_path}" "${public_keys}"
  if [ "$(signing_key_origin)" = "pinned" ]; then
    signing_key_words="the pinned release key"
  else
    signing_key_words="the key you supplied"
  fi
  if [ -n "${LOCAL_ARCHIVE}" ]; then
    verified_name="${LOCAL_ARCHIVE##*/}"
  else
    verified_name="${asset_base}"
  fi
  ok "signature verified: ${verified_name} against ${signing_key_words}"
fi

# Everything above ran unchanged. Only now, with the artifact proven, is it
# handed over rather than installed.
if [ "${DOWNLOAD_ONLY}" -eq 1 ]; then
  mkdir -p "${DOWNLOAD_DIR}"
  install -m 0644 "${archive_path}" "${DOWNLOAD_DIR}/${asset_base}"
  install -m 0644 "${sha_path}" "${DOWNLOAD_DIR}/${asset_base}.sha256"
  if [ -f "${sig_path}" ]; then
    install -m 0644 "${sig_path}" "${DOWNLOAD_DIR}/${asset_base}.sig"
  fi
  echo "downloaded: ${DOWNLOAD_DIR}/${asset_base}"
  exit 0
fi

extract_dir="${tmp_dir}/extract"
mkdir -p "${extract_dir}"
tar -xzf "${archive_path}" -C "${extract_dir}"

bundle_dir="$(find "${extract_dir}" -mindepth 1 -maxdepth 1 -type d | head -n1)"
[ -n "${bundle_dir}" ] || fail "unable to locate extracted bundle directory"

# First-party engines are built into rocm and run in-process; the standalone
# rocm-engine-* binaries are an external plugin fallback, not shipped here.
[ -f "${bundle_dir}/bin/rocm" ] || fail "bundle did not contain bin/rocm"
[ -f "${bundle_dir}/bin/rocmd" ] || fail "bundle did not contain bin/rocmd"

mkdir -p "${INSTALL_DIR}"
write_minimal_config_if_missing
info "ROCm CLI keeps runtimes, engines, logs and caches in its data and cache folders (default: ~/.rocm); rocm examine --verbose shows them"

# Set physical_dir_result to the symlink-free path of folder $1; fails when it
# cannot be entered. A sentinel after the path keeps command substitution from
# stripping trailing newlines that belong to the folder's own name: without it,
# a folder `bin<newline>` resolves to the same text as `bin`.
physical_dir() {
  physical_dir_result="$(CDPATH='' cd -P -- "$1" 2>/dev/null && pwd -P && printf x)" || return 1
  physical_dir_result="${physical_dir_result%x}"
  # pwd ends its line with one newline of its own, which is not the name's.
  physical_dir_result="${physical_dir_result%"
"}"
}

# True when the install record entry $1 names something inside the install
# folder. The record is a plain file anyone can edit, so the entry is not
# trusted on its text: a `..` component can climb out of the folder, and a
# symlinked folder inside it can lead out. The first is refused by name (as are
# `.` components); an entry naming a real folder, with or without a trailing
# slash, is refused too, as `rm -f` cannot remove it,
# the second by resolving the entry's parent folder and comparing it with the
# resolved install folder. The last component is not followed: removing a
# symlink removes the link, not what it points at. Same intent as
# Test-PathUnder in install.ps1.
manifest_entry_is_inside_install_dir() {
  entry="$1"
  case "${entry}" in
    "${INSTALL_DIR}"/*) ;;
    *) return 1 ;;
  esac
  case "/${entry#"${INSTALL_DIR}"/}/" in
    */../* | */./*) return 1 ;;
    *) ;;
  esac
  if [ -d "${entry}" ] && [ ! -L "${entry}" ]; then
    return 1
  fi
  physical_dir "${entry%/*}" || return 1
  entry_parent="${physical_dir_result}"
  physical_dir "${INSTALL_DIR}" || return 1
  real_install_dir="${physical_dir_result}"
  case "${entry_parent%/}/" in
    "${real_install_dir%/}"/*) return 0 ;;
    *) ;;
  esac
  return 1
}

if [ -f "${manifest_path}" ]; then
  step "removing previous rocm-cli install"
  while IFS= read -r installed_path; do
    [ -n "${installed_path}" ] || continue
    if manifest_entry_is_inside_install_dir "${installed_path}"; then
      rm -f "${installed_path}"
    else
      printf 'warning: skipping manifest entry that is not a file inside install dir: %s\n' "${installed_path}" >&2
    fi
  done < "${manifest_path}"
  rm -f "${manifest_path}"
fi

manifest_tmp="${tmp_dir}/install-manifest"
: > "${manifest_tmp}"
for bin_path in "${bundle_dir}"/bin/*; do
  [ -f "${bin_path}" ] || continue
  bin_name="${bin_path##*/}"
  rm -f "${INSTALL_DIR}/${bin_name}"
  install -m 0755 "${bin_path}" "${INSTALL_DIR}/${bin_name}"
  echo "${INSTALL_DIR}/${bin_name}" >> "${manifest_tmp}"
done
install -m 0644 "${manifest_tmp}" "${manifest_path}"

step "installed:"
while IFS= read -r installed_path; do
  [ -n "${installed_path}" ] || continue
  info "${installed_path}"
done < "${manifest_path}"
info "install manifest: ${manifest_path}"

# Read before ensure_installer_process_path puts the folder on the installer's
# own PATH: whether asking for `rocm` on the PATH the installer inherited from
# the user's shell runs the binary just installed (`-ef` also accepts another
# spelling of the same file, such as a trailing slash or a symlinked folder;
# tests/install-sh/run.sh covers both). This decides whether the closing hint
# asks for a new terminal. Another `rocm` found first, or none, counts as not
# found: a new terminal puts the install directory first on PATH.
# This describes the terminal the installer runs from, not every terminal the
# user will open (a login shell or an ssh session can start with another PATH).
# `-ef` is not in POSIX `test`, but dash and bash have it. A shell without it
# makes the test fail, which counts as not found, so the hint falls back to the
# new-terminal or full-path advice and never claims `rocm` already works.
if found_rocm="$(command -v rocm 2>/dev/null)" && [ -n "${found_rocm}" ] \
  && [ "${found_rocm}" -ef "${INSTALL_DIR}/rocm" ]; then
  rocm_found_at_start=1
else
  rocm_found_at_start=0
fi
# 1 once the login shell's profile was written with the PATH entry, or
# profile_has_path_entry found its marker or the install directory in it. That
# is a plain text match: a commented-out line, a block for another folder, or a
# longer path that starts with this one counts.
profile_holds_path=0

ensure_installer_process_path

case ":${PATH}:" in
  *:"${INSTALL_DIR}":*)
    if [ "${UPDATE_SHELL_PATH}" -eq 1 ]; then
      profile_path="$(profile_path_for_shell)"
      path_expr="$(path_expr_for_profile "${INSTALL_DIR}")"
      profile_result="$(append_path_snippet "${profile_path}" "$(shell_name)" "${path_expr}")" || true
      # Record where the marked block lives, and how it spells this folder, so
      # `rocm uninstall` can take it out again. Only a marked block for this
      # folder is recorded: a PATH line the user wrote themselves, or a block
      # another install wrote for a different folder, is not this install's.
      # Lines are added, not replaced, so a block an earlier install wrote from
      # another shell is still on record.
      if profile_has_own_block "${profile_path}" "${path_expr}"; then
        record_path_edit "profile ${profile_path}"
        record_path_edit "path-expr ${path_expr}"
      fi
      case "${profile_result}" in
        updated:*)
          profile_holds_path=1
          ok "shell profile updated:"
          info "profile: ${profile_result#updated:}"
          info "new terminals can run: rocm"
          ;;
        unchanged:*)
          profile_holds_path=1
          info "shell profile already configured:"
          info "profile: ${profile_result#unchanged:}"
          ;;
        *)
          info "note: ${INSTALL_DIR} is not saved in your shell profile"
          info "rocm is installed here: ${INSTALL_DIR}/rocm"
          ;;
      esac
      # Fish gets its own snippet when it is installed, including when the
      # login shell is bash, zsh, or ksh. Skip the second write when that
      # login shell already targeted config.fish.
      if fish_is_installed; then
        if [ "${profile_path}" != "$(fish_config_path)" ]; then
          configure_fish_path "${path_expr}"
        fi
        install_fish_completions
      fi
    else
      info "shell profile update skipped"
      info "rocm is installed here: ${INSTALL_DIR}/rocm"
    fi
    ;;
  *)
    info "note: rocm is installed but this shell could not update PATH"
    info "run: ${INSTALL_DIR}/rocm examine"
    ;;
esac

# rocm uninstall reads the record to undo the edits above.
if [ "${PATH_EDIT_RECORDED}" -eq 1 ]; then
  info "install record of these edits: $(path_edit_record_path)"
fi

if rocm_runs_by_name "${UPDATE_SHELL_PATH}" "${rocm_found_at_start}" "${profile_holds_path}"; then
  cmd="rocm"
else
  cmd="${INSTALL_DIR}/rocm"
fi
next_hint="$(next_step_hint "${UPDATE_SHELL_PATH}" "${rocm_found_at_start}" "${profile_holds_path}")"
print_completion_banner "${cmd}" "${next_hint}"
