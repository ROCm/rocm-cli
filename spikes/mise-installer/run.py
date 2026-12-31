#!/usr/bin/env python3
# Copyright © Advanced Micro Devices, Inc., or its affiliates.
#
# SPDX-License-Identifier: MIT

"""Trial of mise as the installer under rocm-cli. See README.md beside this file."""

import argparse
import functools
import hashlib
import http.server
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import tarfile
import threading
import time
import urllib.request
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
WINDOWS = os.name == "nt"
MISE_VERSION = "v2026.12.22"
# From SHASUMS256.txt of that release. The Linux build is static (musl).
MISE_ASSETS = {
    False: (
        "linux-x64-musl.tar.xz",
        "ceb589711ccf75c352c1db5794b1721fd92a57f6b9626346aa822a61de363525",
    ),
    True: (
        "windows-x64.zip",
        "a9686bc4b07b2cc3c8e400491ee571ab87936ce71622382e22cc5ff8a0c6afa1",
    ),
}
# The family packages in pylock.lua that serve the GPU this was run on.
GPU_FAMILIES = {"gfx1151": ("-gfx115x",)}
REFUSAL = "refusing to install a stack that could not use it"
NEEDS = "the host lacks"
# Nothing listens here, so every HTTP client that honours a proxy fails.
DEAD_PROXY = "http://127.0.0.1:9"


class Fail(Exception):
    """A claim is false."""


class KnownLimit(Exception):
    """A claim is false because of a limit in mise that its docs describe."""


class NotProven(Exception):
    """A claim could not be tested here."""


def check(condition, message):
    if not condition:
        raise Fail(message)


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def tree_digest(root, skip=None):
    """Every path below `root` with its content, so any change shows."""
    digest = hashlib.sha256(b"present" if Path(root).exists() else b"absent")
    for path in sorted(Path(root).rglob("*")):
        if skip and (path == skip or skip in path.parents):
            continue
        digest.update(str(path.relative_to(root)).encode())
        if path.is_symlink():
            digest.update(os.readlink(path).encode())
        elif path.is_file():
            digest.update(path.read_bytes())
    return digest.hexdigest()


def fetch_mise(downloads, root):
    suffix, expected = MISE_ASSETS[WINDOWS]
    name = f"mise-{MISE_VERSION}-{suffix}"
    archive = downloads / name
    if not archive.exists():
        downloads.mkdir(parents=True, exist_ok=True)
        url = f"https://github.com/jdx/mise/releases/download/{MISE_VERSION}/{name}"
        print(f"Downloading {url}")
        with urllib.request.urlopen(url, timeout=300) as response:
            archive.write_bytes(response.read())
    if sha256(archive) != expected:
        raise SystemExit(f"{archive} does not match the pinned SHA-256")
    target = root / "mise-unpacked"
    if WINDOWS:
        with zipfile.ZipFile(archive) as bundle:
            bundle.extractall(target)
    else:
        with tarfile.open(archive) as bundle:
            bundle.extractall(target, filter="data")
    return target / "mise" / "bin" / ("mise.exe" if WINDOWS else "mise")


class Sandbox:
    """One private mise: its own config, data, cache and state."""

    def __init__(self, root, mise, base_env=None, local_locks=False, unprotected=()):
        """`unprotected` names settings to leave out or let through, for controls."""
        self.root = Path(root)
        self.mise = mise
        self.app = self.root / "app"
        self.replacements = {}
        for name in ("app", "config", "system", "data", "cache", "state", "tmp"):
            (self.root / name).mkdir(parents=True, exist_ok=True)
        # What a caller has to drop: settings meant for the user's own mise or uv.
        # mise obeys the MISE_* ones, and UV_NO_VERIFY_HASHES turns off uv's checks.
        inherited = {
            key: value
            for key, value in (base_env or os.environ).items()
            if key in unprotected
            or (
                not key.upper().startswith(
                    ("MISE_", "__MISE", "UV_", "PYTHON", "PITCHFORK_")
                )
                and key.upper() not in ("VIRTUAL_ENV", "ROCM_GFX_TARGET")
            )
        }
        private = {
            "MISE_CONFIG_DIR": str(self.root / "config"),
            "MISE_SYSTEM_CONFIG_DIR": str(self.root / "system"),
            "MISE_SYSTEM_DATA_DIR": str(self.root / "system"),
            "MISE_DATA_DIR": str(self.root / "data"),
            "MISE_CACHE_DIR": str(self.root / "cache"),
            "MISE_STATE_DIR": str(self.root / "state"),
            "MISE_TRUSTED_CONFIG_PATHS": str(self.app),
            "MISE_CEILING_PATHS": str(self.root),
            "MISE_SELF_UPDATE_AVAILABLE": "false",
            "MISE_YES": "1",
            # Otherwise `mise exec` installs a missing tool, which hides that it is gone.
            "MISE_EXEC_AUTO_INSTALL": "false",
            "UV_CACHE_DIR": str(self.root / "cache" / "uv"),
            "UV_PYTHON_INSTALL_DIR": str(self.root / "data" / "uv-python"),
            # Networks that inspect TLS add their own certificate to the system.
            "UV_SYSTEM_CERTS": "1",
            # No launchers in the user's directories and no Windows registry entries.
            "UV_PYTHON_INSTALL_BIN": "0",
            "UV_PYTHON_INSTALL_REGISTRY": "0",
            "MISE_TMP_DIR": str(self.root / "tmp"),
            "TMPDIR": str(self.root / "tmp"),
            "TEMP": str(self.root / "tmp"),
            "TMP": str(self.root / "tmp"),
            # pitchfork, which mise runs for containers, has its own directories.
            "PITCHFORK_CONFIG_DIR": str(self.root / "config" / "pitchfork"),
            "PITCHFORK_STATE_DIR": str(self.root / "state" / "pf"),
        }
        self.env = inherited | {
            key: value for key, value in private.items() if key not in unprotected
        }
        if local_locks:
            self.serve_local_locks()
        for name in ("demo-app", "demo-bundled", "rocm-sdk"):
            self.link_plugin(name)

    def link_plugin(self, name):
        target = self.root / "plugins" / name
        shutil.rmtree(target, ignore_errors=True)
        shutil.copytree(HERE / "plugins" / "shared", target)
        shutil.copytree(HERE / "plugins" / name, target, dirs_exist_ok=True)
        if name == "demo-bundled":
            shutil.copytree(HERE / "locks", target / "locks")
        self.run("plugins", "link", "--force", name, str(target))
        return target

    def serve(self, directory):
        handler = functools.partial(QuietHandler, directory=str(directory))
        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        return f"http://127.0.0.1:{server.server_port}"

    def replace_url(self, source, target):
        self.replacements[source] = target
        self.env["MISE_URL_REPLACEMENTS"] = json.dumps(self.replacements)

    def serve_local_locks(self):
        """Stand in for GitHub until the commits holding the locks are pushed."""
        served = self.serve(HERE / "locks")
        for plugin in ("demo-app", "rocm-sdk"):
            self.replace_url(locks_url(plugin), served)

    def use(self, catalog):
        for name in ("mise.toml", "mise.lock"):
            shutil.copyfile(HERE / "catalog" / catalog / name, self.app / name)

    def run(self, *args, ok=True, **env):
        return self.call(self.mise, *args, ok=ok, **env)

    def call(self, program, *args, ok=True, timeout=2400, **env):
        line = " ".join([Path(program).stem, *map(str, args)])
        try:
            result = subprocess.run(
                [str(program), *map(str, args)],
                cwd=self.app,
                env=self.env | env,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout,
                check=False,
            )
        except subprocess.TimeoutExpired:
            raise Fail(f"{line} did not end within {timeout} s") from None
        if ok and result.returncode != 0:
            raise Fail(f"{line} failed ({result.returncode}): {result.stdout[-1500:]}")
        return result

    def install(self, ok=True, **env):
        return self.run("install", "--locked", ok=ok, **env)

    def installs(self, tool):
        base = self.root / "data" / "installs" / tool
        # Links such as `latest` point at a version; only real directories count.
        if not base.exists():
            return []
        return sorted(p.name for p in base.iterdir() if p.is_dir() and not is_link(p))

    def demo_version(self, **env):
        output = self.run("exec", "--", "black", "--version", **env).stdout
        match = re.search(r"black, (\S+)", output)
        check(match, f"black printed no version: {output[-400:]}")
        return match.group(1)


class QuietHandler(http.server.SimpleHTTPRequestHandler):
    def log_message(self, *args):
        pass


def is_link(path):
    return path.is_symlink() or (hasattr(path, "is_junction") and path.is_junction())


def locks_url(plugin="demo-app"):
    path = HERE / "plugins" / plugin / "lib" / "releases.lua"
    text = path.read_text(encoding="utf-8")
    return re.search(r'url = "(.*/locks)/', text).group(1)


def blocked_network():
    names = ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY")
    blocked = dict.fromkeys(names, DEAD_PROXY) | {n.lower(): DEAD_PROXY for n in names}
    # An inherited exception would let some hosts through.
    return blocked | {"NO_PROXY": "", "no_proxy": ""}


def missing_from_host(binary):
    """What the loader cannot find for `binary`: libraries, and symbol versions."""
    listed = subprocess.run(
        ["ldd", str(binary)], capture_output=True, text=True, timeout=60, check=False
    )
    text = listed.stdout + listed.stderr
    libraries = re.findall(r"^\s*(\S+) => not found", text, re.MULTILINE)
    versions = re.findall(r"version `(\S+?)' not found", text)
    return sorted(set(libraries)) + sorted(set(versions))


def claim_1(new):
    """#941's lock installs Lemonade unchanged."""
    box = new("c1")
    for name in ("mise.toml", "mise.lock"):
        shutil.copyfile(REPO / "runtimes" / name, box.app / name)
    before = sha256(box.app / "mise.lock")
    box.install()
    check(sha256(box.app / "mise.lock") == before, "the install rewrote mise.lock")
    where = Path(box.run("where", "github:lemonade-sdk/lemonade").stdout.strip())
    name = "lemond.exe" if WINDOWS else "lemond"
    binary = next(where.rglob(name), None)
    check(binary, f"no {name} below {where}")
    output = subprocess.run(
        [str(binary), "--version"],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    text = (output.stdout + output.stderr).strip()
    if output.returncode != 0 and not WINDOWS:
        missing = missing_from_host(binary)
        check(not missing, f"{name} is installed, but {NEEDS} {', '.join(missing)}")
    check(output.returncode == 0, f"{name} --version failed: {text[-500:]}")
    return text


def claim_2(new):
    """A plugin installs a Python app from a pinned lock file."""
    box = new("c2")
    box.use("demo-25.1.0")
    box.install()
    version = box.demo_version()
    check(version == "25.1.0", f"got black {version}")
    # The checks that an install is gone look here, so it has to be the right place.
    check(box.installs("demo-app") == ["25.1.0"], f"found {box.installs('demo-app')}")
    lock = (box.app / "mise.lock").read_text(encoding="utf-8")
    check(lock.count("[tools.demo-app.") == 2, "mise.lock does not pin both OSes")
    return f"black {version}"


def claim_4(new):
    """A GPU the lock does not cover is refused."""
    os_name = "windows" if WINDOWS else "linux"
    name = f"pylock.sdk-rocm10-1-{os_name}.toml"
    same = sha256(HERE / "locks" / name) == sha256(REPO / "runtimes/locks" / name)
    check(same, "the SDK lock here differs from the one in runtimes/locks")
    box = new("c4")
    box.use("rocm-sdk")
    box.run("install", "--locked", "aqua:astral-sh/uv")
    # gfx110x is the name of a package for a family of GPUs, not of a GPU.
    for gpu in ("gfx9999", "gfx110x"):
        result = box.install(ok=False, ROCM_GFX_TARGET=gpu)
        check(result.returncode != 0, f"{gpu} was installed")
        check(REFUSAL in result.stdout, f"no refusal shown: {result.stdout[-800:]}")
        check(not box.installs("rocm-sdk"), "the refused install left files behind")
    unset = box.install(ok=False)
    check(unset.returncode != 0, "a missing GPU was installed")
    check(
        "set ROCM_GFX_TARGET" in unset.stdout, f"no hint shown: {unset.stdout[-800:]}"
    )
    # Control: a covered GPU passes the selection. Offline it then stops where uv
    # looks for Python, which shows the refusals above came from the GPU.
    covered = box.install(ok=False, ROCM_GFX_TARGET="gfx1151", UV_OFFLINE="1")
    check(covered.returncode != 0, "the control installed without a network")
    check("No interpreter found" in covered.stdout, f"control: {covered.stdout[-800:]}")
    return "gfx9999, gfx110x and no GPU refused; gfx1151 passes the selection"


def flip(digest):
    return ("0" if digest[0] != "0" else "1") + digest[1:]


def expect_rejected(box, what, *needles):
    result = box.install(ok=False)
    check(result.returncode != 0, f"{what}: the install succeeded")
    text = result.stdout.lower()
    check(
        any(n in text for n in needles),
        f"{what}: another error: {result.stdout[-900:]}",
    )
    check(
        not box.installs("demo-app"), f"{what}: left {box.installs('demo-app')} behind"
    )
    runs = box.run("exec", "--", "black", "--version", ok=False)
    check(runs.returncode != 0, f"{what}: black still runs")


def claim_5(new):
    """Tampering is caught at each layer."""
    os_name = "windows" if WINDOWS else "linux"
    lock_name = f"pylock.demo-app-25-1-0-{os_name}.toml"
    pinned = sha256_of_release("25.1.0", os_name)
    original = (HERE / "locks" / lock_name).read_bytes()
    check(
        hashlib.sha256(original).hexdigest() == pinned,
        "the checkout changed the lock file",
    )

    control = new("c5-control")
    control.use("demo-25.1.0")
    control.install()
    check(control.demo_version() == "25.1.0", "the control does not run")

    box = new("c5-mise-lock")
    box.use("demo-25.1.0")
    replace_in(box.app / "mise.lock", pinned, flip(pinned))
    expect_rejected(box, "changed hash in mise.lock", "checksum")

    box = new("c5-no-entry")
    box.use("demo-25.1.0")
    lock = box.app / "mise.lock"
    text = lock.read_text(encoding="utf-8")
    entry = text.index('[tools.demo-app."platforms.')
    lock.write_text(text[:entry], encoding="utf-8", newline="\n")
    expect_rejected(box, "no hash in mise.lock", "no lockfile url found")

    # The server sends another file than the one that was pinned.
    box = new("c5-download")
    box.use("demo-25.1.0")
    served = box.root / "served"
    served.mkdir()
    (served / lock_name).write_bytes(original + b"\n# changed\n")
    box.replace_url(locks_url(), box.serve(served))
    expect_rejected(box, "changed download", "checksum")

    # A wheel no longer matches the lock file, which itself passes its check.
    box = new("c5-wheel")
    box.use("demo-25.1.0")
    served = box.root / "served"
    served.mkdir()
    changed = re.sub(
        rb'(\.whl"[^\n]*?sha256 = ")([0-9a-f]{64})',
        lambda m: m[1] + flip(m[2].decode()).encode(),
        original,
    )
    check(changed != original, "no wheel hash found to change")
    (served / lock_name).write_bytes(changed)
    repinned = hashlib.sha256(changed).hexdigest()
    replace_in(box.app / "mise.lock", pinned, repinned)
    replace_in(box.root / "plugins/demo-app/lib/releases.lua", pinned, repinned)
    box.replace_url(locks_url(), box.serve(served))
    expect_rejected(box, "changed wheel hash", "hash mismatch")
    return "mise rejects a changed or missing mise.lock entry and a changed file; uv a wheel"


def sha256_of_release(version, os_name):
    text = (HERE / "plugins/demo-app/lib/releases.lua").read_text(encoding="utf-8")
    block = text[text.index(f'["{version}"]') :]
    block = block[block.index(f"{os_name} = {{") :]
    return re.search(r'sha256 = "([0-9a-f]{64})"', block).group(1)


def replace_in(path, old, new):
    text = path.read_text(encoding="utf-8")
    check(old in text, f"{path.name} does not hold the expected hash")
    path.write_text(text.replace(old, new), encoding="utf-8", newline="\n")


def claim_6(new):
    """Update, rollback and uninstall."""
    box = new("c6")
    box.use("demo-25.1.0")
    box.install()
    check(box.demo_version() == "25.1.0", "v1 does not run")
    box.use("demo-25.9.0")
    box.install()
    check(box.demo_version() == "25.9.0", "v2 does not run after the update")
    box.use("demo-25.1.0")
    box.install(**blocked_network())
    check(
        box.demo_version(**blocked_network()) == "25.1.0", "the rollback does not run"
    )
    box.run("uninstall", "--all", "demo-app")
    check(not box.installs("demo-app"), f"left {box.installs('demo-app')} behind")
    gone = box.run("exec", "--", "black", "--version", ok=False, **blocked_network())
    check(gone.returncode != 0, "black still runs after the uninstall")
    return (
        "25.1.0 -> 25.9.0 -> back to 25.1.0, still on disk (network blocked) -> removed"
    )


def hostile_home(home):
    """A user with their own mise, and settings that would break our install."""
    local = home / "AppData/Local"
    data = local / "mise" if WINDOWS else home / ".local/share/mise"
    for path in (home / ".config/mise", data / "shims", local / "Temp"):
        path.mkdir(parents=True)
    (home / ".config/mise/config.toml").write_text(
        '[settings]\ndisable_tools = ["demo-app"]\n', encoding="utf-8"
    )
    (data / "shims/example").write_text("the user's shim\n", encoding="utf-8")
    (home / "mise.toml").write_text('[env]\nSPIKE_LEAK = "1"\n', encoding="utf-8")
    env = {k: v for k, v in os.environ.items() if not k.startswith("XDG_")}
    env |= {
        "HOME": str(home),
        "USERPROFILE": str(home),
        "MISE_DISABLE_TOOLS": "demo-app",
    }
    if WINDOWS:
        # mise asks Windows for the home directory, whatever USERPROFILE says. These
        # are the variables it reads instead.
        env |= {"XDG_CONFIG_HOME": str(home / ".config")}
        env |= {"XDG_STATE_HOME": str(home / ".local/state")}
        env |= {"LOCALAPPDATA": str(local), "APPDATA": str(home / "AppData/Roaming")}
        env |= {"TEMP": str(local / "Temp"), "TMP": str(local / "Temp")}
    return env


def real_user_directories():
    """Where this machine's own mise would keep its files."""
    home = Path.home()
    if WINDOWS:
        local, temp = Path(os.environ["LOCALAPPDATA"]), Path(os.environ["TEMP"])
        return [home / ".config/mise", local / "mise", temp / "mise", temp / "mise-tmp"]
    # The data directory can hold gigabytes of tools, so only its shims are read.
    return [home / ".config/mise", home / ".local/share/mise/shims"]


def claim_7(new):
    """The user's own mise and ours do not affect each other."""
    home = new.root / "c7-home"
    env = hostile_home(home)
    before = tree_digest(home)
    real = [tree_digest(p) for p in real_user_directories()]
    # Below the home directory, so the user's own mise.toml is a parent config.
    box = new("c7-home/rocm-private", base_env=env)
    box.use("demo-25.1.0")
    box.install()
    check(box.demo_version() == "25.1.0", "a user setting changed what was installed")
    check(
        "SPIKE_LEAK" not in box.run("env", "--json").stdout, "read the parent mise.toml"
    )
    check(tree_digest(home, skip=box.root) == before, "the user's files changed")
    after = [tree_digest(p) for p in real_user_directories()]
    check(after == real, "files of this machine's own mise changed")

    # Controls: without each protection, the same user breaks the install.
    for number, setting in enumerate(("MISE_DISABLE_TOOLS", "MISE_CONFIG_DIR")):
        home = new.root / f"c7-control-{number}"
        env = hostile_home(home)
        if setting != "MISE_DISABLE_TOOLS":
            del env["MISE_DISABLE_TOOLS"]
        box = new(f"c7-control-{number}/p", base_env=env, unprotected=(setting,))
        box.use("demo-25.1.0")
        # mise succeeds and skips the app. A failed install would prove nothing.
        box.install()
        check(
            box.installs("aqua-astral-sh-uv"),
            f"the {setting} control installed nothing",
        )
        check(
            not box.installs("demo-app"), f"the control for {setting} installed the app"
        )
    home = new.root / "c7-control-parent"
    env = hostile_home(home)
    box = new("c7-control-parent/p", base_env=env, unprotected=("MISE_CEILING_PATHS",))
    box.use("demo-25.1.0")
    leaked = "SPIKE_LEAK" in box.run("env", "--json", ok=False).stdout
    check(leaked, "the control did not read the parent mise.toml")
    return "user files unchanged; each protection is needed: drop MISE_*, own config, ceiling"


def claim_8(new):
    """A reinstall works from cache with the network blocked."""
    box = new("c8")
    box.use("demo-25.1.0")
    cold = box.install(ok=False, **blocked_network())
    check(cold.returncode != 0, "the block does not work: a first install succeeded")
    box.install()
    box.run("uninstall", "--all", "demo-app")
    check(not box.installs("demo-app"), "the uninstall left files behind")
    again = box.install(ok=False, **blocked_network())
    if again.returncode != 0:
        fetch = r"error sending request for url \(\S*/pylock\.demo-app-25-1-0"
        check(re.search(fetch, again.stdout), f"another error: {again.stdout[-900:]}")
        raise KnownLimit(
            "mise downloads a plugin tool's lock file again instead of caching it"
        )
    return "reinstall from cache works"


def claim_12(new):
    """A lock file shipped inside the plugin reinstalls with the network blocked."""
    box = new("c12")
    box.use("demo-bundled")
    cold = box.install(ok=False, **blocked_network())
    check(cold.returncode != 0, "the block does not work: a first install succeeded")
    box.install()
    box.run("uninstall", "--all", "demo-bundled")
    check(not box.installs("demo-bundled"), "the uninstall left files behind")
    # Control: without its cache uv has to download, and the block stops it.
    cache, aside = box.root / "cache/uv", box.root / "uv-aside"
    cache.rename(aside)
    empty = box.install(ok=False, **blocked_network())
    check(empty.returncode != 0, "the block does not stop uv")
    check("Failed to fetch" in empty.stdout, f"another error: {empty.stdout[-900:]}")
    shutil.rmtree(cache, ignore_errors=True)
    aside.rename(cache)
    box.install(**blocked_network())
    check(
        box.demo_version(**blocked_network()) == "25.1.0", "the reinstall does not run"
    )
    box.run("uninstall", "--all", "demo-bundled")
    for lock in (box.root / "plugins/demo-bundled/locks").iterdir():
        lock.write_bytes(lock.read_bytes() + b"\n# changed\n")
    changed = box.install(ok=False)
    check(changed.returncode != 0, "a changed bundled lock file was installed")
    check(
        "checksum" in changed.stdout.lower(), f"another error: {changed.stdout[-900:]}"
    )
    check(not box.installs("demo-bundled"), "the rejected install left files behind")
    return "works offline from cache; a changed bundled lock file is rejected"


def files(root):
    """Each file below `root` with the disk space it uses, by identity: hard links to
    one file are one entry."""

    def stop(error):
        raise error

    # Without the prefix Windows does not find paths longer than 260 characters.
    prefix = "\\\\?\\" if WINDOWS else ""
    found = {}
    for folder, _, names in os.walk(f"{prefix}{root}", onerror=stop):
        for name in names:
            status = os.lstat(os.path.join(folder, name))
            # Windows reports no blocks. NTFS uses 4 KiB ones by default.
            blocks = getattr(status, "st_blocks", None)
            size = -(-status.st_size // 4096) * 4096 if blocks is None else blocks * 512
            found[status.st_dev, status.st_ino] = size
    return found


def free_space(path):
    if hasattr(os, "sync"):
        os.sync()
    return shutil.disk_usage(path).free


def venv_python(venv):
    return venv / ("Scripts/python.exe" if WINDOWS else "bin/python")


def second_environment(box, install, name, python, **env):
    """Install the lock of `install` again, with the network blocked.

    Returns the environment, the bytes it adds, the bytes the first one uses, and a
    description of both with the time."""
    uv = box.run("which", "uv").stdout.strip()
    venv = box.root / name
    sync = ["pip", "sync", "--no-config", "--python", venv_python(venv)]
    if (install / "build-constraints.txt").exists():
        sync += ["--build-constraints", install / "build-constraints.txt"]
    env |= blocked_network()
    before, free = files(box.root), free_space(box.root)
    start = time.perf_counter()
    box.call(
        uv, "venv", "--no-config", "--managed-python", "--python", python, venv, **env
    )
    box.call(uv, *sync, install / "pylock.toml", **env)
    seconds = time.perf_counter() - start
    fell = free - free_space(box.root)
    # Everything new below the root counts, so growth of uv's cache does too.
    after = files(box.root)
    added = sum(size for key, size in after.items() if key not in before)
    first, second = files(install / "venv"), files(venv)
    cache = files(box.root / "cache/uv")
    whole = sum(first.values())
    text = (
        f"{seconds:.1f} s and {added / 1e6:.1f} MB for a second copy of "
        f"{whole / 1e6:.0f} MB (free space fell by {fell / 1e6:.1f} MB); linked to uv's "
        f"cache: {len(first.keys() & cache.keys())} of {len(first)} files in the first, "
        f"{len(second.keys() & cache.keys())} of {len(second)} in the second"
    )
    return venv, added, whole, text


def claim_15(new):
    """A second environment from the same lock shares its files with the first."""
    box = new("c15")
    box.use("demo-25.1.0")
    box.install()
    install = box.root / "data/installs/demo-app/25.1.0"
    # Control: told to copy, uv shares nothing, and the measurement has to show it.
    copy = {"UV_LINK_MODE": "copy"}
    _, added, whole, text = second_environment(box, install, "copied", "3.12", **copy)
    check(added > whole * 0.9, f"the measurement misses a copy: {text}")
    venv, added, whole, text = second_environment(box, install, "second", "3.12")
    check(added < whole * 0.2, f"not shared: {text}")
    output = box.call(venv_python(venv), "-m", "black", "--version").stdout
    check("25.1.0" in output, f"the second environment does not run: {output[-400:]}")
    return text


def use_gpu(box, python=None):
    """Multiply a matrix on the GPU, with the installed Python or with `python`."""
    code = (
        "import json, torch\n"
        "assert torch.cuda.is_available(), 'no GPU visible'\n"
        "a = torch.rand(512, 512); g = a.to('cuda')\n"
        "error = (g @ g).cpu().sub(a @ a).abs().max().item()\n"
        "print('RESULT ' + json.dumps([torch.__version__, torch.cuda.get_device_name(0),"
        " torch.cuda.get_device_properties(0).gcnArchName, error, torch.__file__]))\n"
    )
    script = box.root / "gpu_check.py"
    script.write_text(code, encoding="utf-8")
    if python:
        output = box.call(python, script, timeout=600).stdout
    else:
        output = box.run("exec", "--", "python", script, timeout=600).stdout
    result = re.search(r"RESULT (.*)", output)
    check(result, f"no result: {output[-800:]}")
    version, name, arch, error, module = json.loads(result.group(1))
    check(version.endswith("+rocm10.1.0"), f"torch {version}")
    check(arch.split(":")[0] == os.environ["ROCM_GFX_TARGET"], f"torch sees {arch}")
    check(error < 1e-2, f"the GPU result differs from the CPU one by {error}")
    if python:
        venv = python.parent.parent
        check(venv in Path(module).parents, f"torch comes from {module}")
    return f"torch {version} on {name} ({arch})"


def try_gpu(box, python=None):
    """`use_gpu`, but a failure is returned, so that it does not hide other results."""
    try:
        return use_gpu(box, python), True
    except Fail as reason:
        return f"the GPU check failed: {reason}", False


def claim_3(new):
    """#941's SDK lock gives a PyTorch that uses this GPU."""
    gpu = os.environ.get("ROCM_GFX_TARGET")
    if not gpu:
        raise NotProven("set ROCM_GFX_TARGET to this machine's GPU")
    box = new("c3")
    box.use("rocm-sdk")
    box.install(ROCM_GFX_TARGET=gpu)
    used, works = try_gpu(box)
    python = Path(box.run("which", "python").stdout.strip())
    listed = box.run("exec", "--", "uv", "pip", "list", "--python", str(python)).stdout
    devices = sorted(set(re.findall(r"\S+-device-gfx\S+", listed)))
    wrong = [
        d for d in devices if not d.endswith((f"-{gpu}", *GPU_FAMILIES.get(gpu, ())))
    ]
    text = f"{used}; device packages: {', '.join(devices)}"
    check(works and devices and not wrong, text)
    return text


def claim_16(new):
    """A second ROCm environment shares its files with the first and uses the GPU."""
    install = new.root / "c3/data/installs/rocm-sdk/10.1.0"
    if not (install / "gpu.txt").exists():
        raise NotProven("needs the install of claim 3")
    box = new("c3")
    venv, added, whole, text = second_environment(box, install, "second", "3.14")
    shared = added < whole * 0.1
    used, works = try_gpu(box, venv_python(venv))
    text = f"{'shared' if shared else 'NOT shared'}: {text}; {used}"
    check(shared and works, text)
    return text


def needs_from_host(install):
    """Libraries that neither the installed packages nor this machine has."""
    libraries = [p for p in (install / "venv").rglob("*.so*") if p.is_file()]
    shipped = {p.name for p in libraries}
    # `ldd` fails on some files that are not libraries, so only its lines count.
    listed = subprocess.run(
        ["ldd", *map(str, libraries)],
        capture_output=True,
        text=True,
        errors="replace",
        timeout=600,
        check=False,
    ).stdout
    missing = set(re.findall(r"^\s*(\S+) => not found", listed, re.MULTILINE))
    return sorted(missing - shipped)


def claim_17(new):
    """Diagnosis for WSL2: is a missing library name all that hides the GPU?"""
    if "microsoft" not in platform.release().lower():
        raise NotProven("needs WSL2")
    install = new.root / "c3/data/installs/rocm-sdk/10.1.0"
    if not (install / "gpu.txt").exists():
        raise NotProven("needs the install of claim 3")
    box = new("c3")
    lines = [f"libraries missing here: {', '.join(needs_from_host(install)) or 'none'}"]
    broken = False
    for venv in (install / "venv", box.root / "second"):
        python = venv_python(venv)
        if not python.exists():
            lines.append(f"{venv.name} was not created, so it was not tested")
            broken = True
            continue
        shipped = sorted(venv.rglob("librocdxg.so*"))
        check(shipped, f"no librocdxg below {venv}")
        lines.append(f"{venv.name} ships {', '.join(p.name for p in shipped)}")
        # The loader's own record of what it looks for, before any change.
        plain = box.call(
            python,
            box.root / "gpu_check.py",
            ok=False,
            timeout=600,
            LD_DEBUG="libs",
            LD_DEBUG_OUTPUT=str(box.root / "loader"),
        )
        for log in box.root.glob("loader.*"):
            for line in log.read_text(encoding="utf-8", errors="replace").splitlines():
                if re.search("rocdxg|dxcore", line):
                    print(f"    loader: {line.strip()}", flush=True)
            log.unlink()
        if plain.returncode == 0:
            lines.append("it uses the GPU without a change")
            continue
        ending = plain.stdout.strip()[-200:]
        lines.append(f"unchanged it exits with {plain.returncode}: {ending}")
        link = shipped[0].with_name("librocdxg.so")
        if link.exists():
            lines.append("librocdxg.so is there, so the cause is another one")
            broken = True
            continue
        link.symlink_to(shipped[0].name)
        try:
            used, works = try_gpu(box, python)
        finally:
            link.unlink()
        lines.append(f"with librocdxg.so linked by hand: {used}")
        broken = broken or not works
    check(not broken, "; ".join(lines))
    return "; ".join(lines)


def claim_13(new):
    """A changed GPU is noticed on an existing install."""
    gpu = os.environ.get("ROCM_GFX_TARGET")
    if not (new.root / "c3/data/installs/rocm-sdk").exists() or not gpu:
        raise NotProven("needs the install of claim 3")
    box = new("c3")
    record = box.root / "data/installs/rocm-sdk/10.1.0/gpu.txt"
    check(
        record.read_text(encoding="utf-8") == gpu, "the install does not record its GPU"
    )
    same = box.install(ROCM_GFX_TARGET=gpu, **blocked_network())
    check("installed 0 tools" in same.stdout, f"reinstalled: {same.stdout[-500:]}")
    unknown = box.install(ok=False, ROCM_GFX_TARGET="gfx9999")
    check(unknown.returncode != 0, "kept the old stack for an unknown GPU")
    check(REFUSAL in unknown.stdout, f"another error: {unknown.stdout[-800:]}")
    # Only this machine's packages are in the cache, so another GPU has to fail
    # here. What matters is that mise tries instead of keeping the old stack.
    other = box.install(ok=False, ROCM_GFX_TARGET="gfx1150", **blocked_network())
    check(other.returncode != 0, "kept the old stack for another GPU")
    check(not record.exists(), "the failed install still counts as one")
    unnamed = box.install(ok=False, **blocked_network())
    check(unnamed.returncode != 0, "a broken install passes when no GPU is named")
    box.install(ROCM_GFX_TARGET=gpu, **blocked_network())
    check(record.read_text(encoding="utf-8") == gpu, "did not return to this GPU")
    return f"gfx9999 refused, gfx1150 not mistaken for {gpu}, {gpu} restored from cache"


def claim_14(new):
    """The source-only `rocm` package is built with the locked build tool."""
    gpu = os.environ.get("ROCM_GFX_TARGET")
    install = new.root / "c3/data/installs/rocm-sdk/10.1.0"
    if not (install / "gpu.txt").exists() or not gpu:
        raise NotProven("needs the install of claim 3")
    box = new("c3")
    good = (install / "build-constraints.txt").read_text(encoding="utf-8")
    text = (install / "pylock.toml").read_text(encoding="utf-8")

    # uv checks the pins: `rocm` alone, with a hash that is wrong, does not build.
    # In the whole lock uv shares one setuptools, checked against the lock itself.
    header, *blocks = text.split("\n[[packages]]\n")
    rocm = next(b for b in blocks if b.startswith('name = "rocm"\n'))
    check("\nwheels = " not in rocm, "rocm has a wheel now, so nothing is built")
    alone = f"{header}\n[[packages]]\n{rocm}"
    (box.app / "pylock.toml").write_text(alone, encoding="utf-8")
    bad = re.sub("sha256:([0-9a-f]{64})", lambda m: "sha256:" + flip(m[1]), good)
    box.run("exec", "--", "uv", "venv", "--no-config", "--python", "3.14", "alone")
    sync = ("exec", "--", "uv", "pip", "sync", "--no-config", "--no-cache", "--python")
    sync += ("alone", "pylock.toml", "--build-constraints", "pins.txt")
    (box.app / "pins.txt").write_text(bad, encoding="utf-8")
    refused = box.run(*sync, ok=False)
    check(refused.returncode != 0, "uv built with a tool that does not match its hash")
    check("Hash mismatch for `setuptools" in refused.stdout, refused.stdout[-900:])
    (box.app / "pins.txt").write_text(good, encoding="utf-8")
    box.run(*sync)

    # The plugin passes the pins: one that cannot be met stops its install.
    def reinstall(ok):
        # Without this uv reuses the wheel it built for claim 3 and builds nothing.
        box.run("exec", "--", "uv", "cache", "clean", "rocm")
        args = ("install", "--locked", "--force", "rocm-sdk")
        return box.run(*args, ok=ok, ROCM_GFX_TARGET=gpu)

    library = box.root / "plugins/rocm-sdk/lib/pylock.lua"
    original = library.read_text(encoding="utf-8")
    pin = '"setuptools==" .. block:match(\'\\nversion = "([^"]+)"\')'
    check(original.count(pin) == 1, "found no pin to change in the plugin")
    library.write_text(original.replace(pin, '"setuptools==0.0.1"'), encoding="utf-8")
    unmet = reinstall(ok=False)
    check(unmet.returncode != 0, "the plugin does not pass the pins to uv")
    check("setuptools==0.0.1" in unmet.stdout, f"another error: {unmet.stdout[-900:]}")
    library.write_text(original, encoding="utf-8")
    reinstall(ok=True)
    return (
        f"{good.split()[0]} pinned; uv enforces its hash, and the plugin passes the pin"
    )


def podman(*args, ok=True):
    result = subprocess.run(
        ["podman", *args], capture_output=True, text=True, timeout=3600, check=False
    )
    if ok and result.returncode != 0:
        raise Fail(f"podman {args[0]} failed: {result.stderr[-900:]}")
    return result


def claim_9(new):
    """mise runs a GPU container pinned by digest."""
    if not shutil.which("podman") or not Path("/dev/kfd").exists():
        raise NotProven("needs podman and an AMD GPU")
    gpu = os.environ.get("ROCM_GFX_TARGET")
    if not gpu:
        raise NotProven("set ROCM_GFX_TARGET to this machine's GPU")
    user_files = [Path.home() / d / "pitchfork" for d in (".config", ".local/state")]
    before = [tree_digest(p) for p in user_files]
    box = new("c9")
    box.use("container")
    text = (box.app / "mise.toml").read_text(encoding="utf-8")
    digest = re.search(r"@(sha256:[0-9a-f]{64})", text).group(1)
    box.install()
    mine = ("--filter", f"label=dev.mise.project={box.app}")
    try:
        box.run("daemons", "start")
        name, image = podman(
            "ps", *mine, "--format", "{{.Names}} {{.Image}}"
        ).stdout.split()
        check(image.endswith(digest), f"runs {image}")
        agents = podman("exec", name, "rocminfo").stdout
        check(re.search(rf"Name:\s+{gpu}\s", agents), f"rocminfo does not list {gpu}")
        # A second start must not start a second container.
        box.run("daemons", "start")
        check(
            len(podman("ps", "-q", *mine).stdout.split()) == 1,
            "a second container runs",
        )
        box.run("daemons", "stop")
        left = podman("ps", "-a", *mine, "--format", "{{.Names}}").stdout.strip()
        check(not left, f"stop left {left} behind")
    finally:
        box.run("daemons", "stop", ok=False)
        box.run("exec", "--", "pitchfork", "supervisor", "stop", ok=False)
    check(
        [tree_digest(p) for p in user_files] == before,
        "pitchfork wrote to the user's directories",
    )
    return f"{image} lists {gpu}; stop removes the container"


DISTROS = (
    "docker.io/library/debian:13",
    "docker.io/library/ubuntu:22.04",
    "docker.io/library/ubuntu:24.04",
    "docker.io/library/ubuntu:26.04",
    "docker.io/library/fedora:45",
    "docker.io/library/almalinux:9",
    "docker.io/library/almalinux:10",
)


def claim_10(new):
    """The same mise build works on every distribution."""
    if not shutil.which("podman"):
        raise NotProven("needs podman")
    # The images have no Python for this script, so they borrow uv's portable one.
    python = Path(os.path.realpath(os.environ.get("SPIKE_PYTHON", sys.executable)))
    prefix = python.parent.parent
    if not (prefix / "BUILD").exists() and "uv/python" not in str(python):
        raise NotProven("set SPIKE_PYTHON to a Python that uv installed")
    # A system-wide mise config that would disable our tool if it were read.
    system = new.root / "etc-mise"
    system.mkdir()
    (system / "config.toml").write_text('[settings]\ndisable_tools = ["demo-app"]\n')
    certificates = "/etc/ssl/certs/ca-certificates.crt"
    lines, broken = [], []
    for image in DISTROS:
        name = image.rsplit("/", 1)[1].replace(":", "-")
        work = new.root / f"c10-{name}"
        (work / "home").mkdir(parents=True)
        args = ["run", "--rm", "--userns=keep-id", "--workdir=/work"]
        args += [
            "-v",
            f"{REPO}:/src:ro",
            "-v",
            f"{prefix}:/python:ro",
            "-v",
            f"{work}:/work",
        ]
        args += ["-v", f"{system}:/etc/mise:ro", "-v", f"{new.downloads}:/downloads"]
        # Networks that inspect TLS need the host's certificates in the images.
        args += [
            "-v",
            f"{certificates}:/certificates.crt:ro",
            "-e",
            "SSL_CERT_FILE=/certificates.crt",
        ]
        args += ["-e", "HOME=/work/home", "-e", "PYTHONDONTWRITEBYTECODE=1", image]
        args += [f"/python/bin/{python.name}", "/src/spikes/mise-installer/run.py"]
        args += [
            "--root",
            "/work/run",
            "--downloads",
            "/downloads",
            "--json",
            "/work/out.json",
        ]
        args += ["--claims", "1,2,4,5,6,7,12"] + (
            ["--local-locks"] if new.local_locks else []
        )
        result = podman(*args, ok=False)
        (work / "log.txt").write_text(result.stdout + result.stderr, encoding="utf-8")
        report = work / "out.json"
        if not report.exists():
            broken.append(
                f"{name}: no result: {(result.stdout + result.stderr)[-400:]}"
            )
            continue
        found = {
            r["claim"]: r
            for r in json.loads(report.read_text(encoding="utf-8"))["results"]
        }
        failed = [n for n in (2, 4, 5, 6, 7, 12) if found[n]["status"] != "pass"]
        lemonade = found[1]["detail"]
        # The bare images lack libraries Lemonade needs. Any other failure counts.
        if found[1]["status"] != "pass" and NEEDS not in lemonade:
            failed.append(1)
        lines.append(
            f"{name}: {'ok' if not failed else f'FAILED {failed}'}, Lemonade: {lemonade}"
        )
        print(f"    {lines[-1]}", flush=True)
        if failed:
            broken.append(lines[-1])
    check(not broken, "; ".join(broken))
    return "; ".join(lines)


SUITES = {
    "core": {
        1: claim_1,
        2: claim_2,
        4: claim_4,
        5: claim_5,
        6: claim_6,
        7: claim_7,
        8: claim_8,
        12: claim_12,
        15: claim_15,
    },
    # 15 shows that the measurement in 16 works on this file system. 16 and 17 use the
    # install of 3, which 13 and 14 then change.
    "gpu": {15: claim_15, 3: claim_3, 16: claim_16, 13: claim_13, 14: claim_14},
    "wsl2": {
        15: claim_15,
        3: claim_3,
        16: claim_16,
        17: claim_17,
        13: claim_13,
        14: claim_14,
    },
    "container": {9: claim_9},
    "distros": {10: claim_10},
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", choices=SUITES, default="core")
    parser.add_argument("--claims", help="comma-separated claim numbers of the suite")
    parser.add_argument(
        "--root", type=Path, required=True, help="empty directory to work in"
    )
    parser.add_argument("--downloads", type=Path, help="where the mise archive is kept")
    parser.add_argument(
        "--local-locks", action="store_true", help="serve locks/ locally"
    )
    parser.add_argument("--json", type=Path, help="also write the results here")
    args = parser.parse_args()
    root = args.root.resolve()
    if root.exists() and any(root.iterdir()):
        raise SystemExit(f"{root} is not empty")
    root.mkdir(parents=True, exist_ok=True)
    downloads = (args.downloads or root / "downloads").resolve()
    mise = fetch_mise(downloads, root)

    def new(name, base_env=None, unprotected=()):
        return Sandbox(root / name, mise, base_env, args.local_locks, unprotected)

    new.root, new.downloads, new.local_locks = root, downloads, args.local_locks
    claims = SUITES[args.suite]
    if args.claims:
        claims = {int(n): claims[int(n)] for n in args.claims.split(",")}
    results = []
    for number, claim in claims.items():
        try:
            status, detail = "pass", claim(new)
        except KnownLimit as reason:
            status, detail = "known limit", str(reason)
        except NotProven as reason:
            status, detail = "not proven", str(reason)
        # One broken claim must not hide the others.
        except (
            Fail,
            OSError,
            subprocess.SubprocessError,
            LookupError,
            ValueError,
            AttributeError,
        ) as reason:
            status, detail = "FAIL", f"{type(reason).__name__}: {reason}"
        results.append({"claim": number, "status": status, "detail": detail})
        print(f"[{status}] {number}. {claim.__doc__} {detail}", flush=True)
    if args.json:
        report = {
            "platform": platform.platform(),
            "mise": MISE_VERSION,
            "results": results,
        }
        args.json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    # A known limit is reported, but does not turn the run red.
    return 0 if all(r["status"] in ("pass", "known limit") for r in results) else 1


if __name__ == "__main__":
    sys.exit(main())
