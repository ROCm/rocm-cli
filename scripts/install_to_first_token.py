#!/usr/bin/env python3
# Copyright © Advanced Micro Devices, Inc., or its affiliates.
#
# SPDX-License-Identifier: MIT

"""Time the README Quickstart on a clean machine, and publish the weekly page.

``measure`` runs on one target machine. It first checks that the machine is
clean: no ``rocm`` or ``rocmd`` on PATH or in the installer's folder, no
rocm-cli folder, no Hugging Face cache and no uv cache (see
``find_leftovers``). A machine that is not clean is not timed; the record names
what was found. Otherwise it starts the timer immediately before the
documented installer one-liner and follows the README Quickstart in these
steps:

* ``install-cli``: the installer one-liner for the platform, then
  ``rocm version``;
* ``examine``: ``rocm examine --json``, which names the GPU, the driver and the
  engine that decides the Quickstart model;
* ``install-sdk``: ``rocm install sdk --yes``, then ``rocm examine`` must report
  ``active_runtime_status: ready``;
* ``serve``: ``rocm serve <model>`` (``qwen`` on Lemonade), then waiting until
  the endpoint ``rocm services list --json`` reports answers ``GET /models``;
* ``first-token``: a ``stream: true`` chat completion to that endpoint. The
  timer stops at the first non-empty ``delta.content``.

Where that differs from the Quickstart, ``QUICKSTART_DIFFERENCES`` says how and
why; the published page lists the same entries.

Each step has its own deadline (``STEP_DEADLINE_SECS``), and the record is
rewritten whenever a step starts or ends, so a job killed partway still leaves
a record naming the step it was in.

``publish`` runs on a checkout of the wiki. It writes one record per target
platform for the week under ``install-to-first-token/<week>/`` (replacing that
week's records on a re-run, never touching earlier weeks) and regenerates
``Install-to-First-Token.md`` from every record, newest week first, one column
per target platform. A platform no weekly job runs on gets a record saying so.

``--self-test`` needs no GPU, no install and no network beyond loopback. It
checks the step logic, the clean check and the publisher against a scripted
machine (``Fake``); runs ``run_command`` on real child Python processes and the
endpoint calls against an HTTP server it starts on 127.0.0.1; checks that every
entry of ``QUICKSTART_DIFFERENCES`` holds for the commands ``measure`` runs and
the README text it contrasts with; and checks that every job deadline in the
workflow fits its steps' deadlines. See docs/ci-hardware-testing.md.
"""

from __future__ import annotations

import argparse
import contextlib
import datetime as dt
import json
import math
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from io import StringIO
from pathlib import Path

SCHEMA_VERSION = 1
CHANNEL = "release"
PAGE_NAME = "Install-to-First-Token.md"
HISTORY_DIR = "install-to-first-token"
WORKFLOW_FILE = Path(".github/workflows/install-to-first-token.yml")

# The README's installer one-liners, verbatim (``self_test`` holds them to
# README.md). Both install the default `release` channel.
LINUX_INSTALLER = (
    "curl -fsSL https://raw.githubusercontent.com/ROCm/rocm-cli/main/install.sh | sh"
)
WINDOWS_INSTALLER = (
    "irm https://raw.githubusercontent.com/ROCm/rocm-cli/main/install.ps1 | iex"
)

# Every way `measure` departs from the README Quickstart, with the reason. The
# page prints this list, so a change to the steps changes it in the same edit.
QUICKSTART_DIFFERENCES = (
    (
        "install-sdk-yes",
        "`rocm install sdk --yes` instead of `rocm install sdk`: the job has no "
        "terminal to answer the confirmation prompt.",
    ),
    (
        "examine-json",
        "`rocm examine --json` in Quickstart step 2 instead of `rocm examine`, to "
        "read the engine, GPU and driver; the check after the SDK install is the "
        "plain `rocm examine` the Quickstart shows.",
    ),
    (
        "path-prepend",
        "Instead of opening a new terminal, the folder the installer reports "
        "(`install_dir:`) is put first on `PATH` for every later command.",
    ),
    (
        "serve-wait",
        "After `rocm serve <model>` returns, it waits until the endpoint "
        "`rocm services list --json` reports answers `GET /models`. Unless both "
        "its output and its stderr are terminals, `rocm serve` stops waiting "
        "after a fixed budget whether or not the model is ready; on a terminal "
        "it follows the startup until the model is ready or a stall or its "
        "deadline ends the wait. The harness's output is not a terminal.",
    ),
    (
        "no-rocm-chat",
        "Instead of `rocm chat`, it sends its own streamed chat request to that "
        "endpoint, since the timer stops at the first streamed token.",
    ),
    (
        "stop-untimed",
        "Quickstart step 6, `rocm services stop <id> --yes`, is not timed, takes "
        "the id from `rocm services list --json`, and runs whenever `rocm serve` "
        "was started, after a step that failed too.",
    ),
)

# README Quickstart step 4: the model each engine serves.
QUICKSTART_MODELS = {"lemonade": "qwen", "vllm": "Qwen/Qwen2.5-1.5B-Instruct"}
PROMPT = "Explain ROCm in one sentence"

# The steps `measure` times, in order. A record can also name `clean-check`
# (run before the timer starts) and `runner` (set by the publisher when the
# measure job got no runner). A platform whose Quickstart installs a driver
# (WSL2) would add an `install-driver` step before `install-cli`; no target
# runs one yet, so no code here names it.
TIMED_STEPS = ("install-cli", "examine", "install-sdk", "serve", "first-token")

# Each step's own deadline. Their sum must stay under every measure job's
# `timeout-minutes` with room for checkout and the upload (`self_test` checks
# the workflow), so a step that hangs is ended by its deadline and recorded,
# not by the job timeout.
STEP_DEADLINE_SECS = {
    "clean-check": 60,
    "install-cli": 10 * 60,
    "examine": 5 * 60,
    "install-sdk": 60 * 60,
    "serve": 45 * 60,
    "first-token": 10 * 60,
}
JOB_SLACK_SECS = 10 * 60
POLL_SECS = 5
HTTP_TIMEOUT_SECS = 30
# Each of the two untimed cleanup commands (`services list`, `services stop`).
CLEANUP_TIMEOUT_SECS = 120
CLEANUP_BUDGET_SECS = 2 * CLEANUP_TIMEOUT_SECS
NO_WEEKLY_RUN = "no weekly run on this platform yet"


@dataclass(frozen=True)
class Target:
    """One platform the page lists, and the workflow job that measures it."""

    id: str
    label: str
    lane: str | None = None
    lane_name: str | None = None
    windows: bool = False


# The fixed target list: every platform the page has a column for, in column
# order. `lane` is the measuring job's id in WORKFLOW_FILE and `lane_name` its
# display name, which the settle job matches on (xtask's workflow_contract
# ties both to the workflow). A target with no lane is listed as not measured.
TARGETS = (
    Target("mi300x-ubuntu", "MI300X, Ubuntu"),
    Target(
        "strix-halo-ubuntu",
        "Strix Halo, Ubuntu",
        lane="measure-strix-ubuntu",
        lane_name="Install to first token (Strix Halo, Ubuntu)",
    ),
    Target(
        "strix-halo-windows",
        "Strix Halo, Windows",
        lane="measure-strix-windows",
        lane_name="Install to first token (Strix Halo, Windows)",
        windows=True,
    ),
    Target("strix-halo-wsl2", "Strix Halo, WSL2"),
)


def target_by_id(platform: str) -> Target:
    for target in TARGETS:
        if target.id == platform:
            return target
    known = ", ".join(t.id for t in TARGETS)
    raise SystemExit(f"unknown platform {platform!r}; known: {known}")


def iso_week(day: dt.date) -> str:
    year, week, _ = day.isocalendar()
    return f"{year}-W{week:02d}"


def utc_now() -> dt.datetime:
    return dt.datetime.now(dt.timezone.utc)  # noqa: UP017 - runs on Python < 3.11 too


def format_duration(seconds: float) -> str:
    total = round(seconds)
    hours, rest = divmod(total, 3600)
    minutes, secs = divmod(rest, 60)
    if hours:
        return f"{hours}h {minutes:02d}m {secs:02d}s"
    if minutes:
        return f"{minutes}m {secs:02d}s"
    return f"{secs}s"


# --------------------------------------------------------------------------
# Clean check
# --------------------------------------------------------------------------


def _shown(path: Path, home: Path) -> str:
    """`path` with the home folder written as `~`, so no user name is published."""
    try:
        return "~/" + path.relative_to(home).as_posix()
    except ValueError:
        return path.as_posix()


def _env_path(env: Mapping[str, str], name: str) -> Path | None:
    value = env.get(name, "").strip()
    return Path(value) if value else None


def find_leftovers(
    env: Mapping[str, str],
    home: Path,
    exists: Callable[[Path], bool],
    which: Callable[[str, str], str | None],
    windows: bool,
) -> list[str]:
    """What on this machine a clean one would not have; empty when clean.

    The folders are the ones this run's commands read, given `env`:

    * rocm-cli keeps config, data and cache under ``~/.rocm`` on both
      platforms (``default_config_dir``/``default_data_dir``/
      ``default_cache_dir`` in crates/rocm-core/src/runtime.rs). Setting
      ``ROCM_CLI_CONFIG_DIR``, ``ROCM_CLI_DATA_DIR`` or ``ROCM_CLI_CACHE_DIR`` is
      itself a finding (a machine following the Quickstart sets none of them),
      and the folder each names is checked too.
    * The installer puts the binaries in ``~/.local/bin`` unless
      ``ROCM_CLI_INSTALL_DIR`` says otherwise (install.sh, install.ps1).
    * Hugging Face: the Lemonade engine's model lookup
      (``hf_cache_roots_from`` in engines/lemonade/src/direct_llama.rs) reads
      the folders ``HUGGINGFACE_HUB_CACHE`` and ``HF_HOME`` name and
      ``~/.cache/huggingface`` whatever they say. ``HF_HUB_CACHE`` is
      huggingface_hub's own setting; nothing in this repository reads it, but
      the downloader the Lemonade server uses may, so its folder is checked as
      well (not verified against that downloader).
    * uv: rocm-cli hands uv its cache and Python folders on every call
      (``uv_command_env`` in crates/rocm-core/src/uv.rs): the cache is
      ``ROCM_CLI_UV_CACHE_DIR``, else ``UV_CACHE_DIR``, else one in the data
      folder, and the Python folder ``UV_PYTHON_INSTALL_DIR``, else one in the
      data folder. The one it would use is checked. uv's own default folders
      (``~/.cache/uv``, ``%LOCALAPPDATA%\\uv\\cache``) are never read on this
      path, so a cache there is not a leftover. ``ROCM_CLI_UV_BINARY`` makes
      rocm-cli use that uv instead of installing its own (``find_uv_binary``),
      so setting it is a finding.

    Setting any of these variables is not a finding by itself, except the three
    ``ROCM_CLI_*_DIR`` ones and ``ROCM_CLI_UV_BINARY``; a folder found where one
    points is. A blank or whitespace-only value counts as unset for every
    variable checked here. rocm-cli reads the uv cache and Python variables the
    same way (``meaningful_cache_dir`` in crates/rocm-core/src/uv.rs); for the
    others this is the conservative side, not how every reader behaves.
    """
    found: list[str] = []
    path_value = env.get("PATH", "")
    for binary in ("rocm", "rocmd"):
        located = which(binary, path_value)
        if located:
            found.append(f"`{binary}` on PATH at {_shown(Path(located), home)}")

    suffix = ".exe" if windows else ""
    install_dir = _env_path(env, "ROCM_CLI_INSTALL_DIR") or home / ".local" / "bin"
    for binary in ("rocm", "rocmd"):
        candidate = install_dir / f"{binary}{suffix}"
        if exists(candidate):
            found.append(f"installed binary {_shown(candidate, home)}")

    for name in (
        "ROCM_CLI_CONFIG_DIR",
        "ROCM_CLI_DATA_DIR",
        "ROCM_CLI_CACHE_DIR",
        "ROCM_CLI_UV_BINARY",
    ):
        if _env_path(env, name):
            found.append(f"{name} is set")

    folders: list[tuple[str, Path]] = [("rocm-cli folder", home / ".rocm")]
    for name in (
        "ROCM_CLI_CONFIG_DIR",
        "ROCM_CLI_DATA_DIR",
        "ROCM_CLI_CACHE_DIR",
    ):
        override = _env_path(env, name)
        if override:
            folders.append(("rocm-cli folder", override))
    for name in ("HF_HOME", "HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE"):
        override = _env_path(env, name)
        if override:
            folders.append(("Hugging Face cache", override))
    folders.append(("Hugging Face cache", home / ".cache" / "huggingface"))
    uv_cache = _env_path(env, "ROCM_CLI_UV_CACHE_DIR") or _env_path(env, "UV_CACHE_DIR")
    if uv_cache:
        folders.append(("uv cache", uv_cache))
    uv_python = _env_path(env, "UV_PYTHON_INSTALL_DIR")
    if uv_python:
        folders.append(("uv Python folder", uv_python))

    seen: set[Path] = set()
    for kind, folder in folders:
        if folder in seen:
            continue
        seen.add(folder)
        if exists(folder):
            found.append(f"{kind} {_shown(folder, home)}")
    return found


# --------------------------------------------------------------------------
# Running commands and talking to the endpoint
# --------------------------------------------------------------------------


@dataclass
class CommandResult:
    """What a command did. `output` is its stdout only, so a warning it writes
    to stderr cannot break the JSON a `--json` command prints; stderr goes to
    the job log only, since a published reason never quotes raw output."""

    returncode: int | None
    output: str
    timed_out: bool = False


# How long the readers may keep draining a command's output after it exited. A
# server the command started in the background can hold the pipes open for
# good, so this bounds what that adds to the step's recorded time.
PIPE_GRACE_SECS = 0.5
# CREATE_NEW_PROCESS_GROUP, spelled out because the subprocess module only
# defines the name on Windows and the self-test checks this helper everywhere.
WINDOWS_NEW_PROCESS_GROUP = 0x00000200
# How long to wait for a killed command to be reaped before giving up on it, so
# a kill that did not take cannot hold the step past its deadline for good.
KILL_WAIT_SECS = 30


def process_group_kwargs(windows: bool) -> dict[str, object]:
    """Popen arguments that put the command in a process group of its own."""
    if windows:
        return {"creationflags": WINDOWS_NEW_PROCESS_GROUP}
    return {"start_new_session": True}


def kill_tree_command(pid: int, windows: bool) -> list[str] | None:
    """The command that ends `pid` and its descendants on Windows; on Linux
    there is none, the process group is signalled instead (`_kill_tree`)."""
    if windows:
        return ["taskkill", "/PID", str(pid), "/T", "/F"]
    return None


def _kill_tree(proc: subprocess.Popen) -> None:
    """End `proc` and what it started that is still attached to it.

    On Linux that is its process group (`run_command` starts it in a new
    session); on Windows its process tree as `taskkill /T` walks it, by parent
    process. Not reached: a descendant that started a session of its own
    (Linux), or whose parent already exited (Windows). The server `rocm serve`
    starts is one: on Linux it runs in a session of its own
    (`detach_command_session` in crates/rocm-core/src/process.rs), and on
    Windows it is no longer in the tree once `rocm serve` has exited. So
    `Measurement.stop_server` stops it with `rocm services stop` instead.
    """
    command = kill_tree_command(proc.pid, os.name == "nt")
    if command:
        subprocess.run(command, capture_output=True, check=False)
    else:
        with contextlib.suppress(ProcessLookupError):
            os.killpg(proc.pid, signal.SIGKILL)


def run_command(
    argv: list[str], timeout: float, env: Mapping[str, str]
) -> CommandResult:
    """Run `argv`, echo its output to the job log, and stop it at `timeout`.

    Stdin is closed, as in a non-interactive job. The command runs in a
    process group of its own (`process_group_kwargs`), and a timeout kills it
    with whatever `_kill_tree` reaches. Only the command's own exit is waited
    for: a server it starts in the background may keep the pipes open, so the
    readers get `PIPE_GRACE_SECS`, not an end-of-file wait.
    """
    print(f"$ {' '.join(argv)}", flush=True)
    proc = subprocess.Popen(
        argv,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=dict(env),
        text=True,
        encoding="utf-8",
        errors="replace",
        **process_group_kwargs(os.name == "nt"),
    )
    out: list[str] = []

    def pump(stream: Iterable[str], sink: list[str] | None) -> None:
        for line in stream:
            sys.stdout.write(line)
            sys.stdout.flush()
            if sink is not None:
                sink.append(line)

    # stderr gets a reader of its own, which only echoes: an undrained pipe
    # would block a command that writes much to it.
    readers = [
        threading.Thread(target=pump, args=(proc.stdout, out), daemon=True),
        threading.Thread(target=pump, args=(proc.stderr, None), daemon=True),
    ]
    for reader in readers:
        reader.start()
    timed_out = False
    try:
        proc.wait(timeout=max(timeout, 1))
    except subprocess.TimeoutExpired:
        timed_out = True
        _kill_tree(proc)
        try:
            proc.wait(timeout=KILL_WAIT_SECS)
        except subprocess.TimeoutExpired:
            proc.kill()
            with contextlib.suppress(subprocess.TimeoutExpired):
                proc.wait(timeout=KILL_WAIT_SECS)
    grace_ends = time.monotonic() + PIPE_GRACE_SECS
    for reader in readers:
        reader.join(max(grace_ends - time.monotonic(), 0))
    return CommandResult(proc.returncode, "".join(out), timed_out)


def path_key(entry: str) -> str:
    """How `real_io` compares two PATH entries: the folder each resolves to,
    case-folded on Windows (`os.path.normcase`)."""
    return os.path.normcase(str(Path(entry).resolve()))


def path_without(
    path_value: str, skip: Iterable[str], sep: str, normalize: Callable[[str], str]
) -> str:
    """`path_value` without the entries that name a folder in `skip`."""
    unwanted = {normalize(folder) for folder in skip}
    return sep.join(
        entry
        for entry in path_value.split(sep)
        if entry and normalize(entry) not in unwanted
    )


# The endpoint `rocm serve` reports is on this machine (loopback by default),
# so requests to it never go through an HTTP(S)_PROXY the runner may set.
_LOCAL = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def http_status(url: str) -> int | None:
    """The status of `GET url`, or None when nothing answered."""
    try:
        with _LOCAL.open(url, timeout=HTTP_TIMEOUT_SECS) as response:
            return response.status
    except urllib.error.HTTPError as error:
        return error.code
    except (urllib.error.URLError, OSError):
        return None


def http_json(url: str) -> object | None:
    try:
        with _LOCAL.open(url, timeout=HTTP_TIMEOUT_SECS) as response:
            return json.loads(response.read().decode("utf-8", errors="replace"))
    except (urllib.error.URLError, OSError, ValueError):
        return None


def first_content(lines: Iterable[str]) -> str | None:
    """The first non-empty `delta.content` in a chat-completion SSE stream."""
    for raw in lines:
        line = raw.strip()
        if not line.startswith("data:"):
            continue
        data = line[len("data:") :].strip()
        if data == "[DONE]":
            return None
        try:
            event = json.loads(data)
        except ValueError:
            continue
        for choice in event.get("choices") or []:
            content = (choice.get("delta") or {}).get("content")
            if isinstance(content, str) and content:
                return content
    return None


class StreamError(Exception):
    """The streamed request could not be made or answered."""

    def __init__(self, message: str, retry: bool):
        super().__init__(message)
        self.retry = retry


def stream_first_token(url: str, model: str, timeout: float) -> str | None:
    """Send a streamed chat completion; return its first content, or None."""
    body = json.dumps(
        {
            "model": model,
            "stream": True,
            "messages": [{"role": "user", "content": PROMPT}],
        }
    ).encode()
    request = urllib.request.Request(
        url, data=body, headers={"Content-Type": "application/json"}, method="POST"
    )
    try:
        with _LOCAL.open(request, timeout=max(timeout, 1)) as response:
            return first_content(
                raw.decode("utf-8", errors="replace") for raw in response
            )
    except urllib.error.HTTPError as error:
        raise StreamError(f"HTTP {error.code}", retry=error.code >= 500) from error
    except (urllib.error.URLError, OSError) as error:
        raise StreamError(f"no answer ({error})", retry=True) from error


@dataclass
class Io:
    """Everything `measure` reaches outside itself, so the self-test can fake it."""

    env: Mapping[str, str]
    home: Path
    windows: bool
    run: Callable[[list[str], float, Mapping[str, str]], CommandResult]
    exists: Callable[[Path], bool]
    which: Callable[[str, str], str | None]
    get_status: Callable[[str], int | None]
    get_json: Callable[[str], object | None]
    stream: Callable[[str, str, float], str | None]
    clock: Callable[[], float]
    sleep: Callable[[float], None]
    now: Callable[[], dt.datetime]


def real_io() -> Io:
    env = dict(os.environ)
    windows = os.name == "nt"
    if windows:
        # The harness's own Python is not part of the machine under test: keep
        # its folder off the children's PATH, so a uv run by `rocm install sdk`
        # cannot pick it up where a user's clean machine would have none.
        own = Path(sys.executable).resolve().parent
        env["PATH"] = path_without(
            env.get("PATH", ""),
            [str(own), str(own / "Scripts")],
            os.pathsep,
            path_key,
        )
    return Io(
        env=env,
        home=Path.home(),
        windows=windows,
        run=run_command,
        exists=lambda path: path.exists(),
        which=lambda name, path: shutil.which(name, path=path),
        get_status=http_status,
        get_json=http_json,
        stream=stream_first_token,
        clock=time.monotonic,
        sleep=time.sleep,
        now=utc_now,
    )


# --------------------------------------------------------------------------
# The measurement
# --------------------------------------------------------------------------


class StepFailed(Exception):
    """A step could not finish; the message is the published reason."""


def _detail_line(output: str, key: str) -> str | None:
    """The value of the installer's `  key: value` line."""
    plain = re.sub(r"\x1b\[[0-9;]*m", "", output)
    match = re.search(rf"^\s+{re.escape(key)}: (.+?)\s*$", plain, re.MULTILINE)
    return match.group(1) if match else None


def _failed(what: str, result: CommandResult, deadline_secs: int) -> StepFailed:
    if result.timed_out:
        return StepFailed(
            f"`{what}` did not finish within the step's "
            f"{format_duration(deadline_secs)} deadline"
        )
    return StepFailed(f"`{what}` exited with code {result.returncode}")


def summarize_examine(document: Mapping) -> dict[str, str | None]:
    """The GPU, driver and engine `rocm examine --json` reports."""
    summary = document.get("summary") or {}
    names = [
        gpu.get("name", "")
        for gpu in document.get("gpus") or []
        if gpu.get("is_amd") and gpu.get("name")
    ]
    gfx = summary.get("detected_gfx_target")
    gpu = ", ".join(names) or None
    if gfx:
        gpu = f"{gpu} ({gfx})" if gpu else gfx
    driver_info = summary.get("driver") or {}
    windows_driver = driver_info.get("windows") or {}
    if windows_driver.get("version"):
        driver = f"AMD display driver {windows_driver['version']}"
    elif summary.get("kernel"):
        driver = f"amdgpu in kernel {summary['kernel']}"
    else:
        driver = None
    return {
        "gpu": gpu,
        "driver": driver,
        "engine": summary.get("effective_default_engine"),
        "os": summary.get("distro") or summary.get("os"),
    }


def pick_service(records: object, model: str) -> Mapping | None:
    """The live service `rocm serve <model>` started, from `services list --json`."""
    if not isinstance(records, list):
        return None
    candidates = [r for r in records if isinstance(r, dict) and r.get("endpoint_url")]
    for record in candidates:
        if record.get("model_ref") == model:
            return record
    return candidates[0] if len(candidates) == 1 else None


def served_model_name(record: Mapping) -> str:
    """The name to request, chosen the way `ManagedServiceRecord::served_model_name` does."""
    for key in ("served_model_id", "canonical_model_id", "model_ref"):
        value = record.get(key)
        if isinstance(value, str) and value.strip():
            return value
    return ""


class Recorder:
    """The record on disk, rewritten whenever a step starts or ends."""

    def __init__(self, path: Path, record: dict, clock: Callable[[], float]):
        self.path = path
        self.record = record
        self.clock = clock
        self.started: float | None = None
        self.save()

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_name(self.path.name + ".tmp")
        tmp.write_text(json.dumps(self.record, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp, self.path)

    def begin(self, step: str) -> None:
        self.started = self.clock()
        self.record["in_progress"] = step
        self.record["steps"].append({"name": step, "status": "running"})
        self.save()

    def end(self, status: str) -> float:
        assert self.started is not None
        seconds = round(self.clock() - self.started, 1)
        entry = self.record["steps"][-1]
        entry.update(status=status, seconds=seconds)
        self.record["in_progress"] = None
        self.save()
        return seconds


def new_record(target: Target, now: dt.datetime, env: Mapping[str, str]) -> dict:
    server = env.get("GITHUB_SERVER_URL", "")
    repo = env.get("GITHUB_REPOSITORY", "")
    run_id = env.get("GITHUB_RUN_ID", "")
    return {
        "schema": SCHEMA_VERSION,
        "platform": target.id,
        "week": iso_week(now.date()),
        "started_at": now.isoformat(timespec="seconds"),
        "outcome": "running",
        "in_progress": None,
        "stopped_at": None,
        "reason": None,
        "found": [],
        "steps": [],
        "total_seconds": None,
        "rocm_cli_version": None,
        "channel": CHANNEL,
        "model": None,
        "gpu": None,
        "driver": None,
        "run_url": f"{server}/{repo}/actions/runs/{run_id}" if run_id else None,
        "commit": env.get("GITHUB_SHA") or None,
    }


class Measurement:
    def __init__(self, target: Target, out: Path, io: Io):
        self.target = target
        self.io = io
        self.child_env = dict(io.env)
        self.rocm = "rocm"
        self.endpoint: str | None = None
        self.service: Mapping | None = None
        self.serve_started = False
        self.rec = Recorder(out, new_record(target, io.now(), io.env), io.clock)

    @property
    def record(self) -> dict:
        return self.rec.record

    def remaining(self, deadline: float) -> float:
        return deadline - self.io.clock()

    def run(self, argv: list[str], deadline: float) -> CommandResult:
        return self.io.run(argv, self.remaining(deadline), self.child_env)

    # -- steps -------------------------------------------------------------

    def install_cli(self, deadline: float) -> None:
        if self.target.windows:
            argv = ["powershell.exe", "-NoProfile", "-Command", WINDOWS_INSTALLER]
            what = WINDOWS_INSTALLER
        else:
            argv = ["sh", "-c", LINUX_INSTALLER]
            what = LINUX_INSTALLER
        result = self.run(argv, deadline)
        if result.timed_out or result.returncode != 0:
            raise _failed(what, result, STEP_DEADLINE_SECS["install-cli"])
        install_dir = _detail_line(result.output, "install_dir")
        if not install_dir:
            raise StepFailed("the installer printed no `install_dir:` line")
        channel = _detail_line(result.output, "channel")
        if channel:
            self.record["channel"] = channel
        # A new terminal finds `rocm` in the folder the installer added to
        # PATH; prepend it, as that terminal would have it.
        self.child_env["PATH"] = os.pathsep.join(
            [install_dir, self.child_env.get("PATH", "")]
        )
        self.rocm = str(Path(install_dir) / ("rocm.exe" if self.io.windows else "rocm"))
        version = self.run([self.rocm, "version"], deadline)
        if version.timed_out or version.returncode != 0:
            raise _failed("rocm version", version, STEP_DEADLINE_SECS["install-cli"])
        match = re.search(r"^rocm-cli (.+?)\s*$", version.output, re.MULTILINE)
        if not match:
            raise StepFailed("`rocm version` printed no `rocm-cli <version>` line")
        self.record["rocm_cli_version"] = match.group(1)

    def examine(self, deadline: float) -> None:
        result = self.run([self.rocm, "examine", "--json"], deadline)
        if result.timed_out or result.returncode != 0:
            raise _failed("rocm examine --json", result, STEP_DEADLINE_SECS["examine"])
        try:
            document = json.loads(result.output[result.output.index("{") :])
        except ValueError as error:
            raise StepFailed(
                "`rocm examine --json` printed no JSON document"
            ) from error
        try:
            facts = summarize_examine(document)
        except (AttributeError, TypeError) as error:
            # A field that should be an object or a list is something else.
            raise StepFailed(
                "`rocm examine --json` printed JSON of an unexpected shape"
            ) from error
        self.record.update(gpu=facts["gpu"], driver=facts["driver"], os=facts["os"])
        engine = facts["engine"]
        if engine is not None and not isinstance(engine, str):
            raise StepFailed(
                "`rocm examine --json` printed JSON of an unexpected shape"
            )
        model = QUICKSTART_MODELS.get(engine or "")
        if not model:
            raise StepFailed(
                f"`rocm examine` reports engine {engine!r}, which the Quickstart "
                "names no model for"
            )
        self.record["engine"] = engine
        self.record["model"] = model

    def install_sdk(self, deadline: float) -> None:
        budget = STEP_DEADLINE_SECS["install-sdk"]
        result = self.run([self.rocm, "install", "sdk", "--yes"], deadline)
        if result.timed_out or result.returncode != 0:
            raise _failed("rocm install sdk --yes", result, budget)
        check = self.run([self.rocm, "examine"], deadline)
        if check.timed_out or check.returncode != 0:
            raise _failed("rocm examine", check, budget)
        status = _detail_line(check.output, "active_runtime_status")
        if status != "ready":
            raise StepFailed(
                f"after `rocm install sdk --yes`, `rocm examine` reports "
                f"active_runtime_status: {status or 'nothing'}"
            )

    def serve(self, deadline: float) -> None:
        model = self.record["model"]
        budget = STEP_DEADLINE_SECS["serve"]
        self.serve_started = True
        result = self.run([self.rocm, "serve", model], deadline)
        if result.timed_out or result.returncode != 0:
            raise _failed(f"rocm serve {model}", result, budget)
        # Unless its output and stderr are both terminals, `rocm serve` stops
        # waiting after PIPED_SERVE_STATUS_BUDGET whether or not the model is
        # ready (`ServeStartupPolicy::for_background_serve` in
        # apps/rocm/src/serve_progress.rs). So wait here for the endpoint to
        # answer, as the Quickstart user waits for the deployment summary.
        last = "`rocm services list --json` listed no service for the model"
        while self.remaining(deadline) > 0:
            listing = self.run([self.rocm, "services", "list", "--json"], deadline)
            records: object = None
            if listing.timed_out:
                last = "`rocm services list --json` did not finish"
            elif listing.returncode != 0:
                last = (
                    f"`rocm services list --json` exited with code {listing.returncode}"
                )
            else:
                try:
                    records = json.loads(listing.output)
                except ValueError:
                    last = "`rocm services list --json` printed no JSON"
            service = pick_service(records, model)
            if service:
                endpoint = str(service["endpoint_url"]).rstrip("/")
                status = self.io.get_status(f"{endpoint}/models")
                if status == 200:
                    self.endpoint = endpoint
                    self.service = service
                    self.record["service_id"] = service.get("service_id")
                    return
                last = f"{endpoint}/models answered {status or 'nothing'}"
            self.io.sleep(POLL_SECS)
        raise StepFailed(
            f"the server was not ready within the step's "
            f"{format_duration(budget)} deadline: {last}"
        )

    def first_token(self, deadline: float) -> None:
        assert self.endpoint is not None and self.service is not None
        model = served_model_name(self.service)
        listed = self.io.get_json(f"{self.endpoint}/models")
        data = listed.get("data") if isinstance(listed, dict) else None
        ids = [m.get("id") for m in data or [] if isinstance(m, dict)]
        if ids and model not in ids:
            model = ids[0]
        url = f"{self.endpoint}/chat/completions"
        last = "no answer"
        while self.remaining(deadline) > 0:
            try:
                content = self.io.stream(url, model, self.remaining(deadline))
            except StreamError as error:
                last = str(error)
                if not error.retry:
                    break
                self.io.sleep(POLL_SECS)
                continue
            if content:
                return
            raise StepFailed("the streamed reply ended without any content")
        raise StepFailed(f"no token from {url}: {last}")

    # -- driver ------------------------------------------------------------

    def stop(self, step: str, reason: str) -> int:
        self.record.update(outcome="stopped", stopped_at=step, reason=reason)
        self.rec.save()
        print(f"::error::stopped at {step}: {reason}", flush=True)
        return 1

    def execute(self) -> int:
        self.rec.begin("clean-check")
        found = find_leftovers(
            self.io.env, self.io.home, self.io.exists, self.io.which, self.io.windows
        )
        self.rec.end("failed" if found else "ok")
        if found:
            self.record.update(
                outcome="not-clean",
                stopped_at="clean-check",
                reason="the machine was not clean",
                found=found,
            )
            self.rec.save()
            print("::error::not clean: " + "; ".join(found), flush=True)
            return 1

        timer_start = self.io.clock()
        first_token_at = timer_start
        steps: dict[str, Callable[[float], None]] = {
            "install-cli": self.install_cli,
            "examine": self.examine,
            "install-sdk": self.install_sdk,
            "serve": self.serve,
            "first-token": self.first_token,
        }
        try:
            for name in TIMED_STEPS:
                self.rec.begin(name)
                deadline = self.io.clock() + STEP_DEADLINE_SECS[name]
                try:
                    steps[name](deadline)
                except StepFailed as failure:
                    self.rec.end("failed")
                    return self.stop(name, str(failure))
                except OSError as error:
                    # A command that could not be started at all (no `sh`, no
                    # PowerShell, no binary where the installer said it put
                    # one). Only the error's kind is published: its text can
                    # carry paths.
                    self.rec.end("failed")
                    reason = f"a command could not be started ({type(error).__name__})"
                    return self.stop(name, reason)
                first_token_at = self.io.clock()
                self.rec.end("ok")
            self.record.update(
                outcome="measured", total_seconds=round(first_token_at - timer_start, 1)
            )
            self.rec.save()
            print(
                f"install to first token: {format_duration(self.record['total_seconds'])}",
                flush=True,
            )
            return 0
        finally:
            self.stop_server()

    def stop_server(self) -> None:
        """Quickstart step 6, untimed and best-effort, on every way out once
        `rocm serve` was started: the server outlives `rocm serve` and this
        harness (`_kill_tree` does not reach it), and a local run's machine is
        not thrown away after the job the way a CI host is. The id is the one
        `serve` recorded, or else the one `rocm services list --json` lists for
        the model."""
        if not self.serve_started:
            return
        # Job log only: a server left running is worth knowing about, but it
        # does not change the measurement, so the record is not touched.
        problem = None
        try:
            service_id = self.record.get("service_id")
            if not service_id:
                listing = self.io.run(
                    [self.rocm, "services", "list", "--json"],
                    CLEANUP_TIMEOUT_SECS,
                    self.child_env,
                )
                if listing.timed_out or listing.returncode != 0:
                    problem = (
                        "`rocm services list --json` failed, so nothing was stopped"
                    )
                with contextlib.suppress(ValueError):
                    service = pick_service(
                        json.loads(listing.output), self.record["model"]
                    )
                    service_id = service.get("service_id") if service else None
            # No service listed for the model (and the listing worked) means
            # `rocm serve` started none: nothing to stop, nothing to say.
            if service_id:
                stopped = self.io.run(
                    [self.rocm, "services", "stop", str(service_id), "--yes"],
                    CLEANUP_TIMEOUT_SECS,
                    self.child_env,
                )
                if stopped.timed_out:
                    problem = "`rocm services stop` did not finish"
                elif stopped.returncode != 0:
                    problem = (
                        f"`rocm services stop` exited with code {stopped.returncode}"
                    )
        except OSError as error:
            problem = f"a cleanup command could not be run ({type(error).__name__})"
        if problem:
            print(f"::warning::the server may still be running: {problem}", flush=True)


def measure(platform: str, out: Path, io: Io) -> int:
    target = target_by_id(platform)
    if not target.lane:
        raise SystemExit(f"{platform} has no weekly run; nothing measures it")
    return Measurement(target, out, io).execute()


# --------------------------------------------------------------------------
# Publishing
# --------------------------------------------------------------------------


def _runner_reason(result: str) -> str:
    if result == "abandoned":
        return (
            "no runner took the job within the queue deadline, "
            "or it ran past the hard deadline"
        )
    return "the run had no job for this platform"


def week_record(
    target: Target,
    week: str,
    record: dict | None,
    lane_result: str | None,
    run_url: str | None,
) -> dict:
    """This week's record for `target`, from what the run left behind."""
    base = {
        "schema": SCHEMA_VERSION,
        "platform": target.id,
        "week": week,
        "outcome": "not-run",
        "stopped_at": None,
        "reason": None,
        "run_url": run_url,
    }
    if not target.lane:
        return {**base, "reason": NO_WEEKLY_RUN}
    if lane_result in ("abandoned", "absent"):
        return {**base, "stopped_at": "runner", "reason": _runner_reason(lane_result)}
    if record is None:
        if lane_result is None:
            reason = "the job left no record, and the run's job list could not be read"
        else:
            reason = f"the job ended (result: {lane_result}) without leaving a record"
        return {**base, "outcome": "stopped", "reason": reason}
    record = {**record, "week": week}
    if record.get("outcome") == "running":
        step = record.get("in_progress")
        record.update(
            outcome="stopped",
            stopped_at=step,
            reason=(
                f"the job ended (result: {lane_result or 'unknown'}) "
                + (f"while `{step}` was running" if step else "between steps")
            ),
        )
    return record


def parse_lane_results(text: str) -> dict | None:
    """The settle job's lane results, or None when there are none to read:
    an empty value (the settle job failed) or one that is not a JSON object."""
    if not text:
        return None
    try:
        results = json.loads(text)
    except ValueError:
        results = None
    if not isinstance(results, dict):
        print("::warning::the lane results are not a JSON object; reading none")
        return None
    return results


_TEXT_FIELDS = (
    "platform",
    "week",
    "started_at",
    "outcome",
    "in_progress",
    "stopped_at",
    "reason",
    "rocm_cli_version",
    "channel",
    "model",
    "gpu",
    "driver",
    "run_url",
)


def _is_seconds(value: object) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
    )


def record_problem(record: object) -> str | None:
    """Why `record` cannot be rendered, or None when it can. A record is
    rewritten by hand or half-written now and then; one bad file must not stop
    every later page."""
    if not isinstance(record, dict):
        return "not a JSON object"
    problems = [
        f"`{name}` is not text"
        for name in _TEXT_FIELDS
        if record.get(name) is not None and not isinstance(record[name], str)
    ]
    total = record.get("total_seconds")
    if total is not None and not _is_seconds(total):
        problems.append("`total_seconds` is not a finite number")
    found = record.get("found")
    if found is not None and not (
        isinstance(found, list) and all(isinstance(f, str) for f in found)
    ):
        problems.append("`found` is not a list of text")
    steps = record.get("steps")
    if steps is not None and not (
        isinstance(steps, list) and all(isinstance(t, dict) for t in steps)
    ):
        problems.append("`steps` is not a list of objects")
    elif steps is not None:
        for step in steps:
            if step.get("seconds") is not None and not _is_seconds(step["seconds"]):
                problems.append("a step's `seconds` is not a finite number")
            problems += [
                f"a step's `{name}` is not text"
                for name in ("name", "status")
                if step.get(name) is not None and not isinstance(step[name], str)
            ]
    return problems[0] if problems else None


def load_run_records(records_dir: Path | None) -> dict[str, dict]:
    """The newest record per platform among the downloaded artifacts."""
    found: dict[str, dict] = {}
    if not records_dir or not records_dir.is_dir():
        return found
    for path in sorted(records_dir.rglob("*.json")):
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            print(f"::warning::skipping unreadable record {path}")
            continue
        problem = record_problem(record)
        if problem:
            print(f"::warning::skipping record {path}: {problem}")
            continue
        platform = record.get("platform")
        if not platform:
            continue
        current = found.get(platform)
        # A record with no start time loses to one that has it.
        if current is None or (record.get("started_at") or "") > (
            current.get("started_at") or ""
        ):
            found[platform] = record
    return found


def publish(
    wiki: Path,
    records_dir: Path | None,
    lane_results: Mapping[str, Mapping] | None,
    week: str,
    run_url: str | None,
) -> None:
    run_records = load_run_records(records_dir)
    week_dir = wiki / HISTORY_DIR / week
    week_dir.mkdir(parents=True, exist_ok=True)
    for target in TARGETS:
        lane_result = None
        if lane_results is not None and target.lane:
            entry = lane_results.get(target.lane)
            lane_result = entry.get("result") if isinstance(entry, dict) else None
            if not isinstance(lane_result, str):
                # A lane the settle job did not report (or reported in a shape
                # it never writes): a record the job left still says more.
                lane_result = None if target.id in run_records else "absent"
        record = week_record(
            target, week, run_records.get(target.id), lane_result, run_url
        )
        path = week_dir / f"{target.id}.json"
        path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    (wiki / PAGE_NAME).write_text(render_page(load_history(wiki)), encoding="utf-8")


def load_history(wiki: Path) -> dict[str, dict[str, dict]]:
    history: dict[str, dict[str, dict]] = {}
    root = wiki / HISTORY_DIR
    if not root.is_dir():
        return history
    for week_dir in sorted(root.iterdir()):
        if not week_dir.is_dir() or not re.fullmatch(r"\d{4}-W\d{2}", week_dir.name):
            continue
        for path in sorted(week_dir.glob("*.json")):
            try:
                record = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                print(f"::warning::skipping unreadable record {path}")
                continue
            problem = record_problem(record)
            if problem:
                print(f"::warning::skipping record {path}: {problem}")
                continue
            history.setdefault(week_dir.name, {})[path.stem] = record
    return history


def _cell(text: str) -> str:
    return text.replace("|", "\\|").replace("\n", " ")


def _code(value: object) -> str:
    """`value` for inside a code span: a backtick would end the span early."""
    return str(value).replace("`", "'")


def _not_measured(record: Mapping) -> str:
    outcome = record.get("outcome")
    reason = record.get("reason") or "no reason recorded"
    if outcome == "not-clean":
        found = "; ".join(record.get("found") or []) or "nothing named"
        return f"not measured: the machine was not clean (found: {found})"
    step = record.get("stopped_at")
    if step:
        return f"not measured: stopped at `{_code(step)}`: {reason}"
    return f"not measured: {reason}"


def summary_cell(record: Mapping | None) -> str:
    if record is None:
        return "no record"
    if record.get("outcome") == "measured":
        total = record.get("total_seconds")
        if not isinstance(total, (int, float)):
            return "not measured: the record says measured but holds no time"
        return (
            f"**{format_duration(total)}**<br>"
            f"rocm-cli {_cell(str(record.get('rocm_cli_version')))}, "
            f"{_cell(str(record.get('channel')))} channel, "
            f"model `{_cell(_code(record.get('model')))}`"
        )
    return _cell(_not_measured(record))


def render_page(history: Mapping[str, Mapping[str, dict]]) -> str:
    weeks = sorted(history, reverse=True)
    out = [
        "# Install to first token",
        "",
        "_Regenerated every week by the `install-to-first-token.yml` workflow in "
        "rocm-cli from the records under `install-to-first-token/`; do not edit "
        "by hand._",
        "",
        "How long a clean machine takes from starting the rocm-cli installer to "
        "the first streamed token from a served model, following the README "
        "Quickstart on the release channel: the installer, `rocm version`, "
        "`rocm examine`, `rocm install sdk`, `rocm serve <model>`, then a "
        "streamed chat request. A machine that already has rocm-cli, a runtime "
        "or a downloaded model is not timed.",
        "",
        "Where the measurement differs from the Quickstart:",
        "",
        *(f"- {difference}" for _, difference in QUICKSTART_DIFFERENCES),
        "",
        "| Week | " + " | ".join(t.label for t in TARGETS) + " |",
        "|---|" + "---|" * len(TARGETS),
    ]
    for week in weeks:
        cells = [summary_cell(history[week].get(t.id)) for t in TARGETS]
        out.append(f"| {week} | " + " | ".join(cells) + " |")
    out += ["", "## Step durations", ""]
    for week in weeks:
        out += [
            f"### {week}",
            "",
            "| Platform | Result | "
            + " | ".join(f"`{s}`" for s in TIMED_STEPS)
            + " | GPU | Driver | Run |",
            "|---|---|" + "---|" * (len(TIMED_STEPS) + 3),
        ]
        for target in TARGETS:
            record = history[week].get(target.id)
            if record is None:
                continue
            durations = {
                s.get("name"): s
                for s in record.get("steps") or []
                if isinstance(s, dict)
            }
            step_cells = []
            for name in TIMED_STEPS:
                step = durations.get(name)
                if step is None or not isinstance(step.get("seconds"), (int, float)):
                    step_cells.append("")
                else:
                    status = step.get("status")
                    mark = "" if status == "ok" else f" ({_cell(str(status))})"
                    step_cells.append(format_duration(step["seconds"]) + mark)
            run_url = record.get("run_url")
            # No characters that would end the link or the table cell early.
            linkable = isinstance(run_url, str) and re.fullmatch(
                r"https://[^\s|()\[\]<>]+", run_url
            )
            run = f"[run]({run_url})" if linkable else ""
            row = [
                target.label,
                summary_cell(record),
                *step_cells,
                _cell(record.get("gpu") or ""),
                _cell(record.get("driver") or ""),
                run,
            ]
            out.append("| " + " | ".join(row) + " |")
        out.append("")
    return "\n".join(out).rstrip() + "\n"


# --------------------------------------------------------------------------
# Self-test
# --------------------------------------------------------------------------


@dataclass
class Fake:
    """A scripted machine: commands, endpoint and clock, with no side effects."""

    fail_at: str | None = None
    unstartable_at: str | None = None
    timeout_at: str | None = None
    engine: str = "lemonade"
    engine_value: object = None
    never_ready: bool = False
    empty_stream: bool = False
    home: Path = Path("/home/u")
    existing: set[Path] = field(default_factory=set)
    on_path: dict[str, str] = field(default_factory=dict)
    env: dict[str, str] = field(default_factory=lambda: {"PATH": "/usr/bin"})
    windows: bool = False
    t: float = 0.0
    commands: list[list[str]] = field(default_factory=list)
    paths: list[str] = field(default_factory=list)
    status_urls: list[str] = field(default_factory=list)
    out: Path | None = None
    record_at_stop: dict | None = None
    served: str = "qwen"
    served_id: str | None = None
    listed_ids: list[str] = field(default_factory=lambda: ["Qwen3-0.6B-GGUF"])
    stream_errors: int = 0
    requested_models: list[str] = field(default_factory=list)
    bad_examine: bool = False
    services_list_fails: bool = False
    services_list_hangs: bool = False
    stop_fails: bool = False
    stop_unstartable: bool = False
    timeouts: list[tuple[list[str], float]] = field(default_factory=list)
    log: str = ""

    @staticmethod
    def step_of(argv: list[str]) -> str | None:
        """The step whose own command `argv` is (not a follow-up check)."""
        rest = argv[1:]
        if argv[0] in ("sh", "powershell.exe") or rest == ["version"]:
            return "install-cli"
        if rest == ["examine", "--json"]:
            return "examine"
        if rest[:2] == ["install", "sdk"]:
            return "install-sdk"
        if rest[:1] == ["serve"]:
            return "serve"
        return None

    def run(
        self, argv: list[str], timeout: float, env: Mapping[str, str]
    ) -> CommandResult:
        self.commands.append(argv)
        self.paths.append(env.get("PATH", ""))
        self.timeouts.append((argv, timeout))
        if argv[1:3] == ["services", "stop"] and self.out is not None:
            self.record_at_stop = json.loads(self.out.read_text(encoding="utf-8"))
        step = self.step_of(argv)
        self.t += 60
        if step and step == self.timeout_at:
            self.t += timeout
            return CommandResult(None, "", timed_out=True)
        if step and step == self.unstartable_at:
            raise FileNotFoundError(2, "No such file", f"{self.home}/.local/bin/rocm")
        if step and step == self.fail_at:
            return CommandResult(1, "boom\n")
        if argv[1:2] == ["serve"]:
            self.served = argv[2]
        if self.services_list_fails and argv[1:3] == ["services", "list"]:
            return CommandResult(2, "")
        if self.services_list_hangs and argv[1:3] == ["services", "list"]:
            return CommandResult(None, "", timed_out=True)
        if self.stop_fails and argv[1:3] == ["services", "stop"]:
            return CommandResult(1, "")
        if self.stop_unstartable and argv[1:3] == ["services", "stop"]:
            raise FileNotFoundError(2, "No such file", "rocm")
        return CommandResult(0, self.output_for(argv))

    def output_for(self, argv: list[str]) -> str:
        """What a healthy machine prints for `argv`."""
        if argv[0] in ("sh", "powershell.exe"):
            sep = "\\" if self.windows else "/"
            return (
                "\x1b[1m==>\x1b[0m rocm-cli installer\n  repo: ROCm/rocm-cli\n"
                f"  channel: release\n  install_dir: {self.home}{sep}.local{sep}bin\n"
            )
        examine = {
            "gpus": [{"name": "Radeon 8060S", "is_amd": True}],
            "summary": {
                "detected_gfx_target": "gfx1151",
                "kernel": "6.14.0",
                "effective_default_engine": self.engine_value or self.engine,
                "driver": "x" if self.bad_examine else {"windows": None},
            },
        }
        service = {
            "service_id": "svc-1",
            "model_ref": self.served,
            "canonical_model_id": "Qwen3-0.6B-GGUF",
            "endpoint_url": "http://127.0.0.1:11435/v1",
        }
        if self.served_id:
            service["served_model_id"] = self.served_id
        # A second, unrelated service: the one `rocm serve` started is found
        # by its model, not by being the only one listed.
        other = {**service, "service_id": "svc-0", "model_ref": "other-model"}
        services = [other, service]
        canned = {
            ("version",): "rocm-cli 0.9.1\nROCm SDK: not installed\n",
            ("examine", "--json"): json.dumps(examine),
            ("examine",): "  active_runtime_status: ready\n",
            ("services", "list", "--json"): json.dumps(services),
        }
        return canned.get(tuple(argv[1:]), "")

    def io(self) -> Io:
        def exists(path: Path) -> bool:
            return path in self.existing

        def which(name: str, _path: str) -> str | None:
            return self.on_path.get(name)

        def get_status(url: str) -> int | None:
            self.status_urls.append(url)
            self.t += 1
            return 503 if self.never_ready else 200

        def stream(_url: str, model: str, _timeout: float) -> str | None:
            self.t += 2
            self.requested_models.append(model)
            if self.stream_errors:
                self.stream_errors -= 1
                raise StreamError("HTTP 503", retry=True)
            return None if self.empty_stream else "ROCm"

        def sleep(secs: float) -> None:
            self.t += secs

        return Io(
            env=self.env,
            home=self.home,
            windows=self.windows,
            run=self.run,
            exists=exists,
            which=which,
            get_status=get_status,
            get_json=lambda _url: {"data": [{"id": i} for i in self.listed_ids]},
            stream=stream,
            clock=lambda: self.t,
            sleep=sleep,
            now=lambda: dt.datetime(2026, 11, 22, 12, tzinfo=dt.timezone.utc),  # noqa: UP017
        )


def _measure_fake(fake: Fake, platform: str = "strix-halo-ubuntu") -> tuple[int, dict]:
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "record.json"
        fake.out = out
        # Swallow the job-log lines: an `::error::` printed here would become a
        # failure annotation on the CI job that runs the self-test.
        log = StringIO()
        with contextlib.redirect_stdout(log):
            code = measure(platform, out, fake.io())
        fake.log = log.getvalue()
        return code, json.loads(out.read_text(encoding="utf-8"))


def _measure_fake_log(fake: Fake) -> str:
    _measure_fake(fake)
    return fake.log


def _quickstart_text(repo: Path) -> str:
    readme = (repo / "README.md").read_text(encoding="utf-8").replace("\r\n", "\n")
    return readme.split("## Quickstart", 1)[1].split("\n## ", 1)[0]


def _self_test_differences(repo: Path) -> None:
    """Every entry of QUICKSTART_DIFFERENCES holds for what `measure` runs, and
    for the README text it contrasts with."""
    quickstart = _quickstart_text(repo)

    def line(command: str) -> bool:
        return re.search(rf"^\s*{re.escape(command)}\s*$", quickstart, re.M) is not None

    pinned: set[str] = set()
    fake = Fake()
    code, record = _measure_fake(fake)
    assert code == 0, record
    commands = fake.commands
    rocm = commands[1][0]
    install_dir = Path(rocm).parent

    sdk = [rocm, "install", "sdk", "--yes"]
    assert sdk in commands, commands
    assert line("rocm install sdk"), (
        "the Quickstart no longer runs plain `rocm install sdk`"
    )
    pinned.add("install-sdk-yes")

    at_sdk = commands.index(sdk)
    assert commands.index([rocm, "examine", "--json"]) < at_sdk, commands
    assert [rocm, "examine"] in commands[at_sdk + 1 :], commands
    assert line("rocm examine"), "the Quickstart no longer runs plain `rocm examine`"
    pinned.add("examine-json")

    assert fake.paths[0] == fake.env["PATH"], fake.paths[0]
    for argv, path in zip(commands[1:], fake.paths[1:], strict=True):
        assert Path(path.split(os.pathsep)[0]) == install_dir, (argv, path)
    assert "open a new terminal" in quickstart
    pinned.add("path-prepend")

    at_serve = commands.index([rocm, "serve", "qwen"])
    assert [rocm, "services", "list", "--json"] in commands[at_serve + 1 :], commands
    assert fake.status_urls[0] == "http://127.0.0.1:11435/v1/models", fake.status_urls
    pinned.add("serve-wait")

    assert not any(argv[1:2] == ["chat"] for argv in commands), commands
    assert "rocm chat --provider local --model qwen" in quickstart
    pinned.add("no-rocm-chat")

    stop = [rocm, "services", "stop", "svc-1", "--yes"]
    assert commands[-1] == stop, commands[-1]
    assert fake.record_at_stop is not None
    assert fake.record_at_stop["outcome"] == "measured", "the stop was timed"
    assert "rocm services stop <service-id> --yes" in quickstart
    for broken in (Fake(empty_stream=True), Fake(never_ready=True)):
        _measure_fake(broken)
        assert broken.commands[-1] == stop, broken.commands[-1]
        assert broken.record_at_stop["outcome"] == "stopped", broken.record_at_stop
    never = Fake(never_ready=True)
    _measure_fake(never)
    assert never.commands[-2] == [rocm, "services", "list", "--json"], never.commands
    early = Fake(fail_at="install-sdk")
    _measure_fake(early)
    assert not any(argv[1:3] == ["services", "stop"] for argv in early.commands)
    pinned.add("stop-untimed")

    listed = {key for key, _ in QUICKSTART_DIFFERENCES}
    assert pinned == listed, f"unpinned differences: {listed - pinned}"


def _self_test_measure() -> None:
    code, record = _measure_fake(Fake())
    assert code == 0, record
    assert record["outcome"] == "measured", record
    assert record["rocm_cli_version"] == "0.9.1"
    assert record["channel"] == "release"
    assert record["model"] == "qwen"
    assert record["gpu"] == "Radeon 8060S (gfx1151)", record["gpu"]
    assert record["driver"] == "amdgpu in kernel 6.14.0"
    assert record["week"] == "2026-W47"
    names = [s["name"] for s in record["steps"]]
    assert names == ["clean-check", *TIMED_STEPS], names
    assert all(s["status"] == "ok" for s in record["steps"])
    timed = sum(s["seconds"] for s in record["steps"][1:])
    assert record["total_seconds"] == timed, (record["total_seconds"], timed)
    assert record["in_progress"] is None

    fake = Fake(engine="vllm")
    code, record = _measure_fake(fake)
    assert code == 0 and record["outcome"] == "measured", record
    assert record["model"] == "Qwen/Qwen2.5-1.5B-Instruct", record
    assert any(c[1:] == ["serve", "Qwen/Qwen2.5-1.5B-Instruct"] for c in fake.commands)
    assert record["service_id"] == "svc-1", "picked the wrong listed service"

    # The model the first-token request names: the served id first, then the
    # canonical id, then the first id `GET /models` lists when that is neither.
    for fake, requested in (
        (Fake(), ["Qwen3-0.6B-GGUF"]),
        (Fake(served_id="qwen-served", listed_ids=[]), ["qwen-served"]),
        (Fake(listed_ids=["listed-name"]), ["listed-name"]),
        (Fake(stream_errors=2), ["Qwen3-0.6B-GGUF"] * 3),
    ):
        code, record = _measure_fake(fake)
        assert code == 0 and record["outcome"] == "measured", record
        assert fake.requested_models == requested, fake.requested_models
    assert (
        served_model_name(
            {"served_model_id": "a", "canonical_model_id": "b", "model_ref": "c"}
        )
        == "a"
    )
    assert served_model_name({"served_model_id": " ", "canonical_model_id": "b"}) == "b"
    only = {"model_ref": "x", "endpoint_url": "u"}
    assert pick_service([only], "qwen") is only, "a lone service is the one started"
    assert pick_service([only, {**only, "model_ref": "y"}], "qwen") is None
    assert pick_service("not a list", "qwen") is None

    code, record = _measure_fake(Fake(bad_examine=True))
    assert record["stopped_at"] == "examine", record
    assert (
        record["reason"] == "`rocm examine --json` printed JSON of an unexpected shape"
    )
    fake = Fake(services_list_fails=True)
    code, record = _measure_fake(fake)
    assert record["stopped_at"] == "serve", record
    assert "`rocm services list --json` exited with code 2" in record["reason"], record
    assert (
        "::warning::the server may still be running: "
        "`rocm services list --json` failed, so nothing was stopped" in fake.log
    ), fake.log
    code, record = _measure_fake(Fake(engine_value=["lemonade"]))
    assert record["stopped_at"] == "examine", record
    assert (
        record["reason"] == "`rocm examine --json` printed JSON of an unexpected shape"
    )
    code, record = _measure_fake(Fake(services_list_hangs=True))
    assert record["stopped_at"] == "serve", record
    assert "`rocm services list --json` did not finish" in record["reason"], record
    fake = Fake(stop_unstartable=True)
    code, record = _measure_fake(fake)
    assert code == 0 and record["outcome"] == "measured", record
    assert (
        "::warning::the server may still be running: "
        "a cleanup command could not be run (FileNotFoundError)" in fake.log
    ), fake.log
    # The cleanup's commands fit the budget the job's timeout counts for them.
    fake = Fake(never_ready=True)
    _measure_fake(fake)
    cleanup = [t for argv, t in fake.timeouts if t == CLEANUP_TIMEOUT_SECS]
    assert len(cleanup) == 2, fake.timeouts
    assert sum(cleanup) <= CLEANUP_BUDGET_SECS, (sum(cleanup), CLEANUP_BUDGET_SECS)
    fake = Fake(stop_fails=True)
    code, record = _measure_fake(fake)
    assert code == 0 and record["outcome"] == "measured", record
    assert (
        "::warning::the server may still be running: "
        "`rocm services stop` exited with code 1" in fake.log
    ), fake.log
    assert "::warning::" not in _measure_fake_log(Fake()), "a clean stop warned"

    for step in ("install-cli", "examine", "install-sdk", "serve"):
        code, record = _measure_fake(Fake(fail_at=step))
        assert code == 1, step
        assert record["outcome"] == "stopped", (step, record)
        assert record["stopped_at"] == step, (step, record)
        assert record["total_seconds"] is None
        assert record["steps"][-1] == {
            "name": step,
            "status": "failed",
            "seconds": record["steps"][-1]["seconds"],
        }
        assert "exited with code 1" in record["reason"], record["reason"]
    code, record = _measure_fake(Fake(unstartable_at="examine"))
    assert code == 1 and record["stopped_at"] == "examine", record
    assert record["reason"] == "a command could not be started (FileNotFoundError)"
    code, record = _measure_fake(Fake(timeout_at="install-sdk"))
    assert record["stopped_at"] == "install-sdk"
    assert "1h 00m 00s deadline" in record["reason"], record["reason"]
    code, record = _measure_fake(Fake(never_ready=True))
    assert record["stopped_at"] == "serve", record
    assert "answered 503" in record["reason"], record["reason"]
    code, record = _measure_fake(Fake(empty_stream=True))
    assert record["stopped_at"] == "first-token", record
    assert "without any content" in record["reason"]

    fake = Fake(windows=True, home=Path("C:/Users/u"))
    code, record = _measure_fake(fake, "strix-halo-windows")
    assert code == 0, record
    assert fake.commands[0][:3] == ["powershell.exe", "-NoProfile", "-Command"]
    assert fake.commands[0][3] == WINDOWS_INSTALLER
    assert fake.commands[1][0].endswith("rocm.exe"), fake.commands[1]

    home = Path("/home/u")
    fake = Fake(existing={home / ".rocm"}, on_path={"rocm": "/home/u/.local/bin/rocm"})
    code, record = _measure_fake(fake)
    assert code == 1
    assert record["outcome"] == "not-clean", record
    assert record["found"] == [
        "`rocm` on PATH at ~/.local/bin/rocm",
        "rocm-cli folder ~/.rocm",
    ], record["found"]
    assert [(s["name"], s["status"]) for s in record["steps"]] == [
        ("clean-check", "failed")
    ], record["steps"]
    assert fake.commands == [], "nothing runs on a machine that is not clean"


def _self_test_clean_check() -> None:
    home = Path("/home/u")

    def leftovers(existing: set[Path], env: dict[str, str], windows: bool = False):
        return find_leftovers(
            {"PATH": "", **env}, home, lambda p: p in existing, lambda *_: None, windows
        )

    assert leftovers(set(), {}) == []
    assert leftovers({home / ".cache" / "huggingface"}, {}) == [
        "Hugging Face cache ~/.cache/huggingface"
    ]
    assert leftovers({Path("/data/hf")}, {"HF_HOME": "/data/hf"}) == [
        "Hugging Face cache /data/hf"
    ]
    assert leftovers({home / ".local" / "bin" / "rocmd"}, {}) == [
        "installed binary ~/.local/bin/rocmd"
    ]
    assert leftovers(set(), {"ROCM_CLI_DATA_DIR": "/srv/r"}) == [
        "ROCM_CLI_DATA_DIR is set"
    ]
    assert leftovers({home / ".local" / "bin" / "rocm.exe"}, {}, windows=True) == [
        "installed binary ~/.local/bin/rocm.exe"
    ]
    # uv's own default folders are never read: rocm-cli names uv's cache.
    uv_defaults = {
        home / ".cache" / "uv",
        Path("/x/uv"),
        home / "AppData" / "Local" / "uv" / "cache",
    }
    assert leftovers(uv_defaults, {"XDG_CACHE_HOME": "/x"}) == []
    assert leftovers(uv_defaults, {}, windows=True) == []

    # One case per place the docstring and docs/ci-hardware-testing.md name.
    for name in ("rocm", "rocmd"):
        on_path = find_leftovers(
            {"PATH": "/opt/bin"},
            home,
            lambda _p: False,
            lambda binary, _path, name=name: (
                f"/opt/bin/{binary}" if binary == name else None
            ),
            False,
        )
        assert on_path == [f"`{name}` on PATH at /opt/bin/{name}"], on_path
    assert leftovers({home / ".rocm"}, {}) == ["rocm-cli folder ~/.rocm"]
    for name in ("ROCM_CLI_CONFIG_DIR", "ROCM_CLI_DATA_DIR", "ROCM_CLI_CACHE_DIR"):
        assert leftovers({Path("/srv/r")}, {name: "/srv/r"}) == [
            f"{name} is set",
            "rocm-cli folder /srv/r",
        ], name
    assert leftovers(
        {Path("/opt/rc/rocm"), home / ".local" / "bin" / "rocm"},
        {"ROCM_CLI_INSTALL_DIR": "/opt/rc"},
    ) == ["installed binary /opt/rc/rocm"]
    for name in ("HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE"):
        assert leftovers({Path("/hub")}, {name: "/hub"}) == [
            "Hugging Face cache /hub"
        ], name
    for name in ("UV_CACHE_DIR", "ROCM_CLI_UV_CACHE_DIR"):
        assert leftovers({Path("/uvc")}, {name: "/uvc"}) == ["uv cache /uvc"], name
    assert leftovers({Path("/py")}, {"UV_PYTHON_INSTALL_DIR": "/py"}) == [
        "uv Python folder /py"
    ]
    # Overrides pointing at fresh folders, as the measure jobs set them, while
    # a pool host's caches sit where the overrides no longer point: the
    # default Hugging Face folder is still read (Lemonade looks there), and an
    # inherited UV_CACHE_DIR is not once ROCM_CLI_UV_CACHE_DIR is set.
    hf_default = home / ".cache" / "huggingface"
    fresh = {
        "HF_HOME": "/tmp/run/hf",
        "HF_HUB_CACHE": "/tmp/run/hf/hub",
        "HUGGINGFACE_HUB_CACHE": "/tmp/run/hf/hub",
        "ROCM_CLI_UV_CACHE_DIR": "/tmp/run/uv",
        "UV_CACHE_DIR": "/shared/uv",
    }
    assert leftovers({Path("/shared/uv"), Path("/shared/hf")}, fresh) == []
    assert leftovers({hf_default}, fresh) == ["Hugging Face cache ~/.cache/huggingface"]
    # A blank or whitespace value counts as unset.
    for name in ("UV_CACHE_DIR", "HF_HOME", "ROCM_CLI_UV_BINARY"):
        assert leftovers({Path(" ")}, {name: " "}) == [], name
    assert leftovers(set(), {"ROCM_CLI_UV_BINARY": "/opt/uv"}) == [
        "ROCM_CLI_UV_BINARY is set"
    ]
    # A blank ROCM_CLI_UV_CACHE_DIR falls through to UV_CACHE_DIR, as in rocm-cli.
    assert leftovers(
        {Path("/old/uv")}, {"ROCM_CLI_UV_CACHE_DIR": " ", "UV_CACHE_DIR": "/old/uv"}
    ) == ["uv cache /old/uv"]
    # The same folder named twice is reported once.
    assert leftovers({hf_default}, {"HF_HOME": str(hf_default)}) == [
        "Hugging Face cache ~/.cache/huggingface"
    ]


def _self_test_publish() -> None:
    ubuntu = Target("strix-halo-ubuntu", "x", lane="measure-strix-ubuntu")
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        wiki = root / "wiki"
        wiki.mkdir()
        records = root / "records"
        _, measured = _measure_fake(Fake())
        _, stopped = _measure_fake(Fake(fail_at="install-sdk"))
        (records / "itft-record-strix-halo-ubuntu").mkdir(parents=True)
        (records / "itft-record-strix-halo-ubuntu" / "record.json").write_text(
            json.dumps(measured), encoding="utf-8"
        )
        (records / "itft-record-strix-halo-windows").mkdir(parents=True)
        (records / "itft-record-strix-halo-windows" / "record.json").write_text(
            json.dumps({**stopped, "platform": "strix-halo-windows"}), encoding="utf-8"
        )
        lanes = {
            "measure-strix-ubuntu": {"result": "success"},
            "measure-strix-windows": {"result": "failure"},
        }
        publish(wiki, records, lanes, "2026-W47", "https://example.invalid/run/1")
        history = load_history(wiki)
        assert set(history["2026-W47"]) == {t.id for t in TARGETS}
        page = (wiki / PAGE_NAME).read_text(encoding="utf-8")
        week47 = next(
            line for line in page.splitlines() if line.startswith("| 2026-W47")
        )
        assert "rocm-cli 0.9.1, release channel, model `qwen`" in week47, week47
        assert "stopped at `install-sdk`" in week47, week47
        assert week47.count(f"not measured: {NO_WEEKLY_RUN}") == 2, week47
        frozen = {
            p: p.read_bytes() for p in (wiki / HISTORY_DIR / "2026-W47").iterdir()
        }

        # Next week: the earlier week's records and row stay exactly as they were.
        lanes_next = {"measure-strix-windows": {"result": "abandoned"}}
        publish(wiki, root / "none", lanes_next, "2026-W48", None)
        page = (wiki / PAGE_NAME).read_text(encoding="utf-8")
        rows = [line for line in page.splitlines() if line.startswith("| 2026-W")]
        assert [r.split(" |")[0] for r in rows] == ["| 2026-W48", "| 2026-W47"], rows
        assert rows[1] == week47, "an earlier week's row changed"
        for path, data in frozen.items():
            assert path.read_bytes() == data, f"{path} changed"
        assert "stopped at `runner`: no runner took the job" in rows[0], rows[0]
        assert "stopped at `runner`: the run had no job" in rows[0], rows[0]

        # A re-run in the same week replaces that week's records.
        publish(wiki, records, lanes, "2026-W48", None)
        rows = [
            line
            for line in (wiki / PAGE_NAME).read_text(encoding="utf-8").splitlines()
            if line.startswith("| 2026-W")
        ]
        assert len(rows) == 2, rows
        assert "rocm-cli 0.9.1" in rows[0], rows[0]
        assert rows[1] == week47

    # A job killed mid-step left its in-progress record.
    killed = {"platform": ubuntu.id, "outcome": "running", "in_progress": "serve"}
    resolved = week_record(ubuntu, "2026-W01", killed, "cancelled", None)
    assert resolved["outcome"] == "stopped"
    assert resolved["stopped_at"] == "serve"
    assert "result: cancelled" in resolved["reason"]
    assert "`serve` was running" in resolved["reason"]
    missing = week_record(ubuntu, "2026-W01", None, "failure", None)
    assert missing["outcome"] == "stopped" and missing["stopped_at"] is None
    assert "without leaving a record" in summary_cell(missing)
    unknown = week_record(ubuntu, "2026-W01", None, None, None)
    assert "could not be read" in unknown["reason"]
    not_clean = {"outcome": "not-clean", "found": ["rocm-cli folder ~/.rocm"]}
    assert summary_cell(not_clean) == (
        "not measured: the machine was not clean (found: rocm-cli folder ~/.rocm)"
    )
    assert summary_cell({"outcome": "stopped", "reason": "a | b"}).endswith("a \\| b")

    assert summary_cell({"outcome": "not-clean", "found": []}) == (
        "not measured: the machine was not clean (found: nothing named)"
    )
    no_lane = Target("mi300x-ubuntu", "y")
    for lane, target in ((None, no_lane), ("abandoned", ubuntu)):
        resolved = week_record(target, "2026-W01", None, lane, "https://r/1")
        assert resolved["run_url"] == "https://r/1", resolved

    # Two records for one platform: the newer one wins, and one without a
    # start time loses.
    with tempfile.TemporaryDirectory() as tmp:
        records = Path(tmp)
        for name, started in (
            ("a", "2026-01-02T00:00:00"),
            ("b", None),
            ("c", "2026-01-01T00:00:00"),
        ):
            (records / f"{name}.json").write_text(
                json.dumps({"platform": ubuntu.id, "started_at": started, "tag": name}),
                encoding="utf-8",
            )
        assert load_run_records(records)[ubuntu.id]["tag"] == "a"
        # An artifact of a shape the page cannot render is skipped, not compared.
        (records / "d.json").write_text(
            json.dumps({"platform": ubuntu.id, "started_at": 5, "tag": "d"}),
            encoding="utf-8",
        )
        log = StringIO()
        with contextlib.redirect_stdout(log):
            assert load_run_records(records)[ubuntu.id]["tag"] == "a"
        assert "`started_at` is not text" in log.getvalue(), log.getvalue()

    # A step that did not end ok shows its status; record text cannot break
    # the table or add a link.
    row_record = {
        "outcome": "stopped",
        "stopped_at": "a`|b",
        "reason": "r",
        "steps": [{"name": "serve", "seconds": 5, "status": "a|b"}],
        "run_url": "https://x/a|b)[evil](http://e",
    }
    page = render_page({"2026-W05": {"strix-halo-ubuntu": row_record}})
    row = next(
        line for line in page.splitlines() if line.startswith(f"| {TARGETS[1].label} |")
    )
    assert "5s (a\\|b)" in row, row
    assert "evil" not in row and "](" not in row, row
    header = next(line for line in page.splitlines() if line.startswith("| Platform |"))
    unescaped = re.compile(r"(?<!\\)\|")
    assert len(unescaped.findall(row)) == len(unescaped.findall(header)), row
    assert "stopped at `a'\\|b`" in row, row
    assert "[run](https://example.invalid/r)" in render_page(
        {
            "2026-W05": {
                "strix-halo-ubuntu": {
                    "outcome": "stopped",
                    "run_url": "https://example.invalid/r",
                }
            }
        }
    )

    # A record of a shape the page cannot render is skipped with a warning,
    # one bad field at a time, and the rest of the history still renders.
    bad_shapes = {
        "started_at": {"started_at": 5},
        "total_seconds": {"outcome": "measured", "total_seconds": float("nan")},
        "infinite": {"outcome": "measured", "total_seconds": float("inf")},
        "gpu": {"gpu": {"name": "x"}},
        "driver": {"driver": 3},
        "found": {"outcome": "not-clean", "found": [1]},
        "steps": {"steps": 5},
        "step-seconds": {"steps": [{"name": "serve", "seconds": float("nan")}]},
        "step-status": {"steps": [{"name": "serve", "seconds": 1, "status": 2}]},
        "bool-seconds": {"outcome": "measured", "total_seconds": True},
        "list": [1],
    }
    for name, shape in bad_shapes.items():
        assert record_problem(shape), name
    assert record_problem({"platform": "p", "steps": [], "found": []}) is None
    with tempfile.TemporaryDirectory() as tmp:
        wiki = Path(tmp)
        week = wiki / HISTORY_DIR / "2026-W04"
        week.mkdir(parents=True)
        for name, shape in bad_shapes.items():
            (week / f"{name}.json").write_text(json.dumps(shape), encoding="utf-8")
        (week / f"{ubuntu.id}.json").write_text(
            json.dumps({"outcome": "stopped", "reason": "kept"}), encoding="utf-8"
        )
        log = StringIO()
        with contextlib.redirect_stdout(log):
            history = load_history(wiki)
            render_page(history)
        assert list(history["2026-W04"]) == [ubuntu.id], history
        assert log.getvalue().count("::warning::skipping record") == len(bad_shapes)
        assert "not a JSON object" in log.getvalue()

    # A lane entry the settle job never writes does not hide the record.
    with tempfile.TemporaryDirectory() as tmp:
        wiki, records = Path(tmp) / "wiki", Path(tmp) / "records"
        wiki.mkdir()
        records.mkdir()
        _, measured = _measure_fake(Fake())
        (records / "r.json").write_text(json.dumps(measured), encoding="utf-8")
        with contextlib.redirect_stdout(StringIO()):
            publish(wiki, records, {"measure-strix-ubuntu": {}}, "2026-W06", None)
        kept = load_history(wiki)["2026-W06"][ubuntu.id]
        assert kept["outcome"] == "measured", kept

    # Records the page is regenerated from may be hand-edited or half-written.
    timeless = {"outcome": "measured", "total_seconds": None}
    assert summary_cell(timeless) == (
        "not measured: the record says measured but holds no time"
    )
    piped = {"outcome": "measured", "total_seconds": 60, "model": "a|b"}
    assert "model `a\\|b`" in summary_cell(piped), summary_cell(piped)
    ticked = {"outcome": "measured", "total_seconds": 1, "model": "a`b"}
    assert "model `a'b`" in summary_cell(ticked), summary_cell(ticked)
    page = render_page(
        {
            "2026-W02": {
                "strix-halo-ubuntu": {
                    **timeless,
                    "steps": [{"name": "serve", "seconds": "x"}],
                    "run_url": "javascript:alert(1)",
                },
                "strix-halo-windows": {**piped, "run_url": "https://example.invalid/r"},
            }
        }
    )
    assert "javascript:" not in page, "a run URL that is not https was linked"
    assert "[run](https://example.invalid/r)" in page
    log = StringIO()
    with contextlib.redirect_stdout(log):
        assert parse_lane_results("") is None
        assert parse_lane_results("{not json") is None
        assert parse_lane_results("[1]") is None
        assert parse_lane_results('{"a": {"result": "success"}}') == {
            "a": {"result": "success"}
        }
    assert log.getvalue().count("::warning::the lane results are not") == 2
    with tempfile.TemporaryDirectory() as tmp:
        wiki = Path(tmp)
        week = wiki / HISTORY_DIR / "2026-W03"
        week.mkdir(parents=True)
        (week / "mi300x-ubuntu.json").write_text("{half", encoding="utf-8")
        log = StringIO()
        with contextlib.redirect_stdout(log):
            publish(wiki, None, {"measure-strix-ubuntu": "odd"}, "2026-W03", None)
        assert "::warning::skipping unreadable record" not in log.getvalue(), (
            "publish rewrote this week's records, so none is unreadable"
        )
        (week / "strix-halo-wsl2.json").write_text("{half", encoding="utf-8")
        with contextlib.redirect_stdout(log):
            history = load_history(wiki)
        assert "::warning::skipping unreadable record" in log.getvalue()
        assert "strix-halo-wsl2" not in history["2026-W03"]
        ubuntu_record = history["2026-W03"]["strix-halo-ubuntu"]
        assert ubuntu_record["stopped_at"] == "runner", ubuntu_record


def _self_test_against_repo(repo: Path) -> None:
    """The commands and deadlines here agree with README.md and the workflow."""

    def read(name: Path | str) -> str:
        return (repo / name).read_text(encoding="utf-8").replace("\r\n", "\n")

    readme = read("README.md")
    for line in (LINUX_INSTALLER, WINDOWS_INSTALLER):
        assert f"\n{line}\n" in readme, f"README.md no longer documents `{line}`"
    quickstart = readme.split("## Quickstart", 1)[1].split("\n## ", 1)[0]
    for command in ["rocm install sdk", "rocm examine", "rocm version"] + [
        f"rocm serve {model}" for model in QUICKSTART_MODELS.values()
    ]:
        assert command in quickstart, f"the Quickstart no longer runs `{command}`"
    for engine in QUICKSTART_MODELS:
        assert f"`{engine}`" in quickstart, f"the Quickstart no longer names {engine}"
    for installer in ("install.sh", "install.ps1"):
        text = read(installer)
        for key in ("install_dir", "channel"):
            assert f'"{key}: ' in text or f'"  {key}: ' in text, (
                f"{installer} no longer prints `{key}:`, which measure reads"
            )
    workflow = read(WORKFLOW_FILE)
    budget = sum(STEP_DEADLINE_SECS.values()) + CLEANUP_BUDGET_SECS + JOB_SLACK_SECS
    for target in TARGETS:
        if not target.lane:
            continue
        block = workflow.split(f"\n  {target.lane}:\n", 1)
        assert len(block) == 2, f"{WORKFLOW_FILE} has no job `{target.lane}`"
        body = re.split(r"\n  [a-z0-9-]+:\n", block[1], maxsplit=1)[0]
        assert f"name: {target.lane_name}\n" in body, (
            f"`{target.lane}` is not named `{target.lane_name}`"
        )
        assert f"--platform {target.id}" in body, (
            f"`{target.lane}` measures another platform"
        )
        minutes = re.search(r"^    timeout-minutes: (\d+)", body, re.MULTILINE)
        assert minutes, f"`{target.lane}` has no timeout-minutes"
        assert int(minutes.group(1)) * 60 >= budget, (
            f"`{target.lane}` times out after {minutes.group(1)} minutes, before its "
            f"steps' deadlines, cleanup and slack ({budget // 60} minutes) can run out"
        )


def _pid_alive(pid: int) -> bool:
    """Whether process `pid` is still running."""
    if os.name == "nt":
        import ctypes  # noqa: PLC0415 - Windows only
        from ctypes import wintypes  # noqa: PLC0415 - Windows only

        kernel32 = ctypes.windll.kernel32  # type: ignore[attr-defined]
        kernel32.OpenProcess.restype = wintypes.HANDLE
        kernel32.OpenProcess.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
        kernel32.GetExitCodeProcess.restype = wintypes.BOOL
        kernel32.GetExitCodeProcess.argtypes = (
            wintypes.HANDLE,
            ctypes.POINTER(wintypes.DWORD),
        )
        kernel32.CloseHandle.restype = wintypes.BOOL
        kernel32.CloseHandle.argtypes = (wintypes.HANDLE,)
        # PROCESS_QUERY_LIMITED_INFORMATION; an exited process reads as gone
        # here even while a handle keeps its object alive.
        handle = kernel32.OpenProcess(0x1000, False, pid)
        if not handle:
            return False
        code = wintypes.DWORD()
        ok = kernel32.GetExitCodeProcess(handle, ctypes.byref(code))
        kernel32.CloseHandle(handle)
        return bool(ok) and code.value == 259  # STILL_ACTIVE
    stat = Path(f"/proc/{pid}/stat")
    if stat.exists():
        # Linux: a zombie (state Z) has exited and only waits to be reaped,
        # which in a container without an init may never happen; count it gone.
        with contextlib.suppress(OSError):
            return stat.read_text().rsplit(")", 1)[1].split()[0] != "Z"
        return False
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    return True


def _wait_for_pid_file(path: Path, secs: float = 10) -> int:
    deadline = time.monotonic() + secs
    while time.monotonic() < deadline:
        with contextlib.suppress(OSError, ValueError):
            return int(path.read_text())
        time.sleep(0.05)
    raise AssertionError(f"the test child never wrote {path}")


def _end_pid(pid: int) -> None:
    command = kill_tree_command(pid, os.name == "nt")
    if command:
        subprocess.run(command, capture_output=True, check=False)
    else:
        with contextlib.suppress(OSError):
            os.kill(pid, signal.SIGKILL)


# A child that starts a long-sleeping grandchild sharing its output pipes and
# writes the grandchild's pid to argv[1]. Then, by argv[2]: "stay" sleeps,
# "leave" exits at once, leaving the grandchild holding the pipes, and "reap"
# kills and reaps the grandchild before exiting (the same work, nothing held).
_SPAWNER = (
    "import subprocess, sys, time\n"
    "g = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'],"
    " stdout=sys.stdout, stderr=sys.stderr)\n"
    "open(sys.argv[1], 'w').write(str(g.pid))\n"
    "print('spawned', flush=True)\n"
    "if sys.argv[2] == 'stay':\n"
    "    time.sleep(60)\n"
    "elif sys.argv[2] == 'reap':\n"
    "    g.kill()\n"
    "    g.wait()\n"
)


def _self_test_processes() -> None:
    """`run_command` against real child processes, on whichever OS runs it."""
    env = dict(os.environ)
    log = StringIO()
    with contextlib.redirect_stdout(log):
        result = run_command(
            [
                sys.executable,
                "-c",
                "import sys, json; print(json.dumps({'a': 1}));"
                " print('warning: noise', file=sys.stderr); sys.exit(3)",
            ],
            30,
            env,
        )
    assert result.returncode == 3 and not result.timed_out, result
    assert json.loads(result.output) == {"a": 1}, result.output
    # A line of its own: the echoed command line also contains the text.
    assert "warning: noise" in log.getvalue().splitlines(), (
        "stderr was not echoed to the job log"
    )

    with tempfile.TemporaryDirectory() as tmp:
        # A timeout kills the command and the child it started. The run goes
        # on a thread so the child can be seen alive before the kill, which is
        # what shows `_pid_alive` can tell the two states apart.
        pid_file = Path(tmp) / "stay.pid"
        outcome: list[CommandResult] = []

        def run_until_timeout() -> None:
            with contextlib.redirect_stdout(StringIO()):
                outcome.append(
                    run_command(
                        [sys.executable, "-c", _SPAWNER, str(pid_file), "stay"],
                        10,
                        env,
                    )
                )

        runner = threading.Thread(target=run_until_timeout, daemon=True)
        runner.start()
        grandchild = _wait_for_pid_file(pid_file, secs=10)
        try:
            assert _pid_alive(grandchild), "the test child is not running yet"
            runner.join(10 + KILL_WAIT_SECS)
            assert outcome and outcome[0].timed_out, outcome
            gone_by = time.monotonic() + 10
            while _pid_alive(grandchild) and time.monotonic() < gone_by:
                time.sleep(0.1)
            assert not _pid_alive(grandchild), (
                "a timed-out command's own child survived: the kill did not "
                "reach the process group (Linux) or tree (Windows)"
            )
        finally:
            _end_pid(grandchild)

        # A kill that does not take (here `_kill_tree` replaced by a no-op)
        # still ends the wait: after KILL_WAIT_SECS the command itself is
        # killed, so the step cannot outlast its deadline for good.
        module = globals()
        saved = module["_kill_tree"], module["KILL_WAIT_SECS"]
        module["_kill_tree"], module["KILL_WAIT_SECS"] = (lambda _proc: None), 1
        try:
            started = time.monotonic()
            with contextlib.redirect_stdout(StringIO()):
                result = run_command(
                    [sys.executable, "-c", "import time; time.sleep(60)"], 1, env
                )
            assert result.timed_out and result.returncode is not None, result
            assert time.monotonic() - started < 20, "the failed kill held the wait"
        finally:
            module["_kill_tree"], module["KILL_WAIT_SECS"] = saved

        # A background child that keeps the pipes open after the command
        # exited holds the step no longer than the grace period. Measured
        # against the same spawner with no child left behind, so a slow
        # runner's start-up time cancels out.
        def timed(mode: str, name: str) -> tuple[float, CommandResult]:
            started = time.monotonic()
            with contextlib.redirect_stdout(StringIO()):
                ran = run_command(
                    [sys.executable, "-c", _SPAWNER, str(Path(tmp) / name), mode],
                    60,
                    env,
                )
            return time.monotonic() - started, ran

        baseline, _ = timed("reap", "reap.pid")
        elapsed, result = timed("leave", "leave.pid")
        grandchild = _wait_for_pid_file(Path(tmp) / "leave.pid")
        try:
            assert result.returncode == 0 and not result.timed_out, result
            assert "spawned" in result.output, result.output
            # A literal bound, not one derived from PIPE_GRACE_SECS, so raising
            # the grace fails here. Both runs start the same processes, so the
            # difference is the grace (0.5 s) plus scheduling noise; 4 s leaves
            # a loaded runner 3.5 s of that and stays under the 5 s wait this
            # guards against, which a held pipe makes a floor, not an estimate.
            held = elapsed - baseline
            assert held < 4.0, f"run_command waited {held:.1f}s longer on a held pipe"
        finally:
            _end_pid(grandchild)


def _self_test_platform_helpers() -> None:
    """The Windows-only decisions, as pure functions, checked on every OS."""
    assert kill_tree_command(42, windows=True) == [
        "taskkill",
        "/PID",
        "42",
        "/T",
        "/F",
    ]
    assert kill_tree_command(42, windows=False) is None
    assert process_group_kwargs(windows=True) == {
        "creationflags": WINDOWS_NEW_PROCESS_GROUP
    }
    assert process_group_kwargs(windows=False) == {"start_new_session": True}
    if os.name == "nt":
        assert subprocess.CREATE_NEW_PROCESS_GROUP == WINDOWS_NEW_PROCESS_GROUP

    def fold(entry: str) -> str:
        return entry.rstrip("\\/").lower()

    assert (
        path_without(
            r"C:\Py312;C:\py312\Scripts\;C:\Windows;;C:\Users\u\.local\bin",
            [r"c:\py312", r"C:\Py312\Scripts"],
            ";",
            fold,
        )
        == r"C:\Windows;C:\Users\u\.local\bin"
    )
    assert (
        path_without("/usr/bin:/opt/py/bin", ["/opt/py/bin"], ":", fold) == "/usr/bin"
    )

    # The normaliser `real_io` really uses: another spelling of the same folder
    # (a `..` detour, a trailing separator, and on Windows other letter case)
    # is dropped, a different folder is kept.
    with tempfile.TemporaryDirectory() as tmp:
        own = Path(tmp).resolve() / "Py312"
        (own / "Scripts").mkdir(parents=True)
        other = Path(tmp).resolve() / "other"
        other.mkdir()
        spellings = [str(own / "Scripts" / ".."), str(own) + os.sep]
        if os.name == "nt":
            spellings.append(str(own).upper())
        kept = path_without(
            os.pathsep.join([*spellings, str(other)]),
            [str(own), str(own / "Scripts")],
            os.pathsep,
            path_key,
        )
        assert kept == str(other), kept


def _self_test_http() -> None:
    """The endpoint calls against a real HTTP server on 127.0.0.1."""
    import http.server  # noqa: PLC0415 - only the self-test serves HTTP

    seen: list[dict] = []

    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, *_args: object) -> None:
            pass

        def do_GET(self) -> None:
            if self.path == "/v1/models":
                body = json.dumps({"data": [{"id": "ok"}]}).encode()
                self.send_response(200)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            else:
                self.send_error(503 if self.path == "/v1/busy" else 404)

        def do_POST(self) -> None:
            request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            seen.append(request)
            model = request.get("model")
            if model in ("busy", "bad"):
                self.send_error(503 if model == "busy" else 400)
                return
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            events = [{"choices": [{"delta": {"role": "assistant"}}]}]
            if model == "ok":
                events.append({"choices": [{"delta": {"content": ""}}]})
                events.append({"choices": [{"delta": {"content": "Hi"}}]})
            for event in events:
                self.wfile.write(f"data: {json.dumps(event)}\n\n".encode())
                self.wfile.flush()
            self.wfile.write(b"data: [DONE]\n\n")

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_address[1]}/v1"
    try:
        assert http_status(f"{base}/models") == 200
        assert http_status(f"{base}/busy") == 503
        assert http_json(f"{base}/models") == {"data": [{"id": "ok"}]}
        url = f"{base}/chat/completions"
        assert stream_first_token(url, "ok", 10) == "Hi"
        assert seen[-1]["stream"] is True and seen[-1]["model"] == "ok", seen[-1]
        assert stream_first_token(url, "empty", 10) is None
        for model, retry in (("busy", True), ("bad", False)):
            try:
                stream_first_token(url, model, 10)
            except StreamError as error:
                assert error.retry is retry, (model, error)
            else:
                raise AssertionError(f"{model}: an error status was not raised")
    finally:
        server.shutdown()
        server.server_close()
    assert http_status(f"{base}/models") is None, "nothing listens there any more"
    try:
        stream_first_token(f"{base}/chat/completions", "ok", 5)
    except StreamError as error:
        assert error.retry, error
    else:
        raise AssertionError("a closed port did not raise")


def self_test() -> None:
    assert iso_week(dt.date(2026, 12, 31)) == "2026-W53"
    assert iso_week(dt.date(2027, 1, 1)) == "2026-W53"
    assert iso_week(dt.date(2027, 1, 4)) == "2027-W01"
    assert format_duration(45) == "45s"
    assert format_duration(725.4) == "12m 05s"
    assert format_duration(3723) == "1h 02m 03s"
    assert first_content(['data: {"choices":[{"delta":{"role":"assistant"}}]}']) is None
    assert (
        first_content(
            [
                ": keep-alive",
                'data: {"choices":[{"delta":{"content":""}}]}',
                'data: {"choices":[{"delta":{"content":"Hi"}}]}',
            ]
        )
        == "Hi"
    )
    assert first_content(["data: [DONE]", 'data: {"choices":[]}']) is None
    assert set(STEP_DEADLINE_SECS) == {"clean-check", *TIMED_STEPS}
    _self_test_platform_helpers()
    _self_test_processes()
    _self_test_http()
    _self_test_clean_check()
    _self_test_measure()
    _self_test_publish()
    repo = Path(__file__).resolve().parent.parent
    _self_test_against_repo(repo)
    _self_test_differences(repo)
    print("install-to-first-token self-test: ok")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--self-test", action="store_true")
    sub = parser.add_subparsers(dest="command")
    m = sub.add_parser("measure", help="time the Quickstart on this machine")
    m.add_argument(
        "--platform", required=True, choices=[t.id for t in TARGETS if t.lane]
    )
    m.add_argument("--out", type=Path, required=True, help="where to write the record")
    p = sub.add_parser("publish", help="write this week's records and the page")
    p.add_argument("--wiki", type=Path, required=True, help="the wiki checkout")
    p.add_argument("--records", type=Path, help="folder of downloaded records")
    p.add_argument(
        "--lane-results",
        default="",
        help="the settle job's lane_results JSON; empty when it could not be read",
    )
    p.add_argument("--week", help="ISO week (YYYY-Www); default: the current one")
    p.add_argument("--run-url")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return 0
    if args.command == "measure":
        # The commands' output is echoed to the job log; on a Windows runner
        # stdout is a pipe in the ANSI code page, which cannot encode every
        # character the installer prints.
        if hasattr(sys.stdout, "reconfigure"):
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        return measure(args.platform, args.out, real_io())
    if args.command == "publish":
        lane_results = parse_lane_results(args.lane_results)
        week = args.week or iso_week(utc_now().date())
        if not re.fullmatch(r"\d{4}-W\d{2}", week):
            parser.error(f"--week must look like 2026-W48, got {week!r}")
        publish(args.wiki, args.records, lane_results, week, args.run_url)
        return 0
    parser.error("give a command (measure, publish) or --self-test")
    return 2


if __name__ == "__main__":
    sys.exit(main())
