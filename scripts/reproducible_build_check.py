#!/usr/bin/env python3
# Copyright © Advanced Micro Devices, Inc., or its affiliates.
#
# SPDX-License-Identifier: MIT

"""Compare two independent builds of the Linux release binaries byte for byte.

The ``reproducible-build`` workflow builds ``rocm`` and ``rocmd`` twice, from
two checkouts in different places with different ``CARGO_HOME`` and
``RUSTUP_HOME`` paths, in the manylinux container ``release.yml`` builds in.
Each build writes a manifest of SHA-256 digests (``manifest``); this script then
compares the two manifests (``compare``) and fails unless every named binary is
present in both and has the same digest in both.

A manifest uses the ``sha256sum`` line format, ``<hex digest>  <name>``, so
either side can be checked by hand with ``sha256sum -c``.

What it fails on:

* a binary whose digest differs between the two builds;
* a named binary missing from either manifest, or an unnamed one present,
  so a build that silently produced nothing, or the wrong set, cannot pass;
* a malformed line, a duplicated name or an empty manifest.

What it does not cover: why two builds differ (compare the uploaded binaries
with a tool such as diffoscope), the Windows build, and the archive
``cargo xtask package`` makes around the binaries. See docs/release-trust.md.
"""

from __future__ import annotations

import argparse
import hashlib
import re
import sys
import tempfile
from pathlib import Path

MANIFEST_LINE = re.compile(r"^(?P<digest>[0-9a-f]{64})  (?P<name>[^/\s]+)$")


class ManifestError(Exception):
    """A manifest that cannot be read as one digest per named binary."""


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_manifest(bin_dir: Path, names: list[str]) -> str:
    """The manifest text for ``names`` in ``bin_dir``, in the order given.

    A missing or empty binary raises [`ManifestError`]: an empty file hashes
    the same in both builds and would otherwise pass the comparison.
    """
    lines = []
    for name in names:
        path = bin_dir / name
        if not path.is_file():
            raise ManifestError(f"{path} does not exist or is not a file")
        if path.stat().st_size == 0:
            raise ManifestError(f"{path} is empty")
        lines.append(f"{sha256_file(path)}  {name}")
    return "\n".join(lines) + "\n"


def parse_manifest(text: str, label: str) -> dict[str, str]:
    entries: dict[str, str] = {}
    for number, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        match = MANIFEST_LINE.match(line)
        if match is None:
            raise ManifestError(
                f"{label}: line {number} is not '<sha256>  <name>': {line!r}"
            )
        name = match["name"]
        if name in entries:
            raise ManifestError(f"{label}: {name} is listed more than once")
        entries[name] = match["digest"]
    if not entries:
        raise ManifestError(f"{label}: the manifest lists no binaries")
    return entries


def compare_manifests(first_text: str, second_text: str, names: list[str]) -> list[str]:
    """Every reason the two manifests do not show the same build of ``names``.

    An empty list means every named binary is in both manifests with the same
    digest, and neither lists anything else.
    """
    if not names:
        return ["no binary names were given to compare"]
    try:
        first = parse_manifest(first_text, "first build")
        second = parse_manifest(second_text, "second build")
    except ManifestError as error:
        return [str(error)]
    failures = []
    for label, entries in (("first build", first), ("second build", second)):
        for name in names:
            if name not in entries:
                failures.append(f"{label}: {name} is missing from the manifest")
        for name in sorted(set(entries) - set(names)):
            failures.append(f"{label}: {name} is not one of the binaries compared")
    for name in names:
        if name in first and name in second and first[name] != second[name]:
            failures.append(
                f"{name} differs between the two builds: {first[name]} != {second[name]}"
            )
    return failures


def self_test() -> None:
    """Each failure rule must reject the input it exists for; a match passes."""
    a = "a" * 64
    b = "b" * 64
    c = "c" * 64
    names = ["rocm", "rocmd"]
    same = f"{a}  rocm\n{b}  rocmd\n"
    assert compare_manifests(same, same, names) == []
    # Order within a manifest does not matter.
    assert compare_manifests(same, f"{b}  rocmd\n{a}  rocm\n", names) == []

    differs = compare_manifests(same, f"{a}  rocm\n{c}  rocmd\n", names)
    assert differs == [f"rocmd differs between the two builds: {b} != {c}"], differs

    missing = compare_manifests(same, f"{a}  rocm\n", names)
    assert missing == ["second build: rocmd is missing from the manifest"], missing

    extra = compare_manifests(same, same + f"{c}  xtask\n", names)
    assert extra == ["second build: xtask is not one of the binaries compared"], extra

    malformed = compare_manifests(same, f"{a} rocm\n{b}  rocmd\n", names)
    assert len(malformed) == 1 and "line 1" in malformed[0], malformed
    assert compare_manifests(same, f"{a[:-1]}  rocm\n{b}  rocmd\n", names) != []
    assert compare_manifests(same, f"{a.upper()}  rocm\n{b}  rocmd\n", names) != []

    duplicate = compare_manifests(same, f"{a}  rocm\n{a}  rocm\n{b}  rocmd\n", names)
    assert duplicate == ["second build: rocm is listed more than once"], duplicate

    empty = compare_manifests("", "\n", names)
    assert empty == ["first build: the manifest lists no binaries"], empty

    assert compare_manifests(same, same, []) == [
        "no binary names were given to compare"
    ]

    with tempfile.TemporaryDirectory() as scratch:
        first_dir = Path(scratch, "first")
        second_dir = Path(scratch, "second")
        for directory in (first_dir, second_dir):
            directory.mkdir()
            (directory / "rocm").write_bytes(b"\x7fELF same bytes")
            (directory / "rocmd").write_bytes(b"\x7fELF daemon")
        first_manifest = write_manifest(first_dir, names)
        assert parse_manifest(first_manifest, "first") == {
            "rocm": hashlib.sha256(b"\x7fELF same bytes").hexdigest(),
            "rocmd": hashlib.sha256(b"\x7fELF daemon").hexdigest(),
        }
        assert (
            compare_manifests(first_manifest, write_manifest(second_dir, names), names)
            == []
        )
        # One changed byte must be caught.
        (second_dir / "rocmd").write_bytes(b"\x7fELF daemoN")
        changed = compare_manifests(
            first_manifest, write_manifest(second_dir, names), names
        )
        assert len(changed) == 1 and changed[0].startswith("rocmd differs"), changed

        (second_dir / "rocmd").unlink()
        try:
            write_manifest(second_dir, names)
        except ManifestError as error:
            assert "rocmd" in str(error), error
        else:
            raise AssertionError(
                "a missing binary must fail the manifest, not be skipped"
            )
        (second_dir / "rocmd").write_bytes(b"")
        try:
            write_manifest(second_dir, names)
        except ManifestError as error:
            assert "empty" in str(error), error
        else:
            raise AssertionError("an empty binary must fail the manifest")
    print("reproducible build check self-test: ok")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--self-test", action="store_true", help="run the built-in tests"
    )
    commands = parser.add_subparsers(dest="command")

    manifest = commands.add_parser("manifest", help="write the digests of one build")
    manifest.add_argument("--bin-dir", type=Path, required=True)
    manifest.add_argument("--name", action="append", required=True, dest="names")
    manifest.add_argument("--out", type=Path, required=True)

    compare = commands.add_parser("compare", help="compare the manifests of two builds")
    compare.add_argument("--name", action="append", required=True, dest="names")
    compare.add_argument("first", type=Path)
    compare.add_argument("second", type=Path)

    args = parser.parse_args()
    if args.self_test:
        self_test()
        return 0
    if args.command == "manifest":
        try:
            text = write_manifest(args.bin_dir, args.names)
        except ManifestError as error:
            print(f"::error::{error}")
            return 1
        args.out.write_text(text, encoding="utf-8")
        sys.stdout.write(text)
        return 0
    if args.command == "compare":
        failures = compare_manifests(
            args.first.read_text(encoding="utf-8"),
            args.second.read_text(encoding="utf-8"),
            args.names,
        )
        for failure in failures:
            print(f"::error::{failure}")
        if failures:
            return 1
        print(f"identical: {', '.join(args.names)}")
        return 0
    parser.error("give a command (manifest or compare) or --self-test")
    return 2


if __name__ == "__main__":
    sys.exit(main())
