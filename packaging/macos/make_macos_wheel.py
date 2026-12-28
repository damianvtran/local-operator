#!/usr/bin/env python3
"""Retag the pure wheel into the macOS wheel, with the signed key agent inside it.

WHY A SCRIPT RATHER THAN `python -m wheel tags`. Two things have to happen at once and
only one of them is a tag rewrite:

1. **the bundle is injected** as package data at
   ``local_operator/operator/macos/lop-keyagent.app/``, which is where
   ``keyagent.helper_bundle_path()`` looks, **with the executable's mode preserved**.
   A wheel stores Unix permissions in each entry's external attributes, and a helper
   installed without its execute bit is a helper that cannot be run at all — the failure
   is ``PermissionError`` at the moment the operator asks for a signature, which is the
   worst possible moment to discover a packaging bug.
2. **the wheel is retagged** to ``py3-none-macosx_11_0_universal2`` and
   ``Root-Is-Purelib`` becomes ``false``, because the wheel now contains a universal
   Mach-O binary and therefore belongs in platlib. Measured with ``uv build --wheel`` on
   this macOS host: the output is ``py3-none-any`` regardless, because the package has no
   compiled Python extension — so the platform tag has to be set explicitly either way.

A THIRD THING THAT IS EASY TO FORGET. ``.dist-info/RECORD`` is rebuilt from the bytes
actually written, so every injected entry carries its real sha256 and size and RECORD's
own row stays empty. An installer that checks hashes (``pip install`` verifies nothing on
the way in, but ``wheel unpack``, ``pip download --no-deps -v`` and auditors do) would
otherwise see a wheel whose own manifest disagrees with its contents.

AND ONE THING *NOT* TO DO: the ``.dist-info`` DIRECTORY is not renamed, because its name
carries no tag — measured on the real wheel built here, it is
``local_operator-0.62.31.dist-info`` and the tag lives only in the FILENAME and in
WHEEL's ``Tag:`` line. Renaming it would turn a valid wheel into one whose metadata no
installer can find.

Usage::

    make_macos_wheel.py --wheel dist/local_operator-<v>-py3-none-any.whl \\
        --app /path/to/lop-keyagent.app --out-dir dist/

Prints the path of the wheel it wrote.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import stat
import sys
import zipfile
from pathlib import Path

#: Where the bundle lands inside the wheel, and therefore inside ``site-packages``.
BUNDLE_DEST = Path("local_operator") / "operator" / "macos" / "lop-keyagent.app"
LOPLocation_DEST = Path("local_operator") / "places" / "macos" / "LOPLocation.app"

#: Where the CI-signed LaunchAgent launcher lands (``update.LAUNCHER_PACKAGE_PATH``
#: must agree). ``update.ensure_daemon_launcher`` copies it from here to
#: ``~/.local/share/lop/bin/`` on every install, and every LaunchAgent's ``Program``
#: then names that copy — which is what makes Background Task Management show
#: "Local Operator" under "Radient Inc." instead of "python3" (packaging/macos/
#: lop-launcher/launcher.c has the measurement).
LAUNCHER_DEST = Path("local_operator") / "operator" / "macos" / "Local Operator.lopruntime"
LAUNCHER_EXECUTABLE = "Local Operator"

# No Python ABI: this is a plain C library loaded by absolute path, not imported.
SENSOR_DEST = "local_operator/_siginfo_native.so"

#: The tag the macOS wheel carries. ``macosx_11_0`` matches Info.plist's
#: ``LSMinimumSystemVersion``; ``universal2`` is what ``-arch arm64 -arch x86_64``
#: produces, and both must agree with the binary or an Intel Mac installs a wheel it
#: cannot execute.
PLATFORM_TAG = "macosx_11_0_universal2"

#: Modes for injected entries: the executable must be executable, everything else a
#: plain readable file. 0644 for the profile, because it is read by the kernel.
_EXECUTABLE = 0o755
_REGULAR = 0o644

# Retagging rewrites the entire ZIP: use the slimmer's lossless level rather than
# undoing its savings. This preserves all extracted bytes and executable modes;
# storage headroom must not come from deleting runtime help or raising budgets.
_COMPRESSION_LEVEL = 9


def _entry_attr(mode: int) -> int:
    """``external_attr`` for ``mode``, a regular file unless ``mode`` names a type.

    The file-type bits are load-bearing, not decoration: pip's
    ``zip_item_is_executable`` keeps the execute bit only when ``S_ISREG`` holds, so
    an entry stored as bare ``0o755`` installs as 0644 under ``pip install`` (uv keeps
    it, which is why the gap stayed invisible). The desktop updates its packaged core
    with pip, so a typeless key agent there cannot be executed and every release
    signature fails. A source entry that already names a type (a symlink) keeps it.
    """
    if not stat.S_IFMT(mode):
        mode |= stat.S_IFREG
    return (mode & 0xFFFF) << 16


def _record_row(path: str, data: bytes) -> tuple[str, str, str]:
    digest = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode()
    return path, f"sha256={digest}", str(len(data))


def _app_entries(app: Path) -> dict[str, tuple[bytes, int]]:
    """The bundle's files, keyed by their destination inside the wheel.

    Refuses a bundle that is not shaped the way the client executes it: a wheel that
    ships an ``.app`` without ``Contents/MacOS/<executable>`` installs cleanly and then
    fails at the first verb, which is exactly the silent-broken-install class this whole
    change exists to remove.
    """
    executable = app / "Contents" / "MacOS" / "lop-keyagent"
    if not executable.is_file():
        raise SystemExit(f"{app} has no Contents/MacOS/lop-keyagent")
    if not (app / "Contents" / "embedded.provisionprofile").is_file():
        raise SystemExit(
            f"{app} carries no Contents/embedded.provisionprofile: without it the kernel "
            "SIGKILLs the helper on first use (measured), so this wheel must not ship"
        )
    entries: dict[str, tuple[bytes, int]] = {}
    for path in sorted(app.rglob("*")):
        if not path.is_file():
            continue
        mode = _EXECUTABLE if path == executable else _REGULAR
        entries[(BUNDLE_DEST / path.relative_to(app)).as_posix()] = (path.read_bytes(), mode)
    return entries


def _launcher_entries(launcher: Path) -> dict[str, tuple[bytes, int]]:
    """The launcher bundle's files, keyed by destination; refuses a malformed bundle.

    The executable must carry 0755 for the same reason the key agent's must: a
    LaunchAgent whose ``Program`` is not executable never starts. The signature
    lives in ``Contents/_CodeSignature`` and the Mach-O itself, both plain files,
    so copying bytes preserves it (the install-time check re-verifies anyway).
    """
    executable = launcher / "Contents" / "MacOS" / LAUNCHER_EXECUTABLE
    if not executable.is_file():
        raise SystemExit(f"{launcher} has no Contents/MacOS/{LAUNCHER_EXECUTABLE}")
    if not (launcher / "Contents" / "_CodeSignature" / "CodeResources").is_file():
        raise SystemExit(
            f"{launcher} is not a signed bundle (no Contents/_CodeSignature/CodeResources); "
            "an unsigned launcher is never selected, so shipping one buys nothing"
        )
    entries: dict[str, tuple[bytes, int]] = {}
    for path in sorted(launcher.rglob("*")):
        if not path.is_file():
            continue
        mode = _EXECUTABLE if path == executable else _REGULAR
        entries[(LAUNCHER_DEST / path.relative_to(launcher)).as_posix()] = (
            path.read_bytes(),
            mode,
        )
    return entries


def _location_app_entries(app: Path) -> dict[str, tuple[bytes, int]]:
    """LOPLocation.app files for macOS wheels, validated like the key agent bundle."""
    executable = app / "Contents" / "MacOS" / "lop-location"
    if not executable.is_file():
        raise SystemExit(f"{app} has no Contents/MacOS/lop-location")
    if not (app / "Contents" / "Info.plist").is_file():
        raise SystemExit(f"{app} has no Contents/Info.plist")
    entries: dict[str, tuple[bytes, int]] = {}
    for path in sorted(app.rglob("*")):
        if not path.is_file() or path.name == ".source-sha256":
            continue
        mode = _EXECUTABLE if path == executable else _REGULAR
        entries[(LOPLocation_DEST / path.relative_to(app)).as_posix()] = (
            path.read_bytes(),
            mode,
        )
    return entries


def _retagged(metadata: str) -> str:
    """WHEEL with the macOS tag and a non-purelib root, everything else untouched."""
    lines = []
    for line in metadata.splitlines():
        if line.startswith("Tag: "):
            lines.append(f"Tag: py3-none-{PLATFORM_TAG}")
        elif line.startswith("Root-Is-Purelib:"):
            lines.append("Root-Is-Purelib: false")
        else:
            lines.append(line)
    return "\n".join(lines) + "\n"


def retag(
    wheel: Path,
    app: Path,
    out_dir: Path,
    launcher: Path | None = None,
    sensor: Path | None = None,
    location_app: Path | None = None,
) -> Path:
    """Write the macOS wheel into ``out_dir`` and return its path.

    The pure wheel is read and never modified: both dists are published for the same
    version, and an in-place edit would publish the macOS wheel twice and the pure one
    never.
    """
    suffix = "-py3-none-any.whl"
    if not wheel.name.endswith(suffix):
        raise SystemExit(f"{wheel.name} is not a py3-none-any wheel")
    destination = out_dir / f"{wheel.name[: -len(suffix)]}-py3-none-{PLATFORM_TAG}.whl"
    out_dir.mkdir(parents=True, exist_ok=True)
    injected = _app_entries(app)
    if launcher is not None:
        injected.update(_launcher_entries(launcher))
    if sensor is not None:
        injected[SENSOR_DEST] = (sensor.read_bytes(), _REGULAR)
    if location_app is not None:
        injected.update(_location_app_entries(location_app))

    with zipfile.ZipFile(wheel) as src:
        names = src.namelist()
        wheel_metadata = next((n for n in names if n.endswith(".dist-info/WHEEL")), None)
        record_name = next((n for n in names if n.endswith(".dist-info/RECORD")), None)
        if wheel_metadata is None or record_name is None:
            raise SystemExit(f"{wheel.name} has no .dist-info/WHEEL or /RECORD")
        if any(n.startswith(f"{BUNDLE_DEST}/") for n in names):
            raise SystemExit(f"{wheel.name} already contains the key agent bundle")
        if any(n.startswith(f"{LAUNCHER_DEST}/") for n in names):
            raise SystemExit(f"{wheel.name} already contains the launcher bundle")
        if SENSOR_DEST in names:
            raise SystemExit(f"{wheel.name} already contains the signal sensor")
        if any(n.startswith(f"{LOPLocation_DEST}/") for n in names):
            raise SystemExit(f"{wheel.name} already contains the location helper bundle")
        written: dict[str, tuple[bytes, int]] = {}
        for info in src.infolist():
            if info.filename == record_name:
                continue  # rebuilt last, from what is actually written
            data = src.read(info)
            if info.filename == wheel_metadata:
                data = _retagged(data.decode("utf-8")).encode("utf-8")
            source_mode = (info.external_attr >> 16) & 0xFFFF
            written[info.filename] = (
                data,
                stat.S_IFMT(source_mode) | (stat.S_IMODE(source_mode) & 0o777 or _REGULAR),
            )

    written.update(injected)
    record = (
        "\n".join(
            [",".join(_record_row(path, data)) for path, (data, _mode) in sorted(written.items())]
            + [f"{record_name},,"]
        )
        + "\n"
    )

    with zipfile.ZipFile(destination, "w", zipfile.ZIP_DEFLATED) as dst:
        for entry, (data, mode) in sorted(written.items()):
            info = zipfile.ZipInfo(entry, date_time=(1980, 1, 1, 0, 0, 0))
            info.external_attr = _entry_attr(mode)
            info.compress_type = zipfile.ZIP_DEFLATED
            dst.writestr(info, data, compresslevel=_COMPRESSION_LEVEL)
        info = zipfile.ZipInfo(record_name, date_time=(1980, 1, 1, 0, 0, 0))
        info.external_attr = _entry_attr(_REGULAR)
        # ZipInfo defaults to STORED, even inside a DEFLATED ZipFile. RECORD is
        # hundreds of KB in the real wheel; leaving only this entry uncompressed
        # erased most of the macOS release's headroom without adding any safety.
        info.compress_type = zipfile.ZIP_DEFLATED
        dst.writestr(info, record, compresslevel=_COMPRESSION_LEVEL)
    return destination


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Retag the pure wheel into the macOS wheel, with the signed key agent"
    )
    parser.add_argument("--wheel", required=True, type=Path, help="the pure py3-none-any wheel")
    parser.add_argument("--app", required=True, type=Path, help="the signed lop-keyagent.app")
    parser.add_argument(
        "--out-dir", required=True, type=Path, help="where to write the macOS wheel"
    )
    parser.add_argument(
        "--launcher",
        type=Path,
        default=None,
        help="the signed 'Local Operator.lopruntime' LaunchAgent launcher",
    )
    parser.add_argument("--sensor", type=Path, help="the signed universal2 signal sensor")
    parser.add_argument(
        "--location-app", type=Path, help="the optional LOPLocation.app bundle for macOS wheels"
    )
    args = parser.parse_args(argv)
    destination = retag(
        args.wheel,
        args.app,
        args.out_dir,
        launcher=args.launcher,
        sensor=args.sensor,
        location_app=args.location_app,
    )
    print(destination)
    return 0


if __name__ == "__main__":  # pragma: no cover — a build tool, exercised by its test
    sys.exit(main())
