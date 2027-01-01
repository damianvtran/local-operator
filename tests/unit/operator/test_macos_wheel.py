"""The macOS wheel assembly: the tag, the RECORD, and the bundle's execute bit.

WHY THIS HAS ITS OWN TEST, and why it is a pure-Python one. The wheel this builds is
the SHIPPING artefact of the macOS presence tier — the thing an operator's machine
installs instead of the pure wheel — and every way it can go wrong is silent:

* a wrong tag means macOS hosts silently get the pure wheel with no helper at all;
* a helper installed WITHOUT its execute bit means ``lop operator init`` fails with
  ``PermissionError`` at the one moment the operator asked for a key;
* a ``RECORD`` that disagrees with the archive means an installer or auditor reading
  it sees a corrupt wheel;
* a bundle without the embedded profile means the kernel SIGKILLs the helper on first
  use, which is the failure mode with no error message at all.

None of those needs a Mac to detect, so CI on Linux runs this and the release job's
artefact check is the same property measured on the real wheel.
"""

from __future__ import annotations

import base64
import csv
import hashlib
import io
import json
import os
import plistlib
import shutil
import stat
import subprocess
import sys
import zipfile
from pathlib import Path
from typing import Any

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "packaging" / "macos"))

import make_macos_wheel  # noqa: E402 — imported by path, it is a build tool
import stage_cloud_disclosures as disclosures  # noqa: E402

WHEEL_NAME = "toy_package-1.0.0-py3-none-any.whl"


def _toy_wheel(tmp_path: Path) -> Path:
    """A wheel shaped like the real pure one: package data plus a dist-info."""
    wheel = tmp_path / WHEEL_NAME
    dist_info = "toy_package-1.0.0.dist-info"
    files = {
        "toy_package/__init__.py": b"__version__ = '1.0.0'\n",
        "toy_package/data.txt": b"some package data\n",
        f"{dist_info}/WHEEL": (
            "Wheel-Version: 1.0\nGenerator: setuptools\nRoot-Is-Purelib: true\n"
            "Tag: py3-none-any\n"
        ).encode(),
        f"{dist_info}/METADATA": b"Metadata-Version: 2.1\nName: toy-package\nVersion: 1.0.0\n",
    }
    record = []
    with zipfile.ZipFile(wheel, "w") as zf:
        for name, data in files.items():
            zf.writestr(name, data)
            record.append(
                (
                    name,
                    "sha256="
                    + base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode(),
                    str(len(data)),
                )
            )
        rows = "\n".join(",".join(row) for row in record) + f"\n{dist_info}/RECORD,,\n"
        zf.writestr(f"{dist_info}/RECORD", rows)
    return wheel


def _fake_app(tmp_path: Path) -> Path:
    app = tmp_path / "lop-keyagent.app"
    macos = app / "Contents" / "MacOS"
    macos.mkdir(parents=True)
    (macos / "lop-keyagent").write_bytes(b"\xcf\xfa\xed\xfe a universal2 Mach-O, in spirit\n")
    (app / "Contents" / "Info.plist").write_bytes(b"<plist/>")
    (app / "Contents" / "embedded.provisionprofile").write_bytes(b"a profile, in spirit\n")
    return app


def _assemble_unsigned(root: Path, tmp_path: Path) -> Path:
    """Stop real assembly at profile decoding. Never consult a keychain or sign."""
    app = tmp_path / "lop-keyagent.app"
    # Only the pre-signing build tools are available, even on a developer Mac.
    tools = tmp_path / "tools"
    tools.mkdir()
    for name in ("dirname", "mktemp", "rm", "mkdir", "cp", "chmod"):
        path = shutil.which(name, path="/usr/bin:/bin")
        assert path
        (tools / name).symlink_to(path)
    (tools / "python3").symlink_to(sys.executable)
    for name, command in (
        ("lipo", "echo 'arm64 x86_64'"),
        ("security", "echo stopped > profile-check; exit 1"),
    ):
        tool = tools / name
        tool.write_text(f"#!/bin/sh\n{command}\n")
        tool.chmod(0o755)
    stub = tmp_path / "stub"
    stub.write_bytes(b"offline fixture")
    result = subprocess.run(
        [
            "/bin/bash",
            root / "packaging/macos/assemble_keyagent_bundle.sh",
            "--out",
            app,
            "--identity",
            "unused",
            "--binary",
            stub,
            "--profile",
            stub,
        ],
        env={"HOME": str(tmp_path), "TMPDIR": str(tmp_path), "PATH": str(tools)},
        cwd=tmp_path,
        capture_output=True,
    )
    assert result.returncode != 0 and (tmp_path / "profile-check").exists(), result.stderr
    return app


def test_sdist_declares_the_ledger_and_only_enrollment_suffixes() -> None:
    # Build inputs outside local_operator are not picked up by package discovery.
    # Keep this guard runnable even in an installed test env without setuptools.
    root = Path(__file__).resolve().parents[3]
    manifest = (root / "MANIFEST.in").read_text()
    inputs = {
        path.relative_to(root).as_posix()
        for line in manifest.splitlines()
        if line.startswith("include ")
        for pattern in line.split()[1:]
        for path in root.glob(pattern)
    }
    required = {
        "scripts/i18n/ledger.py",
        "i18n/languages.json",
        "i18n/audit-history.json",
        *json.loads((root / "i18n/audit-history.json").read_bytes())["baseline"],
    }
    assert required <= inputs
    assert {path for path in inputs if path.startswith("i18n/audit-history/")} == {
        f"i18n/audit-history/{row['code']}/operator.cloud_enrollment.json"
        for row in json.loads((root / "i18n/languages.json").read_bytes())["languages"]
        if row["code"] != "en"
    }


@pytest.mark.skipif(os.name != "posix", reason="POSIX bundle assembler")
def test_disclosures_are_staged_before_signing_and_survive_retag(tmp_path: Path) -> None:
    root = Path(__file__).resolve().parents[3]
    app = _assemble_unsigned(root, tmp_path)
    resources = app / "Contents/Resources"
    assert not (resources / "CloudEnrollment.strings").exists()
    tables = list(resources.glob("*.lproj/CloudEnrollment.strings"))
    locales = json.loads((root / "i18n/languages.json").read_bytes())["languages"]
    assert {p.parent.stem for p in tables} == {row["code"] for row in locales}
    catalogues = root / "local_operator/i18n/catalogues"
    wheel = make_macos_wheel.retag(_toy_wheel(tmp_path), app, tmp_path)
    with zipfile.ZipFile(wheel) as archive:
        for table in tables:
            locale = table.parent.stem
            source = catalogues / locale / "operator.cloud_enrollment.json"
            data = archive.read((make_macos_wheel.BUNDLE_DEST / table.relative_to(app)).as_posix())
            assert data == table.read_bytes()
            assert plistlib.loads(data) == {
                key.removeprefix("operator.cloud_enrollment."): text
                for key, text in json.loads(source.read_bytes()).items()
            }


def test_no_native_fallback_or_staging_after_an_unaudited_edit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    read = disclosures.catalogues.catalogue_bytes
    messages = json.loads(read("en", disclosures.NAMESPACE))
    key = f"{disclosures.NAMESPACE}.loosen_session"
    for value in (" ", "loosen_session", "{reason}"):
        with pytest.raises(ValueError, match="invalid enrollment disclosure"):
            disclosures.table("en", json.dumps({**messages, key: value}).encode())
    del messages[key]
    with pytest.raises(ValueError, match="inventory"):
        disclosures.table("en", json.dumps(messages).encode())

    shadowed = tmp_path / "shadowed"
    shadowed.mkdir()
    (shadowed / "CloudEnrollment.strings").write_bytes(b"not a localization")
    with pytest.raises(ValueError, match="existing disclosure"):
        disclosures.stage(shadowed)

    def edited(locale: str, namespace: str) -> bytes:
        return read(locale, namespace) + (b"\n" if locale == "fr" else b"")

    monkeypatch.setattr(disclosures.catalogues, "catalogue_bytes", edited)
    output = tmp_path / "resources"
    output.mkdir()
    with pytest.raises(ValueError, match="stale enrollment disclosure audit: fr"):
        disclosures.stage(output)
    assert not list(output.iterdir())


def test_the_macos_wheel_is_tagged_and_renamed_for_macos(tmp_path: Path) -> None:
    wheel = make_macos_wheel.retag(_toy_wheel(tmp_path), _fake_app(tmp_path), tmp_path)
    assert wheel.name == "toy_package-1.0.0-py3-none-macosx_11_0_universal2.whl"
    with zipfile.ZipFile(wheel) as zf:
        names = zf.namelist()
        metadata = zf.read("toy_package-1.0.0.dist-info/WHEEL").decode()
        # The dist-info directory is NOT renamed: measured on the real wheel, its name
        # carries no tag, and renaming it would hide the metadata from an installer.
        assert "toy_package-1.0.0.dist-info/METADATA" in names
        assert "toy_package-1.0.0.dist-info/RECORD" in names
    assert "Tag: py3-none-macosx_11_0_universal2" in metadata
    # NOT purelib any more: the wheel carries a Mach-O binary, and installing it into
    # purelib on a host whose platlib differs is how a wheel ends up in the wrong place.
    assert "Root-Is-Purelib: false" in metadata


def test_the_bundle_lands_where_the_client_looks_for_it_and_stays_executable(
    tmp_path: Path,
) -> None:
    """The path and the mode are the two properties the runtime depends on.

    ``keyagent.helper_bundle_path()`` resolves
    ``<package>/operator/macos/lop-keyagent.app``, and the client execs
    ``Contents/MacOS/lop-keyagent`` directly rather than through LaunchServices.
    """
    from local_operator.operator.macos import keyagent

    wheel = make_macos_wheel.retag(_toy_wheel(tmp_path), _fake_app(tmp_path), tmp_path)
    expected = make_macos_wheel.BUNDLE_DEST / "Contents" / "MacOS" / keyagent.EXECUTABLE_NAME
    with zipfile.ZipFile(wheel) as zf:
        infos = {info.filename: info for info in zf.infolist()}
        assert expected.as_posix() in infos
        assert (
            make_macos_wheel.BUNDLE_DEST / "Contents" / "embedded.provisionprofile"
        ).as_posix() in infos
        assert (make_macos_wheel.BUNDLE_DEST / "Contents" / "Info.plist").as_posix() in infos
        mode = (infos[expected.as_posix()].external_attr >> 16) & 0o777
        assert mode == 0o755, f"the helper would install mode {mode:o}"
        profile_mode = (
            infos[
                (make_macos_wheel.BUNDLE_DEST / "Contents" / "embedded.provisionprofile").as_posix()
            ].external_attr
            >> 16
        ) & 0o777
        assert profile_mode == 0o644
    # The runtime resolves it from the INSTALLED package, so the assertion that matters
    # is that the path this wheel writes is the path ``helper_bundle_path`` builds —
    # a mismatch would be a macOS install whose helper is present and never found.
    resolved = keyagent.helper_bundle_path()
    assert tuple(make_macos_wheel.BUNDLE_DEST.parts) == tuple(resolved.parts[-4:]), (
        f"the wheel writes {make_macos_wheel.BUNDLE_DEST} but the runtime looks for "
        f"{resolved.parts[-4:]}"
    )


def test_the_record_describes_what_is_actually_in_the_archive(tmp_path: Path) -> None:
    """A RECORD that disagrees with the archive is a wheel an auditor reads as corrupt.

    Every entry added here is hashed from the bytes that were written, and the dist-info
    directory rename has to reach the RECORD's own path too.
    """
    sensor = tmp_path / "_siginfo_native.so"
    sensor.write_bytes(b"a signed universal2 sensor")
    wheel = make_macos_wheel.retag(
        _toy_wheel(tmp_path), _fake_app(tmp_path), tmp_path, sensor=sensor
    )
    with zipfile.ZipFile(wheel) as zf:
        assert zf.read("local_operator/_siginfo_native.so") == sensor.read_bytes()
        rows = list(csv.reader(io.StringIO(zf.read("toy_package-1.0.0.dist-info/RECORD").decode())))
        recorded = {row[0]: row for row in rows}
        for name in zf.namelist():
            assert name in recorded, f"{name} is in the archive but not in RECORD"
        for name, digest, size in ((row[0], row[1], row[2]) for row in rows):
            if not digest:
                continue  # RECORD's own row
            data = zf.read(name)
            expected = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode()
            assert digest == f"sha256={expected}", f"RECORD disagrees with {name}"
            assert size == str(len(data)), f"RECORD size disagrees with {name}"
        assert (
            "toy_package-1.0.0.dist-info/RECORD,,"
            in zf.read("toy_package-1.0.0.dist-info/RECORD").decode()
        )


def test_a_bundle_that_could_not_run_is_refused_rather_than_packaged(tmp_path: Path) -> None:
    """The two shapes that would install cleanly and then fail on the operator's Mac."""
    app = _fake_app(tmp_path)
    (app / "Contents" / "MacOS" / "lop-keyagent").unlink()
    with pytest.raises(SystemExit, match="no Contents/MacOS/lop-keyagent"):
        make_macos_wheel.retag(_toy_wheel(tmp_path), app, tmp_path)

    app2 = _fake_app(tmp_path / "other")
    (app2 / "Contents" / "embedded.provisionprofile").unlink()
    with pytest.raises(SystemExit, match="embedded.provisionprofile"):
        make_macos_wheel.retag(_toy_wheel(tmp_path), app2, tmp_path)


def test_every_member_including_record_uses_maximum_lossless_deflate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Retagging must not undo slimming or leave the large RECORD uncompressed."""
    pure, app = _toy_wheel(tmp_path), _fake_app(tmp_path)
    compressor = getattr(zipfile, "_get_compressor")
    calls: list[tuple[int, int | None]] = []

    def observed(compression: int, compresslevel: int | None = None) -> Any:
        calls.append((compression, compresslevel))
        return compressor(compression, compresslevel)

    monkeypatch.setattr(zipfile, "_get_compressor", observed)
    wheel = make_macos_wheel.retag(pure, app, tmp_path)
    with zipfile.ZipFile(wheel) as archive:
        assert calls == [(zipfile.ZIP_DEFLATED, 9)] * len(archive.infolist())
        assert all(info.compress_type == zipfile.ZIP_DEFLATED for info in archive.infolist())


def test_the_pure_wheel_is_left_alone(tmp_path: Path) -> None:
    """Both dists are published, so the input must still be a valid wheel afterwards."""
    wheel = _toy_wheel(tmp_path)
    before = wheel.read_bytes()
    make_macos_wheel.retag(wheel, _fake_app(tmp_path), tmp_path)
    assert wheel.read_bytes() == before
    assert wheel.name == WHEEL_NAME


def _fake_launcher(tmp_path: Path, *, signed: bool = True) -> Path:
    bundle = tmp_path / "Local Operator.lopruntime"
    macos = bundle / "Contents" / "MacOS"
    macos.mkdir(parents=True)
    (macos / "Local Operator").write_bytes(b"\xcf\xfa\xed\xfe a launcher, in spirit\n")
    (bundle / "Contents" / "Info.plist").write_bytes(b"<plist/>")
    if signed:
        seal = bundle / "Contents" / "_CodeSignature"
        seal.mkdir()
        (seal / "CodeResources").write_bytes(b"<plist/>")
    return bundle


def test_the_launcher_lands_where_update_plants_it_from_and_stays_executable(
    tmp_path: Path,
) -> None:
    """``update.LAUNCHER_PACKAGE_PATH`` is where the install copies the launcher FROM.

    A wheel that writes it anywhere else installs cleanly and every LaunchAgent keeps
    naming the unsigned shim — the "python3" Login Items row this launcher removes.
    """
    from local_operator import update

    wheel = make_macos_wheel.retag(
        _toy_wheel(tmp_path), _fake_app(tmp_path), tmp_path, launcher=_fake_launcher(tmp_path)
    )
    assert make_macos_wheel.LAUNCHER_DEST == update.LAUNCHER_PACKAGE_PATH
    executable = (
        make_macos_wheel.LAUNCHER_DEST / "Contents" / "MacOS" / "Local Operator"
    ).as_posix()
    with zipfile.ZipFile(wheel) as zf:
        infos = {info.filename: info for info in zf.infolist()}
        assert executable in infos
        assert (infos[executable].external_attr >> 16) & 0o777 == 0o755
        seal = make_macos_wheel.LAUNCHER_DEST / "Contents" / "_CodeSignature" / "CodeResources"
        assert (infos[seal.as_posix()].external_attr >> 16) & 0o777 == 0o644


def test_an_unsigned_launcher_is_refused_rather_than_packaged(tmp_path: Path) -> None:
    with pytest.raises(SystemExit, match="not a signed bundle"):
        make_macos_wheel.retag(
            _toy_wheel(tmp_path),
            _fake_app(tmp_path),
            tmp_path,
            launcher=_fake_launcher(tmp_path, signed=False),
        )


def _pip_zip_item_is_executable(info: zipfile.ZipInfo) -> bool:
    """pip's own rule (``pip._internal.utils.unpacking.zip_item_is_executable``).

    Restated, not imported: the desktop updates its packaged core with ``pip install``,
    and pip keeps an entry's execute bit ONLY for a regular file. A bare ``0o755``
    with no ``S_IFREG`` installs as 0644 under pip (uv keeps it), which is how a
    published wheel shipped a key agent that could not run.
    """
    mode = info.external_attr >> 16
    return bool(mode and stat.S_ISREG(mode) and mode & 0o111)


def _built_with_launcher(tmp_path: Path) -> Path:
    return make_macos_wheel.retag(
        _toy_wheel(tmp_path), _fake_app(tmp_path), tmp_path, launcher=_fake_launcher(tmp_path)
    )


def test_every_entry_is_a_regular_file_and_the_executables_survive_pip(tmp_path: Path) -> None:
    from local_operator.operator.macos import keyagent

    executables = {
        (make_macos_wheel.BUNDLE_DEST / "Contents" / "MacOS" / keyagent.EXECUTABLE_NAME).as_posix(),
        (make_macos_wheel.LAUNCHER_DEST / "Contents" / "MacOS" / "Local Operator").as_posix(),
    }
    with zipfile.ZipFile(_built_with_launcher(tmp_path)) as zf:
        infos = zf.infolist()
    assert executables <= {info.filename for info in infos}
    for info in infos:
        mode = info.external_attr >> 16
        assert stat.S_ISREG(mode), f"{info.filename} has no file type ({mode:o})"
        assert _pip_zip_item_is_executable(info) is (info.filename in executables), info.filename


def test_a_pip_style_unpack_leaves_both_executables_runnable(tmp_path: Path) -> None:
    """pip's unpack semantics, end to end: write the bytes, then chmod by its rule."""

    wheel = _built_with_launcher(tmp_path)
    site = tmp_path / "site-packages"
    with zipfile.ZipFile(wheel) as zf:
        for info in zf.infolist():
            target = site / info.filename
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(zf.read(info))
            if _pip_zip_item_is_executable(info):
                target.chmod(target.stat().st_mode | 0o111)
    for executable in (
        make_macos_wheel.BUNDLE_DEST / "Contents" / "MacOS" / "lop-keyagent",
        make_macos_wheel.LAUNCHER_DEST / "Contents" / "MacOS" / "Local Operator",
    ):
        assert os.access(site / executable, os.X_OK), f"{executable} installs non-executable"
    profile = make_macos_wheel.BUNDLE_DEST / "Contents" / "embedded.provisionprofile"
    assert not os.access(site / profile, os.X_OK)


def test_source_entries_keep_their_type_and_gain_one_only_when_typeless(tmp_path: Path) -> None:
    pure = _toy_wheel(tmp_path)
    # Rewrite the toy wheel with one symlink-typed entry beside the typeless ones
    # ``writestr`` produces, to prove a source type is preserved rather than forced.
    rewritten = tmp_path / "rewritten" / pure.name
    rewritten.parent.mkdir()
    with zipfile.ZipFile(pure) as src, zipfile.ZipFile(rewritten, "w") as dst:
        for info in src.infolist():
            dst.writestr(info, src.read(info))
        link = zipfile.ZipInfo("toy_package/link")
        link.external_attr = (stat.S_IFLNK | 0o777) << 16
        dst.writestr(link, b"data.txt")
    out = tmp_path / "out"
    with zipfile.ZipFile(make_macos_wheel.retag(rewritten, _fake_app(tmp_path), out)) as zf:
        infos = {info.filename: info.external_attr >> 16 for info in zf.infolist()}
    assert stat.S_ISLNK(infos["toy_package/link"])
    assert infos["toy_package/data.txt"] == stat.S_IFREG | 0o600
