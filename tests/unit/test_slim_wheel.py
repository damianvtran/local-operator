"""Regressions for ``scripts/slim_wheel.py`` and ``scripts/check_dist_size.py``.

Both are release build tools run by path in CI (``publish.yml``, ``ci.yml``,
``release-gate.yml``), so they are loaded with ``runpy.run_path`` like
``test_smoke_wheel.py`` does. Every wheel here is a tiny synthetic one built in
``tmp_path``: the properties under test — comments gone, pragmas/shebang/coding kept,
line numbers unchanged, a RECORD that validates, fail-closed on an unverifiable module,
the size budget and the wheels-only upload directory — do not need the real 20 MB wheel.
"""

from __future__ import annotations

import base64
import csv
import datetime as dt
import hashlib
import io
import runpy
import traceback
import zipfile
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
SLIM: dict[str, Any] = runpy.run_path(str(REPO_ROOT / "scripts" / "slim_wheel.py"))
SIZE: dict[str, Any] = runpy.run_path(str(REPO_ROOT / "scripts" / "check_dist_size.py"))

DIST_INFO = "demo-1.0.dist-info"

MODULE = (
    "#!/usr/bin/env python3\n"
    "# -*- coding: utf-8 -*-\n"
    '"""Docstring # with a hash, which is a string and stays."""\n'
    "# a plain comment line\n"
    "import os  # an inline comment\n"
    "x = os.sep  # type: ignore[attr-defined]\n"
    "y = 1  # noqa: E501\n"
    "\n"
    "    # an indented comment\n"
    "def boom():\n"
    "    # why this raises\n"
    "    raise RuntimeError('# not a comment')  # inline\n"
)


def _build_wheel(directory: Path, members: dict[str, bytes], *, mode: int = 0o644) -> Path:
    """A minimal ``py3-none-any`` wheel whose RECORD matches its members."""
    wheel = directory / "demo-1.0-py3-none-any.whl"
    record_name = f"{DIST_INFO}/RECORD"
    members = {**members, f"{DIST_INFO}/WHEEL": b"Wheel-Version: 1.0\nTag: py3-none-any\n"}
    with zipfile.ZipFile(wheel, "w", zipfile.ZIP_DEFLATED) as zf:
        for name, data in members.items():
            info = zipfile.ZipInfo(name, date_time=(2020, 2, 3, 4, 5, 6))
            info.external_attr = (0o755 if name.endswith(".sh") else mode) << 16
            zf.writestr(info, data)
        rows = [",".join(SLIM["_record_row"](n, d)) for n, d in members.items()]
        zf.writestr(record_name, "\n".join(rows + [f"{record_name},,"]) + "\n")
    return wheel


def _read(wheel: Path) -> dict[str, bytes]:
    with zipfile.ZipFile(wheel) as zf:
        return {name: zf.read(name) for name in zf.namelist()}


def test_every_member_uses_maximum_lossless_deflate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """ZipInfo writes must opt in too: ZipFile's default alone does not cover them."""
    wheel = _build_wheel(tmp_path, {"demo/__init__.py": MODULE.encode()})
    compressor = getattr(zipfile, "_get_compressor")
    calls: list[tuple[int, int | None]] = []

    def observed(compression: int, compresslevel: int | None = None) -> Any:
        calls.append((compression, compresslevel))
        return compressor(compression, compresslevel)

    monkeypatch.setattr(zipfile, "_get_compressor", observed)
    SLIM["slim_wheel"](wheel)
    with zipfile.ZipFile(wheel) as archive:
        assert calls == [(zipfile.ZIP_DEFLATED, 9)] * len(archive.infolist())


def test_strips_comments_and_keeps_shebang_coding_pragmas_and_docstrings() -> None:
    slimmed = SLIM["strip_comments"](MODULE)
    lines = slimmed.split("\n")
    assert lines[0] == "#!/usr/bin/env python3"
    assert lines[1] == "# -*- coding: utf-8 -*-"
    assert lines[2] == '"""Docstring # with a hash, which is a string and stays."""'
    assert lines[3] == ""
    assert lines[4] == "import os"
    assert lines[5] == "x = os.sep  # type: ignore[attr-defined]"
    assert lines[6] == "y = 1  # noqa: E501"
    assert lines[8] == ""
    assert lines[10] == ""
    assert lines[11] == "    raise RuntimeError('# not a comment')"
    assert "plain comment" not in slimmed and "why this raises" not in slimmed


def test_kept_pragma_spellings() -> None:
    for text in ("# type: ignore", "# noqa", "#noqa: F401", "# pragma: no cover", "# pyright: x"):
        assert SLIM["_kept"](text, 10), text
    assert SLIM["_kept"]("# fmt: off", 10)
    assert not SLIM["_kept"]("# a typed note", 10)
    # A shebang or coding line counts only where the interpreter reads it.
    assert not SLIM["_kept"]("#!/bin/sh", 2)
    assert not SLIM["_kept"]("# coding: latin-1", 3)


def test_line_numbers_survive_so_tracebacks_point_at_the_same_line(tmp_path: Path) -> None:
    """A traceback through the stripped module names the original line number."""

    def raise_line(source: str, name: str) -> int:
        path = tmp_path / name
        path.write_text(source)
        namespace: dict[str, Any] = {}
        exec(compile(source, str(path), "exec"), namespace)
        with pytest.raises(RuntimeError) as caught:
            namespace["boom"]()
        lineno = traceback.extract_tb(caught.value.__traceback__)[-1].lineno
        assert lineno is not None
        return lineno

    original = raise_line(MODULE, "orig.py")
    assert original == 12
    assert raise_line(SLIM["strip_comments"](MODULE), "slim.py") == original


def test_crlf_and_comment_only_tail_keep_line_endings() -> None:
    source = "a = 1  # one\r\n# two\r\nb = 2\r\n# tail without newline"
    slimmed = SLIM["strip_comments"](source)
    assert slimmed == "a = 1\r\n\r\nb = 2\r\n"
    assert slimmed.count("\n") == source.count("\n")


def test_slims_the_wheel_in_place_with_a_valid_record(tmp_path: Path) -> None:
    payload = b"\x00binary # not python\n"
    wheel = _build_wheel(
        tmp_path,
        {"demo/__init__.py": MODULE.encode(), "demo/data.bin": payload, "demo/run.sh": b"#!x\n"},
    )
    with zipfile.ZipFile(wheel) as zf:
        original_infos = {i.filename: (i.date_time, i.external_attr) for i in zf.infolist()}

    before, after = SLIM["slim_wheel"](wheel)

    assert 0 < after < before
    members = _read(wheel)
    assert b"plain comment" not in members["demo/__init__.py"]
    assert members["demo/data.bin"] == payload
    with zipfile.ZipFile(wheel) as zf:
        for info in zf.infolist():
            assert (info.date_time, info.external_attr) == original_infos[info.filename]
    record_name = f"{DIST_INFO}/RECORD"
    rows = list(csv.reader(io.StringIO(members[record_name].decode())))
    assert {row[0] for row in rows} == set(members)
    for path, digest, size in rows:
        if path == record_name:
            assert digest == size == ""
            continue
        data = members[path]
        expected = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=")
        assert digest == f"sha256={expected.decode()}" and int(size) == len(data)

    # Idempotent: a second pass rewrites byte-identical members.
    SLIM["slim_wheel"](wheel)
    assert _read(wheel) == members
    assert not list(tmp_path.glob(".slim-*")), "the temporary wheel was left behind"


def test_repack_uses_maximum_lossless_compression(tmp_path: Path) -> None:
    # Structured resources distinguish level 9 from the default level 6; a
    # tiny repeated string would compress identically and miss the regression.
    payload = b"".join(
        f'{{"id":{i},"label":"runtime resource","enabled":true}}\n'.encode() for i in range(4000)
    )
    expected_sizes = {}
    for level in (6, 9):
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
            archive.writestr("data.json", payload, compresslevel=level)
        with zipfile.ZipFile(buffer) as archive:
            expected_sizes[level] = archive.getinfo("data.json").compress_size
    assert expected_sizes[9] < expected_sizes[6]

    wheel = _build_wheel(
        tmp_path, {"demo/__init__.py": b'VALUE = "runtime"\n', "demo/data.json": payload}
    )
    original = _read(wheel)
    SLIM["slim_wheel"](wheel)
    assert _read(wheel) == original
    with zipfile.ZipFile(wheel) as archive:
        assert archive.getinfo("demo/data.json").compress_size == expected_sizes[9]


def test_the_slimmed_wheel_keeps_the_source_wheels_permissions(tmp_path: Path) -> None:
    """``mkstemp`` creates 0600 and ``os.replace`` keeps it; the slimmer must not."""
    wheel = _build_wheel(tmp_path, {"demo/__init__.py": MODULE.encode()})
    wheel.chmod(0o644)
    SLIM["slim_wheel"](wheel)
    assert wheel.stat().st_mode & 0o777 == 0o644


def test_verification_parses_the_written_bytes_so_a_lost_cookie_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The check covers the shipped bytes: dropping a PEP 263 cookie is caught.

    The text-level AST is unchanged when a ``# coding: latin-1`` line is blanked, but the
    written latin-1 bytes are no longer valid UTF-8 — which only parsing the bytes sees.
    """
    data = "# coding: latin-1\ns = 'caf\xe9'\n".encode("latin-1")
    assert SLIM["slim_module"]("demo/m.py", data) == data
    monkeypatch.setitem(
        SLIM["slim_module"].__globals__,
        "strip_comments",
        lambda source: source.replace("# coding: latin-1", ""),
    )
    with pytest.raises(SLIM["SlimError"], match="demo/m.py"):
        SLIM["slim_module"]("demo/m.py", data)


def test_unparseable_module_fails_closed_and_leaves_the_wheel_untouched(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    wheel = _build_wheel(tmp_path, {"demo/bad.py": b"def broken(:\n    pass  # c\n"})
    original = wheel.read_bytes()
    assert SLIM["main"]([str(wheel)]) == 1
    assert "demo/bad.py" in capsys.readouterr().err
    assert wheel.read_bytes() == original
    assert not list(tmp_path.glob(".slim-*"))


def test_an_ast_mismatch_fails_closed(monkeypatch: pytest.MonkeyPatch) -> None:
    """A stripper bug that changes code is caught by the AST comparison, not shipped."""
    # run_path returns a COPY of the module namespace; patch the dict the function
    # actually resolves its globals through.
    monkeypatch.setitem(
        SLIM["slim_module"].__globals__, "strip_comments", lambda source: source.replace("1", "2")
    )
    with pytest.raises(SLIM["SlimError"], match="AST differs"):
        SLIM["slim_module"]("demo/m.py", b"x = 1\n")


def test_a_line_count_mismatch_fails_closed(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(
        SLIM["slim_module"].__globals__, "strip_comments", lambda source: source + "\n"
    )
    with pytest.raises(SLIM["SlimError"], match="line count"):
        SLIM["slim_module"]("demo/m.py", b"x = 1\n")


def test_refuses_a_platform_wheel(tmp_path: Path) -> None:
    wheel = tmp_path / "demo-1.0-py3-none-macosx_11_0_universal2.whl"
    wheel.write_bytes(b"")
    assert SLIM["main"]([str(wheel)]) == 1


def _sized(path: Path, size: int) -> Path:
    with path.open("wb") as handle:
        handle.truncate(size)
    return path


def test_size_guard_passes_within_budget_and_warns_near_it(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _sized(tmp_path / "a-1.0-py3-none-any.whl", 21 * SIZE["MIB"])
    assert SIZE["main"]([str(tmp_path)]) == 0
    assert "::warning::" not in capsys.readouterr().out
    _sized(tmp_path / "a-1.0-py3-none-any.whl", 22 * SIZE["MIB"])
    assert SIZE["main"]([str(tmp_path)]) == 0
    assert "::warning::" in capsys.readouterr().out


def test_size_guard_fails_over_budget(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    _sized(tmp_path / "a-1.0-py3-none-any.whl", SIZE["BUDGET"] + 1)
    assert SIZE["main"]([str(tmp_path)]) == 1
    assert f"over the {SIZE['BUDGET'] / SIZE['MIB']:g} MiB budget" in capsys.readouterr().err


def test_a_tighter_budget_fails_what_the_release_budget_passes(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """PR CI's --budget-mib 25.9 goes red before the release's 26.3 MiB would."""
    _sized(tmp_path / "a-1.0-py3-none-any.whl", int(25.95 * SIZE["MIB"]))
    assert SIZE["main"]([str(tmp_path)]) == 0
    assert SIZE["main"](["--budget-mib", "25.9", str(tmp_path)]) == 1
    assert "over the 25.9 MiB budget" in capsys.readouterr().err
    _sized(tmp_path / "a-1.0-py3-none-any.whl", int(25.9 * SIZE["MIB"]))
    assert SIZE["main"](["--budget-mib", "25.9", str(tmp_path)]) == 0
    assert "over the" not in capsys.readouterr().err


def test_keyagent_overhead_covers_measured_macos_bundles() -> None:
    """The three signed macOS bundles measured 360,968-361,034 B (~0.344 MiB).

    Pin the lower bound at 361,034 B so nobody drops the estimate back below the
    measured 0.133.0 bundle payload, and cap it at the rounded 0.35 MiB allowance.
    """
    overhead = SIZE["KEYAGENT_OVERHEAD"]
    assert int(0.35 * SIZE["MIB"]) >= overhead >= 361_034


def test_v0133_0_pure_wheel_passes_the_pr_line_and_budget_cannot_exceed_release(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Real 0.133.0-0.136.16 pure wheels pass 25.9; 25.95 MiB fails PR, passes 26.3."""
    _sized(tmp_path / "local_operator-0.133.0-py3-none-any.whl", 26_075_947)
    assert SIZE["main"](["--budget-mib", "25.9", str(tmp_path)]) == 0
    assert "::error::" not in capsys.readouterr().err

    # Real PR #5995 pure wheel that failed --budget-mib 25.2 on 3e601383.
    _sized(tmp_path / "local_operator-0.134.13-py3-none-any.whl", 26_447_956)
    assert SIZE["main"](["--budget-mib", "25.9", str(tmp_path)]) == 0
    assert "::error::" not in capsys.readouterr().err

    # Real PR #6053 pure wheel that failed --budget-mib 25.3 on 5c435656d9.
    _sized(tmp_path / "local_operator-0.135.10-py3-none-any.whl", 26_558_891)
    assert SIZE["main"](["--budget-mib", "25.9", str(tmp_path)]) == 0
    assert "::error::" not in capsys.readouterr().err

    # Real PR #6017 pure wheel that failed --budget-mib 25.5 on cac78c0b0a by 10,603 B.
    _sized(tmp_path / "local_operator-0.135.28-py3-none-any.whl", 26_749_291)
    assert SIZE["main"](["--budget-mib", "25.9", str(tmp_path)]) == 0
    assert "::error::" not in capsys.readouterr().err

    # Real PR #6179 pure wheel that failed --budget-mib 25.7 on run 52975725621 by 3,084 B.
    _sized(tmp_path / "local_operator-0.136.16-py3-none-any.whl", 26_951_487)
    assert SIZE["main"](["--budget-mib", "25.9", str(tmp_path)]) == 0
    assert "::error::" not in capsys.readouterr().err

    # Expected macOS wheel at the 25.9 MiB PR ceiling (measured 361,034 B bundles) fits BUDGET.
    mac_dir = tmp_path / "mac"
    mac_dir.mkdir()
    _sized(
        mac_dir / "local_operator-0.135.10-py3-none-macosx_11_0_universal2.whl",
        int(25.9 * SIZE["MIB"]) + 361_034,
    )
    assert SIZE["main"]([str(mac_dir)]) == 0
    assert "over the" not in capsys.readouterr().err

    _sized(tmp_path / "local_operator-0.135.10-py3-none-any.whl", int(25.95 * SIZE["MIB"]))
    assert SIZE["main"]([str(tmp_path)]) == 0
    assert "over the" not in capsys.readouterr().err
    assert SIZE["main"](["--budget-mib", "25.9", str(tmp_path)]) == 1
    assert "over the 25.9 MiB budget" in capsys.readouterr().err

    with pytest.raises(SystemExit):
        SIZE["main"](["--budget-mib", str(SIZE["BUDGET"] / SIZE["MIB"] + 0.1), str(tmp_path)])


def test_the_budget_flag_cannot_raise_the_line(tmp_path: Path) -> None:
    with pytest.raises(SystemExit):
        SIZE["main"](["--budget-mib", str(SIZE["BUDGET"] / SIZE["MIB"] + 0.5), str(tmp_path)])


def test_size_guard_fails_on_an_empty_directory(tmp_path: Path) -> None:
    assert SIZE["main"]([str(tmp_path)]) == 1


def test_wheels_only_rejects_an_sdist_in_the_upload_dir(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _sized(tmp_path / "a-1.0-py3-none-any.whl", 1024)
    (tmp_path / ".gitignore").write_text("*\n")  # what `uv build` drops in its out-dir
    assert SIZE["main"](["--wheels-only", str(tmp_path)]) == 0
    _sized(tmp_path / "a-1.0.tar.gz", 1024)
    assert SIZE["main"]([str(tmp_path)]) == 0, "without the flag an sdist is not checked"
    assert SIZE["main"](["--wheels-only", str(tmp_path)]) == 1
    assert "a-1.0.tar.gz is not a wheel" in capsys.readouterr().err


# --- the phone UI's web build inputs -------------------------------------------------
# A release wheel carries the built bundle (mobile/web/dist/); its build inputs are
# only read to REBUILD a missing dist, so they are dropped when dist is present and
# kept when it is not (see scripts/slim_wheel.py's module docstring).

WEB = "local_operator/mobile/web/"
WEB_INPUTS = {
    WEB + "package.json": b'{"name": "web"}\n',
    WEB + "pnpm-lock.yaml": b"lockfileVersion: '9.0'\n",
    WEB + "src/main.tsx": b"export const x = 1;\n",
    WEB + "src/i18n/en.gen.ts": b"export default {};\n",
    WEB + "scripts/check-bundle.mjs": b"process.exit(0);\n",
    WEB + "public/icon.svg": b"<svg/>\n",
    WEB + ".gitignore": b"node_modules\n",
}
DIST = {
    WEB + "dist/index.html": b"<!doctype html><script src=/assets/a.js></script>\n",
    WEB + "dist/assets/a.js": b"console.log(1);\n",
}
KEPT = {
    "local_operator/__init__.py": b"x = 1\n",
    "local_operator/mobile/static/sw.js": b"self.x = 1;\n",
}


def _assert_record_valid(members: dict[str, bytes]) -> None:
    record_name = f"{DIST_INFO}/RECORD"
    rows = list(csv.reader(io.StringIO(members[record_name].decode())))
    assert {row[0] for row in rows} == set(members)
    for path, digest, size in rows:
        if path == record_name:
            assert digest == size == ""
            continue
        data = members[path]
        expected = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=")
        assert digest == f"sha256={expected.decode()}" and int(size) == len(data)


def test_web_inputs_are_dropped_when_the_built_bundle_is_present(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    wheel = _build_wheel(tmp_path, {**KEPT, **WEB_INPUTS, **DIST})

    SLIM["slim_wheel"](wheel)

    members = _read(wheel)
    assert not [name for name in members if name in WEB_INPUTS]
    for name, data in {**DIST, **KEPT}.items():
        assert members[name] == data, name
    _assert_record_valid(members)
    assert f"dropped {len(WEB_INPUTS)} phone web build input(s)" in capsys.readouterr().out


def test_mobile_static_is_never_dropped(tmp_path: Path) -> None:
    wheel = _build_wheel(tmp_path, {**KEPT, **WEB_INPUTS, **DIST})
    SLIM["slim_wheel"](wheel)
    assert (
        _read(wheel)["local_operator/mobile/static/sw.js"]
        == KEPT["local_operator/mobile/static/sw.js"]
    )


def test_favicons_in_static_and_dist_are_kept_when_web_inputs_drop(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """public/favicon.ico is a build input (Vite copies it into dist) and drops
    with public/, but static/favicon.ico (served by the daemon route) and
    dist/favicon.ico (copied by Vite, served for built shells) must survive."""
    public_ico = WEB + "public/favicon.ico"
    static_ico = "local_operator/mobile/static/favicon.ico"
    dist_ico = WEB + "dist/favicon.ico"
    members_in = {
        **KEPT,
        **WEB_INPUTS,
        public_ico: b"public-ico-source",
        static_ico: b"static-ico-served",
        **DIST,
        dist_ico: b"dist-ico-copied",
    }
    wheel = _build_wheel(tmp_path, members_in)

    SLIM["slim_wheel"](wheel)

    members = _read(wheel)
    assert public_ico not in members
    assert members[static_ico] == b"static-ico-served"
    assert members[dist_ico] == b"dist-ico-copied"
    _assert_record_valid(members)
    capsys.readouterr()


def test_web_inputs_are_kept_without_a_built_bundle(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A source-built wheel keeps the sources `lop mobile install` rebuilds dist from."""
    wheel = _build_wheel(tmp_path, {**KEPT, **WEB_INPUTS})

    SLIM["slim_wheel"](wheel)

    members = _read(wheel)
    for name, data in WEB_INPUTS.items():
        assert members[name] == data, name
    _assert_record_valid(members)
    assert "dropped" not in capsys.readouterr().out


def test_dropping_web_inputs_is_idempotent(tmp_path: Path) -> None:
    wheel = _build_wheel(tmp_path, {**KEPT, **WEB_INPUTS, **DIST})
    SLIM["slim_wheel"](wheel)
    first = _read(wheel)

    SLIM["slim_wheel"](wheel)

    assert _read(wheel) == first


def test_a_bundle_without_assets_is_refused_and_the_wheel_untouched(tmp_path: Path) -> None:
    """Fail closed: stripping sources under a broken dist leaves nothing to rebuild from."""
    wheel = _build_wheel(
        tmp_path, {**KEPT, **WEB_INPUTS, WEB + "dist/index.html": DIST[WEB + "dist/index.html"]}
    )
    original = wheel.read_bytes()

    with pytest.raises(SLIM["SlimError"], match="assets/ is empty"):
        SLIM["slim_wheel"](wheel)

    assert wheel.read_bytes() == original
    assert SLIM["main"]([str(wheel)]) == 1


# --- PyPI cap runway (--runway / --runway-warn-only) ----------------------------------
# No network: the fetch is replaced in the function's own module globals (runpy returns
# a COPY of them, so patching SIZE itself would not reach main()).

NOW = dt.datetime(2026, 11, 16, 12, 0, tzinfo=dt.timezone.utc)
GIB = 1024**3


def _payload(*, used: int, recent: int, old: int = 2) -> dict[str, Any]:
    """PyPI-shaped JSON: ``recent`` releases inside the 30-day window, ``old`` outside,
    ``used`` bytes spread over them; one recent file is yanked (still counted)."""
    total = recent + old
    releases: dict[str, list[dict[str, Any]]] = {}
    for n in range(total):
        when = NOW - dt.timedelta(days=(n % 29) + 0.5 if n < recent else 40 + n)
        stamp = when.strftime("%Y-%m-%dT%H:%M:%S.%fZ")
        size = used // total + (used % total if n == 0 else 0)
        releases[f"0.{n}.0"] = [
            {"size": size, "upload_time_iso_8601": stamp, "yanked": n == 0},
        ]
    releases["0.empty"] = []  # a release with no files is neither size nor cadence
    return {"releases": releases}


def _runway(wheels: list[Path], payload: Any, *, fail_below: float | None = 21) -> list[str]:
    def fetch() -> Any:
        if isinstance(payload, Exception):
            raise payload
        return payload

    return SIZE["runway"](wheels, fail_below=fail_below, fetch=fetch, now=NOW)


def _days(payload: dict[str, Any], per_release: int) -> float:
    used = sum(f["size"] for files in payload["releases"].values() for f in files)
    recent = sum(1 for files in payload["releases"].values() if files) - 2
    return (SIZE["PROJECT_CAP"] - used) / (per_release * recent / 30)


def test_the_cap_is_30_gib() -> None:
    assert SIZE["PROJECT_CAP"] == 32_212_254_720


def test_pure_only_estimates_the_macos_wheel(tmp_path: Path) -> None:
    pure = _sized(tmp_path / "a-1.0-py3-none-any.whl", 17 * SIZE["MIB"])
    size, how = SIZE["release_bytes"]([pure])
    assert size == 2 * 17 * SIZE["MIB"] + SIZE["KEYAGENT_OVERHEAD"] and "estimated" in how
    assert "pure wheel x2 + 0.35 MiB macOS bundles, estimated" == how
    mac = _sized(tmp_path / "a-1.0-py3-none-macosx_11_0_universal2.whl", 18 * SIZE["MIB"])
    assert SIZE["release_bytes"]([pure, mac])[0] == 35 * SIZE["MIB"]


def test_measured_0_133_0_runway_passes_21_day_floor_offline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Real 2026-12-26 PyPI usage/cadence gives ~46 days runway on 0.133.0 wheels."""
    pure = _sized(tmp_path / "a-1.0-py3-none-any.whl", 26_075_947)
    mac = _sized(tmp_path / "a-1.0-py3-none-macosx_11_0_universal2.whl", 26_436_981)
    stamp = (dt.datetime.now(dt.timezone.utc) - dt.timedelta(days=1)).strftime(
        "%Y-%m-%dT%H:%M:%S.%fZ"
    )
    # 11,627,292,369 B used across 254 recent releases (8.47/day) + 1 old release.
    per_file = 11_627_292_369 // 255
    releases: dict[str, list[dict[str, Any]]] = {
        f"0.{n}.0": [
            {
                "size": per_file + (11_627_292_369 % 255 if n == 0 else 0),
                "upload_time_iso_8601": stamp if n < 254 else "2026-10-01T00:00:00Z",
            }
        ]
        for n in range(255)
    }
    monkeypatch.setitem(SIZE["main"].__globals__, "fetch_pypi_json", lambda: {"releases": releases})
    assert SIZE["main"](["--runway", str(tmp_path)]) == 0
    out = capsys.readouterr().out
    assert "52,512,928 B per release (pure + macOS wheels, measured)" in out
    assert "46.3 days" in out

    # Pure-only estimates pure x2 + KEYAGENT_OVERHEAD and also clears 21 days.
    mac.unlink()
    assert SIZE["main"](["--runway", str(tmp_path)]) == 0
    assert "46.3 days" in capsys.readouterr().out

    # Same wheels at 26 GiB used (4 GiB remaining) drop under 21 days and fail --runway.
    for n in range(255):
        releases[f"0.{n}.0"][0]["size"] = (26 * GIB) // 255
    assert SIZE["main"](["--runway", str(tmp_path)]) == 1
    assert "retention decision is the operator's" in capsys.readouterr().err
    assert SIZE["main"](["--runway-warn-only", str(tmp_path)]) == 0
    assert "::warning::PyPI runway is" in capsys.readouterr().out
    assert pure.stat().st_size == 26_075_947


def test_a_long_runway_passes_quietly(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    wheel = _sized(tmp_path / "a-1.0-py3-none-any.whl", 17 * SIZE["MIB"])
    payload = _payload(used=13 * GIB, recent=180)  # 6/day, ~85 days at 34 MiB
    assert _runway([wheel], payload) == []
    out = capsys.readouterr().out
    assert "::warning::" not in out
    assert "cadence 6.00 releases/day (180 in 30 d)" in out
    assert "used 13,958,643,712 B" in out  # the yanked file's bytes are included


def test_under_60_days_warns_but_passes(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    wheel = _sized(tmp_path / "a-1.0-py3-none-any.whl", 17 * SIZE["MIB"])
    payload = _payload(used=20 * GIB, recent=180)
    assert 21 < _days(payload, 34 * SIZE["MIB"] + SIZE["KEYAGENT_OVERHEAD"]) < 60
    assert _runway([wheel], payload) == []
    assert "::warning::PyPI runway is" in capsys.readouterr().out


def test_under_21_days_fails_and_names_the_retention_owner(tmp_path: Path) -> None:
    wheel = _sized(tmp_path / "a-1.0-py3-none-any.whl", 17 * SIZE["MIB"])
    payload = _payload(used=27 * GIB, recent=180)
    assert _days(payload, 34 * SIZE["MIB"] + SIZE["KEYAGENT_OVERHEAD"]) < 21
    problems = _runway([wheel], payload)
    assert len(problems) == 1 and "retention decision is the operator's" in problems[0]


def test_warn_only_never_fails_under_21_days(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    wheel = _sized(tmp_path / "a-1.0-py3-none-any.whl", 17 * SIZE["MIB"])
    assert _runway([wheel], _payload(used=27 * GIB, recent=180), fail_below=None) == []
    assert "::warning::PyPI runway is" in capsys.readouterr().out


@pytest.mark.parametrize(
    "payload",
    [OSError("network unreachable"), {"releases": {"1.0": [{"size": "x"}]}}, {"info": {}}],
    ids=["unreachable", "malformed-file", "no-releases-key"],
)
def test_pypi_unavailable_or_malformed_only_warns(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], payload: Any
) -> None:
    wheel = _sized(tmp_path / "a-1.0-py3-none-any.whl", 17 * SIZE["MIB"])
    assert _runway([wheel], payload) == []
    assert "::warning::PyPI runway check skipped" in capsys.readouterr().out


def test_main_wires_runway_and_warn_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _sized(tmp_path / "a-1.0-py3-none-any.whl", 17 * SIZE["MIB"])
    # 27 GiB used with recent uploads relative to the real clock: under 21 days.
    real_now = dt.datetime.now(dt.timezone.utc)
    stamp = (real_now - dt.timedelta(days=1)).strftime("%Y-%m-%dT%H:%M:%S.%fZ")
    payload = {
        "releases": {
            f"0.{n}.0": [{"size": 27 * GIB // 180, "upload_time_iso_8601": stamp}]
            for n in range(180)
        }
    }
    monkeypatch.setitem(SIZE["main"].__globals__, "fetch_pypi_json", lambda: payload)
    assert SIZE["main"](["--runway", str(tmp_path)]) == 1
    assert "retention decision is the operator's" in capsys.readouterr().err
    assert SIZE["main"](["--runway-warn-only", str(tmp_path)]) == 0
    assert SIZE["main"]([str(tmp_path)]) == 0  # no flag: no PyPI read at all
    with pytest.raises(SystemExit):
        SIZE["main"](["--runway", "--runway-warn-only", str(tmp_path)])


def test_parallel_slim_wheel_is_byte_identical_to_sequential(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Parallel ProcessPoolExecutor slimming must preserve member order and bytes."""
    from scripts import slim_wheel as slim_mod

    members: dict[str, bytes] = {}
    for i in range(40):
        members[f"local_operator/mod_{i:02d}.py"] = (
            f'"""Module docstring {i}."""\n'
            f"# comment {i}\n"
            f"def fn_{i}(x: int) -> int:\n"
            f'    """Function docstring {i}."""\n'
            f"    return x + {i}\n"
        ).encode()
    members["local_operator/locales/en/common.json"] = b'{\n  "hello": "world",\n  "n": 1\n}\n'
    members["local_operator/tui/styles.tcss"] = b"/* banner */\nScreen {\n  padding: 1;\n}\n"

    par_dir = tmp_path / "par"
    seq_dir = tmp_path / "seq"
    par_dir.mkdir()
    seq_dir.mkdir()
    par_wheel = _build_wheel(par_dir, members)
    seq_wheel = _build_wheel(seq_dir, members)

    slim_mod.slim_wheel(par_wheel)
    monkeypatch.setattr(slim_mod, "_PARALLEL_MIN_ITEMS", 10_000)
    slim_mod.slim_wheel(seq_wheel)

    assert _read(par_wheel) == _read(seq_wheel)
    _assert_record_valid(_read(par_wheel))
