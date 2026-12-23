"""``read_lineage`` reuses parsed rows without ever answering differently.

The registry decides who may act for whom, so the contract is equality with a
fresh parse in every state of the file, not "usually right". The reference is
the module's own uncached loop, reached by switching the cache off.
"""

from __future__ import annotations

import json
import os
import sys
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from local_operator.guardrails import provenance as prov


@pytest.fixture(autouse=True)
def _fresh_cache() -> Iterator[None]:
    prov._lineage_cache.clear()
    yield
    prov._lineage_cache.clear()


def _row(child: str, **over: Any) -> bytes:
    row = {"child": child, "origin": "subagent", "parent": "root", "opener": None, "at": 1.0}
    return (json.dumps({**row, **over}) + "\n").encode()


def _outcome(root: Path, *, strict: bool) -> Any:
    try:
        return dict(prov.read_lineage(root, strict=strict))
    except (OSError, ValueError) as exc:
        return type(exc)


def _reference(root: Path, *, strict: bool) -> Any:
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(prov, "_cached_lineage", lambda *_a, **_k: None)
        return _outcome(root, strict=strict)


def _registry(root: Path, data: bytes) -> Path:
    path = prov.lineage_path(root)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return path


def _age(path: Path) -> None:
    """Move the file's times outside the "could still change" window."""
    old = time.time() - 3600
    os.utime(path, (old, old))


#: Successive contents of ONE file; each step is compared after the last one warmed
#: the cache, so appends, rewrites and damage all meet a populated index.
_STATES: list[tuple[str, bytes]] = [
    ("two rows", _row("a") + _row("b")),
    ("append", _row("a") + _row("b") + _row("c", parent="a")),
    ("a later row cannot re-parent", _row("a") + _row("b") + _row("a", parent="evil")),
    ("same size, first row changed", _row("a", parent="toor") + _row("b") + _row("a")),
    ("shorter", _row("a")),
    ("empty", b""),
    ("crlf and bare cr", _row("a").replace(b"\n", b"\r\n") + _row("b")[:-1] + b"\r" + _row("c")),
    ("torn last line", _row("a") + _row("b")[:20]),
    ("unterminated but whole", _row("a") + _row("b")[:-1]),
    ("torn line glued to the next append", _row("a") + _row("b")[:20] + _row("c") + _row("d")),
    ("not json", _row("a") + b"nope\n" + _row("b")),
    ("damage repaired", _row("a") + _row("b")),
    ("damage appended", _row("a") + _row("b") + b"[]\n"),
    ("append after damage", _row("a") + _row("b") + b"[]\n" + _row("c")),
    ("bad utf-8", _row("a") + b'{"child": "b\xff", "origin": "subagent"}\n' + _row("c")),
    ("bad child id", _row("a") + _row("../x")),
    ("no origin", _row("a") + _row("b", origin="")),
    ("blank line", _row("a") + b"\n" + _row("b")),
    ("unknown field and escapes", _row("a", extra=[1, "x"]) + _row("caf\\u0065")),
]


def test_every_state_of_the_file_reads_like_a_fresh_parse(tmp_path: Path) -> None:
    for aged in (False, True):
        for name, data in _STATES:
            path = _registry(tmp_path, data)
            if aged:
                _age(path)
            for _ in range(2):  # the second pass is the one served from the index
                for strict in (False, True):
                    got = _outcome(tmp_path, strict=strict)
                    assert got == _reference(tmp_path, strict=strict), (name, strict, aged)


def _count_parses(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    parsed: list[int] = []
    real = prov.json.loads

    def loads(*args: Any, **kwargs: Any) -> Any:
        parsed.append(1)
        return real(*args, **kwargs)

    monkeypatch.setattr(prov.json, "loads", loads)
    return parsed


def test_known_rows_are_not_parsed_again_and_an_append_costs_its_own_rows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _registry(tmp_path, b"".join(_row(f"s{n}") for n in range(500)))
    prov.read_lineage(tmp_path)
    parsed = _count_parses(monkeypatch)
    for strict in (False, True):
        assert len(prov.read_lineage(tmp_path, strict=strict)) == 500
    assert not parsed, f"{len(parsed)} known rows were parsed again"
    before = prov.read_lineage(tmp_path)
    prov.record_lineage("fresh", origin="subagent", parent="s1", state_root=tmp_path)
    assert prov.read_lineage(tmp_path)["fresh"]["parent"] == "s1"
    assert len(parsed) == 1
    assert "fresh" not in before, "a snapshot a reader holds changed under it"


def test_a_strict_read_trusts_the_bytes_not_the_timestamps(tmp_path: Path) -> None:
    """The worst case for a stat key: same inode, size and stamp, other bytes."""
    path = _registry(tmp_path, _row("aa") + _row("bb"))
    prov.read_lineage(tmp_path, strict=True)
    with open(path, "r+b") as fh:
        fh.write(_row("zz"))
    info = os.stat(path)
    stamp = (
        info.st_dev,
        info.st_ino,
        info.st_mode,
        info.st_size,
        info.st_mtime_ns,
        info.st_ctime_ns,
    )
    key = os.fspath(path)
    prov._lineage_cache[key] = prov.replace(prov._lineage_cache[key], stamp=stamp)
    assert set(prov.read_lineage(tmp_path, strict=True)) == {"zz", "bb"}


def test_a_just_written_file_never_gets_a_trusted_stamp(tmp_path: Path) -> None:
    """A write in the same clock tick as the read would leave the stamp alone."""
    path = _registry(tmp_path, _row("aa"))
    prov.read_lineage(tmp_path)
    assert prov._lineage_cache[os.fspath(path)].stamp is None


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX links and modes")
@pytest.mark.parametrize("damage", ["link", "unreadable", "fifo", "directory", "gone"])
def test_a_warm_index_never_hides_an_unopenable_registry(tmp_path: Path, damage: str) -> None:
    if damage == "unreadable" and os.geteuid() == 0:
        pytest.skip("root reads everything")
    path = _registry(tmp_path, _row("a"))
    _age(path)
    assert prov.read_lineage(tmp_path, strict=True)
    if damage == "unreadable":
        path.chmod(0)
    else:
        kept = path.rename(path.with_name("kept"))
        if damage == "link":
            path.symlink_to(kept)
        elif damage == "fifo":
            os.mkfifo(path)
        elif damage == "directory":
            path.mkdir()
    try:
        assert _outcome(tmp_path, strict=False) == {}
        if damage == "gone":
            assert _outcome(tmp_path, strict=True) == {}
        else:
            with pytest.raises(OSError):
                prov.read_lineage(tmp_path, strict=True)
    finally:
        if damage == "unreadable":
            path.chmod(0o600)
