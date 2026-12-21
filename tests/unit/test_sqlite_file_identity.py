"""Filesystem identities wider than SQLite INTEGER, on any host filesystem."""

from __future__ import annotations

import os
import sqlite3
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace

import pytest

from local_operator.guardrails import provenance as prov
from local_operator.guardrails import removals
from local_operator.library.indexer import LibraryIndexer
from local_operator.library.store import LibraryStore
from local_operator.sqlite_file_identity import decode_stat, encode_stat

SID = "aaaaaaaaaaaa"
OTHER = "bbbbbbbbbbbb"
VOLUME = 16582292655021696721  # Windows 11 volume serial from #5597
FILE_ID = (1 << 127) + 7


def test_stat_integer_boundary_and_exact_sql_equality() -> None:
    values = [
        -(1 << 63) - 1,
        -(1 << 63),
        -1,
        0,
        (1 << 63) - 1,
        1 << 63,
        VOLUME,
        FILE_ID,
        FILE_ID + 1,
    ]
    with closing(sqlite3.connect(":memory:")) as db:
        db.execute("CREATE TABLE ids (value INTEGER UNIQUE)")
        db.executemany("INSERT INTO ids VALUES (?)", [(encode_stat(n),) for n in values])
        for n in values:
            (value,) = db.execute(
                "SELECT value FROM ids WHERE value=?", (encode_stat(n),)
            ).fetchone()
            assert value == (n if -(1 << 63) <= n < (1 << 63) else str(n).encode("ascii"))
            assert decode_stat(value) == n


@pytest.mark.parametrize(
    "invalid", [float(VOLUME), str(VOLUME), b"7", b"+16582292655021696721", b"bad"]
)
def test_invalid_stat_values_are_not_coerced(invalid: object) -> None:
    with pytest.raises(sqlite3.DataError):
        decode_stat(invalid)


def test_library_keeps_full_checkpoint_inode(tmp_path: Path) -> None:
    store = LibraryStore(tmp_path)
    sig = {"size": 123, "mtime": 123.5, "inode": FILE_ID}
    with store.write() as db:
        store.record_session(db, SID, title="wide", sig=sig, complete=True)
        store.record_session(db, OTHER, title="missing", sig=None, complete=False)
    known = store.session(SID)
    assert known is not None and known["sig_inode"] == FILE_ID
    sessions = store.sessions()
    assert sessions[SID] == known and sessions[OTHER]["sig_inode"] == -1
    assert LibraryIndexer._same_signature(known, sig)
    assert not LibraryIndexer._same_signature(known, {**sig, "inode": 7})


@pytest.fixture
def home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path / "state"))
    return tmp_path.resolve()


def _identity(path: str, monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    """Only substitute the target's stat, not path handling or SQLite."""
    st = SimpleNamespace(
        st_mode=os.stat(path).st_mode,
        st_dev=VOLUME,
        st_ino=FILE_ID,
        st_birthtime=0,
        st_ctime_ns=(1 << 65) + 3,
    )
    fs = SimpleNamespace(**vars(os))
    fs.stat = lambda p, **kw: st if p == path else os.stat(p, **kw)
    fs.lstat = lambda p, **kw: st if p == path else os.lstat(p, **kw)
    monkeypatch.setattr(prov, "os", fs)
    monkeypatch.setattr(removals, "os", fs)
    return st


@pytest.mark.parametrize("ino,stamp", [(7, 123), (FILE_ID, (1 << 65) + 3), (1 << 63, -(1 << 64))])
def test_commit_and_attribute_windows_creation(
    home: Path, monkeypatch: pytest.MonkeyPatch, ino: int, stamp: int
) -> None:
    pending = prov.plan_creations("mkdir created", cwd=str(home), env=os.environ)
    assert pending is not None
    target = home / "created"
    target.mkdir()
    path = str(target)
    st = _identity(path, monkeypatch)
    st.st_ino, st.st_ctime_ns = ino, stamp
    assert prov.commit_creations(pending, session_id=SID, env=os.environ, scratchpad=None) == [path]
    record = prov.owned_record(path, SID)
    assert record is not None
    assert (record.dev, record.ino, record.stamp) == (VOLUME, ino, stamp)
    assert prov.exact_record(path, SID) == record
    assert prov.recorded_creators(path) == [SID]
    assert prov.owned_record(path, OTHER) is None
    with closing(prov.ForeignCreations(OTHER)) as foreign:
        hit = foreign.match([path])
        assert hit is not None and hit.record == record


def test_legacy_integer_and_wide_worktree_generations(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = str(home / "tree")
    os.mkdir(path)
    st = _identity(path, monkeypatch)
    st.st_dev, st.st_ino, st.st_ctime_ns = (1 << 63) - 1, 7, -(1 << 63)
    db = prov.ledger_path()
    db.parent.mkdir(parents=True, exist_ok=True)
    # A ledger from before wide identities, not a row written by the new codec.
    with closing(sqlite3.connect(db)) as conn, conn:
        conn.execute(
            "CREATE TABLE created (owner TEXT, path TEXT, dev INTEGER, ino INTEGER,"
            " created_at REAL, creator TEXT, kind TEXT, command TEXT, stamp INTEGER,"
            " PRIMARY KEY(owner, path))"
        )
        conn.execute(
            "INSERT INTO created VALUES (?, ?, ?, ?, 1, ?, 'worktree', 'test', ?)",
            (SID, path, st.st_dev, st.st_ino, SID, st.st_ctime_ns),
        )
    old = prov.owned_record(path, SID)
    assert old is not None and prov.exact_record(path, SID) == old
    assert prov.worktree_creators(path) == {SID}

    # The new file ID shares all 64 low bits with the old one. Neither the
    # Python comparisons nor the strict SQL predicate may revive that row.
    st.st_ino = FILE_ID
    st.st_dev, st.st_ctime_ns = VOLUME, (1 << 65) + 3
    assert prov.write_records(
        [(path, "worktree")], owners=[OTHER], creator=OTHER, command="test"
    ) == [path]
    assert prov.owned_record(path, SID) is None
    assert prov.exact_record(path, SID) is None
    current = prov.owned_record(path, OTHER)
    assert current is not None and prov.exact_record(path, OTHER) == current
    assert prov.worktree_creators(path) == {OTHER}
    for field, delta in (("st_dev", 1), ("st_ino", 1 << 64), ("st_ctime_ns", 1)):
        original = getattr(st, field)
        setattr(st, field, original + delta)
        assert prov.owned_record(path, OTHER) is None
        assert prov.exact_record(path, OTHER) is None
        assert prov.recorded_creators(path) == []
        with pytest.raises(prov.UnattributedWorktree):
            prov.worktree_creators(path)
        setattr(st, field, original)


def test_wide_removal_claims_overlap_only_for_the_same_generation(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = str(home / "claimed")
    os.mkdir(path)
    st = _identity(path, monkeypatch)
    st.st_birthtime = 2**35  # nanoseconds exceed INT64_MAX, even with a stable birth time
    obs = removals.observe(path, session_directory=True)
    assert obs is not None
    first = removals.claim([obs])
    second = removals.claim([obs])
    st.st_ino += 1 << 64
    replacement = removals.observe(path, session_directory=True)
    assert replacement is not None
    third = removals.claim([replacement])
    with closing(sqlite3.connect(removals._path(None))) as conn:
        claims = {
            token: (group, ambiguous)
            for token, group, ambiguous in conn.execute(
                "SELECT token, claim_group, ambiguous FROM removal_claims"
            )
        }
    assert first and second and third and len(claims) == 3
    assert claims[first] == claims[second] and claims[first][1] == 1
    assert claims[third][0] != claims[first][0] and claims[third][1] == 0
