"""The temporary-chat mark: exact-schema reader, admission, Keep, tombstones.

``session/temporary.py`` decides which conversations the cleanup pass may
delete, so every reading that is not EXACTLY the shape it writes must come out
"not temporary" (retained). These cells pin that direction.
"""

from __future__ import annotations

import errno
import json
import os
import time
from pathlib import Path

import pytest

from local_operator.session import temporary
from local_operator.session.temporary import (
    CODE_IN_PROJECT,
    CODE_MARK_FAILED,
    CODE_NOT_FOUND,
    CODE_NOT_USER,
    CODE_PINNED,
    MARK_NAME,
    STATE_NAME,
    TOMBSTONES_NAME,
    clamp_idle_minutes,
    deleted_at,
    is_marked,
    is_marked_path,
    pin_refusal,
    read_mark,
    read_state,
    read_tombstones,
    row_info,
    write_mark,
)

SID = "a" * 12


def _session(root: Path, session_id: str = SID, *, origin: str | None = None) -> Path:
    directory = root / "sessions" / session_id
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "transcript.jsonl").write_text('{"type":"message"}\n', encoding="utf-8")
    if origin is not None:
        (directory / "origin.json").write_text(json.dumps({"origin": origin}), encoding="utf-8")
    return directory


def _raw_mark(directory: Path, payload: object) -> None:
    (directory / MARK_NAME).write_text(
        payload if isinstance(payload, str) else json.dumps(payload), encoding="utf-8"
    )


# -- the reader: exact schema or nothing -------------------------------------


def test_a_written_mark_reads_back(tmp_path: Path) -> None:
    directory = _session(tmp_path)
    assert write_mark(tmp_path, SID, True, by="tui").ok
    mark = read_mark(directory)
    assert mark is not None and mark.session_id == SID and mark.by == "tui"
    assert is_marked(tmp_path, SID) and is_marked_path(directory)


@pytest.mark.parametrize(
    "payload",
    [
        "",
        "{",
        '{"v": 1, "temporary": true, "session_id": "aaaaaaaaaaaa", "marked_at": 1',  # torn
        "[]",
        "null",
        {"v": 2, "temporary": True, "session_id": SID, "marked_at": 1.0},
        {"v": 1, "temporary": "true", "session_id": SID, "marked_at": 1.0},
        {"v": 1, "temporary": 1, "session_id": SID, "marked_at": 1.0},
        {"v": 1, "temporary": True, "session_id": "b" * 12, "marked_at": 1.0},
        {"v": 1, "temporary": True, "marked_at": 1.0},
        {"v": 1, "temporary": True, "session_id": SID},
        {"v": 1, "temporary": True, "session_id": SID, "marked_at": "1"},
        {"v": 1, "temporary": True, "session_id": SID, "marked_at": True},
        {"v": 1, "temporary": True, "session_id": SID, "marked_at": time.time() + 3600},
        {"v": 1, "temporary": False, "session_id": SID, "kept_at": 1.0},
    ],
)
def test_every_other_shape_reads_as_not_temporary(tmp_path: Path, payload: object) -> None:
    directory = _session(tmp_path)
    _raw_mark(directory, payload)
    assert read_mark(directory) is None
    assert not is_marked_path(directory)


def test_a_non_finite_marked_at_is_not_temporary(tmp_path: Path) -> None:
    directory = _session(tmp_path)
    (directory / MARK_NAME).write_text(
        '{"v": 1, "temporary": true, "session_id": "%s", "marked_at": NaN}' % SID,
        encoding="utf-8",
    )
    assert read_mark(directory) is None


def test_a_cut_multibyte_character_does_not_raise(tmp_path: Path) -> None:
    directory = _session(tmp_path)
    (directory / MARK_NAME).write_bytes(b'{"v": 1, "by": "\xe2\x82')
    assert read_mark(directory) is None


def test_a_malformed_id_is_never_temporary(tmp_path: Path) -> None:
    assert not is_marked(tmp_path, "../x")
    assert not is_marked(tmp_path, "")


# -- writing: Keep is a write, the mtime is preserved -------------------------


def test_keep_is_a_write_not_an_unlink(tmp_path: Path) -> None:
    directory = _session(tmp_path)
    assert write_mark(tmp_path, SID, True, by="desktop").ok
    assert write_mark(tmp_path, SID, False, by="desktop").ok
    payload = json.loads((directory / MARK_NAME).read_text(encoding="utf-8"))
    assert payload["temporary"] is False and "kept_at" in payload
    assert read_mark(directory) is None


def test_marking_is_not_activity(tmp_path: Path) -> None:
    directory = _session(tmp_path)
    os.utime(directory, (1000.0, 1000.0))
    assert write_mark(tmp_path, SID, True, by="cli").ok
    assert directory.stat().st_mtime == 1000.0
    # No temp file is left behind.
    assert sorted(p.name for p in directory.iterdir()) == [MARK_NAME, "transcript.jsonl"]


def test_a_missing_session_is_not_found(tmp_path: Path) -> None:
    assert write_mark(tmp_path, SID, True, by="cli").code == CODE_NOT_FOUND
    assert write_mark(tmp_path, "../etc", True, by="cli").code == CODE_NOT_FOUND


def test_a_write_that_cannot_land_fails(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _session(tmp_path)
    monkeypatch.setattr(temporary, "_write_mark_file", lambda *_a, **_k: False)
    assert write_mark(tmp_path, SID, True, by="cli").code == CODE_MARK_FAILED


# -- Guard observation: only confirmed absence, not the retention verdict -------

_requires_guard_metadata = pytest.mark.skipif(
    not (
        getattr(os, "O_DIRECTORY", 0)
        and getattr(os, "O_NOFOLLOW", 0)
        and {os.open, os.stat} <= os.supports_dir_fd
        and os.stat in os.supports_follow_symlinks
    ),
    reason="requires no-follow directory-relative metadata",
)


def test_guard_veto_survives_a_real_keep(tmp_path: Path) -> None:
    config_dir = tmp_path.resolve()
    directory = _session(config_dir)

    assert write_mark(config_dir, SID, True, by="desktop").ok
    assert is_marked(config_dir, SID)
    assert not temporary.guard_temporary_marker_absent(
        config_dir, SID, expected_session_dir=directory
    )

    assert write_mark(config_dir, SID, False, by="desktop").ok
    assert not is_marked(config_dir, SID)
    payload = json.loads((directory / MARK_NAME).read_text(encoding="utf-8"))
    assert payload["temporary"] is False and "kept_at" in payload
    assert not temporary.guard_temporary_marker_absent(
        config_dir, SID, expected_session_dir=directory
    ), "Keep retains the chat but leaves the Guard veto in place"


@_requires_guard_metadata
def test_guard_confirms_absence_without_touching_the_store(tmp_path: Path) -> None:
    config_dir = tmp_path.resolve()
    directory = _session(config_dir)
    paths = (config_dir, directory.parent, directory, directory / "transcript.jsonl")
    before = [(path.stat().st_mtime_ns, path.stat().st_ctime_ns) for path in paths]
    assert temporary.guard_temporary_marker_absent(config_dir, SID, expected_session_dir=directory)
    assert [(path.stat().st_mtime_ns, path.stat().st_ctime_ns) for path in paths] == before
    assert list(directory.parent.iterdir()) == [directory]
    assert list(directory.iterdir()) == [directory / "transcript.jsonl"]


@pytest.mark.parametrize(
    "payload", [b"not JSON", b'{"v":1,"temporary":', b""], ids=["corrupt", "torn", "unreadable"]
)
def test_guard_vetoes_invalid_or_unreadable_markers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, payload: bytes
) -> None:
    config_dir = tmp_path.resolve()
    directory = _session(config_dir)
    marker = directory / MARK_NAME
    marker.write_bytes(payload)
    if not payload:
        marker.chmod(0)
    assert not is_marked(config_dir, SID)

    def unexpected_open(*_args, **_kwargs):
        pytest.fail("the observer must not open a marker for reading")

    with monkeypatch.context() as patch:
        patch.setattr(Path, "open", unexpected_open)
        assert not temporary.guard_temporary_marker_absent(
            config_dir, SID, expected_session_dir=directory
        )


@_requires_guard_metadata
@pytest.mark.parametrize("failure", [errno.EACCES, errno.EIO, errno.ENOTDIR])
def test_guard_vetoes_ambiguous_marker_metadata(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure: int
) -> None:
    config_dir = tmp_path.resolve()
    directory = _session(config_dir)
    stat = os.stat
    observed = False

    def unreliable_stat(path, *args, **kwargs):
        nonlocal observed
        if path == MARK_NAME:
            assert kwargs.get("dir_fd") is not None and kwargs.get("follow_symlinks") is False
            observed = True
            raise OSError(failure, os.strerror(failure))
        return stat(path, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(os, "supports_dir_fd", os.supports_dir_fd | {unreliable_stat})
        patch.setattr(
            os, "supports_follow_symlinks", os.supports_follow_symlinks | {unreliable_stat}
        )
        patch.setattr(os, "stat", unreliable_stat)
        assert not temporary.guard_temporary_marker_absent(
            config_dir, SID, expected_session_dir=directory
        )
    assert observed


@_requires_guard_metadata
def test_guard_requires_read_access_to_the_session_directory(tmp_path: Path) -> None:
    config_dir = tmp_path.resolve()
    directory = _session(config_dir)
    # A searchable directory can still be unreadable; lstat alone would grant it.
    directory.chmod(0o100)
    try:
        if os.access(directory, os.R_OK):
            pytest.skip("requires a non-privileged reader")
        assert not temporary.guard_temporary_marker_absent(
            config_dir, SID, expected_session_dir=directory
        )
    finally:
        directory.chmod(0o700)


@_requires_guard_metadata
def test_guard_vetoes_a_directory_replaced_during_lookup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config_dir = tmp_path.resolve()
    directory = _session(config_dir)
    stat = os.stat
    replaced = False

    def replace_at_lookup(path, *args, **kwargs):
        nonlocal replaced
        if path == MARK_NAME:
            assert kwargs.get("dir_fd") is not None and kwargs.get("follow_symlinks") is False
            directory.rename(config_dir / "detached")
            _raw_mark(_session(config_dir), {"temporary": False})
            replaced = True
        return stat(path, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(os, "supports_dir_fd", os.supports_dir_fd | {replace_at_lookup})
        patch.setattr(
            os, "supports_follow_symlinks", os.supports_follow_symlinks | {replace_at_lookup}
        )
        patch.setattr(os, "stat", replace_at_lookup)
        assert not temporary.guard_temporary_marker_absent(
            config_dir, SID, expected_session_dir=directory
        )
    assert replaced


@_requires_guard_metadata
@pytest.mark.parametrize("part", ["config", "sessions", "session"])
@pytest.mark.parametrize("obstacle", ["missing", "file", "symlink", "dangling"])
def test_guard_vetoes_bad_directory_components(tmp_path: Path, part: str, obstacle: str) -> None:
    root = tmp_path.resolve()
    config_dir = root / "config"
    directory = config_dir / "sessions" / SID
    blocked = {"config": config_dir, "sessions": directory.parent, "session": directory}[part]
    blocked.parent.mkdir(parents=True, exist_ok=True)
    is_link = obstacle in {"symlink", "dangling"}
    if obstacle == "file":
        blocked.touch()
    elif is_link:
        target = root / "elsewhere"
        if obstacle == "symlink":
            (target / directory.relative_to(blocked)).mkdir(parents=True)
        blocked.symlink_to(target, target_is_directory=True)
    try:
        assert not temporary.guard_temporary_marker_absent(
            config_dir, SID, expected_session_dir=directory
        )
    finally:
        # Only the synthetic link needs to go before the broker-free teardown audit.
        if is_link:
            blocked.unlink()


@_requires_guard_metadata
@pytest.mark.parametrize("dangling", [False, True])
def test_guard_vetoes_marker_symlinks(tmp_path: Path, dangling: bool) -> None:
    config_dir = tmp_path.resolve()
    directory = _session(config_dir)
    target = directory / "transcript.jsonl" if not dangling else directory / "absent"
    marker = directory / MARK_NAME
    marker.symlink_to(target)
    try:
        assert not temporary.guard_temporary_marker_absent(
            config_dir, SID, expected_session_dir=directory
        )
    finally:
        marker.unlink()


@_requires_guard_metadata
def test_guard_requires_the_authoritative_path(tmp_path: Path) -> None:
    root = tmp_path.resolve()
    actual = _session(root / "config")
    assert not temporary.guard_temporary_marker_absent(
        root / "config", SID, expected_session_dir=None
    )
    other = _session(root / "other")
    # Even a marker-free ordinary directory with the right leaf is not the expected one.
    assert not temporary.guard_temporary_marker_absent(
        root / "config", SID, expected_session_dir=other
    )
    _session(root / "config" / "nested")
    alias = root / "alias"
    alias.symlink_to(root / "config", target_is_directory=True)
    try:
        # The supplied config and session paths agree, but a symlink above config redirects them.
        assert not temporary.guard_temporary_marker_absent(
            alias / "nested", SID, expected_session_dir=alias / "nested" / "sessions" / SID
        )
    finally:
        alias.unlink()
    for session_id in ("", ".", "..", "../" + SID, "/" + SID, "x\\" + SID, "\x00"):
        assert not temporary.guard_temporary_marker_absent(
            root / "config", session_id, expected_session_dir=actual.parent / session_id
        )
    walked = root / "other" / ".." / "config"
    assert not temporary.guard_temporary_marker_absent(
        walked, SID, expected_session_dir=walked / "sessions" / SID
    )


def test_guard_vetoes_an_unsupported_metadata_platform(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config_dir = tmp_path.resolve()
    directory = _session(config_dir)
    with monkeypatch.context() as patch:
        patch.setattr(os, "supports_follow_symlinks", set())
        assert not temporary.guard_temporary_marker_absent(
            config_dir, SID, expected_session_dir=directory
        )


# -- admission ----------------------------------------------------------------


@pytest.mark.parametrize("origin", ["subagent", "agent-shell", "agent-workstream", "agent-config"])
def test_only_the_users_own_or_a_fork_may_be_marked(tmp_path: Path, origin: str) -> None:
    directory = _session(tmp_path, origin=origin)
    assert write_mark(tmp_path, SID, True, by="cli").code == CODE_NOT_USER
    assert not (directory / MARK_NAME).exists()


def test_a_fork_may_be_marked(tmp_path: Path) -> None:
    _session(tmp_path, origin="fork")
    assert write_mark(tmp_path, SID, True, by="cli").ok


def test_a_pinned_session_is_refused(tmp_path: Path) -> None:
    _session(tmp_path)
    (tmp_path / "sidebar-pins.json").write_text(json.dumps([SID]), encoding="utf-8")
    assert write_mark(tmp_path, SID, True, by="cli").code == CODE_PINNED


def test_unreadable_pins_refuse_the_mark(tmp_path: Path) -> None:
    _session(tmp_path)
    (tmp_path / "sidebar-pins.json").write_text("{not json", encoding="utf-8")
    assert write_mark(tmp_path, SID, True, by="cli").code == CODE_MARK_FAILED


def test_a_project_linked_session_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _session(tmp_path)
    monkeypatch.setattr(temporary, "_linked_to_project", lambda *_a: True)
    assert write_mark(tmp_path, SID, True, by="cli").code == CODE_IN_PROJECT


def test_keep_has_no_admission(tmp_path: Path) -> None:
    _session(tmp_path, origin="subagent")
    assert write_mark(tmp_path, SID, False, by="cli").ok


def test_pin_refusal_names_the_code(tmp_path: Path) -> None:
    _session(tmp_path)
    assert pin_refusal(tmp_path, SID) == ""
    write_mark(tmp_path, SID, True, by="cli")
    assert pin_refusal(tmp_path, SID) == "session_temporary"


# -- tombstones ----------------------------------------------------------------


def _tombstones(root: Path, entries: object) -> None:
    (root / "sessions").mkdir(parents=True, exist_ok=True)
    (root / "sessions" / TOMBSTONES_NAME).write_text(json.dumps(entries), encoding="utf-8")


def test_a_tombstone_answers_only_when_the_directory_is_gone(tmp_path: Path) -> None:
    now = time.time()
    _tombstones(tmp_path, [{"id": SID, "deleted_at": now - 10}])
    assert deleted_at(tmp_path, SID, now=now) == now - 10
    _session(tmp_path)  # a removal that was refused: the session is alive
    assert deleted_at(tmp_path, SID, now=now) is None


def test_tombstones_prune_at_read(tmp_path: Path) -> None:
    now = time.time()
    _tombstones(
        tmp_path,
        [
            {"id": "b" * 12, "deleted_at": now - 8 * 86400},
            {"id": "c" * 12, "deleted_at": now},
            {"id": "../x", "deleted_at": now},
            {"id": "d" * 12, "deleted_at": "soon"},
            "junk",
        ],
    )
    assert [entry["id"] for entry in read_tombstones(tmp_path, now=now)] == ["c" * 12]


def test_tombstones_are_capped(tmp_path: Path) -> None:
    now = time.time()
    _tombstones(tmp_path, [{"id": f"{i:012x}", "deleted_at": now} for i in range(1200)])
    assert len(read_tombstones(tmp_path, now=now)) == temporary.TOMBSTONE_CAP


def test_reads_create_nothing(tmp_path: Path) -> None:
    (tmp_path / "sessions").mkdir()
    assert read_tombstones(tmp_path) == []
    assert deleted_at(tmp_path, SID) is None
    assert read_state(tmp_path)["sessions"] == {}
    assert list((tmp_path / "sessions").iterdir()) == []


# -- the window and the row object ---------------------------------------------


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (15, 15),
        (30, 30),
        (1, 15),
        (16, 30),
        (31, 120),
        (121, 1440),
        (99999, 1440),
        ("30", 30),
        ("junk", 30),
        (None, 30),
        (True, 30),
        (29.5, 30),
    ],
)
def test_the_window_clamps_up(value: object, expected: int) -> None:
    assert clamp_idle_minutes(value) == expected


def test_row_info_without_a_hold(tmp_path: Path) -> None:
    directory = _session(tmp_path)
    write_mark(tmp_path, SID, True, by="cli", now=1000.0)
    info = row_info(directory, idle_minutes=30, state=None, now=1100.0, activity=900.0)
    assert info == {"marked_at": 1000.0, "idle_minutes": 30, "deletes_at": 2800.0, "hold": None}


def test_row_info_with_a_fresh_hold_and_a_stale_one(tmp_path: Path) -> None:
    directory = _session(tmp_path)
    write_mark(tmp_path, SID, True, by="cli", now=1000.0)
    state = {
        "v": 1,
        "evaluated_at": 1050.0,
        "sessions": {SID: {"held_at": 1050.0, "hold": "running"}},
    }
    held = row_info(directory, idle_minutes=30, state=state, now=1100.0, activity=900.0)
    assert held is not None and held["hold"] == "running" and held["deletes_at"] is None
    stale = row_info(directory, idle_minutes=30, state=state, now=1050.0 + 200, activity=900.0)
    assert stale is not None and stale["hold"] is None
    # The window restarts from the end of the hold.
    assert stale["deletes_at"] == 1050.0 + 1800


def test_row_info_is_none_for_a_kept_chat(tmp_path: Path) -> None:
    directory = _session(tmp_path)
    write_mark(tmp_path, SID, False, by="cli")
    assert row_info(directory, idle_minutes=30, state=None) is None


def test_state_file_name_is_store_level() -> None:
    assert STATE_NAME.startswith(".") and TOMBSTONES_NAME.startswith(".")


def test_the_change_token_moves_on_mark_keep_expiry_and_hold_only(tmp_path: Path) -> None:
    # C-10: the store-level facts a repainting listing needs; a mark restores
    # its directory mtime, so it is the stamp that moves.
    from local_operator.session.temporary import change_token

    sid = "c" * 12
    (tmp_path / "sessions" / sid).mkdir(parents=True)
    first = change_token(tmp_path)
    assert change_token(tmp_path) == first, "reading never moves it"
    assert write_mark(tmp_path, sid, True, by="cli").ok
    marked = change_token(tmp_path)
    assert marked != first
    assert write_mark(tmp_path, sid, False, by="desktop").ok
    kept = change_token(tmp_path)
    assert kept != marked
    state = tmp_path / "sessions" / STATE_NAME
    state.write_text(
        json.dumps({"v": 1, "evaluated_at": 1.0, "sessions": {sid: {"held_at": 1.0, "hold": None}}})
    )
    held_none = change_token(tmp_path)
    state.write_text(
        json.dumps({"v": 1, "evaluated_at": 2.0, "sessions": {sid: {"held_at": 2.0, "hold": None}}})
    )
    os.utime(state, ns=(time.time_ns() + 10**9, time.time_ns() + 10**9))
    assert change_token(tmp_path) == held_none, "a pass that changed no hold is silent"
    state.write_text(
        json.dumps(
            {"v": 1, "evaluated_at": 3.0, "sessions": {sid: {"held_at": 3.0, "hold": "running"}}}
        )
    )
    os.utime(state, ns=(time.time_ns() + 2 * 10**9, time.time_ns() + 2 * 10**9))
    assert change_token(tmp_path) != held_none
    before_expiry = change_token(tmp_path)
    (tmp_path / "sessions" / TOMBSTONES_NAME).write_text(
        json.dumps([{"id": sid, "deleted_at": 1.0}])
    )
    assert change_token(tmp_path) != before_expiry


def test_the_dead_duplicate_refusal_is_gone() -> None:
    # C-14 (review R1-n1): one ``TemporarySessionError``, in ``projects``.
    from local_operator.session import temporary as module

    assert not hasattr(module, "TemporarySessionError")
    assert not hasattr(module, "require_not_temporary")
