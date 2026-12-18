"""Focused durability and fail-closed tests for Computer's dedicated session registry."""

from __future__ import annotations

import importlib
import json
import os
import shutil
import stat
import uuid
from pathlib import Path

import pytest

from local_operator.server.utils.desktop_sessions import DesktopSessions
from local_operator.wakes import lock as wake_lock
from local_operator.wakes.lock import WakeLockBusy, WakeWriteLock


@pytest.fixture()
def registry():
    return importlib.import_module("local_operator.computer_use.session_registry")


def test_fresh_read_is_inert_and_record_round_trip_has_durable_modes(
    tmp_path: Path, registry
) -> None:
    root = tmp_path / "config"
    root.mkdir()

    assert registry.read_record(root, "default") is None
    assert not (root / "computer-use").exists()

    record = registry.new_record("default", "~", None)
    registry.write_record(root, record)

    directory = registry.registry_dir(root)
    path = registry.record_path(root, "default")
    assert stat.S_IMODE(directory.stat().st_mode) == 0o700
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    assert registry.read_record(root, "default") == record
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert set(payload) == {
        "schema_version",
        "binding",
        "request_id",
        "revision",
        "cwd",
        "model",
        "session_id",
        "created_at",
    }
    assert payload["schema_version"] == 1
    assert payload["session_id"] is None
    assert payload["revision"] == record.revision
    assert len(record.revision) == 32 and record.revision != record.request_id
    assert "token" not in payload and "secret" not in payload

    registry.clear_record(root, record)
    assert registry.read_record(root, "default") is None
    assert registry.lock_path(root, "default").exists() is False


def test_corrupt_future_symlink_and_unknown_owner_records_fail_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, registry
) -> None:
    for kind in ("corrupt", "future", "symlink", "owner"):
        root = tmp_path / kind
        root.mkdir()
        record = registry.new_record("default", "~", None)
        registry.write_record(root, record)
        path = registry.record_path(root, "default")

        if kind == "corrupt":
            path.write_text("{not-json", encoding="utf-8")
        elif kind == "future":
            payload = json.loads(path.read_text(encoding="utf-8"))
            payload["schema_version"] = 99
            path.write_text(json.dumps(payload), encoding="utf-8")
        elif kind == "symlink":
            backup = root / "backup.json"
            path.rename(backup)
            path.symlink_to(backup)
        else:
            monkeypatch.setattr(registry, "_current_uid", lambda: 987654321)

        with pytest.raises(registry.SessionRegistryError) as caught:
            registry.read_record(root, "default")
        assert caught.value.code.startswith("computer_session_")

        # A failed read must never become permission to replace the record.
        with pytest.raises(registry.SessionRegistryError):
            registry.write_record(root, registry.new_record("default", "/new", None))
        monkeypatch.undo()


def test_lock_reuses_wake_write_lock_and_never_needs_unlinking(tmp_path: Path, registry) -> None:
    root = tmp_path / "config"
    root.mkdir()
    first = registry.make_lock(root, "default")
    second = registry.make_lock(root, "default")

    assert isinstance(first, WakeWriteLock)
    assert first.timeout_s == registry.LOCK_WAIT_S == wake_lock.LOCK_WAIT_S
    first.acquire()
    try:
        registry.assert_lock_held(first)
        second.timeout_s = 0  # one non-blocking attempt; this is not the product wait bound
        with pytest.raises(WakeLockBusy):
            second.acquire()
        assert registry.lock_path(root, "default").exists()
    finally:
        first.release()

    second.acquire()
    try:
        registry.assert_lock_held(second)
    finally:
        second.release()
    assert registry.lock_path(root, "default").exists()


def test_lock_symlink_is_refused_before_it_can_be_followed(tmp_path: Path, registry) -> None:
    root = tmp_path / "config"
    root.mkdir()
    lock = registry.make_lock(root, "default")
    lock.acquire()
    lock.release()
    path = registry.lock_path(root, "default")
    backup = root / "lock-backup"
    path.rename(backup)
    path.symlink_to(backup)

    with pytest.raises(registry.SessionRegistryError):
        registry.make_lock(root, "default").acquire()


@pytest.mark.asyncio()
async def test_session_classification_separates_valid_deleted_and_corrupt(
    tmp_path: Path, registry
) -> None:
    root = tmp_path / "config"
    root.mkdir()
    pool = DesktopSessions(root)
    try:
        session_id = await pool.create(str(root))
        session_dir = root / "sessions" / session_id
        marker = session_dir / "desktop.json"
        original = marker.read_bytes()

        assert registry.classify_session(root, session_id, pool.session_id_servable) == "valid"

        marker.write_text("{broken", encoding="utf-8")
        with pytest.raises(registry.SessionRegistryError):
            registry.classify_session(root, session_id, pool.session_id_servable)

        marker.write_bytes(original)
        payload = json.loads(original)
        payload["version"] = 99
        marker.write_text(json.dumps(payload), encoding="utf-8")
        with pytest.raises(registry.SessionRegistryError):
            registry.classify_session(root, session_id, pool.session_id_servable)

        marker.write_bytes(original)
        backup = session_dir / "marker-backup"
        marker.rename(backup)
        marker.symlink_to(backup)
        with pytest.raises(registry.SessionRegistryError):
            registry.classify_session(root, session_id, pool.session_id_servable)
        marker.unlink()
        backup.rename(marker)

        # Only a definitively absent directory is deletion. A marker missing from
        # an extant directory is uncertain state, not permission to replace.
        marker.unlink()
        with pytest.raises(registry.SessionRegistryError):
            registry.classify_session(root, session_id, pool.session_id_servable)
        marker.write_bytes(original)

        shutil.rmtree(session_dir)
        assert registry.classify_session(root, session_id, pool.session_id_servable) == "deleted"
    finally:
        await pool.close()


def test_binding_validation_rejects_traversal_and_non_canonical_names(
    tmp_path: Path, registry
) -> None:
    for binding in (
        "",
        ".",
        "..",
        "../default",
        "default/other",
        "/tmp/default",
        "a" * 65,
        "Default",
    ):
        with pytest.raises(registry.SessionRegistryError):
            registry.new_record(binding, "~", None)
        with pytest.raises(registry.SessionRegistryError):
            registry.read_record(tmp_path, binding)

    record = registry.new_record("default", "~", None, request_id=str(uuid.uuid4()))
    assert record.binding == "default"
    assert os.path.basename(registry.record_path(tmp_path, "default").name) == "default.json"
    later = registry.new_record("default", "~", None)
    assert later.revision != record.revision
    assert later.request_id != record.request_id


def test_root_key_is_stable_non_path_cache_namespace_not_auth(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, registry
) -> None:
    before = registry.root_key(tmp_path)
    monkeypatch.setenv("LOCAL_OPERATOR_RELAY_URL", "https://relay.invalid/one")
    monkeypatch.setenv("LOCAL_OPERATOR_RELAY_TOKEN", "synthetic-one")
    after = registry.root_key(tmp_path)
    assert before == after
    assert len(before) == 64 and str(tmp_path.resolve()) not in before
    monkeypatch.setenv("LOCAL_OPERATOR_RELAY_URL", "https://relay.invalid/two")
    monkeypatch.setenv("LOCAL_OPERATOR_RELAY_TOKEN", "synthetic-two")
    assert registry.root_key(tmp_path) == before


def test_unresolvable_root_key_is_a_typed_refusal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, registry
) -> None:
    def broken_resolve(self):
        raise RuntimeError("synthetic symlink loop")

    monkeypatch.setattr(Path, "resolve", broken_resolve)
    with pytest.raises(registry.SessionRegistryError) as caught:
        registry.root_key(tmp_path)
    assert caught.value.code == "computer_session_owner_unknown"


def test_desktop_marker_default_bytes_stay_compatible(tmp_path: Path) -> None:
    from local_operator.server.utils.desktop_sessions import write_desktop_marker
    from local_operator.session.retention import read_desktop_shape

    directory = tmp_path / "sessions" / "ordinary01"
    directory.mkdir(parents=True)
    write_desktop_marker(directory, tmp_path)

    marker = directory / "desktop.json"
    assert marker.read_bytes() == json.dumps({"version": 1, "cwd": str(tmp_path)}).encode()
    assert read_desktop_shape(directory) == ""


def test_desktop_marker_computer_shape_round_trips_additively(tmp_path: Path) -> None:
    from local_operator.server.utils.desktop_sessions import write_desktop_marker
    from local_operator.session.retention import read_desktop_shape

    directory = tmp_path / "sessions" / "computer01"
    directory.mkdir(parents=True)
    write_desktop_marker(directory, tmp_path, shape="computer")

    marker = directory / "desktop.json"
    assert json.loads(marker.read_text(encoding="utf-8")) == {
        "version": 1,
        "cwd": str(tmp_path),
        "shape": "computer",
    }
    assert read_desktop_shape(directory) == "computer"
