"""Portable regressions for missing network-store and audit-lock ancestry."""

from __future__ import annotations

from pathlib import Path

import pytest

from local_operator.network import audit, store


def _deny_missing_ancestry(monkeypatch: pytest.MonkeyPatch, hostile: Path) -> list[Path]:
    """Report every hostile path absent, including its filesystem root."""
    original = Path.exists
    denied = {hostile, *hostile.parents}
    calls: list[Path] = []

    def exists(self: Path) -> bool:
        if self in denied:
            assert self not in calls, "ancestor walk revisited a path"
            calls.append(self)
            return False
        return original(self)

    monkeypatch.setattr(Path, "exists", exists)
    return calls


def test_missing_ancestor_chain_is_finite_and_positive(tmp_path: Path) -> None:
    leaf = tmp_path / "new" / "nested"
    assert store.missing_path_ancestors(leaf) == [leaf, tmp_path / "new"]
    assert store.missing_path_ancestors(tmp_path) == []


def test_unresolvable_root_refuses_strict_durable_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    hostile = tmp_path / "missing-share" / "nested"
    calls = _deny_missing_ancestry(monkeypatch, hostile)
    with pytest.raises(OSError, match="no existing ancestor"):
        store._ensure_private_directory_durable(hostile)
    assert calls
    monkeypatch.undo()
    assert not hostile.exists()


def test_audit_lock_turns_an_unresolvable_root_into_a_refusal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    log = audit.AuditLog(tmp_path, max_bytes=1_000_000, generations=1, max_age_days=1)
    hostile = tmp_path / "missing-share" / "audit.jsonl"
    log._path = hostile
    calls = _deny_missing_ancestry(monkeypatch, hostile.parent)
    assert not log.record_required(audit.AuditEvent(event="panic_raised"))
    assert log.degraded is True
    assert "no existing ancestor" in log.degraded_reason
    assert log._file_lock_depth == 0
    assert log._file_lock_fd is None
    assert calls


def test_audit_flush_degrades_instead_of_repeating_an_unresolvable_parent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    log = audit.AuditLog(tmp_path, max_bytes=1_000_000, generations=1, max_age_days=1)
    hostile = tmp_path / "missing-share" / "audit.jsonl"
    log._path = hostile
    calls = _deny_missing_ancestry(monkeypatch, hostile.parent)
    log._buffer = ['{"event":"panic_raised"}\n']
    log._buffered_bytes = len(log._buffer[0])
    log._flush_locked()
    assert log.degraded is True
    assert "no existing ancestor" in log.degraded_reason
    assert calls
