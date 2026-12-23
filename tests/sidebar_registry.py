"""Session-only discovery re-keying for fixtures with same-process owners."""

from __future__ import annotations

from pathlib import Path
from typing import Any


def rekey_session_registry(monkeypatch: Any) -> None:
    """Let multiple fixture sessions share a PID without changing other registries.

    The runtime registry also publishes peers and serve daemons, whose protocol
    deliberately has no ``session_id``. Only session records need the fixture's
    alternate key; capturing both original operations keeps every other namespace
    on its real publication/cleanup path, including its return values and errors.

    THE SEAM IS ``_write_record``, the one function every record write goes
    through. ``registry.publish`` is not: a ``RecordPublisher`` writes its beats
    and transitions without calling it, so replacing ``publish`` leaves all the
    live owners in one process writing a single file and nothing says so.
    Everything above the seam (the admission fence, the heartbeat stamp, the
    order of writes) stays the product's own.
    """
    from local_operator.session.runtime import registry

    original_write = registry._write_record
    original_unpublish = registry.unpublish

    def write_record(pid: int, payload: dict[str, Any], root: Path | None, dirname: str) -> Path:
        if dirname != registry.RUN_DIRNAME:
            return original_write(pid, payload, root, dirname)
        target = registry.ensure_run_dir(root, dirname) / f"{pid}-{payload['session_id']}.json"
        # Reuse the real atomic, 0600 writer rather than maintaining another
        # staged-write implementation in each assembled-app fixture.
        registry._staged_write(target, payload, prefix=f".{pid}.")
        return target

    def unpublish(pid: int, root: Path | None = None, dirname: str = registry.RUN_DIRNAME) -> None:
        if dirname != registry.RUN_DIRNAME:
            return original_unpublish(pid, root, dirname=dirname)
        # Session owners share one PID here: one owner's shutdown must not erase
        # another's record. The fixture owns the re-keyed files' final cleanup.
        return None

    monkeypatch.setattr(registry, "_write_record", write_record)
    monkeypatch.setattr(registry, "unpublish", unpublish)
