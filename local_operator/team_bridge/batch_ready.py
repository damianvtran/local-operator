"""Lightweight readiness probe for Team Bridge held-message batch proofs.

Why this leaf exists separately from :mod:`local_operator.team_bridge.hold_release`:
``GET /v1/capabilities`` (:func:`local_operator.server.features.live_feature_flags`)
calls :func:`batch_writer_ready` on every request. Keeping it here avoids
importing ``hold_release``, ``model_boundary``, ``store``, ``types``, and
``settings`` on the cold capabilities path.

Module scope imports stdlib only; :mod:`local_operator.paths` and
:mod:`local_operator.team_bridge.connector.runtime_record` are loaded lazily
inside :func:`batch_writer_ready`.
"""

from __future__ import annotations

import os
import re
import threading
import time
from pathlib import Path

#: Reader floor for batch proofs: ``batch-v1:`` reader shipped in v0.118.26.
_READER_MIN_VERSION = (0, 118, 26)
# Strict three-part release version only: pre-releases like ``0.118.26rc1`` sort
# BEFORE ``0.118.26`` and must not pass a ``>= 0.118.26`` floor on a live receiver.
_BATCH_VERSION_RE = re.compile(r"^\s*(\d+)\.(\d+)\.(\d+)\s*$")

#: Short TTL memo for proven-live receiver checks to avoid spawning ``ps`` on
#: every ``GET /v1/capabilities`` poll while a connector is running. Every hit
#: still verifies ``os.kill(pid, 0)`` live so a dead pid is never served from
#: cache, and non-live verdicts (``False``/``None``) are never cached.
_ALIVE_MEMO_TTL_S = 3.0
_ALIVE_MEMO_MAX = 32
_ALIVE_MEMO_LOCK = threading.Lock()
_ALIVE_MEMO: dict[tuple[str, int, int, int, int], float] = {}


def _pid_exists_posix(pid: int) -> bool:
    """Cheap non-blocking POSIX PID liveness probe (zero subprocesses)."""
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False


def batch_writer_ready(config_dir: Path | str | None = None) -> bool:
    """Whether this install may write batch proofs without a legacy reader live.

    A batch member's ``signature`` is a ``batch-v1:`` reference, not a v1 hex
    signature. A connector binary older than v0.118.26 does not verify batch
    manifests and could ignore a queued Discard or mishandle a batch row. So:

    * When a connector runtime record names a PROVEN LIVE receiver for this
      config dir (``_receiver_alive`` is ``True``), require its recorded version
      to parse as clean three-part ``X.Y.Z`` >= ``0.118.26`` (pre-releases such
      as ``0.118.26rc1`` are refused). Unparseable or older → ``False``.
    * When no proven live receiver holds the store (record readable with dead
      pid or unproven liveness), a new connector started by THIS install is
      reader-capable → ``True``.
    * When NO record file exists → ``True``; when a record file EXISTS but is
      corrupt/unreadable/unparseable, return ``False`` (a live receiver may be
      running and its build could not be proven).

    Never raises. On an internal error, returns ``False`` when a runtime record
    file exists and ``True`` when none exists.
    """

    from local_operator.paths import config_dir as default_config_dir

    root = Path(config_dir) if config_dir is not None else Path(default_config_dir())
    try:
        from local_operator.team_bridge.connector import runtime_record

        record_file = runtime_record.record_path(root)
        try:
            st: os.stat_result | None = os.stat(record_file)
        except OSError:
            st = None
        record = runtime_record._read(record_file)
        if record is None:
            return not record_file.exists()
        pid = record.get("pid")
        if not isinstance(pid, int) or isinstance(pid, bool):
            return False

        # Short-circuit BEFORE probing process liveness (``ps`` subprocess):
        # when the recorded build already satisfies ``>= _READER_MIN_VERSION``,
        # the verdict is ``True`` regardless of whether that receiver is live,
        # dead, or unproven. We only need ``_receiver_alive`` to confirm whether
        # a legacy / unparseable receiver is actually still running.
        version = record.get("version")
        match = _BATCH_VERSION_RE.match(version) if isinstance(version, str) else None
        if match is not None:
            parsed = (int(match.group(1)), int(match.group(2)), int(match.group(3)))
            if parsed >= _READER_MIN_VERSION:
                return True

        receiver_alive = runtime_record._receiver_alive
        use_alive_memo = (
            os.name == "posix"
            and st is not None
            and getattr(receiver_alive, "__module__", None) == runtime_record.__name__
            and getattr(receiver_alive, "__qualname__", None) == "_receiver_alive"
        )
        alive: bool | None
        if use_alive_memo and st is not None:
            memo_key = (str(root), pid, st.st_ino, st.st_mtime_ns, st.st_size)
            now = time.monotonic()
            with _ALIVE_MEMO_LOCK:
                verified_at = _ALIVE_MEMO.get(memo_key)
            if verified_at is not None and (now - verified_at) < _ALIVE_MEMO_TTL_S:
                if _pid_exists_posix(pid):
                    alive = True
                else:
                    with _ALIVE_MEMO_LOCK:
                        _ALIVE_MEMO.pop(memo_key, None)
                    alive = False
            else:
                alive = receiver_alive(pid, root)
                with _ALIVE_MEMO_LOCK:
                    if alive is True:
                        while len(_ALIVE_MEMO) >= _ALIVE_MEMO_MAX:
                            _ALIVE_MEMO.pop(next(iter(_ALIVE_MEMO)), None)
                        _ALIVE_MEMO[memo_key] = now
                    else:
                        _ALIVE_MEMO.pop(memo_key, None)
        else:
            alive = receiver_alive(pid, root)

        # Recorded version was missing, unparseable, or below the reader floor:
        # allow batch writes only when no proven live legacy receiver exists.
        return alive is not True
    except Exception:  # noqa: BLE001 — readiness is a live probe; fail safe, never raise
        try:
            from local_operator.team_bridge.connector import runtime_record

            return not runtime_record.record_path(root).exists()
        except Exception:  # noqa: BLE001
            return False


__all__ = ["_BATCH_VERSION_RE", "_READER_MIN_VERSION", "batch_writer_ready"]
