"""Append-only redacted JSONL trajectory store for Computer Use workers.

Every computer-use worker records its live step-by-step trajectory to
``<session_dir>/computer-use/<worker_id>.jsonl`` (``0600`` under ``0700``).

Hard invariants:
* **Zero inline base64 in JSONL:** Screenshot bytes are saved as separate
  ``0600`` files under ``<session_dir>/computer-use/artifacts/<worker_id>/``
  and referenced by path + SHA-256 + dimensions. Any accidental base64 image
  fields inside event payloads are stripped before persistence.
* **Secret redaction:** Every persisted string is scrubbed through
  :func:`local_operator.secrets.runtime.scrub` before hitting disk.
* **Live peering:** :meth:`TrajectoryStore.query` supports ``from_step``,
  ``to_step``, ``tail``, and ``after_seq`` so parent agents and Desktop UI
  clients can inspect a running worker's exact progress incrementally.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import threading
import time
from collections.abc import Mapping
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from local_operator.secrets.runtime import scrub as scrub_secrets

#: Field names that must NEVER carry raw base64/image bytes into trajectory JSONL.
_STRIPPED_BINARY_KEYS: frozenset[str] = frozenset(
    {"data_b64", "image_b64", "png_b64", "jpeg_b64", "raw_bytes", "bytes_b64"}
)

#: Heuristic to catch accidental inline data URLs or giant base64 blobs.
_DATA_URL_RE = re.compile(r"data:image/[a-zA-Z0-9.+-]+;base64,[A-Za-z0-9+/=\s]{64,}")
_SAFE_ID_RE = re.compile(r"^[A-Za-z0-9_.-]{1,128}$")

_MIME_TO_EXT: dict[str, str] = {
    "image/png": "png",
    "image/jpeg": "jpg",
    "image/webp": "webp",
}


class ScreenshotArtifactRef(BaseModel):
    """Durable reference to a saved screenshot file (never inline base64)."""

    model_config = ConfigDict(extra="forbid")

    frame_id: str
    observation_id: str
    path: str
    sha256: str
    mime_type: str
    size_bytes: int = Field(ge=0)
    width: int | None = None
    height: int | None = None


class TrajectoryEvent(BaseModel):
    """One append-only row in ``<session_dir>/computer-use/<worker_id>.jsonl``."""

    model_config = ConfigDict(extra="ignore")

    seq: int = Field(ge=1)
    step: int = Field(ge=0)
    timestamp: str
    latency_ms: int = Field(default=0, ge=0)
    worker_id: str
    session_id: str
    event_type: str
    generation: int = Field(default=0, ge=0)
    target_app_id: str | None = None
    summary: str = ""
    data: dict[str, Any] = Field(default_factory=dict)
    artifact_refs: list[ScreenshotArtifactRef] = Field(default_factory=list)


class TrajectoryQueryResult(BaseModel):
    """Slice of trajectory events returned by :meth:`TrajectoryStore.query`."""

    model_config = ConfigDict(extra="forbid")

    worker_id: str
    events: list[TrajectoryEvent] = Field(default_factory=list)
    total_events: int = 0
    latest_seq: int = 0
    latest_step: int = 0


def _sanitize_value(value: Any, *, depth: int = 0) -> Any:
    """Recursively redact secrets and strip inline base64/binary blobs."""
    if depth > 12:
        return "<truncated>"
    if isinstance(value, str):
        cleaned = _DATA_URL_RE.sub("<stripped-inline-image-base64>", value)
        if len(cleaned) > 4096 and _looks_like_base64_blob(cleaned):
            return f"<stripped-base64 len={len(cleaned)}>"
        return scrub_secrets(cleaned)
    if isinstance(value, bytes):
        return f"<stripped-bytes len={len(value)}>"
    if isinstance(value, Mapping):
        out: dict[str, Any] = {}
        for key, item in value.items():
            key_str = str(key)
            if key_str.lower() in _STRIPPED_BINARY_KEYS:
                out[key_str] = "<stripped-binary>"
            else:
                out[key_str] = _sanitize_value(item, depth=depth + 1)
        return out
    if isinstance(value, (list, tuple)):
        return [_sanitize_value(item, depth=depth + 1) for item in value]
    return value


def _looks_like_base64_blob(text: str) -> bool:
    sample = text[:512].strip()
    if not sample or any(ch.isspace() for ch in sample):
        return False
    return all(
        ("A" <= ch <= "Z") or ("a" <= ch <= "z") or ("0" <= ch <= "9") or ch in "+/="
        for ch in sample
    )


def _validate_safe_id(value: str, *, label: str) -> str:
    if not _SAFE_ID_RE.fullmatch(value) or value in (".", ".."):
        raise ValueError(f"invalid {label}: {value!r}")
    return value


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


class TrajectoryStore:
    """Append-only JSONL writer/reader for one computer-use worker."""

    def __init__(
        self,
        session_dir: Path,
        worker_id: str,
        session_id: str,
    ) -> None:
        self._session_dir = Path(session_dir)
        self._worker_id = _validate_safe_id(worker_id, label="worker_id")
        self._session_id = session_id
        self._lock = threading.Lock()
        self._seq = 0
        self._step = 0
        self._started_monotonic = time.monotonic()

        self._dir = self._session_dir / "computer-use"
        self._path = self._dir / f"{self._worker_id}.jsonl"
        self._artifacts_dir = self._dir / "artifacts" / self._worker_id

        # Resume counters if a trajectory file already exists.
        if self._path.is_file():
            for ev in self._read_all_unlocked():
                self._seq = max(self._seq, ev.seq)
                self._step = max(self._step, ev.step)

    @property
    def path(self) -> Path:
        return self._path

    @property
    def artifacts_dir(self) -> Path:
        return self._artifacts_dir

    @property
    def worker_id(self) -> str:
        return self._worker_id

    @property
    def latest_seq(self) -> int:
        with self._lock:
            return self._seq

    @property
    def latest_step(self) -> int:
        with self._lock:
            return self._step

    def _ensure_dir(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        try:
            os.chmod(directory, 0o700)
        except OSError:
            pass

    def save_screenshot_artifact(
        self,
        raw_bytes: bytes,
        *,
        mime_type: str,
        observation_id: str,
        frame_id: str,
        width: int | None = None,
        height: int | None = None,
    ) -> ScreenshotArtifactRef:
        """Persist screenshot bytes under ``artifacts/`` and return a compact ref."""
        safe_frame = re.sub(r"[^A-Za-z0-9_.-]+", "_", frame_id)[:64] or "frame"
        ext = _MIME_TO_EXT.get(mime_type.lower(), "bin")
        digest = hashlib.sha256(raw_bytes).hexdigest()
        filename = f"{safe_frame}-{digest[:12]}.{ext}"
        with self._lock:
            self._ensure_dir(self._dir)
            self._ensure_dir(self._artifacts_dir)
            dest = self._artifacts_dir / filename
            fd = os.open(dest, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
            try:
                with os.fdopen(fd, "wb") as handle:
                    handle.write(raw_bytes)
            except BaseException:
                dest.unlink(missing_ok=True)
                raise
        return ScreenshotArtifactRef(
            frame_id=frame_id,
            observation_id=observation_id,
            path=str(dest),
            sha256=digest,
            mime_type=mime_type,
            size_bytes=len(raw_bytes),
            width=width,
            height=height,
        )

    def append(
        self,
        event_type: str,
        *,
        summary: str = "",
        data: Mapping[str, Any] | None = None,
        step: int | None = None,
        step_delta: int = 0,
        increment_step: bool = False,
        latency_ms: int | None = None,
        generation: int = 0,
        target_app_id: str | None = None,
        artifact_refs: list[ScreenshotArtifactRef] | None = None,
    ) -> TrajectoryEvent:
        """Append one redacted event line to the worker's JSONL log."""
        with self._lock:
            self._seq += 1
            if step is not None:
                self._step = max(self._step, step)
            elif step_delta > 0:
                self._step += int(step_delta)
            elif increment_step:
                self._step += 1
            computed_latency = (
                max(0, int(latency_ms))
                if latency_ms is not None
                else max(0, int((time.monotonic() - self._started_monotonic) * 1000))
            )
            sanitized_summary = _sanitize_value(summary)
            sanitized_data = _sanitize_value(dict(data or {}))
            event = TrajectoryEvent(
                seq=self._seq,
                step=self._step,
                timestamp=_utc_now_iso(),
                latency_ms=computed_latency,
                worker_id=self._worker_id,
                session_id=self._session_id,
                event_type=event_type,
                generation=max(0, int(generation)),
                target_app_id=target_app_id,
                summary=sanitized_summary if isinstance(sanitized_summary, str) else "",
                data=sanitized_data if isinstance(sanitized_data, dict) else {},
                artifact_refs=list(artifact_refs or []),
            )
            self._ensure_dir(self._dir)
            line = (
                json.dumps(
                    event.model_dump(mode="json"),
                    separators=(",", ":"),
                    ensure_ascii=False,
                ).encode("utf-8")
                + b"\n"
            )
            fd = os.open(self._path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
            with os.fdopen(fd, "ab") as handle:
                handle.write(line)
                handle.flush()
            return event

    def _read_all_unlocked(self) -> list[TrajectoryEvent]:
        if not self._path.is_file():
            return []
        events: list[TrajectoryEvent] = []
        with self._path.open("r", encoding="utf-8") as handle:
            for raw_line in handle:
                stripped = raw_line.strip()
                if not stripped:
                    continue
                try:
                    events.append(TrajectoryEvent.model_validate(json.loads(stripped)))
                except Exception:  # noqa: BLE001 - tolerate partial trailing line during live tail
                    continue
        return events

    def query(
        self,
        *,
        from_step: int | None = None,
        to_step: int | None = None,
        tail: int | None = None,
        after_seq: int | None = None,
    ) -> TrajectoryQueryResult:
        """Query trajectory events with step-range, incremental seq, or tail slicing."""
        with self._lock:
            all_events = self._read_all_unlocked()
        total = len(all_events)
        latest_seq = all_events[-1].seq if all_events else 0
        latest_step = max((e.step for e in all_events), default=0)

        filtered = all_events
        if after_seq is not None:
            filtered = [e for e in filtered if e.seq > after_seq]
        if from_step is not None:
            filtered = [e for e in filtered if e.step >= from_step]
        if to_step is not None:
            filtered = [e for e in filtered if e.step <= to_step]
        if tail is not None:
            if tail <= 0:
                filtered = []
            else:
                filtered = filtered[-tail:]

        return TrajectoryQueryResult(
            worker_id=self._worker_id,
            events=filtered,
            total_events=total,
            latest_seq=latest_seq,
            latest_step=latest_step,
        )


def load_trajectory(
    session_dir: Path,
    worker_id: str,
    *,
    session_id: str = "",
    from_step: int | None = None,
    to_step: int | None = None,
    tail: int | None = None,
    after_seq: int | None = None,
) -> TrajectoryQueryResult:
    """Read a worker trajectory directly from ``session_dir`` without creating files."""
    safe_id = _validate_safe_id(worker_id, label="worker_id")
    path = Path(session_dir) / "computer-use" / f"{safe_id}.jsonl"
    if not path.is_file():
        return TrajectoryQueryResult(worker_id=safe_id)
    store = TrajectoryStore(session_dir, safe_id, session_id)
    return store.query(
        from_step=from_step,
        to_step=to_step,
        tail=tail,
        after_seq=after_seq,
    )


__all__ = [
    "ScreenshotArtifactRef",
    "TrajectoryEvent",
    "TrajectoryQueryResult",
    "TrajectoryStore",
    "load_trajectory",
]
