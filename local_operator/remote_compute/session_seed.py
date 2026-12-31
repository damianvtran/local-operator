"""Seed a Radient Cloud session from a laptop session snapshot (design §4.9).

A cloud session can be seeded from a session that lives on this laptop: the
same copy set the mesh's session mobility carries (``network.sync``'s member
manifest — transcript, title, attachment, origin, turn-journal, inbox, asks,
goal, boot-prompt, scratchpad and the attachment blobs the transcript
references) is packed into a session snapshot, uploaded through a presigned
owner URL, and a seed request asks the control plane to create a cloud session
whose ``prior_daemon_session_id`` is this laptop session. The runner's
``_step4_restore_snapshots`` path restores that snapshot into
``sessions/<prior_daemon_session_id>`` and resumes the conversation.

THE CLOUD COPY IS A COPY, NOT A MOVE. Nothing here deletes, prunes or retires
the laptop session: the transcript stays, the laptop's wake/monitor index stays
armed. No double-fire is a usage rule of the feature (the cloud copy is created
only when the laptop was offline or the user asked), not an effect of this
code; the seed DOES carry the laptop's wake/monitor index rows as data so the
server records what the cloud copy should have, and the runner rebuilds its
own derived indexes cold from the restored transcript on arrival.

There is no secret in the snapshot: the token scan the runner applies to its
own snapshots runs here at build time too, so a session whose transcript holds
a run token or a JWT-shaped bearer is refused rather than uploaded.
"""

from __future__ import annotations

import json
import tarfile
import tempfile
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from local_operator.remote_compute.cloud_client import CloudComputeClient
from local_operator.remote_compute.errors import InvalidRequest, RemoteComputeError

#: Compressed archive ceiling for one seed snapshot (the runner accepts a
#: compressed session snapshot well below its expanded cap).
SEED_MAX_ARCHIVE_BYTES = 2 * 1024 * 1024 * 1024

#: Overlap between scan chunks so a bearer straddling two reads is still seen.
_SCAN_OVERLAP_BYTES = 64


def _resolve_root(config_dir: Path | None) -> Path:
    if config_dir is not None:
        return Path(config_dir)
    from local_operator.paths import config_dir as default_config_dir

    return default_config_dir()


def read_wake_rows(config_dir: Path, session_id: str) -> list[dict[str, Any]]:
    """The session's wake index rows (the ``schedules`` list), or ``[]``."""
    from local_operator.wakes import store as wake_store

    entry = wake_store.read_entry(Path(config_dir), session_id)
    if not isinstance(entry, Mapping):
        return []
    rows = entry.get("schedules")
    return [dict(row) for row in rows if isinstance(row, Mapping)] if isinstance(rows, list) else []


def read_monitor_rows(config_dir: Path, session_id: str) -> list[dict[str, Any]]:
    """The session's monitor index rows (the ``monitors`` list), or ``[]``."""
    from local_operator.monitors import store as monitor_store

    entry = monitor_store.read_entry(Path(config_dir), session_id)
    if not isinstance(entry, Mapping):
        return []
    rows = entry.get("monitors")
    return [dict(row) for row in rows if isinstance(row, Mapping)] if isinstance(rows, list) else []


def _read_title(config_dir: Path, session_id: str) -> str | None:
    """The session's title from its ``title.json`` sidecar, when it has one."""
    from local_operator.resume import TITLE_SIDECAR_NAME

    path = Path(config_dir) / "sessions" / session_id / TITLE_SIDECAR_NAME
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if isinstance(data, Mapping):
        title = data.get("title")
        return str(title) if isinstance(title, str) and title.strip() else None
    if isinstance(data, str) and data.strip():
        return data
    return None


def _scan_for_forbidden(path: Path, needles: list[bytes]) -> bool:
    """Whether ``path`` carries a run-token / JWT-shaped bearer (the runner's scan)."""
    from local_operator.remote_compute.runner import _stream_has_forbidden

    tail = b""
    with open(path, "rb") as handle:
        while True:
            chunk = handle.read(1024 * 1024)
            if not chunk:
                break
            window = tail + chunk
            if _stream_has_forbidden(window, needles):
                return True
            tail = window[-_SCAN_OVERLAP_BYTES:]
    return False


def build_session_seed_archive(
    root: Path,
    session_id: str,
    dest_dir: Path,
    *,
    max_bytes: int = SEED_MAX_ARCHIVE_BYTES,
) -> Any:
    """Pack one laptop session's mesh copy set into a ``.tar.zst`` seed snapshot.

    Returns the runner's :class:`BuiltArchive` shape (path / sha256 /
    size_bytes / manifest). Members are named ``<session_id>/<member>`` — the
    one shape ``restore_session_transcript_archive`` accepts — and are limited
    to the copy set the mesh's session mobility carries: every
    ``sync.build_manifest`` member that is a regular file (symlinks, locks and
    transients are not members and never travel).
    """
    import os

    from local_operator.network import sync
    from local_operator.remote_compute.runner import (
        BuiltArchive,
        UnsafeSnapshotError,
        _compress_tar_to_archive,
        _forbidden_patterns,
        _sha256_file,
        is_hex_session_id,
    )

    if not is_hex_session_id(session_id):
        raise InvalidRequest(
            "a session id is 12 lowercase hex characters.", code="invalid_request", status=400
        )
    sessions_root = Path(root) / "sessions"
    directory = sessions_root / session_id
    if not directory.is_dir():
        raise InvalidRequest(
            f"this device holds no session {session_id}.", code="invalid_request", status=400
        )
    # A compressed transcript is restored to the plain journal the copy set
    # names (the mesh's own precondition; idiomatic and idempotent).
    sync.restore_transcript(directory)
    try:
        manifest = sync.build_manifest(Path(root), session_id, whole_transcript=True)
    except Exception as exc:  # noqa: BLE001 — SyncRefused and IO errors both mean "nothing to send"
        raise InvalidRequest(
            f"session {session_id} has no transcript to seed from ({type(exc).__name__}).",
            code="invalid_request",
            status=400,
        ) from None
    members = manifest.get("members") if isinstance(manifest, Mapping) else None
    links = set(manifest.get("member_links") or ()) if isinstance(manifest, Mapping) else set()
    names = sorted(str(name) for name in members) if isinstance(members, Mapping) else []

    needles = _forbidden_patterns("")
    dest = Path(dest_dir)
    dest.mkdir(parents=True, exist_ok=True)
    fd, arc_name = tempfile.mkstemp(prefix="seed-arc-", suffix=".tar.zst", dir=str(dest))
    os.close(fd)
    arc_path = Path(arc_name)
    with tempfile.TemporaryDirectory(prefix="seed-raw-", dir=str(dest)) as raw_tmp:
        raw_path = Path(raw_tmp) / "session.tar"
        with tarfile.open(raw_path, "w", format=tarfile.PAX_FORMAT) as archive:
            for name in names:
                if name in links:
                    continue
                path = sync._item_path(Path(root), session_id, name, None)
                if path is None or path.is_symlink() or not path.is_file():
                    continue
                if _scan_for_forbidden(path, needles):
                    raise UnsafeSnapshotError(
                        "Session snapshot refused by the pre-upload token scan."
                    )
                stat = path.stat()
                if stat.st_size > max_bytes:
                    raise UnsafeSnapshotError("Session snapshot exceeds max size.")
                archive.add(path, arcname=f"{session_id}/{name}", recursive=False)
        _compress_tar_to_archive(raw_path, arc_path)
    if arc_path.stat().st_size > max_bytes:
        with open(arc_path, "wb"):
            pass
        raise UnsafeSnapshotError("Session snapshot exceeds max size.")
    return BuiltArchive(
        path=arc_path,
        sha256=_sha256_file(arc_path),
        size_bytes=arc_path.stat().st_size,
        file_manifest=[],
    )


async def _put_seed_archive(upload_url: str, path: Path, size_bytes: int) -> bool:
    """PUT archive bytes to the presigned URL — no bearer or cookie headers."""
    import urllib.parse

    import httpx

    parsed = urllib.parse.urlsplit(upload_url)
    if parsed.scheme != "https" and parsed.hostname not in ("127.0.0.1", "localhost"):
        return False

    def _do_put() -> bool:
        with httpx.Client(
            timeout=httpx.Timeout(connect=15.0, read=60.0, write=120.0, pool=15.0),
            follow_redirects=False,
        ) as http:
            with open(path, "rb") as handle:
                resp = http.put(
                    upload_url,
                    content=handle,
                    headers={"Content-Length": str(size_bytes), "Content-Type": "application/zstd"},
                )
        return 200 <= resp.status_code < 300

    import asyncio

    return await asyncio.to_thread(_do_put)


async def seed_cloud_session(
    client: CloudComputeClient,
    session_id: str,
    *,
    config_dir: Path | None = None,
    prompt: str | None = None,
    model: str | None = None,
    effort: str | None = None,
    compute_mode: str = "cheap",
    title: str | None = None,
    idempotency_key: str | None = None,
) -> dict[str, Any]:
    """Upload one laptop session snapshot and seed a new cloud session from it.

    Returns the server's seed response (``session_id`` + whatever metadata the
    route adds). ``wakes`` / ``monitors`` carry the laptop's index rows as data;
    the laptop's own session is left untouched (a copy, not a move).
    """
    root = _resolve_root(config_dir)
    wakes = read_wake_rows(root, session_id)
    monitors = read_monitor_rows(root, session_id)
    resolved_title = title if title is not None else _read_title(root, session_id)

    with tempfile.TemporaryDirectory(prefix="cloud-seed-") as tmp:
        built = build_session_seed_archive(root, session_id, Path(tmp))
        upload = await client.create_session_seed_upload(
            sha256=built.sha256, size_bytes=built.size_bytes
        )
        snapshot_id = upload.get("snapshot_id")
        upload_url = upload.get("upload_url") or upload.get("url")
        if not isinstance(snapshot_id, str) or not snapshot_id:
            raise RemoteComputeError("Radient returned a seed upload without snapshot_id.")
        if not isinstance(upload_url, str) or not upload_url:
            raise RemoteComputeError("Radient returned a seed upload without a URL.")
        uploaded = await _put_seed_archive(upload_url, built.path, built.size_bytes)
        if not uploaded:
            raise RemoteComputeError("the session snapshot upload was refused.")
        return await client.seed_session(
            snapshot_id=snapshot_id,
            sha256=built.sha256,
            size_bytes=built.size_bytes,
            prior_daemon_session_id=session_id,
            title=resolved_title,
            prompt=prompt,
            model=model,
            effort=effort,
            compute_mode=compute_mode,
            wakes=wakes,
            monitors=monitors,
            idempotency_key=idempotency_key,
        )


def format_seed_row(row: Mapping[str, Any]) -> str:
    """One result line: session_id / prior_daemon_session_id — never material."""
    return (
        f"session_id={row.get('session_id', '')} "
        f"prior_daemon_session_id={row.get('prior_daemon_session_id', '')}"
    )


def cloud_seed_command(args: Any) -> int:
    """``lop cloud seed <session_id> [--prompt TEXT] [--model ID] [--effort E]``."""
    import asyncio
    import sys

    from local_operator.remote_compute.cloud_client import has_radient_login

    session_id = str(getattr(args, "session_id", "") or "").strip()
    if not session_id:
        print(
            "Usage: lop cloud seed <session_id> [--prompt TEXT]", file=sys.stderr
        )  # i18n: ignore CLI usage line
        return 2
    if not has_radient_login():
        print(
            "Sign in with Radient to seed a cloud session.", file=sys.stderr
        )  # i18n: ignore CLI status line
        return 1

    async def _go() -> dict[str, Any]:
        client = CloudComputeClient()
        try:
            return await seed_cloud_session(
                client,
                session_id,
                prompt=getattr(args, "prompt", None),
                model=getattr(args, "model", None),
                effort=getattr(args, "effort", None),
                compute_mode=getattr(args, "compute_mode", "cheap") or "cheap",
            )
        finally:
            await client.aclose()

    try:
        response = asyncio.run(_go())
    except Exception as exc:  # noqa: BLE001 — mapped refusal message, never a traceback
        print(str(exc) or type(exc).__name__, file=sys.stderr)
        return 1
    print(format_seed_row(response if isinstance(response, Mapping) else {}))
    return 0


__all__ = [
    "SEED_MAX_ARCHIVE_BYTES",
    "build_session_seed_archive",
    "cloud_seed_command",
    "format_seed_row",
    "read_monitor_rows",
    "read_wake_rows",
    "seed_cloud_session",
]
