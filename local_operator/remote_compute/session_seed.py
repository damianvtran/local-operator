"""Seed a Radient Cloud session from a laptop session snapshot (design §4.9).

A cloud session can be seeded from a session that lives on this laptop: the
same copy set the mesh's session mobility carries (``network.sync``'s member
manifest — transcript, title, attachment, origin, turn-journal, inbox, asks,
goal, boot-prompt, scratchpad and the attachment blobs the transcript
references) is packed as history, never as live asks or grants, and uploaded to a server-minted S3
key, and confirmed. The seed request asks the control plane to create a NEW
cloud session whose ``prior_daemon_session_id`` is this laptop session; the
runner's ``_step4_restore_snapshots`` path restores that snapshot into
``sessions/<prior_daemon_session_id>`` and resumes the conversation.

Flow (agent-server S4, ``POST /cloud/sessions/seed``):
  1. pack the copy set into ``.tar.zst`` (root dir ``<session_id>/``);
  2. ``POST /v1/remote-compute/cloud/sessions/seed`` (Idempotency-Key) with
     ``prior_daemon_session_id``, ``session_sha256``, ``session_size_bytes``,
     ``copy_trigger`` (required: ``laptop_offline`` | ``user_requested``), the
     advisory ``copy_set`` basenames and the laptop's wake/monitor rows →
     202 ``{session_id, …, seed: {snapshot_id, upload_url, upload_expires_at}}``;
  3. PUT the archive to ``seed.upload_url`` (presigned, no bearer header);
  4. ``POST …/cloud/sessions/:sid/seed/complete`` with
     ``{snapshot_id, sha256, size_bytes}`` → 200 session detail.

THE CLOUD COPY IS A COPY, NOT A MOVE. Nothing here deletes, prunes or retires
the laptop session: the transcript stays, the laptop's wake/monitor index stays
armed. ``copy_trigger`` records why the copy was made (the laptop was offline
or the user asked) — no double-fire is that usage rule, not an effect of this
code.

SNAPSHOT CONTENT: NOT A GENERIC SECRET SCANNER. The build applies the same
token scan the runner applies to its own snapshots: it refuses a snapshot whose
members hold a ``LOP_RUN_TOKEN=`` literal or a JWT-shaped (``eyJ…``) bearer.
Other secrets (a pasted provider key ``sk-…``, a GitHub ``ghp_`` PAT, an AWS
key) are NOT detected — the transcript is the user's own session content and is
carried as-is.
"""

from __future__ import annotations

import json
import re
import tarfile
import tempfile
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from local_operator.remote_compute.cloud_client import CloudComputeClient
from local_operator.remote_compute.errors import InvalidRequest, RemoteComputeError

#: Compressed archive ceiling for one seed snapshot (the server's cloud snapshot
#: ceiling: 512 MiB).
SEED_MAX_ARCHIVE_BYTES = 512 * 1024 * 1024

#: The seed route's two copy triggers (design §4.9 precondition).
COPY_TRIGGERS = ("laptop_offline", "user_requested")

#: Server bounds for the carried wake/monitor rows.
MAX_CARRIED_ROWS = 100
ROW_ID_MAX = 64

#: The server's title bound (runes); a longer laptop title is trimmed so the
#: seed request is not refused whole with a 400.
TITLE_MAX_RUNES = 200

#: ``copy_set`` entries must be plain basenames (the server refuses anything else).
_COPY_NAME_RE = re.compile(r"^[A-Za-z0-9._-]+$")

#: Overlap between scan chunks so a bearer straddling two reads is still seen.
_SCAN_OVERLAP_BYTES = 64


def _resolve_root(config_dir: Path | None) -> Path:
    if config_dir is not None:
        return Path(config_dir)
    from local_operator.paths import config_dir as default_config_dir

    return default_config_dir()


def _valid_rows(rows: Any) -> list[dict[str, Any]]:
    """Rows the seed route accepts: an object with a unique short string ``id``."""
    if not isinstance(rows, list):
        return []
    out: list[dict[str, Any]] = []
    seen: set[str] = set()
    for row in rows:
        if not isinstance(row, Mapping):
            continue
        row_id = row.get("id")
        if not isinstance(row_id, str) or not row_id.strip() or len(row_id) > ROW_ID_MAX:
            continue
        if row_id in seen:
            continue
        seen.add(row_id)
        out.append(dict(row))
        if len(out) >= MAX_CARRIED_ROWS:
            break
    return out


def read_wake_rows(config_dir: Path, session_id: str) -> list[dict[str, Any]]:
    """The session's wake index rows (the ``schedules`` list), or ``[]``."""
    from local_operator.wakes import store as wake_store

    entry = wake_store.read_entry(Path(config_dir), session_id)
    if not isinstance(entry, Mapping):
        return []
    return _valid_rows(entry.get("schedules"))


def read_monitor_rows(config_dir: Path, session_id: str) -> list[dict[str, Any]]:
    """The session's monitor index rows (the ``monitors`` list), or ``[]``."""
    from local_operator.monitors import store as monitor_store

    entry = monitor_store.read_entry(Path(config_dir), session_id)
    if not isinstance(entry, Mapping):
        return []
    return _valid_rows(entry.get("monitors"))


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


def copy_set_basenames(root: Path, session_id: str) -> list[str]:
    """The advisory ``copy_set`` names: what the archive carries, as basenames.

    Exact copy-set files plus content-tree names (the trees' contents are inside
    the archive but a tree name is the entry the mesh's copy set names), plus
    ``attachments`` when the transcript references any blob. Filtered to the
    server's plain-basename rule; bounded to 128 entries.
    """
    from local_operator.network import sync
    from local_operator.remote_compute.runner import _history_path

    directory = sync.session_dir(Path(root), session_id)
    names: list[str] = []
    try:
        # Report the archive's actual root names, not an active ask journal.
        names.extend(
            _history_path(str(name), "seed", seed=True).partition("/")[0]
            for name in sync.copy_set(Path(root), session_id)
        )
        names.extend(str(name) for name in sync.content_trees(directory))
        if sync.referenced_attachments_in(directory):
            names.append("attachments")
    except Exception:  # noqa: BLE001 — advisory metadata; never fail the seed on it
        return []
    out: list[str] = []
    for name in sorted(dict.fromkeys(names)):
        if (
            not name
            or len(name) > 128
            or name in (".", "..")
            or ".." in name
            or _COPY_NAME_RE.fullmatch(name) is None
        ):
            continue
        out.append(name)
        if len(out) >= 128:
            break
    return out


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
        _history_path,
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
    # names (the mesh's own precondition; idempotent).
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
                # The mesh's authenticated move and this untrusted Cloud copy
                # have different restore policies. Even a pre-quarantine reader
                # must not see live ask/authority files in a newly written seed.
                # Unlike a rolling snapshot, the mesh manifest never includes
                # prior quarantine trees. A stable namespace avoids changing
                # the payload hash on a retry with an identical laptop log.
                member = _history_path(name, "seed", seed=True)
                archive.add(path, arcname=f"{session_id}/{member}", recursive=False)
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
    import asyncio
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

    return await asyncio.to_thread(_do_put)


async def seed_cloud_session(
    client: CloudComputeClient,
    session_id: str,
    *,
    copy_trigger: str,
    config_dir: Path | None = None,
    title: str | None = None,
    model: str | None = None,
    effort: str | None = None,
    compute_mode: str | None = None,
    budget_usd: float | None = None,
    idle_timeout_seconds: int | None = None,
    allow_on_demand_fallback: bool | None = None,
    idempotency_key: str | None = None,
) -> dict[str, Any]:
    """Upload one laptop session snapshot and seed a new cloud session from it.

    Returns ``{session_id, prior_daemon_session_id, status, snapshot_id, seed}``
    where ``seed`` is the session detail's seed summary. ``wakes`` / ``monitors``
    carry the laptop's index rows as data; the laptop's own session is left
    untouched (a copy, not a move).
    """
    root = _resolve_root(config_dir)
    wakes = read_wake_rows(root, session_id)
    monitors = read_monitor_rows(root, session_id)
    resolved_title = title if title is not None else _read_title(root, session_id)
    if isinstance(resolved_title, str):
        # The server caps titles at 200 runes and 400s the whole seed on
        # overflow: trim client-side the same way.
        resolved_title = resolved_title.strip()[:TITLE_MAX_RUNES].strip() or None

    with tempfile.TemporaryDirectory(prefix="cloud-seed-") as tmp:
        built = build_session_seed_archive(root, session_id, Path(tmp))
        seeded = await client.seed_session(
            prior_daemon_session_id=session_id,
            session_sha256=built.sha256,
            session_size_bytes=built.size_bytes,
            copy_trigger=copy_trigger,
            idempotency_key=idempotency_key,
            title=resolved_title,
            model=model,
            effort=effort,
            compute_mode=compute_mode,
            budget_usd=budget_usd,
            idle_timeout_seconds=idle_timeout_seconds,
            allow_on_demand_fallback=allow_on_demand_fallback,
            copy_set=copy_set_basenames(root, session_id),
            wakes=wakes,
            monitors=monitors,
        )
        cloud_session_id = str(seeded.get("session_id") or "")
        raw_seed = seeded.get("seed")
        seed_info: Mapping[str, Any] = raw_seed if isinstance(raw_seed, Mapping) else {}
        snapshot_id = str(seed_info.get("snapshot_id") or "")
        upload_url = str(seed_info.get("upload_url") or "")
        if not cloud_session_id or not snapshot_id or not upload_url:
            raise RemoteComputeError("Radient returned a seed response without an upload target.")
        uploaded = await _put_seed_archive(upload_url, built.path, built.size_bytes)
        if not uploaded:
            raise RemoteComputeError("the session snapshot upload was refused.")
        detail = await client.complete_session_seed(
            cloud_session_id,
            snapshot_id=snapshot_id,
            sha256=built.sha256,
            size_bytes=built.size_bytes,
        )
    raw_summary = detail.get("seed")
    seed_summary: Mapping[str, Any] = raw_summary if isinstance(raw_summary, Mapping) else {}
    return {
        "session_id": cloud_session_id,
        "prior_daemon_session_id": session_id,
        "status": str(detail.get("status") or seeded.get("status") or ""),
        "snapshot_id": snapshot_id,
        "seed": dict(seed_summary),
    }


def format_seed_row(row: Mapping[str, Any]) -> str:
    """One result line: session_id / prior_daemon_session_id — never material."""
    return (
        f"session_id={row.get('session_id', '')} "
        f"prior_daemon_session_id={row.get('prior_daemon_session_id', '')} "
        f"status={row.get('status', '')}"
    )


def cloud_seed_command(args: Any) -> int:
    """``lop cloud seed <session_id> --trigger laptop_offline|user_requested``."""
    import asyncio
    import sys

    from local_operator.remote_compute.cloud_client import has_radient_login

    session_id = str(getattr(args, "session_id", "") or "").strip()
    copy_trigger = str(getattr(args, "trigger", "") or "").strip()
    if not session_id or copy_trigger not in COPY_TRIGGERS:
        print(
            "Usage: lop cloud seed <session_id> --trigger laptop_offline|user_requested",
            file=sys.stderr,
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
                copy_trigger=copy_trigger,
                title=getattr(args, "title", None),
                model=getattr(args, "model", None),
                effort=getattr(args, "effort", None),
                compute_mode=getattr(args, "compute_mode", None),
                budget_usd=getattr(args, "budget_usd", None),
                idle_timeout_seconds=getattr(args, "idle_timeout_seconds", None),
                allow_on_demand_fallback=(
                    True if getattr(args, "allow_on_demand_fallback", False) else None
                ),
                idempotency_key=getattr(args, "idempotency_key", None),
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
    "COPY_TRIGGERS",
    "SEED_MAX_ARCHIVE_BYTES",
    "build_session_seed_archive",
    "cloud_seed_command",
    "copy_set_basenames",
    "format_seed_row",
    "read_monitor_rows",
    "read_wake_rows",
    "seed_cloud_session",
]
