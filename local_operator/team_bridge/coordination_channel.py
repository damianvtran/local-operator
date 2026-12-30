"""One receiver lifetime, one in-memory coordination registration.

The connector and the designated session run in separate processes. The
existing peer mailbox persists its payload, so it must never carry the
server's generation. This private local channel has no commands or request
parser. It only serves the current 32 bytes to the live designated runtime.
A first-party JWT, matching registration and live work epoch are independently
required by Radient. No local handle can authorize a reply.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import re
import stat
from pathlib import Path

from .store import _owner_key
from .types import OwnerSnapshot

GENERATION = re.compile("[0-9a-f]{32}")


def _uid() -> int:
    """Require both a verifiable file owner and kernel peer authentication.

    An owner number synthesized on a system without getuid would match
    Windows' placeholder st_uid. Refuse before touching any socket path.
    """
    from local_operator.secrets import peer

    if peer.PEER_AUTHENTICATION_SUPPORTED and hasattr(os, "getuid"):
        return os.getuid()
    raise RuntimeError("coordination requires local peer authentication")


def _path(root: Path, owner: OwnerSnapshot, session: str) -> Path:
    uid = _uid()
    key = json.dumps(
        [
            str(root.resolve()),
            _owner_key(owner),
            owner.enrollment_generation,
            owner.credential_id,
            session,
        ]
    )
    name = hashlib.sha256(key.encode()).hexdigest()[:32]
    # Keep the rendezvous in the enrollment's private state directory.
    # Deep roots need a short owner-only fallback for Darwin's 104-byte
    # sockaddr_un. Both processes must agree even with different TMPDIRs.
    path = root.resolve() / "team_bridge" / "coordination" / f"{name}.sock"
    if len(os.fsencode(path)) < 104:
        return path
    return Path("/tmp") / f"lop-bridge-{uid}-{name}" / "receiver.sock"


def _private(path: Path) -> None:
    info = path.parent.lstat()
    if (
        not stat.S_ISDIR(info.st_mode)
        or info.st_uid != _uid()
        or stat.S_IMODE(info.st_mode) != 0o700
    ):
        raise PermissionError


class Receiver:
    """Owned by the connector singleton, discarded on stop, re-arm or rejection."""

    def __init__(self) -> None:
        self.generation = ""
        self._path: Path | None = None
        self._server: asyncio.AbstractServer | None = None
        self._inode = 0

    def matches(self, root: Path, owner: OwnerSnapshot, session: str) -> bool:
        path = self._path
        if not self.generation or path is None or path != _path(root, owner, session):
            return False
        try:
            _private(path)
            info = path.lstat()
        except OSError:
            return False
        return (
            stat.S_ISSOCK(info.st_mode) and info.st_ino == self._inode and not info.st_mode & 0o077
        )

    async def bind(self, root: Path, owner: OwnerSnapshot, session: str) -> None:
        from local_operator.secrets import peer

        from .connector import routing

        self.close()
        path = _path(root, owner, session)
        path.parent.mkdir(mode=0o700, exist_ok=True)
        _private(path)
        # ConnectorLock is held for the receiver lifetime. Only a crashed
        # predecessor can have left a socket here. Never replace another file.
        if path.is_symlink() or (path.exists() and not path.is_socket()):
            raise PermissionError

        def connected(_: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
            try:
                identity = peer.peer_identity(writer.get_extra_info("socket"))
                record = routing.live_capable_record(root, session)
                process = peer.process_info(record.pid) if record is not None else None
                if (
                    self._server is server
                    and process
                    and identity.same_process_as(process)
                    and self.generation
                ):
                    writer.write(self.generation.encode("ascii"))
            except Exception:  # noqa: BLE001 - unverified callers get EOF
                pass
            finally:
                writer.close()

        server = await asyncio.start_unix_server(connected, path, limit=64, backlog=4)
        self._server = server
        self._path = path
        self._inode = path.lstat().st_ino
        path.chmod(0o600)

    def close(self) -> None:
        self.generation = ""
        if self._server is not None:
            self._server.close()
            self._server = None
        # The event loop owns the socket file. Python 3.13+ removes its
        # own inode on close. On 3.12 only the inert name remains and the
        # next start_unix_server replaces it under ConnectorLock. Neither
        # the path nor its contents can revive a generation.
        self._path = None
        self._inode = 0


async def current(root: Path, owner: OwnerSnapshot, session: str) -> str:
    """Borrow the nonce for ONE tool call. Never retry on a successor's nonce."""
    path = _path(root, owner, session)
    _private(path)
    info = path.lstat()
    if not stat.S_ISSOCK(info.st_mode) or info.st_uid != _uid() or info.st_mode & 0o077:
        raise PermissionError
    async with asyncio.timeout(2):
        reader, writer = await asyncio.open_unix_connection(path, limit=64)
        try:
            generation = (await reader.readexactly(32)).decode("ascii")
            if not GENERATION.fullmatch(generation):
                raise ValueError
            return generation
        finally:
            writer.close()
            await writer.wait_closed()
