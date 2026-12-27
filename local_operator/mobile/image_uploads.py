"""Short-lived mobile photo receipts. Only a complete, scoped command can
publish images to the attachment store. Neither raw bytes nor a caller's digest
cross the runtime socket.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import re
import uuid
import weakref
from dataclasses import dataclass, field
from typing import Any, NamedTuple

from starlette.requests import Request

from local_operator.mobile import push_devices
from local_operator.mobile.auth import COOKIE_NAME, IMAGE_SCOPE_HEADER, image_principal
from local_operator.mobile.transfer_receipts import MAX_ENTRIES
from local_operator.mobile.types import COMPOSER_MAX_IMAGES
from local_operator.session.attachments import (
    MAX_ATTACHMENT_UPLOAD_BYTES,
    AttachmentStore,
    attachment_digest,
)
from local_operator.tunnels.gateway import MAX_BODY_BYTES as CHUNK_BYTES

CAPABILITY = {"version": 1, "available": True, "chunk_bytes": CHUNK_BYTES}
# Match MAX_LIBRARY_PHOTOS in the native picker (attach.ts). Selection count
# is independent of the relay-wide byte and concurrent reader budgets.
_MAX_BATCH_IMAGES = 10
_MAX_BYTES = MAX_ATTACHMENT_UPLOAD_BYTES * COMPOSER_MAX_IMAGES
_SHA = re.compile("[0-9a-f]{64}")
_MIMES = {"image/png", "image/jpeg", "image/webp", "image/gif"}


class _Scope(NamedTuple):
    principal: str
    device: str
    session_id: str
    command_id: str


# HTTP callers supply continuation fields, never a second source of media,
# control-socket request metadata or an operator handshake.
COMMAND_FIELDS = {
    "op",
    "command_id",
    "text",
    "image_uploads",
    "inline_ui",
    "submitted_at",
    "accept_waking",
    "expand_skills",
    "delivery",
    "input_mode",
    "input_path",
    "operator_cert",
    "operator_key_id",
    "operator_sig",
}


async def _read(request: Request, limit: int) -> bytes:
    # Content-Length is optional. Check the stream itself, including direct
    # connections that didn't pass through the gateway's body limit.
    parts = []
    size = 0
    async for part in request.stream():
        size += len(part)
        if size > limit:
            raise OverflowError("image_chunk_too_large")
        if part:
            parts.append(part)
    if len(parts) == 1:
        return parts[0]
    return await asyncio.to_thread(b"".join, parts)


async def command_body(request: Request) -> Any:
    return await asyncio.to_thread(json.loads, await _read(request, CHUNK_BYTES))


def _scope(request: Request, password: str, command: object) -> _Scope:
    if not isinstance(command, str) or len(command) != 36:
        raise ValueError("invalid_command_id")
    try:
        parsed = uuid.UUID(command)
    except ValueError as exc:
        raise ValueError("invalid_command_id") from exc
    if str(parsed) != command.lower():
        raise ValueError("invalid_command_id")
    principal = image_principal(
        password, request.cookies[COOKIE_NAME], request.headers.get(IMAGE_SCOPE_HEADER)
    )
    # Additional binding when present, never a substitute for authentication:
    # push opt-out and new installs have no device registration.
    identity = json.dumps(
        [
            request.headers.get(push_devices.DEVICE_HEADER),
            request.headers.get(push_devices.DEVICE_KEY_HEADER),
        ]
    )
    device = hashlib.sha256(identity.encode()).hexdigest()
    return _Scope(principal, device, request.path_params["session_id"], command)


@dataclass
class _Image:
    sha: str
    total: int
    chunks: list[bytes] = field(default_factory=list)
    receipts: list[bytes] = field(default_factory=list)
    payload: bytes = b""
    mime: str = ""
    digest: str = ""


def _normalize(chunks: list[bytes], sha: str, last_hash: bytes) -> tuple[bytes, str, str]:
    # Match desktop's single provider-ingest pass, including its decoder and
    # pixel bounds. Do not first scale to the control socket's line limit.
    from local_operator.imaging import bound_image_for_model
    from local_operator.media import sniff_image

    raw = b"".join(chunks)
    # Most phone photos fit a single request; its retry fingerprint already
    # covers the entire image in that case.
    digest = last_hash.hex() if len(chunks) == 1 else hashlib.sha256(raw).hexdigest()
    if digest != sha:
        raise ValueError("image_digest_mismatch")
    info = sniff_image(raw)
    if info is None or info.mime_type not in _MIMES:
        raise ValueError("unsupported_image_type")
    try:
        payload, mime, _ = bound_image_for_model(raw, info)
    except ValueError as exc:
        raise ValueError("invalid_image") from exc
    if mime not in _MIMES:
        raise ValueError("unsupported_image_type")
    return payload, mime, attachment_digest(payload)


@dataclass
class _Batch:
    images: dict[int, _Image] = field(default_factory=dict)
    expiry: asyncio.TimerHandle | None = None
    command: bytes | None = None

    def store(self) -> None:
        store = AttachmentStore()
        for photo in {i.digest: i for i in self.images.values()}.values():
            ref = store.put_bytes(photo.payload, photo.mime)
            if ref is None or ref.digest != photo.digest:
                raise OSError("attachment_store_unavailable")


class ResolvedUpload(NamedTuple):
    """Scoped metadata only: preflight must not pin expired or signed-out bytes."""

    scope: _Scope
    batch: weakref.ReferenceType[_Batch]
    identity: bytes
    images: list[dict[str, str]]


class ImageUploads:
    def __init__(self, ttl: float) -> None:
        self._ttl = ttl
        self._pending: dict[_Scope, _Batch] = {}
        # Serialize only image work, never a runtime ack or a network read.
        # Concurrent retries must not each run a large image decoder.
        self._lock = asyncio.Lock()
        # Apply backpressure *before* reading a body. Otherwise concurrent
        # retries could each queue another full chunk behind the decoder,
        # outside the staged-byte budget. Allow a composer's worth in flight.
        self._readers = asyncio.Semaphore(COMPOSER_MAX_IMAGES)

    def _touch(self, scope: _Scope, batch: _Batch) -> None:
        if batch.expiry:
            batch.expiry.cancel()
        self._pending[scope] = batch
        batch.expiry = asyncio.get_running_loop().call_later(
            self._ttl, self._pending.pop, scope, None
        )

    async def logout(self, request: Request, password: str) -> None:
        # The gateway owns its own logout. Direct logout also invalidates
        # pending batches when two logins mint a cookie in the same second.
        principal = image_principal(password, request.cookies[COOKIE_NAME], None)
        async with self._lock:
            for key in list(self._pending):
                if key.principal == principal:
                    expiry = self._pending.pop(key).expiry
                    if expiry:
                        expiry.cancel()

    async def chunk(self, request: Request, password: str) -> None:
        async with self._readers:
            await self._receive(request, password)

    async def _receive(self, request: Request, password: str) -> None:
        params = request.query_params
        if set(params) != {"command_id", "index", "offset", "total", "sha256"} or any(
            len(params.getlist(k)) != 1 for k in params
        ):
            raise ValueError("invalid_image_chunk")
        scope = _scope(request, password, params["command_id"])
        sha = params["sha256"]
        numeric = [params[k] for k in ("index", "offset", "total")]
        if any(not n.isascii() or not n.isdecimal() for n in numeric):
            raise ValueError("invalid_image_chunk")
        index, offset, total = map(int, numeric)
        if total > MAX_ATTACHMENT_UPLOAD_BYTES:
            raise OverflowError("image_too_large")
        if (
            not 0 <= index < _MAX_BATCH_IMAGES
            or not 0 <= offset < total
            or offset % CHUNK_BYTES
            or not _SHA.fullmatch(sha)
        ):
            raise ValueError("invalid_image_chunk")
        expected = min(CHUNK_BYTES, total - offset)
        data = await _read(request, expected)
        if len(data) != expected:
            raise ValueError("incomplete_image_chunk")
        fingerprint = await asyncio.to_thread(lambda: hashlib.sha256(data).digest())
        async with self._lock:
            batch = self._pending.get(scope) or _Batch()
            image = batch.images.get(index)
            if image is None:
                if offset or batch.command:
                    raise ValueError("unexpected_image_chunk")
                reserved = sum(
                    max(i.total, len(i.payload))
                    for b in self._pending.values()
                    for i in b.images.values()
                    if not b.command
                )
                if (scope not in self._pending and len(self._pending) >= MAX_ENTRIES) or (
                    total + reserved > _MAX_BYTES
                ):
                    raise OverflowError("image_upload_capacity")
                image = _Image(sha, total)
            if image.sha != sha or image.total != total:
                raise ValueError("image_upload_conflict")
            number = offset // CHUNK_BYTES
            if number < len(image.receipts):
                if image.receipts[number] != fingerprint:
                    raise ValueError("image_upload_conflict")
                self._touch(scope, batch)
                return
            if number != len(image.receipts):
                raise ValueError("unexpected_image_chunk")
            if offset + expected == total:
                # Two selections of the same photo still occupy two positions.
                # Reuse ingestion only after proving every chunk byte-identical.
                for other in batch.images.values():
                    if (
                        other.mime
                        and other.sha == sha
                        and other.receipts == [*image.receipts, fingerprint]
                    ):
                        batch.images[index] = other
                        self._touch(scope, batch)
                        return
                try:
                    image.payload, image.mime, image.digest = await asyncio.to_thread(
                        _normalize, [*image.chunks, data], sha, fingerprint
                    )
                except ValueError:
                    # A corrupt earlier chunk requires a fresh upload from zero.
                    batch.images.pop(index, None)
                    raise
                image.chunks.clear()
            else:
                image.chunks.append(data)
            image.receipts.append(fingerprint)
            batch.images[index] = image
            self._touch(scope, batch)

    async def resolve(
        self, request: Request, password: str, body: dict[str, Any]
    ) -> ResolvedUpload:
        scope = _scope(request, password, body.get("command_id"))
        hashes = body.get("image_uploads")
        if (
            not isinstance(hashes, list)
            or not 0 < len(hashes) <= _MAX_BATCH_IMAGES
            or not all(isinstance(s, str) and _SHA.fullmatch(s) for s in hashes)
        ):
            raise ValueError("invalid_image_uploads")
        identity = await asyncio.to_thread(
            lambda: hashlib.sha256(json.dumps(body, sort_keys=True).encode()).digest()
        )
        async with self._lock:
            batch = self._pending.get(scope)
            if (
                not batch
                or len(hashes) != len(batch.images)
                or any(
                    (item := batch.images.get(i)) is None or not item.mime or item.sha != sha
                    for i, sha in enumerate(hashes)
                )
            ):
                raise ValueError("image_upload_missing")
            if batch.command and identity != batch.command:
                raise ValueError("image_command_conflict")
            images = [{"digest": batch.images[i].digest} for i in range(len(hashes))]
            return ResolvedUpload(scope, weakref.ref(batch), identity, images)

    async def publish(self, upload: ResolvedUpload) -> None:
        # Validation and skill discovery run outside the lock. Expiry/logout
        # can remove or replace the batch; another request can extend it or
        # commit an identity. Completed slots themselves are immutable.
        async with self._lock:
            batch = self._pending.get(upload.scope)
            if (
                batch is None
                or batch is not upload.batch()
                or len(batch.images) != len(upload.images)
            ):
                raise ValueError("image_upload_missing")
            if batch.command and batch.command != upload.identity:
                raise ValueError("image_command_conflict")
            if not batch.command:
                await asyncio.to_thread(batch.store)
                for image in batch.images.values():
                    image.payload = b""
                batch.command = upload.identity
            self._touch(upload.scope, batch)
