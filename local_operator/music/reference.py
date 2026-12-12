"""One human decision buys one immutable clip. Recovery has no access to its bytes."""

from __future__ import annotations

import asyncio
import hashlib
import io
import json
import logging
import re
import sys
import wave
from contextlib import closing
from typing import Any, Literal
from urllib.parse import urlsplit

from pydantic import BaseModel, ConfigDict, Field, model_validator

from local_operator.clients._http import APIError
from local_operator.harness.approval import MUSIC_UPLOAD_GATE, ask_approval
from local_operator.harness.bridge_egress import context_is_latched
from local_operator.harness.types import ToolContext, ToolResult
from local_operator.i18n.keys import wire_music_upload as messages
from local_operator.i18n.messages import render_resolved
from local_operator.music.client import MusicClient
from local_operator.music.digest import money
from local_operator.music.jobs import _spend
from local_operator.music.models import MusicRange
from local_operator.tools.builtin import _error, _resolve_workspace_path, _text
from local_operator.tools.confinement import confinement_of

logger = logging.getLogger(__name__)
TOOL = "upload_music_reference"
VERSION = "music-upload-measured-ms-v1"
# Versioned upstream tariff, not a configurable local price. A change in *any*
# term invalidates the fee calculation and needs a new consent implementation.
TARIFF = dict(
    price_version=VERSION,
    unit="millisecond",
    unit_price_usd=0.0000025,
    copyright_fraction=0.5,
    min_ms=10000,
    max_ms=30000,
)
REFERENCE = r"^mref_[a-f0-9]{32}$"


class ReferenceParams(BaseModel):
    model_config = ConfigDict(extra="forbid")
    action: Literal["upload", "status", "revoke"] = "upload"
    path: str | None = Field(default=None, min_length=1)
    attachment: str | None = Field(default=None, pattern=r"^[a-f0-9]{32}$")
    # Keep the object type explicit after the registry flattens the top-level
    # nullable $ref; the runtime still validates both endpoints with MusicRange.
    range: MusicRange | None = Field(default=None, json_schema_extra={"type": "object"})
    upload_id: str | None = Field(default=None, pattern=r"^upload_[a-f0-9]{32}$")
    reference_id: str | None = Field(default=None, pattern=REFERENCE)

    @model_validator(mode="after")
    def explicit(self) -> ReferenceParams:
        if self.action == "upload":
            if bool(self.path) == bool(self.attachment) or self.upload_id or self.reference_id:
                raise ValueError("choose one local path or audio attachment digest")
            if self.path and "://" in self.path:
                raise ValueError("URLs are not accepted")
            if self.range and not 10000 <= self.range.end_ms - self.range.start_ms <= 30000:
                raise ValueError("select 10000..30000 ms of audio")
        elif self.path or self.attachment or self.range or (self.upload_id and self.reference_id):
            raise ValueError("status takes only an upload_id or reference_id")
        elif self.action == "revoke" and not self.reference_id:
            raise ValueError("revoke requires a reference_id")
        return self


def _clip(params: ReferenceParams, context: ToolContext) -> tuple[str, bytes, int]:
    import miniaudio

    from local_operator.session.attachments import AttachmentStore

    if params.attachment:
        store = AttachmentStore()
        if not (store.mime_type_for(params.attachment) or "").startswith("audio/"):
            raise ValueError("not an audio attachment")
        path = store.path_for(params.attachment)
        label = params.attachment
    else:
        path, _, resolved = _resolve_workspace_path(params.path or "", context.cwd)
        if not resolved:
            raise ValueError("unresolved audio path")
        label = str(path)
    if not path.is_file():
        raise ValueError("regular local audio file required")
    start = params.range.start_ms if params.range else 0
    length = params.range.end_ms - start if params.range else 30000
    if params.range:
        label += f" [{start}–{params.range.end_ms} ms]"
    # Decode only the chosen window. For a whole file, one extra frame proves
    # it did not fit; never silently send the first 30 s of a longer recording.
    frames = length * 24 + int(not params.range)
    with closing(
        miniaudio.stream_file(
            str(path),
            nchannels=1,
            sample_rate=24000,
            output_format=miniaudio.SampleFormat.SIGNED16,
            frames_to_read=frames,
            seek_frame=start * 24,
        )
    ) as stream:
        samples = next(stream)
    if len(samples) > 30000 * 24 or (params.range and len(samples) != frames):
        raise ValueError("invalid audio range")
    ms = len(samples) // 24
    if ms < 10000:
        raise ValueError("audio shorter than 10 s")
    if sys.byteorder != "little":
        samples.byteswap()
    out = io.BytesIO()
    with wave.open(out, "wb") as wav:
        wav.setparams((1, 2, 24000, 0, "NONE", ""))
        wav.writeframes(samples[: ms * 24].tobytes())
    # Escape untrusted path controls before interpolation into a human decision.
    return json.dumps(label, ensure_ascii=True)[1:-1], out.getvalue(), ms


def _lookup(directory: str, upload_id: str | None, reference_id: str | None) -> dict[str, Any]:
    from local_operator.session.transcript import read_custom_entries

    # Newest first: status with no id recovers even a cancelled call for which
    # the caller never received a local upload_id.
    for entry in read_custom_entries(directory, "music_reference_v1"):
        row = entry.payload.get("details")
        if not isinstance(row, dict):
            continue
        if (not upload_id or row.get("upload_id") == upload_id) and (
            not reference_id or row.get("reference_id") == reference_id
        ):
            return dict(row)
    return {"reference_id": reference_id} if reference_id else {}


def _receipt(payload: dict[str, Any], row: dict[str, Any]) -> dict[str, Any]:
    # Never pass raw provider data, payment IDs or arbitrary error strings to
    # the agent or the transcript. An incoherent success is still unknown.
    ref = payload.get("reference_id")
    ms = payload.get("duration_ms")
    status = payload.get("status")
    settled = payload.get("settled")
    revoked = payload.get("revoked")
    if not (
        isinstance(ref, str)
        and re.fullmatch(REFERENCE, ref)
        and row.get("reference_id", ref) == ref
        and type(ms) is int
        and 10000 <= ms <= 30000
        and row.get("duration_ms", ms) == ms
        and type(revoked) is bool
        and type(settled) is bool
        and status in {"ready", "copyright_rejected", "revoked", "failed", "pending"}
        and settled == (status != "pending")
        and (not settled or revoked == (status == "revoked"))
    ):
        raise ValueError("invalid music reference receipt")
    receipt: dict[str, Any] = dict(
        reference_id=ref, duration_ms=ms, status=status, settled=settled, revoked=revoked
    )
    if settled:
        cost = payload.get("cost")
        full = (5 * ms + 1) // 2
        expected = {
            "ready": [full],
            "copyright_rejected": [(full + 1) // 2],
            "failed": [0],
            "revoked": [0, full, (full + 1) // 2],
        }[status]
        if not (
            isinstance(cost, dict)
            and cost.get("v") == 1
            and cost.get("basis") == "billed"
            and type(cost.get("amount_usd")) in (int, float)
            and cost["amount_usd"] in [fee / 1e6 for fee in expected]
            and (not cost["amount_usd"] or cost.get("price_version") == VERSION)
        ):
            raise ValueError("invalid music reference settlement")
        receipt["cost"] = {
            k: cost[k]
            for k in (
                "v",
                "basis",
                "amount_usd",
                "provider",
                "model",
                "tool_type",
                "price_version",
                "units",
                "unit",
                "unit_price_usd",
            )
            if k in cost
        }
    return receipt


async def execute_reference(
    call: str, params: ReferenceParams, context: ToolContext, client: MusicClient, signal: Any
) -> ToolResult:
    write = context.journal_music_reference
    denied = _error(call, TOOL, render_resolved(messages.not_sent()))
    if not write or not context.session_dir or confinement_of(context) is not None:
        return denied
    buying = params.action == "upload"
    identity = hashlib.sha256(json.dumps([context.session_id, call]).encode()).hexdigest()
    local = "upload_" + identity[:32] if buying else params.upload_id
    row: dict[str, Any] = await asyncio.to_thread(
        _lookup, context.session_dir, local, params.reference_id
    )
    clip: bytes | None = None
    if buying and not row:
        if not context.person_approval or not context.session_id or not call:
            return denied
        try:
            destination = urlsplit(client.base_url)
            if (
                destination.username
                or destination.query
                or destination.fragment
                or not destination.hostname
            ):
                return denied
            if destination.scheme != "https" and not (
                destination.scheme == "http"
                and destination.hostname in {"localhost", "127.0.0.1", "::1"}
            ):
                return denied
            capabilities = await client.request("models")
            model = next(m for m in capabilities["models"] if m["id"] == "radient/music")
            if not (
                model.get("enabled") is True
                and model["operations"].get("upload_reference") is True
                and model.get("upload_pricing") == TARIFF
            ):
                return _error(call, TOOL, "music_upload_unavailable_or_tariff_changed")
            source, clip, ms = await asyncio.to_thread(_clip, params, context)
            digest = hashlib.sha256(clip).hexdigest()
            full = (5 * ms + 1) // 2
            description = render_resolved(
                messages.consent(
                    source=f"{source} → {client.base_url}",
                    duration=f"{ms / 1000:.3f}",
                    amount=money(full / 1e6),
                    half=money(((full + 1) // 2) / 1e6),
                    digest=digest,
                    version=VERSION,
                )
            )
            if not await ask_approval(
                context.person_approval,
                MUSIC_UPLOAD_GATE,
                description,
                bridge_latched=context_is_latched(context),
            ):
                return denied
            row.update(
                upload_id=local,
                key="music-upload:" + identity,
                duration_ms=ms,
                sha256=digest,
                max_microusd=full,
                price_version=VERSION,
            )
            # A failed durable write MUST prevent the only paid request.
            await write(dict(row))
        except Exception:
            return denied
        if (signal and signal.aborted) or (context.session_disposed and context.session_disposed()):
            return denied
    elif not row:
        return _error(call, TOOL, "music_upload_not_found")
    public = {key: row[key] for key in ("upload_id", "reference_id", "duration_ms") if key in row}
    try:
        if clip is not None:
            payload = await client.request(
                "upload",
                key=row["key"],
                clip=clip,
                consent={
                    "X-Music-SHA256": row["sha256"],
                    "X-Music-Duration-Ms": str(row["duration_ms"]),
                    "X-Music-Price-Version": row["price_version"],
                    "X-Music-Max-MicroUSD": str(row["max_microusd"]),
                },
            )
        else:
            payload = await client.request(
                "revoke" if params.action == "revoke" else "reference",
                reference_id=row.get("reference_id"),
                key=None if row.get("reference_id") else row["key"],
            )
        receipt = _receipt(payload, row)
        if params.action == "revoke" and not receipt["revoked"]:
            raise ValueError("revocation not confirmed")
    except Exception as exc:
        # Only known admission responses are refusals. Never infer copyright
        # rejection or zero spend from 422, transport errors or vendor text.
        if (
            clip is not None
            and isinstance(exc, APIError)
            and exc.status_code in {400, 401, 402, 403}
        ):
            return _error(
                call, TOOL, f"music_upload_refused (HTTP {exc.status_code})", details=public
            )
        # Neither a lost response nor a failed lookup is evidence of zero cost.
        return _error(
            call,
            TOOL,
            f"Music reference {public}: outcome and cost unknown. "
            "Use upload_music_reference(action='status'); do not upload again.",
            details=public,
        )
    public.update(receipt)
    if row.get("upload_id") and not row.get("reference_id"):
        # Once the server answered, preserve that receipt even if the optional
        # ID stamp fails. The initial key was committed before dispatch.
        try:
            await write({**row, "reference_id": receipt["reference_id"]})
        except Exception:
            logger.warning("music reference ID not journaled; recover with original key")
    if receipt.get("cost"):
        _spend(context, {**receipt, "id": receipt["reference_id"]})
        fee = money(receipt["cost"]["amount_usd"]) + " billed"
    else:
        fee = "cost unknown; check status, never re-upload"
    note = (
        "Revocation does not delete the vendor copy or refund a charge."
        if receipt["revoked"]
        else "Only ready references can be used; generation costs extra."
    )
    return _text(
        call,
        TOOL,
        f"Music reference {receipt['reference_id']} ({receipt['duration_ms']} ms): "
        f"{receipt['status']}; {fee}. {note}",
        details=public,
    )
