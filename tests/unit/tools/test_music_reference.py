"""A real registry, person gate, WAV decoder, HTTP stack, transcript and spend sink."""

from __future__ import annotations

import hashlib
import io
import json
import wave

import httpx
import pytest
from pydantic import SecretStr

from local_operator.harness.approval import never_auto_approved
from local_operator.harness.jobs import AsyncJobManager
from local_operator.harness.types import ToolContext
from local_operator.music.client import MusicClient
from local_operator.session.transcript import Transcript
from local_operator.tools import music_tool
from local_operator.tools.registry import create_tools

VERSION = "music-upload-measured-ms-v1"
REF = "mref_" + "b" * 32
PRICING = dict(
    price_version=VERSION,
    unit="millisecond",
    unit_price_usd=0.0000025,
    min_ms=10000,
    max_ms=30000,
    copyright_fraction=0.5,
)


def clip(ms, value=1):
    out = io.BytesIO()
    with wave.open(out, "wb") as file:
        file.setparams((1, 2, 24000, 0, "NONE", ""))
        file.writeframes(bytes((value, 0)) * (24 * ms))
    return out.getvalue()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "mode",
    [
        "lost",
        "decline",
        "headless",
        "price",
        "short",
        "copyright",
        "ready",
        "journal",
        "pending",
        "bad_receipt",
        "late_write",
        "refused",
    ],
)
async def test_upload_never_repeats_or_silently_egresses(tmp_path, monkeypatch, mode):
    path = tmp_path / "owned.wav"
    wav = clip(10001)
    path.write_bytes(clip(9999) if mode == "short" else wav)
    digest = hashlib.sha256(wav).hexdigest()
    transcript = Transcript(tmp_path / "sessions" / "test-session")
    prompts, posts, status, ledger, journal = [], [], [], [], []

    async def approve(tool_name, description):
        assert never_auto_approved(tool_name)
        prompts.append(description)
        path.write_bytes(clip(12000, 3))  # replacing the file cannot change the purchase
        return mode != "decline"

    async def append(record):
        if mode == "journal" or (mode == "late_write" and journal):
            raise OSError("disk full")
        journal.append(json.dumps(record))
        await transcript.append_custom("music_reference_v1", record)

    async def credential(*_):
        return SecretStr("synthetic")

    def respond(req):
        if req.url.path.endswith("/models"):
            price = dict(PRICING)
            if mode == "price":
                price["unit_price_usd"] *= 2
            return httpx.Response(
                200,
                json={
                    "models": [
                        {
                            "id": "radient/music",
                            "enabled": True,
                            "operations": {"upload_reference": True},
                            "upload_pricing": price,
                        }
                    ]
                },
            )
        if req.method == "POST":
            posts.append(req)
            assert journal and req.url.path.endswith("/music/upload")
            if mode == "lost":
                raise httpx.ReadError("lost reply")
            if mode == "refused":
                return httpx.Response(402, json={"error": "no credits"})
            if mode in {"pending", "bad_receipt"}:
                return httpx.Response(
                    200,
                    json=dict(
                        reference_id=REF,
                        duration_ms=10001,
                        status="pending" if mode == "pending" else "ready",
                        settled=False,
                        revoked=False,
                    ),
                )
        else:
            status.append(req)
            assert req.url.path.endswith("/music/reference")
        revoked = req.method == "DELETE"
        outcome = "revoked" if revoked else "copyright_rejected" if mode == "copyright" else "ready"
        return httpx.Response(
            200,
            json=dict(
                reference_id=REF,
                duration_ms=10001,
                status=outcome,
                settled=True,
                revoked=revoked,
                vendor_song_id="PRIVATE",
                cost=dict(
                    v=1,
                    basis="billed",
                    amount_usd=0.012502 if mode == "copyright" else 0.025003,
                    price_version=VERSION,
                    provider="radient",
                    model="radient/music",
                    tool_type="music_upload",
                ),
            ),
        )

    monkeypatch.setattr("local_operator.music.client.resolve_radient_credential", credential)
    monkeypatch.setattr(music_tool, "radient_available", lambda *_: True)
    ctx = ToolContext(
        session_dir=str(transcript.directory),
        session_id="test-session",
        jobs=AsyncJobManager(),
        journal_music_job=append,
        journal_music_reference=append,
        record_channel_spend=ledger.append,
        person_approval=None if mode == "headless" else approve,
    )
    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as http:
        monkeypatch.setattr(
            music_tool,
            "MusicClient",
            lambda: MusicClient(base_url="https://music.invalid/v1", client=http),
        )
        tools = create_tools(ctx, enabled=["upload_music_reference"])
        assert [t.name for t in tools] == ["upload_music_reference"]
        execute = tools[0].execute
        first = await execute("call", {"path": str(path)}, None, None, ctx)
        if mode in {"decline", "headless", "price", "short", "journal"}:
            assert first.is_error and not posts and not ledger
            assert len(prompts) == int(mode in {"decline", "journal"})
            return
        assert len(prompts) == len(posts) == 1
        assert all(
            t in prompts[0]
            for t in [
                "owned.wav",
                "ElevenLabs",
                "Radient",
                digest,
                VERSION,
                "$0.025003",
                "$0.012502",
            ]
        )
        assert posts[0].content == wav
        headers = posts[0].headers
        assert headers["Content-Type"] == "audio/wav"
        assert headers["X-Music-Price-Version"] == VERSION
        assert headers["X-Music-Duration-Ms"] == "10001"
        assert headers["X-Music-Max-MicroUSD"] == "25003"
        assert headers["X-Music-SHA256"] == digest
        assert "PRIVATE" not in str(first) and headers["Idempotency-Key"] not in str(first)
        if mode == "refused":
            assert first.is_error and "402" in str(first) and not ledger
            return
        if mode in {"lost", "bad_receipt", "pending"}:
            assert "unknown" in str(first) and not ledger
        elif mode == "copyright":
            assert "copyright_rejected" in str(first) and "$0.012502" in str(first)
        else:
            assert REF in str(first) and "ready" in str(first)
        second = await execute("check", {"action": "status"}, None, None, ctx)
        assert REF in str(second) and status[0].method == "GET"
        if mode in {"lost", "bad_receipt", "late_write"}:
            assert status[0].headers["Idempotency-Key"] == headers["Idempotency-Key"]
        else:
            assert status[0].url.params["reference_id"] == REF
        await execute("call", {"path": str(path)}, None, None, ctx)
        if mode == "ready":
            result = await execute(
                "del", {"action": "revoke", "reference_id": REF}, None, None, ctx
            )
            assert "revoked" in str(result) and status[-1].method == "DELETE"
        assert len(prompts) == len(posts) == 1
        assert {row.record_id for row in ledger} == {f"audio:{REF}"}
        assert "PRIVATE" not in str(journal) and "owned.wav" not in str(journal)


def test_attachment_window_uses_measured_pcm_and_refuses_overlong_source():
    from local_operator.music.reference import ReferenceParams, _clip
    from local_operator.session.attachments import AttachmentStore

    item = AttachmentStore().put_bytes(clip(32000), "audio/wav")
    assert item is not None
    params = ReferenceParams.model_validate(
        dict(attachment=item.digest, range=dict(start_ms=21000, end_ms=32000))
    )
    _, wav, ms = _clip(params, ToolContext())
    assert ms == 11000 and wav == clip(11000)
    with pytest.raises(ValueError):
        _clip(ReferenceParams(attachment=item.digest), ToolContext())


@pytest.mark.asyncio
async def test_auto_mode_never_accepts_or_truncates_the_measured_clip(monkeypatch, capsys):
    import sys

    from local_operator.harness.approval import (
        MUSIC_UPLOAD_GATE,
        ApprovalUnavailableError,
    )
    from local_operator.harness.bridge_egress import requires_person
    from local_operator.session_factory import _make_request_approval

    gate = _make_request_approval(True)
    card = "A" * 600 + "\nSHA-256: immutable\nPrice version: measured"
    assert requires_person(MUSIC_UPLOAD_GATE, bridge_latched=False)
    monkeypatch.setattr(sys, "stdin", None)
    with pytest.raises(ApprovalUnavailableError):
        await gate(MUSIC_UPLOAD_GATE, card)
    assert "--yolo" not in capsys.readouterr().err
    monkeypatch.setattr(sys, "stdin", type("TTY", (), {"isatty": lambda self: True})())
    choices = iter(["y", "n"])
    monkeypatch.setattr("builtins.input", lambda prompt: next(choices))
    assert await gate(MUSIC_UPLOAD_GATE, card)
    assert not await gate(MUSIC_UPLOAD_GATE, card)
    assert capsys.readouterr().out.count(card) == 2
