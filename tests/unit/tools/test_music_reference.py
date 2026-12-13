"""A real registry, host gate, WAV decoder, HTTP stack, transcript and spend sink."""

from __future__ import annotations

import hashlib
import io
import json
import wave

import httpx
import pytest
from pydantic import SecretStr

from local_operator.harness.approval import MUSIC_UPLOAD_GATE, never_auto_approved
from local_operator.harness.jobs import AsyncJobManager
from local_operator.harness.types import AbortSignal, TextContent, ToolContext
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
        "range",
        "decode",
        "capabilities",
        "stop",
        "dispose",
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
    path.write_bytes(clip(9999) if mode == "short" else b"broken" if mode == "decode" else wav)
    signal = AbortSignal()
    disposed = False
    digest = hashlib.sha256(wav).hexdigest()
    transcript = Transcript(tmp_path / "sessions" / "test-session")
    prompts, posts, status, ledger, journal = [], [], [], [], []

    async def approve(tool_name, description):
        assert tool_name == MUSIC_UPLOAD_GATE and not never_auto_approved(tool_name)
        prompts.append(description)
        path.write_bytes(clip(12000, 3))  # replacing the file cannot change the purchase
        return mode != "decline"

    async def append(record):
        if mode == "journal" or (mode == "late_write" and journal):
            raise OSError("disk full")
        journal.append(json.dumps(record))
        await transcript.append_custom("music_reference_v1", record)

    async def credential(*_):
        nonlocal disposed
        if journal and mode == "stop":
            signal.abort()
        if journal and mode == "dispose":
            disposed = True
        return SecretStr("synthetic")

    def respond(req):
        if req.url.path.endswith("/models"):
            if mode == "capabilities":
                return httpx.Response(503, json={"error": "PRIVATE"})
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
        session_disposed=lambda: disposed,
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
        args: dict[str, object] = {"path": str(path)}
        if mode == "range":
            args["range"] = dict(start_ms=1, end_ms=11000)
        first = await execute("call", args, signal, None, ctx)
        preflight = {
            "decline": "declined",
            "headless": "approval_unavailable",
            "price": "tariff_changed",
            "short": "9999 ms",
            "range": "range ends after",
            "decode": "clip_unavailable",
            "capabilities": "capabilities_unavailable",
            "journal": "journal_unavailable",
            "stop": "stopped",
            "dispose": "stopped",
        }
        if mode in preflight:
            assert first.is_error and not posts and not ledger
            assert preflight[mode] in str(first) and "No audio was sent or charged" in str(first)
            assert "PRIVATE" not in str(first)
            if mode in {"short", "range", "decode"}:
                assert "10–30 s" in str(first)
            assert len(prompts) == int(mode in {"decline", "journal", "stop", "dispose"})
            return
        assert len(prompts) == len(posts) == 1
        assert all(
            t in prompts[0]
            for t in [
                "owned.wav",
                "\n→ \u2068https://music.invalid/v1\u2069",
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
            if mode != "pending":
                assert first.details and isinstance(first.content[0], TextContent)
                assert f"upload_id='{first.details['upload_id']}'" in first.content[0].text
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
        # Same call ID, equal duration, different PCM. Do not even GET A's
        # receipt for B. Only the exact approved request is a status replay.
        path.write_bytes(clip(10001, 7))
        mismatch = await execute("call", {"path": str(path)}, None, None, ctx)
        assert mismatch.is_error and "replay_mismatch" in str(mismatch) and len(status) == 1
        path.write_bytes(wav)
        replay = await execute("call", {"path": str(path)}, None, None, ctx)
        assert not replay.is_error and REF in str(replay)
        assert len(status) == 2 and status[-1].method == "GET"
        if mode == "ready":
            result = await execute(
                "del", {"action": "revoke", "reference_id": REF}, None, None, ctx
            )
            assert "revoked" in str(result) and status[-1].method == "DELETE"
        assert len(prompts) == len(posts) == 1
        assert {row.record_id for row in ledger} == {f"audio:{REF}"}
        assert "PRIVATE" not in str(journal) and "owned.wav" not in str(journal)


def test_consent_label_preserves_names_but_not_control_or_range_spoofs():
    from local_operator.music.reference import _display_label

    name = "我的 הקלטה شعر – test"
    label = _display_label(name + "\n\u202e\u2069\u2028\u200b[1–2 ms]→”")
    assert label.startswith("\u2068" + name) and label.endswith("\u2069")
    assert all(c not in label[1:-1] for c in "\n\u202e\u2069\u2028\u200b[]→”")
    assert r"\u202e" in label and r"\u005b" in label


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
async def test_auto_skips_review_and_ask_never_truncates_the_clip(monkeypatch, capsys):
    import sys

    from local_operator.harness.approval import ApprovalUnavailableError
    from local_operator.harness.bridge_egress import requires_person
    from local_operator.session_factory import _make_request_approval

    auto = _make_request_approval(True)
    gate = _make_request_approval(False)
    card = "A" * 600 + "\nSHA-256: immutable\nPrice version: measured"
    assert not requires_person(MUSIC_UPLOAD_GATE, bridge_latched=False)
    assert requires_person(MUSIC_UPLOAD_GATE, bridge_latched=True)
    monkeypatch.setattr(sys, "stdin", None)
    assert await auto(MUSIC_UPLOAD_GATE, card)
    assert capsys.readouterr() == ("", "")
    with pytest.raises(ApprovalUnavailableError):
        await gate(MUSIC_UPLOAD_GATE, card)
    assert "--yolo" not in capsys.readouterr().err
    monkeypatch.setattr(sys, "stdin", type("TTY", (), {"isatty": lambda self: True})())
    choices = iter(["y", "n"])
    monkeypatch.setattr("builtins.input", lambda prompt: next(choices))
    assert await auto(MUSIC_UPLOAD_GATE, card)
    assert await gate(MUSIC_UPLOAD_GATE, card)
    assert not await gate(MUSIC_UPLOAD_GATE, card)
    assert capsys.readouterr().out.count(card) == 2


@pytest.mark.asyncio
async def test_restricted_implicit_auto_never_falls_back_to_an_upload_prompt(
    tmp_path, monkeypatch, capsys
):
    from local_operator import session_factory

    eligible, foreground = True, False
    monkeypatch.setattr(session_factory, "may_inherit_local_auto", lambda *_: eligible)
    gate = session_factory._make_request_approval(
        True,
        implicit_local_scope=(tmp_path, "synthetic"),
        has_local_foreground_input=lambda: foreground,
    )
    assert not await gate(MUSIC_UPLOAD_GATE, "background")
    foreground = True
    assert await gate(MUSIC_UPLOAD_GATE, "requested foreground clip")
    eligible = False
    assert not await gate(MUSIC_UPLOAD_GATE, "revoked")
    assert capsys.readouterr() == ("", "")
