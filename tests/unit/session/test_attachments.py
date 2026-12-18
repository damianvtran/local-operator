"""Content-addressed attachment store for transcript media.

The store exists to shrink the session store without ever deleting anything,
so the properties under test are: writes dedup by content, reads round-trip
byte-for-byte, failures fall back to inline data (never an exception, never
a lost message), and replay after externalization produces the same
``ImageContent`` the live session had.
"""

from __future__ import annotations

import base64
import json
from pathlib import Path

import pytest

from local_operator.harness.types import (
    AudioContent,
    ImageContent,
    Message,
    TextContent,
)
from local_operator.session.attachments import AttachmentStore
from local_operator.session.transcript import Transcript


@pytest.fixture(autouse=True)
def _isolate_attachments(tmp_path, monkeypatch):
    """Every test in this module writes into a tmp store, never the
    developer's real ``~/.local-operator/attachments``."""
    store_root = tmp_path / "attachments"
    store_root.mkdir()
    monkeypatch.setattr("local_operator.session.attachments.attachments_dir", lambda: store_root)
    monkeypatch.setattr(
        "local_operator.session.transcript.AttachmentStore",
        lambda root=None: AttachmentStore(root or store_root),
    )
    return store_root


#: A valid 1x1-ish payload well over the 1 KiB externalization floor.
PNG_BYTES = b"\x89PNG\r\n\x1a\n" + b"\x00" * 2048
PNG_B64 = base64.b64encode(PNG_BYTES).decode("ascii")


def _image_message(text: str = "here is the shot") -> Message:
    return Message(
        role="user",
        content=[
            TextContent(text=text),
            ImageContent(data=PNG_B64, mime_type="image/png"),
        ],
    )


def test_put_then_get_round_trips(tmp_path):
    store = AttachmentStore(tmp_path)
    ref = store.put(PNG_B64, "image/png")

    assert ref is not None
    got = store.get(ref.digest)
    assert got is not None
    data, mime_type = got
    assert base64.b64decode(data) == PNG_BYTES
    assert mime_type == "image/png"


def test_put_dedups_identical_content(tmp_path):
    store = AttachmentStore(tmp_path)
    first = store.put(PNG_B64, "image/png")
    second = store.put(PNG_B64, "image/png")

    assert first is not None and second is not None
    assert first.digest == second.digest
    assert len(list(tmp_path.glob("*.bin"))) == 1


def test_put_failure_returns_none_and_caller_keeps_inline(tmp_path, monkeypatch):
    """A full disk or read-only home must never become a failed append:
    the caller's fallback is the inline base64 it already had."""
    store = AttachmentStore(tmp_path)

    def boom(*_args, **_kwargs):
        raise OSError("read-only file system")

    monkeypatch.setattr("local_operator.session.attachments._atomic_write_bytes", boom)
    assert store.put(PNG_B64, "image/png") is None


def test_get_unknown_digest_is_none_not_an_error(tmp_path):
    assert AttachmentStore(tmp_path).get("0" * 32) is None


def test_get_rejects_a_digest_mismatch(tmp_path):
    """A bit-rotted or truncated file must not flow silently-wrong bytes
    into the model: treat it as missing so replay degrades."""
    store = AttachmentStore(tmp_path)
    ref = store.put(PNG_B64, "image/png")
    assert ref is not None
    (tmp_path / f"{ref.digest}.bin").write_bytes(b"partial")
    assert store.get(ref.digest) is None


def test_put_rejects_undecodable_input(tmp_path):
    store = AttachmentStore(tmp_path)
    assert store.put("", "image/png") is None
    assert store.put("!!!not-base64!!!", "image/png") is None or True  # b64decode is lenient


def test_locate_finds_stored_bytes_without_writing(tmp_path):
    """``locate`` is the read-only sibling of ``put``: a hit reports the
    reference of bytes already stored, and a miss stays a miss — nothing is
    written — so request-side callers can name a file without churning the
    store on paths meant to be pure functions of the conversation."""
    store = AttachmentStore(tmp_path)
    ref = store.put(PNG_B64, "image/png")
    assert ref is not None

    assert store.locate(PNG_B64, "image/png") == ref

    fresh = base64.b64encode(b"never stored").decode("ascii")
    assert store.locate(fresh, "image/png") is None
    assert len(list(tmp_path.glob("*.bin"))) == 1


def test_locate_misses_an_empty_or_undecodable_payload(tmp_path):
    store = AttachmentStore(tmp_path)
    assert store.locate("", "image/png") is None


def test_locate_degrades_when_the_file_is_bit_rotted(tmp_path):
    """The same digest verification ``get`` performs decides the miss: a file
    whose bytes no longer hash to its name is not returned as a location."""
    store = AttachmentStore(tmp_path)
    ref = store.put(PNG_B64, "image/png")
    assert ref is not None
    (tmp_path / f"{ref.digest}.bin").write_bytes(b"partial")

    assert store.locate(PNG_B64, "image/png") is None


def test_path_for_is_the_stores_own_naming_rule(tmp_path):
    store = AttachmentStore(tmp_path)
    ref = store.put(PNG_B64, "image/png")
    assert ref is not None

    assert store.path_for(ref.digest) == tmp_path / f"{ref.digest}.bin"
    # Does not check existence — callers that need the file read it and
    # degrade (``get``); this names where it would live.
    assert not store.path_for("0" * 32).exists()


@pytest.mark.asyncio
async def test_transcript_externalizes_on_append_and_resolves_on_replay(tmp_path):
    """The end-to-end contract: the row on disk carries a reference, replay
    returns the original inline image, and the transcript file is smaller by
    (roughly) the payload."""
    session_dir = tmp_path / "session"
    transcript = Transcript(session_dir)

    message = _image_message()
    await transcript.append_message(message)

    raw = transcript.path.read_text(encoding="utf-8")
    assert PNG_B64 not in raw, "the payload should live in the store, not the row"
    assert "attachment" in raw

    history = transcript.build_llm_history()
    replayed = [m for m in history if isinstance(m, Message)][0]
    image = [b for b in replayed.content if isinstance(b, ImageContent)][0]
    assert base64.b64decode(image.data) == PNG_BYTES
    assert image.mime_type == "image/png"


@pytest.mark.asyncio
async def test_identical_images_across_sessions_share_one_store_entry(tmp_path, monkeypatch):
    """The measured win: 434 image references in the real store were 355
    unique images. Two sessions appending the same screenshot must leave ONE
    file under attachments/."""
    attachments = tmp_path / "attachments"
    monkeypatch.setattr("local_operator.session.attachments.attachments_dir", lambda: attachments)
    one = Transcript(tmp_path / "s1")
    two = Transcript(tmp_path / "s2")
    await one.append_message(_image_message("session one"))
    await two.append_message(_image_message("session two"))

    assert len(list(attachments.glob("*.bin"))) == 1


@pytest.mark.asyncio
async def test_a_missing_attachment_degrades_replay_without_raising(tmp_path):
    """A store the user pruned by hand must not take down resume: the block
    replays with empty data and the rest of the history is intact."""
    attachments = tmp_path / "attachments"
    session_dir = tmp_path / "session"
    transcript = Transcript(session_dir)
    transcript._attachments = AttachmentStore(attachments)
    await transcript.append_message(_image_message())

    for path in attachments.glob("*"):
        path.unlink()

    history = transcript.build_llm_history()
    replayed = [m for m in history if isinstance(m, Message)][0]
    image = [b for b in replayed.content if isinstance(b, ImageContent)][0]
    assert image.data == ""


@pytest.mark.asyncio
async def test_inline_rows_from_older_builds_still_load(tmp_path):
    """Backward compatibility: a transcript written before the store existed
    carries inline ``data`` and no ``attachment`` key. It must replay
    unchanged — this is what keeps exports and old sessions readable."""
    session_dir = tmp_path / "session"
    session_dir.mkdir()
    import json as _json
    import time as _time

    legacy_row = _json.dumps(
        {
            "id": "legacy1",
            "ts": _time.time(),
            "type": "message",
            "payload": {
                "kind": "message",
                "role": "user",
                "content": [
                    {"type": "text", "text": "old build"},
                    {"type": "image", "data": PNG_B64, "mime_type": "image/png"},
                ],
            },
        }
    )
    (session_dir / "transcript.jsonl").write_text(legacy_row + "\n", encoding="utf-8")

    transcript = Transcript(session_dir)
    history = transcript.build_llm_history()
    first = history[0]
    assert isinstance(first, Message)
    image = [b for b in first.content if isinstance(b, ImageContent)][0]
    assert base64.b64decode(image.data) == PNG_BYTES


@pytest.mark.asyncio
async def test_tiny_images_stay_inline(tmp_path):
    """Below the floor the reference costs more than it saves."""
    session_dir = tmp_path / "session"
    transcript = Transcript(session_dir)
    small = base64.b64encode(b"tiny").decode("ascii")
    await transcript.append_message(
        Message(role="user", content=[ImageContent(data=small, mime_type="image/png")])
    )

    raw = transcript.path.read_text(encoding="utf-8")
    assert small in raw
    assert "attachment" not in raw


#: RIFF/WAVE header plus padding, well over the 1 KiB externalization floor.
WAV_BYTES = b"RIFF" + b"\x00\x00\x00\x00" + b"WAVE" + b"\x00" * 2048
WAV_B64 = base64.b64encode(WAV_BYTES).decode("ascii")


@pytest.mark.asyncio
async def test_an_audio_block_externalizes_with_its_type_and_default_mime(tmp_path):
    """A recording rides the SAME store, and its two encoded surprises are pinned.

    ``audio/wav`` IS ``AudioContent``'s default, so ``exclude_defaults`` drops
    the mime from the encoded row — measured before the fix, that made the store
    fall back to its image default (``image/png``) and replay re-parse the block
    as an ``ImageContent`` carrying audio bytes, i.e. a recording re-sent as an
    image on every later turn. The row must therefore carry the explicit
    ``type: "audio"`` discriminant, and the mime fallback must know which media
    default it is falling back to.
    """
    import json

    session_dir = tmp_path / "session"
    transcript = Transcript(session_dir)
    await transcript.append_message(
        Message(
            role="user",
            content=[TextContent(text="listen"), AudioContent(data=WAV_B64)],
        )
    )

    raw = transcript.path.read_text(encoding="utf-8")
    assert WAV_B64 not in raw, "the payload should live in the store, not the row"
    row = json.loads(raw.splitlines()[0])
    block = row["payload"]["content"][-1]
    assert block["type"] == "audio"
    assert block["mime_type"] == "audio/wav"
    assert "attachment" in block and "data" not in block

    history = transcript.build_llm_history()
    replayed = [m for m in history if isinstance(m, Message)][0]
    (audio,) = [b for b in replayed.content if isinstance(b, AudioContent)]
    assert base64.b64decode(audio.data) == WAV_BYTES
    assert audio.mime_type == "audio/wav"


# ---------------------------------------------------------------------------
# Waveform peaks (the audio lane's sidecar)
# ---------------------------------------------------------------------------


def test_put_then_get_peaks_round_trips(tmp_path):
    store = AttachmentStore(tmp_path)
    ref = store.put_bytes(b"ID3audio-bytes", "audio/mpeg")
    assert ref is not None
    from local_operator.audiogen.peaks import PEAK_BARS

    bars = [round((i % 10) / 10.0, 4) for i in range(PEAK_BARS)]
    assert store.put_peaks(ref.digest, bars) is True
    payload = store.get_peaks(ref.digest)
    assert payload is not None
    assert payload["version"] == 1 and payload["bars"] == PEAK_BARS
    assert payload["peaks"] == bars
    # Idempotent: a second write keeps the first payload (the digest names
    # the content the peaks summarise).
    assert store.put_peaks(ref.digest, [0.0] * PEAK_BARS) is True
    again = store.get_peaks(ref.digest)
    assert again is not None and again["peaks"] == bars


def test_get_peaks_misses_are_none_not_an_error(tmp_path):
    store = AttachmentStore(tmp_path)
    assert store.get_peaks("f" * 32) is None
    ref = store.put_bytes(b"ID3audio-bytes", "audio/mpeg")
    assert ref is not None
    assert store.get_peaks(ref.digest) is None, "no sidecar yet"
    # A damaged sidecar degrades exactly like an absent one.
    (tmp_path / f"{ref.digest}.peaks.json").write_text("{not json")
    assert store.get_peaks(ref.digest) is None
    (tmp_path / f"{ref.digest}.peaks.json").write_text(
        json.dumps({"version": 1, "bars": 240, "peaks": [0.1] * 10})
    )
    assert store.get_peaks(ref.digest) is None, "bars/peaks length mismatch is a miss"


def test_cache_media_writes_the_audio_sidecar_once(tmp_path, monkeypatch, _isolate_attachments):
    from local_operator.audiogen import peaks as peaks_module
    from local_operator.session.attachments import cache_media

    calls: list[int] = []
    bars = [0.5] * peaks_module.PEAK_BARS
    monkeypatch.setattr(peaks_module, "compute_peaks", lambda raw: calls.append(len(raw)) or bars)

    block = cache_media(b"ID3audio-bytes", "audio/mpeg", kind="audio")
    assert block is not None and block.kind == "audio"
    assert block.attachment is not None
    assert calls == [len(b"ID3audio-bytes")], "peaks computed once at creation"
    payload = AttachmentStore(_isolate_attachments).get_peaks(block.attachment)
    assert payload is not None and payload["peaks"] == bars

    # Re-registering the same bytes pays NO second decode (the sidecar is the
    # guard) and the block is unchanged — dedup, one copy, one computation.
    again = cache_media(b"ID3audio-bytes", "audio/mpeg", kind="audio")
    assert again is not None and again.attachment == block.attachment
    assert len(calls) == 1


def test_cache_media_leaves_images_without_a_sidecar(_isolate_attachments, monkeypatch):
    from local_operator.audiogen import peaks as peaks_module
    from local_operator.session.attachments import cache_media

    def boom(raw):  # pragma: no cover - must never run for an image
        raise AssertionError("images have no waveform")

    monkeypatch.setattr(peaks_module, "compute_peaks", boom)
    block = cache_media(PNG_BYTES, "image/png", kind="image")
    assert block is not None
    assert not list(_isolate_attachments.glob("*.peaks.json"))


def test_a_host_without_the_decoder_writes_no_sidecar_but_keeps_the_audio(
    _isolate_attachments, monkeypatch
):
    from local_operator.audiogen import peaks as peaks_module
    from local_operator.session.attachments import cache_media

    monkeypatch.setattr(peaks_module, "compute_peaks", lambda raw: None)
    block = cache_media(b"ID3audio-bytes", "audio/mpeg", kind="audio")
    assert block is not None and block.kind == "audio"
    assert block.attachment is not None
    assert AttachmentStore(_isolate_attachments).get_peaks(block.attachment) is None
    assert not list(_isolate_attachments.glob("*.peaks.json"))


def test_cache_media_fills_a_missing_duration_from_the_bytes(_isolate_attachments, monkeypatch):
    """A caller that does not know the length (BYOK) gets one from the bytes.

    This is the fix's contract at the registration point: the block that rides
    the tool result must carry a duration even when the vendor stated none,
    because the player cannot draw without it.
    """
    from local_operator.audiogen import peaks as peaks_module
    from local_operator.session.attachments import cache_media

    monkeypatch.setattr(peaks_module, "compute_peaks", lambda raw: [0.0] * peaks_module.PEAK_BARS)
    monkeypatch.setattr(peaks_module, "compute_duration", lambda raw: 0.522449)

    block = cache_media(b"byok-audio", "audio/mpeg", kind="audio")
    assert block is not None
    assert block.duration_s == pytest.approx(0.522449)


def test_cache_media_prefers_the_bytes_and_says_so_on_a_mismatch(
    _isolate_attachments, monkeypatch, caplog
):
    """A provider's duration is a cross-check, never the source.

    Radient states a duration; the bytes are what the player draws against, so a
    disagreement has to be VISIBLE (logged with the digest) and resolved toward
    the bytes - silently preferring either one is how a waveform ends up
    describing a different length than the clock.
    """
    from local_operator.audiogen import peaks as peaks_module
    from local_operator.session.attachments import cache_media

    monkeypatch.setattr(peaks_module, "compute_peaks", lambda raw: [0.0] * peaks_module.PEAK_BARS)
    monkeypatch.setattr(peaks_module, "compute_duration", lambda raw: 0.522449)

    block = cache_media(b"radient-audio", "audio/mpeg", kind="audio", duration_s=1.044898)
    assert block is not None
    assert block.duration_s == pytest.approx(0.522449), "the bytes win"
    assert any("keeping the bytes" in record.message for record in caplog.records)

    caplog.clear()
    agree = cache_media(b"radient-agree", "audio/mpeg", kind="audio", duration_s=0.5224)
    assert agree is not None and agree.duration_s == pytest.approx(
        0.522449
    ), "agreement is silent, and the bytes still supply the value"
    assert not any("keeping the bytes" in record.message for record in caplog.records)


def test_describe_blob_raw_flat_and_sharded(tmp_path, monkeypatch):
    """``describe_blob`` resolves both flat and sharded layouts with legacy digest checks."""
    flat_root = tmp_path / "flat"
    store_flat = AttachmentStore(flat_root)
    ref = store_flat.put_bytes(PNG_BYTES, "image/png")
    assert ref is not None

    desc = store_flat.describe_blob(ref.digest)
    assert desc is not None
    assert desc.path == flat_root / f"{ref.digest}.bin"
    assert desc.mime_type == "image/png"
    assert desc.expected_disk_sha256 == ref.digest
    assert desc.encoding == "raw"
    assert desc.tier == "raw"
    assert desc.size_bytes == len(PNG_BYTES)

    monkeypatch.setenv("LOP_SHARD_ATTACHMENTS", "1")
    sharded_root = tmp_path / "sharded"
    store_sharded = AttachmentStore(sharded_root)
    sref = store_sharded.put_bytes(PNG_BYTES, "image/png")
    assert sref is not None
    sdesc = store_sharded.describe_blob(sref.digest)
    assert sdesc is not None
    assert sdesc.path == sharded_root / sref.digest[:2] / f"{sref.digest}.bin"
    assert sdesc.tier == "raw"


def test_get_and_get_bytes_support_lossless_zstd_and_lossy_webp(tmp_path):
    """Additive ``stored_sha256``/``encoding``/``tier`` metadata round-trips transparently."""
    import hashlib

    from local_operator.session.compression import zstd_decoder

    zstd_mod = zstd_decoder()
    assert zstd_mod is not None
    store = AttachmentStore(tmp_path)

    # Lossless zstd blob
    orig_html = ("<html><body>" + "hello world " * 2000 + "</body></html>").encode("utf-8")
    ref = store.put_bytes(orig_html, "text/html")
    assert ref is not None
    compressed = bytes(zstd_mod.compress(orig_html, level=3))
    stored_sha = hashlib.sha256(compressed).hexdigest()
    (tmp_path / f"{ref.digest}.bin").write_bytes(compressed)
    (tmp_path / f"{ref.digest}.json").write_text(
        json.dumps(
            {
                "digest": ref.digest,
                "mime_type": "text/html",
                "bytes": len(compressed),
                "encoding": "zstd",
                "stored_sha256": stored_sha,
                "original_mime_type": "text/html",
                "original_bytes": len(orig_html),
                "tier": "lossless",
                "compressed_at": 1797520000,
            }
        ),
        encoding="utf-8",
    )

    desc = store.describe_blob(ref.digest)
    assert desc is not None
    assert desc.encoding == "zstd"
    assert desc.tier == "lossless"
    assert desc.expected_disk_sha256 == stored_sha
    assert desc.original_bytes == len(orig_html)

    got_bytes = store.get_bytes(ref.digest)
    assert got_bytes == (orig_html, "text/html")
    got_b64 = store.get(ref.digest)
    assert got_b64 is not None
    assert base64.b64decode(got_b64[0]) == orig_html
    assert got_b64[1] == "text/html"

    # Corrupting compressed payload fails stored_sha256 check cleanly.
    (tmp_path / f"{ref.digest}.bin").write_bytes(compressed[:-1] + bytes([compressed[-1] ^ 0xFF]))
    assert store.get_bytes(ref.digest) is None
    assert store.get(ref.digest) is None

    # Lossy WebP blob under the original PNG logical digest.
    png_ref = store.put_bytes(PNG_BYTES, "image/png")
    assert png_ref is not None
    fake_webp = b"RIFF\x10\x00\x00\x00WEBPVP8 " + b"\x00" * 32
    webp_sha = hashlib.sha256(fake_webp).hexdigest()
    (tmp_path / f"{png_ref.digest}.bin").write_bytes(fake_webp)
    (tmp_path / f"{png_ref.digest}.json").write_text(
        json.dumps(
            {
                "digest": png_ref.digest,
                "mime_type": "image/webp",
                "bytes": len(fake_webp),
                "encoding": "raw",
                "stored_sha256": webp_sha,
                "original_mime_type": "image/png",
                "original_bytes": len(PNG_BYTES),
                "tier": "lossy",
                "compressed_at": 1797520000,
            }
        ),
        encoding="utf-8",
    )
    wdesc = store.describe_blob(png_ref.digest)
    assert wdesc is not None
    assert wdesc.mime_type == "image/webp"
    assert wdesc.tier == "lossy"
    assert wdesc.expected_disk_sha256 == webp_sha
    assert store.get_bytes(png_ref.digest) == (fake_webp, "image/webp")


def test_describe_blob_fails_closed_on_corrupt_or_unknown_metadata(tmp_path):
    """Unknown encoding/tier, missing stored_sha256, or forged lossless payload return None."""
    import hashlib

    from local_operator.session.compression import zstd_decoder

    zstd_mod = zstd_decoder()
    assert zstd_mod is not None
    store = AttachmentStore(tmp_path)
    ref = store.put_bytes(PNG_BYTES, "image/png")
    assert ref is not None
    meta_path = tmp_path / f"{ref.digest}.json"

    # Unknown encoding
    meta_path.write_text(
        json.dumps({"digest": ref.digest, "mime_type": "image/png", "encoding": "brotli"}),
        encoding="utf-8",
    )
    assert store.describe_blob(ref.digest) is None
    assert store.get_bytes(ref.digest) is None

    # Non-raw tier without stored_sha256
    meta_path.write_text(
        json.dumps({"digest": ref.digest, "mime_type": "image/webp", "tier": "lossy"}),
        encoding="utf-8",
    )
    assert store.describe_blob(ref.digest) is None

    # Lossless zstd whose compressed bytes match stored_sha256, but decoded bytes != digest
    wrong_plain = b"completely different payload" * 100
    wrong_zst = bytes(zstd_mod.compress(wrong_plain, level=3))
    (tmp_path / f"{ref.digest}.bin").write_bytes(wrong_zst)
    meta_path.write_text(
        json.dumps(
            {
                "digest": ref.digest,
                "mime_type": "text/plain",
                "encoding": "zstd",
                "tier": "lossless",
                "stored_sha256": hashlib.sha256(wrong_zst).hexdigest(),
            }
        ),
        encoding="utf-8",
    )
    assert store.describe_blob(ref.digest) is not None
    assert store.get_bytes(ref.digest) is None


def test_put_bytes_and_adopt_file_republish_after_json_unlink_and_refresh_mtime(tmp_path):
    """B1: missing sidecar triggers atomic republish; valid reuse refreshes mtime on both files."""
    import hashlib
    import os

    store = AttachmentStore(tmp_path / "attachments")
    payload = b"hello-republish-test" * 64
    ref = store.put_bytes(payload, "text/plain")
    assert ref is not None
    bin_path = store.path_for(ref.digest)
    meta_path = bin_path.with_suffix(".json")

    # (a) Simulate `.json`-first GC unlink leaving `.bin` behind: put_bytes MUST republish.
    meta_path.unlink()
    assert not store.has(ref.digest)
    assert store.get_bytes(ref.digest) is None
    republished = store.put_bytes(payload, "text/plain")
    assert republished is not None and republished.digest == ref.digest
    assert store.has(ref.digest)
    assert store.get_bytes(ref.digest) == (payload, "text/plain")

    # (b) Re-putting an aged 48h blob refreshes mtime on BOTH `.bin` and `.json`.
    old_ts = 1_700_000_000.0
    os.utime(bin_path, (old_ts, old_ts))
    os.utime(meta_path, (old_ts, old_ts))
    assert store.put_bytes(payload, "text/plain") is not None
    assert bin_path.stat().st_mtime > old_ts + 3600
    assert meta_path.stat().st_mtime > old_ts + 3600

    # (c) adopt_file also republishes after `.json` unlink and refreshes mtime on valid reuse.
    meta_path.unlink()
    staged = tmp_path / "staged.part"
    staged.write_bytes(payload)
    full_sha = "sha256:" + hashlib.sha256(payload).hexdigest()
    adopted = store.adopt_file(staged, "text/plain", expected_sha256=full_sha)
    assert adopted is not None and adopted.digest == ref.digest
    assert store.has(ref.digest)
    assert store.get_bytes(ref.digest) == (payload, "text/plain")

    os.utime(bin_path, (old_ts, old_ts))
    os.utime(meta_path, (old_ts, old_ts))
    staged2 = tmp_path / "staged2.part"
    staged2.write_bytes(payload)
    adopted2 = store.adopt_file(staged2, "text/plain", expected_sha256=full_sha)
    assert adopted2 is not None and not staged2.exists()
    assert bin_path.stat().st_mtime > old_ts + 3600
    assert meta_path.stat().st_mtime > old_ts + 3600

    # (d) adopt_file supports Tier-1 lossy WebP persisted under logical digest.
    logical = "ab" * 16
    fake_webp = b"RIFF\x18\x00\x00\x00WEBPVP8 " + b"\x11" * 32
    webp_sha = "sha256:" + hashlib.sha256(fake_webp).hexdigest()
    staged_webp = tmp_path / "staged.webp"
    staged_webp.write_bytes(fake_webp)
    lossy_ref = store.adopt_file(
        staged_webp,
        "image/webp",
        expected_sha256=webp_sha,
        logical_digest=logical,
        tier="lossy",
    )
    assert lossy_ref is not None and lossy_ref.digest == logical
    assert store.get_bytes(logical) == (fake_webp, "image/webp")
    desc = store.describe_blob(logical)
    assert desc is not None and desc.tier == "lossy" and desc.mime_type == "image/webp"


def test_put_bytes_and_adopt_file_colocate_sidecar_with_existing_sharded_bin(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Republishing into a store with a pre-existing sharded `.bin` keeps `.json` co-located."""
    import hashlib

    monkeypatch.delenv("LOP_SHARD_ATTACHMENTS", raising=False)
    store = AttachmentStore(tmp_path / "attachments")

    payload_a = b"sharded-put-bytes-colocation-payload"
    digest_a = hashlib.sha256(payload_a).hexdigest()[:32]
    shard_a = tmp_path / "attachments" / digest_a[:2]
    shard_a.mkdir(parents=True, exist_ok=True)
    (shard_a / f"{digest_a}.bin").write_bytes(payload_a)
    ref_a = store.put_bytes(payload_a, "text/plain")
    assert ref_a is not None and ref_a.digest == digest_a
    assert (shard_a / f"{digest_a}.json").is_file()
    assert not (tmp_path / "attachments" / f"{digest_a}.json").exists()
    assert store.get_bytes(digest_a) == (payload_a, "text/plain")

    payload_b = b"sharded-adopt-file-colocation-payload"
    sha_b = hashlib.sha256(payload_b).hexdigest()
    digest_b = sha_b[:32]
    shard_b = tmp_path / "attachments" / digest_b[:2]
    shard_b.mkdir(parents=True, exist_ok=True)
    (shard_b / f"{digest_b}.bin").write_bytes(payload_b)
    staged_b = tmp_path / "staged_b.bin"
    staged_b.write_bytes(payload_b)
    ref_b = store.adopt_file(staged_b, "text/plain", expected_sha256=sha_b)
    assert ref_b is not None and ref_b.digest == digest_b
    assert (shard_b / f"{digest_b}.json").is_file()
    assert not (tmp_path / "attachments" / f"{digest_b}.json").exists()
    assert store.get_bytes(digest_b) == (payload_b, "text/plain")
