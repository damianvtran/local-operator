"""Tests for 1x pre-encoded SSE serialization across DesktopSessionBridge and DesktopFeed.

Covers Workstream 5c:
- Publishing 1 frame to 10 subscribers on ``DesktopSessionBridge`` invokes ``wire_json``
  exactly once across publish + all 10 ``_sse_data`` emissions (not 11x).
- Publishing 1 frame to 10 subscribers on ``DesktopFeed`` invokes ``wire_json``
  exactly once across publish + all 10 ``_sse_data`` emissions (not 11x).
- ``PreEncodedFrame`` stays 100% dict-compatible and emits byte-identical SSE output.
- ``PreEncodedFrame.without_inline_ui()`` memoizes the stripped SSE variant across
  subscribers (at most 1 extra ``wire_json`` when stripping applies, 0 when it does not).
"""

from __future__ import annotations

import asyncio
import copy
from pathlib import Path
from typing import Any

import pytest

from local_operator.server.routes import desktop_sessions as routes_mod
from local_operator.server.utils import desktop_sessions as bridge_module
from local_operator.server.utils.desktop_feed import DesktopFeed
from local_operator.server.utils.desktop_sessions import (
    DesktopSessionBridge,
    DesktopSessions,
    PreEncodedFrame,
)
from local_operator.session import row_clip


@pytest.mark.asyncio
async def test_bridge_publish_fans_out_to_ten_subscribers_with_single_wire_json_call(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """10 subscribers on DesktopSessionBridge share 1 wire_json call per published frame."""
    real_wire_json = row_clip.wire_json
    calls = 0

    def spy_wire_json(value: Any) -> str:
        nonlocal calls
        calls += 1
        return real_wire_json(value)

    monkeypatch.setattr(row_clip, "wire_json", spy_wire_json)
    monkeypatch.setattr(routes_mod, "wire_json", spy_wire_json)

    bridge = DesktopSessionBridge(tmp_path, "a" * 12, str(tmp_path))
    subs = [bridge.subscribe() for _ in range(10)]
    payload = {"type": "text_delta", "delta": "hello — unicode ✓", "count": 42}

    bridge.publish("event", payload)

    emitted: list[str] = []
    for sub in subs:
        item = sub.queue.get_nowait()
        assert item is not None
        frame, _size = item
        assert isinstance(frame, PreEncodedFrame)
        assert isinstance(frame, dict)
        assert frame["type"] == "event"
        emitted.append(routes_mod._sse_data(frame))

    assert calls == 1
    expected_plain = {
        "session_id": bridge.session_id,
        "epoch": bridge.epoch,
        "seq": 1,
        "type": "event",
        "payload": payload,
    }
    expected_sse = "data: " + real_wire_json(expected_plain) + "\n\n"
    assert emitted == [expected_sse] * 10
    assert emitted[0].encode("utf-8") == expected_sse.encode("utf-8")


@pytest.mark.asyncio
async def test_feed_publish_fans_out_to_ten_subscribers_with_single_wire_json_call(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """10 subscribers on DesktopFeed share 1 wire_json serialization per published frame."""
    real_wire_json = row_clip.wire_json
    calls = 0

    def spy_wire_json(value: Any) -> str:
        nonlocal calls
        calls += 1
        return real_wire_json(value)

    monkeypatch.setattr(row_clip, "wire_json", spy_wire_json)
    monkeypatch.setattr(routes_mod, "wire_json", spy_wire_json)

    feed = DesktopFeed(tmp_path)
    try:
        subs = [feed.subscribe() for _ in range(10)]
        payload = {"session_id": "b" * 12, "code": "running", "note": "café"}
        feed._publish("status", payload)

        emitted: list[str] = []
        for sub in subs:
            frame = sub.queue.get_nowait()
            assert frame is not None
            assert isinstance(frame, PreEncodedFrame)
            assert isinstance(frame, dict)
            assert frame["type"] == "status"
            emitted.append(routes_mod._sse_data(frame))

        assert calls == 1
        expected_plain = {
            "epoch": feed.epoch,
            "seq": 1,
            "type": "status",
            "payload": payload,
        }
        expected_sse = "data: " + real_wire_json(expected_plain) + "\n\n"
        assert emitted == [expected_sse] * 10
    finally:
        await feed.close()


def test_pre_encoded_frame_dict_compatibility_and_without_inline_ui_memoization(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """PreEncodedFrame stays dict-compatible and caches its stripped without_inline_ui variant."""
    real_wire_json = row_clip.wire_json
    calls = 0

    def spy_wire_json(value: Any) -> str:
        nonlocal calls
        calls += 1
        return real_wire_json(value)

    monkeypatch.setattr(row_clip, "wire_json", spy_wire_json)
    monkeypatch.setattr(routes_mod, "wire_json", spy_wire_json)

    # Frame WITHOUT inline_ui: without_inline_ui() returns self with 0 extra serializations.
    plain_raw = {
        "session_id": "c" * 12,
        "epoch": "e1",
        "seq": 1,
        "type": "event",
        "payload": {"type": "text_delta", "delta": "Ω"},
    }
    plain_frame = PreEncodedFrame(plain_raw)
    assert calls == 1
    assert plain_frame == plain_raw
    assert plain_frame.byte_len == len(plain_frame.encoded_json.encode("utf-8"))
    assert type(copy.copy(plain_frame)) is dict
    assert type(copy.deepcopy(plain_frame)) is dict

    for _ in range(10):
        filtered = plain_frame.without_inline_ui()
        assert filtered is plain_frame
        assert routes_mod._sse_data(filtered) == "data: " + real_wire_json(plain_raw) + "\n\n"
    assert calls == 1

    # Frame WITH inline_ui: stripped variant is serialized ONCE across 10 non-inline-ui readers.
    calls = 0
    ui_raw = {
        "session_id": "c" * 12,
        "epoch": "e1",
        "seq": 2,
        "type": "event",
        "payload": {
            "type": "message_end",
            "text": "done",
            "inline_ui": {"widget_id": "w1", "kind": "card"},
        },
    }
    ui_frame = PreEncodedFrame(ui_raw)
    assert calls == 1

    stripped_chunks = [routes_mod._sse_data(ui_frame.without_inline_ui()) for _ in range(10)]
    assert calls == 2  # 1 for original + 1 memoized stripped variant, NOT 11
    assert len(set(stripped_chunks)) == 1
    assert "inline_ui" not in stripped_chunks[0]
    assert '"text":"done"' in stripped_chunks[0]


def _provider_event_payload() -> dict[str, Any]:
    return {
        "type": "message_end",
        "text": "Open Settings → Integrations to log in.",
        "inline_ui": {
            "version": 1,
            "messages": {
                "mixed": {
                    "version": 1,
                    "text": "Open Settings → Integrations to log in.",
                    "widgets": [
                        {
                            "offset": 0,
                            "payload": {
                                "type": "provider-login",
                                "target": {"kind": "mcp_plugin", "id": "notion"},
                            },
                        },
                        {
                            "offset": 5,
                            "payload": {"type": "bar", "title": "Counts", "data": [["A", 1]]},
                        },
                    ],
                },
                "provider-only": {
                    "version": 1,
                    "text": "Open Settings → Integrations to log in.",
                    "widgets": [
                        {
                            "offset": 0,
                            "payload": {
                                "type": "provider-login",
                                "target": {"kind": "mcp_plugin", "id": "notion"},
                            },
                        }
                    ],
                },
            },
        },
    }


def test_provider_frame_variant_has_independent_encoding_and_cache() -> None:
    raw = {
        "session_id": "c" * 12,
        "epoch": "e1",
        "seq": 1,
        "type": "event",
        "payload": _provider_event_payload(),
    }
    frame = PreEncodedFrame(raw)
    capable = frame.with_provider_login(True)
    old = frame.with_provider_login(False)
    assert capable is frame
    assert frame.with_provider_login(True) is capable
    assert old is not frame
    assert frame.with_provider_login(False) is old
    assert old.encoded_json != frame.encoded_json
    assert old.byte_len == len(old.encoded_json)
    assert old.sse_chunk == "data: " + old.encoded_json + "\n\n"
    assert routes_mod._sse_data(old) == old.sse_chunk
    assert "provider-login" not in old.encoded_json
    assert '"bar"' in old.encoded_json
    messages = old["payload"]["inline_ui"]["messages"]
    assert messages["provider-only"] is None
    assert messages["mixed"]["widgets"][0]["offset"] == 5
    assert raw["payload"]["inline_ui"]["messages"]["mixed"]["widgets"][0]["offset"] == 0


def _forbid_auth_store(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fail loudly if provider framing ever opens the credential store."""
    from local_operator.providers import auth_store

    def forbidden_auth(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("replay/admission attempted to open the auth store")

    monkeypatch.setattr(auth_store, "shared_auth_store", forbidden_auth)


@pytest.mark.asyncio
async def test_subscription_admission_charges_each_viewer_its_own_variant(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _forbid_auth_store(monkeypatch)
    bridge = DesktopSessionBridge(tmp_path, "a" * 12, str(tmp_path))
    old = bridge.subscribe(inline_ui=True, inline_ui_provider_login=False)
    capable = bridge.subscribe(inline_ui=True, inline_ui_provider_login=True)
    try:
        bridge.publish("event", {**_provider_event_payload(), "type": "provider_fixture"})
        old_item = old.queue.get_nowait()
        capable_item = capable.queue.get_nowait()
        assert old_item is not None and capable_item is not None
        old_live, old_size = old_item
        capable_live, capable_size = capable_item
        assert isinstance(old_live, PreEncodedFrame)
        assert isinstance(capable_live, PreEncodedFrame)
        assert old_size == old_live.byte_len
        assert capable_size == capable_live.byte_len
        assert old_size < capable_size
        # Replay retention is charged to the BASE form, so optional provider
        # bytes can never evict a sibling frame an old viewer could replay.
        assert bridge.replay_bytes == old_size
        assert "provider-login" not in old_live.encoded_json
        assert "provider-login" in capable_live.encoded_json
    finally:
        await bridge.close()


@pytest.fixture
def _fresh_snapshot_pool() -> Any:
    """A private snapshot pool joined at teardown (the resync tests' fixture).

    ``events`` always cuts a snapshot on the process-wide pool; without the join
    its worker thread outlives the test and the thread-leak reporter flags it.
    """
    bridge_module.shutdown_snapshot_pool(wait=True)
    yield
    bridge_module.shutdown_snapshot_pool(wait=True)


@pytest.fixture
def _quiescent_attention(monkeypatch: pytest.MonkeyPatch) -> None:
    """Isolate attention producers; only the replayed frame's variant is under test."""

    async def idle_poll(_bridge: bridge_module.DesktopSessionBridge) -> None:
        return

    def settled_refresh(
        bridge: bridge_module.DesktopSessionBridge,
    ) -> asyncio.Future[dict[str, Any]]:
        settled = asyncio.get_running_loop().create_future()
        settled.set_result(bridge.attention)
        return settled

    monkeypatch.setattr(bridge_module.DesktopSessionBridge, "_poll_attention", idle_poll)
    monkeypatch.setattr(
        bridge_module.DesktopSessionBridge, "_shared_attention_refresh", settled_refresh
    )


@pytest.mark.asyncio
async def test_replay_serves_each_viewer_its_own_variant(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    _fresh_snapshot_pool: None,
    _quiescent_attention: None,
) -> None:
    # ``events`` begins with ``open``, then the replayed frames, then a snapshot
    # cut from the bridge's remote, so a bare bridge cannot drive it: use a real
    # pooled bridge exactly as the stream-resync tests do.
    pool = DesktopSessions(tmp_path)
    sid = await pool.create(str(tmp_path))
    async with pool.session(sid) as bridge:
        # Installed after creation: only provider framing is being asserted
        # auth-free, not unrelated session construction.
        _forbid_auth_store(monkeypatch)
        epoch = bridge.epoch
        resume_after = bridge.sequence
        old = bridge.subscribe(inline_ui=True, inline_ui_provider_login=False)
        capable = bridge.subscribe(inline_ui=True, inline_ui_provider_login=True)
        bridge.publish("event", {**_provider_event_payload(), "type": "provider_fixture"})

        for sub, expected in ((old, False), (capable, True)):
            stream = bridge.events(sub, epoch=epoch, after_seq=resume_after, inline_ui=True)
            opened = await asyncio.wait_for(anext(stream), timeout=5)
            assert opened["type"] == "open"
            assert opened["payload"]["gap"] is False
            replayed = await asyncio.wait_for(anext(stream), timeout=5)
            assert isinstance(replayed, PreEncodedFrame)
            assert replayed["type"] == "event"
            assert replayed["payload"]["type"] == "provider_fixture"
            assert ("provider-login" in replayed.encoded_json) is expected
            assert replayed.byte_len == len(replayed.encoded_json)
            # The sibling the old viewer keeps is replayed for both, at the
            # offset the shared source carried.
            assert '"bar"' in replayed.encoded_json
            await stream.aclose()
