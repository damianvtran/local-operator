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
async def test_live_only_publish_with_no_subscribers_does_not_serialize(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A live-only frame nobody can observe is not encoded; replay still is."""
    real_wire_json = row_clip.wire_json
    calls = 0

    def spy_wire_json(value: Any) -> str:
        nonlocal calls
        calls += 1
        return real_wire_json(value)

    monkeypatch.setattr(row_clip, "wire_json", spy_wire_json)
    bridge = DesktopSessionBridge(tmp_path, "b" * 12, str(tmp_path))

    bridge.publish("notification", {"type": "notification", "body": "unheard"}, replay=False)
    assert calls == 0
    assert bridge.sequence == 1
    assert not bridge.replay

    sub = bridge.subscribe()
    bridge.publish("notification", {"type": "notification", "body": "heard"}, replay=False)
    assert calls == 1
    assert bridge.sequence == 2
    item = sub.queue.get_nowait()
    assert item is not None
    queued, _size = item
    assert queued["payload"]["body"] == "heard"

    replay_bridge = DesktopSessionBridge(tmp_path, "d" * 12, str(tmp_path))
    replay_bridge.publish("event", {"type": "text_delta", "delta": "kept"})
    assert calls == 2
    assert replay_bridge.replay


def test_pre_encoded_frame_derives_encoded_json_without_a_second_retained_copy() -> None:
    raw = {
        "session_id": "c" * 12,
        "epoch": "e1",
        "seq": 1,
        "type": "event",
        "payload": {"type": "text_delta", "delta": "Ω"},
    }
    frame = PreEncodedFrame(raw)
    assert frame.encoded_json == row_clip.wire_json(raw)
    assert frame.sse_chunk == "data: " + frame.encoded_json + "\n\n"
    assert "encoded_json" not in PreEncodedFrame.__slots__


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


@pytest.mark.asyncio
async def test_bridge_history_delta_projects_provider_login_only_for_capable_owner_and_subscribers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Bridge-local HistoryDeltaEvent obeys both owner and per-subscriber capability."""
    from types import SimpleNamespace
    from typing import cast

    from local_operator.harness.types import HistoryDeltaEvent, Message

    _forbid_auth_store(monkeypatch)
    card = '```lop-ui\n{"type":"provider-login","target":{"kind":"mcp_plugin","id":"notion"}}\n```'
    bar = '```lop-ui\n{"type":"bar","title":"Counts","data":[["A",1]]}\n```'
    source = f"Sign in first.\n\n{card}\nThen continue.\n\n{bar}\nDone."

    bridge = DesktopSessionBridge(tmp_path, "b" * 12, str(tmp_path))
    try:
        capable = bridge.subscribe(
            inline_ui=True,
            inline_ui_provider_login=False,
            inline_ui_provider_login_requested=True,
        )
        base = bridge.subscribe(
            inline_ui=True,
            inline_ui_provider_login=False,
            inline_ui_provider_login_requested=False,
        )
        legacy = bridge.subscribe(
            inline_ui=False,
            inline_ui_provider_login=False,
            inline_ui_provider_login_requested=False,
        )

        # Capable owner: capable subscriber receives provider-login + bar; base gets bar only;
        # legacy gets no inline_ui.
        bridge.remote = cast(Any, SimpleNamespace(inline_ui_provider_login_capable=True))
        msg_capable = Message.assistant(source)
        msg_capable._inline_ui_source_version = 1
        bridge._event(HistoryDeltaEvent(messages=[msg_capable]))

        cap_frame, _ = capable.queue.get_nowait() or (None, 0)
        base_frame, _ = base.queue.get_nowait() or (None, 0)
        leg_frame, _ = legacy.queue.get_nowait() or (None, 0)
        assert isinstance(cap_frame, PreEncodedFrame)
        assert isinstance(base_frame, PreEncodedFrame)
        assert isinstance(leg_frame, PreEncodedFrame)
        assert "provider-login" in cap_frame.encoded_json and '"bar"' in cap_frame.encoded_json
        assert (
            "provider-login" not in base_frame.encoded_json and '"bar"' in base_frame.encoded_json
        )
        assert "inline_ui" not in leg_frame.encoded_json

        # Uncapable owner: even a requesting subscriber receives NO provider-login card.
        bridge.remote = cast(Any, SimpleNamespace(inline_ui_provider_login_capable=False))
        msg_uncapable = Message.assistant(source)
        msg_uncapable._inline_ui_source_version = 1
        bridge._event(HistoryDeltaEvent(messages=[msg_uncapable]))

        cap_down, _ = capable.queue.get_nowait() or (None, 0)
        base_down, _ = base.queue.get_nowait() or (None, 0)
        assert isinstance(cap_down, PreEncodedFrame)
        assert isinstance(base_down, PreEncodedFrame)
        assert "provider-login" not in cap_down.encoded_json and '"bar"' in cap_down.encoded_json
        assert "provider-login" not in base_down.encoded_json and '"bar"' in base_down.encoded_json
    finally:
        bridge.remote = None
        await bridge.close()


@pytest.mark.asyncio
async def test_sse_subscription_upgrades_cold_to_warm_and_downgrades_on_owner_loss(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    _fresh_snapshot_pool: None,
    _quiescent_attention: None,
) -> None:
    """An open SSE subscription upgrades on cold->warm attach and revokes on owner downgrade."""
    from types import SimpleNamespace
    from typing import cast

    pool = DesktopSessions(tmp_path)
    sid = await pool.create(str(tmp_path))
    async with pool.session(sid) as bridge:
        _forbid_auth_store(monkeypatch)
        # Start cold/uncapable (route-style subscription: requested=True, initial flag=False).
        original_remote = bridge.remote
        bridge.remote = None
        sub_req = bridge.subscribe(
            inline_ui=True,
            inline_ui_provider_login=False,
            inline_ui_provider_login_requested=True,
        )
        sub_base = bridge.subscribe(
            inline_ui=True,
            inline_ui_provider_login=False,
            inline_ui_provider_login_requested=False,
        )
        try:
            # 1. Cold state: neither publish nor publish_to_subscription emits provider-login.
            assert bridge._sub_provider_login_capable(sub_req) is False
            bridge.publish("event", {**_provider_event_payload(), "type": "cold_event"})
            bridge.publish_to_subscription(
                "event",
                {**_provider_event_payload(), "type": "cold_private"},
                subscription_id=sub_req.id,
            )
            cold_pub = sub_req.queue.get_nowait()
            cold_priv = sub_req.queue.get_nowait()
            assert cold_pub is not None and cold_priv is not None
            assert "provider-login" not in cast(PreEncodedFrame, cold_pub[0]).encoded_json
            assert "provider-login" not in cast(PreEncodedFrame, cold_priv[0]).encoded_json
            sub_base.queue.get_nowait()

            # 2. Cold-to-warm upgrade on the SAME subscription (no re-subscribe).
            bridge.remote = cast(Any, SimpleNamespace(inline_ui_provider_login_capable=True))
            assert bridge._sub_provider_login_capable(sub_req) is True
            assert bridge._sub_provider_login_capable(sub_base) is False
            bridge.publish("event", {**_provider_event_payload(), "type": "warm_event"})
            bridge.publish_to_subscription(
                "event",
                {**_provider_event_payload(), "type": "warm_private"},
                subscription_id=sub_req.id,
            )
            warm_pub = sub_req.queue.get_nowait()
            warm_priv = sub_req.queue.get_nowait()
            warm_base = sub_base.queue.get_nowait()
            assert warm_pub is not None and warm_priv is not None and warm_base is not None
            assert "provider-login" in cast(PreEncodedFrame, warm_pub[0]).encoded_json
            assert "provider-login" in cast(PreEncodedFrame, warm_priv[0]).encoded_json
            assert "provider-login" not in cast(PreEncodedFrame, warm_base[0]).encoded_json

            # 3. Capable-to-uncapable downgrade on an ALREADY-OPEN events() stream, including
            # a frame already queued right before downgrade AND a frame published after downgrade.
            bridge.remote = original_remote
            monkeypatch.setattr(
                bridge_module.DesktopSessionBridge,
                "inline_ui_provider_login_capable",
                property(lambda _self: True),
            )
            stream = bridge.events(
                sub_req, epoch=bridge.epoch, after_seq=bridge.sequence, inline_ui=True
            )
            assert (await asyncio.wait_for(anext(stream), timeout=5))["type"] == "open"
            assert (await asyncio.wait_for(anext(stream), timeout=5))["type"] == "snapshot"

            # Publish while capable -> live stream delivers provider-login.
            bridge.publish("event", {**_provider_event_payload(), "type": "live_capable"})
            cap_live = await asyncio.wait_for(anext(stream), timeout=5)
            assert isinstance(cap_live, PreEncodedFrame)
            assert "provider-login" in cap_live.encoded_json

            # Queue one frame while capable, then downgrade owner BEFORE draining,
            # then publish another.
            bridge.publish(
                "event", {**_provider_event_payload(), "type": "queued_before_downgrade"}
            )
            monkeypatch.setattr(
                bridge_module.DesktopSessionBridge,
                "inline_ui_provider_login_capable",
                property(lambda _self: False),
            )
            assert bridge._sub_provider_login_capable(sub_req) is False
            bridge.publish(
                "event", {**_provider_event_payload(), "type": "published_after_downgrade"}
            )
            bridge.publish_to_subscription(
                "event",
                {**_provider_event_payload(), "type": "private_after_downgrade"},
                subscription_id=sub_req.id,
            )

            for expected_type in (
                "queued_before_downgrade",
                "published_after_downgrade",
                "private_after_downgrade",
            ):
                ev = await asyncio.wait_for(anext(stream), timeout=5)
                assert isinstance(ev, PreEncodedFrame)
                assert ev["payload"]["type"] == expected_type
                assert "provider-login" not in ev.encoded_json
                assert '"bar"' in ev.encoded_json
            await stream.aclose()
        finally:
            bridge.remote = original_remote
