"""Ask dispatch, durable fold and desktop wire at a synthetic browser-host boundary."""

from __future__ import annotations

import json
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from local_operator.asks import store
from local_operator.asks.browser_handoff import for_owned_tab
from local_operator.asks.queue import AskQueue
from local_operator.browser_bridge.resources import BrowserResource, surface_host
from local_operator.harness.types import BrowserSurface, ToolContext
from local_operator.mobile.projection import ProjectionFold
from local_operator.mobile.types import SessionProjection
from local_operator.session.frontend_state import (
    FrontendSessionState,
    FrontendStateStore,
    FrontendSync,
    sync_wire_payload,
)
from local_operator.tools.builtin import execute_ask

SESSION = "synthetic-ask-owner"
NOW = 1_700_000_000_000
HANDLE = "ui:7:synthetic-capability-7a"
ORIGIN = "https://signin.example.test"
PAGE = (
    "HTTPS://fake-user:fake-password@SignIn.Example.Test:443"
    "/private-path?code=private-query#frag"
)


def _queue(root: Path, session_id: str = SESSION) -> AskQueue:
    return AskQueue(SimpleNamespace(), config_dir=root, session_id=session_id, clock=lambda: NOW)


def _open(browser: BrowserSurface, handle: str, page: str = PAGE) -> None:
    """Seed exactly the private state saved after a successful browser RPC."""
    resource = browser.resource
    resource.initialize()
    resource.remember(handle, host=surface_host(handle) or None)
    resource.note_surface_origin(page)
    browser.surface_id = handle


def _questions(qid: str) -> list[dict[str, Any]]:
    return [
        {
            "id": qid,
            "question": f"Finish the sign-in? ({qid})",
            "options": [{"label": "Done"}, {"label": "Skip"}],
        }
    ]


async def _never_block(_questions: Any) -> None:
    raise AssertionError("this ask must queue, not block")


async def _ask(queue: AskQueue, browser: BrowserSurface, qid: str, *, explicit: bool) -> str:
    context = ToolContext(
        cwd=str(queue.session_dir),
        session_id=SESSION,
        has_ui=True,
        browser=browser,
        ask_user=_never_block,
        enqueue_ask=queue.enqueue,
    )
    args: dict[str, Any] = {"questions": _questions(qid)}
    if explicit:
        args["browser_handoff"] = True
    result = await execute_ask(f"synthetic-{qid}", args, None, None, context)
    assert not result.is_error, result.text
    assert result.details is not None
    return result.details["ask_id"]


def _by_id(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return {row["ask_id"]: row for row in rows}


@pytest.mark.asyncio
async def test_explicit_dispatch_reaches_desktop_attach_and_aggregate_without_tab_secrets(
    tmp_path: Path,
) -> None:
    queue = _queue(tmp_path)
    browser = BrowserSurface(BrowserResource(queue.session_dir, SESSION))
    try:
        _open(browser, HANDLE)
        explicit = await _ask(queue, browser, "explicit", explicit=True)
        implicit = await _ask(queue, browser, "ordinary", explicit=False)
        expected = {"surface": "ui:7", "origin": ORIGIN, "key": sha256(HANDLE.encode()).hexdigest()}
        queued = _by_id(store.read_events(queue.session_dir))
        assert queued[explicit]["browser_handoff"] == expected
        assert queued[explicit]["browser_ref"] == queued[implicit]["browser_ref"] == {
            "surface": "ui:7",
            "origin": f"{ORIGIN}:443",  # The legacy reopen floor is unchanged.
        }
        assert "browser_handoff" not in queued[implicit]
        assert browser.resource.record["surface_url"] == PAGE

        rows = queue.projection()
        state = FrontendStateStore(FrontendSessionState(session_id=SESSION, epoch="synthetic"))
        update = state.mutate(asks=rows, asks_open=2)
        assert update is not None
        delta = _by_id(update.changes["asks"])
        attach = _by_id(
            sync_wire_payload(
                FrontendSync(epoch="synthetic", sequence=update.sequence, snapshot=state.state)
            )["snapshot"]["asks"]
        )
        aggregate_rows = store.session_asks(tmp_path, SESSION, now=NOW, conversation_only=True)
        aggregate = _by_id(store.index_asks(tmp_path, now=NOW))
        assert aggregate[explicit]["session_id"] == SESSION
        assert _by_id(aggregate_rows) == aggregate
        for wire in (delta, attach, aggregate):
            assert wire[explicit]["browser_handoff"] == expected
            assert "browser_handoff" not in wire[implicit]
            assert "browser_ref" not in wire[explicit]
        for exported in (queued, delta, attach, aggregate):
            serialized = json.dumps(exported)
            for private in (
                "synthetic-capability-7a",
                "fake-user",
                "fake-password",
                "private-path",
                "private-query",
                "#frag",
            ):
                assert private not in serialized

        # The existing phone projection receives the redacted aggregate row but
        # has no desktop-browser affordance or extra capability in its own wire.
        phone = SessionProjection(session_id=SESSION, pid=1)
        ProjectionFold(phone).set_asks(aggregate_rows, 2)
        assert phone.asks and {row.ask_id for row in phone.asks} == {explicit, implicit}
        assert all(not hasattr(row, "browser_handoff") for row in phone.asks)

        assert queue.decline(explicit)["ok"]
        settled = _by_id(queue.projection())[explicit]
        assert settled["status"] == store.STATUS_DECLINED
        assert "browser_handoff" not in settled
        indexed_after_decline = _by_id(store.session_asks(tmp_path, SESSION, now=NOW))
        assert "browser_handoff" not in indexed_after_decline[explicit]
    finally:
        queue.dispose()


@pytest.mark.asyncio
async def test_reissued_tab_gets_a_new_key_and_cold_index_expires_it(tmp_path: Path) -> None:
    queue = _queue(tmp_path)
    browser = BrowserSurface(BrowserResource(queue.session_dir, SESSION))
    try:
        handles = (HANDLE, "ui:8:synthetic-capability-8", "ui:7:synthetic-capability-7b")
        ask_ids = []
        for index, handle in enumerate(handles):
            _open(browser, handle)
            ask_ids.append(await _ask(queue, browser, f"tab-{index}", explicit=True))

        rows = _by_id(queue.projection())
        handoffs = [rows[ask_id]["browser_handoff"] for ask_id in ask_ids]
        assert [item["surface"] for item in handoffs] == ["ui:7", "ui:8", "ui:7"]
        expected_keys = [sha256(handle.encode()).hexdigest() for handle in handles]
        assert [item["key"] for item in handoffs] == expected_keys
        assert len({item["key"] for item in handoffs}) == 3

        deadline = rows[ask_ids[0]]["expires_at"]
        # No queue refresh: the cold reader itself has to expire an OPEN index row.
        cold_rows = store.session_asks(tmp_path, SESSION, now=deadline)
        folded = queue.records(deadline)
        for expired in (cold_rows, folded):
            assert set(_by_id(expired)) == set(ask_ids)
            assert all(row["status"] == store.STATUS_TIMED_OUT for row in expired)
            assert all("browser_handoff" not in row for row in expired)
    finally:
        queue.dispose()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("handle", "page", "context"),
    [
        ("bridge:7:synthetic-capability", PAGE, "current"),
        ("cmux:7:synthetic-capability", PAGE, "current"),
        ("ui:7", PAGE, "current"),
        ("ui:0:synthetic-capability", PAGE, "current"),
        ("ui:9007199254740992:synthetic-capability", PAGE, "current"),
        ("ui:7:synthetic-capability:extra", PAGE, "current"),
        (HANDLE, "file://localhost/private-path", "current"),
        (HANDLE, "", "current"),
        (HANDLE, PAGE, "stale"),
        (HANDLE, PAGE, "foreign"),
    ],
)
async def test_explicit_ask_still_queues_without_an_eligible_current_tab(
    tmp_path: Path, handle: str, page: str, context: str
) -> None:
    queue = _queue(tmp_path)
    owner = "synthetic-foreign" if context == "foreign" else SESSION
    browser = BrowserSurface(BrowserResource(tmp_path / "sessions" / owner, owner))
    try:
        _open(browser, handle, page)
        if context == "stale":
            browser.surface_id = "ui:8:synthetic-different-capability"
        ask_id = await _ask(queue, browser, "no-shortcut", explicit=True)
        queued = _by_id(store.read_events(queue.session_dir))[ask_id]
        assert "browser_handoff" not in queued
        assert "browser_handoff" not in _by_id(queue.projection())[ask_id]
        if not page:
            assert "browser_ref" not in queued
    finally:
        queue.dispose()


@pytest.mark.asyncio
async def test_bridge_and_relay_never_carry_the_owners_shortcut(tmp_path: Path) -> None:
    owner = _queue(tmp_path)
    watcher = _queue(tmp_path, "synthetic-watcher")
    browser = BrowserSurface(BrowserResource(owner.session_dir, SESSION))
    try:
        _open(browser, HANDLE)
        explicit = await _ask(owner, browser, "owner", explicit=True)
        relayed = watcher.enqueue_relay(f"{SESSION}/{explicit}")
        assert relayed["ok"], relayed
        row = _by_id(watcher.projection())[relayed["details"]["ask_id"]]
        assert row["relay"]["ask_id"] == explicit and row["questions"]
        assert "browser_handoff" not in row
        indexed = store.session_asks(tmp_path, "synthetic-watcher", now=NOW)[0]
        assert "browser_handoff" not in indexed

        bridge_question = {**_questions("bridge")[0], "question_id": "synthetic-bridge-message-id"}
        ref = browser.resource.handoff_reference(for_canvas=True)
        assert ref["browser_handoff"]
        bridge = owner.enqueue([bridge_question], None, browser_ref=ref)
        assert bridge["ok"], bridge
        bridge_id = bridge["details"]["ask_id"]
        assert "browser_handoff" not in _by_id(store.read_events(owner.session_dir))[bridge_id]
        assert "browser_handoff" not in _by_id(owner.projection())[bridge_id]
    finally:
        owner.dispose()
        watcher.dispose()


@pytest.mark.parametrize(
    ("field", "value", "valid"),
    [
        ("surface", HANDLE, False),
        ("surface", "ui:9007199254740992", False),
        ("surface", "bridge:7", False),
        ("origin", PAGE, False),
        ("origin", f"{ORIGIN}:443", False),
        ("origin", "data:text/plain,private", False),
        ("key", HANDLE, False),
        ("key", "A" * 64, False),
        ("private_full_url", PAGE, True),
        ("private_full_handle", HANDLE, True),
    ],
)
def test_log_and_index_defensively_allowlist_only_valid_handoffs(
    tmp_path: Path, field: str, value: str, valid: bool
) -> None:
    queue = _queue(tmp_path)
    good = {"surface": "ui:7", "origin": ORIGIN, "key": "b" * 64}
    forged = {**good, field: value}
    assert store.append_event(
        queue.session_dir,
        {
            "v": store.EVENT_SCHEMA,
            "kind": store.EVENT_QUEUED,
            "at": NOW,
            "expires_at": NOW + 120_000,
            "ask_id": "a-1",
            "questions": _questions("q"),
            "browser_handoff": forged,
        },
    )
    current = queue.projection()[0]
    # A manipulated/older index does not take the live fold route at all.
    store.write_entry(tmp_path, SESSION, cwd="", asks=[{**current, "browser_handoff": forged}])
    indexed = store.session_asks(tmp_path, SESSION, now=NOW)[0]
    for row in (queue.records()[0], current, indexed):
        if valid:
            assert row["browser_handoff"] == good
        else:
            assert "browser_handoff" not in row


@pytest.mark.parametrize(
    ("page", "origin"),
    [
        ("http://127.0.0.1:3000/signin", "http://127.0.0.1:3000"),
        ("http://[2001:DB8::0001]:80/signin", "http://[2001:db8::1]"),
        ("https://xn--bcher-kva.example/signin", "https://xn--bcher-kva.example"),
    ],
)
def test_browser_origin_preserves_canonical_address_and_custom_port(page: str, origin: str) -> None:
    handle = "ui:9007199254740991:synthetic-capability"
    assert for_owned_tab(handle, page) == {
        "surface": "ui:9007199254740991",
        "origin": origin,
        "key": sha256(handle.encode()).hexdigest(),
    }
