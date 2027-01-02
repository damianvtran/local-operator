"""Ask dispatch, durable fold and desktop wire at a synthetic browser-host boundary."""

from __future__ import annotations

import json
import os
import threading
from collections.abc import AsyncIterator, Iterator
from hashlib import sha256
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import pytest_asyncio

from local_operator.asks import store
from local_operator.asks.browser_handoff import for_owned_tab
from local_operator.asks.queue import AskQueue
from local_operator.browser_bridge import resources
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
from local_operator.tools.builtin import (
    execute_ask,
    execute_ask_withdraw,
    execute_browser,
)
from local_operator.ui_console import state as ui_state

SESSION = "synthetic-ask-owner"
NOW = 1_700_000_000_000
HANDLE = "ui:7:synthetic-capability-7a"
ORIGIN = "https://signin.example.test"
PAGE = (
    "HTTPS://fake-user:fake-password@SignIn.Example.Test:443"
    "/private-path?code=private-query#frag"
)


class _LoopbackUi:
    """The desktop owner fence and `tabs` contract at the real client's HTTP boundary."""

    def __init__(self) -> None:
        self.handle = HANDLE
        self.url = PAGE
        self.live = False
        self.identity: dict[str, Any] = {}
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self.refusal = ""
        self.listing: dict[str, Any] | None = None

    def reply(self, method: str, params: dict[str, Any]) -> dict[str, Any]:
        self.calls.append((method, params))
        if method == "console_list":
            assert params == {"session_id": SESSION}
            return self.listing or {"surfaces": []}
        if method == "owner_recover":
            return {"ownership_version": 1, "state": "closed"}
        if method == "open":
            assert params["requester"] == f"session:{SESSION}"
            self.identity = {
                key: params[key]
                for key in ("requester", "owner_proof", "owner_generation", "allocation_id")
            }
            assert all(self.identity.values())
            self.live = True
            return {"tab": self.handle, "url": self.url, "title": "Synthetic sign-in"}
        assert self.identity and all(params.get(k) == v for k, v in self.identity.items())
        if method == "tabs":
            assert params["tab"] == self.handle  # exact, not just the public tab ID
            if self.listing is not None:
                return self.listing
            return {
                "tabs": (
                    [{"tab": self.handle, "owner": "agent", "url": self.url}] if self.live else []
                )
            }
        if method == "owner_retain":
            return {"state": "retained"}
        if method == "owner_release":
            return {"state": "released"}
        if method == "close":
            self.live = False
            return {"closed": self.handle}
        raise AssertionError(f"unexpected browser RPC: {method}")


@pytest.fixture
def ui_host(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[_LoopbackUi]:
    host = _LoopbackUi()
    key = "synthetic-loopback-ui-key-for-test"

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            assert self.path == "/rpc" and self.headers["X-Bridge-Key"] == key
            request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            method, params = request["method"], request["params"]
            result = host.reply(method, params)
            if method == "tabs" and host.refusal:
                reply = {
                    "ok": False,
                    "error": {"code": host.refusal, "message": f"refused: {host.url}"},
                }
            else:
                reply = {"ok": True, "result": result}
            body = json.dumps({"id": request["id"], **reply}).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *_args: Any) -> None:
            pass

    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        ui_state.publish(
            ui_state.ConsoleHostState(
                console=True, pid=os.getpid(), port=server.server_port, session_key=key, proto=1
            ),
            tmp_path,
        )
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            yield host
        finally:
            server.shutdown()
            thread.join()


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


def _context(
    queue: AskQueue, browser: BrowserSurface, *, confinement_root: str | None = None
) -> ToolContext:
    return ToolContext(
        cwd=str(queue.session_dir),
        session_id=SESSION,
        has_ui=True,
        browser=browser,
        confinement_root=confinement_root,
        ask_user=_never_block,
        enqueue_ask=queue.enqueue,
        withdraw_ask=queue.withdraw,
    )


async def _browser(queue: AskQueue, browser: BrowserSurface, action: str, **args: Any) -> None:
    result = await execute_browser(
        f"synthetic-browser-{action}",
        {"action": action, **args},
        None,
        None,
        _context(queue, browser),
    )
    assert not result.is_error, result.content


async def _ask(
    queue: AskQueue,
    browser: BrowserSurface,
    qid: str,
    *,
    explicit: bool,
    confinement_root: str | None = None,
    held: bool | None = None,
    unverified: bool = False,
    receipt_contains: str = "",
) -> str:
    context = _context(queue, browser, confinement_root=confinement_root)
    args: dict[str, Any] = {"questions": _questions(qid)}
    if explicit:
        args["browser_handoff"] = True
    result = await execute_ask(f"synthetic-{qid}", args, None, None, context)
    assert not result.is_error, result.text
    assert result.details is not None
    if held is not None:
        assert bool(result.details.get("browser_handoff")) is held, result.text
        if held and not unverified:
            assert "Browser handoff held in the desktop Browser Canvas" in result.text
        elif not held:
            assert "NOT held" in result.text
        assert "private-query" not in result.text and HANDLE not in result.text
    if unverified:
        assert "Browser handoff intent recorded locally" in result.text
        assert "did not verify a live tab" in result.text
        assert "browser 'tabs' or 'snapshot'" in result.text
        assert "Browser handoff held" not in result.text
    assert receipt_contains in result.text
    return result.details["ask_id"]


def _by_id(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return {row["ask_id"]: row for row in rows}


@pytest.mark.asyncio
async def test_explicit_dispatch_reaches_desktop_attach_and_aggregate_without_tab_secrets(
    tmp_path: Path, ui_host: _LoopbackUi
) -> None:
    queue = _queue(tmp_path)
    browser = BrowserSurface(BrowserResource(queue.session_dir, SESSION))
    try:
        await _browser(queue, browser, "open", url=ORIGIN, backend="ui")
        ui_host.calls.clear()
        explicit = await _ask(queue, browser, "explicit", explicit=True, held=True)
        implicit = await _ask(queue, browser, "ordinary", explicit=False)
        assert [method for method, _ in ui_host.calls] == ["tabs"]
        assert "url" not in ui_host.calls[0][1]
        expected = {"surface": "ui:7", "origin": ORIGIN, "key": sha256(HANDLE.encode()).hexdigest()}
        queued = _by_id(store.read_events(queue.session_dir))
        assert queued[explicit]["browser_handoff"] == expected
        assert (
            queued[explicit]["browser_ref"]
            == queued[implicit]["browser_ref"]
            == {
                "surface": "ui:7",
                "origin": f"{ORIGIN}:443",  # The legacy reopen floor is unchanged.
            }
        )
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
async def test_reissued_tab_gets_a_new_key_and_cold_index_expires_it(
    tmp_path: Path, ui_host: _LoopbackUi
) -> None:
    queue = _queue(tmp_path)
    browser = BrowserSurface(BrowserResource(queue.session_dir, SESSION))
    try:
        handles = (HANDLE, "ui:8:synthetic-capability-8", "ui:7:synthetic-capability-7b")
        ask_ids = []
        for index, handle in enumerate(handles):
            if browser.surface_id:
                await _browser(queue, browser, "close")
            ui_host.handle = handle
            await _browser(queue, browser, "open", url=ORIGIN, backend="ui")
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


_OwnedUi = tuple[AskQueue, BrowserSurface, _LoopbackUi]


@pytest_asyncio.fixture
async def owned_ui(tmp_path: Path, ui_host: _LoopbackUi) -> AsyncIterator[_OwnedUi]:
    queue = _queue(tmp_path)
    browser = BrowserSurface(BrowserResource(queue.session_dir, SESSION))
    try:
        await _browser(queue, browser, "open", url=ORIGIN, backend="ui")
        ui_host.calls.clear()
        yield queue, browser, ui_host
    finally:
        queue.dispose()


@pytest.mark.asyncio
async def test_closed_browser_tab_does_not_advertise_the_cached_handoff(owned_ui: _OwnedUi) -> None:
    queue, browser, host = owned_ui
    # The operator closes it, leaving both Core's handle and URL unchanged.
    host.live = False
    ask_id = await _ask(
        queue, browser, "closed", explicit=True, held=False, receipt_contains="'recover' or 'open'"
    )
    assert resources.ASK_HANDOFFS_FIELD not in browser.resource.record
    event = _by_id(store.read_events(queue.session_dir))[ask_id]
    assert "browser_handoff" not in event
    assert "browser_handoff" not in _by_id(queue.projection())[ask_id]
    assert event["browser_ref"] == {"surface": "ui:7", "origin": f"{ORIGIN}:443"}
    assert browser.surface_id == HANDLE and browser.resource.record["surface_url"] == PAGE
    assert [method for method, _ in host.calls] == ["tabs"]
    assert not host.live  # no automatic open, recovery or navigation
    await _browser(queue, browser, "close")
    assert [method for method, _ in host.calls] == ["tabs", "close"]


@pytest.mark.asyncio
@pytest.mark.parametrize("code", ["owner_refused", "tab_closed"])
async def test_desktop_ownership_refusal_never_binds_a_hold(owned_ui: _OwnedUi, code: str) -> None:
    queue, browser, host = owned_ui
    host.refusal = code
    ask_id = await _ask(
        queue, browser, code, explicit=True, held=False, receipt_contains="'recover' or 'open'"
    )
    assert "browser_handoff" not in _by_id(queue.projection())[ask_id]
    assert resources.ASK_HANDOFFS_FIELD not in browser.resource.record
    assert [method for method, _ in host.calls] == ["tabs"]


@pytest.mark.asyncio
async def test_unknown_desktop_probe_does_not_undo_a_local_hold(
    owned_ui: _OwnedUi, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(resources, "_now_ms", lambda: NOW)
    queue, browser, host = owned_ui
    host.refusal = "internal"  # A transient or older host may not supply the shortcut.
    ask_id = await _ask(queue, browser, "unverified", explicit=True, held=True, unverified=True)
    assert "browser_handoff" not in _by_id(queue.projection())[ask_id]
    assert browser.resource.record[resources.ASK_HANDOFFS_FIELD][0]["ask_id"] == ask_id
    browser.resource.ownership = None  # Unknown, not proven to be a legacy host.
    host.calls.clear()
    refusal = await execute_browser(
        "synthetic-cleanup", {"action": "close"}, None, None, _context(queue, browser)
    )
    assert refusal.is_error and "pending browser handoff" in refusal.text
    assert host.calls == [] and host.live and browser.surface_id == HANDLE


@pytest.mark.asyncio
async def test_desktop_owner_close_is_refused_but_manual_removal_reconciles(
    owned_ui: _OwnedUi, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(resources, "_now_ms", lambda: NOW)
    queue, browser, host = owned_ui
    await _ask(queue, browser, "sign-in", explicit=True, held=True)
    host.calls.clear()
    refusal = await execute_browser(
        "synthetic-cleanup", {"action": "close"}, None, None, _context(queue, browser)
    )
    assert refusal.is_error and "pending browser handoff" in refusal.text
    assert host.calls == [] and host.live and browser.surface_id == HANDLE
    # Model a manual close, then reconcile the underlying ownership record
    # without asking the browser tool's separate reopen floor for a new tab.
    host.live = False
    async with browser.resource.lock:
        recovered = await browser.resource.recover()
    assert recovered.get("state") == "closed" and not recovered.get("tab")
    assert not browser.resource.record["surface_id"] and not host.live
    assert [method for method, _ in host.calls] == ["owner_recover"]
    assert resources.ASK_HANDOFFS_FIELD not in browser.resource.record


@pytest.mark.asyncio
@pytest.mark.parametrize("settle", ["deadline", "withdraw"])
async def test_close_waits_for_its_own_ask_when_journal_is_incomplete(
    owned_ui: _OwnedUi, monkeypatch: pytest.MonkeyPatch, settle: str
) -> None:
    monkeypatch.setattr(resources, "_now_ms", lambda: NOW)
    queue, browser, host = owned_ui
    other = await _ask(queue, browser, "unrelated", explicit=False)
    assert queue.decline(other)["ok"]
    ask_id = await _ask(queue, browser, "sign-in", explicit=True, held=True)
    deadline = browser.resource.record[resources.ASK_HANDOFFS_FIELD][0]["expires_at"]
    log = store.asks_log_path(queue.session_dir)
    saved = log.read_bytes()
    prefix, bound = saved.rstrip(b"\n").rsplit(b"\n", 1)
    assert json.loads(bound)["ask_id"] == ask_id and bound.endswith(b"}")
    host.calls.clear()
    context = _context(queue, browser)
    for content in (prefix + b"\n" + bound[:-1], prefix + b"\n"):
        # The required row is torn, then absent. An unrelated settled Ask
        # is still readable in both cases, but it cannot let this tab close.
        log.write_bytes(content)
        rows = _by_id(store.fold(store.read_events(queue.session_dir, strict=True), NOW))
        assert rows[other]["status"] == store.STATUS_DECLINED and ask_id not in rows
        refused = await execute_browser(
            "synthetic-early-close", {"action": "close"}, None, None, context
        )
        assert refused.is_error and "pending browser handoff" in refused.text
        assert "withdraw the Ask with 'ask_withdraw' first" in refused.text
        assert host.calls == [] and host.live and browser.surface_id == HANDLE

    if settle == "deadline":
        log.write_bytes(prefix + b"\n" + bound[:-1])
        monkeypatch.setattr(resources, "_now_ms", lambda: deadline)
    else:
        log.write_bytes(saved)
        withdrawn = await execute_ask_withdraw(
            "synthetic-withdraw", {"ask_id": ask_id, "reason": "moot"}, None, None, context
        )
        assert not withdrawn.is_error, withdrawn.text
        assert _by_id(queue.projection())[ask_id]["status"] == store.STATUS_WITHDRAWN
    await _browser(queue, browser, "close")
    assert [method for method, _ in host.calls] == ["close"] and not host.live
    assert resources.ASK_HANDOFFS_FIELD not in browser.resource.record


@pytest.mark.asyncio
async def test_autonomous_origin_change_updates_only_the_explicit_hint(owned_ui: _OwnedUi) -> None:
    queue, browser, host = owned_ui
    # Model a completed redirect in the host, without a browser tool action.
    host.url = "https://payment.example.test/private-payment?flow=not-for-wire"
    ask_id = await _ask(
        queue,
        browser,
        "redirect",
        explicit=True,
        held=False,
        receipt_contains="fresh browser snapshot",
    )
    assert resources.ASK_HANDOFFS_FIELD not in browser.resource.record
    event = _by_id(store.read_events(queue.session_dir))[ask_id]
    hint = {
        "surface": "ui:7",
        "origin": "https://payment.example.test",
        "key": sha256(HANDLE.encode()).hexdigest(),
    }
    assert event["browser_handoff"] == hint
    assert _by_id(queue.projection())[ask_id]["browser_handoff"] == hint
    assert event["browser_ref"] == {"surface": "ui:7", "origin": f"{ORIGIN}:443"}
    assert "consent" not in event
    assert browser.resource.record["surface_url"] == PAGE
    assert browser.resource.record["handoff_refs"][-1]["url"] == PAGE
    assert "not-for-wire" not in json.dumps(event)
    assert [method for method, _ in host.calls] == ["tabs"]
    assert "url" not in host.calls[0][1]


@pytest.mark.asyncio
async def test_verified_origin_can_hold_without_a_public_shortcut(owned_ui: _OwnedUi) -> None:
    queue, browser, host = owned_ui
    host.url = "ftp://signin.example.test/"
    browser.resource.note_surface_origin(host.url)
    ask_id = await _ask(queue, browser, "no-shortcut", explicit=True, held=True)
    assert "browser_handoff" not in _by_id(queue.projection())[ask_id]
    assert browser.resource.record[resources.ASK_HANDOFFS_FIELD][0]["ask_id"] == ask_id


@pytest.mark.asyncio
@pytest.mark.parametrize(("action", "state"), [("retain", "retained"), ("release", "released")])
async def test_retain_and_release_keep_the_live_tab_eligible(
    owned_ui: _OwnedUi, action: str, state: str
) -> None:
    queue, browser, host = owned_ui
    if action == "release":
        await _browser(queue, browser, "retain", text="pending sign-in")
        host.calls.clear()
    await _browser(queue, browser, action, text="pending sign-in")
    assert browser.resource.record["state"] == state
    assert browser.surface_id == HANDLE and host.live
    ask_id = await _ask(queue, browser, state, explicit=True)
    assert _by_id(queue.projection())[ask_id]["browser_handoff"] == for_owned_tab(HANDLE, PAGE)
    assert [method for method, _ in host.calls] == [f"owner_{action}", "tabs"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("listing", "refusal", "unverified"),
    [
        ({"tabs": {"tab": HANDLE, "url": PAGE}}, "", True),
        ({"tabs": [{"owner": "agent", "url": PAGE}]}, "", True),
        ({"tabs": [{"tab": HANDLE, "owner": "agent", "url": 17}]}, "", True),
        ({"tabs": [{"tab": HANDLE, "owner": "agent", "url": "about:blank"}]}, "", False),
        ({"tabs": [{"tab": "ui:7:synthe…", "owner": "agent", "url": PAGE}]}, "", False),
        ({"tabs": [{"tab": "ui:7:synthetic-other", "owner": "agent", "url": PAGE}]}, "", False),
        ({"tabs": [{"tab": HANDLE, "owner": "user", "url": PAGE}]}, "", True),
        (
            {"tabs": [{"tab": HANDLE, "owner": "user", "url": PAGE, "handed_to_you": False}]},
            "",
            False,
        ),
        ({"tabs": [{"tab": HANDLE, "owner": "agent", "url": PAGE}] * 2}, "", True),
        (None, "origin_not_allowed", True),
    ],
)
async def test_malformed_or_refused_read_never_falls_back_to_the_cached_shortcut(
    owned_ui: _OwnedUi,
    caplog: pytest.LogCaptureFixture,
    listing: dict[str, Any] | None,
    refusal: str,
    unverified: bool,
) -> None:
    queue, browser, host = owned_ui
    caplog.clear()
    host.listing, host.refusal = listing, refusal
    ask_id = await _ask(
        queue, browser, "bad-read", explicit=True, held=unverified, unverified=unverified
    )
    assert (resources.ASK_HANDOFFS_FIELD in browser.resource.record) is unverified
    event = _by_id(store.read_events(queue.session_dir))[ask_id]
    assert "browser_handoff" not in event and "consent" not in event
    assert "browser_handoff" not in _by_id(queue.projection())[ask_id]
    assert "private-query" not in json.dumps(event) + caplog.text
    assert [method for method, _ in host.calls] == ["tabs"]


@pytest.mark.asyncio
async def test_explicit_ask_does_not_probe_browser_from_a_confined_context(
    tmp_path: Path, owned_ui: _OwnedUi
) -> None:
    queue, browser, host = owned_ui
    ask_id = await _ask(queue, browser, "confined", explicit=True, confinement_root=str(tmp_path))
    assert "browser_handoff" not in _by_id(queue.projection())[ask_id]
    assert not host.calls


@pytest.mark.asyncio
async def test_verified_hint_does_not_require_an_implicit_reopen_reference(
    owned_ui: _OwnedUi,
) -> None:
    queue, browser, _ = owned_ui
    browser.resource.note_surface_origin(None)
    ask_id = await _ask(queue, browser, "no-cached-page", explicit=True)
    event = _by_id(store.read_events(queue.session_dir))[ask_id]
    assert event["browser_handoff"] == for_owned_tab(HANDLE, PAGE)
    assert "browser_ref" not in event
    assert not browser.resource.record.get("handoff_refs")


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
async def test_bridge_and_relay_never_carry_the_owners_shortcut(
    tmp_path: Path, ui_host: _LoopbackUi
) -> None:
    owner = _queue(tmp_path)
    watcher = _queue(tmp_path, "synthetic-watcher")
    browser = BrowserSurface(BrowserResource(owner.session_dir, SESSION))
    try:
        await _browser(owner, browser, "open", url=ORIGIN, backend="ui")
        explicit = await _ask(owner, browser, "owner", explicit=True)
        relayed = watcher.enqueue_relay(f"{SESSION}/{explicit}")
        assert relayed["ok"], relayed
        row = _by_id(watcher.projection())[relayed["details"]["ask_id"]]
        assert row["relay"]["ask_id"] == explicit and row["questions"]
        assert "browser_handoff" not in row
        indexed = store.session_asks(tmp_path, "synthetic-watcher", now=NOW)[0]
        assert "browser_handoff" not in indexed

        bridge_question = {**_questions("bridge")[0], "question_id": "synthetic-bridge-message-id"}
        event = next(
            e
            for e in store.read_events(owner.session_dir)
            if e["ask_id"] == explicit and e["kind"] == store.EVENT_QUEUED
        )
        ref = {**event["browser_ref"], "browser_handoff": event["browser_handoff"]}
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


@pytest.mark.asyncio
async def test_console_handoff_exact_live_owner_and_choice_only(
    tmp_path: Path, ui_host: _LoopbackUi
) -> None:
    queue = _queue(tmp_path)
    context = ToolContext(
        cwd=str(tmp_path),
        session_id=SESSION,
        has_ui=True,
        ask_user=_never_block,
        enqueue_ask=queue.enqueue,
    )
    handle = "con:7:synthetic-private-nonce"
    digest = "sha256:" + sha256(handle.encode()).hexdigest()
    row = {"surface": handle, "session_id": SESSION, "live": True, "running": True}
    args = {"questions": _questions("finished"), "console_handoff": handle}
    for change in (
        {"session_id": "foreign"},
        {"surface": handle + "-other"},
        {"running": False},
        {"live": False},
    ):
        ui_host.listing = {"surfaces": [{**row, **change}]}
        assert (await execute_ask("refused", args, None, None, context)).is_error
    ui_host.listing = {"surfaces": [row]}
    for update_fields in (
        {"confinement_root": str(tmp_path)},
        {"enqueue_ask": None},
        {"session_id": ""},
    ):
        denied = context.model_copy(update=update_fields)
        assert (await execute_ask("denied", args, None, None, denied)).is_error
    assert queue.projection() == []
    result = await execute_ask("synthetic-console", args, None, None, context)
    assert not result.is_error and result.details, result.text
    assert "Console linked" in result.text
    assert ui_host.calls == [("console_list", {"session_id": SESSION})] * 5
    ask_id = result.details["ask_id"]
    state = FrontendStateStore(FrontendSessionState(session_id=SESSION, epoch="synthetic"))
    update = state.mutate(asks=queue.projection(), asks_open=1)
    assert update is not None
    attach = sync_wire_payload(
        FrontendSync(epoch="synthetic", sequence=update.sequence, snapshot=state.state)
    )["snapshot"]["asks"]
    for rows in (update.changes["asks"], attach, store.index_asks(tmp_path, now=NOW)):
        assert _by_id(rows)[ask_id]["console_handoff"] == digest
        assert handle not in json.dumps(rows)
    public = _by_id(attach)[ask_id]
    for invalid in ({"console_handoff": handle}, {"relay": {}}, {"browser_handoff": {}}):
        assert "console_handoff" not in store.pending_row({**public, **invalid})
    assert "console_handoff" not in _by_id(store.index_asks(tmp_path, now=NOW + 3600001))[ask_id]
    for answer in (["private-free-text"], ["Done", "Skip"]):
        assert not queue.respond(ask_id, {"finished": answer})["ok"]
    assert queue.respond(ask_id, {"finished": ["Done"]}, by="desktop")["ok"]
    settled = _by_id(queue.projection())[ask_id]
    assert "console_handoff" not in settled and settled["answers"] == {"finished": ["Done"]}
    journal = (queue.session_dir / "asks.jsonl").read_text()
    assert handle not in journal and "private-free-text" not in journal


@pytest.mark.asyncio
async def test_console_handoff_refuses_mixed_prompts_before_probe(tmp_path: Path) -> None:
    queue = _queue(tmp_path)
    context = ToolContext(
        cwd=str(tmp_path),
        session_id=SESSION,
        has_ui=True,
        ask_user=_never_block,
        enqueue_ask=queue.enqueue,
    )
    question = _questions("finished")[0]
    for args in (
        {"relay": "other/synthetic"},
        {"questions": [question], "browser_handoff": True},
        {"questions": [question, *_questions("more")]},
        {"questions": [{**question, "command": "echo hello"}]},
        {"questions": [{**question, "multi": True}]},
        {"questions": [{**question, "secret": True, "options": []}]},
    ):
        result = await execute_ask(
            "mixed", {**args, "console_handoff": "con:7:example"}, None, None, context
        )
        assert result.is_error and "console_handoff" in result.text
    assert not queue.projection()
