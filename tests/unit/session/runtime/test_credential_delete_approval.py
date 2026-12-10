"""Scripted provider → real tool → real approval socket → disposable store."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest

from local_operator.harness.approval import (
    CREDENTIAL_DELETE_GATE,
    mint_operator_cap,
    remember_operator_cap,
    reset_operator_caps_for_tests,
)
from local_operator.harness.types import (
    AbortSignal,
    ChatRequest,
    StreamEndEvent,
    StreamTextDelta,
    StreamToolCallDelta,
    ToolContext,
)
from local_operator.i18n import catalogues, text
from local_operator.mobile.attach_client import AttachClient
from local_operator.mobile.types import SessionProjection
from local_operator.paths import config_dir
from local_operator.secrets.access import open_store
from local_operator.session.runtime.server import RuntimeServer
from local_operator.session.runtime.serving import ServingSessionHandle
from local_operator.tools.secret_tool import build_secret_tool
from local_operator.variables import VariableStore
from tests.unit.session.test_session import ScriptedStream, make_session, wait_for


class _DeleteStream(ScriptedStream):
    def __call__(self, request: ChatRequest, signal: AbortSignal | None):
        if request.purpose != "turn":
            # Naming runs in parallel, but should not consume the tool turn.
            return ScriptedStream(
                [[StreamTextDelta(delta="Credential test"), StreamEndEvent(stop_reason="stop")]]
            )(request, signal)
        return super().__call__(request, signal)


@pytest.mark.asyncio
@pytest.mark.parametrize("scope", ["session", "stored"])
@pytest.mark.parametrize("approved", [False, True], ids=["deny", "approve"])
@pytest.mark.parametrize("locale", ["en", "hi"])
async def test_named_copy_waits_for_one_authorized_answer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, scope: str, approved: bool, locale: str
) -> None:
    name = "DEMO_KEY"
    saved_value = b"disposable-saved-marker-not-in-approval"
    session_value = "disposable-session-marker-not-in-approval"
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path / "config"))
    config_root = config_dir()
    assert config_root.is_relative_to(tmp_path)
    store = open_store(create=True)
    record = store.set(name, saved_value)
    variables = VariableStore()
    tool = build_secret_tool(ToolContext())
    assert tool is not None
    args = json.dumps({"op": "delete", "name": name, "scope": scope})
    stream = _DeleteStream(
        [
            [
                StreamToolCallDelta(index=0, id="delete-one", name="secret", argument_delta=args),
                StreamEndEvent(stop_reason="toolUse"),
            ],
            [StreamTextDelta(delta="Done."), StreamEndEvent(stop_reason="stop")],
        ]
    )
    session = make_session(tmp_path, stream, tools=[tool], variables=variables)
    assert (await session.credential_op("store", name, session_value))["ok"]
    handle = ServingSessionHandle(
        session,
        asyncio.get_running_loop(),
        cwd=str(tmp_path),
        auto_approve=True,
        config_dir=config_root,
    )
    cap = mint_operator_cap()
    runtime = RuntimeServer(handle, kind="daemon", operator_cap=cap)
    seen: list[SessionProjection] = []
    owner = AttachClient(seen.append, lambda _: None, locality="local")
    viewer = AttachClient(lambda _: None, lambda _: None, locality="local")
    turn: asyncio.Task[bool] | None = None
    try:
        await runtime.start_in_process()
        published = runtime.record
        # A regular attached connection must not be able to approve the effect.
        await viewer.connect(published, published.session_id)
        remember_operator_cap(published.pid, cap)
        await owner.connect(published, published.session_id)
        namespace = "wire.credential_delete"
        bundle = catalogues.wire_bundle(locale)
        assert namespace not in bundle["namespaces"]
        assert namespace in {entry["namespace"] for entry in bundle["deferred"]}
        messages = catalogues.load_catalogue(locale, namespace)
        text.set_active_locale(locale)
        turn = asyncio.create_task(
            handle.run_headless_prompt(f"Remove the {scope} {name} credential")
        )
        await wait_for(lambda: bool(seen and seen[-1].pending is not None) or turn.done())
        pending = seen[-1].pending
        assert pending is not None and pending.kind == "approval"
        # Exact approval (and not a double prompt through the generic write tier).
        assert pending.title == CREDENTIAL_DELETE_GATE
        # A client receiving this projection needs no catalogue at all: it
        # gets the complete localised description, not a key or an envelope.
        assert pending.detail == messages[f"{namespace}.card.{scope}"].replace(
            "{name}", f"`'{name}'`"
        )
        if locale == "en":
            assert (
                "this session only" if scope == "session" else "encrypted credential store"
            ) in pending.detail
            assert "revoke access with the provider" in pending.detail
        assert saved_value.decode() not in pending.detail and session_value not in pending.detail
        assert store.describe(name).record_id == record.record_id
        assert name in variables.credential_names()

        with pytest.raises(ValueError, match="approval|Approve|operator"):
            await viewer.approval_answer(pending.request_id, True)
        with pytest.raises(RuntimeError, match="question was already answered"):
            await viewer.ask_answer(pending.request_id, "not an approval")
        assert not turn.done()
        assert name in variables.credential_names() and store.describe(name).name == name

        expected = "approved" if approved else "denied"
        assert await owner.approval_answer(pending.request_id, approved) == expected
        assert await asyncio.wait_for(turn, timeout=5)
        await wait_for(lambda: seen[-1].pending is None)
        assert (name in variables.credential_names()) == (not approved or scope != "session")
        assert (name in [row.name for row in store.list()]) == (not approved or scope != "stored")
        deletions = [row for row in store.audit_entries() if row.event == "delete"]
        assert [row.secret_id for row in deletions] == (
            [record.record_id] if approved and scope == "stored" else []
        )
        assert all(row.session_id == session.session_id for row in deletions)
        assert store.verify_audit()[0]
    finally:
        viewer.close()
        owner.close()
        reset_operator_caps_for_tests()
        if turn is not None and not turn.done():
            turn.cancel()
            await asyncio.gather(turn, return_exceptions=True)
        await runtime.aclose()
        await handle.dispose()
