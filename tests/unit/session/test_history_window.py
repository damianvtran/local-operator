"""Canonical display pages never substitute a truncated context for history."""

import asyncio
import base64
import json
from pathlib import Path
from typing import Any, cast

import pytest
from pydantic import BaseModel, ConfigDict

from local_operator.compaction.cutpoint import RENDERED_INJECTION_KEY
from local_operator.harness.message_types import PEER_MESSAGE_MESSAGE_TYPE
from local_operator.harness.rows import is_harness_notice_row
from local_operator.harness.types import (
    QUIET_TURN_KEY,
    CustomMessage,
    Message,
    TextContent,
    ToolCall,
    ToolResult,
)
from local_operator.incidents import format_model_switch_message
from local_operator.session.attached import AttachedSession
from local_operator.session.history_window import (
    _AUDIT_TAIL_CURSOR,
    DisplayHistoryWindow,
    _audit_entry_cursor,
    _sign,
    display_window,
    wire_payload,
)
from local_operator.session.placement import PlacementMode, SessionPlacement
from local_operator.session.runtime.server import RuntimeServer
from local_operator.session.runtime.serving import ServingSessionHandle
from local_operator.session.transcript import (
    ENTRY_COMPACTION,
    Transcript,
    context_cut_index,
    replay_entries,
)
from tests.e2e.harness import ScriptedStream, build_session, seed_transcript, text_turn
from tests.unit.session.test_remote import _never_take_over

#: A notice written before the ``harness_injected`` stamp existed: a plain user
#: row with no provenance, which a compaction pass lifted into its marker.
LEGACY_NOTICE = (
    "[model switch] You are now running as zai/glm-5.3 (was anthropic/claude-opus-5).\n"
    "Reason: provider failure"
)


def window(transcript: Transcript, **kwargs):  # noqa: ANN003, ANN201
    return display_window(
        transcript,
        conversation_id="window-test",
        owner_epoch="synthetic-epoch",
        through_id=transcript.entries()[-1].id if transcript.entries() else None,
        **kwargs,
    )


@pytest.mark.asyncio
async def test_pages_match_canonical_cut_across_appends_and_reset_on_prune(tmp_path: Path) -> None:
    transcript = Transcript(tmp_path)
    messages = [Message.user(f"row {index}") for index in range(270)]
    await transcript.append_messages(messages)
    first = window(transcript)
    assert first.total_message_count == 270
    assert len(first.messages) == 120
    assert first.start == 150
    assert first.before_token and first.snapshot_token
    await transcript.append_message(Message.assistant("after captured cut"))
    rows = list(first.messages)
    token = first.before_token
    while token:
        page = window(transcript, before=token)
        assert page.through_id == first.through_id
        rows[:0] = page.messages
        token = page.before_token
    assert [m.model_dump() for m in rows] == [m.model_dump() for m in messages]
    await transcript.append_prune(messages[-1].id, "pruned")
    assert window(transcript, before=first.before_token).status == "reset"
    last = transcript.build_llm_history(through_id=first.through_id)[-1]
    assert isinstance(last, Message) and last.text == "row 269"


@pytest.mark.asyncio
async def test_inline_ui_projects_before_bounding_without_mutating_replay(tmp_path: Path) -> None:
    transcript = Transcript(tmp_path)
    # This reserved block is too big for the page in source form. The marked
    # row fits as prose; the same source from an old log cannot be reclassified.
    source = f"Before.\n\n```lop-ui\n{'x' * 2048}\n```\n\nAfter."
    marked = Message.assistant(source)
    marked._inline_ui_source_version = 1
    legacy = Message.assistant(source)
    await transcript.append_messages([legacy, marked])
    head = window(transcript, max_wire_bytes=9216)
    assert head.status == "ok" and head.before_token
    assert [row.id for row in head.messages] == [marked.id]
    assert (
        isinstance(head.messages[0], Message) and head.messages[0].text == "Before.\n\n\n\nAfter."
    )
    assert (
        window(transcript, before=head.before_token, max_wire_bytes=9216).status == "full_required"
    )

    replay = transcript.build_llm_history()
    assert [row.model_dump() for row in replay] == [legacy.model_dump(), marked.model_dump()]
    assert isinstance(replay[-1], Message) and replay[-1]._inline_ui_source_version == 1


@pytest.mark.asyncio
async def test_inline_ui_projects_on_pre_compaction_audit_pages(tmp_path: Path) -> None:
    transcript = Transcript(tmp_path)
    source = '```lop-ui\n{"type":"bar","title":"Counts","data":[["One",1]]}\n```'
    marked = Message.assistant(source)
    marked.content = [TextContent(text=source[:5]), TextContent(text=source[5:])]
    marked._inline_ui_source_version = 1
    legacy = Message.assistant(source)
    user = Message.user(source)
    user._inline_ui_source_version = 1
    kept = Message.user("After compaction")
    await transcript.append_messages([marked, legacy, user, kept])
    await transcript.append_compaction("summary", kept.id, 500)

    _, pages = _walk(transcript)
    rows = {row.id: row for page in pages if page.audit for row in page.messages}
    expected = marked.model_copy(update={"content": [TextContent(text="\n")]})
    assert rows[marked.id].model_dump() == expected.model_dump()
    assert rows[legacy.id].model_dump() == legacy.model_dump()
    assert rows[user.id].model_dump() == user.model_dump()

    token = pages[0].before_token
    assert token
    audit = window(transcript, before=token, inline_ui_sidecars=True)
    assert audit.audit and audit.inline_ui is not None
    assert audit.inline_ui["messages"] == {
        marked.id: {
            "version": 1,
            "text": "\n",
            "widgets": [
                {
                    "offset": 0,
                    "payload": {"type": "bar", "title": "Counts", "data": [["One", 1]]},
                }
            ],
        },
    }


@pytest.mark.asyncio
async def test_inline_ui_sidecar_drops_before_prose_at_page_budget(tmp_path: Path) -> None:
    transcript = Transcript(tmp_path)
    widget = {"type": "bar", "title": "Counts", "data": [["🌱" * 100, 1]]}
    marked = Message.assistant(f"Before.\n\n```lop-ui\n{json.dumps(widget)}\n```\nAfter.")
    marked._inline_ui_source_version = 1
    await transcript.append_message(marked)

    legacy = window(transcript, max_wire_bytes=9216)
    assert legacy.status == "ok" and len(legacy.messages) == 1
    assert "inline_ui" not in legacy.model_dump()
    tight = window(transcript, max_wire_bytes=9216, inline_ui_sidecars=True)
    assert tight.model_dump() == legacy.model_dump()
    ample = window(transcript, inline_ui_sidecars=True)
    assert ample.inline_ui is not None
    assert ample.inline_ui["messages"][marked.id]["widgets"][0]["payload"] == widget

    from local_operator.session.runtime.inline_ui_egress import _MAX_SIDECAR_BYTES

    count = _MAX_SIDECAR_BYTES // len(json.dumps(widget, separators=(",", ":"))) + 1
    repeated = Message.assistant((marked.text + "\n\n") * count)
    repeated._inline_ui_source_version = 1
    await transcript.append_message(repeated)
    capped = window(transcript, inline_ui_sidecars=True)
    assert capped.inline_ui is not None
    assert len(json.dumps(capped.inline_ui, separators=(",", ":")).encode()) <= _MAX_SIDECAR_BYTES
    widgets = capped.inline_ui["messages"][repeated.id]["widgets"]
    assert 0 < len(widgets) < count
    assert all(placement["payload"] == widget for placement in widgets)
    assert capped.messages == window(transcript).messages


@pytest.mark.asyncio
async def test_compaction_roles_and_delayed_tool_results_share_canonical_replay(
    tmp_path: Path,
) -> None:
    transcript = Transcript(tmp_path)
    opener = Message.user("preserved verbatim")
    call = Message.assistant("running a tool")
    call.tool_calls = [ToolCall(id="tool-one", name="bash", arguments={"command": "echo hello"})]
    custom = CustomMessage(custom_type="aside", attribution="user", details={"text": "context"})
    result = Message.tool_result(
        ToolResult(tool_call_id="tool-one", tool_name="bash", content=[TextContent(text="hello")])
    )
    await transcript.append_messages([opener, call, custom, result])
    compact = await transcript.append_compaction(
        "summary", call.id, 500, preserved_user_turns=[{"id": opener.id, "text": opener.text}]
    )
    canonical = transcript.build_llm_history()
    assert canonical[0].id == compact.id
    assert canonical[1].id == opener.id
    first = window(transcript, max_messages=3)
    assert [m.id for m in first.messages] == [call.id, custom.id, result.id]
    assert first.before_token
    previous = window(transcript, before=first.before_token, max_messages=3)
    assert [m.model_dump() for m in previous.messages + first.messages] == [
        m.model_dump() for m in canonical
    ]
    anchored = window(transcript, before=first.snapshot_token, anchor="tool:tool-one")
    assert any(m.id == call.id for m in anchored.messages)


@pytest.mark.asyncio
async def test_wire_budget_never_returns_oversized_or_truncated_required_prose(
    tmp_path: Path,
) -> None:
    transcript = Transcript(tmp_path)
    message = Message.assistant("required prose " * 100_000)
    await transcript.append_message(message)
    page = window(transcript)
    assert page.status == "full_required"
    assert page.messages == []
    assert len(page.model_dump_json().encode()) < 1024 * 1024
    replayed = transcript.build_llm_history()[0]
    assert isinstance(replayed, Message) and replayed.text == message.text


@pytest.mark.asyncio
async def test_signed_page_scope_and_anchor_validation(tmp_path: Path) -> None:
    transcript = Transcript(tmp_path)
    await transcript.append_messages([Message.user(str(i)) for i in range(130)])
    first = window(transcript)
    assert first.before_token
    with pytest.raises(ValueError, match="invalid history token"):
        window(transcript, before=first.before_token + "bad")
    with pytest.raises(ValueError, match="another conversation"):
        display_window(
            transcript,
            conversation_id="wrong",
            owner_epoch="synthetic-epoch",
            through_id=first.through_id,
            before=first.before_token,
        )
    assert (
        display_window(
            transcript,
            conversation_id="window-test",
            owner_epoch="new-epoch",
            through_id=first.through_id,
            before=first.before_token,
        ).status
        == "reset"
    )
    assert window(transcript, before=first.snapshot_token, anchor="missing-id").status == "reset"


@pytest.mark.asyncio
async def test_the_wire_keeps_the_old_epoch_key_and_reads_both(
    tmp_path: Path,
) -> None:
    """A pre-rename viewer must keep attaching while the rename lands.

    The DTO is ``extra="forbid"`` and crosses the socket, and a pre-rename
    viewer's DTO knows only ``owner_epoch`` — so the wire must keep EMITTING
    the old key this release or that viewer's ``model_validate`` fails on
    every page and the mixed-version attach breaks outright. Reads accept
    both keys, so a page from the flipped emit direction validates too.
    """
    transcript = Transcript(tmp_path)
    await transcript.append_message(Message.user("row"))
    page = window(transcript)
    fresh = wire_payload(page, audit_capable=True)
    # The wire key stays ``owner_epoch`` this release; ``runtime_epoch`` on
    # the wire is exactly what a pre-rename ``extra="forbid"`` viewer rejects.
    assert "runtime_epoch" not in fresh
    assert fresh["owner_epoch"] == "synthetic-epoch"
    # ``sync_wire_payload`` nests this same ``model_dump`` field-name emit in
    # the attach sync frame and the ``frontend_sync`` RPC, so pin the dump
    # key directly rather than only the audit-stripped wrapper.
    dumped = page.model_dump(mode="json")
    assert "runtime_epoch" not in dumped
    assert dumped["owner_epoch"] == "synthetic-epoch"
    # Reads accept BOTH keys: old wire pages keep validating, and so does a
    # page from a runtime that already flipped the emit to ``runtime_epoch``.
    legacy = wire_payload(page, audit_capable=True)
    legacy["runtime_epoch"] = legacy.pop("owner_epoch")
    restored = DisplayHistoryWindow.model_validate(legacy)
    assert restored.owner_epoch == "synthetic-epoch"
    assert restored.runtime_epoch == "synthetic-epoch"


@pytest.mark.asyncio
async def test_a_page_carrying_both_epoch_aliases_still_validates(tmp_path: Path) -> None:
    """Tolerate the transitional payload that carries BOTH epoch keys.

    ``AliasChoices`` consumes only the FIRST match and this DTO forbids extras,
    so a payload with ``owner_epoch`` AND ``runtime_epoch`` used to raise
    ``extra_forbidden`` on the second key. That is the one shape a producer
    mid-rename can emit — the old key for viewers that have not flipped, the
    new key for those that have — so it has to validate rather than kill the
    attach. ``runtime_epoch`` wins when both are present: the payload carrying
    it came from the newer producer. The emit stays ``owner_epoch`` alone, or
    a pre-rename viewer's ``extra="forbid"`` DTO rejects our pages.
    """
    transcript = Transcript(tmp_path)
    await transcript.append_message(Message.user("row"))
    base = {
        "conversation_id": "c",
        "history_generation": 1,
        "through_id": None,
    }

    old_only = DisplayHistoryWindow.model_validate({**base, "owner_epoch": "e"})
    assert old_only.owner_epoch == "e"

    new_only = DisplayHistoryWindow.model_validate({**base, "runtime_epoch": "e"})
    assert new_only.owner_epoch == "e"
    assert new_only.runtime_epoch == "e"

    both = DisplayHistoryWindow.model_validate(
        {**base, "owner_epoch": "stale", "runtime_epoch": "e"}
    )
    assert both.owner_epoch == "e"
    assert both.runtime_epoch == "e"

    emitted = window(transcript).model_dump(mode="json")
    assert "runtime_epoch" not in emitted
    assert emitted["owner_epoch"] == "synthetic-epoch"


def test_the_alias_collapse_does_not_mutate_the_callers_dict() -> None:
    """The ``mode="before"`` validator must not write through its input.

    A before-validator is handed the caller's OWN object — not a pydantic-owned
    copy — so the pop/assign that collapses the aliases used to rewrite the
    dict passed to ``model_validate`` in place: the caller lost
    ``runtime_epoch`` and had ``owner_epoch`` overwritten with the new value.
    Today's sole caller passes a fresh dict, so nothing observable broke, but
    the next caller that reuses a payload (validating one dict against two
    models, or logging it after validation) would be silently corrupted. Hold
    the caller's dict to its snapshot across the call.
    """
    payload = {
        "conversation_id": "c",
        "history_generation": 1,
        "through_id": None,
        "owner_epoch": "stale",
        "runtime_epoch": "fresh",
    }
    snapshot = dict(payload)

    validated = DisplayHistoryWindow.model_validate(payload)

    assert validated.owner_epoch == "fresh"
    assert validated.runtime_epoch == "fresh"
    assert payload == snapshot


@pytest.mark.asyncio
async def test_a_pre_rename_viewer_still_accepts_the_wire_page(tmp_path: Path) -> None:
    """The exact attach break round 1 flagged, held shut by a fixture viewer.

    A pre-rename build's DTO knows ``owner_epoch`` only and is
    ``extra="forbid"``; this double recreates it field-for-field (minus the
    audit fields, which that viewer negotiates away). If the emit ever flips
    before pre-rename viewers are gone, THIS validate raises first — instead
    of the viewer's attach dying on every page.
    """

    class _PreRenameViewerWindow(BaseModel):
        model_config = ConfigDict(extra="forbid")

        status: str
        conversation_id: str
        owner_epoch: str
        history_generation: int
        through_id: str | None
        messages: list[dict[str, Any]]
        before_token: str | None = None
        snapshot_token: str | None = None
        has_more: bool = False
        total_message_count: int = 0
        theme_turn_count: int = 0
        opener_text: str = ""
        start: int = 0
        durable_seed_ids: list[str] = []
        durable_seed_tool_ids: list[str] = []

    transcript = Transcript(tmp_path)
    await transcript.append_message(Message.user("row"))
    page = window(transcript)
    accepted = _PreRenameViewerWindow.model_validate(wire_payload(page, audit_capable=False))
    assert accepted.owner_epoch == "synthetic-epoch"


@pytest.mark.asyncio
async def test_a_before_token_minted_with_the_old_claims_key_still_verifies(
    tmp_path: Path,
) -> None:
    """HMAC page tokens outlive the claims-key rename.

    A token whose claims carry ``owner_epoch`` must keep verifying as ``ok``:
    a mismatch here reads as ``status="reset"`` — a silent window reset plus
    a full-replay refetch, never an error.
    """
    transcript = Transcript(tmp_path)
    await transcript.append_messages([Message.user(str(i)) for i in range(130)])
    first = window(transcript)
    assert first.before_token
    header = first.before_token.split(".")[0]
    claims = json.loads(base64.urlsafe_b64decode(header + "=" * (-len(header) % 4)))
    assert claims["runtime_epoch"] == "synthetic-epoch"
    legacy_claims = {**claims, "owner_epoch": claims.pop("runtime_epoch")}
    legacy_token = _sign(legacy_claims, transcript._history_page_key)
    assert window(transcript, before=legacy_token).status == "ok"
    # The dual read must not swallow a genuine mismatch: a stale epoch still
    # resets, so this compat read cannot mask a cross-epoch replay.
    stale = _sign({**legacy_claims, "owner_epoch": "gone"}, transcript._history_page_key)
    assert window(transcript, before=stale).status == "reset"


@pytest.mark.asyncio
async def test_real_attach_pages_without_viewer_journal_parse_and_records_shell_once(
    tmp_path: Path, monkeypatch
) -> None:  # noqa: ANN001
    config = tmp_path / "config"
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(config))
    directory = config / "sessions" / "window-test"
    messages = [Message.user(f"canonical {index}") for index in range(250)]
    await seed_transcript(directory, messages)
    session = build_session(directory, ScriptedStream([text_turn("owner reply")]), cwd=tmp_path)
    handle = ServingSessionHandle(session, asyncio.get_running_loop(), cwd=str(tmp_path))
    server = RuntimeServer(handle, kind="daemon")
    remote = None
    await server.start_in_process()
    try:

        async def forbidden(*args, **kwargs):  # noqa: ANN002, ANN003, ANN202
            raise AssertionError("window attach must not parse the viewer journal")

        monkeypatch.setattr(AttachedSession, "_read_transcript", forbidden)
        remote = await AttachedSession.connect(
            server._record,
            "window-test",
            config_dir=config,
            takeover_factory=_never_take_over,
            display_window=True,
        )
        assert not remote.is_cold
        assert remote.history_message_count == 250
        assert len(remote.display_history_window()) == 120
        with pytest.raises(RuntimeError, match="not hydrated"):
            remote.history()
        await remote.seed_history([Message.user("must not seed a nonempty window")])
        assert remote.history_message_count == 250
        old_token = remote.history_before_token
        assert old_token is not None
        await remote.ensure_display_anchor(messages[10].id)
        assert any(m.id == messages[10].id for m in remote.display_history_window())
        assert [m.id for m in await remote.materialize_history()] == [m.id for m in messages]
        result = ToolResult(
            tool_call_id="synthetic-shell",
            tool_name="bash",
            content=[TextContent(text="exit code: 0\nhello")],
        )
        await remote.record_shell("echo hello", result)
        await remote.record_shell("echo hello", result)
        durable = session._transcript.build_llm_history()
        assert sum(m.id == "shell:synthetic-shell:user" for m in durable) == 1
        assert sum(m.id == "shell:synthetic-shell:result" for m in durable) == 1
        assert (
            sum(m.id == "shell:synthetic-shell:user" for m in remote.display_history_window()) == 1
        )
        assert json.loads(remote.frontend_state.model_dump_json())["session_id"] == "window-test"
        received = []
        remote.subscribe(received.append)
        await session._transcript.append_compaction("new canonical cut", messages[-1].id, 500)
        stale = await remote.history_page(old_token)
        assert stale.status == "reset"
        await remote._refresh_display_history()
        assert not remote.is_cold
        assert any(getattr(event, "reset", False) for event in received)
        marker = remote.display_history_window()[0]
        assert isinstance(marker, CustomMessage) and marker.custom_type == "compaction_summary"
        assert not await remote.ensure_display_anchor(messages[0].id)
    finally:
        if remote is not None:
            await remote.dispose()
        server.close()
        await handle.dispose()


@pytest.mark.asyncio
async def test_model_switch_is_agent_only_on_real_attach_and_refresh(tmp_path, monkeypatch):
    config = tmp_path / "config"
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(config))
    directory = config / "sessions" / "window-switch"
    quote = Message.user("I saw [model switch] in a log", id="quote")
    answer = Message.assistant("The actual answer", id="answer")
    session = build_session(directory, ScriptedStream([text_turn("unused")]), cwd=tmp_path)
    await session._transcript.append_message(quote)
    await session.journal_model_switch("test/new", "test/old")
    await session._transcript.append_message(answer)
    assert any(
        getattr(row, "custom_type", None) == "session_model_switch"
        for row in session._transcript.build_llm_history()
    )
    handle = ServingSessionHandle(session, asyncio.get_running_loop(), cwd=str(tmp_path))
    server = RuntimeServer(handle, kind="daemon")
    remote = None
    await server.start_in_process()
    try:
        remote = await AttachedSession.connect(
            server._record,
            "window-switch",
            config_dir=config,
            takeover_factory=_never_take_over,
            display_window=True,
        )
        assert [row.id for row in remote.display_history_window()] == [quote.id, answer.id]
        assert remote.history_message_count == 2
        await remote._refresh_display_history()
        assert [row.id for row in remote.display_history_window()] == [quote.id, answer.id]
        assert remote.history_message_count == 2
    finally:
        if remote is not None:
            await remote.dispose()
        server.close()
        await handle.dispose()


@pytest.mark.asyncio
async def test_live_replay_mutations_refresh_without_replacing_the_connection(
    tmp_path, monkeypatch
):
    from local_operator.harness.types import CompactionEndEvent, NoticeEvent

    config = tmp_path / "config"
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(config))
    directory = config / "sessions" / "window-live"
    messages = [Message.user(f"canonical {index}") for index in range(250)]
    await seed_transcript(directory, messages)
    session = build_session(directory, ScriptedStream([text_turn("unused")]), cwd=tmp_path)
    handle = ServingSessionHandle(session, asyncio.get_running_loop(), cwd=str(tmp_path))
    server = RuntimeServer(handle, kind="daemon")
    await server.start_in_process()
    assert server._record is not None
    remote = None
    try:
        remote = await AttachedSession.connect(
            server._record,
            "window-live",
            config_dir=config,
            takeover_factory=_never_take_over,
            display_window=True,
        )
        connection = remote._client
        received = asyncio.Event()
        remote.subscribe(
            lambda event: received.set() if isinstance(event, CompactionEndEvent) else None
        )
        old_token = remote.history_before_token
        await session._transcript.append_compaction("canonical summary", messages[-1].id, 1000)
        await session._emit(CompactionEndEvent(reason="manual", success=True))
        await asyncio.wait_for(received.wait(), 3)
        await remote.ensure_display_current()
        assert remote._client is connection
        assert remote.display_history_current
        assert remote.history_message_count == 2
        assert remote._display_history is not None
        assert remote._display_history.history_generation == session._transcript._history_generation
        assert any(
            isinstance(row, CustomMessage) and row.custom_type == "compaction_summary"
            for row in remote.display_history_window()
        )
        assert old_token is not None and (await remote.history_page(old_token)).status == "reset"
        # Non-compaction mutations publish the same generation fence before
        # ordinary events; callers need not page an obsolete token to find out.
        await session._transcript.append_prune(messages[-1].id, "pruned")
        await session._emit(NoticeEvent(text="pruned", kind="info"))
        for _ in range(100):
            if remote.frontend_state.history_generation == session._transcript._history_generation:
                break
            await asyncio.sleep(0.01)
        await remote.ensure_display_current()
        assert remote._client is connection
        assert [row.model_dump() for row in remote.display_history_window()] == [
            row.model_dump() for row in session._transcript.build_llm_history()
        ]
        assert remote._display_history.history_generation == session._transcript._history_generation
        assert len(server._clients) == 1
    finally:
        if remote is not None:
            await remote.dispose()
        server.close()
        await handle.dispose()


@pytest.mark.asyncio
async def test_peer_row_received_while_hidden_advances_the_viewer_count(
    tmp_path: Path, monkeypatch
) -> None:
    """A `lop send` landing on a HIDDEN session must move the freshness count.

    Regression for the missing-receipt resume: a peer CustomMessage is persisted
    by the owner BEFORE it emits the ``PeerMessageDeliveredEvent``, and it bumps
    neither ``history_generation`` (compaction/prune only) nor any
    ``_MESSAGE_PHASE`` lifecycle (a settled row, not a streaming beat). Without
    the ``_remember_live`` branch the hidden viewer's ``history_message_count``
    stays frozen — so on reveal neither the stale-presentation guard rejects the
    cache nor the ``total > history_size`` delta fires, and the inbound row is
    never projected until a full reload. This drives a real owner + viewer over
    the production socket and asserts the count advances exactly once and the
    settled row is surfaced to the next display window.
    """
    config = tmp_path / "config"
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(config))
    directory = config / "sessions" / "peer-count"
    messages = [Message.user("initial"), Message.assistant("seeded answer")]
    await seed_transcript(directory, messages)
    session = build_session(directory, ScriptedStream([text_turn("unused")]), cwd=tmp_path)
    handle = ServingSessionHandle(session, asyncio.get_running_loop(), cwd=str(tmp_path))
    server = RuntimeServer(handle, kind="daemon")
    await server.start_in_process()
    remote = None
    try:
        remote = await AttachedSession.connect(
            server._record,
            "peer-count",
            config_dir=config,
            takeover_factory=_never_take_over,
            display_window=True,
        )
        baseline = remote.history_message_count
        await session.receive_peer_message(
            "gates are green",
            sender={"pid": 4242, "conversation_name": "peer-send"},
        )
        # The receipt crosses the socket asynchronously; wait for the settled
        # row to land in the viewer's live history, then assert the count moved.
        peer_row = None
        for _ in range(100):
            await asyncio.sleep(0.01)
            peer_row = next(
                (
                    row
                    for row in remote._live_history.values()
                    if getattr(row, "custom_type", None) == PEER_MESSAGE_MESSAGE_TYPE
                ),
                None,
            )
            if peer_row is not None:
                break
        assert peer_row is not None, "the hidden viewer never filed the settled peer row"
        assert remote.history_message_count == baseline + 1
        # The marker carries the PERSISTED entry id, so the next display window
        # (and the TUI's replay dedup) match on it — and the viewer hands the
        # row to the next prepared replay.
        assert peer_row.id in remote._durable_seed_ids
        assert any(
            getattr(row, "custom_type", None) == PEER_MESSAGE_MESSAGE_TYPE
            for row in remote.display_history_window()
        )
    finally:
        if remote is not None:
            await remote.dispose()
        server.close()
        await handle.dispose()


@pytest.mark.asyncio
async def test_prompt_and_wait_does_not_complete_on_admission(tmp_path, monkeypatch):
    config = tmp_path / "config"
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(config))
    directory = config / "sessions" / "window-loop"
    await seed_transcript(directory, [Message.user("initial")])
    started, release = asyncio.Event(), asyncio.Event()
    calls = []

    async def stream(request, signal=None):
        # The session also issues a tool-less naming errand off the first
        # prompt. Only a real agent turn carries the tool schema, and counting
        # the errand would make "how many turns ran" unreadable here.
        if not getattr(request, "tools", None):
            for event in text_turn("named"):
                yield event
            return
        calls.append(len(calls) + 1)
        started.set()
        await release.wait()
        for event in text_turn("completed"):
            yield event

    session = build_session(directory, stream, cwd=tmp_path)
    handle = ServingSessionHandle(session, asyncio.get_running_loop(), cwd=str(tmp_path))
    server = RuntimeServer(handle, kind="daemon")
    await server.start_in_process()
    assert server._record is not None
    remote = None
    task = None
    try:
        remote = await AttachedSession.connect(
            server._record,
            "window-loop",
            config_dir=config,
            takeover_factory=_never_take_over,
            display_window=True,
        )
        task = asyncio.create_task(
            remote.prompt_and_wait("one", message_id="11111111-1111-4111-8111-111111111111")
        )

        async def provider_started():
            while not started.is_set():
                if task.done():
                    await task
                    raise AssertionError("turn completed before the provider started")
                await asyncio.sleep(0.01)

        await asyncio.wait_for(provider_started(), 3)
        await asyncio.sleep(0.05)
        assert not task.done(), "durable admission is not terminal completion"
        assert calls == [1]
        # A refresh can pause UI event delivery. The scheduler still observes
        # the authenticated terminal outcome, not whether a card was painted.
        remote._ready_for_events = False
        release.set()
        await asyncio.wait_for(task, 3)
        remote._ready_for_events = True
        await asyncio.wait_for(
            remote.prompt_and_wait("two", message_id="22222222-2222-4222-8222-222222222222"), 3
        )
        assert calls == [1, 2]
        assert not remote._prompt_completion_waiters
    finally:
        release.set()
        if task is not None and not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        if remote is not None:
            await remote.dispose()
        server.close()
        await handle.dispose()


# --- Audit paging ------------------------------------------------------------
#
# The chain must reach the journal's FIRST message row. Before this, it stopped
# at the compaction cut and told the reader that was the start of the
# conversation — measured at 97% of rows unreachable on a real 17,345-row
# session.


async def _compacted_journal(directory: Path, *, compactions: int, rows_each: int):
    transcript = Transcript(directory)
    written = []
    for cut in range(compactions):
        batch = [Message.user(f"cut {cut} row {index}") for index in range(rows_each)]
        await transcript.append_messages(batch)
        written.extend(batch)
        await transcript.append_compaction(
            f"summary {cut}",
            batch[-1].id,
            500,
            preserved_user_turns=[{"id": batch[0].id, "text": batch[0].text}],
        )
    tail = [Message.assistant(f"tail {index}") for index in range(rows_each)]
    await transcript.append_messages(tail)
    written.extend(tail)
    return transcript, written


@pytest.mark.asyncio
async def test_hidden_wake_rows_never_reach_the_display_window(tmp_path: Path) -> None:
    """The desktop history drops hidden fires; the model's replay keeps them.

    The visible wake beside the hidden one is the control: over-suppression
    would hide a wake the user actually scheduled. Assertions are on ROW
    IDs, not rendered text — a wake custom row reaches the desktop as its
    ``CustomMessage`` (its text is the client's to render), so text cannot
    be the discriminator.
    """
    from local_operator.harness.wake import WAKE_PROMPT_MESSAGE_TYPE

    transcript = Transcript(tmp_path / "sess")
    await transcript.append_messages([Message.user("ask"), Message.assistant("answer")])
    hidden = CustomMessage(
        custom_type=WAKE_PROMPT_MESSAGE_TYPE,
        attribution="user",
        details={
            "text": "hidden patience fire",
            "kind": "patience",
            "hidden": True,
            "wake_id": "patience-1",
            "occurrence": 1,
        },
    )
    visible = CustomMessage(
        custom_type=WAKE_PROMPT_MESSAGE_TYPE,
        attribution="user",
        details={"text": "visible wake fire", "wake_id": "w1", "occurrence": 3},
    )
    await transcript.append_messages([hidden, visible])

    page = window(transcript)
    ids = {str(getattr(m, "id", "")) for m in page.messages}
    assert hidden.id not in ids
    assert visible.id in ids
    # Display-only: the model's own replay still carries the hidden fire.
    llm_ids = {str(getattr(m, "id", "")) for m in transcript.build_llm_history(through_id=None)}
    assert hidden.id in llm_ids


@pytest.mark.asyncio
async def test_hidden_wake_rows_are_stripped_from_audit_pages_too(tmp_path: Path) -> None:
    """The AUDIT phase serves stored rows verbatim — it needs its own arm.

    The wakes are appended BEFORE a compaction whose kept window starts after
    them, so the whole walk has to enter the audit phase to reach them; the
    visible wake's presence in the walked rows proves the phase really was
    walked, rather than the hidden row being absent from an unwalked region.
    """
    from local_operator.harness.wake import WAKE_PROMPT_MESSAGE_TYPE

    transcript = Transcript(tmp_path / "s")
    hidden = CustomMessage(
        custom_type=WAKE_PROMPT_MESSAGE_TYPE,
        attribution="user",
        details={
            "text": "hidden patience fire",
            "kind": "patience",
            "hidden": True,
            "wake_id": "patience-1",
            "occurrence": 1,
        },
    )
    visible = CustomMessage(
        custom_type=WAKE_PROMPT_MESSAGE_TYPE,
        attribution="user",
        details={"text": "visible wake fire", "wake_id": "w1", "occurrence": 3},
    )
    await transcript.append_messages([hidden, visible])
    batch = [Message.user(f"kept row {index}") for index in range(4)]
    await transcript.append_messages(batch)
    await transcript.append_compaction("summary", batch[0].id, 500)

    rows, pages = _walk(transcript, max_messages=3)
    assert any(page.audit for page in pages), "the walk never entered the audit phase"
    ids = {str(getattr(m, "id", "")) for m in rows}
    assert visible.id in ids
    assert hidden.id not in ids


def _patience_arm_and_read_pairs() -> tuple[list[Message], Message, Message, Message, Message]:
    """The reviewer's R2-1 repro, as product-shaped rows.

    The arm is the shape the product writes when the patience tool runs (a
    text-less assistant row carrying one ``patience`` call, then its tool
    result); the read pair is the CONTROL — an ordinary call/result that must
    keep rendering, so an over-broad filter fails this test too.
    """
    arm_call = Message.assistant(
        "", tool_calls=[ToolCall(id="call-patience", name="patience", arguments={"op": "arm"})]
    )
    arm_result = Message.tool_result(
        ToolResult(
            tool_call_id="call-patience",
            tool_name="patience",
            content=[TextContent(text="armed 5m")],
        )
    )
    read_call = Message.assistant(
        "", tool_calls=[ToolCall(id="call-read", name="read", arguments={"path": "f"})]
    )
    read_result = Message.tool_result(
        ToolResult(
            tool_call_id="call-read",
            tool_name="read",
            content=[TextContent(text="file body")],
        )
    )
    return (
        [arm_call, arm_result, read_call, read_result],
        arm_call,
        arm_result,
        read_call,
        read_result,
    )


@pytest.mark.asyncio
async def test_patience_tool_rows_never_reach_the_display_window(tmp_path: Path) -> None:
    """R2-1: the arm's TOOL ROWS cross the owner→viewer window unless filtered.

    The fire filter beside this one proves the phase subtracted the wake
    delivery; the arm's own call/result pair is a separate shape — a rendered
    ``Message`` (not a custom wake row) — and it painted on the wire (client
    payloads ``tool_calls=[{name:'patience'}]`` / ``tool_name='patience'``)
    until the window builders learned the second shape. Display-only: the
    model's own replay must keep the pair, or the agent cannot see the wait it
    armed.
    """
    transcript = Transcript(tmp_path / "sess")
    pair, arm_call, arm_result, read_call, read_result = _patience_arm_and_read_pairs()
    await transcript.append_messages([Message.user("ask"), Message.assistant("answer")])
    await transcript.append_messages(pair)

    page = window(transcript)
    ids = {str(getattr(m, "id", "")) for m in page.messages}
    assert arm_call.id not in ids and arm_result.id not in ids, "the arm's rows painted"
    assert read_call.id in ids and read_result.id in ids, "the control call was eaten"
    rendered = " ".join(
        (getattr(m, "text", "") or "") + " " + json.dumps(m.model_dump(mode="json"))
        for m in page.messages
    )
    assert "armed 5m" not in rendered and '"patience"' not in rendered
    # Display-only: the model's replay still carries the arm's pair.
    llm_ids = {str(getattr(m, "id", "")) for m in transcript.build_llm_history(through_id=None)}
    assert arm_call.id in llm_ids and arm_result.id in llm_ids


@pytest.mark.asyncio
async def test_patience_tool_rows_are_stripped_from_audit_pages_too(tmp_path: Path) -> None:
    """The audit phase serves stored rows verbatim — the second arm again.

    The pair is appended BEFORE a compaction whose kept window starts after
    it, so reaching it requires the audit phase; the control pair's presence in
    the walked rows proves that phase really was walked.
    """
    transcript = Transcript(tmp_path / "s")
    pair, arm_call, arm_result, read_call, read_result = _patience_arm_and_read_pairs()
    await transcript.append_messages(pair)
    batch = [Message.user(f"kept row {index}") for index in range(4)]
    await transcript.append_messages(batch)
    await transcript.append_compaction("summary", batch[0].id, 500)

    rows, pages = _walk(transcript, max_messages=3)
    assert any(page.audit for page in pages), "the walk never entered the audit phase"
    ids = {str(getattr(m, "id", "")) for m in rows}
    assert read_call.id in ids and read_result.id in ids, "the control call was eaten"
    assert arm_call.id not in ids and arm_result.id not in ids, "the arm's rows painted"


def _quiet_call_and_result() -> tuple[list[Message], Message, Message]:
    """The pair a quiet turn persists (docs/design/quiet-turns.md §5, S1).

    Product-shaped: the text-free assistant row carrying the one ``no_reply``
    call, then its result with the marker S0a stamps in ``details`` — the same
    two rows ``tests/e2e/test_quiet_turns_e2e.py`` finds on disk.
    """
    call = Message.assistant(
        "", tool_calls=[ToolCall(id="call-quiet", name="no_reply", arguments={})]
    )
    result = Message.tool_result(
        ToolResult(
            tool_call_id="call-quiet",
            tool_name="no_reply",
            content=[TextContent(text="Quiet.")],
            details={QUIET_TURN_KEY: True},
        )
    )
    return [call, result], call, result


@pytest.mark.asyncio
async def test_the_quiet_pair_stays_in_the_display_window(tmp_path: Path) -> None:
    """NOT subtracted like a hidden tool's pair: the dashboard needs it (§5).

    The quiet-close rule reads the persisted call as the structural close of
    its settled turn, so the pair must cross the owner→viewer window whole —
    which is why ``no_reply`` is deliberately NOT in ``HIDDEN_TOOL_NAMES``,
    and this is that exclusion's window-level pin. The patience arm appended
    beside it is the control the other way round: the subtractive machinery IS
    running over this transcript, and the quiet pair is deliberately not among
    its inputs. A future change that adds the name to that set fails here.
    """
    transcript = Transcript(tmp_path / "sess")
    quiet_rows, quiet_call, quiet_result = _quiet_call_and_result()
    arm_rows, arm_call, arm_result, _read_call, _read_result = _patience_arm_and_read_pairs()
    await transcript.append_messages([Message.user("ask"), Message.assistant("answer")])
    await transcript.append_messages(quiet_rows)
    await transcript.append_messages(arm_rows[:2])

    page = window(transcript)
    ids = {str(getattr(m, "id", "")) for m in page.messages}
    assert quiet_call.id in ids and quiet_result.id in ids, "the quiet pair was subtracted"
    assert arm_call.id not in ids and arm_result.id not in ids, "the subtractor stopped running"
    # Display-only machinery or not, the model's own replay keeps the pair too.
    llm_ids = {str(getattr(m, "id", "")) for m in transcript.build_llm_history(through_id=None)}
    assert quiet_call.id in llm_ids and quiet_result.id in llm_ids


def _walk(transcript: Transcript, **kwargs):
    """Follow the whole backward chain, returning (rows, pages, audit_pages)."""
    page = window(transcript, **kwargs)
    rows = list(page.messages)
    pages = [page]
    while page.before_token:
        page = window(transcript, before=page.before_token, **kwargs)
        assert page.status == "ok", page.status
        rows[0:0] = list(page.messages)
        pages.append(page)
    return rows, pages


@pytest.mark.asyncio
async def test_model_switch_spends_no_context_or_audit_page_slots(tmp_path):
    transcript = Transcript(tmp_path / "s")

    def switch():
        return CustomMessage(
            custom_type="session_model_switch",
            attribution="system",
            details={"text": format_model_switch_message("test/new", "test/old")},
        )

    older = [Message.user("Earlier question"), Message.assistant("Earlier answer")]
    newer = [Message.user("Current question"), Message.assistant("Current answer")]
    await transcript.append_messages([switch(), *older, switch(), newer[0], switch(), newer[1]])
    await transcript.append_compaction("summary", newer[0].id, 500)
    raw = transcript.path.read_bytes()

    rows, pages = _walk(transcript, max_messages=2)
    assert [row.id for row in pages[0].messages] == [row.id for row in newer]
    assert pages[0].total_message_count == 3  # latest summary + two visible messages
    (audit,) = [page for page in pages if page.audit]
    assert [row.id for row in audit.messages] == [row.id for row in older]
    assert not audit.has_more and audit.before_token is None
    assert [row.id for row in rows if isinstance(row, Message)] == [
        row.id for row in [*older, *newer]
    ]
    assert transcript.path.read_bytes() == raw
    assert b"session_model_switch" in raw


@pytest.mark.asyncio
async def test_chain_terminates_at_the_first_message_row_not_the_compaction_cut(tmp_path):
    """The defect, stated as a test.

    ``before_token`` may become ``None`` only when the journal's first message
    row has been delivered. Terminating at the compaction cut is what made the
    TUI print "start of conversation" above thousands of real rows.
    """
    transcript, written = await _compacted_journal(tmp_path / "s", compactions=3, rows_each=40)
    rows, pages = _walk(transcript, max_messages=30)
    message_rows = [r for r in rows if getattr(r, "custom_type", None) != "compaction_summary"]
    assert message_rows[0].id == written[0].id
    assert pages[-1].before_token is None
    assert any(p.audit for p in pages), "the chain never entered the audit phase"


@pytest.mark.asyncio
async def test_every_row_appears_exactly_once_across_the_chain(tmp_path):
    """Audit completeness: the chain tiles the journal with no gap and no repeat.

    This is the assertion that proves the two phases meet exactly at the
    compaction cut — a page-seam off-by-one shows up here as a missing row or a
    duplicated one rather than as a subtly short transcript nobody notices.
    """
    transcript, written = await _compacted_journal(tmp_path / "s", compactions=3, rows_each=25)
    rows, pages = _walk(transcript, max_messages=20)
    delivered = [r.id for r in rows if getattr(r, "custom_type", None) != "compaction_summary"]
    # Completeness and exactly-once are the contract.
    assert set(delivered) == {m.id for m in written}
    assert len(delivered) == len(set(delivered)) == len(written)

    # Global order is NOT asserted, and the reason is a pre-existing property
    # of the context phase rather than a concession: the latest compaction's
    # ``preserved_user_turns`` are re-emitted at the HEAD of the model's replay
    # under their original ids, so that one row is displayed where compaction
    # put it rather than at its journal position. The audit phase suppresses
    # its own in-place copy so the row is delivered once instead of twice (the
    # duplicate-id hazard). Within the audit phase itself, order is journal
    # order, and that IS asserted.
    # ``_walk`` collects pages newest-first, so reverse to read the audit phase
    # in the order a reader scrolling upward actually assembles it.
    audit_rows = [
        r.id
        for page in reversed(pages)
        if page.audit
        for r in page.messages
        if getattr(r, "custom_type", None) != "compaction_summary"
    ]
    order = {m.id: index for index, m in enumerate(written)}
    positions = [order[row_id] for row_id in audit_rows]
    assert positions == sorted(positions)


@pytest.mark.asyncio
async def test_audit_paging_does_not_move_the_context_derived_counts(tmp_path):
    """``total_message_count``/``theme_turn_count`` stay CONTEXT-scoped.

    The TUI reads the first as a monotonic context-growth signal for its
    presentation cache and the second as the retitle growth gate. Inflating
    either by the audit depth would invalidate every cached presentation and
    re-fire retitling across every session on the machine.
    """
    transcript, _ = await _compacted_journal(tmp_path / "s", compactions=2, rows_each=20)
    first = window(transcript, max_messages=15)
    _rows, pages = _walk(transcript, max_messages=15)
    audit_pages = [p for p in pages if p.audit]
    assert audit_pages
    for page in audit_pages:
        assert page.total_message_count == 0
        assert page.theme_turn_count == 0
        assert page.opener_text == ""
    # And the context page's own counts are untouched by the audit phase.
    assert first.total_message_count == len(transcript.build_llm_history())


@pytest.mark.asyncio
async def test_an_audit_token_resets_after_a_compaction_bumps_the_generation(tmp_path):
    """An outstanding audit cursor must not survive the journal changing.

    The cursor names an entry id rather than an offset precisely because
    ``compact_file`` rewrites the file; a generation bump invalidates it into
    ``reset`` so the viewer re-syncs instead of paging a stale coordinate space.
    """
    transcript, written = await _compacted_journal(tmp_path / "s", compactions=2, rows_each=20)
    page = window(transcript, max_messages=15)
    while page.before_token and not page.audit:
        page = window(transcript, before=page.before_token, max_messages=15)
    assert page.audit and page.before_token
    await transcript.append_compaction("later cut", written[-1].id, 500)
    assert window(transcript, before=page.before_token, max_messages=15).status == "reset"


@pytest.mark.asyncio
async def test_a_tool_call_and_its_result_never_split_across_an_audit_page(tmp_path):
    """A result is drawn on its call's card; a page may not open on one."""
    directory = tmp_path / "s"
    transcript = Transcript(directory)
    rows = []
    for index in range(12):
        call = Message.assistant(
            f"calling {index}",
            tool_calls=[ToolCall(id=f"call-{index}", name="probe", arguments={})],
        )
        result = Message.tool_result(
            ToolResult(
                tool_call_id=f"call-{index}",
                tool_name="probe",
                content=[TextContent(text=f"done {index}")],
            )
        )
        rows.extend([Message.user(f"ask {index}"), call, result])
    await transcript.append_messages(rows)
    await transcript.append_compaction("cut", rows[-1].id, 500)
    await transcript.append_messages([Message.user("after")])

    _all_rows, pages = _walk(transcript, max_messages=4)
    for page in pages:
        if not page.messages:
            continue
        first = page.messages[0]
        assert getattr(first, "role", None) != "tool", f"page opens on a tool result: {first.id}"


@pytest.mark.asyncio
async def test_a_journal_without_compaction_still_terminates_where_it_always_did(tmp_path):
    """No compaction means no audit phase: unchanged behaviour, unchanged copy."""
    transcript = Transcript(tmp_path / "s")
    messages = [Message.user(f"row {index}") for index in range(50)]
    await transcript.append_messages(messages)
    rows, pages = _walk(transcript, max_messages=20)
    assert [r.id for r in rows] == [m.id for m in messages]
    assert not any(p.audit for p in pages)
    assert not any(p.audit_available for p in pages)


@pytest.mark.asyncio
async def test_the_audit_chain_advances_even_when_a_page_delivers_no_rows(tmp_path):
    """Forward progress is a property of the WINDOW, not of the rows kept.

    An audit page can legitimately deliver nothing: every row in its window was
    a preserved user turn the context phase already re-emitted at its head, so
    the audit copy is suppressed to avoid a duplicate id. If the next cursor
    were minted from the surviving rows, such a page would re-mint the cursor
    it was fetched with and the chain would spin on one window forever.

    Found on a real 231 MB journal, where it presented as a hang rather than as
    a wrong answer — which is why the assertion is a bounded loop.
    """
    directory = tmp_path / "s"
    transcript = Transcript(directory)
    # A run of user turns, ALL of which the compaction preserves. Their audit
    # copies are therefore all suppressed, so some audit window is empty.
    preserved = [Message.user(f"preserved {index}") for index in range(12)]
    await transcript.append_messages(preserved)
    later = [Message.assistant(f"later {index}") for index in range(30)]
    await transcript.append_messages(later)
    await transcript.append_compaction(
        "summary",
        later[-1].id,
        500,
        preserved_user_turns=[{"id": m.id, "text": m.text} for m in preserved],
    )
    await transcript.append_messages([Message.user("after the cut")])

    page = window(transcript, max_messages=4)
    seen_cursors = set()
    for _ in range(200):  # bounded: a stalled chain must fail, not hang
        token = page.before_token
        if not token:
            break
        assert token not in seen_cursors, "the audit chain re-issued a cursor"
        seen_cursors.add(token)
        page = window(transcript, before=token, max_messages=4)
        assert page.status == "ok"
    else:
        raise AssertionError("the audit chain did not terminate")
    assert page.before_token is None


@pytest.mark.asyncio
async def test_a_superseded_compaction_row_above_the_cut_renders_no_marker(tmp_path):
    """Repeated compaction leaves compaction rows INSIDE the kept suffix.

    Review round 1 (R2) read the omission of these as unreachable markers. It is
    the opposite: each names a boundary the latest compaction already moved, so
    the seam it describes no longer exists in the rendered transcript. Rendering
    them would place ``COMPACTION_MARKER_NOTICE`` — which claims the history
    above it is outside the model's context — above rows the model can still
    see, reintroducing the inversion D1 fixed.

    Pinned because the tempting "fix" (emit them from the context phase) also
    breaks the byte-identical guard below and pushes each marker's
    ``preserve_data`` into the model's own context.
    """
    directory = tmp_path / "s"
    transcript = Transcript(directory)
    rows = [Message.user(f"row {index}") for index in range(40)]
    await transcript.append_messages(rows)
    # Two compactions whose kept windows OVERLAP, so the earlier compaction row
    # ends up at or above the later one's cut — the shape the real journal
    # reaches by compacting repeatedly against a short kept suffix.
    superseded = await transcript.append_compaction("older summary", rows[20].id, 500)
    latest = await transcript.append_compaction("latest summary", rows[30].id, 500)

    entries = transcript.entries()
    cut = context_cut_index(entries, quiet=True)
    positions = {entry.id: index for index, entry in enumerate(entries)}
    # THE STARTING STATE MUST BE REACHABLE, not merely arranged: assert the
    # superseded row really does sit at/above the cut, or this test passes
    # while exercising nothing.
    assert positions[superseded.id] >= cut, "fixture did not reproduce a superseded marker"
    assert positions[latest.id] >= cut

    _, pages = _walk(transcript, max_messages=15)
    marker_ids = [
        row.id
        for page in pages
        for row in page.messages
        if getattr(row, "custom_type", None) == "compaction_summary"
    ]
    assert latest.id in marker_ids, "the live seam must still be rendered"
    assert superseded.id not in marker_ids, (
        "a superseded compaction row was rendered as a seam; its notice would "
        "claim the rows above it are outside the model's context, but they are "
        "still in the kept window"
    )


@pytest.mark.asyncio
async def test_emitting_superseded_markers_would_break_the_context_replay_guard(tmp_path):
    """Why R2's suggested route is rejected, asserted rather than argued.

    The PR's central regression guard is that ``mode="context"`` stays
    byte-for-byte what ``build_llm_history`` always produced. A context phase
    that also emitted the superseded markers would violate exactly that.
    """
    directory = tmp_path / "s"
    transcript = Transcript(directory)
    rows = [Message.user(f"row {index}") for index in range(40)]
    await transcript.append_messages(rows)
    superseded = await transcript.append_compaction("older summary", rows[20].id, 500)
    await transcript.append_compaction("latest summary", rows[30].id, 500)

    entries = transcript.entries()
    assert {e.id for e in entries} >= {superseded.id}
    replayed = replay_entries(entries, None, mode="context")
    assert [m.model_dump() for m in replayed] == [
        m.model_dump() for m in transcript.build_llm_history()
    ]
    # Exactly ONE marker at the head: the live seam.
    markers = [m for m in replayed if getattr(m, "custom_type", None) == "compaction_summary"]
    assert len(markers) == 1 and markers[0].id != superseded.id


@pytest.mark.asyncio
async def test_full_required_hands_back_an_audit_cursor_and_the_reader_adopts_it(tmp_path):
    """The DOMINANT real path into the audit phase, which had no coverage.

    All eight reference journals reach audit through this escalation rather
    than through a plain context drain: a group larger than the frame budget
    returns ``full_required``, the reader replays the model's history locally,
    and that replay stops at the context cut. The audit cursor returned
    alongside the escalation is the only way back to the pre-compaction rows,
    so a regression here silently restores the original defect for every
    compacted session while every other test stays green (review round 1, R3).
    """
    directory = tmp_path / "s"
    transcript = Transcript(directory)
    early = [Message.user(f"early {index}") for index in range(6)]
    await transcript.append_messages(early)
    cut_row = Message.user("cut row")
    await transcript.append_message(cut_row)
    await transcript.append_compaction("summary", cut_row.id, 500)
    # One group larger than the whole frame budget, which is what forces the
    # escalation rather than an ordinary page.
    await transcript.append_message(Message.assistant("oversized prose " * 100_000))

    page = window(transcript)
    # Reachability of the starting state, again asserted rather than assumed:
    # this must be the REAL escalation, carrying a REAL audit cursor.
    assert page.status == "full_required", page.status
    assert page.audit_available is True
    assert page.before_token, "the escalation dropped the audit cursor"

    # The reader's half: adopting that cursor must leave the chain live.
    remote = AttachedSession.__new__(AttachedSession)
    remote._display_history = page
    # The state a reader is REALLY in at this moment, not a convenient one:
    # ``materialize_history`` has just replayed the model's history in full, so
    # the context half is hydrated and only the audit half is outstanding.
    # ``history_before_token`` returns None unless BOTH are set, so getting
    # either wrong would hide the regression this test exists to catch.
    remote._history_hydrated = True
    remote._audit_exhausted = True
    assert remote.history_before_token is None, (
        "fixture is not in the post-escalation state: the chain must look "
        "exhausted BEFORE the cursor is adopted, or adopting it proves nothing"
    )
    remote._adopt_audit_cursor(page.before_token)
    assert remote.history_before_token == page.before_token
    assert remote._audit_exhausted is False
    assert remote._display_history.has_more is True
    assert remote._display_history.audit_available is True

    # And the adopted cursor actually fetches pre-compaction rows.
    resumed = window(transcript, before=page.before_token)
    assert resumed.status == "ok"
    assert resumed.audit is True
    assert {row.id for row in resumed.messages} & {row.id for row in early}


@pytest.mark.asyncio
async def test_an_empty_kept_suffix_pages_the_audit_tail_and_terminates(tmp_path):
    """``_AUDIT_TAIL_CURSOR``: the cut lands PAST the journal's last row.

    ``context_cut_index`` returns ``len(entries)`` when the newest compaction
    row carries no ``first_kept_entry_id``, so there is no entry id at the cut
    for the first audit cursor to name and the sentinel stands in for one. A
    regression here is a HUNG chain rather than a wrong answer (review round 1,
    R5).

    REACHABILITY, stated honestly because it decides what this test is worth:
    the CURRENT writer cannot produce this row. ``append_compaction`` takes
    ``first_kept_entry_id: str`` as a required argument and always records it,
    and a scan of 401 real session journals found 280 compaction rows with the
    field and none without. So the sentinel is defensive — it covers a journal
    written by a build predating the field, which is exactly the mixed-build
    situation this PR's capability negotiation exists for. The row is therefore
    appended through ``_append``, the same primitive ``append_compaction`` uses,
    rather than by passing a bogus id to the public writer: an unresolvable id
    is a DIFFERENT branch (it returns 0 and replays everything), and using it
    here would silently test the wrong path.
    """
    directory = tmp_path / "s"
    transcript = Transcript(directory)
    rows = [Message.user(f"row {index}") for index in range(8)]
    await transcript.append_messages(rows)
    await transcript._append(ENTRY_COMPACTION, {"summary": "summary", "tokens_before": 500})

    entries = transcript.entries()
    cut = context_cut_index(entries, quiet=True)
    assert cut == len(entries), "fixture did not reproduce an empty kept suffix"
    # And the sentinel is genuinely the cursor in play, not merely the state.
    assert _audit_entry_cursor(transcript) == _AUDIT_TAIL_CURSOR

    walked, pages = _walk(transcript, max_messages=30)
    assert any(p.audit for p in pages), "the tail cursor never entered the audit phase"
    assert pages[-1].before_token is None, "the chain did not terminate"
    delivered = {row.id for row in walked}
    assert delivered >= {row.id for row in rows}, "audit tail paging lost rows"


# ---------------------------------------------------------------------------
# The escalation arm is placement-blind: a remote reader must not replay here
# ---------------------------------------------------------------------------


class _EscalationOnlyClient:
    """The transport, and the ONLY stub: every serve returns the escalation page.

    ``_fetch_history_page`` is the single seam every page read crosses, and a
    ``full_required`` answer is the OWNER's own (the real wire reached it in
    QA's pilot: the owner answers the escalation for a page whose next group is
    oversized). So the wire half is not what this cell tests — the READER's
    half is, which is the half MAJOR-1 (PR #1756, agent review round 1) proved
    was placement-blind.
    """

    def __init__(self, page: DisplayHistoryWindow) -> None:
        self._page = page

    async def history_page(self, before: str, anchor: str = "") -> Any:  # noqa: ARG002
        return self._page


class _PlacedOwner:
    """The one thing ``runtime_locality`` reads: a placement, on a device."""

    def __init__(self, mode: PlacementMode) -> None:
        self.placement = SessionPlacement(mode=mode, network_id="n_test", home_device="dev_b")


def _reader_facade(
    root: Path,
    session_id: str,
    *,
    held: DisplayHistoryWindow,
    served: DisplayHistoryWindow,
    owner: Any,
) -> AttachedSession:
    """A reader mid-escalation, assembled by position rather than convenience.

    The state mirrors the real caller (``load_older_display_page`` →
    ``materialize_history``) at the moment the escalation arrives: the HELD
    window is the ordinary page the reader was paging from (its
    ``snapshot_token`` is what a full replay would walk), the SERVED page is
    the owner's escalation, the model replay is NOT hydrated, and ``owner``
    decides placement alone — ``None`` is this machine, which is the state
    ``__new__`` facades carry (``runtime_locality``'s own no-owner arm).
    ``session_id`` must equal the windows' ``conversation_id``: every serve
    validates the two against each other.
    """
    reader = AttachedSession.__new__(AttachedSession)
    reader._config_dir = root
    reader._session_id = session_id
    reader._display_history = held
    reader._history_hydrated = False
    reader._audit_exhausted = False
    reader._history_ids = set()
    reader._live_history = {}
    reader._client = cast(Any, _EscalationOnlyClient(served))
    if owner is not None:
        reader._owner = owner
    return reader


@pytest.mark.asyncio
async def test_a_remote_reader_refuses_the_full_replay_escalation_without_a_corpse(
    tmp_path: Path,
) -> None:
    """MAJOR-1 (PR #1756 round 1): the arm is placement-keyed, and a refusal.

    ``full_required`` means "replay the model's history LOCALLY" — for a
    session on another device that is the one read §3.4 refuses. The arm ran
    anyway: it constructed a non-deferred ``Transcript`` at
    ``config/sessions/<id>/`` (materialising the bare ``created_at.json``
    corpse on a device that owns nothing) and then failed the fetch with
    ``ValueError: history cursor is no longer retained`` from the replay over
    bytes that never held the cursor. This cell drives the reader's own call
    path (``load_older_display_page``) for both placements: the remote reader
    refuses BEFORE any construction, and the local reader still replays — if
    the guard keyed on anything but placement, the escalation would break
    where it was designed to be.
    """
    session_id = "window-test"  # the helper's conversation_id, validated per serve
    owner_root = tmp_path / "owner"
    viewer_root = tmp_path / "viewer"
    directory = owner_root / "sessions" / session_id
    transcript = Transcript(directory)
    # The group that forces the escalation: one user row whose JSON frame
    # alone exceeds the wire budget (QA seeded the same shape live).
    await transcript.append_message(Message.user("oversized required prose " * 40_000))
    await transcript.append_messages([Message.user("small one"), Message.assistant("small reply")])
    held = window(transcript)
    assert held.status == "ok", held.status
    assert held.snapshot_token, "the held window is the state a full replay walks"
    served = window(transcript, before=held.before_token)
    assert served.status == "full_required", served.status

    remote = _reader_facade(
        viewer_root, session_id, held=held, served=served, owner=_PlacedOwner("peer")
    )
    with pytest.raises(RuntimeError) as refusal:
        await remote.load_older_display_page()
    assert "too large to serve over" in str(refusal.value), refusal.value
    assert not (
        viewer_root / "sessions" / session_id
    ).exists(), "the refusal path materialised a session directory — the corpse class"
    assert not viewer_root.exists(), "a read that refuses wrote on the viewing device"
    assert not remote._history_hydrated

    # THE ARM STILL WORKS WHERE IT WAS DESIGNED TO BE: a local placement replays
    # from the transcript on this device and hydrates.
    local = _reader_facade(owner_root, session_id, held=held, served=served, owner=None)
    rows = await local.load_older_display_page()
    assert rows, "the local escalation returned no rows"
    assert local._history_hydrated
    assert (directory / "transcript.jsonl").exists()


@pytest.mark.asyncio
async def test_the_opener_skips_a_harness_injected_first_row(tmp_path):
    """The opener TITLES the conversation, so it must be a row a person wrote.

    A transcript an older build wrote can begin with a leaked failover notice —
    the rendered copy of a live-only ``CustomMessage``, stamped
    ``harness_injected``. Taking it as the opener names the session "[model
    switch] You are now running as …", which is the user-visible form of the
    leak. The scan therefore keys on the stamp, not on the role alone, through
    the shared decision in ``harness/rows.py`` — the same helper the TUI's own
    provisional-name scan uses, so the two cannot disagree.
    """
    transcript = Transcript(tmp_path / "s")
    notice = format_model_switch_message(
        "zai/glm-5.3",
        "anthropic/claude-opus-5",
        reason="anthropic quota exhausted (0% remaining)",
        transient=True,
    )
    await transcript.append_message(
        Message(
            role="user",
            content=[TextContent(text=notice)],
            provider_payload={RENDERED_INJECTION_KEY: True},
        )
    )
    await transcript.append_message(Message.user("fix the login redirect loop"))

    page = window(transcript)
    assert page.opener_text == "fix the login redirect loop"


@pytest.mark.asyncio
@pytest.mark.parametrize("human", [None, "Please investigate the tool warning"])
async def test_the_opener_skips_legacy_recovery_messages(tmp_path, human):
    from local_operator.harness.chrome_prompts import (
        MISSING_ARGUMENTS_RECOVERY_PROMPT,
        REPEATED_TOOL_ERRORS_RECOVERY_PROMPT,
    )

    transcript = Transcript(tmp_path / "s")
    await transcript.append_messages(
        [
            Message.user(MISSING_ARGUMENTS_RECOVERY_PROMPT),
            Message.user(REPEATED_TOOL_ERRORS_RECOVERY_PROMPT),
        ]
        + ([Message.user(human)] if human else [])
    )
    assert window(transcript).opener_text == (human or "")


@pytest.mark.asyncio
async def test_the_opener_still_takes_a_real_first_row(tmp_path):
    """Negative control: with nothing injected, the opener is the first row."""
    transcript = Transcript(tmp_path / "s")
    await transcript.append_message(Message.user("fix the login redirect loop"))

    assert window(transcript).opener_text == "fix the login redirect loop"


@pytest.mark.asyncio
async def test_the_opener_and_the_retitle_unit_skip_a_carried_notice(tmp_path):
    """QA Q3 / reviewer m1: a harness notice must not title the conversation.

    On the reported session the opener read the ELISION notice's own prose
    ("[... harness-injected message(s) ... were not authored by the user]"), and
    a marker's carried notice copies inflated ``theme_turn_count`` — the unit the
    TUI's retitle gate reads — by eight. Both are harness words, and the two
    decisions have to agree with the rows the fold paints, which hide them.

    ``total_message_count`` stays exactly counted: it is the unit the reader's
    paging is checked against, so it must keep counting the rows DELIVERED.
    """
    directory = tmp_path / "s"
    transcript = Transcript(directory)
    rows = [Message.user(f"row {index}") for index in range(4)]
    await transcript.append_messages(rows)
    await transcript.append_compaction(
        "summary",
        rows[-1].id,
        500,
        preserved_user_turns=[
            {"id": "legacy-notice", "text": LEGACY_NOTICE},
            {"id": "mine", "text": "fix the login redirect loop"},
        ],
        preserved_turns_cap=100_000,
    )

    page = window(transcript)

    assert page.opener_text == "fix the login redirect loop"
    # The paging invariant is untouched: the total is the canonical replay's
    # row count, notice rows included.
    assert page.total_message_count == len(transcript.build_llm_history())
    # …and the theme unit counts conversation turns, not the notices among them.
    history = transcript.build_llm_history()
    assert page.theme_turn_count == sum(
        1
        for message in history
        if getattr(message, "role", "") in ("user", "assistant")
        and not is_harness_notice_row(message)
    )


# ---------------------------------------------------------------------------
# The ask gate's divert rows
# ---------------------------------------------------------------------------

_ASK_MARKER = {"ask_gate": {"hidden": True, "verdict": "clear", "reason": "plainly best"}}


def _diverted_ask_and_read_pairs() -> tuple[list[Message], Message, Message, Message, Message]:
    """The design's shapes: a diverted ask pair, and an ordinary control pair.

    The divert is written exactly as the product writes it — a text-less
    assistant row carrying the ``ask`` call, its marked result (the marker
    lives in ``provider_payload.details``), and NOTHING else a client could
    render. The read pair is the CONTROL: an over-broad filter fails this test
    too.
    """
    ask_call = Message.assistant(
        "",
        tool_calls=[ToolCall(id="call-ask", name="ask", arguments={"questions": []})],
    )
    ask_result = Message.tool_result(
        ToolResult(
            tool_call_id="call-ask",
            tool_name="ask",
            content=[TextContent(text="[Ask clearance] No question was put to the user.")],
            details={"ask_gate": {"hidden": True, "verdict": "clear", "reason": "plainly best"}},
        )
    )
    read_call = Message.assistant(
        "", tool_calls=[ToolCall(id="call-read", name="read", arguments={"path": "f"})]
    )
    read_result = Message.tool_result(
        ToolResult(
            tool_call_id="call-read",
            tool_name="read",
            content=[TextContent(text="file body")],
        )
    )
    return (
        [ask_call, ask_result, read_call, read_result],
        ask_call,
        ask_result,
        read_call,
        read_result,
    )


@pytest.mark.asyncio
async def test_diverted_ask_rows_never_reach_the_display_window(tmp_path: Path) -> None:
    """A diverted ask leaves NO trace on any viewer build (design §3 row 4).

    Both of its rows are subtracted owner-side — the marked result AND the
    call chip — because a client that predates the marker cannot read it and
    would otherwise paint an unsettled ``ask`` row or the decision note as a
    receipt. Display-only: the model's own replay keeps the pair, or the agent
    cannot read the note.
    """
    transcript = Transcript(tmp_path / "sess")
    pair, ask_call, ask_result, read_call, read_result = _diverted_ask_and_read_pairs()
    await transcript.append_messages([Message.user("deploy"), Message.assistant("on it")])
    await transcript.append_messages(pair)

    page = window(transcript)
    ids = {str(getattr(m, "id", "")) for m in page.messages}
    assert ask_call.id not in ids and ask_result.id not in ids, "the divert's rows painted"
    assert read_call.id in ids and read_result.id in ids, "the control call was eaten"
    rendered = " ".join(
        (getattr(m, "text", "") or "") + " " + json.dumps(m.model_dump(mode="json"))
        for m in page.messages
    )
    assert "[Ask clearance]" not in rendered and "ask_gate" not in rendered
    # Display-only: the model's replay still carries the pair (the note must
    # reach the agent).
    llm_ids = {str(getattr(m, "id", "")) for m in transcript.build_llm_history(through_id=None)}
    assert ask_call.id in llm_ids and ask_result.id in llm_ids


@pytest.mark.asyncio
async def test_diverted_ask_rows_are_stripped_from_audit_pages_too(tmp_path: Path) -> None:
    """The audit phase serves stored rows verbatim — the second arm.

    The pair is appended BEFORE a compaction whose kept window starts after
    it, so reaching it requires the audit phase; the control pair's presence
    in the walked rows proves that phase really was walked.
    """
    transcript = Transcript(tmp_path / "s")
    pair, ask_call, ask_result, read_call, read_result = _diverted_ask_and_read_pairs()
    await transcript.append_messages(pair)
    batch = [Message.user(f"kept row {index}") for index in range(4)]
    await transcript.append_messages(batch)
    await transcript.append_compaction("summary", batch[0].id, 500)

    rows, pages = _walk(transcript, max_messages=3)
    assert any(page.audit for page in pages), "the walk never entered the audit phase"
    ids = {str(getattr(m, "id", "")) for m in rows}
    assert read_call.id in ids and read_result.id in ids, "the control call was eaten"
    assert ask_call.id not in ids and ask_result.id not in ids, "the divert's rows painted"


@pytest.mark.asyncio
async def test_the_entry_time_join_is_total_over_carried_rows_only(tmp_path: Path) -> None:
    """The join covers exactly what the page carries, and no more.

    TWO RULES IN ONE ASSERTION. Total over the carried rows: a wire row's true
    entry time must resolve wherever the page carries it, or the desktop bridge
    has nothing to stamp it with. ABSENT for a SUBTRACTED row: the display
    replay drops hidden wake deliveries, and a dropped row must appear in
    NEITHER the message list NOR the join — a joinless id would invite a reader
    to invent an instant for a row it never received.
    """
    from local_operator.harness.wake import WAKE_PROMPT_MESSAGE_TYPE

    transcript = Transcript(tmp_path / "s")
    await transcript.append_messages([Message.user("ask"), Message.assistant("answer")])
    hidden = CustomMessage(
        custom_type=WAKE_PROMPT_MESSAGE_TYPE,
        attribution="user",
        details={
            "text": "hidden patience fire",
            "kind": "patience",
            "hidden": True,
            "wake_id": "patience-1",
            "occurrence": 1,
        },
    )
    visible = CustomMessage(
        custom_type=WAKE_PROMPT_MESSAGE_TYPE,
        attribution="user",
        details={"text": "visible wake fire", "wake_id": "w1", "occurrence": 3},
    )
    await transcript.append_messages([hidden, visible])

    page = window(transcript)
    carried = {str(getattr(message, "id", "")) for message in page.messages}
    assert carried, "the fixture served no rows, so totality would be vacuous"
    assert visible.id in carried
    assert hidden.id not in carried
    assert set(page.entry_times) == carried

    # The values are the JOURNAL's own times, not a clock read here: that is the
    # whole point of shipping the join rather than letting a reader stamp a row.
    journal = {entry.id: entry.ts for entry in transcript.entries()}
    for row_id in carried:
        assert page.entry_times[row_id] == journal[row_id]
    assert hidden.id not in page.entry_times, "a subtracted row was given an instant"


@pytest.mark.asyncio
async def test_wire_payload_honours_the_entry_time_negotiation(tmp_path: Path) -> None:
    """``wire_payload`` is the shared serializer, so its strip is pinned here.

    The three server routes call the strip directly or through this helper; the
    helper is the one place a future route is most likely to be wired to, and
    the failed-attach hazard applies to it exactly as to the audit fields.
    """
    transcript = Transcript(tmp_path / "s")
    await transcript.append_messages([Message.user("row")])
    page = window(transcript)

    kept = wire_payload(page, audit_capable=True, entry_times_capable=True)
    assert kept["entry_times"], "the join must ride for a viewer that negotiated"

    stripped = wire_payload(page, audit_capable=True, entry_times_capable=False)
    assert "entry_times" not in stripped
    # The default matters: a caller that has not been taught the new argument
    # (an out-of-tree caller, a stale test helper) must produce the SAFE bytes.
    assert "entry_times" not in wire_payload(page, audit_capable=True)


@pytest.mark.asyncio
async def test_provider_only_display_window_restores_within_budget_and_omits_when_over_budget(
    tmp_path: Path,
) -> None:
    """Provider-only pages restore cards for capable viewers and omit empty null envelopes."""
    transcript = Transcript(tmp_path / "provider-only")
    card = '```lop-ui\n{"type":"provider-login","target":{"kind":"mcp_plugin","id":"notion"}}\n```'
    msg = Message.assistant(f"Sign in to Notion.\n\n{card}\nThen retry.")
    msg._inline_ui_source_version = 1
    await transcript.append_messages([Message.user("Check Notion"), msg])

    capable_page = window(
        transcript,
        inline_ui_sidecars=True,
        inline_ui_provider_login=True,
    )
    base_page = window(
        transcript,
        inline_ui_sidecars=True,
        inline_ui_provider_login=False,
    )
    assert base_page.inline_ui is None
    assert "inline_ui" not in base_page.model_dump(mode="json")
    assert capable_page.inline_ui is not None
    widgets = capable_page.inline_ui["messages"][msg.id]["widgets"]
    assert [widget["payload"]["type"] for widget in widgets] == ["provider-login"]

    # Over-budget: set max_wire_bytes so the page itself fits with headroom, but
    # the provider-only sidecar does not. Neither viewer may observe a bogus
    # null-retraction envelope.
    plain_bytes = len(json.dumps(base_page.model_dump(mode="json")).encode())
    tight_wire = plain_bytes + 8192 + 32
    over_capable = window(
        transcript,
        inline_ui_sidecars=True,
        inline_ui_provider_login=True,
        max_wire_bytes=tight_wire,
    )
    over_base = window(
        transcript,
        inline_ui_sidecars=True,
        inline_ui_provider_login=False,
        max_wire_bytes=tight_wire,
    )
    assert over_capable.inline_ui is None
    assert over_base.inline_ui is None
    assert "inline_ui" not in over_capable.model_dump(mode="json")
