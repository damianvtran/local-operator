"""Human message edit, slices S1 (wire + capability) and S2 (feed + ref grammar).

Client design: docs/design/team-bridge-message-edit-client.md §3, §4, §8.
Everything here ships DARK: the hub's ``message_edit`` capability gates the
``accept=message_edited`` opt-in, and an edit ref never reaches the queue while
it is off. Agents can never edit: there is no tool op and the client method has
no actor parameter. The desktop route's half lives in
``tests/unit/server/test_desktop_team_bridge.py``.
"""

from __future__ import annotations

import inspect
import json
from pathlib import Path
from typing import Any

import httpx
import pytest
from pydantic import ValidationError

from local_operator.team_bridge import client as tb_client
from local_operator.team_bridge import pull
from local_operator.team_bridge.client import (
    BridgeRefusal,
    message_edit_advertised,
    message_edit_capability,
)
from local_operator.team_bridge.connector.wake import parse_event_ref
from local_operator.team_bridge.types import (
    CONVERSATION_FEED_KIND,
    CONVERSATION_FEED_TYPE,
    ConversationFeedRef,
    TeamBridgeTypeError,
    feed_seq,
    parse_conversation_ref_value,
    project_events_batch,
)
from tests.unit.team_bridge.test_client import _err, _make_client, _ok
from tests.unit.team_bridge.test_pull import FakeWire, _setup

asyncio = pytest.mark.asyncio

CID = "bcv_abc12345"
ORIGINAL = "bcmsg_orig01"
REVISION = "bcmsg_rev002"
PREFIX = f"{CONVERSATION_FEED_TYPE}:{CONVERSATION_FEED_KIND}="
ON_BLOCK = {
    "version": 1,
    "enabled": True,
    "window_seconds": 86400,
    "revisions_read": True,
    "human_session_required": False,
}


@pytest.fixture(autouse=True)
def _isolated_memo(monkeypatch: pytest.MonkeyPatch) -> None:
    # The memo is process-wide by design; every cell starts from "unknown".
    monkeypatch.setattr(tb_client, "_MESSAGE_EDIT_SUPPORT", {})
    monkeypatch.setattr(tb_client, "org_oauth_destination_allowed", lambda base: True)


# -- S1: capability -----------------------------------------------------------


@pytest.mark.parametrize(
    "block",
    [
        None,  # absent
        {**ON_BLOCK, "version": True},
        {**ON_BLOCK, "version": "1"},
        {**ON_BLOCK, "version": 2},
        {**ON_BLOCK, "enabled": "true"},
        {**ON_BLOCK, "enabled": 1},
        {**ON_BLOCK, "enabled": False},
        {**ON_BLOCK, "window_seconds": 0},
        {**ON_BLOCK, "window_seconds": -1},
        {**ON_BLOCK, "window_seconds": True},
        {**ON_BLOCK, "window_seconds": "86400"},
        {k: v for k, v in ON_BLOCK.items() if k != "window_seconds"},
        "on",
    ],
)
def test_message_edit_capability_strict_matrix(block: Any) -> None:
    payload: dict[str, Any] = {"available": True}
    if block is not None:
        payload["message_edit"] = block
    assert message_edit_capability(payload) is None


def test_message_edit_capability_exact_block_is_on() -> None:
    assert message_edit_capability({"message_edit": ON_BLOCK}) == {
        "version": 1,
        "enabled": True,
        "window_seconds": 86400,
        "revisions_read": True,
    }
    # Truthy non-booleans on the optional flags are dropped, never granted.
    loose = {**ON_BLOCK, "revisions_read": "yes", "human_session_required": 1}
    assert message_edit_capability({"message_edit": loose}) == {
        "version": 1,
        "enabled": True,
        "window_seconds": 86400,
    }
    assert message_edit_capability(None) is None


# -- S1: client method --------------------------------------------------------


def test_conversation_message_edit_has_no_actor_parameter() -> None:
    params = inspect.signature(tb_client.TeamBridgeClient.conversation_message_edit).parameters
    assert not {name for name in params if "actor" in name or "endpoint" in name}
    assert set(params) == {
        "self",
        "conversation_id",
        "message_id",
        "body",
        "expected_revision",
        "client_ref",
        "expected_body_sha256",
        "tenant_id",
        "access",
        "expected_account_id",
    }


@asyncio
async def test_conversation_message_edit_wire_shape() -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return _ok({"message": {"id": ORIGINAL}, "revision": {"revision": 2}})

    client = _make_client(handler)
    result = await client.conversation_message_edit(
        CID,
        ORIGINAL,
        body="  corrected\n",
        expected_revision=1,
        client_ref="edit_1",
        tenant_id="tnt_1",
        expected_account_id="acc_1",
    )
    assert result["revision"] == {"revision": 2}
    assert len(seen) == 1
    sent = seen[0]
    assert sent.method == "PATCH"
    assert sent.url.path == f"/v1/messaging/conversations/{CID}/messages/{ORIGINAL}"
    assert not sent.url.query
    # Exact bytes, unnormalized; no actor on the wire.
    assert json.loads(sent.content) == {
        "body": "  corrected\n",
        "expected_revision": 1,
        "client_ref": "edit_1",
        "tenant_id": "tnt_1",
    }
    await client.conversation_message_edit(
        CID, ORIGINAL, body="x", expected_revision=2, client_ref="e2", expected_body_sha256="a" * 64
    )
    assert json.loads(seen[-1].content) == {
        "body": "x",
        "expected_revision": 2,
        "client_ref": "e2",
        "expected_body_sha256": "a" * 64,
    }


@asyncio
async def test_conversation_message_edit_wrong_owner_never_dispatches() -> None:
    seen: list[httpx.Request] = []
    client = _make_client(lambda request: seen.append(request))
    with pytest.raises(BridgeRefusal) as info:
        await client.conversation_message_edit(
            CID,
            ORIGINAL,
            body="x",
            expected_revision=1,
            client_ref="e",
            tenant_id="tnt_1",
            expected_account_id="acc_other",
        )
    assert info.value.code == "account_mismatch"
    assert not seen


@pytest.mark.parametrize(
    "status,code,details",
    [
        (403, "edit_not_permitted", {"rule": "agent_actor"}),
        (403, "edit_not_permitted", {"rule": "not_author"}),
        (409, "edit_window_closed", None),
        (409, "edit_conflict", {"current_revision": 3}),
    ],
)
@asyncio
async def test_client_edit_refusals_pass_through(status: int, code: str, details: Any) -> None:
    client = _make_client(lambda request: _err(status, code, details=details))
    with pytest.raises(BridgeRefusal) as info:
        await client.conversation_message_edit(
            CID, ORIGINAL, body="x", expected_revision=1, client_ref="e"
        )
    assert (info.value.http_status, info.value.code) == (status, code)
    assert info.value.details == (details or {})


# -- S1: agent authorship refusal --------------------------------------------


def test_bridge_tool_has_no_edit_op() -> None:
    from local_operator.team_bridge import tool

    for ops in (tool.CHANNEL_OPS, tool.OWNER_ACT_OPS, tool.BRIDGE_OPS):
        assert not [op for op in ops if "edit" in op], ops
    published = tool.BridgeToolParams.model_json_schema()["properties"]["op"]["enum"]
    assert not [op for op in published if "edit" in op]
    for word in ("edit_message", "edit", "message_edit"):
        with pytest.raises(ValidationError):
            tool.BridgeToolParams.model_validate({"op": word})


# -- S1: status memo -----------------------------------------------------------


@asyncio
async def test_status_read_primes_the_message_edit_memo() -> None:
    answers = [{"available": True}, {"available": True, "message_edit": ON_BLOCK}]

    def handler(request: httpx.Request) -> httpx.Response:
        return _ok(answers.pop(0))

    client = _make_client(handler)
    assert message_edit_advertised(client.base_url) is None
    await client.status()
    assert message_edit_advertised(client.base_url) is False
    await client.status()
    assert message_edit_advertised(client.base_url) is True
    # Keyed by origin: the pull lane may spell the same hub without ``/v1``.
    assert message_edit_advertised("https://hub.example") is True


# -- S2: feed projection -------------------------------------------------------


def _edit_event(**ids: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "conversation_id": CID,
        "message_id": ORIGINAL,
        "revision_id": REVISION,
        "revision": 2,
        "conversation_seq": 41,
        "sender_kind": "human",
        "addressed": "direct",
        "sender_relation": "owner",
        "thread_root_id": "bcmsg_root01",
        "passive": True,
    }
    base.update(ids)
    kept = {k: v for k, v in base.items() if v is not None}
    return {"type": "message_edited", "ids": kept, "at": "t"}


def _decode(ref: str) -> ConversationFeedRef | None:
    assert ref.startswith(PREFIX)
    return parse_conversation_ref_value(ref[len(PREFIX) :])


def test_message_edited_event_projects_to_a_revision_subject_ref() -> None:
    cursor, refs, resync = project_events_batch({"events": [_edit_event()], "cursor": "7"})
    assert (int(cursor), resync) == (7, False)
    (ref,) = refs
    parsed = _decode(ref)
    assert parsed is not None
    assert parsed.message_id == REVISION  # the revision is the local subject
    assert parsed.edit_of == ORIGINAL
    assert parsed.revision == 2
    assert parsed.conversation_seq == 41  # the original's position
    # Routing facts are the original delivery's, as the hub copied them.
    assert (parsed.addressed, parsed.sender_relation, parsed.thread_root_id, parsed.passive) == (
        "direct",
        "owner",
        "bcmsg_root01",
        True,
    )
    assert ref.endswith(f"/edit_of={ORIGINAL}:2")


@pytest.mark.parametrize(
    "ids",
    [
        {"revision_id": None},
        {"revision": None},
        {"revision_id": "rev_2"},
        {"revision_id": 7},
        {"revision": 1},
        {"revision": 0},
        {"revision": True},
        {"revision": "02"},
        {"revision": 2.0},
        {"revision_id": ORIGINAL},  # a revision id equal to the original
    ],
)
def test_message_edited_missing_or_malformed_ids_refuse(ids: dict[str, Any]) -> None:
    with pytest.raises(TeamBridgeTypeError):
        project_events_batch({"events": [_edit_event(**ids)], "cursor": "7"})


def test_message_edited_without_conversation_id_refuses() -> None:
    event = {"type": "message_edited", "ids": {"message_id": "bmsg_1"}, "at": "t"}
    with pytest.raises(TeamBridgeTypeError):
        project_events_batch({"events": [event], "cursor": "1"})


@pytest.mark.parametrize("kind", ["agent", "integration", None])
def test_non_human_edit_is_dropped_not_a_resync(kind: str | None) -> None:
    plain = {
        "type": "message_available",
        "ids": {"conversation_id": CID, "message_id": "bcmsg_other", "conversation_seq": 5},
        "at": "t",
    }
    _cursor, refs, resync = project_events_batch(
        {"events": [_edit_event(sender_kind=kind), plain], "cursor": "9"}
    )
    assert len(refs) == 1 and "edit_of=" not in refs[0]
    # A page whose only event was dropped is an advance, never the resync signal.
    _cursor, refs, resync = project_events_batch(
        {"events": [_edit_event(sender_kind=kind)], "cursor": "9"}
    )
    assert refs == () and resync is False


# -- S2: ref grammar -----------------------------------------------------------


def _longest_edit_ref() -> ConversationFeedRef:
    return ConversationFeedRef(
        conversation_id=CID,
        message_id=REVISION,
        conversation_seq=41,
        mention=False,
        sender_kind="human",
        thread_root_id="bcmsg_root01",
        addressed="thread",
        sender_relation="member",
        passive=True,
        edit_of=ORIGINAL,
        revision=12,
    ).validated()


def test_edit_ref_encode_parse_round_trip() -> None:
    ref = _longest_edit_ref()
    encoded = ref.encode()
    parsed = _decode(encoded)
    assert parsed == ref
    assert parsed is not None and parsed.encode() == encoded
    minimal = ConversationFeedRef(
        conversation_id=CID,
        message_id=REVISION,
        conversation_seq=3,
        mention=True,
        sender_kind="human",
        edit_of=ORIGINAL,
        revision=2,
    ).validated()
    assert _decode(minimal.encode()) == minimal


def test_longest_edit_ref_fits_ten_parts() -> None:
    value = _longest_edit_ref().encode()[len(PREFIX) :]
    assert len(value.split("/")) == 10
    # Released readers cap at 11 parts, with one left for an unknown future tag.
    assert len(value.split("/")) < 11


def _released_parse_event_ref(ref: str) -> tuple[str, str, str] | None:
    """``wake.parse_event_ref`` as every released build has it (origin/main, before this PR)."""

    if not isinstance(ref, str) or ref.count(":") != 1 or "=" not in ref:
        return None
    event_type, rest = ref.split(":", 1)
    kind, value = rest.split("=", 1)
    if not event_type or not kind or not value:
        return None
    return event_type, kind, value


def test_released_parser_drops_an_edit_ref_after_rollback() -> None:
    """A rolled-back build never reads the real ``/edit_of=<id>:<N>`` tag: it fails safe.

    The released reader refuses a ref with a second ``:``, so the persisted edit
    ref is skipped (the revision is lost) rather than screened or delivered.
    """

    encoded = _longest_edit_ref().encode()
    assert "/edit_of=" in encoded
    assert _released_parse_event_ref(encoded) is None
    # The same ref without the tag is one the released reader accepts, so the
    # refusal comes from the tag's ``:`` and not from anything else in the ref.
    plain = encoded[: encoded.index("/edit_of=")]
    assert _released_parse_event_ref(plain) is not None
    # This build reads it back exactly.
    assert parse_event_ref(encoded) is not None


@pytest.mark.parametrize(
    "tag",
    [
        "edit_of=",
        f"edit_of={ORIGINAL}",
        f"edit_of={ORIGINAL}:",
        f"edit_of={ORIGINAL}:1",
        f"edit_of={ORIGINAL}:02",
        f"edit_of={ORIGINAL}:x",
        "edit_of=bmsg_1:2",
        f"edit_of={REVISION}:2",  # edit_of equal to the subject
        f"edit_of={ORIGINAL}:2:3",
    ],
)
def test_malformed_edit_of_tag_is_none(tag: str) -> None:
    assert parse_conversation_ref_value(f"{CID}/{REVISION}/41/0/human/{tag}") is None


def test_edit_ref_needs_a_human_sender_and_no_alias() -> None:
    assert parse_conversation_ref_value(f"{CID}/{REVISION}/41/0/agent/edit_of={ORIGINAL}:2") is None
    assert parse_conversation_ref_value(f"{CID}/{REVISION}/41/0/edit_of={ORIGINAL}:2") is None
    alias = "a" * 64
    assert (
        parse_conversation_ref_value(
            f"{CID}/{REVISION}/41/0/human/legacy_alias={alias}/edit_of={ORIGINAL}:2"
        )
        is None
    )
    with pytest.raises(TeamBridgeTypeError):
        ConversationFeedRef(
            conversation_id=CID,
            message_id=REVISION,
            conversation_seq=1,
            mention=False,
            sender_kind="human",
            edit_of=ORIGINAL,
        ).validated()


def test_store_canonicalisation_keeps_the_edit_tag(tmp_path: Path) -> None:
    store, owner, _access = _setup(tmp_path)
    (ref,) = project_events_batch({"events": [_edit_event()], "cursor": "3"})[1]
    store.record_feed_batch(owner, feed_seq(3), (ref,), resync_required=False)
    assert store.drain_feed_refs(owner, 3) == [ref]


# -- S2: capability absent = dark ---------------------------------------------


class _StatusWire(FakeWire):
    """A wire whose status read primes the memo, as the real client's does."""

    def __init__(self, status_payload: Any) -> None:
        super().__init__()
        self.status_payload = status_payload

    async def status(self, **kwargs: Any) -> dict[str, Any]:
        self.calls.append(("status", kwargs))
        if isinstance(self.status_payload, Exception):
            raise self.status_payload
        tb_client.note_message_edit_status(self.base_url, self.status_payload)
        return self.status_payload


def _events_page() -> dict[str, Any]:
    plain = {
        "type": "message_available",
        "ids": {"conversation_id": CID, "message_id": "bcmsg_plain1", "conversation_seq": 40},
        "at": "t",
    }
    return {"events": [plain, _edit_event()], "cursor": "12"}


@asyncio
async def test_events_sends_no_accept_without_capability(tmp_path: Path) -> None:
    _store, owner, access = _setup(tmp_path)
    for wire in (_StatusWire({"available": True}), _StatusWire(RuntimeError("down")), FakeWire()):
        wire.event_result = None
        await pull.events(owner, config_dir=tmp_path, access=access, client=wire)
        (events_call,) = [kwargs for name, kwargs in wire.calls if name == "events"]
        assert "accept" not in events_call


@asyncio
async def test_events_sends_accept_when_capability_on_and_asks_status_once(tmp_path: Path) -> None:
    _store, owner, access = _setup(tmp_path)
    wire = _StatusWire({"available": True, "message_edit": ON_BLOCK})
    wire.event_result = None
    await pull.events(owner, config_dir=tmp_path, access=access, client=wire)
    await pull.events(owner, config_dir=tmp_path, access=access, client=wire)
    names = [name for name, _ in wire.calls]
    assert names == ["status", "events", "events"]  # the memo answers the second poll
    assert all(kw.get("accept") == ("message_edited",) for n, kw in wire.calls if n == "events")


@asyncio
async def test_message_edited_refs_skipped_when_capability_off(tmp_path: Path) -> None:
    store, owner, access = _setup(tmp_path)
    wire = _StatusWire({"available": True})  # a hub that sent edits unasked
    wire.event_result = _events_page()
    result = await pull.events(owner, config_dir=tmp_path, access=access, client=wire)
    assert result is not None
    assert result["cursor"] == 12 and result["resync"] is False
    assert len(result["refs"]) == 1 and "edit_of=" not in result["refs"][0]
    assert store.drain_feed_refs(owner, 12) == result["refs"]


@asyncio
async def test_message_edited_refs_queued_when_capability_on(tmp_path: Path) -> None:
    store, owner, access = _setup(tmp_path)
    wire = _StatusWire({"available": True, "message_edit": ON_BLOCK})
    wire.event_result = _events_page()
    result = await pull.events(owner, config_dir=tmp_path, access=access, client=wire)
    assert result is not None and len(result["refs"]) == 2
    queued = store.drain_feed_refs(owner, 12)
    edit = [r for r in queued if "edit_of=" in r]
    assert len(edit) == 1
    parsed = _decode(edit[0])
    assert parsed is not None and (parsed.message_id, parsed.edit_of) == (REVISION, ORIGINAL)


@asyncio
async def test_real_client_events_accept_wire_param() -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(204)

    client = _make_client(handler)
    await client.events(tenant_id="tnt_1", after=0)
    await client.events(tenant_id="tnt_1", after=0, accept=())
    await client.events(tenant_id="tnt_1", after=0, accept=("message_edited",))
    assert ["accept" in r.url.params for r in seen] == [False, False, True]
    assert seen[-1].url.params["accept"] == "message_edited"
