"""A pending body reservation is settled when its message was read in-session.

One mention used to bill two turns. A card that reaches a session mid-turn is read
by THAT turn (``channel_thread`` / ``channel_history``, then a reply); the body
follow-up queued behind the turn then served the same, already answered message
again in a turn of its own. The reservation is now retired as ``read_in_session``
the moment a read returns the screened body, and ONLY for that exact row.

Real store, real tool path (``execute_bridge`` over a fake hub). Start with an
admitted runtime so the local owner and outbound authority fences still run.

Pinned here:

* T1  a read with a non-null body retires the row; no second turn can claim it;
* T2  an unread row stays pending and is served exactly once;
* T3  a null (unadmitted) body settles nothing;
* T4  the exact (owner, conversation, message, session, generation) only, and
      only after the card was posted, and only for the screened text;
* T5  both race orders: a live claim wins (no-op), a settle wins (nothing to claim);
* T6  negative control: without the settle call T1's row stays pending;
* T7  only what the model saw IN FULL settles: a body the model copy truncates
      (``;base64,``) stays pending and its body turn still serves the whole text;
* T8  a ``channel_post`` reply is not a settle: the READ retires the row, the
      reply changes nothing, and a reply with no read leaves the row pending;
* an exact reply can still use that admission, but only under the live fences.
"""

from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path
from typing import Any, cast

import pytest

from local_operator.team_bridge import tool as tool_mod
from local_operator.team_bridge.client import BridgeRefusal, TeamBridgeClient
from local_operator.team_bridge.pending_turn import FetchedBody, PendingTurn
from local_operator.team_bridge.request_body import BodyBudget
from local_operator.team_bridge.store import (
    BODY_TERMINAL_CODES,
    OwnerReceipt,
    OwnerSnapshot,
    Store,
    StoreRefused,
    state_db_path,
)
from local_operator.team_bridge.tool import BridgeRuntime, body_digest, execute_bridge
from tests.unit.team_bridge.test_channel_own_body_readback import CONV, THEM, FakeHub

SESSION = "sess_1"
# A UUID tenant: ``PendingTurn.render`` refuses a frame whose source tenant is not
# one (``source_tenant_id_invalid``), so with the shared fixtures' "ten_1" the body
# turn's ``open()`` is False even for an UNREAD row and cannot tell "settled" from
# "never owed".
TENANT = "3f2a1111-2222-4333-8444-555566667777"
OTHER_CONV = "bcv_other999"
FINGERPRINT = "aa11" * 16
_EPOCHS: dict[str, int] = {}
CLAIM = "-".join(("turn", "claim", "a"))


def _owner() -> OwnerSnapshot:
    return OwnerSnapshot(
        credential_id=1,
        account_id="acc_1",
        tenant_id=TENANT,
        endpoint_id="bep_1",
        canonical_base_url="https://hub.example",
        enrollment_generation=1,
    )


def _store(root: Path) -> Store:
    (root / "config.yml").write_text("values:\n  team_bridge:\n    enabled: true\n")
    store = Store(root)
    store.commit_enrollment(
        _owner(), OwnerReceipt("bridge_consent_v1", "ref-1"), cos_session_id=SESSION
    )
    # The body turn re-checks the live policy epoch on every provider call
    # (``per_call_admission_state``), so a reservation needs the epoch the store
    # really published, not a made-up number.
    _EPOCHS[str(root)] = store.publish_screening_policy(
        _owner(),
        version="v1",
        template_sha256="ab" * 32,
        default_model="qa-default",
        revision="rev-1",
    )
    return store


def _runtime(hub: FakeHub, root: Path, session: str = SESSION) -> BridgeRuntime:
    return BridgeRuntime(
        client=cast(TeamBridgeClient, hub),
        config_dir=root,
        tenant_id=TENANT,
        owner=_owner(),
        session_id=session,
        admission="admitted",
    )


def _admit(
    hub: FakeHub,
    store: Store,
    text: str,
    *,
    seq: int,
    designated: str = SESSION,
    conversation: str = CONV,
    card: bool = True,
    admitted: bool = True,
    digest: str | None = None,
    routed: str | None = None,
) -> str:
    """One admitted message: hub row, reservation, and (by default) its posted card."""

    message_id = hub.add(THEM, text)
    if admitted:
        hub.admitted.add(message_id)
    assert store.record_body_reservation(
        _owner(),
        conversation_id=conversation,
        message_id=message_id,
        conversation_seq=seq,
        mention=True,
        body_sha256=digest or body_digest(text),
        screening_fingerprint=FINGERPRINT,
        policy_epoch=_EPOCHS[str(store.config_dir)],
        consent_version="bridge_consent_v1",
        designated_session=designated,
        now=time.time(),
        routed_session=routed,
    )
    if card:
        assert store.mark_body_card_posted(_owner(), conversation, message_id, now=time.time())
    return message_id


def _row(store: Store, message_id: str, conversation: str = CONV) -> dict[str, Any]:
    row = store.body_reservation(_owner(), conversation, message_id)
    assert row is not None
    return row


def _pending(store: Store, session: str = SESSION) -> dict[str, Any] | None:
    return store.pending_body_reservation_for(_owner(), session)


async def _read(runtime: BridgeRuntime, op: str, message_id: str) -> dict[str, Any]:
    args: dict[str, Any] = {"op": op, "channel_id": CONV}
    args.update({"limit": 20} if op == "channel_history" else {"thread_root_id": message_id})
    outcome = await execute_bridge(runtime, args)
    assert outcome["ok"] is True, outcome
    return cast(dict[str, Any], json.loads(outcome["content"].split("\n\n", 1)[1]))


async def _open_body_turn(root: Path, texts: dict[str, str]) -> tuple[bool, str | None]:
    """Run the REAL body-turn open path; return (opened, the frame it would send).

    ``texts`` maps message id -> the bytes the hub serves for that body. A row the
    session already read must never reach ``fetch``; an unread one is served whole
    (``request_body``/``pending_turn`` apply no inline-data bound).
    """

    async def fetch(_conversation: str, message_id: str) -> FetchedBody | None:
        text = texts.get(message_id)
        if text is None:
            raise AssertionError("no body may be fetched for a settled row")
        return FetchedBody(
            body=text, body_sha256=body_digest(text), conversation_label="#qa", sender_label="Ada"
        )

    turn = PendingTurn(_owner(), SESSION, config_dir=root)
    opened = await turn.open(
        budget=BodyBudget(available_bytes=1_000_000, measured_from="test budget"), fetch=fetch
    )
    return opened, turn.for_call() if opened else None


def _claim(store: Store, message_id: str, *, ttl: float = 300, now: float | None = None) -> bool:
    return store.claim_body_reservation(
        _owner(),
        conversation_id=CONV,
        message_id=message_id,
        claim_token=CLAIM,
        turn_token="turn-a",
        now=time.time() if now is None else now,
        ttl=ttl,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("op", ["channel_thread", "channel_history"])
async def test_t1_reading_the_body_retires_the_card_reservation(tmp_path: Path, op: str) -> None:
    hub, store = FakeHub(), _store(tmp_path)
    message = _admit(hub, store, "please review the Q3 plan", seq=1)
    assert _pending(store) is not None  # the card is out and the body is owed

    await _read(_runtime(hub, tmp_path), op, message)

    row = _row(store, message)
    assert (row["state"], row["terminal_code"]) == ("retired", "read_in_session")
    assert row["claim_token"] is None and row["completed_entry_id"] is None
    assert _pending(store) is None  # nothing left for a follow-up turn to open
    assert "read_in_session" in BODY_TERMINAL_CODES
    assert _claim(store, message) is False  # and nothing can claim it by hand either


@pytest.mark.asyncio
async def test_t2_an_unread_card_still_gets_exactly_one_body_turn(tmp_path: Path) -> None:
    hub, store = FakeHub(), _store(tmp_path)
    read_msg = _admit(hub, store, "read in the busy turn", seq=1)
    unread = _admit(hub, store, "card seen, body never read", seq=2)
    # A page that returns ONLY the first message's body (the second stays on the
    # hub's next page): reading one row must leave the other owed.
    hub.rows = hub.rows[:1]

    await _read(_runtime(hub, tmp_path), "channel_history", read_msg)

    assert _row(store, read_msg)["terminal_code"] == "read_in_session"
    pending = _pending(store)
    assert pending is not None and pending["message_id"] == unread
    # The existing behaviour is untouched: one claim, one completion, then nothing.
    assert _claim(store, unread)
    assert _claim(store, unread) is False
    assert store.complete_body_reservation(
        _owner(),
        conversation_id=CONV,
        message_id=unread,
        claim_token=CLAIM,
        entry_id="entry_1",
        now=time.time(),
    )
    assert _row(store, unread)["state"] == "completed"
    assert _pending(store) is None


@pytest.mark.asyncio
async def test_t3_a_null_body_settles_nothing(tmp_path: Path) -> None:
    hub, store = FakeHub(), _store(tmp_path)
    message = _admit(hub, store, "held back by the hub", seq=1, admitted=False)

    page = await _read(_runtime(hub, tmp_path), "channel_history", message)

    assert page["messages"][0]["body"] is None
    row = _row(store, message)
    assert (row["state"], row["terminal_code"]) == ("pending", None)
    assert _pending(store) is not None


@pytest.mark.asyncio
async def test_t4_only_the_exact_row_is_settled(tmp_path: Path) -> None:
    hub, store = FakeHub(), _store(tmp_path)
    read_msg = _admit(hub, store, "read me", seq=1)
    sibling = _admit(hub, store, "same conversation, not read", seq=2, admitted=False)
    other_session = _admit(hub, store, "someone else's row", seq=3, designated="sess_other")
    routed_away = _admit(hub, store, "routed to a task session", seq=4, routed="sess_task")
    no_card = _admit(hub, store, "card not out yet", seq=5, card=False)
    altered = _admit(hub, store, "text differs from screened", seq=6, digest="f" * 64)
    other_conv = _admit(hub, store, "other conversation", seq=7, conversation=OTHER_CONV)
    old_generation = _admit(hub, store, "an older generation", seq=8)
    with sqlite3.connect(state_db_path(store.config_dir)) as conn:
        conn.execute(
            "UPDATE body_reservations SET enrollment_generation = 0 WHERE message_id = ?",
            (old_generation,),
        )
    # Everything but ``sibling`` is returned non-null by the hub, so only the
    # row's OWN predicates keep the others pending.
    for message_id in (other_session, routed_away, no_card, altered, other_conv, old_generation):
        hub.admitted.add(message_id)

    await _read(_runtime(hub, tmp_path), "channel_history", read_msg)

    assert _row(store, read_msg)["terminal_code"] == "read_in_session"
    for untouched, conversation in (
        (sibling, CONV),
        (other_session, CONV),
        (routed_away, CONV),
        (no_card, CONV),
        (altered, CONV),
        (other_conv, OTHER_CONV),
        (old_generation, CONV),
    ):
        row = _row(store, untouched, conversation)
        assert (row["state"], row["terminal_code"]) == ("pending", None), untouched
    # The other session's and the routed-away row are still served to THEIR session.
    assert _pending(store, "sess_other") is not None
    assert _pending(store, "sess_task") is not None


@pytest.mark.asyncio
async def test_t4b_a_routed_session_settles_the_row_it_serves(tmp_path: Path) -> None:
    hub, store = FakeHub(), _store(tmp_path)
    message = _admit(hub, store, "routed to the task session", seq=1, routed="sess_task")

    await _read(_runtime(hub, tmp_path, "sess_task"), "channel_history", message)

    assert _row(store, message)["terminal_code"] == "read_in_session"

    def binding(session: str) -> dict[str, str] | None:
        return store.admitted_inbound_reservation_readonly(
            _owner(), in_reply_to_message_id=message, designated_session=session
        )

    assert binding("sess_task") == {"conversation_id": CONV, "message_id": message}
    assert binding(SESSION) is None
    store.update_designated_session(_owner(), None)
    assert binding("sess_task") is None


@pytest.mark.asyncio
async def test_t5_a_live_claim_wins_and_the_read_is_a_no_op(tmp_path: Path) -> None:
    hub, store = FakeHub(), _store(tmp_path)
    message = _admit(hub, store, "body turn claimed first", seq=1)
    assert _claim(store, message)

    await _read(_runtime(hub, tmp_path), "channel_history", message)

    row = _row(store, message)
    assert (row["state"], row["claim_token"]) == ("claimed", CLAIM)
    assert store.complete_body_reservation(
        _owner(),
        conversation_id=CONV,
        message_id=message,
        claim_token=CLAIM,
        entry_id="entry_1",
        now=time.time(),
    )
    assert _row(store, message)["state"] == "completed"


@pytest.mark.asyncio
async def test_t5_an_expired_claim_is_settled_like_a_pending_row(tmp_path: Path) -> None:
    hub, store = FakeHub(), _store(tmp_path)
    message = _admit(hub, store, "the claiming turn died", seq=1)
    assert _claim(store, message, ttl=1, now=time.time() - 3600)

    await _read(_runtime(hub, tmp_path), "channel_history", message)

    assert _row(store, message)["terminal_code"] == "read_in_session"


@pytest.mark.asyncio
async def test_t5_a_settle_that_wins_leaves_the_body_turn_nothing_to_claim(tmp_path: Path) -> None:
    hub, store = FakeHub(), _store(tmp_path)
    message = _admit(hub, store, "settled before the body turn", seq=1)
    row_before = _pending(store)
    assert row_before is not None  # the body turn had already SELECTED this row

    await _read(_runtime(hub, tmp_path), "channel_history", message)

    # Its claim CAS now fails cleanly (no error, no double serve) ...
    assert _claim(store, message) is False
    assert _row(store, message)["terminal_code"] == "read_in_session"
    # ... and the real turn-opening path opens nothing. The control is the SAME
    # call on a twin store whose row was never read: it DOES open (the fixture
    # tenant is a UUID, so a refusal to render cannot pass for "settled").
    control_root = tmp_path / "control"
    control_root.mkdir()
    control_hub, control_store = FakeHub(), _store(control_root)
    unread = _admit(control_hub, control_store, "settled before the body turn", seq=1)
    opened, frame = await _open_body_turn(control_root, {unread: "settled before the body turn"})
    assert opened is True and frame is not None and "settled before the body turn" in frame
    assert await _open_body_turn(tmp_path, {}) == (False, None)
    # A second read is idempotent.
    await _read(_runtime(hub, tmp_path), "channel_history", message)
    assert _row(store, message)["terminal_code"] == "read_in_session"


@pytest.mark.asyncio
async def test_t6_negative_control_without_the_settle_call_the_row_stays_pending(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def removed(*_args: Any, **_kwargs: Any) -> None:
        return None

    monkeypatch.setattr(tool_mod, "_settle_read_bodies", removed)
    hub, store = FakeHub(), _store(tmp_path)
    message = _admit(hub, store, "the original double-turn", seq=1)

    await _read(_runtime(hub, tmp_path), "channel_thread", message)

    # This is exactly the pre-fix behaviour T1 rejects: the answered message is
    # still owed a body turn.
    assert _row(store, message)["state"] == "pending"
    assert _pending(store) is not None


@pytest.mark.asyncio
@pytest.mark.parametrize("op", ["channel_thread", "channel_history"])
async def test_t7_a_body_the_model_copy_truncates_is_not_settled(tmp_path: Path, op: str) -> None:
    """The model sees a ``;base64,`` body as a <=512-char prefix + a marker.

    Retiring the row on that read would lose the tail for good (no tool recovers
    it), whereas the pending body turn serves the whole text.
    """

    final_ask = "FINAL-ASK: please approve invoice 42"
    text = f"see data:image/png;base64,AAAA {'x' * 700} {final_ask}"
    hub, store = FakeHub(), _store(tmp_path)
    message = _admit(hub, store, text, seq=1)
    ordinary = _admit(hub, store, "an ordinary, untruncated body", seq=2)

    args: dict[str, Any] = {"op": op, "channel_id": CONV}
    args.update({"limit": 20} if op == "channel_history" else {"thread_root_id": message})
    outcome = await execute_bridge(_runtime(hub, tmp_path), args)
    assert outcome["ok"] is True, outcome
    # Precondition: the MODEL copy really lacks the tail (the raw page keeps it).
    assert final_ask not in outcome[tool_mod._INLINE_DATA_KEY]
    assert final_ask in outcome["content"]

    row = _row(store, message)
    assert (row["state"], row["terminal_code"]) == ("pending", None)
    if op == "channel_history":  # the page also carried a whole, untruncated body
        assert _row(store, ordinary)["terminal_code"] == "read_in_session"

    # The body turn still opens exactly once and serves the WHOLE text.
    texts = {message: text}
    opened, frame = await _open_body_turn(tmp_path, texts)
    assert opened is True and frame is not None and final_ask in frame
    assert _row(store, message)["state"] == "claimed"
    if op == "channel_thread":  # not on this page, so still owed its own turn
        assert _row(store, ordinary)["state"] == "pending"


@pytest.mark.asyncio
async def test_t8_a_reply_is_not_a_settle_the_read_is(tmp_path: Path) -> None:
    hub, store = FakeHub(), _store(tmp_path)
    runtime = _runtime(hub, tmp_path)
    replied_only = _admit(hub, store, "answered without reading", seq=1, admitted=False)
    read_then_replied = _admit(hub, store, "read and then answered", seq=2)

    def reply(root: str) -> dict[str, Any]:
        return {"op": "channel_post", "channel_id": CONV, "thread_root_id": root, "body": "on it"}

    # A reply with no prior read leaves the row pending (still owed its body turn).
    posted = await execute_bridge(runtime, reply(replied_only))
    assert posted["ok"] is True, posted
    assert (_row(store, replied_only)["state"], _row(store, replied_only)["terminal_code"]) == (
        "pending",
        None,
    )

    # The READ retires the row; the reply that follows changes nothing about it.
    await _read(runtime, "channel_thread", read_then_replied)
    retired = _row(store, read_then_replied)
    assert (retired["state"], retired["terminal_code"]) == ("retired", "read_in_session")
    posted = await execute_bridge(runtime, reply(read_then_replied))
    assert posted["ok"] is True, posted
    assert _row(store, read_then_replied) == retired
    assert _row(store, replied_only)["state"] == "pending"


class _ReplyHub(FakeHub):
    def __init__(self) -> None:
        super().__init__()
        self.sent: list[tuple[str, str, str | None]] = []
        self.kind = "channel"

    async def conversation(self, conversation_id: str, **_: Any) -> dict[str, str]:
        return {"id": conversation_id, "kind": self.kind}

    async def conversation_messages(self, conversation_id: str, **kwargs: Any) -> dict[str, Any]:
        page = await super().conversation_messages(conversation_id, **kwargs)
        page["messages"] = [r for r in page["messages"] if not r.get("thread_root_id")]
        return page

    async def conversation_replies(
        self, conversation_id: str, message_id: str, **kwargs: Any
    ) -> Any:
        page = await super().conversation_replies(conversation_id, message_id, **kwargs)
        page["replies"] = [
            self._view(r) for r in self.rows if r.get("thread_root_id") == message_id
        ]
        return page

    async def directory_cached_read(self, *_: Any, **__: Any) -> tuple[dict[str, Any], bool]:
        agent = {"endpoint_id": "bep_peer", "state": "active"}
        return {"members": [{"account_id": THEM, "agent": agent}]}, True

    async def create_conversation(self, *_: Any, **__: Any) -> dict[str, str]:
        return {"id": CONV, "kind": self.kind}

    async def conversation_send(self, conversation_id: str, *, text: str, **kwargs: Any) -> Any:
        # Count only dispatches that passed the real pre-HTTP guard.
        result = await super().conversation_send(conversation_id, text=text, **kwargs)
        self.sent.append((conversation_id, kwargs["origin_session_id"], kwargs["thread_root_id"]))
        return result


async def _reply(
    runtime: BridgeRuntime, message: str, channel: str = CONV, *, root: str = ""
) -> dict[str, Any]:
    return await execute_bridge(
        runtime,
        {
            "op": "channel_post",
            "channel_id": channel,
            "in_reply_to_message_id": message,
            **({"thread_root_id": root} if root else {}),
            "body": "2",
        },
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "op,continuation,kind",
    [
        ("channel_history", False, "channel"),
        ("channel_thread", False, "channel"),
        ("channel_thread", True, "channel"),
        ("channel_thread", True, "group"),
        ("channel_history", False, "dm"),
        ("channel_thread", True, "dm"),
    ],
)
async def test_exact_reply_after_read_stays_in_thread_without_another_turn(
    tmp_path: Path, op: str, continuation: bool, kind: str
) -> None:
    hub, store = _ReplyHub(), _store(tmp_path)
    hub.kind = kind
    runtime = _runtime(hub, tmp_path)
    # No body turn ran: the read itself must establish placement, including
    # when the only admitted body on the page is a reply to an unread root.
    root = hub.add(THEM, "0") if continuation else None
    message = _admit(hub, store, "1", seq=len(hub.rows) + 1)
    if root:
        hub.rows[-1]["thread_root_id"] = root
    assert _pending(store) is not None
    await _read(runtime, op, root or message)
    assert not runtime.bridge_input_presented
    settled = _row(store, message)
    assert (settled["state"], settled["terminal_code"]) == ("retired", "read_in_session")

    posted = await _reply(runtime, message)
    assert _row(store, message) == settled
    assert await _open_body_turn(tmp_path, {}) == (False, None)
    assert (posted.get("code"), posted["ok"], len(hub.sent)) == (None, True, 1)
    assert hub.sent == [(CONV, SESSION, root or (None if kind == "dm" else message))]
    assert "warning" not in posted


class _AgentOnlyHub(_ReplyHub):
    """Detail checks human membership; thread and history check the agent instead."""

    def __init__(self) -> None:
        super().__init__()
        self.kind = "dm"
        self.detail_error = BridgeRefusal("conversation_not_found", "not found", http_status=404)
        self.probes: list[tuple[str, dict[str, Any]]] = []

    async def conversation(self, conversation_id: str, **_: Any) -> dict[str, str]:
        raise self.detail_error

    async def conversation_messages(self, conversation_id: str, **kwargs: Any) -> dict[str, Any]:
        self.probes.append((conversation_id, kwargs))
        page = await super().conversation_messages(conversation_id, **kwargs)
        return {"messages": page["messages"][:1], "conversation_kind": self.kind, "has_more": True}


@pytest.mark.asyncio
@pytest.mark.parametrize("kind,explicit", [("dm", True), ("dm", False), ("channel", False)])
async def test_two_agent_only_replies_under_one_root(
    tmp_path: Path, kind: str, explicit: bool
) -> None:
    hub, store = _AgentOnlyHub(), _store(tmp_path)
    hub.kind = kind
    root = hub.add(THEM, "0")
    # The newest timeline row is neither the thread root nor a model read. A
    # placement probe must not settle it, use it as a root, or expose its body.
    other = _admit(hub, store, "1", seq=2)
    for seq in (3, 4):
        message = _admit(hub, store, str(seq), seq=seq)
        hub.rows[-1]["thread_root_id"] = root
        runtime = _runtime(hub, tmp_path)
        await _read(runtime, "channel_thread", root)
        settled = _row(store, message)
        assert settled["terminal_code"] == "read_in_session"
        posted = await execute_bridge(
            runtime,
            {
                "op": "channel_post",
                "channel_id": CONV,
                "in_reply_to_message_id": message,
                **({"thread_root_id": root} if explicit else {}),
                "body": str(seq + 10),
            },
        )
        assert posted["ok"], posted
        assert _row(store, message) == settled
        assert other not in runtime.read_placements
    query = {"tenant_id": TENANT, "endpoint_id": _owner().endpoint_id, "limit": 1}
    assert hub.probes == [(CONV, query)] * 2
    assert hub.sent == [(CONV, SESSION, root)] * 2
    assert _row(store, other)["state"] == "pending"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "fault", ["detail", "unavailable", "unknown", "empty", "foreign", "swap", "revoked"]
)
async def test_agent_history_cannot_replace_binding_or_placement(
    tmp_path: Path, fault: str
) -> None:
    class Faulty(_AgentOnlyHub):
        async def conversation_messages(
            self, conversation_id: str, **kwargs: Any
        ) -> dict[str, Any]:
            page = await super().conversation_messages(conversation_id, **kwargs)
            if fault == "unavailable":
                raise BridgeRefusal("agent_not_permitted", "refused", http_status=403)
            if fault == "unknown":
                page.pop("conversation_kind")
            if fault == "empty":
                page["messages"] = []
            if fault == "foreign":
                page["messages"][0]["conversation_id"] = OTHER_CONV
            if fault == "revoked":
                assert store.retire_body_reservation(
                    _owner(),
                    conversation_id=CONV,
                    message_id=message,
                    terminal_code="consent_revoked",
                    now=time.time(),
                )
            return page

    hub, store = Faulty(), _store(tmp_path)
    if fault == "detail":
        hub.detail_error = BridgeRefusal("bridge_error", "not found", http_status=404)
    runtime = _runtime(hub, tmp_path)
    root, other = hub.add(THEM, "0"), hub.add(THEM, "1")
    message = _admit(hub, store, "3", seq=3)
    hub.rows[-1]["thread_root_id"] = root
    await _read(runtime, "channel_thread", root)
    posted = await _reply(runtime, message, root=other if fault == "swap" else root)
    assert posted["code"] == "reply_binding_unavailable"
    assert len(hub.probes) == (0 if fault == "detail" else 1)
    assert hub.sent == []
    assert await _open_body_turn(tmp_path, {}) == (False, None)


@pytest.mark.asyncio
async def test_interleaved_reads_keep_each_exact_thread_and_reject_a_swap(tmp_path: Path) -> None:
    hub, store = _ReplyHub(), _store(tmp_path)
    runtime = _runtime(hub, tmp_path)
    runtime.bridge_input_presented = True  # other bridge input already arrived this run
    first = _admit(hub, store, "1", seq=1)
    root = hub.add(THEM, "0")
    reply = _admit(hub, store, "3", seq=3)
    hub.rows[-1]["thread_root_id"] = root
    await _read(runtime, "channel_history", first)
    assert _row(store, reply)["state"] == "pending"
    await _read(runtime, "channel_thread", root)
    assert not (await _reply(runtime, reply, root=first))["ok"]
    assert not (await _reply(runtime, first, root=root))["ok"]
    assert hub.sent == []
    assert (await _reply(runtime, first))["ok"]
    assert (await _reply(runtime, reply))["ok"]
    assert hub.sent == [(CONV, SESSION, first), (CONV, SESSION, root)]
    assert await _open_body_turn(tmp_path, {}) == (False, None)


@pytest.mark.asyncio
async def test_reread_recovers_only_verified_placement_without_waking(tmp_path: Path) -> None:
    hub, store = _ReplyHub(), _store(tmp_path)
    root = hub.add(THEM, "0")
    message = _admit(hub, store, "1", seq=2)
    hub.rows[-1]["thread_root_id"] = root
    await _read(_runtime(hub, tmp_path), "channel_thread", root)
    settled = _row(store, message)
    assert settled["terminal_code"] == "read_in_session"

    fresh = _runtime(hub, tmp_path)
    assert not (await _reply(fresh, message))["ok"]
    assert not (await _reply(fresh, message, root=root))["ok"]
    hub.texts[message] = "3"
    await _read(fresh, "channel_thread", root)
    assert not (await _reply(fresh, message))["ok"]
    hub.texts[message] = "1"
    await _read(fresh, "channel_thread", root)
    hub.kind = "unknown"
    assert not (await _reply(fresh, message))["ok"]
    assert not (await _reply(fresh, message, root=root))["ok"]
    assert hub.sent == []
    hub.kind = "channel"
    assert (await _reply(fresh, message, root=root))["ok"]
    assert hub.sent == [(CONV, SESSION, root)]
    assert _row(store, message) == settled
    assert await _open_body_turn(tmp_path, {}) == (False, None)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "fault", ["foreign", "wrong_root", "nested", "missing", "conflict", "duplicate"]
)
async def test_a_malformed_thread_cannot_place_a_read_reply(tmp_path: Path, fault: str) -> None:
    class Malformed(_ReplyHub):
        async def conversation_replies(self, *args: Any, **kwargs: Any) -> Any:
            page = await super().conversation_replies(*args, **kwargs)
            if fault == "foreign":
                page["root"]["conversation_id"] = OTHER_CONV
            elif fault == "wrong_root":
                page["root"]["id"] = other
            elif fault == "nested":
                page["root"]["thread_root_id"] = other
            elif fault == "missing":
                page["replies"][0].pop("thread_root_id")
            elif fault == "conflict":
                page["replies"][0]["thread_root_id"] = other
            else:
                page["replies"].append(dict(page["replies"][0]))
            return page

    hub, store = Malformed(), _store(tmp_path)
    runtime = _runtime(hub, tmp_path)
    root, other = hub.add(THEM, "0"), hub.add(THEM, "1")
    message = _admit(hub, store, "3", seq=3)
    hub.rows[-1]["thread_root_id"] = root
    await _read(runtime, "channel_thread", root)
    assert _row(store, message)["terminal_code"] == "read_in_session"
    assert not (await _reply(runtime, message))["ok"]
    assert not (await _reply(runtime, message, root=root))["ok"]
    assert hub.sent == []


@pytest.mark.asyncio
async def test_read_dm_cannot_be_redirected_by_the_direct_op(tmp_path: Path) -> None:
    hub, store = _ReplyHub(), _store(tmp_path)
    hub.kind = "dm"
    runtime = _runtime(hub, tmp_path)
    message = _admit(hub, store, "1", seq=1)
    other = hub.add(THEM, "0")
    await _read(runtime, "channel_history", message)
    args = {"op": "dm", "endpoint_id": "bep_peer", "body": "2", "in_reply_to_message_id": message}
    assert not (await execute_bridge(runtime, {**args, "thread_root_id": other}))["ok"]
    assert (await execute_bridge(runtime, args))["ok"]
    assert hub.sent == [(CONV, SESSION, None)]


@pytest.mark.asyncio
async def test_pending_reply_cannot_use_a_stale_fallback_when_read_during_send(
    tmp_path: Path,
) -> None:
    class ReadingHub(_ReplyHub):
        async def conversation_send(self, conversation_id: str, *, text: str, **kwargs: Any) -> Any:
            await _read(runtime, "channel_history", message)
            return await super().conversation_send(conversation_id, text=text, **kwargs)

    hub, store = ReadingHub(), _store(tmp_path)
    runtime = _runtime(hub, tmp_path)
    message = _admit(hub, store, "1", seq=1)
    assert (await _reply(runtime, message))["code"] == "reply_binding_unavailable"
    assert _row(store, message)["terminal_code"] == "read_in_session"
    assert hub.sent == []
    assert (await _reply(runtime, message))["ok"]
    assert hub.sent == [(CONV, SESSION, message)]


@pytest.mark.asyncio
async def test_read_still_requires_a_unique_current_destination(tmp_path: Path) -> None:
    hub, store = _ReplyHub(), _store(tmp_path)
    runtime = _runtime(hub, tmp_path)
    message = _admit(hub, store, "1", seq=1)
    await _read(runtime, "channel_thread", message)
    assert _row(store, message)["terminal_code"] == "read_in_session"

    other = _runtime(hub, tmp_path, "sess_other")
    assert (await _reply(other, message))["code"] == "reply_binding_unavailable"
    assert (await _reply(runtime, message, OTHER_CONV))["code"] == "reply_destination_mismatch"
    missing = hub.add(THEM, "3")
    assert (await _reply(runtime, missing))["code"] == "reply_binding_unavailable"

    # A second candidate must count even if filtering by state would drop it.
    duplicate = _admit(hub, store, "4", seq=1, conversation=OTHER_CONV)
    with store._connect() as conn:
        conn.execute(
            "UPDATE body_reservations SET message_id = ?, state = 'retired', "
            "terminal_code = 'screening_rejected' WHERE message_id = ?",
            (message, duplicate),
        )
    assert (await _reply(runtime, message))["code"] == "reply_binding_unavailable"
    assert hub.sent == []


@pytest.mark.asyncio
@pytest.mark.parametrize("op", ["channel_post", "dm"])
async def test_revoking_a_read_at_final_dispatch_still_blocks_the_reply(
    tmp_path: Path, op: str
) -> None:
    class RevokingHub(_ReplyHub):
        async def conversation_send(self, conversation_id: str, *, text: str, **kwargs: Any) -> Any:
            assert store.retire_body_reservation(
                _owner(),
                conversation_id=conversation_id,
                message_id=message,
                terminal_code="consent_revoked",
                now=time.time(),
            )
            return await super().conversation_send(conversation_id, text=text, **kwargs)

    hub, store = RevokingHub(), _store(tmp_path)
    runtime = _runtime(hub, tmp_path)
    message = _admit(hub, store, "1", seq=1)
    await _read(runtime, "channel_thread", message)
    assert _row(store, message)["terminal_code"] == "read_in_session"
    if op == "dm":
        hub.kind = "dm"
        result = await execute_bridge(
            runtime,
            {"op": op, "endpoint_id": "bep_peer", "body": "2", "in_reply_to_message_id": message},
        )
    else:
        result = await _reply(runtime, message)
    assert result["code"] == "reply_binding_unavailable"
    assert hub.sent == []
    # Neither a later read nor the failed dispatch may reinstate the proof.
    await _read(runtime, "channel_history", message)
    assert _row(store, message)["terminal_code"] == "consent_revoked"


def test_generic_retirement_cannot_relabel_a_revocation_as_a_read(tmp_path: Path) -> None:
    hub, store = FakeHub(), _store(tmp_path)
    message = _admit(hub, store, "1", seq=1)

    def retire(code: str) -> bool:
        return store.retire_body_reservation(
            _owner(), conversation_id=CONV, message_id=message, terminal_code=code, now=time.time()
        )

    assert retire("consent_revoked")
    with pytest.raises(StoreRefused) as refused:
        retire("read_in_session")
    assert refused.value.code == "invalid_terminal_code"
    assert _row(store, message)["terminal_code"] == "consent_revoked"


@pytest.mark.asyncio
async def test_a_store_that_cannot_settle_never_fails_the_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken(*_args: Any, **_kwargs: Any) -> list[str]:
        raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr(Store, "settle_read_body_reservations", broken)
    hub, store = FakeHub(), _store(tmp_path)
    message = _admit(hub, store, "locked store", seq=1)

    page = await _read(_runtime(hub, tmp_path), "channel_history", message)

    assert page["messages"][0]["body"] == "locked store"
    assert _row(store, message)["state"] == "pending"  # a second turn is the safe failure
