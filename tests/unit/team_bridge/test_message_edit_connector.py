"""Human message edit, slice S3: the connector re-screens, labels, supersedes and refuses.

Client design ``docs/design/team-bridge-message-edit-client.md`` §5 and §8, hub
contract ``docs/proposals/team-bridge-message-edit-hub.md``. Every test drives
the REAL pipeline — ``handle_conversation_available`` -> the real screening core
(a scripted model reply through the real chain) -> the real store, operator key
and desktop routes — against a hub double that serves ``/body`` per revision id.
Nothing here touches the operator's store: ``rig`` builds a fresh config dir.

The invariants pinned:

* an edit ref NEVER takes the plain-arrival path: its served body must name the
  same original and revision, and it is never batch-screened;
* the revision is its own subject: its receipt is keyed by ``revision_id`` and
  the original's receipt row is byte-identical before and after;
* an edit of a message held for review (or rejected) supersedes the original's
  hold (``edit_supersessions``, hold rows gone, notice cleared) and forces the
  revision into ``edit_review`` even when the screener allows it — no card, no
  wake; a transient hold is not superseded;
* a signed word on the old bytes is refused ``hold_superseded`` wherever it is
  consumed (connector, screening, desktop route), and a rev-1 hash never
  releases the revision;
* the revision card says ``edit_of``; the original's card and reservation stand;
* N rapid revisions drained together cost one screening;
* ``edit_review`` is never cached by body.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import sqlite3
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from local_operator.notifications.store import NotificationStore
from local_operator.team_bridge import hold_release as hr
from local_operator.team_bridge import screening
from local_operator.team_bridge.store import state_db_path
from local_operator.team_bridge.types import ConversationFeedRef
from tests.unit.team_bridge import test_conversation_delivery as tcd
from tests.unit.team_bridge.test_hold_release import (  # noqa: F401 — ``rig``/``api`` are fixtures
    BODY,
    CONVERSATION_ID,
    DELIVER,
    DOUBT,
    MESSAGE_ID,
    PRYING,
    Policy,
    Runner,
    _body,
    _decide,
    _item,
    _screen,
    _trusted_runner,
    api,
    rig,
)

REV2 = "bcmsg_rev00002"
REV3 = "bcmsg_rev00003"
REV4 = "bcmsg_rev00004"
EDITED = "Sorry, typo: please just read the release notes, nothing else."
EDITED_3 = "Last try: just read the release notes."
EDITED_4 = "OK final: read the release notes when you can."
SENDER = {"account_id": "acc_sender", "kind": "human", "display_label": "Victor"}


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


@pytest.fixture(autouse=True)
def _fresh_notice_state():
    hr._last_banner.clear()
    hr._retired_endpoints.clear()
    yield
    hr._last_banner.clear()
    hr._retired_endpoints.clear()


class EditHub:
    """Per-id ``/body`` (revision ids included) and the admits the hub recorded."""

    def __init__(self) -> None:
        self.messages: dict[str, dict[str, Any]] = {MESSAGE_ID: {"body": BODY}}
        self.admits: list[dict[str, Any]] = []
        self.body_calls: list[str] = []
        #: The next admit is RECORDED by the hub but its response never arrives.
        self.lose_next_admit = False
        #: Endpoint history rows (``/messages``); ``None`` = the base double's page.
        self.history: list[dict[str, Any]] | None = None

    def edit(self, revision_id: str, text: str, revision: int, **served: Any) -> None:
        self.messages[revision_id] = {
            "body": text,
            "edit_of": MESSAGE_ID,
            "revision": revision,
            **served,
        }

    def response(self, message_id: str) -> dict[str, Any]:
        message = dict(self.messages[message_id])
        body = message.pop("body")
        return {
            "message_id": message_id,
            "body": body,
            "body_hash": _sha(body),
            "conversation_name": "#qa-coordination",
            "sender_label": SENDER["display_label"],
            "sender_kind": SENDER["kind"],
            "sender_account_id": SENDER["account_id"],
            # A channel: the card names the threaded reply route.
            "conversation_kind": "channel",
            **message,
        }


class EditWire(tcd.FakeWire):
    def __init__(self, server: Any, endpoint: str, hub: EditHub) -> None:
        super().__init__(server, endpoint)
        self.hub = hub

    async def conversation_body(self, conversation_id: str, message_id: str, **kwargs: Any):
        assert conversation_id == CONVERSATION_ID
        assert kwargs["endpoint_id"] == self.endpoint
        self.hub.body_calls.append(message_id)
        return self.hub.response(message_id)

    async def conversation_admit(
        self, conversation_id: str, message_id: str, *, verdict: str, body_hash: str, **kwargs: Any
    ) -> dict[str, Any]:
        assert conversation_id == CONVERSATION_ID
        self.hub.admits.append(
            {
                "message_id": message_id,
                "verdict": verdict,
                "body_hash": body_hash,
                "attachments_hash": kwargs.get("attachments_hash"),
                "files_hash": kwargs.get("files_hash"),
            }
        )
        if self.hub.lose_next_admit:
            self.hub.lose_next_admit = False
            raise TimeoutError("synthetic lost admit response")
        return {"ok": True}

    async def conversation_messages(self, conversation_id: str, **kwargs: Any) -> dict[str, Any]:
        if self.hub.history is None:
            return await super().conversation_messages(conversation_id, **kwargs)
        assert conversation_id == CONVERSATION_ID
        assert kwargs["endpoint_id"] == self.endpoint
        return {"messages": [dict(row) for row in self.hub.history]}


def _ref(message_id: str = MESSAGE_ID, *, revision: int | None = None) -> ConversationFeedRef:
    return ConversationFeedRef(
        conversation_id=CONVERSATION_ID,
        message_id=message_id,
        conversation_seq=1,
        mention=False,
        # Edits come from people only (hub §3); the hub states the class.
        sender_kind="human",
        edit_of=MESSAGE_ID if revision is not None else None,
        revision=revision,
    ).validated()


def _spine(monkeypatch, config_dir: Path, owner: Any, runner: Runner, hub: EditHub):
    """The production handler over the hub double, with the REAL screening core.

    ``run`` also does the loop's own bookkeeping for a hold (the composite-keyed
    retry row ``_persist_hold_backoff`` writes), so supersession meets both hold
    keyspaces exactly as in production.
    """

    from local_operator.team_bridge.connector import coalesce
    from local_operator.team_bridge.connector import conversation as conv
    from local_operator.team_bridge.store import Store

    chain = _trusted_runner(runner, Policy())
    server = tcd.FakeServer(
        notify={owner.endpoint_id: "all"},
        active={owner.endpoint_id: True},
        body=BODY,
        sender=dict(SENDER),
    )
    wakes: list[str] = []
    screened: list[dict[str, Any]] = []

    async def wire_for(_owner, _config_dir, _auth):
        return EditWire(server, owner.endpoint_id, hub)

    async def screen_item(o, item, *, config_dir, **_kw):
        item = dict(item)
        item["allocation"] = {"tier": 3, "sender_account_id": "acc_sender"}
        screened.append(item)
        return await screening.screen_message_async(
            o, item, config_dir=config_dir, policy=Policy(), runner=chain
        )

    async def deliver(o, payload, *, session_id, config_dir, **_kw):
        wakes.append(payload)
        return "delivered and woke the session"

    monkeypatch.setattr(conv, "_wire_for", wire_for)
    monkeypatch.setattr(conv, "screen_item", screen_item)
    monkeypatch.setattr(conv, "deliver_wake", deliver)
    monkeypatch.setattr(conv, "engagement_hold", lambda designation, config_dir: "")
    monkeypatch.setattr(coalesce, "CONNECTOR_COALESCER", coalesce.WakeCoalescer(window_s=0.0))

    def run(ref: ConversationFeedRef) -> dict[str, Any]:
        async def go():
            out = await conv.handle_conversation_available(
                owner,
                ref,
                config_dir=config_dir,
                auth_store=None,
                access=SimpleNamespace(credential_id=owner.credential_id, kind="oauth"),
            )
            await coalesce.CONNECTOR_COALESCER.flush_due(
                deliver=conv.deliver_wake, now=10**12, config_dir=config_dir
            )
            return out

        out = asyncio.run(go())
        if out.get("action") == "hold":
            Store(config_dir).persist_hold(owner, ref.encode(), str(out["code"]))
        return out

    return wakes, screened, run


def _rows(config_dir: Path, table: str, message_id: str) -> list[tuple[Any, ...]]:
    with closing(sqlite3.connect(state_db_path(config_dir))) as conn, conn:
        try:
            return conn.execute(
                f"SELECT * FROM {table} WHERE message_id = ?", (message_id,)
            ).fetchall()
        except sqlite3.OperationalError:
            return []


def _hold_keys_naming(config_dir: Path, message_id: str) -> list[str]:
    """Every stored hold key (bare or composite) whose SUBJECT is ``message_id``."""

    from local_operator.team_bridge.store import screening_hold_message_id

    with closing(sqlite3.connect(state_db_path(config_dir))) as conn, conn:
        return [
            str(row[0])
            for row in conn.execute("SELECT message_id FROM screening_holds").fetchall()
            if screening_hold_message_id(str(row[0])) == message_id
        ]


def _notices(config_dir: Path, message_id: str) -> list[dict[str, Any]]:
    return NotificationStore(config_dir).find_by_key(hr.notice_key("bep_recv", message_id))


def _held_original(config_dir, store, owner, wakes, run, runner) -> None:
    runner.reply = DOUBT
    held = run(_ref())
    assert held["action"] == "hold" and held["code"] == "model_hold"
    assert store.screening_hold(owner, MESSAGE_ID)["hold_code"] == "model_hold"
    assert len(_notices(config_dir, MESSAGE_ID)) == 1  # a person's message: one notice
    assert wakes == []


# -- the plain-arrival hole --------------------------------------------------------


def test_an_edit_ref_never_takes_the_plain_arrival_path(rig, monkeypatch) -> None:  # noqa: F811
    """A body that does not name the ref's original/revision (or carries files) holds."""

    config_dir, store, owner = rig
    hub = EditHub()
    runner = Runner(DELIVER)
    wakes, screened, run = _spine(monkeypatch, config_dir, owner, runner, hub)

    for served in (
        {"edit_of": None, "revision": None},  # an old hub that ignored the revision id
        {"edit_of": "bcmsg_someother", "revision": 2},
        {"edit_of": MESSAGE_ID, "revision": 3},
        {"edit_of": MESSAGE_ID, "revision": True},
        {"edit_of": MESSAGE_ID, "revision": 2, "file_count": 1},  # a revision is text-only
    ):
        hub.messages[REV2] = {"body": EDITED, **served}
        out = run(_ref(REV2, revision=2))
        assert (out["action"], out["code"]) == ("hold", "edit_binding_mismatch"), served

    assert screened == [] and runner.calls == 0
    assert hub.admits == [] and wakes == []
    assert _rows(config_dir, "screening_receipts", REV2) == []


def test_edit_refs_are_never_batch_screened(rig, monkeypatch) -> None:  # noqa: F811
    from local_operator.team_bridge.connector import batch_screen

    config_dir, _store, owner = rig
    fetched: list[str] = []

    async def no_fetch(client, ref, owner, access):  # pragma: no cover - must not run
        fetched.append(ref.message_id)
        return None

    from local_operator.team_bridge.connector import conversation as conv

    monkeypatch.setattr(conv, "_fetch_body", no_fetch)
    monkeypatch.setattr(conv, "_producer_fence", lambda *a, **k: "")
    monkeypatch.setattr(conv, "engagement_hold", lambda *a, **k: "")

    async def go():
        with batch_screen.prescreen_scope():
            return await batch_screen.prescreen_conversation_refs(
                owner,
                [_ref(REV2, revision=2), _ref(REV3, revision=3)],
                config_dir=config_dir,
                access=None,
                auth_store=None,
                wire=object(),
            )

    assert asyncio.run(go()) == 0 and fetched == []


def test_edit_refs_reach_the_conversation_lane_from_the_feed_and_the_retry_row() -> None:
    """The tag's ``:`` once made the feed plan SKIP every edit ref and sent its
    composite retry row down the pair lane; the parser stays strict elsewhere."""

    from local_operator.team_bridge.connector import loop as loop_mod
    from local_operator.team_bridge.connector import wake as wake_mod
    from local_operator.team_bridge.events import plan_feed_refs

    ref = _ref(REV2, revision=2)
    plan = plan_feed_refs([ref.encode()])
    assert plan.conversation_deliveries == (ref,) and plan.skipped == ()
    assert loop_mod._conversation_hold_ref(ref.encode()) == ref
    assert wake_mod.parse_event_ref("a:b=c:d") is None
    assert wake_mod.parse_event_ref(ref.encode().replace("/edit_of=", "/other=")) is None
    assert wake_mod.parse_event_ref(ref.encode() + ":3") is None


# -- re-screen on edit ---------------------------------------------------------------


def test_edit_rescreens_the_revision_under_its_own_receipt(rig, monkeypatch) -> None:  # noqa: F811
    config_dir, store, owner = rig
    hub = EditHub()
    runner = Runner(DELIVER)
    wakes, screened, run = _spine(monkeypatch, config_dir, owner, runner, hub)

    assert run(_ref())["action"] == "delivered"
    original_receipt = _rows(config_dir, "screening_receipts", MESSAGE_ID)
    assert len(original_receipt) == 1

    hub.edit(REV2, EDITED, 2)
    out = run(_ref(REV2, revision=2))

    assert out["action"] == "delivered"
    # screen_item saw the REVISION's bytes under the revision id, unforced.
    revision_item = screened[-1]
    assert revision_item["message"]["id"] == REV2
    assert revision_item["message"]["body"]["text"] == EDITED
    assert "edit_review" not in revision_item
    assert runner.calls == 2
    # Its receipt is its own write-once row; the original's is byte-identical.
    (revision_receipt,) = store_receipts = [
        row for row in _rows(config_dir, "screening_receipts", REV2)
    ]
    assert store_receipts and revision_receipt[2] == _sha(EDITED)
    assert _rows(config_dir, "screening_receipts", MESSAGE_ID) == original_receipt
    # The admission names the revision and its hash, text-only.
    assert hub.admits[-1] == {
        "message_id": REV2,
        "verdict": "allow",
        "body_hash": _sha(EDITED),
        "attachments_hash": None,
        "files_hash": None,
    }
    assert store.edit_supersession(owner, MESSAGE_ID) is None  # it was admitted, not held
    assert store.edit_revision(owner, REV2)["edit_of"] == MESSAGE_ID


def test_edit_card_labelled_and_original_card_untouched(rig, monkeypatch) -> None:  # noqa: F811
    config_dir, store, owner = rig
    hub = EditHub()
    wakes, _screened, run = _spine(monkeypatch, config_dir, owner, Runner(DELIVER), hub)

    assert run(_ref())["action"] == "delivered"
    original_card = wakes[0]
    original_reservation = store.body_reservation(owner, CONVERSATION_ID, MESSAGE_ID)
    assert "edit_of" not in original_card

    hub.edit(REV2, EDITED, 2)
    assert run(_ref(REV2, revision=2))["action"] == "delivered"

    assert len(wakes) == 2 and wakes[0] == original_card  # a NEW event, never a rewrite
    edit_card = wakes[1]
    assert f"message_id: {REV2}" in edit_card
    assert (
        f"edit_of: {MESSAGE_ID} (revision 2): the sender changed an earlier message; "
        "the earlier text is unchanged where you saw it"
    ) in edit_card
    # The reply route points at the original: a revision id is never a reply target.
    assert "in_reply_to_message_id = edit_of" in edit_card
    assert "in_reply_to_message_id = this message_id" not in edit_card
    assert EDITED not in edit_card  # the card stays metadata only
    # The original's reservation (its admitted rev-1 bytes) is unchanged, and
    # replaying the original posts no second card.
    assert store.body_reservation(owner, CONVERSATION_ID, MESSAGE_ID) == original_reservation
    # Once a revision is on record the original's ref retires before any other
    # path (review R1-M1), so a replay is ``superseded`` rather than ``duplicate``:
    # terminal either way, and no second card.
    assert run(_ref())["action"] == "superseded" and len(wakes) == 2
    assert store.body_reservation(owner, CONVERSATION_ID, MESSAGE_ID) == original_reservation


def test_an_older_revision_after_a_newer_one_is_superseded(rig, monkeypatch) -> None:  # noqa: F811
    config_dir, store, owner = rig
    hub = EditHub()
    runner = Runner(DELIVER)
    wakes, _screened, run = _spine(monkeypatch, config_dir, owner, runner, hub)
    hub.edit(REV2, EDITED, 2)
    hub.edit(REV3, EDITED_3, 3)

    assert run(_ref(REV3, revision=3))["action"] == "delivered"
    calls = runner.calls
    out = run(_ref(REV2, revision=2))

    assert out["action"] == "superseded"
    assert runner.calls == calls and len(wakes) == 1
    assert [a["message_id"] for a in hub.admits] == [REV3]


# -- held-message edit ---------------------------------------------------------------


def test_held_message_edit_supersedes_and_forces_review(rig, monkeypatch) -> None:  # noqa: F811
    config_dir, store, owner = rig
    hub = EditHub()
    runner = Runner(DOUBT)
    wakes, screened, run = _spine(monkeypatch, config_dir, owner, runner, hub)
    _held_original(config_dir, store, owner, wakes, run, runner)
    assert _hold_keys_naming(config_dir, MESSAGE_ID)  # bare + composite rows

    runner.reply = DELIVER  # the screener would ALLOW the new text
    hub.edit(REV2, EDITED, 2)
    out = run(_ref(REV2, revision=2))

    assert (out["action"], out["code"]) == ("hold", hr.EDIT_REVIEW_HOLD)
    assert screened[-1]["edit_review"] is True and runner.calls == 2
    # The original: superseded, every hold row gone, its notice taken down.
    supersession = store.edit_supersession(owner, MESSAGE_ID)
    assert supersession is not None
    assert (supersession["superseded_by"], supersession["revision"]) == (REV2, 2)
    assert supersession["prior_hold_code"] == "model_hold"
    assert _hold_keys_naming(config_dir, MESSAGE_ID) == []
    assert all(notice["dismissed"] for notice in _notices(config_dir, MESSAGE_ID))
    # Its decision row and (absent) receipt are untouched evidence.
    assert store.work_scope_decision(owner, MESSAGE_ID)["body_sha256"] == _sha(BODY)
    # The revision: held edit_review with a decision row, no receipt, no card, no wake.
    assert store.screening_hold(owner, REV2)["hold_code"] == hr.EDIT_REVIEW_HOLD
    decision = store.work_scope_decision(owner, REV2)
    assert decision["hold_code"] == hr.EDIT_REVIEW_HOLD and decision["eligible"] == 1
    assert decision["screener_verdict"] == "deliver"
    assert decision["body_sha256"] == _sha(EDITED)
    assert _rows(config_dir, "screening_receipts", REV2) == []
    assert hub.admits == [] and wakes == []
    # A re-drive replays the review from its decision row: no second model call.
    assert run(_ref(REV2, revision=2))["code"] == hr.EDIT_REVIEW_HOLD
    assert runner.calls == 2 and wakes == []
    # The original never comes back, even on a replayed ref.
    assert run(_ref())["action"] == "superseded" and wakes == []

    # The person's Deliver on the NEW version is the only way out.
    _decide(config_dir, owner, "deliver", body=EDITED, message_id=REV2)
    delivered = run(_ref(REV2, revision=2))
    assert delivered["action"] == "delivered"
    assert hub.admits == [
        {
            "message_id": REV2,
            "verdict": "allow",
            "body_hash": _sha(EDITED),
            "attachments_hash": None,
            "files_hash": None,
        }
    ]
    assert len(wakes) == 1 and f"edit_of: {MESSAGE_ID} (revision 2)" in wakes[0]
    assert store.owner_release(owner, REV2)["outcome"] == "admitted"


def test_rejected_original_edit_forced_to_review(rig, monkeypatch) -> None:  # noqa: F811
    config_dir, store, owner = rig
    hub = EditHub()
    runner = Runner(PRYING)
    wakes, screened, run = _spine(monkeypatch, config_dir, owner, runner, hub)
    assert run(_ref())["action"] == "rejected"

    runner.reply = DELIVER
    hub.edit(REV2, EDITED, 2)
    out = run(_ref(REV2, revision=2))

    assert (out["action"], out["code"]) == ("hold", hr.EDIT_REVIEW_HOLD)
    assert store.edit_supersession(owner, MESSAGE_ID)["prior_hold_code"] == "rejected"
    # The original's reject receipt is never modified.
    (reject,) = _rows(config_dir, "screening_receipts", MESSAGE_ID)
    assert "reject" in reject
    assert [a["verdict"] for a in hub.admits] == ["reject"] and wakes == []

    # Rev 3 after a refused rev 2: the chain keeps the review (no probe loop).
    runner.reply = PRYING
    hub.edit(REV3, EDITED_3, 3)
    hub.edit(REV2, EDITED, 2)
    # (rev 2 is still held edit_review, so rev 3 supersedes rev 2 as well)
    runner.reply = DELIVER
    out3 = run(_ref(REV3, revision=3))
    assert out3["code"] == hr.EDIT_REVIEW_HOLD
    assert store.edit_supersession(owner, REV2)["prior_hold_code"] == hr.EDIT_REVIEW_HOLD


def test_a_refused_revision_forces_review_on_the_next_one(rig, monkeypatch) -> None:  # noqa: F811
    """Rev 2 rejected (original admitted) -> rev 3 allowed is still reviewed."""

    config_dir, store, owner = rig
    hub = EditHub()
    runner = Runner(DELIVER)
    wakes, _screened, run = _spine(monkeypatch, config_dir, owner, runner, hub)
    assert run(_ref())["action"] == "delivered"
    runner.reply = PRYING
    hub.edit(REV2, EDITED, 2)
    assert run(_ref(REV2, revision=2))["action"] == "rejected"

    runner.reply = DELIVER
    hub.edit(REV3, EDITED_3, 3)
    out = run(_ref(REV3, revision=3))

    assert out["code"] == hr.EDIT_REVIEW_HOLD
    assert store.edit_supersession(owner, REV2)["prior_hold_code"] == "rejected"
    assert store.edit_supersession(owner, MESSAGE_ID) is None  # admitted: untouched
    assert len(wakes) == 1


def test_transient_hold_original_not_superseded(rig, monkeypatch) -> None:  # noqa: F811
    config_dir, store, owner = rig
    hub = EditHub()
    runner = Runner(DELIVER)
    wakes, screened, run = _spine(monkeypatch, config_dir, owner, runner, hub)
    store.persist_hold(owner, MESSAGE_ID, "screening_unavailable")
    store.persist_hold(owner, _ref().encode(), "screening_unavailable")

    hub.edit(REV2, EDITED, 2)
    out = run(_ref(REV2, revision=2))

    assert out["action"] == "delivered"
    assert "edit_review" not in screened[-1]
    assert store.edit_supersession(owner, MESSAGE_ID) is None
    assert store.screening_hold(owner, MESSAGE_ID)["hold_code"] == "screening_unavailable"
    # The original's re-drive retires it unscreened: the old text never arrives
    # AFTER its edit (review R1-M1). No body read, screen, admit, card or wake,
    # and its retry rows go with it.
    calls = (runner.calls, len(screened), list(hub.body_calls))
    out = run(_ref())
    assert out == {"action": "superseded", "message_id": MESSAGE_ID, "detail": "edit_on_record"}
    assert (runner.calls, len(screened), hub.body_calls) == calls
    assert [a["message_id"] for a in hub.admits] == [REV2]
    assert len(wakes) == 1 and f"edit_of: {MESSAGE_ID} (revision 2)" in wakes[0]
    assert _hold_keys_naming(config_dir, MESSAGE_ID) == []
    assert _rows(config_dir, "screening_receipts", MESSAGE_ID) == []


def test_original_arriving_after_its_edit_is_retired_unscreened(
    rig, monkeypatch  # noqa: F811
) -> None:
    """Out of order, with no hold at all: the revision lands first, then the original."""

    config_dir, store, owner = rig
    hub = EditHub()
    runner = Runner(DELIVER)
    wakes, screened, run = _spine(monkeypatch, config_dir, owner, runner, hub)

    hub.edit(REV2, EDITED, 2)
    assert run(_ref(REV2, revision=2))["action"] == "delivered"
    assert len(screened) == 1 and hub.body_calls == [REV2]

    out = run(_ref())
    assert (out["action"], out["detail"]) == ("superseded", "edit_on_record")
    assert len(screened) == 1 and hub.body_calls == [REV2]  # the old bytes never read
    assert [a["message_id"] for a in hub.admits] == [REV2] and len(wakes) == 1
    assert _rows(config_dir, "screening_receipts", MESSAGE_ID) == []
    # The loop treats it as terminal, so no retry row is kept for it.
    from local_operator.team_bridge.connector import loop as loop_mod

    assert out["action"] in loop_mod._TERMINAL_REDRIVE_ACTIONS
    # Another message (no revision on record) still takes the ordinary path.
    hub.messages["bcmsg_other001"] = {"body": BODY}
    assert not store.has_edit_revision_of(owner, "bcmsg_other001")


def test_an_edit_body_read_naming_a_non_human_author_holds(rig, monkeypatch) -> None:  # noqa: F811
    """QA Q-1: the feed says ``human``; a ``/body`` that says otherwise is not trusted."""

    config_dir, store, owner = rig
    hub = EditHub()
    runner = Runner(DELIVER)
    wakes, screened, run = _spine(monkeypatch, config_dir, owner, runner, hub)

    # The QA repro: a well-formed ``agent`` body read reached screening and admit.
    hub.edit(REV2, EDITED, 2, sender_kind="agent")
    out = run(_ref(REV2, revision=2))
    assert (out["action"], out["code"]) == ("hold", "edit_binding_mismatch")
    # QA O-3: since bridge-screen-v9 (#4987) ``screening_routing`` forwards the
    # server-stated ``integration`` class to the screener, so an integration-class
    # edit body must still stop at the binding check, never reach a v9 screen.
    hub.edit(REV2, EDITED, 2, sender_kind="integration")
    out = run(_ref(REV2, revision=2))
    assert (out["action"], out["code"]) == ("hold", "edit_binding_mismatch")
    # Every other non-human word holds too (some already at the card's sender check).
    for kind in ("app", "unknown", "", None):
        hub.edit(REV2, EDITED, 2, sender_kind=kind)
        assert run(_ref(REV2, revision=2))["action"] == "hold", kind

    assert screened == [] and runner.calls == 0
    assert hub.admits == [] and wakes == []
    assert store.edit_revision(owner, REV2) is None  # never bound, never reserved
    assert _rows(config_dir, "body_reservations", REV2) == []


def test_an_edit_keeps_a_locally_discarded_originals_parked_rows(api) -> None:  # noqa: F811
    """Review R1-m3: a settled (local Discard) review is not "pending"; its rows stay listed."""

    from tests.unit.team_bridge.test_hold_release import (
        EIGHT_DAYS_S,
        HOLDS,
        LOCAL_TERMINAL,
        NEW_WORK,
        _age_decision,
        _listed,
        _receipt_body,
    )

    config_dir, store, owner, call = api
    _screen(config_dir, owner, Runner(NEW_WORK))
    _age_decision(config_dir, EIGHT_DAYS_S)
    (item,) = _listed(call)
    out = call("POST", f"{HOLDS}/{MESSAGE_ID}/discard", json=_receipt_body(item["discard_receipt"]))
    assert out.status_code == 200, out.text
    assert store.owner_release(owner, MESSAGE_ID)["outcome"] == LOCAL_TERMINAL
    parked = _hold_keys_naming(config_dir, MESSAGE_ID)
    assert parked

    edit = store.supersede_for_edit(owner, MESSAGE_ID, REV2, 2, conversation_id=CONVERSATION_ID)

    # The revision is still forced into review; the settled original is left alone.
    assert edit == {
        "stale": False,
        "force_review": True,
        "superseded": (),
        "prior_subjects": (MESSAGE_ID,),
    }
    assert store.edit_supersession(owner, MESSAGE_ID) is None
    assert _hold_keys_naming(config_dir, MESSAGE_ID) == parked
    assert store.owner_release(owner, MESSAGE_ID)["outcome"] == LOCAL_TERMINAL
    (after,) = _listed(call)
    assert after["message_id"] == MESSAGE_ID
    assert after["decision"]["outcome"] == LOCAL_TERMINAL
    # A re-drive of the same revision keeps the forced review.
    again = store.supersede_for_edit(owner, MESSAGE_ID, REV2, 2, conversation_id=CONVERSATION_ID)
    assert again == {
        "stale": False,
        "force_review": True,
        "superseded": (),
        "prior_subjects": (MESSAGE_ID,),
    }


def test_a_revisions_lost_admit_recovers_from_the_originals_history_row(
    rig, monkeypatch  # noqa: F811
) -> None:
    """Review R1-m4: the hub records a revision's admit on the ORIGINAL's row (hub §7)."""

    config_dir, store, owner = rig
    hub = EditHub()
    runner = Runner(DOUBT)
    wakes, _screened, run = _spine(monkeypatch, config_dir, owner, runner, hub)
    _held_original(config_dir, store, owner, wakes, run, runner)
    runner.reply = DELIVER
    hub.edit(REV2, EDITED, 2)
    assert run(_ref(REV2, revision=2))["code"] == hr.EDIT_REVIEW_HOLD
    _decide(config_dir, owner, "deliver", body=EDITED, message_id=REV2)

    # The hub records the person's allow, but its response is lost.
    hub.lose_next_admit = True
    assert run(_ref(REV2, revision=2))["action"] == "hold"
    assert [a["message_id"] for a in hub.admits] == [REV2] and wakes == []

    def row(**over: Any) -> dict[str, Any]:
        base = {
            "id": MESSAGE_ID,
            "seq": 1,
            "conversation_id": CONVERSATION_ID,
            "body": EDITED,
            "body_hash": _sha(EDITED),
            "edited": True,
            "revision": 2,
            "latest_revision": 2,
            "edit_state": "current",
        }
        return {**base, **over}

    # Rows that do not prove THIS revision never settle it.
    for wrong in (
        row(id=REV2),  # a revision id is never a history row
        row(revision=None, body=None),  # nothing admitted yet
        row(revision=3, latest_revision=3),  # another revision's body
        row(revision=True),
    ):
        hub.history = [wrong]
        out = run(_ref(REV2, revision=2))
        assert out["action"] == "hold", wrong
        assert len(hub.admits) == 1 and wakes == []

    hub.history = [row()]
    delivered = run(_ref(REV2, revision=2))
    assert delivered["action"] == "delivered", delivered
    assert len(hub.admits) == 1  # recovered, never re-posted
    assert len(wakes) == 1 and f"edit_of: {MESSAGE_ID} (revision 2)" in wakes[0]
    assert store.owner_release(owner, REV2)["outcome"] == "admitted"


# -- receipt invalidation ---------------------------------------------------------------


def test_signed_deliver_on_the_original_consumed_after_the_edit_delivers_nothing(
    rig, monkeypatch  # noqa: F811
) -> None:
    config_dir, store, owner = rig
    hub = EditHub()
    runner = Runner(DOUBT)
    wakes, _screened, run = _spine(monkeypatch, config_dir, owner, runner, hub)
    _held_original(config_dir, store, owner, wakes, run, runner)
    _decide(config_dir, owner, "deliver")  # signed, queued, not yet consumed
    assert store.owner_release(owner, MESSAGE_ID)["outcome"] == "pending"

    runner.reply = DELIVER
    hub.edit(REV2, EDITED, 2)
    assert run(_ref(REV2, revision=2))["code"] == hr.EDIT_REVIEW_HOLD
    assert store.owner_release(owner, MESSAGE_ID)["outcome"] == "refused:hold_superseded"

    # The connector consumes the queued word now: nothing is delivered.
    assert run(_ref())["action"] == "superseded"
    # And screening itself refuses it if ever asked (setting-independent).
    out = _screen(config_dir, owner, Runner(DELIVER))
    assert (out.disposition, out.hold_code) == ("hold", hr.HOLD_SUPERSEDED)
    assert store.owner_release(owner, MESSAGE_ID)["outcome"] == "refused:hold_superseded"
    assert _rows(config_dir, "screening_receipts", MESSAGE_ID) == []
    assert hub.admits == [] and wakes == []
    assert _hold_keys_naming(config_dir, MESSAGE_ID) == []  # no hold row written back


def test_desktop_deliver_superseded_is_409(api, monkeypatch) -> None:  # noqa: F811
    config_dir, store, owner, call = api
    hub = EditHub()
    runner = Runner(DOUBT)
    wakes, _screened, run = _spine(monkeypatch, config_dir, owner, runner, hub)
    _held_original(config_dir, store, owner, wakes, run, runner)
    runner.reply = DELIVER
    hub.edit(REV2, EDITED, 2)
    assert run(_ref(REV2, revision=2))["code"] == hr.EDIT_REVIEW_HOLD

    for word in ("deliver", "discard"):
        out = call("POST", f"/v1/desktop/team-bridge/holds/{MESSAGE_ID}/{word}", json=_body())
        assert out.status_code == 409
        assert out.json()["detail"] == {
            "code": "hold_superseded",
            "message": "This message was edited. Review the new version instead.",
        }
    assert store.owner_release(owner, MESSAGE_ID) is None  # nothing was signed

    listed = call(
        "GET", "/v1/desktop/team-bridge/holds", params={"expected_account_id": "acc_recv"}
    ).json()["result"]
    (item,) = listed["items"]
    assert item["message_id"] == REV2 and item["hold_code"] == hr.EDIT_REVIEW_HOLD
    assert (item["edit_of"], item["revision"]) == (MESSAGE_ID, 2)
    assert item["releasable"] is True and item["actionable"] is True
    assert MESSAGE_ID not in [i["message_id"] for i in listed["items"]]

    ok = call(
        "POST",
        f"/v1/desktop/team-bridge/holds/{REV2}/deliver",
        json=_body(body_sha256=_sha(EDITED)),
    )
    assert ok.status_code == 200 and ok.json()["result"]["state"] == "released"


def test_a_rev1_hash_never_releases_the_revision_and_the_original_receipt_stays_valid(
    rig, monkeypatch  # noqa: F811
) -> None:
    config_dir, store, owner = rig
    hub = EditHub()
    runner = Runner(DOUBT)
    wakes, _screened, run = _spine(monkeypatch, config_dir, owner, runner, hub)
    _held_original(config_dir, store, owner, wakes, run, runner)
    _decide(config_dir, owner, "deliver")
    assert run(_ref())["action"] == "delivered"  # the original's released delivery stands
    released_receipt = _rows(config_dir, "screening_receipts", MESSAGE_ID)
    assert store.owner_release(owner, MESSAGE_ID)["outcome"] == "admitted"

    # The edit of an ADMITTED message follows the normal path; the screener holds it.
    hub.edit(REV2, EDITED, 2)
    assert run(_ref(REV2, revision=2))["code"] == "model_hold"
    assert store.edit_supersession(owner, MESSAGE_ID) is None

    # The desktop refuses to sign rev-1 bytes for the revision id.
    from local_operator.server.utils.desktop_team_bridge_holds import HoldRefused

    with pytest.raises(HoldRefused) as refused:
        _decide(config_dir, owner, "deliver", body=BODY, message_id=REV2)
    assert refused.value.code == "snapshot_stale"

    # A genuinely SIGNED release carrying the rev-1 hash for the revision id
    # (signed while its decision row was forged to rev 1, then put back) is
    # refused where it is consumed: the existing decision check.
    with closing(sqlite3.connect(state_db_path(config_dir))) as conn, conn:
        real = conn.execute(
            "SELECT body_sha256 FROM work_scope_decisions WHERE message_id = ?", (REV2,)
        ).fetchone()[0]
        conn.execute(
            "UPDATE work_scope_decisions SET body_sha256 = ? WHERE message_id = ?",
            (_sha(BODY), REV2),
        )
    _decide(config_dir, owner, "deliver", body=BODY, message_id=REV2)
    with closing(sqlite3.connect(state_db_path(config_dir))) as conn, conn:
        conn.execute(
            "UPDATE work_scope_decisions SET body_sha256 = ? WHERE message_id = ?",
            (real, REV2),
        )
    assert run(_ref(REV2, revision=2))["action"] == "hold"
    assert store.owner_release(owner, REV2)["outcome"] == "refused:decision_changed"
    assert [a["message_id"] for a in hub.admits] == [MESSAGE_ID] and len(wakes) == 1
    # The original's released receipt is still the same valid row.
    assert _rows(config_dir, "screening_receipts", MESSAGE_ID) == released_receipt
    assert store.owner_release(owner, MESSAGE_ID)["outcome"] == "admitted"


# -- cost and caching ---------------------------------------------------------------------


def test_rapid_revisions_screen_newest_only(rig, monkeypatch) -> None:  # noqa: F811
    """Three revisions drained in ONE pass cost ONE screening (the newest)."""

    from local_operator.team_bridge import pull as pull_mod
    from local_operator.team_bridge.connector import loop as loop_mod

    config_dir, store, owner = rig
    hub = EditHub()
    runner = Runner(DELIVER)
    wakes, screened, _run = _spine(monkeypatch, config_dir, owner, runner, hub)
    hub.edit(REV2, EDITED, 2)
    hub.edit(REV3, EDITED_3, 3)
    hub.edit(REV4, EDITED_4, 4)
    refs = [_ref(REV2, revision=2).encode(), _ref(REV4, revision=4).encode()]
    refs.insert(1, _ref(REV3, revision=3).encode())

    async def no_events(*_a, **_k):
        return None

    async def no_retries(*_a, **_k):
        return {"due": 0, "outcomes": []}

    monkeypatch.setattr(pull_mod, "events", no_events)
    monkeypatch.setattr(pull_mod, "drain_feed_refs", lambda *_a, **_k: list(refs))
    monkeypatch.setattr(loop_mod, "retry_due_holds", no_retries)

    out = asyncio.run(
        loop_mod._run_iteration_inner(
            owner,
            config_dir=config_dir,
            access=SimpleNamespace(credential_id=owner.credential_id, kind="oauth"),
            auth_store=None,
        )
    )

    assert runner.calls == 1 and [item["message"]["id"] for item in screened] == [REV4]
    assert hub.body_calls == [REV4]
    actions = {(h.get("message_id"), h.get("action")) for h in out["handled"]}
    assert {(REV2, "superseded"), (REV3, "superseded"), (REV4, "delivered")} <= actions
    assert [a["message_id"] for a in hub.admits] == [REV4] and len(wakes) == 1


def test_edit_review_not_cached_by_body(rig, monkeypatch) -> None:  # noqa: F811
    """The same text sent FRESH is screened on its own and delivered."""

    config_dir, store, owner = rig
    hub = EditHub()
    runner = Runner(DOUBT)
    wakes, _screened, run = _spine(monkeypatch, config_dir, owner, runner, hub)
    _held_original(config_dir, store, owner, wakes, run, runner)
    runner.reply = DELIVER
    hub.edit(REV2, EDITED, 2)
    assert run(_ref(REV2, revision=2))["code"] == hr.EDIT_REVIEW_HOLD
    with closing(sqlite3.connect(state_db_path(config_dir))) as conn, conn:
        cached = conn.execute(
            "SELECT COUNT(*) FROM screening_answer_holds WHERE hold_code = ?",
            (hr.EDIT_REVIEW_HOLD,),
        ).fetchone()[0]
    assert cached == 0

    fresh = "bcmsg_fresh0001"
    hub.messages[fresh] = {"body": EDITED}
    calls = runner.calls
    out = run(_ref(fresh))

    assert out["action"] == "delivered" and runner.calls == calls + 1
    assert hub.admits[-1]["message_id"] == fresh and len(wakes) == 1


def test_a_forced_review_never_adopts_a_cached_allow_for_the_same_bytes(rig) -> None:  # noqa: F811
    """A receipt-cache hit for these bytes is not the person's word on an edit."""

    config_dir, store, owner = rig
    first = _screen(config_dir, owner, Runner(DELIVER), item=_item(body=EDITED))
    assert first.disposition == "deliver"

    item = _item(body=EDITED, message_id=REV2)
    item["edit_review"] = True
    runner = Runner(DELIVER)
    forced = _screen(config_dir, owner, runner, item=item)

    assert (forced.disposition, forced.hold_code) == ("hold", hr.EDIT_REVIEW_HOLD)
    assert runner.calls == 1  # screened afresh, not served from the cache
    assert _rows(config_dir, "screening_receipts", REV2) == []


# -- reply binding --------------------------------------------------------------------


def test_a_reply_binds_to_the_original_via_its_revision(rig, monkeypatch) -> None:  # noqa: F811
    config_dir, store, owner = rig
    hub = EditHub()
    runner = Runner(DOUBT)
    wakes, _screened, run = _spine(monkeypatch, config_dir, owner, runner, hub)
    _held_original(config_dir, store, owner, wakes, run, runner)
    runner.reply = DELIVER
    hub.edit(REV2, EDITED, 2)
    run(_ref(REV2, revision=2))
    designated = store.designated_session_for(owner)
    assert designated
    # Nothing admitted yet: neither id is a reply target.
    assert (
        store.admitted_inbound_reservation_readonly(
            owner, in_reply_to_message_id=MESSAGE_ID, designated_session=designated
        )
        is None
    )
    _decide(config_dir, owner, "deliver", body=EDITED, message_id=REV2)
    assert run(_ref(REV2, revision=2))["action"] == "delivered"

    bound = store.admitted_inbound_reservation_readonly(
        owner, in_reply_to_message_id=MESSAGE_ID, designated_session=designated
    )
    assert bound == {"conversation_id": CONVERSATION_ID, "message_id": MESSAGE_ID}


def test_the_tool_refuses_a_revision_id_as_reply_target(rig, monkeypatch) -> None:  # noqa: F811
    from typing import cast

    from local_operator.team_bridge.client import TeamBridgeClient
    from local_operator.team_bridge.tool import (
        BridgeRuntime,
        _validate_reply_destination,
    )

    config_dir, store, owner = rig
    store.supersede_for_edit(owner, MESSAGE_ID, REV2, 2, conversation_id=CONVERSATION_ID)
    runtime = BridgeRuntime(
        client=cast(TeamBridgeClient, object()),
        config_dir=config_dir,
        tenant_id=owner.tenant_id,
        owner=owner,
        session_id="s1",
    )

    refused = _validate_reply_destination(
        runtime, {"in_reply_to_message_id": REV2, "channel_id": CONVERSATION_ID}
    )

    assert refused is not None and refused["code"] == "reply_binding_revision"
    assert MESSAGE_ID in json.dumps(refused)
