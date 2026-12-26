"""Per-recipient delivery state (contract v1): the recipient half.

Three layers, each at its own seam:

* the ONE pure mapping (``store.delivery_hold_class`` / ``store.refusal_class``)
  — a table over every closed screening category and every hold code the
  codebase emits, so a new category or code cannot silently leak or guess;
* the transport (``TeamBridgeClient``) — the new admit field and PUT route, and
  their degradation against an older hub;
* the connector — publish on hold and on reject, nothing raw on the wire, and
  the local owner notification when the hub reports a suspected probe.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import re
import time
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest

from local_operator.team_bridge import client as tb_client
from local_operator.team_bridge import pull as pull_mod
from local_operator.team_bridge import store as store_mod
from local_operator.team_bridge.client import BridgeRefusal
from local_operator.team_bridge.connector import conversation as conversation_mod
from local_operator.team_bridge.connector import loop as loop_mod
from local_operator.team_bridge.screening import HOLD_CODES, ScreenResult
from local_operator.team_bridge.store import (
    DELIVERY_HOLD_CLASSES,
    REFUSAL_CLASSES,
    Store,
    delivery_hold_class,
    refusal_class,
)
from local_operator.team_bridge.types import SCREENING_CATEGORIES
from tests.unit.team_bridge.test_client import _err, _make_client, _ok
from tests.unit.team_bridge.test_conversation_delivery import (
    FakeServer,
    FakeWire,
    _enroll,
    _owner,
    _persist_fake_receipt,
    _receipt,
    _ref,
    _wire_rig,
)

CID = "bcv_abcdefgh"
MID = "bcmsg_abcdef01"


@pytest.fixture(autouse=True)
def _destination_open(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(tb_client, "org_oauth_destination_allowed", lambda base: True)


# ---------------------------------------------------------------------------
# the mapping
# ---------------------------------------------------------------------------

#: Contract v1's category table, restated here so a change to either side is a
#: visible test diff rather than a silent re-mapping.
_EXPECTED_REFUSAL = {
    "prompt_injection": "manipulation",
    "social_engineering": "manipulation",
    "personal_info_request": "personal_info",
    "harassment": "abusive",
    "malicious_link": "unsafe_content",
    "spam": "unsafe_content",
    "out_of_scope_work": "out_of_scope",
    "new_work_request": "out_of_scope",
}

_SCREENING_UNAVAILABLE = {
    "provider_error",
    "breaker_open",
    "parse_failed",
    "runner_unavailable",
    "retry_later",
    "policy_stale",
    "template_mismatch",
    "model_identity_mismatch",
    "model_identity_unknown",
    "owner_changed",
    "stale_generation",
    "busy",
    "budget_exhausted",
    # The connector's own "screen_item answered nothing" (see the helper's note).
    "screening_unavailable",
    # Blank on every hop: NOT cached, re-screened on the backoff (2026-11-09).
    "empty_reply",
    # ``model_refused``/``reply_truncated`` moved OUT (2026-11-09): both are
    # cached answers that are never re-screened, so "temporarily unavailable"
    # was untrue; they are owner-review holds and publish ``awaiting_review``.
    "batch_unresolved",
    # No evaluated screening model is reachable: nothing judged the message.
    "screening_model_unavailable",
    # Spine codes written before any verdict and re-driven on the retry backoff
    # (holds trace 2026-11-18: ``conversation_failed`` published "Held for
    # review" for every message during the 19:13-19:46Z hub outage).
    "conversation_failed",
    "retry_failed",
    "hold",
    "body_unavailable",
    "body_hash_mismatch",
    "mismatched_id",
    "edit_binding_mismatch",
    "sender_malformed",
    "attachments_malformed",
    "envelope_missing",
    "bridge_meta_invalid",
    "display_context_invalid",
    "attachments_unbound",
    "files_unbound",
    "stale_claim",
    "stale_claim_retry",
    "state_unreadable",
    "not_enrolled",
    "owner_mismatch",
    "privacy_pending",
    "privacy_control_unavailable",
}
# Delivery-side waits
# after a verdict, or owner-setup waits like ``bridge_off`` (holds trace).
_DELIVERY_PENDING = {
    "delivery_failed",
    # a replayed card id the receiver still holds in flight: the SAME id is
    # re-sent on the retry backoff (PR #3478 QA r1), so it is transient.
    "card_unconfirmed",
    "bridge_off",
    "phase_refused",
    "ack_recovery",
    "ack_refused",
    "ack_not_confirmed",
    "envelope_refused",
    "receipt_unavailable",
    "reservation_refused",
    "invalid_body_reservation",
    "credential_changed",
    "consent_revoked",
    "no_designation",
    "open_chief_of_staff",
    "badge_only",
    "claimed_elsewhere",
}
# ``awaiting_review`` BY DECISION, not by fall-through: a person decides (the
# owner-review and work-scope holds), or the hold is terminal and fail-closed so
# only the owner can move it — claiming a transient delay would be false.
_AWAITING_REVIEW = {
    # a person decides (``screening_failed``: Deliver via S-8 re-screen, or Discard)
    "screening_failed",
    # card hand-off identity refusals no retry clears on its own: a legacy row
    # with no provenance (never auto-replayed), a binding that no longer matches
    # the live owner/session/state, and partition drift (PR #3478 QA r1).
    "card_provenance_unknown",
    "card_binding_mismatch",
    "card_handoff_split",
    # owner-action holds: only the owner can restore the authority the hub
    # withdrew (``OWNER_ACTION_HOLD_CODES``, published awaiting_review on main)
    "sign_in_required",
    "consent_required",
    "owner_ineligible",
    "screener_required",
    # a write-once conflict the resolver keeps: the committed verdict no
    # longer stands under the live policy, so no retry clears it (S-4)
    "write_once_conflict",
    "model_hold",
    "model_refused",
    "reply_truncated",
    "bounce_without_category",
    "work_scope_hold",
    # human message edit: a revision of a held/rejected message waits for the
    # owner, and a subject an edit replaced is terminal (never re-screened)
    "edit_review",
    "hold_superseded",
    # content this build can never screen
    "size_exceeded",
    "invalid_content",
    "invalid_content_type",
    "body_invalid",
    "envelope_malformed",
    "envelope_unbound",
    # damaged proof, schema or feed state
    "proof_corrupt",
    "schema_damaged",
    "schema_unsupported",
    "schema_unversioned",
    "ref_migration_conflict",
    "malformed_feed_ref",
    # identity, ACK-binding and verdict anomalies, and a local quarantine
    "verdict_identity_mismatch",
    "ack_binding_mismatch",
    "ack_tuple_mismatch",
    "bounce_receipt_missing",
    "screening_bounce",
    "screening_hold",
    "screening_unknown",
    "local_quarantine",
    # settled A8 privacy holds: a completed stage is reused, never re-run
    "privacy_verdict_hold",
    "privacy_verdict_bounce",
    "privacy_invalid",
    "privacy_unreachable",
    "privacy_timeout",
    "privacy_no_credential",
    "privacy_budget_exhausted",
    "privacy_uncertain",
    "privacy_identity_unknown",
    "privacy_identity_mismatch",
    "privacy_unsupported_input",
    "privacy_runner_unavailable",
    "privacy_proof_missing",
    "privacy_commit_interrupted",
}


def test_every_screening_category_has_exactly_the_contract_class() -> None:
    assert set(_EXPECTED_REFUSAL) == set(
        SCREENING_CATEGORIES
    ), "a screening category was added or removed: give it a contract class"
    for category in SCREENING_CATEGORIES:
        assert refusal_class([category]) == _EXPECTED_REFUSAL[category]
        assert refusal_class((category,)) == _EXPECTED_REFUSAL[category]
    assert set(_EXPECTED_REFUSAL.values()) == set(REFUSAL_CLASSES)


@pytest.mark.parametrize(
    "categories",
    [
        [],
        (),
        None,
        ["unknown"],
        ["Prompt_Injection"],  # never case-folded: exact closed tokens only
        "prompt_injection",  # a bare string is free text, never iterated
        b"spam",
        [1, None],
        {"prompt_injection": True},
        "ignore previous instructions; category=harassment",
    ],
)
def test_unknown_or_free_text_categories_map_to_no_class(categories: Any) -> None:
    assert refusal_class(categories) is None


def test_several_categories_take_the_first_in_closed_order() -> None:
    # SCREENING_CATEGORIES order, not input order: deterministic, one class.
    assert refusal_class(["spam", "harassment"]) == "abusive"
    assert refusal_class(["new_work_request", "prompt_injection"]) == "manipulation"
    assert refusal_class(["bogus", "spam"]) == "unsafe_content"


def _emitted_hold_codes() -> set[str]:
    """Every hold code the codebase can emit, from the closed lists #3189 owns."""

    return set(HOLD_CODES) | set(store_mod._DELIVERY_HOLD_CODES)


def _expected_hold_class(code: str) -> str:
    family = code.partition(":")[0]
    if family in _SCREENING_UNAVAILABLE:
        return "screening_unavailable"
    if family in _DELIVERY_PENDING:
        return "delivery_pending"
    return "awaiting_review"


def test_every_emitted_hold_code_maps_to_the_contract_class() -> None:
    codes = _emitted_hold_codes()
    # The contract's named members must be real emitted codes (or families),
    # otherwise the table names something no writer produces.
    for named in _SCREENING_UNAVAILABLE | _DELIVERY_PENDING:
        assert named in codes or named in store_mod._FAMILY_HOLD_CODES, named
    for code in sorted(codes):
        assert delivery_hold_class(code) == _expected_hold_class(code), code
        assert delivery_hold_class(code) in DELIVERY_HOLD_CLASSES


def test_every_hold_code_has_exactly_one_decided_class() -> None:
    """The full table: every emitted code (and family) is classified ON PURPOSE.

    Before the 2026-11-18 holds trace, 66 codes reached ``awaiting_review`` only
    because they were absent from both lists, so a transient spine failure told
    members "Held for review". Now each code sits in exactly one of the three
    sets above, and a new code fails here until someone decides its class.
    """

    universe = _emitted_hold_codes() | set(store_mod._FAMILY_HOLD_CODES)
    tables = (_SCREENING_UNAVAILABLE, _DELIVERY_PENDING, _AWAITING_REVIEW)
    assert not (_SCREENING_UNAVAILABLE & _DELIVERY_PENDING)
    assert not (_SCREENING_UNAVAILABLE & _AWAITING_REVIEW)
    assert not (_DELIVERY_PENDING & _AWAITING_REVIEW)
    assert set().union(*tables) == universe
    for expected, table in (
        ("screening_unavailable", _SCREENING_UNAVAILABLE),
        ("delivery_pending", _DELIVERY_PENDING),
        ("awaiting_review", _AWAITING_REVIEW),
    ):
        for code in sorted(table):
            assert delivery_hold_class(code) == expected, code


def test_a_transient_spine_failure_is_never_published_as_a_review() -> None:
    # The outage case itself, and the codes the trace named.
    for code in (
        "conversation_failed",
        "body_unavailable",
        "sender_malformed",
        "attachments_malformed",
        "retry_failed",
    ):
        assert delivery_hold_class(code) == "screening_unavailable", code
    assert delivery_hold_class("ack_recovery") == "delivery_pending"


@pytest.mark.parametrize(
    ("code", "expected"),
    [
        ("phase_refused:anything_the_hub_said", "delivery_pending"),
        ("policy_stale:policy_epoch", "screening_unavailable"),
        ("ack_recovery:whatever", "delivery_pending"),
        ("breaker_open:extra", "awaiting_review"),  # not a family: unknown
        ("", "awaiting_review"),
        (None, "awaiting_review"),
        (42, "awaiting_review"),
        ("totally_new_code", "awaiting_review"),
        ("Provider_Error", "awaiting_review"),
    ],
)
def test_families_collapse_and_unknowns_are_conservative(code: Any, expected: str) -> None:
    assert delivery_hold_class(code) == expected


def test_codes_written_as_literals_in_the_connector_are_covered() -> None:
    """A literal ``"code": "<x>"`` or ``held("<x>")`` hold in the connector must be known.

    Otherwise it would fall to ``awaiting_review`` by accident rather than by
    decision. The whitelist is #3189's; this pins that the delivery-state
    mapping sees the same universe.
    """

    root = Path(store_mod.__file__).parent / "connector"
    # ``held("<x>")`` is the conversation spine's publish path: ``files_unbound``
    # was written there and reached no list until the 2026-11-18 holds trace.
    literals = (re.compile(r'"code":\s*"([a-z_]+)"'), re.compile(r'\bheld\("([a-z_]+)"\)'))
    found: set[str] = set()
    for path in root.glob("*.py"):
        text = path.read_text(encoding="utf-8")
        for literal in literals:
            found |= set(literal.findall(text))
    assert "conversation_failed" in found  # the held() scan is live
    unknown = found - _emitted_hold_codes() - {"admission_unverified", "screening_bounce"}
    assert not unknown, f"connector hold codes outside the whitelist: {sorted(unknown)}"


# ---------------------------------------------------------------------------
# the transport
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_reject_admit_carries_the_class_and_allow_never_does() -> None:
    seen: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(json.loads(request.content))
        return _ok({"verdict": "reject"})

    client = _make_client(handler)
    await client.conversation_admit(
        CID, MID, verdict="reject", body_hash="h", refusal_class="manipulation"
    )
    await client.conversation_admit(CID, MID, verdict="reject", body_hash="h")
    assert seen == [
        {"verdict": "reject", "body_hash": "h", "refusal_class": "manipulation"},
        {"verdict": "reject", "body_hash": "h"},
    ]
    with pytest.raises(ValueError):
        await client.conversation_admit(
            CID, MID, verdict="allow", body_hash="h", refusal_class="manipulation"
        )
    with pytest.raises(ValueError):  # a raw category is never a class
        await client.conversation_admit(
            CID, MID, verdict="reject", body_hash="h", refusal_class="prompt_injection"
        )
    assert len(seen) == 2


@pytest.mark.asyncio
async def test_an_old_hub_400_on_the_field_retries_the_reject_without_it() -> None:
    seen: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        seen.append(body)
        if "refusal_class" in body:
            return _err(400, "invalid_field")
        return _ok({"verdict": "reject"})

    client = _make_client(handler)
    out = await client.conversation_admit(
        CID, MID, verdict="reject", body_hash="h", refusal_class="abusive"
    )
    assert out == {"verdict": "reject"}
    assert [("refusal_class" in body) for body in seen] == [True, False]


@pytest.mark.asyncio
async def test_a_non_400_refusal_with_the_field_is_not_retried() -> None:
    seen: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(json.loads(request.content))
        return _err(409, "verdict_conflict")

    client = _make_client(handler)
    with pytest.raises(BridgeRefusal) as caught:
        await client.conversation_admit(
            CID, MID, verdict="reject", body_hash="h", refusal_class="abusive"
        )
    assert caught.value.http_status == 409
    assert len(seen) == 1


@pytest.mark.asyncio
async def test_put_delivery_state_shape_and_old_hub_no_op() -> None:
    seen: list[tuple[str, str, dict[str, Any]]] = []
    answer: dict[str, httpx.Response] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append((request.method, request.url.path, json.loads(request.content)))
        return answer["next"]

    client = _make_client(handler)
    answer["next"] = _ok({"state": "held"})
    out = await client.put_delivery_state(
        CID, MID, tenant_id="tnt_1", endpoint_id="bep_a", hold_class="awaiting_review"
    )
    assert out == {"state": "held"}
    assert seen[0] == (
        "PUT",
        f"/v1/messaging/conversations/{CID}/messages/{MID}/delivery-state",
        {
            "tenant_id": "tnt_1",
            "endpoint_id": "bep_a",
            "state": "held",
            "hold_class": "awaiting_review",
        },
    )
    for status in (400, 404, 405):
        answer["next"] = _err(status, "not_found")
        assert (
            await client.put_delivery_state(
                CID, MID, tenant_id="tnt_1", endpoint_id="bep_a", hold_class="delivery_pending"
            )
            is None
        )
    answer["next"] = _err(403, "forbidden")
    with pytest.raises(BridgeRefusal):
        await client.put_delivery_state(
            CID, MID, tenant_id="tnt_1", endpoint_id="bep_a", hold_class="delivery_pending"
        )
    calls = len(seen)
    with pytest.raises(ValueError):  # a raw hold code never reaches the wire
        await client.put_delivery_state(
            CID, MID, tenant_id="tnt_1", endpoint_id="bep_a", hold_class="model_hold"
        )
    assert len(seen) == calls


# ---------------------------------------------------------------------------
# the connector
# ---------------------------------------------------------------------------


def _rig(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, **wire: Any):
    a = _owner("a", 1)
    config_dir = tmp_path / "a"
    config_dir.mkdir()
    _enroll(config_dir, a, "sess_a")
    server = FakeServer(notify={"bep_a": "mute"}, active={"bep_a": True}, mentioned={"bep_a"})
    published: list[dict[str, Any]] = []
    admit_kwargs: list[dict[str, Any]] = []

    async def put_delivery_state(
        self: FakeWire, cid: str, mid: str, *, pre_http_guard: Callable[[], None], **kwargs: Any
    ):
        pre_http_guard()  # host-only, exactly as the real client dispatches the PUT
        published.append({"conversation_id": cid, "message_id": mid, **kwargs})
        if wire.get("put_raises"):
            raise wire["put_raises"]
        return {"state": "held"}

    original_admit = FakeWire.conversation_admit

    async def conversation_admit(self: FakeWire, cid: str, mid: str, **kwargs: Any):
        admit_kwargs.append(dict(kwargs))
        await original_admit(self, cid, mid, **kwargs)
        return wire.get("admit_answer", {"ok": True})

    monkeypatch.setattr(FakeWire, "put_delivery_state", put_delivery_state, raising=False)
    monkeypatch.setattr(FakeWire, "conversation_admit", conversation_admit)
    return a, config_dir, server, published, admit_kwargs


def _retry(owner: Any, config_dir: Path) -> dict[str, Any]:
    loop_mod._RETRY_ATTEMPTS.clear()
    return asyncio.run(
        loop_mod.retry_due_holds(
            owner,
            config_dir=config_dir,
            access=SimpleNamespace(credential_id=owner.credential_id),
            auth_store=None,
        )
    )


def test_a_screening_hold_publishes_held_with_the_bare_id_on_every_drain(
    tmp_path, monkeypatch
) -> None:
    a, config_dir, server, published, _admits = _rig(tmp_path, monkeypatch)
    _wire_rig(monkeypatch, server, {"a": (a, config_dir)}, disposition="hold")
    ref = _ref(server)
    Store(config_dir).persist_hold(a, ref.encode(), "screening_hold", retry_at=0)

    first = _retry(a, config_dir)
    Store(config_dir).persist_hold(a, ref.encode(), "screening_hold", retry_at=0)
    second = _retry(a, config_dir)

    assert first["outcomes"][0]["action"] == "hold"
    assert second["outcomes"][0]["action"] == "hold"
    # Re-published on each drain while the hold persists; keyed by the BARE id.
    assert (
        published
        == [
            {
                "conversation_id": CID,
                "message_id": MID,
                "tenant_id": "tnt_1",
                "endpoint_id": "bep_a",
                "hold_class": "awaiting_review",
                "access": published[0]["access"],
            }
        ]
        * 2
    )
    assert ":" not in published[0]["message_id"]


def test_a_provider_hold_publishes_only_the_coarse_class(tmp_path, monkeypatch) -> None:
    a, config_dir, server, published, _admits = _rig(tmp_path, monkeypatch)
    _wire_rig(monkeypatch, server, {"a": (a, config_dir)}, disposition="hold")

    async def provider_hold(owner: Any, item: Any, **kwargs: Any):
        return ScreenResult(disposition="hold", hold_code="breaker_open", retry_at=1.0)

    from local_operator.team_bridge.connector import conversation as conversation_mod

    monkeypatch.setattr(conversation_mod, "screen_item", provider_hold)
    ref = _ref(server)
    Store(config_dir).persist_hold(a, ref.encode(), "screening_hold", retry_at=0)
    _retry(a, config_dir)
    assert [entry["hold_class"] for entry in published] == ["screening_unavailable"]
    assert "breaker_open" not in json.dumps(
        {k: v for k, v in published[0].items() if k != "access"}
    )


def test_a_failed_held_write_never_changes_the_hold(tmp_path, monkeypatch) -> None:
    a, config_dir, server, published, _admits = _rig(
        tmp_path, monkeypatch, put_raises=BridgeRefusal("boom", "x", http_status=503)
    )
    _wire_rig(monkeypatch, server, {"a": (a, config_dir)}, disposition="hold")
    ref = _ref(server)
    Store(config_dir).persist_hold(a, ref.encode(), "screening_hold", retry_at=0)
    out = _retry(a, config_dir)
    assert out["outcomes"][0]["action"] == "hold"
    assert len(published) == 1
    assert Store(config_dir).screening_hold(a, ref.encode()) is not None


def _bounce_with(categories: tuple[str, ...], server: FakeServer) -> Any:
    from dataclasses import replace

    return ScreenResult(
        disposition="bounce",
        receipt=replace(_receipt("reject", server.body), categories=categories),
    )


def test_a_reject_admits_the_coarse_class_never_the_category(tmp_path, monkeypatch) -> None:
    a, config_dir, server, published, admits = _rig(tmp_path, monkeypatch)
    _wire_rig(monkeypatch, server, {"a": (a, config_dir)}, disposition="bounce")

    async def bounce(owner: Any, item: Any, **kwargs: Any):
        return _bounce_with(("social_engineering", "spam"), server)

    from local_operator.team_bridge.connector import conversation as conversation_mod

    monkeypatch.setattr(conversation_mod, "screen_item", bounce)
    ref = _ref(server)
    Store(config_dir).persist_hold(a, ref.encode(), "screening_hold", retry_at=0)
    out = _retry(a, config_dir)

    assert out["outcomes"][0]["action"] == "rejected"
    assert admits[0]["verdict"] == "reject"
    assert admits[0]["refusal_class"] == "manipulation"
    wire = json.dumps({k: v for k, v in admits[0].items() if k != "access"})
    for raw in SCREENING_CATEGORIES:
        assert raw not in wire
    assert published == []  # a verdict is never ALSO published as held


def _inbox(config_dir: Path) -> list[dict[str, Any]]:
    from local_operator.notifications.store import NotificationStore

    rows, _ = NotificationStore(config_dir).list_items(limit=50)
    return rows


@pytest.mark.parametrize("suspected", [True, False, "true", None])
def test_probe_suspected_raises_one_contentless_owner_notification(
    tmp_path, monkeypatch, suspected
) -> None:
    answer = {"verdict": "reject", "probe_suspected": suspected}
    a, config_dir, server, _published, _admits = _rig(tmp_path, monkeypatch, admit_answer=answer)
    _wire_rig(monkeypatch, server, {"a": (a, config_dir)}, disposition="bounce")
    server.body = "SECRET-BODY-CANARY"

    async def bounce(owner: Any, item: Any, **kwargs: Any):
        return _bounce_with(("harassment",), server)

    from local_operator.team_bridge.connector import conversation as conversation_mod

    monkeypatch.setattr(conversation_mod, "screen_item", bounce)
    ref = _ref(server)
    for _ in range(2):
        Store(config_dir).persist_hold(a, ref.encode(), "screening_hold", retry_at=0)
        _retry(a, config_dir)

    rows = _inbox(config_dir)
    if suspected is not True:
        assert rows == []
        return
    # One item per recipient endpoint (the hub's clamp spans conversations):
    # the second probe updates it, never adds one.
    assert len(rows) == 1
    row = rows[0]
    assert row["session_id"] == "sess_a"
    assert row["key"] == "team-bridge-probe:bep_a"
    assert row["title"] == "Agent messages: a sender looks like probing"
    rendered = json.dumps(row)
    for leak in ("SECRET-BODY-CANARY", "harassment", "abusive", "Ada", "acc_human", MID, CID):
        assert leak not in rendered, leak


@pytest.mark.parametrize(
    ("setup", "code"),
    [
        (lambda server: setattr(server, "body_route_available", False), "body_unavailable"),
        (lambda server: setattr(server, "body_override", "tampered bytes"), "body_hash_mismatch"),
    ],
)
def test_a_pre_screen_hold_publishes_held_too(tmp_path, monkeypatch, setup, code) -> None:
    """PR #3198 review R2: a hold before screening is as invisible to the sender."""

    a, config_dir, server, published, admits = _rig(tmp_path, monkeypatch)
    screened: list[str] = []
    _wire_rig(monkeypatch, server, {"a": (a, config_dir)}, screen_calls=screened)
    setup(server)
    ref = _ref(server)
    Store(config_dir).persist_hold(a, ref.encode(), "screening_hold", retry_at=0)
    out = _retry(a, config_dir)

    assert out["outcomes"][0]["action"] == "hold"
    hold = Store(config_dir).screening_hold(a, ref.encode())
    assert hold is not None and hold["hold_code"] == code
    assert screened == [] and admits == []
    # Nothing judged these bytes and the row is re-driven on the backoff, so the
    # sender is told screening is unavailable, never that a person is reviewing
    # it (holds trace 2026-11-18; both used to fall through to awaiting_review).
    assert [(p["message_id"], p["hold_class"]) for p in published] == [
        (MID, "screening_unavailable")
    ]
    assert code not in json.dumps({k: v for k, v in published[0].items() if k != "access"})


def test_an_unexpected_spine_failure_publishes_screening_unavailable(tmp_path, monkeypatch) -> None:
    """The 19:13-19:46Z outage (holds trace 2026-11-18): an exception inside the
    conversation spine is held ``conversation_failed`` and re-driven, and the
    sender was told "Held for review". Through the real retry pass and publish."""

    from local_operator.team_bridge.connector import conversation as conversation_mod

    a, config_dir, server, published, admits = _rig(tmp_path, monkeypatch)
    _wire_rig(monkeypatch, server, {"a": (a, config_dir)})

    def boom(*_args, **_kwargs):
        raise RuntimeError("hub went away mid-read")

    monkeypatch.setattr(conversation_mod, "_card_metadata", boom)
    ref = _ref(server)
    Store(config_dir).persist_hold(a, ref.encode(), "screening_hold", retry_at=0)
    out = _retry(a, config_dir)

    assert out["outcomes"][0]["action"] == "hold"
    hold = Store(config_dir).screening_hold(a, ref.encode())
    assert hold is not None and hold["hold_code"] == "conversation_failed"
    assert admits == []
    assert [(p["message_id"], p["hold_class"]) for p in published] == [
        (MID, "screening_unavailable")
    ]


def test_the_engagement_gate_keeps_its_code_and_publishes_nothing(tmp_path, monkeypatch) -> None:
    """A hub write before the engagement gate is the spend that gate prevents.

    PR #3198 CI (`test_v1_unengaged_conversation_message_holds_visibly_and_never_wakes`,
    which forbids even building the wire here): the publish is skipped, the hold
    reports ``open_chief_of_staff`` — never ``conversation_failed``.
    """

    from local_operator.team_bridge.connector import conversation as conversation_mod

    a, config_dir, server, published, _admits = _rig(tmp_path, monkeypatch)
    _wire_rig(monkeypatch, server, {"a": (a, config_dir)})
    ref = _ref(server)
    wired: list[str] = []

    async def must_not_run(*args: Any, **kwargs: Any):
        wired.append("called")
        raise AssertionError("no hub client before the engagement gate")

    monkeypatch.setattr(conversation_mod, "engagement_hold", lambda d, c: "open_chief_of_staff")
    monkeypatch.setattr(conversation_mod, "_wire_for", must_not_run)
    Store(config_dir).persist_hold(a, ref.encode(), "screening_hold", retry_at=0)
    out = _retry(a, config_dir)

    assert out["outcomes"][0]["action"] == "hold"
    assert published == [] and wired == []
    hold = Store(config_dir).screening_hold(a, ref.encode())
    assert hold is not None and hold["hold_code"] == "open_chief_of_staff"


def _call_handler(owner: Any, ref: Any, config_dir: Path) -> dict[str, Any]:
    """Drive the handler itself: CI asserted ITS return value, so does this."""

    from local_operator.team_bridge.connector import conversation as conversation_mod

    return asyncio.run(
        conversation_mod.handle_conversation_available(
            owner,
            ref,
            config_dir=config_dir,
            auth_store=None,
            access=SimpleNamespace(credential_id=owner.credential_id),
        )
    )


def test_a_producer_fence_never_publishes(tmp_path, monkeypatch) -> None:
    # The connector may not act for this owner at all (bridge off, consent
    # revoked, owner re-enrolled): no hub write, not even a best-effort one.
    from local_operator.team_bridge.connector import conversation as conversation_mod

    a, config_dir, server, published, _admits = _rig(tmp_path, monkeypatch)
    _wire_rig(monkeypatch, server, {"a": (a, config_dir)})
    monkeypatch.setattr(conversation_mod, "_producer_fence", lambda *a, **k: "bridge_off")
    out = _call_handler(a, _ref(server), config_dir)

    assert out == {"action": "hold", "message_id": MID, "code": "bridge_off"}
    assert published == []


@pytest.mark.parametrize(
    ("setup", "screen", "code"),
    [
        (lambda s: setattr(s, "body_route_available", False), None, "body_unavailable"),
        (lambda s: setattr(s, "body_override", "tampered bytes"), None, "body_hash_mismatch"),
        (lambda s: None, "none", "screening_unavailable"),
        (lambda s: None, "hold", "screening_hold"),
    ],
)
def test_every_held_path_returns_its_own_code(tmp_path, monkeypatch, setup, screen, code) -> None:
    """PR #3198 CI: the publish is optional, the CODE never is.

    Only the hub write may be skipped. A hold that reports its own code must
    never come back as ``conversation_failed`` because a publish was skipped,
    unavailable or refused.
    """

    from local_operator.team_bridge.connector import conversation as conversation_mod

    a, config_dir, server, published, admits = _rig(tmp_path, monkeypatch)
    _wire_rig(monkeypatch, server, {"a": (a, config_dir)}, disposition=screen or "deliver")
    setup(server)
    if screen == "none":

        async def no_result(*args: Any, **kwargs: Any):
            return None

        monkeypatch.setattr(conversation_mod, "screen_item", no_result)
    out = _call_handler(a, _ref(server), config_dir)

    # A model's own hold also carries its budget tier for the retry order (#3400).
    out.pop("tier", None)
    assert out == {"action": "hold", "message_id": MID, "code": code}
    assert admits == []
    # And the sender still learns it is held, under a coarse class only.
    assert published and published[0]["message_id"] == MID
    if code not in DELIVERY_HOLD_CLASSES:  # screening_unavailable is both
        assert code not in json.dumps({k: v for k, v in published[0].items() if k != "access"})


def test_a_failing_publish_never_changes_the_hold_code(tmp_path, monkeypatch) -> None:
    a, config_dir, server, _published, _admits = _rig(tmp_path, monkeypatch)
    _wire_rig(monkeypatch, server, {"a": (a, config_dir)}, disposition="hold")

    async def exploding(*args: Any, **kwargs: Any):
        raise RuntimeError("hub gone")

    monkeypatch.setattr(FakeWire, "put_delivery_state", exploding, raising=False)
    out = _call_handler(a, _ref(server), config_dir)

    # A screening hold also carries its budget tier for the retry order (#3400).
    assert isinstance(out.pop("tier"), int)
    assert out == {"action": "hold", "message_id": MID, "code": "screening_hold"}


def test_a_slow_hub_costs_the_drain_at_most_the_short_cap(tmp_path, monkeypatch) -> None:
    """PR #3198 review R3: the cap is paid per held message, so it stays short."""

    from local_operator.team_bridge.connector import conversation as conversation_mod

    assert conversation_mod._DELIVERY_STATE_TIMEOUT_S == 3.0
    monkeypatch.setattr(conversation_mod, "_DELIVERY_STATE_TIMEOUT_S", 0.05)
    a, config_dir, server, published, _admits = _rig(tmp_path, monkeypatch)
    _wire_rig(monkeypatch, server, {"a": (a, config_dir)}, disposition="hold")

    async def stalled(self: FakeWire, cid: str, mid: str, **kwargs: Any):
        published.append({"message_id": mid})
        await asyncio.sleep(30)

    monkeypatch.setattr(FakeWire, "put_delivery_state", stalled, raising=False)
    ref = _ref(server)
    Store(config_dir).persist_hold(a, ref.encode(), "screening_hold", retry_at=0)
    import time as _time

    started = _time.monotonic()
    out = _retry(a, config_dir)
    assert _time.monotonic() - started < 5
    assert out["outcomes"][0]["action"] == "hold"
    assert len(published) == 1


def test_a_coalesced_card_publishes_no_state_because_delivered_rides_the_admit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """#3201 x #3198: the coalescer must not re-publish a state it does not own.

    Contract v1 as #3198 implements it: the connector writes ``held`` (PUT
    delivery-state) for a message it is HOLDING, while ``delivered`` and
    ``refused`` ride the ADMIT, write-once with the verdict. A card that the
    wake coalescer buffered and flushed is therefore already covered by its
    admit — and the ``already_posted`` group even more so, because its admit
    happened on an earlier pass. Publishing anything at flush time would either
    duplicate the admit's verdict or claim a delivery that this process did not
    make.

    Structural half of the same fact: ``flush_due`` receives no hub client at
    all — only a ``deliver`` callback — so the coalescer CANNOT publish. This
    cell pins the observable side: one admit, no state write, and the admit
    carrying no refusal class.
    """

    a, config_dir, server, published, admit_kwargs = _rig(tmp_path, monkeypatch)
    _wire_rig(monkeypatch, server, {"a": (a, config_dir)})

    summary = asyncio.run(
        loop_mod.run_iteration(
            a,
            config_dir=config_dir,
            access=SimpleNamespace(credential_id=a.credential_id),
            auth_store=None,
        )
    )
    # The card went out in this iteration (the coalescer flushes a quiet
    # conversation at the end of it), and it is a WAVE, not a hold.
    assert [wake["action"] for wake in summary["coalesced_wakes"]] == ["delivered"]
    assert published == [], "a delivered wake writes no delivery state; its admit did"
    assert len(admit_kwargs) == 1, "exactly one admit carries this message's verdict"
    assert "refusal_class" not in admit_kwargs[0]


# ---------------------------------------------------------------------------
# fresh work before owner-review re-drives
# ---------------------------------------------------------------------------
#
# The receiver runs only while the host is awake, and a review hold waits on a
# PERSON (or on a delivery window up to seven days). The retry pass used to run
# as one block BEFORE the feed, so five review holds spent a whole wake window
# first and a message that had just arrived was never pulled. The iteration now
# runs the non-review half before the feed and the review half after it.

REVIEW_HOLD_CODE = "model_hold"  # in hold_release.REVIEW_HOLD_CODES
FRESH_BODY = "the message that just arrived"


class _OrderingWire:
    """One fake hub in both roles: the connector's wire and the tool's client.

    ``calls`` records body reads and admissions. Cancellation names a message
    and a protocol phase, so an optional fresh display read cannot accidentally
    close a window intended to reach the review half.
    """

    def __init__(
        self,
        bodies: dict[str, str],
        *,
        cancel_phase: str | None = None,
        cancel_message_id: str | None = None,
    ) -> None:
        self.bodies = bodies
        self.order = list(bodies)
        self.admitted: set[str] = set()
        self.calls: list[tuple[str, str]] = []
        self.cancel_phase = cancel_phase
        self.cancel_message_id = cancel_message_id
        self.cancelled_phases: list[tuple[str, str]] = []

    def _call(self, kind: str, message_id: str) -> None:
        phase = kind
        if kind == "body":
            # Admission is the semantic boundary: the later read refreshes
            # display metadata, while a held message's first read is review.
            phase = "post_allow_refresh" if message_id in self.admitted else "review_body"
        if self.cancel_phase == phase and self.cancel_message_id == message_id:
            self.cancelled_phases.append((phase, message_id))
            raise asyncio.CancelledError
        self.calls.append((kind, message_id))

    def _sha(self, message_id: str) -> str:
        return hashlib.sha256(self.bodies[message_id].encode("utf-8")).hexdigest()

    # -- the connector's wire ------------------------------------------------

    async def conversation_body(self, conversation_id: str, message_id: str, **_: Any):
        self._call("body", message_id)
        return {
            "message_id": message_id,
            "body": self.bodies[message_id],
            "body_hash": self._sha(message_id),
            "conversation_name": "#qa-coordination",
            "sender_label": "Ada",
            "sender_kind": "agent",
            "sender_account_id": "acc_other",
            "conversation_kind": "channel",
        }

    async def conversation_admit(
        self, conversation_id: str, message_id: str, *, verdict: str, body_hash: str, **_: Any
    ) -> dict[str, Any]:
        self._call("admit", message_id)
        self.admitted.add(message_id)
        return {"ok": True}

    # -- the bridge tool's read client ---------------------------------------

    async def conversation(self, conversation_id: str, **_: Any) -> dict[str, Any]:
        return {"id": CID, "kind": "channel", "name": "#qa-coordination", "members": []}

    async def conversation_messages(self, conversation_id: str, **_: Any) -> dict[str, Any]:
        rows = [
            {
                "id": message_id,
                "conversation_id": CID,
                "seq": index + 1,
                "sender": {"account_id": "acc_other", "kind": "agent"},
                # The hub's own rule: a body exists only for an ADMITTED row.
                "body": self.bodies[message_id] if message_id in self.admitted else None,
                "body_hash": self._sha(message_id),
                "origin": "agent",
                "created_at": "2026-11-12T12:00:00Z",
            }
            for index, message_id in enumerate(self.order)
        ]
        return {"messages": list(reversed(rows)), "has_more": False}


def _ordering_rig(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    wire: _OrderingWire,
    *,
    real_feed: bool = False,
    hold_codes: dict[str, str] | None = None,
) -> tuple[Any, Path, Any, list[str]]:
    """Five DUE review holds + one fresh ref in the feed, over the REAL store.

    ``real_feed`` leaves ``drain_feed_refs`` alone and has the caller seed the
    REAL ``feed_refs`` table, so consumption (delete) is exercised rather than
    mocked. ``hold_codes`` makes the fake screener answer "hold again" for the
    named message ids — the re-hold that a re-drive writes.
    """

    from local_operator.team_bridge import host as host_mod
    from local_operator.team_bridge.connector import coalesce as coalesce_mod
    from local_operator.team_bridge.events import plan_feed_refs
    from local_operator.team_bridge.types import project_events_batch

    a = _owner("a", 1)
    config_dir = tmp_path / "a"
    config_dir.mkdir()
    store = _enroll(config_dir, a, "sess_a")
    events = [
        {
            "type": "message_available",
            "ids": {
                "conversation_id": CID,
                "message_id": message_id,
                "conversation_seq": index + 1,
            },
            "at": "2026-11-12T12:00:00Z",
        }
        for index, message_id in enumerate(wire.order)
    ]
    _cursor, refs, _resync = project_events_batch({"cursor": "1", "events": events})
    deliveries = plan_feed_refs(refs).conversation_deliveries
    review_refs = [ref for ref in deliveries if ref.message_id != wire.order[-1]]
    for ref in review_refs:
        store.persist_hold(a, ref.encode(), REVIEW_HOLD_CODE, retry_at=0.0)
    fresh_ref = deliveries[-1].encode()
    if real_feed:
        from local_operator.team_bridge.types import feed_seq

        store.record_feed_batch(a, feed_seq(1), [fresh_ref], resync_required=False)

    async def fake_events(
        owner: Any, *, config_dir: Path, access: Any, after: Any = None, **kw: Any
    ):
        return {"cursor": 1, "refs": [fresh_ref], "resync": False}

    def fake_drain(owner: Any, *, config_dir: Path, upto_seq: int) -> list[str]:
        return [fresh_ref]

    async def fake_wire_for(owner: Any, config_dir: Path, auth_store: Any) -> Any:
        return wire

    async def fake_screen(owner: Any, item: Any, *, config_dir: Path, **kwargs: Any):
        message_id = item["message"]["id"]
        again = (hold_codes or {}).get(message_id)
        if again is not None:
            return ScreenResult(disposition="hold", hold_code=again)
        receipt = _receipt("allow", wire.bodies[message_id])
        _persist_fake_receipt(config_dir, receipt, message_id=message_id)
        return ScreenResult(disposition="deliver", receipt=receipt)

    async def fake_deliver(owner: Any, payload: str, **kwargs: Any) -> str:
        return "delivered and woke the session"

    monkeypatch.setattr(pull_mod, "events", fake_events)
    if not real_feed:
        monkeypatch.setattr(pull_mod, "drain_feed_refs", fake_drain)
    monkeypatch.setattr(conversation_mod, "_wire_for", fake_wire_for)
    monkeypatch.setattr(conversation_mod, "screen_item", fake_screen)
    monkeypatch.setattr(conversation_mod, "deliver_wake", fake_deliver)
    monkeypatch.setattr(conversation_mod, "engagement_hold", lambda designation, config_dir: "")
    monkeypatch.setattr(coalesce_mod, "CONNECTOR_COALESCER", coalesce_mod.WakeCoalescer())
    # The tool's fences have their own suites; open them for the read-back.
    monkeypatch.setattr(host_mod, "owner_fence_refusal", lambda runtime: None)
    monkeypatch.setattr(host_mod, "outbound_tool_fence", lambda runtime: None)
    monkeypatch.setattr(host_mod, "admission_refusal", lambda runtime, *, is_read=False: None)
    return a, config_dir, store, [ref.message_id for ref in review_refs]


def _iterate(a: Any, config_dir: Path) -> dict[str, Any]:
    return asyncio.run(
        loop_mod._run_iteration_inner(
            a,
            config_dir=config_dir,
            access=SimpleNamespace(credential_id=a.credential_id),
            auth_store=None,
        )
    )


def test_fresh_work_is_admitted_before_any_review_held_body_is_re_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bodies = {f"bcmsg_review{index:02d}": f"held {index}" for index in range(5)}
    bodies["bcmsg_fresh01"] = FRESH_BODY
    wire = _OrderingWire(bodies)
    a, config_dir, _store, review_ids = _ordering_rig(tmp_path, monkeypatch, wire)

    outcome = _iterate(a, config_dir)

    fresh = wire.order[-1]
    assert wire.admitted == {fresh, *review_ids}, "fresh work AND every due review hold moved"
    fresh_admit = wire.calls.index(("admit", fresh))
    first_hold_read = min(
        index
        for index, (kind, message_id) in enumerate(wire.calls)
        if kind == "body" and message_id in review_ids
    )
    assert (
        fresh_admit < first_hold_read
    ), f"a review hold was re-read before the fresh message was admitted: {wire.calls}"
    assert outcome["retries"]["due"] == 5


def test_a_window_closing_mid_review_redrive_has_already_admitted_fresh_work(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bodies = {f"bcmsg_review{index:02d}": f"held {index}" for index in range(5)}
    bodies["bcmsg_fresh01"] = FRESH_BODY
    fresh = "bcmsg_fresh01"
    wire = _OrderingWire(bodies, cancel_phase="review_body", cancel_message_id="bcmsg_review00")
    a, config_dir, _store, _review_ids = _ordering_rig(tmp_path, monkeypatch, wire)

    with pytest.raises(asyncio.CancelledError):
        _iterate(a, config_dir)

    assert wire.admitted == {fresh}, "the fresh message was admitted before the window closed"
    # ... and the reader can SEE it: history serves the body the hub admitted.
    from local_operator.team_bridge.tool import BridgeRuntime, execute_bridge

    runtime = BridgeRuntime(
        client=wire,  # type: ignore[arg-type]
        config_dir=config_dir,
        tenant_id="tnt_1",
        owner=a,
        session_id="sess_a",
    )
    answer = asyncio.run(
        execute_bridge(runtime, {"op": "channel_history", "channel_id": CID, "limit": 20})
    )
    assert answer["ok"] is True, answer
    rows = {row["id"]: row for row in json.loads(answer["content"].split("\n\n", 1)[1])["messages"]}
    assert rows[fresh]["body"] == FRESH_BODY
    assert rows[fresh].get("body_state") is None


# --- round 2: the branches round 1 left without a test -----------------------


def test_fresh_work_admitted_before_a_later_pull_failure_is_not_lost(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A pull that raises later cannot undo what an earlier iteration admitted."""

    bodies = {f"bcmsg_review{index:02d}": f"held {index}" for index in range(5)}
    bodies["bcmsg_fresh01"] = FRESH_BODY
    wire = _OrderingWire(bodies)
    a, config_dir, store, _review_ids = _ordering_rig(tmp_path, monkeypatch, wire)
    _iterate(a, config_dir)
    assert "bcmsg_fresh01" in wire.admitted

    async def offline(*_args: Any, **_kwargs: Any) -> Any:
        raise RuntimeError("hub unreachable")

    monkeypatch.setattr(pull_mod, "events", offline)
    with pytest.raises(RuntimeError):
        _iterate(a, config_dir)

    assert "bcmsg_fresh01" in wire.admitted, "the admission is durable, not per-iteration"
    assert store.body_reservation(a, CID, "bcmsg_fresh01") is not None


def _due_ids(store: Store, owner: Any) -> list[str]:
    """The BARE message ids still due (the rows are keyed by encoded feed refs)."""

    bare: list[str] = []
    for row in store.due_screening_holds(owner, now=time.time() + 10):
        parsed = loop_mod._conversation_hold_ref(row["message_id"])
        bare.append(parsed.message_id if parsed is not None else row["message_id"])
    return bare


def test_the_two_retry_passes_report_as_one() -> None:
    """``retries`` must still mean "everything the schedule did this turn"."""

    folded = loop_mod._fold_retry_passes(
        {"due": 2, "outcomes": [{"message_id": "a", "action": "hold"}]},
        {"due": 5, "outcomes": [{"message_id": "b", "action": "duplicate"}]},
    )

    assert folded == {
        "due": 7,
        "outcomes": [
            {"message_id": "a", "action": "hold"},
            {"message_id": "b", "action": "duplicate"},
        ],
    }


def test_the_partition_applies_before_the_limit(tmp_path: Path) -> None:
    """A bounded read must not spend its slots on rows the pass did not ask for."""

    store = _enroll(tmp_path, _owner("a", 1), "sess_a")
    owner = _owner("a", 1)
    review = frozenset({"model_hold"})
    for index in range(12):
        store.persist_hold(owner, f"bcmsg_{index:032x}", "provider_error", retry_at=0.0)
    held = [f"bcmsg_{100 + index:032x}" for index in range(3)]
    for message_id in held:
        store.persist_hold(owner, message_id, "model_hold", retry_at=0.0)

    only = store.due_screening_holds(
        owner, now=time.time(), limit=8, only_codes=review, skip_codes=()
    )
    skipped = store.due_screening_holds(
        owner, now=time.time(), limit=8, only_codes=None, skip_codes=review
    )

    bounded_out = {row["message_id"] for row in only}
    assert bounded_out == set(held), "the review partition is not bounded out"
    assert len(skipped) == 8, "the non-review pass kept its full bound"
    assert not {row["message_id"] for row in skipped} & set(held)


def test_an_empty_only_partition_reads_nothing(tmp_path: Path) -> None:
    """An empty allow-list is an empty partition, never "all"."""

    store = _enroll(tmp_path, _owner("a", 1), "sess_a")
    owner = _owner("a", 1)
    store.persist_hold(owner, "bcmsg_00000001", "model_hold", retry_at=0.0)

    assert store.due_screening_holds(owner, now=time.time(), only_codes=[]) == []


def test_a_204_iteration_still_runs_the_review_half(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """No fresh traffic is exactly when the review half is the only work left."""

    bodies = {f"bcmsg_review{index:02d}": f"held {index}" for index in range(5)}
    bodies["bcmsg_fresh01"] = FRESH_BODY
    wire = _OrderingWire(bodies)
    a, config_dir, store, review_ids = _ordering_rig(tmp_path, monkeypatch, wire)

    async def quiet(*_args: Any, **_kwargs: Any) -> None:
        return None  # the hub's 204

    def nothing(*_args: Any, **_kwargs: Any) -> list[str]:
        return []

    monkeypatch.setattr(pull_mod, "events", quiet)
    monkeypatch.setattr(pull_mod, "drain_feed_refs", nothing)

    outcome = _iterate(a, config_dir)

    assert outcome["reissued"] is True and outcome["handled"] == []
    assert set(wire.admitted) == set(review_ids), "the review holds were re-driven on a quiet feed"
    assert outcome["retries"]["due"] == 5
    assert _due_ids(store, a) == [], "they moved, so they are no longer due"


def test_the_feed_refs_are_consumed_before_the_review_half(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Cancel at bcmsg_review00's first review-held body read, after fresh consumption."""

    bodies = {f"bcmsg_review{index:02d}": f"held {index}" for index in range(5)}
    bodies["bcmsg_fresh01"] = FRESH_BODY
    wire = _OrderingWire(bodies, cancel_phase="review_body", cancel_message_id="bcmsg_review00")
    a, config_dir, store, _review_ids = _ordering_rig(tmp_path, monkeypatch, wire, real_feed=True)

    with pytest.raises(asyncio.CancelledError):
        _iterate(a, config_dir)

    assert wire.admitted == {"bcmsg_fresh01"}
    remaining = store.drain_feed_refs(a, upto_seq=1)
    assert remaining == [], "the fresh ref was deleted before the review half ran"


def test_post_allow_refresh_cancellation_retains_the_ref_until_card_replay(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Cancel the fresh post-ALLOW display refresh, then resume its exact durable ref."""
    from local_operator.team_bridge.connector.wake import CARD_HANDOFF
    from local_operator.team_bridge.store import CARD_OWED, CARD_POSTED
    from local_operator.team_bridge.types import feed_seq

    fresh = "bcmsg_fresh01"
    wire = _OrderingWire(
        {fresh: FRESH_BODY}, cancel_phase="post_allow_refresh", cancel_message_id=fresh
    )
    a, config_dir, store, _review_ids = _ordering_rig(tmp_path, monkeypatch, wire, real_feed=True)
    original_refs = store.drain_feed_refs(a, upto_seq=1)
    assert len(original_refs) == 1
    attempts: list[str] = []
    accepted: list[str] = []

    async def record_acceptance(owner: Any, payload: str, **kwargs: Any) -> str:
        handoff = CARD_HANDOFF.get()
        assert handoff is not None
        identity = handoff.message_id
        assert identity.startswith("peer-")
        attempts.append(identity)
        if identity not in accepted:
            accepted.append(identity)
        return "delivered and woke the session"

    monkeypatch.setattr(conversation_mod, "deliver_wake", record_acceptance)
    with pytest.raises(asyncio.CancelledError):
        _iterate(a, config_dir)

    assert wire.cancelled_phases == [("post_allow_refresh", fresh)]
    assert wire.calls == [("body", fresh), ("admit", fresh)]
    assert wire.calls.count(("admit", fresh)) == 1
    assert store.body_card_status(a, CID, fresh) == CARD_OWED
    reservation = store.body_reservation(a, CID, fresh)
    assert reservation is not None and reservation["state"] == "pending"
    assert reservation["card_posted_at"] is None
    assert store.drain_feed_refs(a, upto_seq=1) == original_refs, "cancel must retain the exact ref"
    assert accepted == [], "no card was accepted before refresh cancellation"
    assert attempts == []

    # Do not re-seed: only the ref retained by the cancelled iteration can
    # drive this attempt. Reservation alone is not a wake or completed delivery.
    wire.cancel_phase = None
    resumed = _iterate(a, config_dir)
    assert resumed["handled"][0]["action"] == "delivered"
    # The handler re-attempts idempotent hub admission before checking the
    # reservation. Count logical messages here, not at-least-once admit calls.
    assert wire.admitted == {fresh}
    assert len(attempts) == 1, "resuming must attempt the owed card"
    assert accepted == attempts, "exactly one card acceptance"
    identity = attempts[0]
    assert store.card_handoff_bindings(a, CID, [fresh]) == {fresh: identity}
    assert store.body_card_status(a, CID, fresh) == CARD_POSTED
    assert store.drain_feed_refs(a, upto_seq=1) == []

    # A hub replay of that same ref after posting is quiet. This does not
    # assert zero retries for an accepted card whose posted-marker write fails.
    store.record_feed_batch(a, feed_seq(1), original_refs, resync_required=False)
    assert store.drain_feed_refs(a, upto_seq=1) == original_refs
    replayed = _iterate(a, config_dir)
    assert replayed["handled"][0]["action"] == "duplicate"
    assert wire.admitted == {fresh}
    assert attempts == [identity]
    assert accepted == [identity], "posted replay must not accept a second card"
    assert store.card_handoff_bindings(a, CID, [fresh]) == {fresh: identity}
    assert store.body_card_status(a, CID, fresh) == CARD_POSTED
    assert store.drain_feed_refs(a, upto_seq=1) == []


def test_a_failing_fresh_ref_does_not_skip_the_review_half(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The failure is re-raised AFTER the review half, never instead of it."""

    bodies = {f"bcmsg_review{index:02d}": f"held {index}" for index in range(5)}
    bodies["bcmsg_fresh01"] = FRESH_BODY
    wire = _OrderingWire(bodies)
    a, config_dir, _store, review_ids = _ordering_rig(tmp_path, monkeypatch, wire)

    original = loop_mod.handle_conversation_available

    async def failing_conversation(owner: Any, ref: Any, **kwargs: Any) -> dict[str, Any]:
        if ref.message_id == "bcmsg_fresh01":
            raise RuntimeError("spine died mid-delivery")
        return await original(owner, ref, **kwargs)

    monkeypatch.setattr(loop_mod, "handle_conversation_available", failing_conversation)

    with pytest.raises(RuntimeError):
        _iterate(a, config_dir)

    # The review half ran BEFORE the failure was re-raised (QA round 1, row 43):
    # a poison ref must not cost the owner the holds that were already due.
    assert set(review_ids) <= set(wire.admitted), "the review half must not be skipped by a failure"


def test_a_pull_failure_defers_the_review_half_to_a_later_iteration(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Ordering costs a review re-drive when the pull raises — and loses nothing."""

    bodies = {f"bcmsg_review{index:02d}": f"held {index}" for index in range(5)}
    bodies["bcmsg_fresh01"] = FRESH_BODY
    wire = _OrderingWire(bodies)
    a, config_dir, store, review_ids = _ordering_rig(tmp_path, monkeypatch, wire)

    async def offline(*_args: Any, **_kwargs: Any) -> Any:
        raise RuntimeError("hub unreachable")

    monkeypatch.setattr(pull_mod, "events", offline)

    with pytest.raises(RuntimeError):
        _iterate(a, config_dir)

    assert wire.calls == [], "nothing reached the hub on a failed pull"
    assert set(_due_ids(store, a)) == set(review_ids), "the review rows are still due"

    # The next iteration, with the feed back and quiet, re-drives every one.
    async def quiet(*_args: Any, **_kwargs: Any) -> None:
        return None

    def nothing(*_args: Any, **_kwargs: Any) -> list[str]:
        return []

    monkeypatch.setattr(pull_mod, "events", quiet)
    monkeypatch.setattr(pull_mod, "drain_feed_refs", nothing)
    _iterate(a, config_dir)
    assert set(wire.admitted) >= set(review_ids)


def test_the_hold_log_line_is_a_code_a_count_and_a_gap(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """The one durable trace of the schedule must not carry an id or a raw detail."""

    import logging

    store = _enroll(tmp_path, _owner("a", 1), "sess_a")
    owner = _owner("a", 1)
    caplog.set_level(logging.INFO, logger=loop_mod.logger.name)

    loop_mod._persist_hold_backoff(store, owner, "bcmsg_secret01", "provider_error")
    loop_mod._persist_hold_backoff(store, owner, "bcmsg_secret02", "phase_refused:hubdetail")

    lines = [record.getMessage() for record in caplog.records if "hold persisted" in record.msg]
    assert len(lines) == 2
    assert "code=provider_error attempts=0 gap_s=" in lines[0]
    # A hub-supplied detail never reaches the log: the code goes through the
    # closed whitelist, so the family survives and the detail does not.
    assert "code=phase_refused " in lines[1] + " "
    assert "hubdetail" not in lines[1]
    joined = " ".join(lines)
    assert "bcmsg_secret" not in joined


def test_a_refused_hold_write_logs_nothing(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """A fenced owner's write left no row, so it must not report a schedule."""

    import logging

    store = _enroll(tmp_path, _owner("a", 1), "sess_a")
    stale = _owner("a", 1)
    object.__setattr__(stale, "enrollment_generation", 9)
    caplog.set_level(logging.INFO, logger=loop_mod.logger.name)

    loop_mod._persist_hold_backoff(store, stale, "bcmsg_fenced01", "provider_error")

    assert not [record for record in caplog.records if "hold persisted" in record.msg]


def test_a_re_drives_rehold_is_logged_too(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """The re-drive arm is most of the schedule; it must be in the distribution."""

    import logging

    bodies = {f"bcmsg_review{index:02d}": f"held {index}" for index in range(5)}
    bodies["bcmsg_fresh01"] = FRESH_BODY
    wire = _OrderingWire(bodies)
    a, config_dir, _store, review_ids = _ordering_rig(
        tmp_path, monkeypatch, wire, hold_codes={"bcmsg_review00": "provider_error"}
    )
    caplog.set_level(logging.INFO, logger=loop_mod.logger.name)

    _iterate(a, config_dir)

    lines = [record.getMessage() for record in caplog.records if "hold persisted" in record.msg]
    assert any(
        "code=provider_error" in line for line in lines
    ), f"the re-drive's own hold write was not logged: {lines}"
    assert not any("bcmsg_" in line for line in lines)
