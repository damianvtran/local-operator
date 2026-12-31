"""Cloud requests_v1 client boundary. No daemon commands or caller-supplied identity.

The comparison binding comes from an owner-scoped projection. It is not a grant;
the originating handler still has to compare the live request and commit once.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from local_operator.remote_compute import runner_request_wire as shared
from local_operator.remote_compute.errors import RemoteComputeError

MAX_WRITE = shared.MAX_INPUT
MAX_READ = shared.MAX_RESPONSE
MAX_ACK = shared.MAX_COMMIT

# Only these identifiers (never server prose or an arbitrary upstream code) can
# reach a client or log. The HTTP status is part of the refusal contract.
REFUSALS = {
    400: ("invalid_request",),
    401: ("login_required",),
    403: ("request_proof_required", "request_proof_invalid"),
    404: ("not_found",),
    409: ("request_stale", "idempotency_conflict", "session_not_running"),
    413: ("request_too_large",),
    422: ("request_unsupported",),
    429: ("rate_limited",),
    503: ("relay_not_ready",),
    504: ("request_unconfirmed",),
}


def refusal(status: int, code: object = None) -> RemoteComputeError:
    codes = REFUSALS.get(status, ("cloud_request_failed",))
    safe = code if isinstance(code, str) and code in codes else codes[0]
    return RemoteComputeError(safe, status=status, code=safe)


def decode(raw: bytes) -> dict[str, Any]:
    try:
        return shared.decode(raw, MAX_READ)
    except shared.Refused as exc:
        error = refusal(shared.ERRORS[exc.code][0], exc.code)
    raise error


def _text(value: object) -> bool:
    return isinstance(value, str) and bool(value.strip())


def segment(value: str) -> str:
    if not isinstance(value, str) or not shared.SEGMENT.fullmatch(value):
        raise refusal(400)
    return value


def check_attempt(value: object) -> None:
    try:
        shared.attempt(value)
    except shared.Refused:
        raise refusal(400) from None


# A typed host permission is not a generic bag of parameters. Add it only with
# its registered, closed input schema and protected confirmation surface.
_ACTIONS = {
    "approval": {"deny": ("none",), "approve_once": ("approve",)},
    "blocking_ask": {"ask_answer": ("none",)},
    "ask": {
        "ask_respond": ("none", "answer"),
        "ask_revise": ("none", "answer"),
        "ask_decline": ("none", "answer"),
        "ask_dismiss": ("none",),
    },
}


def _cloud_context(value: Any) -> bool:
    # Only the protected helper can authenticate this independently reconstructed
    # envelope. Reject a local-domain challenge even before that handoff.
    return isinstance(value, str) and bool(
        re.fullmatch("lop-cloud-decision-v1:[1-9][0-9]*:[0-9a-f]{64}", value)
    )


def check_body(body: dict[str, Any], *, challenge: bool) -> None:
    fields = {"binding", "revision", "action", "input", "attempt_id"}
    if not challenge and "proof" in body:
        fields.add("proof")
    if body.keys() != fields or not all(_text(body[k]) for k in fields - {"input", "proof"}):
        raise refusal(400)
    check_attempt(body["attempt_id"])
    action = body["action"]
    try:
        shared.validate_input(action, body["input"])
    except shared.Refused as exc:
        raise refusal(shared.ERRORS[exc.code][0], exc.code) from None
    if "proof" in body:
        proof = body["proof"]
        keys = {"challenge", "context", "operator_key_id", "operator_sig"}
        if (
            not isinstance(proof, dict)
            or proof.keys() not in (keys, keys | {"operator_cert"})
            or not all(_text(v) for v in proof.values())
            or not re.fullmatch("[0-9a-f]{64}", proof["challenge"])
            or not re.fullmatch("[0-9a-f]{32}", proof["operator_key_id"])
            or not re.fullmatch("(?:[0-9a-f]{2})+", proof["operator_sig"])
            or not _cloud_context(proof["context"])
        ):
            raise refusal(400)
    elif not challenge and action == "approve_once":
        raise refusal(403)


@dataclass(frozen=True)
class Offer:
    """The small, content-free portion of a displayed item needed for dispatch."""

    actions: tuple[tuple[str, str], ...]
    questions: tuple[str, ...] = ()
    index: int | None = None
    trust_revision: str | None = None
    timed_out: bool = False
    multi: frozenset[str] = frozenset()

    def check(self, body: dict[str, Any], *, challenge: bool) -> str:
        check_body(body, challenge=challenge)
        action = body["action"]
        purpose = dict(self.actions).get(action)
        if purpose is None:
            raise refusal(422)
        if purpose == "none" and (challenge or "proof" in body):
            raise refusal(400)
        if purpose != "none" and not challenge and "proof" not in body:
            raise refusal(403)
        if action == "ask_dismiss" and not body["input"] and not self.timed_out:
            raise refusal(400)
        if action == "ask_answer" and body["input"]["question_index"] != self.index:
            raise refusal(409)
        if "answers" in body["input"]:
            answers = body["input"]["answers"]
            if answers.keys() != set(self.questions) or any(
                len(values) > 1 and qid not in self.multi for qid, values in answers.items()
            ):
                raise refusal(400)
        return purpose


def offer_for(page: dict[str, Any], item: dict[str, Any], *, signed: bool = False) -> Offer:
    """Intersect explicit offers; never infer a capability from title or detail."""
    kind, state = item["kind"], item["state"]
    if (
        not item["actions"]
        or page["availability"] != "live"
        or not _text(item.get("binding"))
        or "read" not in page["capabilities"]
    ):
        return Offer(())
    if item.get("reason") not in (None, "authority_unavailable", "detail_incomplete"):
        return Offer(())
    ids: tuple[str, ...] = ()
    multi: frozenset[str] = frozenset()
    index = None
    if kind == "ask":
        ask = item["ask"]
        questions = ask.get("questions")
        if (
            state != ask.get("status")
            or state not in ("open", "answered", "timed_out")
            or (state != "timed_out" and ask.get("delivered") is not False)
            or not isinstance(questions, list)
            or not questions
            or ask.get("draft_question_ids")
            or item["origin"] != "self"
            or any(
                not isinstance(q, dict)
                or not _text(q.get("id"))
                or q.get("secret", False) is not False
                or q.get("persist")
                or q.get("bridge")
                or q.get("question_id")
                or q.get("decision")
                or q.get("human_required")
                or q.get("site")
                for q in questions
            )
        ):
            return Offer(())
        ids = tuple(q["id"] for q in questions)
        multi = frozenset(q["id"] for q in questions if q.get("multi") is True)
        if len(ids) != len(set(ids)):
            return Offer(())
    elif kind in ("approval", "blocking_ask"):
        gate = item["gate"]
        if state != "pending" or gate.get("secret", False) is not False or gate.get("persist"):
            return Offer(())
        if kind == "approval":
            if (
                gate.get("kind") != "approval"
                or gate.get("profile_proposal_ids")
                or gate.get("person_only")
                or not isinstance(gate.get("request_id"), str)
                or not re.fullmatch(r"[0-9a-f]{16}", gate["request_id"])
            ):
                return Offer(())
        else:
            index = gate.get("question_index", 0)
            if (
                gate.get("kind") != "ask"
                or not _text(gate.get("request_id"))
                or type(index) is not int
                or index < 0
            ):
                return Offer(())
    else:
        return Offer(())
    actions = []
    for descriptor in item["actions"]:
        action, proof = descriptor["action"], descriptor["proof"]
        if (
            action not in page["capabilities"]
            or proof not in _ACTIONS[kind].get(action, ())
            or (not item["detail_complete"] and action != "deny")
            or (kind == "ask" and (action == "ask_revise") != (state == "answered"))
            or (state == "timed_out" and action != "ask_dismiss")
            or (proof != "none" and not (signed and page["trust_revision"]))
            or (action == "approve_once" and not item.get("disclosure"))
        ):
            continue
        actions.append((action, proof))
    return Offer(tuple(actions), ids, index, page["trust_revision"], state == "timed_out", multi)


def check_page(
    page: dict[str, Any], sid: str, *, request_id: str | None = None, attempt_id: str | None = None
) -> None:
    """Validate the snapshot identity before publishing a single card."""
    if (
        page.get("schema") != "requests_v1"
        or page.get("session_id") != sid
        or type(page.get("generation")) is not int
        or page["generation"] < 1
        or not _text(page.get("set_revision"))
        or "trust_revision" not in page
        or (page["trust_revision"] is not None and not _text(page["trust_revision"]))
        or page.get("availability") not in ("live", "legacy", "sleeping", "unavailable")
    ):
        raise refusal(502)
    common = {
        "schema",
        "session_id",
        "generation",
        "set_revision",
        "trust_revision",
        "availability",
    }
    payload_keys = (
        {"item", "receipt"}
        if request_id is not None
        else {
            "items",
            "complete",
            "total",
            "pending_count",
            "asks_open",
            "capabilities",
            "next_cursor",
        }
    )
    if page.keys() - common - payload_keys:
        raise refusal(502)
    if request_id is not None:
        items = [page.get("item")]
        if not isinstance(items[0], dict) or items[0].get("id") != request_id:
            raise refusal(502)
        if "receipt" in page:
            if not attempt_id:
                raise refusal(502)
            check_receipt(page["receipt"], request_id, attempt_id)
    else:
        items = page.get("items")
        if (
            not isinstance(items, list)
            or type(page.get("complete")) is not bool
            or not isinstance(page.get("capabilities"), list)
            or not all(_text(v) for v in page["capabilities"])
            or any(
                k not in page or (page[k] is not None and (type(page[k]) is not int or page[k] < 0))
                for k in ("total", "pending_count", "asks_open")
            )
            or ("next_cursor" in page and (page["complete"] or not _text(page["next_cursor"])))
        ):
            raise refusal(502)
    seen = set()
    for item in items:
        if (
            not isinstance(item, dict)
            or not all(_text(item.get(k)) for k in ("id", "kind", "origin", "revision", "state"))
            or item["id"] in seen
            or type(item.get("detail_complete")) is not bool
            or not isinstance(item.get("actions"), list)
            or any(
                not isinstance(a, dict)
                or a.keys() != {"action", "proof"}
                or not _text(a["action"])
                or not _text(a["proof"])
                for a in item["actions"]
            )
            or len({a["action"] for a in item["actions"]}) != len(item["actions"])
        ):
            raise refusal(502)
        # A request card is not an answer log, proof transport, or a source of
        # caller-supplied identity. Never return a mixed success/error envelope.
        if item.keys() - {
            "id",
            "kind",
            "origin",
            "state",
            "revision",
            "binding",
            "actions",
            "detail_complete",
            "reason",
            "disclosure",
            "gate",
            "ask",
            "typed",
        }:
            raise refusal(502)
        if isinstance(item.get("ask"), dict) and item["ask"].keys() & {"answers", "answered_by"}:
            raise refusal(502)
        seen.add(segment(item["id"]))
        payload = {"approval": "gate", "blocking_ask": "gate", "ask": "ask", "typed": "typed"}.get(
            item["kind"]
        )
        if payload and (
            not isinstance(item.get(payload), dict)
            or item.keys() & {"typed", "ask", "gate"} != {payload}
        ):
            # A terminal tombstone can omit the original disclosure entirely.
            if item["actions"] or item["state"] in ("pending", "open"):
                raise refusal(502)


def check_receipt(
    receipt: Any,
    rid: str,
    attempt: str,
    *,
    body: dict[str, Any] | None = None,
    status: int | None = None,
) -> None:
    required = {"id", "attempt_id", "action", "status", "revision", "state"}
    if (
        not isinstance(receipt, dict)
        or not required <= receipt.keys() <= required | {"delivered", "answer_proof"}
        or not all(_text(receipt[k]) for k in required)
        or receipt["id"] != rid
        or receipt["attempt_id"] != attempt
        or receipt["status"] not in ("accepted", "settled")
        or (status is not None and status != (200 if receipt["status"] == "settled" else 202))
        or (body is not None and body["action"] != receipt["action"])
    ):
        raise refusal(504)
    queued = receipt["action"] in ("ask_respond", "ask_revise", "ask_decline")
    if queued or "delivered" in receipt:
        if type(receipt.get("delivered")) is not bool:
            raise refusal(504)
    if queued or "answer_proof" in receipt:
        evidence = receipt.get("answer_proof")
        if (
            not isinstance(evidence, dict)
            or evidence.keys() != {"counted", "surface", "reason"}
            or type(evidence["counted"]) is not bool
            or not _text(evidence["surface"])
            or not _text(evidence["reason"])
            or (
                body is not None
                and "proof" not in body
                and (evidence["counted"] or evidence["surface"] != "remote")
            )
        ):
            raise refusal(504)
    if receipt["status"] == "settled":
        expected = {
            "deny": "denied",
            "approve_once": "approved",
            "ask_answer": "answered",
            "ask_respond": "answered",
            "ask_revise": "answered",
            "ask_decline": "declined",
            "ask_dismiss": "dismissed",
        }
        if receipt["action"] in expected and receipt["state"] != expected[receipt["action"]]:
            raise refusal(504)


def check_challenge(reply: dict[str, Any], rid: str, body: dict[str, Any], offer: Offer) -> None:
    fields = {"binding", "revision", "action", "attempt_id"}
    if (
        reply.keys()
        != fields | {"id", "purpose", "trust_revision", "challenge", "expires_s", "context"}
        or reply["id"] != rid
        or any(reply[k] != body[k] for k in fields)
        or reply["purpose"] != dict(offer.actions)[body["action"]]
        or not offer.trust_revision
        or reply["trust_revision"] != offer.trust_revision
        or not _text(reply["challenge"])
        or not re.fullmatch("[0-9a-f]{64}", reply["challenge"])
        or type(reply["expires_s"]) is not int
        or reply["expires_s"] != 30
        or not _cloud_context(reply["context"])
    ):
        raise refusal(403, "request_proof_invalid")
