"""Closed requests_v1 wire between the Cloud relay, supervisor and owning loop.

An admission is a comparison, not authority. Only the control plane can redeem
it, and only for the exact request the owner currently has open.
"""

from __future__ import annotations

import hashlib
import json
import re
import time
from typing import Any
from uuid import UUID

MAX_INPUT = 64 * 1024
MAX_WRAPPED = 128 * 1024
MAX_COMMIT = 16 * 1024
MAX_RESPONSE = 2 * 1024 * 1024
MAX_LEASE_MS = 15_000
RPC_SECONDS = 10
REQUEST_FD = "LOP_CLOUD_REQUEST_FD"
SEGMENT = re.compile(r"[a-zA-Z0-9_-]{1,256}")
DAEMON_ID = re.compile(r"[a-f0-9]{12}")
ORDINARY = ("deny", "ask_answer", "ask_respond", "ask_decline", "ask_dismiss", "ask_revise")

# Only machine codes cross the private channel on failure. In particular, a
# ValueError raised by a local ask handler can quote an answer or a path.
ERRORS = {
    "invalid_request": (400, "refused"),
    "request_proof_invalid": (403, "refused"),
    "request_proof_required": (403, "proof_required"),
    "not_found": (404, "refused"),
    "session_not_running": (409, "stale"),
    "request_stale": (409, "stale"),
    "idempotency_conflict": (409, "stale"),
    "request_too_large": (413, "refused"),
    "request_unsupported": (422, "unsupported"),
    "rate_limited": (429, "refused"),
    "relay_not_ready": (503, "refused"),
    "request_unconfirmed": (504, "unconfirmed"),
}


class Refused(ValueError):
    def __init__(self, code: str = "invalid_request") -> None:
        self.code = code
        super().__init__(code)


def now_ms() -> int:
    return time.time_ns() // 1_000_000


def encode(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode()


def _unique(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise Refused()
        result[key] = value
    return result


def decode(raw: bytes, limit: int) -> dict[str, Any]:
    if len(raw) > limit:
        raise Refused("request_too_large")
    try:
        value = json.loads(raw.decode("utf-8"), object_pairs_hook=_unique)
        # Reject unpaired surrogate escapes and non-finite number extensions.
        if isinstance(value, dict):
            encode(value)
            return value
    except (ValueError, RecursionError):
        pass
    raise Refused()


def _exact(value: Any, *names: str) -> None:
    if not isinstance(value, dict) or value.keys() != set(names):
        raise Refused()


def _text(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _integer(value: Any, minimum: int = 0) -> bool:
    return type(value) is int and minimum <= value < 2**53


def attempt(value: Any) -> str:
    try:
        if _text(value):
            parsed = UUID(value)
            if parsed.version == 4 and str(parsed) == value:
                return str(parsed)
    except ValueError:
        pass
    raise Refused()


def validate_input(action: str, data: Any) -> None:
    if action in ("deny", "ask_decline", "approve_once"):
        _exact(data)
    elif action == "ask_answer":
        _exact(data, "question_index", "value")
        if not _integer(data["question_index"]) or not _text(data["value"]):
            raise Refused()
    elif action == "ask_dismiss":
        if data == {}:  # Only eligible for an already timed-out row; owner checks below.
            return
        _exact(data, "reason")
        if data["reason"] not in ("moot", "answered_in_chat"):
            raise Refused()
    elif action in ("ask_respond", "ask_revise"):
        # No attachments or secret submissions without a dedicated channel.
        _exact(data, "answers")
        answers = data["answers"]
        if not isinstance(answers, dict) or not answers:
            raise Refused()
        for key, values in answers.items():
            if not _text(key) or not isinstance(values, list) or not all(map(_text, values)):
                raise Refused()
    else:
        raise Refused("request_unsupported")


def validate(body: dict[str, Any], *, challenge: bool = False) -> None:
    _exact(body, "admission", "request")
    a, request = body["admission"], body["request"]
    _exact(
        a, "lease_id", "login_binding", "trust_revision", "scope", "public_binding", "expires_at_ms"
    )
    scope = a["scope"]
    _exact(
        scope,
        "owner_binding",
        "session_id",
        "segment_run_id",
        "daemon_session_id",
        "generation",
        "tunnel_version",
        "interrupt_epoch",
    )
    if not all(
        _text(scope[k])
        for k in ("owner_binding", "session_id", "segment_run_id", "daemon_session_id")
    ):
        raise Refused()
    if not DAEMON_ID.fullmatch(scope["daemon_session_id"]) or not (
        _integer(scope["generation"], 1)
        and _integer(scope["tunnel_version"], 1)
        and _integer(scope["interrupt_epoch"])
        and _integer(a["expires_at_ms"], 1)
    ):
        raise Refused()
    if not all(_text(a[k]) for k in ("lease_id", "login_binding", "public_binding")):
        raise Refused()
    if not re.fullmatch("[a-f0-9]{32}", a["lease_id"]) or (
        a["trust_revision"] is not None and not _text(a["trust_revision"])
    ):
        raise Refused()
    if not isinstance(request, dict):
        raise Refused()
    signed = "proof" in request
    _exact(
        request,
        "binding",
        "revision",
        "action",
        "input",
        "attempt_id",
        *(["proof"] if signed else []),
    )
    if len(encode(request)) > MAX_INPUT:
        raise Refused("request_too_large")
    if not all(_text(request[k]) for k in ("binding", "revision", "action")):
        raise Refused()
    if request["binding"] == a["public_binding"]:
        raise Refused()
    attempt(request["attempt_id"])
    validate_input(request["action"], request["input"])
    # No silent downgrade: an unverified signed answer must never be executed
    # through the unauthenticated-content (but owner-authorized) text path.
    if signed:
        proof = request["proof"]
        fields = {"challenge", "context", "operator_key_id", "operator_sig"}
        if (
            challenge
            or request["action"] != "approve_once"
            or not a["trust_revision"]
            or not isinstance(proof, dict)
            or proof.keys() not in (fields, fields | {"operator_cert"})
            or not all(map(_text, proof.values()))
            or not re.fullmatch("[0-9a-f]{64}", proof["challenge"])
        ):
            raise Refused("request_proof_invalid")
    elif challenge:
        if request["action"] != "approve_once" or not a["trust_revision"]:
            raise Refused("request_proof_required")
    elif request["action"] not in ORDINARY:
        raise Refused("request_proof_required")
    check_expiry(a)


def check_expiry(admission: dict[str, Any]) -> None:
    if not 0 < admission["expires_at_ms"] - now_ms() <= MAX_LEASE_MS:
        raise Refused("request_stale")


def commitment(data: dict[str, Any]) -> str:
    """RFC 8785 for the closed text/boolean/safe-integer vocabulary above.

    Python's sort_keys uses Unicode code points, not UTF-16 code units. The
    only nested map here is answers; option order is significant.
    """

    def canonical(value: Any) -> Any:
        if not isinstance(value, dict):
            return value
        return {k: canonical(value[k]) for k in sorted(value, key=lambda k: k.encode("utf-16-be"))}

    return hashlib.sha256(encode(canonical(data))).hexdigest()


def callback(item_id: str, body: dict[str, Any]) -> dict[str, Any]:
    request = body["request"]
    result = {
        **body["admission"],
        "id": item_id,
        **{k: request[k] for k in ("binding", "revision", "action", "attempt_id")},
        "input_digest": commitment(request["input"]),
    }
    if len(encode(result)) > MAX_COMMIT:
        raise Refused("request_too_large")
    return result
