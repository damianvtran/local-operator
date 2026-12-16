"""Single-attempt native transport for the false-positive choice and fixed incident.

Connect *before* the final fence, and offer the entire request, including headers,
inside it. Never hold up privacy changes while waiting for the response. No cookies,
redirects, request diagnostics, correlation ids, automatic retries or outbox.
"""

from __future__ import annotations

import hashlib
import http.client
import json
import re
import secrets
import time
from collections.abc import Callable, Mapping
from contextlib import closing
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlencode, urlsplit

from local_operator.guard import install_key
from local_operator.guard.consent import _b64, canonical_json
from local_operator.hub_org import eligibility

PURPOSE = "work_false_positive_v1"
CHOICE = "work-false-positive-consents"
REPORT = "work-friction-reports"
BINDING = (
    "tenant",
    "install_id",
    "namespace_epoch",
    "collection_rev",
    "revocation_gen",
    "base_gen",
    "grant_gen",
)
CARD = {*BINDING, "key_id", "org_display_name", "terms_digest"}
RECEIPT = CARD | {"action", "receipt_id", "at"}
# Protocol bytes, deliberately distinct from the localized rendering of the terms.
LABEL = "Let agents report mistaken blocks"
TERMS = (
    "On this computer, agents can report mistaken Guard blocks to {org} for your selected "
    "work teams. "
    "They can report on their own or when you ask, without asking for confirmation each time. "
    "Reports can be sent immediately, before you finish the session. Guard checks the conversation "
    "and its delegated work on this computer first. The check sends no content. Admins see each "
    "agent report’s category and day, even if only one person contributes. The report doesn’t show "
    "your name, team, command or chat, but admins may guess who was involved in a small group. "
    "Reports are kept for up to 180 days after the reporting day. Making a session private, "
    "pausing sharing or turning this off stops new reports but can’t recall reports already "
    "sent or in transit."
)
Handoff = Callable[[Callable[[], None]], None]


class Refused(Exception):
    """A closed refusal. Never interpolate an exception, request or server message."""


class Unknown(Exception):
    """Bytes were offered but no binding receipt is available."""


class Quota(Refused):
    pass


def require(ok: object) -> None:
    if not ok:
        raise Refused


def day() -> str:
    return datetime.fromtimestamp(time.time(), timezone.utc).date().isoformat()


def digest(raw: bytes) -> str:
    return "sha256:" + hashlib.sha256(raw).hexdigest()


def disclosure(org: str) -> str:
    return LABEL + "\n" + TERMS.replace("{org}", org)


def _opaque(value: Any) -> bool:
    return isinstance(value, str) and bool(re.fullmatch(r"[a-zA-Z0-9._:-]+", value))


def validate_card(data: dict[str, Any], *, receipt: bool = False) -> dict[str, Any]:
    require(isinstance(data, dict) and data.keys() == (RECEIPT if receipt else CARD))
    require(_opaque(data["tenant"]) and _opaque(data["install_id"]))
    for field in ("namespace_epoch", "collection_rev", "revocation_gen", "base_gen"):
        value = data[field]
        require(type(value) is int and value >= (0 if field == "revocation_gen" else 1))
    for field, width in (("key_id", 32), ("grant_gen", 64)):
        raw = data[field]
        require(isinstance(raw, str) and re.fullmatch(rf"[a-f0-9]{{{width}}}", raw))
    org = data["org_display_name"]
    require(isinstance(org, str) and org and org.isprintable() and org == org.strip())
    require(data["terms_digest"] == digest(disclosure(org).encode()))
    if receipt:
        require(data["action"] in ("grant", "withdraw") and _opaque(data["receipt_id"]))
        at = data["at"]
        require(isinstance(at, str) and at.endswith("Z") and "T" in at)
        datetime.fromisoformat(at.replace("Z", "+00:00"))
    return dict(data)


def _envelope(
    root: Path, card: Mapping[str, Any], operation: str, semantic: dict[str, Any]
) -> bytes:
    key = install_key.load(install_key.default_store(root), card["install_id"])
    if key is None:
        raise Refused
    require(hashlib.sha256(install_key.public_raw(key)).hexdigest()[:32] == card["key_id"])
    payload = {**semantic, "nonce": secrets.token_hex(16), "ts": int(time.time())}
    domain = {
        CHOICE: b"radient-guard-work-false-positive-consent-v1\0",
        REPORT: b"radient-guard-work-friction-report-v1\0",
    }[operation]
    return canonical_json(
        {
            "alg": "Ed25519",
            "key_id": card["key_id"],
            "signature": _b64(key.sign(domain + canonical_json(payload))),
            "payload": payload,
        }
    )


def _unique(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out = dict(pairs)
    if len(out) != len(pairs):
        raise ValueError
    return out


def _request(
    root: Path, account: str, path: str, handoff: Handoff, body: bytes | None = None
) -> dict[str, Any]:
    resolved = eligibility.person_client(root)
    if resolved is None or resolved[1] != account:
        raise Refused
    client = resolved[0]
    url = urlsplit(client.base_url)
    require(url.hostname and not url.username and not url.query and not url.fragment)
    require(
        url.scheme == "https" or (url.scheme == "http" and url.hostname in {"127.0.0.1", "::1"})
    )
    kind = http.client.HTTPSConnection if url.scheme == "https" else http.client.HTTPConnection
    # Same socket budget as RadientClient._guard_call, without that API's legacy
    # flat response fallback. No proxy/netrc, cookies or redirect handling.
    with closing(kind(url.hostname or "", url.port, timeout=30)) as conn:
        conn.connect()
        conn.auto_open = 0
        conn.putrequest("GET" if body is None else "POST", f"{url.path.rstrip('/')}/guard/{path}")
        conn.putheader("Authorization", client._get_headers()["Authorization"])
        conn.putheader("Cache-Control", "no-store")
        if body is not None:
            conn.putheader("Content-Type", "application/json")
            conn.putheader("Content-Length", str(len(body)))
        offered = False

        def send() -> None:
            nonlocal offered
            require(not offered)
            offered = True
            conn.endheaders(body)

        try:
            handoff(send)
            require(offered)
            response = conn.getresponse()
            status_code = response.status
            # Once a refusal arrives, an interrupted error body must not turn
            # quota or an authority denial into a retryable ambiguous write.
            raw = response.read() if status_code == 200 else b""
        except Exception:
            if offered:
                raise Unknown from None
            raise Refused from None
        if status_code == 429:
            raise Quota
        if 400 <= status_code < 500:
            raise Refused
        if status_code != 200:
            raise Unknown
        try:
            data = json.loads(raw, object_pairs_hook=_unique)
        except ValueError:
            raise Unknown from None
        if type(data) is not dict or type(data.get("result")) is not dict:
            raise Unknown
        return data["result"]


def status(
    root: Path, account: str, tenant: str, install_id: str, epoch: int, handoff: Handoff
) -> dict[str, Any]:
    query = urlencode({"tenant": tenant, "install_id": install_id, "offer": PURPOSE})
    result = _request(root, account, "status?" + query, handoff)
    require(
        result.get("status") == "sharing"
        and type(result.get("namespace_epoch")) is int
        and result["namespace_epoch"] == epoch
    )
    info = result.get(PURPOSE)
    if not isinstance(info, dict):
        raise Refused
    require(info.keys() <= {"active", "offer", "receipt"} and type(info.get("active")) is bool)
    if "offer" in info:
        require(not info["active"])
        validate_card(info["offer"])
    if "receipt" in info:
        validate_card(info["receipt"], receipt=True)
    if info["active"]:
        require(info.get("receipt", {}).get("action") == "grant")
    return info


def choice(
    root: Path, account: str, card: dict[str, Any], action: str, handoff: Handoff
) -> dict[str, Any]:
    require(action in {"grant", "withdraw"})
    validate_card(card, receipt=action == "withdraw")
    semantic = {field: card[field] for field in BINDING}
    semantic.update(
        schema="guard_work_false_positive_consent_v1",
        action=action,
        terms_digest=card["terms_digest"],
    )
    result = _request(root, account, CHOICE, handoff, _envelope(root, card, CHOICE, semantic))
    receipt = validate_card(result, receipt=True)
    require(receipt["action"] == action and all(receipt[k] == card[k] for k in CARD))
    return receipt


@dataclass(frozen=True)
class Delivery:
    status: str
    day: str
    receipt_id: str | None = None


def report(
    root: Path,
    account: str,
    receipt: dict[str, Any],
    event_id: str,
    created_day: str,
    handoff: Handoff,
) -> Delivery:
    validate_card(receipt, receipt=True)
    require(
        receipt["action"] == "grant"
        and re.fullmatch("[0-9a-f]{32}", event_id)
        and created_day == day()
    )
    semantic = {field: receipt[field] for field in BINDING}
    semantic.update(schema="guard_work_friction_report_v1", event_id=event_id, day=created_day)
    body = _envelope(root, receipt, REPORT, semantic)
    answer = _request(root, account, REPORT, handoff, body)
    if (
        answer.keys()
        != {
            "committed",
            "already_submitted",
            "event_id",
            "day",
            "grant_gen",
            "receipt_id",
            "digest",
        }
        or answer["committed"] is not True
        or type(answer["already_submitted"]) is not bool
        or not _opaque(answer["receipt_id"])
        or any(answer[k] != semantic[k] for k in ("event_id", "day", "grant_gen"))
        or answer["digest"] != digest(canonical_json(semantic))
    ):
        raise Unknown
    return Delivery(
        "already_submitted" if answer["already_submitted"] else "submitted",
        created_day,
        answer["receipt_id"],
    )
