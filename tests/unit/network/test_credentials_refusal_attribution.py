"""Owner-side session attribution for credential grant refusals.

The real broker, AuthStore and AuditLog are used.  Assertions read the flushed
JSONL file because the audit writer's allowlists can silently drop detail fields.
Only synthetic identities and canaries are used; no provider or OAuth UI is driven.
"""

from __future__ import annotations

import asyncio
import json
import threading
import time
from typing import Any

import pytest

from local_operator.network.credentials.types import PEER_BROKER_OP, BrokerError
from local_operator.network.store import audit_path
from local_operator.network.types import MeshRefusal
from tests.unit.network.test_credentials_owner import (  # noqa: F401 — fixtures by import
    BORROWER_DEVICE,
    BORROWER_TWO,
    OWNER_DEVICE,
    STRANGER,
    STUB_PROVIDER,
    RotatingIdP,
    _Link,
    _ask_grant,
    _detail,
    _grant_frame,
    idp,
    owner,
    stub_provider,
)
from tests.unit.network.test_credentials_transport import (  # noqa: F401 — fixtures by import
    PROVIDER,
    _ask,
    broker_pair,
    devices,
)

_FIXTURES = (owner, idp, stub_provider, broker_pair, devices)

_BEARER_CANARY = "synthetic-bearer-canary-41c7"
_REFRESH_CANARY = "synthetic-refresh-canary-82d1"
_SENTENCE_CANARY = "synthetic owner sentence canary 19f4"
_ACCOUNT_CANARY = "synthetic-account-canary-63a9@example.test"
_FORGED_SESSION = "forged-owner-authority-session"


def _audit_file(owner: Any, event: str) -> tuple[str, list[dict[str, Any]]]:
    owner.audit.flush()
    raw = audit_path(owner.root).read_text(encoding="utf-8")
    rows = [json.loads(line) for line in raw.splitlines() if line]
    return raw, [row for row in rows if row.get("event") == event]


def _assert_refusal(
    owner: Any,
    reply: dict[str, Any],
    *,
    code: str,
    session: str,
    subject: str,
) -> None:
    assert reply["kind"] == "error" and reply["code"] == code, reply
    raw, rows = _audit_file(owner, "credential.grant_refused")
    assert len(rows) == 1, rows
    row = rows[0]
    assert row["actor"] == OWNER_DEVICE
    assert row["subject"] == subject
    assert row.get("session_id", "") == session
    assert row["detail"]["act"] == OWNER_DEVICE
    assert row["detail"]["sub"] == subject
    assert row["detail"]["code"] == code
    assert "session_id" not in row["detail"]
    for canary in (
        _BEARER_CANARY,
        _REFRESH_CANARY,
        _SENTENCE_CANARY,
        _ACCOUNT_CANARY,
        _FORGED_SESSION,
    ):
        assert canary not in raw


def _with_canaries(frame: dict[str, Any]) -> dict[str, Any]:
    # Unknown peer fields must never become an audit side channel.  In particular,
    # top-level session_id is an owner-authority claim, not the borrower's for_session.
    frame.update(
        {
            "session_id": _FORGED_SESSION,
            "access_token": _BEARER_CANARY,
            "refresh_token": _REFRESH_CANARY,
            "owner_sentence": _SENTENCE_CANARY,
            "account_label": _ACCOUNT_CANARY,
            "credential_payload": {"token": _BEARER_CANARY},
        }
    )
    return frame


def test_early_identity_refusal_uses_for_session_and_transport_device(owner: Any) -> None:
    frame = _with_canaries(_grant_frame(STRANGER, session="sess-identity"))
    reply = _detail(owner.broker.on_broker(_Link(BORROWER_DEVICE), frame))
    _assert_refusal(
        owner,
        reply,
        code="identity_mismatch",
        session="sess-identity",
        subject=BORROWER_DEVICE,
    )


def test_real_link_refusal_audit_uses_for_session(broker_pair: Any) -> None:
    reply = _detail(
        _ask(
            broker_pair,
            {
                "kind": "grant",
                "key": PROVIDER,
                "provider": PROVIDER,
                "from_device": broker_pair.owner_device,
                "for_session": "sess-real-link",
                "model_id": "stub-model",
            },
        )
    )
    assert reply["kind"] == "error" and reply["code"] == "identity_mismatch", reply
    server = broker_pair.server_a
    _, rows = _audit_file(server, "credential.grant_refused")
    assert len(rows) == 1, rows
    row = rows[0]
    assert row["actor"] == broker_pair.owner_device
    assert row["subject"] == broker_pair.peer_device
    assert row["session_id"] == "sess-real-link"
    assert row["detail"]["act"] == broker_pair.owner_device
    assert row["detail"]["sub"] == broker_pair.peer_device
    assert "session_id" not in row["detail"]


def test_unauthenticated_caller_refusal_uses_for_session(owner: Any) -> None:
    frame = _with_canaries(_grant_frame(STRANGER, session="sess-no-caller"))
    reply = _detail(owner.broker.on_broker(_Link(""), frame))
    _assert_refusal(
        owner,
        reply,
        code="identity_mismatch",
        session="sess-no-caller",
        subject=STRANGER,
    )


def test_non_grant_caller_refusal_remains_sessionless(owner: Any) -> None:
    # Other broker arms keep the default empty attribution; only grant threads it.
    frame = {
        "op": PEER_BROKER_OP,
        "req": 1,
        "kind": "report",
        "key": STUB_PROVIDER,
        "provider": STUB_PROVIDER,
        "from_device": STRANGER,
        "for_session": "sess-report-not-grant",
        "failure": "unavailable",
    }
    reply = _detail(owner.broker.on_broker(_Link(BORROWER_DEVICE), frame))
    _assert_refusal(
        owner,
        reply,
        code="identity_mismatch",
        session="",
        subject=BORROWER_DEVICE,
    )


def test_early_policy_refusal_uses_for_session_not_forged_owner_session(owner: Any) -> None:
    frame = _with_canaries(_grant_frame(STRANGER, session="sess-policy"))
    reply = _detail(owner.broker.on_broker(_Link(STRANGER), frame))
    _assert_refusal(
        owner,
        reply,
        code="not_a_holder",
        session="sess-policy",
        subject=STRANGER,
    )


def test_genuinely_sessionless_refusal_leaves_session_id_empty(owner: Any) -> None:
    reply = _ask_grant(owner, STRANGER, session="")
    _assert_refusal(
        owner,
        reply,
        code="not_a_holder",
        session="",
        subject=STRANGER,
    )


def test_resolve_refusal_preserves_session_and_excludes_error_payload(
    owner: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def refuse_resolve(**fields: Any) -> BrokerError:
        return BrokerError(
            code="refresh_failed",
            key=fields["key"],
            owner_device=OWNER_DEVICE,
            message=_SENTENCE_CANARY,
        )

    monkeypatch.setattr(owner.broker, "_resolve_once", refuse_resolve)
    frame = _with_canaries(_grant_frame(BORROWER_DEVICE, session="sess-resolve"))
    reply = _detail(owner.broker.on_broker(_Link(BORROWER_DEVICE), frame))
    _assert_refusal(
        owner,
        reply,
        code="refresh_failed",
        session="sess-resolve",
        subject=BORROWER_DEVICE,
    )


@pytest.mark.parametrize(
    ("error", "code"),
    [(TimeoutError("synthetic timeout"), "rate_limited"), (RuntimeError("synthetic"), "internal")],
)
def test_timeout_and_internal_refusals_preserve_session(
    owner: Any, monkeypatch: pytest.MonkeyPatch, error: Exception, code: str
) -> None:
    def fail_submit(*args: Any, **kwargs: Any) -> Any:
        raise error

    monkeypatch.setattr(owner.broker._loop, "submit", fail_submit)
    reply = _ask_grant(owner, BORROWER_DEVICE, session=f"sess-{code}")
    _assert_refusal(
        owner,
        reply,
        code=code,
        session=f"sess-{code}",
        subject=BORROWER_DEVICE,
    )


def test_post_resolve_withdrawal_preserves_session(
    owner: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    from local_operator.network.credentials import consent

    real_resolve = owner.broker._coalesced_resolve
    real_check = consent.check_borrow
    resolved = False

    async def resolve_then_withdraw(**fields: Any) -> Any:
        nonlocal resolved
        outcome = await real_resolve(**fields)
        resolved = True
        return outcome

    def check_before_resolution(*args: Any, **kwargs: Any) -> Any:
        if resolved:
            raise MeshRefusal("consent_withdrawn", _SENTENCE_CANARY)
        return real_check(*args, **kwargs)

    monkeypatch.setattr(owner.broker, "_coalesced_resolve", resolve_then_withdraw)
    monkeypatch.setattr(consent, "check_borrow", check_before_resolution)
    reply = _ask_grant(owner, BORROWER_DEVICE, session="sess-withdrawn")
    _assert_refusal(
        owner,
        reply,
        code="consent_withdrawn",
        session="sess-withdrawn",
        subject=BORROWER_DEVICE,
    )
    assert resolved


# R = entries into the real owner _resolve_once; D = grant frames dialled to the
# owner; P = calls to the interactive borrower start_grant helper.  I (reported
# separately) is loopback IdP POSTs.  A reply is every handler answer; refusals
# are counted both as error replies and as owner credential.grant_refused rows.
def _live_rows(owner: Any) -> tuple[Any, Any]:
    now_ms = int(time.time() * 1000)
    first = owner.auth.upsert_credential(
        STUB_PROVIDER,
        {
            "type": "oauth",
            "access": "synthetic-live-a",
            "expires": now_ms + 3_600_000,
            "refresh": "",
            "email": "owner@example.test",
        },
    )
    second = owner.auth.upsert_credential(
        STUB_PROVIDER,
        {
            "type": "oauth",
            "access": "synthetic-live-b",
            "expires": now_ms + 3_600_000,
            "refresh": "",
            "email": "second@example.test",
        },
    )
    assert first.id == owner.row.id
    assert len(owner.auth.list_credentials(STUB_PROVIDER)) == 2
    return first, second


def _matrix_cases(owner: Any) -> list[dict[str, Any]]:
    first, second = _live_rows(owner)

    def anchor(row: Any) -> dict[str, int]:
        return {"account_id": row.id, "account_created_at": row.created_at}

    return [
        {
            "device": BORROWER_DEVICE,
            "session": "sess-shared-1",
            "exclude": [],
            "affinity": anchor(first),
            "credential_id": first.id,
        },
        {
            "device": BORROWER_DEVICE,
            "session": "sess-shared-2",
            "exclude": [first.id],
            "affinity": anchor(second),
            "credential_id": second.id,
        },
        {
            "device": BORROWER_TWO,
            "session": "sess-shared-1",
            "exclude": [second.id],
            "affinity": anchor(first),
            "credential_id": first.id,
        },
        {
            "device": BORROWER_TWO,
            "session": "sess-shared-2",
            "exclude": [first.id, second.id],
            "affinity": anchor(second),
            "code": "quota_blocked",
        },
    ]


def _run_matrix(
    owner: Any,
    idp: RotatingIdP,
    monkeypatch: pytest.MonkeyPatch,
    *,
    overlap: bool,
    rounds: int,
) -> dict[str, Any]:
    cases = _matrix_cases(owner)
    resolves: list[dict[str, Any]] = []
    dials: list[dict[str, Any]] = []
    prompts: list[str] = []
    replies: dict[tuple[int, str, str], dict[str, Any]] = {}
    errors: list[BaseException] = []
    lock = threading.Lock()
    gate = asyncio.Event() if overlap else None
    arrived = 0

    async def prompt(*args: Any, **kwargs: Any) -> Any:
        prompts.append("start_grant")
        raise AssertionError("the owner-only matrix must not prompt the borrower")

    monkeypatch.setattr("local_operator.mcp.grants.start_grant", prompt)
    real_resolve = owner.broker._resolve_once

    async def counted_resolve(**fields: Any) -> Any:
        nonlocal arrived
        resolves.append(dict(fields))
        if gate is not None:
            # All four distinct questions must reach the real resolve together on
            # the owner's ONE loop.  A thread barrier would deadlock its executor.
            arrived += 1
            if arrived == len(cases):
                gate.set()
            await asyncio.wait_for(gate.wait(), 10)
        return await real_resolve(**fields)

    monkeypatch.setattr(owner.broker, "_resolve_once", counted_resolve)
    owner.broker._loop.loop()
    started = time.monotonic()

    def ask(round_index: int, case_index: int) -> None:
        case = cases[case_index]
        frame = _with_canaries(
            _grant_frame(case["device"], session=case["session"], model_id="stub-model")
        )
        frame["req"] = 100 * round_index + case_index + 1
        if case["exclude"]:
            frame["exclude_credential_ids"] = list(case["exclude"])
        frame["affinity"] = case["affinity"]
        try:
            with lock:
                dials.append(dict(frame))
            reply = _detail(owner.broker.on_broker(_Link(case["device"]), frame))
            with lock:
                replies[(round_index, case["device"], case["session"])] = reply
        except BaseException as exc:  # noqa: BLE001 — asserted with the worker errors
            with lock:
                errors.append(exc)

    for round_index in range(rounds):
        if overlap:
            threads = [
                threading.Thread(target=ask, args=(round_index, case_index))
                for case_index in range(len(cases))
            ]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join(timeout=30)
            assert not any(thread.is_alive() for thread in threads)
        else:
            for case_index in range(len(cases)):
                ask(round_index, case_index)

    assert not errors, errors
    assert len(replies) == len(cases) * rounds
    assert idp.posts == [], "live synthetic rows must not need an IdP exchange"
    for (round_index, device, session), reply in replies.items():
        case = next(
            item
            for item in cases
            if item["device"] == device and item["session"] == session
        )
        if "code" in case:
            assert reply["kind"] == "error" and reply["code"] == case["code"], reply
        else:
            assert reply["kind"] == "grant", reply
            assert reply["credential_ref"]["credential_id"] == case["credential_id"], reply

    assert len(resolves) == len(cases) * rounds
    assert len(dials) == len(cases) * rounds
    assert prompts == []
    for case in cases:
        matching = [
            fields
            for fields in resolves
            if fields["by"] == case["device"]
            and fields["for_session"] == case["session"]
            and fields["peer_excluded"] == tuple(case["exclude"])
        ]
        assert len(matching) == rounds, (case, matching)
        expected_anchor = case["affinity"]
        for fields in matching:
            assert fields["anchor"] == (
                expected_anchor["account_id"],
                expected_anchor["account_created_at"],
            )

    raw, grant_rows = _audit_file(owner, "credential.grant")
    _, refusal_rows = _audit_file(owner, "credential.grant_refused")
    assert len(grant_rows) == 3 * rounds
    assert len(refusal_rows) == rounds
    error_replies = [reply for reply in replies.values() if reply["kind"] == "error"]
    result = {
        "cases": cases,
        "replies": replies,
        "resolves": resolves,
        "dials": dials,
        "grant_rows": grant_rows,
        "refusal_rows": refusal_rows,
        "raw": raw,
        "counts": {
            "R": len(resolves),
            "D": len(dials),
            "P": len(prompts),
            "I": len(idp.posts),
            "replies": len(replies),
            "refusal_replies": len(error_replies),
            "grant_audits": len(grant_rows),
            "refusal_audits": len(refusal_rows),
        },
        "wall_ms": round((time.monotonic() - started) * 1000, 3),
    }
    print(
        "MATRIX "
        + json.dumps(
            {
                "mode": "overlap" if overlap else "sequential",
                "rounds": rounds,
                **result["counts"],
                "wall_ms": result["wall_ms"],
                "latencies_ms": [
                    reply.get("latency_ms")
                    for reply in replies.values()
                    if reply["kind"] == "grant"
                ],
            },
            sort_keys=True,
        )
    )
    return result


def _assert_matrix_attribution(result: dict[str, Any]) -> None:
    rounds = len(result["replies"]) // len(result["cases"])
    for round_index in range(rounds):
        for case in result["cases"]:
            expected_event = "credential.grant_refused" if "code" in case else "credential.grant"
            rows = result["refusal_rows"] if "code" in case else result["grant_rows"]
            matching = [
                row
                for row in rows
                if row.get("subject") == case["device"]
                and row.get("session_id") == case["session"]
            ]
            assert len(matching) == rounds, (expected_event, case, matching)
            row = matching[round_index]
            assert row["actor"] == OWNER_DEVICE
            assert row["detail"]["act"] == OWNER_DEVICE
            assert row["detail"]["sub"] == case["device"]
            assert "session_id" not in row["detail"]
            if "code" in case:
                assert row["detail"]["code"] == case["code"]
            else:
                assert row["detail"]["credential_id"] == case["credential_id"]
    for canary in (
        _BEARER_CANARY,
        _REFRESH_CANARY,
        _SENTENCE_CANARY,
        _ACCOUNT_CANARY,
        _FORGED_SESSION,
    ):
        assert canary not in result["raw"]


def test_two_sessions_two_devices_overlap_count_characterization(
    owner: Any, idp: RotatingIdP, monkeypatch: pytest.MonkeyPatch
) -> None:
    result = _run_matrix(owner, idp, monkeypatch, overlap=True, rounds=1)
    assert result["counts"] == {
        "R": 4,
        "D": 4,
        "P": 0,
        "I": 0,
        "replies": 4,
        "refusal_replies": 1,
        "grant_audits": 3,
        "refusal_audits": 1,
    }


def test_two_sessions_two_devices_sequential_count_characterization(
    owner: Any, idp: RotatingIdP, monkeypatch: pytest.MonkeyPatch
) -> None:
    result = _run_matrix(owner, idp, monkeypatch, overlap=False, rounds=2)
    assert result["counts"] == {
        "R": 8,
        "D": 8,
        "P": 0,
        "I": 0,
        "replies": 8,
        "refusal_replies": 2,
        "grant_audits": 6,
        "refusal_audits": 2,
    }


def test_two_sessions_two_devices_overlap_audit_attribution(
    owner: Any, idp: RotatingIdP, monkeypatch: pytest.MonkeyPatch
) -> None:
    _assert_matrix_attribution(_run_matrix(owner, idp, monkeypatch, overlap=True, rounds=1))


def test_two_sessions_two_devices_sequential_audit_attribution(
    owner: Any, idp: RotatingIdP, monkeypatch: pytest.MonkeyPatch
) -> None:
    _assert_matrix_attribution(_run_matrix(owner, idp, monkeypatch, overlap=False, rounds=2))
