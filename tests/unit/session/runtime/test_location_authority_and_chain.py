"""Location authority wire seam: 'location' challenges, server-recomputed digest
`extra=` binding, single-use challenge consumption, and `_UNCHAINED_OPS` bypass
of a stalled `conn.op_chain`.
"""

from __future__ import annotations

import asyncio
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest

from local_operator.harness.approval import (
    mint_operator_cap,
    reset_operator_caps_for_tests,
)
from local_operator.operator import verify as ov
from local_operator.operator.sign import load_signer, sign_message
from local_operator.paths import config_dir
from local_operator.places.broker import compute_location_digest
from local_operator.session.runtime.server import (
    _UNCHAINED_OPS,
    RuntimeServer,
    _ClientConn,
)
from tests.unit.session.runtime.test_approval_authority_seam import (
    _challenge_ack,
    _dial,
    _install_operator_key,
    _send,
    _serve,
)


def _fix() -> dict[str, Any]:
    return {
        "lat": 43.653225,
        "lng": -79.383186,
        "accuracy_m": 12.5,
        "nonce": "0123456789abcdef" * 4,
        "recorded_at_ms": int(time.time() * 1000),
        "source": "ios_corelocation",
    }


def _digest_for(f: dict[str, Any]) -> str:
    return compute_location_digest(
        lat=f["lat"],
        lng=f["lng"],
        accuracy_m=f["accuracy_m"],
        nonce=f["nonce"],
        recorded_at_ms=f["recorded_at_ms"],
    )


def _sign_location(
    config_root: Path, *, session_id: str, request_id: str, challenge: str, f: dict[str, Any]
) -> dict[str, str]:
    signer = load_signer(config_root=config_root, backend_name="file-only")
    assert signer is not None
    msg = ov.location_signed_message(
        session_id=session_id,
        request_id=request_id,
        challenge=challenge,
        location_digest=_digest_for(f),
    )
    return sign_message(signer, msg).as_json()


@pytest.mark.asyncio
async def test_location_challenge_mint_and_signature_check_bind_digest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    reset_operator_caps_for_tests()
    anchor = _install_operator_key(config_dir())
    live = await _serve(tmp_path, operator_cap=mint_operator_cap(), operator_anchor=anchor)
    conn = await _dial(live.record, client="attach")
    try:
        rid = "req-loc-auth-1"
        ack = await _challenge_ack(conn, action="location", request_id=rid)
        assert ack["op"] == "ack", ack
        assert isinstance(ack["expires_s"], int) and ack["expires_s"] > 0, ack
        challenge = str(ack["challenge"])
        assert len(challenge) == 64 and all(c in "0123456789abcdef" for c in challenge)

        # Find the runtime's real _ClientConn for our socket and run the real
        # `_operator_signature_check` seam on it.
        rt: RuntimeServer = live.runtime
        real_conns = list(rt._clients.values())
        target_conn = None
        for c in real_conns:
            ch_map = getattr(c, "operator_challenges", {})
            if ("location", rid) in ch_map:
                target_conn = c
                break
        assert target_conn is not None, "minted (location, rid) entry must live on the connection"

        f = _fix()
        sig = _sign_location(
            config_dir(),
            session_id=live.record.session_id,
            request_id=rid,
            challenge=challenge,
            f=f,
        )

        # A client-supplied location_digest field is NEVER trusted — server recomputes.
        frame: dict[str, Any] = {
            "op": "location_provide",
            "request_id": rid,
            **f,
            "location_digest": "deadbeef" * 8,
            "operator_sig": sig["sig"],
            "operator_key_id": sig["key_id"],
        }
        ok, used_challenge = rt._operator_signature_check(frame, target_conn)
        assert ok is True, "valid signature over server-recomputed location_digest must verify"
        assert used_challenge == challenge

        # Single-use: presenting the same challenge/signature again finds nothing.
        ok_replay, _ = rt._operator_signature_check(frame, target_conn)
        assert ok_replay is False

        # Tamper control: mint fresh challenge, sign correct digest, then change lat by 1e-7.
        ack2 = await _challenge_ack(conn, action="location", request_id=rid)
        ch2 = str(ack2["challenge"])
        sig2 = _sign_location(
            config_dir(), session_id=live.record.session_id, request_id=rid, challenge=ch2, f=f
        )
        tampered = {k: v for k, v in f.items() if k != "source"}
        tampered["lat"] = f["lat"] + 1e-7
        frame2 = {
            "op": "location_provide",
            "request_id": rid,
            **tampered,
            "operator_sig": sig2["sig"],
            "operator_key_id": sig2["key_id"],
        }
        ok_tamper, used2 = rt._operator_signature_check(frame2, target_conn)
        assert ok_tamper is False, "changing lat by 1e-7 must fail signature verification"
        assert used2 == ch2, "tamper failure still consumes the single-use challenge"

        # Invalid digest inputs fail closed AFTER consuming the challenge.
        ack3 = await _challenge_ack(conn, action="location", request_id=rid)
        ch3 = str(ack3["challenge"])
        bad = dict(frame, nonce="not-hex", operator_sig=sig["sig"])
        ok_bad, used3 = rt._operator_signature_check(bad, target_conn)
        assert ok_bad is False
        assert used3 == ch3
        assert ("location", rid) not in target_conn.operator_challenges
    finally:
        conn.close()
        await live.close(tmp_path)


@pytest.mark.asyncio
async def test_signed_location_provide_over_socket_reaches_handle_and_refuses_unsigned(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    reset_operator_caps_for_tests()
    anchor = _install_operator_key(config_dir())
    live = await _serve(tmp_path, operator_cap=mint_operator_cap(), operator_anchor=anchor)
    conn = await _dial(live.record, client="attach")
    calls: list[dict[str, Any]] = []

    async def fake_submit(frame: dict[str, Any], **kw: Any) -> dict[str, Any]:
        calls.append(dict(frame))
        return {"ok": True, "status": "accepted", "request_id": str(frame.get("request_id"))}

    monkeypatch.setattr(live.handle._session, "submit_location_fix", fake_submit, raising=False)
    try:
        f = _fix()
        rid = "req-socket-loc-1"
        # 1) Unsigned location_provide is refused by the authority gate.
        unsigned = await _send(conn, None, {"op": "location_provide", "request_id": rid, **f})
        assert unsigned["op"] == "error", unsigned
        assert unsigned.get("error_code") in (
            "operator_authority_required",
            "operator_authority_unconfigured",
        ), unsigned
        assert calls == []

        # 2) Properly signed location_provide passes the gate and reaches submit.
        ack = await _challenge_ack(conn, action="location", request_id=rid)
        challenge = str(ack["challenge"])
        sig = _sign_location(
            config_dir(),
            session_id=live.record.session_id,
            request_id=rid,
            challenge=challenge,
            f=f,
        )
        signed = await _send(
            conn,
            None,
            {
                "op": "location_provide",
                "request_id": rid,
                **f,
                "operator_sig": sig["sig"],
                "operator_key_id": sig["key_id"],
            },
        )
        assert signed["op"] == "ack", signed
        assert len(calls) == 1, f"signed fix must reach submit_location_fix once, calls={calls!r}"
    finally:
        conn.close()
        await live.close(tmp_path)


@pytest.mark.asyncio
async def test_location_provide_bypasses_stalled_op_chain() -> None:
    assert {
        "location_provide",
        "location_cancel",
        "location_provide_local",
        "location_cancel_local",
    } <= _UNCHAINED_OPS

    release = asyncio.Event()
    ran: list[str] = []
    started_parked = asyncio.Event()

    class _Harness:
        _op_semaphore: Any = None

        def _admit_request(self) -> None:
            pass

        def _release_request(self) -> None:
            pass

        def _op_settled(self, conn: Any, completed: asyncio.Task[None]) -> None:
            conn.op_tasks.discard(completed)

        async def _on_request(self, frame: dict[str, Any], conn: Any) -> None:
            op = frame["op"]
            if op == "prompt":
                started_parked.set()
                await release.wait()
            ran.append(op)

    h = _Harness()
    conn = SimpleNamespace(
        op_chain=None,
        switch_chain=None,
        ask_chain=None,
        steer_chain=None,
        op_tasks=set(),
        pending_deferred_switches=set(),
    )

    def rt_dispatch(harness: _Harness, conn_ns: SimpleNamespace, frame: dict[str, Any]) -> None:
        # Test doubles supply only the fields _dispatch_frame touches; cast once.
        RuntimeServer._dispatch_frame(
            cast(RuntimeServer, harness), cast(_ClientConn, conn_ns), frame
        )

    # Patch minimal deps used by _dispatch_frame tail (it only touches conn fields above).
    rt_dispatch(h, conn, {"op": "prompt", "req": 1, "text": "parked"})
    await asyncio.wait_for(started_parked.wait(), timeout=2)
    assert conn.op_chain is not None and not conn.op_chain.done()

    # Now deliver location_provide (and location_cancel) while op_chain is parked.
    rt_dispatch(h, conn, {"op": "location_provide", "req": 2, "request_id": "r"})
    rt_dispatch(h, conn, {"op": "location_cancel", "req": 3, "request_id": "r"})
    for _ in range(50):
        if "location_provide" in ran and "location_cancel" in ran:
            break
        await asyncio.sleep(0.02)
    assert (
        "location_provide" in ran and "location_cancel" in ran
    ), f"location ops stalled on op_chain: ran={ran}"
    assert "prompt" not in ran, "parked prompt must still be parked"
    # Chain head remains the parked prompt (unexempted follow-up would still wait on it).
    assert not release.is_set()

    # Control: an ordinary chained op still waits on the parked chain head.
    rt_dispatch(h, conn, {"op": "stop", "req": 4})
    await asyncio.sleep(0.05)
    assert "stop" not in ran, "chained stop must stay chained behind parked prompt"
    release.set()
    await asyncio.sleep(0.05)
    assert "prompt" in ran and "stop" in ran
