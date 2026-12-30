"""The disposition a LOST ACKNOWLEDGEMENT earns, now recorded on the durable intent.

THE HISTORY. ``POST /v1/desktop/sessions/{id}/answers`` used to answer a spurious
``503 runtime_unreachable`` - "reconnect and reconcile" - for an owner that was
provably alive: the answer reached a connected, synced runtime, the runtime settled
the gate, and the ack back to the backend timed out. ``OwnerAckTimeout`` is a
``ConnectionError``, and the route ladder read every bare ``ConnectionError`` as
"nobody is there".

THE DURABLE CONTRACT (``utils/answer_intents.py``). The POST no longer waits out
that acknowledgement: it fsyncs an intent and answers the acceptance (202) at once,
and the background applier retries through the busy owner. The disposition still
holds where the intent records it: a lost ack is ``runtime_busy`` (a retryable
503), never ``runtime_unreachable``; an owner whose port is closed is
``runtime_unreachable`` and never ``runtime_busy`` (the NEGATIVE assertion, kept in
this file so the fix cannot paper over real unreachability). The apply path still
wires the shared 17 s ``DESKTOP_ANSWER_BUDGET_S`` per attempt.

Everything runs in an isolated config root with synthetic ids. The owner-side
silence is the one thing simulated; the route, the durable queue, the applier, the
acquire, the control attach and the ladder are the real path.
"""

from __future__ import annotations

import asyncio
import time
from pathlib import Path
from typing import Any

import pytest

from local_operator.mobile.attach_client import OwnerAckTimeout
from local_operator.server.routes.desktop_sessions import DESKTOP_ANSWER_BUDGET_S
from tests.unit.server.test_desktop_read_without_owner import (
    DEADLOCK_GUARD_S,
    TOKEN,
    _Harness,
)
from tests.unit.session.test_ownerless_read import _FakeOwner, _publish_live


@pytest.fixture(autouse=True)
def _desktop_token(monkeypatch: pytest.MonkeyPatch) -> None:
    """The sibling module's autouse token fixture does not reach this module.

    ``_Harness`` builds its client with that module's ``TOKEN``, so without this
    every route answers the unmanaged-mode refusal rather than the shape under
    test.
    """
    monkeypatch.setenv("LOCAL_OPERATOR_DESKTOP_TOKEN", TOKEN)


@pytest.fixture(autouse=True)
def _isolated_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    (tmp_path / "home").mkdir(parents=True, exist_ok=True)


async def _wait_for_owner_state(bridge: Any, *, timeout: float = DEADLOCK_GUARD_S) -> Any:
    """Wait for the bridge's facade to hold the OWNER's canonical state.

    ``frontend_state`` alone is not the signal: a cold facade carries a store
    seeded from the session's disk preview, so it answers without ever having
    heard from the owner. ``not is_cold`` is the term that means a client is
    connected AND its canonical state landed, which is the precondition the
    control routes need.
    """
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        remote = bridge.remote
        if remote is not None and remote.owner_reachable and not remote.is_cold:
            return remote
        await asyncio.sleep(0.02)
    raise AssertionError("the owner's canonical state never synced")


@pytest.mark.asyncio
async def test_an_owner_that_never_acks_is_accepted_and_records_the_busy_disposition(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Arm C over the real route, durable: the owner is alive and its ack is lost.

    The POST no longer waits out that lost acknowledgement: it is ACCEPTED
    (202, durable intent) promptly and the background applier retries. The
    disposition the old 503 carried still holds on the recorded intent: the
    owner-busy code (``runtime_busy``, a retryable 503), never the
    "reconnect and reconcile" ``runtime_unreachable`` a dead socket earns.
    """
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    async with _Harness(tmp_path) as harness:
        assert harness.client is not None
        owner = _FakeOwner(harness.session_id, tmp_path, sync_on_connect=True)
        await owner.start()
        _publish_live(tmp_path, owner, session_id=harness.session_id)
        base = f"/v1/desktop/sessions/{harness.session_id}"

        from local_operator.server.routes.desktop_answer_intents import (
            ensure_answer_applier,
        )

        applier = ensure_answer_applier(harness.app)
        try:
            # ONE held context: the pool keeps one bridge per session while a
            # caller holds a reference, so the background attempt reaches the
            # SAME facade this test read the epoch from — otherwise the applier
            # would build a fresh disk-seeded facade and the epoch check would
            # refuse before the ack leg. Held across the poll: the apply now runs
            # after the POST has answered its acceptance.
            async with harness.pool.session(harness.session_id, read=True) as bridge:
                remote = await _wait_for_owner_state(bridge)

                async def _never_acks(*args: Any, **kwargs: Any) -> str:
                    raise OwnerAckTimeout("owner did not answer 'approval_answer' within 8s")

                monkeypatch.setattr(remote, "answer_gate", _never_acks)
                started = time.monotonic()
                response = await harness.client.post(
                    f"{base}/answers",
                    json={
                        "epoch": remote.frontend_state.epoch,
                        "request_id": "gate-1",
                        "approved": True,
                    },
                )
                elapsed = time.monotonic() - started

                assert response.status_code == 202, response.text
                assert elapsed < 0.5, f"the POST blocked {elapsed:.2f}s on the busy owner"
                intent_id = response.json()["result"]["intent_id"]
                deadline = time.monotonic() + 5.0
                record = None
                while time.monotonic() < deadline:
                    record = applier.store.get(harness.session_id, intent_id)
                    if record is not None and record.get("error"):
                        break
                    await asyncio.sleep(0.02)
            assert record is not None and record.get("error"), record
            error = record["error"]
            assert record["state"] in {"pending", "applying"}, record
            assert error["code"] == "runtime_busy", error
            assert error["status"] == 503, error
            assert error["retryable"] is True, error
        finally:
            await applier.close()
        await owner.stop()


@pytest.mark.asyncio
async def test_the_applier_hands_the_gate_its_remaining_budget(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The route's half of MAJOR-1, now on the apply path: the deadline is WIRED.

    Without it ``answer_gate`` falls back to one full acknowledgement envelope per
    attempt (~33 s with the control attach) against the renderer's 20 s per-op
    deadline, so the refusal it produces is one the client has already abandoned.
    """
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    async with _Harness(tmp_path) as harness:
        assert harness.client is not None
        owner = _FakeOwner(harness.session_id, tmp_path, sync_on_connect=True)
        await owner.start()
        _publish_live(tmp_path, owner, session_id=harness.session_id)
        base = f"/v1/desktop/sessions/{harness.session_id}"

        seen: dict[str, Any] = {}

        from local_operator.server.routes.desktop_answer_intents import (
            ensure_answer_applier,
        )

        applier = ensure_answer_applier(harness.app)
        try:
            async with harness.pool.session(harness.session_id, read=True) as bridge:
                remote = await _wait_for_owner_state(bridge)

                async def _capture(request_id: str, **kwargs: Any) -> str:
                    seen["request_id"] = request_id
                    seen.update(kwargs)
                    raise OwnerAckTimeout("owner did not answer within 8s")

                monkeypatch.setattr(remote, "answer_gate", _capture)
                response = await harness.client.post(
                    f"{base}/answers",
                    json={
                        "epoch": remote.frontend_state.epoch,
                        "request_id": "gate-1",
                        "approved": True,
                    },
                )
                assert response.status_code == 202, response.text
                deadline = time.monotonic() + 5.0
                while time.monotonic() < deadline and "deadline" not in seen:
                    await asyncio.sleep(0.02)
            assert "deadline" in seen, "the background apply never reached the gate"
            remaining = seen["deadline"] - time.monotonic()
            # The attempt bounds its own envelope to the shared 17 s budget; the
            # loop above may run a few retries, each computing its own deadline.
            assert remaining <= DESKTOP_ANSWER_BUDGET_S, seen
            assert DESKTOP_ANSWER_BUDGET_S < 20.0, "the backend must lose the race deliberately"
        finally:
            await applier.close()
        await owner.stop()


@pytest.mark.asyncio
async def test_a_genuinely_dead_owner_records_unreachable_not_busy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The NEGATIVE: real unreachability is not papered over by a retryable code.

    The record stays published and the pid stays alive while the port is closed,
    which is the shape a crashed runtime leaves. The durable intent's recorded
    error is ``runtime_unreachable`` (never ``runtime_busy``) and, once the small
    test budget is spent, the terminal refusal replayable to the caller is the
    same 503 ``runtime_unreachable`` the route always answered.
    """
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    monkeypatch.setenv("LOP_ANSWER_INTENT_BUDGET_S", "0.2")
    async with _Harness(tmp_path) as harness:
        assert harness.client is not None
        owner = _FakeOwner(harness.session_id, tmp_path)
        await owner.start()
        _publish_live(tmp_path, owner, session_id=harness.session_id)
        await owner.stop()
        base = f"/v1/desktop/sessions/{harness.session_id}"

        response = await harness.client.post(
            f"{base}/answers",
            json={"epoch": "fake-owner", "request_id": "gate-1", "approved": True},
        )

        from local_operator.server.routes.desktop_answer_intents import (
            ensure_answer_applier,
        )

        applier = ensure_answer_applier(harness.app)
        try:
            if response.status_code == 503:
                # The budget expired inside the grace: the exact legacy refusal.
                detail = response.json()["detail"]
                assert detail["code"] == "runtime_unreachable", detail
                assert "retryable" not in detail, detail
                assert detail["text"].startswith("Session owner is unavailable.")
            else:
                assert response.status_code == 202, response.text
                settled = await applier.wait_settled(
                    harness.session_id, response.json()["result"]["intent_id"], 5.0
                )
                assert settled is not None and settled["state"] == "failed", settled
                assert settled["error"]["code"] == "runtime_unreachable", settled["error"]
                assert settled["error"]["retryable"] is False
                assert settled["detail"]["http_status"] == 503
                detail = settled["detail"]["detail"]
                assert "retryable" not in detail, detail
                assert detail["text"].startswith("Session owner is unavailable.")
        finally:
            await applier.close()
