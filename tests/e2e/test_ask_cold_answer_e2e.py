"""End-to-end: answering a queued ask on a session whose runtime is STOPPED.

Why this file exists
--------------------

The operator's report was a phone reaching a stopped session: the ask card said
"session not connected", the answer was accepted by the surface, and no model
was ever told. The fix is that a queued ask's answer ENGAGES the session through
the same path a prompt uses (design ``docs/design/ask-nonblocking.md`` §2.4).

``tests/unit/mobile/test_asks_relay.py`` pins the routing at the seam (the right
errand, the right op). THIS file is the other half and the one that would have
caught the bug: a REAL relay daemon, over a REAL HTTP request, engaging a REAL
runtime child that boots the mock provider, against a REAL ``asks.jsonl`` and
transcript on disk — then the response row the model was waiting for must
actually land. A stubbed engage cannot prove that boot reconcile plus the op
deliver anything.

Isolation: the autouse ``headless_tui_env`` fixture points
``LOCAL_OPERATOR_CONFIG_DIR`` at a per-test directory and the root conftest
repoints ``HOME``, and the child inherits both, so nothing here reads or writes
the operator's own store. The runtime this engages is a real process and is
reaped by pid in the ``finally`` (see ``_reap``).
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import signal
import time
from pathlib import Path

import pytest
from starlette.testclient import TestClient

from local_operator.asks import admission, delivery
from local_operator.asks import store as ask_store
from local_operator.harness.types import Message
from local_operator.mobile.daemon import MobileDaemon, build_app
from local_operator.providers.registry import is_mock_provider
from local_operator.session.runtime import registry
from local_operator.session.transcript import Transcript
from tests.e2e.watchdog import bounded

pytestmark = pytest.mark.e2e

SESSION = "coldask00001"
ASK_ID = "a-coldask00001"
QUESTION = "ship the queued-ask engage?"

#: A credential-shaped ask: the id IS the key name (``AskQuestion`` id is the
#: key, design §2.2), and the value the phone pastes must never reach disk.
SECRET_SESSION = "coldsecret0001"
SECRET_ASK_ID = "a-coldsecret0001"
SECRET_KEY = "API_KEY"
SENTINEL = "sentinel-value-8f13c0"

#: Generous, because it covers a real process spawn and a real boot reconcile
#: on a fleet that runs dozens of suites at once (AGENTS.md). The watchdog
#: turns a hang into a named ``TimeoutError`` rather than a silent stall.
BOUND_S = 120.0


def _seed(
    config_dir: Path,
    *,
    session: str = SESSION,
    ask_id: str = ASK_ID,
    question: dict[str, object] | None = None,
) -> Path:
    """A durable user session with one OPEN queued ask and no runtime.

    The transcript is seeded (not just the directory) because the relay's own
    gate is ``_durable_user_session_dir``: an engage is only possible for a
    conversation that exists, and a test that skipped the transcript would be
    asserting the "gone" refusal while believing it tested the engage.
    """
    # The child resolves the mock provider from the config file rather than from
    # a live API key, so this test spawns a runtime that cannot reach the
    # network (the shape ``tests/e2e/test_desktop_sessions.py`` seeds).
    (config_dir / "config.yml").write_text(
        "version: 0.0.0\nvalues:\n  hosting: test\n  model_name: mock\n"
    )
    directory = config_dir / "sessions" / session
    directory.mkdir(parents=True, exist_ok=True)
    asyncio.run(Transcript(directory).append_message(Message.user("hello", id="seed-user")))
    now = int(time.time() * 1000)
    ask_store.append_event(
        directory,
        {
            "v": ask_store.EVENT_SCHEMA,
            "kind": ask_store.EVENT_QUEUED,
            "ask_id": ask_id,
            "at": now,
            "created_at": now,
            # Well inside the window, so the answer is an ordinary answer and
            # not a late one — the late arm is covered by the queue's own e2e.
            "expires_at": now + 3_600_000,
            "timeout_s": 3600,
            "urgent": False,
            "tool_call_id": "",
            "questions": [
                question
                or {
                    "id": "q1",
                    "question": QUESTION,
                    "options": [{"label": "yes", "description": ""}],
                    "multi": False,
                    "secret": False,
                    "persist": False,
                }
            ],
        },
    )
    return directory


def _client() -> TestClient:
    """A logged-in client over the REAL relay app (its own isolated store)."""
    client = TestClient(build_app(MobileDaemon(port=0, password="pw123")), follow_redirects=False)
    assert client.post("/login", data={"password": "pw123"}).status_code in (200, 303)
    return client


def _events(directory: Path) -> list[dict[str, object]]:
    return ask_store.read_events(directory)


def _transcript_text(directory: Path) -> str:
    path = directory / "transcript.jsonl"
    return path.read_text(encoding="utf-8") if path.exists() else ""


def _wait_until(predicate, *, timeout_s: float, what: str) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(0.1)
    raise AssertionError(f"timed out after {timeout_s}s waiting for {what}")


def _reap() -> None:
    """Kill every runtime this test engaged, by exact pid.

    The engage deliberately leaves its runtime serving (that is what an engage
    is), so a test that did not reap would leave a real child process holding
    the transcript lease on the fleet — the leak the team brief forbids. Scoped
    to the test's own config root so a sibling session's runtimes are never
    touched.
    """
    for record, _state in registry.scan():
        pid = getattr(record, "pid", None)
        if isinstance(pid, int) and pid > 0:
            with contextlib.suppress(ProcessLookupError, PermissionError):
                os.kill(pid, signal.SIGTERM)
    # Give the children a beat to leave, then make sure.
    time.sleep(0.5)
    for record, _state in registry.scan():
        pid = getattr(record, "pid", None)
        if isinstance(pid, int) and pid > 0:
            with contextlib.suppress(ProcessLookupError, PermissionError):
                os.kill(pid, signal.SIGKILL)


def test_answering_a_queued_ask_on_a_stopped_session_engages_and_delivers(
    headless_tui_env: Path,
) -> None:
    """The reported bug, end to end: stopped session, pending ask, phone answer.

    Asserts the THREE things the engaging answer must produce: the durable log
    records the winner, the engaged runtime injects the response row the model
    was waiting for, and the HTTP reply reports delivery rather than pretending
    while nothing reads it.
    """
    directory = _seed(headless_tui_env)
    assert not (directory / ".session.pid").exists(), "the session must start STOPPED"
    client = _client()
    try:
        with bounded(BOUND_S, "cold relay answer engages a runtime and delivers"):
            reply = client.post(
                f"/api/sessions/{SESSION}/command",
                json={"op": "ask_respond", "ask_id": ASK_ID, "answers": {"q1": ["yes"]}},
            )
            assert reply.status_code == 200, reply.text
            assert reply.json().get("ok") is True, reply.text

            # (1) The durable log carries the single winner for this ask.
            _wait_until(
                lambda: any(
                    event.get("kind") == ask_store.EVENT_ANSWERED and event.get("ask_id") == ASK_ID
                    for event in _events(directory)
                ),
                timeout_s=60,
                what="the answered event to land in asks.jsonl",
            )

            # (2) THE POINT: the response row reached the transcript, which is
            # what the model reads. Without the engage there is no runtime to
            # write it and the answer stays durable but unread.
            row_id = ask_store.response_row_id(ASK_ID)
            _wait_until(
                lambda: row_id in _transcript_text(directory),
                timeout_s=60,
                what="the ask-response row to reach the transcript",
            )

        # (3) The row the model sees carries the question and the answer, so the
        # injected turn is the response to the ask rather than an anonymous
        # message (the shared render, not a surface-local reconstruction).
        row = next(
            json.loads(line)
            for line in _transcript_text(directory).splitlines()
            if json.loads(line).get("id") == row_id
        )
        payload = json.dumps(row)
        assert QUESTION in payload
        assert "yes" in payload
    finally:
        client.close()
        _reap()


def test_a_secret_cold_answer_engages_without_the_value_reaching_disk(
    headless_tui_env: Path,
) -> None:
    """§2.4's SECRET ordering, exercised on the NEW cold path.

    The cold arm engages FIRST and only then sends the op, so the pasted value is
    handed to a runtime that is already live — which is exactly the ordering §2.4
    requires ("Cold → engage first, then send") and the reason the value may ride
    the ``ask_respond`` body at all. The engaged runtime's own ``Session.
    respond_ask`` stores it in session memory and records the KEY NAME, so the
    sentinel must be absent from every artefact this route can leave behind —
    asserted by grep across the queue's own three, the same bar the queue's
    secret cell sets.

    THE SUBSTITUTION IS THE PROOF THE RUNTIME RAN IT: ``{key: [key]}`` in the
    durable row can only be produced by the live secret hop
    (``asks/render.apply_secret_answers``), so a relay that never engaged could
    not have written it.
    """
    directory = _seed(
        headless_tui_env,
        session=SECRET_SESSION,
        ask_id=SECRET_ASK_ID,
        question={
            "id": SECRET_KEY,
            "question": "Paste the key",
            "options": [],
            "multi": False,
            "secret": True,
            "persist": False,
        },
    )
    client = _client()
    try:
        with bounded(BOUND_S, "a cold secret answer engages without leaking"):
            reply = client.post(
                f"/api/sessions/{SECRET_SESSION}/command",
                json={
                    "op": "ask_respond",
                    "ask_id": SECRET_ASK_ID,
                    "answers": {SECRET_KEY: [SENTINEL]},
                },
            )
            assert reply.status_code == 200, reply.text
            row_id = ask_store.response_row_id(SECRET_ASK_ID)
            _wait_until(
                lambda: row_id in _transcript_text(directory),
                timeout_s=60,
                what="the secret response row to reach the transcript",
            )

        log = ask_store.asks_log_path(directory).read_text(encoding="utf-8")
        index = ask_store.entry_path(headless_tui_env, SECRET_SESSION).read_text(encoding="utf-8")
        transcript = _transcript_text(directory)
        for name, blob in (("asks.jsonl", log), ("index", index), ("transcript", transcript)):
            assert SENTINEL not in blob, f"the secret value reached {name}"
        assert SECRET_KEY in log
        assert SECRET_KEY in transcript
        answered = next(
            event for event in _events(directory) if event.get("kind") == ask_store.EVENT_ANSWERED
        )
        assert answered["answers"] == {SECRET_KEY: [SECRET_KEY]}
    finally:
        client.close()
        _reap()


def test_answering_a_vanished_conversation_says_it_can_never_be_read(
    headless_tui_env: Path,
) -> None:
    """THE NEGATIVE, over the real route: no transcript, so no engage can help.

    A deleted session must not read as a delivered answer. The refusal names the
    reason in one sentence instead of the generic "session not connected", which
    the phone would otherwise render as "reopen it" — advice that cannot work,
    because there is nothing left to reopen.
    """
    client = _client()
    try:
        reply = client.post(
            f"/api/sessions/{SESSION}/command",
            json={"op": "ask_respond", "ask_id": ASK_ID, "answers": {"q1": ["yes"]}},
        )
        assert reply.status_code == 409, reply.text
        assert reply.json()["code"] == "ask_session_gone"
        assert "no longer exists" in reply.json()["error"]
    finally:
        client.close()


def test_the_mock_hosting_is_what_the_child_would_run() -> None:
    """Guard the fixture's premise, cheaply.

    The engage test's runtime child must answer from the mock rather than reach
    a provider; if the registry stopped classifying ``test`` as mock, the cell
    above would silently start making real model calls. Asserted here so the
    isolation is a checked claim rather than an assumption.
    """
    assert is_mock_provider("test")


# ---------------------------------------------------------------------------
# The SAVED-FIRST answer (docs/design/ask-answer-hold.md §2.3–§2.4)
# ---------------------------------------------------------------------------
#
# The cells above answer through a surface that ENGAGES and then sends the op.
# The saved-first path writes the answer with NO runtime and acknowledges; what
# is left to prove end to end is that a real owner then delivers it exactly once
# — through a real engage and boot reconcile, the real ``ask_reconcile`` nudge
# over the control socket, and the real live-inbox tick when no nudge is sent.
# The unit suites (``tests/unit/asks/test_answer_hold.py``,
# ``tests/unit/server/test_ask_answer_hold.py``) start no runtime, so they
# cannot. One test for the three arms on purpose: arms two and three need the
# owner arm one started, and a process spawn per arm would triple the cost.
# It lives in this file rather than its own because it shares this file's seed
# and reap, and is the same claim from the other side: a stopped session's
# answer reaches the model.

HOLD_SESSION = "holdask000001"
HOLD_BOUND_S = 180.0


def _queue_beside_the_owner(directory: Path, ask_id: str, question: str) -> None:
    """A second open ask in the log of a session whose owner is running."""
    now = ask_store.now_ms()
    assert ask_store.append_event(
        directory,
        {
            "v": ask_store.EVENT_SCHEMA,
            "kind": ask_store.EVENT_QUEUED,
            "ask_id": ask_id,
            "at": now,
            "expires_at": now + 3_600_000,
            "timeout_s": 3600,
            "urgent": False,
            "tool_call_id": "",
            "questions": [
                {
                    "id": "q1",
                    "question": question,
                    "options": [{"label": "yes", "description": ""}],
                    "multi": False,
                    "secret": False,
                    "persist": False,
                }
            ],
        },
    )


def _rows(directory: Path, row_id: str) -> list[dict[str, object]]:
    path = directory / "transcript.jsonl"
    if not path.exists():
        return []
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
    return [row for row in rows if row.get("id") == row_id]


def _notify(config_dir: Path, cwd: Path) -> None:
    """One REAL dispatcher pass: the production nudge and the production engage."""

    async def _go() -> None:
        dispatcher = delivery.HoldDispatcher(config_dir)
        dispatcher.notify(HOLD_SESSION, cwd=str(cwd))
        await dispatcher.drain()

    asyncio.run(_go())


def _hold(config_dir: Path, ask_id: str, submission_id: str, text: str) -> admission.Hold:
    return admission.hold_first_answer(
        config_dir, HOLD_SESSION, ask_id, {"q1": [text]}, submission_id=submission_id
    )


def test_a_saved_answer_reaches_the_transcript_once_cold_nudged_and_ticked(
    headless_tui_env: Path, tmp_path: Path
) -> None:
    config = headless_tui_env
    cold, nudged, ticked = "a-holdcold0001", "a-holdnudge001", "a-holdtick0001"
    directory = _seed(config, session=HOLD_SESSION, ask_id=cold)
    cwd = tmp_path / "work"
    cwd.mkdir()
    try:
        with bounded(HOLD_BOUND_S, "a saved answer is delivered by a real owner"):
            # --- 1. COLD: saved and acknowledged with NO runtime anywhere -----
            assert not (directory / ".session.pid").exists(), "must start STOPPED"
            assert delivery.owner_state(config, HOLD_SESSION) == ("absent", None)
            first = _hold(config, cold, "e2e-submission-cold-0001", "cold answer words")
            assert first.outcome == "held"
            assert not (directory / ".session.pid").exists(), "saving must not boot"
            row = ask_store.session_asks(config, HOLD_SESSION)[0]
            assert (row["status"], row["delivered"]) == (ask_store.STATUS_ANSWERED, False)

            # The real coalesced engage; the boot reconcile reads the log.
            _notify(config, cwd)
            cold_row = ask_store.response_row_id(cold)
            _wait_until(
                lambda: _rows(directory, cold_row), timeout_s=90, what="the cold response row"
            )
            assert "cold answer words" in json.dumps(_rows(directory, cold_row)[0])
            # The owner's own tick proves the durable row and clears the hint.
            _wait_until(
                lambda: not ask_store.has_delivery_hint(config, HOLD_SESSION),
                timeout_s=60,
                what="the owner to clear the hint on proof",
            )
            assert _hold(config, cold, "e2e-submission-cold-0001", "cold answer words").outcome == (
                "delivered"
            )

            # --- 2. LIVE: the real owner advertises the discipline; real nudge -
            state, record = delivery.owner_state(config, HOLD_SESSION)
            assert state == "participant", "a real runtime must advertise the lock and the tick"
            assert record is not None
            _queue_beside_the_owner(directory, nudged, "nudged question?")
            assert _hold(config, nudged, "e2e-submission-nudge-001", "nudged words").outcome == (
                "held"
            )
            # THE PRODUCTION NUDGE, called directly so a refusal RAISES here: the
            # dispatcher logs and swallows a failed pass (the tick is its safety
            # net), which would let the tick below hide an op the real server
            # rejects. Authenticated dial, payload-free ``ask_reconcile``.
            asyncio.run(delivery._nudge(config, HOLD_SESSION, record))  # noqa: SLF001
            nudged_row = ask_store.response_row_id(nudged)
            _wait_until(
                lambda: _rows(directory, nudged_row), timeout_s=60, what="the nudged response row"
            )

            # --- 3. LOST NUDGE: nobody tells the owner; its tick finds the hint
            _queue_beside_the_owner(directory, ticked, "ticked question?")
            assert _hold(config, ticked, "e2e-submission-tick-0001", "ticked words").outcome == (
                "held"
            )
            ticked_row = ask_store.response_row_id(ticked)
            _wait_until(
                lambda: _rows(directory, ticked_row), timeout_s=60, what="the ticked response row"
            )
            _wait_until(
                lambda: not ask_store.has_delivery_hint(config, HOLD_SESSION),
                timeout_s=60,
                what="the hint to clear after the last delivery",
            )
            # Give a duplicate every chance to appear before counting.
            time.sleep(2.5)

        # EXACTLY ONE durable row per ask, with the saved words, and no timeout turn.
        for ask_id, words in ((cold, "cold"), (nudged, "nudged"), (ticked, "ticked")):
            rows = _rows(directory, ask_store.response_row_id(ask_id))
            assert len(rows) == 1, (ask_id, len(rows))
            assert f"{words} " in json.dumps(rows[0]) or f"{words} words" in json.dumps(rows[0])
            assert _rows(directory, ask_store.timeout_row_id(ask_id)) == []
        answered = [e for e in ask_store.read_events(directory) if e.get("kind") == "answered"]
        assert sorted(e["ask_id"] for e in answered) == sorted([cold, nudged, ticked])
        listed = {row["ask_id"]: row for row in ask_store.session_asks(config, HOLD_SESSION)}
        assert all(listed[ask_id]["delivered"] is True for ask_id in (cold, nudged, ticked))
    finally:
        _reap()
