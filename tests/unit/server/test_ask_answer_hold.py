"""``POST /v1/desktop/sessions/{id}/answers`` saves first and answers 202.

THE DEFECT IT REPRODUCES (``docs/design/ask-answer-hold.md``, "Why the press
fails"): with a stalled owner the route dialled it, waited out the control
envelope and answered ``503 Session owner is unavailable. Reconnect and
reconcile before retrying.`` — 18.10 s with a fresh heartbeat, 6.05 s with a
stale one — and the answer was recorded nowhere.
``test_the_stalled_owner_baseline_is_unchanged_without_a_submission_id`` pins
that exact behaviour for an OLD renderer (it is the compatibility contract);
every other test here is the same fixture with a ``submission_id``.

The core half (admission, races, recovery, the owner's pickup) is
``tests/unit/asks/test_answer_hold.py``. Synthetic ids, ``tmp_path`` roots.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, AsyncIterator

import pytest

from local_operator.asks import admission, delivery, render, store
from local_operator.asks.queue import AskQueue
from local_operator.i18n.keys import wire_errors_desktop as _wd
from local_operator.session.attached import AttachedSession
from local_operator.session.runtime import registry
from local_operator.session.runtime.types import (
    ASK_SETTLEMENT_CAPABILITY,
    DESKTOP_WATCH_CAPABILITY,
    LIVE_INBOX_CAPABILITY,
)
from tests.unit.asks.test_queue import FakeSession
from tests.unit.server.test_desktop_read_without_owner import (  # noqa: F401 — fixtures
    TOKEN,
    _desktop_token,
    _Harness,
    _isolated_home,
)
from tests.unit.session.test_ownerless_read import OWNER_PID, _FakeOwner, _record

ASK = "a-0001"
SUBMISSION = "0b9f6d2e-5a41-4c1e-9d0a-3f6f2b7c8e10"
#: Upper bound on an awaited event, never a budget to sleep through.
DEADLOCK_GUARD_S = 20.0
UNREACHABLE = "Session owner is unavailable."


def _queue_ask(
    root: Path,
    session_id: str,
    *,
    ask_id: str = ASK,
    expires_in_ms: int = 3_600_000,
    age_ms: int = 1000,
    questions: list[dict[str, Any]] | None = None,
    **extra: Any,
) -> None:
    now = store.now_ms()
    event = {
        "v": 1,
        "kind": "queued",
        "ask_id": ask_id,
        "at": now - age_ms,
        "expires_at": now + expires_in_ms,
        "questions": questions or [{"id": "q", "question": "Pick?", "options": ["A", "B"]}],
        **extra,
    }
    assert store.append_event(store.session_dir(root, session_id), event)


def _publish(root: Path, owner: _FakeOwner, session_id: str, *, stale: bool, lock: bool) -> None:
    """The owner's registry record: heartbeat fresh or stale, new or old build."""
    record = _record(session_id, owner.port, cwd=root)
    record.capabilities = [DESKTOP_WATCH_CAPABILITY] + (
        [ASK_SETTLEMENT_CAPABILITY, LIVE_INBOX_CAPABILITY] if lock else []
    )
    if stale:
        record.heartbeat_at = time.time() - (registry.HEARTBEAT_TIMEOUT_S + 5.0)
    registry.ensure_run_dir(root)
    registry.record_path(OWNER_PID, root).write_text(json.dumps(record.to_json()), encoding="utf-8")
    (root / "sessions" / session_id / ".session.pid").write_text(str(OWNER_PID))


class _Barrier:
    """The dispatcher's nudge and engage, parked until the test releases them.

    This is the proof that the receipt awaits NO owner frame: the only code
    that can reach an owner is parked here when the 202 comes back, and the
    fake owner's own connection counter is still zero.
    """

    def __init__(self) -> None:
        self.release = asyncio.Event()
        self.entered = asyncio.Event()
        self.nudged: list[str] = []
        self.engaged: list[tuple[str, str]] = []

    async def nudge(self, root: Path, session_id: str, record: Any) -> None:
        self.nudged.append(session_id)
        self.entered.set()
        await self.release.wait()

    async def engage(self, root: Path, session_id: str, cwd: str) -> None:
        self.engaged.append((session_id, cwd))
        self.entered.set()
        await self.release.wait()


@asynccontextmanager
async def _held_barrier(harness: _Harness, *, release: bool = False) -> AsyncIterator[_Barrier]:
    """This app's dispatcher, with every path to an owner behind the barrier."""
    barrier = _Barrier()
    if release:
        barrier.release.set()
    dispatcher = delivery.HoldDispatcher(harness.root, nudge=barrier.nudge, engage=barrier.engage)
    harness.app.state.ask_hold_dispatcher = dispatcher
    try:
        yield barrier
    finally:
        barrier.release.set()
        await asyncio.wait_for(dispatcher.drain(), DEADLOCK_GUARD_S)


def _url(harness: _Harness, session_id: str | None = None) -> str:
    return f"/v1/desktop/sessions/{session_id or harness.session_id}/answers"


async def _post(
    harness: _Harness,
    *,
    answers: dict[str, list[str]] | None = None,
    submission_id: str | None = SUBMISSION,
    ask_id: str = ASK,
    **extra: Any,
) -> Any:
    assert harness.client is not None
    body: dict[str, Any] = {"ask_id": ask_id, "answers": answers or {"q": ["A"]}, **extra}
    if submission_id is not None:
        body["submission_id"] = submission_id
    return await asyncio.wait_for(harness.client.post(_url(harness), json=body), DEADLOCK_GUARD_S)


async def _log(harness: _Harness, kind: str) -> list[dict[str, Any]]:
    events = store.read_events(store.session_dir(harness.root, harness.session_id))
    return [event for event in events if event.get("kind") == kind]


async def _listed(harness: _Harness, ask_id: str = ASK) -> dict[str, Any]:
    assert harness.client is not None
    rows = (await harness.client.get("/v1/desktop/asks")).json()["result"]["asks"]
    return next(row for row in rows if row["ask_id"] == ask_id)


def _nothing_held(harness: _Harness) -> None:
    events = store.read_events(store.session_dir(harness.root, harness.session_id))
    assert not any(store.submission_marker(event) for event in events)
    assert not store.has_delivery_hint(harness.root, harness.session_id)


HELD_RECEIPT = {
    "status": 202,
    "message": "Desktop session result.",
    "result": {
        "detail": "answered",
        "code": "ask_answer_held",
        "submission_id": SUBMISSION,
        "delivered": False,
        "consent_bearing": False,
    },
}


# ---------------------------------------------------------------------------
# A. The receipt does not wait for an owner
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize("heartbeat", ["fresh", "stale"])
async def test_a_stalled_owner_holds_the_answer_without_awaiting_an_owner_frame(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, heartbeat: str
) -> None:
    """The reported failure: a muted owner, fresh or stale heartbeat, now a 202."""
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    async with _Harness(tmp_path) as harness:
        owner = _FakeOwner(harness.session_id, tmp_path, mute=True)
        await owner.start()
        try:
            _publish(tmp_path, owner, harness.session_id, stale=heartbeat == "stale", lock=True)
            _queue_ask(tmp_path, harness.session_id)
            async with _held_barrier(harness) as barrier:
                result = await _post(harness)
                assert result.status_code == 202, result.text
                assert result.json() == HELD_RECEIPT
                # THE BARRIER, not a latency: the one path to the owner is still
                # parked and the owner's socket never saw a connection.
                await asyncio.wait_for(barrier.entered.wait(), DEADLOCK_GUARD_S)
                assert not barrier.release.is_set()
                assert owner.conns == 0
                assert barrier.nudged == [harness.session_id] and barrier.engaged == []

                answered = await _log(harness, "answered")
                assert len(answered) == 1 and answered[0]["submission_id"] == SUBMISSION
                row = await _listed(harness)
                assert (row["status"], row["delivered"], row["submission_id"]) == (
                    "answered",
                    False,
                    SUBMISSION,
                )
                assert row["session_id"] == harness.session_id
        finally:
            await owner.stop()


@pytest.mark.asyncio
async def test_an_absent_owner_holds_the_answer_before_any_boot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    async with _Harness(tmp_path) as harness:
        _queue_ask(tmp_path, harness.session_id)
        async with _held_barrier(harness) as barrier:
            result = await _post(harness)
            assert result.status_code == 202 and result.json() == HELD_RECEIPT
            await asyncio.wait_for(barrier.entered.wait(), DEADLOCK_GUARD_S)
            # The engage is parked: the receipt came back before any boot.
            assert not barrier.release.is_set()
            assert barrier.engaged == [(harness.session_id, str(harness.inputs))]
            assert barrier.nudged == []
            assert len(await _log(harness, "answered")) == 1
            assert (await _listed(harness))["delivered"] is False
            # A second press while the engage is in flight coalesces into it.
            assert (await _post(harness)).json() == HELD_RECEIPT
            assert len(barrier.engaged) == 1


@pytest.mark.asyncio
async def test_a_replay_after_the_owner_consumed_it_is_200_delivered(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    async with _Harness(tmp_path) as harness:
        _queue_ask(tmp_path, harness.session_id)
        async with _held_barrier(harness, release=True):
            assert (await _post(harness)).status_code == 202
            # Same id, same payload, not yet consumed: the same receipt.
            assert (await _post(harness)).json() == HELD_RECEIPT
            # The owner boots and delivers (a real queue over a test transcript).
            session = FakeSession()
            owner = AskQueue(session, config_dir=tmp_path, session_id=harness.session_id)
            assert await owner.reconcile() == [store.response_row_id(ASK)]
            assert owner.held_work() is False

            replay = await _post(harness)
            assert replay.status_code == 200, replay.text
            assert replay.json()["status"] == 200
            assert replay.json()["result"] == {
                "detail": "answered",
                "code": "ask_answer_delivered",
                "submission_id": SUBMISSION,
                "delivered": True,
                "consent_bearing": False,
            }
            assert len(await _log(harness, "answered")) == 1
            assert len(session.batches) == 1
            # Same id, DIFFERENT payload: a conflict, never a second answer.
            conflict = await _post(harness, answers={"q": ["B"]})
            assert conflict.status_code == 409
            assert conflict.json()["detail"]["code"] == "ask_submission_conflict"
            assert (
                conflict.json()["detail"]["text"]
                == "This submission was already used for a different answer."
            )


# ---------------------------------------------------------------------------
# D. Negative cases refuse at once and hold nothing
# ---------------------------------------------------------------------------

_DAY_MS = 86_400_000
_TWO = [{"id": "q", "question": "Pick?", "options": ["A", "B"]}, {"id": "r", "question": "And?"}]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("case", "sentence"),
    [
        ("unknown-ask", render.NOT_IN_QUEUE),
        ("partial", "r"),
        ("unknown-cell", "nope"),
        ("expired", "this ask expired 7 days ago"),
        ("declined", "you already declined this."),
    ],
)
async def test_semantic_refusals_are_the_asks_own_409_and_hold_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, case: str, sentence: str
) -> None:
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    async with _Harness(tmp_path) as harness:
        async with _held_barrier(harness, release=True) as barrier:
            sid = harness.session_id
            body: dict[str, Any] = {}
            if case == "unknown-ask":
                _queue_ask(tmp_path, sid, ask_id="a-0002")
            elif case == "partial":
                _queue_ask(tmp_path, sid, questions=_TWO)
            elif case == "unknown-cell":
                _queue_ask(tmp_path, sid)
                body["answers"] = {"q": ["A"], "nope": ["x"]}
            elif case == "expired":
                _queue_ask(tmp_path, sid, age_ms=9 * _DAY_MS, expires_in_ms=-8 * _DAY_MS)
            else:
                _queue_ask(tmp_path, sid)
                declined = {"v": 1, "kind": "declined", "ask_id": ASK, "at": store.now_ms()}
                assert store.append_event(store.session_dir(tmp_path, sid), declined)
            result = await _post(harness, **body)
            assert result.status_code == 409, result.text
            # The plain-string 409 the live arm has always returned for the ask.
            assert sentence in result.json()["detail"]
            _nothing_held(harness)
            assert barrier.nudged == [] and barrier.engaged == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "case", ["bad-token", "wrong-session", "malformed-session", "sealed", "retiring", "deleted"]
)
async def test_auth_and_session_checks_stay_ahead_of_any_local_write(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, case: str
) -> None:
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    async with _Harness(tmp_path) as harness:
        async with _held_barrier(harness, release=True) as barrier:
            assert harness.client is not None
            sid = harness.session_id
            _queue_ask(tmp_path, sid)
            body = {"ask_id": ASK, "answers": {"q": ["A"]}, "submission_id": SUBMISSION}
            url, headers, expected, code = _url(harness), {}, 409, ""
            if case == "bad-token":
                headers, expected = {"Authorization": "Bearer not-the-token"}, 401
            elif case == "wrong-session":
                # A well-formed id this device does not hold: the doorless arm's
                # existing answer for an ask whose conversation is not here.
                url, code = _url(harness, "0" * len(sid)), "conversation_deleted"
            elif case == "malformed-session":
                url, expected = _url(harness, "nope"), 404
            elif case == "sealed":
                from local_operator.guard import session_scope

                monkeypatch.setattr(session_scope, "is_session_sealed", lambda *_: True)
                code = "session_guard_sealed"
            elif case == "retiring":
                harness.pool.retiring_probe = lambda: True
                expected = 503
            else:
                # The conversation is gone but its index row is still listed.
                gone = "f" * len(sid)
                store.write_entry(tmp_path, gone, cwd="/gone", asks=[{"ask_id": ASK}])
                url, code = _url(harness, gone), "conversation_deleted"
            result = await harness.client.post(url, json=body, headers=headers)
            assert result.status_code == expected, result.text
            if code:
                assert result.json()["detail"]["code"] == code
            _nothing_held(harness)
            assert await _log(harness, "answered") == []
            assert barrier.nudged == [] and barrier.engaged == []
            assert not (tmp_path / "sessions" / ("f" * len(sid))).exists()


class _LiveSpy:
    """Stands in for the owner call, so "kept the live path" is observable."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.calls: list[tuple[tuple[Any, ...], dict[str, Any]]] = []

        async def _ask_respond(_facade: Any, *args: Any, **kwargs: Any) -> str:
            self.calls.append((args, kwargs))
            return "answered"

        monkeypatch.setattr(AttachedSession, "ask_respond", _ask_respond)


LEGACY_RECEIPT = {
    "status": 200,
    "message": "Desktop session result.",
    "result": {"detail": "answered", "consent_bearing": False},
}
_PIXEL = (
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAA"
    "DUlEQVR42mNkYPhfDwAChwGA60e6kgAAAABJRU5ErkJggg=="
)


@pytest.mark.asyncio
@pytest.mark.parametrize("case", ["secret", "bridge-card", "images", "old-owner"])
async def test_ineligible_submissions_hold_nothing_and_never_reach_a_live_write(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, case: str
) -> None:
    """A secret, a signed card, or an owner that cannot take the lock, WITH an id.

    The exactly-once door cannot save these, and a silent live call would leave
    an ambiguous lost response unsafe to resend: typed 409
    ``ask_answer_live_only`` BEFORE any live write, so the client can retry once
    without the id. Pictures never enter the hold and keep the live path.
    """
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    spy = _LiveSpy(monkeypatch)
    async with _Harness(tmp_path) as harness:
        owner = _FakeOwner(harness.session_id, tmp_path, mute=True)
        await owner.start()
        try:
            async with _held_barrier(harness, release=True) as barrier:
                sid, extra = harness.session_id, {}
                question: dict[str, Any] = {"id": "q", "question": "Pick?", "options": ["A", "B"]}
                if case == "secret":
                    question["secret"] = True
                elif case == "bridge-card":
                    question["question_id"] = "site:v1:synthetic"
                elif case == "images":
                    extra["images"] = [
                        {"question_id": "q", "data_b64": _PIXEL, "mime_type": "image/png"}
                    ]
                else:
                    _publish(tmp_path, owner, sid, stale=False, lock=False)
                _queue_ask(tmp_path, sid, questions=[question])
                result = await _post(harness, **extra)
                if case == "images":
                    assert result.status_code == 200, result.text
                    assert result.json() == LEGACY_RECEIPT
                    assert len(spy.calls) == 1
                else:
                    assert result.status_code == 409, result.text
                    detail = result.json()["detail"]
                    assert detail["code"] == "ask_answer_live_only"
                    # The existing localized envelope, code overridden; not a retryable 503.
                    assert detail["text"] == _wd.ask_store_busy().envelope()["text"]
                    assert "retryable" not in detail
                    assert spy.calls == []  # no live owner write of any kind
                _nothing_held(harness)
                assert store.read_entry(tmp_path, sid) is None
                assert barrier.nudged == [] and barrier.engaged == []
        finally:
            await owner.stop()


@pytest.mark.asyncio
async def test_a_parked_session_is_held_and_not_booted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    async with _Harness(tmp_path) as harness:
        sid = harness.session_id
        directory = store.session_dir(tmp_path, sid)
        registry.write_stop_marker(
            directory, {"deliberate": True, "session_id": sid, "at": time.time()}
        )
        marker = registry.stop_marker_path(directory).read_bytes()
        _queue_ask(tmp_path, sid)
        async with _held_barrier(harness, release=True) as barrier:
            result = await _post(harness)
            assert result.status_code == 202 and result.json() == HELD_RECEIPT
            dispatcher = harness.app.state.ask_hold_dispatcher
            await asyncio.wait_for(dispatcher.drain(), DEADLOCK_GUARD_S)
            assert barrier.engaged == [] and barrier.nudged == []
        assert registry.stop_marker_path(directory).read_bytes() == marker
        assert store.has_delivery_hint(tmp_path, sid)
        assert (await _listed(harness))["delivered"] is False


# ---------------------------------------------------------------------------
# E. An old renderer (no submission_id) sees exactly what it always saw
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_a_body_without_a_submission_id_takes_the_live_call_unchanged(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    spy = _LiveSpy(monkeypatch)
    async with _Harness(tmp_path) as harness:
        async with _held_barrier(harness, release=True) as barrier:
            _queue_ask(tmp_path, harness.session_id)
            result = await _post(harness, submission_id=None)
            assert result.status_code == 200 and result.json() == LEGACY_RECEIPT
            # The facade is called with exactly the arguments it always was.
            assert spy.calls == [((ASK, {"q": ["A"]}), {"decline": False, "revise": False})]
            _nothing_held(harness)
            assert barrier.nudged == [] and barrier.engaged == []


@pytest.mark.asyncio
async def test_the_stalled_owner_baseline_is_unchanged_without_a_submission_id(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """THE REPRODUCTION: the shipped 503 and its sentence prefix, answer unrecorded.

    The stale-heartbeat cell of the design note's baseline (6.05 s there). It
    stays a failing press for a renderer that sends no ``submission_id``; the
    same fixture WITH one is the 202 in section A.
    """
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    async with _Harness(tmp_path) as harness:
        owner = _FakeOwner(harness.session_id, tmp_path, mute=True)
        await owner.start()
        try:
            _publish(tmp_path, owner, harness.session_id, stale=True, lock=True)
            _queue_ask(tmp_path, harness.session_id)
            assert harness.client is not None
            body = {"ask_id": ASK, "answers": {"q": ["A"]}}
            result = await asyncio.wait_for(harness.client.post(_url(harness), json=body), 60)
            assert result.status_code == 503, result.text
            detail = result.json()["detail"]
            assert detail["code"] == "runtime_unreachable"
            assert detail["text"].startswith(UNREACHABLE)
            assert await _log(harness, "answered") == []
            _nothing_held(harness)
        finally:
            await owner.stop()


@pytest.mark.asyncio
async def test_a_submission_id_on_any_other_shape_is_422(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    async with _Harness(tmp_path) as harness:
        async with _held_barrier(harness, release=True) as barrier:
            _queue_ask(tmp_path, harness.session_id)
            assert harness.client is not None
            for body in (
                {"ask_id": ASK, "decline": True, "submission_id": SUBMISSION},
                {"ask_id": ASK, "dismiss": True, "submission_id": SUBMISSION},
                {
                    "ask_id": ASK,
                    "answers": {"q": ["A"]},
                    "revise": True,
                    "submission_id": SUBMISSION,
                },
                {"epoch": "e", "request_id": "r", "approved": True, "submission_id": SUBMISSION},
                {"ask_id": ASK, "answers": {"q": ["A"]}, "submission_id": "short"},
                {"ask_id": ASK, "answers": {"q": ["A"]}, "submission_digest": "f" * 64},
            ):
                assert (await harness.client.post(_url(harness), json=body)).status_code == 422
            assert await _log(harness, "answered") == []
            assert barrier.nudged == [] and barrier.engaged == []


@pytest.mark.asyncio
async def test_lock_contention_is_503_ask_store_busy_and_retryable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    async with _Harness(tmp_path) as harness:
        async with _held_barrier(harness, release=True):
            _queue_ask(tmp_path, harness.session_id)
            with admission.settlement_lock(store.session_dir(tmp_path, harness.session_id)):
                busy = await _post(harness)
            assert busy.status_code == 503, busy.text
            detail = busy.json()["detail"]
            assert detail["code"] == "ask_store_busy" and detail["retryable"] is True
            assert detail["text"] == "This answer could not be saved yet. Try again."
            # NOT the owner-unreachable sentence: the owner is not involved.
            assert UNREACHABLE not in busy.text
            assert await _log(harness, "answered") == []
            # The SAME press, sent again, is saved.
            assert (await _post(harness)).status_code == 202


@pytest.mark.asyncio
async def test_no_answer_text_reaches_the_logs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    sentinel = "raw-answer-sentinel-4e7a"
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    caplog.set_level(logging.DEBUG)
    async with _Harness(tmp_path) as harness:
        async with _held_barrier(harness, release=True):
            _queue_ask(
                tmp_path,
                harness.session_id,
                questions=[{"id": "q", "question": "Say?", "options": []}],
            )
            assert (await _post(harness, answers={"q": [sentinel]})).status_code == 202
            assert (await _post(harness, answers={"q": [sentinel + "x"]})).status_code == 409
            with admission.settlement_lock(store.session_dir(tmp_path, harness.session_id)):
                assert (await _post(harness, answers={"q": [sentinel]})).status_code == 503
    assert sentinel not in caplog.text


@pytest.mark.asyncio
async def test_the_feature_key_is_published_desktop_only() -> None:
    from local_operator.server import features

    assert "ask_answer_hold" in features.DESKTOP_ONLY_FEATURES
    source = Path(features.__file__).read_text(encoding="utf-8")
    assert '"ask_answer_hold": 1' in source


# ---------------------------------------------------------------------------
# Round-1 remediation: R6 (the delegated door) and R7 (a read fault is a 503)
# ---------------------------------------------------------------------------

SUBAGENT = "subagent0001"


async def _post_to(harness: _Harness, session_id: str, **body: Any) -> Any:
    assert harness.client is not None
    return await asyncio.wait_for(
        harness.client.post(_url(harness, session_id), json=body), DEADLOCK_GUARD_S
    )


def _indexed_subagent_ask(root: Path, session_id: str = SUBAGENT) -> str:
    """A subagent conversation (production origin marker) whose ask the INDEX lists."""
    from local_operator.resume import ORIGIN_SUBAGENT, mark_session_origin

    directory = store.session_dir(root, session_id)
    directory.mkdir(parents=True, exist_ok=True)
    mark_session_origin(directory, ORIGIN_SUBAGENT, label="reviewer")
    queue = AskQueue(FakeSession(), config_dir=root, session_id=session_id, cwd=str(root))
    ask_id = queue.enqueue([{"id": "q", "question": "Pick?", "options": ["A", "B"]}], None)[
        "details"
    ]["ask_id"]
    assert store.read_entry(root, session_id) is not None
    return str(ask_id)


@pytest.mark.asyncio
async def test_r6_an_indexed_subagent_ask_is_saved_first_behind_a_muted_owner(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Was: the delegated arm dialled the muted owner (503 after ~15 s) and dropped the id."""
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    async with _Harness(tmp_path) as harness:
        ask_id = _indexed_subagent_ask(tmp_path)
        owner = _FakeOwner(SUBAGENT, tmp_path, mute=True)
        await owner.start()
        try:
            _publish(tmp_path, owner, SUBAGENT, stale=False, lock=True)
            async with _held_barrier(harness) as barrier:
                result = await _post_to(
                    harness,
                    SUBAGENT,
                    ask_id=ask_id,
                    answers={"q": ["A"]},
                    submission_id=SUBMISSION,
                )
                assert result.status_code == 202, result.text
                assert result.json()["result"]["code"] == "ask_answer_held"
                await asyncio.wait_for(barrier.entered.wait(), DEADLOCK_GUARD_S)
                assert barrier.nudged == [SUBAGENT] and owner.conns == 0
                events = store.read_events(store.session_dir(tmp_path, SUBAGENT))
                answered = [e for e in events if e.get("kind") == "answered"]
                assert [e["submission_id"] for e in answered] == [SUBMISSION]
                assert answered[0]["by"] == {"surface": "unverified"}
                # Same press again: the same receipt, never a second answer.
                again = await _post_to(
                    harness,
                    SUBAGENT,
                    ask_id=ask_id,
                    answers={"q": ["A"]},
                    submission_id=SUBMISSION,
                )
                assert again.status_code == 202
                assert len(store.read_events(store.session_dir(tmp_path, SUBAGENT))) == len(events)
        finally:
            await owner.stop()


@pytest.mark.asyncio
async def test_r6_the_delegated_door_widening_is_unchanged(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A subagent id with NO indexed ask is still the door's 404, and holds nothing."""
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    async with _Harness(tmp_path) as harness:
        _indexed_subagent_ask(tmp_path)
        async with _held_barrier(harness, release=True) as barrier:
            result = await _post_to(
                harness, SUBAGENT, ask_id="a-nope", answers={"q": ["A"]}, submission_id=SUBMISSION
            )
            assert result.status_code == 404, result.text
            events = store.read_events(store.session_dir(tmp_path, SUBAGENT))
            assert not any(store.submission_marker(event) for event in events)
            assert barrier.nudged == [] and barrier.engaged == []


@pytest.mark.asyncio
async def test_r7_an_io_error_reading_the_log_is_503_ask_store_busy_not_500(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    async with _Harness(tmp_path) as harness:
        async with _held_barrier(harness, release=True):
            _queue_ask(tmp_path, harness.session_id)
            real_read = Path.read_bytes

            def _read_bytes(self: Path) -> bytes:
                if self.name == store.ASKS_LOG_NAME:
                    raise OSError(5, "synthetic EIO reading asks.jsonl")
                return real_read(self)

            monkeypatch.setattr(Path, "read_bytes", _read_bytes)
            faulted = await _post(harness)
            monkeypatch.setattr(Path, "read_bytes", real_read)
            assert faulted.status_code == 503, faulted.text
            detail = faulted.json()["detail"]
            assert detail["code"] == "ask_store_busy" and detail["retryable"] is True
            assert await _log(harness, "answered") == []
            assert (await _post(harness)).status_code == 202


# ---------------------------------------------------------------------------
# Round 3: the receipt means a WHOLE ROW is on disk, and a read is not vouched for
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_r4_a_short_append_with_a_successful_remainder_is_never_a_202(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A sibling row lands between a short write and the "remainder": no receipt.

    The old append looped, so the remainder succeeded behind the sibling, both
    fsyncs passed and the press answered 202 over a log with no intact answer.
    """
    import fcntl
    import os

    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    async with _Harness(tmp_path) as harness:
        _queue_ask(tmp_path, harness.session_id)
        _queue_ask(tmp_path, harness.session_id, ask_id="a-0002")
        log = store.asks_log_path(store.session_dir(tmp_path, harness.session_id))
        real_write = os.write
        inode = log.stat().st_ino
        appends = [0]
        sibling = (
            json.dumps(
                {"v": 1, "kind": "context", "ask_id": "a-0002", "at": store.now_ms()},
                separators=(",", ":"),
            ).encode()
            + b"\n"
        )

        def _write(fd: int, data: Any) -> int:
            if not (os.fstat(fd).st_ino == inode and fcntl.fcntl(fd, fcntl.F_GETFL) & os.O_APPEND):
                return real_write(fd, data)
            appends[0] += 1
            if appends[0] > 1:
                return real_write(fd, data)  # the remainder a retry loop would land
            landed = real_write(fd, bytes(data)[:40])
            other = os.open(log, os.O_WRONLY | os.O_APPEND)
            try:
                real_write(other, sibling)
            finally:
                os.close(other)
            return landed

        async with _held_barrier(harness, release=True):
            monkeypatch.setattr(os, "write", _write)
            result = await _post(harness)
            monkeypatch.setattr(os, "write", real_write)
        assert result.status_code == 503, result.text
        assert result.json()["detail"]["code"] == "ask_store_busy"
        assert appends[0] == 1  # one write: the short result was not completed
        assert b'"kind":"answered"' not in log.read_bytes().replace(b" ", b"")[-len(sibling) :]
        assert await _log(harness, "answered") == []


@pytest.mark.asyncio
async def test_r3a_an_enqueue_during_publication_is_in_the_very_next_get(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    async with _Harness(tmp_path) as harness:
        _queue_ask(tmp_path, harness.session_id)
        real_refold = store.refold_rows
        landed = [False]

        def _refold_then_enqueue(*args: Any, **kwargs: Any) -> Any:
            rows = real_refold(*args, **kwargs)
            if not landed[0]:
                landed[0] = True
                _queue_ask(tmp_path, harness.session_id, ask_id="a-late")  # outside the lock
            return rows

        async with _held_barrier(harness, release=True):
            monkeypatch.setattr(store, "refold_rows", _refold_then_enqueue)
            result = await _post(harness)
            monkeypatch.setattr(store, "refold_rows", real_refold)
            assert result.status_code == 202, result.text
            # Immediately, before any owner refresh: both asks, the late one open.
            assert (await _listed(harness))["status"] == "answered"
            assert (await _listed(harness, "a-late"))["status"] == "open"


@pytest.mark.asyncio
async def test_r7_a_stat_error_is_503_not_a_409_that_the_ask_is_gone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``Path.exists`` turns EIO into "absent" on Python 3.14; the route must not."""
    import os

    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    async with _Harness(tmp_path) as harness:
        async with _held_barrier(harness, release=True):
            _queue_ask(tmp_path, harness.session_id)
            real_os = os

            class _FaultingOs:
                """``admission``'s view of ``os``: only ITS stat of the log faults.

                Replacing ``os.stat`` itself would also break the identity test
                ``os.stat in os.supports_dir_fd`` that the Guard seal check
                makes, and the route would answer 409 sealed before admission.
                """

                def __getattr__(self, name: str) -> Any:
                    return getattr(real_os, name)

                def stat(self, path: Any, *args: Any, **kwargs: Any) -> Any:
                    if Path(path).name == store.ASKS_LOG_NAME:
                        raise OSError(5, "synthetic EIO on stat asks.jsonl")
                    return real_os.stat(path, *args, **kwargs)

            monkeypatch.setattr(admission, "os", _FaultingOs())
            faulted = await _post(harness)
            monkeypatch.setattr(admission, "os", real_os)
            assert faulted.status_code == 503, faulted.text
            assert faulted.json()["detail"]["code"] == "ask_store_busy"
            assert await _log(harness, "answered") == []
            assert (await _post(harness)).status_code == 202
