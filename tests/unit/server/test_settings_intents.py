"""Durable desktop settings intents: the routes, the store and the applier.

What is pinned, and why:

* The ROUTES never call the runtime (the fake driver's ``apply`` is not reached
  by a POST), answer 202 for a new pick and 200 for a replayed ``request_id``,
  and refuse an unknown session (404), a malformed shape (422) and a stale
  cancel (409 ``generation_moved``).
* COALESCING is last-wins with a session-wide generation: an attempt in flight
  for an older generation is discarded and the newer pick runs next.
* SUPERSEDE: a selection changed elsewhere (equal to neither base nor value)
  stops the pick rather than overwriting the newer choice.
* The RETRY SCHEDULE (0, 1, 2, 4, 8, 15, then 30 s) and the budget run on a fake
  clock, so the numbers are asserted exactly rather than slept through.
* RESUME: a slot on disk from a previous process is re-armed and applied.
* cwd: a busy owner parks the slot in ``waiting_idle`` (every 5 s, no budget);
  another viewer fails it with ``move_exclusive`` after 120 s.
* The machine-wide CONCURRENCY cap holds across a burst of sessions.

Every test runs on its own ``tmp_path`` config root with ``CMUX_*`` stripped; no
runtime is spawned here (``tests/e2e/test_settings_intents_e2e.py`` does that).
"""

from __future__ import annotations

import asyncio
import json
import os
import threading
from pathlib import Path
from typing import Any

import pytest
import pytest_asyncio
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient

from local_operator.server.routes import desktop_settings_intents
from local_operator.server.utils.settings_intents import (
    INTENT_FILE,
    RETRY_SCHEDULE_S,
    Current,
    Outcome,
    SettingsApplier,
    classify_exception,
    retry_delay,
)
from local_operator.session import transcript_index

SID = "a1b2c3d4e5f6"
TOKEN = "test-desktop-token"


class FakeClock:
    """Wall time that only moves when the applier sleeps."""

    def __init__(self) -> None:
        self.now = 1_800_000_000.0
        self.sleeps: list[float] = []

    def __call__(self) -> float:
        return self.now

    async def sleep(self, delay: float) -> None:
        self.sleeps.append(round(delay, 3))
        self.now += delay
        await asyncio.sleep(0)


class FakeDriver:
    """Scripted runtime side: ``outcomes`` per kind, consumed in order.

    ``current`` is mutable so a test can model the journal moving (our own
    apply landing, or someone else's ``/model``).
    """

    def __init__(self, outcomes: dict[str, list[Outcome]] | None = None) -> None:
        self.outcomes = outcomes or {}
        self.reading = Current(model="openai/gpt-6", effort="medium", fast=False, cwd="/old")
        self.calls: list[tuple[str, str, Any, str | None]] = []
        self.gate: asyncio.Event | None = None
        self.in_flight = 0
        self.peak = 0

    async def current(self, session_id: str) -> Current:
        return self.reading

    async def apply(
        self, session_id: str, kind: str, value: Any, effort: str | None, *, request_id: str
    ) -> Outcome:
        self.calls.append((session_id, kind, value, effort))
        self.in_flight += 1
        self.peak = max(self.peak, self.in_flight)
        try:
            if self.gate is not None:
                await self.gate.wait()
            queue = self.outcomes.get(kind) or []
            outcome = queue.pop(0) if queue else Outcome("applied")
            if outcome.status == "applied":
                if kind == "model":
                    self.reading = Current(
                        model=str(value),
                        effort=effort or self.reading.effort,
                        fast=False,
                        cwd=self.reading.cwd,
                    )
                else:
                    fields = {**self.reading.__dict__, kind: value}
                    self.reading = Current(**fields)
            return outcome
        finally:
            self.in_flight -= 1


@pytest.fixture(autouse=True)
def _isolated(tmp_path: Path, monkeypatch):
    for name in list(os.environ):
        if name.startswith("CMUX_"):
            monkeypatch.delenv(name)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    monkeypatch.setenv("LOCAL_OPERATOR_DESKTOP_TOKEN", TOKEN)
    monkeypatch.delenv("LOP_SETTINGS_INTENT_BUDGET_S", raising=False)


def _session(root: Path, sid: str = SID) -> Path:
    directory = root / "sessions" / sid
    directory.mkdir(parents=True, exist_ok=True)
    return directory


class RecordingApplier(SettingsApplier):
    """The real applier, with every published frame recorded for assertions."""

    frames: list[tuple[str, str, Any]]


def _applier(
    root: Path, driver: FakeDriver, clock: FakeClock | None = None, **kw
) -> RecordingApplier:
    frames: list[tuple[str, str, Any]] = []
    applier = RecordingApplier(
        root,
        driver,
        publish=lambda sid, kind, intent: frames.append((sid, kind, intent)),
        clock=clock or FakeClock(),
        sleep=(clock.sleep if clock else None),
        **kw,
    )
    applier.frames = frames
    return applier


class FrozenClock(FakeClock):
    """Time that never moves: sleeps yield for real but no deadline approaches."""

    async def sleep(self, delay: float) -> None:
        self.sleeps.append(round(delay, 3))
        await asyncio.sleep(0.005)


async def _settle(applier: SettingsApplier, sid: str = SID, limit: float = 5.0) -> None:
    """Wait for the session's worker to finish (all slots terminal and pruned/idle)."""
    state = applier._sessions.get(sid)
    if state is None or state.task is None:
        return
    await asyncio.wait_for(asyncio.shield(state.task), timeout=limit)


async def _until(predicate, limit: float = 3.0) -> None:
    """Poll in REAL time: the store hops to a worker thread, so ``sleep(0)`` loops
    cannot promise the worker reached its next await."""
    loop = asyncio.get_running_loop()
    deadline = loop.time() + limit
    while not predicate():
        if loop.time() > deadline:
            raise AssertionError("condition not reached")
        await asyncio.sleep(0.01)


async def _submit(applier: SettingsApplier, kind: str, value: Any, rid: str, **kw):
    return await applier.submit(
        SID,
        kind=kind,
        value=value,
        effort=kw.get("effort"),
        request_id=rid,
        base=kw.get("base", (await applier.driver.current(SID)).of(kind)),
    )


@pytest.mark.asyncio
async def test_index_scans_yield_to_an_attempt_but_not_between_attempts(tmp_path: Path) -> None:
    """The pick keeps its priority after the 202, and gives it up while it waits."""
    _session(tmp_path)
    holds = transcript_index._PAINT_HOLDS
    driver = FakeDriver({"model": [Outcome("retry", "runtime_unreachable", "later")]})
    driver.gate = asyncio.Event()
    waiting: list[dict[tuple[str, str], int]] = []

    class Clock(FakeClock):
        async def sleep(self, delay: float) -> None:
            waiting.append(dict(holds))
            await super().sleep(delay)

    applier = _applier(tmp_path, driver, Clock())
    await _submit(applier, "model", "openai/gpt-6-mini", "r1")
    await _until(lambda: driver.calls)
    assert holds == {transcript_index._key(tmp_path, f"pick:{SID}"): 1}
    driver.gate.set()
    await _settle(applier)
    assert len(driver.calls) == 2
    assert waiting and not any(waiting)
    assert holds == {}


# -- routes -------------------------------------------------------------------


@pytest_asyncio.fixture
async def api(tmp_path: Path, monkeypatch):
    from local_operator.config import ConfigManager

    _session(tmp_path)
    app = FastAPI()
    app.state.config_manager = ConfigManager(tmp_path)
    driver = FakeDriver()
    driver.gate = asyncio.Event()  # the POST must answer while the runtime is stuck
    app.state.settings_applier = _applier(tmp_path, driver)
    app.include_router(desktop_settings_intents.router)

    async def accept(provider_model: str, effort: str | None, *, executors: Any) -> None:
        if provider_model == "nope/missing":
            from fastapi import HTTPException

            raise HTTPException(422, {"code": "model_unknown", "text": "unknown"})

    monkeypatch.setattr(desktop_settings_intents, "_validate_model", accept)
    async with AsyncClient(
        transport=ASGITransport(app=app),
        base_url="http://localhost",
        headers={"Authorization": f"Bearer {TOKEN}"},
    ) as client:
        yield client, app, driver
    driver.gate.set()
    await app.state.settings_applier.close()


@pytest.mark.asyncio
async def test_post_answers_202_at_once_and_a_replay_answers_200(api, tmp_path) -> None:
    client, app, driver = api
    body = {"request_id": "r1", "kind": "model", "value": "anthropic/claude-x", "effort": "high"}
    first = await asyncio.wait_for(
        client.post(f"/v1/desktop/sessions/{SID}/settings-intents", json=body), timeout=2
    )
    assert first.status_code == 202, first.text
    slot = first.json()["result"]["intent"]
    assert slot["kind"] == "model" and slot["value"] == "anthropic/claude-x"
    assert slot["effort"] == "high"
    assert slot["base"] == "openai/gpt-6"
    assert slot["state"] in {"pending", "applying"}
    assert slot["generation"] == 1
    replay = await client.post(f"/v1/desktop/sessions/{SID}/settings-intents", json=body)
    assert replay.status_code == 200
    assert replay.json()["result"]["intent"]["generation"] == 1
    # Durable: the file holds the slot before anything is applied.
    stored = json.loads((tmp_path / "sessions" / SID / INTENT_FILE).read_text())
    assert stored["slots"]["model"]["request_id"] == "r1"
    # GET is the baseline every client hydrates from.
    listed = await client.get("/v1/desktop/settings-intents")
    assert listed.status_code == 200
    assert listed.json()["result"]["intents"][SID]["model"]["request_id"] == "r1"
    scoped = await client.get("/v1/desktop/settings-intents", params={"session_id": "ffffffffffff"})
    assert scoped.json()["result"]["intents"] == {}


@pytest.mark.asyncio
async def test_post_refusals_404_and_422(api) -> None:
    client, _, _ = api
    url = f"/v1/desktop/sessions/{SID}/settings-intents"
    missing = await client.post(
        "/v1/desktop/sessions/ffffffffffff/settings-intents",
        json={"request_id": "r", "kind": "fast", "value": True},
    )
    assert missing.status_code == 404
    assert missing.json()["detail"]["code"] == "session_unknown"
    for bad in (
        {"request_id": "r", "kind": "colour", "value": "x"},
        {"request_id": "r", "kind": "model", "value": ""},
        {"request_id": "r", "kind": "fast", "value": "on"},
        {"request_id": "r", "kind": "effort", "value": "high", "effort": "low"},
    ):
        response = await client.post(url, json=bad)
        assert response.status_code == 422, bad
    unknown = await client.post(
        url, json={"request_id": "r", "kind": "model", "value": "nope/missing"}
    )
    assert unknown.status_code == 422
    assert unknown.json()["detail"]["code"] == "model_unknown"


@pytest.mark.asyncio
async def test_post_requires_the_desktop_credential(api) -> None:
    client, _, _ = api
    response = await client.post(
        f"/v1/desktop/sessions/{SID}/settings-intents",
        json={"request_id": "r", "kind": "fast", "value": True},
        headers={"Authorization": "Bearer wrong"},
    )
    assert response.status_code in {401, 403}


@pytest.mark.asyncio
async def test_delete_cancels_and_a_stale_generation_is_409(api) -> None:
    client, _, _ = api
    url = f"/v1/desktop/sessions/{SID}/settings-intents"
    await client.post(url, json={"request_id": "a", "kind": "cwd", "value": "/"})
    newer = await client.post(url, json={"request_id": "b", "kind": "cwd", "value": "/"})
    generation = newer.json()["result"]["intent"]["generation"]
    stale = await client.delete(f"{url}/cwd", params={"generation": generation - 1})
    assert stale.status_code == 409
    assert stale.json()["detail"]["code"] == "generation_moved"
    assert stale.json()["detail"]["text"]
    ok = await client.delete(f"{url}/cwd", params={"generation": generation})
    assert ok.status_code == 204
    # QA Q2: the session exists and the slot is already gone (pruned, or
    # dismissed elsewhere) — the caller's goal holds, so this is the idempotent
    # 204, never ``session_unknown``.
    gone = await client.delete(f"{url}/cwd", params={"generation": generation})
    assert gone.status_code == 204, gone.text
    never = await client.delete(f"{url}/model", params={"generation": 1})
    assert never.status_code == 204, never.text
    # A session that does not exist is still the 404.
    missing = await client.delete(
        "/v1/desktop/sessions/ffffffffffff/settings-intents/cwd", params={"generation": 1}
    )
    assert missing.status_code == 404
    assert missing.json()["detail"]["code"] == "session_unknown"


PEER_SID = "beefcafe0001"


def _peer_owned(monkeypatch, sid: str = PEER_SID, name: str = "cloud-node-1") -> None:
    """Make ``sid`` a conversation a mesh PEER holds, the way the sidebar sees it.

    Patched at ``desktop_mesh.remote_owner`` — the one owner lookup every desktop
    route asks (archive, receipts, remote writes) — so this exercises the same
    seam as production without a relay. Every other id answers ``None``.
    """
    from local_operator.server.utils import desktop_mesh

    monkeypatch.setattr(
        desktop_mesh,
        "remote_owner",
        lambda root, session_id: ("dev-peer-1", name) if session_id == sid else None,
    )


@pytest.mark.asyncio
async def test_a_peer_owned_session_accepts_a_pick_without_a_local_directory(
    api, tmp_path, monkeypatch
) -> None:
    """Operator report: the effort chip on a session running on a mesh peer said
    "Couldn't set effort to Medium: Requested session ... not found". The POST's
    existence door only knew ``sessions/<id>/`` on THIS disk, which a peer's
    conversation never has. The pick must be recorded (202) and the applier must
    drive it through the pool's peer bridge — WITHOUT creating a local
    ``sessions/<id>`` directory, which every reader would take for a LOCAL
    conversation wearing the peer's id (the two-writer case)."""
    client, app, driver = api
    _peer_owned(monkeypatch)
    url = f"/v1/desktop/sessions/{PEER_SID}/settings-intents"
    posted = await client.post(url, json={"request_id": "e1", "kind": "effort", "value": "medium"})
    assert posted.status_code == 202, posted.text
    assert posted.json()["result"]["intent"]["value"] == "medium"
    assert not (tmp_path / "sessions" / PEER_SID).exists()
    listed = await client.get("/v1/desktop/settings-intents", params={"session_id": PEER_SID})
    assert listed.json()["result"]["intents"][PEER_SID]["effort"]["request_id"] == "e1"
    # The applier reaches the runtime side for the peer id (the driver is gated,
    # so it is parked inside ``apply``: the call was made).
    await _until(lambda: any(call[0] == PEER_SID for call in driver.calls))
    assert driver.calls[-1][1:3] == ("effort", "medium")
    generation = posted.json()["result"]["intent"]["generation"]
    dismissed = await client.delete(f"{url}/effort", params={"generation": generation})
    assert dismissed.status_code == 204, dismissed.text
    # A restarted process resumes the peer's slot too: the store lists it.
    assert PEER_SID in app.state.settings_applier.store.sessions_with_intents()
    # The OWNER is the catalogue authority: a model this device's catalogue
    # refuses (the fixture's "nope/missing" is 422 for a local session) is
    # recorded for a peer and left to the owner to accept or refuse.
    model = await client.post(
        url, json={"request_id": "m1", "kind": "model", "value": "nope/missing"}
    )
    assert model.status_code == 202, model.text


@pytest.mark.asyncio
async def test_a_peer_owned_session_refuses_a_cwd_pick_by_device_name(
    api, tmp_path, monkeypatch
) -> None:
    """A working directory is a path on the OWNER's disk; this device validates
    cwd targets against its own filesystem, so the pick is refused with the
    family's named 409, never the shared 404 about a conversation on screen."""
    client, _, _ = api
    _peer_owned(monkeypatch)
    refused = await client.post(
        f"/v1/desktop/sessions/{PEER_SID}/settings-intents",
        json={"request_id": "c1", "kind": "cwd", "value": "/"},
    )
    assert refused.status_code == 409, refused.text
    assert refused.json()["detail"]["code"] == "session_is_remote"
    assert "cloud-node-1" in refused.json()["detail"]["text"]
    assert not (tmp_path / "sessions" / PEER_SID).exists()
    # An id nobody holds is still the 404.
    missing = await client.post(
        "/v1/desktop/sessions/ffffffffffff/settings-intents",
        json={"request_id": "r", "kind": "effort", "value": "high"},
    )
    assert missing.status_code == 404


@pytest.mark.asyncio
async def test_the_bridge_reads_a_peer_sessions_selection_from_its_owner_state(
    tmp_path,
) -> None:
    """With no local journal, ``current`` must not answer THIS machine's configured
    model as the peer's selection: that would validate an effort against the wrong
    ladder and never confirm an applied pick. It reads the attached peer bridge's
    frontend state (the owner's own), and "no reading" when the bridge is cold."""
    from types import SimpleNamespace

    from local_operator.server.utils.settings_intents import BridgeDriver

    spec = SimpleNamespace(
        provider="anthropic",
        model_id="claude-opus-5-5",
        reasoning_effort="medium",
        fast_mode=False,
    )
    state = SimpleNamespace(selected_model=spec, effective_model=spec, cwd="/home/ec2-user")
    bridges: dict[str, Any] = {}

    class Pool:
        root = tmp_path

        def __init__(self) -> None:
            self.bridges = bridges

    driver = BridgeDriver(Pool)
    assert await driver.current(PEER_SID) == Current()
    bridges[PEER_SID] = SimpleNamespace(
        remote_row=object(), remote=SimpleNamespace(frontend_state=state)
    )
    reading = await driver.current(PEER_SID)
    assert (reading.model, reading.effort, reading.fast) == (
        "anthropic/claude-opus-5-5",
        "medium",
        False,
    )
    # cwd stays "no reading": the owner's path is not comparable with a pick
    # validated here, and cwd picks are refused for peers anyway.
    assert reading.cwd is None


@pytest.mark.asyncio
async def test_a_vanished_peer_session_fails_at_once(tmp_path, monkeypatch) -> None:
    """Review m4's terminal arm, for a peer: ``pool.session`` raises KeyError when
    the peer stopped listing the id, and no owner answers for it any more."""
    _peer_owned(monkeypatch, sid="someoneelse1")
    gone = await _bridge(None, root=tmp_path, raises=KeyError("Unknown session")).apply(
        PEER_SID, "effort", "high", None, request_id="r"
    )
    assert (gone.status, gone.code) == ("terminal", "session_unknown")
    _peer_owned(monkeypatch)  # still listed: an unrelated KeyError stays transient
    live = await _bridge(None, root=tmp_path, raises=KeyError("x")).apply(
        PEER_SID, "effort", "high", None, request_id="r"
    )
    assert live.status == "retry"


@pytest.mark.asyncio
async def test_a_peer_switch_waits_for_the_owners_landed_answer() -> None:
    """A peer's conversation has no journal here and its facade is released
    between acts, so a ``queued`` ack could never be confirmed (the two-relay rig
    measured 60 s of polling then a resend). The peer arm sends WITHOUT
    ``defer_ok`` and the owner's landed reply is the confirmation."""
    import contextlib
    from types import SimpleNamespace

    from local_operator.server.utils.settings_intents import BridgeDriver

    sent: list[tuple[str, tuple[Any, ...], dict[str, Any]]] = []

    class Client:
        async def set_effort(self, effort, *, defer_ok=False, request_id=None):
            sent.append(("effort", (effort,), {"defer_ok": defer_ok, "request_id": request_id}))
            return "effort: " + effort

        async def set_model(
            self, provider, model_id, effort=None, *, defer_ok=False, request_id=None
        ):
            sent.append(("model", (provider, model_id, effort), {"defer_ok": defer_ok}))
            return "ok"

    async def bound():
        pass

    async def shared(name, args):
        return {"kind": "notice", "style": "info", "text": "fast mode: on", "data": {}}

    class Pool:
        root = Path("/nonexistent-root")

        @contextlib.asynccontextmanager
        async def session(self, sid):
            yield SimpleNamespace(
                remote_row=object(),
                remote=SimpleNamespace(
                    _client=Client(),
                    bind_runtime=bound,
                    _require_routed_model_admission=lambda target: None,
                    route_shared_slash=shared,
                ),
            )

    driver = BridgeDriver(Pool)
    effort = await driver.apply(PEER_SID, "effort", "medium", None, request_id="r1")
    assert (effort.status, effort.owner_confirmed) == ("applied", True)
    model = await driver.apply(PEER_SID, "model", "a/b", "high", request_id="r2")
    assert (model.status, model.owner_confirmed) == ("applied", True)
    fast = await driver.apply(PEER_SID, "fast", True, None, request_id="r3")
    assert (fast.status, fast.owner_confirmed) == ("applied", True)
    assert sent == [
        ("effort", ("medium",), {"defer_ok": False, "request_id": None}),
        ("model", ("a", "b", "high"), {"defer_ok": False}),
    ]


@pytest.mark.asyncio
async def test_an_owner_confirmed_apply_settles_without_a_local_reading(
    tmp_path,
) -> None:
    """The applier's half: with no reading at all (a peer's ``current``), an
    ``owner_confirmed`` apply is ``applied`` at once, never ``queued_next_step``."""
    driver = FakeDriver({"effort": [Outcome("applied", owner_confirmed=True)]})
    driver.reading = Current()

    async def no_reading(session_id: str) -> Current:
        return Current()

    driver.current = no_reading  # type: ignore[method-assign]
    _session(tmp_path)
    applier = _applier(tmp_path, driver, FakeClock())
    await _submit(applier, "effort", "medium", "e1", base=None)
    await _until(lambda: any(i and i["state"] == "applied" for _, _, i in applier.frames))
    states = [i["state"] for _, k, i in applier.frames if k == "effort" and i]
    assert "queued_next_step" not in states, states
    await applier.close()


def test_the_capability_is_advertised() -> None:
    from local_operator.server.features import static_feature_flags

    assert static_feature_flags()["settings_intents"] == 1


# -- applier ------------------------------------------------------------------


@pytest.mark.asyncio
async def test_model_and_effort_apply_paired_in_one_attempt(tmp_path) -> None:
    _session(tmp_path)
    driver = FakeDriver()
    driver.gate = asyncio.Event()
    clock = FakeClock()
    applier = _applier(tmp_path, driver, clock)
    await _submit(applier, "model", "anthropic/claude-x", "m1")
    await _submit(applier, "effort", "high", "e1")
    driver.gate.set()
    await _settle(applier)
    model_calls = [call for call in driver.calls if call[1] == "model"]
    assert model_calls[0][3] == "high", driver.calls
    assert not [call for call in driver.calls if call[1] == "effort"]
    assert driver.reading.model == "anthropic/claude-x" and driver.reading.effort == "high"
    # Applied slots publish, then are pruned after 60 s with a null frame.
    states = [(kind, intent and intent["state"]) for _, kind, intent in applier.frames]
    assert ("model", "applied") in states and ("effort", "applied") in states
    assert ("model", None) in states and ("effort", None) in states
    await applier.close()


@pytest.mark.asyncio
async def test_coalescing_discards_an_older_generation_in_flight(tmp_path) -> None:
    _session(tmp_path)
    driver = FakeDriver()
    driver.gate = asyncio.Event()
    applier = _applier(tmp_path, driver, FakeClock())
    await _submit(applier, "model", "a/one", "r1")
    await _until(lambda: driver.calls)
    assert driver.calls and driver.calls[0][2] == "a/one"
    # A newer pick lands while the first attempt is in flight.
    _, slot, _ = await _submit(applier, "model", "a/two", "r2", base="openai/gpt-6")
    assert slot["generation"] == 2
    driver.gate.set()
    await _settle(applier)
    assert [call[2] for call in driver.calls if call[1] == "model"] == ["a/one", "a/two"]
    finals = [
        intent for _, kind, intent in applier.frames if intent and intent["state"] == "applied"
    ]
    assert [intent["generation"] for intent in finals] == [2]
    await applier.close()


@pytest.mark.asyncio
async def test_a_selection_changed_elsewhere_supersedes_the_pick(tmp_path) -> None:
    _session(tmp_path)
    driver = FakeDriver()
    applier = _applier(tmp_path, driver, FakeClock())
    driver.reading = Current(model="openai/gpt-6")
    # Base recorded, then the TUI moves the session somewhere else before we apply.
    await applier.submit(
        SID, kind="model", value="a/mine", effort=None, request_id="r", base="openai/gpt-6"
    )
    driver.reading = Current(model="google/elsewhere")
    await _settle(applier)
    assert not driver.calls
    states = [intent and intent["state"] for _, _, intent in applier.frames]
    assert "superseded" in states and states[-1] is None
    assert (await applier.snapshot(SID)) == {}
    await applier.close()


@pytest.mark.asyncio
async def test_retry_schedule_and_budget_on_a_fake_clock(tmp_path) -> None:
    _session(tmp_path)
    busy = [Outcome("retry", "runtime_busy", "busy") for _ in range(100)]
    driver = FakeDriver({"model": busy})
    clock = FakeClock()
    applier = _applier(tmp_path, driver, clock, budget=100.0)
    await _submit(applier, "model", "a/b", "r")
    await _settle(applier)
    # 0 (immediate), then 1, 2, 4, 8, 15, 30, 30 … until the 100 s budget.
    waits = [delay for delay in clock.sleeps if delay > 0]
    assert waits[:6] == [1.0, 2.0, 4.0, 8.0, 15.0, 30.0], clock.sleeps
    assert sum(waits[:-1]) <= 100.0
    final = [intent for _, _, intent in applier.frames if intent][-1]
    assert final["state"] == "failed"
    assert final["error"]["code"] == "retry_budget_exhausted"
    assert final["error"]["last_code"] == "runtime_busy"
    assert final["error"]["retryable"] is True
    assert final["attempts"] == len(driver.calls)
    assert RETRY_SCHEDULE_S == (0.0, 1.0, 2.0, 4.0, 8.0, 15.0)
    assert [retry_delay(n) for n in range(8)] == [0.0, 1.0, 2.0, 4.0, 8.0, 15.0, 30.0, 30.0]
    await applier.close()


@pytest.mark.asyncio
async def test_budget_env_override(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("LOP_SETTINGS_INTENT_BUDGET_S", "30")
    applier = _applier(tmp_path, FakeDriver())
    assert applier.budget == 30.0
    monkeypatch.setenv("LOP_SETTINGS_INTENT_BUDGET_S", "junk")
    assert applier.budget == 600.0


@pytest.mark.asyncio
async def test_a_terminal_refusal_fails_at_once_and_a_new_post_retries(tmp_path) -> None:
    _session(tmp_path)
    driver = FakeDriver({"model": [Outcome("terminal", "model_unknown", "cannot switch")]})
    clock = FakeClock()
    applier = _applier(tmp_path, driver, clock)
    await _submit(applier, "model", "a/b", "r1")
    await _settle(applier)
    assert len(driver.calls) == 1
    slot = (await applier.snapshot(SID))[SID]["model"]
    assert slot["state"] == "failed"
    assert slot["error"] == {
        "code": "model_unknown",
        "message": "cannot switch",
        "retryable": False,
    }
    # One-click retry = a new POST with a fresh request id.
    await _submit(applier, "model", "a/b", "r2")
    await _settle(applier)
    assert len(driver.calls) == 2
    assert driver.reading.model == "a/b"
    await applier.close()


def test_classification_table() -> None:
    from fastapi import HTTPException

    from local_operator.model.configure import ModelSelectionRefused
    from local_operator.session.attached import RuntimeUnresponsiveError
    from local_operator.session.errors import RuntimeRetiring

    alive = ConnectionError("ack expired")
    alive.owner_alive = True  # type: ignore[attr-defined]
    table = [
        (RuntimeUnresponsiveError("x"), "retry", "runtime_busy"),
        (alive, "retry", "runtime_busy"),
        (ConnectionError("session is reconnecting"), "retry", "runtime_unreachable"),
        (TimeoutError(), "retry", "runtime_unreachable"),
        (RuntimeRetiring("leaving"), "retry", "runtime_retiring"),
        (HTTPException(503, {"code": "runtime_busy"}), "retry", "runtime_busy"),
        (HTTPException(404, {"code": "x"}), "terminal", "session_unknown"),
        (ModelSelectionRefused("unknown_model", "no such model"), "terminal", "model_unknown"),
        (ValueError("bad rung"), "terminal", "refused"),
    ]
    for error, status, code in table:
        outcome = classify_exception(error)
        assert (outcome.status, outcome.code) == (status, code), error


def test_slash_results_are_classified() -> None:
    from local_operator.server.utils.settings_intents import _slash_outcome

    assert _slash_outcome("model", {"kind": "notice", "style": "info"}).status == "applied"
    assert _slash_outcome("model", {"kind": "notice", "style": "error", "text": "x"}).code == (
        "model_unknown"
    )
    assert _slash_outcome("effort", {"kind": "notice", "style": "warning"}).code == (
        "effort_unsupported"
    )
    assert _slash_outcome("model", {"detail": "queued", "fields": {"queued": True}}).status == (
        "queued"
    )


@pytest.mark.asyncio
async def test_a_queued_ack_is_confirmed_from_the_journal(tmp_path) -> None:
    _session(tmp_path)
    driver = FakeDriver({"model": [Outcome("queued")]})
    # Frozen: the 60 s resend window must not elapse while the test observes
    # the queued state, or the "no resend" assertion would race the poller.
    clock = FrozenClock()
    applier = _applier(tmp_path, driver, clock)
    await _submit(applier, "model", "a/b", "r")
    await _until(
        lambda: any(
            intent and intent["state"] == "queued_next_step" for _, _, intent in applier.frames
        )
    )
    driver.reading = Current(model="a/b")  # the next step took it
    clock.now += 2  # make the next confirmation poll due
    # Not ``_settle``: with frozen time the applied slot's 60 s prune never comes.
    await _until(
        lambda: any(intent and intent["state"] == "applied" for _, _, intent in applier.frames)
    )
    assert len(driver.calls) == 1  # no resend after a queued ack
    await applier.close()


@pytest.mark.asyncio
async def test_resume_rearms_a_slot_written_by_a_previous_process(tmp_path) -> None:
    _session(tmp_path)
    first = _applier(tmp_path, FakeDriver(), FakeClock())
    first._closed = True  # the old process dies before it applies anything
    await _submit(first, "fast", True, "r")
    stored = json.loads((tmp_path / "sessions" / SID / INTENT_FILE).read_text())
    stored["slots"]["fast"]["state"] = "applying"
    stored["slots"]["fast"]["attempts"] = 9
    (tmp_path / "sessions" / SID / INTENT_FILE).write_text(json.dumps(stored))

    driver = FakeDriver()
    second = _applier(tmp_path, driver, FakeClock())
    assert await second.resume() == 1
    await _settle(second)
    assert driver.calls == [(SID, "fast", True, None)]
    applied = [intent for _, _, intent in second.frames if intent and intent["state"] == "applied"]
    assert applied and applied[0]["attempts"] == 1  # attempts reset on resume
    await second.close()


@pytest.mark.asyncio
async def test_cwd_waits_for_idle_without_a_budget_then_applies(tmp_path) -> None:
    _session(tmp_path)
    busy = [Outcome("waiting_idle", "runtime_busy", "working") for _ in range(3)]
    driver = FakeDriver({"cwd": busy})
    clock = FakeClock()
    applier = _applier(tmp_path, driver, clock, budget=1.0)
    await _submit(applier, "cwd", "/new", "r")
    await _settle(applier, limit=30)
    # 3 refusals × 5 s = 15 s, past the 1 s budget: still not failed.
    assert len(driver.calls) == 4
    assert set(delay for delay in clock.sleeps if delay > 0 and delay < 60) == {5.0}
    states = [intent["state"] for _, _, intent in applier.frames if intent]
    assert "waiting_idle" in states and "failed" not in states and states[-1] == "applied"
    await applier.close()


@pytest.mark.asyncio
async def test_idle_update_allows_waiting_intent_but_fences_its_next_attempt(tmp_path) -> None:
    _session(tmp_path)
    driver = FakeDriver({"cwd": [Outcome("waiting_idle", "runtime_busy", "working")]})
    driver.gate = asyncio.Event()
    stopping = False
    applier = _applier(tmp_path, driver, FrozenClock(), update_stopping=lambda: stopping)
    try:
        await _submit(applier, "cwd", "/new", "r")
        await _until(lambda: bool(driver.calls))
        assert applier.idle_update_busy()
        driver.gate.set()
        await _until(lambda: not applier.idle_update_busy())
        stopping = True
        applier._sessions[SID].wake.set()
        await _settle(applier)
        assert len(driver.calls) == 1
        assert applier.store.load(SID)["slots"]["cwd"]["state"] == "waiting_idle"
    finally:
        await applier.close()


@pytest.mark.asyncio
async def test_cwd_blocked_by_another_viewer_fails_after_120_s(tmp_path) -> None:
    _session(tmp_path)
    driver = FakeDriver()
    clock = FakeClock()
    applier = _applier(tmp_path, driver, clock)
    applier._closed = True  # step the worker explicitly: no real 120 s wait
    _, slot, _ = await _submit(applier, "cwd", "/new", "r")
    await applier._settle(
        SID, "cwd", slot["generation"], Outcome("exclusive", "move_exclusive", "open elsewhere")
    )
    first = (await applier.snapshot(SID))[SID]["cwd"]
    assert first["state"] == "pending"
    clock.now += 120
    await applier._settle(
        SID, "cwd", slot["generation"], Outcome("exclusive", "move_exclusive", "open elsewhere")
    )
    failed = (await applier.snapshot(SID))[SID]["cwd"]
    assert failed["state"] == "failed"
    assert failed["error"]["code"] == "move_exclusive"
    await applier.close()


@pytest.mark.asyncio
async def test_at_most_four_attempts_in_flight_machine_wide(tmp_path) -> None:
    sids = [f"{index:012x}" for index in range(10)]
    for sid in sids:
        _session(tmp_path, sid)
    driver = FakeDriver()
    driver.gate = asyncio.Event()
    applier = _applier(tmp_path, driver)
    for sid in sids:
        await applier.submit(sid, kind="fast", value=True, effort=None, request_id="r", base=False)
    await _until(lambda: driver.in_flight == 4)
    await asyncio.sleep(0.2)  # the other six are parked on the cap, not racing in
    assert driver.in_flight == 4
    driver.gate.set()
    await _until(lambda: len(driver.calls) == 10)
    assert len(driver.calls) == 10
    assert driver.peak == 4 and applier.peak_in_flight == 4
    await applier.close()


@pytest.mark.asyncio
async def test_an_external_change_between_retries_is_not_overwritten(tmp_path):
    _session(tmp_path)
    driver = FakeDriver()
    clock = FakeClock()
    applier = _applier(tmp_path, driver, clock)
    applier._closed = True
    _, slot, _ = await _submit(applier, "model", "a/mine", "r")
    await applier._settle(SID, "model", slot["generation"], Outcome("retry", "runtime_busy"))
    driver.reading = Current(model="a/external")
    clock.now += 1
    await applier._step(SID)
    assert not driver.calls
    assert (await applier.snapshot(SID))[SID]["model"]["state"] == "superseded"


@pytest.mark.asyncio
async def test_backoff_does_not_spin_on_a_later_already_due_kind(tmp_path):
    _session(tmp_path)
    clock = FakeClock()
    applier = _applier(tmp_path, FakeDriver(), clock)
    applier._closed = True
    _, model, _ = await _submit(applier, "model", "a/new", "r")
    await _submit(applier, "fast", True, "f")
    await applier._settle(SID, "model", model["generation"], Outcome("retry", "runtime_busy"))
    assert await applier._step(SID) == 1.0


@pytest.mark.asyncio
async def test_a_request_correlated_runtime_refusal_settles_a_queued_slot(tmp_path):
    _session(tmp_path)
    driver = FakeDriver()
    applier = _applier(tmp_path, driver, FakeClock())
    applier._closed = True
    _, slot, _ = await _submit(applier, "model", "a/new", "r")
    await applier._settle(SID, "model", slot["generation"], Outcome("queued"))
    driver.reading = Current(
        settings_result={
            "request_id": "r",
            "ok": False,
            "code": "model_unknown",
            "message": "refused",
        }
    )
    await applier._confirm(SID, "model", slot)
    failed = (await applier.snapshot(SID))[SID]["model"]
    assert failed["state"] == "failed"
    assert failed["error"]["code"] == "model_unknown"


@pytest.mark.asyncio
async def test_the_bridge_sends_one_paired_model_frame_with_deferred_identity():
    import contextlib
    from types import SimpleNamespace

    from local_operator.server.utils.settings_intents import BridgeDriver

    frames = []
    admissions = []

    class Client:
        async def set_model(
            self, provider, model_id, effort=None, *, defer_ok=False, request_id=None
        ):
            frames.append((provider, model_id, effort, defer_ok, request_id))
            return "queued"

    async def bound():
        pass

    remote = SimpleNamespace(
        _client=Client(), bind_runtime=bound, _require_routed_model_admission=admissions.append
    )

    class Pool:
        @contextlib.asynccontextmanager
        async def session(self, sid):
            yield SimpleNamespace(remote=remote)

    outcome = await BridgeDriver(Pool).apply(SID, "model", "a/new", "high", request_id="r")
    assert outcome.status == "queued"
    assert frames == [("a", "new", "high", True, "r")]
    assert admissions == ["a/new"]


@pytest.mark.asyncio
async def test_an_older_python_attach_client_still_gets_one_paired_frame():
    import contextlib
    from types import SimpleNamespace

    from local_operator.server.utils.settings_intents import BridgeDriver

    frames = []

    class Client:
        async def set_model(self, provider, model_id, effort=None):
            frames.append((provider, model_id, effort))
            return "changed"

    async def bound():
        pass

    class Pool:
        @contextlib.asynccontextmanager
        async def session(self, sid):
            yield SimpleNamespace(
                remote=SimpleNamespace(
                    _client=Client(),
                    bind_runtime=bound,
                    _require_routed_model_admission=lambda target: None,
                )
            )

    outcome = await BridgeDriver(Pool).apply(SID, "model", "a/new", "high", request_id="r")
    assert outcome.status == "applied"
    assert frames == [("a", "new", "high")]


@pytest.mark.asyncio
async def test_post_validation_never_uses_network_metadata_enrichment(monkeypatch):
    from local_operator.model import configure
    from local_operator.providers import shared_catalogue

    def forbidden(*args, **kwargs):
        raise AssertionError("intent admission attempted network-backed model resolution")

    monkeypatch.setattr(configure, "resolve_model_info", forbidden)
    monkeypatch.setattr(shared_catalogue, "prepare_selection_sync", forbidden)
    await desktop_settings_intents._validate_model("test/offline", None)


# -- round-1 remediation: Q1, m1-m5, n1 ----------------------------------------


@pytest.mark.asyncio
async def test_post_refuses_fast_on_for_a_target_model_without_fast_mode(api) -> None:
    """QA Q1: refused at once with the draft boundary's existing code/copy."""
    client, _, driver = api
    url = f"/v1/desktop/sessions/{SID}/settings-intents"
    # Control: the session's own model (openai/gpt-6) has a fast tier.
    supported = await client.post(url, json={"request_id": "f0", "kind": "fast", "value": True})
    assert supported.status_code == 202, supported.text
    # A model pick still in flight is the EFFECTIVE target: test/mock-model has
    # no fast tier, so fast on is refused against it, not the journal's model.
    picked = await client.post(
        url, json={"request_id": "m1", "kind": "model", "value": "test/mock-model"}
    )
    assert picked.status_code == 202, picked.text
    refused = await client.post(url, json={"request_id": "f1", "kind": "fast", "value": True})
    assert refused.status_code == 422, refused.text
    detail = refused.json()["detail"]
    assert detail["code"] == "fast_mode_unsupported"
    assert "mock-model" in detail["text"]
    # Turning fast OFF is never refused.
    off = await client.post(url, json={"request_id": "f2", "kind": "fast", "value": False})
    assert off.status_code == 202, off.text


def test_the_runtime_fast_refusal_is_terminal_not_applied() -> None:
    from local_operator.server.utils.settings_intents import _slash_outcome

    refusal = {"kind": "notice", "style": "info", "text": "fast mode: not available on test/x"}
    outcome = _slash_outcome("fast", refusal, requested=True)
    assert (outcome.status, outcome.code) == ("terminal", "fast_mode_unsupported")
    assert outcome.message == refusal["text"]  # the runtime's own sentence
    tagged = {
        "kind": "notice",
        "style": "info",
        "text": "x",
        "data": {"code": "fast_mode_unsupported"},
    }
    assert _slash_outcome("fast", tagged, requested=True).status == "terminal"
    confirmed = {"kind": "notice", "style": "info", "text": "fast mode: on for test/x"}
    assert _slash_outcome("fast", confirmed, requested=True).status == "applied"
    assert (
        _slash_outcome("fast", {"style": "info", "text": "fast mode: off"}, requested=False).status
        == "applied"
    )


def _bridge(client: Any, *, admission: Any = None, root: Path | None = None, raises: Any = None):
    import contextlib
    from types import SimpleNamespace

    from local_operator.server.utils.settings_intents import BridgeDriver

    async def bound():
        pass

    class Pool:
        def __init__(self) -> None:
            self.root = root

        @contextlib.asynccontextmanager
        async def session(self, sid):
            if raises is not None:
                raise raises
            yield SimpleNamespace(
                remote=SimpleNamespace(
                    _client=client,
                    bind_runtime=bound,
                    _require_routed_model_admission=admission or (lambda target: None),
                    route_shared_slash=None,
                )
            )

    return BridgeDriver(Pool)


@pytest.mark.asyncio
async def test_a_race_into_a_non_fast_model_fails_fast_promptly(tmp_path) -> None:
    """QA Q1 race: fast passed POST, a model switch landed first; the owner's
    ``info`` refusal must fail the slot at once, never ``queued_next_step``."""

    class Client:
        async def slash_result(self, name, args, *, defer_ok=False, request_id=None):
            return {"kind": "notice", "style": "info", "text": "fast mode: not available on t/m"}

    bridge = _bridge(Client())
    outcome = await bridge.apply(SID, "fast", True, None, request_id="r")
    assert (outcome.status, outcome.code) == ("terminal", "fast_mode_unsupported")

    _session(tmp_path)
    driver = FakeDriver({"fast": [outcome]})
    applier = _applier(tmp_path, driver, FakeClock())
    await _submit(applier, "fast", True, "f")
    await _until(lambda: any(i and i["state"] == "failed" for _, _, i in applier.frames))
    states = [i["state"] for _, k, i in applier.frames if k == "fast" and i]
    assert "queued_next_step" not in states, states
    failed = (await applier.snapshot(SID))[SID]["fast"]
    assert failed["error"] == {
        "code": "fast_mode_unsupported",
        "message": "fast mode: not available on t/m",
        "retryable": False,
    }
    assert failed["attempts"] == 1
    await applier.close()


@pytest.mark.asyncio
async def test_a_local_unsynchronized_error_retries_but_an_owner_error_is_terminal() -> None:
    """Review m1."""

    class Client:
        async def set_model(self, provider, model_id, effort=None):
            raise RuntimeError("owner says no")

    def unsynced(target):
        raise RuntimeError("frontend state has not synchronized")

    local = await _bridge(Client(), admission=unsynced).apply(
        SID, "model", "a/b", None, request_id="r"
    )
    assert (local.status, local.code) == ("retry", "runtime_busy")
    owner = await _bridge(Client()).apply(SID, "model", "a/b", None, request_id="r")
    assert (owner.status, owner.code, owner.message) == ("terminal", "refused", "owner says no")


@pytest.mark.asyncio
async def test_a_deleted_session_fails_at_once_instead_of_retrying(tmp_path) -> None:
    """Review m4: ``pool.session`` raises KeyError for a session removed after POST."""
    gone = await _bridge(None, root=tmp_path, raises=KeyError("Unknown session")).apply(
        SID, "model", "a/b", None, request_id="r"
    )
    assert (gone.status, gone.code) == ("terminal", "session_unknown")
    assert gone.message
    _session(tmp_path)  # the directory exists: an unrelated KeyError stays transient
    live = await _bridge(None, root=tmp_path, raises=KeyError("x")).apply(
        SID, "model", "a/b", None, request_id="r"
    )
    assert live.status == "retry"


@pytest.mark.asyncio
async def test_a_newer_model_with_effort_beats_an_older_effort_pick(tmp_path) -> None:
    """Review m2: cross-kind last-wins. The older effort slot is dropped."""
    _session(tmp_path)
    driver = FakeDriver()
    driver.gate = asyncio.Event()
    applier = _applier(tmp_path, driver, FakeClock())
    await _submit(applier, "model", "a/one", "m1")
    await _until(lambda: driver.calls)
    await _submit(applier, "effort", "high", "e2")
    await _submit(applier, "model", "a/two", "m3", effort="low")
    assert "effort" not in (await applier.snapshot(SID))[SID]
    assert (SID, "effort", None) in applier.frames
    driver.gate.set()
    await _settle(applier)
    assert driver.reading.model == "a/two" and driver.reading.effort == "low", driver.calls
    assert not [call for call in driver.calls if call[1] == "effort"]
    await applier.close()


@pytest.mark.asyncio
async def test_replaying_a_replaced_request_id_never_reapplies_it(api, tmp_path) -> None:
    """Review m3: 409 ``generation_moved``; the newer pick stays."""
    client, _, _ = api
    url = f"/v1/desktop/sessions/{SID}/settings-intents"
    first = {"request_id": "r1", "kind": "model", "value": "a/one"}
    assert (await client.post(url, json=first)).status_code == 202
    newer = await client.post(url, json={"request_id": "r2", "kind": "model", "value": "a/two"})
    assert newer.status_code == 202
    replay = await client.post(url, json=first)
    assert replay.status_code == 409, replay.text
    assert replay.json()["detail"]["code"] == "generation_moved"
    slot = (await client.get("/v1/desktop/settings-intents")).json()["result"]["intents"][SID]
    assert slot["model"]["request_id"] == "r2" and slot["model"]["generation"] == 2
    # The record lives as long as the slots: with every slot gone the store
    # returns to {schema, generation, slots} and keeps no request history.
    gen = slot["model"]["generation"]
    assert (await client.delete(f"{url}/model", params={"generation": gen})).status_code == 204
    stored = json.loads((tmp_path / "sessions" / SID / INTENT_FILE).read_text())
    assert stored == {"schema": 1, "generation": 2, "slots": {}}


@pytest.mark.asyncio
async def test_a_clamped_paired_level_confirms_the_model_and_leaves_effort_to_its_owner(
    tmp_path,
) -> None:
    """Review m5: the owner clamps onto the new ladder; never poll 600 s for it."""

    class ClampingDriver(FakeDriver):
        async def apply(self, session_id, kind, value, effort, *, request_id):
            outcome = await super().apply(session_id, kind, value, effort, request_id=request_id)
            if kind == "model" and effort == "xhigh":
                self.reading = Current(**{**self.reading.__dict__, "effort": "high"})
            return outcome

    _session(tmp_path)
    driver = ClampingDriver({"effort": [Outcome("terminal", "effort_unsupported", "no xhigh")]})
    driver.gate = asyncio.Event()
    applier = _applier(tmp_path, driver, FakeClock())
    await _submit(applier, "model", "a/new", "m")
    await _submit(applier, "effort", "xhigh", "e")
    driver.gate.set()
    await _until(
        lambda: any(k == "effort" and i and i["state"] == "failed" for _, k, i in applier.frames)
    )
    model_states = [i["state"] for _, k, i in applier.frames if k == "model" and i]
    assert "applied" in model_states and "queued_next_step" not in model_states, model_states
    effort_states = [i["state"] for _, k, i in applier.frames if k == "effort" and i]
    assert "applied" not in effort_states, effort_states
    assert [c[1] for c in driver.calls] == ["model", "effort"]
    await applier.close()


@pytest.mark.asyncio
async def test_a_model_slot_with_its_own_clamped_level_is_applied(tmp_path) -> None:
    """Review m5, the queued path: confirmed once the model moved off ``base``."""
    _session(tmp_path)
    driver = FakeDriver()
    applier = _applier(tmp_path, driver, FakeClock())
    applier._closed = True
    _, slot, _ = await _submit(applier, "model", "a/new", "r", effort="xhigh")
    await applier._settle(SID, "model", slot["generation"], Outcome("queued"))
    driver.reading = Current(model="a/new", effort="high", fast=False, cwd="/old")
    await applier._confirm(SID, "model", (await applier.snapshot(SID))[SID]["model"])
    assert (await applier.snapshot(SID))[SID]["model"]["state"] == "applied"
    # Same model as base: the old row proves nothing, the exact level is required.
    driver.reading = Current(model="a/new", effort="medium", fast=False, cwd="/old")
    _, same, _ = await _submit(applier, "model", "a/new", "r2", effort="xhigh", base="a/new")
    await applier._settle(SID, "model", same["generation"], Outcome("queued"))
    await applier._confirm(SID, "model", (await applier.snapshot(SID))[SID]["model"])
    assert (await applier.snapshot(SID))[SID]["model"]["state"] == "queued_next_step"


@pytest.mark.asyncio
async def test_private_bookkeeping_never_reaches_clients(api, tmp_path) -> None:
    """Review n1: ``_predecessors``/``_paired_generation`` stay in the file."""
    client, app, _ = api
    url = f"/v1/desktop/sessions/{SID}/settings-intents"
    for rid, value in (("a", "a/one"), ("b", "a/two"), ("c", "a/one"), ("d", "a/two")):
        response = await client.post(url, json={"request_id": rid, "kind": "model", "value": value})
        assert response.status_code == 202
        assert not [k for k in response.json()["result"]["intent"] if k.startswith("_")]
    stored = json.loads((tmp_path / "sessions" / SID / INTENT_FILE).read_text())
    # Deduplicated: four alternating picks keep one entry per distinct value.
    assert sorted(map(str, stored["slots"]["model"]["_predecessors"])) == sorted(
        ["a/one", "a/two", "openai/gpt-6"]
    )
    listed = (await client.get("/v1/desktop/settings-intents")).json()["result"]["intents"]
    assert not [k for k in listed[SID]["model"] if k.startswith("_")]
    frames = app.state.settings_applier.frames
    assert frames and not [k for _, _, i in frames if i for k in i if k.startswith("_")]


# -- PR #5048 round 1, MAJOR-1: the router's Auto through the desktop validators --

_RADIENT_AUTO_ROW = ("minimal", "low", "medium", "high", "xhigh", "max")  # listing 2026-12-09


def _cached_radient_auto_row(monkeypatch) -> None:
    """A cached Radient listing whose ``auto`` row states depths but no sentinel,
    exactly the shape the live listing published when Auto became unpickable."""
    from types import SimpleNamespace

    from local_operator.model import discovery

    row = SimpleNamespace(id="auto", reasoning_efforts=list(_RADIENT_AUTO_ROW))

    def cached(provider, **_kwargs):
        return ([row] if provider == "radient" else []), None

    monkeypatch.setattr(discovery, "cached_available_models", cached)
    monkeypatch.setattr(discovery, "offered_model_ids", lambda provider: None)


@pytest.mark.asyncio
async def test_validate_model_accepts_auto_on_radient_auto_over_a_cached_row(monkeypatch):
    _cached_radient_auto_row(monkeypatch)
    # Accepted: the sentinel is re-prefixed onto the cached row's ladder.
    await desktop_settings_intents._validate_model("radient/auto", "auto")
    await desktop_settings_intents._validate_model("radient/auto", "max")
    # A word on no ladder is still refused.
    from fastapi import HTTPException

    with pytest.raises(HTTPException) as refused:
        await desktop_settings_intents._validate_model("radient/auto", "turbo")
    assert refused.value.status_code == 422


@pytest.mark.asyncio
async def test_local_pick_does_not_queue_behind_default_executor(tmp_path, monkeypatch) -> None:
    """Probe submissions, not elapsed time: even one default hop can stall the POST."""
    from local_operator.config import ConfigManager
    from local_operator.server.utils.executors import ServerExecutors

    _session(tmp_path)
    _cached_radient_auto_row(monkeypatch)
    app = FastAPI()
    app.state.config_manager = ConfigManager(tmp_path)
    app.include_router(desktop_settings_intents.router)
    lanes = app.state.executors = ServerExecutors(interactive_workers=1, snapshot_workers=1)
    applier = desktop_settings_intents.ensure_applier(app)
    driver = FakeDriver()
    driver.gate = asyncio.Event()
    monkeypatch.setattr(applier.driver, "apply", driver.apply)
    loop = asyncio.get_running_loop()
    dispatch = loop.run_in_executor
    submitted = []

    def observe(executor, fn, *args):
        submitted.append(executor)
        return dispatch(executor, fn, *args)

    try:
        async with AsyncClient(
            transport=ASGITransport(app=app),
            base_url="http://localhost",
            headers={"Authorization": f"Bearer {TOKEN}"},
        ) as client:
            monkeypatch.setattr(loop, "run_in_executor", observe)
            path = f"/v1/desktop/sessions/{SID}/settings-intents"
            body = {"request_id": "r1", "kind": "model", "value": "radient/auto"}
            answer = await client.post(path, json=body)
            assert answer.status_code == 202, answer.text
            assert (await client.post(path, json=body)).status_code == 200
            assert set(submitted) == {lanes.interactive, lanes.snapshot}
    finally:
        driver.gate.set()
        await applier.close()
        await app.state.desktop_sessions.close()
        lanes.shutdown()


@pytest.mark.asyncio
async def test_a_pick_does_no_disk_work_on_the_event_loop(api, monkeypatch) -> None:
    """The door's checks, the durable record and the warm probe all leave the loop."""
    from tests.unit.server.loop_probe import LoopProbe

    client, app, driver = api
    applier = app.state.settings_applier
    probe = LoopProbe()
    for name in ("local", "load", "save"):
        monkeypatch.setattr(applier.store, name, probe.wrap(name, getattr(applier.store, name)))
    monkeypatch.setattr(
        driver, "is_warm", probe.wrap("is_warm", lambda _sid, _kind: True), raising=False
    )
    answer = await client.post(
        f"/v1/desktop/sessions/{SID}/settings-intents",
        json={"request_id": "r1", "kind": "model", "value": "a/one"},
    )
    assert answer.status_code == 202, answer.text
    await _until(lambda: "is_warm" in probe.names(), limit=30)
    assert {"local", "load", "save"} <= probe.names()
    assert probe.blocked == []


@pytest.mark.asyncio
async def test_a_pick_is_durable_before_its_202_and_racing_picks_keep_order(
    tmp_path, monkeypatch
) -> None:
    from local_operator.server.utils import settings_intents

    _session(tmp_path)
    driver = FakeDriver()
    driver.gate = asyncio.Event()
    applier = _applier(tmp_path, driver, FakeClock())
    synced: list[int] = []
    real_fsync = os.fsync
    monkeypatch.setattr(
        settings_intents.os, "fsync", lambda fd: (synced.append(fd), real_fsync(fd))[1]
    )
    try:
        created, slot, _ = await _submit(applier, "model", "a/zero", "r0")
        assert created and slot["generation"] == 1
        assert synced, "submit answered before the record reached the disk"
        picks = await asyncio.gather(
            *(_submit(applier, "model", f"a/m{n}", f"p{n}") for n in range(8))
        )
        assert sorted(slot["generation"] for _, slot, _ in picks) == list(range(2, 10))
        newest = max(picks, key=lambda pick: pick[1]["generation"])[1]
        stored = applier.store.load(SID)
        assert stored["slots"]["model"]["request_id"] == newest["request_id"]
        assert set(stored["seen"]) == {"r0", *(f"p{n}" for n in range(8))}
        replayed, _, _ = await _submit(applier, "model", "x/y", newest["request_id"])
        assert replayed is False
    finally:
        driver.gate.set()
        await applier.close()


@pytest.mark.asyncio
async def test_a_cancelled_pick_cannot_land_over_a_newer_one(tmp_path, monkeypatch) -> None:
    """The write runs in a thread, which goes on after its request is cancelled."""
    _session(tmp_path)
    driver = FakeDriver()
    driver.gate = asyncio.Event()
    applier = _applier(tmp_path, driver, FakeClock())
    writing, release, written = threading.Event(), threading.Event(), threading.Event()
    save = applier.store.save

    def held_save(session_id: str, document: Any, **kwargs: Any) -> None:
        if writing.is_set():
            return save(session_id, document, **kwargs)
        writing.set()
        assert release.wait(30)
        save(session_id, document, **kwargs)
        written.set()

    monkeypatch.setattr(applier.store, "save", held_save)
    try:
        older = asyncio.create_task(_submit(applier, "model", "a/old", "old"))
        assert await asyncio.to_thread(writing.wait, 30)
        older.cancel()
        with pytest.raises(asyncio.CancelledError):
            await older
        newer = asyncio.create_task(_submit(applier, "model", "a/new", "new"))
        # Long enough for an unguarded newer pick to be accepted out of order.
        await asyncio.wait({newer}, timeout=1)
        release.set()
        created, slot, _ = await asyncio.wait_for(newer, 30)
        assert await asyncio.to_thread(written.wait, 30)
        assert created and slot["generation"] == 2
        stored = applier.store.load(SID)
        assert stored["slots"]["model"]["request_id"] == "new"
        assert set(stored["seen"]) == {"old", "new"}
        # The abandoned pick was recorded, so it was announced too, and first.
        assert [f[2]["value"] for f in applier.frames if f[2]][:2] == ["a/old", "a/new"]
    finally:
        release.set()
        driver.gate.set()
        await applier.close()
