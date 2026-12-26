"""The push worker: the cursors, the gates, the queue and the two keys.

Push/ack-sync S5 of ADR 0006. The exit criteria this file is written against are
the slice row's own: an ``unseen`` + ``notify`` + no-presence completion emits
exactly once; a suppressed one is deferred and then emitted (or terminated by an
ack) and never dropped silently; a restart neither re-pushes the backlog nor
drops what landed while down; a catch-up above the burst limit emits ONE digest;
a cloud 5xx neither stalls a turn nor grows unbounded; and ``deliveries`` is
untouched before and after.

The store is REAL (a real ``attention.db`` under a tmp root), the clock is
injected, and the control plane is a recorder — which is the whole point of the
transport seam: the design is exercised with no cloud in existence.
"""

from __future__ import annotations

import asyncio
import json
import logging
import sqlite3
import time
import uuid
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import pytest
from starlette.testclient import TestClient

from local_operator.mobile import daemon as daemon_module
from local_operator.mobile import push_devices
from local_operator.mobile import push_worker as worker_module
from local_operator.mobile.daemon import MobileDaemon, build_app
from local_operator.mobile.push_payload import (
    ALERT_BODY_FIELD,
    ALERT_FIELD,
    ALERT_TITLE_FIELD,
    SOUND_FIELD,
    TYPE_DIGEST,
    attention_emit_key,
    completion_emit_key,
    digest_emit_key,
)
from local_operator.mobile.push_worker import (
    EMIT_RETRY_ATTEMPTS,
    EMIT_RETRY_INTERVAL_S,
    PRESENCE_RECHECK_S,
    PUSH_WORKER_STATE_NAME,
    EmitAccepted,
    EmitRefused,
    PushWorker,
    state_path,
)
from local_operator.paths import config_dir
from local_operator.session.attention import AttentionStore, provisional_anchor
from local_operator.tui.notify import APP_NAME, BODIES

COMPUTER = "computer-handle"

#: The two synthetic devices the harness hands the worker (§2.3 gate 4). Two of
#: them because the attention emit's exclusion needs a device that ACTED and a
#: device that is still waiting to be told.
DEVICE_A = "device-a"
DEVICE_B = "device-b"

#: The daemon's scan cadence, for the passes a test counts rather than waits for
#: (``daemon.SCAN_INTERVAL_S``, spelled here so this file's arithmetic does not
#: import the loop's own constant).
TICK_S = 2.0

#: The ADR's retired 5-minute presence window (§2.3 decision 2, amended
#: 2026-11-15: phone <= desktop). Kept here only so the tests can prove that
#: crossing it no longer releases anything while the desktop is attended.
RETIRED_DEFERRAL_WINDOW_S = 5 * 60


@pytest.fixture(autouse=True)
def _desktop_notifications_on(monkeypatch: pytest.MonkeyPatch) -> None:
    """Clear the suite's notification kill switch for THIS module's worker.

    The worker now asks the desktop banner's own ``notifications_enabled()``
    before pushing (gating parity), and ``tests/conftest.py`` sets
    ``LOCAL_OPERATOR_NO_NOTIFICATIONS`` for every test — so with the switch on,
    every push here would be refused by the parity gate and the module would
    test nothing. The opt-in is safe: the worker's transport is the in-memory
    ``ControlPlane`` and nothing in this module posts a desktop banner;
    ``monkeypatch`` restores the switch after each test. The switch's own refusal
    is pinned by ``test_the_notification_kill_switch_refuses_the_push``.
    """
    monkeypatch.delenv("LOCAL_OPERATOR_NO_NOTIFICATIONS", raising=False)


class Clock:
    """A hand-driven clock, because every bound here is a duration."""

    def __init__(self, at: float = 1000.0) -> None:
        self.at = at

    def __call__(self) -> float:
        return self.at

    def advance(self, seconds: float) -> None:
        self.at += seconds


class ControlPlane:
    """The stub control plane: records every emit, answers what the test says.

    ``verdicts`` is consumed one per call; the last one repeats. The default is
    the ADR's accept, ``202 {emit_id, accepted_at}``.
    """

    def __init__(self, *, verdicts: Sequence[EmitAccepted | EmitRefused] | None = None) -> None:
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self._verdicts: list[EmitAccepted | EmitRefused] = list(verdicts or [])

    def __call__(
        self, body: Mapping[str, Any], *, idempotency_key: str
    ) -> EmitAccepted | EmitRefused:
        self.calls.append((idempotency_key, dict(body)))
        if self._verdicts:
            verdict = self._verdicts.pop(0) if len(self._verdicts) > 1 else self._verdicts[0]
        else:
            verdict = EmitAccepted(emit_id=uuid.uuid4().hex, accepted_at=1)
        assert isinstance(verdict, (EmitAccepted, EmitRefused))
        return verdict

    @property
    def keys(self) -> list[str]:
        return [key for key, _body in self.calls]


class Presence:
    """The gate's input, so a test can sit the user at the computer."""

    def __init__(self, attended: bool = False) -> None:
        self.attended = attended

    def __call__(self) -> bool:
        return self.attended


class Devices:
    """§2.3 gate 4, and §3.2's exclusion: the devices this machine may deliver
    to, BY ID.

    An id list rather than a yes/no, because S6 has two questions for the one
    read: is there a device at all, and — once a nudge has named the one that
    acked — is there one LEFT to correct. Two ids by default, so a test can watch
    one of them act and the other be told.
    """

    def __init__(self, live: bool = True) -> None:
        self.ids: list[str] = [DEVICE_A, DEVICE_B] if live else []

    def __call__(self) -> list[str]:
        return list(self.ids)


class Harness:
    """A worker over a real store, with every input the tests need to steer."""

    def __init__(
        self,
        root: Path,
        *,
        attended: bool = False,
        live: bool = True,
        arm: bool = True,
        verdicts: Sequence[EmitAccepted | EmitRefused] | None = None,
    ) -> None:
        self.root = root
        (root / "sessions").mkdir(parents=True, exist_ok=True)
        self.store = AttentionStore(root / "attention.db")
        self.plane = ControlPlane(verdicts=verdicts)
        self.clock = Clock()
        self.presence = Presence(attended)
        #: The session an attended desktop window shows ("" = none); the
        #: worker's rung-1 input, read through ``attending`` below.
        self.viewing = ""
        self.devices = Devices(live)
        #: ADR 0009's completion scope for the harness's injected devices.
        #: ``all`` keeps these tests on the ADR 0008 behaviour they pin (every
        #: completion a candidate, under the desk hold); the origin-routing
        #: tests set ``phone``, the shipped default.
        self.scope: str | None = "all"
        #: Switches applied over every resolved row (origin-routing tests).
        self.overrides: dict[str, Any] = {}
        self.worker = self.build()
        if arm:
            # CONSTRUCTING THE HARNESS IS ENABLEMENT. Push is on from here, so
            # the baseline is taken now and a test's ``publish`` lands in an
            # armed worker; the pre-enablement test turns it off and arms by
            # hand, which is the only difference between the two cases.
            self.arm()

    def arm(self) -> None:
        """The enabling pass: the first tick, which takes the baseline."""
        assert self.worker.tick() == []

    def build(self) -> PushWorker:
        """A worker for this root — a new instance IS a daemon restart."""
        return PushWorker(
            store=self.store,
            transport=self.plane,
            config_dir=self.root,
            computer=COMPUTER,
            clock=self.clock,
            presence=self.presence,
            live_devices=self.devices,
            attending=self.attending,
            preferences=self.preferences,
        )

    def preferences(self) -> dict[str, dict[str, Any]]:
        """The registry's rows, over the harness scope for injected devices.

        The injected devices hold no registry row, so they resolve to the
        absent-defaults; a device a test registered for real keeps its stored
        switches. ``completions_scope`` is then pinned to ``self.scope`` on every
        row (``None`` keeps what is stored), because these tests pin the
        preference switches and the desk hold, not origin routing.
        """
        resolved = {device: dict(push_devices.PREFERENCE_DEFAULTS) for device in self.devices()}
        try:
            resolved.update(push_devices.device_preferences(self.root))
        except (push_devices.PushRegistryCorrupt, OSError):
            pass
        if self.scope is not None:
            for switches in resolved.values():
                switches["completions_scope"] = self.scope
        for switches in resolved.values():
            switches.update(self.overrides)
        return resolved

    def attending(self, session_id: str) -> bool:
        """``DesktopPresence.attending``'s shape over the harness's inputs."""
        return self.presence.attended and bool(session_id) and self.viewing == session_id

    def restart(self) -> PushWorker:
        """Replace the worker with a fresh one over the same durable state."""
        self.worker = self.build()
        return self.worker

    def cursor(self) -> dict[str, Any]:
        import json

        return json.loads(state_path(self.root).read_text())

    def nudge(self, device_id: str, conversation: str, acknowledged: int) -> None:
        """The ``/seen`` route's S6 half: this device acked, and the worker is told.

        Nothing else happens here on purpose — the receipt is the route's own
        write (the tests call ``store.acknowledge`` for it) and the worker's next
        pass reads the store to see the move. ``acknowledged`` is the watermark
        that receipt moved the conversation to, which is what the route hands
        over and what the pass matches a hint against.
        """
        self.worker.note_ack(
            device_id=device_id, conversation=conversation, acknowledged=acknowledged
        )

    def route_ack(
        self, conversation: str, token: str, *, device_id: str | None = None
    ) -> dict[str, Any]:
        """The ``/seen`` route's two steps, in the route's own order and shapes.

        The receipt first, then — only when a device acted — the nudge carrying
        ``state()["revision"][1]``, the acknowledged value that receipt moved the
        conversation to. A desk ack is ``device_id=None`` and nudges nobody.
        """
        state = self.store.acknowledge(conversation, token)
        if device_id is not None:
            self.nudge(device_id, conversation, state["revision"][1])
        return state

    def receipts(self) -> list[tuple[Any, ...]]:
        """The ``receipts`` table, read raw: the read highwater from outside."""
        return self._table("receipts")

    def deliveries(self) -> list[tuple[Any, ...]]:
        """The ``deliveries`` table, read raw: what the worker must never touch."""
        return self._table("deliveries")

    def _table(self, table: str) -> list[tuple[Any, ...]]:
        connection = sqlite3.connect(self.root / "attention.db")
        try:
            return sorted(connection.execute(f"SELECT * FROM {table}").fetchall())
        finally:
            connection.close()

    def publish(
        self,
        session_id: str,
        *,
        kind: str = "complete",
        notify: bool = True,
        token: str | None = None,
        anchor: str | None = None,
        origin: str = "",
        needs_user: bool = False,
    ) -> str:
        token = token or str(uuid.uuid4())
        self.store.publish(
            f"session/{session_id}",
            token,
            anchor or f"entry-{token[:8]}",
            kind,
            notify=notify,
            origin=origin,
            needs_user=needs_user,
        )
        return token


@pytest.fixture()
def harness(tmp_path: Path) -> Harness:
    return Harness(tmp_path)


def _types(calls: Sequence[tuple[str, dict[str, Any]]]) -> list[str]:
    return [str(body["type"]) for _key, body in calls]


# -- the eligibility gate and the cursor --------------------------------------


def test_a_completion_emits_exactly_once_with_the_content_key(harness: Harness) -> None:
    """The first exit criterion, and the §3.4 key recipe on the real body."""
    token = harness.publish("alpha")
    records = harness.worker.tick()

    assert len(records) == 1
    assert records[0].accepted is True
    assert records[0].status == 202
    assert len(harness.plane.calls) == 1
    key, body = harness.plane.calls[0]
    anchor = str(harness.store.state("session/alpha")["anchor_id"])
    assert key == completion_emit_key(token, anchor, "complete")
    assert completion_emit_key(token, anchor, "complete") != completion_emit_key(
        token, anchor, "interrupted"
    ), "a heal must mint a different key"
    assert body["type"] == "completion"
    assert body["v"] == 1
    assert body["completion_token"] == token
    assert body["kind"] == "complete"
    assert body["computer"] == COMPUTER
    # The handle, never the session id.
    assert body["conversation"] != "alpha"
    assert len(str(body["conversation"])) == 22

    # The cursor moved to the position the accept covered...
    assert harness.cursor()["publication_cursor"] == 1
    # ...so the next tick has nothing to do.
    assert harness.worker.tick() == []
    assert len(harness.plane.calls) == 1


def test_nothing_published_before_enablement_is_ever_pushed(tmp_path: Path) -> None:
    """The baseline. ``unseen`` is a LEVEL, so a worker with no baseline would
    push this machine's whole history on its first tick."""
    harness = Harness(tmp_path, arm=False)
    harness.publish("old-one")
    harness.publish("old-two")

    harness.arm()
    assert harness.plane.calls == []
    assert harness.cursor()["publication_cursor"] == 2

    harness.publish("new-one")
    assert len(harness.worker.tick()) == 1
    assert harness.plane.calls[0][1]["count"] == 3


def test_a_completion_that_is_not_notify_resolves_without_an_emit(harness: Harness) -> None:
    """Gate 2. The row is passed over — not deferred, because no push describes
    it — and the cursor must not sit behind it forever."""
    harness.publish("quiet", notify=False)

    assert harness.worker.tick() == []
    assert harness.plane.calls == []
    assert harness.cursor()["publication_cursor"] == 1


def test_a_completion_already_read_elsewhere_resolves_without_an_emit(harness: Harness) -> None:
    """Gate 1, and the reason §2.3 checks ``unseen`` at send time.

    The ack is not silent, and must not be: it is also the attention emit's
    trigger (§2.1's third read), so the phone's badge gets corrected. What it
    must not produce is a completion push for something already read.
    """
    token = harness.publish("read-already")
    harness.store.acknowledge("session/read-already", token)

    records = harness.worker.tick()
    assert "completion" not in _types(harness.plane.calls)
    assert [record.kind for record in records] == ["attention"]
    assert harness.cursor()["publication_cursor"] == 1


def test_a_computer_with_no_live_device_emits_nothing(harness: Harness) -> None:
    """Gate 4 is a SKIP, not a deferral: there is no device the event could
    reach, and holding the cursor for a device that may never pair would both
    block the position and push a backlog the ADR forbids."""
    harness.devices.ids = []
    harness.publish("nobody-to-tell")

    assert harness.worker.tick() == []
    assert harness.plane.calls == []
    assert harness.cursor()["publication_cursor"] == 1


# -- the presence deferral ----------------------------------------------------


def test_presence_defers_then_emits_when_the_presence_goes_away(harness: Harness) -> None:
    """§2.3 decision 2: a suppressed push is DEFERRED, never dropped silently."""
    harness.presence.attended = True
    harness.publish("suppressed")

    assert harness.worker.tick() == []
    assert harness.plane.calls == []
    # Nothing has moved: the position is still ahead of the cursor, which is
    # what makes a restart re-consider the item.
    assert harness.cursor()["publication_cursor"] == 0

    harness.clock.advance(PRESENCE_RECHECK_S - 1)
    assert harness.worker.tick() == []

    harness.clock.advance(1)
    harness.presence.attended = False
    assert len(harness.worker.tick()) == 1
    assert _types(harness.plane.calls) == ["completion"]
    assert harness.cursor()["publication_cursor"] == 1


def test_an_ack_terminates_the_deferral_without_an_emit(harness: Harness) -> None:
    """§2.3: reading the conversation in the app is exactly what makes
    ``unseen`` false, so the deferral ends and the completion is never sent."""
    harness.presence.attended = True
    token = harness.publish("read-in-the-app")
    assert harness.worker.tick() == []

    harness.store.acknowledge("session/read-in-the-app", token)
    harness.clock.advance(PRESENCE_RECHECK_S)

    # The ack is not silent — it is the attention emit's own trigger — but no
    # completion push for a completion the user has already read.
    records = harness.worker.tick()
    assert [record.kind for record in records] == ["attention"]
    assert _types(harness.plane.calls) == ["attention"]
    assert harness.cursor()["publication_cursor"] == 1


def test_an_attended_desktop_holds_the_push_past_the_old_window(harness: Harness) -> None:
    """Phone <= desktop (operator, 2026-11-15, TestFlight 1067: "I feel like I'm
    still seeing more notifications on mobile than I see pop up on desktop").

    The REPRODUCTION of the leak: the old 5-minute bound released a deferred
    completion while the desktop was STILL attended — the desktop had decided
    not to banner it, and the phone banner'd it anyway. No time-based expiry
    now: hours of attendance emit nothing, and the lapse is what releases it.
    """
    harness.presence.attended = True
    harness.publish("still-attended")
    assert harness.worker.tick() == []

    for _ in range(4):
        harness.clock.advance(RETIRED_DEFERRAL_WINDOW_S)
        assert harness.worker.tick() == [], "attendance alone must never time out"
    harness.clock.advance(2 * 60 * 60)
    assert harness.worker.tick() == []
    assert harness.plane.calls == []
    assert harness.cursor()["publication_cursor"] == 0, "still owed, not dropped"

    harness.presence.attended = False
    assert len(harness.worker.tick()) == 1, "the presence lapse releases it"
    assert _types(harness.plane.calls) == ["completion"]


def test_a_completion_read_while_attended_never_pushes(harness: Harness) -> None:
    """Read in the app while attended, then the user leaves: nothing is owed."""
    harness.presence.attended = True
    token = harness.publish("read-then-left")
    assert harness.worker.tick() == []
    harness.clock.advance(RETIRED_DEFERRAL_WINDOW_S + 1)
    assert harness.worker.tick() == []

    harness.store.acknowledge("session/read-then-left", token)
    harness.presence.attended = False
    harness.clock.advance(PRESENCE_RECHECK_S)
    harness.worker.tick()
    harness.clock.advance(RETIRED_DEFERRAL_WINDOW_S)
    harness.worker.tick()

    assert "completion" not in _types(harness.plane.calls)
    assert "digest" not in _types(harness.plane.calls)


def test_a_completion_the_desktop_announced_is_resolved_not_deferred(harness: Harness) -> None:
    """Attended desktop on ANOTHER session: ``desktop_feed._focus_policy_for``
    answers ``"always"`` (the desktop banners it), and that banner claims the
    token in ``deliveries``. The user at the desk has been told; the phone must
    not repeat it when they walk away."""
    harness.presence.attended = True
    token = harness.publish("bannered-on-desk")
    assert harness.worker.tick() == []

    # The desktop's own claim path (``claim_notification`` -> ``claim_delivery``).
    assert harness.store.claim_delivery("session/bannered-on-desk", token, "desktop")
    harness.clock.advance(TICK_S)
    harness.worker.tick()
    harness.presence.attended = False
    harness.clock.advance(TICK_S)
    harness.worker.tick()

    assert harness.plane.calls == []
    assert harness.cursor()["publication_cursor"] == 1, "resolved: the cursor moves past it"


def test_staggered_deferrals_release_as_one_digest(harness: Harness) -> None:
    """RC2: deferral must not defeat coalescing. Five completions deferred at
    different moments go out as ONE digest when the presence lapses — the old
    per-item window expired them one by one, five banners, while attended."""
    harness.presence.attended = True
    for index in range(5):
        harness.publish(f"staggered-{index}")
        assert harness.worker.tick() == []
        harness.clock.advance(60)
    harness.clock.advance(RETIRED_DEFERRAL_WINDOW_S)
    assert harness.worker.tick() == [], "nothing leaves while attended"

    harness.presence.attended = False
    records = harness.worker.tick()
    assert [record.kind for record in records] == ["digest"]
    assert harness.plane.calls[0][1]["count"] == 5


def test_the_attended_session_itself_never_pushes_even_after_the_lapse(
    harness: Harness,
) -> None:
    """RC1, rung 1: the desktop is SHOWING this conversation to someone looking
    at it. ``desktop_feed._focus_policy_for`` raises nothing for that
    (``if presence.attending(session_id): return None``), so the phone raises
    nothing — not now, and not when the user later walks away."""
    harness.presence.attended = True
    harness.viewing = "on-screen"
    harness.publish("on-screen")
    assert harness.worker.tick() == []
    assert harness.cursor()["publication_cursor"] == 1, "resolved, not held"

    harness.viewing = ""
    harness.presence.attended = False
    harness.clock.advance(TICK_S)
    assert harness.worker.tick() == []
    assert harness.plane.calls == []


def test_another_session_unannounced_by_the_desktop_waits_for_the_lapse(
    harness: Harness,
) -> None:
    """Attended on a DIFFERENT session and the desktop raised nothing (no
    claim): the item is neither dropped nor pushed while attended, and the lapse
    releases it while it is still unseen."""
    harness.presence.attended = True
    harness.viewing = "something-else"
    harness.publish("background")
    assert harness.worker.tick() == []
    harness.clock.advance(RETIRED_DEFERRAL_WINDOW_S * 3)
    assert harness.worker.tick() == []

    harness.presence.attended = False
    assert [record.kind for record in harness.worker.tick()] == ["completion"]


def test_a_bridged_conversation_falls_out_of_the_shared_gates(harness: Harness) -> None:
    """RC3: the desktop feed skips a BRIDGED conversation (``if identity in
    bridged: continue``) because its session stream raises its own banner. No
    special case here: on screen it is rung 1, and a bridge banner claims the
    token through the same ``claim_notification`` path, so both resolve."""
    harness.presence.attended = True
    harness.viewing = "bridged-on-screen"
    harness.publish("bridged-on-screen")
    token = harness.publish("bridged-elsewhere")
    assert harness.worker.tick() == []
    assert harness.store.claim_delivery("session/bridged-elsewhere", token, "desktop")
    harness.clock.advance(TICK_S)
    harness.worker.tick()

    harness.presence.attended = False
    harness.viewing = ""
    harness.clock.advance(TICK_S)
    harness.worker.tick()
    assert harness.plane.calls == []
    assert harness.worker.pending() == 0


def test_a_released_desktop_claim_is_not_an_announcement(harness: Harness) -> None:
    """A desktop that claimed and then handed the claim back
    (``release_delivery``) raised nothing; the phone still owes the push."""
    harness.presence.attended = True
    token = harness.publish("handed-back")
    assert harness.worker.tick() == []
    assert harness.store.claim_delivery("session/handed-back", token, "desktop")
    assert harness.store.release_delivery("session/handed-back", token)

    harness.presence.attended = False
    harness.clock.advance(TICK_S)
    assert [record.kind for record in harness.worker.tick()] == ["completion"]


def test_a_conversation_holds_at_most_one_deferred_completion(harness: Harness) -> None:
    """Bounded state: a deferral with no time limit must not accumulate. A
    newer completion of the same conversation absorbs the older one's
    positions, so the queue holds one item per conversation."""
    harness.presence.attended = True
    for _ in range(6):
        harness.publish("chatty")
        harness.worker.tick()
        harness.clock.advance(TICK_S)
    assert harness.worker.pending() == 1

    harness.presence.attended = False
    records = harness.worker.tick()
    assert [record.kind for record in records] == ["completion"]
    assert harness.cursor()["publication_cursor"] == 6, "every absorbed position resolved"


def test_a_trickle_obeys_the_desktop_burst_window(harness: Harness) -> None:
    """RC2's other half: one completion per scan never exceeded a per-PASS
    limit, so the phone banner'd every one. Per WINDOW, as the desktop: at most
    ``BURST_LIMIT`` singles, then one digest, then nothing until the window
    turns."""
    kinds: list[str] = []
    for index in range(5):
        harness.publish(f"trickle-{index}")
        kinds += [record.kind for record in harness.worker.tick()]
        harness.clock.advance(1)
    assert kinds == ["completion"] * worker_module.BURST_LIMIT + ["digest"]

    harness.publish("trickle-late")
    assert harness.worker.tick() == [], "the window already digested"
    # Held, not dropped: trickle-4 and trickle-late both wait for the next
    # window, and two fit inside its fresh single budget.
    harness.clock.advance(worker_module.BURST_WINDOW_S)
    assert [record.kind for record in harness.worker.tick()] == ["completion", "completion"]


def test_every_wire_attempt_logs_one_line_without_content(
    harness: Harness, caplog: pytest.LogCaptureFixture
) -> None:
    """RC6: one INFO line per attempt — kind, conversation, short emit id,
    count, outcome, latency — and none of the content or the secrets."""
    harness.plane = ControlPlane(verdicts=[EmitRefused(status=503), EmitAccepted("e", 1)])
    harness.worker = harness.build()
    token = harness.publish("logged")
    with caplog.at_level(logging.INFO, logger=worker_module.__name__):
        harness.worker.tick()
        harness.clock.advance(worker_module.EMIT_RETRY_INTERVAL_S)
        harness.worker.tick()

    lines = [r.getMessage() for r in caplog.records if r.getMessage().startswith("push emit ")]
    assert len(lines) == 2, lines
    key, body = harness.plane.calls[0]
    assert "outcome=refused status=503" in lines[0] and "attempt=1" in lines[0]
    assert "outcome=accepted" in lines[1] and "attempt=2" in lines[1]
    for line in lines:
        assert "kind=completion" in line and "conversation=session/logged" in line
        assert f"emit={body['emit_id'][:8]} " in line and body["emit_id"] not in line
        assert "latency_ms=" in line and "count=" in line
        assert key not in line, "the idempotency key is not logged"
        assert token not in line, "the completion token is not logged"
        assert str(body.get("conversation")) not in line, "the push handle is not logged"
        alert = body.get(ALERT_FIELD) or {}
        for text in (alert.get(ALERT_TITLE_FIELD), alert.get(ALERT_BODY_FIELD)):
            assert not text or f"={text}" not in line
        for device in (DEVICE_A, DEVICE_B):
            assert device not in line


def test_a_deferred_completion_survives_a_restart(harness: Harness) -> None:
    """A daemon restart interrupts the deferral, and the item is re-considered
    from the cursor rather than lost (ADR §2.1, round 2 M2)."""
    harness.presence.attended = True
    harness.publish("deferred")

    assert harness.worker.tick() == []
    harness.restart()
    harness.presence.attended = False

    assert len(harness.worker.tick()) == 1
    assert _types(harness.plane.calls) == ["completion"]


# -- restart, catch-up and the burst ceiling ----------------------------------


def test_a_restart_neither_repushes_nor_drops_what_landed_while_down(harness: Harness) -> None:
    """The cursor test, driven with a real store and a simulated down-time."""
    harness.publish("before")
    assert len(harness.worker.tick()) == 1
    assert harness.cursor()["publication_cursor"] == 1

    # The daemon goes away; a completion lands while it is down.
    harness.restart()
    harness.publish("while-down")

    records = harness.worker.tick()
    assert len(records) == 1, "exactly the completion that landed while down"
    assert len(harness.plane.calls) == 2, "the accepted one is not re-emitted"
    assert (
        harness.plane.calls[1][1]["completion_token"]
        == harness.store.state("session/while-down")["completion_token"]
    )
    assert harness.cursor()["publication_cursor"] == 2


def test_a_catch_up_above_the_burst_limit_is_one_digest(harness: Harness) -> None:
    """> BURST_LIMIT eligible rows in one pass is ONE emit naming the count —
    and, since the lane's ruling, a VISIBLE one: its own type, not the attention
    form's silent wake."""
    for index in range(worker_module.BURST_LIMIT + 1):
        harness.publish(f"burst-{index}")

    records = harness.worker.tick()

    assert len(records) == 1, "the whole catch-up is exactly one emit"
    key, body = harness.plane.calls[0]
    assert body["type"] == worker_module.EVENT_DIGEST == TYPE_DIGEST
    assert body["count"] == worker_module.BURST_LIMIT + 1
    assert key == digest_emit_key(body["emit_id"], COMPUTER)
    assert "exclude" not in body, "a tick-detected batch excludes nobody"
    assert harness.cursor()["publication_cursor"] == worker_module.BURST_LIMIT + 1
    assert (
        harness.cursor()["attention_sequence"] == 0
    ), "a digest is not sequence-keyed and must not burn the attention counter"
    assert body[ALERT_FIELD] == {
        ALERT_TITLE_FIELD: APP_NAME,
        ALERT_BODY_FIELD: "Complete",
    }, "a uniform batch says its real state; the count rides the payload, not the text"
    for name in ("conversation", "completion_token", "kind"):
        assert name not in body, f"a digest spans conversations and names none: {name}"


def test_the_alert_rides_the_visible_types_and_never_the_silent_one(
    harness: Harness, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The lane's ruling: the machine writes the text for completion and digest,
    and an attention push carries none at all — it is a silent badge correction.
    """
    # Privacy switch off: the private form, whatever the developer's settings say.
    # Only THAT key: since #3989 the worker also reads ``display.notifications``
    # through the same ``settings_get``, and a blanket False silences the push.
    monkeypatch.setattr(
        "local_operator.tui.notify.settings_get",
        lambda key, default=None: (
            False if key == "display.notification_session_name" else default
        ),
    )
    token = harness.publish("alert-me")
    assert [record.kind for record in harness.worker.tick()] == ["completion"]
    alert = harness.plane.calls[0][1][ALERT_FIELD]
    assert alert == {ALERT_TITLE_FIELD: APP_NAME, ALERT_BODY_FIELD: BODIES["complete"]}

    harness.store.acknowledge("session/alert-me", token)
    assert [record.kind for record in harness.worker.tick()] == ["attention"]
    assert ALERT_FIELD not in harness.plane.calls[1][1], "the silent form has no text"


def test_the_completion_alert_is_composed_from_the_conversations_own_directory(
    harness: Harness, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The call site maps ``session/<id>`` to ``<config_dir>/sessions/<id>``.

    Operator request (2026-11-14): the push names the session and previews the
    turn, as the desktop does. Real transcript files under the worker's own
    config dir, a real tick, and the bytes the transport received — so the
    identity → directory mapping is proven on the path that ships.
    """
    import json as _json

    monkeypatch.setattr("local_operator.tui.notify.settings_get", lambda key, default=None: True)
    # Real registry rows for the live phones: a live id with NO row counts as
    # previews off (N-1), so the harness's bare stub ids would read generic.
    _devices_with(harness, None, None)
    session = harness.root / "sessions" / "named-one"
    session.mkdir(parents=True, exist_ok=True)
    row = {
        "id": "assistant-1",
        "ts": 2.0,
        "type": "message",
        "payload": {"kind": "message", "role": "assistant", "content": [{"text": "Shipped v2."}]},
    }
    (session / "transcript.jsonl").write_text(_json.dumps(row) + "\n", encoding="utf-8")
    (session / "title.json").write_text(
        _json.dumps({"text": "Release prep", "user_set": True, "names": ["Release prep"]}),
        encoding="utf-8",
    )
    harness.publish("named-one")
    assert [record.kind for record in harness.worker.tick()] == ["completion"]
    body = harness.plane.calls[0][1]
    assert body[ALERT_FIELD] == {ALERT_TITLE_FIELD: "Release prep", ALERT_BODY_FIELD: "Shipped v2."}
    assert isinstance(body["count"], int), "count still rides the payload"

    # A store key that is not a bare name never reaches the filesystem.
    assert worker_module._session_dir_of(harness.root, "../escape") is None
    assert worker_module._session_dir_of(harness.root, "..") is None
    assert worker_module._session_dir_of(harness.root, None) is None


def test_the_sound_is_read_live_from_the_workers_config_and_skips_the_silent_form(
    harness: Harness,
) -> None:
    """``data.sound`` comes from ``<config_dir>/config.yml`` at COMPOSITION, so a
    setting changed between two emits applies to the second without a restart;
    and the attention form never carries one (design §6 C3)."""
    config = harness.root / "config.yml"
    # No file: every default, so the phone plays Soft pulse.
    harness.publish("first")
    assert [record.kind for record in harness.worker.tick()] == ["completion"]
    assert harness.plane.calls[0][1][SOUND_FIELD] == "soft-pulse"

    config.write_text(
        "values:\n  notifications:\n    sound:\n      id: custom-3f9a2c\n", encoding="utf-8"
    )
    harness.publish("custom")
    harness.worker.tick()
    assert harness.plane.calls[1][1][SOUND_FIELD] == "soft-pulse", "custom falls back"

    config.write_text(
        "values:\n  notifications:\n    sound:\n      enabled: false\n      id: felt-marimba\n",
        encoding="utf-8",
    )
    token = harness.publish("off")
    harness.worker.tick()
    assert harness.plane.calls[2][1][SOUND_FIELD] == "none", "disabled sends none"

    harness.store.acknowledge("session/off", token)
    assert [record.kind for record in harness.worker.tick()] == ["attention"]
    assert SOUND_FIELD not in harness.plane.calls[3][1], "the silent form has no sound"


def test_an_unreadable_config_keeps_the_last_good_sound_and_never_stalls_an_emit(
    harness: Harness, monkeypatch: pytest.MonkeyPatch
) -> None:
    """#3405 R1-M1 / R1-m1: a config that cannot be read must not block a push,
    and must not undo the user's choice — the worker repeats the last GOOD value
    and uses the default only when it never had one."""
    config = harness.root / "config.yml"
    # Never a good read: a non-UTF-8 file falls back to the default and the push
    # still goes out (it used to raise out of ``tick`` and stay pending).
    config.write_bytes(b"values:\n  note: caf\xe9\n")
    harness.publish("bad-first")
    assert [record.kind for record in harness.worker.tick()] == ["completion"]
    assert harness.plane.calls[0][1][SOUND_FIELD] == "soft-pulse"

    # A good read of "off", then a torn one: the phone stays silent.
    config.write_text(
        "values:\n  notifications:\n    sound:\n      enabled: false\n", encoding="utf-8"
    )
    # Each emit in its own burst window: this test is about the sound field, and
    # four singles inside one ``BURST_WINDOW_S`` would (correctly) fold into a
    # digest under the desktop's per-window budget.
    harness.clock.advance(worker_module.BURST_WINDOW_S)
    harness.publish("off")
    harness.worker.tick()
    assert harness.plane.calls[1][1][SOUND_FIELD] == "none"
    config.write_bytes(b"values:\n  note: caf\xe9\n")
    harness.clock.advance(worker_module.BURST_WINDOW_S)
    harness.publish("torn")
    harness.worker.tick()
    assert harness.plane.calls[2][1][SOUND_FIELD] == "none", "the last good value, not the default"

    # Anything unexpected from the reader degrades the same way rather than raising.
    def boom(_config_dir: Path) -> None:
        raise RuntimeError("synthetic reader failure")

    monkeypatch.setattr(worker_module, "read_config_values", boom)
    harness.clock.advance(worker_module.BURST_WINDOW_S)
    harness.publish("boom")
    assert [record.kind for record in harness.worker.tick()] == ["completion"]
    assert harness.plane.calls[3][1][SOUND_FIELD] == "none"


def test_a_restart_mid_window_reuses_the_same_digest_key(tmp_path: Path) -> None:
    """§3.4 at the frozen head (``5da35710``): the window's ``emit_id`` is DURABLE.

    The daemon dies with a digest in flight and its ``202`` lost, which is the
    case the cloud's dedupe exists for: the retry after the restart must wear
    the SAME ``Idempotency-Key``. A digest is the one VISIBLE type, so a second
    key would put the same banner on the user's lock screen twice.
    """
    harness = Harness(tmp_path, verdicts=[EmitRefused(status=503)])
    for index in range(worker_module.BURST_LIMIT + 2):
        harness.publish(f"window-{index}")

    assert [record.kind for record in harness.worker.tick()] == ["digest"]
    window = harness.cursor()["digest_window"]
    assert isinstance(window, dict), "the closed window is persisted as it is minted"
    assert window["publications"] == [1, 2, 3, 4, 5], "the positions ARE the window"

    restarted = harness.restart()
    assert [record.kind for record in restarted.tick()] == ["digest"]

    assert (
        harness.plane.keys[0] == harness.plane.keys[1]
    ), "a restart mid-window re-emits under the SAME key"
    assert harness.plane.calls[0][1]["emit_id"] == harness.plane.calls[1][1]["emit_id"]


def test_a_new_burst_mints_a_new_window_and_key(tmp_path: Path) -> None:
    """The other direction (§3.4): the id is per WINDOW, not per machine — a
    genuine second burst must never be deduped away by the cloud."""
    harness = Harness(tmp_path)
    for index in range(worker_module.BURST_LIMIT + 1):
        harness.publish(f"burst-one-{index}")
    harness.worker.tick()
    assert harness.cursor()["digest_window"] is None, "the 202 closes the window"

    # A GENUINE second burst is a later burst window: inside the same
    # ``BURST_WINDOW_S`` the desktop's budget holds it (see
    # ``test_a_trickle_obeys_the_desktop_burst_window``).
    harness.clock.advance(worker_module.BURST_WINDOW_S)
    for index in range(worker_module.BURST_LIMIT + 1):
        harness.publish(f"burst-two-{index}")
    harness.worker.tick()

    assert len(harness.plane.calls) == 2
    assert harness.plane.keys[0] != harness.plane.keys[1]
    assert harness.plane.calls[0][1]["emit_id"] != harness.plane.calls[1][1]["emit_id"]


def test_a_window_that_grew_is_not_the_same_window(tmp_path: Path) -> None:
    """Sameness is the POSITION SET, not merely "a window is pending".

    Rows that arrive while the window is in flight are part of the batch a
    restart re-folds, so the batch a restart re-reads has grown — and the cloud
    must see that as a new delivery rather than dedupe away the rows the first
    frame never named.
    """
    harness = Harness(tmp_path, verdicts=[EmitRefused(status=503)])
    for index in range(worker_module.BURST_LIMIT + 2):
        harness.publish(f"grown-{index}")
    harness.worker.tick()
    assert harness.cursor()["digest_window"]["publications"] == [1, 2, 3, 4, 5]

    for index in range(2):
        harness.publish(f"grown-later-{index}")

    restarted = harness.restart()
    assert [record.kind for record in restarted.tick()] == ["digest"]
    assert harness.plane.calls[1][1]["count"] == 7, "the grown batch is what went out"
    assert harness.plane.keys[1] != harness.plane.keys[0], "a grown batch mints its own id"


def test_a_dropped_window_is_cleared_so_the_next_burst_mints_again(tmp_path: Path) -> None:
    """The third exit of the three (§3.4): the drop-with-log clears the window
    as surely as the ``202`` does, so the next batch cannot wear a key the cloud
    has already seen."""
    harness = Harness(tmp_path, verdicts=[EmitRefused(status=503)])
    for index in range(worker_module.BURST_LIMIT + 2):
        harness.publish(f"dropped-{index}")

    for _ in range(worker_module.EMIT_RETRY_ATTEMPTS):
        harness.worker.tick()
        harness.clock.advance(worker_module.EMIT_RETRY_INTERVAL_S)

    assert harness.worker.pending() == 0, "the batch was dropped at the bound"
    assert harness.cursor()["digest_window"] is None

    for index in range(worker_module.BURST_LIMIT + 2):
        harness.publish(f"after-the-drop-{index}")
    harness.worker.tick()
    assert harness.plane.keys[-1] not in harness.plane.keys[:-1], "a fresh window, a fresh key"


def test_a_refused_digest_retries_its_own_key_then_drops_at_the_bound(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """B1's first arm: the digest is a first-class retryable item.

    Before the fix the item stranded in the queue (no later pass could see it),
    so it was never retried, never dropped, and the cursor pinned for good.
    """
    harness = Harness(tmp_path, verdicts=[EmitRefused(status=503)])
    for index in range(worker_module.BURST_LIMIT + 2):
        harness.publish(f"refused-{index}")

    with caplog.at_level(logging.WARNING, logger=worker_module.__name__):
        first = harness.worker.tick()
        assert [record.status for record in first] == [503]
        assert harness.worker.pending() == 1, "one digest, and nothing else queued"
        assert harness.cursor()["publication_cursor"] == 0, "the cursor has not moved"

        # Too soon to retry: the wire interval is the ADR's, not the tick's.
        harness.clock.advance(worker_module.EMIT_RETRY_INTERVAL_S - 1)
        assert harness.worker.tick() == []

        for _ in range(worker_module.EMIT_RETRY_ATTEMPTS - 1):
            harness.clock.advance(1)
            assert len(harness.worker.tick()) == 1
            harness.clock.advance(worker_module.EMIT_RETRY_INTERVAL_S)

    assert len(harness.plane.calls) == worker_module.EMIT_RETRY_ATTEMPTS
    assert set(harness.plane.keys) == {
        harness.plane.keys[0]
    }, "every attempt wears the SAME key: a re-minted key cannot be deduped"
    drops = [record for record in caplog.records if "dropped" in record.message]
    assert len(drops) == 1, f"ONE drop line, not {len(drops)}"
    assert harness.worker.pending() == 0, "the queue is empty after the drop"
    assert (
        harness.cursor()["publication_cursor"] == worker_module.BURST_LIMIT + 2
    ), "the cursor advances once the batch is dropped"


def test_a_sustained_refusal_neither_grows_the_queue_nor_remints(tmp_path: Path) -> None:
    """B1's second arm, at the repro's scale: 60 passes under a permanent 503.

    The measured defect was the queue and the minted key space each growing by
    one per pass while the cursor pinned. Both must be flat now.
    """
    harness = Harness(tmp_path, verdicts=[EmitRefused(status=503)])
    for index in range(worker_module.BURST_LIMIT + 2):
        harness.publish(f"leak-{index}")

    for _ in range(75):
        harness.worker.tick()
        harness.clock.advance(TICK_S)

    assert (
        len(set(harness.plane.keys)) == 1
    ), f"one batch, one key: {sorted(set(harness.plane.keys))}"
    assert len(harness.plane.calls) == worker_module.EMIT_RETRY_ATTEMPTS
    assert harness.worker.pending() == 0
    assert harness.cursor()["publication_cursor"] == worker_module.BURST_LIMIT + 2


def test_a_pending_digest_keeps_its_rows_out_of_the_next_pass(tmp_path: Path) -> None:
    """The other half of B1: a pending digest COVERS its rows, so a later pass
    cannot re-derive the same batch as fresh completions — which would put one
    event on the wire under two identities while the first is still queued."""
    harness = Harness(tmp_path, verdicts=[EmitRefused(status=503)])
    for index in range(worker_module.BURST_LIMIT + 3):
        harness.publish(f"mixed-{index}")

    for _ in range(6):
        harness.worker.tick()
        harness.clock.advance(TICK_S)

    assert harness.worker.pending() == 1, "the digest is the only item in the queue"
    assert len(set(harness.plane.keys)) == 1


def test_a_catch_up_at_the_limit_is_not_coalesced(harness: Harness) -> None:
    """The boundary's other side, so the digest rule cannot drift to ``>=``."""
    for index in range(worker_module.BURST_LIMIT):
        harness.publish(f"exact-{index}")

    records = harness.worker.tick()

    assert len(records) == worker_module.BURST_LIMIT
    assert _types(harness.plane.calls) == ["completion"] * worker_module.BURST_LIMIT


def test_the_burst_limit_is_the_shared_one() -> None:
    """The ADR mirrors the TUI/desktop burst rule, and the two must not drift."""
    from local_operator.server.utils.desktop_feed import BURST_LIMIT

    assert worker_module.BURST_LIMIT == BURST_LIMIT


def test_the_burst_window_is_the_shared_one() -> None:
    """Per-window parity with the desktop feed (phone <= desktop)."""
    from local_operator.server.utils.desktop_feed import ITEM_BURST_WINDOW_S

    assert worker_module.BURST_WINDOW_S == ITEM_BURST_WINDOW_S


# -- the cloud's answer -------------------------------------------------------


def test_a_refusal_holds_the_cursor_and_retries_the_same_key(harness: Harness) -> None:
    """§2.1: the cursor advances ONLY on the cloud's accept, so a refused push
    survives a restart and is retried with the same key."""
    harness.plane = ControlPlane(verdicts=[EmitRefused(status=503)])
    harness.worker = harness.build()
    harness.publish("refused-once")

    records = harness.worker.tick()
    assert [record.accepted for record in records] == [False]
    assert harness.plane.keys == harness.plane.keys[:1]
    first_key = harness.plane.keys[0]
    # NOT advanced: the item is still ahead of the cursor.
    assert harness.cursor()["publication_cursor"] == 0
    assert [row["sequence"] for row in harness.store.published_since(0)] == [1]

    harness.clock.advance(EMIT_RETRY_INTERVAL_S)
    harness.worker.tick()
    assert harness.plane.keys == [first_key, first_key]
    assert harness.cursor()["publication_cursor"] == 0

    # The accept is what moves it.
    harness.plane._verdicts = [EmitAccepted(emit_id="e", accepted_at=2)]  # noqa: SLF001
    harness.clock.advance(EMIT_RETRY_INTERVAL_S)
    assert [record.accepted for record in harness.worker.tick()] == [True]
    assert harness.cursor()["publication_cursor"] == 1


def test_a_permanent_refusal_drops_the_item_with_one_log_line(
    harness: Harness, caplog: pytest.LogCaptureFixture
) -> None:
    """The bound that keeps one undeliverable item from blocking the position:
    3 attempts over ~2 minutes, then a drop, and the queue does not grow."""
    harness.plane = ControlPlane(verdicts=[EmitRefused(status=500)])
    harness.worker = harness.build()
    harness.publish("never-accepted")

    with caplog.at_level(logging.WARNING, logger=worker_module.__name__):
        for _ in range(EMIT_RETRY_ATTEMPTS):
            harness.worker.tick()
            harness.clock.advance(EMIT_RETRY_INTERVAL_S)

    assert len(harness.plane.calls) == EMIT_RETRY_ATTEMPTS
    assert len({key for key in harness.plane.keys}) == 1, "every retry keeps the key"
    assert len([r for r in caplog.records if "dropped a completion emit" in r.message]) == 1
    # Dropped, so the position moved and the item is not retried again.
    assert harness.cursor()["publication_cursor"] == 1
    assert harness.worker.tick() == []
    assert len(harness.plane.calls) == EMIT_RETRY_ATTEMPTS


def test_a_refused_emit_does_not_stall_the_next_one(harness: Harness) -> None:
    """A 5xx costs its own emit and nothing else: one item's refusal must not
    hold the rest of the tick."""
    harness.plane = ControlPlane(verdicts=[EmitRefused(status=500)])
    harness.worker = harness.build()
    harness.publish("first")
    harness.publish("second")

    records = harness.worker.tick()

    assert len(records) == 2
    assert harness.plane.keys[0] != harness.plane.keys[1]
    # The first is still pending and the second resolved, so the cursor sits
    # behind the first and both are re-read next tick — the blocking item is
    # bounded, not skipped.
    assert harness.cursor()["publication_cursor"] == 0


def test_deliveries_are_untouched_by_a_tick(harness: Harness) -> None:
    """§2.3 decision 1: the phone is not a rung, so the worker never claims."""
    harness.publish("no-claim")
    before = _deliveries(harness.store.path)

    assert len(harness.worker.tick()) == 1

    assert _deliveries(harness.store.path) == before


def _deliveries(path: Path) -> list[tuple[Any, ...]]:
    with sqlite3.connect(path) as conn:
        return [tuple(row) for row in conn.execute("SELECT * FROM deliveries ORDER BY 1")]


# -- heals, and the cursors the publication read cannot see --------------------


def test_a_heal_mints_a_new_key_on_the_supersede_cursor(harness: Harness) -> None:
    """§3.4: the completion key is the record's content, so a heal is a NEW
    delivery — and §2.1's supersede cursor is the read that sees it."""
    token = str(uuid.uuid4())
    # A provisional "error", not "interrupted": the push now gates on the
    # desktop's BRIDGE_NOTIFIABLE_KINDS (parity), which never banners an
    # interruption, and these cells pin the heal mechanics, not that gate.
    harness.store.publish("session/healed", token, provisional_anchor(token), "error")
    assert len(harness.worker.tick()) == 1
    first_key = harness.plane.keys[0]

    harness.store.publish("session/healed", token, "entry-9", "complete")
    records = harness.worker.tick()

    assert len(records) == 1, "the correction is a second delivery"
    second_key, body = harness.plane.calls[1]
    assert second_key != first_key
    assert body["kind"] == "complete"
    assert second_key == completion_emit_key(token, "entry-9", "complete")
    # The supersede cursor carried it, and the publication cursor never moved:
    # the heal rewrites the row in place.
    assert harness.cursor()["supersede_cursor"] == 1
    assert harness.cursor()["publication_cursor"] == 1


def test_a_heal_of_a_conversation_already_read_emits_nothing(harness: Harness) -> None:
    """A correction to something the user has already read is not a reason to
    buzz, and the cursor still moves past it."""
    token = str(uuid.uuid4())
    # A provisional "error", not "interrupted": the push now gates on the
    # desktop's BRIDGE_NOTIFIABLE_KINDS (parity), which never banners an
    # interruption, and these cells pin the heal mechanics, not that gate.
    harness.store.publish("session/healed", token, provisional_anchor(token), "error")
    harness.worker.tick()
    harness.store.acknowledge("session/healed", token)

    harness.store.publish("session/healed", token, "entry-9", "complete")
    records = harness.worker.tick()
    # No SECOND completion emit: the heal's own position resolved without one.
    assert _types(harness.plane.calls) == ["completion", "attention"]
    assert [record.kind for record in records] == ["attention"]
    assert harness.cursor()["supersede_cursor"] == 1


def test_a_pruned_heal_log_rebaselines_instead_of_flooding(
    harness: Harness, caplog: pytest.LogCaptureFixture
) -> None:
    """The store keeps 256 heals; a downtime longer than that loses their
    identity, and the ADR's answer is to re-baseline and say so — never to
    sweep."""
    heals = 300
    for index in range(heals):
        token = str(uuid.uuid4())
        conversation = f"session/heal-{index}"
        harness.store.publish(conversation, token, provisional_anchor(token), "interrupted")
        harness.store.publish(conversation, token, f"entry-{index}", "complete")

    with caplog.at_level(logging.WARNING, logger=worker_module.__name__):
        records = harness.worker.tick()

    assert harness.cursor()["supersede_cursor"] == heals
    assert [r for r in caplog.records if "pruned" in r.message], caplog.text
    # 300 new conversations in one pass is ONE digest, not 300 pushes.
    assert len(records) == 1


# -- the attention emit -------------------------------------------------------


def test_an_ack_emits_one_attention_push_keyed_on_the_sequence(harness: Harness) -> None:
    """§2.1's third read: an ack is neither a publication nor a heal, and the
    phone has to be told to re-read."""
    token = harness.publish("acked-elsewhere")
    harness.worker.tick()
    assert len(harness.plane.calls) == 1

    harness.store.acknowledge("session/acked-elsewhere", token)
    records = harness.worker.tick()

    assert len(records) == 1
    key, body = harness.plane.calls[1]
    assert body["type"] == "attention"
    assert key == attention_emit_key(1)
    assert "exclude" not in body, "a tick-detected change never knows who acked"
    assert body["count"] == 0


def test_a_restart_does_not_re_emit_a_past_ack(harness: Harness) -> None:
    """The acknowledgement map is baselined in memory at start, so a restart
    does not turn this machine's read history into a stream of badge pushes."""
    token = harness.publish("acked")
    harness.worker.tick()
    harness.store.acknowledge("session/acked", token)

    harness.restart()
    assert harness.worker.tick() == []
    assert len(harness.plane.calls) == 1


# -- the /seen nudge: the correction, and who it must not wake (S6) -----------
#
# S6 is the half of the attention emit that needs to know WHO acted. The emit
# itself, the sequence key and the tick-detected path are S5's and stay here; the
# cells below are the acting-device exclusion and the two rules that make it a
# correction rather than a second acknowledgement.


def test_a_relay_ack_emits_one_silent_correction_excluding_the_actor(
    harness: Harness,
) -> None:
    """Q3, the headline scenario: device A clears a completion and B is told to
    re-read. ONE emit for the change, silent (§3.2: no alert), addressed at the
    devices that are still stale with A left out — and carrying nothing a tap
    could resolve, because an attention push is a badge correction.
    """
    token = harness.publish("shared")
    assert [record.kind for record in harness.worker.tick()] == ["completion"]
    assert len(harness.plane.calls) == 1

    # The route's order: the receipt first (the read really moved), then the
    # nudge naming the device that made it move.
    harness.route_ack("session/shared", token, device_id=DEVICE_A)
    records = harness.worker.tick()

    assert [record.kind for record in records] == ["attention"]
    assert len(harness.plane.calls) == 2, "one emit per change"
    key, body = harness.plane.calls[1]
    assert key == attention_emit_key(1), "the attention key is the emit sequence"
    assert body["type"] == "attention"
    assert body["exclude"] == [DEVICE_A]
    assert "alert" not in body, "a silent correction must not carry a banner"
    for field in ("conversation", "completion_token", "kind"):
        assert field not in body, f"an attention push deep-links nowhere ({field})"
    assert body["count"] == 0


def test_an_ack_with_no_other_device_emits_nothing(harness: Harness) -> None:
    """The correction exists FOR the other devices. When the device that acted is
    the only one this machine may deliver to, there is nobody left to correct, so
    no emit is raised — and the change is CONSUMED all the same: a held position
    would re-emit it on the next pass.
    """
    harness.devices.ids = [DEVICE_A]
    token = harness.publish("alone")
    harness.worker.tick()
    assert len(harness.plane.calls) == 1

    harness.route_ack("session/alone", token, device_id=DEVICE_A)
    assert harness.worker.tick() == []
    assert len(harness.plane.calls) == 1
    assert harness.worker.tick() == [], "the change was left in the detector state"


def test_a_hint_is_not_applied_to_a_newer_change_of_the_same_conversation(
    harness: Harness,
) -> None:
    """m2 (review round 2): the hint carries the watermark its own receipt moved
    the conversation to, so a LATER receipt on the SAME conversation cannot match
    it.

    Without that term both hints for the one conversation apply, the two acting
    devices are both excluded, and — with only A and B live — the correction is
    dropped outright. A did not cause the read being corrected here (A's receipt
    was already consumed by the previous pass, which corrected A itself); B did.
    """
    token = harness.publish("same")
    harness.worker.tick()

    unraced = harness.store.acknowledgement_map
    fired: list[bool] = []

    def raced_map() -> dict[str, int]:
        """A's receipt lands inside the read, and A's nudge arrives after the
        pass has taken its hints: the in-flight window round 1 named."""
        if not fired:
            fired.append(True)
            harness.store.acknowledge("session/same", token)
        return unraced()

    harness.store.acknowledgement_map = raced_map  # type: ignore[method-assign]
    try:
        first = harness.worker.tick()
    finally:
        harness.store.acknowledgement_map = unraced  # type: ignore[method-assign]
    assert [record.kind for record in first] == ["attention"]
    assert "exclude" not in harness.plane.calls[-1][1], "the raced hint was applied"

    # A's nudge arrives late, carrying the value its own receipt left behind.
    harness.nudge(DEVICE_A, "session/same", harness.store.acknowledgement_map()["session/same"])

    # A newer completion on that conversation, route-acked by B before the pass.
    newer = str(uuid.uuid4())
    harness.store.publish("session/same", newer, "entry-newer", "complete")
    harness.route_ack("session/same", newer, device_id=DEVICE_B)

    records = harness.worker.tick()

    # No completion push: B's ack made the newer completion read before the pass,
    # which is the point of the shape — only the correction is emitted.
    assert [record.kind for record in records] == ["attention"]
    _key, body = harness.plane.calls[-1]
    assert body["exclude"] == [DEVICE_B], "a superseded hint excluded a device that did not act"


def test_a_hint_is_applied_only_to_the_change_it_names(harness: Harness) -> None:
    """A hint is a claim about ONE change, and the pass applies it only where it
    is actually carrying that change (review round 1, m1).

    The shape it guards is the one the take-before-read order cannot cover: a
    receipt an earlier pass already consumed while its nudge was still in flight,
    so the hint outlives its own change. Applied loosely, it would be subtracted
    from whatever change came next and skip a device that never acted on it. Here
    it is spent instead, beside a real change whose actor is somebody else.
    """
    token = harness.publish("desk-ack")
    harness.worker.tick()

    harness.nudge(DEVICE_A, "session/elsewhere", 1)
    harness.route_ack("session/desk-ack", token)
    assert [record.kind for record in harness.worker.tick()] == ["attention"]

    _key, body = harness.plane.calls[-1]
    assert "exclude" not in body, "a hint outlived its change and skipped a device"


def test_a_nudge_is_not_carried_onto_a_later_change(harness: Harness) -> None:
    """The hint belongs to the change the pass READS. A nudge with nothing to
    correct is spent, so a later acknowledgement that names no device — the TUI's
    or the desktop's, which write straight into the store — does not silently
    exclude a device that never acted.
    """
    harness.nudge(DEVICE_A, "session/desk-ack", 1)
    assert harness.worker.tick() == []

    token = harness.publish("desk-ack")
    harness.worker.tick()
    harness.store.acknowledge("session/desk-ack", token)
    assert [record.kind for record in harness.worker.tick()] == ["attention"]

    _key, body = harness.plane.calls[-1]
    assert "exclude" not in body, "a desk ack excludes nobody"


def test_a_hint_that_races_a_pass_is_not_applied_to_it(harness: Harness) -> None:
    """The ORDER in ``_collect``, pinned: hints are taken BEFORE the map read.

    A receipt and its nudge landing *inside* the read cannot be applied to that
    pass — the read that would have to vouch for the change is the one they
    raced — so the correction for that change goes out with no exclusion (the
    actor is woken to re-read state it already has: §3.1's benign window, and the
    badge is right on its next read either way) and the hint is spent by the
    following pass rather than carried onto a change it did not cause.

    This is the cell that fails if the hint is taken after the read, which is the
    defect m1 named.
    """
    token = harness.publish("raced")
    harness.worker.tick()
    assert len(harness.plane.calls) == 1

    unraced = harness.store.acknowledgement_map
    fired: list[bool] = []

    def racing_map() -> dict[str, int]:
        """The read one nudge lands inside: the receipt is written first, exactly
        as the route does it, and only then is the worker told."""
        if not fired:
            fired.append(True)
            harness.route_ack("session/raced", token, device_id=DEVICE_A)
        return unraced()

    harness.store.acknowledgement_map = racing_map  # type: ignore[method-assign]
    try:
        records = harness.worker.tick()
    finally:
        harness.store.acknowledgement_map = unraced  # type: ignore[method-assign]

    assert [record.kind for record in records] == ["attention"]
    _key, body = harness.plane.calls[-1]
    assert "exclude" not in body, "a hint that raced the read was applied to it"
    assert harness.worker.tick() == [], "the raced hint was carried past its change"


def test_a_duplicate_ack_does_not_double_emit(harness: Harness) -> None:
    """A re-delivered receipt converges on the same read state, so the second pass
    finds no change to correct. The nudge does not give it one: it describes a
    change, and there is none.
    """
    token = harness.publish("retry")
    harness.worker.tick()

    harness.route_ack("session/retry", token, device_id=DEVICE_A)
    assert len(harness.worker.tick()) == 1

    harness.route_ack("session/retry", token, device_id=DEVICE_A)
    assert harness.worker.tick() == []
    assert len(harness.plane.calls) == 2, "the duplicate ack doubled the emit"


def test_a_heal_and_a_nudged_ack_in_one_pass_emit_once_each(harness: Harness) -> None:
    """Q17: a heal and an ack in one pass are two changes and two emits — the
    heal on the supersede cursor, the ack as the silent correction — and the
    completion goes first, so the phone hears about the work before it is asked
    to re-read.
    """
    healed = str(uuid.uuid4())
    # A provisional "error", not "interrupted": the push now gates on the
    # desktop's BRIDGE_NOTIFIABLE_KINDS (parity), which never banners an
    # interruption, and these cells pin the heal mechanics, not that gate.
    harness.store.publish("session/healed", healed, provisional_anchor(healed), "error")
    other = harness.publish("acked")
    assert len(harness.worker.tick()) == 2

    harness.store.publish("session/healed", healed, "entry-heal", "complete")
    harness.route_ack("session/acked", other, device_id=DEVICE_A)
    records = harness.worker.tick()

    assert [record.kind for record in records] == ["completion", "attention"]
    assert _types(harness.plane.calls[2:]) == ["completion", "attention"]
    assert harness.plane.calls[-1][1]["exclude"] == [DEVICE_A]


def test_the_emit_path_writes_no_receipt_and_no_delivery(harness: Harness) -> None:
    """NOTHING AUTO-ACKS. The route writes the receipt; the worker's emit is a
    consequence of that read moving, so it must leave ``receipts`` and
    ``deliveries`` exactly as it found them — the second of those is the mobile
    half of "the phone is not a rung of the local banner ladder" (§2.3).

    An UNREAD conversation is left sitting there on purpose: a receipt write is
    idempotent for a conversation that is already read, so a cell that only
    watched the acked one would stay green under an emit path that acknowledged
    everything it could see.
    """
    token = harness.publish("no-auto-ack")
    harness.publish("still-unread")
    assert len(harness.worker.tick()) == 2
    deliveries = harness.deliveries()

    harness.route_ack("session/no-auto-ack", token, device_id=DEVICE_A)
    after_the_route = harness.receipts()
    records = harness.worker.tick()

    assert [record.kind for record in records] == ["attention"], "a stale completion re-emitted"
    assert harness.receipts() == after_the_route, "the emit path acknowledged something"
    assert harness.deliveries() == deliveries, "the emit path claimed a delivery"
    assert harness.store.state("session/still-unread")["unseen"] is True, "a read was invented"


# -- the durable position -----------------------------------------------------


def test_the_cursor_file_is_private_and_survives_a_restart(harness: Harness) -> None:
    harness.publish("one")
    harness.worker.tick()

    path = state_path(harness.root)
    assert path.name == PUSH_WORKER_STATE_NAME
    assert (path.stat().st_mode & 0o777) == 0o600
    before = harness.cursor()

    harness.restart()
    harness.worker.tick()
    assert harness.cursor() == before


def test_a_corrupt_cursor_file_rebaselines_rather_than_repushing(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """An unreadable position is not a licence to push this machine's history:
    the safe failure is to start from now, and to say so once."""
    harness = Harness(tmp_path, arm=False)
    state_path(tmp_path).write_text("{not json")
    harness.publish("long-ago")

    with caplog.at_level(logging.WARNING, logger=worker_module.__name__):
        assert harness.worker.tick() == []

    assert harness.plane.calls == []
    assert [r for r in caplog.records if "re-baselined" in r.message]
    assert harness.cursor()["publication_cursor"] == 1

    harness.publish("after-the-fault")
    assert len(harness.worker.tick()) == 1


def test_the_worker_never_writes_the_registry_or_the_handle_key_unasked(harness: Harness) -> None:
    """The worker's only writes are its own cursor file and the handle key it
    mints through S2's own function."""
    harness.publish("no-devices")
    harness.worker.tick()

    names = {path.name for path in harness.root.iterdir()}
    assert "mobile-push-devices.json" not in names
    assert {"mobile-push-worker.json", "push-handle.key"} <= names


# -- the daemon owns the loop -------------------------------------------------


def test_an_attention_emit_retries_on_the_wire_interval(tmp_path: Path) -> None:
    """m1: the badge correction obeys the same 60 s cadence as everything else.

    It used to be returned unconditionally, so a refused correction spent its
    three attempts in ~6 s — twenty times the frozen budget, on the one emit
    whose key cannot be re-derived from a record.
    """
    harness = Harness(tmp_path, verdicts=[EmitAccepted(emit_id="e", accepted_at=1)])
    token = harness.publish("acked-elsewhere")
    harness.worker.tick()  # the completion emit, accepted
    harness.store.acknowledge("session/acked-elsewhere", token)

    harness.plane._verdicts = [EmitRefused(status=500)]
    first = harness.worker.tick()
    assert [record.kind for record in first] == ["attention"]
    assert len(harness.plane.calls) == 2

    # Any number of ticks inside the interval must leave the wire alone.
    for _ in range(10):
        harness.clock.advance(TICK_S)
        assert harness.worker.tick() == []
    assert len(harness.plane.calls) == 2

    harness.clock.advance(EMIT_RETRY_INTERVAL_S)
    second = harness.worker.tick()
    assert [record.kind for record in second] == ["attention"]
    assert harness.plane.keys[1] == harness.plane.keys[2], "the same key again"


def test_a_tick_cannot_re_enter_a_pass_in_flight(harness: Harness) -> None:
    """The daemon cuts the scan loose on ``PUSH_TICK_TIMEOUT_S`` and cannot kill
    the thread, so a second pass must be refused rather than interleaved: the
    queue, the cursors and the key space are single-claimant state.

    THE CELL HAS TO GIVE THE NESTED PASS SOMETHING TO DO (review round 2, R2-1).
    It published nothing extra, so the nested tick was a no-op for the wrong
    reason — ``_due`` refused the in-flight item because :meth:`_attempt` stamps
    ``last_attempt_at`` before it calls the transport, which is round 1's m1 fix
    doing its job. The row published from INSIDE the transport is eligible on its
    own (no attempt, no deferral), so a nested pass that ran would emit it; and
    the lock itself is observed from inside the pass, which is the assertion the
    guard actually owns.
    """
    inner: list[list[worker_module.EmitRecord]] = []
    held: list[bool] = []
    nested: list[bool] = []
    plane = harness.plane

    def reentrant(body: Mapping[str, Any], *, idempotency_key: str):
        harness.publish("reentrant-extra")
        held.append(harness.worker.pass_held())
        if not nested:
            # ONE nested pass, and the flag is set BEFORE the call so a transport
            # that is itself driving a pass cannot recurse (which would report a
            # RecursionError instead of the assertion this cell is about).
            nested.append(True)
            inner.append(harness.worker.tick())
        return plane(body, idempotency_key=idempotency_key)

    harness.worker.transport = reentrant
    harness.publish("reentrant")

    records = harness.worker.tick()

    assert len(records) == 1, "the outer pass still emits"
    assert held == [True], "the guard is HELD while the pass runs"
    assert inner == [[]], "the inner pass did nothing at all"
    assert harness.worker.pending() == 0
    assert len(harness.plane.calls) == 1, "and it did not put a second emit on the wire"

    # The row the nested pass would have taken is still ahead of the cursor, so
    # the refusal held it back rather than losing it.
    assert [record.kind for record in harness.worker.tick()] == ["completion"]
    assert len(harness.plane.calls) == 2


def test_the_pass_guard_is_held_only_while_a_pass_runs(harness: Harness) -> None:
    """The discrimination for the cell above.

    ``pass_held()`` has to be a real observation: if the lock were taken for the
    worker's whole life the assertion inside the transport would hold for the
    wrong reason, and the mutant that removes the guard would keep it green.
    """
    assert harness.worker.pass_held() is False, "no pass is running here"
    harness.publish("guard-observation")
    harness.worker.tick()
    assert harness.worker.pass_held() is False, "and none is running afterwards"


def test_the_cursor_file_is_not_rewritten_when_nothing_moved(harness: Harness) -> None:
    """n1: a pass that changes no position must not rename an identical file.

    Measured across a RESTART, which is where the optimisation is armed: a fresh
    worker that reads the file back must know what is already on disk, or its
    first tick rewrites an identical file.
    """
    harness.publish("moves-the-position")
    harness.worker.tick()
    path = state_path(harness.root)

    restarted = harness.restart()
    before = path.stat().st_ino
    assert restarted.tick() == []
    assert path.stat().st_ino == before, "the first pass after a restart rewrote the file"

    harness.publish("moves-it-again")
    assert len(restarted.tick()) == 1
    assert path.stat().st_ino != before, "a real move still lands on disk"


def test_the_daemon_builds_one_session_table(monkeypatch: pytest.MonkeyPatch) -> None:
    """Q-2: ``__init__`` carried the same three assignments twice (a rebase
    artifact), so two ``SessionTable``s were built per daemon."""
    built: list[object] = []
    original = daemon_module.SessionTable

    class Counting(original):  # type: ignore[misc,valid-type]
        def __init__(self) -> None:
            super().__init__()
            built.append(self)

    monkeypatch.setattr(daemon_module, "SessionTable", Counting)
    daemon_module.MobileDaemon(port=0, password="pw")
    assert len(built) == 1, f"one table per daemon, built {len(built)} times"


def test_the_daemon_scan_loop_ticks_the_worker(harness: Harness, tmp_path: Path) -> None:
    """The slice is "in the mobile daemon": the 2 s loop is what runs it."""
    daemon = MobileDaemon(port=0, password="pw", push_worker=harness.worker)
    harness.publish("published-under-the-daemon")

    asyncio.run(daemon._scan_once())

    assert len(harness.plane.calls) == 1


def test_a_worker_fault_costs_one_tick_and_not_the_loop(tmp_path: Path) -> None:
    """A push fault must not take the daemon's scan with it."""

    class Exploding:
        def tick(self) -> list[object]:
            raise RuntimeError("the cloud is a smoking hole")

    daemon = MobileDaemon(port=0, password="pw", push_worker=Exploding())  # type: ignore[arg-type]
    asyncio.run(daemon._scan_once())


# -- the route's half of S6 ---------------------------------------------------


def test_the_seen_route_nudges_the_worker_with_the_acting_device() -> None:
    """The route ACKS and then says which device acted, and on which conversation.

    The worker here is a recorder: what this cell proves is the route's own
    contract (§3.1's additive ``device_id``), which the worker cells above then
    read as §3.2's ``exclude``. Two properties: the field is optional and stays
    optional — a body without it acks exactly as it always has, which is the
    desk/TUI case — and when it IS present it is accepted only as a device of
    this computer, so an arbitrary string cannot reach the cloud's skip list
    (review round 1, n1). Neither row fails the read: the ack is the route's job,
    the nudge is advice.
    """
    sid = "nudge123456"
    directory = config_dir() / "sessions" / sid
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "transcript.jsonl").write_text("")

    device_id = str(
        push_devices.register(
            config_dir(),
            {
                "platform": "ios",
                "token": "apns-token-nudge",
                "environment": "production",
                "app_version": "1.0.0 (12)",
                "install_id": "3f2f0a5e-1c3b-4d6e-8a90-2b7c4d1e5f60",
                "name": "Nudgephone",
            },
        )["device_id"]
    )

    class Recorder:
        """The ``note_ack`` surface, and nothing else."""

        def __init__(self) -> None:
            self.nudged: list[tuple[str, str, int]] = []

        def note_ack(self, *, device_id: str, conversation: str, acknowledged: int) -> None:
            self.nudged.append((device_id, conversation, acknowledged))

    recorder = Recorder()
    daemon = MobileDaemon(
        port=0, password="pw-nudge", push_worker=recorder  # type: ignore[arg-type]
    )
    client = TestClient(build_app(daemon), follow_redirects=False)
    assert client.post("/login", data={"password": "pw-nudge"}).status_code in (200, 303)

    store = AttentionStore()
    route = f"/api/sessions/{sid}/seen"

    def ack(**extra: object) -> int:
        token = str(uuid.uuid4())
        store.publish(f"session/{sid}", token, f"entry-{token[:8]}", "complete")
        status = client.post(route, json={"completion_token": token, **extra}).status_code
        assert store.state(f"session/{sid}")["unseen"] is False, "the ack did not land"
        return status

    assert ack(device_id=device_id) == 200
    assert [entry[:2] for entry in recorder.nudged] == [(device_id, f"session/{sid}")]
    assert recorder.nudged[0][2] == 1, "the nudge did not carry the receipt's watermark"

    # Everything below still acks and still nudges nobody: no field at all (the
    # desk/TUI path), a value that is not a string, an empty one, one past the
    # registry's own field bound, and an id this machine has never seen.
    assert ack() == 200
    assert ack(device_id=17) == 200
    assert ack(device_id="") == 200
    assert ack(device_id="x" * (push_devices.MAX_FIELD_CHARS + 1)) == 200
    assert ack(device_id=str(uuid.uuid4())) == 200
    assert [entry[:2] for entry in recorder.nudged] == [
        (device_id, f"session/{sid}")
    ], "an unknown device was nudged"

    # Q7: what the app's foreground refetch reads is the MACHINE's truth — the
    # conversation is read, the badge is zero, and there is no ghost row left
    # behind by the correction. The push is a doorbell; the read is the record.
    badge = client.get("/api/attention/unread")
    assert badge.status_code == 200
    assert badge.json()["count"] == 0, "the refetch disagrees with the machine"
    assert store.state(f"session/{sid}")["unseen"] is False


# -- desktop gating parity (2026-11-14: "notification spam on every task") ------
#
# The operator: "only notify under the same circumstances that the UI notifies".
# The worker now asks the desktop completion banner's OWN three gates
# (``serving._announce_completion``) on top of the store's ``notify`` flag:
# ``notifications_enabled()``, ``_session_may_announce`` (the listing's
# ``is_user_session`` origin rule) and ``BRIDGE_NOTIFIABLE_KINDS``. Every cell
# below drives the real ``tick`` -> ``_compose`` -> transport path.


def _session_dir(harness: Harness, session_id: str, origin: str | None = None) -> Path:
    from local_operator.resume import mark_session_origin

    directory = harness.root / "sessions" / session_id
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "transcript.jsonl").write_text("")
    if origin is not None:
        mark_session_origin(directory, origin)
    return directory


@pytest.mark.parametrize("origin", ["subagent", "agent-shell", "agent-config"])
def test_a_hidden_agent_session_completion_is_not_pushed(harness: Harness, origin: str) -> None:
    """Gate (b): a session the listings hide never banners on the desktop, so
    it never pushes either — the spam was dozens of these per hour."""
    _session_dir(harness, "delegated", origin)
    harness.publish("delegated")

    assert harness.worker.tick() == []
    assert harness.plane.calls == []
    # Resolved, not deferred: the cursor moves past it.
    assert harness.cursor()["publication_cursor"] == 1


@pytest.mark.parametrize("origin", [None, "fork", "agent-workstream"])
def test_a_user_session_completion_is_pushed(harness: Harness, origin: str | None) -> None:
    """The mirror: the operator's own conversation (no marker) and the listed
    origins still push, exactly as the desktop still banners them."""
    _session_dir(harness, "mine", origin)
    harness.publish("mine")

    assert [record.kind for record in harness.worker.tick()] == ["completion"]
    assert harness.plane.calls[0][1]["type"] == "completion"


def test_a_session_with_no_directory_is_pushed(harness: Harness) -> None:
    """``_session_may_announce``'s own documented answer for a session it
    cannot put the question to is YES, and the worker follows it."""
    harness.publish("no-directory-yet")

    assert [record.kind for record in harness.worker.tick()] == ["completion"]


@pytest.mark.parametrize("kind", ["interrupted", "closed"])
def test_a_kind_the_desktop_never_banners_is_not_pushed(harness: Harness, kind: str) -> None:
    """Gate (c): only ``BRIDGE_NOTIFIABLE_KINDS`` (complete/error/retired)."""
    from local_operator.server.utils.desktop_sessions import BRIDGE_NOTIFIABLE_KINDS

    # Every store kind outside the bridge's set: ``PUSH_KINDS`` minus it.
    assert kind not in BRIDGE_NOTIFIABLE_KINDS
    harness.publish("other-kind", kind=kind)

    assert harness.worker.tick() == []
    assert harness.plane.calls == []
    assert harness.cursor()["publication_cursor"] == 1


@pytest.mark.parametrize("kind", ["complete", "error", "retired"])
def test_every_notifiable_kind_is_pushed(harness: Harness, kind: str) -> None:
    harness.publish("loud", kind=kind)

    assert [record.kind for record in harness.worker.tick()] == ["completion"]


def test_the_notification_kill_switch_refuses_the_push(
    harness: Harness, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Gate (a), both tiers: the env switch, then the ``display.notifications``
    config flag — read through the SAME ``notifications_enabled`` the desktop
    calls."""
    monkeypatch.setenv("LOCAL_OPERATOR_NO_NOTIFICATIONS", "1")
    harness.publish("switched-off")
    assert harness.worker.tick() == []
    assert harness.plane.calls == []

    monkeypatch.delenv("LOCAL_OPERATOR_NO_NOTIFICATIONS")
    from local_operator.tui import notify as notify_module

    monkeypatch.setattr(notify_module, "settings_get", lambda key, default=None: False)
    harness.publish("config-off")
    assert harness.worker.tick() == []
    assert harness.plane.calls == []


@pytest.mark.parametrize(
    "case",
    ["wake-or-monitor-trigger", "no_reply-quiet-end", "proactive-veto"],
)
def test_runs_the_store_marks_quiet_still_never_push(harness: Harness, case: str) -> None:
    """Regression: wake/monitor-only runs, ``no_reply`` quiet ends and the
    proactive veto all reach the store as ``notify=False``
    (``Session._completion_notify``); the parity gates sit AFTER that flag and
    never re-open it, even for a user session with a notifiable kind."""
    _session_dir(harness, case)
    harness.publish(case, notify=False)

    assert harness.worker.tick() == []
    assert harness.plane.calls == []


# -- the count: the listing's number, never the lifetime census (2026-11-14) ---


def _census_history(harness: Harness, conversations: int) -> None:
    """Old, never-acked completions: the shape of a long-lived machine's store."""
    for index in range(conversations):
        harness.publish(f"history-{index}")


def test_an_injected_listing_count_wins_over_the_store_census(tmp_path: Path) -> None:
    """Pre-fix the body said "47502 conversations need you": the census over
    every unacked completion ever published. With the listing count injected
    the body says the badge's number."""
    harness = Harness(tmp_path, arm=False)
    _census_history(harness, 40)
    harness.arm()
    harness.worker = PushWorker(
        store=harness.store,
        transport=harness.plane,
        config_dir=harness.root,
        computer=COMPUTER,
        clock=harness.clock,
        presence=harness.presence,
        live_devices=harness.devices,
        preferences=harness.preferences,
        unread_count=lambda: 3,
    )
    harness.publish("fresh")

    assert [record.kind for record in harness.worker.tick()] == ["completion"]
    body = harness.plane.calls[0][1]
    assert body["count"] == 3
    # The banner prints no count since this PR (operator: descriptive banner,
    # no count line); the number rides the payload's ``count`` field only.
    assert "need" not in body[ALERT_FIELD][ALERT_BODY_FIELD]
    # The negative control: the census this replaces really is the big number.
    assert harness.worker._store_count() == 41


def test_a_degraded_listing_count_drops_the_count_term(tmp_path: Path) -> None:
    """``None`` (the listing could not be read) is not 0 and not the census:
    the wire carries 0 (agent-server requires a non-negative int and no client
    reads it) and the banner makes no count claim at all."""
    harness = Harness(tmp_path, arm=False)
    _census_history(harness, 5)
    harness.arm()
    harness.worker = PushWorker(
        store=harness.store,
        transport=harness.plane,
        config_dir=harness.root,
        computer=COMPUTER,
        clock=harness.clock,
        presence=harness.presence,
        live_devices=harness.devices,
        preferences=harness.preferences,
        unread_count=lambda: None,
    )
    harness.publish("fresh")

    harness.worker.tick()
    body = harness.plane.calls[0][1]
    assert body["count"] == 0
    assert body[ALERT_FIELD][ALERT_BODY_FIELD] == BODIES["complete"]


# -- per-device push preferences: the emit gate --------------------------------
#
# The registry rows are written through the REAL register path
# (``push_devices.register``), and the harness's live-device read is pointed at
# the ids it minted, so these cells exercise the worker's compose path against
# the stored switches exactly as the daemon would.


def _register_device(
    harness: Harness, install_id: str, preferences: Mapping[str, Any] | None
) -> str:
    body: dict[str, Any] = {
        "platform": "ios",
        "token": "ab" * 32,
        "environment": "production",
        "app_version": "1.0.0 (449)",
        "install_id": install_id,
    }
    if preferences is not None:
        body["preferences"] = dict(preferences)
    return str(push_devices.register(harness.root, body)["device_id"])


def _devices_with(harness: Harness, *preferences: Mapping[str, Any] | None) -> list[str]:
    ids = [
        _register_device(harness, str(uuid.UUID(int=index + 1)), chosen)
        for index, chosen in enumerate(preferences)
    ]
    harness.devices.ids = list(ids)
    return ids


def test_completions_off_skips_a_completion_emit(harness: Harness) -> None:
    _devices_with(harness, {"completions": False})
    harness.publish("done", kind="complete")
    records = harness.worker.tick()
    assert harness.plane.calls == [], "no device wants a completion"
    assert [record.accepted for record in records] == [False]
    # Resolved, not held: the cursor moved, so the skipped emit does not
    # return on the next pass or pin later ones.
    assert harness.worker.tick() == []
    assert harness.worker.pending() == 0


def test_errors_off_skips_an_error_but_still_emits_a_complete(harness: Harness) -> None:
    _devices_with(harness, {"errors": False})
    harness.publish("failed", kind="error")
    harness.worker.tick()
    assert harness.plane.calls == []
    harness.publish("finished", kind="complete")
    harness.worker.tick()
    assert [body["kind"] for _key, body in harness.plane.calls] == ["complete"]


def test_retired_rides_the_completions_switch(harness: Harness) -> None:
    """``retired`` is a completion-category kind that is still a push candidate
    (#3989 dropped ``interrupted``/``closed`` from the candidates): errors off
    must not touch it, completions off must."""
    _devices_with(harness, {"errors": False})
    harness.publish("retired-run", kind="retired")
    harness.worker.tick()
    assert [body["kind"] for _key, body in harness.plane.calls] == ["retired"]

    harness.plane.calls.clear()
    _devices_with(harness, {"completions": False})
    harness.publish("retired-again", kind="retired")
    harness.worker.tick()
    assert harness.plane.calls == []


def test_enabled_off_silences_everything_including_attention(harness: Harness) -> None:
    (device,) = _devices_with(harness, {"enabled": False})
    token = harness.publish("muted", kind="complete")
    harness.worker.tick()
    harness.publish("muted-error", kind="error")
    harness.worker.tick()
    assert harness.plane.calls == [], "no completion of any kind"
    # The badge correction an ack produces: the one live device opted out, so
    # nobody is left to wake and the correction is not sent.
    harness.store.acknowledge("session/muted", token)
    harness.worker.tick()
    assert harness.plane.calls == []
    assert device in harness.devices.ids


def test_one_device_on_and_one_off_still_emits(harness: Harness) -> None:
    """The per-computer rule: the cloud fans a completion out to every device
    and the wire forbids ``exclude`` on it, so one device wanting it is enough."""
    _devices_with(harness, {"enabled": False}, None)
    harness.publish("shared", kind="complete")
    harness.worker.tick()
    ((_key, body),) = harness.plane.calls
    assert body["type"] == "completion"
    assert "exclude" not in body, "the completion wire forbids exclude"


def test_attention_excludes_the_disabled_device_and_wakes_the_other(harness: Harness) -> None:
    muted, listening = _devices_with(harness, {"enabled": False}, {"completions": False})
    token = harness.publish("read-elsewhere", kind="complete")
    harness.worker.tick()
    assert harness.plane.calls == [], "neither device wants a completion"
    harness.store.acknowledge("session/read-elsewhere", token)
    harness.worker.tick()
    ((_key, body),) = harness.plane.calls
    assert body["type"] == "attention"
    # Only ``enabled`` governs the silent correction: the device with
    # completions off still gets its badge fixed; the muted one is excluded.
    assert body["exclude"] == [muted]
    assert listening not in body["exclude"]


def test_a_digest_excludes_devices_that_want_none_of_its_kinds(harness: Harness) -> None:
    errors_only, everything = _devices_with(harness, {"completions": False}, None)
    for index in range(worker_module.BURST_LIMIT + 1):
        harness.publish(f"burst-{index}", kind="complete")
    harness.worker.tick()
    ((_key, body),) = [call for call in harness.plane.calls if call[1]["type"] == "digest"]
    assert body["exclude"] == [errors_only]
    assert everything not in body["exclude"]


def test_a_widened_exclude_past_the_cloud_cap_falls_back_to_the_hint_excludes(
    harness: Harness,
) -> None:
    """R1: the cloud refuses more than 10 exclude ids (agent-server
    ``wire.go`` ``validateExclude``: ``exclude/max_10``). Eleven opted-out
    devices plus one wanting device would widen the attention correction to 11
    ids; the emit must still go out, on the per-computer rule, within the cap."""
    ids = _devices_with(harness, *([{"enabled": False}] * 11), None)
    muted, wanting = ids[:11], ids[11]
    token = harness.publish("crowded", kind="complete")
    harness.worker.tick()
    assert [body["type"] for _key, body in harness.plane.calls] == ["completion"]
    # The ack is a muted device's own, so its hint is the one exclude that
    # survives the fallback.
    harness.route_ack("session/crowded", token, device_id=muted[0])
    harness.worker.tick()
    _key, body = harness.plane.calls[-1]
    assert body["type"] == "attention"
    assert len(body["exclude"]) <= worker_module.MAX_EXCLUDE_IDS
    assert body["exclude"] == [muted[0]]
    assert wanting not in body["exclude"]


def test_exactly_ten_widened_excludes_are_all_sent(harness: Harness) -> None:
    """#3991 R2-NIT: the cap's boundary. Ten opted-out devices plus one wanting
    device widen the attention correction to exactly ``MAX_EXCLUDE_IDS`` ids,
    which the cloud accepts, so every one is sent — no fallback below 11."""
    ids = _devices_with(harness, *([{"enabled": False}] * 10), None)
    muted, wanting = ids[:10], ids[10]
    token = harness.publish("ten-muted", kind="complete")
    harness.worker.tick()
    harness.store.acknowledge("session/ten-muted", token)
    harness.worker.tick()
    _key, body = harness.plane.calls[-1]
    assert body["type"] == "attention"
    assert worker_module.MAX_EXCLUDE_IDS == 10
    assert body["exclude"] == sorted(muted)
    assert wanting not in body["exclude"]


def _named_session(harness: Harness, name: str) -> None:
    """A real session directory under the worker's config dir with a title and
    a reply, so a named banner is distinguishable from the generic one."""
    import json as _json

    session = harness.root / "sessions" / name
    session.mkdir(parents=True, exist_ok=True)
    row = {
        "id": "assistant-1",
        "ts": 2.0,
        "type": "message",
        "payload": {"kind": "message", "role": "assistant", "content": [{"text": "Shipped v2."}]},
    }
    (session / "transcript.jsonl").write_text(_json.dumps(row) + "\n", encoding="utf-8")
    (session / "title.json").write_text(
        _json.dumps({"text": "Release prep", "user_set": True, "names": ["Release prep"]}),
        encoding="utf-8",
    )


def test_previews_on_for_every_live_device_names_the_session(
    harness: Harness, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Operator decision 2026-11-14: previews ON by default. One phone that never
    sent ``previews`` and one that sent ``true``: the banner is descriptive."""
    monkeypatch.setattr("local_operator.tui.notify.settings_get", lambda key, default=None: True)
    _devices_with(harness, None, {"previews": True})
    _named_session(harness, "both-on")
    harness.publish("both-on")
    harness.worker.tick()
    ((_key, body),) = harness.plane.calls
    assert body[ALERT_FIELD] == {ALERT_TITLE_FIELD: "Release prep", ALERT_BODY_FIELD: "Shipped v2."}


def test_one_live_device_with_previews_off_makes_the_banner_generic_for_all(
    harness: Harness, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The cloud fans a completion out to every device with no per-device
    ``exclude``, so one phone's "off" is honoured only by a generic banner for
    all of them — with the desktop switch ON, and the emit still sent."""
    monkeypatch.setattr("local_operator.tui.notify.settings_get", lambda key, default=None: True)
    _devices_with(harness, None, {"previews": False})
    _named_session(harness, "one-off")
    harness.publish("one-off")
    harness.worker.tick()
    ((_key, body),) = harness.plane.calls
    assert body[ALERT_FIELD] == {ALERT_TITLE_FIELD: APP_NAME, ALERT_BODY_FIELD: BODIES["complete"]}
    import json as _json

    raw = _json.dumps(body, ensure_ascii=False)
    assert "Release prep" not in raw and "Shipped v2." not in raw


def test_a_revoked_device_with_previews_off_does_not_block_previews(
    harness: Harness, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Only LIVE devices are consulted: a phone that is not in gate 4's list
    receives nothing, so its switch does not decide the others' banner."""
    monkeypatch.setattr("local_operator.tui.notify.settings_get", lambda key, default=None: True)
    live, _gone = _devices_with(harness, None, {"previews": False})
    harness.devices.ids = [live]
    _named_session(harness, "live-only")
    harness.publish("live-only")
    harness.worker.tick()
    ((_key, body),) = harness.plane.calls
    assert body[ALERT_FIELD][ALERT_TITLE_FIELD] == "Release prep"


def test_an_unreadable_registry_fails_closed_to_the_generic_banner(
    harness: Harness, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``_previews_allowed`` answers False when the registry cannot be read: the
    text at stake is kept by the cloud for 14 days, so consent is never assumed."""
    monkeypatch.setattr("local_operator.tui.notify.settings_get", lambda key, default=None: True)

    def corrupt(_config_dir: object, **_kwargs: object) -> tuple[list[str], dict[str, bool]]:
        raise worker_module.mobile_push_devices.PushRegistryCorrupt("corrupt")

    monkeypatch.setattr(worker_module.mobile_push_devices, "preview_snapshot", corrupt)
    assert harness.worker._previews_allowed() is False
    harness.devices.ids = []
    monkeypatch.undo()
    assert harness.worker._previews_allowed() is False, "no live device: never vacuously true"


def test_a_live_device_with_no_preferences_row_counts_as_previews_off(harness: Harness) -> None:
    """N-1 (security review r2): a device live in gate 4 with NO row in the
    registry snapshot — the state a registration racing the gate used to leave —
    makes the banner generic rather than defaulting to "on"."""
    (registered,) = _devices_with(harness, {"previews": True})
    harness.devices.ids = [registered, "device-registered-mid-gate"]
    assert harness.worker._previews_allowed() is False
    harness.devices.ids = [registered]
    assert harness.worker._previews_allowed() is True


def test_a_row_without_a_previews_key_is_still_previews_on(harness: Harness) -> None:
    """The distinction N-1's fix must keep: a row that EXISTS but carries no
    ``previews`` key (an older app's register, or none of the switches sent) is
    default-ON per the operator's rule — only a missing ROW is off."""
    _devices_with(harness, None, {"enabled": True, "completions": True})
    assert harness.worker._previews_allowed() is True


def test_the_production_preview_gate_reads_the_registry_once(
    harness: Harness, monkeypatch: pytest.MonkeyPatch
) -> None:
    """N-1: with gate 4 NOT injected, the live list and the switches come from
    one registry load, so no registration can land between them."""
    expires = int(time.time()) + 3600

    def register(install: int, preferences: dict[str, bool] | None) -> None:
        body: dict[str, Any] = {
            "platform": "ios",
            "token": "ab" * 32,
            "environment": "production",
            "app_version": "1.0.0 (449)",
            "install_id": str(uuid.UUID(int=install)),
        }
        if preferences is not None:
            body["preferences"] = preferences
        push_devices.register(harness.root, body, credential_expires_at=expires)

    register(7, None)
    register(8, {"previews": False})
    worker = PushWorker(
        store=harness.store,
        transport=harness.plane,
        config_dir=harness.root,
        computer=COMPUTER,
        clock=harness.clock,
        presence=harness.presence,
    )
    loads: list[object] = []
    real_load = push_devices._load

    def counting_load(config_dir: Path) -> list[dict[str, Any]]:
        loads.append(config_dir)
        return real_load(config_dir)

    monkeypatch.setattr(push_devices, "_load", counting_load)
    assert worker._previews_allowed() is False, "the live phone with previews off decides"
    assert len(loads) == 1
    register(8, {"previews": True})
    assert worker._previews_allowed() is True


def test_a_widened_exclude_past_the_cap_with_no_hint_sends_no_exclude(
    harness: Harness,
) -> None:
    ids = _devices_with(harness, *([{"enabled": False}] * 11), None)
    token = harness.publish("crowded-desk", kind="complete")
    harness.worker.tick()
    harness.store.acknowledge("session/crowded-desk", token)
    harness.worker.tick()
    _key, body = harness.plane.calls[-1]
    assert body["type"] == "attention"
    assert "exclude" not in body, "a desk ack has no hint, so nothing is excluded"
    assert len(ids) == 12


def test_a_revoked_row_never_counts_as_a_device_that_wants_a_push(harness: Harness) -> None:
    """Main's unpair path (``push_devices.revoke_linked``) tombstones the linked
    push row with ``revoked_at``. Read through the REAL gate-4 list
    (``_live_device_ids``, not the harness stub): the revoked row has every
    switch on, the live one has completions off, so no completion goes out."""
    import json

    expires = int(time.time()) + 3600
    revoked = str(
        push_devices.register(
            harness.root,
            {
                "platform": "ios",
                "token": "ab" * 32,
                "environment": "production",
                "app_version": "1.0.0 (449)",
                "install_id": str(uuid.UUID(int=1)),
            },
            credential_expires_at=expires,
        )["device_id"]
    )
    live = str(
        push_devices.register(
            harness.root,
            {
                "platform": "ios",
                "token": "cd" * 32,
                "environment": "production",
                "app_version": "1.0.0 (449)",
                "install_id": str(uuid.UUID(int=2)),
                "preferences": {"completions": False},
            },
            credential_expires_at=expires,
        )["device_id"]
    )
    # Link the first row to an operator device as a proven register would, so
    # the tombstone comes from the unpair path itself rather than a stand-in.
    path = push_devices.store_path(harness.root)
    store = json.loads(path.read_text())
    for record in store["devices"]:
        if record["device_id"] == revoked:
            record["operator_device_id"] = "op-device-1"
    path.write_text(json.dumps(store))
    assert push_devices.revoke_linked(harness.root, "op-device-1") == [revoked]

    harness.worker._live_devices = harness.worker._live_device_ids
    assert harness.worker._live_devices() == [live]
    harness.publish("after-unpair", kind="complete")
    harness.worker.tick()
    assert harness.plane.calls == [], "the revoked all-on row was counted as wanting it"


def test_no_registry_means_every_device_wants_everything(harness: Harness) -> None:
    """The pre-preferences behaviour: the harness's default devices have no rows."""
    harness.publish("plain", kind="error")
    harness.worker.tick()
    assert [body["kind"] for _key, body in harness.plane.calls] == ["error"]


def test_notification_cursor_upgrade_preserves_attention_cursors_without_replaying_backlog(
    tmp_path: Path,
) -> None:
    """An existing state file missing notification_cursor seeds from high_water()
    without re-baselining publication_cursor/supersede_cursor/attention_sequence."""
    import json

    from local_operator.notifications.store import NotificationStore

    h = Harness(tmp_path)
    notif = NotificationStore(h.root)
    old_item = notif.notify(
        session_id="aaaabbbbcccc",
        title="Historical alert",
        body_md="Old backlog",
        priority="high",
    )
    # Write a legacy state file lacking notification_cursor while keeping an
    # unpushed attention.db completion after publication_cursor.
    tok = h.publish("pending-before-upgrade", kind="complete")
    assert tok
    legacy_state = {
        "publication_cursor": 0,
        "supersede_cursor": 0,
        "attention_sequence": 7,
        "enabled_at": 100.0,
        "digest_window": None,
    }
    state_path(h.root).write_text(json.dumps(legacy_state), encoding="utf-8")

    restarted = h.restart()
    restarted.tick()
    # The pending attention.db completion was NOT lost by re-baselining,
    # attention_sequence stayed 7, and the historical high-priority inbox item
    # was NOT replayed.
    assert [body["kind"] for _k, body in h.plane.calls] == ["complete"]
    assert "urgency" not in h.plane.calls[0][1]
    saved = h.cursor()
    assert saved["attention_sequence"] == 7
    assert saved["notification_cursor"] == old_item.seq

    # A NEW high-priority item written after upgrade DOES push immediately.
    fresh = notif.notify(
        session_id="aaaabbbbcccc",
        title="Fresh alert",
        body_md="Act now",
        priority="high",
    )
    restarted.tick()
    assert len(h.plane.calls) == 2
    key, body = h.plane.calls[-1]
    assert body["kind"] == "urgent"
    assert body["urgency"] == "high"
    assert body["completion_token"] == f"notif:{fresh.item_id}:r1"
    assert key == worker_module.notification_emit_key(fresh.item_id, 1)


def test_high_priority_notifications_emit_gates_and_urgent_while_excluding_remote_and_normal(
    harness: Harness,
) -> None:
    """gate:approval:*, gate:ask:*, and explicit agent notify(priority='high') emit
    with urgency='high'; remote-*, team-bridge-*, and normal/low rows are excluded."""
    from local_operator.notifications.store import NotificationStore

    notif = NotificationStore(harness.root)
    sid = "111122223333"
    # Baseline first so cursor starts at 0 before these items arrive
    harness.worker.tick()
    approval = notif.notify(
        session_id=sid,
        title="bash: rm -rf build",
        body_md="Input required",
        priority="high",
        key="gate:approval:w1",
        agent_budget=False,
    )
    ask = notif.notify(
        session_id=sid,
        title="Pick deployment region",
        body_md="Input required",
        priority="high",
        key="gate:ask:w2",
        agent_budget=False,
    )
    urgent = notif.notify(
        session_id=sid,
        title="Disk 98% full",
        body_md="Partition /var almost exhausted",
        priority="high",
    )
    # Excluded rows
    notif.notify(
        session_id=sid,
        title="Normal notice",
        body_md="FYI",
        priority="normal",
    )
    notif.notify(
        session_id=sid,
        title="Remote alert",
        body_md="Owned by peer",
        priority="high",
        key="remote-notice:peer1:sess1:n1",
        agent_budget=False,
    )
    notif.notify(
        session_id=sid,
        title="Bridge alert",
        body_md="Owned by Team Bridge",
        priority="high",
        key="team-bridge-hold:1",
        agent_budget=False,
    )

    harness.worker.tick()
    assert [
        (b["kind"], b.get("urgency"), b["completion_token"]) for _k, b in harness.plane.calls
    ] == [
        ("approval", "high", f"notif:{approval.item_id}:r1"),
        ("ask", "high", f"notif:{ask.item_id}:r1"),
        ("urgent", "high", f"notif:{urgent.item_id}:r1"),
    ]


def test_keyed_urgent_notification_respects_30m_cooldown_while_gates_bypass(
    harness: Harness,
) -> None:
    """Keyed watcher updates (revision > 1) obey the 30-min per-item cooldown."""
    from local_operator.notifications.store import NotificationStore

    notif = NotificationStore(harness.root)
    sid = "222233334444"
    harness.worker.tick()

    first = notif.notify(
        session_id=sid,
        title="Latency spike",
        body_md="p99=1200ms",
        priority="high",
        key="watch:p99",
    )
    harness.worker.tick()
    assert len(harness.plane.calls) == 1
    assert harness.plane.calls[0][1]["completion_token"] == f"notif:{first.item_id}:r1"

    # Revision 2 five minutes later is suppressed by cooldown
    harness.clock.advance(300.0)
    notif.notify(
        session_id=sid,
        title="Latency spike",
        body_md="p99=1300ms",
        priority="high",
        key="watch:p99",
    )
    harness.worker.tick()
    assert len(harness.plane.calls) == 1

    # Distinct gate parks bypass cooldown even immediately
    gate = notif.notify(
        session_id=sid,
        title="bash: restart",
        body_md="Input required",
        priority="high",
        key="gate:approval:w99",
        agent_budget=False,
    )
    harness.worker.tick()
    assert len(harness.plane.calls) == 2
    assert harness.plane.calls[-1][1]["completion_token"] == f"notif:{gate.item_id}:r1"

    # Revision 3 after 30 min cooldown elapses emits again
    harness.clock.advance(worker_module.NOTIFICATION_PUSH_COOLDOWN_S)
    third = notif.notify(
        session_id=sid,
        title="Latency spike",
        body_md="p99=2500ms",
        priority="high",
        key="watch:p99",
    )
    harness.worker.tick()
    assert len(harness.plane.calls) == 3
    assert harness.plane.calls[-1][1]["completion_token"] == f"notif:{third.item_id}:r3"


def test_deferred_notification_cancels_when_read_dismissed_or_attending_gate(
    harness: Harness,
) -> None:
    """Read/dismissed deferred inbox items emit nothing when presence lapses;
    parked gates while attending the same session suppress immediately."""
    from local_operator.notifications.store import NotificationStore

    notif = NotificationStore(harness.root)
    sid = "333344445555"
    harness.presence.attended = True
    harness.worker.tick()

    # Gate while attending that exact session on an active desk -> suppressed immediately
    harness.viewing = sid
    notif.notify(
        session_id=sid,
        title="bash: ls",
        body_md="Input required",
        priority="high",
        key="gate:approval:w-attending",
        agent_budget=False,
    )
    harness.worker.tick()
    assert harness.plane.calls == []
    assert harness.worker.pending() == 0

    # Deferred gate dismissed before desk goes away -> cancelled before sending
    harness.viewing = ""
    gate = notif.notify(
        session_id=sid,
        title="bash: deploy",
        body_md="Input required",
        priority="high",
        key="gate:approval:w-deferred",
        agent_budget=False,
    )
    urgent = notif.notify(
        session_id=sid,
        title="Check metrics",
        body_md="Error rate rose",
        priority="high",
    )
    harness.worker.tick()
    assert harness.plane.calls == []
    assert harness.worker.pending() == 2

    notif.apply("dismiss", ids=[(gate.item_id, gate.revision)])
    notif.apply("read", ids=[(urgent.item_id, urgent.revision)])
    harness.presence.attended = False
    harness.worker.tick()
    # Cancelled deferred items emit NO notification/completion banner. Reading
    # and dismissing inbox rows DOES queue a silent ``attention`` reconcile wake
    # (``type='attention'``, no ``alert``) so other devices clear their trays.
    assert [b for _k, b in harness.plane.calls if b["type"] != "attention"] == []
    assert all("alert" not in b for _k, b in harness.plane.calls)
    assert harness.worker.pending() == 0


def test_urgent_items_are_never_folded_into_baseline_digest_and_route_under_attention(
    harness: Harness,
) -> None:
    """High-priority pushes (notifications.db, needs_user=True, kind='error') never
    fold into a baseline digest, and notifications.db items ignore completions=False."""
    from local_operator.notifications.store import NotificationStore

    _devices_with(harness, {"completions": True, "attention": "away", "errors": True})
    notif = NotificationStore(harness.root)
    harness.worker.tick()

    # 5 baseline completions (exceeds BURST_LIMIT=3 -> 1 baseline digest)
    for i in range(worker_module.BURST_LIMIT + 2):
        harness.publish(f"base-{i}", kind="complete")
    # 1 error completion (urgency="high")
    harness.publish("err-1", kind="error")
    # 1 needs_user=True completion (wire kind="ask", urgency="high")
    harness.store.publish(
        "session/ask-end",
        str(uuid.uuid4()),
        "a-1",
        "complete",
        needs_user=True,
    )
    # 1 high-priority inbox notification (wire kind="urgent", urgency="high")
    notif.notify(
        session_id="444455556666",
        title="Urgent ping",
        body_md="Look now",
        priority="high",
    )

    harness.worker.tick()
    emitted = [(b["type"], b.get("kind"), b.get("urgency")) for _k, b in harness.plane.calls]
    assert ("completion", "urgent", "high") in emitted
    assert ("completion", "error", "high") in emitted
    assert ("completion", "ask", "high") in emitted
    assert ("digest", None, None) in emitted
    assert len(emitted) == 4

    # Turning completions OFF still routes notifications.db items under attention
    h2_calls_before = len(harness.plane.calls)
    _devices_with(harness, {"completions": False, "attention": "away"})
    notif.notify(
        session_id="444455556666",
        title="Still reaches phone",
        body_md="Completions off",
        priority="high",
    )
    harness.worker.tick()
    assert len(harness.plane.calls) == h2_calls_before + 1
    assert harness.plane.calls[-1][1]["kind"] == "urgent"

    # Turning attention="never" suppresses them
    _devices_with(harness, {"completions": True, "attention": "never"})
    notif.notify(
        session_id="444455556666",
        title="Muted by attention=never",
        body_md="Silent",
        priority="high",
    )
    harness.worker.tick()
    assert len(harness.plane.calls) == h2_calls_before + 1


def test_secret_gate_ask_notification_never_leaks_transcript_prose_with_previews_on(
    harness: Harness, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A redacted secret ``gate:ask`` row (``title=BODIES['ask']``) with
    ``previews=True`` and a populated ``transcript.jsonl`` emits the clean
    empty-detail copy and NEVER leaks prior assistant transcript prose."""
    from local_operator.notifications.store import NotificationStore

    monkeypatch.setattr("local_operator.tui.notify.settings_get", lambda _key, _default=None: True)
    _devices_with(harness, {"previews": True, "attention": "away"})
    sid = "555566667777"
    session_dir = harness.root / "sessions" / sid
    session_dir.mkdir(parents=True, exist_ok=True)
    secret_prose = "TOP-SECRET-TRANSCRIPT-DO-NOT-LEAK"
    (session_dir / "transcript.jsonl").write_text(
        json.dumps(
            {
                "id": "a-1",
                "ts": 1.0,
                "type": "message",
                "payload": {
                    "kind": "message",
                    "role": "assistant",
                    "content": [{"text": secret_prose}],
                },
            }
        )
        + "\n",
        encoding="utf-8",
    )
    (session_dir / "title.json").write_text(
        json.dumps({"text": "Secret deploy", "user_set": True, "names": ["Secret deploy"]}),
        encoding="utf-8",
    )

    notif = NotificationStore(harness.root)
    harness.worker.tick()
    notif.notify(
        session_id=sid,
        title=BODIES["ask"],
        body_md="Input required",
        priority="high",
        key="gate:ask:secret-prompt",
        agent_budget=False,
    )
    harness.worker.tick()

    assert len(harness.plane.calls) == 1
    body = harness.plane.calls[0][1]
    assert body["kind"] == "ask"
    assert body[ALERT_FIELD] == {
        ALERT_TITLE_FIELD: "Secret deploy",
        ALERT_BODY_FIELD: "Question waiting. Open to answer.",
    }
    assert secret_prose not in json.dumps(body)


def test_notification_cursor_advances_across_non_high_and_already_read_tails(
    harness: Harness,
) -> None:
    """When ``high_priority_since_with_high_water`` drains empty over trailing
    normal or already-read rows, ``notification_cursor`` advances to
    ``high_water`` instead of rescanning the quiet tail every tick."""
    from local_operator.notifications.store import NotificationStore

    notif = NotificationStore(harness.root)
    sid = "666677778888"
    harness.worker.tick()
    assert harness.cursor()["notification_cursor"] == 0

    for idx in range(4):
        notif.notify(
            session_id=sid,
            title=f"Quiet normal {idx}",
            body_md="FYI",
            priority="normal",
        )
    already_read = notif.notify(
        session_id=sid,
        title="High already read",
        body_md="Handled",
        priority="high",
    )
    notif.apply("read", ids=[(already_read.item_id, already_read.revision)])
    hw = notif.high_water()
    assert hw >= 6

    harness.worker.tick()
    assert harness.plane.calls == []
    assert harness.cursor()["notification_cursor"] == hw

    # A subsequent high-priority row still emits cleanly and advances past it.
    urgent = notif.notify(
        session_id=sid,
        title="Real urgent",
        body_md="Needs action",
        priority="high",
    )
    harness.worker.tick()
    assert len(harness.plane.calls) == 1
    assert harness.plane.calls[0][1]["completion_token"] == f"notif:{urgent.item_id}:r1"
    assert harness.cursor()["notification_cursor"] == notif.high_water()


# -- cross-device inbox read/dismiss sync (silent attention invalidation) -----


def test_inbox_read_sync_baselines_preexisting_items_without_burst(tmp_path: Path) -> None:
    """Items already in notifications.db at enablement never produce a burst of
    historical ``attention`` emits on startup or on quiet follow-up ticks."""
    from local_operator.notifications.store import NotificationStore

    notif = NotificationStore(tmp_path)
    notif.notify(session_id="aaaabbbbcccc", title="Normal before", priority="normal")
    notif.notify(session_id="aaaabbbbcccc", title="High before", priority="high")

    # Harness.arm() asserts the enabling tick returns zero records.
    h = Harness(tmp_path)
    assert h.plane.calls == []
    assert h.cursor()["inbox_read_cursor"] == notif.high_water()
    assert h.worker.tick() == []
    assert h.plane.calls == []


def test_inbox_read_sync_desktop_read_on_preexisting_item_emits_silent_attention(
    tmp_path: Path,
) -> None:
    """A desktop read on an item created BEFORE the worker started is seen as a
    state CHANGE (not a first-sighting baseline) on its first move, emits ONE
    silent ``attention`` wake with accurate ``count`` and no ``alert``/``exclude``,
    and does not repeat on quiet ticks."""
    from local_operator.notifications.store import NotificationStore

    notif = NotificationStore(tmp_path)
    item = notif.notify(session_id="aaaabbbbcccc", title="Pre-existing", priority="normal")
    store = AttentionStore(tmp_path / "attention.db")
    plane = ControlPlane()
    count_box = [4]
    worker = PushWorker(
        store=store,
        transport=plane,
        config_dir=tmp_path,
        computer=COMPUTER,
        clock=Clock(),
        presence=Presence(False),
        live_devices=Devices(True),
        unread_count=lambda: count_box[0],
        preferences=lambda: {},
    )
    assert worker.tick() == [], "baseline over a pre-existing unread item emits nothing"

    # Simulate the desktop process writing straight into notifications.db.
    desktop_store = NotificationStore(tmp_path)
    count_box[0] = 2
    result = desktop_store.apply("read", ids=[(item.item_id, item.revision)])
    assert result.changed == [item.item_id]

    records = worker.tick()
    assert [r.kind for r in records] == [worker_module.EVENT_ATTENTION]
    assert len(plane.calls) == 1
    key, body = plane.calls[0]
    assert key == attention_emit_key(1)
    assert body["type"] == "attention"
    assert body["computer"] == COMPUTER
    assert body["count"] == 2
    assert "alert" not in body
    assert "conversation" not in body
    assert "exclude" not in body
    assert worker.pending() == 0
    saved_cursor = json.loads(state_path(tmp_path).read_text())["inbox_read_cursor"]
    assert saved_cursor == desktop_store.high_water()

    # Quiet ticks after delivery do not re-emit.
    assert worker.tick() == []
    assert worker.tick() == []
    assert len(plane.calls) == 1


def test_inbox_read_sync_dismiss_unread_and_non_state_writes(tmp_path: Path) -> None:
    """Dismiss/undismiss/unread transitions each emit once; new item creation,
    content edits to still-unread items, and already-read repeats emit nothing."""
    from local_operator.notifications.store import NotificationStore

    h = Harness(tmp_path)
    notif = NotificationStore(tmp_path)
    sid = "ddddeeeeffff"

    def attention_calls() -> list[dict[str, Any]]:
        return [body for _k, body in h.plane.calls if body["type"] == "attention"]

    # New low item after baseline: creation is recorded as baseline, no attention.
    item = notif.notify(sid, title="Low note", key="low-key", priority="low")
    assert h.worker.tick() == []

    # Content update on a still-unread item (read_rev=0 -> revision=2): still
    # boolean-unread and undismissed, so NO attention wake (only read/dismiss move it).
    updated = notif.notify(sid, title="Low note edited", key="low-key", priority="low")
    assert updated.revision == 2
    assert h.worker.tick() == []
    assert attention_calls() == []

    # dismiss -> attention #1
    assert notif.apply("dismiss", ids=[(item.item_id, 2)]).changed == [item.item_id]
    h.worker.tick()
    assert len(attention_calls()) == 1

    # undismiss -> attention #2
    assert notif.apply("undismiss", ids=[(item.item_id, 2)]).changed == [item.item_id]
    h.worker.tick()
    assert len(attention_calls()) == 2

    # read -> attention #3; immediate repeat read is skipped and emits nothing.
    assert notif.apply("read", ids=[(item.item_id, 2)]).changed == [item.item_id]
    h.worker.tick()
    assert len(attention_calls()) == 3
    repeat = notif.apply("read", ids=[(item.item_id, 2)])
    assert repeat.changed == [] and repeat.skipped[0]["reason"] == "already"
    h.clock.advance(60.0)
    assert h.worker.tick() == []
    assert len(attention_calls()) == 3

    # unread -> attention #4
    assert notif.apply("unread", ids=[(item.item_id, 2)]).changed == [item.item_id]
    h.worker.tick()
    assert len(attention_calls()) == 4


def test_inbox_read_cursor_upgrade_and_validation(tmp_path: Path) -> None:
    """A cursor file without ``inbox_read_cursor`` loads cleanly, baselines from
    the current store high_water without replaying history, and still catches
    subsequent desktop reads on pre-existing unread items."""
    from local_operator.mobile.push_worker import WorkerCursors
    from local_operator.notifications.store import NotificationStore

    notif = NotificationStore(tmp_path)
    pre = notif.notify(session_id="aaaabbbbcccc", title="Urgent before upgrade", priority="high")
    h = Harness(tmp_path, arm=False)
    legacy_state = {
        "publication_cursor": 0,
        "supersede_cursor": 0,
        "attention_sequence": 7,
        "enabled_at": 100.0,
        # Pin notification_cursor at current high_water so section 2b does not
        # itself push ``pre`` — isolating the inbox_read_cursor upgrade under test.
        "notification_cursor": notif.high_water(),
        "digest_window": None,
    }
    state_path(tmp_path).write_text(json.dumps(legacy_state), encoding="utf-8")

    restarted = h.restart()
    assert restarted.tick() == [], "upgrade baselines inbox_read_cursor without a burst"
    saved = h.cursor()
    assert saved["inbox_read_cursor"] == notif.high_water()
    assert saved["notification_cursor"] == notif.high_water()
    assert saved["attention_sequence"] == 7

    # A desktop read of the pre-existing unread item after upgrade IS detected.
    desktop_store = NotificationStore(tmp_path)
    desktop_store.apply("read", ids=[(pre.item_id, pre.revision)])
    restarted.tick()
    att = [body for _k, body in h.plane.calls if body["type"] == "attention"]
    assert len(att) == 1 and "alert" not in att[0]

    # Serialization round-trip and strict validation (mirrors notification_cursor).
    cursor = restarted._cursors
    assert (
        WorkerCursors.from_json(cursor.as_json()).inbox_read_cursor == cursor.inbox_read_cursor == 2
    )
    for bad in (-1, True, "5", None):
        with pytest.raises(ValueError):
            WorkerCursors.from_json({**cursor.as_json(), "inbox_read_cursor": bad})


def test_inbox_read_sync_preserves_ack_nudge_exclude_and_combines_safely(
    harness: Harness,
) -> None:
    """Attention.db ack nudges keep their exact ``exclude`` when alone; when an
    inbox read moves in the same pass, ``exclude`` is omitted so no device that
    missed the inbox change is subtracted."""
    from local_operator.notifications.store import NotificationStore

    token = harness.publish("nudge-ack", kind="complete")
    harness.worker.tick()
    harness.plane.calls.clear()

    # Ack-only pass with a device hint: exact exclude=[DEVICE_A], unchanged.
    harness.route_ack("session/nudge-ack", token, device_id=DEVICE_A)
    harness.worker.tick()
    att = [body for _k, body in harness.plane.calls if body["type"] == "attention"]
    assert len(att) == 1 and att[0]["exclude"] == [DEVICE_A]

    # Now a second ack (with hint) PLUS an inbox read in the same pass.
    harness.plane.calls.clear()
    token2 = harness.publish("nudge-ack-2", kind="complete")
    harness.worker.tick()
    harness.plane.calls.clear()
    notif = NotificationStore(harness.root)
    inbox_item = notif.notify("aaaabbbbcccc", title="inbox item", priority="normal")
    harness.worker.tick()  # baseline the new inbox item's (unread) state first
    harness.route_ack("session/nudge-ack-2", token2, device_id=DEVICE_A)
    notif.apply("read", ids=[(inbox_item.item_id, inbox_item.revision)])
    harness.worker.tick()
    att = [body for _k, body in harness.plane.calls if body["type"] == "attention"]
    assert len(att) == 1
    assert "exclude" not in att[0] and "alert" not in att[0]


def test_inbox_read_sync_retries_unaccepted_attention_under_same_key(tmp_path: Path) -> None:
    """Advancing ``inbox_read_cursor`` never drops retry accounting: a refused
    ``attention`` emit stays in ``_pending`` and retries under its SAME key."""
    from local_operator.notifications.store import NotificationStore

    notif = NotificationStore(tmp_path)
    item = notif.notify(session_id="aaaabbbbcccc", title="Retry me", priority="normal")
    plane = ControlPlane(
        verdicts=[EmitRefused(status=503), EmitAccepted(emit_id="e", accepted_at=1)]
    )
    clock = Clock()
    worker = PushWorker(
        store=AttentionStore(tmp_path / "attention.db"),
        transport=plane,
        config_dir=tmp_path,
        computer=COMPUTER,
        clock=clock,
        presence=Presence(False),
        live_devices=Devices(True),
        preferences=lambda: {},
    )
    assert worker.tick() == []
    NotificationStore(tmp_path).apply("read", ids=[(item.item_id, item.revision)])

    first = worker.tick()
    assert len(first) == 1 and not first[0].accepted
    assert worker.pending() == 1
    assert worker._cursors.inbox_read_cursor == notif.high_water()

    # Before the retry interval elapses no new attempt is made.
    assert worker.tick() == []
    assert len(plane.calls) == 1

    clock.advance(worker_module.EMIT_RETRY_INTERVAL_S)
    retried = worker.tick()
    assert len(retried) == 1 and retried[0].accepted
    assert len(plane.calls) == 2
    assert plane.keys[0] == plane.keys[1], "retry reuses one idempotency key"
    assert worker.pending() == 0
