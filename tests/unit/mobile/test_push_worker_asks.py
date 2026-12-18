"""Push-on-raise: an ask pushes when it is RAISED, not when the run ends.

Before this, a queued ask (``asks/``) reached the phone only through the
end-of-run completion of a run that ended waiting (``needs_user``), so a question
raised mid-run never pushed. The worker now reads the derived ask index on every
pass and sends ONE push per ask, keyed on the ask's identity.

The rules pinned here:

1. one push per ask, carrying the conversation and the first question, and the ask
   id in ``completion_token`` (no new payload field: the cloud is ``extra="forbid"``);
2. two asks in a row are two pushes (high-priority items spend no burst budget);
3. held while the desktop is attended (PHONE <= DESKTOP), EXCEPT an Urgent ask;
4. an ask that is withdrawn, answered or timed out before it is emitted never pushes;
5. no duplicate across a restart, a replayed index, or the end-of-run path.

The ask index is written the way ``AskQueue._refresh`` writes it
(``asks.store.write_entry``); every id here is synthetic.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from local_operator.asks import store as ask_store
from local_operator.mobile import push_handles
from local_operator.mobile import push_worker as worker_module
from local_operator.mobile.push_payload import ask_emit_key, completion_emit_key
from local_operator.mobile.push_worker import (
    ASK_PUSHED,
    ASK_SKIPPED,
    EmitRefused,
    state_path,
)
from tests.unit.mobile.test_push_worker import COMPUTER, TICK_S, Harness, _devices_with
from tests.unit.mobile.test_push_worker_desk import BEAT_S, DeskHarness

HOUR_MS = 3600 * 1000
QUESTION = "Which branch should I merge?"


@pytest.fixture(autouse=True)
def _desktop_notifications_on(monkeypatch: pytest.MonkeyPatch) -> None:
    """Same opt-in as ``test_push_worker``: the transport here is in-memory."""
    monkeypatch.delenv("LOCAL_OPERATOR_NO_NOTIFICATIONS", raising=False)


class Asks:
    """The ask index as the queue writes it, one session at a time."""

    def __init__(self, harness: Harness) -> None:
        self.harness = harness
        self.rows: dict[str, list[dict[str, Any]]] = {}

    def raise_ask(
        self,
        session_id: str,
        ask_id: str,
        *,
        question: str = QUESTION,
        urgent: bool = False,
        secret: bool = False,
        expires_in_ms: int = HOUR_MS,
        status: str = "open",
    ) -> None:
        (self.harness.root / "sessions" / session_id).mkdir(parents=True, exist_ok=True)
        now = ask_store.now_ms()
        self.rows.setdefault(session_id, []).append(
            {
                "ask_id": ask_id,
                "created_at": now,
                "expires_at": now + expires_in_ms,
                "timeout_s": 600 if urgent else 3600,
                "urgent": urgent,
                "status": status,
                "delivered": False,
                "questions": [
                    {"id": "q1", "question": question, "secret": secret},
                    {"id": "q2", "question": "A second question that is never pushed"},
                ],
            }
        )
        self._write(session_id)

    def settle(self, session_id: str, ask_id: str, status: str) -> None:
        """The ask left ``open`` (answered, withdrawn...): the index heals."""
        for row in self.rows[session_id]:
            if row["ask_id"] == ask_id:
                row["status"] = status
        self._write(session_id)

    def _write(self, session_id: str) -> None:
        ask_store.write_entry(
            self.harness.root, session_id, cwd="/tmp/synthetic", asks=self.rows[session_id]
        )


@pytest.fixture()
def harness(tmp_path: Path) -> Harness:
    return Harness(tmp_path)


@pytest.fixture()
def asks(harness: Harness) -> Asks:
    return Asks(harness)


def _ledger(harness: Harness) -> dict[str, list[Any]]:
    return harness.cursor()["asks"]


def _tick(harness: Harness) -> None:
    harness.clock.advance(TICK_S)
    harness.worker.tick()


def _ask_calls(harness: Harness) -> list[tuple[str, dict[str, Any]]]:
    return [
        (key, body)
        for key, body in harness.plane.calls
        if str(body.get("completion_token", "")).startswith("ask:")
    ]


# -- one push per ask ----------------------------------------------------------


def test_an_ask_pushes_once_when_raised_with_its_conversation_and_first_question(
    harness: Harness, asks: Asks, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Both consents the alert needs: the desktop's name switch, and a real
    # registry row per live phone (a bare stub id reads as previews off).
    monkeypatch.setattr("local_operator.tui.notify.settings_get", lambda key, default=None: True)
    _devices_with(harness, None, None)
    asks.raise_ask("s-run", "a-3f07")
    harness.worker.tick()

    [(key, body)] = harness.plane.calls
    assert key == ask_emit_key("s-run", "a-3f07")
    assert body["type"] == "completion"
    assert body["kind"] == "ask"
    assert body["urgency"] == "high"
    assert body["completion_token"] == "ask:a-3f07"
    assert body["computer"] == COMPUTER
    assert body["conversation"] == push_handles.conversation_handles(harness.root, ["s-run"])[0]
    assert QUESTION in body["alert"]["body"]
    assert "never pushed" not in json.dumps(body), "only the FIRST question is named"
    # No field the cloud (extra="forbid") does not already accept.
    assert set(body) <= {
        "v",
        "type",
        "computer",
        "conversation",
        "completion_token",
        "kind",
        "emit_id",
        "count",
        "alert",
        "sound",
        "sound_custom",
        "urgency",
    }
    assert _ledger(harness)["s-run/a-3f07"][0] == ASK_PUSHED

    for _ in range(3):
        _tick(harness)
    assert len(harness.plane.calls) == 1, "a settled ask is never pushed again"


def test_a_secret_question_is_never_named_on_the_lock_screen(
    harness: Harness, asks: Asks, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Previews fully ON, so the only thing hiding the question is the secret rule.
    monkeypatch.setattr("local_operator.tui.notify.settings_get", lambda key, default=None: True)
    _devices_with(harness, None, None)
    asks.raise_ask("s-key", "a-3f07", question="Paste your OpenAI key", secret=True)
    harness.worker.tick()

    [(_key, body)] = harness.plane.calls
    assert "OpenAI" not in json.dumps(body)
    assert body["kind"] == "ask"


def test_two_asks_in_a_row_are_two_pushes_never_a_digest(harness: Harness, asks: Asks) -> None:
    """High-priority items are exempt from the burst window and the digest, the
    same as a gate or an error: five asks are five pushes in one pass."""
    asks.raise_ask("s-one", "a-3f07")
    asks.raise_ask("s-one", "a-9a2c", question="And the second?")
    for number in range(3):
        asks.raise_ask(f"s-more-{number}", f"a-100{number}")
    harness.worker.tick()

    assert len(harness.plane.calls) == 5
    assert {body["type"] for _k, body in harness.plane.calls} == {"completion"}
    assert len({key for key, _b in harness.plane.calls}) == 5


# -- the desktop hold ---------------------------------------------------------


def test_an_ask_is_held_while_the_desktop_is_attended_then_released_once(tmp_path: Path) -> None:
    harness = Harness(tmp_path, attended=True)
    asks = Asks(harness)
    asks.raise_ask("s-held", "a-3f07")
    harness.worker.tick()
    assert harness.plane.calls == [], "PHONE <= DESKTOP: the desk is where the user is"
    assert "s-held/a-3f07" not in _ledger(harness)

    _tick(harness)
    assert harness.plane.calls == [], "no time bound: the hold lasts as long as the desk does"

    harness.presence.attended = False
    _tick(harness)
    _tick(harness)
    assert len(harness.plane.calls) == 1
    assert harness.plane.calls[0][0] == ask_emit_key("s-held", "a-3f07")


def test_an_urgent_ask_is_pushed_even_while_the_desktop_is_attended(tmp_path: Path) -> None:
    harness = Harness(tmp_path, attended=True)
    asks = Asks(harness)
    asks.raise_ask("s-calm", "a-9a2c")
    asks.raise_ask("s-now", "a-3f07", urgent=True)
    harness.worker.tick()

    [(key, body)] = harness.plane.calls
    assert key == ask_emit_key("s-now", "a-3f07")
    assert body["completion_token"] == "ask:a-3f07"


def test_the_desk_rule_holds_a_calm_ask_and_urgent_bypasses(tmp_path: Path) -> None:
    desk = DeskHarness(tmp_path)
    asks = Asks(desk)
    desk.desk.beat(idle_s=0)  # at the desk, typing in another app
    asks.raise_ask("s-calm", "a-9a2c")
    asks.raise_ask("s-now", "a-3f07", urgent=True)
    desk.worker.tick()
    assert [key for key, _b in desk.plane.calls] == [ask_emit_key("s-now", "a-3f07")]

    desk.idle_beats(5 * 60)  # walks away: the calm one is released, once
    assert [key for key, _b in desk.plane.calls] == [
        ask_emit_key("s-now", "a-3f07"),
        ask_emit_key("s-calm", "a-9a2c"),
    ]


def test_a_held_ask_seen_on_the_attended_window_is_dropped_after_input(tmp_path: Path) -> None:
    desk = DeskHarness(tmp_path)
    asks = Asks(desk)
    desk.desk.focused = True
    desk.desk.viewing = "s-seen"
    desk.desk.beat(idle_s=0)
    asks.raise_ask("s-seen", "a-3f07")
    desk.worker.tick()
    assert desk.plane.calls == []

    desk.clock.advance(BEAT_S)
    desk.desk.beat(idle_s=0)  # input after the card was on screen
    desk.worker.tick()
    assert _ledger(desk)["s-seen/a-3f07"][0] == ASK_SKIPPED

    desk.idle_beats(10 * 60)
    assert desk.plane.calls == [], "a question seen at the desk never pushes later"


# -- gone before it could be sent ---------------------------------------------


@pytest.mark.parametrize("status", ["withdrawn", "answered", "declined", "dismissed"])
def test_an_ask_that_leaves_open_while_held_never_pushes(tmp_path: Path, status: str) -> None:
    harness = Harness(tmp_path, attended=True)
    asks = Asks(harness)
    asks.raise_ask("s-gone", "a-3f07")
    harness.worker.tick()
    asks.settle("s-gone", "a-3f07", status)
    harness.presence.attended = False
    _tick(harness)
    _tick(harness)

    assert harness.plane.calls == []
    assert _ledger(harness)["s-gone/a-3f07"][0] == ASK_SKIPPED


def test_an_ask_whose_index_row_is_removed_before_emit_never_pushes(tmp_path: Path) -> None:
    harness = Harness(tmp_path, attended=True)
    asks = Asks(harness)
    asks.raise_ask("s-vanish", "a-3f07")
    harness.worker.tick()
    ask_store.remove_entry(harness.root, "s-vanish")  # the index heals to "no asks"
    harness.presence.attended = False
    _tick(harness)

    assert harness.plane.calls == []


def test_an_ask_that_timed_out_before_it_was_seen_never_pushes(
    harness: Harness, asks: Asks
) -> None:
    asks.raise_ask("s-late", "a-3f07", expires_in_ms=-60_000)  # deadline already passed
    harness.worker.tick()

    assert harness.plane.calls == []


# -- restarts and replays -----------------------------------------------------


def test_a_restart_never_repushes_an_ask_already_accepted(harness: Harness, asks: Asks) -> None:
    asks.raise_ask("s-run", "a-3f07")
    harness.worker.tick()
    assert len(harness.plane.calls) == 1

    harness.restart()
    for _ in range(3):
        _tick(harness)
    assert len(harness.plane.calls) == 1


def test_a_held_ask_survives_a_restart_and_is_sent_exactly_once(tmp_path: Path) -> None:
    harness = Harness(tmp_path, attended=True)
    asks = Asks(harness)
    asks.raise_ask("s-held", "a-3f07")
    harness.worker.tick()
    harness.restart()
    _tick(harness)
    assert harness.plane.calls == []

    harness.presence.attended = False
    _tick(harness)
    harness.restart()
    _tick(harness)
    assert [key for key, _b in harness.plane.calls] == [ask_emit_key("s-held", "a-3f07")]


def test_a_refused_ask_push_replays_under_the_same_key_after_a_restart(tmp_path: Path) -> None:
    harness = Harness(tmp_path, verdicts=[EmitRefused(status=503)])
    asks = Asks(harness)
    asks.raise_ask("s-run", "a-3f07")
    harness.worker.tick()
    assert "s-run/a-3f07" not in _ledger(harness), "not resolved until the cloud accepts"

    harness.plane._verdicts = []  # the cloud recovers
    harness.restart()
    _tick(harness)
    keys = [key for key, _b in harness.plane.calls]
    assert keys == [ask_emit_key("s-run", "a-3f07")] * 2, "same key: the cloud dedupes"
    assert _ledger(harness)["s-run/a-3f07"][0] == ASK_PUSHED


def test_an_ask_open_before_enablement_is_never_pushed(tmp_path: Path) -> None:
    harness = Harness(tmp_path, arm=False)
    asks = Asks(harness)
    asks.raise_ask("s-old", "a-3f07")
    harness.arm()
    _tick(harness)

    assert harness.plane.calls == []
    assert _ledger(harness)["s-old/a-3f07"][0] == ASK_SKIPPED


def test_a_state_file_from_before_push_on_raise_does_not_replay_open_asks(
    harness: Harness, asks: Asks
) -> None:
    asks.raise_ask("s-old", "a-3f07")
    stored = json.loads(state_path(harness.root).read_text())
    stored.pop("asks", None)
    state_path(harness.root).write_text(json.dumps(stored))

    harness.restart()
    _tick(harness)
    assert harness.plane.calls == []
    assert _ledger(harness)["s-old/a-3f07"][0] == ASK_SKIPPED

    asks.raise_ask("s-new", "a-9a2c")
    _tick(harness)
    assert len(harness.plane.calls) == 1


# -- no double push with the end-of-run path ---------------------------------


def test_the_end_of_run_push_is_not_sent_for_an_ask_already_pushed(
    harness: Harness, asks: Asks
) -> None:
    asks.raise_ask("s-run", "a-3f07")
    harness.worker.tick()
    assert len(harness.plane.calls) == 1

    harness.publish("s-run", kind="complete", needs_user=True)
    for _ in range(3):
        _tick(harness)
    assert len(harness.plane.calls) == 1, "one question, one banner"
    assert harness.cursor()["publication_cursor"] == 1, "the completion resolved without an emit"


def test_an_ask_and_its_end_of_run_completion_in_one_pass_push_once(
    harness: Harness, asks: Asks
) -> None:
    asks.raise_ask("s-run", "a-3f07")
    harness.publish("s-run", kind="complete", needs_user=True)
    harness.worker.tick()

    [(key, body)] = harness.plane.calls
    assert key == ask_emit_key("s-run", "a-3f07")
    assert body["completion_token"] == "ask:a-3f07"


def test_a_held_ask_and_its_held_completion_release_as_one_push(tmp_path: Path) -> None:
    harness = Harness(tmp_path, attended=True)
    asks = Asks(harness)
    asks.raise_ask("s-run", "a-3f07")
    harness.worker.tick()
    harness.publish("s-run", kind="complete", needs_user=True)
    _tick(harness)
    assert harness.plane.calls == []

    harness.presence.attended = False
    _tick(harness)
    _tick(harness)
    assert len(harness.plane.calls) == 1
    assert len(_ask_calls(harness)) == 1


def test_a_run_waiting_on_an_ask_the_worker_did_not_speak_for_keeps_its_own_push(
    tmp_path: Path,
) -> None:
    harness = Harness(tmp_path, arm=False)
    asks = Asks(harness)
    asks.raise_ask("s-run", "a-3f07")  # open before enablement: skipped, not pushed
    harness.arm()
    token = harness.publish("s-run", kind="complete", needs_user=True)
    _tick(harness)

    [(key, body)] = harness.plane.calls
    assert body["kind"] == "ask"
    assert not body["completion_token"].startswith("ask:")
    assert key == completion_emit_key(token, f"entry-{token[:8]}", "complete")


def test_a_plain_completion_is_unaffected_by_an_open_ask(harness: Harness, asks: Asks) -> None:
    asks.raise_ask("s-other", "a-3f07")
    harness.worker.tick()
    harness.publish("s-other", kind="complete")  # needs_user False
    _tick(harness)

    assert [body["kind"] for _k, body in harness.plane.calls] == ["ask", "complete"]


# -- routing and bounds -------------------------------------------------------


def test_no_live_device_skips_the_ask_for_good(tmp_path: Path) -> None:
    harness = Harness(tmp_path, live=False)
    asks = Asks(harness)
    asks.raise_ask("s-nobody", "a-3f07")
    harness.worker.tick()
    harness.devices.ids = ["device-a"]  # a phone pairs afterwards
    _tick(harness)

    assert harness.plane.calls == []
    assert _ledger(harness)["s-nobody/a-3f07"][0] == ASK_SKIPPED


def test_the_attention_preference_and_master_switch_silence_an_ask(
    harness: Harness, asks: Asks
) -> None:
    harness.overrides = {"attention": "never"}
    asks.raise_ask("s-never", "a-3f07")
    harness.worker.tick()
    assert harness.plane.calls == []

    harness.overrides = {"attention": "away", "enabled": False}
    asks.raise_ask("s-off", "a-9a2c")
    _tick(harness)
    assert harness.plane.calls == []


def test_the_ledger_never_forgets_an_open_ask_and_is_bounded_once_they_settle(
    harness: Harness, asks: Asks, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(worker_module, "ASK_LEDGER_MAX", 3)
    for number in range(6):
        asks.raise_ask(f"s-cap-{number}", f"a-000{number}")
    harness.worker.tick()
    assert len(harness.plane.calls) == 6
    _tick(harness)
    assert len(harness.plane.calls) == 6, "an open ask is never evicted, so never replayed"
    assert len(_ledger(harness)) == 6

    for number in range(6):
        asks.settle(f"s-cap-{number}", f"a-000{number}", "answered")
    _tick(harness)
    assert len(_ledger(harness)) == 3


def test_an_unreadable_ask_index_is_not_read_as_every_ask_withdrawn(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    harness = Harness(tmp_path, attended=True)
    asks = Asks(harness)
    asks.raise_ask("s-flaky", "a-3f07")
    harness.worker.tick()
    real = ask_store.index_asks

    def broken(*_args: Any, **_kwargs: Any) -> Any:
        raise OSError("index unreadable")

    monkeypatch.setattr(worker_module.ask_store, "index_asks", broken)
    harness.presence.attended = False
    _tick(harness)
    assert harness.plane.calls == [], "not sent on a read that failed"

    monkeypatch.setattr(worker_module.ask_store, "index_asks", real)
    _tick(harness)
    assert len(harness.plane.calls) == 1, "and not dropped either"


def test_an_unreadable_index_entry_for_one_tick_does_not_withdraw_a_held_ask(
    tmp_path: Path,
) -> None:
    """The real failure ``index_asks`` reports: an entry that cannot be parsed is
    absent from its rows, and only ``unreadable=`` says so. Reading that as
    "the ask is gone" resolved the held push as moot (ledger ``s``, never sent)."""
    harness = Harness(tmp_path, attended=True)
    asks = Asks(harness)
    asks.raise_ask("s-torn", "a-3f07")
    harness.worker.tick()
    assert harness.worker.pending() == 1, "held while the desktop is attended"

    entry = ask_store.entry_path(harness.root, "s-torn")
    good = entry.read_bytes()
    entry.write_bytes(b"{not json")  # a torn write, seen for one pass
    _tick(harness)
    entry.write_bytes(good)

    harness.presence.attended = False
    _tick(harness)
    assert len(_ask_calls(harness)) == 1, "the ask still pushes once the desk lapses"
    assert _ledger(harness)["s-torn/a-3f07"][0] == ASK_PUSHED
