"""The TUI's FLEET half: settled rows, the three-way filter, marks, the engage chain.

Design ``docs/design/ask-nonblocking.md`` §4/§5 plus the amendment section §11
(TUI fleet scope, filter, marks). Three things are being proved here, and each
one is a claim a still cannot make:

* **The list shows the WHOLE queue and the filter picks a half.** ``ask_rows``
  stops dropping settled rows, so the halves have to partition every status and
  a half that is empty has to say so rather than reading as an empty queue.
* **Every session with a pending ask is MARKED, and the fleet total is the sum**
  — sourced from the cross-session index, unioned with the current session's
  live wire count so a just-queued ask marks before any index write.
* **A fleet row is answered through the ENGAGE seam addressed by its OWN
  session** (A7) — the phone daemon's cold-answer arm — while a row of the
  adopted session keeps the owner contract.

The kill switch is asserted too (A8): with the flag off there is no fleet
total, no extra marks and no fleet scope, exactly as ``_sync_ask_surface``'s
early return has always made the rest absent.
"""

from __future__ import annotations

import asyncio
import time
from typing import Any

import pytest
from rich.cells import cell_len

from local_operator.asks import policy, store
from local_operator.session.session import Session
from local_operator.tui import ask_open_policy
from local_operator.tui.app import OperatorApp, bridge_decision_target
from local_operator.tui.widgets.ask_picker import AskPickerScreen
from local_operator.tui.widgets.ask_queue import (
    DELIVERING_MARK,
    EMPTY_ALL,
    EMPTY_OUTSTANDING,
    EMPTY_SETTLED,
    FILTER_ALL,
    FILTER_OUTSTANDING,
    FILTER_SETTLED,
    IN_FLIGHT_MARK,
    SCOPE_FLEET,
    SCOPE_SESSION,
    AskQueueList,
    ask_rows,
    delivering_chip,
    drawer_headline,
    empty_sentence,
    filter_counts,
    settled_chip,
)
from local_operator.tui.widgets.transcript import NoticeBlock
from tests.unit.tui.conftest import await_booted
from tests.unit.tui.test_app_pilot import FakeSession, _factory
from tests.unit.tui.waiting import settle

pytestmark = pytest.mark.asyncio

_NOW = int(time.time() * 1000)


def _row(
    ask_id: str, *, status: str = "open", delivered: bool = False, **extra: Any
) -> dict[str, Any]:
    """One fold-shaped ask record, the shape ``ask_rows`` flattens."""
    return {
        "ask_id": ask_id,
        "created_at": _NOW - 60_000,
        "expires_at": _NOW + 3_600_000,
        "timeout_s": 3600,
        "urgent": False,
        "status": status,
        "delivered": delivered,
        "questions": [
            {
                "id": "q1",
                "question": f"Question for {ask_id}?",
                "options": [{"label": "yes"}, {"label": "no"}],
                "multi": False,
                "recommended": None,
                "secret": False,
                "persist": False,
            }
        ],
        **extra,
    }


def _bridge_row(ask_id: str, *, status: str = "open", **extra: Any) -> dict[str, Any]:
    """One fold-shaped AGENT-MESSAGES request, the shape ``ask_rows`` flattens.

    The producer's ``question_id`` is what makes the row a request (the same
    predicate the session's door uses), and the options carry the wire ids the
    decision validates against.

        ``persist`` is False, which is what the fold carries: the carriage is not a
    credential question, and ``bridge_request_question`` does not stamp it
    (round 13) — a row with ``persist`` and no ``secret`` is one the ask family's
    validator refuses, which is how a real cross-member ask went undrawable.
    """
    return {
        "ask_id": ask_id,
        "created_at": _NOW - 60_000,
        "expires_at": _NOW + 3_600_000,
        "timeout_s": 3600,
        "urgent": False,
        "status": status,
        "delivered": False,
        "questions": [
            {
                "id": "bridge-bmsg_1",
                "question": "dana@acme.example · wants your sign-off",
                "options": [
                    {"id": "approve", "label": "Approve"},
                    {"id": "deny", "label": "Deny"},
                ],
                "multi": False,
                "recommended": None,
                "secret": False,
                "persist": False,
                "human_required": True,
                "question_id": "bmsg_1",
            }
        ],
        **extra,
    }


class _RecordingSession(FakeSession):
    """The owner contract, recorded — the path a current-session row keeps."""

    def __init__(self) -> None:
        super().__init__()
        self.answered: list[tuple[str, dict[str, Any], str]] = []
        self.declined: list[tuple[str, str]] = []
        #: The VERIFIED decision door's calls (U1): the owner path must reach
        #: this one for a bridge row and ``respond_ask`` for everything else.
        self.decided: list[tuple[str, str, str]] = []
        #: Set to a typed refusal to pin the door's refusal carriage.
        self.decide_refusal: dict[str, Any] | None = None
        #: Ask ids whose CARRIAGE makes the plain door refuse, mirroring the
        #: product's ``BRIDGE_DECISION_DOOR_REQUIRED``: ``respond_ask`` refuses
        #: every bridge record by construction, so a fixture that accepted one
        #: would hide U1 rather than reproduce it. A refused call records
        #: nothing, exactly as the real door writes nothing.
        self.bridge_ask_ids: set[str] = set()

    def respond_ask(self, ask_id, answers, *, by="unknown"):
        if ask_id in self.bridge_ask_ids:
            return {"ok": False, "error": Session.BRIDGE_DECISION_DOOR_REQUIRED}
        self.answered.append((ask_id, dict(answers), by))
        return {"ok": True}

    def bridge_decide(self, ask_id, question_id, word):
        self.decided.append((ask_id, question_id, word))
        return self.decide_refusal or {"ok": True}

    def decline_ask(self, ask_id, *, by="unknown"):
        self.declined.append((ask_id, by))
        return {"ok": True}

    def dismiss_ask(self, ask_id, *, by="unknown", reason=None):
        return {"ok": True}


def _app(session: FakeSession | None = None) -> OperatorApp:
    return OperatorApp(lambda: _factory(session or _RecordingSession()))


async def _settle(pilot, turns: int = 3) -> None:
    for _ in range(turns):
        await pilot.pause()


@pytest.fixture
def enabled(monkeypatch):
    monkeypatch.setattr(policy, "NONBLOCKING_ASK", True)
    # THE OPEN-BY-DEFAULT POLICY IS OFF FOR THIS FILE, deliberately. Every test here is
    # about a surface a USER opens (the bar, f4, a list row) or an ask ARRIVING in a
    # conversation that is already on screen, and its fixtures are dated 1970 — before
    # the view they are fed into — which the policy rightly reads as "pending on open"
    # and would open before the test touched anything. That behaviour is pinned where it
    # belongs, against a view-relative clock, in ``test_ask_open_default.py``; turning
    # it off here isolates the unit under test, it does not hide a defect.
    monkeypatch.setattr(ask_open_policy, "AUTO_OPEN", False)


@pytest.fixture
def isolated_index(monkeypatch, tmp_path):
    """Point ``config_dir()`` at a scratch root and return it.

    ``read_index`` sweeps an entry whose session directory is GONE, so a seeded
    session needs its directory too — that is the index's own orphan rule, not
    a test ritual.
    """
    monkeypatch.setattr("local_operator.paths.config_dir", lambda: tmp_path)
    return tmp_path


def _seed(config_root, session_id: str, asks: list[dict[str, Any]]) -> None:
    (config_root / "sessions" / session_id).mkdir(parents=True, exist_ok=True)
    store.write_entry(config_root, session_id, cwd=f"/tmp/{session_id}", asks=asks)


# -- the view-model: every status has exactly one half ------------------------


async def test_ask_rows_keeps_every_status_and_carries_delivered():
    rows = ask_rows(
        [
            _row("a1"),
            _row("a2", status="timed_out"),
            _row("a3", status="answered", delivered=True),
            _row("a4", status="answered", delivered=False),
            _row("a5", status="declined"),
            _row("a6", status="expired"),
            _row("a7", status="withdrawn"),
        ]
    )
    assert [row.ask_id for row in rows] == ["a1", "a2", "a3", "a4", "a5", "a6", "a7"]
    by = {row.ask_id: row for row in rows}
    assert by["a1"].waiting and by["a1"].answerable and by["a1"].pending
    # LAPSED (D10/D11): settled on this surface, read-only, behind its chip.
    assert by["a2"].lapsed and by["a2"].settled and not by["a2"].answerable
    assert by["a3"].settled and not by["a3"].delivering
    # ANSWERED BUT NOT DELIVERED is §10's in-flight half: pending, not answerable.
    assert by["a4"].delivering and by["a4"].pending and not by["a4"].answerable
    assert by["a5"].settled and by["a6"].settled
    # THE ASKER'S OWN RETRACTION (design §12): settled like a dismissal —
    # nothing is owed, nothing is delivering, the row simply says what happened.
    assert by["a7"].settled and not by["a7"].pending and not by["a7"].delivering
    assert filter_counts(rows) == {
        FILTER_ALL: 7,
        FILTER_OUTSTANDING: 2,
        FILTER_SETTLED: 5,
    }


async def test_the_halves_partition_every_status():
    statuses = [
        "open",
        "timed_out",
        "answered",
        "late",
        "declined",
        "dismissed",
        "withdrawn",
        "expired",
    ]
    for status in statuses:
        for delivered in (True, False):
            row = ask_rows([_row("a1", status=status, delivered=delivered)])[0]
            assert row.pending != row.settled, (status, delivered)
            assert row.answerable or row.delivering or row.settled


# -- the drawer register -----------------------------------------------------


async def test_the_drawer_register_spells_both_halves_when_mixed():
    mixed = ask_rows([_row("a1"), _row("a2", status="answered", delivered=False)])
    assert drawer_headline(mixed) == (
        "1 question waiting · 1 answer delivering — the agent will be told"
    )
    assert drawer_headline(ask_rows([_row("a1"), _row("a2")])) == "2 questions waiting"
    # All settled reads the DESKTOP DRAWER's own constant (round 2: D4/F3). The
    # chip register counts what is owed and has no words for this state, and
    # `N settled` was a second spelling of a sentence the desktop already ships.
    assert drawer_headline(ask_rows([_row("a1", status="declined")])) == "All asks settled"
    assert drawer_headline(mixed, open_count=9, truncated=True) == "9 outstanding"


async def test_the_drawer_register_speaks_moved_on_for_a_moved_on_only_queue():
    """The drawer's own vocabulary, not the chip's (round 2: F3/D4).

    The segments above the sentence and the rows below it both say "moved on";
    the chip clause said "timed out" for the same half. One half, one word —
    and the bar keeps the chip register it owns.
    """
    # D11: a lapsed row is SETTLED, so a lapsed-only drawer has nothing pending.
    assert drawer_headline(ask_rows([_row("a1", status="timed_out")])) == "All asks settled"
    two = ask_rows([_row("a1", status="timed_out"), _row("a2", status="timed_out")])
    assert drawer_headline(two) == "All asks settled"


async def test_the_drawer_register_never_calls_a_delivering_row_settled():
    """§10's second half, and the contradiction round 2 found (F3/Q1/U4).

    A delivering row is PENDING — it sits in the `Pending` segment
    and keeps the session's mark — so `N settled` over it was the header
    contradicting its own segment. It gets §5's own words instead, and never the
    desktop's "you can still change it": this surface has no revise wire.
    """
    delivering = ask_rows([_row("a1", status="answered", delivered=False)])
    assert delivering[0].pending and not delivering[0].settled
    assert drawer_headline(delivering) == "1 answer delivering — the agent will be told"
    two = ask_rows(
        [
            _row("a1", status="answered", delivered=False),
            _row("a2", status="late", delivered=False),
        ]
    )
    assert drawer_headline(two) == "2 answers delivering — the agent will be told"
    # Beside a waiting ask the delivering clause JOINS the sentence.
    joined = ask_rows([_row("a1"), _row("a2", status="answered", delivered=False)])
    assert drawer_headline(joined) == (
        "1 question waiting · 1 answer delivering — the agent will be told"
    )
    # Once it is delivered it is settled, and no clause can contradict that.
    delivered = ask_rows([_row("a1", status="answered", delivered=True)])
    assert drawer_headline(delivered) == "All asks settled"


async def test_a_withdrawn_row_wears_its_own_word_and_the_quiet_ink():
    """Design §12: the settled chip gains `withdrawn` — the asker retracted its
    own question, so it takes the `dismissed` register (muted), never a failure
    ink and never the fallback spelling. The row paints the word in its own
    field, and the status is ON the settled set rather than merely landing in
    the settled half.
    """
    from local_operator.tui.widgets.ask_queue import SETTLED_STATUSES, STATUS_WITHDRAWN

    assert STATUS_WITHDRAWN in SETTLED_STATUSES
    listing = AskQueueList(ask_rows([_row("a1", status="withdrawn")]))
    assert settled_chip(listing.rows[0]) == ("withdrawn", "muted")
    painted = listing.render().plain.splitlines()[-1]
    assert painted.rstrip().endswith("· withdrawn")


async def test_a_settled_status_word_reads_as_its_own_field():
    """D6: `declined` shared the question's own ink, so the row read as one sentence.

    Two spaces were the only boundary between `Should the retry budget double?`
    and the word the reader has to classify. The `·` is this row's own tail
    separator (`handle · deadline`), so the status lands in a register the row
    already has.
    """
    listing = AskQueueList(ask_rows([_row("a1", status="declined")]))
    painted = listing.render().plain.splitlines()[-1]
    assert painted.rstrip().endswith("· declined")
    # The boundary is a SEPARATOR, not the whitespace it used to be.
    assert "  declined" not in painted
    # The bar's own register is untouched by this: it is the list that needed
    # the field boundary.
    assert settled_chip(listing.rows[0]) == ("declined", "muted")


async def test_a_delivering_row_is_pending_but_not_answerable():
    """It counts in the middle half and is inert to every gesture (F3/U4/A1)."""
    row = ask_rows([_row("a1", status="answered", delivered=False)])[0]
    listing = AskQueueList([row])
    assert listing.counts == {"all": 1, "outstanding": 1, "settled": 0}
    assert listing.visible_rows == [row]
    assert drawer_headline([row]) != "1 settled"
    # ...and the row's own tail says what it is, where a settled row wears its
    # chip: the reader can tell the two apart by words, not by colour.
    assert delivering_chip(row) == ("answered, delivering", "success")
    assert settled_chip(row) == (row.status, "success")
    rendered = listing.render().plain
    assert "answered, delivering" in rendered
    # Both gestures are refused at the widget, with no message posted.
    posted: list[Any] = []
    listing.post_message = lambda message: posted.append(message)  # type: ignore[method-assign]
    listing.action_pick()
    listing.action_decline()
    listing.action_dismiss()
    assert posted == []


async def test_the_drawer_register_keeps_the_urgency_word_when_the_halves_mix():
    rows = ask_rows([_row("a1", urgent=True), _row("a2", status="timed_out", urgent=True)])
    # OPEN urgent asks only — the same set the bar counts, so a timed-out one
    # cannot inflate the word beside a bar that shows the hue alone.
    assert drawer_headline(rows) == "1 question waiting · 1 urgent"


async def test_a_truncated_frame_withholds_the_split_and_states_the_tally():
    rows = ask_rows([_row("a1"), _row("a2", status="timed_out")])
    assert drawer_headline(rows) == "1 question waiting"
    assert drawer_headline(rows, open_count=20, truncated=True) == "20 outstanding"


async def test_an_empty_half_names_the_half_holding_the_rows():
    open_only = ask_rows([_row("a1")])
    settled_only = ask_rows([_row("a1", status="declined")])
    mixed = ask_rows([_row("a1"), _row("a2", status="answered", delivered=True)])
    assert empty_sentence([], FILTER_ALL) == EMPTY_ALL
    assert empty_sentence(mixed, FILTER_ALL) is None
    assert empty_sentence(open_only, FILTER_SETTLED) == EMPTY_SETTLED
    assert empty_sentence(settled_only, FILTER_OUTSTANDING) == EMPTY_OUTSTANDING
    assert empty_sentence(mixed, FILTER_OUTSTANDING) is None
    assert empty_sentence(mixed, FILTER_SETTLED) is None


# -- the header: scope subject, segments, live counts, the sacrifice order ----


async def test_the_header_carries_the_scope_subject_and_the_three_segments():
    rows = ask_rows([_row("a1"), _row("a2", status="timed_out")])
    session_head = AskQueueList(rows, scope=SCOPE_SESSION).header_text(200)
    assert session_head.startswith("? ")
    assert "This conversation" not in session_head
    for segment in ("All · 2", "Pending · 1", "Settled · 1"):
        assert segment in session_head, session_head
    fleet_head = AskQueueList(rows, scope=SCOPE_FLEET).header_text(200)
    assert fleet_head.startswith("? All conversations · 1 question waiting")


async def test_the_header_keeps_the_control_longest_and_drops_the_clause_whole():
    rows = ask_rows([_row("a1"), _row("a2", status="timed_out")])
    listing = AskQueueList(rows)
    wide = listing.header_text(200)
    assert "d decline" in wide and "esc collapse" in wide
    assert "1 question waiting" in wide
    narrow = listing.header_text(60)
    assert cell_len(narrow) <= 60
    # The control outlives everything: a filtered view that cannot be
    # un-filtered is worse than an unadvertised key.
    assert "Pending" in narrow
    assert "1 question waiting" not in narrow


async def test_the_header_hints_follow_the_view():
    """Hints describe what the VISIBLE rows can do (round 2: D2/F7/U9).

    The set used to be spent by width alone, so an all-settled queue advertised
    `enter answer · d decline` over rows that are inert by construction — a
    dead-end affordance, inverted against the rows it sat over.
    """
    settled = AskQueueList(ask_rows([_row("a1", status="declined")]))
    # `y copy id` is live over a settled row: it reads the row's handle, it does
    # not act on the row (design §3).
    assert settled.header_hints() == ("y copy id", "esc collapse")
    assert "enter answer" not in settled.header_text(200)
    assert "d decline" not in settled.header_text(200)
    assert "esc collapse" in settled.header_text(200)
    # An EMPTY HALF advertises nothing either — the middle half can hold only
    # delivering rows, which are pending but not answerable.
    delivering = AskQueueList(ask_rows([_row("a1", status="answered", delivered=False)]))
    assert delivering.header_hints() == ("y copy id", "esc collapse")
    # A LAPSED row is read-only (D10): `x dismiss` is the one key it honours.
    lapsed = AskQueueList(ask_rows([_row("a1", status="timed_out")]))
    # `enter view` opens its read-only card (#2481 UX U1).
    assert lapsed.header_hints() == ("x dismiss", "enter view", "y copy id", "esc collapse")
    # An OPEN row can be dismissed since R5 (SA-D4 removed the live refusal), so
    # `x dismiss` is advertised over it as well — it opens the two-choice reason
    # card rather than dismissing at once.
    opened = AskQueueList(ask_rows([_row("a1")]))
    assert "x dismiss" in opened.header_hints()
    assert opened.header_hints() == (
        "enter answer",
        "d decline",
        "x dismiss",
        "y copy id",
        "esc collapse",
    )


async def test_the_primary_hint_outlives_the_irreversible_one():
    """`enter answer` is kept longest since U3/D4 — it REVERSES review round 2's D3.

    D3 spent `d` first by IRREVERSIBILITY, on the argument that the `❯` caret
    already teaches Enter. The open-by-default walk found the caret says WHICH
    row, not that Enter takes it — and the passive→live handover lands the caret
    in the same frame the ladder sheds hints, so `enter answer` is the hint that
    cannot be spared. `d` still outlives `x`: a decline cannot be undone, and
    `x` is only ever offered over a timed-out row.
    """
    rows = ask_rows(
        [
            _row("a1"),
            _row("a2", status="timed_out"),
            _row("a3", status="answered", delivered=True),
            _row("a4", status="declined"),
        ]
    )
    listing = AskQueueList(rows)
    for width in (60, 80, 100, 130):
        painted = listing.header_text(width)
        if "d decline" in painted:
            assert "enter answer" in painted, (width, painted)
        if "x dismiss" in painted:
            assert "d decline" in painted, (width, painted)
    # THE CLAUSE YIELDS TO THE WHOLE LIVE SET (design round 1, D2 = UX U1), and
    # the separator compacts BEFORE a hint is dropped: at the repo's own 80-column
    # default (78 content cells) an OPEN row names all three keys, where it used
    # to name one and hide both `d` and the new `x`.
    at_default = listing.header_text(78)
    for hint in ("enter answer", "d decline", "x dismiss"):
        assert hint in at_default, (hint, at_default)
    # Below that, the ladder still keeps the primary action longest — a width
    # where only ONE hint survives keeps `enter answer`. 63 cells is the list's
    # content at a 100-column terminal with the default sidebar open (design
    # round 2, D9: this comment used to say 56, which is what a ~93-column
    # terminal gives; at 98 columns the sidebar leaves 57 and the hint is gone).
    assert "enter answer" in listing.header_text(63)
    assert "x dismiss" not in listing.header_text(63)
    # THE KEY-ONLY RUNG (design round 2, D7): the counts are part of the header, so
    # a tenth ask spends the cell the three-key row had. `x` keeps the door named
    # where the full `x dismiss` no longer fits, and it is only ever the hint that
    # would otherwise BREAK the row.
    ten = AskQueueList(ask_rows([_row(f"a{i}") for i in range(1, 11)]))
    at_ten = ten.header_text(74)
    assert "x" in at_ten.split("·")[-1], at_ten
    assert "x dismiss" not in at_ten
    assert "enter answer" in at_ten and "d decline" in at_ten
    # One cell wider and the verb comes back.
    assert "x dismiss" in ten.header_text(78)
    # A row that fits in full is never abbreviated to save nothing.
    assert "x dismiss" in listing.header_text(78)

    # The FLEET scope spends 6 more cells on its subject, and the hints outbid
    # the drawer clause (D2), so the three keys survive where the clause cannot.
    fleet = AskQueueList(rows, scope=SCOPE_FLEET)
    assert "enter answer" in fleet.header_text(90)
    assert "d decline" in fleet.header_text(90)
    assert "x dismiss" in fleet.header_text(90)
    # The subject is still what the clause loses to, and it returns when the row
    # can carry both it and every hint.
    assert "All conversations" in fleet.header_text(120)
    # The hints follow the row under the cursor (#2481 UX U3): `x` is offered
    # once the cursor is on the timed-out row, and the answer keys are not.
    fleet.action_move(1)
    current = fleet.current()
    assert current is not None and current.status == "timed_out"
    assert "x dismiss" in fleet.header_text(150)
    assert "d decline" not in fleet.header_text(150)


async def test_the_segments_are_one_painted_line_and_never_split_a_hint():
    rows = ask_rows([_row("a1"), _row("a2", status="timed_out")])
    listing = AskQueueList(rows)
    for width in (47, 60, 80, 100, 130, 190):
        painted = listing.header_text(width)
        assert "\n" not in painted
        assert cell_len(painted) <= width, (width, painted)
        # A hint is painted WHOLE or not at all. Probed by removing every live
        # hint and then looking for a leftover piece of one: hints now share
        # words (`x dismiss` / `enter dismiss`), so a single word proves nothing
        # — but a word left over after the whole ones are removed is a hint cut
        # mid-phrase, which is what this cell exists to catch.
        live = listing.header_hints()
        residue = painted
        for hint in live:
            residue = residue.replace(hint, "")
        for hint in live:
            assert hint.split()[-1] not in residue, (width, hint, painted)


# -- the filter, through the real app ----------------------------------------


async def test_the_filter_keys_and_the_segments_scope_the_visible_rows(enabled):
    app = _app()
    async with app.run_test(size=(130, 30)) as pilot:
        await await_booted(app, pilot)
        app._sync_ask_surface(
            ask_rows(
                [
                    _row("a1"),
                    _row("a2", status="timed_out"),
                    _row("a3", status="declined"),
                    _row("a4"),
                ]
            )
        )
        await _settle(pilot)
        app._expand_asks()
        await _settle(pilot)
        listing = app.query_one(AskQueueList)
        assert [row.ask_id for row in listing.visible_rows] == ["a1", "a2", "a3", "a4"]
        await pilot.press("3")
        await _settle(pilot)
        assert listing.filter_value == FILTER_SETTLED
        # The lapsed row files under Settled beside the declined one (D11).
        assert [row.ask_id for row in listing.visible_rows] == ["a2", "a3"]
        await pilot.press("2")
        await _settle(pilot)
        assert listing.filter_value == FILTER_OUTSTANDING
        assert [row.ask_id for row in listing.visible_rows] == ["a1", "a4"]
        # `]` cycles all → outstanding → settled → all.
        await pilot.press("]")
        await _settle(pilot)
        assert listing.filter_value == FILTER_SETTLED
        await pilot.press("]")
        await _settle(pilot)
        assert listing.filter_value == FILTER_ALL
        await pilot.press("[")
        await _settle(pilot)
        assert listing.filter_value == FILTER_SETTLED


async def test_a_truncated_frame_MOUNTS_with_the_backend_tally(enabled):
    """A6 reaches the list the moment it is built, not only on the next snapshot.

    The wire's ``asks_open``/``asks_truncated`` have to ride the MOUNT as well as
    the reconcile: a list built without them states the visible split from rows
    that are a prefix of the queue, which is the claim the truncated form exists
    to avoid — and it would keep claiming it until some later snapshot happened
    to land.
    """
    app = _app()
    async with app.run_test(size=(130, 30)) as pilot:
        await await_booted(app, pilot)
        app._sync_ask_surface(
            ask_rows([_row("a1"), _row("a2")]),
            open_count=7,
            truncated=True,
        )
        await _settle(pilot)
        app._expand_asks()
        await _settle(pilot)
        header = app.query_one(AskQueueList).render().plain.splitlines()[0]
        assert "7 outstanding" in header, header
        assert "waiting, " not in header, header


async def test_a_filtered_empty_half_still_names_the_half_holding_the_rows(enabled):
    app = _app()
    async with app.run_test(size=(130, 30)) as pilot:
        await await_booted(app, pilot)
        # TWO answerable rows, so the expansion lands on the LIST rather than a
        # single ask's card — the filter only exists on the list.
        app._sync_ask_surface(ask_rows([_row("a1"), _row("a2")]))
        await _settle(pilot)
        app._expand_asks()
        await _settle(pilot)
        listing = app.query_one(AskQueueList)
        await pilot.press("3")
        await _settle(pilot)
        painted = listing.render().plain
        assert listing.visible_rows == []
        assert EMPTY_SETTLED in painted, painted
        assert painted.splitlines()[-1] == EMPTY_SETTLED
        await pilot.press("2")
        await _settle(pilot)
        assert EMPTY_OUTSTANDING not in listing.render().plain


async def test_an_answered_but_undelivered_row_is_pending_and_wears_the_glyph(enabled):
    """§10's delivering half: recorded, not yet in the transcript, still owed."""
    app = _app()
    async with app.run_test(size=(130, 30)) as pilot:
        await await_booted(app, pilot)
        app._sync_ask_surface(ask_rows([_row("a4", status="answered", delivered=False)]))
        await _settle(pilot)
        # Nothing is ANSWERABLE, so the expansion lands on the list rather than
        # a card — and the row it shows is the delivering one.
        app._expand_asks()
        await _settle(pilot)
        listing = app.query_one(AskQueueList)
        assert [row.ask_id for row in listing.visible_rows] == ["a4"]
        assert listing.counts[FILTER_OUTSTANDING] == 1
        assert DELIVERING_MARK in listing.render().plain


async def test_a_settled_row_is_read_only_and_its_gestures_are_inert(enabled):
    session = _RecordingSession()
    app = _app(session)
    async with app.run_test(size=(130, 30)) as pilot:
        await await_booted(app, pilot)
        app._sync_ask_surface(ask_rows([_row("a3", status="declined")]))
        await _settle(pilot)
        app._expand_asks()
        await _settle(pilot)
        listing = app.query_one(AskQueueList)
        assert [row.ask_id for row in listing.rows] == ["a3"]
        for key in ("enter", "d", "x"):
            await pilot.press(key)
            await _settle(pilot)
        # No card, no refusal toast, nothing bought: an expiry or a decline is
        # not a failure, so there is nothing to refuse (A1).
        assert len(app.query("AskPickerScreen")) == 0
        assert session.answered == [] and session.declined == []
        assert app._ask_mode is True


async def test_a_header_segment_is_a_press_target(enabled):
    app = _app()
    async with app.run_test(size=(130, 30)) as pilot:
        await await_booted(app, pilot)
        app._sync_ask_surface(ask_rows([_row("a1"), _row("a2"), _row("a3", status="declined")]))
        await _settle(pilot)
        app._expand_asks()
        await _settle(pilot)
        listing = app.query_one(AskQueueList)
        spans = dict(
            (value, (start, end))
            for value, start, end in listing._segment_spans(max(1, int(listing.content_size.width)))
        )
        assert FILTER_SETTLED in spans
        start, _end = spans[FILTER_SETTLED]
        top = listing.region.y + listing._top_inset()
        await pilot.click(AskQueueList, offset=(start, top - listing.region.y))
        await _settle(pilot)
        assert listing.filter_value == FILTER_SETTLED


# -- the fleet tally and the marks -------------------------------------------


async def test_the_fleet_tally_sums_the_index_and_the_marks_cover_every_session(
    enabled, isolated_index
):
    _seed(isolated_index, "s-other", [_row("b1"), _row("b2", status="timed_out")])
    _seed(isolated_index, "s-settled", [_row("c1", status="declined")])
    app = _app()
    async with app.run_test(size=(130, 30)) as pilot:
        await await_booted(app, pilot)
        counts, total = app._read_fleet_asks()
        # The timed-out b2 owes no answer, so it marks nothing (#2481 design D3).
        assert counts == {"s-other": 1}
        assert total == 1
        app._ask_marks = dict(counts)
        app._sync_ask_surface(ask_rows([_row("a1")]))
        await _settle(pilot)
        marks = app._session_sidebar._asking
        assert marks["s-other"] == 1
        # The current session's LIVE wire count is unioned in — the index lags it.
        session = app._session
        assert session is not None
        assert marks[str(session.session_id)] == 1
        # A4: the total is the SUM of the unioned marks, so a live ask the index
        # has not learned about yet is still counted — the footer and the marks
        # on screen state one number for one fleet.
        assert app._session_sidebar._asks_total == 2


async def test_live_answers_supersede_the_last_sidebar_poll_only_for_this_session(enabled):
    session = _RecordingSession()
    app = _app(session)
    async with app.run_test(size=(130, 30)) as pilot:
        await await_booted(app, pilot)
        sid = str(session.session_id)
        poll = ({sid: 2, "other": 1}, {}, {})
        app._adopt_sidebar_attention(poll)
        sidebar = app._session_sidebar
        # No tally is not a zero: the index still covers an older runtime.
        app._sync_ask_surface([])
        assert sidebar._asking == {sid: 2, "other": 1}
        for count in (2, 1, 0):
            rows = ask_rows([_row(f"a{i}") for i in range(count)])
            app._sync_ask_surface(rows, open_count=count)
            assert sidebar._asking.get(sid, 0) == count
            assert sidebar._asks_total == count + 1
            # A collect started before the answer can land after its wire frame.
            app._adopt_sidebar_attention(poll)
            assert sidebar._asking.get(sid, 0) == count
        app._sync_ask_surface([])
        assert sidebar._asking == {"other": 1}
        # A bounded frame can lose every open row but retain the full tally.
        app._sync_ask_surface([], open_count=1, truncated=True)
        assert sidebar._asking == {sid: 1, "other": 1}
        # Older runtimes included lapsed receipts in that tally (#2388).
        app._sync_ask_surface(ask_rows([_row("old", status="timed_out")]), open_count=1)
        assert sidebar._asking == {"other": 1}


async def test_failed_index_entry_preserves_only_its_own_sidebar_mark(enabled, isolated_index):
    session = _RecordingSession()
    app = _app(session)
    async with app.run_test(size=(130, 30)) as pilot:
        await await_booted(app, pilot)
        sid = str(session.session_id)

        async def poll():
            facts, _ = await asyncio.to_thread(app._sidebar_attention, isolated_index)
            assert facts is not None
            app._adopt_sidebar_attention(facts)
            return app._session_sidebar._asking

        for owner in (sid, "other", "settled"):
            _seed(isolated_index, owner, [_row("a")])
        assert await poll() == {sid: 1, "other": 1, "settled": 1}
        for owner in (sid, "other"):
            store.entry_path(isolated_index, owner).write_bytes(b"{bad json")
        _seed(isolated_index, "settled", [])
        app._sync_ask_surface([], open_count=0)
        assert await poll() == {"other": 1}
        _seed(isolated_index, "other", [_row("a", expires_at=1)])
        assert await poll() == {}


async def test_a_peer_snapshot_cannot_override_its_local_namesake_in_the_fleet(enabled):
    session = _RecordingSession()
    session.runtime_locality = "another-machine"
    app = _app(session)
    async with app.run_test(size=(130, 30)) as pilot:
        await await_booted(app, pilot)
        sid = str(session.session_id)
        app._adopt_sidebar_attention(({sid: 1}, {}, {}))
        app._sync_ask_surface([], open_count=0)
        assert app._session_sidebar._asking == {sid: 1}
        app._sync_ask_surface(ask_rows([_row("a"), _row("b")]), open_count=2)
        assert app._session_sidebar._asking == {sid: 1}


async def test_an_index_with_nothing_outstanding_marks_nobody_and_totals_zero(
    enabled, isolated_index
):
    _seed(isolated_index, "s-settled", [_row("c1", status="answered", delivered=True)])
    app = _app()
    async with app.run_test(size=(130, 30)) as pilot:
        await await_booted(app, pilot)
        counts, total = app._read_fleet_asks()
        assert counts == {} and total == 0
        app._ask_marks = dict(counts)
        app._sync_ask_surface(ask_rows([]))
        await _settle(pilot)
        assert app._session_sidebar._asking == {}
        assert app._session_sidebar._asks_total == 0


async def test_the_sidebar_footer_never_states_a_zero_fleet_total(enabled):
    app = _app()
    async with app.run_test(size=(130, 30)) as pilot:
        await await_booted(app, pilot)
        sidebar = app._session_sidebar
        assert sidebar._asks_note() == ""
        assert sidebar._asks_hit(4, sidebar.size.height - 1) is False
        sidebar.set_asks_total(3)
        await _settle(pilot)
        assert sidebar._asks_note() == "asks: 3"
        painted = sidebar._footer_line(120)[0]
        assert "asks: 3" in painted
        # The note is a door only where it is PAINTED, and only while the
        # total is stated at all.
        assert sidebar._footer_line(1)[0] == "…"
        assert sidebar._footer_line(120)[0].endswith("asks: 3")
        sidebar.set_asks_total(0)
        await _settle(pilot)
        assert sidebar._asks_note() == ""


async def test_the_kill_switch_hides_every_fleet_surface(monkeypatch, enabled, isolated_index):
    _seed(isolated_index, "s-other", [_row("b1")])
    app = _app()
    async with app.run_test(size=(130, 30)) as pilot:
        await await_booted(app, pilot)
        app._ask_marks = {"s-other": 1}
        app._ask_fleet_rows = ask_rows([_row("b1", session_id="s-other")])
        app._ask_scope = SCOPE_FLEET
        monkeypatch.setattr(policy, "NONBLOCKING_ASK", False)
        app._sync_ask_surface(ask_rows([_row("a1")]))
        await _settle(pilot)
        assert app._ask_marks == {}
        assert app._ask_fleet_rows == []
        assert app._ask_scope == SCOPE_SESSION
        assert app._session_sidebar._asking == {}
        assert app._session_sidebar._asks_total == 0
        # And the door is inert rather than opening a scope the build lacks.
        app.action_open_fleet_asks()
        await _settle(pilot)
        assert app._ask_scope == SCOPE_SESSION


# -- the engage chain (A7) ---------------------------------------------------


class _FakeAttachClient:
    def __init__(self, record: dict[str, Any], raise_on: set[str] | None = None) -> None:
        self._record = record
        self._raise_on = raise_on or set()

    async def ask_respond(self, ask_id, answers, *, by=""):
        if "respond" in self._raise_on:
            raise RuntimeError("that ask is not in this session's queue — it may belong elsewhere.")
        self._record["respond"] = (ask_id, {k: list(v) for k, v in answers.items()}, by)
        return "ok"

    async def bridge_decide(self, ask_id, question_id, word):
        if "decide" in self._raise_on:
            raise RuntimeError("this request needs the operator's own decision surface.")
        self._record["decide"] = (ask_id, question_id, word)
        return "decided"

    async def ask_decline(self, ask_id, *, by=""):
        self._record["decline"] = (ask_id, by)
        return "ok"

    async def ask_dismiss(self, ask_id, *, by="", reason=None):
        # `reason` (R5) is the chooser's word, and a `None` here is the lapsed
        # row's one-key door — recorded either way so a test can tell them apart.
        self._record["dismiss"] = (ask_id, by, reason)
        return "ok"

    def close(self) -> None:
        self._record["closed"] = True


def _patch_engage(monkeypatch, record: dict[str, Any], raise_on: set[str] | None = None) -> None:
    async def _fake(config_dir, session_id, work, **kwargs):
        record["engage"] = (str(session_id), type(work).__name__, getattr(work, "ask_id", None))
        return _FakeAttachClient(record, raise_on), "detail"

    monkeypatch.setattr("local_operator.mobile.attach_client.engage_session_client", _fake)


async def test_a_bridge_card_answer_decides_through_the_verified_door(
    enabled, isolated_index, monkeypatch
):
    """TB-02 wiring: the human's card answer IS a decision.

    The plain ask door refuses an agent-messages request by construction, so a
    worker that sent ``ask_respond`` would leave the human with a card that
    cannot answer. The row's own option id travels as the word (never the drawn
    label), and the ordinary door is not touched.
    """

    record: dict[str, Any] = {}
    _patch_engage(monkeypatch, record)
    _seed(isolated_index, "s-other", [_bridge_row("b1")])
    app = _app()
    async with app.run_test(size=(130, 30)) as pilot:
        await await_booted(app, pilot)
        row = ask_rows([_bridge_row("b1", session_id="s-other")])[0]
        await app._fleet_ask_worker(row, "respond", {"bridge-bmsg_1": ["Approve"]})
        assert record["engage"] == ("s-other", "AskErrand", "b1")
        assert "respond" not in record  # the ordinary door is never used for a request
        assert record["decide"] == ("b1", "bmsg_1", "approve")
        assert record["closed"] is True


# OPEN only: a timed-out request's card is read-only since D10, so it takes no
# decision from this card (``test_ask_lapsed`` pins the refusal).
@pytest.mark.parametrize("status", ["open"])
async def test_a_same_session_bridge_card_decides_through_the_owner_path(
    enabled, isolated_index, status: str
):
    """U1: the request that arrives in THIS session is decidable from its card.

    The card's own door (the bar, ``f4``) mounts the ask in the SESSION scope, so
    the settle callback hands it to the owner contract. Before this fix that
    contract sent ``respond_ask``, which refuses every bridge record by
    construction (``BRIDGE_DECISION_DOOR_REQUIRED``) — so the ordinary carriage
    closed its card on a warning that named that very card, and no test covered
    it. The decision now rides the SAME verified door the fleet route calls, with
    exactly one submission and the ordinary door untouched. The timed-out card
    (the state the reviewer also pressed Approve on) takes the same route.
    """
    session = _RecordingSession()
    session.bridge_ask_ids = {"b1"}
    app = _app(session)
    async with app.run_test(size=(130, 30)) as pilot:
        await await_booted(app, pilot)
        app._sync_ask_surface(ask_rows([_bridge_row("b1", status=status)]))
        await _settle(pilot)
        app._expand_asks()
        await _settle(pilot)
        app.query_one(AskPickerScreen).answer_current(["Approve"])
        await _settle(pilot, 6)
        assert session.decided == [("b1", "bmsg_1", "approve")]
        assert session.answered == []  # the ordinary door is never used for a request
        # ...and the dead-end warning the plain door answers with is gone.
        notices = [block.text() for block in app.query(NoticeBlock)]
        assert not any(Session.BRIDGE_DECISION_DOOR_REQUIRED in text for text in notices), notices


async def test_an_ordinary_ask_still_answers_through_the_owner_contract(enabled, isolated_index):
    """The other half of the row-picked door: nothing moved for ordinary asks."""
    session = _RecordingSession()
    app = _app(session)
    async with app.run_test(size=(130, 30)) as pilot:
        await await_booted(app, pilot)
        app._sync_ask_surface(ask_rows([_row("a1")]))
        await _settle(pilot)
        app._expand_asks()
        await _settle(pilot)
        app.query_one(AskPickerScreen).answer_current(["yes"])
        await _settle(pilot, 6)
        assert session.answered == [("a1", {"q1": ["yes"]}, "terminal")]
        assert session.decided == []


async def test_a_refused_bridge_decision_reaches_the_surface_typed(enabled, isolated_index):
    """The door's refusal is reported in its own words, and the ask is not lost."""
    session = _RecordingSession()
    session.bridge_ask_ids = {"b1"}
    session.decide_refusal = {
        "ok": False,
        "code": "decision_expired",
        "error": "that answer expired before it could be sent — please answer again",
    }
    app = _app(session)
    async with app.run_test(size=(130, 30)) as pilot:
        await await_booted(app, pilot)
        app._sync_ask_surface(ask_rows([_bridge_row("b1")]))
        await _settle(pilot)
        app._expand_asks()
        await _settle(pilot)
        app.query_one(AskPickerScreen).answer_current(["Approve"])
        await _settle(pilot, 6)
        assert session.decided == [("b1", "bmsg_1", "approve")]
        assert session.answered == []
        notices = [block.text() for block in app.query(NoticeBlock)]
        assert any("expired before it could be sent" in text for text in notices), notices


def test_bridge_decision_target_reads_option_ids_and_ignores_ordinary_asks() -> None:
    """Only a request's own question decides, and its option ID is the word."""

    ordinary = ask_rows([_row("a1")])[0]
    assert bridge_decision_target(ordinary, {"q1": ["yes"]}) is None
    bridge = ask_rows([_bridge_row("b1")])[0]
    assert bridge_decision_target(bridge, {"bridge-bmsg_1": ["Approve"]}) == (
        "b1",
        "bmsg_1",
        "approve",
    )
    assert bridge_decision_target(bridge, {"bridge-bmsg_1": ["deny"]}) == (
        "b1",
        "bmsg_1",
        "deny",
    )
    # No pick, or more than one, is never a decision.
    assert bridge_decision_target(bridge, {}) is None
    assert bridge_decision_target(bridge, {"bridge-bmsg_1": ["Approve", "Deny"]}) is None


async def test_a_fleet_row_of_another_session_answers_through_the_engage_chain(
    enabled, isolated_index, monkeypatch
):
    record: dict[str, Any] = {}
    _patch_engage(monkeypatch, record)
    _seed(isolated_index, "s-other", [_row("b1")])
    app = _app()
    async with app.run_test(size=(130, 30)) as pilot:
        await await_booted(app, pilot)
        row = ask_rows([_row("b1", session_id="s-other")])[0]
        await app._fleet_ask_worker(row, "respond", {"q1": ["Yes"]})
        assert record["engage"] == ("s-other", "AskErrand", "b1")
        assert record["respond"] == ("b1", {"q1": ["Yes"]}, "terminal")
        assert record["closed"] is True


async def test_a_fleet_decline_rides_the_engage_chain(enabled, isolated_index, monkeypatch):
    # The DISMISS half of this cell moved to its own test (fork A, §14): a
    # decline is an answer to the agent, so it still needs a runtime; a dismissal
    # no longer does, and asserting both through one engage record would hide
    # which arm each op takes.
    record: dict[str, Any] = {}
    _patch_engage(monkeypatch, record)
    _seed(isolated_index, "s-other", [_row("b1")])
    app = _app()
    async with app.run_test(size=(130, 30)) as pilot:
        await await_booted(app, pilot)
        rows = ask_rows([_row("b1", session_id="s-other")])
        await app._fleet_ask_worker(rows[0], "decline", None)
        assert record["decline"] == ("b1", "terminal")


async def test_a_fleet_dismiss_takes_the_no_boot_path(enabled, isolated_index, monkeypatch):
    """FORK A (§14): a fleet dismiss boots NOTHING, not even the row's session.

    A fleet row belongs to a conversation that is not running — that is why it is
    in the fleet list at all — so the engage chain would boot one for a view
    action. The no-boot door answers instead, with the row's own session and id,
    and the engage seam is never touched.
    """
    from local_operator.asks import dismiss as dismiss_module

    calls: list[tuple[str, str, str]] = []

    async def spy(
        config_dir, session_id, ask_id, *, by="", reason=None, now_ms=None
    ):  # noqa: ANN001
        calls.append((session_id, ask_id, by))
        return {"ok": True}

    monkeypatch.setattr(dismiss_module, "dismiss_cold", spy)
    record: dict[str, Any] = {}
    _patch_engage(monkeypatch, record)
    _seed(isolated_index, "s-other", [_row("b2", status="timed_out")])
    app = _app()
    async with app.run_test(size=(130, 30)) as pilot:
        await await_booted(app, pilot)
        row = ask_rows([_row("b2", status="timed_out", session_id="s-other")])[0]
        await app._fleet_ask_worker(row, "dismiss", None)
    assert calls == [("s-other", "b2", "terminal")]
    # No engage, no dial, no client: the record is written by the spy above and
    # by nothing else.
    assert record == {}


async def test_a_fleet_dismiss_forwards_the_operator_reason(enabled, isolated_index, monkeypatch):
    """R5: the chooser's word rides the LIVE door too.

    The fleet list is where a stale ask is most often noticed (it is the queue of
    conversations you are not sitting in), so the two-choice card's reason has to
    survive the engage seam — the queue records it, and the agent acts on it.
    """
    from local_operator.asks import dismiss as dismiss_module

    async def live_owner(
        config_dir, session_id, ask_id, *, by="", reason=None, now_ms=None
    ):  # noqa: ANN001
        # The cold door's own answer when a runtime DOES own the ask: the worker
        # then takes the live arm, which is the door this test is about.
        return {"ok": False, "code": "ask_owner_present"}

    monkeypatch.setattr(dismiss_module, "dismiss_cold", live_owner)
    record: dict[str, Any] = {}
    _patch_engage(monkeypatch, record)
    _seed(isolated_index, "s-other", [_row("b1")])
    app = _app()
    async with app.run_test(size=(130, 30)) as pilot:
        await await_booted(app, pilot)
        row = ask_rows([_row("b1", session_id="s-other")])[0]
        await app._fleet_ask_worker(row, "dismiss", None, "answered_in_chat")
    assert record["engage"] == ("s-other", "AskErrand", "b1")
    assert record["dismiss"] == ("b1", "terminal", "answered_in_chat")


async def test_a_cold_fleet_dismiss_forwards_the_reason_and_boots_nothing(
    enabled, isolated_index, monkeypatch
):
    """The no-boot door records the same word (§14 + R5): the surface decides WHY,
    and which door the row happened to take is not the operator's concern."""
    from local_operator.asks import dismiss as dismiss_module

    calls: list[tuple[str, str, str, str | None]] = []

    async def spy(
        config_dir, session_id, ask_id, *, by="", reason=None, now_ms=None
    ):  # noqa: ANN001
        calls.append((session_id, ask_id, by, reason))
        return {"ok": True}

    monkeypatch.setattr(dismiss_module, "dismiss_cold", spy)
    record: dict[str, Any] = {}
    _patch_engage(monkeypatch, record)
    _seed(isolated_index, "s-other", [_row("b2")])
    app = _app()
    async with app.run_test(size=(130, 30)) as pilot:
        await await_booted(app, pilot)
        row = ask_rows([_row("b2", session_id="s-other")])[0]
        await app._fleet_ask_worker(row, "dismiss", None, "moot")
    assert calls == [("s-other", "b2", "terminal", "moot")]
    assert record == {}


async def test_a_refused_fleet_dismiss_says_so_in_the_asks_own_words(
    enabled, isolated_index, monkeypatch
):
    """A no-boot refusal reaches the user in the queue's words, through the same
    toast a refused answer uses — the refusal is the message, and it must not be
    swallowed into a silent row."""
    from local_operator.asks import dismiss as dismiss_module

    async def refuse(
        config_dir, session_id, ask_id, *, by="", reason=None, now_ms=None
    ):  # noqa: ANN001
        return {"ok": False, "error": "only a timed-out ask can be dismissed; it is still open."}

    monkeypatch.setattr(dismiss_module, "dismiss_cold", refuse)
    record: dict[str, Any] = {}
    _patch_engage(monkeypatch, record)
    _seed(isolated_index, "s-other", [_row("b2", status="timed_out")])
    app = _app()
    seen: list[str] = []
    async with app.run_test(size=(130, 30)) as pilot:
        await await_booted(app, pilot)
        monkeypatch.setattr(app, "_ask_gesture_refusal", lambda text: seen.append(text))
        row = ask_rows([_row("b2", status="timed_out", session_id="s-other")])[0]
        await app._fleet_ask_worker(row, "dismiss", None)
    assert seen == ["only a timed-out ask can be dismissed; it is still open."]
    assert record == {}


async def test_an_unexpected_fleet_dismiss_failure_is_worded_as_a_dismissal(
    enabled, isolated_index, monkeypatch
):
    """Design round 1, D2: the TUI's fallback sentence must name the act that failed.

    ``_fleet_ask_worker``'s fallback is "the answer could not be delivered.", which
    is the right sentence for the three ops that HAVE an answer to deliver — and
    the wrong one for a dismissal, whose whole promise is that nothing is sent. It
    fires only when the exception carries no message (every refusal from
    ``dismiss_cold`` carries its own), and then the user is told an answer failed
    to arrive when no answer was ever in play.
    """
    from local_operator.asks import dismiss as dismiss_module

    async def boom(
        config_dir, session_id, ask_id, *, by="", reason=None, now_ms=None
    ):  # noqa: ANN001
        # The empty-message shape this branch is about — a write error with no
        # sentence of its own is exactly what D2 measured.
        raise RuntimeError("")

    monkeypatch.setattr(dismiss_module, "dismiss_cold", boom)
    record: dict[str, Any] = {}
    _patch_engage(monkeypatch, record)
    _seed(isolated_index, "s-other", [_row("b2", status="timed_out")])
    app = _app()
    seen: list[str] = []
    async with app.run_test(size=(130, 30)) as pilot:
        await await_booted(app, pilot)
        monkeypatch.setattr(app, "_ask_gesture_refusal", lambda text: seen.append(text))
        row = ask_rows([_row("b2", status="timed_out", session_id="s-other")])[0]
        await app._fleet_ask_worker(row, "dismiss", None)
    assert seen == ["the dismissal could not be recorded."]
    assert record == {}


async def test_a_refused_fleet_answer_says_so_in_the_asks_own_words(
    enabled, isolated_index, monkeypatch
):
    record: dict[str, Any] = {}
    _patch_engage(monkeypatch, record, raise_on={"respond"})
    _seed(isolated_index, "s-other", [_row("b1")])
    seen: list[str] = []
    app = _app()
    async with app.run_test(size=(130, 30)) as pilot:
        await await_booted(app, pilot)
        monkeypatch.setattr(app, "_ask_gesture_refusal", lambda text: seen.append(text))
        row = ask_rows([_row("b1", session_id="s-other")])[0]
        await app._fleet_ask_worker(row, "respond", {"q1": ["Yes"]})
        assert seen and "may belong elsewhere" in seen[0]
        assert record["closed"] is True


async def test_a_fleet_row_of_this_session_keeps_the_owner_contract(enabled, isolated_index):
    session = _RecordingSession()
    app = _app(session)
    async with app.run_test(size=(130, 30)) as pilot:
        await await_booted(app, pilot)
        app._ask_scope = SCOPE_FLEET
        own = ask_rows([_row("a1", session_id=str(session.session_id))])[0]
        other = ask_rows([_row("b1", session_id="s-other")])[0]
        app._ask_fleet_rows = [own, other]
        assert app._fleet_answer_starts_here(own) is False
        assert app._fleet_answer_starts_here(other) is True
        app._decline_ask("a1")
        await _settle(pilot)
        assert session.declined == [("a1", "terminal")]


async def test_the_settle_handler_routes_by_the_rows_own_session(enabled, isolated_index):
    """The seam the mounted card actually calls: ``_ask_settle_callback(row)``.

    The two halves of DECISION 3 meet here. A row of the adopted session must
    reach the OWNER contract (``_on_queue_ask_settle``), and a row belonging to
    another conversation must reach the engage seam (``_on_fleet_ask_settle``) —
    whichever surface happens to be on screen. Asserted by swapping both targets
    for recorders, so the assertion is about the ROUTE and not about the op.
    """
    session = _RecordingSession()
    app = _app(session)
    async with app.run_test(size=(130, 30)) as pilot:
        await await_booted(app, pilot)
        routed: list[tuple[str, object]] = []
        monkeypatch = pytest.MonkeyPatch()
        monkeypatch.setattr(
            app, "_on_fleet_ask_settle", lambda row, answers: routed.append(("fleet", row))
        )
        monkeypatch.setattr(
            app, "_on_queue_ask_settle", lambda ask_id, answers: routed.append(("owner", ask_id))
        )
        app._ask_scope = SCOPE_FLEET
        own = ask_rows([_row("a1", session_id=str(session.session_id))])[0]
        other = ask_rows([_row("b1", session_id="s-other")])[0]
        app._ask_fleet_rows = [own, other]

        app._ask_settle_callback(own)({"q1": ["Yes"]})
        app._ask_settle_callback(other)({"q1": ["Yes"]})
        assert [kind for kind, _ in routed] == ["owner", "fleet"]
        assert routed[0][1] == "a1"
        assert routed[1][1] is other
        monkeypatch.undo()


async def test_an_in_flight_row_refuses_a_second_gesture(enabled, isolated_index):
    """A7's double-fire guard, at the surface: the mark and the refusal are one state."""
    app = _app()
    async with app.run_test(size=(130, 30)) as pilot:
        await await_booted(app, pilot)
        app._ask_scope = SCOPE_FLEET
        app._ask_fleet_rows = ask_rows([_row("b1", session_id="s-other")])
        app._mount_ask_list(scope=SCOPE_FLEET)
        await _settle(pilot)
        listing = app.query_one(AskQueueList)
        current = listing.current()
        assert current is not None
        assert current.ask_id == "b1"
        listing.set_in_flight("b1", True)
        assert listing.in_flight("b1") is True
        assert listing.render().plain  # paints, does not raise
        posted: list[object] = []
        monkeypatch = pytest.MonkeyPatch()
        monkeypatch.setattr(listing, "post_message", lambda message: posted.append(message))
        listing.action_pick()
        listing.action_decline()
        listing.action_dismiss()
        assert posted == [], "an in-flight row must not fire twice"
        listing.set_in_flight("b1", False)
        listing.action_pick()
        assert len(posted) == 1
        monkeypatch.undo()


async def test_the_fleet_list_opens_from_the_sidebar_note(enabled, isolated_index):
    _seed(isolated_index, "s-other", [_row("b1")])
    app = _app()
    async with app.run_test(size=(130, 30)) as pilot:
        await await_booted(app, pilot)
        app.action_open_fleet_asks()
        await _fleet_door_settled(app, pilot)
        assert app._ask_scope == SCOPE_FLEET
        listing = app.query_one(AskQueueList)
        assert listing._scope == SCOPE_FLEET
        assert "All conversations" in listing.header_text(200)
        assert [row.ask_id for row in listing.rows] == ["b1"]
        # Leaving the surface leaves the scope with it.
        app._collapse_asks()
        await _settle(pilot)
        assert app._ask_scope == SCOPE_SESSION
        assert app._ask_fleet_rows == []


# -- round 2: the blockers and the majors ------------------------------------
#
# Each of these reproduces a finding from the round-1 reviews. They are grouped
# here rather than beside their subjects because what they have in common is the
# SHAPE of the failure: a surface that a snapshot, a second press or a second
# gesture used to take away.


async def test_a_snapshot_never_tears_down_a_fleet_list_or_card(enabled, isolated_index):
    """F1, reproduced: both teardown checks read the CURRENT session's rows.

    A fleet row belongs to another conversation, so it is never in this
    session's fold — and a snapshot lands on any state change, so the door
    opened and the surface vanished under the reader.
    """
    _seed(isolated_index, "s-other", [_row("b1")])
    app = _app()
    async with app.run_test(size=(130, 30)) as pilot:
        await await_booted(app, pilot)
        # Pilot ticks do not join admission. Priming with None would make the
        # eventual legitimate session swap compete with the snapshot under test.
        async with asyncio.timeout(30):  # Deadlock guard, not a startup-speed assertion.
            for worker in list(app.workers):
                if worker.group == "session":
                    await worker.wait()
        assert app._session is not None, "snapshot fixture requires an admitted session"
        # PRIME THE SWAP DETECTOR FIRST, so only the two teardown checks under
        # test can fire: a session SWAP legitimately collapses the surface (the
        # dock belongs to the conversation), and a fleet surface must be judged
        # against the branches the reviewer named.
        app._ask_session = app._session
        app.action_open_fleet_asks()
        async with asyncio.timeout(30):
            listing = await _fleet_list_ready(app, "b1")
        assert app._ask_scope == SCOPE_FLEET
        # The ordinary fleet-door case: nothing outstanding HERE, so the
        # snapshot carries no current-session rows at all.
        app._sync_ask_surface(ask_rows([]))
        await _settle(pilot)
        assert app._ask_scope == SCOPE_FLEET
        assert list(app.query(AskQueueList)) == [listing]

        # ...and the CARD, which is how a fleet row is actually answered.
        app.on_ask_queue_list_picked(AskQueueList.Picked("b1"))
        await _settle(pilot, 4)
        assert app._ask_card is not None
        app._sync_ask_surface(ask_rows([]))
        await _settle(pilot)
        assert app._ask_card is not None and app._ask_card.is_attached

        # CONTROL: the session scope still collapses with its last row, which is
        # the behaviour these checks exist for.
        app._collapse_asks()
        await _settle(pilot)
        app._sync_ask_surface(ask_rows([_row("a1")]))
        await _settle(pilot)
        app._mount_ask_list(scope=SCOPE_SESSION)
        await _settle(pilot)
        assert app.query(AskQueueList)
        app._sync_ask_surface(ask_rows([]))
        await _settle(pilot)
        assert not app.query(AskQueueList)


async def test_the_fleet_door_never_mounts_a_second_list(enabled, isolated_index):
    """U1, reproduced: a second press raised `DuplicateIds` and ended the app.

    Both ways in — the note pressed again while the fleet list is up, and `f4`'s
    session list followed by the note — must land on the ONE live widget.
    """
    _seed(isolated_index, "s-other", [_row("b1")])
    app = _app()
    async with app.run_test(size=(130, 30)) as pilot:
        await await_booted(app, pilot)
        app.action_open_fleet_asks()
        await _fleet_door_settled(app, pilot)
        first = app.query_one(AskQueueList)
        # A SECOND press: the read is repeated, the widget is not.
        app.action_open_fleet_asks()
        await _fleet_door_settled(app, pilot)
        assert list(app.query(AskQueueList)) == [first]
        assert app._ask_scope == SCOPE_FLEET

        # `f4` puts the SESSION list up (two rows, so it is the LIST and not a
        # card); the note then swaps the SAME widget over to the fleet scope.
        app._sync_ask_surface(ask_rows([_row("a1"), _row("a2")]))
        await _settle(pilot)
        app.action_toggle_asks()
        await _settle(pilot, 4)
        session_listing = app.query_one(AskQueueList)
        assert session_listing._scope == SCOPE_SESSION
        app.action_open_fleet_asks()
        await _fleet_door_settled(app, pilot)
        assert list(app.query(AskQueueList)) == [session_listing]
        assert session_listing._scope == SCOPE_FLEET
        assert app._ask_scope == SCOPE_FLEET
        assert app._ask_fleet_rows and app._ask_fleet_rows[0].ask_id == "b1"


async def test_a_second_fleet_gesture_is_dropped_and_the_first_engage_survives(
    enabled, isolated_index, monkeypatch
):
    """F2/U5: the guard belongs to the ask id, not to a widget the flow replaces.

    The engage window is the phone's own (30 s + 15 s). A second gesture must be
    dropped WITHOUT re-running the worker, because the group is `exclusive` and
    a re-run would cancel the engage that is already mid-dial.
    """
    hold = asyncio.Event()
    engages: list[Any] = []
    record: dict[str, Any] = {}

    async def _fake(config_dir, session_id, work, **kwargs):
        engages.append((str(session_id), getattr(work, "ask_id", None)))
        await hold.wait()
        return _FakeAttachClient(record), "detail"

    monkeypatch.setattr("local_operator.mobile.attach_client.engage_session_client", _fake)
    _seed(isolated_index, "s-other", [_row("b1")])
    app = _app()
    async with app.run_test(size=(130, 30)) as pilot:
        await await_booted(app, pilot)
        app._ask_fleet_rows = ask_rows([_row("b1", session_id="s-other")])
        app._ask_scope = SCOPE_FLEET
        app._mount_ask_list(scope=SCOPE_FLEET)
        await _settle(pilot)
        listing = app.query_one(AskQueueList)
        row = listing.rows[0]

        app._run_fleet_ask_op(row, "respond", answers={"q1": ["Yes"]})
        await _settle(pilot, 3)
        assert row.ask_id in app._ask_in_flight
        assert listing.in_flight(row.ask_id) is True
        # THE FEEDBACK (U5): the row says it is being sent, in the widget the
        # user is looking at, for the whole window the card could not show it.
        assert IN_FLIGHT_MARK in listing.render().plain

        app._run_fleet_ask_op(row, "respond", answers={"q1": ["Yes"]})
        await _settle(pilot, 2)
        assert len(engages) == 1

        hold.set()
        await _settle(pilot, 8)
        assert len(engages) == 1
        assert record["respond"] == ("b1", {"q1": ["Yes"]}, "terminal")
        assert record["closed"] is True
        assert app._ask_in_flight == set()


async def _fleet_door_settled(app, pilot) -> None:
    """Return once the fleet door's read has landed a list in the prompt host.

    IDEMPOTENCE ASKS A DIFFERENT QUESTION THAN ``_fleet_list_ready`` DOES: that
    one asserts a named row exists (a snapshot fixture's precondition), while the
    door tests need "the read this press started has finished", whatever it
    landed. ``settle`` is the shape for that — it joins the ONE finite
    ``ask-fleet`` worker, and returns only when the group is empty AND the list
    is up, so a press that re-points an already-mounted list (the second press)
    cannot pass on the first press's widget.

    WHY NOT ``_settle(pilot, 6)``. ``_load_fleet_asks``' first hop is
    ``asyncio.to_thread(store.index_asks, ...)`` and its second is the catalogue
    titles; a turn count cannot bound either. Measured with a synthetic 1 s
    ``index_asks``, the worker was still RUNNING after six pauses with no list
    mounted — the shape of main run 44983433612, ``NoMatches: No nodes match
    'AskQueueList'``. ``LOP_TEST_SLOW_BOOT_WARM_S`` does not reach this worker
    (it slows the SESSION warm-up), so this wait is what the door needs and the
    boot wait is what the adoption needs; a door test has both.
    """
    await settle(
        pilot,
        lambda: app._ask_scope == SCOPE_FLEET and bool(app.query(AskQueueList)),
        what="fleet ask list mounted",
        workers=("ask-fleet",),
    )


async def _fleet_list_ready(app, ask_id, waiting: asyncio.Event | None = None):
    # Pilot turns do not join the off-thread index read or the title lookup.
    # A user cannot pick a row before its list is mounted; a direct Picked
    # message must respect that same affordance. Join ONLY this finite worker,
    # never the app's periodic/background workers, then await real DOM mounts.
    workers = [worker for worker in app.workers if worker.group == "ask-fleet"]
    # A fast completed worker can already have left the manager; the mounted
    # row below is authoritative in that case, not the worker registry entry.
    assert len(workers) <= 1, "the fleet load is exclusive"
    if waiting is not None:
        waiting.set()
    for worker in workers:
        await worker.wait()
    listing = app._ask_list
    assert listing is not None and any(
        row.ask_id == ask_id for row in listing.rows
    ), f"fleet ask fixture missing expected row: {ask_id}"
    await listing._mounted_event.wait()
    assert listing.is_mounted
    assert app.query_one(AskQueueList) is listing, "published fleet list must remain attached"
    return listing


async def test_fleet_list_readiness_does_not_hide_a_missing_seed(enabled, isolated_index):
    # Joining publication must not turn an empty/wrong index into a passing
    # snapshot fixture: the expected row is still a hard precondition.
    app = _app()
    async with app.run_test(size=(130, 30)):
        app.action_open_fleet_asks()
        with pytest.raises(AssertionError, match="fleet ask fixture missing expected row: b1"):
            async with asyncio.timeout(30):
                await _fleet_list_ready(app, "b1")


async def _fleet_card_ready(app, pilot, ask_id, waiting):
    await _fleet_list_ready(app, ask_id, waiting)
    app.on_ask_queue_list_picked(AskQueueList.Picked(ask_id))
    assert app._ask_card is not None, "the row's card must mount"
    await app._ask_card._mounted_event.wait()
    assert app._ask_card.is_mounted


@pytest.mark.parametrize("hold_publication", [False, True])
async def test_answering_from_the_card_hands_the_user_the_list_in_flight(
    enabled, isolated_index, monkeypatch, hold_publication
):
    """U5: the card's own keys latch, so it cannot be the feedback surface."""
    hold = asyncio.Event()
    record: dict[str, Any] = {}
    engaged: list[str] = []
    returned, release, waiting, closed = (asyncio.Event() for _ in range(4))
    native_thread, native_close = asyncio.to_thread, _FakeAttachClient.close

    async def held_thread(function, *args, **kwargs):
        # Hold DELIVERY, after a real filesystem read, not the result itself.
        # This pins the old early-Picked race without scheduler sleeps or fake rows.
        result = await native_thread(function, *args, **kwargs)
        if hold_publication and function is store.index_asks and not returned.is_set():
            assert any(row.get("ask_id") == "b1" for row in result)
            returned.set()
            await release.wait()
        return result

    def close(client):
        native_close(client)
        closed.set()

    monkeypatch.setattr(asyncio, "to_thread", held_thread)
    monkeypatch.setattr(_FakeAttachClient, "close", close)

    async def _fake(config_dir, session_id, work, **kwargs):
        engaged.append(str(session_id))
        await hold.wait()
        return _FakeAttachClient(record), "detail"

    monkeypatch.setattr("local_operator.mobile.attach_client.engage_session_client", _fake)
    _seed(isolated_index, "s-other", [_row("b1")])
    app = _app()
    async with app.run_test(size=(130, 30)) as pilot:
        await await_booted(app, pilot)
        app.action_open_fleet_asks()
        ready = asyncio.create_task(_fleet_card_ready(app, pilot, "b1", waiting))
        witness = asyncio.create_task(waiting.wait())
        try:
            if hold_publication:
                async with asyncio.timeout(5):
                    await returned.wait()
                    await asyncio.wait((ready, witness), return_when=asyncio.FIRST_COMPLETED)
                    if ready.done():
                        await ready  # The predecessor must fail its actual card assertion.
                    assert not ready.done() and app._ask_card is None
                    assert app._ask_fleet_rows == []
                    release.set()
            async with asyncio.timeout(5):
                await ready
        finally:
            release.set()
            for task in (ready, witness):
                if not task.done():
                    task.cancel()
                await asyncio.gather(task, return_exceptions=True)
        row = app._ask_fleet_rows[0]
        app._ask_settle_callback(row)({"q1": ["Yes"]})
        await _settle(pilot, 3)
        assert app._ask_card is None
        listing = app.query_one(AskQueueList)
        assert listing.in_flight("b1") is True
        assert IN_FLIGHT_MARK in listing.render().plain
        app._run_fleet_ask_op(row, "respond", answers={"q1": ["Yes"]})
        answer_workers = [worker for worker in app.workers if worker.group == "ask-fleet-b1"]
        assert len(answer_workers) == 1
        hold.set()
        async with asyncio.timeout(5):
            await closed.wait()
            await answer_workers[0].wait()
        assert app._ask_in_flight == set()
        assert engaged == ["s-other"]
        assert record["closed"] is True
        assert record["respond"] == ("b1", {"q1": ["Yes"]}, "terminal")


async def test_the_kill_switch_clears_marks_that_were_already_painted(
    monkeypatch, enabled, isolated_index
):
    """F4: the flag-off branch returned BEFORE the push, so paint survived it."""
    _seed(isolated_index, "s-other", [_row("b1")])
    app = _app()
    async with app.run_test(size=(130, 30)) as pilot:
        await await_booted(app, pilot)
        sidebar = app._session_sidebar
        # PAINT first, through the app's own painter — the frame a user could
        # have been looking at when the flag went off.
        app._ask_marks = {"s-other": 1}
        app._paint_sidebar_asks()
        await _settle(pilot)
        assert sidebar._asking == {"s-other": 1}
        assert sidebar._asks_total == 1
        monkeypatch.setattr(policy, "NONBLOCKING_ASK", False)
        app._paint_sidebar_asks()
        await _settle(pilot)
        assert sidebar._asking == {}
        assert sidebar._asks_total == 0
        assert sidebar._asks_note() == ""


async def test_a_session_at_the_projection_cap_withholds_the_split(enabled, isolated_index):
    """F6: the one place a backend tally exists is the index this list reads."""
    _seed(isolated_index, "s-big", [_row(f"c{i}") for i in range(policy.PROJECTION_CAP)])
    app = _app()
    async with app.run_test(size=(130, 30)) as pilot:
        await await_booted(app, pilot)
        app.action_open_fleet_asks()
        await _fleet_door_settled(app, pilot)
        listing = app.query_one(AskQueueList)
        assert app._ask_fleet_truncated is True
        assert app._ask_fleet_open_count == policy.PROJECTION_CAP
        painted = listing.header_text(200)
        assert f"{policy.PROJECTION_CAP} outstanding" in painted
        # The CLAUSE withholds the split; the three segments keep their live
        # counts, which is what makes the three-way control a control (ask 3).
        clause = painted.split("   All ·")[0]
        assert "moved on" not in clause and "settled" not in clause

    # ...and a queue BELOW the cap still states its split. Checked on the
    # helper with a synthetic read: the seeded root above is at the cap, so a
    # second app boot in the same root would inherit it.
    app._refresh_fleet_count_facts(
        [
            {"session_id": "s1", "status": "open"},
            {"session_id": "s1", "status": "open"},
        ]
    )
    assert app._ask_fleet_truncated is False
    assert app._ask_fleet_open_count == 2


async def test_a_fleet_row_with_no_session_id_fails_loudly_not_sideways(
    enabled, isolated_index, monkeypatch
):
    """F10: an empty id is not a licence to answer whoever is on screen."""
    record: dict[str, Any] = {}
    _patch_engage(monkeypatch, record, raise_on={"respond"})
    session = _RecordingSession()
    app = _app(session)
    async with app.run_test(size=(130, 30)) as pilot:
        await await_booted(app, pilot)
        app._ask_scope = SCOPE_FLEET
        orphan = ask_rows([_row("b1")])[0]
        assert orphan.session_id == ""
        assert app._fleet_answer_starts_here(orphan) is True
        seen: list[str] = []
        monkeypatch.setattr(app, "_ask_gesture_refusal", lambda text: seen.append(text))
        await app._fleet_ask_worker(orphan, "respond", {"q1": ["Yes"]})
        # The refusal is stated, and the ON-SCREEN session answers nothing.
        assert seen
        assert session.answered == []


async def test_a_fleet_row_names_the_conversation_the_sidebar_names(
    enabled, isolated_index, monkeypatch
):
    """U8/U6: the catalogue's title, not the cwd's last segment."""
    _seed(isolated_index, "s-other", [_row("b1")])

    class _Entry:
        id = "s-other"
        subagent = False

        class row:  # noqa: N801 — mirrors the catalogue's own attribute
            name = "Enrichment backfill review"

    monkeypatch.setattr(
        "local_operator.tui.session_catalog.load_catalog", lambda *a, **k: [_Entry()]
    )
    app = _app()
    async with app.run_test(size=(130, 30)) as pilot:
        await await_booted(app, pilot)
        app.action_open_fleet_asks()
        await _fleet_door_settled(app, pilot)
        listing = app.query_one(AskQueueList)
        painted = listing.render().plain
        # Clipped to the handle budget by design: a title is a sentence and
        # this is a tail.
        assert "Enrichment backfill rev" in painted
        assert "s-other" not in painted


# -- round 2: the residuals the reviewer's delta pass found -------------------


async def test_a_frontend_snapshot_keeps_the_capped_fleets_backend_tally(enabled, isolated_index):
    """F12, on a LIVE surface (round 3: Q6 corrected this cell's vacuity).

    The door mounts the list with the index's own tally and cap-detection;
    ``_sync_ask_surface``'s fleet branch is the writer that fires on every
    frontend snapshot, and before F12 it called ``set_rows`` without either — so
    the first snapshot after the door opened reset them and the header fell back
    to a row-derived split on a capped index.

    WHY THIS CELL HAS TO SEED ``_ask_session``. ``_sync_ask_surface`` distinguishes
    a session SWAP by comparing the app's session with ``_ask_session``, which
    only it writes — and the adopt-time snapshot that sets it runs from
    ``subscribe_frontend``, which the harness session does not implement. Without
    the seed, the cell's own first snapshot LOOKED like a swap, collapsed the
    list, and the assertion then read a DETACHED widget: QA reproduced it passing
    with the fleet branch's facts removed entirely. Modelled here the way
    production does it, and asserted against the widget the app registry holds
    (``query_one`` raises if the surface is gone). The pre-fix writer is replayed
    at the end so the cell fails if the mechanism it guards stops mattering.
    """
    _seed(isolated_index, "s-big", [_row(f"c{i}") for i in range(policy.PROJECTION_CAP)])
    session = _RecordingSession()
    app = _app(session)
    async with app.run_test(size=(130, 30)) as pilot:
        await await_booted(app, pilot)
        # The adopt-time snapshot's effect: a real Session implements
        # `subscribe_frontend` (`local_operator/session/session.py`), so by the
        # time a user can press anything this is already the live session.
        app._ask_session = session
        app.action_open_fleet_asks()
        await _fleet_door_settled(app, pilot)
        live = app.query_one(AskQueueList)  # raises if the surface is not mounted
        assert f"{policy.PROJECTION_CAP} outstanding" in live.header_text(200)

        # THE SNAPSHOT THE WIRE SENDS while the fleet list is up: the current
        # session's rows, which is a different queue entirely.
        app._sync_ask_surface(ask_rows([_row("s1")]))
        await _settle(pilot)
        live = app.query_one(AskQueueList)
        after = live.header_text(200)
        assert f"{policy.PROJECTION_CAP} outstanding" in after, (
            "the snapshot reset the fleet's backend tally — the header is now "
            "reading a row-derived split over an index it cannot see the end of"
        )
        clause = after.split("   All ·")[0]
        assert "moved on" not in clause and "settled" not in clause

        # THE PRE-FIX WRITER, REPLAYED — the same call WITHOUT the two facts,
        # which is exactly what the fleet branch did before F12: the header
        # reverts to a row-derived split. If this stops holding, the assertion
        # above is no longer discriminating either.
        live.set_rows(app._ask_fleet_rows, now_ms=app._ask_now_ms())
        reverted = live.header_text(200)
        assert f"{policy.PROJECTION_CAP} outstanding" not in reverted
        # ...and the row-derived clause is what it falls back to: 20 rows read as
        # "20 questions waiting", the exact sentence F6/F12 exist to prevent.
        assert f"{policy.PROJECTION_CAP} questions waiting" in reverted


async def test_a_fleet_list_arms_the_countdown_clock_with_no_current_asks(enabled, isolated_index):
    """F14: the deadline clock reads the ACTIVE scope's rows.

    ``_sync_ask_tick`` armed on ``self._ask_rows`` — the CURRENT session's rows —
    and was called only from the frontend snapshot. At the fleet door the
    ordinary case is a session with NO asks of its own (the note counts other
    conversations'), so nothing armed and the fleet rows' ``expires in 41 m``
    stayed frozen at the ``now_ms`` they were mounted with.
    """
    _seed(isolated_index, "s-other", [_row("o1")])
    app = _app()
    async with app.run_test(size=(130, 30)) as pilot:
        await await_booted(app, pilot)
        assert app._ask_rows == []
        assert app._ask_tick is None
        app.action_open_fleet_asks()
        await _fleet_door_settled(app, pilot)
        assert app._ask_rows == [], "the fleet door must not need current-session rows"
        assert app._ask_fleet_rows, "the door read the index"
        assert app._ask_tick is not None, "a fleet list with deadlines on screen has no clock"

        # ...and it stops again when the active scope has nothing. The clock is
        # stopped, never merely paused: a surface with no deadline carries none.
        app._ask_scope = SCOPE_SESSION
        app._ask_fleet_rows = []
        app._sync_ask_tick()
        assert app._ask_tick is None


async def test_the_fleet_submit_path_drops_the_cards_draft(enabled, isolated_index, monkeypatch):
    """F18: the two settle routes have to agree about an answered ask's draft.

    The BACK-OUT (a partial map) deliberately keeps it — the user is returning
    to the list and may re-pick the row — while a submitted answer is terminal,
    which is why the session-scope path pops. The fleet path did not, so the
    two routes differed; the pop is asserted on both, one line apart.
    """
    record: dict[str, Any] = {}
    _patch_engage(monkeypatch, record)
    _seed(isolated_index, "s-other", [_row("b1"), _row("b2")])
    app = _app()
    async with app.run_test(size=(130, 30)) as pilot:
        await await_booted(app, pilot)
        app._ask_scope = SCOPE_FLEET
        rows = ask_rows([_row("b1", session_id="s-other"), _row("b2", session_id="s-other")])
        app._ask_fleet_rows = rows

        # The BACK-OUT keeps the draft: the user is coming back to this row. A
        # PARTIAL map on a two-question ask is the shape that reaches it (§5.0's
        # D5: Escape mid-walk resolves with what was answered so far).
        two = _row("b1", session_id="s-other")
        two["questions"] = [
            *two["questions"],
            {**two["questions"][0], "id": "q2", "question": "And the other one?"},
        ]
        back_out = ask_rows([two])[0]
        app._ask_fleet_rows = [back_out, rows[1]]
        app._ask_drafts["b1"] = "half-typed"
        app._on_fleet_ask_settle(back_out, {"q1": ["Yes"]})
        assert app._ask_drafts.get("b1") is not None, "the back-out must keep the draft"

        # The SUBMIT drops it: the ask is answered and cannot be picked again.
        app._ask_drafts["b2"] = "typed"
        app._on_fleet_ask_settle(rows[1], {"q1": ["Yes"]})
        await _settle(pilot, 4)
        assert "b2" not in app._ask_drafts
        assert record["respond"] == ("b2", {"q1": ["Yes"]}, "terminal")


async def test_the_fleet_rows_carry_their_own_handles_at_the_doors_own_width(
    enabled, isolated_index
):
    """U14: at 100x30 the scope tell is the ROW HANDLES, not the header.

    The door's own path is `f9` (the sidebar docks) on a 100-column terminal,
    which leaves the list ~63 cells — narrow enough that the header's two-rung
    ladder drops the SUBJECT as well as the drawer clause, so the fleet list and
    the session list are textually identical above the rows. This pins the fact
    the amendment records instead of the claim it used to make: the handles are
    what tells the scopes apart there.
    """
    _seed(isolated_index, "s-pergamon", [_row("p1")])
    _seed(isolated_index, "s-tools", [_row("t1")])
    app = _app()
    async with app.run_test(size=(100, 30)) as pilot:
        await await_booted(app, pilot)
        app._set_sidebar_open(True)
        await _settle(pilot)
        app.action_open_fleet_asks()
        await _fleet_door_settled(app, pilot)
        listing = app.query_one(AskQueueList)
        width = int(listing.content_size.width)
        painted = listing.render().plain.splitlines()
        row_lines = [line for line in painted if "expires in" in line]
        assert row_lines, painted
        assert all(
            "s-pergamon" in line or "s-tools" in line for line in row_lines
        ), f"the handles are the scope tell at {width} cells: {row_lines}"
        # And the subject is what yields there — recorded, not claimed away.
        assert "All conversations" not in listing.header_text(width)


async def test_leaving_the_ask_surface_stops_the_clock_when_no_rows_remain(
    enabled, isolated_index, monkeypatch
):
    """F20: the scope can change in THREE places, and the clock has to follow all.

    `_sync_ask_tick` reads the ACTIVE scope's rows (F14), and the fleet loaders
    armed it — but `_collapse_asks` and `_expand_asks` reset the scope and drop
    the fleet rows without it, so a fleet list's deadline timer outlived the
    surface (a clock with nothing to paint, which this surface's docstring
    forbids: "stopped, never merely paused, when the last row leaves").
    """
    _seed(isolated_index, "s-other", [_row("o1")])
    app = _app()
    async with app.run_test(size=(130, 30)) as pilot:
        await await_booted(app, pilot)
        app._ask_session = app._session
        indexed, release, waiting = (asyncio.Event() for _ in range(3))
        native_thread = asyncio.to_thread

        async def held_index(function, *args, **kwargs):
            result = await native_thread(function, *args, **kwargs)
            if function is store.index_asks and not indexed.is_set():
                # Hold publication of the REAL read, not fabricated rows. Six
                # idle turns never joined this producer; unrelated clock polls
                # or a second load would hide the ordering defect instead.
                indexed.set()
                await release.wait()
            return result

        monkeypatch.setattr(asyncio, "to_thread", held_index)
        app.action_open_fleet_asks()
        ready = asyncio.create_task(_fleet_list_ready(app, "o1", waiting))
        try:
            async with asyncio.timeout(30):
                await indexed.wait()
                await waiting.wait()
                assert not ready.done(), "fleet publication barrier did not join its producer"
                release.set()
                await ready
        finally:
            release.set()
            await asyncio.gather(ready, return_exceptions=True)
        assert app._ask_tick is not None
        app._collapse_asks()
        await _settle(pilot)
        assert app._ask_scope == SCOPE_SESSION and app._ask_fleet_rows == []
        assert app._ask_tick is None, "the fleet list's clock outlived the fleet list"


async def test_the_fleet_tally_applies_the_lapsed_window_like_the_list(enabled, isolated_index):
    """``asks.lapsed_visible_for`` (decision D8, review round 1 R1-1) through the
    APP's own readers: the fleet LIST (``_load_fleet_asks`` and the post-answer
    ``_reload_fleet_rows``) shows a lapsed row under the 7 d default and hides it
    under ``at_expiry``. A stale ``open`` past its deadline is judged lapsed too.

    The TALLY behind the sidebar marks and ``asks: N`` counts answerable rows
    only, under any window (#2481 design D3: a timed-out ask owes no answer), so
    it is the open row alone either way and never names a row the list hides.
    Asserted through ``_ask_fleet_rows`` rather than ``store.index_asks``, so a
    call site that stopped passing the window fails here (#2481 review round 4,
    m1)."""
    from local_operator import settings_io
    from local_operator.config import ConfigManager
    from local_operator.config_watch import process_watcher

    created_at, expires_at = _NOW - 3 * 3_600_000, _NOW - 2 * 3_600_000
    _seed(
        isolated_index,
        "s-lapsed",
        [_row("l1", status="timed_out", created_at=created_at, expires_at=expires_at)],
    )
    _seed(isolated_index, "s-stale", [_row("s1", created_at=created_at, expires_at=expires_at)])
    _seed(isolated_index, "s-open", [_row("o1")])

    def listed(app: OperatorApp) -> set[str]:
        return {row.session_id for row in app._ask_fleet_rows}

    app = _app()
    async with app.run_test(size=(130, 30)) as pilot:
        await await_booted(app, pilot)
        await app._load_fleet_asks()
        await _settle(pilot)
        assert listed(app) == {"s-lapsed", "s-stale", "s-open"}, "the 7 d window lists all three"
        counts, total = app._read_fleet_asks()
        assert counts == {"s-open": 1} and total == 1

        settings_io._store(
            ConfigManager(isolated_index),
            settings_io.BY_KEY["asks.lapsed_visible_for"].path,
            "at_expiry",
        )
        process_watcher(isolated_index).poll_now()
        await app._reload_fleet_rows()
        await _settle(pilot)
        assert listed(app) == {"s-open"}, "the reload after an answer kept a hidden row"
        app._collapse_asks()
        await _settle(pilot)
        await app._load_fleet_asks()
        await _settle(pilot)
        assert listed(app) == {"s-open"}, "the fleet list showed a row past the window"
        counts, total = app._read_fleet_asks()
        assert counts == {"s-open": 1} and total == 1
        assert set(counts) <= listed(app), "the tally names a row the list hides"
