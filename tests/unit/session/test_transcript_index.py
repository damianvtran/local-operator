"""The transcript index: derivation rules, cache invalidation, and the async view.

Every test drives SYNTHETIC journals written in the journal's own row format
(``{"id","ts","type","payload"}`` lines), so the derivation's rules are pinned
on shapes the S3 spike measured in the real store — the run/turn mismatch, steer
rows, hub runs with no user row, ``eligible: false`` settlements, torn tails —
without touching the operator's live sessions.
"""

from __future__ import annotations

import asyncio
import dataclasses
import json
import os
import threading
import time
from pathlib import Path
from typing import Any, Callable

import pytest

from local_operator.compaction.cutpoint import elision_notice_text
from local_operator.harness.types import Message, TextContent
from local_operator.session import transcript_index as ti
from local_operator.session.goal_judge import goal_continuation_prompt
from local_operator.session.transcript import Transcript, encode_message_payload

SID = "aabbccddee01"


@pytest.fixture(autouse=True)
def _clean_module_state():
    """The module keeps process-wide loop state; no test may inherit another's."""
    ti._reset_for_tests()
    yield
    ti._reset_for_tests()


def journal_path(root: Path) -> Path:
    return root / "sessions" / SID / "transcript.jsonl"


def write_rows(root: Path, rows: list[dict[str, Any]]) -> None:
    path = journal_path(root)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, separators=(",", ":")) + "\n")


def user(id_: str, ts: float, text: str = "hello") -> dict[str, Any]:
    return {
        "id": id_,
        "ts": ts,
        "type": "message",
        "payload": {"kind": "message", "role": "user", "content": [{"text": text}]},
    }


def assistant(
    id_: str, ts: float, text: str = "answer", tool_calls: bool = False
) -> dict[str, Any]:
    payload: dict[str, Any] = {"kind": "message", "role": "assistant", "content": [{"text": text}]}
    if tool_calls:
        payload["tool_calls"] = [{"id": "c1", "name": "bash", "arguments": {}}]
    return {"id": id_, "ts": ts, "type": "message", "payload": payload}


def tool(id_: str, ts: float, text: str = "tool output") -> dict[str, Any]:
    return {
        "id": id_,
        "ts": ts,
        "type": "message",
        "payload": {"kind": "message", "role": "tool", "content": [{"text": text}]},
    }


def inject(
    id_: str, ts: float, custom_type: str = "hub_message", text: str = "peer says hi"
) -> dict[str, Any]:
    return {
        "id": id_,
        "ts": ts,
        "type": "message",
        "payload": {"kind": "custom", "custom_type": custom_type, "details": {"text": text}},
    }


#: The continuation text the goal judge persists every few minutes while a goal
#: runs — built through the producer so this fixture cannot drift from it.
GOAL_CONTINUATION = goal_continuation_prompt("make the fold hold")

#: The recogniser's deliberate edge (``is_goal_continuation_instruction``): a
#: message that merely OPENS with the template is the operator's own words.
QUOTE_NEGATIVE = (
    "Continue working toward this goal:\n\n"
    "I know the harness phrases it like this \u2014 this one is me telling you: keep going."
)


def stamped_user(id_: str, ts: float, text: str) -> dict[str, Any]:
    """A harness row as the renderer writes it: a ``Message`` carrying the stamp.

    Built through ``encode_message_payload``, the journal's own writer, so this
    is the row shape the scanner meets live (``provider_payload`` and all)
    rather than a hand-drawn approximation of it.
    """
    message = Message(
        role="user",
        content=[TextContent(text=text)],
        provider_payload={"harness_injected": True},
    )
    return {"id": id_, "ts": ts, "type": "message", "payload": encode_message_payload(message)}


def start(id_: str, ts: float, token: str) -> dict[str, Any]:
    return {
        "id": id_,
        "ts": ts,
        "type": "custom",
        "payload": {
            "custom_type": "attention_started",
            "details": {"conversation_id": f"session/{SID}", "token": token},
        },
    }


def marker(
    id_: str, ts: float, token: str, *, kind: str | None = "complete", eligible: bool = True
) -> dict[str, Any]:
    details: dict[str, Any] = {
        "conversation_id": f"session/{SID}",
        "token": token,
        "eligible": eligible,
    }
    if kind is not None and eligible:
        details["kind"] = kind
        # THE PRODUCER'S ANCHOR (``attention.py``: ``completion-<token>``), which
        # is the id the desktop's reducer keys the record by — see QA round 2, Q5.
        details["anchor"] = f"completion-{token}"
    return {
        "id": id_,
        "ts": ts,
        "type": "custom",
        "payload": {"custom_type": "completion_attention", "details": details},
    }


def kinds(index: ti.TranscriptIndex) -> list[tuple[str, str]]:
    return [(c.kind, c.id) for c in index.checkpoints]


def outcomes(index: ti.TranscriptIndex) -> list[tuple[str, str | None]]:
    return [(c.id, c.outcome) for c in index.checkpoints]


def refreshed(root: Path) -> ti.TranscriptIndex:
    """``refresh_index`` for tests that hold a journal: it returns ``None``
    only for a session with no transcript, and every caller here has one."""
    index = ti.refresh_index(root, SID)
    assert index is not None
    return index


# ---------------------------------------------------------------------------
# Derivation
# ---------------------------------------------------------------------------


def test_scan_derives_user_and_completion_checkpoints_with_outcomes(tmp_path):
    write_rows(
        tmp_path,
        [
            start("s1", 1.0, "t1"),
            user("u1", 1.1, "do the thing"),
            assistant("a1", 1.2, "working"),
            tool("x1", 1.3),
            assistant("a2", 1.4, "done"),
            marker("m1", 1.5, "t1"),
        ],
    )
    index = refreshed(tmp_path)
    assert index is not None
    assert kinds(index) == [("user", "u1"), ("completion", "a2")]
    assert outcomes(index) == [("u1", None), ("a2", "complete")]
    users = [c for c in index.checkpoints if c.kind == "user"]
    comps = [c for c in index.checkpoints if c.kind == "completion"]
    assert users[0].turn == 1 and comps[0].turn == 1
    assert users[0].seq == 1 and comps[0].seq == 4  # journal ordinals, 0-based
    assert comps[0].ts == 1.4
    # tool rows are never docs; user+assistant are.
    assert [(m.id, m.role) for m in index.messages] == [
        ("u1", "user"),
        ("a1", "assistant"),
        ("a2", "assistant"),
    ]


def test_injected_rows_are_docs_not_checkpoints(tmp_path):
    write_rows(
        tmp_path,
        [
            user("u1", 1.0),
            assistant("a1", 1.1),
            inject("i1", 1.2),
            assistant("a2", 1.3),
        ],
    )
    index = refreshed(tmp_path)
    assert kinds(index) == [("user", "u1"), ("completion", "a2")]
    docs = {m.id: m for m in index.messages}
    assert docs["i1"].injected is True and docs["i1"].role == "user"
    assert docs["i1"].text == "peer says hi"
    assert docs["u1"].injected is False and docs["a1"].injected is False


# ---------------------------------------------------------------------------
# Harness provenance (F1 of local-operator-ui#670)
# ---------------------------------------------------------------------------


def test_harness_rows_are_skipped_whole_not_filed_as_the_operator(tmp_path):
    """A continuation row is not the operator's message on ANY index product.

    Both legs, one decision \u2014 the folds' own (``harness/rows.py``): the
    structural stamp on rows this build minted, and the recognisers (chrome
    prompt families, notice heads) on rows written before the stamp existed.
    The row must vanish from BOTH products: no user checkpoint (the rail's
    "Your message" hover filed it as the operator's) and no find doc (a hit
    would reveal-jump to a row no human surface paints). And it must not open
    a phantom turn: u1's span carries on through both continuations to its
    real closing answer, a2.
    """
    write_rows(
        tmp_path,
        [
            user("u1", 1.0, "do the thing"),
            stamped_user("c1", 1.1, GOAL_CONTINUATION),
            assistant("a1", 1.2, "worked on it"),
            user("c2", 1.3, GOAL_CONTINUATION),  # a pre-stamp build's row: text-only evidence
            assistant("a2", 1.4, "carried on"),
            user("n1", 1.45, "[session warning] legacy notice row"),
            user("q1", 1.5, QUOTE_NEGATIVE),
            assistant("a3", 1.6, "understood"),
        ],
    )
    index = refreshed(tmp_path)
    # c1/c2/n1 are gone from checkpoints AND docs; the ordinary u1, the
    # recogniser-negative q1, and every assistant row stay.
    assert kinds(index) == [
        ("user", "u1"),
        ("completion", "a2"),
        ("user", "q1"),
        ("completion", "a3"),
    ]
    assert [(m.id, m.role, m.injected) for m in index.messages] == [
        ("u1", "user", False),
        ("a1", "assistant", False),
        ("a2", "assistant", False),
        ("q1", "user", False),
        ("a3", "assistant", False),
    ]


def test_a_user_message_merely_opening_with_the_template_stays_the_operators(tmp_path):
    """The negative control: the recogniser must not confiscate the operator's words."""
    write_rows(tmp_path, [user("q1", 1.0, QUOTE_NEGATIVE), assistant("a1", 1.1, "ok")])
    index = refreshed(tmp_path)
    assert kinds(index) == [("user", "q1"), ("completion", "a1")]
    assert [(m.id, m.injected) for m in index.messages] == [("q1", False), ("a1", False)]


def test_an_appended_harness_row_mints_no_checkpoint_on_the_incremental_path(tmp_path, monkeypatch):
    """The skip holds across the incremental seam, not just a full rescan."""
    write_rows(tmp_path, [user("u1", 1.0, "one"), assistant("a1", 1.1, "answer")])
    calls = _scanners(monkeypatch)
    base = refreshed(tmp_path)
    assert calls == {"full": 1, "incremental": 0}
    assert kinds(base) == [("user", "u1"), ("completion", "a1")]

    write_rows(tmp_path, [stamped_user("c1", 2.0, GOAL_CONTINUATION), assistant("a2", 2.1, "more")])
    grown = refreshed(tmp_path)
    assert calls == {"full": 1, "incremental": 1}
    assert kinds(grown) == [("user", "u1"), ("completion", "a2")]
    assert "c1" not in {m.id for m in grown.messages}


def test_a_legacy_elision_notice_row_is_not_the_operators_words(tmp_path):
    """A pre-#857 build journalled the elision notice as a turn; the index drops it.

    The notice is render-time only in this revision, but
    ``PRESERVED_TURN_ELISION_ID_PREFIX`` is retained precisely so transcripts
    written by the previous revision still parse — the read path recognises
    those rows by ID and drops them rather than replaying them as user turns.
    The index reaches that leg only if the entry id rides in beside the
    payload (QA round 1, Q-1); the notice's text matches no notice head, so
    the id is the only catch.
    """
    notice = elision_notice_text(2, 3)
    assert notice is not None
    write_rows(
        tmp_path,
        [
            user("u1", 1.0, "do the thing"),
            {
                "id": "compaction-elision-1",
                "ts": 1.1,
                "type": "message",
                "payload": {"kind": "message", "role": "user", "content": [{"text": notice}]},
            },
            assistant("a1", 1.2, "ok"),
        ],
    )
    index = refreshed(tmp_path)
    assert kinds(index) == [("user", "u1"), ("completion", "a1")]
    assert [m.id for m in index.messages] == ["u1", "a1"]


def test_the_stamp_leg_stands_on_its_own_with_neutral_words(tmp_path):
    """A stamped row whose words no recogniser claims must still be skipped.

    Every other stamped fixture in these cells carries the continuation's own
    text, which the chrome recogniser already claims — so this cell is the one
    that fails if the stamp leg is lost (review round 1, F1). The unstamped
    twin keeps it discriminating: the same neutral words on a row with no
    stamp stay the operator's, proving the text legs alone cannot claim them.
    """
    write_rows(
        tmp_path,
        [
            user("u1", 1.0, "do the thing"),
            stamped_user("c3", 1.1, "neutral harness words"),
            assistant("a1", 1.2, "ok"),
            user("u2", 1.3, "neutral harness words"),
            assistant("a2", 1.4, "done"),
        ],
    )
    index = refreshed(tmp_path)
    assert kinds(index) == [
        ("user", "u1"),
        ("completion", "a1"),
        ("user", "u2"),
        ("completion", "a2"),
    ]
    assert [(m.id, m.injected) for m in index.messages] == [
        ("u1", False),
        ("a1", False),
        ("u2", False),
        ("a2", False),
    ]


def test_completion_needs_span_content(tmp_path):
    write_rows(tmp_path, [user("u1", 1.0), user("u2", 1.1), assistant("a1", 1.2)])
    index = refreshed(tmp_path)
    # u1's span holds no non-user entry: no completion tick for turn 1.
    assert kinds(index) == [("user", "u1"), ("user", "u2"), ("completion", "a1")]
    assert index.checkpoints[-1].turn == 2


def test_marker_resolves_the_last_user_row_of_the_run(tmp_path):
    """A steer stays inside the run; the run's outcome lands on the LAST of its
    user rows (S3 note 1)."""
    write_rows(
        tmp_path,
        [
            start("s1", 1.0, "t1"),
            user("u1", 1.1, "start"),
            assistant("a1", 1.2),
            user("u2", 1.3, "steer"),
            assistant("a2", 1.4),
            marker("m1", 1.5, "t1"),
        ],
    )
    index = refreshed(tmp_path)
    assert outcomes(index) == [("u1", None), ("a1", None), ("u2", None), ("a2", "complete")]
    # Two completion ticks: one per turn — the mid-run steer closes turn 1.
    turns = [(c.kind, c.turn) for c in index.checkpoints]
    assert turns == [("user", 1), ("completion", 1), ("user", 2), ("completion", 2)]


def test_orphan_marker_is_ignored(tmp_path):
    write_rows(tmp_path, [user("u1", 1.0), assistant("a1", 1.1), marker("m1", 1.2, "ghost")])
    index = refreshed(tmp_path)
    assert kinds(index) == [("user", "u1"), ("completion", "a1")]
    assert index.checkpoints[-1].outcome == "open"  # nothing settled the tail


def test_tail_open_until_a_marker_lands(tmp_path):
    write_rows(tmp_path, [start("s1", 1.0, "t1"), user("u1", 1.1), assistant("a1", 1.2)])
    index = refreshed(tmp_path)
    assert index.checkpoints[-1].outcome == "open"
    write_rows(tmp_path, [marker("m1", 1.3, "t1")])
    index = refreshed(tmp_path)
    assert index.checkpoints[-1].outcome == "complete"


def test_tail_settles_on_a_later_run_with_no_user_row(tmp_path):
    """A hub/wake run after the tail user row settles the conversation without
    carrying a kind (S3 note 2); the tail is NOT left open forever."""
    write_rows(tmp_path, [start("s1", 1.0, "t1"), user("u1", 1.1), assistant("a1", 1.2)])
    index = refreshed(tmp_path)
    assert index.checkpoints[-1].outcome == "open"
    write_rows(
        tmp_path,
        [
            start("s2", 2.0, "h1"),
            inject("i1", 2.1, "wake_prompt"),
            assistant("a2", 2.2),
            marker("m2", 2.3, "h1"),
        ],
    )
    index = refreshed(tmp_path)
    # Settled by the later run: no kind to attach, and the hub run adds no
    # checkpoint of its own — the tail completion tracks the span's last row.
    assert index.checkpoints[-1].outcome is None
    assert [c.id for c in index.checkpoints if c.kind == "completion"] == ["a2"]
    assert len(index.checkpoints) == 2


def test_the_tail_keeps_its_own_outcome_when_later_runs_follow(tmp_path):
    write_rows(
        tmp_path,
        [
            start("s1", 1.0, "t1"),
            user("u1", 1.1),
            assistant("a1", 1.2),
            marker("m1", 1.3, "t1", kind="error"),
        ],
    )
    index = refreshed(tmp_path)
    assert index.checkpoints[-1].outcome == "error"
    write_rows(
        tmp_path,
        [
            start("s2", 2.0, "h1"),
            inject("i1", 2.1, "wake_prompt"),
            assistant("a2", 2.2),
            marker("m2", 2.3, "h1"),
        ],
    )
    index = refreshed(tmp_path)
    # The turn's OWN marker's kind survives; the completion still tracks the
    # span's last message row (the conversation's current end).
    assert index.checkpoints[-1].outcome == "error"
    assert [c.id for c in index.checkpoints if c.kind == "completion"] == ["a2"]


def test_a_closed_marker_never_claims_or_clears_a_turn_outcome(tmp_path):
    """THE v2 DIRECTIVE AT THE RAIL: a closure is inert; the completion stands.

    Session 23fc556c3799: the turn completed, then the zero-work disposal
    published on top. The attention store's newest row is the closure (rendered
    neutrally by every row surface), but the RAIL must keep the completed
    turn's own outcome: ``closed`` is not a rail outcome, and letting it attach
    would either claim the tick or erase it — the same masking, one derivation
    over. The second half is the control: a closure with no completion before
    it asserts nothing rather than inventing an outcome.
    """
    write_rows(
        tmp_path,
        [
            start("s1", 1.0, "t1"),
            user("u1", 1.1, "do the thing"),
            assistant("a1", 1.2, "done"),
            marker("m1", 1.3, "t1"),
            start("s2", 2.0, "t2"),
            inject("i1", 2.1, "hub_message"),
            marker("m2", 2.2, "t2", kind="closed"),
        ],
    )
    index = refreshed(tmp_path)
    assert outcomes(index) == [("u1", None), ("a1", "complete")]

    closed_only = tmp_path / "closed-only"
    closed_only.mkdir()
    write_rows(
        closed_only,
        [
            start("s1", 1.0, "t1"),
            user("u1", 1.1, "peer's ask"),
            inject("i1", 1.2, "hub_message"),
            marker("m1", 1.3, "t1", kind="closed"),
        ],
    )
    index = ti.refresh_index(closed_only, SID)
    assert index is not None
    assert [c.outcome for c in index.checkpoints if c.kind == "completion"] == [
        None
    ], "a closure alone must not claim the tick"


def test_a_retired_marker_reads_as_the_rails_existing_cut_treatment(tmp_path):
    """Round 2, NIT-2: the retired kind must never reach the frozen wire literal.

    ``CheckpointOutcome`` has no ``retired``, so the derivation normalizes it to
    ``interrupted`` — CircleSlash in warning ink, the rail's "cut short" mark:
    ``error`` would be the failure framing the arm exists to remove and
    ``complete`` would claim the cut turn finished. The control beside this is
    the cell above (``closed`` stays fully inert); this one pins that a marker
    which really did cut a turn still lands on an EXISTING outcome value.
    """
    write_rows(
        tmp_path,
        [
            start("s1", 1.0, "t1"),
            user("u1", 1.1, "verify the migration"),
            assistant("a1", 1.2, "halfway through"),
            marker("m1", 1.3, "t1", kind="retired"),
        ],
    )
    index = refreshed(tmp_path)
    assert outcomes(index) == [("u1", None), ("a1", "interrupted")]


def test_eligible_false_settles_without_an_outcome(tmp_path):
    write_rows(
        tmp_path,
        [
            start("s1", 1.0, "t1"),
            user("u1", 1.1),
            assistant("a1", 1.2),
            marker("m1", 1.3, "t1", kind=None, eligible=False),
        ],
    )
    index = refreshed(tmp_path)
    assert index.checkpoints[-1].outcome is None


def test_malformed_rows_are_dropped_and_ordinals_still_count(tmp_path):
    write_rows(tmp_path, [user("u1", 1.0), assistant("a1", 1.1), assistant("a2", 1.2)])
    path = journal_path(tmp_path)
    with path.open("a", encoding="utf-8") as handle:
        handle.write("{not json\n")
    write_rows(tmp_path, [assistant("a3", 1.3)])
    index = refreshed(tmp_path)
    assert [c.id for c in index.checkpoints if c.kind == "completion"] == ["a3"]
    assert index.checkpoints[-1].seq == 4  # the malformed line still took an ordinal


def test_text_caps(tmp_path):
    write_rows(
        tmp_path,
        [
            user("u1", 1.0, "user words " * 200),
            assistant("a1", 1.1, "assistant words " * 4000),
        ],
    )
    index = refreshed(tmp_path)
    user_cp = next(c for c in index.checkpoints if c.kind == "user")
    assert len(user_cp.text) == ti.CHECKPOINT_TEXT_CAP
    doc = next(m for m in index.messages if m.role == "assistant")
    assert len(doc.text) == ti.DOC_TEXT_CAP


# ---------------------------------------------------------------------------
# Cache lifecycle: reuse, incremental append, rewrites, versions
# ---------------------------------------------------------------------------


def test_fresh_cache_is_reused_without_any_scan(tmp_path, monkeypatch):
    write_rows(tmp_path, [user("u1", 1.0), assistant("a1", 1.1)])
    first = refreshed(tmp_path)
    assert first is not None

    def explode(*args, **kwargs):
        raise AssertionError("a fresh cache must not be rescanned")

    monkeypatch.setattr(ti, "_scan_full", explode)
    monkeypatch.setattr(ti, "_scan_incremental", explode)
    second = refreshed(tmp_path)
    assert second is not None
    assert [(c.id, c.outcome) for c in second.checkpoints] == [
        (c.id, c.outcome) for c in first.checkpoints
    ]


def _scanners(monkeypatch) -> dict[str, int]:
    calls = {"full": 0, "incremental": 0}
    real_full, real_incremental = ti._scan_full, ti._scan_incremental

    def full(*args, **kwargs):
        calls["full"] += 1
        return real_full(*args, **kwargs)

    def incremental(*args, **kwargs):
        calls["incremental"] += 1
        return real_incremental(*args, **kwargs)

    monkeypatch.setattr(ti, "_scan_full", full)
    monkeypatch.setattr(ti, "_scan_incremental", incremental)
    return calls


def test_incremental_append_matches_a_full_rescan(tmp_path, tmp_path_factory, monkeypatch):
    write_rows(
        tmp_path,
        [
            start("s1", 1.0, "t1"),
            user("u1", 1.1),
            assistant("a1", 1.2, "one"),
            marker("m1", 1.3, "t1"),
        ],
    )
    calls = _scanners(monkeypatch)
    base = refreshed(tmp_path)
    assert calls == {"full": 1, "incremental": 0}

    write_rows(
        tmp_path,
        [
            start("s2", 2.0, "t2"),
            user("u2", 2.1, "two"),
            assistant("a2", 2.2, "answer two"),
            marker("m2", 2.3, "t2", kind="error"),
        ],
    )
    grown = refreshed(tmp_path)
    assert calls == {"full": 1, "incremental": 1}

    # The reference: the same bytes scanned fresh in another root.
    other = tmp_path_factory.mktemp("reference")
    write_rows(
        other, [json.loads(line) for line in journal_path(tmp_path).read_text().splitlines()]
    )
    reference = refreshed(other)

    assert [(c.id, c.kind, c.turn, c.seq, c.text, c.outcome) for c in grown.checkpoints] == [
        (c.id, c.kind, c.turn, c.seq, c.text, c.outcome) for c in reference.checkpoints
    ]
    assert [(m.id, m.role, m.text, m.injected, m.seq) for m in grown.messages] == [
        (m.id, m.role, m.text, m.injected, m.seq) for m in reference.messages
    ]
    assert base.scan.offset < grown.scan.offset == journal_path(tmp_path).stat().st_size


def test_incremental_replaces_the_open_tail_endpoint(tmp_path, monkeypatch):
    write_rows(tmp_path, [start("s1", 1.0, "t1"), user("u1", 1.1), assistant("a1", 1.2, "first")])
    calls = _scanners(monkeypatch)
    refreshed(tmp_path)
    write_rows(tmp_path, [assistant("a2", 1.3, "final answer")])
    index = refreshed(tmp_path)
    assert calls["incremental"] == 1
    completion = next(c for c in index.checkpoints if c.kind == "completion")
    assert completion.id == "a2" and completion.text == "final answer"


def test_a_rewrite_that_shrinks_rescans(tmp_path, monkeypatch):
    write_rows(tmp_path, [user("u1", 1.0, "hello " * 500), assistant("a1", 1.1, "answer " * 500)])
    refreshed(tmp_path)
    calls = _scanners(monkeypatch)
    # Simulate a compaction rewrite: same rows, smaller bytes, new mtime.
    rows = [json.loads(line) for line in journal_path(tmp_path).read_text().splitlines()]
    rows[0]["payload"]["content"] = [{"text": "hello"}]
    journal_path(tmp_path).write_text(
        "".join(json.dumps(row, separators=(",", ":")) + "\n" for row in rows)
    )
    index = refreshed(tmp_path)
    assert calls == {"full": 1, "incremental": 0}
    assert index.checkpoints[0].text == "hello"


@pytest.mark.asyncio
async def test_compact_file_rewrite_rescans(tmp_path, monkeypatch):
    """The real ``compact_file`` replaces the file; the next refresh must rescan
    and still produce the same checkpoints."""
    session = tmp_path / "sessions" / SID
    transcript = Transcript(session)
    await transcript.append_message(Message.user("do a thing", id="u1"))
    big = Message(role="tool", content=[TextContent(text="large " * 4000)], tool_call_id="c1")
    big.id = "x1"
    await transcript.append_message(big)
    await transcript.append_message(
        Message(role="assistant", content=[TextContent(text="done")], id="a1")
    )
    refreshed(tmp_path)
    calls = _scanners(monkeypatch)
    await transcript.append_prune("x1", "[pruned]")
    assert await transcript.compact_file(min_reclaim_bytes=0) > 0
    index = refreshed(tmp_path)
    assert calls == {"full": 1, "incremental": 0}
    assert [c.id for c in index.checkpoints] == ["u1", "a1"]
    assert index.scan.offset == journal_path(tmp_path).stat().st_size


@pytest.mark.asyncio
async def test_a_compact_that_left_the_file_longer_still_rescans(tmp_path, monkeypatch):
    """The shape a size+tail test cannot see through: a rewrite that NET GREW.

    ``compact_file`` only rewrites when it reclaims bytes against the CURRENT
    file, but that file already carried appends since the last scan — so the
    compacted result can still be LONGER than the recorded scan while the tail
    row parses unchanged. Folding is reserved for tool rows and dropped prune
    rows, so only the inode exposes the replacement; without it the incremental
    path keeps stale ordinals from before the drop (the drop shifts every
    later row) and the rail places ticks off the end of the journal.
    """
    session = tmp_path / "sessions" / SID
    transcript = Transcript(session)
    await transcript.append_message(Message.user("do a thing", id="u1"))
    small = Message(role="tool", content=[TextContent(text="x")], tool_call_id="c1")
    small.id = "x1"
    await transcript.append_message(small)
    await transcript.append_message(
        Message(role="assistant", content=[TextContent(text="done")], id="a1")
    )
    first = refreshed(tmp_path)
    assert first.scan.offset == journal_path(tmp_path).stat().st_size
    calls = _scanners(monkeypatch)
    # A notice much longer than the one-byte body it replaces, and a prune row
    # whose drop reclaims more than the fold spends — so the rewrite fires and
    # the file still ends up longer than the recorded scan.
    await transcript.append_prune(
        "x1", "[pruned: a notice long enough that the fold spends more than it reclaimed]"
    )
    assert await transcript.compact_file(min_reclaim_bytes=0) > 0
    assert journal_path(tmp_path).stat().st_size > first.scan.offset
    index = refreshed(tmp_path)
    assert calls == {"full": 1, "incremental": 0}
    assert [c.id for c in index.checkpoints] == ["u1", "a1"]


def test_version_bump_discards_scans_and_preserves_naming(tmp_path, monkeypatch):
    write_rows(tmp_path, [user("u1", 1.0), assistant("a1", 1.1)])
    refreshed(tmp_path)
    # Put a naming item under the live turn key, then bump the cache version.
    ti.patch_naming(tmp_path, SID, {"u1": {"name": "Do the thing", "summary": "It was done."}})
    bumped = ti.TRANSCRIPT_INDEX_VERSION + 1
    monkeypatch.setattr(ti, "TRANSCRIPT_INDEX_VERSION", bumped)
    rebuilt = refreshed(tmp_path)
    assert [c.id for c in rebuilt.checkpoints] == ["u1", "a1"]
    assert rebuilt.naming["items"]["u1"]["name"] == "Do the thing"
    # The stale-version cache was RESCANNED and rewritten under the new
    # version — not served as-is.
    assert json.loads(ti.index_path(tmp_path, SID).read_text())["version"] == bumped
    monkeypatch.undo()
    # The disk still carries the bumped version while the live build is back
    # at its own; bring the cache home FIRST, because ``patch_naming`` refuses
    # a version-mismatched document (that mismatch is the refresh's to settle)
    # and the tail would otherwise be absorbed by the version gate instead of
    # exercising the preservation filter.
    refreshed(tmp_path)
    assert json.loads(ti.index_path(tmp_path, SID).read_text())["version"] == (
        ti.TRANSCRIPT_INDEX_VERSION
    )
    # And an item whose turn key no longer exists is dropped at the next
    # RESCAN (a fresh cache is served as-is; the filter belongs to preservation).
    assert ti.patch_naming(tmp_path, SID, {"gone": {"name": "Stale"}}) is True
    write_rows(tmp_path, [assistant("a2", 1.2)])  # grown journal forces a rescan
    again = refreshed(tmp_path)
    assert set(again.naming["items"]) == {"u1"}


def test_a_name_landing_during_a_scan_survives_the_refresh_write(tmp_path, monkeypatch):
    """The refresh's whole-document write must not drop a mid-scan naming write.

    The two writers run in different processes by design — this scan in the
    daemon, the naming errand on the session's owner — and the scan carries
    its naming section from the document it read BEFORE it ran. The
    interleaving below is the deterministic shape of that race: a
    ``patch_naming`` lands while the refresh sits between the read and its
    write. Pre-fix the refresh's write dropped the item (agent review round
    1, MAJOR-1, reproduced the loss exactly here); the fix merges the on-disk
    section one last time before writing.
    """
    write_rows(tmp_path, [user("u1", 1.0), assistant("a1", 2.0)])
    refreshed(tmp_path)
    # A compact-style rewrite replaces the journal file (new inode), so the next
    # refresh takes the full-scan path this test intercepts. Unlike a version
    # bump, the cache stays readable under the live build, so the racing
    # ``patch_naming`` below really writes.
    journal_path(tmp_path).unlink()
    write_rows(tmp_path, [user("u1", 1.0), assistant("a1", 2.0)])
    real_scan = ti._scan_full

    def racing_scan(path, raw):
        index = real_scan(path, raw)
        ti.patch_naming(tmp_path, SID, {"u1": {"name": "Landed mid-scan", "summary": "S."}})
        return index

    monkeypatch.setattr(ti, "_scan_full", racing_scan)
    rebuilt = refreshed(tmp_path)
    assert rebuilt.naming["items"]["u1"]["name"] == "Landed mid-scan"
    on_disk = ti.read_index(tmp_path, SID)
    assert on_disk is not None
    assert on_disk.naming["items"]["u1"]["name"] == "Landed mid-scan"


def test_corrupt_cache_is_rebuilt_and_missing_journal_is_none(tmp_path):
    assert ti.refresh_index(tmp_path, SID) is None  # no journal
    write_rows(tmp_path, [user("u1", 1.0), assistant("a1", 1.1)])
    ti.index_path(tmp_path, SID).parent.mkdir(parents=True, exist_ok=True)
    ti.index_path(tmp_path, SID).write_text("{corrupt")
    index = refreshed(tmp_path)
    assert index is not None and len(index.checkpoints) == 2
    assert ti.read_index(tmp_path, SID) is not None


def test_torn_tail_is_not_scanned_until_completed(tmp_path):
    write_rows(tmp_path, [user("u1", 1.0), assistant("a1", 1.1)])
    path = journal_path(tmp_path)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(
            '{"id":"a2","ts":1.2,"type":"message","payload":{"kind":"message","role":"assistant"'
        )  # no newline
    index = refreshed(tmp_path)
    assert index.coverage["complete"] is False
    assert [c.id for c in index.checkpoints] == ["u1", "a1"]
    with path.open("a", encoding="utf-8") as handle:
        handle.write(',"content":[{"text":"late"}]}}\n')
    index = refreshed(tmp_path)
    assert index.coverage["complete"] is True
    assert [c.id for c in index.checkpoints] == ["u1", "a2"]


def test_probe_reports_missing_ready_and_stale(tmp_path):
    assert ti.probe_index(tmp_path, SID).state == "missing"
    write_rows(tmp_path, [user("u1", 1.0), assistant("a1", 1.1)])
    assert ti.probe_index(tmp_path, SID).state == "stale"
    # The stale answer carries the journal's size, which is what the view's
    # budget wager reads (one stat, no second syscall).
    assert ti.probe_index(tmp_path, SID).journal_bytes == journal_path(tmp_path).stat().st_size
    refreshed(tmp_path)
    probe = ti.probe_index(tmp_path, SID)
    assert probe.state == "ready"
    assert probe.journal_bytes == journal_path(tmp_path).stat().st_size
    write_rows(tmp_path, [assistant("a2", 1.2)])
    assert ti.probe_index(tmp_path, SID).state == "stale"


# ---------------------------------------------------------------------------
# The async view the route consumes
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_checkpoints_view_missing_journal_is_ready_empty(tmp_path):
    view = await ti.checkpoints_view(tmp_path, SID)
    assert view["index"]["state"] == "ready"
    assert view["checkpoints"] == []


@pytest.mark.asyncio
async def test_checkpoint_burst_shares_only_the_cold_probe(tmp_path, monkeypatch):
    """Disconnecting the first reader must leave the other readers' probe running."""
    from local_operator.session import open_io

    write_rows(tmp_path, [user("u1", 1.0), assistant("a1", 1.1)])
    refreshed(tmp_path)
    ti._reset_for_tests()  # Cold process, valid publication, no companion.
    read = ti._read_raw
    release = threading.Event()
    entered = asyncio.Event()
    joined = asyncio.Event()
    loop = asyncio.get_running_loop()
    reads = []
    offload = open_io.offload_coalesced
    requests = 0

    def blocking_read(*args):
        reads.append(threading.get_ident())
        loop.call_soon_threadsafe(entered.set)
        if len(reads) == 3:  # Also release if three independent decodes started.
            loop.call_soon_threadsafe(joined.set)
        assert release.wait(10)
        return read(*args)

    async def observe_join(*args, **kwargs):
        nonlocal requests
        requests += 1
        if requests == 3:
            joined.set()
        return await offload(*args, **kwargs)

    monkeypatch.setattr(ti, "_read_raw", blocking_read)
    monkeypatch.setattr(open_io, "offload_coalesced", observe_join)
    leader = asyncio.create_task(ti.checkpoints_view(tmp_path, SID))
    try:
        await asyncio.wait_for(entered.wait(), 5)
        peers = [asyncio.create_task(ti.checkpoints_view(tmp_path, SID)) for _ in range(2)]
        await asyncio.wait_for(joined.wait(), 5)
        leader.cancel()
        with pytest.raises(asyncio.CancelledError):
            await leader
    finally:
        release.set()
    first, second = await asyncio.gather(*peers)
    assert len(reads) == 1 and reads[0] != threading.get_ident()
    assert first == second and first["index"]["state"] == "ready"
    first["checkpoints"][1]["naming"]["state"] = "changed"
    assert second["checkpoints"][1]["naming"]["state"] == "pending"


@pytest.mark.asyncio
@pytest.mark.parametrize("change", ["append", "replace", "naming", "other_root"])
async def test_checkpoint_probe_never_hides_a_concurrent_write(tmp_path, monkeypatch, change):
    """A later reader must not join a decode pinned to older journal or head bytes."""
    write_rows(tmp_path, [user("u1", 1.0), assistant("a1", 1.1)])
    refreshed(tmp_path)
    ti._reset_for_tests()
    read = ti._read_raw
    entered, release = threading.Event(), threading.Event()

    def saved_bytes(*args):
        result = read(*args)
        if not entered.is_set():
            entered.set()
            assert release.wait(10)
        return result

    monkeypatch.setattr(ti, "_read_raw", saved_bytes)
    old = asyncio.create_task(ti.checkpoints_view(tmp_path, SID))
    try:
        assert await asyncio.to_thread(entered.wait, 5)
        if change == "append":
            write_rows(tmp_path, [user("u2", 2.0)])
        elif change == "other_root":
            tmp_path = tmp_path / "other"
            write_rows(tmp_path, [user("u2", 1.0), assistant("a2", 1.1)])
            refreshed(tmp_path)
        elif change == "replace":
            path = journal_path(tmp_path)
            st = path.stat()
            replacement = path.with_suffix(".replacement")
            replacement.write_bytes(path.read_bytes().replace(b"u1", b"u2"))
            os.utime(replacement, ns=(st.st_atime_ns, st.st_mtime_ns))
            os.replace(replacement, path)
        else:
            assert ti.patch_naming(tmp_path, SID, {"u1": {"name": "New", "summary": "Done."}})
        fresh = await asyncio.wait_for(ti.checkpoints_view(tmp_path, SID, wait_s=5), 5)
    finally:
        release.set()
        await old
    # A late decoder must not repopulate the resident cache with superseded bytes.
    for view in (fresh, await ti.checkpoints_view(tmp_path, SID)):
        assert view["index"]["state"] == "ready"
        if change == "naming":
            assert view["checkpoints"][1]["naming"]["name"] == "New"
        else:
            assert "u2" in [row["id"] for row in view["checkpoints"]]


@pytest.mark.asyncio
async def test_checkpoints_view_builds_the_manifest_off_the_event_loop(tmp_path, monkeypatch):
    write_rows(tmp_path, [user("u1", 1.0), assistant("a1", 1.1)])
    index = refreshed(tmp_path)
    cache_path = ti.index_path(tmp_path, SID)
    ti._remember(ti._key(tmp_path, SID), index, cache_path.stat().st_mtime)

    seen_threads: list[int] = []
    real_manifest_state = ti._manifest_state

    def recording_manifest_state(*args):
        seen_threads.append(threading.get_ident())
        return real_manifest_state(*args)

    monkeypatch.setattr(ti, "_manifest_state", recording_manifest_state)
    main_thread = threading.get_ident()
    view = await ti.checkpoints_view(tmp_path, SID)

    assert [checkpoint["id"] for checkpoint in view["checkpoints"]] == ["u1", "a1"]
    assert seen_threads, "the resident fast path did not build a manifest"
    assert all(thread != main_thread for thread in seen_threads), seen_threads


@pytest.mark.asyncio
async def test_checkpoints_view_builds_in_background_then_settles(tmp_path, monkeypatch):
    write_rows(
        tmp_path,
        [start("s1", 1.0, "t1"), user("u1", 1.1), assistant("a1", 1.2), marker("m1", 1.3, "t1")],
    )
    entered, release = threading.Event(), threading.Event()
    real = ti.refresh_index

    def slow(config_dir, session_id):
        entered.set()
        assert release.wait(30), "test never released the build"
        return real(config_dir, session_id)

    monkeypatch.setattr(ti, "refresh_index", slow)
    view = await ti.checkpoints_view(tmp_path, SID, wait_s=0.05)
    assert view["index"]["state"] == "building"
    assert await asyncio.to_thread(entered.wait, 30)
    release.set()
    deadline = asyncio.get_running_loop().time() + 30.0
    while True:
        view = await ti.checkpoints_view(tmp_path, SID, wait_s=0.05)
        if view["index"]["state"] == "ready":
            break
        assert asyncio.get_running_loop().time() < deadline, view
        await asyncio.sleep(0.02)
    assert [c["id"] for c in view["checkpoints"]] == ["u1", "a1"]
    assert view["checkpoints"][1]["outcome"] == "complete"
    assert view["checkpoints"][1]["naming"]["state"] == "pending"


@pytest.mark.asyncio
async def test_a_journal_too_large_for_the_budget_is_not_waited_on(tmp_path, monkeypatch):
    """The first-paint budget is a wager the scan lands inside it — don't stake it.

    A cold open of a 20k-entry conversation answered ``building`` 819.8 ms into
    ``GET .../checkpoints`` (an UPPER BOUND: host at ~92% swap). In-process that
    path is 204.0 ms nominal, 200 ms of which is this budget spent on a journal
    that scans in 943.5 ms — so the wait could not have produced ``ready``, and
    the caller paid for nothing. Pinned STRUCTURALLY like its neighbour: a spy
    records every timeout ``checkpoints_view`` passes to ``asyncio.wait``, and a
    journal over ``_FIRST_PAINT_SCAN_BYTES_PER_S * wait_s`` must pass NONE.
    """
    write_rows(
        tmp_path,
        [
            start("s1", 1.0, "t1"),
            user("u1", 1.1),
            assistant("a1", 1.2, "x" * (2 << 20)),
            marker("m1", 1.3, "t1"),
        ],
    )
    assert journal_path(tmp_path).stat().st_size > ti._FIRST_PAINT_SCAN_BYTES_PER_S * 0.05
    entered, release = threading.Event(), threading.Event()
    real = ti.refresh_index

    def slow(config_dir, session_id):
        entered.set()
        assert release.wait(30), "test never released the build"
        return real(config_dir, session_id)

    monkeypatch.setattr(ti, "refresh_index", slow)

    timeouts: list[float | None] = []
    real_wait = asyncio.wait

    async def spying_wait(fs, *, timeout=None, **kwargs):
        timeouts.append(timeout)
        return await real_wait(fs, timeout=timeout, **kwargs)

    monkeypatch.setattr(asyncio, "wait", spying_wait)
    try:
        view = await ti.checkpoints_view(tmp_path, SID, wait_s=0.05)
        assert view["index"]["state"] == "building"
        assert timeouts == [], "a journal too large for the budget was still waited on"
        assert await asyncio.to_thread(entered.wait, 30)
    finally:
        release.set()

    deadline = asyncio.get_running_loop().time() + 30.0
    while True:
        view = await ti.checkpoints_view(tmp_path, SID, wait_s=0.05)
        if view["index"]["state"] == "ready":
            break
        assert asyncio.get_running_loop().time() < deadline, view
        await asyncio.sleep(0.02)
    assert [c["id"] for c in view["checkpoints"]] == ["u1", "a1"]


@pytest.mark.asyncio
async def test_a_stale_cache_with_one_appended_row_still_waits(tmp_path, monkeypatch):
    """A usable previous index must still get the budget (review MAJOR-1 / QA Q1).

    A conversation that gained a row since its cache was written is the common
    open, not the rare one, and `refresh_index` resumes from the recorded offset
    (measured 2.1-2.4 ms for a one-row append) so the wait returns at the
    build's own time rather than at the budget. Gating that on TOTAL bytes
    refused a wait that always pays and answered `building` where the old answer
    was `ready` — and the consumer does not re-read a `building`: the rail's
    poll is armed only while naming ids are pending (`use-checkpoints.ts`), so
    it kept painting the previous tick set.

    The fixture is deliberately larger than the COLD gate, so this test fails
    if the gate is keyed on total bytes again.
    """
    rows: list[dict[str, Any]] = [start("s1", 1.0, "t1")]
    for index in range(1, 76):
        if index % 2 == 0:
            rows.append(user(f"u{index}", 1.0 + index / 100))
        else:
            rows.append(assistant(f"a{index}", 1.0 + index / 100, "x" * 150_000))
    rows.append(marker("m1", 2.0, "t1"))
    write_rows(tmp_path, rows)
    refreshed(tmp_path)
    assert journal_path(tmp_path).stat().st_size > ti._FIRST_PAINT_SCAN_BYTES_PER_S * (
        ti._FIRST_PAINT_WAIT_S
    ), "fixture must exceed the cold gate or this test proves nothing"

    # One row lands after the cache was written — the state every open after a
    # turn is in.
    write_rows(tmp_path, [user("late", 3.0, "one more turn")])

    timeouts: list[float | None] = []
    real_wait = asyncio.wait

    async def spying_wait(fs, *, timeout=None, **kwargs):
        timeouts.append(timeout)
        return await real_wait(fs, timeout=timeout, **kwargs)

    monkeypatch.setattr(asyncio, "wait", spying_wait)
    view = await ti.checkpoints_view(tmp_path, SID)  # the route's own default
    assert timeouts == [ti._FIRST_PAINT_WAIT_S], "a usable previous index lost the wait"
    # THE PROPERTY IS THE WAGER, NOT THE SCHEDULER (review round 5, MAJOR). The
    # first-paint budget is 120 ms; a loaded host can leave the refresh running
    # when it expires, and `building` is then the honest answer rather than a
    # defect. Assert the wait was offered, then wait for the build this call
    # started and read the facts from the answer that follows — the freshness
    # assertions below are about the derivation, and racing them against a timer
    # is what made this test fail one run in ten.
    if view["index"]["state"] != "ready":
        entry = ti._IN_FLIGHT.get(ti._key(tmp_path, SID))
        if entry is not None:
            await asyncio.wait_for(entry[1], 60)
        view = await ti.checkpoints_view(tmp_path, SID)
    assert view["index"]["state"] == "ready"
    # Freshness, not just state: the appended row is in the manifest, checked
    # against a full scan of the same journal.
    expected = [checkpoint.id for checkpoint in refreshed(tmp_path).checkpoints]
    assert [entry["id"] for entry in view["checkpoints"]] == expected
    assert "late" in expected


@pytest.mark.asyncio
async def test_a_small_journal_still_pays_the_budget(tmp_path, monkeypatch):
    """The other half of the rule: a scan that CAN land inside the budget still
    gets the chance to, so a small cold conversation keeps answering ``ready``
    in one round trip rather than making the rail poll for its own ticks."""
    write_rows(tmp_path, [user("u1", 1.0), assistant("a1", 1.1)])
    assert journal_path(tmp_path).stat().st_size <= ti._FIRST_PAINT_SCAN_BYTES_PER_S * 5
    timeouts: list[float | None] = []
    real_wait = asyncio.wait

    async def spying_wait(fs, *, timeout=None, **kwargs):
        timeouts.append(timeout)
        return await real_wait(fs, timeout=timeout, **kwargs)

    monkeypatch.setattr(asyncio, "wait", spying_wait)
    view = await ti.checkpoints_view(tmp_path, SID, wait_s=5)
    assert view["index"]["state"] == "ready"
    assert timeouts == [5]


@pytest.mark.asyncio
async def test_a_poll_joining_an_in_flight_build_skips_the_budget(tmp_path, monkeypatch):
    """The joined-poll rule: ONLY the call that starts a build waits for it.

    Every poll of a slow build used to re-await the in-flight task for the
    whole first-paint budget (measured: 6 polls over one 3.0 s scan, ~220 ms
    each — the rail polls while a build runs). Pinned STRUCTURALLY, not with a
    clock: a spy records the timeout ``checkpoints_view`` passes to
    ``asyncio.wait``, and the starting call must pass its budget while a poll
    that joins the same build passes NONE at all.
    """
    write_rows(
        tmp_path,
        [start("s1", 1.0, "t1"), user("u1", 1.1), assistant("a1", 1.2), marker("m1", 1.3, "t1")],
    )
    entered, release = threading.Event(), threading.Event()
    real = ti.refresh_index

    def slow(config_dir, session_id):
        entered.set()
        assert release.wait(30), "test never released the build"
        return real(config_dir, session_id)

    monkeypatch.setattr(ti, "refresh_index", slow)

    timeouts: list[float | None] = []
    real_wait = asyncio.wait

    async def spying_wait(fs, *, timeout=None, **kwargs):
        # Delegates to the real wait — recording only, so any other caller of
        # asyncio.wait in this test is unaffected by the spy.
        timeouts.append(timeout)
        return await real_wait(fs, timeout=timeout, **kwargs)

    monkeypatch.setattr(asyncio, "wait", spying_wait)
    try:
        first = await ti.checkpoints_view(tmp_path, SID, wait_s=0.05)
        assert first["index"]["state"] == "building"
        assert timeouts == [0.05], "the starting call must wait its first-paint budget"
        assert await asyncio.to_thread(entered.wait, 30)

        joined = await ti.checkpoints_view(tmp_path, SID, wait_s=0.05)
        assert joined["index"]["state"] == "building"
        assert timeouts == [0.05], "a joined poll re-awaited the in-flight build"
    finally:
        release.set()

    deadline = asyncio.get_running_loop().time() + 30.0
    while True:
        view = await ti.checkpoints_view(tmp_path, SID, wait_s=0.05)
        if view["index"]["state"] == "ready":
            break
        assert asyncio.get_running_loop().time() < deadline, view
        await asyncio.sleep(0.02)
    assert [c["id"] for c in view["checkpoints"]] == ["u1", "a1"]


@pytest.mark.asyncio
async def test_checkpoints_view_cooldown_after_failure(tmp_path, monkeypatch):
    write_rows(tmp_path, [user("u1", 1.0)])
    calls = {"n": 0}

    def broken(config_dir, session_id):
        calls["n"] += 1
        raise OSError("journal on fire")

    monkeypatch.setattr(ti, "refresh_index", broken)
    first = await ti.checkpoints_view(tmp_path, SID, wait_s=5)
    assert first["index"]["state"] == "error"
    second = await ti.checkpoints_view(tmp_path, SID, wait_s=5)
    assert second["index"]["state"] == "error"
    assert calls["n"] == 1  # the cooldown absorbed the second ask


# ---------------------------------------------------------------------------
# Remediation round 1: the incremental window, the closing answer, extraction,
# cache freshness, the inode term, and the build-pass sweep
# ---------------------------------------------------------------------------


def test_incremental_append_keeps_an_earlier_runs_outcome(tmp_path, tmp_path_factory, monkeypatch):
    """BLOCKER-1: the first re-derived turn's run start must ride in the region.

    Two settled runs, then ONE plain append. The re-derivation used to begin at
    u1 while u1's run start (s1) stayed outside the region, so m1 looked like an
    orphan and a1's ``complete`` vanished — while a full scan of the same bytes
    kept it. The window now backs up to the start row itself.
    """
    write_rows(
        tmp_path,
        [
            start("s1", 1.0, "t1"),
            user("u1", 1.1, "one"),
            assistant("a1", 1.2, "answer one"),
            marker("m1", 1.3, "t1"),
            start("s2", 2.0, "t2"),
            user("u2", 2.1, "two"),
            assistant("a2", 2.2, "answer two"),
            marker("m2", 2.3, "t2"),
        ],
    )
    calls = _scanners(monkeypatch)
    base = refreshed(tmp_path)
    assert calls == {"full": 1, "incremental": 0}
    assert [c.outcome for c in base.checkpoints if c.kind == "completion"] == [
        "complete",
        "complete",
    ]

    write_rows(tmp_path, [tool("x9", 3.0)])
    grown = refreshed(tmp_path)
    assert calls == {"full": 1, "incremental": 1}

    other = tmp_path_factory.mktemp("reference")
    write_rows(
        other, [json.loads(line) for line in journal_path(tmp_path).read_text().splitlines()]
    )
    reference = refreshed(other)
    assert [(c.id, c.kind, c.turn, c.seq, c.text, c.outcome) for c in grown.checkpoints] == [
        (c.id, c.kind, c.turn, c.seq, c.text, c.outcome) for c in reference.checkpoints
    ]
    assert [(c.id, c.outcome) for c in grown.checkpoints if c.kind == "completion"] == [
        ("a1", "complete"),
        ("a2", "complete"),
    ]


def test_a_turn_closes_on_its_closing_answer_not_its_last_row(tmp_path):
    """QA round 1's Q1 ruling: tool/inject rows no longer carry the tick.

    The old rule closed on whatever row was last — on real sessions 43/67
    closers were tool/inject rows and 24/67 hover texts were harness notices
    like ``[model switch]``. The tick now rides the turn's last assistant row
    with content; notices show through only via the no-answer fallback.
    """
    write_rows(
        tmp_path,
        [
            start("s1", 1.0, "t1"),
            user("u1", 1.1, "do the thing"),
            assistant("a1", 1.2, "the done answer"),
            tool("x1", 1.3),
            inject("i1", 1.4, text="[model switch] a notice"),
            marker("m1", 1.5, "t1"),
        ],
    )
    index = refreshed(tmp_path)
    completion = next(c for c in index.checkpoints if c.kind == "completion")
    assert completion.id == "a1"
    assert completion.text == "the done answer"
    assert completion.outcome == "complete"


def test_a_turn_with_no_answer_falls_back_to_its_last_row(tmp_path):
    """The fallback half of the ruling: a turn that never produced an answer
    still gets a tick, on its last message row."""
    write_rows(
        tmp_path,
        [
            start("s1", 1.0, "t1"),
            user("u1", 1.1, "question"),
            tool("x1", 1.2),
            marker("m1", 1.3, "t1"),
        ],
    )
    index = refreshed(tmp_path)
    completion = next(c for c in index.checkpoints if c.kind == "completion")
    assert completion.id == "x1"
    assert completion.text == ""
    assert completion.outcome == "complete"


def test_injected_rows_extract_text_beyond_the_text_key(tmp_path):
    """MAJOR-2: a peer's ``body`` and a marker's ``summary`` are text too.

    Indexing them as "" made a peer's message unfindable by BE-3's find — the
    empty doc was indistinguishable from a genuinely empty one.
    """
    write_rows(
        tmp_path,
        [
            user("u1", 1.0, "go"),
            {
                "id": "i1",
                "ts": 1.1,
                "type": "message",
                "payload": {
                    "kind": "custom",
                    "custom_type": "peer_message",
                    "details": {"body": "peer body here", "sender": "w1"},
                },
            },
            {
                "id": "i2",
                "ts": 1.2,
                "type": "message",
                "payload": {
                    "kind": "custom",
                    "custom_type": "compaction",
                    "details": {"summary": "folded summary"},
                },
            },
            {
                "id": "i3",
                "ts": 1.3,
                "type": "message",
                "payload": {"kind": "custom", "custom_type": "gate_timeout", "details": {}},
            },
            inject("i4", 1.4, text="plain text key"),
        ],
    )
    index = refreshed(tmp_path)
    texts = {m.id: m.text for m in index.messages if m.injected}
    assert texts == {
        "i1": "peer body here",
        "i2": "folded summary",
        "i3": "",
        "i4": "plain text key",
    }


def test_message_docs_carry_their_custom_type_and_round_trip(tmp_path):
    """``MessageDoc.custom_type``: the find filter's discriminator (design §5.3).

    Set from the inject row — the same payload field the injection rule
    already reads, so this is a field copy, not new scanning — kept through
    the cache round trip, and omitted from a genuine row's payload. A
    pre-bump payload without the key loads as ``None`` rather than dropping
    the doc: the VERSION GATE, not the reader, is what guarantees old peer
    docs are re-derived with the field populated (a v1 cache with
    ``custom_type=None`` peers would slip past the find filter — the leak the
    bump exists to close).
    """
    write_rows(
        tmp_path,
        [
            user("u1", 1.0, "go"),
            inject("i1", 1.1, custom_type="peer_message", text="peer body here"),
        ],
    )
    index = refreshed(tmp_path)
    docs = {m.id: m for m in index.messages}
    assert docs["u1"].custom_type is None
    assert docs["i1"].custom_type == "peer_message"

    payload = docs["i1"].to_payload()
    assert payload["custom_type"] == "peer_message"
    assert "custom_type" not in docs["u1"].to_payload()
    assert ti.MessageDoc.from_payload(payload) == docs["i1"]

    # A version-1 style payload (no key) loads as None rather than being
    # dropped; the version gate above, not the reader, keeps such docs out.
    legacy = {key: value for key, value in payload.items() if key != "custom_type"}
    restored = ti.MessageDoc.from_payload(legacy)
    assert restored is not None and restored.custom_type is None


@pytest.mark.asyncio
async def test_a_naming_write_is_seen_without_a_journal_change(tmp_path):
    """BE-2's freshness fix: the resident fast path must notice CACHE writes.

    ``patch_naming`` moves the cache file's mtime and leaves the journal alone;
    before the fix a resident index answered ``pending`` for as long as the
    journal stayed quiet (87 s measured in a live daemon, then a restart showed
    the name). The poll shape is deliberate: every subsequent view must agree.
    """
    write_rows(tmp_path, [user("u1", 1.0, "one"), assistant("a1", 1.1, "answer")])
    refreshed(tmp_path)
    first = await ti.checkpoints_view(tmp_path, SID)
    assert first["index"]["state"] == "ready"
    assert first["checkpoints"][1]["naming"] == {"state": "pending", "name": None, "summary": None}

    before = journal_path(tmp_path).stat()
    assert ti.patch_naming(tmp_path, SID, {"u1": {"name": "Do it", "summary": "Done."}}) is True
    after = journal_path(tmp_path).stat()
    assert (before.st_size, before.st_mtime_ns) == (after.st_size, after.st_mtime_ns)

    for _ in range(3):  # the poll shape: ready stays ready, naming stays served
        view = await ti.checkpoints_view(tmp_path, SID)
        assert view["index"]["state"] == "ready"
        naming = view["checkpoints"][1]["naming"]
        assert naming["state"] == "ready"
        assert naming["name"] == "Do it"


def test_a_same_size_same_mtime_replacement_is_detected_by_inode(tmp_path, monkeypatch):
    """R3's discriminating shape for the freshness term (QA proved it bites).

    A byte-length-preserving rewrite under the SAME mtime: size and mtime both
    match the recorded signature, so only the inode exposes the replacement —
    drop that term and the stale text is served without a scan.
    """
    write_rows(tmp_path, [user("u1", 1.0, "first question"), assistant("a1", 1.1, "answer")])
    refreshed(tmp_path)
    stat = journal_path(tmp_path).stat()
    rows = [json.loads(line) for line in journal_path(tmp_path).read_text().splitlines()]
    assert rows[0]["payload"]["content"][0]["text"] == "first question"
    rows[0]["payload"]["content"][0]["text"] = "first questioN"  # same byte length
    swap = journal_path(tmp_path).with_suffix(".swap")
    swap.write_text("".join(json.dumps(row, separators=(",", ":")) + "\n" for row in rows))
    os.utime(swap, ns=(stat.st_mtime_ns, stat.st_mtime_ns))
    os.replace(swap, journal_path(tmp_path))
    replaced = journal_path(tmp_path).stat()
    assert replaced.st_ino != stat.st_ino  # the premise: a NEW inode ...
    assert replaced.st_size == stat.st_size
    assert replaced.st_mtime_ns == stat.st_mtime_ns  # ... at the SAME size and mtime

    calls = _scanners(monkeypatch)
    index = refreshed(tmp_path)
    assert calls == {"full": 1, "incremental": 0}
    assert index.checkpoints[0].text == "first questioN"


@pytest.mark.asyncio
async def test_an_unwritable_cache_still_serves_the_resident(tmp_path, monkeypatch):
    """MINOR-A: a cache that can never be written costs speed, not the read.

    With the stamp requirement and no cache file on disk, no stamp can ever
    match — before this clause every view fell through to probe -> stale -> a
    fresh full scan (measured 1,2,3 scans on successive calls; a writable root
    runs 1,1,1). An unwritable cache must not degrade into a rescan per poll.
    """
    write_rows(tmp_path, [user("u1", 1.0, "one"), assistant("a1", 1.1, "answer")])
    monkeypatch.setattr(ti, "write_index", lambda *args, **kwargs: None)
    calls = _scanners(monkeypatch)

    first = await ti.checkpoints_view(tmp_path, SID, wait_s=5.0)
    assert first["index"]["state"] == "ready"
    assert [c["id"] for c in first["checkpoints"]] == ["u1", "a1"]
    for _ in range(3):
        view = await ti.checkpoints_view(tmp_path, SID)
        assert view["index"]["state"] == "ready"
    assert calls == {"full": 1, "incremental": 0}


@pytest.mark.asyncio
async def test_a_fold_after_the_recorded_tail_still_rescans(tmp_path, monkeypatch):
    """R3: a fold strictly past the recorded tail is invisible to size+bytes.

    The tail row still verifies and the file NET GREW (the folded notice is
    longer than the one-byte tool body), so the same-inode ladder alone would
    take the incremental path; the inode is what selects the rescan. Asserted
    on the BRANCH taken, not only the output, because the branch is what the
    term exists for.
    """
    session = tmp_path / "sessions" / SID
    transcript = Transcript(session)
    await transcript.append_message(Message.user("one", id="u1"))
    await transcript.append_message(
        Message(role="assistant", content=[TextContent(text="answer one")], id="a1")
    )
    await transcript.append_message(Message.user("two", id="u2"))
    await transcript.append_message(
        Message(role="assistant", content=[TextContent(text="answer two")], id="a2")
    )
    first = refreshed(tmp_path)
    assert first.scan.offset == journal_path(tmp_path).stat().st_size

    calls = _scanners(monkeypatch)
    small = Message(role="tool", content=[TextContent(text="x")], tool_call_id="c1")
    small.id = "x9"
    await transcript.append_message(small)
    await transcript.append_prune(
        "x9", "[pruned: a notice clearly longer than the one-byte body it replaces]"
    )
    assert await transcript.compact_file(min_reclaim_bytes=0) > 0
    assert journal_path(tmp_path).stat().st_size > first.scan.offset  # net grew

    index = refreshed(tmp_path)
    assert calls == {"full": 1, "incremental": 0}
    assert index.scan.offset == journal_path(tmp_path).stat().st_size
    assert [c.id for c in index.checkpoints] == ["u1", "a1", "u2", "a2"]


def test_a_build_sweeps_the_cache_of_a_deleted_session(tmp_path, monkeypatch):
    """MINOR-4: D8's cleanup bullet, in the pass that builds (a full scan)."""
    write_rows(tmp_path, [user("u1", 1.0)])
    refreshed(tmp_path)
    gone = "beefbeef0001"
    other = tmp_path / "sessions" / gone
    other.mkdir(parents=True)
    (other / "transcript.jsonl").write_text("")
    assert ti.refresh_index(tmp_path, gone) is not None
    assert ti.index_path(tmp_path, gone).exists()

    (other / "transcript.jsonl").unlink()
    other.rmdir()
    # Force a BUILD pass on this root: a smaller journal means a full scan.
    rows = [json.loads(line) for line in journal_path(tmp_path).read_text().splitlines()]
    rows[0]["payload"]["content"] = [{"text": "h"}]
    journal_path(tmp_path).write_text(
        "".join(json.dumps(row, separators=(",", ":")) + "\n" for row in rows)
    )
    calls = _scanners(monkeypatch)
    refreshed(tmp_path)
    assert calls == {"full": 1, "incremental": 0}
    assert not ti.index_path(tmp_path, gone).exists()
    assert ti.index_path(tmp_path, SID).exists()  # a live session keeps its cache


# ---------------------------------------------------------------------------
# Runs: the open frame's per-run facts
# ---------------------------------------------------------------------------


def tool_row(
    id_: str,
    ts: float,
    *,
    text: str = "tool output",
    is_error: bool = False,
    duration_s: float | None = 2.0,
    fault: str | None = None,
    delivery: str | None = None,
    tool_name: str = "bash",
) -> dict[str, Any]:
    """A tool row with the provider envelope the counters read."""
    details: dict[str, Any] = {}
    if fault is not None:
        details["__fault"] = fault
    if delivery is not None:
        # THE PRODUCER'S OWN SHAPE (``builtin.py`` writes ``{"state": ...}``);
        # the desktop reads ``details.delivery.state``. A string here would test a
        # row no writer produces, which is exactly how a live defect hid behind a
        # green unit test in review round 1.
        details["delivery"] = {"state": delivery}
    provider: dict[str, Any] = {"details": details, "useless": False}
    if duration_s is not None:
        provider["duration_s"] = duration_s
    return {
        "id": id_,
        "ts": ts,
        "type": "message",
        "payload": {
            "kind": "message",
            "role": "tool",
            "content": [{"text": text}],
            "is_error": is_error,
            "tool_name": tool_name,
            "provider_payload": provider,
        },
    }


def incident(id_: str, ts: float, detail: str = "the turn died") -> dict[str, Any]:
    """The error-level custom the renderer paints as a terminal marker."""
    return {
        "id": id_,
        "ts": ts,
        "type": "message",
        "payload": {
            "kind": "custom",
            "custom_type": "session_incident",
            "details": {"text": detail},
        },
    }


def runs_of(index: ti.TranscriptIndex) -> list[tuple[str, str, int, int, float, bool]]:
    """Each run as (opening user, closing answer, actions, failed, worked, settled)."""
    return [
        (
            run.opening_user_id,
            run.closing_answer_id,
            run.action_count,
            run.failed_count,
            run.worked_seconds,
            run.settled,
        )
        for run in index.runs
    ]


def test_runs_partition_two_turns_and_count_their_tools(tmp_path):
    """The two-turn shape: counts, worked seconds and outcomes per run."""
    write_rows(
        tmp_path,
        [
            start("s1", 1.0, "t1"),
            user("u1", 1.1, "do the thing"),
            assistant("a1", 1.2, "working", tool_calls=True),
            tool_row("x1", 1.3, duration_s=3.0),
            tool_row("x2", 1.4, duration_s=1.5, is_error=True),
            assistant("a2", 1.5, "done"),
            marker("m1", 1.6, "t1"),
            start("s2", 2.0, "t2"),
            user("u2", 2.1, "again"),
            assistant("a3", 2.2, "working", tool_calls=True),
            tool_row("x3", 2.3, duration_s=0.5),
            assistant("a4", 2.4, "done"),
            marker("m2", 2.5, "t2"),
        ],
    )
    index = refreshed(tmp_path)
    assert runs_of(index) == [
        ("u1", "a2", 2, 1, 4.5, True),
        ("u2", "a4", 1, 0, 0.5, True),
    ]
    assert [run.outcome for run in index.runs] == ["complete", "complete"]
    # The span is the run's FIRST and LAST rows, on the journal's clock — the
    # last row, not the answer, because that is what the page's cut is measured
    # in (a trailing receipt belongs to the run it follows).
    assert index.runs[0].start_ts == 1.1 and index.runs[0].end_ts == 1.6


def test_a_steer_stays_inside_its_run(tmp_path):
    """The client's own rule, and the reason a count is a run's, not a turn's.

    A user row that arrives while the run is open and the run's last painting row
    is a TOOL row is a steer: the run keeps its identity — its FIRST user row —
    and its counts span both of the turn's cycles. A partition that cut here would
    report two half-runs where the bar draws one.
    """
    write_rows(
        tmp_path,
        [
            start("s1", 1.0, "t1"),
            user("u1", 1.1, "start"),
            assistant("a1", 1.2, "working", tool_calls=True),
            tool_row("x1", 1.3, duration_s=2.0),
            user("u2", 1.4, "actually, also this"),
            assistant("a2", 1.5, "working", tool_calls=True),
            tool_row("x2", 1.6, duration_s=3.0),
            assistant("a3", 1.7, "done"),
            marker("m1", 1.8, "t1"),
        ],
    )
    index = refreshed(tmp_path)
    assert runs_of(index) == [("u1", "a3", 2, 0, 5.0, True)]


def test_a_settled_answer_lets_the_next_user_row_open_a_run(tmp_path):
    """The closure's second arm: a run whose tail is a settled assistant row."""
    write_rows(
        tmp_path,
        [
            user("u1", 1.1, "one"),
            assistant("a1", 1.2, "answer one"),
            user("u2", 1.3, "two"),
            assistant("a2", 1.4, "answer two"),
        ],
    )
    index = refreshed(tmp_path)
    assert runs_of(index) == [
        ("u1", "a1", 0, 0, 0.0, True),
        ("u2", "a2", 0, 0, 0.0, False),
    ]
    # The tail run has no marker, so it is LIVE — not settled with an empty
    # outcome, and that difference is what the wire's counts are gated on.
    assert index.runs[-1].outcome == ti.OUTCOME_OPEN
    assert index.runs[0].outcome is None


def test_a_session_incident_closes_the_run_before_the_next_user_row(tmp_path):
    """The renderer's second terminal marker, honoured by the partition."""
    write_rows(
        tmp_path,
        [
            start("s1", 1.0, "t1"),
            user("u1", 1.1, "start"),
            assistant("a1", 1.2, "working", tool_calls=True),
            tool_row("x1", 1.3),
            incident("i1", 1.4),
            start("s2", 2.0, "t2"),
            user("u2", 2.1, "try again"),
            assistant("a2", 2.2, "done"),
            marker("m2", 2.3, "t2"),
        ],
    )
    index = refreshed(tmp_path)
    assert [run.opening_user_id for run in index.runs] == ["u1", "u2"]
    assert index.runs[0].action_count == 1


def test_the_failure_count_excludes_the_settled_non_failures(tmp_path):
    """A stopped call, a never-run call and a partial delivery are not failures.

    The count is only useful if it states what the client's own ``isFailedCall``
    would have derived from the same rows, so the three exclusions are pinned
    here: an ``is_error`` row that was aborted, one whose ``send`` delivery is
    partial, and one that never ran. A bar reading "3 failed" for that journal is
    a bar reporting work that did not happen.
    """
    write_rows(
        tmp_path,
        [
            user("u1", 1.1, "go"),
            assistant("a1", 1.2, "working", tool_calls=True),
            tool_row("x1", 1.3, is_error=True, fault="aborted"),
            tool_row("x2", 1.4, is_error=True, fault="skipped"),
            tool_row("x3", 1.5, is_error=True, delivery="mailbox"),
            tool_row("x4", 1.6, is_error=True, delivery="unconfirmed"),
            tool_row("x5", 1.7, is_error=True),
            assistant("a2", 1.8, "done"),
            marker("m1", 1.9, "t1"),
        ],
    )
    index = refreshed(tmp_path)
    run = index.runs[0]
    assert run.action_count == 5
    assert run.failed_count == 1


def test_a_dropped_row_body_marks_the_run_incomplete(tmp_path):
    """A row the scanner had to drop leaves a lower bound, and the run says so."""
    big = "z" * (3 << 20)
    write_rows(
        tmp_path,
        [
            user("u1", 1.1, "go"),
            tool_row("x1", 1.2, text=big, duration_s=4.0),
            tool_row("x2", 1.3, duration_s=1.0),
        ],
    )
    index = refreshed(tmp_path)
    run = index.runs[0]
    assert run.action_count == 2  # the head names the role, so it still counts
    assert run.complete is False
    assert run.worked_seconds == 1.0  # the dropped row's duration is unknowable


def test_incremental_appends_agree_with_a_full_rescan(tmp_path):
    """THE INVARIANT THE CARRIED RUN EXISTS FOR: append, refresh, rescan, equal.

    An incremental scan re-derives from a resume window that can sit INSIDE a
    run (a steer's own ``attention_started``), so the run straddling that window
    is carried rather than re-opened. Cutting the keeps at the window instead
    emitted the straddling run twice — once truncated, once head-cut — and the
    two counts reconciled with nothing. This asserts the only property that
    matters: the incremental answer equals the one a full scan of the same
    journal gives.
    """
    first = [
        start("s1", 1.0, "t1"),
        user("u1", 1.1, "start"),
        assistant("a1", 1.2, "working", tool_calls=True),
        tool_row("x1", 1.3, duration_s=2.0),
        user("u2", 1.4, "and also this"),
        assistant("a2", 1.5, "working", tool_calls=True),
        tool_row("x2", 1.6, duration_s=3.0),
    ]
    write_rows(tmp_path, first)
    initial = refreshed(tmp_path)
    assert len(initial.runs) == 1
    write_rows(
        tmp_path,
        [
            assistant("a3", 1.7, "done"),
            marker("m1", 1.8, "t1"),
            start("s2", 2.0, "t2"),
            user("u3", 2.1, "next"),
            assistant("a4", 2.2, "answer"),
        ],
    )
    incremental = refreshed(tmp_path)
    full = ti._scan_full(journal_path(tmp_path), None)
    assert runs_of(incremental) == runs_of(full)
    assert [run.opening_user_id for run in incremental.runs] == ["u1", "u3"]


def test_version_three_cache_is_discarded_so_runs_are_never_missing(tmp_path):
    """A cache without the runs section must not be served as "no runs here"."""
    write_rows(tmp_path, [user("u1", 1.1, "hi"), assistant("a1", 1.2, "hello")])
    index = refreshed(tmp_path)
    payload = json.loads(ti.index_path(tmp_path, SID).read_text())
    payload["version"] = 3
    payload.pop("runs", None)
    ti.index_path(tmp_path, SID).write_text(json.dumps(payload))
    raw = ti._read_raw(tmp_path, SID)
    assert raw is not None and raw["version"] == 3
    assert ti._index_from_raw(raw) is None
    assert len(index.runs) == 1


def patience_row(id_: str, ts: float, duration_s: float = 0.5) -> dict[str, Any]:
    """The ``patience`` arm's ledger row: a hidden tool result the client hides."""
    return {
        "id": id_,
        "ts": ts,
        "type": "message",
        "payload": {
            "kind": "message",
            "role": "tool",
            "content": [{"text": "waiting"}],
            "tool_name": "patience",
            "provider_payload": {"details": {}, "useless": False, "duration_s": duration_s},
        },
    }


def divert_row(id_: str, ts: float, duration_s: float = 4.0) -> dict[str, Any]:
    """A diverted ask's result row: the gate's marker, hidden from every surface."""
    return {
        "id": id_,
        "ts": ts,
        "type": "message",
        "payload": {
            "kind": "message",
            "role": "tool",
            "content": [{"text": "denied"}],
            "is_error": True,
            "provider_payload": {
                "details": {"ask_gate": {"hidden": True, "verdict": "denied"}},
                "useless": False,
                "duration_s": duration_s,
            },
        },
    }


def test_hidden_and_diverted_rows_are_not_work(tmp_path):
    """F5: the counters describe what the client RECEIVES, not what is on disk.

    The page is filtered through ``harness.rows.visible_transcript_rows`` before
    any client sees it, so a count including a hidden ``patience`` ledger row or a
    diverted ask's result states work the reader cannot see — and it is exactly
    the number the client's own fold contradicts.
    """
    write_rows(
        tmp_path,
        [
            user("u0", 1.1, "go"),
            patience_row("p1", 1.2, duration_s=0.5),
            tool_row("x1", 1.3, duration_s=3.0),
            divert_row("d1", 1.4, duration_s=4.0),
            assistant("a0", 1.5, "done"),
            marker("m0", 1.6, "t1"),
        ],
    )
    index = refreshed(tmp_path)
    run = index.runs[0]
    assert run.action_count == 1
    assert run.failed_count == 0
    assert run.worked_seconds == 3.0


def test_the_counted_work_matches_the_rows_the_client_receives(tmp_path):
    """F5, as an invariant rather than a case: facts == the served rows' tools.

    The comparison is made against the SAME predicate the page uses
    (``visible_transcript_rows``), so a future row class that one side learns
    about and the other does not fails here rather than in a bar nobody can
    explain.
    """
    from local_operator.harness.rows import visible_transcript_rows

    rows = [
        user("u0", 1.1, "go"),
        patience_row("p1", 1.2),
        tool_row("x1", 1.3, duration_s=3.0),
        tool_row("x2", 1.4, duration_s=1.0, is_error=True),
        divert_row("d1", 1.5),
        assistant("a0", 1.6, "done"),
        tool_row("x3", 1.7, duration_s=2.0),
        marker("m0", 1.8, "t1"),
    ]
    write_rows(tmp_path, rows)
    index = refreshed(tmp_path)
    served = visible_transcript_rows([dict(row) for row in rows])
    from local_operator.harness.rows import HIDDEN_TOOL_NAMES

    served_tools = [
        row
        for row in served
        if row["payload"].get("role") == "tool"
        and row["payload"].get("tool_name") not in HIDDEN_TOOL_NAMES
    ]
    served_failures = [row for row in served_tools if row["payload"].get("is_error")]
    run = index.runs[0]
    assert run.action_count == len(served_tools) == 3
    assert run.failed_count == len(served_failures) == 1
    assert run.worked_seconds == 6.0


def test_a_wake_turn_after_a_marker_leaves_the_tail_live(tmp_path):
    """F4: a run that is resolved and then CONTINUED must not read as settled.

    The wake/hub follow-up appends without a user row, so the run keeps its
    identity in the index and in the client's ``walkTurns`` — and a count stated
    for it would move on every row that lands after the paint. This is the shape
    the review reproduced: settled, actions=1, then actions=3 with the same key.
    """
    write_rows(
        tmp_path,
        [
            start("k0", 1.0, "t0"),
            user("u0", 1.1, "go"),
            tool_row("x1", 1.2, duration_s=1.0),
            assistant("a0", 1.3, "done"),
            marker("m0", 1.4, "t0"),
        ],
    )
    first = refreshed(tmp_path)
    assert first.runs[-1].settled is True
    write_rows(
        tmp_path,
        [
            start("k1", 2.0, "t1"),
            inject("w1", 2.1, custom_type="wake_prompt"),
            tool_row("x2", 2.2, duration_s=2.0),
            tool_row("x3", 2.3, duration_s=3.0),
        ],
    )
    grown = refreshed(tmp_path)
    tail = grown.runs[-1]
    assert tail.opening_user_id == "u0"
    assert tail.action_count == 3
    assert tail.settled is False, "a run that is still taking work may not be settled"
    # The next row keeps it live: nothing about a wake turn closes a run.
    write_rows(tmp_path, [tool_row("x4", 2.4, duration_s=4.0)])
    later = refreshed(tmp_path)
    assert later.runs[-1].settled is False
    assert later.runs[-1].action_count == 4


def test_a_marker_after_the_last_work_row_settles_the_tail(tmp_path):
    """The other arm of F4: a marker newer than the run's last work row settles it."""
    write_rows(
        tmp_path,
        [
            start("k0", 1.0, "t0"),
            user("u0", 1.1, "go"),
            tool_row("x1", 1.2, duration_s=1.0),
            assistant("a0", 1.3, "done"),
            marker("m0", 1.4, "t0"),
        ],
    )
    index = refreshed(tmp_path)
    tail = index.runs[-1]
    assert tail.settled is True and tail.outcome == "complete"
    assert tail.action_count == 1


def test_the_delivery_state_is_read_from_the_producers_dict(tmp_path):
    """Q1: ``details.delivery`` is a dict; its ``state`` is what excludes a row.

    Reading it as a string made the value the repr of the mapping, so every
    partial ``send`` counted as a genuine failure — the server said 3 where the
    desktop's own fold said 1.
    """
    write_rows(
        tmp_path,
        [
            user("u0", 1.1, "go"),
            tool_row("x1", 1.2, is_error=True, delivery="mailbox", duration_s=1.0),
            tool_row("x2", 1.3, is_error=True, delivery="unconfirmed", duration_s=1.0),
            tool_row("x3", 1.4, is_error=True, delivery="delivered", duration_s=1.0),
            assistant("a0", 1.5, "done"),
            marker("m0", 1.6, "t1"),
        ],
    )
    index = refreshed(tmp_path)
    # mailbox and unconfirmed are the amber partial states (not failures);
    # ``delivered`` with ``is_error`` IS one.
    assert index.runs[0].failed_count == 1
    assert index.runs[0].action_count == 3


def test_worked_seconds_is_unstated_when_no_row_reported_one(tmp_path):
    """Q4: the client states ``null``, never ``0s``, and the wire must match."""
    from local_operator.session.open_frame import run_payload

    write_rows(
        tmp_path,
        [
            start("k0", 1.0, "t1"),
            user("u0", 1.1, "go"),
            tool_row("x1", 1.2, duration_s=None),
            assistant("a0", 1.3, "done"),
            marker("m0", 1.4, "t1"),
        ],
    )
    index = refreshed(tmp_path)
    run = index.runs[0]
    assert run.worked_any is False
    assert run.worked_seconds == 0.0  # the record's own sum
    assert run_payload(run)["worked_seconds"] is None  # what a client is told
    # Work after the marker leaves the run LIVE, and a live run states no counts
    # at all (the settled rule), so the number is what a SETTLED run states:
    write_rows(tmp_path, [tool_row("x2", 2.2, duration_s=2.5), marker("m1", 2.3, "t1")])
    grown = refreshed(tmp_path)
    assert grown.runs[0].settled is True
    assert run_payload(grown.runs[0])["worked_seconds"] == 2.5


def test_cross_session_actions_are_counted_separately(tmp_path):
    """UI review F2: the desktop hides ``send`` rows when the setting is on, so
    the counts it reads must be splittable along the same arm."""
    write_rows(
        tmp_path,
        [
            start("k0", 1.0, "t1"),
            user("u0", 1.1, "go"),
            tool_row("x1", 1.2, duration_s=3.0),
            tool_name_row("x2", 1.3, "send", "call-2b", duration_s=1.0),
            tool_name_row("x3", 1.4, "send", "call-3", duration_s=2.0),
            assistant("a0", 1.5, "done"),
            marker("m0", 1.6, "t1"),
        ],
    )
    index = refreshed(tmp_path)
    run = index.runs[0]
    assert (run.action_count, run.worked_seconds) == (3, 6.0)
    assert (run.cross_actions, run.cross_worked) == (2, 3.0)
    from local_operator.session.open_frame import run_payload

    payload = run_payload(run)
    # With the setting ON a client shows these; with it off it shows the totals.
    assert payload["cross_session_action_count"] == 2
    assert payload["cross_session_worked_seconds"] == 3.0
    assert payload["action_count"] - payload["cross_session_action_count"] == 1


def test_the_run_key_is_the_clients_own_key_for_every_terminator(tmp_path):
    """Q2: ``run_key`` is a record KEY, not an entry id.

    A client matches a fact to a run it already holds by this string
    (``walkTurns``: ``tool:<call_id>`` for a tool result, ``prov-<token>`` for a
    completion notice, the entry id otherwise). An entry id on a
    marker-terminated run never matched, and the bar fell back to its placeholder
    — the review's "50+" for a 150-action run.
    """
    write_rows(
        tmp_path,
        [
            start("k0", 1.0, "t1"),
            user("u0", 1.1, "go"),
            tool_row("x1", 1.2, duration_s=1.0),
            assistant("a0", 1.3, "done"),
            marker("m0", 1.4, "t1"),
        ],
    )
    marker_run = refreshed(tmp_path).runs[0]
    # Q5: the anchor the PRODUCER writes, not a spelling invented here — the
    # client derives ``completion-<token>`` (``attention.py``) and matched nothing
    # against ``prov-<token>``, which is why a head-cut interrupted run kept its
    # loaded span (99 of 400 actions).
    assert marker_run.key_id == "completion-t1"

    # ... and a marker row with NO anchor at all still keys by its token, so an
    # old journal does not lose its run_key entirely.
    write_rows(
        tmp_path,
        [
            {
                "id": "m2",
                "ts": 3.0,
                "type": "custom",
                "payload": {
                    "custom_type": "completion_attention",
                    "details": {"token": "t3", "kind": "complete", "eligible": True},
                },
            },
        ],
    )
    bare = refreshed(tmp_path)
    assert bare.runs[-1].key_id == "prov-t3", bare.runs[-1].key_id

    write_rows(
        tmp_path,
        [
            start("k1", 2.0, "t2"),
            user("u1", 2.1, "and more"),
            tool_name_row("x2", 2.2, "bash", "call-2", duration_s=1.0),
        ],
    )
    tool_run = refreshed(tmp_path).runs[-1]
    assert tool_run.key_id == "tool:call-2", tool_run.key_id


def tool_name_row(id_: str, ts: float, name: str, call_id: str, duration_s: float = 1.0):
    """A tool row that CARRIES a name and a call id (the client keys it by them)."""
    return {
        "id": id_,
        "ts": ts,
        "type": "message",
        "payload": {
            "kind": "message",
            "role": "tool",
            "content": [{"text": "out"}],
            "tool_name": name,
            "tool_call_id": call_id,
            "provider_payload": {"details": {}, "useless": False, "duration_s": duration_s},
        },
    }


def test_a_dropped_send_row_is_still_counted_cross_session(tmp_path):
    """UI review round 2, M2: the desktop hides the ROW, not its body.

    A ``send`` result larger than ``_MAX_KEPT_LINE_BYTES`` is clamped to its head
    on the read, and its ``tool_name`` rides BEYOND that head — so the name cannot
    come from a parsed payload. The reader catches the marker while the bytes
    stream past (they are read either way), and the cross-session split is applied
    outside the ``body_dropped`` test, because the client's subtraction happens on
    a row it still receives. Before this, the facts counted an action the desktop
    hid: ``action_count`` 1 with ``cross_session_action_count`` 0, so the bar kept
    one hidden action.
    """
    from local_operator.session.open_frame import run_payload

    big = {
        "id": "x1",
        "ts": 1.2,
        "type": "message",
        "payload": {
            "kind": "message",
            "role": "tool",
            "content": [{"type": "text", "text": "z" * (3 << 20)}],
            "tool_name": "send",
            "tool_call_id": "c1",
            "provider_payload": {"details": {}, "duration_s": 2.0},
        },
    }
    write_rows(
        tmp_path,
        [
            start("k0", 1.0, "t1"),
            user("u0", 1.1, "go"),
            big,
            assistant("a0", 1.3, "done"),
            marker("m0", 1.4, "t1"),
        ],
    )
    index = refreshed(tmp_path)
    run = index.runs[0]
    # The body really was dropped (otherwise the test proves nothing about it).
    assert run.complete is False
    assert run.action_count == 1
    assert run.cross_actions == 1, "a dropped send row is cross-session"
    assert run_payload(run)["cross_session_action_count"] == 1


# Cache loss is a domain change even if every payload/ordinal stays identical:
# a late old-domain response must not regain authority by payload equality.
def test_cache_loss_remints_domain_without_changing_coordinates(tmp_path: Path):
    write_rows(tmp_path, [user("loss-u", 100.0), assistant("loss-a", 99.0)])
    before = ti.refresh_index(tmp_path, SID)
    assert before is not None
    ti.index_path(tmp_path, SID).unlink()
    after = ti.refresh_index(tmp_path, SID)
    assert after is not None
    assert after.journal_generation != before.journal_generation
    assert after.journal_rows == before.journal_rows


def test_incremental_reread_keeps_prefix_and_replaces_suffix_coordinates(tmp_path: Path):
    write_rows(
        tmp_path,
        [
            user("prefix-u", 100.0),
            assistant("prefix-a", 101.0),
            user("suffix-u", 102.0),
            assistant("suffix-a", 103.0),
        ],
    )
    before = ti.refresh_index(tmp_path, SID)
    assert before is not None
    assert before.scan.window_rows > 0
    # Model a stale suffix coordinate in a resident parsed view: the suffix
    # reread must replace it rather than retaining a lookup from that view.
    before.journal_rows["suffix-a"] = 12345
    write_rows(tmp_path, [assistant("append-a", 104.0)])
    after = ti._scan_incremental(journal_path(tmp_path), before, None)
    assert after.journal_generation == before.journal_generation
    assert after.journal_rows == {
        "prefix-u": 0,
        "prefix-a": 1,
        "suffix-u": 2,
        "suffix-a": 3,
        "append-a": 4,
    }


def test_missing_generation_is_unknown_not_a_fabricated_domain(tmp_path: Path):
    write_rows(tmp_path, [user("unknown-u", 100.0)])
    ti.refresh_index(tmp_path, SID)
    path = ti.index_path(tmp_path, SID)
    raw = json.loads(path.read_text())
    raw["journal_generation"] = None
    path.write_text(json.dumps(raw))
    cached = ti.read_index(tmp_path, SID)
    assert cached is not None
    assert cached.journal_generation == ""


# Journal order belongs to all rows, not only the rail/search subset. Keeping
# these coordinates in the existing scan avoids re-reading the full journal
# for each backward page (and clock regressions must not change their meaning).
def test_all_row_journal_order_persists_across_cache_reads(tmp_path: Path):
    rows = [
        assistant("order-a", 100.0),
        {
            "id": "order-custom",
            "ts": 99.0,
            "type": "custom",
            "payload": {"custom_type": "session_model_switch"},
        },
        tool("order-tool", 98.0),
    ]
    write_rows(tmp_path, rows)
    index = ti.refresh_index(tmp_path, SID)
    assert index is not None
    assert index.journal_rows == {"order-a": 0, "order-custom": 1, "order-tool": 2}
    assert index.journal_generation
    cached = ti.read_index(tmp_path, SID)
    assert cached is not None
    assert cached.journal_rows == index.journal_rows
    assert cached.journal_generation == index.journal_generation


def test_journal_append_keeps_generation_and_all_row_ordinals(tmp_path: Path):
    write_rows(tmp_path, [user("order-u", 100.0), assistant("order-a", 101.0)])
    before = ti.refresh_index(tmp_path, SID)
    assert before is not None
    write_rows(
        tmp_path,
        [
            {
                "id": "order-c",
                "ts": 99.0,
                "type": "custom",
                "payload": {"custom_type": "session_model_switch"},
            }
        ],
    )
    after = ti.refresh_index(tmp_path, SID)
    assert after is not None
    assert after.journal_generation == before.journal_generation
    assert after.journal_rows == {"order-u": 0, "order-a": 1, "order-c": 2}


def test_journal_rewrite_invalidates_old_coordinates(tmp_path: Path):
    write_rows(tmp_path, [user("old-u", 100.0), assistant("old-a", 101.0)])
    before = ti.refresh_index(tmp_path, SID)
    assert before is not None
    replacement = journal_path(tmp_path).with_suffix(".replacement")
    replacement.write_text(json.dumps(user("new-u", 1.0)) + "\n", encoding="utf-8")
    replacement.replace(journal_path(tmp_path))
    after = ti.refresh_index(tmp_path, SID)
    assert after is not None
    assert after.journal_generation != before.journal_generation
    assert after.journal_rows == {"new-u": 0}


def test_journal_order_uses_complete_scanned_lines_not_visible_subset(tmp_path: Path):
    path = journal_path(tmp_path)
    path.parent.mkdir(parents=True)
    path.write_text(
        json.dumps(user("line-u", 100.0))
        + "\n"
        + "not-json\n"
        + json.dumps(assistant("line-a", 99.0))
        + "\n"
        + '{"id":"torn',
        encoding="utf-8",
    )
    index = ti.refresh_index(tmp_path, SID)
    assert index is not None
    assert index.journal_rows == {"line-u": 0, "line-a": 2}
    assert index.scan.rows == 3


# ---------------------------------------------------------------------------
# The paint hold (CORE-PROFILE L2): a cold unpayable scan waits for the first
# frame; a payable one never does.
# ---------------------------------------------------------------------------


def _big_journal(root: Path) -> None:
    """A journal over the COLD gate at the manifest's own wait (~4.8 MB)."""
    write_rows(
        root,
        [
            start("s1", 1.0, "t1"),
            user("u1", 1.1),
            assistant("a1", 1.2, "x" * (6 << 20)),
            marker("m1", 1.3, "t1"),
        ],
    )
    assert not ti.scan_payable_in_budget(
        journal_path(root).stat().st_size, has_previous=False, wait_s=ti._FIRST_PAINT_WAIT_S
    ), "fixture must exceed the cold gate or these tests prove nothing"


def _count_scans(monkeypatch) -> list[str]:
    starts: list[str] = []
    real = ti.refresh_index

    def counting(config_dir, session_id):
        starts.append(session_id)
        return real(config_dir, session_id)

    monkeypatch.setattr(ti, "refresh_index", counting)
    return starts


def test_the_payable_rule_is_the_manifest_rule() -> None:
    """One predicate: a previous index is always payable; otherwise bytes vs rate."""
    rate = ti._FIRST_PAINT_SCAN_BYTES_PER_S
    assert ti.scan_payable_in_budget(10**12, has_previous=True, wait_s=0.2)
    assert ti.scan_payable_in_budget(int(rate * 0.2), has_previous=False, wait_s=0.2)
    assert not ti.scan_payable_in_budget(int(rate * 0.2) + 1, has_previous=False, wait_s=0.2)
    assert not ti.scan_payable_in_budget(None, has_previous=False, wait_s=0.2)
    # R2: with a previous index the RE-READ is planned against the same rate;
    # an unknown re-read (a pre-head cache) keeps the old "payable".
    budget = int(rate * 0.2)
    assert ti.scan_payable_in_budget(10**12, has_previous=True, rederive_bytes=budget, wait_s=0.2)
    assert not ti.scan_payable_in_budget(
        10**3, has_previous=True, rederive_bytes=budget + 1, wait_s=0.2
    )


def _padded_disk_hit(root: Path) -> ti.TranscriptIndex:
    """A small witnessed journal with an expensive, still-valid cache document.

    The companion is published explicitly: production does it from the caller on
    the event loop after the refresh, which a plain helper call does not run.
    """
    write_rows(root, [user("u1", 1.0), assistant("a1", 1.1)])
    previous = refreshed(root)
    _materialize(root, previous)
    with ti.index_path(root, SID).open("a", encoding="utf-8") as handle:
        handle.write(" " * (6 << 20))
    return previous


def _materialize(root: Path, index: ti.TranscriptIndex) -> None:
    """Publish the companion for an already-derived index, synchronously."""
    from local_operator.session import index_read_model as rm

    token = rm.publish(root, SID, index)
    assert token is not None
    rm.write_naming(root, SID, token, index.naming)


@pytest.mark.asyncio
@pytest.mark.parametrize("change", ["hit", "append", "truncate", "rewrite"])
async def test_disk_fallback_keeps_original_admission_and_derives_all_facts(tmp_path, change):
    """An exact journal signature removes rederivation, not disk decoding.

    Padding a valid document isolates its hydration charge from journal size
    and run geometry; real many-row indexes exercise both in the HTTP matrix.
    Hydration is expensive, but a projection-less fallback cannot be deferred:
    doing so would strand a correct ready answer behind its own paint hold.
    """
    previous = _padded_disk_hit(tmp_path)
    path = journal_path(tmp_path)
    if change == "append":
        write_rows(tmp_path, [user("u2", 2.0)])
    elif change == "truncate":
        path.write_bytes(path.read_bytes().splitlines(keepends=True)[0])
    elif change == "rewrite":
        before = path.stat()
        original = path.read_bytes()
        rewritten = original.replace(b"u1", b"u9")
        assert rewritten != original
        path.write_bytes(rewritten)
        os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns + 1_000_000_000))
        assert path.stat().st_size == before.st_size
    assert ti.fresh_resident(tmp_path, SID) is None
    assert ti._read_resume_head(tmp_path, SID) is not None
    release = ti.hold_paint(tmp_path, SID)
    task = None
    built = None
    try:
        task, started = ti.start_refresh(tmp_path, SID)
        assert started and not ti.refresh_deferred(tmp_path, SID)
        assert not ti.refresh_paused_for_paint(tmp_path, SID)
    finally:
        release()
        if task is not None:
            built = await asyncio.wait_for(task, 30)
    assert built is not None
    if change == "hit":
        assert _derived(built) == _derived(previous)
    else:
        # A clean rebuild is the oracle for append/compaction: charging cache
        # hydration must never weaken the source signature or tail witnesses.
        assert _derived(built) == _derived(ti._scan_full(path, None))
    assert not ti.refresh_deferred(tmp_path, SID)


@pytest.mark.asyncio
async def test_hydration_and_rederivation_cost_sum_without_stranding_fallback(tmp_path):
    write_rows(tmp_path, [user("u1", 1.0), assistant("a1", 1.1)])
    refreshed(tmp_path)
    with ti.index_path(tmp_path, SID).open("a", encoding="utf-8") as handle:
        handle.write(" " * (3 << 20))
    write_rows(tmp_path, [assistant("a2", 1.2, "x" * (3 << 20))])
    journal = journal_path(tmp_path).stat()
    head = ti._read_resume_head(tmp_path, SID)
    assert head is not None
    rederive = ti._rederive_bytes(journal, *head[:3])
    hydration = ti.index_path(tmp_path, SID).stat().st_size
    budget = ti._FIRST_PAINT_SCAN_BYTES_PER_S * ti._FIRST_PAINT_WAIT_S
    assert rederive < budget and hydration < budget < rederive + hydration
    release = ti.hold_paint(tmp_path, SID)
    try:
        assert not ti.scan_payable_in_budget(
            journal.st_size,
            has_previous=True,
            wait_s=ti._FIRST_PAINT_WAIT_S,
            rederive_bytes=rederive,
            hydration_bytes=hydration,
        )
        assert ti._defer_for_paint(tmp_path, SID) is None
    finally:
        release()


@pytest.mark.asyncio
async def test_refresh_is_priced_against_the_callers_own_first_paint_budget(tmp_path):
    """The event stream's snapshot budget is 120 ms, the manifest's wait 200 ms.

    An index whose hydration fits the manifest's wait but not the snapshot's must
    be deferred like any other unpayable refresh, and ``refresh_paused_for_paint``
    must agree when asked with the same budget: otherwise the decode starts its
    GIL-holding JSON step beside the first frame, and the snapshot spends its
    whole budget awaiting a refresh that could not have landed.
    """
    from local_operator.session.open_frame import OPEN_FRAME_SNAPSHOT_BUDGET_S

    write_rows(tmp_path, [user("u1", 1.0), assistant("a1", 1.1)])
    refreshed(tmp_path)
    # Pad the index document so the hydration decode lands between the two
    # budgets (0.12 s vs 0.2 s of scan-rate bytes, converted at the hydration
    # decode rate): payable for the manifest, unpayable for the snapshot.
    with ti.index_path(tmp_path, SID).open("a", encoding="utf-8") as handle:
        handle.write(" " * (10 << 20))
    journal = journal_path(tmp_path).stat()
    _has_previous, rederive, hydration = ti._paint_refresh_cost(tmp_path, SID, journal)
    assert rederive == 0 and hydration > 0
    snapshot_budget = ti._FIRST_PAINT_SCAN_BYTES_PER_S * OPEN_FRAME_SNAPSHOT_BUDGET_S
    manifest_budget = ti._FIRST_PAINT_SCAN_BYTES_PER_S * ti._FIRST_PAINT_WAIT_S
    assert snapshot_budget < hydration < manifest_budget

    # The manifest's question (default wait) still admits the refresh...
    release = ti.hold_paint(tmp_path, SID)
    try:
        assert ti._defer_for_paint(tmp_path, SID) is None
        # ...while the snapshot's own budget defers it and says awaiting is futile.
        assert ti._defer_for_paint(tmp_path, SID, wait_s=OPEN_FRAME_SNAPSHOT_BUDGET_S) is not None
        task, started = ti.start_refresh(tmp_path, SID, wait_s=OPEN_FRAME_SNAPSHOT_BUDGET_S)
        assert started and ti.refresh_deferred(tmp_path, SID)
        assert ti.refresh_paused_for_paint(tmp_path, SID, wait_s=OPEN_FRAME_SNAPSHOT_BUDGET_S)
    finally:
        release()
    assert await asyncio.wait_for(task, 30) is not None
    assert not ti.refresh_deferred(tmp_path, SID)


def _stale_large_index(root: Path) -> None:
    """A witnessed journal whose index document is >= 20 MB and NOT this
    process's parse: the shape of an active conversation whose live runtime (in
    another process) republished the index since this server last decoded it.
    Padding rewrites the head's identity exactly as a republish does."""
    write_rows(root, [user("u1", 1.0), assistant("a1", 1.1)])
    refreshed(root)
    with ti.index_path(root, SID).open("a", encoding="utf-8") as handle:
        handle.write(" " * (20 << 20))


@pytest.mark.asyncio
async def test_a_stale_parse_of_a_large_index_is_deferred_past_the_paint(tmp_path, monkeypatch):
    """First-paint S1: a refresh that must re-decode a large index waits for paint.

    The decode is one GIL-holding ``json.loads`` (1.6 s loop stall on a 90 MB
    index, installed v0.112.9), so it cannot pause for the open the way a scan
    does. Before the fix all three admission sites dropped the hydration figure
    and this refresh started inside the open.
    """
    _stale_large_index(tmp_path)
    _has_previous, rederive, hydration = ti._paint_refresh_cost(
        tmp_path, SID, journal_path(tmp_path).stat()
    )
    assert rederive == 0 and hydration > 0, "an exact journal HIT: only the decode is left"
    reads: list[bool] = []
    real_read = ti._read_raw

    def read_spy(*args, **kwargs):
        reads.append(True)
        return real_read(*args, **kwargs)

    monkeypatch.setattr(ti, "_read_raw", read_spy)
    release = ti.hold_paint(tmp_path, SID)
    try:
        task, started = ti.start_refresh(tmp_path, SID)
        assert started and ti.refresh_deferred(tmp_path, SID)
        assert ti.refresh_paused_for_paint(tmp_path, SID)
        await asyncio.sleep(0.1)
        assert reads == [] and not task.done(), "the index was decoded under a live paint hold"
    finally:
        release()
    # After paint the decode still happens, bounded by the hold ceiling.
    assert await asyncio.wait_for(task, 30) is not None
    assert reads and not ti.refresh_deferred(tmp_path, SID)


@pytest.mark.asyncio
async def test_a_valid_parse_memo_charges_no_hydration(tmp_path):
    """The same large index, already parsed by this process: nothing to decode,
    so the refresh keeps the original admission and runs inside the open."""
    _stale_large_index(tmp_path)
    refreshed(tmp_path)  # an exact HIT: memoises the padded publication, no write
    journal = journal_path(tmp_path).stat()
    _has_previous, _rederive, document = ti._cached_refresh_cost(tmp_path, SID, journal)
    _has_previous, _rederive, hydration = ti._paint_refresh_cost(tmp_path, SID, journal)
    assert document > (20 << 20), "the refresh cost still prices the document itself"
    assert hydration == 0, "a memo hit was charged a decode it never performs"
    release = ti.hold_paint(tmp_path, SID)
    try:
        task, started = ti.start_refresh(tmp_path, SID)
        assert started and not ti.refresh_deferred(tmp_path, SID)
        assert await asyncio.wait_for(task, 30) is not None
    finally:
        release()


@pytest.mark.asyncio
async def test_a_large_resident_hit_keeps_ready_facts_without_hydrating(tmp_path, monkeypatch):
    previous = _padded_disk_hit(tmp_path)
    ti._remember(ti._key(tmp_path, SID), previous, ti.index_path(tmp_path, SID).stat().st_mtime)

    def forbidden(*args, **kwargs):
        pytest.fail("a witnessed resident HIT must not hydrate or schedule a refresh")

    monkeypatch.setattr(ti, "_read_raw", forbidden)
    monkeypatch.setattr(ti, "start_refresh", forbidden)
    release = ti.hold_paint(tmp_path, SID)
    try:
        assert ti.fresh_resident(tmp_path, SID) is previous
        answer = await ti.checkpoints_view(tmp_path, SID)
        assert answer["index"]["state"] == "ready"
        assert [row["id"] for row in answer["checkpoints"]] == [c.id for c in previous.checkpoints]
    finally:
        release()


@pytest.mark.asyncio
async def test_large_disk_checkpoint_manifest_preserves_ready_facts_before_paint(
    tmp_path, monkeypatch
):
    """Acceptance: deferring hydration must not downgrade an already-ready rail.

    The probe currently hydrates before checking any paint rule. This control
    deliberately preserves its ready answer while forbidding that whole read;
    if the cost-only patch cannot satisfy both, it depends on the bounded
    witnessed fact publication, not on hiding the regression as 'building'.
    """
    previous = _padded_disk_hit(tmp_path)
    expected = ti._manifest_state(
        SID, "ready", previous, ti.index_path(tmp_path, SID).stat().st_mtime
    )
    reads = []
    real_read = ti._read_raw

    def read_spy(*args, **kwargs):
        reads.append(True)
        return real_read(*args, **kwargs)

    monkeypatch.setattr(ti, "_read_raw", read_spy)
    release = ti.hold_paint(tmp_path, SID)
    try:
        answer = await ti.checkpoints_view(tmp_path, SID)
        assert answer == expected, "a hydration hold discarded previously-ready checkpoint facts"
        assert reads == [], "the ready manifest still hydrated the whole disk index under paint"
    finally:
        release()
        entry = ti._IN_FLIGHT.get(ti._key(tmp_path, SID))
        if entry is not None:
            await asyncio.wait_for(entry[1], 30)


@pytest.mark.asyncio
async def test_a_small_exact_disk_hit_remains_payable_and_complete(tmp_path):
    write_rows(tmp_path, [user("u1", 1.0), assistant("a1", 1.1)])
    previous = refreshed(tmp_path)
    assert ti.fresh_resident(tmp_path, SID) is None
    release = ti.hold_paint(tmp_path, SID)
    try:
        task, started = ti.start_refresh(tmp_path, SID)
        assert started and not ti.refresh_paused_for_paint(tmp_path, SID)
        built = await asyncio.wait_for(task, 30)
        assert built is not None and _derived(built) == _derived(previous)
        assert built.journal_rows == previous.journal_rows
        assert built.source_projection_facts == previous.source_projection_facts
        assert ti.fresh_resident(tmp_path, SID) is built
    finally:
        release()


@pytest.mark.asyncio
@pytest.mark.parametrize("large", [False, True])
async def test_projection_less_running_fallback_uses_original_pause_rule(
    tmp_path, monkeypatch, large
):
    if large:
        _padded_disk_hit(tmp_path)
    else:
        write_rows(tmp_path, [user("u1", 1.0), assistant("a1", 1.1)])
        refreshed(tmp_path)
    release = ti.hold_paint(tmp_path, SID)
    key = ti._key(tmp_path, SID)
    pending = asyncio.create_task(asyncio.Event().wait())
    ti._IN_FLIGHT[key] = (asyncio.get_running_loop(), pending)
    sleeps = []

    def release_on_pause(seconds):
        sleeps.append(seconds)
        release()

    monkeypatch.setattr(ti.time, "sleep", release_on_pause)
    try:
        assert not ti.refresh_paused_for_paint(tmp_path, SID)
        ti._yield_to_other_opens(key, tmp_path, SID)()
        assert not sleeps
    finally:
        release()
        pending.cancel()
        with pytest.raises(asyncio.CancelledError):
            await pending
        ti._IN_FLIGHT.pop(key, None)


@pytest.mark.asyncio
@pytest.mark.parametrize("entered", [False, True])
async def test_cancelled_cold_unpayable_refresh_drops_the_deferred_marker(tmp_path, entered):
    _big_journal(tmp_path)
    release = ti.hold_paint(tmp_path, SID)
    task, _ = ti.start_refresh(tmp_path, SID)
    try:
        assert ti.refresh_deferred(tmp_path, SID)
        if entered:
            await asyncio.sleep(0)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        # The task completion callback is queued separately from its finally.
        await asyncio.sleep(0)
        assert not ti.refresh_deferred(tmp_path, SID)
        assert ti._key(tmp_path, SID) not in ti._IN_FLIGHT
    finally:
        release()
        if not task.done():
            await asyncio.wait_for(task, 30)


@pytest.mark.asyncio
async def test_cold_unpayable_hold_expiry_still_reaches_ready(tmp_path, monkeypatch):
    _big_journal(tmp_path)
    # Expire, rather than sleep: this tests the ceiling's escape path without
    # depending on machine speed or spending a real first-paint budget.
    monkeypatch.setattr(ti, "_PAINT_HOLD_CEILING_S", 0)
    monkeypatch.setattr(ti, "_YIELD_HOLD_STALE_S", 0)
    release = ti.hold_paint(tmp_path, SID)
    try:
        task, _ = ti.start_refresh(tmp_path, SID)
        assert ti.refresh_deferred(tmp_path, SID)
        built = await asyncio.wait_for(task, 30)
        assert built is not None
        assert not ti.refresh_paused_for_paint(tmp_path, SID)
    finally:
        release()


@pytest.mark.asyncio
async def test_a_held_cold_unpayable_scan_waits_for_the_release(tmp_path, monkeypatch):
    """The scan does not start while the hold is live, and starts on release."""
    _big_journal(tmp_path)
    scans = _count_scans(monkeypatch)
    release = ti.hold_paint(tmp_path, SID)
    task, started = ti.start_refresh(tmp_path, SID)
    assert started and ti.refresh_deferred(tmp_path, SID)
    await asyncio.sleep(0.2)
    assert scans == [] and not task.done(), "the scan ran under a live paint hold"
    release()
    built = await asyncio.wait_for(task, 30)
    assert built is not None and len(scans) == 1
    assert not ti.refresh_deferred(tmp_path, SID)


@pytest.mark.asyncio
async def test_a_small_journal_is_never_deferred(tmp_path):
    """Payable scans run under a hold exactly as without one (ready on first frame)."""
    write_rows(tmp_path, [user("u1", 1.0), assistant("a1", 1.1)])
    release = ti.hold_paint(tmp_path, SID)
    try:
        task, _ = ti.start_refresh(tmp_path, SID)
        assert not ti.refresh_deferred(tmp_path, SID)
        assert await asyncio.wait_for(task, 30) is not None
        view = await ti.checkpoints_view(tmp_path, SID)
        assert view["index"]["state"] == "ready"
    finally:
        release()


def _big_closed_prefix(root: Path) -> None:
    """A journal over the cold gate whose resume window sits AFTER the big row.

    Two small closed turns follow the big one because the window rewinds one
    turn behind the last run start (``_Derivation.window``): with only one turn
    after the big row the window would still land above it.
    """
    write_rows(
        root,
        [
            start("s1", 1.0, "t1"),
            user("u1", 1.1),
            assistant("a1", 1.2, "x" * (6 << 20)),
            marker("m1", 1.3, "t1"),
            start("s2", 2.0, "t2"),
            user("u2", 2.1),
            assistant("a2", 2.2),
            marker("m2", 2.3, "t2"),
            start("s3", 3.0, "t3"),
            user("u3", 3.1),
            assistant("a3", 3.2),
            marker("m3", 3.3, "t3"),
        ],
    )


@pytest.mark.asyncio
async def test_a_near_window_makes_the_held_refresh_run_now(tmp_path):
    """An incremental refresh whose RE-READ is small is payable, so it is not
    deferred even though the journal itself is over the cold gate."""
    _big_closed_prefix(tmp_path)
    previous = refreshed(tmp_path)  # writes the cache file
    write_rows(tmp_path, [user("late", 4.0)])
    size = journal_path(tmp_path).stat().st_size
    assert not ti.scan_payable_in_budget(size, has_previous=False, wait_s=ti._FIRST_PAINT_WAIT_S)
    assert size - previous.scan.window_offset < 4096, "the fixture's window must be near"
    release = ti.hold_paint(tmp_path, SID)
    try:
        task, _ = ti.start_refresh(tmp_path, SID)
        assert not ti.refresh_deferred(tmp_path, SID)
        assert await asyncio.wait_for(task, 30) is not None
    finally:
        release()


@pytest.mark.asyncio
async def test_a_far_window_defers_the_held_refresh_like_a_cold_scan(tmp_path):
    """R2 (conversation-first-paint): "a previous index exists" is not "cheap".

    The incremental path re-derives from ``scan.window_offset``, which sits at
    the start of the run holding the last user turn, so after a one-row append
    to a long agent run it re-reads nearly the whole journal (measured: 37.9 MB
    and 304-637 ms CPU on the 51.7 MB fixture, more than a cold scan). The hold
    must judge that by the bytes the refresh will actually read. Fails on the
    pre-R2 rule (``has_previous`` -> always payable -> not deferred). The index
    it lands is the one a full rescan builds.
    """
    _big_journal(tmp_path)
    previous = refreshed(tmp_path)
    write_rows(tmp_path, [user("late", 3.0)])
    assert previous.scan.window_offset == 0, "the fixture's window must sit above the big row"
    release = ti.hold_paint(tmp_path, SID)
    try:
        task, started = ti.start_refresh(tmp_path, SID)
        assert started and ti.refresh_deferred(tmp_path, SID)
        await asyncio.sleep(0.2)
        assert not task.done(), "the far-window refresh ran under a live paint hold"
    finally:
        release()
    built = await asyncio.wait_for(task, 30)
    assert built is not None and not ti.refresh_deferred(tmp_path, SID)
    os.remove(ti.index_path(tmp_path, SID))
    assert _derived(built) == _derived(refreshed(tmp_path))


@pytest.mark.asyncio
async def test_a_far_window_refresh_yields_to_another_open(tmp_path):
    """The same rule gates #3026's pause: a far-window incremental refresh is a
    multi-hundred-ms scan and must step aside for another conversation's first
    frame. Fails on the pre-R2 rule (payable -> never pauses -> done at once)."""
    _big_journal(tmp_path)
    refreshed(tmp_path)
    write_rows(tmp_path, [user("late", 3.0)])
    release = ti.hold_paint(tmp_path, OTHER)
    try:
        task, _ = ti.start_refresh(tmp_path, SID)
        await asyncio.sleep(0.3)
        assert not task.done(), "the far-window refresh kept the GIL during another open"
    finally:
        release()
    assert await asyncio.wait_for(task, 30) is not None


def test_the_cache_head_states_the_resume_point_without_a_full_parse(tmp_path):
    """The hold decides on the loop, so it must not parse the multi-MB cache:
    the resume point is read from the document's HEAD, and it is the same
    figure the full parse gives."""
    _big_closed_prefix(tmp_path)
    index = refreshed(tmp_path)
    head = ti._read_resume_head(tmp_path, SID)
    assert head is not None
    sig, scan, generation, size = head
    assert scan == index.scan and generation == index.journal_generation
    assert (sig["size"], sig["inode"]) == (index.sig["size"], index.sig["inode"])
    # document_bytes rides the same descriptor, so no extra stat is needed on
    # the event loop to price hydration.
    assert size == ti.index_path(tmp_path, SID).stat().st_size
    raw = ti.index_path(tmp_path, SID).read_bytes()
    assert raw.index(b'"scan":') < ti._RESUME_HEAD_BYTES, "scan must ride in the head"


@pytest.mark.asyncio
async def test_a_cache_written_before_the_head_layout_keeps_the_old_rule(tmp_path):
    """A cache whose ``scan`` sits at the END (every cache written before R2)
    cannot state its resume point cheaply; it is treated as before -- payable,
    never deferred -- and the next write moves it to the head."""
    _big_journal(tmp_path)
    refreshed(tmp_path)
    path = ti.index_path(tmp_path, SID)
    doc = json.loads(path.read_text())
    scan = doc.pop("scan")
    doc["scan"] = scan  # re-inserted last: the pre-R2 key order
    path.write_text(json.dumps(doc, separators=(",", ":")))
    assert ti._read_resume_head(tmp_path, SID) is None
    write_rows(tmp_path, [user("late", 3.0)])
    release = ti.hold_paint(tmp_path, SID)
    try:
        task, _ = ti.start_refresh(tmp_path, SID)
        assert not ti.refresh_deferred(tmp_path, SID)
        assert await asyncio.wait_for(task, 30) is not None
    finally:
        release()
    assert ti._read_resume_head(tmp_path, SID) is not None


@pytest.mark.asyncio
async def test_holds_are_refcounted_and_release_is_idempotent(tmp_path, monkeypatch):
    """Two opens of one session: the scan waits for the LAST release, and a
    release called twice (snapshot written, then teardown) counts once."""
    _big_journal(tmp_path)
    scans = _count_scans(monkeypatch)
    first, second = ti.hold_paint(tmp_path, SID), ti.hold_paint(tmp_path, SID)
    task, _ = ti.start_refresh(tmp_path, SID)
    first()
    first()  # idempotent: must not release the second open's hold
    await asyncio.sleep(0.2)
    assert scans == [] and ti.refresh_deferred(tmp_path, SID)
    second()
    assert await asyncio.wait_for(task, 30) is not None
    assert len(scans) == 1


@pytest.mark.asyncio
async def test_a_leaked_hold_is_bounded_by_the_ceiling(tmp_path, monkeypatch):
    """A release nobody called costs one ceiling, never a scan that never runs."""
    _big_journal(tmp_path)
    monkeypatch.setattr(ti, "_PAINT_HOLD_CEILING_S", 0.1)
    ti.hold_paint(tmp_path, SID)  # never released
    task, _ = ti.start_refresh(tmp_path, SID)
    assert await asyncio.wait_for(task, 30) is not None
    assert not ti.refresh_deferred(tmp_path, SID)


@pytest.mark.asyncio
async def test_the_manifest_never_waits_on_a_deferred_build(tmp_path, monkeypatch):
    """No deadlock: a /checkpoints racing a held open answers ``building`` at
    once (it is unpayable, so main answered that too) and ``ready`` after."""
    _big_journal(tmp_path)
    release = ti.hold_paint(tmp_path, SID)
    view = await asyncio.wait_for(ti.checkpoints_view(tmp_path, SID), 5)
    assert view["index"]["state"] == "building"
    release()
    deadline = asyncio.get_running_loop().time() + 30
    while view["index"]["state"] != "ready":
        assert asyncio.get_running_loop().time() < deadline, view
        await asyncio.sleep(0.02)
        view = await ti.checkpoints_view(tmp_path, SID)
    assert [c["id"] for c in view["checkpoints"]] == ["u1", "a1"]


@pytest.mark.asyncio
async def test_no_hold_means_no_deferral(tmp_path):
    """The TUI, mobile relay and prewarm take no hold: today's behaviour exactly."""
    _big_journal(tmp_path)
    task, _ = ti.start_refresh(tmp_path, SID)
    assert not ti.refresh_deferred(tmp_path, SID)
    assert await asyncio.wait_for(task, 30) is not None


# ---------------------------------------------------------------------------
# Yielding to other opens (conversation-first-paint residual 2): a background
# scan of one session steps aside while ANOTHER session's first frame is held.
# Every test here fails (never hangs) under its named mutant; holds are released
# in ``finally`` so a regression ends the test instead of wedging a worker.
# ---------------------------------------------------------------------------

OTHER = "aabbccddee02"


def _derived(index: ti.TranscriptIndex) -> tuple[Any, ...]:
    """Everything a refresh derives, minus the per-scan generation uuid."""
    return (
        index.checkpoints,
        index.messages,
        index.runs,
        index.journal_rows,
        index.journal_ranges,
        index.source_projection_facts,
        index.coverage,
        index.scan,
    )


def _three_turns(root: Path) -> None:
    write_rows(
        root,
        [
            user("u1", 1.0),
            assistant("a1", 1.1),
            user("u2", 2.0),
            assistant("a2", 2.1),
            user("u3", 3.0),
            assistant("a3", 3.1),
        ],
    )


@pytest.mark.asyncio
async def test_an_unpayable_background_refresh_pauses_while_another_open_is_held(tmp_path):
    """Mutant: pause disabled -> the task finishes under the other hold."""
    _big_journal(tmp_path)
    release = ti.hold_paint(tmp_path, OTHER)
    try:
        task, started = ti.start_refresh(tmp_path, SID)
        assert started and not ti.refresh_deferred(tmp_path, SID), "another's hold never defers"
        await asyncio.sleep(0.3)
        assert not task.done(), "the scan kept the GIL while another first frame was held"
    finally:
        release()
    built = await asyncio.wait_for(task, 30)
    assert built is not None
    os.remove(ti.index_path(tmp_path, SID))
    rebuilt = ti.refresh_index(tmp_path, SID)
    assert rebuilt is not None
    assert _derived(built) == _derived(rebuilt), "yielding changed what the scan derived"


# OWN-SESSION EXEMPTION RESTORED (open-defer-yield, 2027-01-02). The temporary
# removal of #3026's own-session exemption ("ITS OWN OPEN TOO") let an unpayable
# scan of THIS conversation pause behind this conversation's own open. Live
# desktop receipts showed the cost: an open's own cold build waited on a scan
# paused behind the open's own hold, and on a lock still held by that paused
# scan, turning a 0.9 s cold open into 13-17 s. A scan now yields to ANOTHER
# conversation's open (its paint hold or its trailing interactive window) and
# to a settings pick, never to its own; the payable rule is unchanged.


@pytest.mark.asyncio
async def test_the_pause_exempts_its_own_hold_and_still_honours_another(tmp_path, monkeypatch):
    """Own hold: return at once. Another conversation's hold: pause out the budget."""
    _big_journal(tmp_path)
    monkeypatch.setattr(ti, "_YIELD_BUDGET_S", 0.3)
    pause = ti._yield_to_other_opens(ti._key(tmp_path, SID), tmp_path, SID)
    own = ti.hold_paint(tmp_path, SID)
    try:
        started = time.monotonic()
        await asyncio.to_thread(pause)
        assert time.monotonic() - started < 0.1, "own open paused its own session's refresh"
    finally:
        own()
    other = ti.hold_paint(tmp_path, OTHER)
    try:
        started = time.monotonic()
        await asyncio.to_thread(pause)
        assert time.monotonic() - started >= 0.25, "another open did not pause the scan"
    finally:
        other()


@pytest.mark.asyncio
async def test_a_payable_pause_ignores_its_own_hold(tmp_path, monkeypatch):
    """Mutant: ``may_yield`` dropped -> the payable pause sleeps out the 1 s budget,
    which is the 0.2 s ``checkpoints_view`` wait stalling on its own open."""
    _three_turns(tmp_path)
    monkeypatch.setattr(ti, "_YIELD_BUDGET_S", 1.0)
    release = ti.hold_paint(tmp_path, SID)
    try:
        pause = ti._yield_to_other_opens(ti._key(tmp_path, SID), tmp_path, SID)
        started = time.monotonic()
        await asyncio.to_thread(pause)
        assert time.monotonic() - started < 0.5
    finally:
        release()


@pytest.mark.asyncio
async def test_a_running_unpayable_refresh_does_not_pause_for_its_own_open(tmp_path, monkeypatch):
    """The warm re-open: the scan is already running (no start deferral), then
    the same conversation is opened again. Own-session exemption -> the scan
    finishes without pausing behind its own open."""
    _big_journal(tmp_path)
    monkeypatch.setattr(ti, "_YIELD_BUDGET_S", 5.0)
    monkeypatch.setattr(ti, "_OPEN_YIELD_CAP_S", 30.0)
    task, started = ti.start_refresh(tmp_path, SID)
    # Same loop tick: the task has not run yet, so the hold is live before the
    # worker's first row, and taken AFTER start_refresh, so it never defers.
    release = ti.hold_paint(tmp_path, SID)
    try:
        assert started and not ti.refresh_deferred(tmp_path, SID)
        assert await asyncio.wait_for(task, 4.0) is not None
    finally:
        release()


@pytest.mark.asyncio
async def test_a_running_unpayable_refresh_is_futile_to_await_for_its_own_open_and_another(
    tmp_path,
):
    """BLOCKER (PR #6305 round 2): ``refresh_paused_for_paint`` is the
    "futile to await" gate, NOT the scan-pause predicate. The scan itself is
    exempt from its own open (``test_the_pause_exempts_its_own_hold...``), but
    an unpaused unpayable own scan still cannot land inside the first-frame
    snapshot budget, so the gate is True for the own open too."""
    _big_journal(tmp_path)
    key = ti._key(tmp_path, SID)
    pending = asyncio.create_task(asyncio.Event().wait())
    ti._IN_FLIGHT[key] = (asyncio.get_running_loop(), pending)
    own = ti.hold_paint(tmp_path, SID)
    other: Callable[[], None] | None = None
    try:
        assert not ti.refresh_deferred(tmp_path, SID), "already running: not deferred"
        assert ti.refresh_paused_for_paint(tmp_path, SID), "own open is futile to await"
        other = ti.hold_paint(tmp_path, OTHER)
        assert ti.refresh_paused_for_paint(tmp_path, SID)
    finally:
        if other is not None:
            other()
        own()
        pending.cancel()
        with pytest.raises(asyncio.CancelledError):
            await pending
        ti._IN_FLIGHT.pop(key, None)


@pytest.mark.asyncio
async def test_a_paused_holder_does_not_block_a_request_path_read(tmp_path, monkeypatch):
    """A background scan paused in ``pause()`` must not keep the session's build
    lock: a request-path read (``refresh_index``) must not block behind a
    sleeping holder for the whole yield budget."""
    _big_journal(tmp_path)
    monkeypatch.setattr(ti, "_YIELD_BUDGET_S", 5.0)
    monkeypatch.setattr(ti, "_OPEN_YIELD_CAP_S", 30.0)
    monkeypatch.setattr(ti, "_INTERACTIVE_WINDOW_S", 0.05)
    release = ti.hold_paint(tmp_path, OTHER)
    pause = ti._yield_to_other_opens(ti._key(tmp_path, SID), tmp_path, SID)
    lock = ti.index_path(tmp_path, SID).with_suffix(".build.lock")
    lock.parent.mkdir(parents=True, exist_ok=True)
    entered = threading.Event()
    left = threading.Event()

    def holder() -> None:
        with ti._build_lock(lock, 5.0) as held:
            assert held
            entered.set()
            pause()
        left.set()

    thread = threading.Thread(target=holder, name="synthetic-paused-holder", daemon=True)
    thread.start()
    try:
        assert entered.wait(2.0)
        await asyncio.sleep(0.05)  # let the holder enter pause()
        started = time.monotonic()
        index = await asyncio.wait_for(
            asyncio.to_thread(ti.refresh_index, tmp_path, SID), timeout=2.0
        )
        elapsed = time.monotonic() - started
        assert index is not None
        assert (
            elapsed < 1.5
        ), f"a request-path refresh blocked behind a paused holder ({elapsed:.2f}s)"
    finally:
        release()
        thread.join(5.0)
    assert left.is_set() and not thread.is_alive()


@pytest.mark.asyncio
async def test_a_resumed_scan_never_overwrites_a_newer_publication(tmp_path, monkeypatch):
    """MAJOR (PR #6305 round 1): the build lock is handed off during a yield
    pause, so a request-path refresh can publish while the background scan is
    paused. The resumed scan must not write its pre-pause snapshot over the
    newer document (compare-and-publish -> restart the ladder)."""
    _big_journal(tmp_path)
    monkeypatch.setattr(ti, "_YIELD_BUDGET_S", 10.0)
    monkeypatch.setattr(ti, "_OPEN_YIELD_CAP_S", 30.0)
    monkeypatch.setattr(ti, "_INTERACTIVE_WINDOW_S", 0.05)
    scanned = threading.Event()
    proceed = threading.Event()
    real_scan = ti._scan_full

    def scanning(path, naming_raw):
        index = real_scan(path, naming_raw)
        scanned.set()
        assert proceed.wait(5.0)
        return index

    monkeypatch.setattr(ti, "_scan_full", scanning)
    task, started = ti.start_refresh(tmp_path, SID)
    assert started
    release_other: Callable[[], None] | None = None
    try:
        assert await asyncio.to_thread(scanned.wait, 5.0)
        # Hold ANOTHER conversation's paint hold so the pre-write yield_to()
        # pauses (and hands the session's build lock off).
        release_other = ti.hold_paint(tmp_path, OTHER)
        proceed.set()
        lock = ti.index_path(tmp_path, SID).with_suffix(".build.lock")
        deadline = time.monotonic() + 5.0
        while True:
            tlock = ti._PUBLISH_THREADS.get(str(lock))
            if tlock is not None and not tlock.locked():
                break
            assert time.monotonic() < deadline, "the paused scan never handed off the build lock"
            await asyncio.sleep(0.005)
        # A live append lands while the scan is paused; a request-path refresh
        # publishes the NEWER document (journal size now includes both rows).
        write_rows(tmp_path, [user("u9", 2.0), assistant("a9", 2.1)])
        request_index = await asyncio.to_thread(ti.refresh_index, tmp_path, SID)
        assert request_index is not None
        published_size = journal_path(tmp_path).stat().st_size
        assert request_index.sig["size"] == published_size
    finally:
        proceed.set()
        if release_other is not None:
            release_other()
    built = await asyncio.wait_for(task, 30)
    assert built is not None
    cached = ti._read_indexed(tmp_path, SID)[1]
    assert cached is not None
    journal_stat = journal_path(tmp_path).stat()
    assert ti._sig_matches(
        cached.sig, journal_stat
    ), "the resumed scan overwrote the newer publication with its pre-pause snapshot"
    assert cached.sig["size"] == journal_stat.st_size
    assert built.sig == cached.sig
    assert "u9" in cached.journal_rows and "a9" in cached.journal_rows


def test_a_build_lock_acquisition_failure_releases_the_in_process_half(tmp_path, monkeypatch):
    """MINOR (PR #6305 round 1): an exception in the flock poll loop must not
    leak the in-process half of the build lock."""
    import fcntl

    lock = ti.index_path(tmp_path, SID).with_suffix(".build.lock")
    lock.parent.mkdir(parents=True, exist_ok=True)
    with lock.open("a") as foreign:
        fcntl.flock(foreign.fileno(), fcntl.LOCK_EX)

        def interrupted(_seconds: float) -> None:
            raise KeyboardInterrupt

        monkeypatch.setattr(ti.time, "sleep", interrupted)
        with pytest.raises(KeyboardInterrupt):
            with ti._build_lock(lock, 5.0):
                pass  # pragma: no cover - the interrupt fires while polling
    started = time.monotonic()
    with ti._build_lock(lock, 0.2) as held:
        assert held, "the in-process lock leaked after an interrupted acquisition"
    assert time.monotonic() - started < 0.1


def test_the_per_open_yield_cap_is_shared_by_every_waiter(monkeypatch):
    """Waiters behind ONE open share its yield cap: once the cap is spent,
    further deferrals and pauses return at once even though the window is
    still recent -- waits cannot stack."""
    monkeypatch.setattr(ti, "_OPEN_YIELD_CAP_S", 0.15)
    monkeypatch.setattr(ti, "_YIELD_SLICE_S", 0.005)
    monkeypatch.setattr(ti, "_YIELD_BUDGET_S", 1.0)
    monkeypatch.setattr(ti, "_INTERACTIVE_WINDOW_S", 5.0)
    ti.note_interactive_open(OTHER)
    first = ti.defer_to_interactive_open(budget_s=0.12)
    assert first > 0.0
    second = ti.defer_to_interactive_open(budget_s=0.12)
    assert second > 0.0
    assert ti.interactive_open_remaining() > 0.0, "the window itself is still open"
    started = time.monotonic()
    assert ti.defer_to_interactive_open(budget_s=1.0) == 0.0
    assert time.monotonic() - started < 0.05, "a third waiter stacked past the cap"
    pause = ti.yield_to_any_open()
    started = time.monotonic()
    pause()
    assert time.monotonic() - started < 0.08, "a scan pause stacked past the cap"


@pytest.mark.asyncio
async def test_an_old_holds_release_does_not_steal_a_newer_opens_session(tmp_path):
    """Switching conversations: the previous stream's hold releases AFTER the
    new conversation stamped. Its trailing stamp must not rename the open, or
    the new session's own cold build defers behind its own click."""
    release_old = ti.hold_paint(tmp_path, SID)
    release_new = ti.hold_paint(tmp_path, OTHER)
    try:
        release_old()
        assert ti._INTERACTIVE_SESSION == OTHER
        assert ti.interactive_open_recent(), "the release still extends the window"
        started = time.monotonic()
        await ti.defer_to_interactive_open_async(OTHER, window_s=5.0, budget_s=0.5)
        assert time.monotonic() - started < 0.05
    finally:
        release_new()


@pytest.mark.asyncio
async def test_a_running_payable_refresh_is_never_paused_for_paint(tmp_path):
    """A payable scan never pauses (``may_yield``), so waiting on it may pay."""
    _three_turns(tmp_path)
    task, _ = ti.start_refresh(tmp_path, SID)
    release = ti.hold_paint(tmp_path, SID)
    try:
        assert not ti.refresh_paused_for_paint(tmp_path, SID)
    finally:
        release()
    assert await asyncio.wait_for(task, 30) is not None


@pytest.mark.asyncio
async def test_a_cold_payable_view_is_ready_while_its_own_open_is_held(monkeypatch, tmp_path):
    """No self-wait: the view's wait on a payable refresh, under its own open's
    hold, still answers ``ready``. Mutant: ``may_yield`` dropped -> ``building``.

    WHY NOT THE DEFAULT 0.2 s WAIT (main run 42881100283, test (3.12, 3)). With
    the default, ``ready`` also required the worker-thread ``refresh_index`` plus
    its cache write and stat to land inside 200 ms of wall time; on a loaded
    runner they did not, and the view answered ``building`` -- the wager's
    designed timeout answer, not a self-wait (a 0.25 s delay injected before
    ``refresh_index`` reproduces it exactly). The property under test is that the
    scan never PAUSES for its own hold, so the discrimination is moved off the
    clock: the yield budget and hold-staleness cap are raised past the outer
    bound, which makes the
    mutant's pause last as long as the hold itself (released only after the view
    returns) and so answer ``building`` however fast the host is, while the
    view's wait on the task's completion is bounded at 4 s, under the outer 5 s.
    The journal stays payable at that budget too (a few hundred bytes).
    """
    monkeypatch.setattr(ti, "_YIELD_BUDGET_S", 30.0)
    monkeypatch.setattr(ti, "_YIELD_HOLD_STALE_S", 30.0)
    _three_turns(tmp_path)
    release = ti.hold_paint(tmp_path, SID)
    try:
        view = await asyncio.wait_for(ti.checkpoints_view(tmp_path, SID, wait_s=4.0), 5)
    finally:
        release()
    assert view["index"]["state"] == "ready"
    assert [c["id"] for c in view["checkpoints"]] == ["u1", "a1", "u2", "a2", "u3", "a3"]


@pytest.mark.asyncio
async def test_a_synchronous_refresh_never_pauses(tmp_path, monkeypatch):
    """The TUI / peer-cycle callers run ``refresh_index`` directly. Mutant: the
    default ``_YIELD_TO`` pauses -> the refresh sleeps out the 1 s budget."""
    _big_journal(tmp_path)
    monkeypatch.setattr(ti, "_YIELD_BUDGET_S", 1.0)
    release = ti.hold_paint(tmp_path, OTHER)
    try:
        started = time.monotonic()
        assert await asyncio.to_thread(ti.refresh_index, tmp_path, SID) is not None
        assert time.monotonic() - started < 0.8
    finally:
        release()


@pytest.mark.asyncio
async def test_a_leaked_other_hold_costs_at_most_the_yield_budget(tmp_path, monkeypatch):
    """Mutant: no budget -> the wait times out here (and ``finally`` frees the worker)."""
    _big_journal(tmp_path)
    monkeypatch.setattr(ti, "_YIELD_BUDGET_S", 0.1)
    release = ti.hold_paint(tmp_path, OTHER)  # "leaked": released only after the assert
    try:
        task, _ = ti.start_refresh(tmp_path, SID)
        assert await asyncio.wait_for(task, 5) is not None
    finally:
        release()


@pytest.mark.asyncio
async def test_a_stale_other_hold_is_not_yielded_to(tmp_path, monkeypatch):
    """Review round 1 MINOR-2. Mutant: no staleness check -> the refresh sleeps
    out the 30 s budget and the 3 s wait fails."""
    _big_journal(tmp_path)
    monkeypatch.setattr(ti, "_YIELD_BUDGET_S", 30.0)
    release = ti.hold_paint(tmp_path, OTHER)
    ti._PAINT_HOLD_SINCE[ti._key(tmp_path, OTHER)] -= ti._YIELD_HOLD_STALE_S + 1
    try:
        task, _ = ti.start_refresh(tmp_path, SID)
        assert await asyncio.wait_for(task, 3) is not None
    finally:
        release()


@pytest.mark.asyncio
async def test_a_name_saved_during_a_pause_survives_the_refresh_write(tmp_path):
    """Review round 1 MAJOR-1: the pre-write pause must sit ABOVE the on-disk
    naming re-read, so the merge and the write stay adjacent. The other open's
    hold is taken the moment the scan returns, so the refresh pauses at its
    pre-write point; a name is bought during that pause. On 85bba77d60f the
    re-read ran before the pause and the write dropped the name."""
    _big_journal(tmp_path)
    loop = asyncio.get_running_loop()
    releases: list[Callable[[], None]] = []
    scanned = threading.Event()
    real_scan = ti._scan_full

    def scan_then_hold(path, raw):
        index = real_scan(path, raw)

        def take() -> None:
            releases.append(ti.hold_paint(tmp_path, OTHER))
            scanned.set()

        loop.call_soon_threadsafe(take)
        assert scanned.wait(5)
        return index

    ti._scan_full = scan_then_hold
    try:
        task, _ = ti.start_refresh(tmp_path, SID)
        while not scanned.is_set():
            await asyncio.sleep(0.01)
        await asyncio.sleep(0.1)
        assert not task.done(), "the refresh did not pause before its write"
        ti.patch_naming(tmp_path, SID, {"u1": {"name": "Bought mid-pause", "summary": "S."}})
    finally:
        ti._scan_full = real_scan
        for release in releases:
            release()
    assert await asyncio.wait_for(task, 30) is not None
    on_disk = ti.read_index(tmp_path, SID)
    assert on_disk is not None
    assert on_disk.naming["items"]["u1"]["name"] == "Bought mid-pause"


async def _view_while_another_open_is_held(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> dict[str, Any]:
    """The view of SID while OTHER's open holds a paint for the whole view.

    WHY NOT A 0.3 s TIMED HOLD AND THE DEFAULT 0.2 s WAIT (follow-up to #3763,
    same mechanism). The property is that a PAYABLE refresh never pauses for
    another open's hold (mutant: ``may_yield`` dropped, the 85bba77d60f
    behaviour). The old rig discriminated on the clock: the hold lapsed at
    0.3 s, so the mutant's pause only had to outlast the 0.2 s wait -- and the
    correct refresh's worker-thread ``refresh_index`` plus cache write and stat
    also had to land inside 200 ms, which a loaded runner misses (the view then
    answers ``building`` by design; a 0.25 s delay injected before
    ``refresh_index`` reproduces it). Now the hold is released only after the
    view returns and the yield budget / hold-staleness caps are raised past the
    view's wait, so the mutant pauses for as long as the view waits and answers
    ``building`` on any host, while the correct refresh is waited on for up to
    4 s. The journals stay payable at that budget (a few hundred bytes).
    """
    monkeypatch.setattr(ti, "_YIELD_BUDGET_S", 30.0)
    monkeypatch.setattr(ti, "_YIELD_HOLD_STALE_S", 30.0)
    release = ti.hold_paint(root, OTHER)
    try:
        return await asyncio.wait_for(ti.checkpoints_view(root, SID, wait_s=4.0), 5)
    finally:
        release()
        # Drain the refresh on its own completion (a mutant's paused scan resumes
        # on the release) so no worker outlives the test's module-state reset.
        entry = ti._IN_FLIGHT.get(ti._key(root, SID))
        if entry is not None:
            await asyncio.wait({entry[1]}, timeout=5)


@pytest.mark.asyncio
async def test_a_cold_payable_view_is_ready_while_another_open_is_held(tmp_path, monkeypatch):
    """Review round 1 MAJOR-2: the view waits for a refresh it starts; a
    payable one must never pause, or the answer is ``building`` -- which the rail
    does not re-read. Fails on 85bba77d60f (``building``)."""
    _three_turns(tmp_path)
    view = await _view_while_another_open_is_held(tmp_path, monkeypatch)
    assert view["index"]["state"] == "ready"
    assert [c["id"] for c in view["checkpoints"]] == ["u1", "a1", "u2", "a2", "u3", "a3"]


@pytest.mark.asyncio
async def test_an_incremental_view_is_ready_and_complete_while_another_open_is_held(
    tmp_path, monkeypatch
):
    """The reviewer's stale case: a previous index plus appended rows. Fails on
    85bba77d60f (``building`` with the six pre-append checkpoints)."""
    _three_turns(tmp_path)
    refreshed(tmp_path)
    write_rows(tmp_path, [user("u4", 4.0), assistant("a4", 4.1)])
    view = await _view_while_another_open_is_held(tmp_path, monkeypatch)
    assert view["index"]["state"] == "ready"
    assert [c["id"] for c in view["checkpoints"]][-2:] == ["u4", "a4"]
    assert len(view["checkpoints"]) == 8


# ---------------------------------------------------------------------------
# Incremental == full for EVERY run field, outcome included
# ---------------------------------------------------------------------------


def _settled_prefix() -> list[dict[str, Any]]:
    """Three settled runs (error, error, complete) and a fourth still working.

    The shape the real fixture showed: settled runs sit ABOVE the resume window
    (which backs up only to the start of the run holding the last user row), so
    an append re-derives only the fourth run and must carry the first three
    unchanged — outcome and all.
    """
    return [
        start("s1", 1.0, "t1"),
        user("u1", 1.1, "one"),
        assistant("a1", 1.2, "working", tool_calls=True),
        tool_row("x1", 1.3, is_error=True),
        marker("m1", 1.4, "t1", kind="error"),
        start("s2", 2.0, "t2"),
        user("u2", 2.1, "two"),
        assistant("a2", 2.2, "failed again"),
        marker("m2", 2.3, "t2", kind="error"),
        start("s3", 3.0, "t3"),
        user("u3", 3.1, "three"),
        assistant("a3", 3.2, "done"),
        marker("m3", 3.3, "t3"),
        start("s4", 4.0, "t4"),
        user("u4", 4.1, "four"),
        assistant("a4", 4.2, "working", tool_calls=True),
        tool_row("x4", 4.3),
    ]


@pytest.mark.parametrize(
    ("label", "appended"),
    [
        # (a) one row that neither opens nor closes a run
        ("one_row", [tool_row("x5", 4.4)]),
        # (b) the open run's own marker lands: the append CLOSES it
        ("closes_run", [assistant("a5", 4.4, "finished"), marker("m4", 4.5, "t4")]),
        # (c) the open run closes and a NEW one opens and starts working
        (
            "starts_run",
            [
                marker("m4", 4.5, "t4", kind="error"),
                start("s5", 5.0, "t5"),
                user("u5", 5.1, "five"),
                assistant("a6", 5.2, "on it", tool_calls=True),
            ],
        ),
    ],
)
def test_incremental_append_equals_a_full_scan_for_every_run_field(
    tmp_path, monkeypatch, label, appended
):
    """THE INCREMENTAL PATH MUST NOT REWRITE A RUN IT DID NOT RE-READ.

    Regression (pre-fix, every append): ``_emit_runs`` recomputed ``outcome`` for
    the carried-over prior runs from the markers of the re-derived region alone,
    so runs settled above the window came back ``outcome=None`` — the rail's and
    the mobile run bar's error/complete marks vanished after any new row until a
    full rescan. The whole ``RunRecord`` (every field) and every checkpoint must
    equal what a full scan of the same bytes derives.

    The closing ``incremental.messages == full.messages`` assertion is a guard,
    not the subject: this fix cannot affect messages, and the assertion only
    catches an unrelated incremental-path divergence surfacing here.
    """
    write_rows(tmp_path, _settled_prefix())
    calls = _scanners(monkeypatch)
    initial = refreshed(tmp_path)
    assert [run.outcome for run in initial.runs] == ["error", "error", "complete", "open"]

    write_rows(tmp_path, appended)
    incremental = refreshed(tmp_path)
    assert calls == {"full": 1, "incremental": 1}, label
    full = ti._scan_full(journal_path(tmp_path), None)

    assert [dataclasses.asdict(r) for r in incremental.runs] == [
        dataclasses.asdict(r) for r in full.runs
    ]
    assert [r.outcome for r in incremental.runs][:3] == ["error", "error", "complete"]
    assert incremental.checkpoints == full.checkpoints
    assert incremental.messages == full.messages


def test_incremental_scan_records_the_journals_total_row_count(tmp_path: Path, tmp_path_factory):
    """``scan.rows`` is the JOURNAL's row count on both scan paths (O1, #3034 QA).

    The incremental path used to record only the rows its suffix re-read, so a
    one-row append to a 10,377-row journal answered 6,973; the open frame's
    reachability check reads this field as the total.
    """
    write_rows(
        tmp_path,
        [user("t-u1", 1.0), assistant("t-a1", 1.1), user("t-u2", 2.0), assistant("t-a2", 2.1)],
    )
    before = refreshed(tmp_path)
    assert before.scan.window_rows > 0  # the append below re-reads a SUFFIX only
    write_rows(tmp_path, [assistant("t-a3", 2.2)])
    grown = refreshed(tmp_path)
    other = tmp_path_factory.mktemp("reference")
    write_rows(
        other, [json.loads(line) for line in journal_path(tmp_path).read_text().splitlines()]
    )
    reference = refreshed(other)
    assert grown.scan.rows == reference.scan.rows == 5
    assert grown.scan.rows == len(grown.source_projection_facts)
    # And the persisted document reloads with the same total.
    cached = ti.read_index(tmp_path, SID)
    assert cached is not None and cached.scan.rows == 5


def test_a_cached_suffix_only_row_count_reads_back_as_the_total(tmp_path: Path):
    """Caches written before the fix carry a suffix-only ``scan.rows``; reading
    one restates the journal's total instead of serving the understated count."""
    write_rows(tmp_path, [user("c-u1", 1.0), assistant("c-a1", 1.1), user("c-u2", 2.0)])
    refreshed(tmp_path)
    path = ti.index_path(tmp_path, SID)
    raw = json.loads(path.read_text())
    raw["scan"]["rows"] = 1  # the shape an incremental refresh used to write
    path.write_text(json.dumps(raw))
    cached = ti.read_index(tmp_path, SID)
    assert cached is not None
    assert cached.scan.rows == 3


def test_the_per_row_index_records_carry_no_instance_dict() -> None:
    """A resident index holds one of these per row or per collapsed segment.

    Above 30 attributes CPython stops sharing instance-dict keys, so an unslotted
    ``CondensedSegmentSummary`` cost ~1.5 KB of dict each: nearly half of a large
    conversation's index, kept for as long as the session is open.
    """
    from local_operator.session import condensed_projection as cp

    kept = [ti.MessageDoc, ti.Checkpoint, ti.RunRecord]
    kept += [cp.CondensedRunSummary, cp.CondensedSegmentSummary, cp.ActionBucket]
    # Not kept, but one is alive per row while a whole journal is scanned.
    kept += [cp.CondenseRecord, cp.RawRunRow]
    for cls in kept:
        assert cls.__dictoffset__ == 0, f"{cls.__name__} instances carry a __dict__"


@pytest.mark.asyncio
async def test_start_refresh_offloads_large_journals_to_index_builder_subprocess(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Journals >= ``_SUBPROCESS_BUILD_MIN_BYTES`` offload to ``index_builder`` child."""
    write_rows(
        tmp_path,
        [user("sub-u1", 1.0, "x" * 600), assistant("sub-a1", 1.1, "y" * 600)],
    )
    assert journal_path(tmp_path).stat().st_size >= 1024
    monkeypatch.setattr(ti, "_SUBPROCESS_BUILD_MIN_BYTES", 1024)

    in_proc_calls = 0
    real_locked = ti._refresh_index_locked

    def spy_locked(*args, **kwargs):
        nonlocal in_proc_calls
        in_proc_calls += 1
        return real_locked(*args, **kwargs)

    monkeypatch.setattr(ti, "_refresh_index_locked", spy_locked)

    task, started = ti.start_refresh(tmp_path, SID)
    assert started is True
    loaded = await asyncio.wait_for(task, timeout=30.0)
    assert loaded is not None
    assert loaded.scan.rows == 2
    assert in_proc_calls == 0, "huge journal refresh must run in index_builder subprocess"


@pytest.mark.asyncio
async def test_start_refresh_subprocess_busy_returns_none_without_in_process_parse(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``index_builder.EXIT_BUSY`` skips in-process fallback so huge parses never hit GIL."""
    from local_operator.session import index_builder

    write_rows(
        tmp_path,
        [user("busy-u1", 1.0, "x" * 600), assistant("busy-a1", 1.1, "y" * 600)],
    )
    monkeypatch.setattr(ti, "_SUBPROCESS_BUILD_MIN_BYTES", 1024)

    async def busy_child(_root, _sid):
        return index_builder.EXIT_BUSY

    in_proc_calls = 0

    def spy_locked(*args, **kwargs):
        nonlocal in_proc_calls
        in_proc_calls += 1
        return None

    monkeypatch.setattr(ti, "_run_index_builder_subprocess", busy_child)
    monkeypatch.setattr(ti, "_refresh_index_locked", spy_locked)

    task, started = ti.start_refresh(tmp_path, SID)
    assert started is True
    assert await asyncio.wait_for(task, timeout=5.0) is None
    assert in_proc_calls == 0


@pytest.mark.asyncio
async def test_start_refresh_subprocess_cancellation_terminates_and_reaps_child(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Cancelling a subprocess refresh terminates and reaps the child without leaking it."""
    import subprocess
    import sys

    from local_operator import macos_disclaim

    write_rows(
        tmp_path,
        [user("can-u1", 1.0, "x" * 600), assistant("can-a1", 1.1, "y" * 600)],
    )
    monkeypatch.setattr(ti, "_SUBPROCESS_BUILD_MIN_BYTES", 1024)

    spawned: list[Any] = []
    off_main: list[bool] = []
    started_event = threading.Event()
    real_spawn = macos_disclaim.spawn_disclaimed

    def sleeping_spawn(argv, **kwargs):
        off_main.append(threading.current_thread() is not threading.main_thread())
        proc = real_spawn(
            [sys.executable, "-c", "import time; time.sleep(30)"],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        spawned.append(proc)
        started_event.set()
        return proc

    monkeypatch.setattr(macos_disclaim, "spawn_disclaimed", sleeping_spawn)

    task, started = ti.start_refresh(tmp_path, SID)
    assert started is True
    assert await asyncio.to_thread(started_event.wait, 5.0)
    # Wait briefly so run_detached_index_builder finishes spawn handoff and is
    # genuinely parked in the shielded exit_future wait before cancellation.
    await asyncio.sleep(0.05)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(task, timeout=5.0)
    assert off_main == [True], "spawn_disclaimed must run off MainThread"
    assert len(spawned) == 1
    assert spawned[0].returncode is not None, "cancelled builder subprocess must be reaped"
    assert spawned[0].poll() is not None
    reaper_name = f"reap-idx-{spawned[0].pid}"
    deadline = asyncio.get_running_loop().time() + 2.0
    while any(t.name == reaper_name and t.is_alive() for t in threading.enumerate()):
        assert asyncio.get_running_loop().time() < deadline
        await asyncio.sleep(0.01)


@pytest.mark.asyncio
async def test_run_index_builder_subprocess_oserror_falls_back_and_mid_spawn_cancel_reaps(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """OSError/DeadBootstrapError returns None; mid-spawn cancel reaps a real child cleanly."""
    import subprocess
    import sys

    from local_operator import macos_disclaim

    real_spawn = macos_disclaim.spawn_disclaimed

    # 1. DeadBootstrapError (OSError subclass) returns None and ran off MainThread.
    seen_off_main: list[bool] = []

    def fail_spawn(argv, **kwargs):
        seen_off_main.append(threading.current_thread() is not threading.main_thread())
        raise macos_disclaim.DeadBootstrapError("dead bootstrap")

    monkeypatch.setattr(macos_disclaim, "spawn_disclaimed", fail_spawn)
    assert await ti._run_index_builder_subprocess(tmp_path, SID) is None
    assert seen_off_main == [True]

    # 2. Cancelling while spawn_disclaimed is in flight terminates + reaps the real child.
    entered = threading.Event()
    release = threading.Event()
    spawned: list[Any] = []

    def slow_real_spawn(argv, **kwargs):
        entered.set()
        release.wait(timeout=10.0)
        proc = real_spawn(
            [sys.executable, "-c", "import time; time.sleep(30)"],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        spawned.append(proc)
        return proc

    monkeypatch.setattr(macos_disclaim, "spawn_disclaimed", slow_real_spawn)
    task = asyncio.create_task(ti._run_index_builder_subprocess(tmp_path, SID))
    try:
        assert await asyncio.to_thread(entered.wait, 5.0)
        task.cancel()
        await asyncio.sleep(0.02)
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, timeout=5.0)
    finally:
        release.set()
    assert len(spawned) == 1
    assert spawned[0].poll() is not None, "mid-spawn cancelled child must be reaped"


@pytest.mark.asyncio
async def test_start_refresh_runs_in_process_below_threshold_or_when_monkeypatched(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Small journals (< threshold) and monkeypatched ``refresh_index`` stay in-process."""
    from local_operator.session import index_read_model

    monkeypatch.setattr(index_read_model, "schedule_materialize", lambda *_a, **_kw: None)
    write_rows(
        tmp_path,
        [user("sm-u1", 1.0, "x" * 600), assistant("sm-a1", 1.1, "y" * 600)],
    )
    sub_calls = 0

    async def spy_sub(_root, _sid):
        nonlocal sub_calls
        sub_calls += 1
        return 0

    monkeypatch.setattr(ti, "_run_index_builder_subprocess", spy_sub)

    # 1. Below default 32 MiB threshold -> in-process, 0 subprocess spawns.
    task, _ = ti.start_refresh(tmp_path, SID)
    loaded = await asyncio.wait_for(task, timeout=10.0)
    assert loaded is not None and loaded.scan.rows == 2
    assert sub_calls == 0

    # 2. Above threshold BUT refresh_index is monkeypatched -> honours patch, 0 subprocesses.
    monkeypatch.setattr(ti, "_SUBPROCESS_BUILD_MIN_BYTES", 1024)
    patched_calls = 0
    real_refresh = ti.refresh_index

    def patched_refresh(root, sid):
        nonlocal patched_calls
        patched_calls += 1
        return real_refresh(root, sid)

    monkeypatch.setattr(ti, "refresh_index", patched_refresh)
    task2, _ = ti.start_refresh(tmp_path, SID)
    loaded2 = await asyncio.wait_for(task2, timeout=10.0)
    assert loaded2 is not None and patched_calls == 1 and sub_calls == 0


@pytest.mark.asyncio
async def test_hold_paint_and_hold_pick_stamp_the_interactive_open_window(tmp_path):
    """Both interactive holds stamp the process-wide window; reset clears it."""
    release = ti.hold_paint(tmp_path, SID)
    try:
        assert ti.interactive_open_recent()
        assert ti._INTERACTIVE_SESSION == SID
    finally:
        release()
    # The release stamps too: the first frame is written and the renderer's
    # follow-up reads still get the trailing quiet window.
    assert ti.interactive_open_recent()
    ti._reset_for_tests()
    assert not ti.interactive_open_recent()
    release_pick = ti.hold_pick(tmp_path, SID)
    try:
        assert ti.interactive_open_recent()
        # A pick exempts nobody: its key never names a real session.
        assert ti._INTERACTIVE_SESSION == f"pick:{SID}"
    finally:
        release_pick()
    assert ti._INTERACTIVE_WINDOW_S <= 0.5, "the window must stay short"


def test_defer_to_interactive_open_waits_out_the_window_then_proceeds():
    ti.note_interactive_open(SID)
    started = time.monotonic()
    waited = ti.defer_to_interactive_open(window_s=0.05, budget_s=1.0)
    elapsed = time.monotonic() - started
    assert waited > 0.0
    assert elapsed >= 0.045, "a recent interactive open did not defer the caller"
    assert elapsed < 0.5
    # Once the window has passed the next call is free.
    started = time.monotonic()
    assert ti.defer_to_interactive_open(window_s=0.05, budget_s=1.0) == 0.0
    assert time.monotonic() - started < 0.03


def test_defer_to_interactive_open_is_bounded_under_nonstop_activity(monkeypatch):
    """Nonstop clicking delays a background builder by at most its budget."""
    monkeypatch.setattr(ti, "_YIELD_SLICE_S", 0.005)
    stop = threading.Event()

    def clicks() -> None:
        while not stop.is_set():
            ti.note_interactive_open(SID)
            time.sleep(0.002)

    clicker = threading.Thread(target=clicks, daemon=True)
    clicker.start()
    try:
        started = time.monotonic()
        ti.defer_to_interactive_open(window_s=5.0, budget_s=0.05)
        elapsed = time.monotonic() - started
    finally:
        stop.set()
        clicker.join(timeout=1.0)
    assert elapsed >= 0.04
    assert elapsed < 0.8, "nonstop interactive activity starved a background builder"


@pytest.mark.asyncio
async def test_defer_to_interactive_open_async_exempts_the_opens_own_session():
    """The clicked conversation's own build never waits out its own window."""
    ti.note_interactive_open(SID)
    started = time.monotonic()
    await ti.defer_to_interactive_open_async(SID, window_s=5.0, budget_s=0.05)
    assert time.monotonic() - started < 0.03
    # Another conversation's cold build defers (bounded by the budget here).
    started = time.monotonic()
    await ti.defer_to_interactive_open_async(OTHER, window_s=5.0, budget_s=0.05)
    assert time.monotonic() - started >= 0.04
    # A settings pick (no exempt session) defers everyone.
    ti.note_interactive_open(None)
    started = time.monotonic()
    await ti.defer_to_interactive_open_async(SID, window_s=5.0, budget_s=0.05)
    assert time.monotonic() - started >= 0.04


def test_yield_to_any_open_pauses_behind_an_interactive_open(monkeypatch):
    """The library indexer's pause honours the interactive window too."""
    monkeypatch.setattr(ti, "_INTERACTIVE_WINDOW_S", 0.05)
    monkeypatch.setattr(ti, "_YIELD_BUDGET_S", 2.0)
    pause = ti.yield_to_any_open()
    ti.note_interactive_open(OTHER)
    started = time.monotonic()
    pause()
    elapsed = time.monotonic() - started
    assert elapsed >= 0.04, "yield_to_any_open kept the GIL during a recent open"
    assert elapsed < 0.5
    # After the window expires the pause costs nothing.
    time.sleep(0.06)
    started = time.monotonic()
    pause()
    assert time.monotonic() - started < 0.03


@pytest.mark.asyncio
async def test_hold_pick_note_activity_false_pauses_scans_without_rearming_the_window(
    tmp_path,
):
    """A settings-worker retry step keeps its scan hold but does not re-stamp."""
    ti._reset_for_tests()
    release = ti.hold_pick(tmp_path, SID, note_activity=False)
    try:
        assert not ti.interactive_open_recent()
        # The pick hold itself is still live for the scan-pause rule.
        assert ti._PAINT_HOLDS.get(ti._key(tmp_path, f"pick:{SID}"))
    finally:
        release()
    assert not ti.interactive_open_recent()
    # The default (a POST / first step) still stamps.
    release_first = ti.hold_pick(tmp_path, SID)
    try:
        assert ti.interactive_open_recent()
    finally:
        release_first()


@pytest.mark.asyncio
async def test_a_live_hold_keeps_the_interactive_window_open_past_the_trailing_stamp(
    tmp_path, monkeypatch
):
    """Deferral covers the WHOLE in-flight open, not only 0.3 s after its stamp.

    The trailing stamp expires after ``_INTERACTIVE_WINDOW_S``; while the paint
    hold that stamped it is live and younger than the staleness cap an open
    that takes 300-800 ms still reads as interactive. Deferral stays bounded
    per call by its own budget, and once the hold is released the window drains
    as before.
    """
    ti._reset_for_tests()
    monkeypatch.setattr(ti, "_INTERACTIVE_WINDOW_S", 0.02)
    monkeypatch.setattr(ti, "_YIELD_SLICE_S", 0.005)
    release = ti.hold_paint(tmp_path, SID)
    try:
        await asyncio.sleep(0.05)  # past the trailing window, below the stale cap
        assert ti.interactive_open_remaining() > 0.0
        assert ti.interactive_open_recent()
        started = time.monotonic()
        waited = ti.defer_to_interactive_open(budget_s=0.05)
        elapsed = time.monotonic() - started
        assert waited > 0.0 and elapsed >= 0.04
        assert elapsed < 0.8, "a live hold starved a background builder past its budget"
    finally:
        release()
    # The release stamps the trailing window; once that drains the window is
    # clear again (the hold is no longer live).
    await asyncio.sleep(0.05)
    assert ti.interactive_open_remaining() == 0.0
    assert not ti.interactive_open_recent()
    assert ti.defer_to_interactive_open(budget_s=1.0) == 0.0
    ti._reset_for_tests()


@pytest.mark.asyncio
@pytest.mark.parametrize("lease_last", [True, False])
async def test_a_bare_lease_sharing_a_paint_hold_key_leaves_no_stale_activity(
    tmp_path, monkeypatch, lease_last
):
    """A lease hold (``note_activity=False``) sharing the session key with a
    paint hold must not leave the paint's take stamp on record after the last
    release: a later bare lease take would then read as a live interactive
    hold for up to ``_YIELD_HOLD_STALE_S``.
    """
    ti._reset_for_tests()
    monkeypatch.setattr(ti, "_INTERACTIVE_WINDOW_S", 0.02)
    release_paint = ti.hold_paint(tmp_path, SID)
    release_lease = ti.hold_paint(tmp_path, SID, note_activity=False)
    assert ti.interactive_open_recent(), "the paint hold must stamp the window"
    if lease_last:
        release_paint()
        release_lease()
    else:
        release_lease()
        release_paint()
    await asyncio.sleep(0.05)  # drain any trailing window
    release_second = ti.hold_paint(tmp_path, SID, note_activity=False)
    try:
        assert ti.interactive_open_remaining() == 0.0
        assert (
            not ti.interactive_open_recent()
        ), "a new bare lease hold re-armed the previous paint hold's stamp"
    finally:
        release_second()
    ti._reset_for_tests()


@pytest.mark.asyncio
async def test_a_stale_hold_is_not_interactive_activity(tmp_path, monkeypatch):
    """A hold older than the staleness cap stops deferring background work too.

    The interactive window reads as clear while its hold is stale (the same
    rule ``_young_hold_besides`` applies), and releasing a hold that had gone
    stale does not open a fresh window either.
    """
    release = ti.hold_paint(tmp_path, SID)
    try:
        assert ti.interactive_open_recent()
        ti._PAINT_HOLD_SINCE[ti._key(tmp_path, SID)] -= ti._YIELD_HOLD_STALE_S + 1
        assert not ti.interactive_open_recent()
        assert ti.defer_to_interactive_open(budget_s=1.0) == 0.0
        started = time.monotonic()
        ti.yield_to_any_open()()
        assert time.monotonic() - started < 0.05
        started = time.monotonic()
        assert await ti.defer_to_interactive_open_async(SID) == 0.0
        assert time.monotonic() - started < 0.05
    finally:
        release()
    assert not ti.interactive_open_recent(), "a stale hold's release opened a fresh window"
