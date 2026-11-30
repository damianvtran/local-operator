"""Scroll-back REACH on the relay's history route.

WHY THESE EXIST
---------------
The phone pages history out of the durable fold's render, and that render begins
at the newest compaction's ``first_kept_entry_id`` — so everything a compaction
dropped was unreachable from the phone while the desktop's own history route
(``read_transcript_page`` over the journal) had always served it. Measured on
the S6 first-paint fixture before the fix, on the real relay: the seed's oldest
row sat at journal line 2706 of 3,348, one ``/history?before=`` page answered
that row's single neighbour, ``has_more`` went false, and the walk stopped —
639 of 3,348 journal lines reachable, and the conversation's opening turns
simply absent from the phone.

The property these tests pin is REACH, not speed: every row a fold of the whole
journal would paint has to be reachable by paging, exactly once, in order. The
fixtures are small on purpose — the defect is structural, and a small transcript
makes the expected row list readable.

Deliberately NOT a fixture-replay test: the shapes that broke it are ordinary
(messages before a compaction, a compaction chain, a message whose rows outnumber
a page), so they are built here with the core's own writer.
"""

from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
from typing import Any

import pytest
from starlette.testclient import TestClient

from local_operator.harness.types import AgentMessage, Message, TextContent, ToolCall
from local_operator.mobile.daemon import (
    MobileDaemon,
    _durable_projection,
    _history_page,
    build_app,
)

# Only PRE-existing names are imported at module scope, from the fold and the
# transcript: the tests that exercise the fix reach it through the ROUTE, so on
# a tree without it they fail on their own assertions rather than at import time.
from local_operator.mobile.durable import (
    DurableFoldCache,
    _apply_prune_to,
    _attachments,
    _fold,
)

# The projection's own cap (``_cap_tail``): the seed window is only capped once the
# render passes it, and the client's cursor rule turns on being AT it.
from local_operator.mobile.types import PROJECTION_TRANSCRIPT_LIMIT
from local_operator.session.transcript import (
    ENTRY_COMPACTION,
    ENTRY_MESSAGE,
    Transcript,
    TranscriptEntry,
    _compaction_marker,
    _entry_to_message,
)

SESSION_ID = "reach-session"
#: Small enough that a tool-heavy message's rows straddle a page cut (the
#: stranded-sibling case), large enough to hold several turns.
PAGE = 4


def _build(
    config: Path,
    *,
    early_turns: int = 6,
    kept_turns: int = 3,
    earlier_kept_turns: int = 1,
    mid_heavy_calls: int = 5,
    tool_calls: int = 6,
    launch_row: bool = False,
    secret_prune: bool = False,
    textless_calls: int = 0,
    colon_call: bool = False,
) -> dict[str, Any]:
    """A journal with TWO compactions, a tool-heavy message, and a prune.

    Journal order, oldest first: [early turns] [c1] [earlier-kept turns] [c2]
    [tool-heavy message] [kept turns] [prune of an early answer]. So the newest
    compaction's window holds only the last two groups, and everything before it
    is what the phone has to be able to reach.
    """
    directory = config / "sessions" / SESSION_ID
    directory.mkdir(parents=True)
    transcript = Transcript(directory)
    ids: dict[str, str] = {}

    async def run() -> None:
        if secret_prune:
            # EARLY, because the leak this pins is an OLD row whose prune marker
            # sits ABOVE it: the page that serves the row comes from the journal,
            # and a fold that read only a suffix has no prune for it.
            call = ToolCall(id="secret-call", name="bash", arguments={"command": "cat credentials"})
            await transcript.append_message(
                Message(
                    role="assistant",
                    content=[TextContent(text="")],
                    tool_calls=[call],
                    stop_reason="toolUse",
                    id="secret-call-row",
                )
            )
            await transcript.append_message(
                Message(
                    role="tool",
                    content=[TextContent(text="SECRET-OUTPUT")],
                    tool_call_id=call.id,
                    tool_name="bash",
                    id="secret-result",
                )
            )
            await transcript.append_prune("secret-result", "[pruned]")
            ids["secret_row"] = "secret-call-row"
            ids["secret_result"] = "secret-result"

        for i in range(early_turns):
            user = Message.user(f"early user {i}", id=f"early-u{i}")
            answer = Message.assistant(f"early answer {i}", id=f"early-a{i}")
            await transcript.append_message(user)
            await transcript.append_message(answer)
            ids[f"early_u{i}"] = user.id
            ids[f"early_a{i}"] = answer.id
            if launch_row and i == 0:
                # ``harness/subagent.py`` mints colon-bearing ids, and 13 of the
                # 60 largest journals on this host name one as their newest
                # ``first_kept_entry_id``. It sits BELOW the newest compaction's
                # cut, so a cursor naming it needs the JOURNAL (and the id
                # narrowing) rather than the render — the half of the defect the
                # render-side path hides.
                launch = Message.user("launch the reviewer", id="subagent-launch:job-7f3")
                await transcript.append_message(launch)
                await transcript.append_message(
                    Message.assistant("launched", id="subagent-launch:job-7f3:answer")
                )
                ids["launch"] = launch.id

        if textless_calls:
            # A TEXT-LESS multi-call message paints NO row of its own — only
            # ``<id>:<call id>`` per call — so its own id is never among the row
            # ids, and a page cut that grouped rows by row ids alone split the
            # siblings (review round 2, R2-1). Each of the 12 largest real
            # journals here carries 25-572 of these.
            await transcript.append_message(
                Message(
                    role="assistant",
                    content=[],
                    tool_calls=[
                        ToolCall(id=f"toolonly-call-{i}", name="bash", arguments={})
                        for i in range(textless_calls)
                    ],
                    stop_reason="toolUse",
                    id="toolonly",
                )
            )
            for i in range(textless_calls):
                await transcript.append_message(
                    Message(
                        role="tool",
                        content=[TextContent(text=f"toolonly output {i}")],
                        tool_call_id=f"toolonly-call-{i}",
                        tool_name="bash",
                        id=f"toolonly-res-{i}",
                    )
                )
            ids["toolonly"] = "toolonly"

        if colon_call:
            # Real providers mint call ids with a colon of their own
            # (``call_00_x7:06c08d4847`` in journal 439818272d84), so the ROW id
            # carries two — and one narrowing step cannot name the message
            # (review round 2, R2-2).
            call = ToolCall(id="call_00_x7:06c08d4847", name="bash", arguments={"i": "true"})
            await transcript.append_message(
                Message(
                    role="assistant",
                    content=[TextContent(text="colon call")],
                    tool_calls=[call],
                    stop_reason="toolUse",
                    id="coloncall",
                )
            )
            await transcript.append_message(
                Message(
                    role="tool",
                    content=[TextContent(text="ok")],
                    tool_call_id=call.id,
                    tool_name="bash",
                    id="coloncall-res",
                )
            )
            ids["colon_call_row"] = "coloncall:call_00_x7:06c08d4847"

        await transcript.append_compaction("summary of the early turns", "mid-u0", 1000)

        # A MULTI-ROW GROUP BEHIND THE BOUNDARY, which is what a page cut can
        # land inside (see the strand test): the rows of this one message are
        # the only ones in the archive that outnumber a one-row group.
        await transcript.append_message(
            Message(
                role="assistant",
                content=[TextContent(text="running the mid checks")],
                tool_calls=[
                    ToolCall(id=f"mid-call-{i}", name="bash", arguments={"command": "pytest -q"})
                    for i in range(mid_heavy_calls)
                ],
                stop_reason="toolUse",
                id="mid-heavy",
            )
        )
        for i in range(mid_heavy_calls):
            await transcript.append_message(
                Message(
                    role="tool",
                    content=[TextContent(text=f"mid output {i}")],
                    tool_call_id=f"mid-call-{i}",
                    tool_name="bash",
                    id=f"mid-res-{i}",
                )
            )

        for i in range(earlier_kept_turns):
            user = Message.user(f"mid user {i}", id=f"mid-u{i}")
            answer = Message.assistant(f"mid answer {i}", id=f"mid-a{i}")
            await transcript.append_message(user)
            await transcript.append_message(answer)
            ids[f"mid_u{i}"] = user.id
            ids[f"mid_a{i}"] = answer.id

        await transcript.append_compaction("summary of the middle turns", "tool-heavy", 2000)

        # ONE message, MANY rows: the fold paints the assistant row plus one row
        # per tool call, so a page cut inside this group is a real cut.
        await transcript.append_message(
            Message(
                role="assistant",
                content=[TextContent(text="running the checks")],
                tool_calls=[
                    ToolCall(id=f"call-{i}", name="bash", arguments={"command": "pytest -q"})
                    for i in range(tool_calls)
                ],
                stop_reason="toolUse",
                id="tool-heavy",
            )
        )
        for i in range(tool_calls):
            await transcript.append_message(
                Message(
                    role="tool",
                    content=[TextContent(text=f"output {i}")],
                    tool_call_id=f"call-{i}",
                    tool_name="bash",
                    id=f"res-{i}",
                )
            )

        for i in range(kept_turns):
            user = Message.user(f"kept user {i}", id=f"kept-u{i}")
            answer = Message.assistant(f"kept answer {i}", id=f"kept-a{i}")
            await transcript.append_message(user)
            await transcript.append_message(answer)
            ids[f"kept_u{i}"] = user.id
            ids[f"kept_a{i}"] = answer.id

        await transcript.append_prune("early-a0", "[pruned: superseded]")

    asyncio.run(run())
    # Release the writer lock now rather than at finalisation: a test that then
    # compresses this journal would otherwise be refused as "session in use"
    # whenever the GC has not yet run ``__del__``.
    transcript.close()
    return ids


def _journal_rows(directory: Path) -> list[Any]:
    """Rows a fold of the WHOLE journal paints, in journal order.

    The ground truth for reach: the messages, plus the in-band compaction marker
    each compaction entry renders as (the same helper the live prefix uses).
    """
    messages: list[AgentMessage] = []
    prunes: dict[str, str] = {}
    entries = [
        entry
        for entry in (
            TranscriptEntry.from_json(line)
            for line in (directory / "transcript.jsonl").read_text().splitlines()
            if line.strip()
        )
        if entry is not None
    ]
    for entry in entries:
        if entry.type == "prune" and entry.payload.get("target"):
            prunes[str(entry.payload["target"])] = str(entry.payload.get("notice", ""))
    for entry in entries:
        if entry.type == ENTRY_COMPACTION:
            messages.append(_compaction_marker(entry))
            continue
        if entry.type != ENTRY_MESSAGE:
            continue
        message = _entry_to_message(entry, _attachments())
        if message is None:
            continue
        if entry.id in prunes and isinstance(message, Message):
            _apply_prune_to(message, prunes[entry.id])
        messages.append(message)
    return _fold(messages)


def _journal_entries(directory: Path) -> list[TranscriptEntry]:
    """Every entry in a session's journal, as the reader would parse it."""
    return [
        entry
        for entry in (
            TranscriptEntry.from_json(line)
            for line in (directory / "transcript.jsonl").read_text().splitlines()
            if line.strip()
        )
        if entry is not None
    ]


def _walk(config: Path, monkeypatch: pytest.MonkeyPatch, *, page: int = PAGE) -> dict[str, Any]:
    """Drive the route the way the web client does, from the seed's oldest row."""
    monkeypatch.setattr("local_operator.paths.config_dir", lambda: config)
    projection = _durable_projection(SESSION_ID)
    assert projection is not None
    seed_ids = [row.id for row in projection.transcript]

    pages: list[list[str]] = []
    page_rows: list[Any] = []
    # THE CLIENT'S OWN FIRST CURSOR. A projection at its cap pins the
    # conversation's opening user row ahead of a disjoint tail, and that pinned
    # row is not the tail's chronological neighbour — the web client pages from
    # the row after it (``transcript.tsx``). It reads that from the wire's
    # ``transcript_head_pinned``, not from length, so neither does this: a
    # compacted render at its cap is NOT pinned (PR #4521 R1-1), and an unpinned
    # tail that happens to open on a user row must page from that row itself.
    cursor = seed_ids[1] if projection.transcript_head_pinned and seed_ids[1:] else seed_ids[0]
    seen_more = True
    for _ in range(60):
        entries, has_more = _history_page(SESSION_ID, cursor, page)
        seen_more = has_more
        if not entries:
            break
        pages.append([row.id for row in entries])
        page_rows.extend(entries)
        cursor = entries[0].id
        if not has_more:
            break
    return {
        "seed_ids": seed_ids,
        "pages": pages,
        "page_rows": page_rows,
        "exhausted": not seen_more,
        "directory": config / "sessions" / SESSION_ID,
    }


def _observed(walk: dict[str, Any]) -> list[str]:
    """The reader's merged list, oldest first, de-duplicated by id.

    The web client PREPENDS each page above the next-newer one and keeps the
    older row on an id collision (``transcript.tsx``'s merge), so a page that
    overlaps the render's head costs a duplicate, never a hole.
    """
    ordered: list[str] = list(walk["seed_ids"])
    for page in walk["pages"]:
        ordered = page + [row for row in ordered if row not in set(page)]
    return ordered


def test_pages_reach_the_rows_behind_the_newest_compaction(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The defect: a phone reader stopped at the last compaction.

    Before the fix the first page answered one row and ``has_more`` went false,
    so nothing below the newest ``first_kept_entry_id`` was reachable.
    """
    config = tmp_path / "config"
    ids = _build(config)
    walk = _walk(config, monkeypatch)
    observed = set(_observed(walk))
    for name in ("early_u0", "early_a0", "mid_u0", "mid_a0"):
        assert ids[name] in observed, f"{name} is unreachable from the phone"
    assert "mid-heavy" in observed, "the message behind the boundary is unreachable"
    assert "mid-heavy:mid-call-4" in observed, "its last tool row is unreachable"
    assert len(walk["pages"]) > 1, "one page cannot hold this journal's rows"


def test_paging_recovers_every_folded_row_exactly_once_in_order(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Reach as a property, not a spot check: nothing missing, nothing twice.

    The reader's merged list (seed + prepended pages, de-duplicated) has to BE
    the whole-journal fold — same rows, same order — because a row a fold would
    paint and the route cannot reach is a conversation the phone cannot show.
    """
    config = tmp_path / "config"
    _build(config)
    walk = _walk(config, monkeypatch)
    rows = _journal_rows(walk["directory"])
    expected = [row.id for row in rows]
    observed = _observed(walk)

    # The render's compaction marker stands in for the newest compaction's row,
    # which the fold of the whole journal also paints — so the lists line up
    # including markers, and a MISSING row is a hole the reader could not pass.
    assert [row for row in expected if row not in set(observed)] == []
    assert observed[: len(expected)] == expected
    assert len(observed) == len(set(observed)), "a page re-served a row the reader held"


def test_a_page_cut_does_not_strand_a_tool_rows_older_siblings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A cut inside a row GROUP must not lose the group's older rows.

    The web client pages with the id of the oldest row it holds, and the journal
    reader's cursor is the MESSAGE that row belongs to. So a page that starts
    mid-group — at, say, a tool row — makes the next page start strictly below
    the message, and the rows above that tool row are never asked for again
    (measured on the S6 fixture: 2 of 1,813 rows were unreachable exactly this
    way, before the cut was moved onto group boundaries).
    """
    config = tmp_path / "config"
    _build(config, tool_calls=6)
    walk = _walk(config, monkeypatch)
    observed = _observed(walk)
    heavy = [row for row in observed if row.startswith("tool-heavy")]
    assert heavy, "the tool-heavy message's group is not reachable at all"
    # The assistant row leads its group; every call row follows it.
    assert heavy[0] == "tool-heavy"
    assert sorted(heavy) == sorted(["tool-heavy"] + [f"tool-heavy:call-{i}" for i in range(6)])


def test_a_session_without_a_compaction_still_terminates(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """No compaction means no archive: the walk ends at the journal's first row.

    A second read path that never returns false on ``has_more`` would leave the
    client paging for ever; this pins the honest end of history.
    """
    config = tmp_path / "config"
    directory = config / "sessions" / "plain-session"
    directory.mkdir(parents=True)
    transcript = Transcript(directory)
    for i in range(3):
        asyncio.run(transcript.append_message(Message.user(f"user {i}", id=f"u{i}")))
        asyncio.run(transcript.append_message(Message.assistant(f"answer {i}", id=f"a{i}")))
    monkeypatch.setattr("local_operator.paths.config_dir", lambda: config)

    pages = 0
    cursor = "a2"
    while pages < 20:
        entries, has_more = _history_page("plain-session", cursor, 2)
        pages += 1
        if not entries:
            assert not has_more
            break
        cursor = entries[0].id
        if not has_more:
            break
    assert pages < 20, "the walk never reported the end of history"
    assert cursor == "u0", "the walk did not reach the journal's own first row"


def test_an_unknown_cursor_ends_the_walk_without_serving_the_tail(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A pruned anchor is end-of-history, not a licence to re-serve the tail.

    The journal reader reports an unlocatable ``before_id`` as the current tail
    with ``reconciled=True``; passing that through would duplicate the reader's
    live window and leave the client looping on rows it already holds.
    """
    config = tmp_path / "config"
    _build(config)
    monkeypatch.setattr("local_operator.paths.config_dir", lambda: config)
    assert _history_page(SESSION_ID, "no-such-row-anywhere", 10) == ([], False)
    assert _history_page(SESSION_ID, "early-u0:call-not-a-real-call", 10) == ([], False)


def test_the_render_starts_at_the_newest_compactions_kept_window(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The boundary the archive pages from names the journal's own kept row.

    Behavioural rather than an attribute assertion (review round 1, F7): a
    boundary is only useful if it names a row the JOURNAL has — a stale or
    synthesised id makes the reader reconcile, and the walk stops there — and if
    the rows below it are reachable, which is the whole reason it exists.
    """
    config = tmp_path / "config"
    ids = _build(config)
    monkeypatch.setattr("local_operator.paths.config_dir", lambda: config)
    directory = config / "sessions" / SESSION_ID

    state = DurableFoldCache().load(directory)
    journal = _journal_entries(directory)
    assert state.keep_start_id in {entry.id for entry in journal}
    newest = [entry for entry in journal if entry.type == ENTRY_COMPACTION][-1]
    assert state.keep_start_id == newest.payload["first_kept_entry_id"]

    # The render opens with the compaction row; paging from it crosses the
    # boundary into the rows that compaction dropped.
    page, has_more = _history_page(SESSION_ID, state.render[0].id, 10)
    served = {row.id for row in page}
    assert ids["mid_u0"] in served, "the compaction row is not a usable cursor"
    assert has_more is True


def test_the_compaction_marker_carries_the_journal_id_other_surfaces_use(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """One row, one id — and the id the phone pages with.

    The marker was built locally and left id-less, so pydantic minted a uuid:
    a NEW one on every fold. The web client pages with its oldest row's id, so
    for any session whose render is short enough to start at the marker, the
    cursor it sent named nothing — and the walk stopped there. The transcript
    module's own ``_compaction_marker`` stamps ``id=entry.id``; the phone now
    uses it.
    """
    config = tmp_path / "config"
    _build(config)
    monkeypatch.setattr("local_operator.paths.config_dir", lambda: config)

    directory = config / "sessions" / SESSION_ID
    state = DurableFoldCache().load(directory)
    assert state.render[0].kind == "notice"
    compaction_ids = {
        entry.id for entry in _journal_entries(directory) if entry.type == ENTRY_COMPACTION
    }
    assert state.render[0].id in compaction_ids
    # And a fresh fold of the same history agrees: the id is a property of the
    # journal row, not of the fold that happened to build it.
    rebuilt = _fold(state.history)
    assert rebuilt[0].id == state.render[0].id


def test_the_paged_rows_serialize_through_the_routes_own_serializer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The payload shape is unchanged: the archive's rows are wire rows.

    ``_transcript_entry_json`` is what the history route writes for every row,
    so a row that cannot pass through it is a row the phone would never
    receive. Paged through the ROUTE and serialized with the route's own
    function — the two ends of the same wire.
    """
    config = tmp_path / "config"
    _build(config)
    from local_operator.mobile.daemon import _transcript_entry_json

    directory = config / "sessions" / SESSION_ID
    monkeypatch.setattr("local_operator.paths.config_dir", lambda: config)
    state = DurableFoldCache().load(directory)
    page, has_more = _history_page(SESSION_ID, state.keep_start_id, 12)
    assert has_more is True
    # The page is the row above the boundary plus rows from behind it, and the
    # cut lands on a row-group boundary (see the group test), so the length is
    # bounded by the limit rather than equal to it.
    assert 9 <= len(page) <= 12
    assert any(row.id.startswith("early-") for row in page)
    for row in page:
        payload = _transcript_entry_json(row)
        assert payload["id"] == row.id
        assert payload["kind"] == row.kind
        json.dumps(payload)


# ---------------------------------------------------------------------------
# The seam the fixtures could not see
# ---------------------------------------------------------------------------


def _build_preserved(config: Path, *, turns: int = 5) -> dict[str, Any]:
    """A session compacted by the CORE'S OWN helpers, preserved turns included.

    Built with ``extract_preserved_user_turns`` + ``cap_preserved_user_turns``
    over the block the cut summarises — the two helpers the runtime's compaction
    pass calls — so the payload the fold reads is the payload a real journal
    carries. A hand-written payload would pin this file's idea of the shape
    instead of the runtime's, which is how the first version of this lane's
    parity walk passed while real sessions cycled: every fixture compacted with
    ``{"summary", "first_kept_entry_id", "tokens_before"}`` and none carried
    preserved turns, which 60 of the 60 largest journals on this host do.
    """
    from local_operator.compaction.cutpoint import (
        cap_preserved_user_turns,
        extract_preserved_user_turns,
    )

    directory = config / "sessions" / SESSION_ID
    directory.mkdir(parents=True)
    transcript = Transcript(directory)
    summarised: list[Any] = []

    async def run() -> None:
        for i in range(turns):
            user = Message.user(f"summarised user {i}", id=f"kept-out-u{i}")
            answer = Message.assistant(f"summarised answer {i}", id=f"kept-out-a{i}")
            await transcript.append_message(user)
            await transcript.append_message(answer)
            summarised.extend([user, answer])
        cut = Message.user("the kept window opens here", id="kept-u0")
        await transcript.append_message(cut)
        genuine = {str(m.id) for m in summarised if m.role == "user"}
        preserved = [dict(t) for t in extract_preserved_user_turns(list(summarised), genuine)]
        capped = cap_preserved_user_turns(preserved, cap=40_000)
        await transcript.append_compaction(
            "summary of the summarised turns",
            cut.id,
            180_000,
            # ``cap_preserved_user_turns`` answers Mappings; the writer's payload
            # wants plain ``{id, text}`` pairs, which is the shape the pass
            # itself hands over (``Session._run_compaction``).
            preserved_user_turns=[
                {"id": str(turn["id"]), "text": str(turn["text"])} for turn in capped.turns
            ],
            preserved_turns_cap=40_000,
        )
        for i in range(3):
            await transcript.append_message(Message.user(f"kept user {i}", id=f"kept-u{i + 1}"))
            await transcript.append_message(Message.assistant(f"kept answer {i}", id=f"kept-a{i}"))

    asyncio.run(run())
    return {"preserved_user_ids": [f"kept-out-u{i}" for i in range(turns)], "directory": directory}


def test_preserved_turns_are_served_once_at_their_journal_position(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The shape that can serve one row twice — and did, on every real journal.

    The render re-injects the newest compaction's preserved turns at its head
    UNDER THEIR ORIGINAL ROW IDS while the journal still holds those rows below
    the cut. A cursor that lands on one of them therefore answered a page around
    the render's head plus a refill from the compaction boundary: ``has_more``
    stayed true, the cursors cycled, and the phone held 117,020 mounted rows for
    408 distinct ids (synthetic: 4,920 rows for 351).
    """
    config = tmp_path / "config"
    built = _build_preserved(config)
    walk = _walk(config, monkeypatch)
    observed = _observed(walk)

    assert len(observed) == len(set(observed)), "a row was served twice"
    expected = [row.id for row in _journal_rows(walk["directory"])]
    assert [row for row in expected if row not in set(observed)] == [], "a row is unreachable"
    for row_id in built["preserved_user_ids"]:
        assert observed.count(row_id) == 1, f"{row_id} was served {observed.count(row_id)} times"
        assert observed.index(row_id) == expected.index(
            row_id
        ), f"{row_id} was served out of journal order"


def test_a_walk_over_preserved_turns_terminates(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Termination as a bound on REQUESTS, not just a ``has_more`` at the end.

    The cycle this pins was not slow: it was unbounded requests, each one
    re-serving pages the reader already held, which no row-count assertion can
    see (the client de-dupes) and which a real phone showed as a page that never
    stopped fetching.
    """
    config = tmp_path / "config"
    _build_preserved(config, turns=8)
    walk = _walk(config, monkeypatch)
    rows = len(_journal_rows(walk["directory"]))
    assert walk["exhausted"], "the walk never reported the end of history"
    assert (
        len(walk["pages"]) <= rows // PAGE + 2
    ), f"{len(walk['pages'])} requests for {rows} rows: the cursors are cycling"


def test_a_colon_bearing_entry_id_is_a_usable_cursor(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``subagent-launch:<job>`` is a journal id, and 13 of 60 real journals name one.

    Narrowing the cursor on the FIRST colon turned it into ``subagent-launch``,
    which resolves nowhere: the reader reconciled, the walk ended, and every row
    below became unreachable — the defect this lane exists to fix, reintroduced
    by an assumption about id shape (reproduced on a real 14 MB journal: 1
    request, ``has_more: false``, lines 0-4,648 unreachable).
    """
    config = tmp_path / "config"
    _build(config, launch_row=True)
    walk = _walk(config, monkeypatch)
    observed = set(_observed(walk))
    assert "subagent-launch:job-7f3" in observed, "the launch row is unreachable"
    assert "early-u0" in observed, "the walk stopped at the colon id"
    assert "mid-heavy" in observed

    monkeypatch.setattr("local_operator.paths.config_dir", lambda: config)
    # The discriminating call: this cursor names a row BEHIND the cut, so only
    # the journal can answer it — and the base answers `([], False)`, because
    # narrowing on the first colon asked for ``subagent-launch``.
    page, _ = _history_page(SESSION_ID, "subagent-launch:job-7f3", 10)
    served = [row.id for row in page]
    assert served, "a cursor naming a colon-bearing entry served nothing"
    assert "early-u0" in served and "early-a0" in served


def test_a_reasoning_rows_id_pages_from_the_message_it_belongs_to(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An ``rz-`` cursor is not a journal row; the message below it is.

    The live fold mints ``rz-<message id>`` for a reasoning row and reasoning is
    never written to the journal, so a phone whose oldest held row is a
    reasoning row asks for a page no journal row can match — and the route's own
    contract answers a miss as END of history, which strands every row above
    it. That is the shape that reaches a reader as "the middle is missing, the
    jump goes to the very start": the first page is the only one that can fill
    the gap under a pinned opener.

    Resolving the prefix to the message is exact: the message sits one row
    below the reasoning row the caller holds, so its page is precisely the rows
    the caller lacks, and its de-dup discards the overlap.
    """
    config = tmp_path / "config"
    _build(config)
    monkeypatch.setattr("local_operator.paths.config_dir", lambda: config)

    page, _ = _history_page(SESSION_ID, "rz-early-a2", 10)
    served = [row.id for row in page]
    assert served, "an rz- cursor served nothing, so the walk ended at the gap"
    assert "early-u2" in served and "early-a1" in served


def test_a_call_split_across_a_read_boundary_still_settles(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A paged tool row must paint what the whole-journal fold paints.

    Each read is folded on its own, and ``fold_messages_to_entries`` pairs a call
    with its result by looking the call up in what it already walked — so a call
    whose result sits in the NEXT (newer) read is left ``interrupted``, a lie
    about a call that returned. Measured on the fixtures: 2 tool rows per walk
    came out ``done -> interrupted``. The read bound is squeezed here so the
    split is deterministic rather than a function of the fixture's size.
    """
    from local_operator.mobile import durable as durable_module

    config = tmp_path / "config"
    _build(config, tool_calls=6)
    monkeypatch.setattr(durable_module, "_ARCHIVE_READ_LIMIT", 3)
    walk = _walk(config, monkeypatch)

    whole = {
        row.id: row.tool_state for row in _journal_rows(walk["directory"]) if row.kind == "tool"
    }
    paged = {row.id: row.tool_state for row in walk["page_rows"] if row.kind == "tool"}
    assert paged, "no tool rows were paged at all"
    mismatches = {
        row_id: (whole[row_id], state)
        for row_id, state in paged.items()
        if whole.get(row_id) != state
    }
    assert mismatches == {}, f"paged rows disagree with the whole-journal fold: {mismatches}"


def test_a_prune_above_the_fold_window_still_blanks_the_row(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A suffix fold's prune map covers its window; the archive must not leak.

    ``DurableFoldState.prunes`` is complete only when the fold read the journal
    from its first row. Lane T3's bounded read does not, and a prune marker sits
    ABOVE the row it blanks — so a page served from the fold's map alone hands
    the phone the tool output the live fold had hidden (measured on the merged
    tree: a result pruned more than 1 MiB above the window came back verbatim).
    """
    from local_operator.mobile.durable import journal_rows_older_than

    config = tmp_path / "config"
    _build(config, secret_prune=True)
    directory = config / "sessions" / SESSION_ID
    monkeypatch.setattr("local_operator.paths.config_dir", lambda: config)

    # The CONTROL: the whole-journal fold's own map redacts it.
    state = DurableFoldCache().load(directory)
    with_map = journal_rows_older_than(directory, state.prunes, before_id="tool-heavy", limit=200)
    assert with_map is not None
    assert "SECRET-OUTPUT" not in json.dumps(_jsonable(with_map[0]))

    # THE CASE: a fold that read a suffix has no map for these rows, so the
    # reader rebuilds it from the journal before serving anything.
    rebuilt = journal_rows_older_than(
        directory, {}, before_id="tool-heavy", limit=200, prunes_complete=False
    )
    assert rebuilt is not None
    assert "SECRET-OUTPUT" not in json.dumps(
        _jsonable(rebuilt[0])
    ), "a pruned tool output paged back unredacted"
    assert "[pruned]" in json.dumps(_jsonable(rebuilt[0]))
    # The row the prune targets really is in this page: without it the assertions
    # above would pass for the wrong reason. The row's id is the CALL's row
    # (``<message id>:<call id>``), which is the row a reader scrolls past.
    leaked = [row for row in rebuilt[0] if str(row.id).startswith("secret-call-row")]
    assert leaked, "the pruned row is not in this page at all"
    assert any(row.tool_call_id == "secret-call" for row in leaked)


def _jsonable(rows: list[Any]) -> list[dict[str, Any]]:
    """Rows as the route serializes them (``to_json``), for content assertions."""
    return [row.to_json() for row in rows]


def test_a_suffix_fold_keeps_its_boundary_at_the_kept_window(
    tmp_path: Path,
) -> None:
    """``at_bof`` decides whether index 0 means "the journal starts here".

    A compaction's entry is written AFTER the rows it keeps, so a bounded suffix
    read that begins exactly at ``first_kept`` still holds that compaction — and
    the kept row is then the suffix's FIRST entry. Reading that index as "the
    journal's first row" answers ``keep_start_id=None`` and switches the archive
    off for a conversation whose older rows are all still on disk (reproduced on
    the merged tree: the span from ``first_kept`` to EOF at 1 MiB - 4 and - 1
    bytes gave ``None``, at +1 and +3 bytes the kept row).
    """
    from local_operator.mobile.durable import _replay

    config = tmp_path / "config"
    _build_preserved(config)
    directory = config / "sessions" / SESSION_ID
    entries = _journal_entries(directory)
    kept_at = next(i for i, entry in enumerate(entries) if entry.id == "kept-u0")
    suffix = entries[kept_at:]
    assert suffix[0].id == "kept-u0"
    assert any(
        entry.type == ENTRY_COMPACTION for entry in suffix
    ), "the compaction must be inside the suffix for this to be the seam"

    _, boundary_at_bof = _replay(suffix, at_bof=True)
    assert boundary_at_bof is None, "an index-0 boundary is the journal's own start"

    _, boundary_suffix = _replay(suffix, at_bof=False)
    assert (
        boundary_suffix == "kept-u0"
    ), "a suffix read starting at the kept window must still open the archive"
    _, boundary_whole = _replay(entries, at_bof=True)
    assert boundary_whole == "kept-u0"


def test_a_compaction_without_a_kept_row_serves_its_marker_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``first_kept_entry_id=None``: the marker is a journal row, served once.

    Its boundary becomes the row after the compaction, so an archive that also
    emits the compaction row delivers it twice — the same seam as the preserved
    turns, with the id supplied by the fold instead of by a payload.
    """
    config = tmp_path / "config"
    directory = config / "sessions" / SESSION_ID
    directory.mkdir(parents=True)
    transcript = Transcript(directory)

    async def run() -> None:
        for i in range(4):
            await transcript.append_message(Message.user(f"user {i}", id=f"u{i}"))
            await transcript.append_message(Message.assistant(f"answer {i}", id=f"a{i}"))
        # NO ``first_kept_entry_id`` KEY AT ALL, which is the payload a
        # pre-field revision leaves behind: the writer's own signature requires
        # the id, so the row is journalled through the primitive that writes
        # every entry. The fold reads the key with ``.get`` and treats a missing
        # one as "the window opens after the compaction".
        await transcript._append(
            ENTRY_COMPACTION, {"summary": "summary with no kept row", "tokens_before": 1000}
        )
        for i in range(4, 8):
            await transcript.append_message(Message.user(f"user {i}", id=f"u{i}"))
            await transcript.append_message(Message.assistant(f"answer {i}", id=f"a{i}"))

    asyncio.run(run())
    monkeypatch.setattr("local_operator.paths.config_dir", lambda: config)
    compaction_ids = {
        entry.id for entry in _journal_entries(directory) if entry.type == ENTRY_COMPACTION
    }
    assert len(compaction_ids) == 1

    walk = _walk(config, monkeypatch)
    observed = _observed(walk)
    marker_id = next(iter(compaction_ids))
    assert (
        observed.count(marker_id) == 1
    ), f"the compaction marker was served {observed.count(marker_id)} times"


def test_a_textless_multi_call_message_is_not_split_by_a_page_cut(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A cut must not land BETWEEN an assistant message's call rows.

    That message paints no row of its own, so its id is only ever a JOURNAL entry
    id. Resolving groups against the page's row ids alone therefore made every
    sibling its own group, the cut landed inside the message, and the cursor it
    handed over named the message — which serves only rows OLDER than it, leaving
    the first siblings unreachable for good. Reproduced by review round 2 at page
    sizes 2, 3 and 4 (two rows lost) and on a real 3,548-row journal at a 20-row
    page (three rows lost); 25-572 such messages sit in each of the 12 largest
    journals on this host.
    """
    config = tmp_path / "config"
    _build(config, textless_calls=3)
    for page in (2, 3, 4):
        walk = _walk(config, monkeypatch, page=page)
        observed = _observed(walk)
        expected = [row.id for row in _journal_rows(walk["directory"])]
        missing = [row_id for row_id in expected if row_id not in set(observed)]
        assert missing == [], f"page {page} stranded {missing}"
        assert len(observed) == len(set(observed)), f"page {page} served a row twice"


def test_a_cursor_on_a_colon_bearing_call_id_still_pages(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A call id can carry a colon of its own, so the row id carries two.

    ``call_00_x7:06c08d4847`` is the shape real providers mint (journal
    439818272d84). The cursor misses as given, and one narrowing step — by the
    last colon — names nothing, so the route answered ``([], False)`` and the
    client ended history with every older row still unserved. The walk below is
    the client's: it must reach the journal's own first row.
    """
    config = tmp_path / "config"
    ids = _build(config, colon_call=True)
    monkeypatch.setattr("local_operator.paths.config_dir", lambda: config)

    page, _ = _history_page(SESSION_ID, ids["colon_call_row"], 10)
    served = [row.id for row in page]
    assert served, "a cursor on a colon-bearing call id served nothing"
    # The message's OWN row comes back with it. The caller's id is one of that
    # message's call rows — which is exactly the capped projection's shape (the
    # cap drops a group's row and keeps its calls) — so the rows above the
    # cursor row inside the group are this page's to serve; nothing else will
    # ever ask for them (review round 3, R3-1).
    assert "coloncall" in served
    # …and the page crossed the cursor rather than answering end-of-history.
    assert any(row_id.startswith("early-") for row_id in served)

    walk = _walk(config, monkeypatch, page=5)
    observed = set(_observed(walk))
    expected = {row.id for row in _journal_rows(walk["directory"])}
    assert expected <= observed, f"unreachable rows: {sorted(expected - observed)[:4]}"


#: Row counts that put the cap's dropped row EXACTLY on a message's own row.
#: ``_cap_tail`` drops ``render[-PROJECTION_TRANSCRIPT_LIMIT]``, so the shape is
#: arithmetic rather than luck: 2 x 10 plain rows, then a text + 3-call message
#: (4 rows), then 2 x 38 plain — the dropped index is 100 - 80 = 20.
_CAPPED_TURNS_BEFORE = 10
_CAPPED_TURNS_AFTER = 38


def _build_capped(config: Path) -> dict[str, Any]:
    """A render whose cap DROPS a message's own row and keeps its call rows.

    The mobile projection makes room for its pinned opener by dropping the oldest
    row of the tail (``projection.py:_cap_tail``), so a message with tool calls
    can be split across the cap: the phone keeps ``m:call_0…`` and loses ``m``.
    Its oldest row is then a call row, that call row is its first cursor, and the
    reader has to serve the rows ABOVE it inside that message's group or they are
    in no page at all (review round 3, R3-1).
    """
    directory = config / "sessions" / SESSION_ID
    directory.mkdir(parents=True)
    transcript = Transcript(directory)
    ids: dict[str, Any] = {}

    async def run() -> None:
        for i in range(_CAPPED_TURNS_BEFORE):
            await transcript.append_message(Message.user(f"before {i}", id=f"capped-b{i}"))
            await transcript.append_message(Message.assistant(f"answer {i}", id=f"capped-ba{i}"))
        calls = [
            ToolCall(id=f"capped-call-{i}", name="bash", arguments={"i": "run the checks"})
            for i in range(3)
        ]
        await transcript.append_message(
            Message(
                role="assistant",
                content=[TextContent(text="the row the cap drops")],
                tool_calls=calls,
                stop_reason="toolUse",
                id="capped-own",
            )
        )
        for call in calls:
            await transcript.append_message(
                Message(
                    role="tool",
                    content=[TextContent(text="ok")],
                    tool_call_id=call.id,
                    tool_name="bash",
                    id=f"{call.id}-result",
                )
            )
        for i in range(_CAPPED_TURNS_AFTER):
            await transcript.append_message(Message.user(f"after {i}", id=f"capped-a{i}"))
            await transcript.append_message(Message.assistant(f"reply {i}", id=f"capped-aa{i}"))
        ids["own_row"] = "capped-own"
        ids["first_call_row"] = "capped-own:capped-call-0"

    asyncio.run(run())
    return ids


def test_a_capped_projection_does_not_strand_the_row_the_cap_dropped(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The row the projection's cap drops has to come back on the first page.

    ``_cap_tail`` makes room for the pinned opener by dropping the OLDEST row of
    the tail. When that row is a message's own row and the kept tail begins at one
    of its call rows, the client's first cursor IS a call row: the reader resolved
    it to the message and served only rows strictly older than the message, so the
    dropped row sat above everything the walk could reach. Round 3 measured one
    stranded row on a real journal at page 20 AND at page 120, and 5 of the 14
    largest journals here carry the shape — while no fixture could show it, since
    every fixture's projection sits under the cap.
    """
    config = tmp_path / "config"
    ids = _build_capped(config)
    monkeypatch.setattr("local_operator.paths.config_dir", lambda: config)

    projection = _durable_projection(SESSION_ID)
    assert projection is not None
    seed = [row.id for row in projection.transcript]
    assert len(seed) == PROJECTION_TRANSCRIPT_LIMIT, "the fixture must sit AT the cap"
    assert ids["own_row"] not in seed, "the cap was supposed to drop the own row"
    assert ids["first_call_row"] in seed
    assert seed[1] == ids["first_call_row"], "the client's first cursor is the call row"

    for page in (20, 120):
        walk = _walk(config, monkeypatch, page=page)
        observed = set(_observed(walk))
        expected = {row.id for row in _journal_rows(walk["directory"])}
        assert ids["own_row"] in observed, f"page {page} stranded the dropped row"
        assert expected <= observed, f"page {page} stranded {sorted(expected - observed)[:3]}"


def test_scan_from_bof_trusts_the_readers_fact_not_a_byte_span(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A window that stopped short must never claim the file's own prune map.

    The archive reads ``scan_from_bof`` to decide whether it may trust the fold's
    prune map, and a map from a window is incomplete by construction — a prune
    marker sits ABOVE the row it blanks — so a false True is a redaction failure,
    not a stale page. The fact therefore has to come from the read that happened
    (``ReplaySuffix.reached_bof``) rather than from a byte span compared against a
    size stat'ed earlier: growth between the two makes the span exceed the size
    while the walk never reached the file's beginning (review round 9, MAJOR-9-1).

    No test read this field before, and the arm below is the one the old
    arithmetic got wrong, so it is the one worth pinning by name.
    """
    config = tmp_path / "config"
    directory = config / "sessions" / SESSION_ID
    directory.mkdir(parents=True)
    transcript = Transcript(directory)

    async def seed() -> None:
        await transcript.append_message(Message.user("seed", id="scan-seed"))

    asyncio.run(seed())
    monkeypatch.setattr("local_operator.paths.config_dir", lambda: config)

    # Both names are new, so they are imported HERE: a tree without the field
    # should fail this test on its assertion, not at this module's import.
    from local_operator.mobile import durable as durable_module
    from local_operator.session.transcript import ReplaySuffix

    def stub(*, bytes_read: int, reached_bof: bool) -> ReplaySuffix:
        return ReplaySuffix(
            entries=(),
            through_present=True,
            checkpoint=None,
            bytes_read=bytes_read,
            reached_bof=reached_bof,
        )

    # The pair a growth race produces: a span far larger than the file on disk,
    # from a walk that stopped short. The size arithmetic answered True here.
    monkeypatch.setattr(
        durable_module,
        "read_replay_suffix",
        lambda *a, **k: stub(bytes_read=10**9, reached_bof=False),
    )
    windowed = DurableFoldCache().load(directory)
    assert (
        windowed.scan_from_bof is False
    ), "a window that stopped short claimed the file's own prune map"

    # The other direction, from the same field: a walk that reached the start.
    monkeypatch.setattr(
        durable_module,
        "read_replay_suffix",
        lambda *a, **k: stub(bytes_read=1, reached_bof=True),
    )
    whole = DurableFoldCache().load(directory)
    assert whole.scan_from_bof is True


def test_a_bounded_window_says_so_and_a_whole_file_says_so(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The same two directions through the REAL reader, not a stub.

    The window arm needs a journal larger than the walker's 1 MiB chunk, with its
    kept window opening far enough above the end that the backward walk stops
    before the file's first chunk. Below that size the reader reaches the start on
    any journal, answers True, and would prove nothing about bounding — which is
    why the small arm is stated as its own expectation rather than left implicit.
    """
    config = tmp_path / "config"
    directory = config / "sessions" / SESSION_ID
    directory.mkdir(parents=True)
    transcript = Transcript(directory)
    blotter = "x" * 4096

    async def big() -> None:
        for i in range(1600):  # ~6.9 MB of rows: well past the 1 MiB chunk
            await transcript.append_message(Message.user(f"{blotter} {i}", id=f"chunk-u{i}"))
        # The kept window opens 400 rows (~1.7 MB) above the end, so the walk
        # stops inside a chunk that does not start at the file's beginning.
        await transcript.append_compaction(
            summary="the boundary", first_kept_entry_id="chunk-u1200", tokens_before=1000
        )

    asyncio.run(big())
    monkeypatch.setattr("local_operator.paths.config_dir", lambda: config)
    windowed = DurableFoldCache().load(directory)
    assert windowed.scan_from_bof is False, "a windowed fold claimed the whole journal"
    assert (
        windowed.window_bytes < (directory / "transcript.jsonl").stat().st_size
    ), "the window must be smaller than the file for this arm to mean anything"

    plain = tmp_path / "plain" / "sessions" / SESSION_ID
    plain.mkdir(parents=True)

    async def small() -> None:
        rows = Transcript(plain)
        for i in range(5):
            await rows.append_message(Message.user(f"short {i}", id=f"small-u{i}"))

    asyncio.run(small())
    whole = DurableFoldCache().load(plain)
    assert whole.scan_from_bof is True, "a whole-file fold should report the file as its own"


def test_a_damaged_archive_is_reported_as_unavailable_not_as_the_end(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """m-3: a transcript this build cannot decode must not look like an empty one.

    Both phone handlers are best effort by contract — a damaged archive may not take
    the daemon down — but they used to answer a plain ``[]``/``None``: the history
    route served an empty page that reads as the TOP of the conversation, and the
    projection route served no frame, with nothing said anywhere. The typed
    ``compression.ArchiveError`` is now caught before the blanket handler, logged at
    WARNING with the archive+codec the message carries, and the history page is an
    ``_UnavailablePage`` — still empty, but carrying ``unavailable``, which the route
    puts on the wire.
    """
    import logging

    from local_operator.session import compression

    config = tmp_path / "config"
    _build(config, early_turns=2, kept_turns=1, mid_heavy_calls=1, tool_calls=1)
    directory = config / "sessions" / SESSION_ID
    monkeypatch.setattr("local_operator.paths.config_dir", lambda: config)

    assert compression.compress_session(directory).status == "compressed"
    archive = compression.archive_path(directory)
    assert archive is not None
    archive.write_bytes(archive.read_bytes()[: len(archive.read_bytes()) // 2])

    with caplog.at_level(logging.WARNING, logger="local_operator.mobile.daemon"):
        page, has_more = _history_page(SESSION_ID, None, PAGE)
        projection = _durable_projection(SESSION_ID)

    assert page == [] and has_more is False
    reason = getattr(page, "unavailable", "")
    assert reason and archive.name in reason, reason
    assert projection is None
    warnings = [record.getMessage() for record in caplog.records]
    assert any("unavailable rather than empty" in line for line in warnings), warnings
    assert any("could not be decoded" in line for line in warnings), warnings


def _build_many_preserved(
    config: Path, *, turns: int = 100, kept_turns: int = 2, marker_last: bool = False
) -> dict[str, Any]:
    """The operator's shape (2026-11-23): MANY real turns behind one compaction.

    Each summarised turn is a real one — a user prompt, an assistant row that
    calls a tool, the tool's result and a final answer — and the newest
    compaction carries every user prompt as a preserved turn (built with the
    core's own ``extract_preserved_user_turns`` + ``cap_preserved_user_turns``,
    the payload a real journal holds; the reported session carried 126). The
    kept window is short, so the render's head of carried copies is longer than
    the phone's 80-row seed — the condition the report came from.
    """
    from local_operator.compaction.cutpoint import (
        cap_preserved_user_turns,
        extract_preserved_user_turns,
    )

    directory = config / "sessions" / SESSION_ID
    directory.mkdir(parents=True)
    transcript = Transcript(directory)
    summarised: list[Any] = []

    async def run() -> None:
        for i in range(turns):
            call = ToolCall(id=f"turn-call-{i}", name="bash", arguments={"command": "ls"})
            turn = [
                Message.user(f"operator request {i}", id=f"req-{i}"),
                Message(
                    role="assistant",
                    content=[TextContent(text=f"looking {i}")],
                    tool_calls=[call],
                    stop_reason="toolUse",
                    id=f"work-{i}",
                ),
                Message(
                    role="tool",
                    content=[TextContent(text=f"listing {i}")],
                    tool_call_id=call.id,
                    tool_name="bash",
                    id=f"result-{i}",
                ),
                Message.assistant(f"final answer {i}", id=f"final-{i}"),
            ]
            for message in turn:
                await transcript.append_message(message)
            summarised.extend(turn)
        cut = Message.user("kept request 0", id="kept-req-0")
        await transcript.append_message(cut)
        genuine = {str(m.id) for m in summarised if m.role == "user"}
        preserved = [dict(t) for t in extract_preserved_user_turns(list(summarised), genuine)]
        capped = cap_preserved_user_turns(preserved, cap=1_000_000)

        async def compact() -> None:
            await transcript.append_compaction(
                "summary of the summarised turns",
                cut.id,
                180_000,
                preserved_user_turns=[
                    {"id": str(turn["id"]), "text": str(turn["text"])} for turn in capped.turns
                ],
                preserved_turns_cap=1_000_000,
            )

        if not marker_last:
            await compact()
        await transcript.append_message(Message.assistant("kept answer 0", id="kept-ans-0"))
        for i in range(1, kept_turns):
            await transcript.append_message(Message.user(f"kept request {i}", id=f"kept-req-{i}"))
            await transcript.append_message(
                Message.assistant(f"kept answer {i}", id=f"kept-ans-{i}")
            )
        if marker_last:
            # The live compactor appends its marker AFTER the kept messages
            # already on disk. Replay still moves the marker to its head.
            await compact()

    asyncio.run(run())
    transcript.close()
    return {"preserved_user_ids": [f"req-{i}" for i in range(turns)]}


_PASSWORD = "synthetic-history-password"
_HISTORY_URL = f"/api/sessions/{SESSION_ID}/history"


def _history_client() -> TestClient:
    return TestClient(
        build_app(MobileDaemon(port=0, password=_PASSWORD, dial_registrants=False)),
        follow_redirects=False,
    )


@pytest.mark.parametrize("journal_limit", [200, 64])
def test_opt_in_journal_tail_reaches_the_marker_after_all_clipped_kept_rows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, journal_limit: int
) -> None:
    from local_operator.mobile import durable
    from local_operator.session import transcript_index

    config = tmp_path / "config"
    _build_many_preserved(config, turns=20, kept_turns=106, marker_last=True)
    monkeypatch.setattr("local_operator.paths.config_dir", lambda: config)
    directory = config / "sessions" / SESSION_ID
    marker = _journal_entries(directory)[-1]
    assert marker.type == ENTRY_COMPACTION
    expected = [row.id for row in _journal_rows(directory)]
    assert expected[-1] == marker.id and len(expected) > journal_limit

    with _history_client() as client:
        assert client.get(_HISTORY_URL, params={"journal": "1"}).status_code == 401
        assert client.post("/login", data={"password": _PASSWORD}).status_code == 303

        # Both warm inputs omit the same newest journal row. Paging strictly before
        # ANY row they supply cannot discover it, even with the full REST window.
        with monkeypatch.context() as warm:

            def unexpected_scan(*args: Any, **kwargs: Any) -> None:
                pytest.fail("ordinary opens must not scan the canonical journal")

            warm.setattr(durable, "_read_journal_prunes", unexpected_scan)
            warm.setattr(durable, "journal_rows_page", unexpected_scan)
            warm.setattr(transcript_index, "read_source_index", unexpected_scan)
            projection = _durable_projection(SESSION_ID)
            assert projection is not None
            assert marker.id not in {row.id for row in projection.transcript}
            old = client.get(_HISTORY_URL, params={"limit": 200})
            assert old.status_code == 200
            assert old.json().keys() == {"entries", "has_more"}
            legacy_ids = [row["id"] for row in old.json()["entries"]]
            assert legacy_ids == expected[-201:-1]
            assert old.json()["has_more"] is True
        before_latest = client.get(
            _HISTORY_URL, params={"before": legacy_ids[-1], "limit": 200}
        ).json()
        assert [row["id"] for row in before_latest["entries"]] == expected[-202:-2]

        seen: list[str] = []
        params = {"journal": "1", "limit": str(journal_limit)}
        for _ in range((len(expected) + journal_limit - 1) // journal_limit):
            response = client.get(_HISTORY_URL, params=params)
            assert response.status_code == 200
            body = response.json()
            assert body.get("journal_v1") is True
            page = [row["id"] for row in body["entries"]]
            end = len(expected) - len(seen)
            assert page and page == expected[end - len(page) : end]
            seen = page + seen
            assert body["has_more"] is (len(seen) < len(expected))
            if not body["has_more"]:
                break
            params["before"] = page[0]
        assert seen == expected


def test_journal_history_distinguishes_reset_refusal_and_unavailable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from local_operator.resume import ORIGIN_SUBAGENT, mark_session_origin
    from local_operator.session import compression

    _build_many_preserved(tmp_path, turns=3, kept_turns=2, marker_last=True)
    monkeypatch.setattr("local_operator.paths.config_dir", lambda: tmp_path)
    directory = tmp_path / "sessions" / SESSION_ID
    expected = [row.id for row in _journal_rows(directory)]
    with _history_client() as client:
        assert client.post("/login", data={"password": _PASSWORD}).status_code == 303
        private = tmp_path / "sessions" / "private-child"
        private.mkdir()
        (private / "transcript.jsonl").write_bytes((directory / "transcript.jsonl").read_bytes())
        mark_session_origin(private, ORIGIN_SUBAGENT)
        refused = client.get("/api/sessions/private-child/history", params={"journal": "1"})
        assert refused.status_code == 404 and "entries" not in refused.json()
        refused_queries: tuple[dict[str, str] | tuple[tuple[str, str], ...], ...] = (
            {"journal": "2"},
            {"journal": "1", "after": ""},
            {"journal": "1", "after": expected[0]},
            {"journal": "1", "before": ""},
            (("journal", "1"), ("journal", "1")),
        )
        for params in refused_queries:
            refused = client.get(_HISTORY_URL, params=params)
            assert refused.status_code == 400
            assert "journal_v1" not in refused.json() and "entries" not in refused.json()
        for cursor in ("never-written", expected[0] + ":not-a-row"):
            missing = client.get(_HISTORY_URL, params={"journal": "1", "before": cursor})
            assert missing.status_code == 409 and missing.json()["reset"] is True
            assert "journal_v1" not in missing.json()

        assert compression.compress_session(directory).status == "compressed"
        archive = compression.archive_path(directory)
        assert archive is not None
        compressed = client.get(_HISTORY_URL, params={"journal": "1"}).json()
        assert compressed["journal_v1"] is True and compressed["has_more"] is False
        assert [row["id"] for row in compressed["entries"]] == expected
        assert archive.exists() and not compression.plain_path(directory).exists()
        packed = archive.read_bytes()
        archive.write_bytes(packed[: len(packed) // 2])
        damaged = client.get(_HISTORY_URL, params={"journal": "1"})
        assert damaged.status_code == 200
        assert damaged.json() == {
            "entries": [],
            "has_more": False,
            "unavailable": "archive_unreadable",
        }
        archive.unlink()
        disappeared = client.get(_HISTORY_URL, params={"journal": "1"})
        assert disappeared.status_code == 404 and "journal_v1" not in disappeared.json()


@pytest.mark.parametrize("undecodable", [False, True])
def test_journal_history_distinguishes_quiet_and_undecodable_messages(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, undecodable: bool
) -> None:
    from local_operator.harness.types import CustomMessage

    monkeypatch.setattr("local_operator.paths.config_dir", lambda: tmp_path)
    directory = tmp_path / "sessions" / SESSION_ID

    async def write() -> None:
        transcript = Transcript(directory)
        try:
            await transcript.append_message(Message.user("visible", id="visible"))
            await transcript.append_message(CustomMessage(custom_type="session_state", id="quiet"))
            await transcript.append_custom("todo_snapshot", {"todo": []})
        finally:
            transcript.close()

    asyncio.run(write())
    if undecodable:
        # A complete envelope can still carry an unreadable message payload.
        complete = TranscriptEntry(
            id="unreadable", ts=1.0, type=ENTRY_MESSAGE, payload={"role": "unknown"}
        )
        with (directory / "transcript.jsonl").open("a", encoding="utf-8") as journal:
            journal.write(complete.to_json() + "\n")

    with _history_client() as client:
        assert client.post("/login", data={"password": _PASSWORD}).status_code == 303
        legacy = client.get(_HISTORY_URL).json()
        assert [row["id"] for row in legacy["entries"]] == ["visible"]
        strict = client.get(_HISTORY_URL, params={"journal": "1"})
        assert strict.status_code == 200
        body = strict.json()
        if undecodable:
            assert body == {"entries": [], "has_more": False, "unavailable": "journal_unavailable"}
        else:
            assert body["journal_v1"] is True and body["has_more"] is False
            assert [row["id"] for row in body["entries"]] == ["visible"]


def test_journal_history_refuses_a_page_from_a_different_descriptor(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("local_operator.paths.config_dir", lambda: tmp_path)
    directory = tmp_path / "sessions" / SESSION_ID
    transcript = Transcript(directory)
    try:
        asyncio.run(transcript.append_message(Message.user("original", id="original")))
    finally:
        transcript.close()
    original = directory / "transcript.jsonl"
    replacement = tmp_path / "other.jsonl"
    replacement.write_bytes(original.read_bytes().replace(b"original", b"switched"))
    assert original.stat().st_ino != replacement.stat().st_ino
    opened = Path.open
    switched = False

    def switch_descriptor(
        path: Path, mode: str = "r", buffering: int = -1, *args: Any, **kwargs: Any
    ) -> Any:
        nonlocal switched
        # Simulate the path resolving to another inode only between the
        # generation check and open. The pathname still names the old source
        # when checked again, so only the page FD can disprove the match.
        if path == original and mode == "rb" and buffering == -1:
            switched = True
            path = replacement
        return opened(path, mode, buffering, *args, **kwargs)

    with _history_client() as client:
        assert client.post("/login", data={"password": _PASSWORD}).status_code == 303
        before = client.get(_HISTORY_URL, params={"journal": "1"})
        assert before.status_code == 200
        assert [row["id"] for row in before.json()["entries"]] == ["original"]
        monkeypatch.setattr(Path, "open", switch_descriptor)
        refused = client.get(_HISTORY_URL, params={"journal": "1"})
        assert switched
        assert refused.status_code == 200
        assert refused.json() == {
            "entries": [],
            "has_more": False,
            "unavailable": "journal_unavailable",
        }


def test_journal_tail_only_looks_for_older_display_rows_and_keeps_tool_groups(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from local_operator.mobile import durable
    from local_operator.session.tail_anchor import read_prune_spans

    monkeypatch.setattr("local_operator.paths.config_dir", lambda: tmp_path)
    monkeypatch.setattr(durable, "_ARCHIVE_READ_LIMIT", 3)
    directory = tmp_path / "sessions" / SESSION_ID
    directory.mkdir(parents=True)

    async def write() -> None:
        transcript = Transcript(directory)
        try:
            # Invisible metadata beyond the last real row must not advertise an
            # extra page. Force multiple raw chunks and a split call/result.
            for _ in range(4):
                await transcript.append_custom("synthetic-hidden", {"notice": "not a row"})
            await transcript.append_message(Message.user("oldest", id="user"))
            await transcript.append_message(
                Message.assistant(
                    "",
                    id="call-group",
                    tool_calls=[ToolCall(id=f"c{i}", name="bash", arguments={}) for i in range(3)],
                )
            )
            for i in range(3):
                await transcript.append_message(
                    Message(
                        role="tool",
                        id=f"result{i}",
                        tool_call_id=f"c{i}",
                        content=[TextContent(text="must-not-leak" if i == 0 else "done")],
                    )
                )
            await transcript.append_message(Message.assistant("newest", id="newest"))
            await transcript.append_prune("result0", "[pruned]")
        finally:
            transcript.close()

    asyncio.run(write())
    path = directory / "transcript.jsonl"
    raw = path.read_bytes().splitlines(keepends=True)[-1]
    assert b'"type":"prune"' in raw
    source = path.stat()
    assert read_prune_spans(directory, source) == ((source.st_size - len(raw), source.st_size),)

    def no_prune_scan(*args: Any, **kwargs: Any) -> None:
        pytest.fail("writer-witnessed prune must not trigger a whole-source prune scan")

    monkeypatch.setattr(durable, "_read_journal_prunes", no_prune_scan)
    with _history_client() as client:
        assert client.post("/login", data={"password": _PASSWORD}).status_code == 303
        page = client.get(_HISTORY_URL, params={"journal": "1", "limit": 2}).json()
        assert page["journal_v1"] is True and page["has_more"] is True
        assert [row["id"] for row in page["entries"]] == [
            "call-group:c0",
            "call-group:c1",
            "call-group:c2",
            "newest",
        ]
        assert all(row["tool_state"] == "done" for row in page["entries"][:-1])
        assert "[pruned]" in json.dumps(page) and "must-not-leak" not in json.dumps(page)
        end = client.get(
            _HISTORY_URL, params={"journal": "1", "before": "call-group:c0", "limit": 1}
        ).json()
        assert end["journal_v1"] is True and end["has_more"] is False
        assert [row["id"] for row in end["entries"]] == ["user"]


@pytest.mark.parametrize("gap,newer,compress", [(0, 0, True), (80, 130, False)])
def test_journal_history_keeps_persisted_wrapped_send(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, gap: int, newer: int, compress: bool
) -> None:
    from local_operator.harness.peer_cycle_display import persist_record
    from local_operator.session import compression
    from tests.unit.session.test_peer_cycle_display_archive import (
        _warm_index,
        make_cycle,
    )

    monkeypatch.setattr("local_operator.paths.config_dir", lambda: tmp_path)
    directory = tmp_path / "sessions" / "sess"
    _, history, record = make_cycle(wrapped_send=True)

    async def write() -> None:
        transcript = Transcript(directory)
        try:
            await transcript.append_message(Message.user("older", id="old"))
            for message in history[:2]:
                await transcript.append_message(message)
            for _ in range(gap):
                await transcript.append_custom("todo_snapshot", {"todo": []})
            await transcript.append_message(history[2])
            assert await persist_record(transcript, record)
            await transcript.append_message(history[3])
            for _ in range(newer):
                await transcript.append_custom("todo_snapshot", {"todo": []})
            await transcript.append_message(Message.assistant("newer", id="new"))
        finally:
            transcript.close()
        await _warm_index(directory)

    asyncio.run(write())
    url = "/api/sessions/sess/history"
    with _history_client() as client:
        assert client.post("/login", data={"password": _PASSWORD}).status_code == 303
        params = {"journal": "1", "limit": "2"}
        response = client.get(url, params=params)
        assert response.status_code == 200
        body = response.json()
        assert body["journal_v1"] is True and body["has_more"] is True
        rows = body["entries"]
        assert len(rows) == 5
        assert rows[0]["id"] == history[0].id and rows[-1]["id"] == "new"
        assert rows[0]["details"]["peer_cycle"]["member_ids"] == [row["id"] for row in rows[:-1]]
        parent = history[1]
        assert isinstance(parent, Message)
        calls = parent.tool_calls
        assert calls is not None and len(calls) == 2
        assert [row["tool_call_id"] for row in rows[1:-1]] == [
            calls[0].id,
            record["child_rows"][0]["tool_call_id"],
            calls[1].id,
        ]
        assert [row["tool_state"] for row in rows if row["kind"] == "tool"] == ["done"] * 3
        assert "SYNTHETIC_SECRET" not in json.dumps(rows)
        older = client.get(url, params={**params, "before": rows[0]["id"]}).json()
        assert older["journal_v1"] is True and older["has_more"] is False
        assert [row["id"] for row in older["entries"]] == ["old"]
        interior = client.get(url, params={**params, "before": rows[1]["id"]}).json()
        assert interior["unavailable"] == "journal_unavailable"
        assert "journal_v1" not in interior
        if compress:
            assert compression.compress_session(directory, codec="gzip").status == "compressed"
            archive = compression.archive_path(directory)
            assert archive is not None and archive.suffix == ".gz"
            packed = archive.read_bytes()
            assert client.get(url, params=params).json() == body
            assert client.get(url, params={**params, "before": rows[0]["id"]}).json() == older
            assert not compression.plain_path(directory).exists()
            assert archive.read_bytes() == packed
            # A new inode with the old mtime and size must not be served from
            # the warm decompression cache. Keep the header, tear the footer.
            previous = archive.stat()
            replacement = directory / "fixture-replacement"
            replacement.write_bytes(packed[: len(packed) // 2].ljust(len(packed), b"\0"))
            os.utime(replacement, ns=(previous.st_atime_ns, previous.st_mtime_ns))
            replacement.replace(archive)
            damaged = client.get(url, params=params).json()
            assert damaged["unavailable"] == "archive_unreadable"
            assert "journal_v1" not in damaged and not compression.plain_path(directory).exists()


def test_journal_tail_defers_independent_older_disclosure_proofs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from local_operator.harness import peer_cycle_display
    from local_operator.harness.types import CustomMessage
    from local_operator.session.transcript_index import read_source_index
    from tests.unit.session.test_peer_cycle_display_archive import make_cycle

    monkeypatch.setattr("local_operator.paths.config_dir", lambda: tmp_path)
    directory = tmp_path / "sessions" / "sess"
    cycles = [make_cycle(i, wrapped_send=True)[1:] for i in range(5)]

    async def write() -> None:
        transcript = Transcript(directory)
        try:
            for messages, record in cycles:
                peer = messages[0]
                assert isinstance(peer, CustomMessage)
                # Cost in the retained source, not in the disclosed bodies.
                peer.details["fixture_padding"] = "x" * 110_000
                await transcript.append_messages(messages[:-1])
                assert await peer_cycle_display.persist_record(transcript, record)
                await transcript.append_message(messages[-1])
            await transcript.append_message(Message.assistant("newest", id="new"))
        finally:
            transcript.close()

    asyncio.run(write())
    path = directory / "transcript.jsonl"
    index, _ = read_source_index(path, path.stat())
    validate = peer_cycle_display.validate_indexed_record
    costs = {}
    for _, record in cycles:
        proved, used = validate(directory, record, "sess", index=index, resolved_path=path)
        assert proved == record
        costs[record["id"]] = used
    assert 0 < min(costs.values()) <= max(costs.values()) < 512 * 1024 < sum(costs.values())

    calls = []

    def count_validation(*args, **kwargs):
        proved, used = validate(*args, **kwargs)
        calls.append((args[1]["id"], used))
        return proved, used

    monkeypatch.setattr(peer_cycle_display, "validate_indexed_record", count_validation)
    url = "/api/sessions/sess/history"
    with _history_client() as client:
        assert client.post("/login", data={"password": _PASSWORD}).status_code == 303
        params = {"journal": "1", "limit": "1"}
        response = client.get(url, params=params)
        tail = response.json()
        print(f"first page: {tail.get('unavailable', 'verified')}; proof bytes {calls}")
        assert response.status_code == 200 and tail.get("journal_v1") is True
        assert [row["id"] for row in tail["entries"]] == ["new"] and tail["has_more"] is True
        nearest = cycles[-1][1]["id"]
        assert calls == [(nearest, costs[nearest])]

        # Synthetic members can satisfy the limit before the provisional raw
        # count would. Recompute the floor before proving a third disclosure.
        calls.clear()
        needed = len(cycles[-1][1]["member_ids"]) + 1
        body = client.get(url, params={**params, "limit": needed}).json()
        assert body["journal_v1"] is True and body["has_more"] is True
        assert len(body["entries"]) == needed and body["entries"][-1]["id"] == "new"
        previous = cycles[-2][1]["id"]
        assert calls == [(nearest, costs[nearest]), (previous, costs[previous])]

        seen = ["new"]
        for i in reversed(range(len(cycles))):
            messages, record = cycles[i]
            calls.clear()
            response = client.get(url, params={**params, "before": seen[-1]})
            body = response.json()
            assert response.status_code == 200 and body.get("journal_v1") is True
            rows = body["entries"]
            ids = [row["id"] for row in rows]
            assert (
                ids[0] == messages[0].id and ids == rows[0]["details"]["peer_cycle"]["member_ids"]
            )
            assert [row["tool_call_id"] for row in rows[1:]] == [
                member.split(":", 1)[1].removesuffix(":0") for member in record["member_ids"][1:]
            ]
            assert body["has_more"] is (i > 0)
            allowed = [cycle[1]["id"] for cycle in cycles[max(0, i - 1) : i + 2]]
            assert set(key for key, _ in calls) == set(allowed)
            seen.append(ids[0])
        print(f"canonical backwards page starts: {seen}; individual validation bytes {costs}")
        assert seen == ["new", *(messages[0].id for messages, _ in reversed(cycles))]

        # A page that actually requires all these proofs still fails closed.
        refused = client.get(url, params={"journal": "1", "limit": 200}).json()
        assert refused == {"entries": [], "has_more": False, "unavailable": "journal_unavailable"}


def test_journal_tail_read_bytes_and_prune_generation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from local_operator.harness.types import ToolResult
    from local_operator.session.tail_anchor import read_prune_spans
    from local_operator.session.transcript import TRANSCRIPT_FILENAME

    directory = tmp_path / "sessions" / SESSION_ID
    path = directory / TRANSCRIPT_FILENAME
    monkeypatch.setattr("local_operator.paths.config_dir", lambda: tmp_path)
    secret = "synthetic-redaction-control"
    result = Message.tool_result(
        ToolResult(tool_call_id="probe", tool_name="bash", content=[TextContent(text=secret)])
    )
    call = Message.assistant(
        id="anchor-call", tool_calls=[ToolCall(id="probe", name="bash", arguments={})]
    )

    async def seed() -> None:
        transcript = Transcript(directory)
        try:
            await transcript.append_messages(
                [Message.user(str(i) + "x" * 30_000) for i in range(75)]
                + [call, result]
                + [Message.assistant(str(i), id=f"tail-{i}") for i in range(205)]
            )
        finally:
            transcript.close()

    async def append(text: str, *, placeholder: bool = False) -> None:
        transcript = Transcript(directory)
        try:
            if placeholder:
                await transcript.append_custom("todo_snapshot", {"padding": "x" * 200})
            await transcript.append_message(Message.assistant(text, id=text))
        finally:
            transcript.close()

    asyncio.run(seed())
    # Unbuffered measurement of all readers of the actual journal, including
    # the positional reader (not just reads made through the prune helper).
    opened = Path.open
    reads = 0

    class Counted:
        def __init__(self, fd):
            self.fd = fd

        def __enter__(self):
            self.fd.__enter__()
            return self

        def __exit__(self, *args):
            return self.fd.__exit__(*args)

        def __getattr__(self, key):
            return getattr(self.fd, key)

        def read(self, size=-1):
            nonlocal reads
            data = self.fd.read(size)
            reads += len(data)
            return data

        def __iter__(self):
            nonlocal reads
            for line in self.fd:
                reads += len(line)
                yield line

    def count_open(file, mode="r", *args, **kwargs):
        fd = opened(file, mode, *args, **kwargs)
        return Counted(fd) if file == path and mode == "rb" else fd

    def get(client, **params):
        nonlocal reads
        reads = 0
        body = client.get(_HISTORY_URL, params={"journal": "1", **params}).json()
        assert body["journal_v1"] is True
        return body, reads

    with _history_client() as client:
        assert client.post("/login", data={"password": _PASSWORD}).status_code == 303
        # Put the call outside both cold one-row probes. The old output is
        # checked independently via a real backwards cursor after redaction.
        asyncio.run(append("two", placeholder=True))
        with monkeypatch.context() as context:
            context.setattr(Path, "open", count_open)
            cold_total = path.stat().st_size
            cold, cold_bytes = get(client, limit=1)
        assert [row["id"] for row in cold["entries"]] == ["two"]
        # A real append changes the source generation; use another ID so this
        # is distinct from the unchanged warm control.
        asyncio.run(append("three"))
        with monkeypatch.context() as context:
            context.setattr(Path, "open", count_open)
            append_total = path.stat().st_size
            after, append_bytes = get(client, limit=1)
        assert [row["id"] for row in after["entries"]] == ["three"]
        print(
            f"journal bytes: cold {cold_bytes}/{cold_total}; "
            f"ordinary append {append_bytes}/{append_total}"
        )
        assert 0 < cold_bytes < cold_total
        assert 0 < append_bytes < append_total

        # Rewrite an earlier row into a prune, leaving the old last row (and
        # its exact byte offset) intact. A benign suffix with matching inode
        # and restored mtime cannot license a cached prune-free prefix.
        original = path.stat()
        lines = path.read_bytes().splitlines(keepends=True)
        marker = next(i for i, line in enumerate(lines) if b'"custom_type":"todo_snapshot"' in line)
        prune = TranscriptEntry(
            "external-prune", 0, "prune", {"target": result.id, "notice": "[scrubbed]"}
        )
        escaped = prune.to_json().replace('"prune"', r'"pr\u0075ne"').encode()
        assert len(escaped) < len(lines[marker])
        with path.open("r+b") as out:
            out.seek(original.st_size - sum(map(len, lines[marker:])))
            out.write(escaped.ljust(len(lines[marker]) - 1) + b"\n")
            out.seek(0, os.SEEK_END)
            out.write(TranscriptEntry("suffix", 0, "custom", {}).to_json().encode() + b"\n")
        os.utime(path, ns=(original.st_atime_ns, original.st_mtime_ns))
        rewritten = path.stat()
        assert rewritten.st_ino == original.st_ino and rewritten.st_size > original.st_size
        assert read_prune_spans(directory, rewritten) is None
        older, _ = get(client, before="tail-0", limit=1)
        assert "[scrubbed]" in json.dumps(older) and secret not in json.dumps(older)
        replacement = directory / "replacement.jsonl"
        replacement.write_bytes(b"".join(lines).replace(secret.encode(), b"replacement-output"))
        os.utime(replacement, ns=(original.st_atime_ns, original.st_mtime_ns))
        replacement.replace(path)
        older, _ = get(client, before="tail-0", limit=1)
        assert "replacement-output" in json.dumps(older) and "[scrubbed]" not in json.dumps(older)


def test_the_seed_does_not_paint_the_compactions_carried_user_copies(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Operator report 2026-11-23: scrolled up, the phone showed a wall of the
    operator's own messages with no agent work or final answers between them.

    Those bubbles were the newest compaction's ``preserved_user_turns`` — model
    context re-injected at the render's head under the ORIGINAL row ids — not
    transcript rows. The desktop never paints them (its pages are journal rows,
    and the journal holds each prompt once, at its own position, between the
    work that answered it), and on the phone they were both the wall and the
    cursor that stranded everything newer than the oldest copy the seed held.
    """
    config = tmp_path / "config"
    built = _build_many_preserved(config)
    monkeypatch.setattr("local_operator.paths.config_dir", lambda: config)
    projection = _durable_projection(SESSION_ID)
    assert projection is not None
    seed = projection.transcript
    copies = [row.id for row in seed if row.id in set(built["preserved_user_ids"])]
    assert copies == [], f"the seed paints {len(copies)} carried user copies"
    kinds = [row.kind for row in seed]
    walls = [i for i in range(1, len(kinds)) if kinds[i] == kinds[i - 1] == "user"]
    assert walls == [], "the seed shows consecutive user rows with no agent row between"

    first_page, _ = _history_page(SESSION_ID, None, 50)
    assert [row.id for row in first_page if row.id in set(built["preserved_user_ids"])] == []


def test_paging_a_heavily_compacted_session_reaches_every_turns_answer_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The other half of the same report: "I don't see any of the final responses".

    With the carried copies in the seed, the phone's cursor was the oldest copy
    it held, so ``?before=`` answered the rows older than THAT prompt's journal
    position — and every assistant row, tool row and final answer between it and
    the compaction was newer than the cursor and never served. The walk must
    reproduce the whole-journal fold exactly: every row, once, in journal order,
    ending with ``has_more`` false.
    """
    config = tmp_path / "config"
    _build_many_preserved(config)
    walk = _walk(config, monkeypatch, page=50)
    observed = _observed(walk)
    expected = [row.id for row in _journal_rows(walk["directory"])]

    assert walk["exhausted"], "the walk never reached the beginning of history"
    missing = [row for row in expected if row not in set(observed)]
    assert missing == [], f"{len(missing)} rows unreachable, e.g. {missing[:6]}"
    assert len(observed) == len(set(observed)), "a row was served twice"
    assert observed == expected, "the merged rows are not in journal order"
    finals = [row for row in observed if row.startswith("final-")]
    assert len(finals) == 100


def test_a_long_kept_window_pins_no_false_opener_and_still_reaches_the_start(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """PR #4521 review R1-1/R1-2, QA Q1: the render > 80 rows shape.

    With the carried copies shed, a compacted render opens at the marker, and
    its first user row is the first prompt of the KEPT window. The 80-row cap
    used to pin that row as the conversation's "opening message" (QA saw
    ``req-120`` pinned where the real opener was ``req-0``). The render holds no
    opener, so the seed must not claim one: no pin, a plain tail, and the real
    opener served once — at its journal position, as the walk's oldest row.
    """
    config = tmp_path / "config"
    _build_many_preserved(config, kept_turns=60)
    monkeypatch.setattr("local_operator.paths.config_dir", lambda: config)
    projection = _durable_projection(SESSION_ID)
    assert projection is not None
    seed = [row.id for row in projection.transcript]
    assert len(seed) == PROJECTION_TRANSCRIPT_LIMIT, "the fixture must sit AT the cap"
    assert projection.transcript_head_pinned is False, f"pinned {seed[0]!r} as the opener"
    assert "transcript_head_pinned" not in projection.to_json()
    assert "transcript_opener_absent" not in projection.to_json(), "in-process fact leaked"
    assert seed[0] != "kept-req-0", "the kept window's first prompt was pinned"
    # A plain tail: exactly the render's newest 80 rows, nothing out of order.
    render = _fold([m for m in _replay_history(config)])
    assert seed == [row.id for row in render][-PROJECTION_TRANSCRIPT_LIMIT:]

    walk = _walk(config, monkeypatch, page=50)
    observed = _observed(walk)
    expected = [row.id for row in _journal_rows(walk["directory"])]
    assert walk["exhausted"], "the walk never reached the beginning of history"
    assert len(observed) == len(set(observed)), "a row was served twice"
    assert observed == expected, "the merged rows are not the whole journal in order"
    assert observed[0] == "req-0" and observed.count("req-0") == 1
    assert len([row for row in observed if row.startswith("final-")]) == 100


def test_a_live_append_after_a_compacted_seed_does_not_pin_a_kept_prompt(
    tmp_path: Path,
) -> None:
    """The no-pin decision has to OUTLIVE the trim that made it.

    The seed's trim drops the compaction marker, so the next live append — or
    the frame cap's tail tier halving the published frame — would see a kept-
    window prompt as the first user row and pin it after all. The fold keeps
    the fact (``SessionProjection.transcript_opener_absent``) for both.
    """
    from local_operator.mobile.projection import ProjectionFold, cap_projection_frame
    from local_operator.mobile.types import SessionProjection
    from local_operator.mobile.types import TranscriptEntry as Row

    config = tmp_path / "config"
    _build_many_preserved(config, kept_turns=60)
    fold = ProjectionFold(SessionProjection(session_id=SESSION_ID, pid=0, kind="daemon"))
    fold.fold_history(_replay_history(config))
    assert fold.projection.transcript_head_pinned is False

    for index in range(3):
        fold._append(Row(id=f"live-{index}", kind="assistant", text="live work"))
    ids = [row.id for row in fold.projection.transcript]
    assert fold.projection.transcript_head_pinned is False, f"re-pinned {ids[0]!r}"
    assert ids[-3:] == ["live-0", "live-1", "live-2"]
    assert len(ids) == PROJECTION_TRANSCRIPT_LIMIT

    frame, degraded = cap_projection_frame(fold.projection, cap_bytes=4_000)
    assert degraded
    capped = [row["id"] for row in frame["transcript"]]
    assert "transcript_head_pinned" not in frame, f"the frame cap pinned {capped[0]!r}"
    assert capped == ids[-len(capped) :], "the frame cap moved a row out of order"

    # Control: a fold whose rows begin with a user row and no marker still pins
    # it on both caps — the rule only stops claiming an opener the render lacks.
    plain = ProjectionFold(SessionProjection(session_id="plain", pid=0, kind="daemon"))
    plain._append(Row(id="opener", kind="user", text="the brief"))
    for index in range(PROJECTION_TRANSCRIPT_LIMIT + 2):
        plain._append(Row(id=f"row-{index}", kind="assistant", text="body"))
    assert plain.projection.transcript_head_pinned is True
    assert plain.projection.transcript[0].id == "opener"
    plain_frame, _ = cap_projection_frame(plain.projection, cap_bytes=4_000)
    assert plain_frame["transcript"][0]["id"] == "opener"
    assert plain_frame["transcript_head_pinned"] is True


def _uncompacted_history(turns: int = 90) -> list[AgentMessage]:
    """A marker-free history longer than the cap: an opener, then ``turns``
    assistant replies, so the 80-row trim must PIN ``opener`` to keep it."""
    return [
        Message(role="user", content=[TextContent(text="the brief")], id="opener"),
        *(
            Message(role="assistant", content=[TextContent(text=f"reply {index}")], id=f"a-{index}")
            for index in range(turns)
        ),
    ]


def test_re_seeding_one_fold_re_decides_the_opener_each_time(tmp_path: Path) -> None:
    """PR #4521 review R2-2: ``fold_history`` resets ``transcript_opener_absent``.

    The same fold is re-seeded on reattach (``tui_handle.py`` and
    ``serving.py`` both call ``self._fold.fold_history(session.history())``).
    ``_cap_tail`` only DERIVES the no-opener fact while the flag is false, so
    without the reset a compacted seed's True would outlive it: the next,
    uncompacted seed would pin nothing and its real opener would fall out of
    the 80-row tail. The reverse order must also hold — an uncompacted seed's
    pin may not survive into a compacted one.
    """
    from local_operator.mobile.projection import ProjectionFold
    from local_operator.mobile.types import SessionProjection

    config = tmp_path / "config"
    _build_many_preserved(config, kept_turns=60)
    compacted = _replay_history(config)
    plain = _uncompacted_history()

    fold = ProjectionFold(SessionProjection(session_id=SESSION_ID, pid=0, kind="daemon"))
    fold.fold_history(compacted)
    assert fold.projection.transcript_opener_absent is True
    assert fold.projection.transcript_head_pinned is False

    fold.fold_history(plain)
    ids = [row.id for row in fold.projection.transcript]
    assert fold.projection.transcript_opener_absent is False, "the compacted seed's fact went stale"
    assert fold.projection.transcript_head_pinned is True
    assert ids[0] == "opener", f"the real opener fell out of the re-seed: {ids[:2]!r}"
    assert len(ids) == PROJECTION_TRANSCRIPT_LIMIT

    # Reverse: pinned first, then compacted — no pin, and no kept prompt claimed.
    fold.fold_history(compacted)
    ids = [row.id for row in fold.projection.transcript]
    assert fold.projection.transcript_opener_absent is True
    assert fold.projection.transcript_head_pinned is False, f"pinned {ids[0]!r}"
    assert "opener" not in ids and ids[0] != "kept-req-0"


def _replay_history(config: Path) -> list[AgentMessage]:
    """The durable fold's replay (``history``) for the reach session."""
    from local_operator.mobile.durable import _replay

    history, _keep_start_id = _replay(_journal_entries(config / "sessions" / SESSION_ID))
    return history


def test_a_short_compacted_seed_tells_clients_older_rows_exist(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """PR #4521 QA Q3: a 3-turn kept window seeds a few rows and pins nothing.

    With the carried copies shed, nothing pads a compacted render past the cap
    any more, so neither the pin nor the 80-row length tells a client the seed
    is partial — the relay SPA painted no load-earlier slot and made no fetch,
    and every summarised turn was out of reach. ``transcript_has_older`` is the
    wire fact; the pin must still be absent (QA Q1), and the walk from the
    seed's own oldest row must reach the journal's first row.
    """
    config = tmp_path / "config"
    _build_many_preserved(config, kept_turns=3)
    monkeypatch.setattr("local_operator.paths.config_dir", lambda: config)
    projection = _durable_projection(SESSION_ID)
    assert projection is not None
    seed = [row.id for row in projection.transcript]
    assert len(seed) < PROJECTION_TRANSCRIPT_LIMIT, "the fixture must be a SHORT seed"
    wire = projection.to_json()
    assert wire.get("transcript_has_older") is True, f"short compacted seed {seed!r} says nothing"
    assert "transcript_head_pinned" not in wire, "a short compacted seed pinned an opener"
    assert "req-0" not in seed

    walk = _walk(config, monkeypatch, page=50)
    assert walk["exhausted"]
    assert _observed(walk)[0] == "req-0"


def test_has_older_is_absent_on_a_complete_transcript_and_reset_by_a_re_seed(
    tmp_path: Path,
) -> None:
    """The field must not claim a past a transcript does not have: an
    uncompacted short session is complete (absent, so an older-daemon reading
    and this one agree), and because the fact is sticky across live appends,
    ``fold_history`` is what clears it when the same fold is re-seeded."""
    from local_operator.mobile.projection import ProjectionFold
    from local_operator.mobile.types import SessionProjection
    from local_operator.mobile.types import TranscriptEntry as Row

    config = tmp_path / "config"
    _build_many_preserved(config, kept_turns=3)
    compacted = _replay_history(config)

    fold = ProjectionFold(SessionProjection(session_id=SESSION_ID, pid=0, kind="daemon"))
    fold.fold_history(_uncompacted_history(turns=5))
    assert "transcript_has_older" not in fold.projection.to_json()

    fold.fold_history(compacted)
    assert fold.projection.transcript_has_older is True
    # Sticky through live appends, including past the cap where the trim drops
    # the marker that first said so.
    for index in range(PROJECTION_TRANSCRIPT_LIMIT + 5):
        fold._append(Row(id=f"live-{index}", kind="assistant", text="body"))
    assert fold.projection.transcript_has_older is True
    assert fold.projection.transcript_head_pinned is False

    fold.fold_history(_uncompacted_history(turns=5))
    assert fold.projection.transcript_has_older is False, "a stale past outlived the re-seed"


def test_the_frame_cap_says_older_rows_exist_when_it_cuts_a_short_head() -> None:
    """``cap_projection_frame``'s tail tier trims below the fold's own length,
    so it must state the fact itself: a 40-row fold says nothing (complete), and
    the frame it halves to fit does."""
    from local_operator.mobile.projection import ProjectionFold, cap_projection_frame
    from local_operator.mobile.types import SessionProjection
    from local_operator.mobile.types import TranscriptEntry as Row

    fold = ProjectionFold(SessionProjection(session_id="short", pid=0, kind="daemon"))
    for index in range(40):
        fold._append(Row(id=f"row-{index}", kind="assistant", text="body " * 40))
    assert fold.projection.transcript_has_older is False
    frame, degraded = cap_projection_frame(fold.projection, cap_bytes=4_000)
    assert degraded and len(frame["transcript"]) < 40
    assert frame["transcript_has_older"] is True
    roomy, roomy_degraded = cap_projection_frame(fold.projection)
    assert not roomy_degraded and "transcript_has_older" not in roomy
