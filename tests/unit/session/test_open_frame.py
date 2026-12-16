"""The open frame's pure half: the strip, the cut, and the run facts on the wire.

Every case here is a rule a CLIENT depends on, so the tests state the rule and
the reason rather than the mechanism: what a surface paints, what a page does
when a cap binds, and what the facts say about a run that is still live.

The journal shapes are the same synthetic rows ``test_transcript_index`` uses
(the wire envelope: ``{id, ts, ts_source, type, payload}``), because a strip rule
pinned against a hand-drawn approximation of a row is a rule about the test.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from typing import Any

import pytest

from local_operator.session import open_frame as of
from local_operator.session.transcript_index import (
    Checkpoint,
    RunRecord,
    ScanState,
    TranscriptIndex,
)


def row(
    id_: str,
    type_: str,
    payload: dict[str, Any],
    *,
    ts: float = 1.0,
) -> dict[str, Any]:
    return {"id": id_, "ts": ts, "ts_source": "entry", "type": type_, "payload": payload}


def message(id_: str, role: str, **payload: Any) -> dict[str, Any]:
    body: dict[str, Any] = {"kind": "message", "role": role, "content": [{"text": "x"}]}
    body.update(payload)
    return row(id_, "message", body)


def custom(id_: str, custom_type: str, details: dict[str, Any] | None = None) -> dict[str, Any]:
    return row(
        id_,
        "custom",
        {"custom_type": custom_type, "details": details or {}},
    )


def index_with(
    runs: list[RunRecord], *, checkpoints: list[Checkpoint] | None = None
) -> TranscriptIndex:
    return TranscriptIndex(
        checkpoints=checkpoints or [],
        messages=[],
        sig={},
        coverage={},
        naming={},
        scan=ScanState(rows=100, offset=0, window_offset=0, window_rows=0),
        runs=runs,
    )


def run(
    *,
    opening: str,
    closing: str,
    first_seq: int,
    last_seq: int,
    settled: bool = True,
    outcome: str | None = "complete",
    actions: int = 3,
    failed: int = 1,
    worked: float = 12.5,
    complete: bool = True,
) -> RunRecord:
    return RunRecord(
        opening_user_id=opening,
        closing_answer_id=closing,
        last_id=closing or opening,
        first_seq=first_seq,
        last_seq=last_seq,
        start_ts=float(first_seq),
        end_ts=float(last_seq),
        action_count=actions,
        failed_count=failed,
        worked_seconds=worked,
        settled=settled,
        outcome=outcome,
        complete=complete,
        # A record that states a worked figure is one a row reported (Q4); a run
        # that reported none states ``None`` on the wire.
        worked_any=worked > 0.0,
    )


# ---------------------------------------------------------------------------
# The strip: what a surface paints
# ---------------------------------------------------------------------------


def test_the_strip_drops_only_rows_the_desktop_cannot_paint() -> None:
    """The bookkeeping envelopes go; the one custom it paints stays.

    ``system_prefix`` is here ON PURPOSE. A module comment in the renderer claims
    the prefix rows paint, and the audit's strip list followed it — but the
    desktop's own projection refuses every ``type: "custom"`` row except
    ``completion_attention``, and this test is what keeps the list tied to that
    gate rather than to the comment.
    """
    for custom_type in (
        "frontend_state_checkpoint_v1",
        "session_spend.v1",
        "session_state",
        "system_prefix",
        "selected_model",
        "attention_started",
        "hub_communication",
        "wake_schedule",
        "prune",
    ):
        assert of.strip_entry(custom("c1", custom_type)) is None, custom_type
    kept = of.strip_entry(custom("c1", "completion_attention", {"anchor": "a", "kind": "error"}))
    assert kept is not None and kept["payload"]["custom_type"] == "completion_attention"


def test_the_strip_keeps_every_field_a_client_reads() -> None:
    """The kept half, named field by field: this is the contract, not a diet."""
    stripped = of.strip_entry(
        message(
            "m1",
            "tool",
            tool_call_id="call-1",
            tool_name="bash",
            is_error=True,
            provider_payload={
                "details": {"path": "x.py", "__fault": "skipped", "delivery": "mailbox"},
                "useless": False,
                "duration_s": 3.5,
                "harness_injected": True,
                "native_replay": {"items": ["large"]},
                "system_fingerprint": "fp_1",
                "id": "resp_1",
            },
        )
    )
    assert stripped is not None
    payload = stripped["payload"]
    assert payload["tool_call_id"] == "call-1" and payload["tool_name"] == "bash"
    assert payload["is_error"] is True
    assert payload["provider_payload"] == {
        "details": {"path": "x.py", "__fault": "skipped", "delivery": "mailbox"},
        "useless": False,
        "duration_s": 3.5,
        "harness_injected": True,
    }


def test_the_strip_drops_an_empty_provider_envelope_entirely() -> None:
    """A row whose envelope held only dropped keys carries no empty object.

    Cheap in bytes and honest in shape: ``{}`` is not a value any client reads,
    and leaving it would make "the producer sent nothing" and "the producer sent
    only replay material" indistinguishable on the wire.
    """
    stripped = of.strip_entry(
        message("m1", "assistant", provider_payload={"id": "r", "system_fingerprint": "f"})
    )
    assert stripped is not None
    assert "provider_payload" not in stripped["payload"]


def test_a_compaction_keeps_its_fingerprint_and_loses_its_summary() -> None:
    """The reducer pairs a live pass by ``tokens_before``; nothing reads the rest."""
    stripped = of.strip_entry(
        row(
            "k1",
            "compaction",
            {
                "summary": "s" * 5000,
                "first_kept_entry_id": "abc",
                "tokens_before": 180000,
                "preserved_user_turns": ["y" * 100],
                "preserve_data": {"snapcompact": {"blob": "z" * 100}},
            },
        )
    )
    assert stripped is not None
    assert stripped["payload"]["tokens_before"] == 180000
    assert len(stripped["payload"]["preview_text"]) <= of._COMPACTION_PREVIEW_CHARS
    assert set(stripped["payload"]) == {"tokens_before", "preview_text"}


def test_an_unknown_row_type_is_served_verbatim() -> None:
    """A row this build does not know is not this module's to judge.

    The fail-safe direction matters: a future row type is served rather than
    stripped, so a client that DOES learn to paint it finds it present. The list
    above is an explicit one for exactly this reason.
    """
    unknown = row("p1", "prune", {"note": "keep me"})
    assert of.strip_entry(unknown) == unknown


# ---------------------------------------------------------------------------
# The cut: what a page does when a cap binds
# ---------------------------------------------------------------------------


def test_align_page_starts_the_page_at_a_user_row_when_one_is_in_reach() -> None:
    """The cut's job, stated on rows alone.

    At least ``limit`` paintable rows, and a page that BEGINS at a user row when
    the hunt can find one — that user row is the client's own run opener, so the
    page begins a run instead of cutting one. The rows the hunt added are the
    extension, and they are bounded.
    """
    rows = [
        message("u1", "user"),
        message("t1", "tool"),
        message("t2", "tool"),
        message("u2", "user"),
        message("t3", "tool"),
        message("t4", "tool"),
        custom("c1", "session_spend.v1"),
        message("t5", "tool"),
    ]
    kept, reached = of.align_page(rows, 2)
    assert reached is True
    # The cut is a cut over the rows it was given, so a row the strip drops is
    # still IN the slice — what changes is what a client paints:
    assert [row["id"] for row in kept] == ["u2", "t3", "t4", "c1", "t5"]
    assert [row["id"] for row in of.paintable(kept)] == ["u2", "t3", "t4", "t5"]
    # The newest two PAINTABLE rows are t4 and t5, and the hunt found u2 above
    # them — so the page opens on a run's own user row, not mid-run.
    assert of.is_user_row(kept[0]) is True


def test_align_page_refuses_to_pay_for_a_head_it_cannot_reach() -> None:
    """A partial run either way is not made better by rows the hunt overshot to.

    The measured shape: a run of hundreds of rows ends above the window, so no
    budget reaches its head. The page is then exactly the rows asked for, and
    ``reached`` says the head is cut so the caller can state it on the wire.
    """
    rows = [message("u1", "user")] + [message(f"tool{i}", "tool") for i in range(60)]
    kept, reached = of.align_page(rows, 3, extra_rows=10)
    assert reached is False
    assert [row["id"] for row in kept] == ["tool57", "tool58", "tool59"]
    # The same rows, with the head inside the budget: reached, and the page is
    # bigger by exactly the rows between the limit and that head.
    kept_near, reached_near = of.align_page(rows, 3, extra_rows=60)
    assert reached_near is True
    assert kept_near[0]["id"] == "u1"
    assert len(kept_near) == 61


def test_align_page_leaves_a_short_journal_whole() -> None:
    """Fewer rows than asked for is the journal's answer, not a cut."""
    rows = [message("u1", "user"), message("t1", "tool")]
    kept, reached = of.align_page(rows, 50)
    assert [row["id"] for row in kept] == ["u1", "t1"]
    assert reached is True


def test_a_cap_keeps_the_NEWEST_rows_and_says_it_dropped_the_oldest() -> None:
    """A page truncated at its newest end would be the defect, not the diet.

    Today's failure is a reader sitting at the tail of a conversation; a page
    that lost its newest rows to satisfy a cap would blank the bottom of the
    screen while rows scrolled off above it. So the caps cut the OLD end, and
    ``capped`` is how the caller knows the ``has_more`` it must report.
    """
    rows = [message(f"m{i}", "tool", content=[{"text": "x" * 700}]) for i in range(450)]
    frame = of.build_frame(rows, index=None, runs_state="building")
    assert frame.capped is True
    assert len(frame.entries) < 450
    assert frame.entries[-1]["id"] == "m449"
    assert frame.entries[0]["id"] == f"m{449 - len(frame.entries) + 1}"
    assert of.served_bytes(frame.entries) <= of.OPEN_FRAME_MAX_BYTES


def test_a_page_that_fits_reports_no_cap() -> None:
    rows = [message(f"m{i}", "user") for i in range(10)]
    frame = of.build_frame(rows, index=None, runs_state="building")
    assert frame.capped is False
    assert len(frame.entries) == 10
    assert frame.dropped_rows == 0


def test_stripped_rows_do_not_count_toward_the_page() -> None:
    """The whole point of the unit change, stated as a number."""
    rows = [custom("c1", "frontend_state_checkpoint_v1"), message("u1", "user")]
    frame = of.build_frame(rows, index=None, runs_state="building")
    assert [entry["id"] for entry in frame.entries] == ["u1"]
    assert frame.dropped_rows == 1


# ---------------------------------------------------------------------------
# The run facts
# ---------------------------------------------------------------------------


def test_publish_runs_states_counts_for_a_settled_run_only() -> None:
    """A live tail's numbers would be corrected by the next row.

    The run is still LISTED — a client needs to know which run it is, and that it
    is live — with its counts absent rather than fabricated, which is the same
    honesty the page's ``head_cut`` states for the page.
    """
    index = index_with(
        [
            run(opening="u1", closing="a1", first_seq=1, last_seq=4),
            run(
                opening="u2",
                closing="",
                first_seq=5,
                last_seq=8,
                settled=False,
                outcome="open",
                actions=2,
                failed=0,
                worked=6.0,
            ),
        ]
    )
    facts = of.publish_runs(index, first_seq=1, last_seq=None)
    settled, live = facts[0], facts[1]
    assert settled["run_key"] == "a1" and settled["opening_user_id"] == "u1"
    assert settled["action_count"] == 3 and settled["failed_count"] == 1
    assert settled["worked_seconds"] == 12.5 and settled["settled"] is True
    assert live["settled"] is False and live["outcome"] == "open"
    assert live["action_count"] is None and live["worked_seconds"] is None
    # Q4: a settled run whose rows reported no duration states None, not 0.0.
    silent = of.publish_runs(
        index_with([run(opening="u3", closing="a3", first_seq=9, last_seq=12, worked=0.0)]),
        first_seq=9,
        last_seq=None,
    )
    assert silent[0]["worked_seconds"] is None
    # The identity a client can match on is still stated for the live run: the
    # run's LAST row id, which is the client's own fallback key when a run has no
    # elected answer yet.
    assert live["run_key"] == "u2"  # closing_answer_id is absent, so last_id wins
    assert live["closing_answer_id"] is None


def test_publish_runs_starts_one_run_early_so_a_straddle_is_covered() -> None:
    """The window is a superset on purpose: an extra run costs bytes, a missing
    one costs the feature, and a client looks facts up by an id it already holds."""
    index = index_with(
        [
            run(opening=f"u{i}", closing=f"a{i}", first_seq=i * 10, last_seq=i * 10 + 5)
            for i in range(4)
        ]
    )
    facts = of.publish_runs(index, first_seq=20, last_seq=None)
    assert [fact["opening_user_id"] for fact in facts] == ["u1", "u2", "u3"]


def test_page_seq_bounds_is_none_when_the_page_holds_no_run_boundary_row() -> None:
    """No checkpoint row on the page means no run a client could match.

    Emitting some other region's runs would be noise wearing the name of data,
    and the client keeps its own condensation either way.
    """
    index = index_with(
        [run(opening="u1", closing="a1", first_seq=1, last_seq=4)],
        checkpoints=[
            Checkpoint(id="u1", kind="user", turn=1, ts=1.0, seq=1, text="", outcome=None)
        ],
    )
    assert of.page_seq_bounds(index, [message("t9", "tool")], reaches_eof=True) is None
    assert of.page_seq_bounds(index, [message("u1", "user")], reaches_eof=True) == (1, None)


def test_page_seq_bounds_closes_the_window_above_a_page_that_is_not_the_tail() -> None:
    """A mid-journal page must not drag every later run into its answer."""
    runs = [
        run(opening=f"u{i}", closing=f"a{i}", first_seq=i * 10, last_seq=i * 10 + 5)
        for i in range(4)
    ]
    checkpoints = [
        Checkpoint(id=f"u{i}", kind="user", turn=i + 1, ts=1.0, seq=i * 10, text="", outcome=None)
        for i in range(4)
    ]
    index = index_with(runs, checkpoints=checkpoints)
    # The page's newest checkpoint row is u1 (seq 10), so the window runs to the
    # START of the next run — the one the page's last rows may belong to.
    assert of.page_seq_bounds(index, [message("u1", "user")], reaches_eof=False) == (10, 20)


def test_a_run_that_could_not_be_read_whole_says_so() -> None:
    """``complete`` is the honesty twin of ``head_cut``: a lower bound stated."""
    index = index_with([run(opening="u1", closing="a1", first_seq=1, last_seq=4, complete=False)])
    facts = of.publish_runs(index, first_seq=1, last_seq=None)
    assert facts[0]["complete"] is False


def test_the_frame_result_serialises_compactly_enough_to_be_measured() -> None:
    """``served_bytes`` measures the wire's own encoding, not a pretty one."""
    entries = [message("m1", "user")]
    assert of.served_bytes(entries) == len(json.dumps(entries[0], separators=(",", ":")))


def test_an_anchored_page_keeps_its_anchor_under_a_cap() -> None:
    """F1: the cap may never cut a jump target away from its own page.

    An anchored read exists because a client asked for a POSITION. Growing the
    window outward from the anchor (rather than truncating from the newest end)
    is what keeps the target inside the answer, and it keeps the two halves of the
    window equally long — the shape a jump paints around its row.
    """
    rows = [message("u0", "user")] + [message(f"t{i}", "tool") for i in range(450)]
    frame = of.build_frame(rows, index=None, runs_state="building", anchor_id="t200")
    ids = [row["id"] for row in frame.entries]
    assert "t200" in ids
    assert len(ids) == of.OPEN_FRAME_MAX_ROWS
    # Centred: the anchor sits in the middle of the kept window, not at an edge.
    assert ids[len(ids) // 2] == "t200"
    assert frame.capped is True
    # F10: 250 rows on the NEWER side of the anchor were refused by the cap, so
    # the page must not claim there are none beyond it.
    assert frame.capped_newer is True
    # F15: BOTH sides were refused here (the anchor has 250 newer and 200 older
    # rows against a 400-row cap), and the two flags must say so separately so
    # that ``has_more`` can fold only the older one.
    assert frame.capped_older is True

    # An anchor at the very start of the region still survives: growth stops on
    # the side that has no rows and continues on the other.
    edge = of.build_frame(rows, index=None, runs_state="building", anchor_id="u0")
    assert edge.entries[0]["id"] == "u0"
    assert edge.capped is True
    # F15's own shape: nothing lies older of the first row, so only the newer
    # side is cut and ``has_more`` must not be inflated by it.
    assert edge.capped_older is False and edge.capped_newer is True


def test_the_custom_allow_list_serves_only_the_painted_envelope() -> None:
    """F6: one ``type:"custom"`` type paints, so one is served.

    The unlisted types are the ones the deny-list missed — ``wake_schedules``
    (plural), ``stt_transcript_v1``, ``todo_snapshot`` (written by
    ``append_custom``, so it cannot paint) — and each of them was spending a slot
    of the client's ``limit`` while nothing could draw it.
    """
    for custom_type in (
        "wake_schedules",
        "monitor_schedules",
        "subagent_roster",
        "todo_snapshot",
        "active_model_route",
        "conversation_name",
        "aida_turn",
        "stt_transcript_v1",
        "mesh_credential_binding.v1",
        "attention_started",
        "session_spend.v1",
        "system_prefix",
    ):
        assert of.strip_entry(custom("c1", custom_type)) is None, custom_type
    kept = of.strip_entry(custom("k1", "completion_attention", {"anchor": "a"}))
    assert kept is not None
    # An unknown TOP-LEVEL type is still served verbatim: the envelope gate is
    # about ``custom``, and a type this build has never seen is not its to judge.
    unknown = row("x1", "future_thing", {"anything": 1})
    assert of.strip_entry(unknown) is not None


def test_a_harness_chrome_user_row_is_neither_paintable_nor_a_run_head() -> None:
    """F8: a row the client discards may not count toward ``limit`` or head a run.

    Two spellings, both the client's: the ``harness_injected`` stamp and the
    chrome recognisers. A page that began at one would have its oldest run
    head-cut on screen while ``head_cut`` claimed otherwise.
    """
    from local_operator.harness.rows import harness_chrome_prompts

    injected = message("u1", "user", provider_payload={"harness_injected": True})
    chrome = message("u2", "user", content=[{"text": harness_chrome_prompts()[0]}])
    for row_ in (injected, chrome):
        assert of.strip_entry(row_) is None
        assert of.is_user_row(row_) is False
    assert of.paintable([injected, message("t1", "tool"), chrome]) == [
        strip for strip in [of.strip_entry(message("t1", "tool"))] if strip is not None
    ]
    # A plain user row is still the run head.
    assert of.is_user_row(message("u3", "user")) is True


def _memo_rows() -> list[dict[str, Any]]:
    """Every strip outcome in one page: dropped custom, kept, user, chrome, compaction."""
    return [
        custom("c0", "checkpoint"),
        message("u1", "user"),
        message("a1", "assistant", provider_payload={"native_replay": "x", "details": {"k": 1}}),
        row("cp", "compaction", {"summary": "long summary " * 10, "tokens_before": 9}),
        message("u2", "user"),
        message("a2", "assistant", usage={"in": 1}),
        message("a3", "assistant"),
    ]


@pytest.mark.parametrize(
    "diff_bindings", [None, "memo-session"], ids=["default-off", "explicit-on"]
)
def test_a_strip_memo_returns_the_plain_strip_and_strips_each_row_once(
    monkeypatch: Any, diff_bindings: str | None
) -> None:
    """``StripMemo`` is a cache, never a second rule: every helper answers exactly
    what it answers without one, and a row is stripped once however many cuts read
    it (openframe-cpu: ~1,310 strips for ~200 rows per open before the memo)."""
    rows = _memo_rows()
    rows.insert(
        -1,
        custom(
            "binding",
            "tool_call_diff_binding_v1",
            {
                "v": 1,
                "session_id": "memo-session",
                "outer_call_id": "outer",
                "call_id": "outer:write",
                "tool": "write",
                "diff_full": {"v": 1, "state": "archived", "rows": 2, "digest": "a" * 32},
            },
        ),
    )
    plain_kept, plain_reached = of.align_page(rows, 3, extra_rows=2, diff_bindings=diff_bindings)
    plain_paintable = of.paintable(rows, diff_bindings=diff_bindings)
    plain_frame = of.build_frame(plain_kept, has_more=True, diff_bindings=diff_bindings)

    calls: list[str] = []
    binding_options: list[str | None] = []
    real = of.strip_entry

    def counted(
        entry: Mapping[str, Any],
        *,
        supplements: bool = False,
        diff_bindings: str | None = None,
    ) -> dict[str, Any] | None:
        calls.append(str(entry.get("id")))
        binding_options.append(diff_bindings)
        return real(entry, supplements=supplements, diff_bindings=diff_bindings)

    monkeypatch.setattr(of, "strip_entry", counted)
    memo = of.StripMemo() if diff_bindings is None else of.StripMemo(diff_bindings=diff_bindings)
    kept, reached = of.align_page(rows, 3, extra_rows=2, memo=memo, diff_bindings=diff_bindings)
    for _ in range(2):  # the hunt re-cuts the whole page on every attempt
        assert of.align_page(rows, 3, extra_rows=2, memo=memo, diff_bindings=diff_bindings) == (
            kept,
            reached,
        )
        assert of.paintable(rows, memo=memo, diff_bindings=diff_bindings) == plain_paintable
    frame = of.build_frame(kept, has_more=True, memo=memo, diff_bindings=diff_bindings)
    assert ("binding" in {entry["id"] for entry in frame.entries}) is (diff_bindings is not None)
    assert (kept, reached) == (plain_kept, plain_reached)
    assert json.dumps(frame.entries) == json.dumps(plain_frame.entries)
    assert (frame.dropped_rows, frame.raw_rows) == (plain_frame.dropped_rows, plain_frame.raw_rows)
    assert sorted(calls) == sorted(str(r["id"]) for r in rows)
    assert binding_options == [diff_bindings] * len(rows)


def test_a_strip_memo_keys_by_identity_not_equality() -> None:
    """An equal but distinct row is stripped anew, so a recycled ``id()`` or a
    look-alike row can never be served another row's answer."""
    memo = of.StripMemo()
    first = message("u1", "user")
    twin = message("u1", "user")
    assert memo(first) is memo(first)
    assert memo(twin) == memo(first)
    assert memo(twin) is not memo(first)


def test_a_strip_memo_refuses_the_other_supplements_value() -> None:
    """The strip's answer depends on ``supplements``; a memo built for one value
    would serve its rows for the other, so the helpers refuse the mismatch."""
    memo = of.StripMemo(supplements=False)
    with pytest.raises(ValueError):
        of.paintable(_memo_rows(), supplements=True, memo=memo)


def test_invocation_start_stamping_handles_wakes_hidden_shells_job_results_and_busy_steers() -> (
    None
):
    """``attention_started`` stamps sparse ``invocation_start: True`` on the right
    paintable wire row without mutating ``StripMemo`` or stamping mid-turn steers."""
    from local_operator.server.models.desktop_sessions import HistoryEntry
    from local_operator.session.row_clip import clip_row

    def custom_msg(id_: str, ctype: str, details: dict[str, Any], *, ts: float) -> dict[str, Any]:
        return row(
            id_,
            "message",
            {"kind": "custom", "custom_type": ctype, "details": details},
            ts=ts,
        )

    def tool_row(id_: str, call_id: str, name: str = "bash", *, ts: float) -> dict[str, Any]:
        return row(
            id_,
            "message",
            {
                "kind": "message",
                "role": "tool",
                "tool_call_id": call_id,
                "tool_name": name,
                "content": [{"type": "text", "text": "ok"}],
            },
            ts=ts,
        )

    def empty_assistant(id_: str, call_id: str, *, ts: float) -> dict[str, Any]:
        return row(
            id_,
            "message",
            {
                "kind": "message",
                "role": "assistant",
                "content": [],
                "tool_calls": [{"id": call_id, "name": "bash", "arguments": {"cmd": "ls"}}],
            },
            ts=ts,
        )

    rows = [
        # 1. Ordinary user turn: attention_started is cleared by user row (no stamp).
        custom("att-u1", "attention_started", {"token": "t-u1", "opener": "user"}),
        message("u1", "user", ts=10.0),
        message("a1", "assistant", stop_reason="stop", ts=11.0),
        # 2. Scheduled wake: stamped directly on wake_prompt; mid-turn busy wake gets NO stamp.
        custom("att-w1", "attention_started", {"token": "t-w1", "opener": "wake"}),
        custom_msg("w1", "wake_prompt", {"text": "Check nightly jobs"}, ts=100.0),
        empty_assistant("ac-w1", "c-w1", ts=101.0),
        tool_row("tr-w1", "c-w1", ts=102.0),
        custom_msg("w-busy", "wake_prompt", {"text": "Mid-turn courtesy wake"}, ts=103.0),
        tool_row("tr-busy", "c-busy", ts=104.0),
        # 3. Hidden wake: skips hidden wake_prompt + empty assistant shell -> stamps tr-h1.
        custom("att-h1", "attention_started", {"token": "t-h1", "opener": "wake"}),
        custom_msg("w-hid", "wake_prompt", {"text": "patience", "hidden": True}, ts=200.0),
        empty_assistant("ac-h1", "c-h1", ts=201.0),
        tool_row("tr-h1", "c-h1", ts=202.0),
        # 4. Already-durable batched job_result opener: stamps earliest job_result (jr-1).
        custom_msg("jr-1", "job_result", {"text": "Job 1 done"}, ts=300.0),
        custom_msg("jr-2", "job_result", {"text": "Job 2 done"}, ts=301.0),
        custom(
            "att-jr",
            "attention_started",
            {"token": "t-jr", "opener": "job_result", "input_count": 2},
        ),
        empty_assistant("ac-jr", "c-jr", ts=302.0),
        tool_row("tr-jr", "c-jr", ts=303.0),
    ]

    memo = of.StripMemo()
    frame = of.build_frame(rows, has_more=False, memo=memo)
    by_id = {entry["id"]: entry for entry in frame.entries}
    stamped = {eid for eid, entry in by_id.items() if entry.get("invocation_start") is True}
    assert stamped == {"w1", "tr-h1", "jr-1"}

    # Sparse contract: non-opening rows omit ``invocation_start`` completely (0 extra bytes).
    for eid, entry in by_id.items():
        if eid not in stamped:
            assert "invocation_start" not in entry

    # StripMemo immutability: cached stripped rows must not have been mutated in place.
    for raw in rows:
        cached = memo(raw)
        if cached is not None:
            assert "invocation_start" not in cached

    # FastAPI Pydantic HistoryEntry preserves sparse invocation_start and omits when absent.
    dumped_stamped = HistoryEntry.model_validate(by_id["tr-h1"]).model_dump(mode="json")
    dumped_plain = HistoryEntry.model_validate(by_id["tr-w1"]).model_dump(mode="json")
    assert dumped_stamped["invocation_start"] is True
    assert "invocation_start" not in dumped_plain

    # Clipped envelope preserves invocation_start when withholding an oversized stamped row.
    big_stamped = {
        **by_id["tr-h1"],
        "payload": {
            **by_id["tr-h1"]["payload"],
            "content": [{"type": "text", "text": "x" * 100_000}],
        },
    }
    clipped = clip_row(
        big_stamped, full=big_stamped, session_id="s-clip", reason="open_frame_cap", budget=1024
    )
    assert clipped["invocation_start"] is True

    # Fallback when opener == "job_result" has no preceding job_result in the window.
    fallback_frame = of.build_frame(
        [
            custom(
                "att-jr-only",
                "attention_started",
                {"token": "t-jr-only", "opener": "job_result", "input_count": 1},
            ),
            empty_assistant("ac-fb", "c-fb", ts=400.0),
            tool_row("tr-fb", "c-fb", ts=401.0),
        ],
        has_more=True,
    )
    fb_by_id = {entry["id"]: entry for entry in fallback_frame.entries}
    assert fb_by_id["tr-fb"].get("invocation_start") is True
    assert "invocation_start" not in fb_by_id["ac-fb"]

    # align_page retains an attention_started marker immediately before a non-user head cut.
    cut_rows = [
        message("a0", "assistant", stop_reason="stop", ts=1.0),
        custom("att-cut", "attention_started", {"token": "t-cut", "opener": "wake"}),
        custom_msg("w-cut", "wake_prompt", {"text": "Head-cut wake"}, ts=50.0),
        tool_row("tr-cut", "c-cut", ts=51.0),
    ]
    kept, _ = of.align_page(cut_rows, 2, extra_rows=0)
    cut_frame = of.build_frame(kept, has_more=True)
    cut_by_id = {entry["id"]: entry for entry in cut_frame.entries}
    assert cut_by_id["w-cut"].get("invocation_start") is True

    # MAJOR-3: align_page walks back across an empty tool-call-only assistant shell
    # so a non-user head cut landing on a hidden wake's first tool keeps attention_started.
    hidden_cut_rows = [
        message("a0", "assistant", stop_reason="stop", ts=1.0),
        custom("att-h", "attention_started", {"token": "t-h", "opener": "wake"}),
        empty_assistant("ac-h", "c-h1", ts=50.0),
        tool_row("tr-h1", "c-h1", ts=51.0),
        tool_row("tr-h2", "c-h2", ts=52.0),
    ]
    kept_h, head_reached_h = of.align_page(hidden_cut_rows, 2, extra_rows=0)
    assert head_reached_h is False
    h_frame = of.build_frame(kept_h, has_more=True)
    h_by_id = {entry["id"]: entry for entry in h_frame.entries}
    assert [entry["id"] for entry in h_frame.entries] == ["ac-h", "tr-h1", "tr-h2"]
    assert h_by_id["tr-h1"].get("invocation_start") is True
    assert "invocation_start" not in h_by_id["ac-h"]

    # Negative control: when no attention_started precedes the empty assistant shell,
    # align_page adds zero extra rows.
    plain_cut_rows = [
        message("a0", "assistant", stop_reason="stop", ts=1.0),
        empty_assistant("ac-1", "c-1", ts=10.0),
        tool_row("tr-1", "c-1", ts=11.0),
        empty_assistant("ac-2", "c-2", ts=20.0),
        tool_row("tr-2", "c-2", ts=21.0),
        tool_row("tr-3", "c-3", ts=22.0),
    ]
    kept_plain, head_reached_plain = of.align_page(plain_cut_rows, 2, extra_rows=0)
    assert head_reached_plain is False
    assert [entry["id"] for entry in kept_plain] == ["tr-2", "tr-3"]


def test_invocation_boundary_stamps_empty_text_video_job_result_rows() -> None:
    """Empty-text video receipt ``job_result`` rows are paintable invocation openers
    matching Desktop ``isInvocationStartCandidate`` and ``condensed_projection.py``."""
    att_row = custom("att-vid", "attention_started", {"token": "t-vid", "opener": "job_result"})
    empty_vid_row = row(
        "jr-vid-empty",
        "message",
        {
            "kind": "custom",
            "custom_type": "job_result",
            "details": {
                "text": "",
                "job": "vid_1",
                "job_id": "obs_1",
                "content_type": "video/mp4",
                "media_result": True,
            },
        },
        ts=500.0,
    )
    tool_row = row(
        "tr-after-vid",
        "message",
        {
            "kind": "message",
            "role": "tool",
            "tool_call_id": "c-after-vid",
            "tool_name": "bash",
            "content": [{"type": "text", "text": "ok"}],
        },
        ts=501.0,
    )

    stripped_vid = of.strip_entry(empty_vid_row)
    assert stripped_vid is not None
    assert of.invocation_boundary_action(stripped_vid) == "stamp"

    stamped = of.stamp_invocation_starts([att_row, empty_vid_row, tool_row])
    by_id = {entry["id"]: entry for entry in stamped}
    assert by_id["jr-vid-empty"].get("invocation_start") is True
    assert "invocation_start" not in by_id["tr-after-vid"]

    # Negative control: explicit material=None or malformed empty job_result still skips
    # so the invocation boundary passes through to the next paintable row.
    bad_empty_vid = row(
        "jr-vid-null-mat",
        "message",
        {
            "kind": "custom",
            "custom_type": "job_result",
            "details": {
                "text": "",
                "job": "vid_2",
                "job_id": "obs_2",
                "content_type": "video/mp4",
                "media_result": True,
                "material": None,
            },
        },
        ts=502.0,
    )
    stripped_bad = of.strip_entry(bad_empty_vid)
    assert stripped_bad is not None
    assert of.invocation_boundary_action(stripped_bad) == "skip"

    bad_stamped = of.stamp_invocation_starts([att_row, bad_empty_vid, tool_row])
    bad_by_id = {entry["id"]: entry for entry in bad_stamped}
    assert "invocation_start" not in bad_by_id["jr-vid-null-mat"]
    assert bad_by_id["tr-after-vid"].get("invocation_start") is True
