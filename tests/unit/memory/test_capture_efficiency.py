"""Capture efficiency (memory round 2026-10-27, Slice B2 + the B5 recall hook).

Each test pins one deterministic rule and FAILS on the pre-B2 code:

- debris admission: serialized transcript lines, truncation tails and (on the
  carry arm) sub-floor fragments never become facts, and are counted;
- state tags (goal/progress/next-step) are ONE live head per (session, tag),
  revised in place and rolled over with ``replaces`` at ``MAX_REVISIONS``;
- dedup is normalised (casefold + whitespace) within a session only;
- the per-session capture budget forgets the OLDEST captured candidates and
  never a deliberate fact (decision D3), and reports the evictions;
- ``recall_stats`` is a local side table, bumped once per entity per turn.
"""

from __future__ import annotations

import json
import time
from typing import Any

import pytest

from local_operator import memory_capture
from local_operator.memory import MAX_REVISIONS, MemoryIdentity, MemoryStore
from local_operator.memory_capture import (
    CAPTURE_SESSION_TOKENS,
    capture_evicted,
    capture_status,
    carry_rows,
    extract,
    hint,
    persist,
)


@pytest.fixture
def store(tmp_path):
    return MemoryStore(
        tmp_path / "cfg",
        MemoryIdentity("eff-session", "t", "a"),
        tmp_path / "sessions" / "eff-session",
        origin="eff-device",
    )


def _live(store: MemoryStore, tag: str | None = None) -> list[dict[str, Any]]:
    with store.connection() as db:
        rows = [json.loads(r[0]) for r in db.execute("SELECT fact FROM current")]
    return [f for f in rows if tag is None or f["tags"] == [tag]]


def _recent(offset: float = 0.0) -> float:
    """A capture timestamp near NOW, ``offset`` seconds later.

    Eviction now leaves a row past its deadline to the expiry sweep (see
    ``test_an_expired_candidate_belongs_to_the_expiry_sweep_not_to_eviction``), so a
    fixture anchored at 1.0 or 100.0 — both past the capture TTL — would exercise the
    sweep's arm instead of the eviction under test. What these tests assert is the
    ORDER of eviction, so the anchor only has to be recent.
    """
    return time.time() - 300 + offset


def _visible(store: MemoryStore, query: str) -> list[dict[str, Any]]:
    return store.search(query, "session", limit=20)


# --- debris admission ------------------------------------------------------


@pytest.mark.parametrize(
    "line",
    [
        '[Assistant tool calls] bash(command="make check", i="Running the gate now")',
        "[Tool result: bash] the gate is running and will finish in a few minutes",
        "[Injected] the release window has an owner and we should hand over",
        "the gate output was long [... 367 more characters truncated] and then ended",
    ],
)
def test_serialized_lines_and_truncation_tails_are_refused_and_counted(line):
    rows = carry_rows(f"- Asks: {line}\n")
    assert list(rows) == [] and rows.skipped == 1
    summary = extract("", f"## Key Decisions\n- {line}")
    assert list(summary) == [] and summary.skipped == 1


@pytest.mark.parametrize("fragment", ['ve", timeout=180)', ".... [100%]", "-ui/AGENTS.md."])
def test_carry_fragments_under_the_floor_are_refused(fragment):
    rows = carry_rows(f"- Asks: {fragment}\n- Asks: keep the staged rollout plan for the launch\n")
    assert [row["body"] for row in rows] == ["keep the staged rollout plan for the launch"]
    assert rows.skipped == 1


def test_short_curated_summary_constraints_still_count_as_knowledge():
    """The length floor is carry-only: a model-written short constraint is real."""
    rows = extract("", "## Constraints\n- Do not touch `/home/ec2-user/ui*`.")
    assert [row["body"] for row in rows] == ["Do not touch `/home/ec2-user/ui*`."]


def test_finish_sums_carry_skips_into_the_pass_attribution(store):
    import asyncio

    async def run():
        async def scan():
            return memory_capture.CaptureRows()

        return await memory_capture.finish(
            store,
            "carry-skip",
            asyncio.create_task(scan()),
            "",
            carry='- Asks: [Assistant tool calls] bash(command="x")\n'
            "- Asks: keep the staged rollout plan for the launch\n",
        )

    assert asyncio.run(run()) == "ok"
    detail = memory_capture.capture_detail(store, "carry-skip")
    assert detail is not None
    assert (detail.n, detail.skipped, detail.reason) == (1, 1, "admission-skip")


# --- state tags: one head per (session, tag) -------------------------------


def test_state_tags_keep_one_head_per_tag_across_five_passes(store):
    for n in range(5):
        rows = extract(
            "",
            f"## Goal\n- Ship the capture efficiency slice, pass {n}\n"
            f"## Progress\n- Finished step {n} of the rollout\n- Tests for step {n} pass\n"
            f"## Next Steps\n- Start step {n + 1} of the rollout\n"
            "## Key Decisions\n- Keep the stable prefix untouched\n",
        )
        persist(store, f"marker-{n}", rows, "ok", committed_at=1000.0 + n)
    for tag in ("goal", "progress", "next-step"):
        heads = _live(store, tag)
        assert len(heads) == 1, tag
    assert _live(store, "goal")[0]["body"].endswith("pass 4")
    # A pass's several bullets are ONE snapshot revision, newest pass wins.
    assert _live(store, "progress")[0]["body"] == (
        "Finished step 4 of the rollout; Tests for step 4 pass"
    )
    assert len(_live(store, "decision")) == 1
    assert len(_live(store)) == 4


def test_a_corrected_state_row_is_never_overwritten(store):
    # Real commit times: this test reads through ``search``, which hides a capture
    # past its 14-day deadline (``source_time`` + ``CAPTURE_TTL_S``, PR #3057), and
    # a 1970 ``committed_at`` is expired on arrival.
    base = time.time()
    persist(store, "m0", extract("", "## Goal\n- Ship the first version"), "ok", committed_at=base)
    [item] = store.search("first version", "session")
    store.put(
        "session",
        {
            "title": "Goal",
            "body": "Ship the corrected version",
            "tags": ["goal"],
            "status": "active",
        },
        entity=item["id"],
        expected_version=item["version"],
    )
    persist(
        store, "m1", extract("", "## Goal\n- Ship the second version"), "ok", committed_at=base + 1
    )
    assert [f["body"] for f in _live(store, "goal")] == ["Ship the corrected version"]


def test_a_full_state_chain_rolls_over_with_replaces_not_a_freeze(store, monkeypatch):
    monkeypatch.setattr(memory_capture, "MAX_REVISIONS", 3)
    base = time.time()  # read through ``search``: see the corrected-row test above
    for n in range(5):
        rows = extract("", f"## Goal\n- Ship goal revision number {n}")
        persist(store, f"roll-{n}", rows, "ok", committed_at=base + n)
    visible = [i for i in _visible(store, "goal revision") if i["status"] == "candidate"]
    assert [i["title"] for i in visible] == ["Ship goal revision number 4"]
    goals = _live(store, "goal")
    # Two generations exist; the newer one names the older through ``replaces``.
    assert len(goals) == 2
    assert any(f["replaces"] for f in goals)
    assert MAX_REVISIONS > 3  # the store's own cap was not touched


def test_eviction_never_kills_a_live_state_head(store, monkeypatch):
    """Review round 1 M3: a goal not restated by later passes is still live.

    It keeps its old ``source_time``, so it is the OLDEST captured candidate and
    was the first one evicted; the chain then resolved to the tombstoned entity
    and every later Goal section was skipped for the rest of the session.
    """
    monkeypatch.setattr(memory_capture, "CAPTURE_SESSION_TOKENS", 600)
    goal = "Ship the capture efficiency slice to production this week"
    persist(store, "m0", extract("", f"## Goal\n- {goal}"), "ok", committed_at=_recent())
    for n in range(6):
        persist(store, f"d{n}", _bulky(n), "ok", committed_at=_recent(10 + n))
    assert capture_status(store)["evicted"] > 0
    assert [f["body"] for f in _live(store, "goal")] == [goal]
    newer = "Ship the capture slice after the QA round passes"
    persist(store, "m1", extract("", f"## Goal\n- {newer}"), "ok", committed_at=_recent(100))
    assert [f["body"] for f in _live(store, "goal")] == [newer]


def test_a_forgotten_state_chain_starts_a_fresh_generation(store):
    """A forget stays a forget, and the tag keeps recording current state."""
    persist(store, "m0", extract("", "## Goal\n- Ship the first goal of the week"), "ok")
    [item] = store.search("first goal", "session")
    store.put("session", None, entity=item["id"], expected_version=item["version"], forget=True)
    assert _live(store, "goal") == []
    persist(store, "m1", extract("", "## Goal\n- Ship the second goal of the week"), "ok")
    [live] = store.search("second goal", "session")
    assert live["id"] != item["id"]
    assert store.show("session", item["id"])["status"] == "forgotten"


def test_a_restated_previous_section_never_joins_the_current_revision(store):
    """QA round 1 Q3: one section per state tag, the last one wins, never `4; 3`."""
    summary = (
        "## Goal\n- Ship the capture slice, revision 4\n"
        "## Key Decisions\n- Keep provenance per session\n"
        "## Goal\n- Ship the capture slice, revision 3\n"
    )
    persist(store, "m", extract("", summary), "ok")
    assert [f["body"] for f in _live(store, "goal")] == ["Ship the capture slice, revision 3"]


@pytest.mark.asyncio
async def test_the_summary_state_beats_the_transcripts_restated_state(store):
    """``finish``: raw history holds the previous pass's Goal; the summary's wins."""
    import asyncio

    async def scan():
        return extract("## Goal\n- Ship the capture slice, revision 3 (old)\n")

    await memory_capture.finish(
        store,
        "arms",
        asyncio.create_task(scan()),
        "## Goal\n- Ship the capture slice, revision 4 (current)\n",
    )
    assert [f["body"] for f in _live(store, "goal")] == [
        "Ship the capture slice, revision 4 (current)"
    ]


def test_a_shorter_bullet_contained_in_an_earlier_one_is_kept(store):
    """Review m4: per-bullet comparison, not substring containment."""
    summary = "## Progress\n- Tests pass for step 3 of the rollout\n- Tests pass\n"
    persist(store, "m", extract("", summary), "ok")
    assert [f["body"] for f in _live(store, "progress")] == [
        "Tests pass for step 3 of the rollout; Tests pass"
    ]


def test_an_unenforceable_budget_is_reported_not_silent(store, monkeypatch):
    """Review m2: at the tombstone floor the budget stops binding — say so."""
    monkeypatch.setattr(memory_capture, "CAPTURE_SESSION_TOKENS", 200)
    monkeypatch.setattr(memory_capture, "MAX_TOMBSTONES", 2)
    for n in range(4):
        persist(store, f"f{n}", _bulky(n), "ok", committed_at=_recent(n))
    assert capture_status(store)["unenforced_sessions"] == 1
    assert "can no longer forget older candidates" in hint(store, "f3")


# --- normalised dedup ------------------------------------------------------


def test_case_and_whitespace_variants_refresh_one_fact(store):
    persist(store, "a", extract("", "## Key Decisions\n- Keep the  Stable prefix"), "ok")
    persist(store, "b", extract("", "## Key Decisions\n- keep the stable   prefix"), "ok")
    assert len(_live(store, "decision")) == 1


@pytest.mark.parametrize(
    "first,second",
    [
        ("Proof lives in src/Widget/Proof.py now", "Proof lives in src/widget/proof.py now"),
        ("Set the env var DEBUG_MODE before the run", "Set the env var debug_mode before the run"),
    ],
)
def test_identifiers_differing_only_in_case_stay_two_facts(store, first, second):
    """Review m3 / QA Q5: paths and env vars are case-sensitive here."""
    persist(store, "a", extract("", f"## Key Decisions\n- {first}\n- {second}"), "ok")
    assert sorted(f["body"] for f in _live(store, "decision")) == sorted([first, second])


def test_dedup_never_merges_across_sessions(tmp_path):
    rows = extract("", "## Key Decisions\n- Keep the stable prefix")
    for sid in ("s-one", "s-two"):
        persist(
            MemoryStore(tmp_path / "cfg", MemoryIdentity(sid, "t", "a"), None, origin="d"),
            "m",
            rows,
            "ok",
        )
    with MemoryStore(
        tmp_path / "cfg", MemoryIdentity("s-one", "t", "a"), None, origin="d"
    ).connection() as db:
        owners = sorted(r[0] for r in db.execute("SELECT owner FROM current"))
    assert owners == ["s-one", "s-two"]


def test_a_legacy_raw_body_entity_is_refreshed_not_duplicated(store):
    """A row captured before normalisation keeps its id on the next pass."""
    import hashlib

    from local_operator.memory import _dump

    body = "Keep the Stable prefix"
    legacy = hashlib.sha256(
        (store.identity.session_id + "|" + _dump([body, ["decision"]])).encode()
    ).hexdigest()
    # Simulate the pre-normalisation build: its key was the RAW body.
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(memory_capture, "_normalized", lambda text: text)
        persist(store, "old", extract("", f"## Key Decisions\n- {body}"), "ok")
    assert [r["id"] for r in store.search("stable prefix", "session")] == [legacy]
    persist(store, "new", extract("", f"## Key Decisions\n- {body}"), "ok")
    assert [r["id"] for r in store.search("stable prefix", "session")] == [legacy]


# --- per-session capture budget (D3) ---------------------------------------


def _bulky(n: int) -> list[dict[str, Any]]:
    words = " ".join(f"word{n}x{k}" for k in range(28))
    body = f"Decision {n}: {words}"
    return [{"title": body[:100], "body": body, "tags": ["decision"]}]


def test_over_budget_evicts_oldest_captured_only_and_deliberate_survives(store, monkeypatch):
    monkeypatch.setattr(memory_capture, "CAPTURE_SESSION_TOKENS", 1000)
    deliberate = store.put(
        "session", {"title": "Operator rule", "body": "Always deploy on Tuesdays only."}
    )
    for n in range(12):
        persist(store, f"bulk-{n}", _bulky(n), "ok", committed_at=_recent(n))
    with store.connection() as db:
        captured = db.execute(
            "SELECT json_extract(fact,'$.body'),tokens FROM current "
            "WHERE json_extract(fact,'$.source.author')='deterministic-capture'"
        ).fetchall()
        tombs = db.execute("SELECT count(*) FROM ops WHERE kind='tombstone'").fetchone()[0]
    assert sum(t for _, t in captured) <= 1000
    kept = sorted(int(b.split(":")[0].split()[1]) for b, _ in captured)
    # Only the OLDEST went, and the newest survived.
    assert kept == list(range(12 - len(kept), 12)) and 11 in kept
    assert tombs == 12 - len(kept) > 0
    assert store.show("session", deliberate["id"])["status"] == "active"
    total = sum(capture_evicted(store, f"bulk-{n}") for n in range(12))
    assert total == tombs == capture_status(store)["evicted"]
    last = next(n for n in range(12) if capture_evicted(store, f"bulk-{n}"))
    assert "forgotten to keep automatic capture" in hint(store, f"bulk-{last}")


def test_deliberate_tokens_are_not_charged_to_the_capture_budget(store, monkeypatch):
    monkeypatch.setattr(memory_capture, "CAPTURE_SESSION_TOKENS", 400)
    for n in range(8):
        store.put("session", {"title": f"Rule {n}", "body": " ".join(["stated"] * 30) + str(n)})
    persist(store, "one", _bulky(0), "ok", committed_at=_recent())
    assert capture_status(store)["evicted"] == 0
    assert len(_live(store, "decision")) == 1


def test_the_shipped_budget_is_sixteen_thousand():
    assert CAPTURE_SESSION_TOKENS == 16_000


def test_an_evicted_candidate_is_a_replicating_tombstone(store, monkeypatch):
    monkeypatch.setattr(memory_capture, "CAPTURE_SESSION_TOKENS", 200)
    persist(store, "e0", _bulky(0), "ok", committed_at=_recent())
    persist(store, "e1", _bulky(1), "ok", committed_at=_recent(1))
    with store.connection() as db:
        ops = [json.loads(r[0]) for r in db.execute("SELECT data FROM ops WHERE kind='tombstone'")]
    assert len(ops) == 1
    assert ops[0]["scope"] == "session" and ops[0]["fact"] is None and ops[0]["parents"]
    from local_operator.memory import SESSION_EXPORT_NAME

    # Exported to the portable session log like any forget, so a moved or
    # imported session cannot resurrect it.
    assert ops[0]["op_id"] in (store.session_dir / SESSION_EXPORT_NAME).read_text()


def test_the_carry_arm_reaches_new_material_across_passes(store):
    """QA round 2 Q7: a cumulative carry must not re-offer the same 12 asks forever.

    Each pass's carry holds every earlier ask, oldest first. Oldest-first selection
    re-picked the stored ones and never reached later turns; decisions never got a
    slot at all.
    """
    from local_operator.compaction.mine import Carry, render_carry

    asks: list[str] = []
    decisions: list[str] = []
    for n in range(4):
        asks += [f"please migrate billing table number {n}-{k} to the v2 schema" for k in range(5)]
        decisions += [
            f"we will keep the legacy reader for table {n} until friday" for _ in range(1)
        ]
        carry = render_carry(Carry(asks=list(asks), decisions=list(decisions)))
        persist(
            store, f"p{n}", memory_capture._carry_arm(store, carry, False), "ok", committed_at=n
        )
    bodies = {f["body"] for f in _live(store, "ask")}
    assert all(
        f"please migrate billing table number {n}-4 to the v2 schema" in bodies for n in range(4)
    )
    assert len(_live(store, "ask")) == 20  # every ask, across passes
    assert len(_live(store, "decision")) == 4  # decisions were never starved


def test_a_context_decorated_row_counts_as_stored(store):
    """Review round 3 m2: with ``capture_locators`` the first carry row is persisted
    with `` — context: …``; the next pass offers the bare body, which must not mint
    a second row for the same decision."""
    from local_operator.compaction.mine import Carry, render_carry

    decisions: list[str] = []
    for n in range(3):
        decisions.append(f"we will keep the legacy reader for table {n} until friday")
        carry = render_carry(
            Carry(identifiers=[f"src/billing/table_{n}.py"], decisions=list(decisions))
        )
        persist(store, f"c{n}", memory_capture._carry_arm(store, carry, True), "ok", committed_at=n)
    bodies = [f["body"].split(" — context: ")[0] for f in _live(store, "decision")]
    assert sorted(bodies) == sorted(set(bodies)) and len(bodies) == 3, bodies


def test_the_carry_arm_falls_back_when_its_store_read_fails(store, monkeypatch):
    """Review round 3 m1: the selection read runs inside ``finish``'s budget arm, so
    a store error must degrade to unfiltered rows, never escape the pass."""
    import sqlite3

    from local_operator.compaction.mine import Carry, render_carry

    carry = render_carry(Carry(asks=["please migrate billing table number 1 to the v2 schema"]))
    # A real pass first, so the store file exists and the read is attempted.
    persist(store, "seed", memory_capture._carry_arm(store, carry, False), "ok", committed_at=0)
    assert store.path.exists()
    for error in (
        sqlite3.OperationalError("database is locked"),
        memory_capture.MemoryError("quota"),
    ):

        def broken(*_a, _error=error, **_k):
            raise _error

        monkeypatch.setattr(store, "connection", broken)
        rows = memory_capture._carry_arm(store, carry, False)
        assert [r["body"] for r in rows] == [
            "please migrate billing table number 1 to the v2 schema"
        ]


def test_decisions_keep_a_share_of_a_full_pass():
    from local_operator.compaction.mine import Carry, render_carry

    carry = render_carry(
        Carry(
            asks=[f"please migrate billing table number {k} to the v2 schema" for k in range(20)],
            decisions=[
                f"we will keep the legacy reader for table {k} until friday" for k in range(20)
            ],
        )
    )
    rows = carry_rows(carry)
    tags = [r["tags"][0] for r in rows]
    assert (tags.count("decision"), tags.count("ask")) == (2, 4)
    # Newest first within each kind.
    assert rows[0]["body"].endswith("table 19 until friday")
    assert any(r["body"] == "please migrate billing table number 19 to the v2 schema" for r in rows)


def test_auto_capture_skipped_for_ephemeral_origins_and_fails_open(tmp_path):
    from local_operator.memory_capture import auto_capture_skipped

    for origin, expected in (
        ("subagent", True),
        ("agent-shell", True),
        ("agent-workstream", False),
        ("fork", False),
    ):
        session_dir = tmp_path / f"sess-{origin}"
        session_dir.mkdir()
        (session_dir / "origin.json").write_text(json.dumps({"origin": origin}), encoding="utf-8")
        assert auto_capture_skipped(session_dir) is expected, origin

    plain = tmp_path / "sess-plain"
    plain.mkdir()
    assert auto_capture_skipped(plain) is False

    corrupt = tmp_path / "sess-corrupt"
    corrupt.mkdir()
    (corrupt / "origin.json").write_text("{not valid json", encoding="utf-8")
    assert auto_capture_skipped(corrupt) is False


def test_carry_debris_rejects_tables_headings_guides_filler_and_modal_questions():
    noisy = (
        "- Asks: | Service | Status |\n"
        "- Asks: | --- | --- |\n"
        "- Asks: ## Rollout Plan Overview\n"
        "- Asks: read guide://delivery before opening the pull request\n"
        "- Asks: Okay, sounds good!\n"
        "- Asks: Thanks!\n"
        "- Asks: Sure, go ahead.\n"
        "- Asks: Thank you, sounds good, go ahead, please!\n"
        "- Asks: Can you run this and I'll log in in the popup?\n"
        "- Asks: Can you check src/billing/release.py and confirm the rollback plan "
        "before we merge?\n"
        "- Asks: Keep the staged rollout plan for the Friday launch\n"
    )
    rows = carry_rows(noisy)
    assert [row["body"] for row in rows] == [
        "Keep the staged rollout plan for the Friday launch",
        "Can you check src/billing/release.py and confirm the rollback plan before we merge?",
    ]
    assert rows.skipped == 9
    # Curated summary sections (floor=False) are not subject to carry filler rules.
    summary = extract("", "## Key Decisions\n- Sounds good, go ahead with the staged deploy")
    assert [row["body"] for row in summary] == ["Sounds good, go ahead with the staged deploy"]


def test_carry_filler_keeps_substantive_directives_starting_with_ack_words():
    """MAJOR 2: right-anchored filler drops pure pleasantries while preserving
    substantive directives that open with No/Yes/Okay/Sure."""
    directives = [
        "No, never touch src/billing/release.py or the legacy migration script until Friday",
        "Yes, keep GLOBAL_TOKENS at 24000 for PR 1",
        "Okay, do not deploy to prod without Damian's sign-off",
        "Sure, switch the staging listener port to 8443 before rollout",
    ]
    carry = "".join(f"- Asks: {line}\n" for line in directives)
    rows = carry_rows(carry)
    assert [row["body"] for row in rows] == list(reversed(directives))
    assert rows.skipped == 0
    # Short directives also never match the right-anchored filler regex.
    for short_directive in (
        "No, never touch src/billing/release.py until Friday",
        "Sure, switch staging port to 8443",
    ):
        assert memory_capture._CARRY_FILLER_RE.match(short_directive) is None


def test_debris_rejects_harness_chrome_synthetic_prefixes_and_resume_nudges():
    from local_operator.compaction.cutpoint import elision_notice_text
    from local_operator.harness.chrome_prompts import CONTINUATION_AFTER_COMPACTION

    synthetic = [
        (
            "[resume context \u2014 the previous attempt ended: the child stopped. "
            "Last completed step: bash: Checking proof hashes.]"
        ),
        (
            "[launch brief repeated: lines identical to the latest launch brief "
            "further on are omitted here]"
        ),
        (
            "[2 harness-injected message(s) (session state, subagent and peer "
            "deliveries) were also dropped; these were not authored by the user.]"
        ),
        elision_notice_text(3, 1),
        (
            "Harness recovery notice: your last message arrived with no text and "
            "no tool calls, so there was nothing to act on\u2026"
        ),
        (
            "[system] Your previous response was cut off mid-sentence by a network "
            "interruption. The partial text above has already\u2026"
        ),
        CONTINUATION_AFTER_COMPACTION,
    ]
    nudges = [
        "Continue the task from where it left off.",
        (
            "Continue the task from where you left off. Your session was restarted "
            "because it was parked on a tool-approval prompt."
        ),
        (
            "Continue the task from where you left off. Tool approvals are set to "
            "auto globally on this machine \u2014 proceed without waiting."
        ),
        "Continue from there; do not repeat completed steps or re-read the whole diff.",
        "Continue where you left off. Then, before ending this turn:",
        (
            "**You stopped mid-workstream and there is live coordination outstanding. "
            "Resume and pick it up.**"
        ),
        (
            "You were interrupted by a transient provider connection failure "
            "(ConnectError from the model provider)."
        ),
        (
            "The machine rebooted and your session was interrupted mid-work. "
            "Continue from where you left off."
        ),
    ]
    genuine_continuations = [
        "Continue from there and ship the billing migration fix before Friday",
        "Continue where you left off, but keep staging frozen until Monday",
        "Continue the task from where you left off \u2014 switch port to 8443 in src/app.py",
        "Keep the staged rollout plan for the Friday launch",
    ]
    carry = "".join(f"- Asks: {line}\n" for line in (*synthetic, *nudges, *genuine_continuations))
    rows = carry_rows(carry)
    assert [row["body"] for row in rows] == list(reversed(genuine_continuations))
    assert rows.skipped == len(synthetic) + len(nudges)

    # Synthetic prefixes and chrome prompts are also refused in summary sections (floor=False).
    for line in synthetic:
        summary = extract("", f"## Key Decisions\n- {line}")
        assert list(summary) == [] and summary.skipped == 1, line


def test_knowledge_rows_skips_markdown_tables_while_keeping_adjacent_prose():
    summary = (
        "## Progress\n"
        "- Shipped the SES sender validation fix\n"
        "| Workstream | Status |\n"
        "|---|---|\n"
        "| Redesign #22 | Implemented and reviewed |\n"
        "| AWS startup #23 | Waiting on DNS |\n"
        "Production rollout stays paused until staging smoke passes.\n"
        "- Filter markdown separator tokens like |---| cleanly in memory_capture.py\n"
    )
    rows = extract("", summary)
    assert [row["body"] for row in rows] == [
        "Shipped the SES sender validation fix",
        "Production rollout stays paused until staging smoke passes.",
        "Filter markdown separator tokens like |---| cleanly in memory_capture.py",
    ]
    # Collapsed GFM tables (bare or label-prefixed, with spaces/extra dashes/alignment)
    # inside a bullet are refused by _debris even when floor=False.
    for collapsed in (
        "| Workstream | Status | |---|---| | Redesign #22 | Done |",
        "Status: | Workstream | Status | | --- | --- | | Redesign #22 | Done |",
        "Summary: | Service | State | |------|------| | API | Green |",
        "Table: | Col A | Col B | |:---|---:| | Foo | Bar |",
    ):
        bullet_table = extract("", f"## Progress\n- {collapsed}")
        assert list(bullet_table) == [] and bullet_table.skipped == 1, collapsed

    # Prose mentioning `|---|` also survives on the carry arm.
    carry_prose = "Filter markdown separator tokens like |---| cleanly in memory_capture.py"
    crows = carry_rows(f"- Asks: {carry_prose}\n")
    assert [row["body"] for row in crows] == [carry_prose]
    assert crows.skipped == 0


@pytest.mark.asyncio
async def test_session_tail_skips_recovery_and_hint_for_auto_capture_skipped_sessions(tmp_path):
    """_session_tail must enforce auto_capture_skipped so subagent/agent-shell/temporary/imported
    sessions never trigger background capture recovery on the turn after compaction."""
    from types import SimpleNamespace

    from local_operator.harness.types import ToolContext
    from local_operator.session.temporary import write_mark as write_temporary_mark

    cfg = tmp_path / "cfg"
    cfg.mkdir()

    def _make_session(sid: str, sdir):
        marker = SimpleNamespace(
            id="compaction-marker-1234",
            ts=time.time(),
            payload={
                "summary": "## Key Decisions\n- Keep the staged rollout plan intact",
                "preserve_data": {},
            },
        )
        transcript = SimpleNamespace(
            directory=sdir,
            latest_entry=lambda kind: marker if kind == "compaction" else None,
            latest_user_entry=lambda: None,
        )
        spawned: list[Any] = []

        def _spawn(coro):
            spawned.append(coro)
            coro.close()

        session = SimpleNamespace(
            _config_dir=cfg,
            _session_id=sid,
            _transcript=transcript,
            _spawn_background=_spawn,
            _build_tool_context=lambda: ToolContext(
                session_id=sid,
                memory_config_dir=str(cfg),
                session_dir=str(sdir),
            ),
        )
        return session, spawned

    # 1. All four auto_capture_skipped session kinds must NOT spawn recovery.
    for kind in ("subagent", "agent-shell", "temporary", "harness-import"):
        sid = f"skip-{kind}"
        sdir = cfg / "sessions" / sid
        sdir.mkdir(parents=True)
        if kind in ("subagent", "agent-shell"):
            (sdir / "origin.json").write_text(json.dumps({"origin": kind}), encoding="utf-8")
        elif kind == "temporary":
            write_temporary_mark(cfg, sid, True, by="cli")
        else:
            (sdir / "harness-import.json").write_text(
                json.dumps({"capture_memory": False}), encoding="utf-8"
            )
        session, spawned = _make_session(sid, sdir)
        tail = await memory_capture.session_tail(session)
        assert tail == "", kind
        assert spawned == [], kind

    # 2. Control: an ordinary session with an uncaptured compaction marker DOES spawn recovery.
    ctrl_dir = cfg / "sessions" / "ordinary-session"
    ctrl_dir.mkdir(parents=True)
    ctrl_session, ctrl_spawned = _make_session("ordinary-session", ctrl_dir)
    await memory_capture.session_tail(ctrl_session)
    assert len(ctrl_spawned) == 1


# --- B5 recall telemetry ---------------------------------------------------


def _stats(store: MemoryStore) -> dict[str, int]:
    with store.connection() as db:
        if not db.execute("SELECT 1 FROM sqlite_master WHERE name='recall_stats'").fetchone():
            return {}
        return {r[0]: r[1] for r in db.execute("SELECT entity,n FROM recall_stats")}


def test_recall_stats_costs_no_pages_until_a_read_is_recorded(store):
    """The byte cap is in pages; a store that never records a read pays nothing."""
    store.put("session", {"title": "Launch rule", "body": "Launch windows close at noon."})
    with store.connection() as db:
        assert not db.execute("SELECT 1 FROM sqlite_master WHERE name='recall_stats'").fetchone()
    assert store.recall_summary() == {"live": 1, "recalled": 0, "reads": 0, "captured_recalled": 0}


def _tool_read(store: MemoryStore, path: str, turn: str) -> Any:
    """One agent ``read`` through the real tool executor, as the model issues it."""
    import asyncio

    from local_operator.harness.types import ToolContext
    from local_operator.tools.memory_tools import execute_memory

    context = ToolContext(
        session_id=store.identity.session_id,
        memory_config_dir=str(store.root.parent),
        send_turn_id=turn,
    )
    result = asyncio.run(execute_memory("call", "read", {"path": path}, context))
    assert not result.is_error, result
    return result


def test_agent_reads_bump_once_per_turn(store):
    fact = store.put("session", {"title": "Launch rule", "body": "Launch windows close at noon."})
    _tool_read(store, "memory://session?q=launch%20windows", "turn-1")
    _tool_read(store, f"memory://session/{fact['id']}", "turn-1")
    _tool_read(store, "memory://session?q=launch%20windows", "turn-1")
    assert _stats(store) == {fact["id"]: 1}
    _tool_read(store, f"memory://session/{fact['id']}", "turn-2")
    assert _stats(store) == {fact["id"]: 2}
    summary = store.recall_summary()
    assert (summary["live"], summary["recalled"], summary["reads"]) == (1, 1, 2)


def test_human_store_reads_are_not_recalls(store):
    """Review m1 / QA Q6: ``show``/``search`` also serve `lop memory`; only callers count."""
    fact = store.put("session", {"title": "Launch rule", "body": "Launch windows close at noon."})
    store.show("session", fact["id"])
    store.search("launch windows", "session")
    assert _stats(store) == {}


def test_a_recall_write_never_waits_on_a_held_write_lock(store, monkeypatch):
    """Review round 1 M4: telemetry must not stall a read behind a writer.

    Asserted structurally (AGENTS.md "Prefer a structural invariant"), not as a
    wall-clock bound that a loaded host or a cold import inflates (QA Q9): the
    connection is opened with the short telemetry timeout, the bump is dropped
    rather than queued, and a same-turn re-read does not try the write again.
    The only timing left is a CATASTROPHE bound, far under the 5 s store timeout
    the old write waited on.
    """
    import sqlite3
    import time

    from local_operator import memory as memory_module

    fact = store.put("session", {"title": "Launch rule", "body": "Launch windows close at noon."})
    _tool_read(store, f"memory://session/{fact['id']}", "warm-up")  # imports, schema
    opened: list[float] = []
    real_connect = sqlite3.connect

    def counting_connect(path, *args, **kwargs):
        opened.append(kwargs.get("timeout", args[0] if args else 5.0))
        return real_connect(path, *args, **kwargs)

    monkeypatch.setattr(memory_module.sqlite3, "connect", counting_connect)
    holder = real_connect(store.path, timeout=0)
    holder.execute("BEGIN IMMEDIATE")
    try:
        started = time.perf_counter()
        _tool_read(store, f"memory://session/{fact['id']}", "locked-turn")
        locked = time.perf_counter() - started
        telemetry = [t for t in opened if t < 1]
        _tool_read(store, f"memory://session/{fact['id']}", "locked-turn")
        retried = [t for t in opened if t < 1]
    finally:
        holder.rollback()
        holder.close()
    assert telemetry == [MemoryStore._RECALL_BUSY_MS / 1000]  # one short-timeout attempt
    assert retried == telemetry  # same turn: marked seen, not retried
    assert _stats(store) == {fact["id"]: 1}  # warm-up counted; the locked bump dropped
    assert locked < 2.0, locked  # catastrophe bound only; the old write waited 5 s


def test_a_forgotten_fact_leaves_no_recall_row(store):
    fact = store.put("session", {"title": "Launch rule", "body": "Launch windows close at noon."})
    _tool_read(store, f"memory://session/{fact['id']}", "t")
    assert _stats(store) == {fact["id"]: 1}
    store.put("session", None, entity=fact["id"], expected_version=fact["version"], forget=True)
    assert _stats(store) == {}


def test_a_suggestion_candidate_is_not_a_recall_until_rendered(store):
    store.put("session", {"title": "Launch rule", "body": "Launch windows close at noon."})
    store.begin_recall_turn("turn-s")
    store.search("launch windows noon", "session", tokens=180, limit=3, suggest=True)
    assert _stats(store) == {}


def test_recall_stats_is_never_journalled(store):
    fact = store.put("session", {"title": "Launch rule", "body": "Launch windows close at noon."})
    with store.connection() as db:
        before = db.execute("SELECT count(*) FROM ops").fetchone()[0]
    _tool_read(store, f"memory://session/{fact['id']}", "t")
    assert _stats(store) == {fact["id"]: 1}
    with store.connection() as db:
        assert db.execute("SELECT count(*) FROM ops").fetchone()[0] == before


# --- eviction vs the expiry sweep (PR #3057 review r6, m1) ------------------


def _capture_tokens(store: MemoryStore) -> dict[str, int]:
    """Captured body prefix ("Decision 3") -> the tokens it is charged."""
    with store.connection() as db:
        return {
            json.loads(r[1])["body"].split(":")[0]: int(r[0])
            for r in db.execute(
                "SELECT tokens,fact FROM current "
                "WHERE json_extract(fact,'$.source.author')='deterministic-capture'"
            )
        }


def test_an_expired_candidate_belongs_to_the_expiry_sweep_not_to_eviction(store, monkeypatch):
    """An expired-but-unswept capture must survive an eviction pass.

    PR #3057 review r6, m1. Eviction writes an ORDINARY tombstone, which is final;
    the expiry sweep writes an EXPIRY-derived one, which leaves the text
    re-capturable when the session resumes. So evicting a row the sweep was about to
    take turned a stale fact that comes back into one that never does. The same row
    also stopped being charged to the budget: every read path already skips a past
    deadline, so charging it evicted live text to pay for something invisible.
    """
    from local_operator import memory_maintenance

    monkeypatch.setattr(memory_capture, "CAPTURE_SESSION_TOKENS", 10_000)
    persist(store, "stale", _bulky(0), "ok", committed_at=time.time() - 15 * 86400)
    persist(store, "live-a", _bulky(1), "ok")
    persist(store, "live-b", _bulky(2), "ok")
    charged = _capture_tokens(store)
    # Over budget ONLY while the stale row is charged: the two live rows fit alone.
    monkeypatch.setattr(
        memory_capture, "CAPTURE_SESSION_TOKENS", charged["Decision 1"] + charged["Decision 2"]
    )
    persist(store, "next", [], "ok")
    with store.connection() as db:
        tombs = [
            json.loads(r[0]) for r in db.execute("SELECT data FROM ops WHERE kind='tombstone'")
        ]
    assert tombs == []
    assert len(_live(store, "decision")) == 3

    # The sweep, not eviction, retires it — and only then is the text re-capturable.
    with store._reader() as db:
        expired = memory_maintenance._expirable(store, db, time.time())
    assert [owner for _, owner, _ in expired] == ["eff-session"]
    # ``_forget`` takes the CONFIG dir (``store.root`` is already ``<cfg>/memory``).
    memory_maintenance._forget(store.root.parent, expired, time.monotonic() + 30, "expired")
    assert len(_live(store, "decision")) == 2
    persist(store, "again", _bulky(0), "ok")
    assert "Decision 0" in {f["body"].split(":")[0] for f in _live(store, "decision")}
