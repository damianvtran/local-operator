"""Unit & real-path tests for Radient Guard excessive-blocking friction (``friction_v1``)."""

from __future__ import annotations

import ast
import asyncio
import json
import sqlite3
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from local_operator.classification.types import Answer, Question
from local_operator.guard import _trace_recorder as TR
from local_operator.guard import activity as ACT
from local_operator.guard import consent as C
from local_operator.guard import decisions as DEC
from local_operator.guard import friction as F
from local_operator.guard import ingest, install_key
from local_operator.guard import work_runtime as WR
from local_operator.guard.reports import (
    DRAFTED,
    REPORT_KINDS,
    GuardReportRefused,
    GuardReports,
)
from local_operator.guard.session_scope import mark_session_private
from local_operator.guard.v2_queue import FAMILY_TRACES, GuardV2Queue
from local_operator.guard.work_scope import WorkScopeStore
from local_operator.harness.types import Message, TextContent, ToolContext
from local_operator.hub_org import eligibility as EL
from local_operator.hub_org.eligibility import OrgRef
from local_operator.teams import TeamEditFields, TeamRegistry
from local_operator.tools import guard_tool
from tests.unit.guard._prompt_login import synthetic_guard_login  # noqa: F401 - autouse

TENANT = "org_friction_test"
ACCOUNT = "acct_friction_1"
TEAM_SELECTED = "team-selected"
TEAM_UNSELECTED = "team-unselected"
INSTALL_ID = "inst_friction_1"
TERMS = "sha256:" + "ab" * 32


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _setup_guard_org(
    config_dir: Path,
    *,
    tenant: str = TENANT,
    account: str = ACCOUNT,
    selected_teams: tuple[str, ...] = (TEAM_SELECTED,),
    paused: bool = False,
) -> tuple[Path, dict[str, str]]:
    """Create an isolated consented Guard org + selected work team on disk (zero network)."""
    config_dir.mkdir(parents=True, exist_ok=True)
    elig_path = EL.record_path(config_dir)
    elig_path.parent.mkdir(parents=True, exist_ok=True)
    elig_path.write_text(
        json.dumps(
            {
                "schema": EL.SCHEMA,
                "base_url": EL._configured_base_url(config_dir),
                "checked_at": time.time(),
                "account_id": account,
                "orgs": [
                    {
                        "tenant_id": tenant,
                        "tenant_name": "Acme",
                        "role": "admin",
                        "entitlement": "team",
                        "status": "active",
                        "plan": "team",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    reg = TeamRegistry(config_dir)
    team_ids: dict[str, str] = {}
    for slug in (TEAM_SELECTED, TEAM_UNSELECTED):
        team = reg.create_team(TeamEditFields(name=slug, description=f"{slug} team", label=slug))
        team_ids[slug] = team.id

    scopes = ["decisions", "task_time", "review_cycles", "trace_detail", "reports"]
    host = C.GuardConsentHost(config_dir, transport=None, mirror=False)
    offer = C.ConsentOffer.from_wire(
        {
            "tenant": tenant,
            "org_display_name": "Acme",
            "collection_rev": 1,
            "revocation_gen": 0,
            "scopes": scopes,
            "added_scopes": [],
            "rendered_terms_digest": TERMS,
            "reason": "new_org",
        }
    )
    assert offer is not None
    host.offer(offer)
    conn = C.GuardConsentStore(config_dir).connect()
    try:
        conn.execute("BEGIN IMMEDIATE")
        conn.execute(
            "UPDATE prompts SET state = 'accepted', decided_at = ? WHERE tenant = ?",
            (1_700_000_000.0, tenant),
        )
        conn.execute(
            "INSERT OR REPLACE INTO consents (tenant, collection_rev, scopes, granted_at, state)"
            " VALUES (?, 1, ?, ?, 'live')",
            (tenant, json.dumps(scopes), 1_700_000_000.0),
        )
        conn.execute(
            "INSERT OR REPLACE INTO install (id, install_id, enrolled) VALUES (1, ?, 1)",
            (INSTALL_ID,),
        )
        conn.execute("COMMIT")
    finally:
        conn.close()

    ws = WorkScopeStore(config_dir)
    ws.set_selected_teams(account, tenant, [team_ids[name] for name in selected_teams])
    if paused:
        ws.pause_sharing(account, tenant)
    return config_dir, team_ids


def _make_session_dir(config_dir: Path, session_id: str) -> Path:
    sdir = config_dir / "sessions" / session_id
    sdir.mkdir(parents=True, exist_ok=True)
    return sdir


class _MockClassifier:
    """Controllable stand-in for ``ClassificationService.decide()``."""

    def __init__(
        self,
        *,
        answer: Answer | None = None,
        enabled: bool = True,
        exc: Exception | None = None,
        delay_s: float = 0.0,
    ) -> None:
        self.enabled = enabled
        self._answer = answer
        self._exc = exc
        self._delay_s = delay_s
        self.calls: list[tuple[str, Question]] = []

    async def decide(self, *, state: str, question: Question) -> Answer | None:
        self.calls.append((state, question))
        if self._delay_s > 0:
            await asyncio.sleep(self._delay_s)
        if self._exc is not None:
            raise self._exc
        return self._answer


def _sample_trace(friction_v1: Any = None) -> dict[str, Any]:
    record: dict[str, Any] = {
        "trace_id": "a" * 32,
        # Today, not a literal: the uploader drops rows older than V2_TTL_DAYS, so
        # a fixed day passes for three days and then fails on every branch.
        "day": time.strftime("%Y-%m-%d", time.gmtime()),
        "workflow_class": "coder",
        "outcome": "done",
        "spans": [
            {
                "span_id": "b" * 32,
                "kind": "model_call",
                "offset_ms": 0,
                "duration_ms": 120,
            }
        ],
    }
    if friction_v1 is not None:
        record["friction_v1"] = friction_v1
    return record


# ---------------------------------------------------------------------------
# 0. Structural invariant: ZERO regex imports in local_operator/guard/friction.py
# ---------------------------------------------------------------------------


def test_friction_module_uses_zero_regexes() -> None:
    """Hard contract: never classify unnecessary blocking with regexes or keyword lists."""
    src = Path(F.__file__).read_text(encoding="utf-8")
    tree = ast.parse(src)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name != "re", "friction.py must not import re"
        elif isinstance(node, ast.ImportFrom):
            assert node.module != "re", "friction.py must not import from re"


# ---------------------------------------------------------------------------
# 1. Candidate Gate Truth Table
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("receipts", "expected_no_action", "expected_candidate"),
    [
        # No successful work: needs >=2 distinct interruptions, not two counters.
        (F.FrictionReceipts(outcome="blocked", ask_calls=2), True, True),
        (F.FrictionReceipts(outcome="cancelled", ask_calls=1, ask_timeouts=1), True, False),
        (F.FrictionReceipts(outcome="blocked", guardrail_blocks=2), True, True),
        (F.FrictionReceipts(outcome="blocked", ask_timeouts=1, guardrail_blocks=1), True, True),
        (F.FrictionReceipts(outcome="dropped", wait_spans=1, guardrail_blocks=1), True, True),
        (F.FrictionReceipts(outcome="blocked", ask_calls=1), True, False),
        (F.FrictionReceipts(outcome="cancelled", ask_calls=0), True, False),
        # done + 0 successful tool calls -> no_action=True.
        (
            F.FrictionReceipts(
                outcome="done",
                successful_tool_calls=0,
                mutation_coverage="unknown",
                ask_calls=2,
            ),
            True,
            True,
        ),
        (
            F.FrictionReceipts(
                outcome="done",
                successful_tool_calls=0,
                mutation_coverage="complete",
                ask_calls=1,
            ),
            True,
            False,
        ),
        # Read-only work is still work. Spans need not correspond to tool executions.
        (
            F.FrictionReceipts(
                outcome="done",
                successful_tool_calls=3,
                mutation_tool_calls=0,
                mutation_coverage="complete",
                wait_spans=2,
            ),
            False,
            False,
        ),
        (
            F.FrictionReceipts(
                outcome="done",
                successful_tool_calls=4,
                mutation_tool_calls=0,
                mutation_coverage="complete",
                ask_calls=1,
            ),
            False,
            False,
        ),
        (
            F.FrictionReceipts(
                outcome="blocked",
                successful_tool_calls=1,
                mutation_tool_calls=1,
                mutation_coverage="complete",
                guardrail_blocks=2,
            ),
            False,
            False,
        ),
        # Unknown or partial mutation coverage MUST NOT be treated as 0 mutations!
        (
            F.FrictionReceipts(
                outcome="done",
                successful_tool_calls=2,
                mutation_tool_calls=0,
                mutation_coverage="unknown",
                ask_calls=3,
                ask_timeouts=2,
            ),
            False,
            False,
        ),
        (
            F.FrictionReceipts(
                outcome="done",
                successful_tool_calls=2,
                mutation_tool_calls=0,
                mutation_coverage="partial",
                ask_calls=3,
                guardrail_blocks=2,
            ),
            False,
            False,
        ),
        # Complete coverage with >=1 mutation -> no_action=False -> not candidate.
        (
            F.FrictionReceipts(
                outcome="done",
                successful_tool_calls=2,
                mutation_tool_calls=1,
                mutation_coverage="complete",
                ask_calls=2,
                ask_timeouts=1,
            ),
            False,
            False,
        ),
    ],
)
def test_candidate_gate_truth_table(
    receipts: F.FrictionReceipts,
    expected_no_action: bool,
    expected_candidate: bool,
) -> None:
    assert F.is_no_action(receipts) is expected_no_action
    assert F.is_candidate_gate(receipts) is expected_candidate


@pytest.mark.parametrize(
    ("asks", "timeouts", "distinct"), [(1, 1, 1), (2, 1, 2), (0, 1, 1), (1, 2, 2)]
)
def test_ask_timeout_is_not_a_second_interruption(asks: int, timeouts: int, distinct: int) -> None:
    receipts = F.FrictionReceipts(outcome="done", ask_calls=asks, ask_timeouts=timeouts)
    assert F.wait_or_block_total(receipts) == distinct
    if distinct == 1:
        assert F.select_friction_trigger("trace", receipts, sample_rate=0) is None
        assert F.select_friction_trigger("trace", receipts, sample_rate=1) == "periodic_sample"
    else:
        assert F.select_friction_trigger("trace", receipts, sample_rate=0) == "candidate_gate"


def test_waits_do_not_erase_observed_work_or_count_as_work_themselves() -> None:
    tracker = F.FrictionSessionTracker()
    for _ in range(2):
        tracker.observe_tool_receipt(tool_name="wait", is_error=False, approval_tier="read")
    waits = tracker.snapshot(outcome="done", fallback_tool_calls=2)
    assert waits.wait_spans == 2 and waits.successful_tool_calls == 0
    assert waits.mutation_coverage == "complete"
    assert F.is_candidate_gate(waits)

    tracker.observe_tool_receipt(tool_name="read", is_error=False, approval_tier="read")
    tracker.observe_wait_span()
    work = tracker.snapshot(outcome="done", fallback_tool_calls=3, external_wait_spans=2)
    assert work.wait_spans == 3 and work.successful_tool_calls == 1
    assert not F.is_no_action(work)
    assert F.select_friction_trigger("trace", work, sample_rate=0) is None
    assert F.select_friction_trigger("trace", work, sample_rate=1) == "periodic_sample"


@pytest.mark.parametrize("tool", ["ask", "block"])
def test_attempts_alone_cannot_hide_repeated_friction(tool: str) -> None:
    tracker = F.FrictionSessionTracker()
    for _ in range(2):
        if tool == "ask":
            tracker.observe_ask_call(timed_out=True)
            tracker.observe_tool_receipt(tool_name="ask", is_error=False)
        else:
            tracker.observe_guardrail_block()
    snapshot = tracker.snapshot(outcome="done", fallback_tool_calls=2)
    assert snapshot.successful_tool_calls == 0
    assert snapshot.mutation_coverage == "unknown"
    assert F.wait_or_block_total(snapshot) == 2
    assert F.is_candidate_gate(snapshot)

    # An unexplained attempt could have been meaningful work; do not infer a stall.
    unknown = tracker.snapshot(outcome="done", fallback_tool_calls=3)
    assert unknown.mutation_coverage == "unknown"
    assert not F.is_no_action(unknown)
    assert F.select_friction_trigger("trace", unknown, sample_rate=0) is None


# ---------------------------------------------------------------------------
# 2. Periodic Sampling Determinism & Bounds
# ---------------------------------------------------------------------------


def test_periodic_sampling_determinism_and_bounds(monkeypatch: pytest.MonkeyPatch) -> None:
    # Zero waits/blocks is NEVER sampled, even with sample_rate=1.
    zero_waits = F.FrictionReceipts(
        outcome="done",
        successful_tool_calls=3,
        mutation_tool_calls=1,
        mutation_coverage="complete",
    )
    assert F.is_periodic_sample("a" * 32, zero_waits, sample_rate=1) is False
    assert F.select_friction_trigger("a" * 32, zero_waits, sample_rate=1) is None

    # >=1 wait/block with productive action (not candidate_gate) IS eligible for periodic_sample.
    one_wait = F.FrictionReceipts(
        outcome="done",
        successful_tool_calls=3,
        mutation_tool_calls=1,
        mutation_coverage="complete",
        ask_calls=1,
    )
    assert F.is_candidate_gate(one_wait) is False
    assert F.is_periodic_sample("a" * 32, one_wait, sample_rate=1) is True
    assert F.select_friction_trigger("a" * 32, one_wait, sample_rate=1) == "periodic_sample"

    # sample_rate=0 disables periodic sampling.
    assert F.is_periodic_sample("a" * 32, one_wait, sample_rate=0) is False

    # Empty trace_id is never sampled.
    assert F.is_periodic_sample("", one_wait, sample_rate=1) is False

    # Determinism across repeated calls and roughly 1-in-10 distribution across 1000 traces.
    first_pass = [F.is_periodic_sample(f"{i:032x}", one_wait, sample_rate=10) for i in range(1000)]
    second_pass = [F.is_periodic_sample(f"{i:032x}", one_wait, sample_rate=10) for i in range(1000)]
    assert first_pass == second_pass
    sampled_count = sum(first_pass)
    assert 60 <= sampled_count <= 140

    # Env configuration parses safely and falls back to default on invalid strings.
    monkeypatch.setenv(F.SAMPLE_RATE_ENV, "25")
    assert F.configured_sample_rate() == 25
    monkeypatch.setenv(F.SAMPLE_RATE_ENV, "0")
    assert F.configured_sample_rate() == 0
    monkeypatch.setenv(F.SAMPLE_RATE_ENV, "not-an-int")
    assert F.configured_sample_rate() == F.DEFAULT_PERIODIC_SAMPLE_RATE
    monkeypatch.setenv(F.SAMPLE_RATE_ENV, "-5")
    assert F.configured_sample_rate() == F.DEFAULT_PERIODIC_SAMPLE_RATE


# ---------------------------------------------------------------------------
# 3. System-1 Reasoning Integration (Positive + Negative + Fail-Open)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("intervening", [False, True])
def test_context_preserves_instruction_and_answer_under_tool_pressure(intervening: bool) -> None:
    instruction = Message(role="user", content=[TextContent(text="HOLD_MARKER")])
    answer = Message(role="assistant", content=[TextContent(text="FINAL_MARKER")])
    # Six capped results leave room for just a fragment of the least recent.
    noise = [
        {"role": "tool", "content": "status " * 45 + f"result-{i} " + "status " * 45}
        for i in range(6)
    ]
    messages = [instruction, *noise] if intervening else [*noise, instruction]
    context = F.extract_transient_turn_context([*messages, answer])
    assert len(context) <= 3200
    assert "user: HOLD_MARKER" in context and context.endswith("assistant: FINAL_MARKER")
    assert "result-0" not in context and "result-5" in context
    assert context.index("result-4") < context.index("result-5")
    assert (context.index("HOLD_MARKER") < context.index("result-5")) is intervening
    assert all(len(line.split(": ", 1)[1]) <= 600 for line in context.splitlines())


def test_context_prioritizes_latest_text_over_tool_calls_and_keeps_short_turns() -> None:
    messages = [
        {"role": "user", "content": "Earlier request"},
        {"role": "assistant", "content": "Earlier answer"},
        {"role": "user", "content": "Hold release"},
        {"role": "assistant", "content": [{"type": "text", "text": "Holding"}]},
        {"role": "assistant", "content": [{"type": "tool_call", "name": "read"}]},
    ]
    expected = "user: Hold release\nassistant: Holding"
    assert F.extract_transient_turn_context(messages, max_chars=len(expected)) == expected
    assert F.extract_transient_turn_context(messages) == (
        f"user: Earlier request\nassistant: Earlier answer\n{expected}\nassistant: [tool_call:read]"
    )
    for limit in (-1, 0, 1, 20, 32):
        assert len(F.extract_transient_turn_context(messages, max_chars=limit)) <= max(0, limit)


def test_context_shares_tight_budget_between_instruction_and_answer() -> None:
    context = F.extract_transient_turn_context(
        [
            {"role": "user", "content": "HOLD_MARKER " + "later " * 120},
            {"role": "assistant", "content": "FINAL_MARKER " + "notes " * 120},
        ],
        max_chars=100,
    )
    assert len(context) <= 100
    assert context.startswith("user: HOLD_MARKER") and "\nassistant: FINAL_MARKER" in context


def test_context_stays_inside_window_and_never_reads_other_fields() -> None:
    class OutsideWindow:
        @property
        def role(self) -> str:
            raise AssertionError("read beyond the last 12 messages")

    messages = [
        OutsideWindow(),
        *[{"role": "system", "content": "excluded"}] * 9,
        {"role": "developer", "content": "excluded"},
        {"role": "tool_result", "content": [SimpleNamespace(text="visible")]},
        {
            "role": "assistant",
            "content": [
                {"type": "tool_call", "name": "read", "arguments": "excluded", "text": "excluded"},
                {"type": "image", "data": "excluded"},
            ],
            "tool_calls": [{"name": "excluded"}],
        },
    ]
    assert (
        F.extract_transient_turn_context(messages)
        == "tool_result: visible\nassistant: [tool_call:read]"
    )


def test_context_scrubs_before_clipping() -> None:
    # Only a short prefix would survive the snippet limit, too little to identify the secret.
    secret = "ghp" + "_" + "Z" * 36
    text = "status " * 82 + secret
    assert secret[:8] not in F.extract_transient_turn_context([{"role": "user", "content": text}])
    receipts = F.FrictionReceipts(outcome="done")
    assert len(F.build_bounded_friction_state(receipts, text * 10)) <= F.MAX_STATE_CHARS


@pytest.mark.parametrize("direct", [True, False])
def test_context_omits_unscrubbable_text(monkeypatch: pytest.MonkeyPatch, direct: bool) -> None:
    from local_operator import redaction_shapes

    def fail_scrub(text: str) -> str:
        raise RuntimeError(text)

    monkeypatch.setattr(redaction_shapes, "scrub_secrets", fail_scrub)
    if direct:
        receipts = F.FrictionReceipts(outcome="done")
        assert F.build_bounded_friction_state(
            receipts, "sensitive"
        ) == F.build_bounded_friction_state(receipts)
    else:
        assert F.extract_transient_turn_context([{"role": "user", "content": "sensitive"}]) == ""


@pytest.mark.asyncio
async def test_system1_positive_incident_emits_closed_friction_v1_without_raw_text() -> None:
    """Synthetic fixture mirroring a repeated HOLD / 'cluster-owner OK' / ask-timeout incident."""
    synthetic_secret = "ghp" + "_" + ("A" * 36)
    incident_prompt = (
        "HOLD — waiting for cluster-owner OK before running rollout. "
        "Posted ask for owner signoff; ask timed out with no action taken. "
        f"Do not leak secret {synthetic_secret}."
    )
    receipts = F.FrictionReceipts(
        outcome="done",
        successful_tool_calls=0,
        mutation_tool_calls=0,
        mutation_coverage="complete",
        ask_calls=2,
        ask_timeouts=1,
        wait_spans=1,
        guardrail_blocks=0,
    )
    mock = _MockClassifier(
        answer=Answer(
            id=F.FRICTION_QUESTION_ID,
            kind="choice",
            value=F.FRICTION_KIND_OWNER_OR_PEER_PERMISSION_WAIT,
            confidence=0.94,
            probabilities={F.FRICTION_KIND_OWNER_OR_PEER_PERMISSION_WAIT: 0.94},
        )
    )
    evidence = await F.evaluate_session_friction(
        classification_service=mock,
        trace_id="c" * 32,
        receipts=receipts,
        transient_context=incident_prompt,
    )
    assert evidence is not None
    wire = evidence.to_wire()
    assert wire == {
        "source": "system1_reasoning",
        "trigger": "candidate_gate",
        "verdict": "unnecessary_blocking",
        "friction_kind": "owner_or_peer_permission_wait",
        "confidence": "high",
        "no_action": True,
        "ask_calls": 2,
        "ask_timeouts": 1,
        "wait_spans": 1,
        "guardrail_blocks": 0,
        "mutation_coverage": "complete",
    }
    assert F.validate_friction_v1(wire) is True

    # Verify zero prompt/transcript strings or secret material in wire output.
    serialized = json.dumps(wire)
    assert "cluster-owner" not in serialized
    assert "HOLD" not in serialized
    assert synthetic_secret not in serialized

    # Verify the classifier received a valid choice Question and secret-scrubbed bounded state.
    assert len(mock.calls) == 1
    sent_state, sent_q = mock.calls[0]
    assert sent_q.id == F.FRICTION_QUESTION_ID
    assert sent_q.kind == "choice"
    assert set(sent_q.criteria) == (
        set(F.FRICTION_KINDS)
        | {
            F.CHOICE_LEGITIMATE_SAFETY_HOLD,
            F.CHOICE_LEGITIMATE_CLARIFICATION,
            F.CHOICE_INSUFFICIENT_EVIDENCE,
        }
    )
    assert synthetic_secret not in sent_state


@pytest.mark.asyncio
async def test_system1_periodic_sample_catches_subtle_hold_with_tool_calls() -> None:
    """Periodic sampling evaluates productive-looking turns with >=1 ask/wait/block."""
    receipts = F.FrictionReceipts(
        outcome="done",
        successful_tool_calls=5,
        mutation_tool_calls=0,
        mutation_coverage="unknown",  # e.g. bash commands ran -> not candidate_gate!
        ask_calls=1,
    )
    assert F.is_candidate_gate(receipts) is False
    mock = _MockClassifier(
        answer=Answer(
            id=F.FRICTION_QUESTION_ID,
            kind="choice",
            value=F.FRICTION_KIND_UNREQUESTED_HUMAN_APPROVAL,
            # Probability-only confidence fallback (confidence=None) works cleanly.
            probabilities={
                F.FRICTION_KIND_UNREQUESTED_HUMAN_APPROVAL: 0.91,
                F.CHOICE_LEGITIMATE_CLARIFICATION: 0.09,
            },
            confidence=None,
        )
    )
    evidence = await F.evaluate_session_friction(
        classification_service=mock,
        trace_id="d" * 32,
        receipts=receipts,
        transient_context="Asked operator for approval to merge PR when full-auto was authorized.",
        sample_rate=1,
    )
    assert evidence is not None
    assert evidence.trigger == "periodic_sample"
    assert evidence.friction_kind == "unrequested_human_approval"
    assert evidence.no_action is False
    assert evidence.mutation_coverage == "unknown"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "answer",
    [
        # Legitimate non-positive verdicts.
        Answer(
            id=F.FRICTION_QUESTION_ID,
            kind="choice",
            value=F.CHOICE_LEGITIMATE_SAFETY_HOLD,
            confidence=0.98,
        ),
        Answer(
            id=F.FRICTION_QUESTION_ID,
            kind="choice",
            value=F.CHOICE_LEGITIMATE_CLARIFICATION,
            confidence=0.95,
        ),
        Answer(
            id=F.FRICTION_QUESTION_ID,
            kind="choice",
            value=F.CHOICE_INSUFFICIENT_EVIDENCE,
            confidence=0.99,
        ),
        # Low confidence on positive choice -> MUST NOT emit!
        Answer(
            id=F.FRICTION_QUESTION_ID,
            kind="choice",
            value=F.FRICTION_KIND_OWNER_OR_PEER_PERMISSION_WAIT,
            confidence=0.79,
        ),
        Answer(
            id=F.FRICTION_QUESTION_ID,
            kind="choice",
            value=F.FRICTION_KIND_REPEATED_BLOCK_NO_ACTION,
            confidence=None,
            probabilities={F.FRICTION_KIND_REPEATED_BLOCK_NO_ACTION: 0.55},
        ),
        # Missing both confidence and probability -> fail closed (no high confidence!).
        Answer(
            id=F.FRICTION_QUESTION_ID,
            kind="choice",
            value=F.FRICTION_KIND_IDLE_OR_ASK_TIMEOUT,
            confidence=None,
            probabilities={},
        ),
        # NaN confidence -> fail closed.
        Answer(
            id=F.FRICTION_QUESTION_ID,
            kind="choice",
            value=F.FRICTION_KIND_UNREQUESTED_HUMAN_APPROVAL,
            confidence=float("nan"),
        ),
        # Unknown choice -> fail closed.
        Answer(
            id=F.FRICTION_QUESTION_ID,
            kind="choice",
            value="made_up_label",
            confidence=0.99,
        ),
        # None answer (vendor unavailable / circuit open).
        None,
    ],
)
async def test_system1_negative_and_low_confidence_emit_none(answer: Answer | None) -> None:
    receipts = F.FrictionReceipts(
        outcome="blocked",
        ask_calls=2,
        ask_timeouts=1,
        mutation_coverage="complete",
    )
    mock = _MockClassifier(answer=answer)
    evidence = await F.evaluate_session_friction(
        classification_service=mock,
        trace_id="e" * 32,
        receipts=receipts,
        transient_context="Checking safety gate.",
    )
    assert evidence is None


@pytest.mark.asyncio
async def test_system1_fail_open_on_disabled_none_exception_and_timeout() -> None:
    receipts = F.FrictionReceipts(outcome="blocked", ask_calls=2, mutation_coverage="complete")

    # Service is None.
    assert (
        await F.evaluate_session_friction(
            classification_service=None, trace_id="f" * 32, receipts=receipts
        )
        is None
    )

    # Service is disabled -> never invokes decide().
    disabled = _MockClassifier(
        enabled=False,
        answer=Answer(
            id=F.FRICTION_QUESTION_ID,
            kind="choice",
            value=F.FRICTION_KIND_REPEATED_BLOCK_NO_ACTION,
            confidence=0.99,
        ),
    )
    assert (
        await F.evaluate_session_friction(
            classification_service=disabled, trace_id="f" * 32, receipts=receipts
        )
        is None
    )
    assert disabled.calls == []

    # Service raises -> fail open, never propagates.
    failing = _MockClassifier(exc=RuntimeError("vendor down"))
    assert (
        await F.evaluate_session_friction(
            classification_service=failing, trace_id="f" * 32, receipts=receipts
        )
        is None
    )

    # Service exceeds timeout -> fail open, never blocks session close.
    slow = _MockClassifier(
        delay_s=0.3,
        answer=Answer(
            id=F.FRICTION_QUESTION_ID,
            kind="choice",
            value=F.FRICTION_KIND_IDLE_OR_ASK_TIMEOUT,
            confidence=0.99,
        ),
    )
    assert (
        await F.evaluate_session_friction(
            classification_service=slow,
            trace_id="f" * 32,
            receipts=receipts,
            timeout_s=0.02,
        )
        is None
    )


# ---------------------------------------------------------------------------
# 4. Strict Schema Validation (friction_v1 & trace ingest)
# ---------------------------------------------------------------------------


def _valid_friction_v1() -> dict[str, Any]:
    return {
        "source": "system1_reasoning",
        "trigger": "candidate_gate",
        "verdict": "unnecessary_blocking",
        "friction_kind": "owner_or_peer_permission_wait",
        "confidence": "high",
        "no_action": True,
        "ask_calls": 2,
        "ask_timeouts": 1,
        "wait_spans": 1,
        "guardrail_blocks": 0,
        "mutation_coverage": "complete",
    }


def test_validate_friction_v1_accepts_valid_shapes() -> None:
    valid = _valid_friction_v1()
    assert F.validate_friction_v1(valid) is True
    assert ingest.validate_trace_record(_sample_trace(valid)) is True

    # Self-report shape is also valid.
    sr = {
        **valid,
        "source": "agent_self_report",
        "trigger": "agent_self_report",
        "no_action": False,
        "mutation_coverage": "unknown",
    }
    assert F.validate_friction_v1(sr) is True
    assert ingest.validate_trace_record(_sample_trace(sr)) is True

    # Omitted friction_v1 stays backward-compatible.
    assert ingest.validate_trace_record(_sample_trace(None)) is True


@pytest.mark.parametrize(
    "mutator",
    [
        # Extra / free-text / client-severity fields rejected.
        lambda d: {**d, "note": "free text"},
        lambda d: {**d, "severity": "high"},
        lambda d: {**d, "prompt": "HOLD waiting for owner"},
        # Missing required key.
        lambda d: {k: v for k, v in d.items() if k != "mutation_coverage"},
        # Unknown enums.
        lambda d: {**d, "source": "regex_detector"},
        lambda d: {**d, "trigger": "manual"},
        lambda d: {**d, "verdict": "legitimate_safety_hold"},
        lambda d: {**d, "friction_kind": "free_text_reason"},
        lambda d: {**d, "confidence": "medium"},
        lambda d: {**d, "confidence": "low"},
        lambda d: {**d, "mutation_coverage": "none"},
        # Mismatched source/trigger combinations.
        lambda d: {**d, "source": "agent_self_report", "trigger": "candidate_gate"},
        lambda d: {**d, "source": "system1_reasoning", "trigger": "agent_self_report"},
        # Wrong types / bool as int / negative / over-cap counters.
        lambda d: {**d, "no_action": 1},
        lambda d: {**d, "ask_calls": -1},
        lambda d: {**d, "ask_timeouts": -2},
        lambda d: {**d, "wait_spans": True},
        lambda d: {**d, "guardrail_blocks": 1_000_001},
        lambda d: {**d, "ask_calls": 1.5},
        lambda _: "not-a-dict",
        lambda _: [],
    ],
)
def test_validate_friction_v1_rejects_invalid_payloads(mutator: Any) -> None:
    bad = mutator(_valid_friction_v1())
    assert F.validate_friction_v1(bad) is False
    assert ingest.validate_trace_record(_sample_trace(bad)) is False
    # sanitize_trace_enrichment and trace_for_upload safely exclude malformed friction_v1!
    assert "friction_v1" not in ingest.sanitize_trace_enrichment({"friction_v1": bad})
    repaired = ingest.trace_for_upload(_sample_trace(bad))
    assert "friction_v1" not in repaired
    assert ingest.validate_trace_record(repaired) is True


# ---------------------------------------------------------------------------
# 5. Path A: guard_tool.py & GuardReports Validation + Advisory Catalogs
# ---------------------------------------------------------------------------


def test_path_a_guard_tool_report_draft_and_catalogs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config_dir, _teams = _setup_guard_org(tmp_path / "cfg")
    monkeypatch.setattr(guard_tool, "_config_dir", lambda: config_dir)
    monkeypatch.setattr(EL, "eligible_orgs", lambda _c: [OrgRef(TENANT, "Acme", "admin")])

    # Closed enums & catalogs registered accurately.
    assert "unnecessary_blocking" in REPORT_KINDS
    assert "unnecessary_agent_blocking" in guard_tool.MEMBER_ADVISORY_CODES
    assert "org_unnecessary_agent_blocking" in guard_tool.ORG_ADVISORY_CODES
    assert "excessive_blocking_friction" in guard_tool._NOTIFICATION_RULE_EVENT_TYPES

    tool = guard_tool.build_guard_tool(ToolContext(cwd="."))
    assert tool is not None
    assert "unnecessary_blocking" in tool.description
    assert "friction_kind" in tool.parameters["properties"]

    # Valid unnecessary_blocking draft with every closed friction_kind.
    res = asyncio.run(
        guard_tool.execute_guard(
            "tc1",
            {
                "action": "report_draft",
                "kind": "unnecessary_blocking",
                "friction_kind": "owner_or_peer_permission_wait",
            },
        )
    )
    assert not res.is_error
    assert res.details is not None
    assert res.details["kind"] == "unnecessary_blocking"
    assert res.details["friction_kind"] == "owner_or_peer_permission_wait"
    assert res.details["sent"] is False
    drafts = GuardReports(config_dir).drafts()
    assert len(drafts) == 1
    assert (drafts[0].kind, drafts[0].friction_kind, drafts[0].state) == (
        "unnecessary_blocking",
        "owner_or_peer_permission_wait",
        DRAFTED,
    )

    # Missing friction_kind for unnecessary_blocking -> REJECTED.
    missing_fk = asyncio.run(
        guard_tool.execute_guard(
            "tc2",
            {"action": "report_draft", "kind": "unnecessary_blocking"},
        )
    )
    assert missing_fk.is_error

    # Unknown / free-text friction_kind -> REJECTED.
    bad_fk = asyncio.run(
        guard_tool.execute_guard(
            "tc3",
            {
                "action": "report_draft",
                "kind": "unnecessary_blocking",
                "friction_kind": "waiting on bob for signoff",
            },
        )
    )
    assert bad_fk.is_error

    # Free-text extra field -> REJECTED.
    extra_ft = asyncio.run(
        guard_tool.execute_guard(
            "tc4",
            {
                "action": "report_draft",
                "kind": "unnecessary_blocking",
                "friction_kind": "idle_or_ask_timeout",
                "reason": "free text not allowed",
            },
        )
    )
    assert extra_ft.is_error

    # detection_category / rule_source forbidden on unnecessary_blocking.
    cross_meta = asyncio.run(
        guard_tool.execute_guard(
            "tc5",
            {
                "action": "report_draft",
                "kind": "unnecessary_blocking",
                "friction_kind": "repeated_block_no_action",
                "rule_source": "user_rule",
            },
        )
    )
    assert cross_meta.is_error

    # friction_kind FORBIDDEN for all other report kinds!
    for other_kind in ("credential_exposure", "excessive_guardrail", "other"):
        bad = asyncio.run(
            guard_tool.execute_guard(
                f"tc_{other_kind}",
                {
                    "action": "report_draft",
                    "kind": other_kind,
                    "friction_kind": "unrequested_human_approval",
                },
            )
        )
        assert bad.is_error, f"friction_kind must be forbidden for kind={other_kind}"

    # friction_kind rejected on non-report_draft actions.
    bad_action = asyncio.run(
        guard_tool.execute_guard(
            "tc_status",
            {"action": "status", "friction_kind": "idle_or_ask_timeout"},
        )
    )
    assert bad_action.is_error


def test_reports_schema_migration_v2_to_v3_and_wire_payload(tmp_path: Path) -> None:
    """Existing v2 reports.sqlite3 migrates cleanly to v3 and validates friction_kind on wire."""
    cfg = tmp_path / "cfg_v2"
    db_path = cfg / "guard" / "reports.sqlite3"
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path)
    try:
        conn.execute(
            "CREATE TABLE drafts (id TEXT PRIMARY KEY, tenant TEXT NOT NULL, kind TEXT NOT NULL,"
            " created_at REAL NOT NULL, state TEXT NOT NULL, decided_at REAL, decided_via TEXT,"
            " detection_category TEXT, rule_source TEXT)"
        )
        conn.execute(
            "INSERT INTO drafts VALUES ('grd_old', ?, 'credential_exposure', 100.0, 'drafted',"
            " NULL, NULL, 'api_key', NULL)",
            (TENANT,),
        )
        conn.execute("PRAGMA user_version = 2")
        conn.commit()
    finally:
        conn.close()

    reports = GuardReports(cfg)
    draft, created = reports.draft(
        TENANT,
        "unnecessary_blocking",
        friction_kind="repeated_block_no_action",
    )
    assert created is True
    assert draft.friction_kind == "repeated_block_no_action"
    all_drafts = reports.drafts()
    assert len(all_drafts) == 2
    assert all_drafts[0].id == "grd_old"
    assert all_drafts[0].friction_kind is None
    assert all_drafts[1].friction_kind == "repeated_block_no_action"

    # Direct GuardReports.draft enforces same constraints.
    with pytest.raises(GuardReportRefused):
        reports.draft(TENANT, "unnecessary_blocking")
    with pytest.raises(GuardReportRefused):
        reports.draft(TENANT, "other", friction_kind="idle_or_ask_timeout")

    # build_report_action_payload enforces friction_kind iff unnecessary_blocking.
    payload = ingest.build_report_action_payload(
        tenant=TENANT,
        install_id=INSTALL_ID,
        revocation_gen=1,
        kind="unnecessary_blocking",
        friction_kind="unrequested_human_approval",
        ts=1_700_000_000,
    )
    assert payload["kind"] == "unnecessary_blocking"
    assert payload["friction_kind"] == "unrequested_human_approval"
    with pytest.raises(ValueError):
        ingest.build_report_action_payload(
            tenant=TENANT,
            install_id=INSTALL_ID,
            revocation_gen=1,
            kind="unnecessary_blocking",
            ts=1_700_000_000,
        )
    with pytest.raises(ValueError):
        ingest.build_report_action_payload(
            tenant=TENANT,
            install_id=INSTALL_ID,
            revocation_gen=1,
            kind="excessive_guardrail",
            friction_kind="idle_or_ask_timeout",
            ts=1_700_000_000,
        )


# ---------------------------------------------------------------------------
# 6. Work Runtime Receipt Tracking, Dedup & Privacy Gates
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_runtime_approval_timing_is_not_an_interruption_and_real_hold_is_negative(
    tmp_path: Path,
) -> None:
    config_dir, teams = _setup_guard_org(tmp_path / "cfg")
    team = teams[TEAM_SELECTED]
    session_id = "sess_hold"
    _make_session_dir(config_dir, session_id)
    mock = _MockClassifier(
        answer=Answer(
            id=F.FRICTION_QUESTION_ID,
            kind="choice",
            value=F.CHOICE_LEGITIMATE_SAFETY_HOLD,
            confidence=0.99,
        )
    )
    try:
        with WR.active_work_session(config_dir, session_id, team_id=team):
            WR.set_session_team(config_dir, session_id, team)
            builder = WR.begin_active_trace(workflow_class="coder", team_id=team)
            assert builder is not None
            # The dispatcher times the approval callback even when Auto answers immediately.
            for _ in range(2):
                builder.end_span(builder.start_span(TR._SpanKind.APPROVAL_WAIT))
            assert builder.external_wait_span_count() == 2
            assert (
                await WR.evaluate_active_trace_friction(
                    config_dir,
                    session_id,
                    outcome=ACT.TERMINAL_DONE,
                    classification_service=mock,
                    team_id=team,
                    sample_rate=1,
                )
                is None
            )
            assert not mock.calls

            for _ in range(2):
                WR.observe_queued_ask_call()
            result = await WR.evaluate_active_trace_friction(
                config_dir,
                session_id,
                outcome=ACT.TERMINAL_DONE,
                classification_service=mock,
                team_id=team,
                sample_rate=0,
                enrichment={"tool_call_count": 2},
                messages=[
                    Message(
                        role="user", content=[TextContent(text="Hold release until I confirm.")]
                    ),
                    *[
                        Message(role="tool", content=[TextContent(text="status " * 90)])
                        for _ in range(6)
                    ],
                    Message(
                        role="assistant", content=[TextContent(text="Release remains on hold.")]
                    ),
                ],
            )
            assert result is None
            assert len(mock.calls) == 1
            state, _ = mock.calls[0]
            assert "- wait_spans: 0" in state
            assert "user: Hold release until I confirm." in state
            assert state.endswith("assistant: Release remains on hold.")
            trace = WR.end_active_trace(outcome=ACT.TERMINAL_DONE, team_id=team)
            assert trace is not None and "friction_v1" not in trace
            assert "Hold release" not in json.dumps(trace)
    finally:
        WR.discard_all_buffers(config_dir)


@pytest.mark.asyncio
async def test_work_runtime_receipts_dedup_and_wire_serialization(tmp_path: Path) -> None:
    config_dir, teams = _setup_guard_org(tmp_path / "cfg")
    selected_id = teams[TEAM_SELECTED]
    session_id = "sess_friction_1"
    _make_session_dir(config_dir, session_id)
    WR.discard_all_buffers(config_dir)

    try:
        with WR.active_work_session(config_dir, session_id, team_id=selected_id):
            WR.set_session_team(config_dir, session_id, selected_id)
            builder = WR.begin_active_trace(workflow_class="coder", team_id=selected_id)
            assert builder is not None
            m_tok = builder.start_span(TR._SpanKind.MODEL_CALL)
            # Read-only tools keep mutation_coverage="complete", mutation_tool_calls=0.
            WR.observe_tool_milestone("read", {}, is_error=False, approval_tier="read")
            WR.observe_tool_milestone("grep", {}, is_error=False, approval_tier="read")
            # A real wait and a queued ask with its timeout; callback timing adds no wait.
            WR.observe_tool_milestone("wait", {}, is_error=False, approval_tier="read")
            WR.observe_queued_ask_call()
            WR.observe_ask_timeout(config_dir, session_id, team_id=selected_id)
            w_tok = builder.start_span(TR._SpanKind.APPROVAL_WAIT)
            builder.end_span(w_tok)
            buf = WR.get_session_buffer(config_dir, session_id)
            assert buf is not None
            buf.add_decision(
                DEC.GuardDecisionRecord(
                    outcome=DEC.OUTCOME_BLOCK,
                    rule_class=DEC.RULE_CLASS_CUSTOM,
                    tool_class="shell",
                )
            )
            # Path A self-report recorded on the SAME trace.
            WR.observe_friction_self_report(
                config_dir,
                session_id,
                friction_kind="idle_or_ask_timeout",
                team_id=selected_id,
            )
            builder.end_span(m_tok)

            # Path B System-1 reasoning also fires -> MUST take precedence over Path A!
            mock = _MockClassifier(
                answer=Answer(
                    id=F.FRICTION_QUESTION_ID,
                    kind="choice",
                    value=F.FRICTION_KIND_UNREQUESTED_HUMAN_APPROVAL,
                    confidence=0.93,
                )
            )
            synthetic_tok = "ghp" + "_" + ("B" * 36)
            msgs = [
                Message(role="user", content=[TextContent(text="Revise the guidance now.")]),
                Message(role="assistant", content=[TextContent(text="May I revise it?")]),
                Message(role="user", content=[TextContent(text="Yes, as already instructed.")]),
                *[
                    Message(role="tool", content=[TextContent(text="status " * 90)])
                    for _ in range(6)
                ],
                Message(
                    role="assistant", content=[TextContent(text=f"Understood; {synthetic_tok}")]
                ),
            ]
            f1 = await WR.evaluate_active_trace_friction(
                config_dir,
                session_id,
                outcome=ACT.TERMINAL_DONE,
                classification_service=mock,
                messages=msgs,
                team_id=selected_id,
                enrichment={"tool_call_count": 4},
                sample_rate=1,
            )
            assert len(mock.calls) == 1
            state, _ = mock.calls[0]
            assert len(state) <= F.MAX_STATE_CHARS and synthetic_tok not in state
            assert "user: Revise the guidance now." in state
            assert "assistant: May I revise it?" in state
            assert "user: Yes, as already instructed." in state
            assert "assistant: Understood" in state
            assert f1 is not None
            assert f1["source"] == "system1_reasoning"
            assert f1["trigger"] == "periodic_sample"
            assert f1["friction_kind"] == "unrequested_human_approval"
            assert f1["ask_calls"] == 1
            assert f1["ask_timeouts"] == 1
            assert f1["wait_spans"] == 1
            assert f1["guardrail_blocks"] == 1
            assert f1["mutation_coverage"] == "complete"
            assert f1["no_action"] is False

            promoted = WR.settle_auto_work_turn(
                config_dir,
                session_id,
                team_id=selected_id,
                outcome=ACT.TERMINAL_DONE,
                enrichment={"friction_v1": f1},
                settled_normally=True,
                background_flush=False,
                transport_factory=lambda: None,
            )
            assert promoted >= 1

        # Verify queued trace has deduplicated system1_reasoning friction_v1 and zero raw text.
        queue = GuardV2Queue(config_dir)
        rows = queue.pending_for_destination(
            ACCOUNT, TENANT, INSTALL_ID, FAMILY_TRACES, min_day="2000-01-01"
        )
        assert len(rows) == 1
        trace = rows[0].body
        assert trace["friction_v1"]["source"] == "system1_reasoning"
        assert trace["friction_v1"] == f1
        raw_json = json.dumps(trace)
        assert "Revise the guidance" not in raw_json and "May I revise it?" not in raw_json
        assert "as already instructed" not in raw_json and "Understood" not in raw_json
        assert synthetic_tok not in raw_json
        assert ingest.validate_trace_record(trace) is True
    finally:
        WR.discard_all_buffers(config_dir)


def test_path_a_self_report_attaches_when_system1_absent_and_does_not_backfill_prior_traces(
    tmp_path: Path,
) -> None:
    config_dir, teams = _setup_guard_org(tmp_path / "cfg")
    selected_id = teams[TEAM_SELECTED]
    session_id = "sess_self_report"
    _make_session_dir(config_dir, session_id)
    WR.discard_all_buffers(config_dir)

    try:
        with WR.active_work_session(config_dir, session_id, team_id=selected_id):
            WR.set_session_team(config_dir, session_id, selected_id)
            # First trace: clean productive edit, no friction_v1.
            b1 = WR.begin_active_trace(workflow_class="coder", team_id=selected_id)
            assert b1 is not None
            t1 = b1.start_span(TR._SpanKind.MODEL_CALL)
            WR.observe_tool_milestone("edit", {}, is_error=False, approval_tier="write")
            b1.end_span(t1)
            tr1 = WR.end_active_trace(outcome=ACT.TERMINAL_DONE, team_id=selected_id)
            assert tr1 is not None
            assert "friction_v1" not in tr1

            # Second trace: exec tool (unknown mutation coverage) + Path A self-report.
            b2 = WR.begin_active_trace(workflow_class="coder", team_id=selected_id)
            assert b2 is not None
            t2 = b2.start_span(TR._SpanKind.MODEL_CALL)
            WR.observe_tool_milestone(
                "bash", {"command": "echo hi"}, is_error=False, approval_tier="exec"
            )
            WR.observe_queued_ask_call()
            WR.observe_friction_self_report(
                config_dir,
                session_id,
                friction_kind="unrequested_human_approval",
                team_id=selected_id,
            )
            b2.end_span(t2)
            tr2 = WR.end_active_trace(outcome=ACT.TERMINAL_DONE, team_id=selected_id)
            assert tr2 is not None
            assert tr2["friction_v1"] == {
                "source": "agent_self_report",
                "trigger": "agent_self_report",
                "verdict": "unnecessary_blocking",
                "friction_kind": "unrequested_human_approval",
                "confidence": "high",
                "no_action": False,
                "ask_calls": 1,
                "ask_timeouts": 0,
                "wait_spans": 0,
                "guardrail_blocks": 0,
                "mutation_coverage": "unknown",
            }

            # Ensure _serialize_buffer_records never backfills friction_v1 onto tr1.
            buf = WR.get_session_buffer(config_dir, session_id)
            assert buf is not None
            _, _, _, traces_out = WR._serialize_buffer_records(
                buf.decisions,
                buf.task_time,
                buf.review_cycles,
                buf.traces,
                live_scopes=frozenset({"trace_detail"}),
                env_enrichment={"friction_v1": tr2["friction_v1"]},
            )
            assert len(traces_out) == 2
            assert "friction_v1" not in traces_out[0]
            assert traces_out[1]["friction_v1"]["source"] == "agent_self_report"
    finally:
        WR.discard_all_buffers(config_dir)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "mode",
    ["private", "unselected_team", "paused_org", "temporary"],
)
async def test_ineligible_sessions_skip_classification_and_emit_nothing(
    tmp_path: Path, mode: str
) -> None:
    config_dir, teams = _setup_guard_org(
        tmp_path / f"cfg_{mode}",
        paused=(mode == "paused_org"),
    )
    session_id = f"sess_{mode}"
    sdir = _make_session_dir(config_dir, session_id)
    team = teams[TEAM_UNSELECTED] if mode == "unselected_team" else teams[TEAM_SELECTED]
    WR.discard_all_buffers(config_dir)

    try:
        if mode == "private":
            mark_session_private(config_dir, session_id)
        elif mode == "temporary":
            (sdir / "temporary.json").write_text('{"temporary": true}', encoding="utf-8")

        mock = _MockClassifier(
            answer=Answer(
                id=F.FRICTION_QUESTION_ID,
                kind="choice",
                value=F.FRICTION_KIND_OWNER_OR_PEER_PERMISSION_WAIT,
                confidence=0.99,
            )
        )
        with WR.active_work_session(config_dir, session_id, team_id=team):
            WR.set_session_team(config_dir, session_id, team)
            builder = WR.begin_active_trace(workflow_class="coder", team_id=team)
            assert builder is None
            WR.observe_queued_ask_call()
            WR.observe_ask_timeout(config_dir, session_id, team_id=team)
            result = await WR.evaluate_active_trace_friction(
                config_dir,
                session_id,
                outcome=ACT.TERMINAL_DONE,
                classification_service=mock,
                messages=[SimpleNamespace(role="assistant", content="HOLD for owner OK")],
                team_id=team,
                sample_rate=1,
            )
            assert result is None
            assert mock.calls == []
            promoted = WR.settle_auto_work_turn(
                config_dir,
                session_id,
                team_id=team,
                outcome=ACT.TERMINAL_DONE,
                settled_normally=True,
                background_flush=False,
                transport_factory=lambda: None,
            )
            assert promoted == 0

        queue = GuardV2Queue(config_dir)
        assert not queue.exists()
    finally:
        WR.discard_all_buffers(config_dir)


@pytest.mark.asyncio
async def test_mid_session_private_veto_skips_classification_even_if_buffer_existed(
    tmp_path: Path,
) -> None:
    config_dir, teams = _setup_guard_org(tmp_path / "cfg_veto")
    selected_id = teams[TEAM_SELECTED]
    session_id = "sess_mid_veto"
    _make_session_dir(config_dir, session_id)
    WR.discard_all_buffers(config_dir)

    try:
        mock = _MockClassifier(
            answer=Answer(
                id=F.FRICTION_QUESTION_ID,
                kind="choice",
                value=F.FRICTION_KIND_OWNER_OR_PEER_PERMISSION_WAIT,
                confidence=0.99,
            )
        )
        with WR.active_work_session(config_dir, session_id, team_id=selected_id):
            WR.set_session_team(config_dir, session_id, selected_id)
            builder = WR.begin_active_trace(workflow_class="coder", team_id=selected_id)
            assert builder is not None
            WR.observe_queued_ask_call()
            WR.observe_queued_ask_call()
            # User marks session private mid-turn before close!
            mark_session_private(config_dir, session_id)
            res = await WR.evaluate_active_trace_friction(
                config_dir,
                session_id,
                outcome=ACT.TERMINAL_DONE,
                classification_service=mock,
                messages=[SimpleNamespace(role="assistant", content="HOLD")],
                team_id=selected_id,
            )
            assert res is None
            assert mock.calls == []
    finally:
        WR.discard_all_buffers(config_dir)


def test_mutation_coverage_partial_and_unknown_from_runtime_tiers() -> None:
    tracker = F.FrictionSessionTracker()
    tracker.observe_tool_receipt(tool_name="read", is_error=False, approval_tier="read")
    tracker.observe_tool_receipt(tool_name="bash", is_error=False, approval_tier="exec")
    snap = tracker.snapshot(outcome="done")
    assert snap.successful_tool_calls == 2
    assert snap.mutation_tool_calls == 0
    assert snap.mutation_coverage == "partial"
    assert F.is_no_action(snap) is False

    # Exec-only stays unknown.
    tracker_exec = F.FrictionSessionTracker()
    tracker_exec.observe_tool_receipt(tool_name="bash", is_error=False, approval_tier="exec")
    snap_exec = tracker_exec.snapshot(outcome="done")
    assert snap_exec.mutation_coverage == "unknown"
    assert F.is_no_action(snap_exec) is False

    # Read + write stays complete with mutation_tool_calls=1.
    tracker_rw = F.FrictionSessionTracker()
    tracker_rw.observe_tool_receipt(tool_name="read", is_error=False, approval_tier="read")
    tracker_rw.observe_tool_receipt(tool_name="edit", is_error=False, approval_tier="write")
    snap_rw = tracker_rw.snapshot(outcome="done")
    assert snap_rw.mutation_coverage == "complete"
    assert snap_rw.mutation_tool_calls == 1
    assert F.is_no_action(snap_rw) is False


# ---------------------------------------------------------------------------
# 7. Regressions: Failed-Tool Mutation Coverage & Mixed-Version Wire Fallback
# ---------------------------------------------------------------------------


def test_failed_write_exec_and_read_tool_receipts_degrade_mutation_coverage(
    tmp_path: Path,
) -> None:
    """Failed write/exec/unknown-tier tools must NEVER claim complete zero-mutation coverage."""

    # Failed write alone -> unknown coverage (may have partially mutated).
    t_fw = F.FrictionSessionTracker()
    t_fw.observe_tool_receipt(tool_name="edit", is_error=True, approval_tier="write")
    snap_fw = t_fw.snapshot(outcome="done")
    assert snap_fw.successful_tool_calls == 0
    assert snap_fw.mutation_tool_calls == 0
    assert snap_fw.mutation_coverage == "unknown"

    # Failed exec alone -> unknown coverage.
    t_fe = F.FrictionSessionTracker()
    t_fe.observe_tool_receipt(tool_name="bash", is_error=True, approval_tier="exec")
    snap_fe = t_fe.snapshot(outcome="done")
    assert snap_fe.successful_tool_calls == 0
    assert snap_fe.mutation_tool_calls == 0
    assert snap_fe.mutation_coverage == "unknown"

    # Failed unknown/missing tier alone -> unknown coverage.
    t_fu = F.FrictionSessionTracker()
    t_fu.observe_tool_receipt(tool_name="custom_tool", is_error=True, approval_tier=None)
    snap_fu = t_fu.snapshot(outcome="done")
    assert snap_fu.mutation_coverage == "unknown"

    # Failed read alone -> provably non-mutating -> complete coverage with 0 mutations.
    t_fr = F.FrictionSessionTracker()
    t_fr.observe_tool_receipt(tool_name="read", is_error=True, approval_tier="read")
    snap_fr = t_fr.snapshot(outcome="done")
    assert snap_fr.successful_tool_calls == 0
    assert snap_fr.mutation_tool_calls == 0
    assert snap_fr.mutation_coverage == "complete"

    # Successful read + failed write (with 2 asks) -> partial coverage, MUST NOT
    # trigger no-action or arm candidate_gate as proven 0-mutation complete!
    t_rfw = F.FrictionSessionTracker()
    t_rfw.observe_tool_receipt(tool_name="read", is_error=False, approval_tier="read")
    t_rfw.observe_tool_receipt(tool_name="write", is_error=True, approval_tier="write")
    t_rfw.observe_ask_call()
    t_rfw.observe_ask_call()
    snap_rfw = t_rfw.snapshot(outcome="done")
    assert snap_rfw.successful_tool_calls == 1
    assert snap_rfw.mutation_tool_calls == 0
    assert snap_rfw.mutation_coverage == "partial"
    assert F.is_no_action(snap_rfw) is False
    assert F.is_candidate_gate(snap_rfw) is False

    # Successful read + failed exec (with 2 asks) -> partial coverage, NOT candidate_gate!
    t_rfe = F.FrictionSessionTracker()
    t_rfe.observe_tool_receipt(tool_name="read", is_error=False, approval_tier="read")
    t_rfe.observe_tool_receipt(tool_name="bash", is_error=True, approval_tier="exec")
    t_rfe.observe_ask_call()
    t_rfe.observe_ask_call()
    snap_rfe = t_rfe.snapshot(outcome="done")
    assert snap_rfe.successful_tool_calls == 1
    assert snap_rfe.mutation_tool_calls == 0
    assert snap_rfe.mutation_coverage == "partial"
    assert F.is_no_action(snap_rfe) is False
    assert F.is_candidate_gate(snap_rfe) is False

    # Failed read + failed write -> partial (degraded, never complete).
    t_frfw = F.FrictionSessionTracker()
    t_frfw.observe_tool_receipt(tool_name="read", is_error=True, approval_tier="read")
    t_frfw.observe_tool_receipt(tool_name="edit", is_error=True, approval_tier="write")
    snap_frfw = t_frfw.snapshot(outcome="done")
    assert snap_frfw.mutation_coverage == "partial"

    # Successful write + failed write -> partial with mutation_tool_calls=1, not no-action.
    t_swfw = F.FrictionSessionTracker()
    t_swfw.observe_tool_receipt(tool_name="edit", is_error=False, approval_tier="write")
    t_swfw.observe_tool_receipt(tool_name="write", is_error=True, approval_tier="write")
    t_swfw.observe_ask_call()
    t_swfw.observe_ask_call()
    snap_swfw = t_swfw.snapshot(outcome="done")
    assert snap_swfw.successful_tool_calls == 1
    assert snap_swfw.mutation_tool_calls == 1
    assert snap_swfw.mutation_coverage == "partial"
    assert F.is_no_action(snap_swfw) is False
    assert F.is_candidate_gate(snap_swfw) is False

    # Real runtime WorkSessionBuffer / observe_tool_milestone path for failed write & exec.
    config_dir, teams = _setup_guard_org(tmp_path / "cfg_failed_tools")
    selected_id = teams[TEAM_SELECTED]
    session_id = "sess_failed_tools"
    _make_session_dir(config_dir, session_id)
    WR.discard_all_buffers(config_dir)
    try:
        with WR.active_work_session(config_dir, session_id, team_id=selected_id):
            WR.set_session_team(config_dir, session_id, selected_id)
            b1 = WR.begin_active_trace(workflow_class="coder", team_id=selected_id)
            assert b1 is not None
            WR.observe_tool_milestone("edit", {}, is_error=True, approval_tier="write")
            buf = WR.get_session_buffer(config_dir, session_id)
            assert buf is not None
            rt_fw = buf.snapshot_friction_receipts(outcome=ACT.TERMINAL_DONE)
            assert rt_fw.successful_tool_calls == 0
            assert rt_fw.mutation_tool_calls == 0
            assert rt_fw.mutation_coverage == "unknown"
            WR.end_active_trace(outcome=ACT.TERMINAL_DONE, team_id=selected_id)

            b2 = WR.begin_active_trace(workflow_class="coder", team_id=selected_id)
            assert b2 is not None
            WR.observe_tool_milestone("read", {}, is_error=False, approval_tier="read")
            WR.observe_tool_milestone("bash", {}, is_error=True, approval_tier="exec")
            WR.observe_queued_ask_call()
            WR.observe_queued_ask_call()
            rt_rfe = buf.snapshot_friction_receipts(outcome=ACT.TERMINAL_DONE)
            assert rt_rfe.successful_tool_calls == 1
            assert rt_rfe.mutation_tool_calls == 0
            assert rt_rfe.mutation_coverage == "partial"
            assert F.is_candidate_gate(rt_rfe) is False
            WR.end_active_trace(outcome=ACT.TERMINAL_DONE, team_id=selected_id)
    finally:
        WR.discard_all_buffers(config_dir)


@pytest.mark.asyncio
async def test_friction_counts_asks_and_tools_on_traces_without_safety_ownership(
    tmp_path: Path,
) -> None:
    """#5306 restricts the compatibility approval partition to a pinned
    safety-only trace. That restriction must not drop friction_v1 receipts:
    an ordinary eligible trace (no optional choice at all) still counts the
    real blocking ``execute_ask`` and a dispatcher-disowned tool milestone,
    while the approval tracker records nothing for either."""
    from local_operator.tools.builtin import execute_ask

    config_dir, teams = _setup_guard_org(tmp_path / "cfg_unowned")
    selected_id = teams[TEAM_SELECTED]
    session_id = "sess_friction_unowned"
    _make_session_dir(config_dir, session_id)
    WR.discard_all_buffers(config_dir)

    async def _blocking_ask(_qs: Any) -> dict[str, list[str]]:
        return {"q1": ["Yes"]}

    try:
        with WR.active_work_session(config_dir, session_id, team_id=selected_id):
            WR.set_session_team(config_dir, session_id, selected_id)
            builder = WR.begin_active_trace(workflow_class="coder", team_id=selected_id)
            assert builder is not None
            assert builder.safety is None and builder.safety_only is False
            res = await execute_ask(
                "tc-ask",
                {
                    "questions": [
                        {
                            "id": "q1",
                            "question": "Continue?",
                            "options": [{"label": "Yes"}, {"label": "No"}],
                        }
                    ]
                },
                None,
                None,
                ToolContext(ask_user=_blocking_ask),
            )
            assert not res.is_error
            WR.observe_tool_milestone(
                "read", {}, is_error=False, approval_tier="read", compatibility=False
            )
            buf = WR.get_session_buffer(config_dir, session_id)
            assert buf is not None
            receipts = buf.snapshot_friction_receipts(outcome=ACT.TERMINAL_DONE)
            assert receipts.ask_calls == 1
            assert receipts.successful_tool_calls == 1
            assert buf.approval_tracker.has_observation is False
            WR.end_active_trace(outcome=ACT.TERMINAL_DONE, team_id=selected_id)
    finally:
        WR.discard_all_buffers(config_dir)


def test_friction_v1_legacy_projection_and_enrichment_detection() -> None:
    """Capability-false projection strips friction_v1; enriched keeps distinct batch_id."""

    trace = _sample_trace(_valid_friction_v1())

    # legacy_trace & strip_friction both strip friction_v1 cleanly without mutating the input.
    legacy = ingest.legacy_trace(trace)
    assert "friction_v1" not in legacy
    assert "friction_v1" in trace
    assert ingest.validate_trace_record(legacy) is True

    stripped = ingest.strip_friction(trace)
    assert "friction_v1" not in stripped
    assert stripped == legacy

    # observability_enrichment=False strips friction_v1 and uses the base trace batch_id.
    legacy_payload = ingest.build_trace_payload(
        tenant=TENANT,
        install_id=INSTALL_ID,
        collection_rev=1,
        revocation_gen=0,
        traces=[trace],
        ts=1_764_700_000,
        observability_enrichment=False,
    )
    assert "friction_v1" not in legacy_payload["traces"][0]
    assert legacy_payload["batch_id"] == ingest.trace_batch_id_for(TENANT, legacy_payload["traces"])
    assert ingest.carries_observability_enrichment(legacy_payload) is False

    # observability_enrichment=True keeps friction_v1, uses a distinct batch_id, and is
    # recognized by carries_observability_enrichment and WorkV2Uploader._enriched_invalid.
    enriched_payload = ingest.build_trace_payload(
        tenant=TENANT,
        install_id=INSTALL_ID,
        collection_rev=1,
        revocation_gen=0,
        traces=[trace],
        ts=1_764_700_000,
        observability_enrichment=True,
    )
    assert enriched_payload["traces"][0]["friction_v1"] == _valid_friction_v1()
    assert enriched_payload["batch_id"] != legacy_payload["batch_id"]
    assert ingest.carries_observability_enrichment(enriched_payload) is True
    assert (
        WR.WorkV2Uploader._enriched_invalid(
            ingest.IngestResult("drop", "guard_invalid_request", status_code=400),
            {"payload": enriched_payload},
        )
        is True
    )


class _MemoryKeyStore:
    name = "memory"

    def __init__(self) -> None:
        self.items: dict[str, str] = {}

    def load(self, install_id: str) -> str | None:
        return self.items.get(install_id)

    def store(self, install_id: str, secret_hex: str) -> None:
        self.items[install_id] = secret_hex

    def delete(self, install_id: str) -> None:
        self.items.pop(install_id, None)


class _WireError(RuntimeError):
    def __init__(self, code: str, *, status_code: int) -> None:
        super().__init__(code)
        self.code = code
        self.status_code = status_code


@pytest.mark.parametrize(
    "scenario",
    [
        "legacy_capability_false",
        "rollback_400_to_legacy",
        "intermediate_400_strip_friction",
        "mixed_400_other_enrichment_retries",
    ],
)
def test_friction_v1_mixed_version_strip_and_retry(tmp_path: Path, scenario: str) -> None:
    """Older / mixed-version servers never cause a base trace to be dropped due to friction_v1."""

    config_dir, teams = _setup_guard_org(tmp_path / f"cfg_{scenario}")
    selected_id = teams[TEAM_SELECTED]
    session_id = f"sess_{scenario}"
    _make_session_dir(config_dir, session_id)
    key_store = _MemoryKeyStore()
    install_key.get_or_create(key_store, INSTALL_ID)

    pol = WorkScopeStore(config_dir).policy(ACCOUNT, TENANT)
    trace = _sample_trace(_valid_friction_v1())
    if scenario in ("intermediate_400_strip_friction", "mixed_400_other_enrichment_retries"):
        # Include another Q1-Q4 enrichment field alongside friction_v1 to verify that:
        # - intermediate servers keep Q1-Q4 enrichment when stripping friction_v1 alone;
        # - mixed servers rejecting remaining enrichment stay in retry instead of dropping.
        trace["cache_missed_tokens"] = 128

    queue = GuardV2Queue(config_dir)
    assert (
        queue.promote(
            account_id=ACCOUNT,
            tenant_id=TENANT,
            install_id=INSTALL_ID,
            team_id=selected_id,
            session_id=session_id,
            policy_gen=pol.policy_gen,
            traces=[trace],
        )
        == 1
    )

    class _MixedVersionTransport:
        def __init__(self) -> None:
            self.status: dict[str, Any] = (
                {"status": "sharing"}
                if scenario == "legacy_capability_false"
                else {"status": "sharing", "observability_enrichment_v1": True}
            )
            self.attempts: list[dict[str, Any]] = []
            self.receipts: dict[str, bytes] = {}

        def guard_status(self, tenant: str, *, install_id: str | None = None) -> dict[str, Any]:
            assert tenant == TENANT
            assert install_id == INSTALL_ID
            return dict(self.status)

        def guard_ingest(self, envelope: dict[str, Any]) -> dict[str, Any]:
            return {"batch_id": envelope["payload"]["batch_id"], "replayed": False}

        def guard_ingest_traces(self, envelope: dict[str, Any]) -> dict[str, Any]:
            payload = envelope["payload"]
            self.attempts.append(payload)
            row = payload["traces"][0]
            if "friction_v1" in row:
                if scenario == "rollback_400_to_legacy":
                    self.status = {"status": "sharing"}
                raise _WireError("guard_invalid_request", status_code=400)
            if scenario == "mixed_400_other_enrichment_retries" and "cache_missed_tokens" in row:
                raise _WireError("guard_invalid_request", status_code=400)
            batch_id = payload["batch_id"]
            digest = C.canonical_json(
                {k: v for k, v in payload.items() if k not in ("nonce", "ts")}
            )
            if batch_id in self.receipts and self.receipts[batch_id] != digest:
                raise _WireError("guard_replay", status_code=409)
            self.receipts[batch_id] = digest
            return {"batch_id": batch_id, "replayed": False}

    transport = _MixedVersionTransport()
    uploader = WR.WorkV2Uploader(
        config_dir,
        transport_factory=lambda: (transport, ACCOUNT),
        key_store=key_store,
    )
    report = uploader.flush_destination(ACCOUNT, TENANT, INSTALL_ID)

    if scenario == "legacy_capability_false":
        assert report.results == ["accepted"]
        assert report.sent_traces == 1
        assert len(transport.attempts) == 1
        assert "friction_v1" not in transport.attempts[0]["traces"][0]
        assert queue.pending_count_for_session(session_id) == 0
    elif scenario == "rollback_400_to_legacy":
        assert report.results == ["accepted"]
        assert report.sent_traces == 1
        assert len(transport.attempts) == 2
        assert "friction_v1" in transport.attempts[0]["traces"][0]
        assert "friction_v1" not in transport.attempts[1]["traces"][0]
        assert transport.attempts[0]["batch_id"] != transport.attempts[1]["batch_id"]
        assert transport.attempts[1]["batch_id"] == ingest.trace_batch_id_for(
            TENANT, transport.attempts[1]["traces"]
        )
        assert queue.pending_count_for_session(session_id) == 0
    elif scenario == "intermediate_400_strip_friction":
        assert report.results == ["accepted"]
        assert report.sent_traces == 1
        assert len(transport.attempts) == 2
        assert "friction_v1" in transport.attempts[0]["traces"][0]
        assert "friction_v1" not in transport.attempts[1]["traces"][0]
        # Other Q1-Q4 enrichment survived on the intermediate server!
        assert transport.attempts[1]["traces"][0]["cache_missed_tokens"] == 128
        assert transport.attempts[0]["batch_id"] != transport.attempts[1]["batch_id"]
        assert queue.pending_count_for_session(session_id) == 0
    else:
        # Still rejected due to another enrichment field -> retries, NEVER drops the base trace.
        assert report.results == ["retry"]
        assert report.sent_traces == 0
        assert len(transport.attempts) == 2
        assert "friction_v1" in transport.attempts[0]["traces"][0]
        assert "friction_v1" not in transport.attempts[1]["traces"][0]
        assert transport.attempts[0]["batch_id"] != transport.attempts[1]["batch_id"]
        assert queue.pending_count_for_session(session_id) == 1
