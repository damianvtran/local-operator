"""S3: the background completion audit runs at clean turn end through the live seam.

One off-the-record warm-fork request (``purpose="completion_audit"``) over the
warm prefix, from the proof-gated manifest/verdict machinery
(``_post_mutation_verify_continuation``). Driven through the real ``Session``,
agent loop and ``SessionStreamFn`` admission path with only the provider
scripted:

* PASS / fail-open writes nothing — no transcript row, no injection, no budget.
* A proven REPAIR/VERIFY gap injects the handoff as a ``harness_injected``
  follow-up and installs the existing repair budget.
* A verdict that went stale while the fork ran (the operator typed, a newer
  turn started, the prefix moved) is dropped silently.
* The audit is latched 1/turn.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from local_operator.compaction.cutpoint import (
    RENDERED_INJECTION_KEY,
    is_harness_injection,
)
from local_operator.harness.completion_gate import (
    POST_MUTATION_VERIFY_GATE_BUDGET_REQUESTS,
)
from local_operator.harness.types import ChatRequest, Message
from local_operator.session.session import Session
from local_operator.session.transcript import Transcript
from tests.unit.session.test_scoped_request_budgets import ForkableBudgetStream
from tests.unit.session.test_warm_fork_evidence_auditor import (
    ANTHROPIC_MODEL,
    _make_workspace_tools,
    _text_turn,
    _tool_turn,
)

_REPAIR_JSON = json.dumps(
    {
        "verdict": "REPAIR",
        "gaps": [
            {
                "requirement": "Speaker notes must list Jane Doe",
                "status": "CONTRADICTED",
                "evidence": (
                    "Read output of src.txt showed Jane Doe while out.txt wrote James Park."
                ),
                "target": "out.txt",
                "check": "read out.txt and verify Jane Doe",
            }
        ],
    }
)

_PASS_JSON = '{"verdict": "PASS", "gaps": []}'

#: Phrases that only ever live inside the audit prompt or its handoff.
_AUDIT_MARKS = ("Read-only evidence audit", "EVIDENCE", "[CONTRADICTED]", "BEFORE editing")


@pytest.fixture
def _wev_off(monkeypatch: pytest.MonkeyPatch) -> None:
    """Isolate S3 from the in-session WEV gate (S5 retires it for interactive turns).

    Only the tests that drive a full ``prompt()`` request it; the default-path
    tests below leave WEV enabled on purpose (a stub here hid MAJOR-1).
    """
    monkeypatch.setattr(Session, "_can_run_warm_evidence_verify", lambda _self: False)


def _has_wev_prompt(req: ChatRequest) -> bool:
    """Whether this request carries the in-session WEV gate's injected prompt.

    Checked over the whole request, not just the last user message: the gate's
    budget notices (e.g. "1 tool request remaining") arrive as later user
    messages while the gate prompt stays in context.
    """
    return any(_WEV_PROMPT_MARK in (getattr(m, "text", "") or "") for m in req.messages)


def _build_session(tmp_path: Path, reply: Any, *, name: str = "audit") -> Session:
    ws = tmp_path / f"ws_{name}"
    ws.mkdir(parents=True, exist_ok=True)
    (ws / "src.txt").write_text("CEO = Jane Doe\n", encoding="utf-8")
    sess = Session(
        model=ANTHROPIC_MODEL,
        stream_fn=ForkableBudgetStream(reply),
        tools=_make_workspace_tools(ws),
        transcript=Transcript(tmp_path / f"t_{name}"),
        cwd=str(ws),
        system_blocks_provider=lambda: ["stable", "env"],
    )
    sess.set_completion_verification("auto", strategy="deterministic")
    return sess


def _setup_reply(step: int) -> list[Any]:
    """The qualifying turn body: 10 reads + 1 write + final prose (audit-eligible)."""
    if step <= 9:
        return _tool_turn("read", {"path": "src.txt"}, call_id=f"r{step}")
    if step == 10:
        return _tool_turn("write", {"path": "out.txt", "content": "v1\n"}, call_id="w1")
    return _text_turn("Final clean answer M_last.")


def _mark_texts(sess: Session) -> list[str]:
    return [
        m.text or ""
        for m in sess._context.messages
        if isinstance(m, Message) and any(mark in (m.text or "") for mark in _AUDIT_MARKS)
    ]


@pytest.mark.asyncio
async def test_pass_writes_nothing_and_injects_nothing(tmp_path: Path, _wev_off: None) -> None:
    step = 0
    audit_requests: list[ChatRequest] = []

    def reply(req: ChatRequest) -> list[Any]:
        nonlocal step
        if req.purpose == "completion_audit":
            audit_requests.append(req)
            return _text_turn(_PASS_JSON)
        step += 1
        return _setup_reply(step)

    sess = _build_session(tmp_path, reply)
    try:
        await sess.prompt("Sync out.txt with src.txt.")
        # One no-tools warm request, and NOTHING else: no extra main-loop turn.
        assert step == 11
        assert len(audit_requests) == 1
        assert audit_requests[0].tool_choice == "auto"
        assert audit_requests[0].purpose == "completion_audit"
        # No injection, no transcript row.
        assert _mark_texts(sess) == []
        assert not any(
            "Read-only evidence audit" in e.to_json() for e in sess._transcript.live_entries()
        )
        last = sess._context.messages[-1]
        assert getattr(last, "text", None) == "Final clean answer M_last."
        tel = sess.completion_verification_telemetry
        assert tel["evidence_audit_ran"] is True
        assert tel["evidence_audit_verdict"] == "PASS"
        assert tel["evidence_audit_outcome"] == "pass"
        assert tel["post_mutation_verify_triggered"] is False
        assert sess._scoped_request_budgets == []
        # Latched 1/turn: re-entering at the same turn end never forks again.
        assert await sess._background_completion_audit_continuation() == []
        assert len(audit_requests) == 1
    finally:
        await sess.dispose()


@pytest.mark.asyncio
async def test_proven_gap_injects_harness_followup_and_repair_budget(
    tmp_path: Path, _wev_off: None
) -> None:
    step = 0
    audit_requests: list[ChatRequest] = []
    handoff_text = ""

    def reply(req: ChatRequest) -> list[Any]:
        nonlocal step, handoff_text
        if req.purpose == "completion_audit":
            audit_requests.append(req)
            return _text_turn(_REPAIR_JSON)
        step += 1
        if step <= 11:
            return _setup_reply(step)
        if step == 12:
            handoff_text = req.messages[-1].text or ""
            return _tool_turn(
                "write", {"path": "out.txt", "content": "CEO = Jane Doe\n"}, call_id="fix"
            )
        return _text_turn("Fixed out.txt to Jane Doe.")

    sess = _build_session(tmp_path, reply, name="repair")
    try:
        await sess.prompt("Sync out.txt with src.txt.")
        assert len(audit_requests) == 1
        # The handoff landed as a harness_injected follow-up (existing gate seam).
        assert "[CONTRADICTED]" in handoff_text
        assert "BEFORE editing anything" in handoff_text
        injected = [
            m
            for m in sess._context.messages
            if isinstance(m, Message)
            and m.role == "user"
            and is_harness_injection(m)
            and "[CONTRADICTED]" in (m.text or "")
        ]
        assert len(injected) == 1
        assert (injected[0].provider_payload or {}).get(RENDERED_INJECTION_KEY) is True
        # The existing repair budget was installed and later uninstalled.
        tel = sess.completion_verification_telemetry
        assert tel["evidence_audit_verdict"] == "REPAIR"
        assert tel["evidence_audit_outcome"] == "repair"
        assert tel["post_mutation_verify_triggered"] is True
        assert sess._scoped_request_budgets == []
        assert (tmp_path / "ws_repair" / "out.txt").read_text(
            encoding="utf-8"
        ) == "CEO = Jane Doe\n"
    finally:
        await sess.dispose()


@pytest.mark.asyncio
async def test_operator_steer_during_fork_drops_the_verdict(tmp_path: Path, _wev_off: None) -> None:
    step = 0
    audit_requests: list[ChatRequest] = []
    installed: list[Any] = []
    holder: dict[str, Session] = {}

    def reply(req: ChatRequest) -> list[Any]:
        nonlocal step
        if req.purpose == "completion_audit":
            audit_requests.append(req)
            # The operator types while the fork is in flight.
            holder["sess"].steer("Stop: explain the plan first.")
            return _text_turn(_REPAIR_JSON)
        step += 1
        if step <= 11:
            return _setup_reply(step)
        return _text_turn("Explained.")

    sess = _build_session(tmp_path, reply, name="steer")
    holder["sess"] = sess
    orig_install = sess.install_scoped_request_budget

    def record(budget: Any) -> Any:
        installed.append(budget)
        return orig_install(budget)

    sess.install_scoped_request_budget = record  # type: ignore[method-assign]
    try:
        await sess.prompt("Sync out.txt with src.txt.")
        assert len(audit_requests) == 1
        # Dropped silently: no handoff, no repair budget.
        assert [m for m in _mark_texts(sess) if "[CONTRADICTED]" in m] == []
        assert [b for b in installed if b.scope == "post-mutation-verify-gate"] == []
        tel = sess.completion_verification_telemetry
        assert tel["evidence_audit_verdict"] == "PASS"
        assert tel["evidence_audit_outcome"] == "fail_open_stale_operator_steer"
        assert tel["post_mutation_verify_triggered"] is False
    finally:
        await sess.dispose()


@pytest.mark.asyncio
async def test_moved_epoch_and_moved_prefix_drop_the_verdict(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A verdict bound to a turn/prefix that moved while the fork ran is discarded."""

    def usable_session(name: str) -> Session:
        sess = _build_session(tmp_path, lambda _r: _text_turn(_PASS_JSON), name=name)
        monkeypatch.setattr(sess, "_completion_turn_ended_cleanly", lambda: True)
        ledger = sess._ensure_turn_artifact_ledger()
        sess._turn_executed_tool_calls = 12
        ledger._file_mutation_count = 3
        ledger._step_seq = 11
        (tmp_path / f"ws_{name}" / "out.txt").write_text("v1\n", encoding="utf-8")
        ledger._add_mutated_file("out.txt", explicit=True, step_seq=11, direct_write_seq=11)
        return sess

    # 1. A newer turn started while the fork ran (turn epoch moved).
    s_turn = usable_session("epoch")
    epoch_before = s_turn._generation

    async def fork_new_turn(*_a: Any, **_kw: Any) -> str:
        s_turn._generation += 1
        return _REPAIR_JSON

    monkeypatch.setattr(s_turn, "_complete_warm_fork", fork_new_turn)
    try:
        assert await s_turn._background_completion_audit_continuation() == []
        assert s_turn._generation == epoch_before + 1
        assert s_turn.completion_verification_telemetry["evidence_audit_outcome"] == (
            "fail_open_stale_turn"
        )
        assert s_turn._turn_in_post_mutation_verify is False
        assert s_turn._scoped_request_budgets == []
    finally:
        await s_turn.dispose()

    # 2. The prefix moved while the fork ran (compaction/append rewrote history).
    s_prefix = usable_session("prefix")

    async def fork_changed_prefix(*_a: Any, **_kw: Any) -> str:
        s_prefix._context.messages.append(Message.user("a late note"))
        return _REPAIR_JSON

    monkeypatch.setattr(s_prefix, "_complete_warm_fork", fork_changed_prefix)
    try:
        assert await s_prefix._background_completion_audit_continuation() == []
        assert s_prefix.completion_verification_telemetry["evidence_audit_outcome"] == (
            "fail_open_stale_prefix"
        )
        assert s_prefix._turn_in_post_mutation_verify is False
        assert s_prefix._scoped_request_budgets == []
    finally:
        await s_prefix.dispose()


@pytest.mark.asyncio
async def test_background_audit_keeps_the_existing_repair_budget_size(
    tmp_path: Path, _wev_off: None
) -> None:
    """The installed repair budget is the existing 8-request post-mutation gate budget."""
    step = 0
    budgets: list[Any] = []

    def reply(req: ChatRequest) -> list[Any]:
        nonlocal step
        if req.purpose == "completion_audit":
            return _text_turn(_REPAIR_JSON)
        step += 1
        if step <= 11:
            return _setup_reply(step)
        if step == 12:
            return _tool_turn("read", {"path": "out.txt"}, call_id="chk")
        return _text_turn("Checked.")

    sess = _build_session(tmp_path, reply, name="budget")
    orig_install = sess.install_scoped_request_budget

    def record(budget: Any) -> Any:
        budgets.append(budget)
        return orig_install(budget)

    sess.install_scoped_request_budget = record  # type: ignore[method-assign]
    try:
        await sess.prompt("Sync out.txt with src.txt.")
        gate = [b for b in budgets if b.scope == "post-mutation-verify-gate"]
        assert len(gate) == 1
        assert gate[0].max_requests == POST_MUTATION_VERIFY_GATE_BUDGET_REQUESTS == 8
        assert sess._scoped_request_budgets == []
    finally:
        await sess.dispose()


@pytest.mark.asyncio
async def test_digest_changes_with_the_wire_snapshot(tmp_path: Path) -> None:
    """The staleness digest is over the exact wire-legal snapshot the fork reads."""
    sess = _build_session(tmp_path, lambda _r: _text_turn("ok"), name="digest")
    try:
        before = sess._completion_audit_prefix_digest()
        assert before == sess._completion_audit_prefix_digest()
        sess._context.messages.append(Message.user("late"))
        assert sess._completion_audit_prefix_digest() != before
    finally:
        await sess.dispose()


# -- default path: WEV enabled (no stub) ------------------------------------

#: Header of the Step 2.35 warm evidence verification prompt.
_WEV_PROMPT_MARK = "FINAL EVIDENCE-GROUNDED VERIFICATION"


@pytest.mark.asyncio
async def test_default_path_audit_still_forks_after_a_budget_hitting_wev_gate(
    tmp_path: Path,
) -> None:
    """MAJOR-1 regression (no WEV stub): the in-session gate spends its enforced
    4-request budget, latches ``warm_verify_budget_hit``, and the background
    audit must still fork once at clean turn end."""
    step = 0
    gate_requests = 0
    audit_requests: list[ChatRequest] = []

    def reply(req: ChatRequest) -> list[Any]:
        nonlocal step, gate_requests
        if req.purpose == "completion_audit":
            audit_requests.append(req)
            return _text_turn(_PASS_JSON)
        if _has_wev_prompt(req):
            gate_requests += 1
            if gate_requests <= 3:
                # Three tool requests: the third hits the 3-of-4 tool gate.
                return _tool_turn("read", {"path": "out.txt"}, call_id=f"gate-{gate_requests}")
            return _text_turn("Verified: out.txt holds v1.")
        step += 1
        return _setup_reply(step)

    sess = _build_session(tmp_path, reply, name="wev_budget")
    try:
        await sess.prompt("Sync out.txt with src.txt.")
        assert gate_requests == 4
        tel = sess.completion_verification_telemetry
        assert tel["warm_evidence_verify_ran"] is True
        assert tel["warm_verify_budget_hit"] is True
        # The audit is NOT disqualified by the in-session gate's own budget.
        assert tel["evidence_audit_ran"] is True
        assert len(audit_requests) == 1
        assert audit_requests[0].purpose == "completion_audit"
        assert audit_requests[0].tool_choice == "auto"
    finally:
        await sess.dispose()


@pytest.mark.asyncio
async def test_wev_budget_refusal_ends_the_gate_not_the_turn(tmp_path: Path) -> None:
    """MAJOR-2 regression (no WEV stub): a runaway gate past its enforced
    4-request budget must end as a normal completion — never aborted, never
    ``interrupted`` / ``user-stop``."""
    from local_operator.harness.types import AgentEndEvent

    step = 0
    gate_requests = 0
    ends: list[Any] = []

    def reply(req: ChatRequest) -> list[Any]:
        nonlocal step, gate_requests
        if req.purpose == "completion_audit":
            return _text_turn(_PASS_JSON)
        if _has_wev_prompt(req):
            gate_requests += 1
            # Runaway gate: keeps asking for tools past the budget.
            return _tool_turn("read", {"path": "out.txt"}, call_id=f"gate-{gate_requests}")
        step += 1
        return _setup_reply(step)

    sess = _build_session(tmp_path, reply, name="wev_runaway")
    sess.subscribe(lambda ev: ends.append(ev) if isinstance(ev, AgentEndEvent) else None)
    try:
        await sess.prompt("Sync out.txt with src.txt.")
        # 4 admitted gate requests; the 5th is refused at pre-dispatch.
        assert gate_requests == 4
        assert len(ends) == 1
        assert ends[0].error is None
        assert ends[0].aborted is False
        assert sess._last_turn_outcome == "completed"
        tel = sess.completion_verification_telemetry
        assert tel["warm_verify_budget_hit"] is True
        attention = sess._transcript.latest_custom("completion_attention")
        assert attention is not None
        assert attention.get("kind") == "complete"
        assert not attention.get("cause")
        assert not any(
            "stopped by the user" in e.to_json() for e in sess._transcript.live_entries()
        )

        # The PERSISTED row must agree with that completion: the refused
        # request never reached the provider, so no empty
        # ``stop_reason="aborted"`` assistant message is committed or written.
        # A surviving one folds through ``assistant_stop_notice`` to
        # ("interrupted", "error") on the TUI and the phone, painting a red
        # interrupted row for a turn the attention store calls complete.
        from local_operator.harness.rows import assistant_stop_notice

        def folded_notices(history: list[Any]) -> list[Any]:
            return [
                notice
                for m in history
                if getattr(m, "role", None) == "assistant"
                for notice in (
                    assistant_stop_notice(
                        text=getattr(m, "text", "") or "",
                        has_tool_calls=bool(getattr(m, "tool_calls", None)),
                        stop_reason=getattr(m, "stop_reason", None),
                        provider_payload=getattr(m, "provider_payload", None),
                    ),
                )
                if notice is not None
            ]

        history = sess._transcript.build_llm_history()
        assert all(getattr(m, "stop_reason", None) != "aborted" for m in history)
        assert folded_notices(history) == []
        rows = [
            json.loads(line)
            for line in (tmp_path / "t_wev_runaway" / "transcript.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()
            if line.strip()
        ]
        assert not any(
            isinstance(row.get("payload"), dict)
            and row["payload"].get("role") == "assistant"
            and row["payload"].get("stop_reason") == "aborted"
            for row in rows
        )
        # And on reload from disk: identical history, still no phantom row.
        reloaded = Transcript(tmp_path / "t_wev_runaway").build_llm_history()
        assert [getattr(m, "stop_reason", None) for m in reloaded] == [
            getattr(m, "stop_reason", None) for m in history
        ]
        assert folded_notices(reloaded) == []
    finally:
        await sess.dispose()


@pytest.mark.asyncio
async def test_operator_stop_mid_gate_still_ends_interrupted(tmp_path: Path) -> None:
    """A REAL operator stop during the WEV gate keeps the aborted / interrupted
    contract: the graceful gate-budget arm must not mask it."""
    from local_operator.harness.types import AgentEndEvent

    step = 0
    gate_requests = 0
    ends: list[Any] = []
    box: list[Session] = []

    def reply(req: ChatRequest) -> list[Any]:
        nonlocal step, gate_requests
        if req.purpose == "completion_audit":
            return _text_turn(_PASS_JSON)
        if _has_wev_prompt(req):
            gate_requests += 1
            if gate_requests == 2:
                box[0].abort()
            return _tool_turn("read", {"path": "out.txt"}, call_id=f"gate-{gate_requests}")
        step += 1
        return _setup_reply(step)

    sess = _build_session(tmp_path, reply, name="wev_abort")
    box.append(sess)
    sess.subscribe(lambda ev: ends.append(ev) if isinstance(ev, AgentEndEvent) else None)
    try:
        await sess.prompt("Sync out.txt with src.txt.")
        assert len(ends) == 1
        assert ends[0].aborted is True
        assert ends[0].error is None
        assert sess._last_turn_outcome == "aborted"
        attention = sess._transcript.latest_custom("completion_attention")
        assert attention is not None
        assert attention.get("kind") == "interrupted"
        assert attention.get("cause") == "user-stop"
    finally:
        await sess.dispose()
