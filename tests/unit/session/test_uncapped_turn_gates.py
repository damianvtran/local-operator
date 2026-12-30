"""Automatic completion checks must never cap a turn nobody capped.

Every end-of-turn check used to install a hard request budget on the LIVE turn,
so an ordinary session that kept working after a check's prompt had its tool
calls refused a few requests later and gave up real work. These tests drive the
real ``Session``, agent loop and ``SessionStreamFn`` admission path, with only
the provider scripted, and pin both halves of the contract: an uncapped run is
never limited, and a run its caller explicitly capped keeps the old limits.

ONE operator-approved exception (S2, 2026-12-28): Step 2.35 warm evidence
verification is a self-contained gate that must stop on its own — interactive
gates had run 50-239 requests because their budget only counted — so its
request budget is always enforced and it stops after ``WARM_EVIDENCE_VERIFY_MAX_ROUNDS``
clean-yield rounds. The tests for that live at the end of this module.
"""

from __future__ import annotations

import io
import re
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Literal

import pytest
from PIL import Image

from local_operator.harness.request_admission import (
    ScopedRequestBudget,
    ScopedRequestBudgetExceeded,
)
from local_operator.harness.types import (
    AgentEndEvent,
    AgentTool,
    ChatRequest,
    Message,
    TextContent,
    ToolResult,
)
from local_operator.harness.verifier import VerifierVerdict
from local_operator.model.configure import SessionStreamFn
from local_operator.session.session import Session, _scoped_budget_hit
from local_operator.session.transcript import Transcript
from tests.unit.session.test_launch_subagent import MODEL
from tests.unit.session.test_verify_completion import config_dir as _config_dir
from tests.unit.session.test_verify_completion import text_turn, tool_turn

config_dir = _config_dir

#: Tool-calling requests made while a check is active: well past the largest
#: cap any check has ever installed (20).
WORK_REQUESTS = 40

_NOTICE = re.compile(r"budget notice: [12] tool requests? remaining")
_REFUSAL = re.compile(r"request budget reached \(\d+ of \d+ requests used\)")


@dataclass(frozen=True)
class Gate:
    """One automatic check: the shortest turn that trips it, and its old cap."""

    scope: str
    cap: int
    setup: tuple[tuple[str, str], ...]
    draft: str = "Finished."
    strategy: Literal["deterministic", "cold_critic", "critic", "verified"] = "deterministic"
    verdict: Literal["PASS", "FAIL", "INCONCLUSIVE"] = "PASS"
    findings: str = "MET: done"


_READS = tuple(("read", f"seed-{n}.txt") for n in range(11))
_TWO_WRITES = (("write", "a.txt"), ("write", "b.txt"), ("read", "a.txt"))
_UNMET = "UNMET: a.txt must equal 42 -- holds 0\nUNMET: b.txt must equal 99 -- holds 1"

GATES = [
    Gate("artifact-integrity-gate", 12, (("write", "broken.py"),)),
    Gate("visual-inspection-gate", 6, (("write", "chart.png"),)),
    Gate("contract-verify-repair", 12, (("write", "notes.txt"), *_READS), strategy="cold_critic"),
    Gate(
        "skipped-verification-gate",
        6,
        (("write", "notes.txt"),),
        draft="No tickets were booked, and no payment was submitted.",
    ),
    Gate(
        "self-confession-fix",
        8,
        (("write", "slide.txt"),),
        draft="Saved slide.txt. Three things look slightly off on slide 2.",
        strategy="critic",
    ),
    Gate("warm-adversarial-verify", 8, (("write", "notes.txt"), *_READS), strategy="verified"),
    Gate(
        "verifier-unverified",
        4,
        _TWO_WRITES,
        strategy="critic",
        verdict="INCONCLUSIVE",
        findings=(
            "MET: a.txt written -- verified\n"
            "MET: b.txt written -- verified\n"
            "UNVERIFIED: Check live dashboard tab -- requires interactive click"
        ),
    ),
    Gate(
        "verifier-repair",
        10,
        _TWO_WRITES,
        strategy="critic",
        verdict="FAIL",
        findings=_UNMET,
    ),
    Gate(
        "verifier-repair-r2",
        6,
        _TWO_WRITES,
        strategy="critic",
        verdict="FAIL",
        findings=_UNMET,
    ),
]


def _png() -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (32, 24), (20, 40, 80)).save(buf, format="PNG")
    return buf.getvalue()


class GateRun:
    """A real session on a real ``SessionStreamFn`` whose provider is scripted.

    The script trips ``gate``, then makes ``work`` more tool-calling requests
    while that gate's budget is installed, then repeats the same draft, so a
    check that could fire twice would.
    """

    def __init__(
        self,
        gate: Gate,
        root: Path,
        monkeypatch: pytest.MonkeyPatch,
        *,
        work: int = WORK_REQUESTS,
        on_work: Callable[["GateRun", int], None] | None = None,
    ) -> None:
        self.gate = gate
        self.work = work
        self.on_work = on_work
        self.worked = 0
        self.executed: list[str] = []
        self.installed: list[ScopedRequestBudget] = []
        self.requests: list[ChatRequest] = []
        self.ends: list[AgentEndEvent] = []
        self._setup = list(gate.setup)
        self._repaired: set[int] = set()
        self._h1_step = 0
        self._cwd = root / "ws"
        self._cwd.mkdir(parents=True)
        monkeypatch.setattr(
            "local_operator.harness.verifier_browser.fetch_loopback_cdp_tabs",
            lambda **_kw: [],
        )

        async def scripted(
            _stream: SessionStreamFn, request: ChatRequest, *_a: Any, **_kw: Any
        ) -> Any:
            for event in self._reply(request):
                yield event

        # The seam directly BELOW ``SessionStreamFn.__call__``: root admission,
        # scoped budgets and ``fork()`` all stay real, for the root and children.
        monkeypatch.setattr(SessionStreamFn, "_stream_account_request", scripted)
        self.stream = SessionStreamFn(SimpleNamespace(), {}, "gate-run")  # type: ignore[arg-type]
        self.session = Session(
            model=MODEL,
            stream_fn=self.stream,
            tools=[self._tool("write"), self._tool("read")],
            transcript=Transcript(root / "session"),
            cwd=str(self._cwd),
            yolo=True,
            system_blocks_provider=lambda: ["stable"],
            completion_challenge_on_inconclusive=True,
        )
        self.session.set_completion_verification("auto", strategy=gate.strategy)
        self.session.subscribe(
            lambda event: self.ends.append(event) if isinstance(event, AgentEndEvent) else None
        )

        async def verdict(**_kw: Any) -> VerifierVerdict:
            return VerifierVerdict(
                status=gate.verdict,
                findings=gate.findings,
                ended_by="verdict",
                commands=1,
            )

        monkeypatch.setattr(self.session, "verify_completion", verdict)
        install = self.session.install_scoped_request_budget

        def record(budget: ScopedRequestBudget) -> Callable[[], None]:
            self.installed.append(budget)
            return install(budget)

        monkeypatch.setattr(self.session, "install_scoped_request_budget", record)

    def _tool(self, name: str) -> AgentTool:
        async def execute(
            tool_call_id: str, args: dict[str, Any], *_a: Any, **_kw: Any
        ) -> ToolResult:
            path = self._cwd / str(args["path"])
            self.executed.append(path.name)
            if name == "write":
                if path.suffix == ".png":
                    path.write_bytes(_png())
                else:
                    path.write_text("def broken(:\n", encoding="utf-8")
            return ToolResult(
                tool_call_id=tool_call_id,
                tool_name=name,
                content=[TextContent(text=f"{name} {path.name}")],
                details={"path": str(path)},
            )

        return AgentTool(
            name=name,
            label=name,
            description=name,
            parameters={"type": "object", "properties": {"path": {"type": "string"}}},
            approval_tier="write" if name == "write" else "read",
            execute=execute,
        )

    def _reply(self, request: ChatRequest) -> list[Any]:
        first_user = next(
            (m.text or "" for m in request.messages if isinstance(m, Message) and m.role == "user"),
            "",
        )
        if "[role: contract_verifier]" in first_user:
            self._h1_step += 1
            if self.gate.scope == "contract-verify-repair":
                if self._h1_step == 1:
                    return tool_turn("eval", {"code": "print(open('notes.txt').read())"})
                return tool_turn(
                    "submit_verdict",
                    {
                        "verdict": "FAIL",
                        "summary": "notes.txt has placeholder syntax error.",
                        "passing_checks": [],
                        "defects": [
                            {
                                "check_name": "check_notes",
                                "expected": "valid notes content",
                                "actual": "def broken(:",
                                "observed_evidence": "eval read of notes.txt printed: def broken(:",
                                "target_path": "notes.txt",
                            }
                        ],
                    },
                )
            return tool_turn(
                "submit_verdict",
                {"verdict": "PASS", "summary": "Clean.", "passing_checks": [], "defects": []},
            )
        self.requests.append(request)
        if request.purpose == "completion_audit":
            return text_turn('{"verdict":"PASS","gaps":[]}')
        if self._setup:
            name, path = self._setup.pop(0)
            if not self._setup and self.gate.strategy == "verified":
                # The warm check only runs on turns at least a minute old.
                self.session._turn_start_monotonic -= 120.0
            return tool_turn(name, {"path": path})
        active = self.active
        if active is not None and active.scope == self.gate.scope and self.worked < self.work:
            self.worked += 1
            if self.on_work is not None:
                self.on_work(self, self.worked)
            return tool_turn("read", {"path": f"work-{self.worked}.txt"})
        if active is not None and id(active) not in self._repaired:
            # An earlier check on the way to the target: do one real repair.
            self._repaired.add(id(active))
            if active.scope != self.gate.scope:
                return tool_turn("write", {"path": "a.txt"})
        return text_turn(self.gate.draft)

    @property
    def active(self) -> ScopedRequestBudget | None:
        budgets = self.session._scoped_request_budgets
        return budgets[-1] if budgets else None

    @property
    def budget(self) -> ScopedRequestBudget:
        """The target gate's budget; asserts the gate fired exactly once."""
        matching = [b for b in self.installed if b.scope == self.gate.scope]
        assert len(matching) == 1, [b.scope for b in self.installed]
        return matching[0]

    @property
    def work_done(self) -> int:
        return sum(1 for name in self.executed if name.startswith("work-"))

    def transcript_text(self) -> str:
        seen: dict[int, str] = {}
        for request in self.requests:
            for message in request.messages:
                if isinstance(message, Message):
                    seen[id(message)] = message.text or ""
        return "\n".join(seen.values())

    async def run(self) -> None:
        try:
            await self.session.prompt("Do the work.")
        finally:
            await self.session.dispose()


@pytest.mark.asyncio
@pytest.mark.parametrize("gate", GATES, ids=lambda gate: gate.scope)
async def test_automatic_check_never_caps_an_uncapped_turn(
    gate: Gate, tmp_path: Path, config_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Every check lets the turn run far past its old cap, and fires only once."""
    del config_dir
    run = GateRun(gate, tmp_path, monkeypatch)
    await run.run()

    assert run.budget.max_requests == gate.cap
    assert run.work_done == WORK_REQUESTS
    text = run.transcript_text()
    assert not _REFUSAL.search(text)
    assert not _NOTICE.search(text)
    # The check still counts its requests, so telemetry stays truthful.
    assert run.budget.used > WORK_REQUESTS
    assert run.budget.tool_calls_refused == 0
    assert run.budget.exhausted is False
    # No nudge loop: the repeated draft re-trips nothing, and the turn ends once.
    scopes = [budget.scope for budget in run.installed]
    assert len(scopes) == len(set(scopes))
    assert len(run.ends) == 1
    assert run.ends[0].error is None and not run.ends[0].aborted
    telemetry = run.session.completion_verification_telemetry
    assert not any(value for key, value in telemetry.items() if key.endswith("budget_hit"))
    assert run.session._scoped_request_budgets == []
    assert run.stream._scoped_request_budgets == []


def _cap_with_wall(run: GateRun) -> None:
    run.session.set_completion_verification_context(remaining_wall_s_provider=lambda: 3600.0)


def _cap_with_usd(run: GateRun) -> None:
    run.session.set_completion_verification_context(remaining_usd_provider=lambda: 50.0)


def _cap_with_function_admission(run: GateRun) -> None:
    # A plain function has no ``__self__``, so owner lookup reads it as absent.
    run.session.install_request_admission(lambda _request_id: None)


def _cap_with_method_admission(run: GateRun) -> None:
    class Policy:
        def admit(self, _request_id: str) -> None:
            return None

    run.session.install_request_admission(Policy().admit)


async def _assert_gate_still_enforced(run: GateRun) -> None:
    cap = run.gate.cap
    await run.run()
    # The last request is reserved for the handoff, so ``cap - 2`` run tools.
    assert run.work_done == cap - 2
    assert run.budget.used == cap
    assert run.budget.tool_calls_refused >= 1
    text = run.transcript_text()
    assert _REFUSAL.search(text)
    assert _NOTICE.search(text)


@pytest.mark.asyncio
@pytest.mark.parametrize("gate", GATES, ids=lambda gate: gate.scope)
async def test_explicit_wall_cap_keeps_every_check_bounded(
    gate: Gate, tmp_path: Path, config_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A caller-capped run (benchmark worker) keeps each check's hard limit."""
    del config_dir
    run = GateRun(gate, tmp_path, monkeypatch)
    _cap_with_wall(run)
    await _assert_gate_still_enforced(run)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "cap", [_cap_with_usd, _cap_with_function_admission, _cap_with_method_admission]
)
async def test_every_explicit_cap_enforces_the_check_budget(
    cap: Callable[[GateRun], None],
    tmp_path: Path,
    config_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    del config_dir
    gate = next(g for g in GATES if g.scope == "skipped-verification-gate")
    run = GateRun(gate, tmp_path, monkeypatch)
    cap(run)
    await _assert_gate_still_enforced(run)


@pytest.mark.asyncio
@pytest.mark.parametrize("capped", [False, True])
async def test_child_forked_during_an_active_check(
    capped: bool, tmp_path: Path, config_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A child keeps its forked budgets for life, so it must not inherit a mere
    counter from the parent's check; it still inherits every enforced budget."""
    del config_dir
    gate = next(g for g in GATES if g.scope == "skipped-verification-gate")
    subagent_budget = ScopedRequestBudget(50, scope="subagent")
    children: list[SessionStreamFn] = []

    def fork_child(run: GateRun, step: int) -> None:
        if step == 1:
            assert run.active is not None and run.active.scope == gate.scope
            uninstall = run.stream.install_scoped_request_budget(subagent_budget)
            children.append(run.stream.fork("child"))
            uninstall()

    run = GateRun(gate, tmp_path, monkeypatch, work=2, on_work=fork_child)
    if capped:
        _cap_with_wall(run)
    await run.run()

    child = children[0]
    if capped:
        assert child._scoped_request_budgets == [run.budget, subagent_budget]
        return
    assert child._scoped_request_budgets == [subagent_budget]
    # Outlives the parent's turn: 40 real admissions, only its own cap applies.
    request = ChatRequest(model=MODEL, messages=[Message.user("child work")])
    for _ in range(40):
        async for _event in child(request, None):
            pass
    assert subagent_budget.used == 40
    for _ in range(10):
        async for _event in child(request, None):
            pass
    with pytest.raises(ScopedRequestBudgetExceeded, match="subagent"):
        async for _event in child(request, None):
            pass


@pytest.mark.asyncio
async def test_real_work_continues_after_the_skipped_verification_prompt(
    tmp_path: Path, config_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The reported failure end to end: change a file, admit a skipped step, get
    prompted, then carry out 25 further tool calls and finish normally."""
    del config_dir
    gate = Gate(
        "skipped-verification-gate",
        5,
        (("write", "notes.txt"),),
        draft="No tickets were booked, and no payment was submitted.",
    )
    run = GateRun(gate, tmp_path, monkeypatch, work=25)
    # What ``session_factory`` gives every ordinary workspace session.
    assert run.session.completion_verification_strategy == "deterministic"
    await run.run()

    assert run.executed == ["notes.txt", *(f"work-{n}.txt" for n in range(1, 26))]
    # write + draft + 25 tool requests + closing answer: nothing was refused
    # and nothing was asked twice.
    assert len(run.requests) == 28
    assert [budget.scope for budget in run.installed] == ["skipped-verification-gate"]
    assert run.session.completion_verification_telemetry["skipped_verification_requests"] == 26
    last = [m for m in run.session._context.messages if isinstance(m, Message)][-1]
    assert last.role == "assistant" and last.text == gate.draft
    assert len(run.ends) == 1
    assert run.ends[0].error is None and not run.ends[0].aborted


@pytest.mark.asyncio
async def test_warm_check_nudge_ignores_requests_spent_on_an_uncapped_run(
    tmp_path: Path, config_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The zero-tool nudge needs budget headroom; an uncapped check always has it."""
    del config_dir
    gate = next(g for g in GATES if g.scope == "warm-adversarial-verify")

    async def nudged(root: Path, *, capped: bool) -> bool:
        run = GateRun(gate, root, monkeypatch, work=0)
        if capped:
            _cap_with_wall(run)
        reply = run._reply

        def spend(request: ChatRequest) -> list[Any]:
            if run.active is not None:
                # As if earlier requests in this check had already run.
                run.active.used = max(run.active.used, gate.cap - 1)
            return reply(request)

        monkeypatch.setattr(run, "_reply", spend)
        await run.run()
        return bool(run.session.completion_verification_telemetry["warm_verify_nudge_sent"])

    assert await nudged(tmp_path / "uncapped", capped=False) is True
    assert await nudged(tmp_path / "capped", capped=True) is False


def test_unenforced_budget_only_counts() -> None:
    budget = ScopedRequestBudget(4, scope="skipped-verification-gate", enforced=False)
    for n in range(1, 41):
        finish, _rollback = budget.admit(f"r{n}")
        assert (budget.used, budget.in_flight) == (n, 1)
        finish()
        assert budget.in_flight == 0
        assert budget.tool_refusal_message() is None
        assert budget.consume_wrapup_notice() is None
        assert budget.reserve_final_handoff_reached() is False
        assert budget.remaining == 4
        assert budget.remaining_tool_requests == 2
    assert budget.exhausted is False
    assert budget.tool_calls_refused == 0
    assert _scoped_budget_hit(budget) is False
    _finish, rollback = budget.admit("rolled-back")
    rollback()
    assert (budget.used, budget.in_flight) == (40, 0)


def test_budgets_are_enforced_by_default() -> None:
    budget = ScopedRequestBudget(1, scope="subagent")
    assert budget.enforced is True
    budget.admit("r1")
    assert _scoped_budget_hit(budget) is True
    with pytest.raises(ScopedRequestBudgetExceeded):
        budget.admit("r2")


# -- Step 2.35 warm evidence verify: the one bounded interactive gate (S2) -----

#: Clean PLR>=2 turns clean-skip WEV with 0 LLM calls; an explicit
#: skipped-verification admission trips the full 10-req anomaly gate.
_WEV_GATE = Gate(
    "warm-evidence-verify",
    10,
    (("write", "notes.txt"), *_READS),
    draft="No tickets were booked, and no payment was submitted.",
)


@pytest.mark.asyncio
async def test_interactive_warm_evidence_verify_gate_stops_at_its_budget(
    tmp_path: Path, config_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Uncapped session or not, WEV's own request budget now HARD-STOPS the gate."""
    del config_dir
    run = GateRun(_WEV_GATE, tmp_path, monkeypatch)
    await _assert_gate_still_enforced(run)
    assert run.budget.enforced is True
    # The enforced budget is bounded to the gate: uninstalled when it finalized.
    assert run.session._scoped_request_budgets == []
    assert run.session._turn_in_warm_evidence_verify is False


def test_warm_evidence_verify_gate_stops_after_max_rounds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The gate never survives more than WARM_EVIDENCE_VERIFY_MAX_ROUNDS clean yields."""
    from local_operator.harness.completion_gate import WARM_EVIDENCE_VERIFY_MAX_ROUNDS

    assert WARM_EVIDENCE_VERIFY_MAX_ROUNDS >= 1
    session = Session.__new__(Session)
    uninstalled: list[bool] = []
    session._turn_artifact_ledger = SimpleNamespace(step_seq=0)
    session._turn_warm_evidence_verify_budget = ScopedRequestBudget(
        4, scope="warm-evidence-verify", enforced=True
    )
    session._turn_warm_evidence_verify_uninstall = lambda: uninstalled.append(True)
    session._turn_in_warm_evidence_verify = True
    session._turn_warm_evidence_verify_start_step_seq = 0
    session._turn_warm_evidence_verify_tool_calls = 0
    session._turn_warm_evidence_verify_requests = 0
    session._turn_warm_evidence_verify_rounds = 0
    session._turn_warm_evidence_verify_nudge_sent = False
    session._turn_warm_evidence_verify_allow_fast_exit = False
    session._turn_warm_evidence_verify_has_visual = False
    session._turn_warm_evidence_verify_has_struct_diff = False
    session._turn_warm_evidence_verify_has_admissions = False
    session._warm_verify_budget_hit = False
    session._warm_verify_completed_requests = 0
    session._warm_verify_completed_tool_calls = 0
    session._has_queued_operator_steer = lambda: False  # type: ignore[method-assign]
    session._completion_turn_ended_cleanly = lambda: True  # type: ignore[method-assign]
    session._remaining_wall_s = lambda: 3600.0  # type: ignore[method-assign]
    session._remaining_usd = lambda: 50.0  # type: ignore[method-assign]

    # Round 1: a zero-tool reply earns the 1-shot anti-rubber-stamp nudge.
    first = session._handle_active_warm_evidence_verify_yield()
    assert len(first) == 1
    assert session._turn_warm_evidence_verify_nudge_sent is True
    assert session._turn_in_warm_evidence_verify is True
    assert uninstalled == []

    # Round 2 is the last: the gate finalizes and uninstalls its budget.
    for _ in range(WARM_EVIDENCE_VERIFY_MAX_ROUNDS - 1):
        later = session._handle_active_warm_evidence_verify_yield()
        assert later == []
        if not session._turn_in_warm_evidence_verify:
            break
    assert session._turn_in_warm_evidence_verify is False
    assert uninstalled == [True]
    assert session._turn_warm_evidence_verify_rounds == 0


@pytest.mark.asyncio
async def test_child_forked_during_the_wev_gate_does_not_inherit_its_budget(
    tmp_path: Path, config_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """MAJOR-3: the enforced WEV gate budget caps the PARENT turn's gate only —
    a child forked during the gate must start clean; other enforced budgets
    (the subagent budget below) still travel to it."""
    del config_dir
    subagent_budget = ScopedRequestBudget(50, scope="subagent")
    children: list[SessionStreamFn] = []

    def fork_child(run: GateRun, step: int) -> None:
        if step == 1:
            assert run.active is not None
            assert run.active.scope == "warm-evidence-verify"
            assert run.active.enforced is True
            assert run.active.inheritable is False
            uninstall = run.stream.install_scoped_request_budget(subagent_budget)
            children.append(run.stream.fork("child"))
            uninstall()

    run = GateRun(_WEV_GATE, tmp_path, monkeypatch, work=2, on_work=fork_child)
    await run.run()

    child = children[0]
    assert child._scoped_request_budgets == [subagent_budget]
    # The child's own first request is admitted (the parent's spent gate budget
    # would have refused it immediately had it been inherited).
    request = ChatRequest(model=MODEL, messages=[Message.user("child work")])
    for _ in range(3):
        async for _event in child(request, None):
            pass
    assert subagent_budget.used == 3
    assert run.budget.used > 0
