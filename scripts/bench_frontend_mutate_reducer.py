"""Deterministic before/after benchmark for the ``site=mutate`` reducer.

Models the production slow-apply shape recorded in runtime.log: a 50 ms roster
coalescer tick over a long session whose live children carry 500-row retained
windows and hundreds of ``usage.cost_components`` receipts, alongside ~250
released rows. Two mutate shapes are measured on the real
``FrontendStateStore.mutate`` path, timed exactly as ``reducer_ms`` is
(slow-apply: from mutate entry to fan-out):

  roster   ``refresh_jobs``'s delta: ``jobs`` + ``child_costs`` + ledger fields
           (log shape ``fields=- job_deltas=1 appends=1``)
  full     ``refresh_from_session``'s boundary refresh: every declared state
           field is proposed alongside the same moving job row

Run from outside the tree so PYTHONPATH selects the implementation under test:

  cd /tmp && PYTHONPATH=<worktree> <python> <worktree>/scripts/bench_frontend_mutate_reducer.py

Defaults mirror the operator's active 6-child session: 6 live children x 500
retained rows x 8192 B/row, each carrying 320 usage receipts, plus 244 released
rows on the roster; 30 ticks rotate the 500-row window one row per tick.
"""

from __future__ import annotations

import gc
import os
import sys
import time
from typing import Any

os.environ.setdefault("LOCAL_OPERATOR_CONFIG_DIR", "/tmp/frontend-mutate-bench-cfg")

from local_operator.harness.jobs import TRAJECTORY_SEQ_KEY as SEQ  # noqa: E402
from local_operator.harness.types import Usage  # noqa: E402
from local_operator.session import frontend_state as fs  # noqa: E402
from local_operator.session.frontend_state import (  # noqa: E402
    FrontendSessionState,
    FrontendStateStore,
    JobState,
)

LIVE_JOBS = int(os.environ.get("LIVE_JOBS", "6"))
LIVE_ROWS = int(os.environ.get("LIVE_ROWS", "500"))
ROW_TEXT = int(os.environ.get("ROW_TEXT", "8192"))
USAGE_COMPONENTS = int(os.environ.get("USAGE_COMPONENTS", "320"))
RELEASED_JOBS = int(os.environ.get("RELEASED_JOBS", "244"))
TICKS = int(os.environ.get("TICKS", "30"))
#: Same per-child receipt counts as the operator's live session (two long
#: children, four lighter ones). Set ALL_EQUAL=1 to give every child the full
#: USAGE_COMPONENTS count.
ALL_EQUAL = bool(os.environ.get("ALL_EQUAL"))
PRODUCTION_COUNTS = (323, 383, 24, 16, 27, 31)


def make_row(i: int) -> dict[str, Any]:
    return {
        "type": "tool_execution_end",
        SEQ: i,
        "tool_call_id": f"call_{i:08d}",
        "tool_name": "bash",
        "intent": "run a command and read what it printed",
        "result": {
            "content": [{"type": "text", "text": "x" * ROW_TEXT}],
            "details": {"exit_code": 0, "added": i, "removed": 3},
        },
    }


class FakeJob:
    def __init__(
        self,
        job_id: str,
        rows: list[dict[str, Any]],
        *,
        running: bool = True,
        usage_components: int = 0,
    ) -> None:
        self.id = job_id
        self.type = "subagent"
        self.status = "running" if running else "completed"
        self.label = f"child {job_id}"
        self.agent = "coder"
        self.intent = "pin the event-loop hotspot"
        self.trajectory = rows
        self.latest_details = {"progress": "thinking"}
        self.prompt = "the child's launch prompt"
        self.usage = None
        self.descendant_usage = []
        self.model_label = "deepseek/deepseek-flash"
        self.start_time = 1_700_000_000.0
        self.settled_at = None if running else 1_000.0
        self.output_tail = ""
        self.output_seq = 0
        self.projection_revision = None
        if usage_components:
            self.usage = Usage(
                input_tokens=1000 + usage_components,
                output_tokens=200,
                cache_read_tokens=50,
                cache_write_tokens=0,
                context_tokens=500,
                usd_cost=0.02,
                at_ms=1_700_000_000_000,
                cost_components=[
                    Usage(
                        input_tokens=100 + k,
                        output_tokens=20 + k,
                        cache_read_tokens=5,
                        cache_write_tokens=0,
                        context_tokens=100,
                        usd_cost=0.001,
                        at_ms=1_700_000_000_000 + k,
                        provider="deepseek",
                        model_id="deepseek-flash",
                    )
                    for k in range(usage_components)
                ],
            )


class FakeJobsManager:
    def __init__(self, jobs: list[FakeJob]) -> None:
        self._jobs = jobs
        self.retention_ms = 60_000

    def list(self) -> list[FakeJob]:
        return list(self._jobs)

    def accounting_components(self) -> list[Any]:
        return []


class FakePass:
    def __init__(self, nodes: list[Any]) -> None:
        self._nodes = nodes
        self._by_id = {n.job_id: n for n in nodes}

    def nodes(self) -> list[Any]:
        return self._nodes

    def node_for(self, job_id: str) -> Any:
        return self._by_id.get(job_id)


class FakeComms:
    def __init__(self, nodes: list[Any]) -> None:
        self._nodes = nodes
        self._by_id = {n.job_id: n for n in nodes}

    def roster_pass(self) -> FakePass:
        return FakePass(self._nodes)

    def node(self, job_id: str) -> Any:
        return self._by_id.get(job_id)

    def nodes(self) -> list[Any]:
        return list(self._nodes)


class FakeSession:
    def __init__(self, jobs: list[FakeJob]) -> None:
        from types import SimpleNamespace

        self.jobs = FakeJobsManager(jobs)
        self.model = None
        self._subagent_comms = FakeComms(
            [
                SimpleNamespace(
                    job_id=job.id,
                    session_id=f"sess-{job.id}",
                    parent_job_id=None,
                    session_dir="/tmp/bench",
                    live=job.status == "running",
                    launch_message_id="m1",
                    launch_prompts={"m1": "prompt"},
                    attempt_aliases=[],
                    status=job.status,
                )
                for job in jobs
            ]
        )


def build() -> tuple[FrontendStateStore, FakeSession, list[FakeJob], list[Any]]:
    live: list[FakeJob] = []
    for k in range(LIVE_JOBS):
        count = USAGE_COMPONENTS
        if not ALL_EQUAL and USAGE_COMPONENTS == 320 and k < len(PRODUCTION_COUNTS):
            count = PRODUCTION_COUNTS[k]
        live.append(
            FakeJob(
                f"live-{k}",
                [make_row(i) for i in range(LIVE_ROWS)],
                usage_components=count,
            )
        )
    released = [FakeJob(f"rel-{k}", [], running=False) for k in range(RELEASED_JOBS)]
    all_jobs: list[Any] = [*live, *released]
    session = FakeSession(all_jobs)

    # A realistic surrounding state: 200 retained usage receipts, 69 slash
    # capabilities, a 39-row channel ledger, asks, todos, mcp servers. The
    # roster tick does not change them, but a full refresh proposes them and
    # the canonical state copy/install sees their size.
    extra = FrontendSessionState.model_validate(
        {
            "session_id": "bench-mutate",
            "epoch": "e1",
            "sequence": 0,
            "usage_components": [
                {
                    "input_tokens": i,
                    "output_tokens": i,
                    "context_tokens": i,
                    "usd_cost": 0.1,
                    "at_ms": i,
                }
                for i in range(200)
            ],
            "slash_capabilities": [
                {
                    "command": f"/c{i}",
                    "scope": "frontend_local",
                    "operation": "op",
                    "supports_images": False,
                }
                for i in range(69)
            ],
            "asks": [
                {
                    "ask_id": f"a{i}",
                    "created_at": 1,
                    "timeout_s": 60,
                    "questions": [{"q": "x" * 200}],
                    "status": "open",
                }
                for i in range(5)
            ],
            "todos": [{"name": "plan", "items": [{"text": "x", "done": False, "status": "todo"}]}],
            "mcp_servers": [
                {"name": f"mcp{i}", "status": "connected", "tool_count": 3} for i in range(12)
            ],
        }
    )
    store = FrontendStateStore(extra)
    # Warm: the first refresh materializes the roster and all memos.
    store.refresh_jobs(session)
    for _ in range(3):
        advance(live)
        store.refresh_jobs(session)
    return store, session, live, all_jobs


def advance(live: list[FakeJob]) -> None:
    job = live[0]
    last = job.trajectory[-1][SEQ]
    job.trajectory.append(make_row(last + 1))
    if len(job.trajectory) > LIVE_ROWS:
        del job.trajectory[0]


def roster_inputs(store: FrontendStateStore, session: FakeSession) -> dict[str, Any]:
    jobs = store._jobs(
        session,
        store._retained_windows(),
        store._released_memo(),
        store._live_memo(),
    )
    child_costs = dict(store._state.child_costs)
    for job in jobs:
        fs._carry_child_cost(child_costs, job, default_model_label="deepseek/deepseek-flash")
    ledger = fs._ledger_cost(session)
    return {"jobs": jobs, "child_costs": child_costs, **ledger}


def full_changes(state: FrontendSessionState, jobs: list[JobState]) -> dict[str, Any]:
    changes: dict[str, Any] = {}
    for name in FrontendSessionState.model_fields:
        if name in {
            "session_id",
            "epoch",
            "sequence",
            "state_version",
            "checkpoint_id",
            "jobs",
        }:
            continue
        changes[name] = getattr(state, name)
    changes["jobs"] = jobs
    return changes


def stats(values: list[float]) -> tuple[float, float, float]:
    ordered = sorted(values)
    return (
        ordered[len(ordered) // 2],
        ordered[min(len(ordered) - 1, int(len(ordered) * 0.9))],
        ordered[-1],
    )


def measure(store: FrontendStateStore, session: FakeSession, live: list[FakeJob]) -> None:
    roster_times: list[float] = []
    full_times: list[float] = []
    gc.collect()
    for _ in range(TICKS):
        advance(live)
        inputs = roster_inputs(store, session)
        started = time.perf_counter()
        update = store.mutate(**inputs)
        roster_times.append((time.perf_counter() - started) * 1000)
        if update is None:
            raise SystemExit("roster tick produced no update")
        # Full-refresh shape: propose every field (unchanged scalars included).
        advance(live)
        inputs = roster_inputs(store, session)
        changes = full_changes(store._state, inputs["jobs"])
        started = time.perf_counter()
        update = store.mutate(**changes)
        full_times.append((time.perf_counter() - started) * 1000)
        if update is None:
            raise SystemExit("full refresh produced no update")
    for label, times in (("roster", roster_times), ("full", full_times)):
        p50, p90, peak = stats(times)
        print(
            f"{label:<7} reducer_ms p50={p50:7.2f} p90={p90:7.2f} max={peak:7.2f} "
            f"(n={len(times)})"
        )


def main() -> None:
    print(
        f"python {sys.version.split()[0]} tree={fs.__file__}\n"
        f"live={LIVE_JOBS}x{LIVE_ROWS} rows @ {ROW_TEXT}B usage={USAGE_COMPONENTS}"
        f"{'' if ALL_EQUAL else ' (production mix)'} released={RELEASED_JOBS} ticks={TICKS} "
        f"load={os.getloadavg()[0]:.2f}"
    )
    store, session, live, _ = build()
    measure(store, session, live)


if __name__ == "__main__":
    main()
