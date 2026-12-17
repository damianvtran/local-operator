"""The accounting through the REAL product path: ``sdk.open_session`` -> real ``Session``.

Zero-cost: the model wire is the shipped ``hosting="test"`` mock provider with its
``MockClient.stream`` replaced by a scripted turn (the seam that provider exists for),
and the classification service — the REAL one, with its REAL legs — talks to an
``httpx.MockTransport``. No socket is opened and nothing is billed.

THE THREE CLAIMS, each the thing a unit test on the service cannot show:

1. A turn that classifies leaves the classification request in the session's channel
   ledger, and the REQUEST ledger (what ``subscribe_requests`` observes: one row per
   model request through ``SessionStreamFn._record_stream``) is UNCHANGED — the same
   count and purposes as the identical turn with classification off. That is the
   no-double-counting claim: the two ledgers are disjoint by construction and this
   proves it on the real chain.
2. Every surface reads one object. The TUI table, the phone projection and the
   desktop frame are all fed from ``FrontendStateStore``'s published ``spend_channels``
   — the test pulls the row out of each surface's own entry point instead of trusting
   that they share a source.
3. The rows persist like every other channel row and a resume folds them back.
"""

from __future__ import annotations

import asyncio
import json
import os
import shutil
import sys
import uuid
from pathlib import Path
from typing import Any, cast

import httpx
import pytest

from local_operator.harness.types import StreamEndEvent, StreamTextDelta, Usage
from local_operator.session.channel_spend import CHANNEL_SPEND_CUSTOM_TYPE

pytestmark = pytest.mark.asyncio

PROMPT = "please deploy core to qa using the tunnel guide"


class Wire:
    """The scripted MODEL transport: one text turn per request, counted."""

    def __init__(self) -> None:
        self.requests = 0
        self.last_messages = ""

    async def stream(self, request: Any, api_key: Any, oauth_access: Any = None):
        self.requests += 1
        self.last_messages = "\n".join(m.text for m in request.messages)
        yield StreamTextDelta(delta="done")
        yield StreamEndEvent(stop_reason="stop", usage=Usage(input_tokens=10, output_tokens=5))


@pytest.fixture
def model_wire(monkeypatch: pytest.MonkeyPatch) -> Wire:
    from local_operator.providers.clients import MockClient

    scripted = Wire()
    monkeypatch.setattr(MockClient, "stream", scripted.stream)
    return scripted


@pytest.fixture
def scratch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest) -> Any:
    from local_operator import agent_shell
    from local_operator.sdk import SessionRoots

    home = tmp_path / "home"
    if sys.platform == "darwin":
        import pwd

        # The active seatbelt boundary refuses controller stores under the
        # exposed per-user temp tree. HOME is already pytest-isolated, so use
        # passwd's real home and own only this UUID child, as world-root tests do.
        home = (
            Path(pwd.getpwuid(os.getuid()).pw_dir)
            / ".cache"
            / "lop-accounting-sdk-tests"
            / uuid.uuid4().hex
        )
        request.addfinalizer(lambda: shutil.rmtree(home, ignore_errors=True))
    root = home / ".local-operator"
    agent_home = home / "local-operator-home"
    work = home / "work"
    for directory in (root, agent_home, work):
        directory.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path / "decoy-config"))
    monkeypatch.setenv("LOCAL_OPERATOR_HOME", str(tmp_path / "decoy-home"))
    monkeypatch.delenv(agent_shell.AGENT_SHELL_ENV, raising=False)
    monkeypatch.delenv(agent_shell.MAY_DELEGATE_ENV, raising=False)
    monkeypatch.delenv(agent_shell.ALLOW_NESTED_SESSION_ENV, raising=False)
    for key in [k for k in os.environ if k.startswith(("CMUX_", "LOP_"))]:
        monkeypatch.delenv(key, raising=False)
    # A static decision credential so the radient leg resolves without an OAuth store.
    monkeypatch.setenv("RADIENT_API_KEY", "unit-test-key")
    return SessionRoots(config_dir=root, agent_home=agent_home, cwd=work, allow_volatile=True)


def _spec(**overrides: Any) -> Any:
    from local_operator.session.spec import ApprovalPolicy, SessionSpec

    values: dict[str, Any] = {
        "hosting": "test",
        "model": "mock",
        "approvals": ApprovalPolicy.auto(),
    }
    values.update(overrides)
    return SessionSpec(**values)


def _set_auto(scratch: Any, enabled: bool) -> None:
    from local_operator.config import ConfigManager

    ConfigManager(scratch.config_path).set_config_value("classification", {"auto": enabled})


class DecisionWire:
    """The mock DECISION transport, recording what reached it."""

    def __init__(self, *, cost: float | None = 0.000027) -> None:
        self.hosts: list[str] = []
        self._cost = cost

    def __call__(self, req: httpx.Request) -> httpx.Response:
        self.hosts.append(req.url.host)
        body = json.loads(req.content)
        question_id, question = next(iter(body["questions"].items()))
        answer: dict[str, Any] = {
            "answers": {question_id: {"choice": next(iter(question["criteria"]))}}
        }
        if self._cost is not None:
            answer["usage"] = {"cost": self._cost, "input_tokens": 100, "output_tokens": 0}
        return httpx.Response(200, json=answer)


async def _settle(session: Any, decisions: DecisionWire, timeout: float = 10.0) -> None:
    """Wait for the decision to land AND its channel append to finish (structural)."""
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout
    while loop.time() < deadline:
        if decisions.hosts and not session._channel_tasks and session.channels.rows():
            await asyncio.sleep(0.05)
            if not session._channel_tasks:
                return
        await asyncio.sleep(0.02)
    raise AssertionError(
        f"classification never landed: hosts={decisions.hosts} rows={session.channels.rows()}"
    )


async def _one_turn(scratch: Any, decisions: DecisionWire | None, **spec: Any) -> dict[str, Any]:
    """Run one prompt through a real session; return what each ledger holds."""
    from local_operator import sdk

    seen: list[Any] = []
    async with sdk.open_session(
        _spec(world_root=scratch.cwd_path, **spec), roots=scratch
    ) as session_proto:
        session = cast(Any, session_proto)
        classifier = session._knowledge_hooks.classifier
        if decisions is not None:
            assert classifier is not None
            classifier._http = httpx.AsyncClient(transport=httpx.MockTransport(decisions))
        else:
            assert classifier is None
        session.subscribe_requests(seen.append)
        await session.prompt(PROMPT)
        if decisions is not None:
            await _settle(session, decisions)
        else:
            await asyncio.sleep(0.5)
        # The turn itself must have finished before the request ledger is read.
        for _ in range(200):
            if seen:
                break
            await asyncio.sleep(0.02)
        store = session._frontend_state_store
        return {
            "request_purposes": [row.purpose for row in seen],
            "channel_rows": list(session.channels.rows()),
            "published": store.state.spend_channels,
            "phone_copy": store.spend_channels_copy(),
            "session_id": session.session_id,
            "directory": Path(session._transcript.directory),
        }


async def test_classification_rows_reach_the_ledger_and_the_request_ledger_is_unchanged(
    scratch: Any, model_wire: Wire
) -> None:
    """Claim 1: rows appear; the model-turn request ledger is byte-for-byte the control's."""
    _set_auto(scratch, False)
    control = await _one_turn(scratch, None)
    control_model_requests = model_wire.requests

    model_wire.requests = 0
    _set_auto(scratch, True)
    decisions = DecisionWire()
    treated = await _one_turn(scratch, decisions)

    assert control["request_purposes"] == ["turn"]
    assert (
        treated["request_purposes"] == control["request_purposes"]
    ), "the request ledger must not gain a row for a classification request"
    assert model_wire.requests == control_model_requests == 1
    assert control["channel_rows"] == [], "auto=False: nothing recorded"
    assert decisions.hosts == ["api.radienthq.com"], "exactly one decision request left the layer"
    (row,) = treated["channel_rows"]
    assert (row.channel, row.provider, row.units, row.unit) == (
        "classification",
        "radient",
        1,
        "calls",
    )
    assert (row.amount_micro, row.billing_basis, row.status) == (27, "billed", "ok")
    assert row.session_id == treated["session_id"], "the SESSION stamps the identity"


async def test_every_surface_reads_the_same_classification_row(
    scratch: Any, model_wire: Wire
) -> None:
    """Claim 2: desktop frame, phone projection and TUI table each show the row."""
    from dataclasses import replace

    from local_operator.mobile.projection import ProjectionFold, SessionProjection
    from local_operator.session.frontend_state import FrontendSpendChannels
    from local_operator.tui.widgets.session_panel import _Body, _draw_spend_channels
    from tests.unit.tui.test_session_panel import runtime

    decisions = DecisionWire()
    out = await _one_turn(scratch, decisions)

    def classification_rows(payload: Any) -> list[dict[str, Any]]:
        data = payload.model_dump(mode="json") if hasattr(payload, "model_dump") else payload
        return [row for row in data["rows"] if row["channel"] == "classification"]

    # Desktop frame: the store's published model object.
    (desktop,) = classification_rows(out["published"])
    # Phone: the store's serialised copy, folded through the projection exactly as
    # ``mobile.tui_handle`` / ``serving`` do.
    fold = ProjectionFold(SessionProjection(session_id="s1", pid=1))
    fold.set_spend_context(
        cumulative_parent_cost=None,
        child_costs={},
        subagent_cost=None,
        subagent_cost_knowledge=None,
        cost_knowledge="unknown",
        context_tokens=None,
        context_window=None,
        context_is_estimate=None,
        usage={},
        spend_channels=out["phone_copy"],
    )
    (phone,) = classification_rows(fold.projection.spend_channels)
    # TUI: the same published object through the /session table.
    body = _Body(width=100)
    diagnostics = replace(
        runtime(),
        spend_channels=FrontendSpendChannels.model_validate(
            out["published"].model_dump(mode="json")
        ),
    )
    assert _draw_spend_channels(body, diagnostics) is True
    table = body.to_text().plain

    assert desktop == phone, "desktop and phone must be the same row"
    assert desktop["amount_micro"] == 27 and desktop["unit"] == "calls" and desktop["units"] == 1
    assert "classification" in table.lower() and "radient" in table


async def test_a_classification_row_with_no_cost_is_a_partial_total_on_every_surface(
    scratch: Any, model_wire: Wire
) -> None:
    """The unknown-never-zero rule, through the real session's published object."""
    decisions = DecisionWire(cost=None)
    out = await _one_turn(scratch, decisions)

    (row,) = out["channel_rows"]
    assert row.amount_micro is None and row.billing_basis == "not_tracked"
    published = out["published"]
    assert published.total_micro == 0
    assert published.knowledge != "exact", "an unsized request must never read as exact"
    assert published.by_basis["not_tracked_calls"] == 1
    assert out["phone_copy"]["knowledge"] == published.knowledge


async def test_the_row_is_journaled_and_a_resume_folds_it_back(
    scratch: Any, model_wire: Wire
) -> None:
    """Claim 3: persistence consistent with every other channel row, and resume."""
    from local_operator import sdk
    from local_operator.session.transcript import Transcript

    decisions = DecisionWire()
    out = await _one_turn(scratch, decisions)

    journal = Transcript(out["directory"])
    rows = journal.channel_spend_rows()
    assert [(r["channel"], r["amount_micro"], r["unit"]) for r in rows] == [
        ("classification", 27, "calls")
    ]
    assert journal.channel_spend_tracked() is True, "the start marker precedes the first row"
    custom = [
        entry.payload
        for entry in journal.entries()
        if entry.payload.get("custom_type") == CHANNEL_SPEND_CUSTOM_TYPE
    ]
    assert len(custom) == 2, "one start marker + one record, exactly like any other channel"

    # A real resume: the new process folds the journal, and classifies nothing new
    # (its decision transport is inert), so the total is the persisted one.
    async with sdk.open_session(
        _spec(resume=out["session_id"], world_root=scratch.cwd_path), roots=scratch
    ) as resumed_proto:
        resumed = cast(Any, resumed_proto)
        folded = [row for row in resumed.channels.rows() if row.channel == "classification"]
        assert [(r.record_id, r.amount_micro, r.status) for r in folded] == [
            (rows[0]["record_id"], 27, "ok")
        ]
        assert resumed.channels_started is True


async def test_resumed_peer_wake_spends_only_the_chat_request(
    scratch: Any, model_wire: Wire
) -> None:
    """A prior bill is retained, not repeated when an idle runtime wakes cold."""
    from local_operator import sdk
    from local_operator.session.transcript import Transcript

    decisions = DecisionWire()
    out = await _one_turn(scratch, decisions)
    journal = Transcript(out["directory"])
    before = journal.channel_spend_rows()
    assert len(before) == len(decisions.hosts) == model_wire.requests == 1
    async with sdk.open_session(
        _spec(resume=out["session_id"], world_root=scratch.cwd_path), roots=scratch
    ) as resumed_proto:
        resumed = cast(Any, resumed_proto)
        hooks = resumed._knowledge_hooks
        hooks.classifier._http = httpx.AsyncClient(transport=httpx.MockTransport(decisions))
        peer_id = "peer-" + "a" * 32
        pending = set(resumed._background_tasks)
        await resumed.receive_peer_message(
            "Check guide://agents",
            sender={"session_id": "synthetic-peer"},
            message_id=peer_id,
            wake=True,
        )
        await asyncio.gather(*(resumed._background_tasks - pending))
        assert hooks.frozen_task_id == peer_id
        assert "guide://agents" in hooks.frozen_block
        assert not hooks.classification_outstanding
        assert model_wire.requests == 2
    assert decisions.hosts == ["api.radienthq.com"]
    assert Transcript(out["directory"]).channel_spend_rows() == before


def _project_skill(scratch: Any, name: str, description: str, *, hide: bool = False) -> None:
    directory = scratch.cwd_path / ".local-operator" / "skills" / name
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "SKILL.md").write_text(
        f"---\nname: {name}\ndescription: {description}\n"
        f"disable-model-invocation: {str(hide).lower()}\n---\n\nSynthetic skill.\n"
    )


async def _peer_wake(session: Any, text: str, **kwargs: Any) -> None:
    mark = session.turns_settled
    await session.receive_peer_message(
        text, sender={"session_id": "synthetic-peer"}, wake=True, **kwargs
    )
    await session.wait_turn_settled(mark)


async def test_peer_advice_rechecks_live_skill_opt_out(scratch: Any, model_wire: Wire) -> None:
    from local_operator import sdk

    description = "Grafting apricots on moonfruit trees"
    url = "skill://moonfruit"
    _project_skill(scratch, "moonfruit", description)
    decisions = DecisionWire()
    async with sdk.open_session(_spec(world_root=scratch.cwd_path), roots=scratch) as proto:
        session = cast(Any, proto)
        hooks = session._knowledge_hooks
        hooks.classifier._http = httpx.AsyncClient(transport=httpx.MockTransport(decisions))
        await _peer_wake(session, description)
        assert url in hooks.frozen_block
        _project_skill(scratch, "moonfruit", description, hide=True)
        matches = []
        for phase in ("edited", "warm-roster"):
            if phase == "warm-roster":
                # The operator path advances its own roster fingerprint. This
                # must not make the old index a source of live eligibility again.
                await session.prompt("Check the train timetable")
                await _settle(session, decisions)
                assert hooks.skills_by_name["moonfruit"].hide
            for text in (description, url):
                await _peer_wake(session, text)
                if url in hooks.frozen_block:
                    matches.append((phase, text))
        assert not matches
        # The gate follows current eligibility, not a permanent ban after an edit.
        _project_skill(scratch, "moonfruit", description)
        for text in (description, url):
            await _peer_wake(session, text)
            assert url in hooks.frozen_block
        assert model_wire.requests == 8
        assert len(decisions.hosts) == 1


async def _open_background_turn(session: Any, opener: str) -> None:
    from local_operator.harness.message_types import TEAM_BRIDGE_MESSAGE_TYPE
    from local_operator.harness.wake_types import DueWake, WakeSchedule
    from local_operator.monitors.delivery import MonitorDelivery

    mark = session.turns_settled
    text = "Report toy inventory"
    if opener == "bridge":
        await _peer_wake(session, text, custom_type=TEAM_BRIDGE_MESSAGE_TYPE)
        return
    if opener == "monitor":
        await session._deliver_monitor(
            MonitorDelivery(
                monitor_id="inventory",
                name="watch",
                tool="bash",
                changes=1,
                checks=2,
                skipped=0,
                delta_text=text,
                at_ms=1_756_000_000_000,
            )
        )
    elif opener == "resume_catchup":
        session._resume_catchup_text = text
        session._resume_grace_ends_ms = 0
        session._handle_missed_wakes()
    else:
        assert opener == "wake"
        # Hidden wakes open immediately even with a recently active operator.
        schedule = WakeSchedule(
            id="inventory", message=text, next_due_at=0, created_at=0, hidden=True
        )
        await session._deliver_wake(
            DueWake(schedule=schedule, occurrence=1, planned_total=1, final=True)
        )
    await session.wait_turn_settled(mark)


@pytest.mark.parametrize("opener", ["wake", "monitor", "resume_catchup", "bridge"])
async def test_cold_background_turn_does_not_route_the_last_user(
    scratch: Any, model_wire: Wire, opener: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    from local_operator import sdk
    from local_operator.session.transcript import Transcript
    from local_operator.skills.index import SkillIndex

    queries: list[str] = []
    select = SkillIndex.select

    async def record(index: SkillIndex, query: str, **kwargs: Any) -> Any:
        queries.append(query)
        return await select(index, query, **kwargs)

    monkeypatch.setattr(SkillIndex, "select", record)
    decisions = DecisionWire()
    out = await _one_turn(scratch, decisions)
    before = Transcript(out["directory"]).channel_spend_rows()
    assert len(before) == len(decisions.hosts) == model_wire.requests == 1
    assert PROMPT in queries
    queries.clear()

    async with sdk.open_session(
        _spec(resume=out["session_id"], world_root=scratch.cwd_path), roots=scratch
    ) as proto:
        session = cast(Any, proto)
        hooks = session._knowledge_hooks
        hooks.classifier._http = httpx.AsyncClient(transport=httpx.MockTransport(decisions))
        await _open_background_turn(session, opener)
        assert model_wire.requests == 2
        assert not hooks.frozen_query and not hooks.classification_outstanding
    assert not queries
    assert decisions.hosts == ["api.radienthq.com"]
    assert Transcript(out["directory"]).channel_spend_rows() == before


@pytest.mark.parametrize("door", ["held-prompt", "held-steer", "typed-quote"])
async def test_wake_harvests_paid_advice_even_without_a_wake_deferral_stamp(
    scratch: Any, model_wire: Wire, door: str
) -> None:
    from local_operator import sdk
    from local_operator.harness.types import Message
    from local_operator.session.goal_judge import goal_continuation_prompt
    from local_operator.session.transcript import Transcript
    from tests.unit.classification.test_accounting import answer_body

    out = await _one_turn(scratch, DecisionWire())
    text = "Tell a peer about the inventory"
    if door == "typed-quote":
        # Genuine TUI input can quote the exact text of a harness continuation.
        text = goal_continuation_prompt(text)
    else:
        # The interruption left the user row durable but unanswered. On resume
        # a same-ID retry is already in live context, not a second append.
        await Transcript(out["directory"]).append_message(Message.user(text, id="u42"))

    release = asyncio.Event()

    async def delayed(req: httpx.Request) -> httpx.Response:
        await release.wait()
        return httpx.Response(200, json=answer_body(question="recommend_tool", choice="send"))

    async with sdk.open_session(
        _spec(resume=out["session_id"], world_root=scratch.cwd_path), roots=scratch
    ) as proto:
        session = cast(Any, proto)
        hooks = session._knowledge_hooks
        hooks.classifier._http = httpx.AsyncClient(transport=httpx.MockTransport(delayed))
        if door == "held-steer":
            mark = session.turns_settled
            session.steer(text, message_id="u42")
            await session.wait_turn_settled(mark)
        else:
            await session.prompt(text, message_id="u42")
        assert session._last_operator_turn_end is None
        assert "tool://send" not in model_wire.last_messages
        (pending,) = hooks.classification_outstanding
        assert pending.task_id == "u42"
        release.set()
        assert "tool://send" in (await pending.task).block
        await _open_background_turn(session, "wake")
        assert model_wire.requests == 3
        assert "tool://send" in model_wire.last_messages
        assert hooks.classification_answered_task_id == "u42"
    rows = Transcript(out["directory"]).channel_spend_rows()
    assert [(r["status"], r["amount_micro"]) for r in rows] == [("ok", 27), ("ok", 27)]


async def test_catchup_folded_into_a_prompt_routes_only_the_new_user(
    scratch: Any, model_wire: Wire
) -> None:
    """After an automation-only turn, a real user in the opening batch still wins."""
    from local_operator import sdk

    decisions = DecisionWire()
    async with sdk.open_session(_spec(world_root=scratch.cwd_path), roots=scratch) as proto:
        session = cast(Any, proto)
        hooks = session._knowledge_hooks
        hooks.classifier._http = httpx.AsyncClient(transport=httpx.MockTransport(decisions))
        await _open_background_turn(session, "monitor")
        session._resume_catchup_text = "Report toy inventory"
        session._resume_grace_ends_ms = 0
        await session.prompt(PROMPT)
        await _settle(session, decisions)
        assert session._resume_catchup_sent
        assert hooks.frozen_query == PROMPT
        assert model_wire.requests == 2 and len(decisions.hosts) == 1


@pytest.mark.parametrize("opener", ["wake", "bridge"])
async def test_settled_peer_never_reroutes_on_unrelated_input(
    scratch: Any, model_wire: Wire, opener: str
) -> None:
    from local_operator import sdk

    decisions = DecisionWire()
    async with sdk.open_session(_spec(world_root=scratch.cwd_path), roots=scratch) as proto:
        session = cast(Any, proto)
        hooks = session._knowledge_hooks
        hooks.classifier._http = httpx.AsyncClient(transport=httpx.MockTransport(decisions))
        await session.prompt("Check the train timetable")
        await _settle(session, decisions)
        await _peer_wake(session, "Please consult skill://other-test-one on apricot grafting")
        assert not session.is_streaming and "skill://other-test-one" not in hooks.frozen_block
        before = len(session._transcript.entries())
        _project_skill(scratch, "other-test-one", "Grafting apricots")
        await _open_background_turn(session, opener)
        assert model_wire.requests == 3
        assert not hooks.classification_outstanding and len(decisions.hosts) == 1
        assert not hooks.frozen_query  # No prior operator query, even on a decision cache hit.
        # Old history is immutable. Check only the *new* advice and state deltas.
        assert "skill://other-test-one" not in hooks.frozen_block
        assert not any(
            "skill://other-test-one" in str(entry.payload)
            for entry in session._transcript.entries()[before:]
            if entry.payload.get("custom_type") == "session_state"
        )


async def test_an_in_flight_request_abandoned_at_dispose_is_journaled(
    scratch: Any, model_wire: Wire
) -> None:
    """A session ended mid-request still leaves the attempt countable on disk."""
    from local_operator import sdk
    from local_operator.session.transcript import Transcript

    started = asyncio.Event()

    async def hang(req: httpx.Request) -> httpx.Response:
        started.set()
        await asyncio.sleep(30)
        return httpx.Response(500)

    async with sdk.open_session(_spec(world_root=scratch.cwd_path), roots=scratch) as session_proto:
        session = cast(Any, session_proto)
        session._knowledge_hooks.classifier._http = httpx.AsyncClient(
            transport=httpx.MockTransport(hang)
        )
        await session.prompt(PROMPT)
        await asyncio.wait_for(started.wait(), timeout=10)
        directory = Path(session._transcript.directory)

    deadline = asyncio.get_running_loop().time() + 5
    rows: list[dict[str, Any]] = []
    while asyncio.get_running_loop().time() < deadline:
        rows = Transcript(directory).channel_spend_rows()
        if rows:
            break
        await asyncio.sleep(0.05)
    assert [(r["channel"], r["status"], r["detail"], r["amount_micro"]) for r in rows] == [
        ("classification", "cancelled", "interrupted-in-flight", None)
    ]


async def test_auto_false_opens_no_decision_socket_and_records_no_row(
    scratch: Any, model_wire: Wire, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``auto: false`` stays a real off through the whole product path."""
    posted: list[str] = []
    real_post = httpx.AsyncClient.post

    async def spy(self: httpx.AsyncClient, url: Any, *args: Any, **kwargs: Any) -> Any:
        if "decisions" in str(url) or "systemone" in str(url):
            posted.append(str(url))
            # Fail closed: a regression must never turn this no-network proof into
            # a real paid decision request before the final assertion catches it.
            raise AssertionError("disabled classification attempted a decision POST")
        return await real_post(self, url, *args, **kwargs)

    monkeypatch.setattr(httpx.AsyncClient, "post", spy)
    _set_auto(scratch, False)
    out = await _one_turn(scratch, None)

    assert posted == []
    assert out["channel_rows"] == []
    from local_operator.session.transcript import Transcript

    assert not [
        row
        for row in Transcript(out["directory"]).channel_spend_rows()
        if row["channel"] == "classification"
    ]
