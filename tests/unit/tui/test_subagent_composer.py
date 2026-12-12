"""The composer addresses a subagent while its page is open (PR #4722, §4).

Opening a child's page retargets the dock's composer at that child instead of
greying it out: Enter steers the child (``child_input``), the busy-delivery
chord rides as ``delivery``, Esc recalls a queued steer (``child_recall``),
``/model`` / ``/effort`` / the effort cycle set the child's model
(``child_set_model``), and ctrl+c pauses a live child (``child_pause``) before
it means anything to the parent. Drafts are kept per target, so hopping into a
child and back never cross-wires what was typed. ``docs/SUBAGENT_COMPOSER.md``
is the contract; these tests drive the app through its real key path against
a recording session double that answers like the owner ``Session`` and the
follower ``AttachedSession`` (identical method surface).
"""

from __future__ import annotations

import asyncio
from typing import Any

import pytest

from local_operator.harness.types import Message
from local_operator.session.errors import ChildInputRefused
from local_operator.tui.app import RECALL_DECLINE_NOTICE, OperatorApp
from local_operator.tui.widgets.editor import Editor
from local_operator.tui.widgets.status_line import ADDRESSED_MARKER, SubagentBand
from local_operator.tui.widgets.subagent_view import (
    OPERATOR_ECHO_PREFIX,
    SubagentView,
    composer_note,
    fold_transcript_entries,
)

from .test_band_panels import FakeSession, _async_factory, _fake_jobs
from .test_subagent_view import TRAJECTORY, _job_with


class _Node:
    def __init__(self, job_id: str, label: str, status: str) -> None:
        self.job_id = job_id
        self.label = label
        self.status = status
        self.session_id = f"child-{job_id}"
        self.session_dir = None


class _Comms:
    """The slice of ``SubagentComms`` the page and the app read."""

    def __init__(self, *nodes: _Node) -> None:
        self._nodes = {node.job_id: node for node in nodes}

    def node(self, job_id: str) -> _Node | None:
        return self._nodes.get(job_id)

    def parent(self, job_id: str) -> None:
        return None

    def ancestors(self, job_id: str) -> list[Any]:
        return []

    def children(self, job_id: str) -> list[Any]:
        return []

    def descendants(self, job_id: str) -> list[Any]:
        return []

    def session_dir_of(self, job_id: str) -> None:
        return None

    def roots(self) -> list[_Node]:
        return list(self._nodes.values())


class _ChildSession(FakeSession):
    """Records every child op the composer issues; answers like the owner."""

    def __init__(self) -> None:
        super().__init__()
        self.child_inputs: list[dict[str, Any]] = []
        self.child_models: list[dict[str, Any]] = []
        self.child_recalls: list[tuple[str, str]] = []
        self.child_pauses: list[str] = []
        self.status_reads: list[str] = []
        self.input_outcome = "injected"
        self.input_error: Exception | None = None
        self.recall_answer = True
        self.status_payload: dict[str, Any] = {
            "model": {
                "provider": "anthropic",
                "model_id": "claude-sonnet-5",
                "label": "anthropic/claude-sonnet-5",
            },
            "effort": "medium",
            "effort_choices": ["low", "medium", "high"],
        }

    async def child_status(self, job_id: str) -> dict[str, Any]:
        self.status_reads.append(job_id)
        return {"job_id": job_id, **self.status_payload}

    async def child_input(
        self,
        job_id: str,
        message: Message,
        *,
        delivery: str | None = None,
        resume: bool = False,
        model: str | None = None,
    ) -> dict[str, Any]:
        self.child_inputs.append(
            {"job_id": job_id, "message": message, "delivery": delivery, "resume": resume}
        )
        if self.input_error is not None:
            error, self.input_error = self.input_error, None
            raise error
        if self.input_outcome == "resumed":
            return {
                "detail": "resumed",
                "job_id": f"{job_id}-r2",
                "outcome": "resumed",
                "resumed_from": job_id,
            }
        return {"detail": "ok", "job_id": job_id, "outcome": self.input_outcome}

    async def child_set_model(
        self, job_id: str, *, provider=None, model_id=None, effort=None
    ) -> dict[str, Any]:
        self.child_models.append(
            {"job_id": job_id, "provider": provider, "model_id": model_id, "effort": effort}
        )
        label = (
            f"{provider}/{model_id}"
            if provider and model_id
            else self.status_payload["model"]["label"]
        )
        return {
            "detail": "switched",
            "model_label": label,
            "effort": effort or self.status_payload["effort"],
            "effort_choices": self.status_payload["effort_choices"],
        }

    async def child_recall(self, job_id: str, command_id: str) -> bool:
        self.child_recalls.append((job_id, command_id))
        return self.recall_answer

    async def child_pause(self, job_id: str, *, reason: str = "") -> dict[str, Any]:
        self.child_pauses.append(job_id)
        return {"detail": "paused", "job_id": job_id, "outcome": "paused"}


def _session(status: str = "running", job_id: str = "sub-1") -> _ChildSession:
    session = _ChildSession()
    job = _job_with(TRAJECTORY, status=status)
    job.id = job_id
    job.label = "reviewer"
    session.jobs = _fake_jobs(job)
    session._subagent_comms = _Comms(_Node(job_id, "reviewer", status))
    return session


async def _boot(pilot: Any, app: OperatorApp) -> Editor:
    for _ in range(200):
        if app._session is not None:
            break
        await pilot.pause()
        await asyncio.sleep(0.01)
    assert app._session is not None, "the session never booted"
    editor = app.query_one(Editor)
    editor.focus()
    await pilot.pause()
    return editor


async def _settle(pilot: Any, app: OperatorApp) -> None:
    """Let the ``child-composer`` workers (the async op round-trips) land."""
    for _ in range(3):
        workers = [w for w in app.workers if w.group == "child-composer"]
        if workers:
            await app.workers.wait_for_complete(workers)
        await pilot.pause()


async def _open(pilot: Any, app: OperatorApp, job_id: str = "sub-1") -> SubagentView:
    app._open_subagent_view(job_id)
    await _settle(pilot, app)
    return app.query_one(SubagentView)


# -- target switching -------------------------------------------------------


@pytest.mark.asyncio
async def test_opening_a_child_page_retargets_the_composer_and_isolates_drafts() -> None:
    session = _session()
    app = OperatorApp(_async_factory(session))
    async with app.run_test(size=(120, 36)) as pilot:
        editor = await _boot(pilot, app)
        editor.text = "parent draft"
        await _open(pilot, app)

        assert app._composer_target == "sub-1"
        assert editor.read_only is False and editor.can_focus is True
        assert editor.text == "", "the parent's draft is parked, not shown to the child"
        assert editor.placeholder == "Message reviewer…"
        assert session.status_reads == ["sub-1"], "the composer fetched the child's rungs once"

        editor.text = "child draft"
        await pilot.press("escape")
        await pilot.pause()
        assert app._subagent_view is None
        assert app._composer_target is None
        assert editor.text == "parent draft", "closing restores the parent's own draft"
        assert app._composer_drafts["sub-1"][0] == "child draft"

        await _open(pilot, app)
        assert editor.text == "child draft", "and the child's draft comes back on reopen"


@pytest.mark.asyncio
async def test_an_empty_label_child_renders_the_raw_job_id_everywhere() -> None:
    """Regression (merge-gate round 2): a child with no authored label has
    only manufactured fallbacks to show. The composer placeholder/notices
    and the page title must render the raw job id — never a humanized
    pseudo-name (``Sub 1``) — matching the roster's raw-id fallback and
    the breadcrumb's verbatim ancestors."""
    session = _session()
    session.jobs.get("sub-1").label = ""
    session._subagent_comms.node("sub-1").label = ""
    app = OperatorApp(_async_factory(session))
    async with app.run_test(size=(120, 36)) as pilot:
        editor = await _boot(pilot, app)
        view = await _open(pilot, app)
        assert app._composer_target_label() == "sub-1"
        assert editor.placeholder == "Message sub-1…"
        assert view._label == "sub-1"


@pytest.mark.asyncio
async def test_the_band_marks_the_addressed_childs_model_and_effort() -> None:
    session = _session()
    app = OperatorApp(_async_factory(session))
    async with app.run_test(size=(140, 36)) as pilot:
        await _boot(pilot, app)
        await _open(pilot, app)
        status = app._status
        assert status is not None
        band = status._subagent
        assert isinstance(band, SubagentBand) and band.addressed
        # The live `child_status` reading wins over the launch-time job row.
        assert band.model_label == "anthropic/claude-sonnet-5"
        assert band.effort == "medium"
        row = app.query_one("#status-band").render()
        assert f"{ADDRESSED_MARKER} " in str(row)
        assert status._shown_effort() == f"{ADDRESSED_MARKER} medium"


def test_the_addressed_mark_is_absent_while_the_page_is_only_read() -> None:
    from local_operator.tui.widgets.status_line import StatusLine

    line = StatusLine.__new__(StatusLine)
    line._subagent = SubagentBand(model_label="x/y", effort="high", addressed=False)
    line._effort = "low"
    line._model_label = "x/y"
    assert line._shown_effort() == "high"
    line._subagent = SubagentBand(model_label="x/y", effort="high", addressed=True)
    assert line._shown_effort() == f"{ADDRESSED_MARKER} high"


# -- submit routing ---------------------------------------------------------


@pytest.mark.asyncio
async def test_enter_sends_to_the_child_with_the_configured_delivery_and_echoes_you() -> None:
    session = _session()
    app = OperatorApp(_async_factory(session))
    async with app.run_test(size=(120, 36)) as pilot:
        editor = await _boot(pilot, app)
        view = await _open(pilot, app)
        before = list(app._transcript_view().blocks())
        editor.text = "focus on the retry loop"
        await pilot.press("enter")
        await _settle(pilot, app)

        assert len(session.child_inputs) == 1
        sent = session.child_inputs[0]
        assert sent["job_id"] == "sub-1"
        assert sent["message"].text == "focus on the retry loop"
        assert sent["delivery"] == "steer"
        assert sent["resume"] is False
        assert (
            list(app._transcript_view().blocks()) == before
        ), "nothing lands in the parent transcript"
        page = " ".join(view.rendered_rows())
        assert "focus on the retry loop" in page
        # The echo is the same receipt block a durable operator row renders,
        # headed "You" (actor=operator), never the parent's or child's name.
        from local_operator.tui.widgets.transcript import HubMessageBlock

        echo = [block for block in view._blocks if isinstance(block, HubMessageBlock)]
        assert len(echo) == 1
        assert echo[0]._sender_name() == ("You", False)
        assert view.operator_echo_keys() == [str(sent["message"].id)]
        assert "steer sent to reviewer" in page
        assert editor.text == ""


@pytest.mark.asyncio
async def test_the_queue_chord_rides_as_delivery_queue() -> None:
    session = _session()
    app = OperatorApp(_async_factory(session))
    async with app.run_test(size=(120, 36)) as pilot:
        editor = await _boot(pilot, app)
        await _open(pilot, app)
        editor.text = "after this step"
        app._submit_prompt("after this step", delivery="queue")
        await _settle(pilot, app)
        assert session.child_inputs[-1]["delivery"] == "queue"


@pytest.mark.asyncio
async def test_a_settled_child_is_sent_with_resume_and_rekeys_on_the_new_id() -> None:
    session = _session(status="completed")
    session.input_outcome = "resumed"
    app = OperatorApp(_async_factory(session))
    async with app.run_test(size=(120, 36)) as pilot:
        editor = await _boot(pilot, app)
        view = await _open(pilot, app)
        assert view.composer_state() == "settled"
        assert composer_note("settled") in view.rendered_rows()[-1]
        editor.text = "pick it back up"
        await pilot.press("enter")
        await _settle(pilot, app)

        assert session.child_inputs[0]["resume"] is True
        # The ack's id is canonical: page, target and status snapshot follow it.
        assert app._composer_target == "sub-1-r2"
        assert app.query_one(SubagentView).job_id == "sub-1-r2"
        assert "sub-1" not in app._child_composer_status
        assert "sub-1-r2" in app._child_composer_status


@pytest.mark.asyncio
async def test_a_child_not_live_refusal_hands_the_text_back_and_arms_resume() -> None:
    session = _session()
    session.input_error = ChildInputRefused("child_not_live", job_id="sub-1", resumable=True)
    app = OperatorApp(_async_factory(session))
    async with app.run_test(size=(120, 36)) as pilot:
        editor = await _boot(pilot, app)
        view = await _open(pilot, app)
        editor.text = "are you there"
        await pilot.press("enter")
        await _settle(pilot, app)

        assert editor.text == "are you there", "a refused message is never lost"
        assert view.operator_echo_keys() == [], "and its echo row is taken back"
        assert "press enter again to resume" in " ".join(view.rendered_rows())
        assert session.child_inputs[0]["resume"] is False
        await pilot.press("enter")
        await _settle(pilot, app)
        assert session.child_inputs[1]["resume"] is True, "the second press resumes"


@pytest.mark.asyncio
async def test_an_old_runtime_latches_the_unsupported_note() -> None:
    session = _session()
    session.input_error = RuntimeError("unknown op: 'child_input'")
    app = OperatorApp(_async_factory(session))
    async with app.run_test(size=(120, 36)) as pilot:
        editor = await _boot(pilot, app)
        view = await _open(pilot, app)
        editor.text = "hello"
        await pilot.press("enter")
        await _settle(pilot, app)
        assert view.composer_state() == "unsupported"
        assert composer_note("unsupported") in view._composer_hint.rendered()
        assert editor.text == "hello"


# -- Esc recall -------------------------------------------------------------


@pytest.mark.asyncio
async def test_esc_recalls_the_newest_queued_child_steer_into_the_composer() -> None:
    session = _session()
    app = OperatorApp(_async_factory(session))
    async with app.run_test(size=(120, 36)) as pilot:
        editor = await _boot(pilot, app)
        view = await _open(pilot, app)
        editor.text = "use the direct API"
        await pilot.press("enter")
        await _settle(pilot, app)
        message_id = str(session.child_inputs[0]["message"].id)
        assert view.operator_echo_keys() == [message_id]

        await pilot.press("escape")
        await _settle(pilot, app)
        assert session.child_recalls == [("sub-1", message_id)]
        assert editor.text == "use the direct API"
        assert view.operator_echo_keys() == []
        assert app._subagent_view is view, "the recall spent the press; the page stays"


@pytest.mark.asyncio
async def test_esc_with_a_draft_declines_the_recall_and_keeps_the_page() -> None:
    session = _session()
    app = OperatorApp(_async_factory(session))
    async with app.run_test(size=(120, 36)) as pilot:
        editor = await _boot(pilot, app)
        view = await _open(pilot, app)
        editor.text = "first"
        await pilot.press("enter")
        await _settle(pilot, app)
        editor.text = "a new draft"
        await pilot.press("escape")
        await _settle(pilot, app)
        assert session.child_recalls == []
        assert editor.text == "a new draft"
        assert view.operator_echo_keys() != []
        assert (
            any(RECALL_DECLINE_NOTICE in row for row in view.rendered_rows())
            or app._stop_notice is not None
        )


@pytest.mark.asyncio
async def test_esc_with_nothing_queued_climbs_the_page() -> None:
    session = _session()
    app = OperatorApp(_async_factory(session))
    async with app.run_test(size=(120, 36)) as pilot:
        await _boot(pilot, app)
        await _open(pilot, app)
        await pilot.press("escape")
        await pilot.pause()
        assert app._subagent_view is None
        assert session.child_recalls == []


# -- model / effort ---------------------------------------------------------


@pytest.mark.asyncio
async def test_slash_model_switches_the_child_not_the_parent() -> None:
    session = _session()
    app = OperatorApp(_async_factory(session))
    async with app.run_test(size=(120, 36)) as pilot:
        editor = await _boot(pilot, app)
        await _open(pilot, app)
        parent_models = list(getattr(session, "set_model_calls", []))
        editor.text = "/model openai/gpt-6"
        await pilot.press("enter")
        await _settle(pilot, app)
        assert session.child_models == [
            {"job_id": "sub-1", "provider": "openai", "model_id": "gpt-6", "effort": None}
        ]
        assert list(getattr(session, "set_model_calls", [])) == parent_models
        assert app._child_composer_status["sub-1"]["model"]["label"] == "openai/gpt-6"


@pytest.mark.asyncio
async def test_slash_effort_and_the_cycle_step_the_childs_ladder() -> None:
    session = _session()
    app = OperatorApp(_async_factory(session))
    async with app.run_test(size=(120, 36)) as pilot:
        editor = await _boot(pilot, app)
        view = await _open(pilot, app)
        editor.text = "/effort high"
        await pilot.press("enter")
        await _settle(pilot, app)
        assert session.child_models[-1] == {
            "job_id": "sub-1",
            "provider": None,
            "model_id": None,
            "effort": "high",
        }
        assert app._child_effort("sub-1") == "high"

        app.action_cycle_effort()
        await _settle(pilot, app)
        assert session.child_models[-1]["effort"] == "low", "wraps past the top rung"
        assert app._child_effort("sub-1") == "low"

        editor.text = "/effort"
        await pilot.press("enter")
        await _settle(pilot, app)
        assert "levels: low medium high" in " ".join(view.rendered_rows())


@pytest.mark.asyncio
async def test_a_follower_routes_model_and_effort_to_the_child_not_the_owners_slash() -> None:
    """Measured on an attached viewer: with `/effort` advertised by the owner
    as an authoritative slash, the follower forwarded `/effort low` typed on a
    child's page to the OWNER's `set_effort`, which answered with the parent
    model's ladder refusal in the main transcript. On a child's page the two
    commands are pulled back local and reach the owner as `child_set_model`,
    and the pullback is not read as "unadvertised" by the shared-slash guard."""
    from local_operator.session.frontend_state import (
        CommandScope,
        FrontendSessionState,
        SlashCapability,
    )

    session = _session()
    routed: list[tuple[str, str]] = []

    async def route_shared_slash(command: str, args: str, images=()):  # noqa: ANN001
        routed.append((command, args))
        return "routed"

    session.route_shared_slash = route_shared_slash  # type: ignore[attr-defined]
    session.frontend_state = FrontendSessionState(  # type: ignore[attr-defined]
        session_id=session.session_id,
        epoch="owner",
        slash_capabilities=[
            SlashCapability(
                command=command,
                scope=CommandScope.AUTHORITATIVE_SESSION,
                operation="slash",
            )
            for command in ("model", "effort", "goal")
        ],
    )
    app = OperatorApp(_async_factory(session))
    async with app.run_test(size=(120, 36)) as pilot:
        editor = await _boot(pilot, app)
        view = await _open(pilot, app)
        before = list(app._transcript_view().blocks())
        editor.text = "/effort low"
        await pilot.press("enter")
        await _settle(pilot, app)
        assert "reasoning effort: low" in " ".join(view.rendered_rows())
        editor.text = "/model openai/gpt-6"
        await pilot.press("enter")
        await _settle(pilot, app)
        assert routed == [], "neither command may reach the owner as its own slash"
        assert [(m["effort"], m["model_id"]) for m in session.child_models] == [
            ("low", None),
            (None, "gpt-6"),
        ]
        assert list(app._transcript_view().blocks()) == before, "main transcript untouched"

        # Off the page the same commands take the owner's route again.
        app._close_subagent_view()
        await pilot.pause()
        editor.text = "/effort low"
        await pilot.press("enter")
        await _settle(pilot, app)
        assert routed == [("effort", "low")]


# -- Stop -------------------------------------------------------------------


@pytest.mark.asyncio
async def test_ctrl_c_pauses_a_live_child_before_touching_the_parent() -> None:
    session = _session()
    app = OperatorApp(_async_factory(session))
    async with app.run_test(size=(120, 36)) as pilot:
        await _boot(pilot, app)
        view = await _open(pilot, app)
        app.action_interrupt()
        await _settle(pilot, app)
        assert session.child_pauses == ["sub-1"]
        assert session.aborts == [], "the parent's turn is untouched"
        assert app._subagent_view is view, "the page stays up for the resume"
        assert app._exit_hint is None, "the exit ladder is not armed"
        assert "reviewer paused" in " ".join(view.rendered_rows())


@pytest.mark.asyncio
async def test_ctrl_c_on_a_settled_child_reaches_the_parent() -> None:
    session = _session(status="completed")
    app = OperatorApp(_async_factory(session))
    async with app.run_test(size=(120, 36)) as pilot:
        await _boot(pilot, app)
        await _open(pilot, app)
        app.action_interrupt()
        await _settle(pilot, app)
        assert session.child_pauses == []
        assert app._subagent_view is None, "the parent's interrupt closes the page as before"


# -- state notes and rows ---------------------------------------------------


def test_state_note_selection() -> None:
    assert composer_note("live") == "message this subagent · esc recalls a queued steer"
    assert composer_note("pending") == "queued until it starts"
    assert composer_note("paused").startswith("paused")
    assert composer_note("settled") == "sending will resume this subagent"
    assert composer_note("unsupported") == "this runtime predates subagent messaging"


@pytest.mark.asyncio
async def test_composer_state_follows_the_page() -> None:
    session = _session()
    app = OperatorApp(_async_factory(session))
    async with app.run_test(size=(120, 36)) as pilot:
        await _boot(pilot, app)
        view = await _open(pilot, app)
        assert view.composer_state() == "live"
        view._queued = True
        assert view.composer_state() == "pending"
        view._queued = False
        view._paused = True
        assert view.composer_state() == "paused"
        view._paused = False
        view._status = "completed"
        assert view.composer_state() == "settled"
        view.set_composer_unsupported(True)
        assert view.composer_state() == "unsupported"


def test_durable_operator_rows_render_as_you() -> None:
    """The journal fact and the stamped user row both carry actor=operator."""
    from local_operator.harness.comms import (
        HUB_COMMUNICATION_CUSTOM_TYPE,
        format_operator_message,
    )
    from local_operator.session.transcript import TranscriptEntry

    stamped = Message.user(format_operator_message("look at ingest.py"))
    stamped.provider_payload = {
        "hub_receipt": {
            "direction": "to_child",
            "body": "look at ingest.py",
            "actor": "operator",
            "surface": "tui",
            "steer": True,
            "expects_reply": False,
        }
    }
    entries = [
        TranscriptEntry(
            id=stamped.id, ts=1.0, type="message", payload=stamped.model_dump(mode="json")
        ),
        TranscriptEntry(
            id="fact-1",
            ts=2.0,
            type="custom",
            payload={
                "custom_type": HUB_COMMUNICATION_CUSTOM_TYPE,
                "details": {
                    "direction": "to_child",
                    "body": "second",
                    "actor": "operator",
                    "surface": "tui",
                    "kind": "steer",
                    "communication_id": "cmd-2",
                    "job_id": "sub-1",
                    "label": "reviewer",
                },
            },
        ),
    ]
    rows = fold_transcript_entries(entries)
    operator_rows = [row for row in rows if (row.details or {}).get("actor") == "operator"]
    assert len(operator_rows) == 2
    assert all(row.kind == "parent_message" for row in operator_rows)
    assert operator_rows[0].text == "look at ingest.py"
    assert (operator_rows[1].details or {})["communication_id"] == "cmd-2"


def test_a_recalled_steer_fact_leaves_the_page_with_its_retraction() -> None:
    """`kind: recalled` under the same communication_id drops BOTH facts; an
    unrelated steer with another id still renders."""
    from local_operator.harness.comms import (
        HUB_COMMUNICATION_CUSTOM_TYPE,
        RECALLED_KIND,
    )
    from local_operator.session.transcript import TranscriptEntry

    def fact(entry_id: str, body: str, kind: str, communication_id: str) -> TranscriptEntry:
        return TranscriptEntry(
            id=entry_id,
            ts=1.0,
            type="custom",
            payload={
                "custom_type": HUB_COMMUNICATION_CUSTOM_TYPE,
                "details": {
                    "direction": "to_child",
                    "body": body,
                    "actor": "operator",
                    "kind": kind,
                    "communication_id": communication_id,
                    "job_id": "sub-1",
                    "label": "reviewer",
                },
            },
        )

    rows = fold_transcript_entries(
        [
            fact("f1", "taken back", "steer", "cmd-1"),
            fact("f2", "kept", "steer", "cmd-2"),
            fact("f3", "taken back", RECALLED_KIND, "cmd-1"),
        ]
    )
    bodies = [(row.details or {}).get("body") for row in rows if row.kind == "parent_message"]
    assert bodies == ["kept"]


@pytest.mark.asyncio
async def test_an_operator_resumed_launch_prompt_renders_as_you_not_as_a_brief() -> None:
    """A child the operator resumed from the composer is relaunched with the
    `<operator-message>` envelope as its prompt. Measured on the real path
    before this: the page painted the raw XML ("The operator — the human this
    session ultimately serves — is speaking to you directly…") as the child's
    brief, twice (the synthetic head and the durable launch row)."""
    from local_operator.harness.comms import format_operator_message
    from local_operator.session.transcript import TranscriptEntry

    envelope = format_operator_message("focus on the retry loop")
    launch = Message.user(envelope)
    app = OperatorApp(_async_factory(_session()))
    async with app.run_test(size=(120, 36)) as pilot:
        await _boot(pilot, app)
        view = SubagentView("sub-2")
        await app.mount(view)
        await pilot.pause()
        _show_resumed(view, envelope, launch)
        head = view._known["__prompt__"]
        assert head.kind == "parent_message"
        assert head.text == "focus on the retry loop"
        assert (head.details or {})["actor"] == "operator"
        assert "<operator-message>" not in head.text

        # Once the durable launch row arrives it is the SAME "You" row, matched
        # as the current launch so the synthetic head retires instead of
        # doubling.
        durable = TranscriptEntry(
            id=f"subagent-launch:{launch.id}",
            ts=1.0,
            type="message",
            payload=launch.model_dump(mode="json"),
        )
        view._history_entries = fold_transcript_entries([durable])
        entries = view._chronological_entries()
        bodies = [(e.kind, e.text, (e.details or {}).get("actor")) for e in entries]
        assert bodies.count(("parent_message", "focus on the retry loop", "operator")) == 1
        assert all("<operator-message>" not in e.text for e in entries)
        assert view._launch_prompts[f"subagent-launch:{launch.id}"] == "focus on the retry loop"


def _show_resumed(view: SubagentView, envelope: str, launch: Message) -> None:
    view.show(
        job_id="sub-2",
        label="reviewer",
        status="running",
        queued=False,
        elapsed="1s",
        events=[],
        prompt=envelope,
        launch_message_id=f"subagent-launch:{launch.id}",
        launch_prompts={
            "subagent-launch:old": "REVIEW_CHILD: review",
            f"subagent-launch:{launch.id}": envelope,
        },
    )


@pytest.mark.asyncio
async def test_an_echo_retires_when_its_journal_twin_lands() -> None:
    session = _session()
    app = OperatorApp(_async_factory(session))
    async with app.run_test(size=(120, 36)) as pilot:
        await _boot(pilot, app)
        view = await _open(pilot, app)
        key = view.echo_operator_message("cmd-9", "hello child")
        assert key == f"{OPERATOR_ECHO_PREFIX}cmd-9"
        assert view.operator_echo_keys() == ["cmd-9"]
        from local_operator.tui.widgets.subagent_view import SubagentEntry

        view._history_entries = [
            SubagentEntry(
                "fact-9",
                "parent_message",
                text="hello child",
                details={
                    "direction": "to_child",
                    "body": "hello child",
                    "actor": "operator",
                    "communication_id": "cmd-9",
                },
            )
        ]
        entries = view._chronological_entries()
        assert [e.key for e in entries if e.key.startswith(OPERATOR_ECHO_PREFIX)] == []
        assert any(e.key == "fact-9" for e in entries)


# -- round-1 remediation: owner Esc recall, delivered prune, resume prefix, label hint ----


class _OwnerLikeChildSession(_ChildSession):
    """The OWNER path: ``Session.child_input`` hands the composer's own Message
    to ``comms.operator_input``, which rewrites its text into the model-facing
    ``<operator-message>`` envelope IN PLACE (``replace_user_text``)."""

    async def child_input(  # type: ignore[override]
        self, job_id, message, **kwargs  # noqa: ANN001
    ):
        from local_operator.harness.comms import replace_user_text

        out = await super().child_input(job_id, message, **kwargs)
        replace_user_text(
            message, f"<operator-message>\nenvelope\n\n{message.text}\n</operator-message>"
        )
        return out


@pytest.mark.asyncio
async def test_owner_esc_recall_reloads_the_typed_text_not_the_envelope() -> None:
    """Round 1, M3 (QA row 26): on the owner TUI, Esc after a queued steer put
    the ``<operator-message>`` XML in the composer because the recall reloaded
    ``message.text`` after comms had rewritten it in place."""
    session = _OwnerLikeChildSession()
    job = _job_with(TRAJECTORY, status="running")
    job.id = "sub-1"
    job.label = "reviewer"
    session.jobs = _fake_jobs(job)
    session._subagent_comms = _Comms(_Node("sub-1", "reviewer", "running"))
    app = OperatorApp(_async_factory(session))
    async with app.run_test(size=(120, 36)) as pilot:
        editor = await _boot(pilot, app)
        view = await _open(pilot, app)
        editor.text = "owner chord: both"
        await pilot.press("enter")
        await _settle(pilot, app)
        sent = session.child_inputs[0]["message"]
        assert sent.text.startswith("<operator-message>"), "the owner double must rewrite in place"

        await pilot.press("escape")
        await _settle(pilot, app)
        assert session.child_recalls == [("sub-1", str(sent.id))]
        assert editor.text == "owner chord: both"
        assert "<operator-message>" not in editor.text
        assert view.operator_echo_keys() == []


@pytest.mark.asyncio
async def test_esc_never_recalls_a_steer_the_child_already_read() -> None:
    """Round 1, m2: a held steer whose journal twin landed on the page was
    delivered; Esc must not "recall" it (echo gone, text reloaded, press spent)
    but climb the page as if nothing were held."""
    from local_operator.tui.widgets.subagent_view import SubagentEntry

    session = _session()
    app = OperatorApp(_async_factory(session))
    async with app.run_test(size=(120, 36)) as pilot:
        editor = await _boot(pilot, app)
        view = await _open(pilot, app)
        editor.text = "delivered already"
        await pilot.press("enter")
        await _settle(pilot, app)
        message_id = str(session.child_inputs[0]["message"].id)
        # The child's journal confirms it read the row.
        view._history_entries = [
            SubagentEntry(
                "fact-d",
                "parent_message",
                text="delivered already",
                details={
                    "direction": "to_child",
                    "body": "delivered already",
                    "actor": "operator",
                    "communication_id": message_id,
                },
            )
        ]
        view._chronological_entries()
        assert view.delivered_operator_echoes() == {message_id}

        await pilot.press("escape")
        await pilot.pause()
        assert session.child_recalls == [], "a delivered row is not recallable"
        assert editor.text == ""
        assert app._subagent_view is None, "Esc climbed the page instead of spending itself"
        assert app._held_child_steers == []


@pytest.mark.asyncio
async def test_a_resumed_launch_with_a_resume_prefix_still_renders_as_you() -> None:
    """Round 1, M5 (QA row 34): the REAL relaunch row is ``[resume context …]`` +
    preamble + envelope (``run_subagent`` prepends both), so a prefix-only
    envelope match painted the operator's words as the parent's brief."""
    from local_operator.harness.comms import format_operator_message
    from local_operator.session.transcript import TranscriptEntry

    envelope = format_operator_message("owner resume: carry on")
    row_text = (
        "[resume context — the previous attempt ended: paused by the operator. "
        "Continue from where it left off.]\n\nYou are a reviewer.\n\n" + envelope
    )
    launch = Message.user(row_text)
    app = OperatorApp(_async_factory(_session()))
    async with app.run_test(size=(120, 36)) as pilot:
        await _boot(pilot, app)
        view = SubagentView("sub-2")
        await app.mount(view)
        await pilot.pause()
        _show_resumed(view, row_text, launch)
        head = view._known["__prompt__"]
        assert head.kind == "parent_message" and (head.details or {})["actor"] == "operator"
        assert head.text == "owner resume: carry on"

        durable = TranscriptEntry(
            id=f"subagent-launch:{launch.id}",
            ts=1.0,
            type="message",
            payload=launch.model_dump(mode="json"),
        )
        view._history_entries = fold_transcript_entries([durable])
        entries = view._chronological_entries()
        bodies = [(e.kind, e.text, (e.details or {}).get("actor")) for e in entries]
        assert bodies.count(("parent_message", "owner resume: carry on", "operator")) == 1
        assert not any(e.kind == "prompt" and "carry on" in e.text for e in entries), bodies
        assert view._launch_prompts[f"subagent-launch:{launch.id}"] == "owner resume: carry on"


@pytest.mark.asyncio
async def test_the_placeholder_keeps_the_label_across_a_resume_rekey() -> None:
    """Round 1, n2: right after a resume the roster does not yet name the new
    job, so the placeholder read the raw id; the predecessor's label is kept."""
    session = _session(status="completed")
    session.input_outcome = "resumed"
    app = OperatorApp(_async_factory(session))
    async with app.run_test(size=(120, 36)) as pilot:
        editor = await _boot(pilot, app)
        await _open(pilot, app)
        editor.text = "carry on"
        await pilot.press("enter")
        await _settle(pilot, app)
        assert app._composer_target == "sub-1-r2"
        assert app._composer_target_label() == "reviewer"
        assert "sub-1-r2" not in str(editor.placeholder)
        assert "reviewer" in str(editor.placeholder)


def test_each_folded_steer_fact_carries_its_own_communication_id() -> None:
    """Found by pyright in round-1 remediation (``communication_id`` possibly
    unbound): the fold's third pass read the loop variable the SECOND pass left
    behind, so with two operator facts in one window both folded rows carried
    the LAST fact's id — and the page would retire the wrong echo."""
    from local_operator.harness.comms import HUB_COMMUNICATION_CUSTOM_TYPE
    from local_operator.session.transcript import TranscriptEntry

    def fact(entry_id: str, body: str, communication_id: str) -> TranscriptEntry:
        return TranscriptEntry(
            id=entry_id,
            ts=1.0,
            type="custom",
            payload={
                "custom_type": HUB_COMMUNICATION_CUSTOM_TYPE,
                "details": {
                    "direction": "to_child",
                    "body": body,
                    "actor": "operator",
                    "kind": "steer",
                    "communication_id": communication_id,
                    "job_id": "sub-1",
                    "label": "reviewer",
                },
            },
        )

    rows = fold_transcript_entries([fact("f1", "first", "cmd-1"), fact("f2", "second", "cmd-2")])
    ids = [
        (row.details or {}).get("communication_id") for row in rows if row.kind == "parent_message"
    ]
    assert ids == ["cmd-1", "cmd-2"]
