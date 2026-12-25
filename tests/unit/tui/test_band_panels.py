"""The dock band panels (todo + subagent) — the new chrome above the composer.

The build wave wrote these widgets but never mounted or tested them; the
integration committed them into ``app.py`` compose() with a 1 Hz poll and
Subagent* event handlers. These tests drive the REAL mounted panels through
the app, so visibility toggling (empty vs populated), the refresh path, and
the trajectory modal are asserted the way a user reaches them — not as
isolated widget calls that can pass while the wiring is dead.
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import Callable, Sequence
from types import SimpleNamespace
from typing import Any

import pytest
from rich.cells import cell_len
from rich.style import Style
from rich.text import Text
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.css.query import NoMatches

from local_operator.harness.types import ImageContent
from local_operator.session.naming import ConversationName
from local_operator.session.protocol import CompactionOutcome, RuntimeLocality
from local_operator.tui import theme as theme_mod
from local_operator.tui.app import OperatorApp
from local_operator.tui.events import SubagentEnded, SubagentStarted
from local_operator.tui.widgets.editor import Editor
from local_operator.tui.widgets.status_line import format_agents
from local_operator.tui.widgets.subagent_panel import (
    MAX_SUBAGENT_ROWS,
    Density,
    JobStats,
    SubagentPanel,
    SubagentRow,
    SummaryCounts,
    compose_row,
    compose_summary,
    row_facts,
)
from local_operator.tui.widgets.todo_panel import MAX_TODO_ROWS, TodoPanel
from tests.unit.tui.conftest import await_session_boot


@pytest.mark.asyncio
async def test_todo_panel_reads_selected_child_snapshot_without_root_leakage(tmp_path) -> None:
    from local_operator.session.transcript import Transcript
    from local_operator.tools.builtin import TODO_STORE

    child = Transcript(tmp_path / "child")
    await child.append_custom(
        "todo_snapshot",
        {
            "items": [
                {
                    "name": "Child",
                    "items": [{"text": "child only", "status": "pending", "reason": ""}],
                }
            ]
        },
    )
    TODO_STORE["root"] = [
        {"name": "Root", "items": [{"text": "root only", "status": "pending", "reason": ""}]}
    ]
    try:
        panel = TodoPanel()
        session = type("Session", (), {"session_id": "root"})()
        panel.sync(session, session_id="child", transcript_directory=str(child.directory))
        # Historical transcript fallback is deliberately off-loop; the first
        # sync schedules one worker read and the callback repaints from cache.
        for _ in range(50):
            if "child only" in str(panel._body.content):
                break
            await asyncio.sleep(0.01)
        assert "child only" in str(panel._body.content)
        assert "root only" not in str(panel._body.content)
        panel.sync(session, session_id="missing")
        assert panel.display is False
    finally:
        TODO_STORE.pop("root", None)
        TODO_STORE.pop("child", None)
        TODO_STORE.pop("missing", None)


class FakeSession:
    """Minimal SessionProtocol the app can boot against."""

    # Runtime role (SessionProtocol). This fake stands in for an OWNER:
    # it carries no attached runtime, which is what the absent legacy
    # `is_remote` meant.
    owns_runtime = True
    outcome_is_synchronous = True
    runtime_locality: RuntimeLocality = "this-process"

    def __init__(self) -> None:
        self.prompts: list[str] = []
        self.aborts: list[str] = []
        self.disposed = False
        self._handlers: list[Any] = []
        self.jobs: Any = None
        self._subagent_comms: Any = None
        self._history: list[Any] = []
        self.asides: list[list[Any]] = []
        self.adopted: list[list[Any]] = []

    @property
    def session_id(self) -> str:
        return "sess"

    @property
    def agent_id(self) -> str:
        return "agent"

    @property
    def is_streaming(self) -> bool:
        return False

    @property
    def model_label(self) -> str:
        return "test/model"

    @property
    def model(self) -> Any:
        return None

    @property
    def effective_model(self) -> Any:
        # The fake never falls back, so selection and effective agree.
        return self.model

    @property
    def effective_model_label(self) -> str:
        return self.model_label

    def set_model(
        self, model: Any, *, explicit: bool = False, effort_choice: object = None
    ) -> None:
        pass

    @property
    def goal(self) -> str:
        return getattr(self, "_goal", "")

    def set_goal(self, text: str) -> str:
        self._goal = (text or "").strip()
        return self._goal

    @property
    def variables(self) -> Any:
        """Memory-only store for ``/credential``. Created on first use so
        tests that never touch credentials pay nothing for the property."""
        store = getattr(self, "_variables", None)
        if store is None:
            from local_operator.variables import VariableStore

            store = self._variables = VariableStore(cwd="/tmp", env={})
        return store

    async def variables_op(
        self, action: str, key: str = "", value: str = "", value_type: str = ""
    ) -> dict[str, Any]:
        """The REAL verb table against this fake's (empty) kernel registry.

        ``SessionProtocol`` declares code memory for every session shape and the
        desktop route reaches it BY NAME through the bridge's facade, so a double
        without it does not type as a session at all — the drift the declaration
        exists to catch rather than a test-only nuisance.

        The fake owns no interpreter, so the table answers exactly what a real
        session whose runtime has never run a cell answers: observed/absent for a
        read, ``no_kernel`` for a write. Delegating rather than hand-writing that
        envelope keeps ONE copy of the frozen shape in the tree, so the double
        cannot certify a branch the real session does not have.
        """
        from local_operator.session.variable_ops import run_variable_verb

        return await run_variable_verb(
            f"fake-{id(self):x}",
            action,
            key,
            value,
            value_type,
            redact=getattr(getattr(self, "variables", None), "redact", None),
        )

    async def credential_op(self, action: str, key: str = "", value: str = "") -> dict[str, Any]:
        """The REAL verb table against this fake's store, not a stub of it.

        ``SessionProtocol`` declares this verb for every session shape, and
        the TUI's submit seam probes it BY NAME — a double lacking it
        silently degrades every credential gesture driven through it to
        "this session cannot hold credentials", and a fake that swallows the
        verb is how #891 passed four review streams on an unreachable path.
        The canonical delegation rationale lives on
        ``test_app_pilot.FakeSession.credential_op``.
        """
        from local_operator.session.credential_ops import run_credential_verb

        return await run_credential_verb(
            self.variables, getattr(self, "journal_credential_change", None), action, key, value
        )

    async def seed_history(self, messages: list[Any]) -> None:
        pass

    async def prompt(self, text: str, images: Sequence[ImageContent] | None = None) -> None:
        self.prompts.append(text)

    def steer(self, text: str, images: Sequence[ImageContent] | None = None) -> None:
        pass

    def queued_steering(self) -> list[Any]:
        return []

    def steer_message(self, message: Any) -> None:
        pass

    def recall_steering(self, message: Any) -> bool:
        return False

    def set_approval_handler(self, handler: Any | None) -> None:
        self.approval_handler = handler

    def set_ask_handler(self, handler: Any | None) -> None:
        # The TUI installs the `ask` tool's picker surface on boot; fakes only
        # need to accept it.
        self.ask_handler = handler

    def abort(self, reason: str = "interrupted") -> None:
        self.aborts.append(reason)

    def cancel_subagents(self, reason: str = "interrupted") -> int:
        """No subagents in this fake; the protocol requires the method."""
        return 0

    def running_subagents(self) -> int:
        """No subagents in this fake; the protocol requires the method."""
        return 0

    def subscribe(self, handler: Any) -> Any:
        self._handlers.append(handler)

        def unsubscribe() -> None:
            if handler in self._handlers:
                self._handlers.remove(handler)

        return unsubscribe

    @property
    def conversation_name(self) -> str:
        return self.conversation_name_state.text

    @property
    def conversation_name_state(self) -> ConversationName:
        # The real holder, created on first read: `user_set` precedence (a
        # human rename outranks every generated title, forever) is behaviour
        # the TUI reads before it spends a re-title call, so a fake that
        # reimplemented it as a bare string would hide a regression in it.
        state = getattr(self, "_name_state", None)
        if state is None:
            state = self._name_state = ConversationName()
        return state

    def set_conversation_name(self, text: str, *, user_set: bool = True) -> str:
        return self.conversation_name_state.set(text, user_set=user_set)

    async def complete_once(self, system: str, prompt: str) -> str:
        return ""

    async def dispose(self) -> None:
        self.disposed = True

    def history(self) -> list[Any]:
        return self._history

    def emit(self, event: Any) -> None:
        for handler in list(self._handlers):
            handler(event)

    async def complete_aside(
        self,
        turns: list[Any],
        *,
        aside_instruction: bool = True,
        on_delta: Callable[[str], None] | None = None,
        on_usage: Callable[[Any], None] | None = None,
    ) -> str:
        # Recorded, not answered: the aside's no-trace contract is proven
        # against the real Session in tests/unit/session/test_aside.py. Here
        # the only thing that must hold is that the app can call it.
        self.asides.append(list(turns))
        return ""

    async def adopt_aside(self, messages: list[Any]) -> None:
        self.adopted.append(list(messages))

    async def compact_now(self) -> CompactionOutcome:
        # No history to compact: this fake never carries a conversation, which
        # is the state a real session answers with the same refusal.
        return CompactionOutcome(
            ran=False, reason="nothing_to_compact", detail="nothing to compact"
        )

    # -- operator -> subagent composer family (docs/SUBAGENT_COMPOSER.md §3) --
    # ``SessionProtocol`` declares these five on BOTH session kinds, so a double
    # without them no longer types as a session at all: every boot against it
    # becomes a pyright error, which is the drift the declaration exists to
    # catch. Mirror the owner (``Session._child_comms``) rather than invent an
    # ack: delegate to ``_subagent_comms`` when a test installed one, otherwise
    # refuse with ``unknown_job`` exactly as a session that never delegated does.

    def _child_comms(self) -> Any:
        from local_operator.session.errors import ChildInputRefused

        comms = getattr(self, "_subagent_comms", None)
        if comms is None or not callable(getattr(comms, "operator_input", None)):
            raise ChildInputRefused("unknown_job", job_id="")
        return comms

    async def child_input(
        self,
        job_id: str,
        message: Any,
        *,
        delivery: str | None = None,
        resume: bool = False,
        model: str | None = None,
    ) -> dict[str, Any]:
        return await self._child_comms().operator_input(
            job_id, message, delivery=delivery, resume=resume, model=model
        )

    async def child_set_model(
        self,
        job_id: str,
        *,
        provider: str | None = None,
        model_id: str | None = None,
        effort: str | None = None,
    ) -> dict[str, Any]:
        return await self._child_comms().operator_set_model(
            job_id, provider=provider, model_id=model_id, effort=effort
        )

    async def child_recall(self, job_id: str, command_id: str) -> bool:
        return bool(self._child_comms().recall_steer(job_id, command_id))

    async def child_pause(self, job_id: str, *, reason: str = "") -> dict[str, Any]:
        return await self._child_comms().operator_pause(job_id, reason=reason)

    async def child_status(self, job_id: str) -> dict[str, Any]:
        return self._child_comms().child_status(job_id)


def _async_factory(session: FakeSession):
    """The app's factory must return an awaitable; boot does ``await`` on it."""

    async def factory() -> FakeSession:
        return session

    return factory


def _fake_jobs(*jobs: Any) -> Any:
    class _Manager:
        def list(self, *, registrant_id: str | None = None) -> list[Any]:
            return list(jobs)

        def get(self, job_id: str, *, registrant_id: str | None = None) -> Any:
            for job in jobs:
                if str(getattr(job, "id", "")) == job_id:
                    return job
            return None

    return _Manager()


class _Job:
    def __init__(self, job_id: str, label: str, status: str = "running") -> None:
        self.id = job_id
        self.type = "task"
        self.status = status
        self.label = label
        self.start_time = 1_700_000_000.0
        # Mirrors ``AsyncJob.started_at``: when the runner actually began, or
        # ``None`` if it never did. Defaulted to ``None`` so a fixture that
        # does not think about it says "never ran" — the same default the real
        # model carries, and the discriminator ``cancel()`` stamps on.
        self.started_at: float | None = None
        # Mirrors ``AsyncJob.queued``: admitted to the ledger but held behind
        # the capacity gate, which carries ``status == "running"`` while not
        # actually running. Declared so a test can set it without inventing an
        # attribute the real model has.
        self.queued: bool = False
        self.result_text: str | None = None
        self.error_text: str | None = None
        self.settled_at: float | None = None
        # Mirrors ``AsyncJob.restored``: rehydrated from a previous session's
        # roster on resume. Declared (rather than set ad hoc by the one test
        # that needs it) because retention EXEMPTS it — see
        # ``jobs.retention_expired`` — so a fixture missing the attribute would
        # be silently answering "not restored" through a ``getattr`` default.
        self.restored: bool = False
        self.trajectory: list[dict[str, Any]] | None = None
        # Mirrors ``AsyncJob.agent_role``/``effort``: the child's role and
        # effort tier, recorded at launch. Defaulted to the real model's
        # not-recorded conventions — a plain fixture is a ``task`` with no tier
        # — so a test that does not think about them gets the common case.
        self.agent_role: str | None = "task"
        self.effort: str | None = None
        # Mirrors ``AsyncJob.cut_off_cause``: a token from
        # ``incidents.CUT_OFF_CAUSES`` when a runtime death cut this child's run
        # off, ``""`` when it ended any other way. Declared rather than set ad
        # hoc because the dock ROW reads it to choose its word (design round 2,
        # D8), so a fixture that forgets it would be answering "no cut-off"
        # through a ``getattr`` default instead of through the model's own.
        self.cut_off_cause: str = ""


@pytest.fixture(autouse=True)
def _clean_todo_store():
    """Reset the shared todo store between tests (it is module-global in the
    tool registry, so one test's seed leaks into the next otherwise)."""
    from local_operator.tools import builtin

    builtin.TODO_STORE.clear()
    yield
    builtin.TODO_STORE.clear()


@pytest.mark.asyncio
async def test_band_panels_hidden_when_empty_and_shown_when_populated() -> None:
    """Both panels collapse to zero height with nothing to show, and appear
    once their ledger/store has content — the visibility is per-panel, so an
    idle session costs the layout nothing."""
    from local_operator.tools import builtin

    session = FakeSession()
    app = OperatorApp(_async_factory(session))
    async with app.run_test(size=(100, 28)) as pilot:
        # Wait for the SESSION, not a frame count. The app paints before its
        # session exists (the factory is awaited in a boot worker) and both
        # panels read their content off it, so a repaint that lands in that
        # window finds no jobs and no todos and hides them both — which reads
        # as this assertion failing for a reason that has nothing to do with
        # visibility. The same race costs `test_app_pilot`'s first test on
        # `main`; here it is deterministic enough to fix rather than tolerate.
        for _ in range(80):
            await pilot.pause()
            if app._session is not None:
                break
        assert app._session is not None, "the session never booted"
        todo = app.query_one(TodoPanel)
        sub = app.query_one(SubagentPanel)
        assert todo.display is False
        assert sub.display is False

        # Give the session a task job + a todo list, then repaint via the same
        # path the 1 Hz poll uses.
        session.jobs = _fake_jobs(_Job("sub-1", "summarize workspace"))
        builtin.TODO_STORE["sess"] = [
            {"text": "wire the band", "status": "done"},
            {"text": "capture frames", "status": "pending"},
        ]
        app._refresh_band()
        await pilot.pause()
        assert sub.display is True
        assert todo.display is True

        # Draining both sides hides them again.
        session.jobs = _fake_jobs()
        builtin.TODO_STORE["sess"] = []
        app._refresh_band()
        await pilot.pause()
        assert sub.display is False
        assert todo.display is False


@pytest.mark.asyncio
async def test_subagent_panel_bounds_to_newest_slice_and_expands_in_start_order() -> None:
    """The default roster preserves the relevant tail without reversing it;
    its keyboard disclosure reveals every retained child, and the press after
    that collapses the roster AND shrinks the panel to the summary row in one
    step (#525 design §1: the roster's collapse is folded into the forward
    cycle rather than being a fourth stop). The press after that hides it,
    and the one after brings the preview back exactly as it was."""
    session = FakeSession()
    jobs = [_Job(f"sub-{index:02d}", f"task {index:02d}") for index in range(1, 13)]
    session.jobs = _fake_jobs(*jobs)
    app = OperatorApp(_async_factory(session))
    async with app.run_test(size=(100, 30)) as pilot:
        for _ in range(80):
            await pilot.pause()
            if app._session is not None:
                break
        app._refresh_band()
        await pilot.pause()
        panel = app.query_one(SubagentPanel)

        visible = [row.job_id for row in panel.query(SubagentRow) if row.display]
        assert visible == [f"sub-{index:02d}" for index in range(7, 13)]
        assert panel.predicted_rows() == MAX_SUBAGENT_ROWS
        assert str(panel._affordance.content) == "+6 earlier · ctrl+g to expand"

        await pilot.press("ctrl+g")
        await pilot.pause()
        assert [row.job_id for row in panel.query(SubagentRow) if row.display] == [
            f"sub-{index:02d}" for index in range(1, 13)
        ]
        assert str(panel._affordance.content) == "ctrl+g to shrink"

        await pilot.press("ctrl+g")
        await pilot.pause()
        assert panel.density is Density.SUMMARY
        assert panel._expanded is False
        assert [row.job_id for row in panel.query(SubagentRow) if row.display] == []
        assert app.focused is app.query_one(Editor)

        await pilot.press("ctrl+g")
        await pilot.pause()
        assert panel.density is Density.HIDDEN
        assert panel.display is False

        await pilot.press("ctrl+g")
        await pilot.pause()
        assert panel.density is Density.FULL
        assert [row.job_id for row in panel.query(SubagentRow) if row.display] == visible
        assert str(panel._affordance.content) == "+6 earlier · ctrl+g to expand"


@pytest.mark.asyncio
async def test_clicking_subagent_disclosure_preserves_composer_focus_and_input() -> None:
    """Pointer disclosure is only a visibility gesture; unlike ``ctrl+g``, it
    must not silently opt the user into keyboard roster navigation or divert
    the next character away from their draft."""
    session = FakeSession()
    session.jobs = _fake_jobs(
        *[_Job(f"sub-{index:02d}", f"task {index:02d}") for index in range(1, 13)]
    )
    app = OperatorApp(_async_factory(session))
    async with app.run_test(size=(100, 30)) as pilot:
        for _ in range(80):
            await pilot.pause()
            if app._session is not None:
                break
        app._refresh_band()
        await pilot.pause()
        editor = app.query_one(Editor)
        editor.text = "draft"
        editor.move_cursor(editor._end_of_buffer())
        editor.focus()

        await pilot.click("#subagent-affordance")
        await pilot.pause()
        assert app.focused is editor
        assert app.query_one(SubagentPanel)._expanded is True
        await pilot.press("x")
        assert editor.text == "draftx"

        # The second click on the affordance is the forward cycle: collapse
        # AND shrink to the summary row, with the composer still focused.
        await pilot.click("#subagent-affordance")
        await pilot.pause()
        assert app.focused is editor
        panel = app.query_one(SubagentPanel)
        assert panel._expanded is False
        assert panel.density is Density.SUMMARY
        await pilot.press("y")
        assert editor.text == "draftxy"

        # The header is the pointer target in every density (#525 design §3):
        # in summary the affordance row is gone, so the caption is what the
        # user has to click to keep cycling, and it too leaves the draft alone.
        await pilot.click("#subagent-header")
        await pilot.pause()
        assert panel.density is Density.HIDDEN
        assert app.focused is editor
        await pilot.press("z")
        assert editor.text == "draftxyz"
        # Hidden has no header to click; the key is the way back.
        await pilot.press("ctrl+g")
        await pilot.pause()
        assert panel.density is Density.FULL
        assert panel._expanded is False
        await pilot.click("#subagent-header")
        await pilot.pause()
        # With overflow the header click is the expand step, same as the key
        # would be, and still does not enter navigation.
        assert panel._expanded is True
        assert app.focused is editor
        await pilot.press("w")
        assert editor.text == "draftxyzw"


@pytest.mark.asyncio
async def test_subagent_expansion_traverses_every_row_and_escape_restores_composer() -> None:
    session = FakeSession()
    session.jobs = _fake_jobs(
        *[_Job(f"sub-{index:02d}", f"task {index:02d}") for index in range(1, 31)]
    )
    app = OperatorApp(_async_factory(session))
    async with app.run_test(size=(100, 30)) as pilot:
        for _ in range(80):
            await pilot.pause()
            if app._session is not None:
                break
        app._refresh_band()
        await pilot.pause()
        editor = app.query_one(Editor)
        editor.text = "draft survives roster navigation"

        await pilot.press("ctrl+g")
        await pilot.pause()
        assert app.focused is app.query_one(SubagentRow)
        for _ in range(29):
            await pilot.press("down")
        await pilot.pause()
        assert isinstance(app.focused, SubagentRow)
        assert app.focused.job_id == "sub-30"
        panel = app.query_one(SubagentPanel)
        # The expanded roster virtualizes to one viewport: traversal advances
        # the logical window instead of accumulating off-screen DOM rows.
        assert sum(row.display for row in panel.query(SubagentRow)) < 30
        assert panel._navigation_index == 29

        await pilot.press("escape")
        await pilot.pause()
        assert app.focused is editor
        assert editor.text == "draft survives roster navigation"


@pytest.mark.asyncio
async def test_subagent_disclosure_hides_without_overflow_and_resize_recovers_geometry() -> None:
    session = FakeSession()
    session.jobs = _fake_jobs(
        *[_Job(f"sub-{index:02d}", f"task {index:02d}") for index in range(1, 31)]
    )
    app = OperatorApp(_async_factory(session))
    async with app.run_test(size=(100, 30)) as pilot:
        for _ in range(80):
            await pilot.pause()
            if app._session is not None:
                break
        app._refresh_band()
        await pilot.pause()
        await pilot.press("ctrl+g")
        await pilot.pause()
        await pilot.resize_terminal(50, 16)
        for _ in range(4):
            await pilot.pause()
        await pilot.resize_terminal(100, 30)
        for _ in range(4):
            await pilot.pause()
        assert app.screen.virtual_size == app.screen.size, {
            "panel": app.query_one(SubagentPanel).size,
            "list": app.query_one(SubagentPanel)._list.size,
            "band": app.query_one("#band").size,
            "predicted": app.query_one(SubagentPanel).predicted_rows(),
        }

        session.jobs = _fake_jobs(*[_Job(f"small-{index}", f"small {index}") for index in range(6)])
        app._refresh_band()
        await pilot.pause()
        panel = app.query_one(SubagentPanel)
        assert panel._affordance.display is False
        assert panel.predicted_rows() == 7


@pytest.mark.asyncio
async def test_todo_panel_renders_items_with_done_and_pending() -> None:
    """The todo panel's body shows the list with done items struck through —
    the readable mid-conversation progress surface, not a bare count."""
    from local_operator.tools import builtin

    session = FakeSession()
    app = OperatorApp(_async_factory(session))
    async with app.run_test(size=(100, 28)) as pilot:
        await await_session_boot(app)
        await pilot.pause()
        builtin.TODO_STORE["sess"] = [
            {"text": "wire the band", "status": "done"},
            {"text": "capture frames", "status": "pending"},
        ]
        app._refresh_band()
        await pilot.pause()
        todo = app.query_one(TodoPanel)
        body_plain = str(todo._body.content).replace("\n", " ").replace(" ", "")
        assert "wiretheband" in body_plain
        assert "captureframes" in body_plain
        # The fraction says what it counts, and with nothing abandoned there is
        # no dropped segment to state.
        assert "1/2resolved" in body_plain
        assert "dropped" not in body_plain


@pytest.mark.asyncio
async def test_todo_panel_renders_blocked_and_dropped_and_counts_resolved() -> None:
    """All four statuses, in the tool's own marks, with the header counting
    progress toward a FINISHED list: done and dropped need no more work, while
    blocked stays visibly open (with what it waits on) because it is the one row
    the user has to act on. A blocked item counted as complete is how a stalled
    list reads as a finished one. Each settled/open state that needs saying says
    it in one grammar (``text — state``), so no two statuses are a single glyph
    apart."""
    from local_operator.tools import builtin

    session = FakeSession()
    app = OperatorApp(_async_factory(session))
    async with app.run_test(size=(100, 28)) as pilot:
        await await_session_boot(app)
        await pilot.pause()
        builtin.TODO_STORE["sess"] = [
            {"text": "wire the band", "status": "done"},
            {"text": "pick a domain", "status": "blocked", "reason": "needs the user"},
            {"text": "old plan", "status": "dropped"},
            {"text": "capture frames", "status": "pending"},
            {"text": "from the future", "status": "unheard-of"},
        ]
        app._refresh_band()
        await pilot.pause()
        todo = app.query_one(TodoPanel)
        body = str(todo._body.content)

        assert "- [x] wire the band" in body
        assert "- [~] pick a domain — blocked: needs the user" in body
        assert "- [-] old plan — dropped" in body
        assert "- [ ] capture frames" in body
        # An unknown future status renders as OPEN, never as complete.
        assert "- [ ] from the future" in body
        # done + dropped out of five; blocked, pending and the unknown are open.
        # The word is what stops the sum reading as five finished items, and the
        # abandoned count is stated rather than folded in.
        assert body.split("\n")[0] == "Todos · 2/5 resolved · 1 dropped"


def _style_at(row: Text, needle: str) -> Style:
    """The style covering ``needle``'s first cell in a built row.

    Rich types a span's style as ``str | Style`` (a span may carry a style
    NAME), so it is parsed rather than returned as-is: every caller here reads
    ``.color`` off the result.
    """
    start = row.plain.index(needle)
    for span in reversed(row.spans):
        if span.start <= start < span.end:
            return Style.parse(span.style) if isinstance(span.style, str) else span.style
    raise AssertionError(f"no span covers {needle!r} in {row.plain!r}")


def _ink(style: Style) -> str:
    assert style.color is not None and style.color.triplet is not None
    return style.color.triplet.hex.lower()


@pytest.mark.asyncio
async def test_todo_header_names_its_arithmetic_and_the_abandoned_count() -> None:
    """``n/total`` counted abandoned work as progress with no word for it: one
    ``done`` beside four ``dropped`` rendered ``Todos · 5/5``, which is exactly
    what a finished plan looks like. The sum stays — a fully triaged list is not
    stalled — and the words that make it honest come back: ``resolved``, plus
    the abandoned count stated BESIDE the fraction rather than hidden inside
    it."""
    from local_operator.tools import builtin

    session = FakeSession()
    app = OperatorApp(_async_factory(session))
    async with app.run_test(size=(100, 28)) as pilot:
        await await_session_boot(app)
        await pilot.pause()
        builtin.TODO_STORE["sess"] = [
            {"text": "ship the guardrail", "status": "done"},
            {"text": "add the phase headers", "status": "dropped"},
            {"text": "rewrite the store", "status": "dropped"},
            {"text": "extend the tool schema", "status": "dropped"},
            {"text": "backfill the old sessions", "status": "dropped"},
        ]
        app._refresh_band()
        await pilot.pause()
        todo = app.query_one(TodoPanel)
        assert str(todo._body.content).split("\n")[0] == "Todos · 5/5 resolved · 4 dropped"


@pytest.mark.asyncio
async def test_todo_rows_separate_done_from_dropped_and_pending_from_blocked() -> None:
    """Inside each tier the statuses were one dim character apart: ``- [x]``
    beside ``- [-]`` made a finished item and an abandoned one read as the same
    thing, and ``blocked`` sat in ``pending``'s ink with its reason at 4.18:1 —
    the least legible text in the band, on the one row the user has to act on.

    Open-vs-settled is still luminance and must not regress; WHICH state inside
    a tier is a word."""
    session = FakeSession()
    app = OperatorApp(_async_factory(session))
    async with app.run_test(size=(100, 28)) as pilot:
        await await_session_boot(app)
        await pilot.pause()
        panel = app.query_one(TodoPanel)
        done = panel._item_row("finished work", "done")
        dropped = panel._item_row("abandoned work", "dropped")
        pending = panel._item_row("open work", "pending")
        blocked = panel._item_row("stuck work", "blocked", "needs the user")
        bare = panel._item_row("stuck work", "blocked")

        # Open vs settled: settled work is quiet and struck, open work is not.
        for row, word in ((done, "finished"), (dropped, "abandoned")):
            style = _style_at(row, word)
            assert style.strike is True
            assert _ink(style) == theme_mod.semantic_color("dim")
        assert not _style_at(pending, "open").strike
        assert not _style_at(blocked, "stuck").strike

        # The two settled states are no longer one glyph apart, and the tag is
        # NOT struck so it stays readable on a crossed-out row.
        assert done.plain == "- [x] finished work"
        assert dropped.plain == "- [-] abandoned work — dropped"
        assert not _style_at(dropped, "— dropped").strike

        # The blocked row is the loudest ink in the band rather than the
        # quietest, and it names its state whether or not a reason came with it
        # (which is what the tool's own receipt already writes).
        assert _ink(_style_at(pending, "open")) == theme_mod.semantic_color("muted")
        assert _ink(_style_at(blocked, "stuck")) == theme_mod.semantic_color("fg")
        assert blocked.plain == "- [~] stuck work — blocked: needs the user"
        assert bare.plain == "- [~] stuck work — blocked"
        # The part that says what it waits on is legible now, not `dim`.
        assert _ink(_style_at(blocked, "needs the user")) == theme_mod.semantic_color("muted")


@pytest.mark.asyncio
async def test_todo_rows_clip_with_a_visible_ellipsis_at_a_narrow_width() -> None:
    """The rows' own ``no_wrap``/``overflow="ellipsis"`` pair never fired:
    ``#band`` is ``width: auto`` and its slots are ``1fr``, so the band measured
    the widest row — 129 cells inside a 50-cell screen — and the container cut
    the rest flush against the edge. A blocked reason stopped mid-word with
    nothing saying it continued. Clipping against the screen makes the marker
    real and stops the band overflowing sideways at the same time."""
    from rich.cells import cell_len

    from local_operator.tools import builtin

    session = FakeSession()
    app = OperatorApp(_async_factory(session))
    async with app.run_test(size=(52, 24)) as pilot:
        await await_session_boot(app)
        await pilot.pause()
        builtin.TODO_STORE["sess"] = [
            {
                "text": "decide the compaction default",
                "status": "blocked",
                "reason": "waiting on the user to confirm the ceiling and the percentage",
            }
        ]
        app._refresh_band()
        await pilot.pause()
        panel = app.query_one(TodoPanel)
        row = str(panel._body.content).split("\n")[1]

        assert panel._row_cells() == app.screen.size.width - 2  # the dock's rail
        # Never wider than the budget, and never more than one cell under it:
        # rstripping the cut can hand a cell back, which is the whole point of
        # doing it before the marker goes on.
        assert panel._row_cells() - 1 <= cell_len(row) <= panel._row_cells()
        assert row.endswith("…")
        # Never "word …": the same row must not truncate in two typographic
        # styles one column apart.
        assert not row.endswith(" …")
        # The band no longer drives the screen's width from a natural row size.
        assert app.screen.query_one("#todo-body").size.width == panel._row_cells()
        assert tuple(app.screen.virtual_size) == tuple(app.screen.size)


@pytest.mark.asyncio
async def test_todo_row_cap_follows_the_screen_and_the_marker_counts_the_hidden() -> None:
    """An absolute cap of eight asked for ten rows inside a twelve-row screen,
    and ``Screen { overflow: hidden }`` swallowed the difference silently: the
    header and the first three rows were clipped ABOVE the top edge while the
    surviving ``… 4 more todos`` counted only the tail the panel dropped itself
    — seven were actually unseen. The cap answers to the height now, and the
    marker counts every item the reader cannot see."""
    from local_operator.tools import builtin

    session = FakeSession()
    app = OperatorApp(_async_factory(session))
    async with app.run_test(size=(100, 14)) as pilot:
        await await_session_boot(app)
        await pilot.pause()
        builtin.TODO_STORE["sess"] = [
            {"text": f"step {n} of the plan", "status": "pending"} for n in range(1, 13)
        ]
        app._refresh_band()
        await pilot.pause()
        panel = app.query_one(TodoPanel)
        lines = str(panel._body.content).split("\n")

        assert app.screen.size.height == 12
        # 12 rows of screen, 8 of them the dock's, leaving header + 2 + marker.
        #
        # The band's top inset (`#band.has-slot`) is NOT among them at this
        # size: it is withheld at or below a 12-row screen, where the dock
        # already crowds the terminal and the row would come out of this
        # panel's items. So the arithmetic here is the same as before the inset
        # existed — which is the point of the floor, and why this test is
        # unchanged from `main` while the taller sizes shifted by a row.
        assert panel._body_rows() == 4
        assert len(lines) == 4
        assert lines[0] == "Todos · 0/12 resolved"
        assert lines[1:3] == ["- [ ] step 1 of the plan", "- [ ] step 2 of the plan"]
        assert lines[-1] == "… 10 more todos"
        # Nothing clipped upward, and the band fits the screen it is drawn in.
        assert app.screen.query_one("#todo-body").region.y >= 0
        assert tuple(app.screen.virtual_size) == tuple(app.screen.size)

    # The floor: a 12-row TERMINAL leaves three rows for the whole panel, so the
    # marker is the row that goes — an item is worth more than a count the
    # header's own denominator already implies, and dropping it is what keeps
    # the band inside the screen at all.
    #
    # Driven mid-session, which is the state a todo list exists in. The BOOT
    # splash asks for one content row where an empty transcript asks for none
    # (measured: `TranscriptView` region height 1 vs 0 at this size), so at this
    # one size the splash is a row over on its own; the panel is already at its
    # floor and cannot pay for it.
    short = OperatorApp(_async_factory(FakeSession()))
    async with short.run_test(size=(100, 12)) as pilot:
        await await_session_boot(short)
        await pilot.pause()
        await pilot.press(*"go")
        await pilot.press("enter")
        await pilot.pause()
        short._refresh_band()
        await pilot.pause()
        panel = short.query_one(TodoPanel)
        lines = str(panel._body.content).split("\n")

        assert short.screen.size.height == 10
        assert panel._body_rows() == 2
        assert lines == ["Todos · 0/12 resolved", "- [ ] step 1 of the plan"]
        assert short.screen.query_one("#todo-body").region.y >= 0
        assert tuple(short.screen.virtual_size) == tuple(short.screen.size)


@pytest.mark.asyncio
async def test_todo_shows_a_ninth_row_rather_than_a_one_item_marker() -> None:
    """``… 1 more todo`` costs exactly the row the item costs, so the panel
    spends it on the item. The height is identical either way, which is what
    keeps going one over the cap safe at the boundary."""
    from local_operator.tools import builtin

    session = FakeSession()
    app = OperatorApp(_async_factory(session))
    async with app.run_test(size=(100, 28)) as pilot:
        await await_session_boot(app)
        await pilot.pause()
        builtin.TODO_STORE["sess"] = [
            {"text": f"step {n} of the plan", "status": "pending"}
            for n in range(1, MAX_TODO_ROWS + 2)
        ]
        app._refresh_band()
        await pilot.pause()
        panel = app.query_one(TodoPanel)
        lines = str(panel._body.content).split("\n")

        assert panel._body_rows() == MAX_TODO_ROWS + 2
        assert len(lines) == MAX_TODO_ROWS + 2  # header + every item, no marker
        assert lines[-1] == f"- [ ] step {MAX_TODO_ROWS + 1} of the plan"
        assert "more todos" not in str(panel._body.content)


@pytest.mark.asyncio
async def test_todo_panel_repaints_when_only_a_blocker_reason_changes() -> None:
    """The equality guard keys on the reason too: re-blocking an item with a new
    reason changes what the row says, and a guard blind to it would leave the
    stale wait on screen."""
    from local_operator.tools import builtin

    session = FakeSession()
    app = OperatorApp(_async_factory(session))
    async with app.run_test(size=(100, 28)) as pilot:
        await await_session_boot(app)
        await pilot.pause()
        builtin.TODO_STORE["sess"] = [
            {"text": "pick a domain", "status": "blocked", "reason": "waiting on legal"}
        ]
        app._refresh_band()
        await pilot.pause()
        todo = app.query_one(TodoPanel)
        assert "waiting on legal" in str(todo._body.content)

        builtin.TODO_STORE["sess"][0]["reason"] = "waiting on the user"
        app._refresh_band()
        await pilot.pause()
        assert "waiting on the user" in str(todo._body.content)


@pytest.mark.asyncio
async def test_subagent_panel_opens_full_page_view() -> None:
    """Clicking/selecting a subagent row opens the full-page view rendering
    the job's retained events — the click-through a user reaches the child's
    work through."""
    session = FakeSession()
    job = _Job("sub-1", "summarize workspace", status="running")
    job.trajectory = [
        {"type": "message_start", "message": {"role": "assistant", "id": "m1"}},
        {
            "type": "message_update",
            "message": {"id": "m1", "role": "assistant"},
            "delta": "child did it",
        },
        {
            "type": "message_end",
            "message": {
                "id": "m1",
                "role": "assistant",
                "content": [{"type": "text", "text": "child did it"}],
            },
        },
        {
            "type": "tool_execution_start",
            "tool_call_id": "c1",
            "tool_name": "read",
            "args": {"path": "x"},
        },
        {
            "type": "tool_execution_end",
            "tool_call_id": "c1",
            "tool_name": "read",
            "result": {"is_error": False},
        },
    ]
    session.jobs = _fake_jobs(job)
    app = OperatorApp(_async_factory(session))
    async with app.run_test(size=(100, 28)) as pilot:
        await await_session_boot(app)
        await pilot.pause()
        app._refresh_band()
        await pilot.pause()
        sub = app.query_one(SubagentPanel)
        assert sub.display is True
        # open the page through the same callback the row uses
        app._open_subagent_view("sub-1")
        await pilot.pause()
        from local_operator.tui.widgets.subagent_view import SubagentView

        view = app.query_one(SubagentView)
        rendered = " ".join(view.rendered_rows())
        assert "child did it" in rendered, rendered
        assert "summarize workspace" in rendered, rendered


@pytest.mark.asyncio
async def test_todo_panel_hides_on_store_error_or_empty() -> None:
    """A missing/empty store degrades to a hidden panel — never a crash."""
    session = FakeSession()
    app = OperatorApp(_async_factory(session))
    async with app.run_test(size=(100, 28)) as pilot:
        await await_session_boot(app)
        await pilot.pause()
        todo = app.query_one(TodoPanel)
        app._refresh_band()
        await pilot.pause()
        assert todo.display is False


@pytest.mark.asyncio
async def test_subagent_band_does_not_crush_the_transcript() -> None:
    """D-01 regression: a populated subagent band must stay as tall as its
    rows, not stretch to fill the screen and push the transcript to one row.

    The inner rows container defaulted to ``1fr``, so one subagent ballooned
    the band across the whole terminal. This measures the real layout: the
    band's rendered height must stay small (a handful of rows) and the
    transcript must keep the bulk of the vertical budget.
    """
    session = FakeSession()
    session.jobs = _fake_jobs(_Job("sub-1", "summarize workspace"))
    app = OperatorApp(_async_factory(session))
    async with app.run_test(size=(100, 28)) as pilot:
        await await_session_boot(app)
        await pilot.pause()
        app._refresh_band()
        await pilot.pause()

        from local_operator.tui.widgets.subagent_panel import SubagentPanel
        from local_operator.tui.widgets.transcript import TranscriptView

        sub = app.query_one(SubagentPanel)
        transcript = app.query_one(TranscriptView)
        input_shell = app.query_one("#input-shell")
        assert sub.display is True
        # The band (header + one row + slot padding) must be a few rows, NOT
        # the full height. The transcript must keep the great majority.
        band_height = sub.region.height
        trans_height = transcript.region.height
        assert band_height <= 4, f"band ballooned to {band_height} rows"
        assert trans_height >= 10, f"transcript crushed to {trans_height} rows"
        # D-15-01: the band's content must sit ABOVE the composer (the input
        # shell), never overlapping it — a sibling bottom-dock previously
        # painted the band's rows blank behind the input. The subagent panel's
        # bottom must end at or above the input shell's top.
        assert (
            sub.region.bottom <= input_shell.region.y
        ), f"subagent band ({sub.region}) overlaps input shell ({input_shell.region})"
        # And the row's text is actually rendered (not blanked).
        row = sub.query("SubagentRow")[0]
        assert "summarize workspace" in str(getattr(row, "content", ""))


@pytest.mark.asyncio
async def test_reordering_skips_a_row_the_list_does_not_own_yet() -> None:
    """`mount` and `remove` are deferred in Textual, so between two syncs closer
    together than the DOM's apply tick `_rows` can name a widget that is not a
    child yet - and `move_child` raises `WidgetError` on it rather than
    ignoring it.

    Observed as a hard crash in the band refresh, roughly one full-suite run in
    ten and never reproducibly in isolation, so the state is constructed
    directly here rather than raced for.
    """
    from local_operator.tui.widgets.subagent_panel import SubagentPanel, SubagentRow

    class Host(App[None]):
        def compose(self) -> ComposeResult:
            yield SubagentPanel(lambda *a: None)

    app = Host()
    async with app.run_test() as pilot:
        panel = app.query_one(SubagentPanel)
        await pilot.pause()
        panel._sync_rows([_Job("b", "Second")])
        await pilot.pause()
        assert list(panel._list.children), "the fixture never mounted a row"

        # Exactly the state a deferred mount leaves: named in `_rows`, absent
        # from the DOM, and sorted BEFORE the row that is mounted.
        orphan = SubagentRow("a", panel._on_open)
        panel._rows = {"a": orphan, **panel._rows}

        panel._sync_rows([_Job("a", "First"), _Job("b", "Second")])

        assert orphan not in panel._list.children
        assert [row for row in panel._list.children] == [panel._rows["b"]]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("height", "children"),
    [(20, 4), (24, 4), (28, 6), (32, 10)],
)
async def test_the_band_inset_never_costs_the_subagent_list_its_screen(
    height: int, children: int
) -> None:
    """The dock's top inset is only taken when there is a row to spare.

    `TodoPanel` charges itself for that row (`_band_inset_rows`), but
    `SubagentPanel` has NO row budget: it mounts one row per task job
    unconditionally. So on the subagent side the inset's row is charged to
    nobody and comes straight out of the transcript — measured at 100x16 with
    six children as virtual height 15 against a 14-row screen, where the same
    frame without the inset fits exactly.

    `AGENTS.md` is explicit that a screen whose virtual size exceeds its actual
    size is always a bug here: `Screen { overflow: hidden }` does not report it,
    it silently clips a row off the top. The inset is therefore gated — on the
    screen height and on the child count, both of which are known synchronously
    and so cannot change between the frame that paints and the frame after it.
    Gates that MEASURED the laid-out band were tried first and removed: every
    one of them flipped mid-repaint and traded this overflow for visible
    motion.

    Driven at MID heights on purpose. The seam suite runs everything at 40 rows,
    which is why this class of overflow was invisible to it.

    The cases here are the ones where the band FITS without the inset, which is
    what makes them a statement about the inset rather than about the panel. A
    tall enough child list overflows this app on its own — ten children need
    twelve rows, which no 16-row screen holds beside the composer, here and
    equally on `main` — and that pre-existing defect (`SubagentPanel` has no row
    cap, unlike `TodoPanel`) is out of scope: its fix is a row budget and an
    `… N more` line on that panel, not a spacing change.

    Choosing the cells is therefore part of the test. They were picked from a
    100-configuration sweep (screen heights 12-40 x todo-only / subagent-only /
    both) as cells where `main` does NOT overflow, so an overflow here is this
    change's doing and nothing else's. Over that whole sweep the inset overflows
    in a strict SUBSET of `main`'s cells — it fixes four and introduces none —
    which is the property this samples.
    """
    session = FakeSession()
    session.jobs = _fake_jobs(*[_Job(f"sub-{i}", f"child task {i}") for i in range(children)])
    app = OperatorApp(_async_factory(session))
    async with app.run_test(size=(100, height)) as pilot:
        await await_session_boot(app)
        await pilot.pause()
        app._refresh_band()
        for _ in range(4):
            await pilot.pause()

        screen = app.screen
        assert tuple(screen.virtual_size) == tuple(screen.size), (
            f"the band overflowed the screen at {height} rows with {children} children: "
            f"virtual={tuple(screen.virtual_size)} size={tuple(screen.size)}"
        )


@pytest.mark.asyncio
async def test_the_band_inset_survives_resizing_across_its_floor() -> None:
    """Shrinking and re-growing the terminal lands on the same frame each time.

    The dock's inset is gated on a SCREEN DIMENSION, and this is the property
    that makes that gate safe where the measured ones this replaced were not: a
    screen height cannot change between two frames of one repaint, so the answer
    cannot flip mid-paint. It can still be wrong across a RESIZE, which is the
    one input that does change it — and a gate with hysteresis would leave the
    band in a different state at 14 rows depending on whether the user got there
    by shrinking or by growing.

    Walked down past the floor and back up, asserting the state is a function of
    the height alone. The overflow assertion is deliberately paired with it: at
    these sizes `main` overflows at six of the ten steps and this walks through
    with one, so the floor is not buying stillness at the cost of the screen.
    """
    from local_operator.tools import builtin

    session = FakeSession()
    app = OperatorApp(_async_factory(session))
    async with app.run_test(size=(100, 30)) as pilot:
        for _ in range(80):
            await pilot.pause()
            if app._session is not None:
                break
        assert app._session is not None, "the session never booted"
        builtin.TODO_STORE[session.session_id] = [
            {"text": f"step {n}", "status": "pending"} for n in range(5)
        ]
        try:
            seen: dict[int, bool] = {}
            for height in (30, 16, 14, 13, 12, 13, 14, 16, 30):
                await pilot.resize_terminal(100, height)
                # NO manual `_refresh_band()`. The production resize path is
                # what is under test: `on_resize` schedules the band's
                # re-decision itself, and an earlier version of this test
                # supplied that call by hand — which made it pass while the
                # real app sat on the previous height's answer until the 1 Hz
                # poll. A test that provides the trigger it is meant to be
                # checking for asserts nothing.
                for _ in range(6):
                    await pilot.pause()

                screen = app.screen
                inset = app.query_one("#band").has_class("has-slot")
                # Same height, same answer — whichever direction it arrived from.
                if height in seen:
                    assert seen[height] == inset, (
                        f"the inset is {inset} at {height} rows going one way and "
                        f"{seen[height]} the other: the gate has hysteresis"
                    )
                seen[height] = inset
                assert tuple(screen.virtual_size) == tuple(screen.size), (
                    f"the band overflowed the screen at {height} rows: "
                    f"virtual={tuple(screen.virtual_size)} size={tuple(screen.size)}"
                )
            # And the gate did something across this walk, or the test proves
            # nothing: tall screens take the row and short ones do not.
            assert seen[30] is True
            assert seen[12] is False
        finally:
            builtin.TODO_STORE.pop(session.session_id, None)


@pytest.mark.asyncio
@pytest.mark.parametrize(("height", "children"), [(15, 5), (16, 6), (17, 7), (18, 8), (20, 10)])
async def test_the_inset_is_never_what_tips_a_long_subagent_list_over(
    height: int, children: int
) -> None:
    """The dock's inset must not be the row that overflows the screen.

    ``SubagentPanel`` has no row cap — it mounts one row per task job, unlike
    ``TodoPanel``, which budgets against the screen — so a long enough child
    list overruns the dock on its own, on this branch and on ``main`` alike.
    That defect is out of scope here. Not making it WORSE is not: the inset's
    row is exactly what tips a list that currently just fits.

    Each case is A/B'd against the identical frame with the class forced off, in
    the same checkout, so the comparison isolates the inset rather than
    comparing two builds.

    The cells are exactly those where the PREVIOUS head granted the inset and
    the inset then caused an overflow — found by sweeping heights 14-26 against
    1-10 children on that head and keeping every cell where the A/B diverged.
    Choosing them that way is what makes this a regression test rather than a
    restatement: on the fixed head the gate WITHHOLDS the row in all five, which
    is the fix, and the assertion below holds either by the row being refused or
    by it being granted without cost.

    An earlier version parameterized cells where the gate withheld the inset on
    both heads. Those compare one build against itself and can only ever pass —
    the test was green and vacuous.
    """

    async def _overflows(*, suppress_inset: bool) -> bool:
        session = FakeSession()
        session.jobs = _fake_jobs(*[_Job(f"sub-{i}", f"child {i}") for i in range(children)])
        app = OperatorApp(_async_factory(session))
        if suppress_inset:
            original = type(app)._sync_band_inset

            def without_inset(self: Any) -> None:
                original(self)
                # Same guard the real `_sync_band_inset` carries, and for the
                # same reason: this runs on every band refresh INCLUDING the
                # ones during boot, before `#band` is composed. The production
                # method swallows that (`except Exception: return`, "never
                # raises"), so a wrapper that queries unguarded raises
                # `NoMatches` out of a path the app treats as normal — which
                # surfaces as a boot-timing flake here rather than as a defect
                # in the app. Measured on a loaded host: the unguarded shape
                # fails intermittently with `NoMatches` on a screen still
                # classed `boot boot-card`.
                #
                # NARROWER than the production method's bare `except
                # Exception`, deliberately. There the breadth is the point (a
                # status surface must not be able to take the app down); here
                # the only expected failure is the not-yet-composed query, and
                # a test double that swallowed anything else would hide the
                # defect it exists to expose.
                try:
                    band = self.query_one("#band")
                except NoMatches:  # not composed yet (early boot)
                    return
                band.remove_class("has-slot")

            app._sync_band_inset = without_inset.__get__(app)  # type: ignore[method-assign]
        async with app.run_test(size=(100, height)) as pilot:
            for _ in range(80):
                await pilot.pause()
                if app._session is not None:
                    break
            assert app._session is not None, "the session never booted"
            for _ in range(4):
                app._refresh_band()
                for _ in range(3):
                    await pilot.pause()
            screen = app.screen
            return tuple(screen.virtual_size) != tuple(screen.size)

    # The A/B is only meaningful where the inset is actually GRANTED. Where the
    # gate withholds it the two runs are the same build painting the same frame,
    # and any difference between them is the subagent panel's own pre-existing
    # overflow — which varies run to run at the cells where its row count sits
    # exactly on the screen height, and would make this test flaky about a
    # defect it does not own.
    async def _inset_granted() -> bool:
        """Whether the gate actually gives this configuration the row."""
        session = FakeSession()
        session.jobs = _fake_jobs(*[_Job(f"sub-{i}", f"child {i}") for i in range(children)])
        app = OperatorApp(_async_factory(session))
        async with app.run_test(size=(100, height)) as pilot:
            for _ in range(80):
                await pilot.pause()
                if app._session is not None:
                    break
            for _ in range(4):
                app._refresh_band()
                for _ in range(3):
                    await pilot.pause()
            return app.query_one("#band").has_class("has-slot")

    # A cell where the gate withholds the row compares the same frame with
    # itself; the assertion still holds, and holds trivially. Recorded rather
    # than skipped so a reader can see which of the two ways each cell passes.
    granted = await _inset_granted()

    with_inset = await _overflows(suppress_inset=False)
    without_inset = await _overflows(suppress_inset=True)

    assert not (with_inset and not without_inset), (
        f"the inset caused an overflow at {height} rows with {children} children "
        f"that the same frame without it does not have "
        f"(inset granted here: {granted})"
    )


#: Conversation rows a resumed session must still have on the shortest terminal
#: the operator actually uses (24 rows). Deliberately smaller than the panels'
#: own transcript floors: this is the USER-FACING guarantee — enough rows to
#: read a reply in place — where those constants are the mechanism, swept per
#: panel and free to move as long as this holds (UX round 2, U7).
_MIN_READABLE_TRANSCRIPT_ROWS = 3


@pytest.mark.asyncio
async def test_a_restored_dock_leaves_the_conversation_readable_on_a_short_terminal() -> None:
    """The dock is chrome: it may shorten itself, but it may not take the screen.

    Before the roster was restored on the first frame, a resumed session opened
    with an EMPTY dock, so the panels' absolute row budgets were only ever
    reached once children were running — by which point the user had asked for
    them. Restoring the roster (this PR) makes a cold resume paint a full
    roster, plan and wake list immediately, and on a short terminal the three
    panels filled the column between them: measured at 100x24, the operator's
    own height, ZERO conversation rows (UX round 2, U7).

    Asserted as the STRUCTURAL property rather than a row count, which would
    re-pin the swept constants every time they move: the transcript keeps rows,
    every child stays reachable, and the way back is on screen. A count would
    also be the wrong assertion for the reason the module notes give — the
    budgets answer to the screen, so the number is a function of the size.
    """
    from local_operator.tools import builtin

    session = FakeSession()
    # A resumed session's shape: more children than any preview shows, plus a
    # plan, which is what puts three panels in the band at once.
    session.jobs = _fake_jobs(
        *(_Job(f"sub-{n}", f"child number {n}", status="completed") for n in range(1, 20))
    )
    app = OperatorApp(_async_factory(session))
    async with app.run_test(size=(100, 24)) as pilot:
        await await_session_boot(app)
        await pilot.pause()
        builtin.TODO_STORE["sess"] = [
            {"text": f"step {n} of the plan", "status": "pending"} for n in range(1, 13)
        ]
        app._refresh_band()
        for _ in range(8):
            await pilot.pause()

        transcript = app.query_one("#transcript")
        panel = app.query_one(SubagentPanel)

        # The FLOOR, not merely "not zero". A `> 0` assertion passes on the
        # unfixed panel — this fixture leaves it two rows where the operator's
        # real session, which also docks a wake list, had none — so it would
        # pin nothing. The panels' budgets are what guarantee the floor, and
        # asserting it is what keeps their swept constants answerable to a test.
        assert transcript.size.height >= _MIN_READABLE_TRANSCRIPT_ROWS, (
            f"the restored dock left {transcript.size.height} conversation rows; "
            "the dock is chrome and may not take the screen"
        )
        # Nothing is clipped upward and the dock fits the screen it is drawn in.
        assert tuple(app.screen.virtual_size) == tuple(app.screen.size)
        # Every child stays REACHABLE even where none is listed: the caption
        # carries the total and the affordance carries the way to them.
        assert panel._affordance.display, "no escape route from a truncated roster"
        assert len(panel._rows) == 19, "restored children were dropped, not folded"
        if not any(row.display for row in panel._rows.values()):
            assert "19" in str(
                panel._header.content
            ), "the compact caption must carry the count it is standing in for"


@pytest.mark.asyncio
async def test_ctrl_g_still_reaches_every_child_from_the_compact_roster() -> None:
    """The escape route has to work at the size that needs it.

    U7's severity was not that the roster was large but that ``ctrl+g`` could
    not recover the conversation: the COLLAPSED dock alone already exceeded the
    short screen, so the affordance existed in principle and was unreachable in
    practice. The toggle's own refusal was part of it — it was gated on the flat
    ``_PREVIEW_JOB_ROWS`` constant, so on a screen whose budget hid rows below
    that number the key was a silent no-op.
    """
    from local_operator.tools import builtin

    session = FakeSession()
    # FEWER children than the flat `_PREVIEW_JOB_ROWS` ceiling, which is the
    # case the old gate got wrong: with a height-aware budget the preview hides
    # rows well before six, so a refusal keyed on the constant made `ctrl+g` a
    # silent no-op on exactly the screens where it is the only way to them.
    # A docked plan beside it is what shrinks the budget that far — a roster
    # alone keeps its full preview and would not exercise the gate at all.
    session.jobs = _fake_jobs(
        *(_Job(f"sub-{n}", f"child number {n}", status="completed") for n in range(1, 5))
    )
    app = OperatorApp(_async_factory(session))
    async with app.run_test(size=(100, 24)) as pilot:
        await await_session_boot(app)
        await pilot.pause()
        builtin.TODO_STORE["sess"] = [
            {"text": f"step {n} of the plan", "status": "pending"} for n in range(1, 13)
        ]
        app._refresh_band()
        for _ in range(8):
            await pilot.pause()
        panel = app.query_one(SubagentPanel)
        collapsed_visible = sum(1 for row in panel._rows.values() if row.display)

        await pilot.press("ctrl+g")
        for _ in range(8):
            await pilot.pause()
        expanded_visible = sum(1 for row in panel._rows.values() if row.display)
        assert (
            expanded_visible > collapsed_visible
        ), "ctrl+g did not reveal any child; the escape route is a no-op"
        # Expanding is an explicit request for the roster, so it MAY borrow from
        # the transcript — but it must still leave the composer on screen.
        assert tuple(app.screen.virtual_size) == tuple(app.screen.size)

        # The press after the expanded roster collapses it AND shrinks the
        # panel to the summary row (#525 cycle), which on this short screen
        # is the strongest form of "gives the conversation its rows back".
        await pilot.press("ctrl+g")
        for _ in range(8):
            await pilot.pause()
        assert panel.density is Density.SUMMARY
        assert sum(1 for row in panel._rows.values() if row.display) == 0
        assert (
            app.query_one("#transcript").size.height > 0
        ), "collapsing did not give the conversation its rows back"
        # Two more presses round the cycle: hidden, then the preview as it was.
        await pilot.press("ctrl+g")
        await pilot.press("ctrl+g")
        for _ in range(8):
            await pilot.pause()
        assert panel.density is Density.FULL
        assert tuple(app.screen.virtual_size) == tuple(app.screen.size)
        # Coming back from hidden is the ARRIVAL path — the todo list grew into
        # the rows while the panel was gone, and the two slots re-divide the
        # band over the next polls exactly as they do on `main` when a roster
        # first appears beside a docked plan (`slot_rows` keeps the larger of
        # measured and predicted, so the todo's stale height withholds rows
        # for a frame). Converge through the poll rather than asserting the
        # first frame; the settled preview must be the one the session began on.
        for _ in range(4):
            app._refresh_band()
            for _ in range(4):
                await pilot.pause()
        assert sum(1 for row in panel._rows.values() if row.display) == collapsed_visible


async def _boot_with_jobs(app: OperatorApp, pilot: Any) -> SubagentPanel:
    """Wait for the session, paint the band, and return the panel."""
    for _ in range(80):
        await pilot.pause()
        if app._session is not None:
            break
    app._refresh_band()
    for _ in range(4):
        await pilot.pause()
    return app.query_one(SubagentPanel)


@pytest.mark.asyncio
async def test_ctrl_g_cycles_full_summary_hidden_with_three_children() -> None:
    """#525 case 1: the common ≤6-child roster, where the key used to no-op.

    Every stop is checked against the geometry the app budgets from
    (``predicted_rows``: header+3 → 1 → not displayed → header+3) and against
    the screen never becoming scrollable, the invariant the band tests share.
    """
    session = FakeSession()
    session.jobs = _fake_jobs(*[_Job(f"sub-{n}", f"child task {n}") for n in range(1, 4)])
    app = OperatorApp(_async_factory(session))
    async with app.run_test(size=(100, 30)) as pilot:
        panel = await _boot_with_jobs(app, pilot)
        editor = app.query_one(Editor)
        assert panel.density is Density.FULL
        assert panel.predicted_rows() == 4
        # No overflow, so the hint lives in the caption (design §3).
        # A gap, not the counts' ` · ` seam, so the hint does not scan as a
        # statistic beside the label (round 1, D3).
        assert panel.summary_text() == "Subagents   ctrl+g"
        assert panel._affordance.display is False

        await pilot.press("ctrl+g")
        await pilot.pause()
        assert panel.density is Density.SUMMARY
        assert panel.display is True
        assert panel.predicted_rows() == 1
        assert panel._list.display is False
        assert panel.summary_text().startswith("Subagents · 3 running ")
        assert panel.summary_text().endswith(" · ctrl+g")
        assert tuple(app.screen.virtual_size) == tuple(app.screen.size)
        assert app.focused is editor

        await pilot.press("ctrl+g")
        await pilot.pause()
        assert panel.density is Density.HIDDEN
        assert panel.display is False
        assert tuple(app.screen.virtual_size) == tuple(app.screen.size)
        # The 1 Hz poll must not un-hide it (design §8).
        app._refresh_band()
        await pilot.pause()
        assert panel.display is False
        assert panel._spinner_timer is None, "a hidden panel must not keep ticking"

        await pilot.press("ctrl+g")
        await pilot.pause()
        assert panel.density is Density.FULL
        assert panel.display is True
        assert panel._expanded is False
        assert panel.predicted_rows() == 4
        assert sum(1 for row in panel._rows.values() if row.display) == 3
        assert tuple(app.screen.virtual_size) == tuple(app.screen.size)
        assert panel._spinner_timer is not None, "running rows must animate again"


@pytest.mark.asyncio
async def test_ctrl_g_with_overflow_expands_then_summarises_then_hides() -> None:
    """#525 case 2: with 30 children the full state has two stops.

    Expanded enters navigation (focus on a row, as before); the NEXT press
    leaves navigation, collapses the roster and shrinks to summary in one
    step; then hidden; then the preview.
    """
    session = FakeSession()
    session.jobs = _fake_jobs(*[_Job(f"sub-{n:02d}", f"task {n:02d}") for n in range(1, 31)])
    app = OperatorApp(_async_factory(session))
    async with app.run_test(size=(100, 30)) as pilot:
        panel = await _boot_with_jobs(app, pilot)
        editor = app.query_one(Editor)
        # With overflow the affordance says the hint; the caption does not
        # repeat it.
        assert panel.summary_text() == "Subagents"
        assert str(panel._affordance.content) == "+24 earlier · ctrl+g to expand"

        await pilot.press("ctrl+g")
        await pilot.pause()
        assert panel._expanded is True
        assert isinstance(app.focused, SubagentRow)

        await pilot.press("ctrl+g")
        await pilot.pause()
        assert panel.density is Density.SUMMARY
        assert panel._expanded is False
        assert app.focused is editor
        assert panel.predicted_rows() == 1
        # The spinner frame between the count and the hotkey varies per tick.
        text = panel.summary_text()
        assert text.startswith("Subagents · 30 running ") and text.endswith(" · ctrl+g")

        await pilot.press("ctrl+g")
        await pilot.pause()
        assert panel.density is Density.HIDDEN
        assert panel.display is False

        await pilot.press("ctrl+g")
        await pilot.pause()
        assert panel.density is Density.FULL
        assert panel._expanded is False
        assert sum(1 for row in panel._rows.values() if row.display) == 6
        assert str(panel._affordance.content) == "+24 earlier · ctrl+g to expand"
        assert tuple(app.screen.virtual_size) == tuple(app.screen.size)


def test_summary_row_counts_each_state_and_sheds_segments_in_order() -> None:
    """#525 case 3: the summary row's content and its width ladder.

    Zero segments are omitted, the spinner is present iff something is
    running, and shedding drops whole segments in the documented order
    without ever truncating into ``ctrl+g``.
    """
    counts = SummaryCounts(running=1, queued=2, done=3, failed=1, cancelled=1, interrupted=1)
    wide = compose_summary(counts, spinner_glyph="⣾", width=200).plain
    assert wide == (
        "Subagents · 1 running ⣾ · 3 done · 1 failed · 2 queued · 1 cancelled · 1 interrupted"
        " · ctrl+g"
    )
    # Ink: `failed` is the only danger segment; the hotkey is muted.
    row = compose_summary(counts, spinner_glyph="⣾", width=200)
    assert _ink(_style_at(row, "1 failed")) == theme_mod.semantic_color("danger")
    assert _ink(_style_at(row, "ctrl+g")) == theme_mod.semantic_color("muted")
    assert _ink(_style_at(row, "3 done")) == theme_mod.semantic_color("dim")

    # Zero counts are omitted, and no spinner when nothing runs.
    settled = compose_summary(SummaryCounts(done=4, failed=1), spinner_glyph="", width=200).plain
    assert settled == "Subagents · 4 done · 1 failed · ctrl+g"
    assert "⣾" not in settled and "running" not in settled

    # The ladder, from a width that fits everything down to one that fits
    # only the compressed failed glyph and the hotkey. Each step is a strict
    # subset of the segments before it and the hotkey is always intact.
    floor = "⣾ · ✗1 · ctrl+g"
    seen: list[str] = []
    for width in range(len(wide), 8, -1):
        text = compose_summary(counts, spinner_glyph="⣾", width=width).plain
        assert text.endswith("ctrl+g"), (width, text)
        # Below the floor there is nothing left to shed; the renderer clips.
        assert len(text) <= width or text == floor, (width, text)
        if not seen or seen[-1] != text:
            seen.append(text)
    # The documented order: cancelled, interrupted, queued, done, paused,
    # running count (glyph stays, but only once the label has gone), failed
    # count (glyph stays, likewise), and the level name LAST (design round 1,
    # D1) — a shed count is re-readable by opening the page, while an unnamed
    # level is a caption that may describe a different list, so every count
    # yields before the name does.
    assert seen[0] == wide
    assert (
        seen[1] == "Subagents · 1 running ⣾ · 3 done · 1 failed · 2 queued · 1 interrupted · ctrl+g"
    )
    assert seen[2] == "Subagents · 1 running ⣾ · 3 done · 1 failed · 2 queued · ctrl+g"
    assert seen[3] == "Subagents · 1 running ⣾ · 3 done · 1 failed · ctrl+g"
    assert seen[4] == "Subagents · 1 running ⣾ · 1 failed · ctrl+g"
    assert seen[5] == "Subagents · 1 failed · ctrl+g"
    assert seen[6] == "Subagents · ctrl+g"
    assert seen[7] == floor
    assert seen[-1] == floor


def test_the_summary_names_the_level_its_counts_belong_to() -> None:
    """D1: the compact caption had no scope segment, so it named the wrong list.

    The summary is the panel's ONLY representation once the roster has no row
    to give — that is the state at 40x20 — and it read a bare ``Subagents · 1
    running ⣯ · ctrl+g`` over the OPEN PAGE's counts. The level name is now a
    bounded segment like the header's, and the shed order gives up counts
    before it: a shed count is re-readable by opening the page, an unnamed
    level is a caption that may be describing a different list.
    """
    counts = SummaryCounts(running=1, failed=1)
    wide = compose_summary(counts, spinner_glyph="⣾", width=80, scope="Inspect documentation").plain
    assert wide == "Subagents of Inspect documentation · 1 running ⣾ · 1 failed · ctrl+g"

    # At 40 the name has to shorten, and it takes its cells from the counts
    # rather than from the hint — 13 of chrome + 18 of scope + 3 + 6 is all
    # there is, so every count is shed and the level still reads.
    narrow = compose_summary(
        counts, spinner_glyph="⣾", width=40, scope="Inspect documentation"
    ).plain
    assert narrow.startswith("Subagents of Inspect"), narrow
    assert "…" in narrow, narrow
    assert "running" not in narrow and "failed" not in narrow, narrow
    assert narrow.endswith(" · ctrl+g"), narrow
    assert cell_len(narrow) == 40, narrow

    # Too narrow to name anything: the scope is dropped whole and the way out
    # is what is left — the scope never eats `ctrl+g`.
    floor = compose_summary(
        counts, spinner_glyph="⣾", width=20, scope="Inspect documentation"
    ).plain
    assert "of" not in floor, floor
    assert floor.endswith("ctrl+g"), floor
    assert cell_len(floor) <= 20, floor

    # No scope (the root page) is the bare label, byte for byte what it was.
    assert compose_summary(counts, spinner_glyph="⣾", width=80).plain.startswith(
        "Subagents · 1 running"
    )


@pytest.mark.asyncio
async def test_summary_row_at_fifty_columns_keeps_the_hotkey() -> None:
    """#525 case 3, on the real panel: 50x16 sheds segments, never ctrl+g."""
    session = FakeSession()
    session.jobs = _fake_jobs(
        _Job("sub-1", "child one"),
        _Job("sub-2", "child two"),
        _Job("sub-3", "child three"),
        _Job("sub-4", "child four", status="completed"),
        _Job("sub-5", "child five", status="completed"),
        _Job("sub-6", "child six", status="failed"),
    )
    app = OperatorApp(_async_factory(session))
    async with app.run_test(size=(50, 16)) as pilot:
        panel = await _boot_with_jobs(app, pilot)
        # Height-forced compact on this screen paints the SAME summary row
        # (design §8: one vocabulary for the two zero-row shapes) — so go to
        # summary explicitly and assert the row either way.
        while panel.density is not Density.SUMMARY:
            await pilot.press("ctrl+g")
            await pilot.pause()
        from rich.cells import cell_len

        text = panel.summary_text()
        assert text.endswith("ctrl+g"), text
        assert "3 running" in text and "1 failed" in text, text
        # `cell_len`, not `len`: `compose_summary` budgets in CELLS because
        # the spinner and `✗` are width-sensitive, so a character count
        # asserts a different quantity than the code guarantees and passes
        # only while the glyphs happen to be single-width (round 1, F6).
        assert cell_len(text) <= panel._row_width(), (text, panel._row_width())
        assert tuple(app.screen.virtual_size) == tuple(app.screen.size)


@pytest.mark.asyncio
async def test_a_failure_promotes_hidden_to_summary_and_a_start_does_not() -> None:
    """#525 case 4: re-emergence rules.

    Hidden + a child STARTING stays hidden (a preference for a small dock is
    a preference; the band's counter says children run). Hidden + a child
    FAILING becomes summary — one row, never full — and clears the user pin
    so the next press re-hides. Summary + failure stays summary with the
    count moved.
    """
    session = FakeSession()
    jobs = [_Job(f"sub-{n}", f"child task {n}") for n in range(1, 4)]
    session.jobs = _fake_jobs(*jobs)
    app = OperatorApp(_async_factory(session))
    async with app.run_test(size=(100, 30)) as pilot:
        panel = await _boot_with_jobs(app, pilot)
        await pilot.press("ctrl+g")
        await pilot.press("ctrl+g")
        await pilot.pause()
        assert panel.density is Density.HIDDEN
        assert panel._user_density is True

        # A fourth child starts: still hidden.
        jobs.append(_Job("sub-4", "child task 4"))
        session.jobs = _fake_jobs(*jobs)
        app.post_message(SubagentStarted("sub-4", "child task 4"))
        await pilot.pause()
        await pilot.pause()
        assert panel.density is Density.HIDDEN
        assert panel.display is False

        # A cancel is not a failure: still hidden.
        jobs[1].status = "cancelled"
        app.post_message(SubagentEnded("sub-2", "child task 2", "cancelled"))
        await pilot.pause()
        await pilot.pause()
        assert panel.density is Density.HIDDEN

        # A failure breaks through, to ONE row, and unpins.
        jobs[0].status = "failed"
        app.post_message(SubagentEnded("sub-1", "child task 1", "failed"))
        await pilot.pause()
        await pilot.pause()
        assert panel.density is Density.SUMMARY
        assert panel.display is True
        assert panel.predicted_rows() == 1
        assert panel._user_density is False
        text = panel.summary_text()
        assert "1 failed" in text and "2 running" in text and "1 cancelled" in text, text
        assert tuple(app.screen.virtual_size) == tuple(app.screen.size)

        # Summary + another failure: still summary, count moves.
        jobs[2].status = "failed"
        app.post_message(SubagentEnded("sub-3", "child task 3", "failed"))
        await pilot.pause()
        await pilot.pause()
        assert panel.density is Density.SUMMARY
        assert "2 failed" in panel.summary_text(), panel.summary_text()

        # The next press reads naturally: summary → hidden.
        await pilot.press("ctrl+g")
        await pilot.pause()
        assert panel.density is Density.HIDDEN


@pytest.mark.asyncio
async def test_collapsed_preview_keeps_failed_children_over_completed_ones() -> None:
    """#525 case 6: the budgeted slice is a priority pick, not the newest tail.

    Eight children, budget six, the two OLDEST failed and the two NEWEST
    completed: the failed pair is shown, the affordance says ``+2 more``
    (the hidden set is no longer the roster's prefix), and DOM order is
    unchanged.
    """
    session = FakeSession()
    jobs = [_Job(f"sub-{n:02d}", f"task {n:02d}") for n in range(1, 9)]
    jobs[0].status = "failed"
    jobs[1].status = "failed"
    jobs[6].status = "completed"
    jobs[7].status = "completed"
    session.jobs = _fake_jobs(*jobs)
    app = OperatorApp(_async_factory(session))
    async with app.run_test(size=(100, 30)) as pilot:
        panel = await _boot_with_jobs(app, pilot)
        assert panel._preview_job_rows() == 6
        visible = [row.job_id for row in panel.query(SubagentRow) if row.display]
        assert visible == ["sub-01", "sub-02", "sub-03", "sub-04", "sub-05", "sub-06"]
        assert str(panel._affordance.content) == "+2 more · ctrl+g to expand"

        # When the hidden set IS the prefix the old wording stands.
        for job in jobs:
            job.status = "running"
        session.jobs = _fake_jobs(*jobs)
        app._refresh_band()
        await pilot.pause()
        visible = [row.job_id for row in panel.query(SubagentRow) if row.display]
        assert visible == [f"sub-{n:02d}" for n in range(3, 9)]
        assert str(panel._affordance.content) == "+2 earlier · ctrl+g to expand"


def _slice_panel(jobs: list[Any], *, paused: set[str] | None = None) -> SubagentPanel:
    panel = SubagentPanel(lambda _job_id: None)
    panel._jobs_by_id = {str(job.id): job for job in jobs}
    panel._paused_ids = set(paused or ())
    # Stale paint flags on purpose: aged failures claim ``running=True`` from a
    # last paint while live rows claim ``False``. The slice must read ledger facts.
    for job in jobs:
        row = SubagentRow(str(job.id), lambda _job_id: None)
        row._job_running = getattr(job, "status", "") == "failed"
        panel._rows[str(job.id)] = row
    return panel


def test_priority_slice_keeps_recent_failure_after_live_and_ages_old_failures_last() -> None:
    """Recent failures rank right after running/queued and above paused/done;
    failures past ``SUBAGENT_FAILURE_ATTENTION_S`` drop below quietly settled rows.
    """
    now = time.time()
    running = [_Job(f"run-{i}", f"run {i}", status="running") for i in range(4)]
    queued = _Job("q-1", "queued child", status="running")
    queued.queued = True
    recent = _Job("fail-recent", "recent failure", status="failed")
    recent.settled_at = now - 60.0
    # Aged failures sit LATER in start order than ``fail-recent`` so the old
    # ``(rank 1, -index)`` rule would prefer them over the fresh failure.
    aged = []
    for n in range(3):
        job = _Job(f"fail-aged-{n}", f"aged failure {n}", status="failed")
        job.settled_at = now - 2 * 3600.0
        aged.append(job)
    paused = _Job("held", "paused child", status="cancelled")
    paused.settled_at = now - 120.0
    interrupted = _Job("cut", "interrupted child", status="interrupted")
    done = _Job("done-1", "completed child", status="completed")
    done.settled_at = now - 300.0
    cancelled = _Job("cancel-1", "cancelled child", status="cancelled")
    cancelled.settled_at = now - 300.0

    ordered = [*running, queued, recent, *aged, paused, interrupted, done, cancelled]
    panel = _slice_panel(ordered, paused={"held"})
    ids = [str(job.id) for job in ordered]

    # 5 live (4 running + 1 queued) + 1 recent failed fill six slots.
    picked6 = panel._priority_slice(ids, 6)
    assert picked6 == {f"run-{i}" for i in range(4)} | {"q-1", "fail-recent"}, picked6

    # Paused (overriding its ``cancelled`` job status) and interrupted follow
    # recent failures and precede quietly settled and aged-failed rows.
    picked8 = panel._priority_slice(ids, 8)
    assert picked8 >= {f"run-{i}" for i in range(4)} | {"q-1", "fail-recent", "held"}
    assert "cut" in picked8 and not ({j.id for j in aged} & picked8), picked8

    # Aged failures rank below quietly settled rows: BOTH rank-3 rows beat every
    # aged failure regardless of start order (within rank 3 `-index` breaks ties).
    settled_mix = [*aged, done, cancelled]
    quiet_first = _slice_panel(settled_mix)
    assert quiet_first._priority_slice([j.id for j in settled_mix], 2) == {"done-1", "cancel-1"}
    done_only = _slice_panel([*aged, done])
    assert done_only._priority_slice([j.id for j in [*aged, done]], 1) == {"done-1"}
    # ``paused`` on a cancelled row still beats both done and aged failures.
    assert _slice_panel([*aged, done, paused], paused={"held"})._priority_slice(
        [j.id for j in [*aged, done, paused]], 1
    ) == {"held"}


def test_priority_slice_missing_settle_stamp_treated_as_recent_failure() -> None:
    """Reduced hosts omitting ``settled_at`` must not have failures buried."""
    recentish = _Job("fail-nostamp", "no stamp", status="failed")
    done = _Job("done", "done", status="completed")
    done.settled_at = time.time() - 10.0
    panel = _slice_panel([done, recentish])
    assert panel._priority_slice(["done", "fail-nostamp"], 1) == {"fail-nostamp"}


@pytest.mark.asyncio
async def test_collapsed_preview_ages_failed_out_and_keeps_affordance_truthful() -> None:
    """Operator's report: 7 failures settled 45m ago crowd the collapsed preview
    so paused (and on denser rosters running) work needs 'show more'. Aged
    failures float out of the priority slice; a fresh failure stays in it."""
    session = FakeSession()
    now = time.time()
    jobs = [_Job(f"fail-{i}", f"failed child {i}", status="failed") for i in range(1, 8)]
    for job in jobs:
        job.settled_at = now - 45 * 60.0
    for i in range(1, 5):
        jobs.append(_Job(f"running-{i}", f"running child {i}", status="running"))
    for i in range(1, 3):
        job = _Job(f"paused-{i}", f"paused child {i}", status="cancelled")
        job.settled_at = now - 600.0
        jobs.append(job)
    paused_ids = {"paused-1", "paused-2"}
    session.owns_runtime = False  # keep the panel test off the mobile runtime-server bridge
    session.jobs = _fake_jobs(*jobs)
    session._subagent_comms = _GraphComms(jobs, paused=paused_ids)

    app = OperatorApp(_async_factory(session))
    async with app.run_test(size=(100, 30)) as pilot:
        panel = await _boot_with_jobs(app, pilot)
        assert panel._preview_job_rows() == 6
        assert set(panel._rows) == {str(j.id) for j in jobs}
        dom_before = list(panel._rows)
        visible = [row.job_id for row in panel.query(SubagentRow) if row.display]
        assert visible == [
            "running-1",
            "running-2",
            "running-3",
            "running-4",
            "paused-1",
            "paused-2",
        ], visible
        # Hidden ids ARE the start-order prefix, so the affordance says 'earlier'.
        assert str(panel._affordance.content) == "+7 earlier · ctrl+g to expand"
        # DOM order was not re-sorted and aged failures stay in the roster.
        assert list(panel._rows) == dom_before
        assert len(app._subagent_roster()[0]) == 13

        # Ageing the newest failure back inside the window promotes just that row.
        jobs[6].settled_at = time.time() - 30.0
        app._refresh_band()
        await pilot.pause()
        await pilot.pause()
        visible = [row.job_id for row in panel.query(SubagentRow) if row.display]
        assert visible == [
            "fail-7",
            "running-1",
            "running-2",
            "running-3",
            "running-4",
            "paused-2",
        ], visible
        assert str(panel._affordance.content) == "+7 more · ctrl+g to expand"
        assert list(panel._rows) == dom_before


@pytest.mark.asyncio
async def test_display_dock_seeds_the_initial_density_and_live_applies_unless_pinned(
    tmp_path: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """#525 case 7: the setting is where a session STARTS, never an override.

    ``display.dock: summary`` in an isolated config paints summary on the
    first non-empty sync; ``ctrl+g`` still cycles from it; a live write
    applies while the user has not chosen, and is ignored once they have.
    """
    import yaml

    from local_operator import settings_io
    from local_operator.config import ConfigManager
    from local_operator.tui.settings import settings_reload

    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    (tmp_path / "config.yml").write_text(yaml.safe_dump({"values": {"display.dock": "summary"}}))
    settings_reload()
    # Writes go through the facade the `/settings` page uses, so the process
    # watcher's snapshot (which the fast-path reader prefers once the app has
    # started one) and the display cache both move, exactly as a page edit
    # would move them. A bare file write would be read by nobody until the
    # watcher's next poll.
    manager = ConfigManager(tmp_path)
    dock = settings_io.BY_KEY["display.dock"]
    try:
        session = FakeSession()
        session.jobs = _fake_jobs(*[_Job(f"sub-{n}", f"child task {n}") for n in range(1, 4)])
        app = OperatorApp(_async_factory(session))
        async with app.run_test(size=(100, 30)) as pilot:
            panel = await _boot_with_jobs(app, pilot)
            assert panel.density is Density.SUMMARY
            assert panel._user_density is False
            assert panel.predicted_rows() == 1

            # A live write with no user choice applies.
            settings_io.write_setting(manager, dock, "hidden")
            app._apply_dock_density()
            await pilot.pause()
            assert panel.density is Density.HIDDEN
            assert panel.display is False

            # ctrl+g cycles from wherever the setting put it.
            await pilot.press("ctrl+g")
            await pilot.pause()
            assert panel.density is Density.FULL
            assert panel._user_density is True

            # Now pinned: a live write does not fight the user.
            settings_io.write_setting(manager, dock, "summary")
            app._apply_dock_density()
            await pilot.pause()
            assert panel.density is Density.FULL

            # A session swap forgets the pin and re-reads the setting.
            panel.reset_density()
            app._refresh_band()
            await pilot.pause()
            assert panel.density is Density.SUMMARY
            assert panel._user_density is False
    finally:
        settings_reload()


@pytest.mark.asyncio
async def test_hiding_the_roster_beside_a_todo_list_never_shrinks_the_transcript() -> None:
    """Round 1 F1/D1/Q1: the rows a hidden roster frees go to the CONVERSATION.

    The coverage gap the whole round turned on. Every other density test docks
    the roster alone, where the arithmetic is trivially right; with a todo
    panel sharing the band each panel sizes against the other's CURRENT
    height, so `display = False` made the roster contribute zero rows, the
    shared transcript floor evaporated, and the todo panel absorbed the rows
    the user had just asked for — the dock ending TALLER than in `full`
    (measured 100x24: transcript 8 → 11 → 5, dock 14 → 11 → 17).

    Asserts the invariant rather than three fixed numbers: the exact heights
    depend on the todo panel's own budget ladder, but "pressing ctrl+g never
    costs the transcript rows" is the promise the feature makes.
    """
    from local_operator.tools import builtin

    session = FakeSession()
    session.jobs = _fake_jobs(*[_Job(f"sub-{n}", f"child task {n}") for n in range(1, 4)])
    app = OperatorApp(_async_factory(session))
    async with app.run_test(size=(100, 24)) as pilot:
        panel = await _boot_with_jobs(app, pilot)
        todo = app.query_one(TodoPanel)
        builtin.TODO_STORE["sess"] = [
            {"text": f"step {n} of the plan", "status": "pending"} for n in range(1, 13)
        ]
        # Let the BAND settle before measuring anything. The todo panel walks
        # to its own budget over a couple of polls, and a baseline captured
        # mid-walk attributes that panel's convergence to the keypress —
        # which is a measurement artifact, not the defect under test.
        for _ in range(3):
            app._refresh_band()
            for _ in range(6):
                await pilot.pause()
        assert todo.display, "this test is meaningless without a todo panel docked"

        transcript = app.query_one("#transcript")

        async def settled_height() -> int:
            """The transcript once the band has stopped moving.

            Both panels re-budget against each other over a couple of polls,
            so every reading here is taken the SAME way — settled — or the
            comparison measures pump depth rather than the density change.
            """
            for _ in range(3):
                app._refresh_band()
                for _ in range(6):
                    await pilot.pause()
            return transcript.size.height

        heights = [await settled_height()]
        densities = [panel.density]
        for _ in range(2):
            await pilot.press("ctrl+g")
            for _ in range(4):
                await pilot.pause()
            heights.append(await settled_height())
            densities.append(panel.density)

        assert densities == [Density.FULL, Density.SUMMARY, Density.HIDDEN], densities
        # The invariant. `>=` rather than `>`: on a short screen a density step
        # may be absorbed entirely by the floor, which is fine — what must
        # never happen is the conversation paying for the user's own request
        # for more room.
        assert heights[1] >= heights[0], f"summary took transcript rows: {heights}"
        assert heights[2] >= heights[1], f"hiding took transcript rows: {heights}"
        # And the dock must not grow across the same presses.
        assert app.query_one("#input-dock").size.height <= 24, heights


@pytest.mark.asyncio
async def test_children_settling_while_summarised_return_the_dock_to_idle() -> None:
    """Round 1 F2: a settled dock in `summary` must stop animating.

    `row.running` is written only in `SubagentRow.paint`, which never runs in
    `summary` because no row is displayed — so the tick's stop condition read
    a flag frozen at the last `full` frame and kept a 12.5 fps timer on the
    keyboard thread for the rest of the session (measured 12.7 ticks/sec on a
    fully settled dock against 1.0/sec in `full`). The children settle AFTER
    the press here, which is precisely the ordering every existing summary
    test misses.
    """
    session = FakeSession()
    jobs = [_Job(f"sub-{n}", f"child task {n}") for n in range(1, 4)]
    session.jobs = _fake_jobs(*jobs)
    app = OperatorApp(_async_factory(session))
    async with app.run_test(size=(100, 30)) as pilot:
        panel = await _boot_with_jobs(app, pilot)
        await pilot.press("ctrl+g")
        await pilot.pause()
        assert panel.density is Density.SUMMARY
        assert panel._spinner_timer is not None, "a running roster should animate"

        # Settle every child WHILE summarised: no row repaints, so the rows'
        # own flags stay stale and only the ledger knows.
        for job in jobs:
            job.status = "completed"
        session.jobs = _fake_jobs(*jobs)
        app._refresh_band()
        for _ in range(8):
            await pilot.pause()

        assert all(
            row.running for row in panel._rows.values()
        ), "precondition: the stale row flags are exactly what made this a bug"
        assert "3 done" in panel.summary_text(), panel.summary_text()

        # The timer stops itself from INSIDE `_tick`, so wait for that tick to
        # happen rather than for a pump count: at a 0.08 s interval a fixed
        # number of `pause()` calls bets on how much wall time a loaded xdist
        # worker gets, which is the clock-dependence AGENTS.md warns about (it
        # failed 2 runs in 3 under `-n2` while passing alone every time).
        for _ in range(60):
            if panel._spinner_timer is None:
                break
            await asyncio.sleep(0.05)
            await pilot.pause()
        assert panel._spinner_timer is None, "settled summary is still animating (F2)"

        # And it comes back when work does, rather than being stopped for good.
        jobs.append(_Job("sub-4", "child task 4"))
        session.jobs = _fake_jobs(*jobs)
        app._refresh_band()
        for _ in range(8):
            await pilot.pause()
        assert panel._spinner_timer is not None, "a new child did not restart the spinner"


@pytest.mark.asyncio
async def test_the_band_counts_queued_children_so_a_hidden_dock_is_never_silent() -> None:
    """Round 1 U2: hiding is justified by the band, so the band must speak.

    The design lets a LIVE panel disappear because `◍ N agents` still reports
    the children. That counter excluded queued children, so a hidden dock
    whose children were all queued reported nothing anywhere — the panel's
    own stated fallback, empty for exactly the state the panel was showing.
    """
    session = FakeSession()
    jobs = [_Job(f"sub-{n}", f"child task {n}") for n in range(1, 4)]
    for job in jobs:
        job.queued = True
    session.jobs = _fake_jobs(*jobs)
    app = OperatorApp(_async_factory(session))
    async with app.run_test(size=(100, 30)) as pilot:
        panel = await _boot_with_jobs(app, pilot)
        assert app._job_count("task") == 3, "queued children are still delegated work"

        await pilot.press("ctrl+g")
        for _ in range(4):
            await pilot.pause()
        # Summary names them as queued, which is the state the band must not
        # then contradict by falling silent.
        assert "3 queued" in panel.summary_text(), panel.summary_text()

        await pilot.press("ctrl+g")
        for _ in range(4):
            await pilot.pause()
        assert panel.density is Density.HIDDEN
        # The fallback the design leans on is present rather than empty.
        assert app._job_count("task") == 3
        assert format_agents(app._job_count("task")) == "3 agents"


@pytest.mark.asyncio
async def test_the_band_counts_running_video_jobs_on_the_jobs_rung() -> None:
    """§5.4's post-turn row for the video lane: a video generation is a
    detached job whose card settles with the submit receipt (R5), so the ▣
    counter is its only live presence between submit and completion. It rides
    the EXISTING jobs rung — same family, one number, no second band row — so
    it must be counted (running, not queued) exactly where a backgrounded
    shell job is, on both the owner path (this test) and the follower's
    snapshot path (same predicate, mirrored in ``_apply_frontend_state``)."""
    session = FakeSession()
    video = _Job("vid-1", "Video generation (i2v, 8s)")
    video.type = "video"
    bash = _Job("bash-1", "build")
    bash.type = "bash"
    session.jobs = _fake_jobs(video, bash)
    app = OperatorApp(_async_factory(session))
    async with app.run_test(size=(100, 30)) as pilot:
        for _ in range(80):
            await pilot.pause()
            if app._session is not None:
                break
        app._poll_subagents()
        await pilot.pause()
        assert app._status is not None
        assert app._status._jobs == 2, "video must ride the same rung as bash"

        # A settled video job leaves the rung, and a queued one was never on
        # it (`_job_count`'s non-task rule: a queued shell command still has
        # its card, and a video job is never admitted as queued).
        video.status = "settled"
        queued = _Job("vid-2", "Video generation (t2v, 5s)")
        queued.type = "video"
        queued.queued = True
        session.jobs = _fake_jobs(video, bash, queued)
        app._poll_subagents()
        await pilot.pause()
        assert app._status._jobs == 1


@pytest.mark.asyncio
async def test_the_follower_path_counts_running_video_jobs_too() -> None:
    """The follower path (``_apply_frontend_state``) mirrors the owner's rung:
    the reviewer probed all four cases correct on head (review round 1,
    MINOR); this pins the behaviour so the two readings of one session cannot
    drift apart — the parity rule the follower block already states for
    ``subagents``. The follower reads ``state.jobs`` rows type-exactly:
    running video + running bash count; queued video does not; task rides its
    own counter."""
    from local_operator.session.frontend_state import (
        FrontendModelSpec,
        FrontendSessionState,
        JobState,
    )

    session = FakeSession()
    app = OperatorApp(_async_factory(session))
    async with app.run_test(size=(100, 30)) as pilot:
        for _ in range(80):
            await pilot.pause()
            if app._session is not None:
                break
        state = FrontendSessionState(
            session_id="session-1",
            epoch="1",
            effective_model=FrontendModelSpec(provider="test", model_id="model"),
            jobs=[
                JobState(id="vid-1", type="video", status="running"),
                JobState(id="bash-1", type="bash", status="running"),
                JobState(id="vid-2", type="video", status="running", queued=True),
                JobState(id="sub-1", type="task", status="running"),
            ],
        )
        app._apply_frontend_state(state)
        await pilot.pause()
        assert app._status is not None
        assert app._status._jobs == 2, "running video + bash, queued video excluded"
        assert app._status._subagents == 1, "task rides its own rung"


@pytest.mark.asyncio
async def test_the_gate_admitting_a_queued_child_updates_the_summary_caption() -> None:
    """Round 2 Q2/F7: the counts memo must see a queued→running promotion.

    The one ledger move that changes NEITHER the job's identity nor its
    status. A queued child already carries ``status == "running"``
    (`summary_counts` buckets on ``facts.queued`` first), and
    ``AsyncJobManager.start_queued`` clears ``job.queued`` in place when the
    capacity gate opens — so a memo keyed on ``(id, status)`` alone returns
    the pre-admission counts and the caption reports children as queued
    while they are actually running, indefinitely, until some unrelated job
    happens to move its status.

    In `summary` that caption is the panel's ONLY representation, which is
    what made a cheap-path optimisation into a user-visible wrong number.
    """
    session = FakeSession()
    jobs = [_Job(f"sub-{n}", f"child task {n}") for n in range(1, 4)]
    # One running, two parked behind the gate — `queued` set without touching
    # `status`, exactly as the manager holds them.
    jobs[1].queued = True
    jobs[2].queued = True
    session.jobs = _fake_jobs(*jobs)
    app = OperatorApp(_async_factory(session))
    async with app.run_test(size=(100, 24)) as pilot:
        panel = await _boot_with_jobs(app, pilot)
        await pilot.press("ctrl+g")
        await pilot.pause()
        assert panel.density is Density.SUMMARY
        assert "2 queued" in panel.summary_text(), panel.summary_text()
        assert "1 running" in panel.summary_text(), panel.summary_text()

        # The gate opens: `start_queued` flips this flag in place and leaves
        # `status` alone (`harness/jobs.py`, which even guards on the status
        # already being "running").
        jobs[1].queued = False
        jobs[2].queued = False
        session.jobs = _fake_jobs(*jobs)
        app._refresh_band()
        for _ in range(8):
            await pilot.pause()

        caption = panel.summary_text()
        assert "3 running" in caption, caption
        assert "queued" not in caption, caption


class _RetentionManager:
    """The slice of ``AsyncJobManager`` the dock roster reads, with a window.

    ``_fake_jobs`` deliberately exposes no ``retention_ms``, which is the
    "no live manager" case (a follower) where the filter is the identity. This
    one carries the attribute so the OWNER path is exercised.
    """

    def __init__(self, jobs: list[Any], retention_ms: float) -> None:
        self._jobs = jobs
        # Typed as ``float`` deliberately: the filter accepts any real window
        # and a test drives it with ``1000.0`` to pin that (review round 1, m1).
        self.retention_ms = retention_ms

    def list(self, *, registrant_id: str | None = None) -> list[Any]:
        return list(self._jobs)

    def get(self, job_id: str, *, registrant_id: str | None = None) -> Any:
        return next((job for job in self._jobs if str(getattr(job, "id", "")) == job_id), None)


class _GraphComms:
    """A comms graph that keeps resolving a row after the ledger let it go.

    This is not a simplification — it is what the real registry does. Every
    ``_ChildRecord`` holds a ``job_ref``, so ``comms.job()`` answers for a
    child whose execution row the retention sweep already deleted (pinned by
    ``test_a_swept_child_keeps_its_durable_identity_on_the_roster``). The dock
    resolves its rows through exactly this path, which is why sweeping the
    manager alone did not clear the panel in issue #524.
    """

    def __init__(self, jobs: list[Any], paused: set[str] | None = None) -> None:
        self._jobs = jobs
        # Job ids the parent paused. Mirrors ``_ChildRecord.paused``, which
        # surfaces as ``node.status == "paused"`` and outranks the row's own
        # status — a pause is mechanically a CANCEL, so the job row cannot
        # carry this fact and the reader must ask the graph for it.
        self._paused = paused or set()

    def _node(self, job: Any) -> Any:
        job_id = str(job.id)
        status = "paused" if job_id in self._paused else str(getattr(job, "status", ""))
        return SimpleNamespace(job_id=job_id, status=status)

    def children(self, job_id: str | None) -> list[Any]:
        return [self._node(job) for job in self._jobs]

    def nodes(self) -> list[Any]:
        return [self._node(job) for job in self._jobs]

    def job(self, job_id: str) -> Any:
        return next((job for job in self._jobs if str(getattr(job, "id", "")) == job_id), None)


@pytest.mark.asyncio
async def test_the_dock_sheds_a_settled_row_once_retention_passes() -> None:
    """Issue #524, at the surface the operator actually sees.

    The panel is a VIEW over the roster, and the roster it reads comes from the
    comms graph rather than ``jobs.list()`` — so this asserts the user-visible
    end of the fix: rows inside the window are shown, rows past it are gone,
    and the panel hides itself when nothing is left. No new job is registered
    between the two assertions; only time passes.
    """
    session = FakeSession()
    now = time.time()
    jobs = [_Job(f"sub-{index}", f"child {index}", status="completed") for index in range(3)]
    for job in jobs:
        job.settled_at = now  # just settled: inside any sane window
    session.jobs = _RetentionManager(jobs, retention_ms=300_000)
    session._subagent_comms = _GraphComms(jobs)

    app = OperatorApp(_async_factory(session))
    async with app.run_test(size=(100, 24)) as pilot:
        panel = await _boot_with_jobs(app, pilot)
        assert panel.display is True
        assert [str(job.id) for job in app._subagent_roster()[0]] == ["sub-0", "sub-1", "sub-2"]

        # Retention elapses. NOTHING is registered, cancelled or settled — the
        # rows are simply older than the window now.
        for job in jobs:
            job.settled_at = now - 600.0
        app._refresh_band()
        for _ in range(4):
            await pilot.pause()

        assert app._subagent_roster()[0] == []
        assert panel.display is False


@pytest.mark.asyncio
async def test_the_dock_keeps_a_running_child_whatever_its_stamps_say() -> None:
    """The filter must never reach a live child. A running row is exempt in
    :func:`retention_expired` regardless of ``settled_at``, and this pins that
    at the dock rather than only at the manager."""
    session = FakeSession()
    running = _Job("live", "still working", status="running")
    running.settled_at = time.time() - 600.0  # nonsense stamp; status wins
    settled = _Job("done", "finished long ago", status="completed")
    settled.settled_at = time.time() - 600.0
    jobs = [running, settled]
    session.jobs = _RetentionManager(jobs, retention_ms=1)
    session._subagent_comms = _GraphComms(jobs)

    app = OperatorApp(_async_factory(session))
    async with app.run_test(size=(100, 24)) as pilot:
        panel = await _boot_with_jobs(app, pilot)
        assert [str(job.id) for job in app._subagent_roster()[0]] == ["live"]
        assert panel.display is True


@pytest.mark.asyncio
async def test_the_dock_keeps_restored_rows_after_a_resume() -> None:
    """A rehydrated child carries the PREVIOUS session's settle stamp, which is
    always past the window. Filtering it would empty the dock of exactly the
    rows resume exists to show."""
    session = FakeSession()
    restored = _Job("old", "from last session", status="completed")
    restored.settled_at = time.time() - 86_400.0
    restored.restored = True
    jobs = [restored]
    session.jobs = _RetentionManager(jobs, retention_ms=1)
    session._subagent_comms = _GraphComms(jobs)

    app = OperatorApp(_async_factory(session))
    async with app.run_test(size=(100, 24)) as pilot:
        panel = await _boot_with_jobs(app, pilot)
        assert [str(job.id) for job in app._subagent_roster()[0]] == ["old"]
        assert panel.display is True


@pytest.mark.asyncio
async def test_a_roster_with_no_live_manager_is_left_alone() -> None:
    """A follower has no local manager to read a window from; its rows arrive
    already filtered by the owner. The filter is the identity there rather than
    a second, uninformed opinion about what to hide."""
    session = FakeSession()
    settled = _Job("remote", "owner-side child", status="completed")
    settled.settled_at = time.time() - 86_400.0
    jobs = [settled]
    session.jobs = _fake_jobs(*jobs)  # no ``retention_ms`` attribute
    session._subagent_comms = _GraphComms(jobs)

    app = OperatorApp(_async_factory(session))
    async with app.run_test(size=(100, 24)) as pilot:
        panel = await _boot_with_jobs(app, pilot)
        assert [str(job.id) for job in app._subagent_roster()[0]] == ["remote"]
        assert panel.display is True


@pytest.mark.asyncio
async def test_the_dock_keeps_a_failed_child_past_the_window() -> None:
    """Design round 1, D1. A failure is the row the user most needs to come
    back to, and the panel row is the ONLY entry to the child's page — so
    expiring it on the quiet-success timer deleted the trajectory that explains
    the failure. The panel already ranks failures above successes
    (``_EVICTION_RANK``) and re-opens a hidden panel for one failure
    (``note_child_failed``); this makes retention agree with both."""
    session = FakeSession()
    stale = time.time() - 86_400.0
    failed = _Job("boom", "deploying to staging", status="failed")
    failed.settled_at = stale
    quiet = _Job("fine", "audited the tenant list", status="completed")
    quiet.settled_at = stale
    jobs = [failed, quiet]
    session.jobs = _RetentionManager(jobs, retention_ms=1)
    session._subagent_comms = _GraphComms(jobs)

    app = OperatorApp(_async_factory(session))
    async with app.run_test(size=(100, 24)) as pilot:
        panel = await _boot_with_jobs(app, pilot)
        # The quiet success goes; the failure stays, and keeps the panel up.
        assert [str(job.id) for job in app._subagent_roster()[0]] == ["boom"]
        assert panel.display is True


@pytest.mark.asyncio
async def test_the_dock_keeps_a_paused_child_past_the_window() -> None:
    """Review round 1, M1. ``SubagentComms.pause`` is mechanically a cancel, so
    the row reads ``cancelled`` with a settle stamp and ``AsyncJob`` has no
    ``paused`` field — the intent lives only on the comms record. Without
    consulting it, a child paused precisely to come back to it left the dock
    five minutes later: the very surface the user would come back through."""
    session = FakeSession()
    stale = time.time() - 86_400.0
    paused = _Job("held", "migrating the tenant index", status="cancelled")
    paused.settled_at = stale
    # An ORDINARY cancel of the same age is the control: it must still expire,
    # because cancelling says "I am not coming back for this".
    dropped = _Job("dropped", "abandoned work", status="cancelled")
    dropped.settled_at = stale
    jobs = [paused, dropped]
    session.jobs = _RetentionManager(jobs, retention_ms=1)
    session._subagent_comms = _GraphComms(jobs, paused={"held"})

    app = OperatorApp(_async_factory(session))
    async with app.run_test(size=(100, 24)) as pilot:
        panel = await _boot_with_jobs(app, pilot)
        assert [str(job.id) for job in app._subagent_roster()[0]] == ["held"]
        assert panel.display is True


@pytest.mark.asyncio
async def test_a_batch_that_settled_together_leaves_in_one_shrink_event() -> None:
    """Design round 1, D2 — and it MUST discriminate the mechanism.

    The first version of this test aged all six rows past the window by an
    identical amount and asserted the end state was empty, which is true with
    or without bucketing; both reviewers independently mutation-tested it and
    found it passes with the bucketing stubbed out (review round 2 F3, design
    round 2). A test that cannot fail is worse than no test, so this one walks
    the batch ACROSS the boundary a tick at a time and counts how many separate
    repaints shrink the dock — the quantity D2 was actually about.

    The unbucketed control in the same run is what makes the assertion bite: it
    is computed from the same stamps through the same predicate, so if the
    bucket ever stops coalescing, the two collapse to the same number and the
    comparison fails.
    """
    from local_operator.harness.jobs import roster_expired
    from local_operator.tui.app import _bucketed_settle_stamp

    window_ms = 300_000.0
    base = 1_700_000_000.0

    def visible(stamps: list[float], now: float, *, bucketed: bool) -> int:
        return sum(
            1
            for stamp in stamps
            if not roster_expired(
                SimpleNamespace(status="completed", restored=False, settled_at=stamp),
                window_ms,
                now=now,
                settled_at=_bucketed_settle_stamp(stamp, window_ms) if bucketed else stamp,
            )
        )

    def shrink_events(stamps: list[float], *, bucketed: bool) -> int:
        # One second per tick, exactly as the 1 Hz poll advances, over a range
        # that brackets the whole crossing.
        counts = [
            visible(stamps, max(stamps) + window_ms / 1000.0 - 25 + tick, bucketed=bucketed)
            for tick in range(60)
        ]
        return sum(1 for before, after in zip(counts, counts[1:]) if before != after)

    # Swept across the batch's PHASE against the bucket grid rather than
    # asserted at one convenient instant. A batch straddling a bucket boundary
    # legitimately sheds in two events instead of one (both reviewers measured
    # the same distribution, ~2/3 at one event and ~1/3 at two), so pinning a
    # single phase would be pinning luck — while the property D2 is actually
    # about holds at EVERY phase, which is what this asserts.
    seen = set()
    for phase in range(300):
        offset = phase / 20.0  # 0-15 s in 50 ms steps: one whole bucket
        # Settled one second apart, as a real fan-out does.
        stamps = [base + offset - index for index in range(6)]
        seen.add(shrink_events(stamps, bucketed=True))
        assert shrink_events(stamps, bucketed=False) == 6, "control must always ratchet"

    # Never worse than two repaints, always strictly better than the six the
    # unbucketed control shows, at every alignment.
    assert seen <= {1, 2}, seen
    assert max(seen) < 6


@pytest.mark.asyncio
async def test_the_expiry_clock_only_ever_rounds_a_row_a_longer_life() -> None:
    """The safety property behind the bucket: quantising the reader's ``now``
    DOWN can only delay an expiry, never hasten one, so no row is dropped
    before its full window has elapsed. Pinned across a whole bucket of offsets
    rather than at one convenient instant."""
    from local_operator.tui.app import (
        ROSTER_EXPIRY_BUCKET_S,
        _bucketed_settle_stamp,
        _expiry_bucket_s,
    )

    window_ms = 300_000.0
    # Rounding UP a settle stamp grants a LATER expiry, so a row can only ever
    # gain visibility, never lose it — and never more than one bucket of it.
    for offset in range(0, int(ROSTER_EXPIRY_BUCKET_S) + 1):
        stamp = 1_700_000_000.0 + offset + 0.5
        bucketed = _bucketed_settle_stamp(stamp, window_ms)
        assert bucketed >= stamp
        assert bucketed - stamp < ROSTER_EXPIRY_BUCKET_S

    # Stamps within one bucket collapse to ONE expiry instant, which is what
    # makes a batch leave together instead of a row at a time.
    base = 1_700_000_000.0
    together = {_bucketed_settle_stamp(base + n, window_ms) for n in range(6)}
    assert len(together) == 1

    # The bucket is capped as a FRACTION of the window, not just in absolute
    # terms: a fixed 15 s would be twelve times a 1.2 s window and would
    # silently lengthen it, which a short-window probe caught on real objects.
    assert _expiry_bucket_s(300_000.0) == ROSTER_EXPIRY_BUCKET_S
    assert _expiry_bucket_s(1_200.0) < 1.2
    assert _expiry_bucket_s(0.0) == 0.0

    # ``W mod b == 0`` — the invariant `_bucketed_settle_stamp`'s rationale now
    # rests on, so it is pinned rather than asserted in prose. It is what makes
    # flooring the reader's clock ACCIDENTALLY equivalent here; if a future
    # bucket rule breaks it, that docstring's argument needs rewriting and this
    # is the test that says so.
    for window_s in (1.2, 5.0, 60.0, 300.0, 900.0):
        bucket = _expiry_bucket_s(window_s * 1000.0)
        assert bucket > 0
        assert bucket < window_s
        assert abs(window_s % bucket) < 1e-9, (window_s, bucket)
    # A zero-length bucket must not divide by zero; it simply does not coalesce.
    assert _bucketed_settle_stamp(base + 0.5, 0.0) == base + 0.5


@pytest.mark.asyncio
async def test_a_float_or_bool_window_is_handled_rather_than_silently_ignored() -> None:
    """Review round 1, m1. ``AsyncJobManager`` type-hints ``retention_ms: int``
    but never coerces, so an embedder passing ``1000.0`` used to disable the
    dock filter entirely and silently reinstate #524; and ``isinstance(True,
    int)`` would have accepted a stray ``True`` as a 1 ms window."""
    session = FakeSession()
    stale = _Job("old", "long finished", status="completed")
    stale.settled_at = time.time() - 86_400.0
    live = _Job("live", "still working", status="running")
    jobs = [stale, live]
    session._subagent_comms = _GraphComms(jobs)

    app = OperatorApp(_async_factory(session))
    async with app.run_test(size=(100, 24)) as pilot:
        # A float window is honoured, not ignored.
        session.jobs = _RetentionManager(jobs, retention_ms=1000.0)
        await _boot_with_jobs(app, pilot)
        assert [str(job.id) for job in app._subagent_roster()[0]] == ["live"]

        # A bool is NOT a window: refused, so the filter is the identity
        # rather than a surprise 1 ms window that drops everything settled.
        session.jobs = _RetentionManager(jobs, retention_ms=True)
        app._refresh_band()
        await pilot.pause()
        assert [str(job.id) for job in app._subagent_roster()[0]] == ["old", "live"]


@pytest.mark.asyncio
async def test_a_raising_filter_shows_stale_rows_and_says_so(caplog) -> None:
    """Review round 1, m2. Failing OPEN is the right direction for a status
    surface — a stale row beats a blank dock — but a permanent failure that
    logs nothing is undiagnosable and silently restores #524."""

    class _Exploding:
        retention_ms = 1

        def list(self, *, registrant_id: str | None = None) -> list[Any]:
            return []

        def get(self, job_id: str, *, registrant_id: str | None = None) -> Any:
            return None

    session = FakeSession()
    row = _Job("kept", "unreadable row", status="completed")
    row.settled_at = time.time() - 86_400.0

    # A row the FILTER cannot judge: it resolves through comms normally, and
    # only the stamp retention ages against is unreadable. Scoped that tightly
    # so the test exercises the filter's own guard rather than the resolver's.
    class _Hostile:
        id = "kept"
        type = "task"
        status = "completed"
        restored = False
        label = "unreadable row"

        @property
        def settled_at(self) -> float:
            raise RuntimeError("row shape cannot be read")

    hostile = _Hostile()
    session.jobs = _Exploding()
    session._subagent_comms = _GraphComms([hostile])

    app = OperatorApp(_async_factory(session))
    async with app.run_test(size=(100, 24)) as pilot:
        with caplog.at_level("WARNING"):
            await _boot_with_jobs(app, pilot)
            rows = app._subagent_roster()[0]

    assert [getattr(job, "id", "") for job in rows] == ["kept"]  # failed open
    assert any("roster window filter" in record.message for record in caplog.records)


def test_a_paused_child_does_not_render_as_a_cancelled_one() -> None:
    """Design round 2, D5. ``SubagentComms.pause`` is mechanically a cancel, so
    both rows carry ``status == "cancelled"`` — and after the retention change
    they have OPPOSITE lifetimes (a pause persists, a cancel expires in five
    minutes). Two pixel-identical rows that behave differently is the frame
    contradicting the intent the user recorded, so the pause gets its own word,
    exactly as ``interrupted`` already has one for the same reason."""
    from rich.cells import cell_len

    from local_operator.tui.widgets.subagent_panel import (
        GLYPH_CANCELLED,
        GLYPH_PAUSED,
        status_glyph,
    )

    paused = status_glyph("cancelled", paused=True)
    cancelled = status_glyph("cancelled")

    assert paused != cancelled
    assert paused[0] == GLYPH_PAUSED and paused[1] == "paused"
    assert cancelled[0] == GLYPH_CANCELLED and cancelled[1] == "cancelled"

    # One cell, like every other glyph in the column: the media-control marks
    # next to this one are two-cell emoji and would shear the time column.
    assert cell_len(paused[0]) == 1 == cell_len(cancelled[0])

    # A pause still LANDING must not paint the child as stopped while it is
    # demonstrably running — the window `_describe` guards with "pausing".
    assert status_glyph("running", paused=True, spinner_glyph="⣾")[1] == "running"


def test_the_paused_word_matches_the_state_the_phone_already_shows() -> None:
    """`mobile/projection.py` has mapped `paused`/`pausing` to a distinct
    `parked` state all along, so before this the phone showed a state the TUI
    did not. Pinned as a cross-surface agreement rather than a copy assertion:
    what matters is that neither surface calls a pause a cancellation."""
    from typing import get_args

    from local_operator.mobile.types import SubagentStatus
    from local_operator.tui.widgets.subagent_panel import status_glyph

    assert "parked" in get_args(SubagentStatus)
    assert status_glyph("cancelled", paused=True)[1] != status_glyph("cancelled")[1]


@pytest.mark.asyncio
async def test_the_dock_names_a_cut_off_child_as_cut_off() -> None:
    """Design round 2, D8: two rows that differ in fact must not be identical.

    A restored child whose run a runtime death cut off carries
    ``status == "interrupted"`` — that is the only word the ROSTER has for a run
    that never settled — so the dock painted it exactly like a child the user
    stopped on purpose, while the cause that had just reached the wire
    (``AsyncJob.cut_off_cause``) rendered nowhere. The row now says ``cut off``,
    the word the live notice and the stranded tool card already use;
    ``interrupted`` stays reserved for a recorded deliberate stop, which is why
    the control below must keep it.
    """
    from local_operator.tui.widgets.subagent_panel import (
        GLYPH_INTERRUPTED,
        status_glyph,
    )

    session = FakeSession()
    now = time.time()
    cut = _Job("cut", "draft the memo", status="interrupted")
    cut.cut_off_cause = "owner-lost"
    cut.restored = True
    cut.settled_at = now
    stopped = _Job("stopped", "rank the leads", status="interrupted")
    stopped.restored = True
    stopped.settled_at = now
    jobs = [cut, stopped]
    session.jobs = _fake_jobs(*jobs)

    app = OperatorApp(_async_factory(session))
    async with app.run_test(size=(100, 24)) as pilot:
        panel = await _boot_with_jobs(app, pilot)
        for _ in range(4):
            await pilot.pause()
        rendered = {
            job_id: compose_row(
                facts=row_facts(
                    panel._jobs_by_id[job_id],
                    fallback_id=job_id,
                    current=False,
                    paused=job_id in panel._paused_ids,
                ),
                stats=JobStats(),
                spinner_glyph="⣾",
                width=100,
                rung=0,
                column=40,
                clock=6,
                role_column=0,
            ).plain
            for job_id in panel._rows
        }

    assert "cut off" in rendered["cut"], rendered["cut"]
    assert "interrupted" not in rendered["cut"], (
        f"a cut-off child is still named by the word reserved for a deliberate "
        f"stop: {rendered['cut']}"
    )
    assert "interrupted" in rendered["stopped"], rendered["stopped"]
    # The GLYPH and the INK are shared, and that is the design round's placement
    # call: ``↺`` already means "rehydrated and resumable", which is true of
    # both, and the tone is carried by the notice that named the cause. Only the
    # word splits.
    assert status_glyph("interrupted", cut_off=True)[0] == GLYPH_INTERRUPTED
    assert status_glyph("interrupted", cut_off=True)[2] == status_glyph("interrupted")[2] == "muted"


@pytest.mark.asyncio
async def test_the_dock_paints_a_paused_child_as_paused() -> None:
    """The same distinction end to end through the real panel: the row the
    filter keeps forever is also the row that says why it is being kept."""
    from local_operator.tui.widgets.subagent_panel import GLYPH_PAUSED

    session = FakeSession()
    now = time.time()
    held = _Job("held", "migrating the watchlist schema", status="cancelled")
    held.settled_at = now
    dropped = _Job("dropped", "abandoned the backfill probe", status="cancelled")
    dropped.settled_at = now
    jobs = [held, dropped]
    session.jobs = _RetentionManager(jobs, retention_ms=300_000)
    session._subagent_comms = _GraphComms(jobs, paused={"held"})

    app = OperatorApp(_async_factory(session))
    async with app.run_test(size=(100, 24)) as pilot:
        panel = await _boot_with_jobs(app, pilot)
        for _ in range(4):
            await pilot.pause()
        # The text the rows painted, through the panel's own facts pipeline —
        # `SubagentRow.paint` renders exactly this `compose_row` output, so a
        # row's word here is the word on screen.
        rendered = {
            job_id: compose_row(
                facts=row_facts(
                    panel._jobs_by_id[job_id],
                    fallback_id=job_id,
                    current=False,
                    paused=job_id in panel._paused_ids,
                ),
                stats=JobStats(),
                spinner_glyph="⣾",
                width=100,
                rung=0,
                column=40,
                clock=6,
                role_column=0,
            ).plain
            for job_id in panel._rows
        }

    assert GLYPH_PAUSED in rendered["held"], rendered["held"]
    assert "paused" in rendered["held"]
    # The ordinary cancel is untouched — this must distinguish the two, not
    # rename both.
    assert GLYPH_PAUSED not in rendered["dropped"], rendered["dropped"]
    assert "cancelled" in rendered["dropped"]


@pytest.mark.asyncio
async def test_the_collapsed_caption_counts_a_pause_apart_from_a_cancel() -> None:
    """The summary is the panel's ONLY representation at that density, so a
    caption folding the two together would put the distinction straight back
    where the expanded rows just took it out. Also pins the memo key: pausing
    changes the counts without changing anything on the job row, the same trap
    ``queued`` already documents."""
    session = FakeSession()
    now = time.time()
    jobs = [
        _Job("held", "migrating the watchlist schema", status="cancelled"),
        _Job("dropped", "abandoned the backfill probe", status="cancelled"),
    ]
    for job in jobs:
        job.settled_at = now
    session.jobs = _RetentionManager(jobs, retention_ms=300_000)
    comms = _GraphComms(jobs, paused={"held"})
    session._subagent_comms = comms

    app = OperatorApp(_async_factory(session))
    async with app.run_test(size=(100, 24)) as pilot:
        panel = await _boot_with_jobs(app, pilot)
        await pilot.press("ctrl+g")
        await pilot.pause()
        assert panel.density is Density.SUMMARY
        caption = panel.summary_text()
        assert "1 paused" in caption, caption
        assert "1 cancelled" in caption, caption

        # Resuming clears the flag on the RECORD; nothing on the job row moves.
        # Without the memo key carrying it, the caption would keep saying
        # "1 paused" indefinitely.
        comms._paused = set()
        app._refresh_band()
        for _ in range(8):
            await pilot.pause()
        caption = panel.summary_text()
        assert "paused" not in caption, caption
        assert "2 cancelled" in caption, caption


@pytest.mark.asyncio
async def test_the_dock_names_a_FAILED_cut_off_child_as_cut_off_not_failed() -> None:
    """Design D1 / reviewer MAJOR-2: the state this PR actually produces.

    The sibling test above covers ``interrupted`` + cause. But a child the LOOP
    cuts off settles ``failed`` WITH a cause, and it always carries the
    classified notice as ``error_text`` — so the first remediation's
    ``if not activity and cut_off`` fallback was a branch the writer never
    reaches, and the dock rendered ``✗ + prose``, byte-identical to an ordinary
    provider failure. This pins the production shape and the CONTROL that makes
    it discriminating: a failed child with NO cause must still read as a plain
    failure, or a fix that labels every failure "cut off" would pass.
    """
    session = FakeSession()
    now = time.time()
    cut = _Job("cut", "draft the memo", status="failed")
    cut.cut_off_cause = "continuation-limit"
    # The PRODUCTION string, not a hand-typed sentence: the runner stamps
    # ``format_cut_off_notice``, which itself leads ``turn cut off — ``. A
    # fixture with a bare sentence passed while the real row doubled the phrase
    # (``cut off — turn cut off — …``), which is exactly how that regression
    # slipped through rounds 1-2 (design D9 / QA Q-3, Q-4).
    from local_operator.incidents import format_cut_off_notice

    cut.error_text = format_cut_off_notice("continuation-limit")
    cut.settled_at = now
    plain = _Job("plain", "rank the leads", status="failed")
    plain.error_text = "provider timeout: stream stalled: no data for 180s"
    plain.settled_at = now
    session.jobs = _fake_jobs(cut, plain)

    app = OperatorApp(_async_factory(session))
    async with app.run_test(size=(100, 24)) as pilot:
        panel = await _boot_with_jobs(app, pilot)
        for _ in range(4):
            await pilot.pause()
        rendered = {
            job_id: compose_row(
                facts=row_facts(
                    panel._jobs_by_id[job_id],
                    fallback_id=job_id,
                    current=False,
                    paused=job_id in panel._paused_ids,
                ),
                stats=JobStats(),
                spinner_glyph="⣾",
                width=100,
                rung=0,
                column=40,
                clock=6,
                role_column=0,
            ).plain
            for job_id in panel._rows
        }

    # The cut-off child says so, and says it BEFORE its outcome prose.
    assert "cut off" in rendered["cut"], rendered["cut"]
    assert rendered["cut"].index("cut off") < rendered["cut"].index(
        "kept being asked"
    ), f"the row carries the words but not the signal: {rendered['cut']}"
    # The word appears ONCE: the production notice already says it, so an
    # unconditional prefix doubled it (design D9).
    assert (
        rendered["cut"].count("cut off") == 1
    ), f"the cut-off word is duplicated on the row: {rendered['cut']}"
    # ...and it still LEADS, so the row reads as cut off before its prose.
    assert rendered["cut"].lstrip("• ").lstrip().startswith("cut off") or (
        rendered["cut"].index("cut off") < rendered["cut"].index("kept being asked")
    ), rendered["cut"]
    # The control: a plain provider failure must NOT be relabelled.
    assert "cut off" not in rendered["plain"], rendered["plain"]
    assert rendered["cut"] != rendered["plain"], (
        "a cut-off child and a plain failure render identically — the cause "
        f"reaches no visible surface: cut={rendered['cut']!r} plain={rendered['plain']!r}"
    )


def test_no_two_app_bindings_share_a_key() -> None:
    """A second binding on one key silently shadows the first (the ctrl+g bug).

    ``ctrl+g`` was bound to BOTH ``hub_links`` (this slice) and the pre-existing
    ``toggle_subagents``; the later-wins resolution meant the hub panel could
    never be reached by its own advertised key and the subagent cycle was dead.
    Nothing caught it because each binding is individually valid. This pins the
    invariant that no key has two app-level bindings.
    """
    seen: dict[str, str] = {}
    clashes: list[str] = []
    for binding in OperatorApp.BINDINGS:
        # Textual's BINDINGS union also admits tuple spellings; the app's own
        # list is materialised as ``Binding`` objects, asserted so a regression
        # that reintroduces a bare tuple fails HERE rather than silently skipping.
        assert isinstance(binding, Binding)
        key = str(binding.key)
        action = str(binding.action)
        if key in seen and seen[key] != action:
            clashes.append(f"{key!r}: {seen[key]!r} vs {action!r}")
        else:
            seen.setdefault(key, action)
    assert not clashes, f"duplicate app bindings: {clashes}"
