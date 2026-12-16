"""A fork divider follows one journal id, never the first mounted or matching text."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest
import pytest_asyncio
from rich.cells import cell_len
from textual.selection import Selection

from local_operator.fork import fork_session
from local_operator.harness.types import Message, MessageStartEvent, ToolResult
from local_operator.session import fork_point
from local_operator.session.shell_record import shell_record_messages
from local_operator.session.transcript import Transcript
from local_operator.tui.app import OperatorApp
from local_operator.tui.events import HistoryRowsSettled
from local_operator.tui.widgets.transcript import UserBlock

from .conftest import await_session_boot
from .test_app_pilot import _factory
from .test_user_block import _painted
from .test_user_echo_dedup import _IdAware, _user_blocks
from .waiting import settle


class _Fork(_IdAware):
    sid: str

    @property
    def session_id(self) -> str:
        return self.sid


@pytest_asyncio.fixture
async def child(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    session = _Fork()
    session._history = [Message.user("yes"), Message.assistant("Noted.")]
    parent = Transcript(tmp_path / "sessions" / "aa1122334455")
    await parent.append_messages(session._history)
    parent.close()
    session.sid = fork_session(tmp_path, "aa1122334455")
    journal = Transcript(tmp_path / "sessions" / session.sid)
    try:
        yield session, journal
    finally:
        journal.close()


def _marked(block: UserBlock) -> bool:
    return "Forked here" in _painted(block)[0]


def test_divider_stays_out_of_copies_across_refolds_and_settlement() -> None:
    block = UserBlock("yes", attachments=1, queued=True)
    block.mark_fork_point()
    for width in (9, 52):
        block.refit_width(width)
        rows = _painted(block)
        assert cell_len(rows[0]) == width
        assert rows[1] == "▌ yes"
        assert all(block.copy_row_is_chrome(i) == (i != 1) for i in range(len(rows)))
    block.set_queued(False)
    assert _marked(block) and len(_painted(block)) == 3 and block.copy_row_is_chrome(2)


@pytest.mark.asyncio
async def test_replay_and_paging_keep_the_same_anchor(child, monkeypatch) -> None:
    session, journal = child
    first, later = Message.user("yes"), Message.user("yes")
    await journal.append_messages([first, later])
    session._history.extend([first, later])
    lookup = fork_point.fork_point_id

    def off_loop(directory: Path) -> str | None:
        with pytest.raises(RuntimeError, match="no running event loop"):
            asyncio.get_running_loop()
        return lookup(directory)

    monkeypatch.setattr(fork_point, "fork_point_id", off_loop)
    app = OperatorApp(lambda: _factory(session))
    async with app.run_test() as pilot:
        await await_session_boot(app)
        await settle(
            pilot, lambda: bool(_user_blocks(app, "yes")), what="replay", workers={"fork-point"}
        )
        inherited, boundary, followup = _user_blocks(app, "yes")
        assert not _marked(inherited) and not _marked(followup)
        assert _marked(boundary) and boundary.navigation_anchor_id == first.id
        assert _painted(boundary)[1:] == _painted(inherited)
        app.screen.selections = {boundary: Selection(None, None)}
        assert app.screen.get_selected_text() == "yes"

        # A reconnect can initially restore only the tail; paging back must
        # restore the divider, not manufacture one on the new window head.
        app.on_history_rows_settled(HistoryRowsSettled([later], reset=True))
        assert not _marked(_user_blocks(app, "yes")[0])
        older = app._collect_resume_page_blocks([session._history[0], first])
        assert [_marked(b) for b in older if isinstance(b, UserBlock)] == [False, True]


@pytest.mark.asyncio
@pytest.mark.parametrize("via", ["other surface", "own echo", "reconnect"])
async def test_first_live_message_marks_only_the_committed_prompt(child, via) -> None:
    session, journal = child
    app = OperatorApp(lambda: _factory(session))
    async with app.run_test() as pilot:
        await await_session_boot(app)
        await settle(
            pilot, lambda: bool(_user_blocks(app, "yes")), what="clone", workers={"fork-point"}
        )
        first = Message.user("yes")
        if via == "own echo":
            app._submit_prompt("yes")
            await settle(pilot, lambda: bool(session.prompt_ids), what="eager send")
            assert session.prompt_ids[0]
            first.id = session.prompt_ids[0]
        assert not any(_marked(b) for b in _user_blocks(app, "yes"))
        await journal.append_message(first)
        if via == "reconnect":
            app.on_history_rows_settled(HistoryRowsSettled([first]))
        else:
            session.emit(MessageStartEvent(message=first))
        await settle(
            pilot,
            lambda: len(_user_blocks(app, "yes")) == 2 and not app._pending_user_echoes,
            what="admission",
            workers={"fork-point"},
        )
        inherited, boundary = _user_blocks(app, "yes")
        assert not _marked(inherited)
        assert _marked(boundary) and boundary.navigation_anchor_id == first.id


@pytest.mark.asyncio
async def test_shell_receipt_also_has_a_durable_user_id(child, monkeypatch) -> None:
    session, journal = child

    async def save(command: str, result: ToolResult) -> None:
        await journal.append_messages(shell_record_messages(command, result))

    async def execute(call_id: str, *args) -> ToolResult:
        return ToolResult(tool_call_id=call_id, tool_name="bash", content=[])

    monkeypatch.setattr(session, "record_shell", save)
    monkeypatch.setattr("local_operator.tools.builtin.execute_bash", execute)
    app = OperatorApp(lambda: _factory(session))
    async with app.run_test() as pilot:
        await await_session_boot(app)
        app._run_shell_command("! pwd")
        await settle(pilot, lambda: _marked(_user_blocks(app, "! pwd")[0]), what="shell receipt")
        assert not _marked(_user_blocks(app, "yes")[0])
