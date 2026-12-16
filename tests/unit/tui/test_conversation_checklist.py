"""Real OperatorApp events and frame hit-testing against a disposable journal."""

import pytest
from textual.content import Content

from local_operator.harness.types import Message
from local_operator.paths import config_dir
from local_operator.session import checklist
from local_operator.session.transcript import Transcript
from local_operator.tui.app import OperatorApp
from local_operator.tui.events import (
    AssistantDelta,
    AssistantMessageEnd,
    AssistantMessageStart,
)
from local_operator.tui.widgets.assistant import AssistantBlock
from local_operator.tui.widgets.editor import Editor
from tests.unit.tui.conftest import await_booted
from tests.unit.tui.test_band_panels import FakeSession
from tests.unit.tui.test_subagent_view import _async_factory

TEXT = """# Packing list
- [ ] Tea
- [x] Coffee
- [X] Coffee
  - [ ] **Cup** [link](https://example.test)
- ordinary

```markdown
- [ ] Code
```"""


SESSION_ID = "a123456789bc"


class Session(FakeSession):
    @property
    def session_id(self) -> str:
        return SESSION_ID


def frame(block: AssistantBlock) -> list[str]:
    content = block._render()
    assert isinstance(content, Content)
    return content.plain.splitlines()


@pytest.mark.asyncio
async def test_click_then_keyboard_and_resume_keep_original_source() -> None:
    directory = config_dir() / "sessions" / SESSION_ID
    message = Message.assistant(TEXT, id="answer")
    transcript = Transcript(directory)
    await transcript.append_message(message)
    transcript.close()
    session = Session()
    app = OperatorApp(_async_factory(session))
    async with app.run_test(size=(100, 36)) as pilot:
        await await_booted(app, pilot)
        app.post_message(AssistantMessageStart())
        app.post_message(AssistantDelta(TEXT))
        app.post_message(AssistantMessageEnd(TEXT, "answer", stop_reason="stop"))
        await pilot.pause()
        block = app.query_one(AssistantBlock)
        rows = frame(block)
        assert len(block.tasks) == 4
        assert block.checklist is not None
        y = block.task_row(0)
        x = rows[y].index("Tea")
        assert rows[y].index("Tea") < rows[block.task_row(3)].index("Cup")
        assert block.get_style_at(x, y).meta.get("task") == 0
        assert not block.get_style_at(x, y).strike
        coffee = block.task_row(1)
        assert block.get_style_at(rows[coffee].index("Coffee"), coffee).strike
        nested = block.task_row(3)
        assert block.link_at(rows[nested].index("link"), nested) == "https://example.test"
        await pilot.click(block, offset=(x, y))
        await pilot.pause()
        assert checklist.read(directory).items["answer"]["0"].checked is True
        assert block.get_style_at(x, y).strike
        assert block.text() == TEXT
        await pilot.press("alt+l")
        assert block.has_focus
        await pilot.press("down", "space", "tab")
        await pilot.pause()
        assert app.query_one(Editor).has_focus
        assert checklist.read(directory).items["answer"]["1"].checked is False
        assert session.prompts == []
        assert frame(block) != rows
        await pilot.press("alt+l", "q", "w")
        assert app.query_one(Editor).text == "qw"

    resumed = Session()
    resumed._history = [message, Message.assistant(TEXT, id="revision")]
    app = OperatorApp(_async_factory(resumed))
    async with app.run_test(size=(100, 36)) as pilot:
        await await_booted(app, pilot)
        original, revision = app.query(AssistantBlock)
        assert original.checked == {0: True, 1: False}
        assert revision.checked == {}
        assert original.text() == revision.text() == TEXT
        assert original.checklist is not None

        def highlighted(block: AssistantBlock) -> list[int]:
            rows = frame(block)
            active = []
            for task in block.tasks.values():
                y = block.task_row(task.index)
                x = next(i for i, c in enumerate(rows[y]) if c in "○✓")
                if block.get_style_at(x, y).reverse:
                    active.append(task.index)
            return active

        await pilot.press("alt+l")
        assert (highlighted(original), highlighted(revision)) == ([], [0])
        await pilot.press("up")
        assert (highlighted(original), highlighted(revision)) == ([3], [])
        await pilot.press("up")
        assert highlighted(original) == [2]
        await pilot.press("tab")
        assert app.query_one(Editor).has_focus
        assert (highlighted(original), highlighted(revision)) == ([], [])
        task = next(iter(original.tasks.values()))
        checklist.update(
            directory,
            checklist.Change(
                message_id="answer", index=0, source=task.source, checked=False, expected_revision=1
            ),
        )
        await app._poll_completion_attention()
        await pilot.pause()
        assert original.checked == {1: False}
        assert original.text() == TEXT


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "text, indices",
    [
        ("    - [ ] Example\n\n- [ ] Work", [1]),
        ("  - [ ] Parent\n    continuation\n      - [ ] Work", [0, 1]),
        ("<reply-to>Old plan\n- [ ] Tea\n</reply-to>\n\n- [ ] Work", [0, 1]),
    ],
)
async def test_checklist_identity_on_live_and_replayed_examples(
    text: str, indices: list[int]
) -> None:
    for replay in (False, True):
        session = Session()
        if replay:
            session._history = [Message.assistant(text, id="example")]
        app = OperatorApp(_async_factory(session))
        async with app.run_test(size=(100, 36)) as pilot:
            await await_booted(app, pilot)
            if not replay:
                app.post_message(AssistantMessageStart())
                app.post_message(AssistantDelta(text))
                app.post_message(AssistantMessageEnd(text, "example", stop_reason="stop"))
                await pilot.pause()
            block = app.query_one(AssistantBlock)
            assert block.text() == text
            assert block.tasks == checklist.markers(text)
            assert [task.index for task in block.tasks.values()] == indices
            assert "○ Work" in frame(block)[block.task_row(1)]
