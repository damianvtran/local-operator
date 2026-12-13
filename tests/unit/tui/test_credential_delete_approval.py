"""Use the real TUI approval gate and verify both disposable stores."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from local_operator.harness.types import ToolContext
from local_operator.paths import CONFIG_DIR_ENV
from local_operator.secrets.access import open_store
from local_operator.tools.secret_tool import execute_secret
from local_operator.tui.app import OperatorApp
from local_operator.tui.widgets.approval import ApprovalPrompt
from local_operator.tui.widgets.community_post_view import ApprovalDetailScreen
from local_operator.variables import VariableStore
from tests.unit.tui.test_app_pilot import _factory
from tests.unit.tui.test_approvals_ux import GatedSession, _boot, _gate, _wait_prompt
from tests.unit.tui.test_community_post_card import _settle


@pytest.mark.asyncio
@pytest.mark.parametrize("scope", ["session", "stored"])
@pytest.mark.parametrize("gesture", ["y", "enter", "click", "composer", "host", "picker"])
async def test_clipped_credential_is_disclosed_before_allow_can_remove_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, scope: str, gesture: str
) -> None:
    monkeypatch.setenv(CONFIG_DIR_ENV, str(tmp_path / "config"))
    # Same prefix, distinct tails. Merely seeing the part that fits in the
    # compact dock doesn't tell the owner which name they would remove.
    name = "LONG_CREDENTIAL_" + "X" * 216 + "_INTENDED"
    other = name.removesuffix("INTENDED") + "SIBLING"
    store = open_store(create=True)
    variables = VariableStore()
    for target in (name, other):
        store.set(target, b"disposable encrypted value")
        variables.store_credential(target, "disposable session value")

    session = GatedSession()
    app = OperatorApp(lambda: _factory(session))

    def still_present() -> None:
        assert set(variables.credential_names()) == {name, other}
        assert {row.name for row in store.list()} == {name, other}

    async with app.run_test(size=(72, 20)) as pilot:
        await _boot(pilot, app)
        pending = asyncio.create_task(
            execute_secret(
                "delete-once",
                {"op": "delete", "scope": scope, "name": name},
                context=ToolContext(variables=variables, person_approval=_gate(session)),
            )
        )
        try:
            await _wait_prompt(pilot, app)
            card = app.query(ApprovalPrompt).first()
            preview = "\n".join(card.render_lines_for_test())
            assert "_INTENDED" not in preview
            assert "Show more" in preview and "Deny" in preview

            async def pick_first_row() -> None:
                if gesture == "click":
                    region = card._body.region
                    row = card._line_rows.index(0)
                    await pilot.click(offset=(region.x + 2, region.y + row))
                elif gesture == "composer":
                    card.answer_from_key("y")
                elif gesture == "host":
                    card.resolve(True)
                elif gesture == "picker":
                    card.answer_current(["Allow"])
                else:
                    await pilot.press(gesture)

            await pick_first_row()
            await _settle(pilot)
            assert not pending.done(), "The first action must show details, not delete."
            assert not card.settled, "Viewing details is not a picker answer."
            still_present()
            assert isinstance(app.screen, ApprovalDetailScreen)
            visible = "\n".join(strip.text for strip in app.screen._compositor.render_strips())
            assert "_INTENDED" in visible and "_SIBLING" not in visible
            assert ("this session only" if scope == "session" else "cannot be undone") in visible

            await pilot.press("y")
            assert not pending.done(), "The detail screen never answers the approval."
            still_present()
            await pilot.press("escape")
            await _settle(pilot)
            assert not isinstance(app.screen, ApprovalDetailScreen)
            assert "Allow" in "\n".join(card.render_lines_for_test())
            await pick_first_row()
            result = await asyncio.wait_for(pending, 3)
            assert not result.is_error, result.text
        finally:
            if not pending.done():
                pending.cancel()
                await asyncio.gather(pending, return_exceptions=True)

    assert set(variables.credential_names()) == ({other} if scope == "session" else {name, other})
    assert {row.name for row in store.list()} == ({other} if scope == "stored" else {name, other})


@pytest.mark.asyncio
async def test_end_key_cannot_skip_the_middle_of_a_credential_name() -> None:
    # Only the middle distinguishes the two candidates. The top and bottom
    # viewports do not overlap on this small display.
    middle = "MIDTARGET"
    name = "FIXTURE_" + "A" * 750 + "_" + middle + "_" + "Z" * 750
    other = name.replace(middle, "MIDSIBLING")
    variables = VariableStore()
    for target in (name, other):
        variables.store_credential(target, "disposable session value")
    session = GatedSession()
    app = OperatorApp(lambda: _factory(session))

    def painted() -> str:
        return "".join(strip.text.rstrip() for strip in app.screen._compositor.render_strips())

    async with app.run_test(size=(44, 16)) as pilot:
        await _boot(pilot, app)
        pending = asyncio.create_task(
            execute_secret(
                "delete-long-name",
                {"op": "delete", "scope": "session", "name": name},
                context=ToolContext(variables=variables, person_approval=_gate(session)),
            )
        )
        try:
            await _wait_prompt(pilot, app)
            await pilot.press("y")
            await _settle(pilot)
            viewer = app.screen
            assert isinstance(viewer, ApprovalDetailScreen) and middle not in painted()
            await pilot.press("end")
            await _settle(pilot)
            assert viewer._scroll.scroll_y == viewer._scroll.max_scroll_y
            assert middle not in painted() and not viewer.read_to_end
            await pilot.press("escape", "y")
            await _settle(pilot)
            assert isinstance(app.screen, ApprovalDetailScreen)
            assert not pending.done() and set(variables.credential_names()) == {name, other}

            viewer = app.screen
            page_budget = viewer._scroll.virtual_size.height
            saw_middle = False
            for _ in range(page_budget):
                if viewer.read_to_end:
                    break
                await pilot.press("pagedown")
                await _settle(pilot, 1)
                saw_middle |= middle in painted()
            assert saw_middle and viewer.read_to_end
            assert not pending.done()
            await pilot.press("escape", "y")
            assert not (await asyncio.wait_for(pending, 3)).is_error
        finally:
            if not pending.done():
                pending.cancel()
                await asyncio.gather(pending, return_exceptions=True)
    assert variables.credential_names() == [other]


@pytest.mark.asyncio
async def test_withdrawing_credential_approval_closes_its_detail_without_removing_it() -> None:
    name = "WITHDRAW_CREDENTIAL_" + "X" * 260 + "_TARGET"
    variables = VariableStore()
    variables.store_credential(name, "disposable session value")
    session = GatedSession()
    app = OperatorApp(lambda: _factory(session))

    async with app.run_test(size=(72, 20)) as pilot:
        await _boot(pilot, app)
        pending = asyncio.create_task(
            execute_secret(
                "withdraw-delete",
                {"op": "delete", "scope": "session", "name": name},
                context=ToolContext(variables=variables, person_approval=_gate(session)),
            )
        )
        try:
            await _wait_prompt(pilot, app)
            await pilot.press("y")
            await _settle(pilot)
            assert isinstance(app.screen, ApprovalDetailScreen) and not pending.done()

            # Same teardown as a withdrawn foreground approval. A modal owned
            # by the previous gate must not sit over the resumed conversation.
            app._deny_queued_approvals()
            result = await asyncio.wait_for(pending, 3)
            await _settle(pilot)
            assert result.is_error and "nothing was removed" in result.text
            assert not isinstance(app.screen, ApprovalDetailScreen)
            assert not app.query(ApprovalPrompt)
            assert variables.credential_names() == [name]
        finally:
            if not pending.done():
                pending.cancel()
                await asyncio.gather(pending, return_exceptions=True)
