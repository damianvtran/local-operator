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
async def test_clipped_credential_is_disclosed_before_y_can_remove_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, scope: str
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
            assert "Details" in preview and "Deny" in preview

            await pilot.press("y")
            await _settle(pilot)
            assert not pending.done(), "The first y must show the full text, not delete."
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
            await pilot.press("y")
            result = await asyncio.wait_for(pending, 3)
            assert not result.is_error, result.text
        finally:
            if not pending.done():
                pending.cancel()
                await asyncio.gather(pending, return_exceptions=True)

    assert set(variables.credential_names()) == ({other} if scope == "session" else {name, other})
    assert {row.name for row in store.list()} == ({other} if scope == "stored" else {name, other})
