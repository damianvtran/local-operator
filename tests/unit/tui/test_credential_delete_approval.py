"""Use the real TUI approval gate and verify both disposable stores."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from local_operator.harness.approval import (
    MUSIC_UPLOAD_GATE,
    remember_operator_cap,
    reset_operator_caps_for_tests,
)
from local_operator.harness.types import ToolContext, ToolResult
from local_operator.i18n import catalogues
from local_operator.mobile.attach_client import AttachClient
from local_operator.paths import CONFIG_DIR_ENV
from local_operator.secrets.access import open_store
from local_operator.session.errors import (
    ApprovalDetailReviewRequired,
    OperatorAuthorityRequired,
)
from local_operator.tools.secret_tool import execute_secret
from local_operator.tui.app import OperatorApp
from local_operator.tui.widgets.approval import ApprovalPrompt
from local_operator.tui.widgets.community_post_view import ApprovalDetailScreen
from local_operator.variables import VariableStore
from tests.unit.session.test_session import ScriptedStream, make_session, wait_for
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
@pytest.mark.parametrize(("kind", "locale"), [("credential", "en"), ("paid_upload", "ur")])
@pytest.mark.parametrize("approved", [True, False], ids=["allow_after_review", "deny"])
async def test_attached_approval_acknowledges_only_the_settled_gate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kind: str, locale: str, approved: bool
) -> None:
    """An affirmative answer over the real runtime socket can open details without settling."""
    monkeypatch.setenv(CONFIG_DIR_ENV, str(tmp_path / "config"))
    monkeypatch.setenv("LOP_LANG", locale)
    name = "ATTACHED_CREDENTIAL_" + "X" * 240 + "_TARGET"
    variables = VariableStore()
    variables.store_credential(name, "disposable session value")
    session = make_session(tmp_path, ScriptedStream([]), variables=variables)
    app = OperatorApp(lambda: _factory(session))
    async with app.run_test(size=(72, 20)) as pilot:
        await _boot(pilot, app)
        runtime = app._mobile_registrant
        assert runtime is not None and await runtime.wait_until_published()
        record = runtime.record
        cap = runtime._operator_cap
        assert cap is not None
        viewer = AttachClient(lambda _: None, lambda _: None, locality="local")
        owner = AttachClient(lambda _: None, lambda _: None, locality="local")
        gate = app.request_tool_approval
        if kind == "credential":
            pending = asyncio.create_task(
                execute_secret(
                    "attached-delete",
                    {"op": "delete", "scope": "session", "name": name},
                    context=ToolContext(variables=variables, person_approval=gate),
                )
            )
        else:
            app._set_approve_all(False)
            terms = "Upload fixture audio?\n" + "demo/path/" * 25 + "\nFee and rights"
            pending = asyncio.create_task(gate(MUSIC_UPLOAD_GATE, terms))
        try:
            # Only the test console presenting the spawned runtime's capability
            # can reach review; an unprivileged connection cannot open it.
            await viewer.connect(record, record.session_id)
            remember_operator_cap(record.pid, cap)
            await owner.connect(record, record.session_id)
            await _wait_prompt(pilot, app)
            card = app.query_one(ApprovalPrompt)
            parked = session.frontend_state.pending_gate
            assert parked is not None and parked.kind == "approval"
            request_id = parked.request_id
            with pytest.raises(OperatorAuthorityRequired):
                await viewer.approval_answer(request_id, True)
            assert not isinstance(app.screen, ApprovalDetailScreen)
            with pytest.raises(RuntimeError, match="no longer waiting"):
                await owner.approval_answer("stale-" + request_id, True)
            with pytest.raises(ApprovalDetailReviewRequired) as refusal:
                await owner.approval_answer(request_id, True)
            namespace = "wire.errors.approval"
            assert (
                str(refusal.value)
                == catalogues.load_catalogue(locale, namespace)[f"{namespace}.review_in_terminal"]
            )
            await _settle(pilot)
            assert session.frontend_state.pending_gate == parked
            view = app.screen
            assert isinstance(view, ApprovalDetailScreen)
            assert not pending.done() and not card.answered and not card.settled
            assert variables.credential_names() == [name]

            if approved:
                # The viewer must not receive a positive receipt until the
                # currently parked prompt actually accepts this action.
                for _ in range(view._scroll.virtual_size.height):
                    if view.read_to_end:
                        break
                    await pilot.press("pagedown")
                    await _settle(pilot, 1)
                assert view.read_to_end
                await pilot.press("escape")
                await _settle(pilot)
                assert not pending.done()
            answerer = owner if approved else viewer
            assert await answerer.approval_answer(request_id, approved) == (
                "approved" if approved else "denied"
            )
            async with asyncio.timeout(3):
                result = await pending
            await wait_for(lambda: session.frontend_state.pending_gate is None)
            await _settle(pilot)
            assert not app.query(ApprovalPrompt)
            assert not isinstance(app.screen, ApprovalDetailScreen)
            if kind == "credential":
                assert isinstance(result, ToolResult)
                assert result.is_error is not approved
                assert variables.credential_names() == ([] if approved else [name])
            else:
                assert result is approved
        finally:
            viewer.close()
            owner.close()
            reset_operator_caps_for_tests()
            if not pending.done():
                pending.cancel()
                await asyncio.gather(pending, return_exceptions=True)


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
