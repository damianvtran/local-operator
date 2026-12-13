"""A viewer receiving a desktop side receipt must not advertise a hidden fork."""

from __future__ import annotations

import pytest

from local_operator.session.frontend_state import SlashResult
from local_operator.tui.app import OperatorApp
from local_operator.tui.widgets.transcript import NoticeBlock
from tests.unit.tui.test_app_pilot import FakeSession, _factory


@pytest.mark.asyncio
async def test_side_receipts_only_offer_resume_after_promotion() -> None:
    session = FakeSession()
    app = OperatorApp(lambda: _factory(session))
    child = "abcdef012345"
    async with app.run_test(size=(100, 30)) as pilot:
        await pilot.pause()

        async def render(command: str, **data: object) -> str:
            before = set(app.query(NoticeBlock))
            outcome = SlashResult(kind="block", data=data).model_dump()
            app._render_authoritative_slash(command, "", outcome)
            await pilot.pause()
            (notice,) = [row for row in app.query(NoticeBlock) if row not in before]
            return notice.text()

        snapshot = await render(
            "desktop_side_snapshot",
            type="side_snapshot",
            session_id=child,
            parent_id="123456789abc",
            first_child_seq=4,
            cut_entry_id=None,
        )
        assert child in snapshot and "Canvas" in snapshot and "saved" in snapshot
        assert "/resume" not in snapshot

        promoted = await render("desktop_side_promote", type="side_promoted", session_id=child)
        assert f"/resume {child}" in promoted
        assert "session" in promoted and "Canvas" not in promoted

        forked = await render("/fork", type="forked", session_id=child)
        assert forked == f"fork saved: {child}. Open it with /resume {child}"
        for command, kind in (
            ("desktop_side_snapshot", "side_snapshot"),
            ("desktop_side_promote", "side_promoted"),
        ):
            for bad_id in (None, [child], f"{child}\n/resume other"):
                warning = await render(command, type=kind, session_id=bad_id)
                assert "?" in warning and "/resume" not in warning and child not in warning
        assert session.prompts == []
