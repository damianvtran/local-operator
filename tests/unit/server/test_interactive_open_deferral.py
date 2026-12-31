"""GIL-convoy deferrals behind interactive open activity.

WHY (2026-12-31 receipt): live ``desktop-interactions`` rows show the
warm-switch history stage spending 10-30x its own CPU in WALL time inside
``lop serve`` (``history_select_ms`` 169/742/515 against ``history_select_cpu_ms``
10/70/42), and an injected spike read the same condensed page in 10-30 ms in a
quiet process versus 350-2 000 ms beside same-process JSON-burning threads. Any
interactive open stamps ``transcript_index``'s process-wide activity window;
GIL-heavy background work that no first frame waits on defers behind it,
bounded so nonstop clicking never starves it.

These cells pin the two desktop-side consumers: a background wire-state build
defers while the open's OWN snapshot build does not, and a cold facade build
for another conversation awaits the window (its own conversation's build is
exempt, proven in ``test_transcript_index``).
"""

from __future__ import annotations

import asyncio
import time

import pytest

from local_operator.server.utils import desktop_sessions as module
from local_operator.session import transcript_index as ti

SID = "synthetic-interactive-defer"


@pytest.fixture(autouse=True)
def _clean_state():
    ti._reset_for_tests()
    yield
    ti._reset_for_tests()


@pytest.mark.asyncio
async def test_a_background_wire_state_build_defers_but_an_opens_own_does_not(
    tmp_path, monkeypatch
) -> None:
    deferred: list[float] = []

    def spy(*_args, **_kwargs) -> float:
        deferred.append(1.0)
        return 1.0

    monkeypatch.setattr(ti, "defer_to_interactive_open", spy)
    monkeypatch.setattr(module, "_wire_state_of", lambda capture: {"snapshot": {}})
    bridge = module.DesktopSessionBridge(tmp_path, SID, str(tmp_path))
    bridge.attention_task = asyncio.current_task()
    monkeypatch.setattr(type(bridge), "dwelling", property(lambda self: True))
    try:
        # A BACKGROUND build (settle publish, non-open snapshot): no timing ->
        # gives way to the interactive window.
        await bridge._wire_state_off_loop(module._WireCapture(reference=object(), attention={}))
        assert deferred == [1.0], "a background wire build did not defer"
        # The open's OWN snapshot build passes its timing carrier and is never
        # deferred: it IS the frame being waited on.
        timing = module.OpenFrameTiming(time.monotonic())
        await bridge._wire_state_off_loop(
            module._WireCapture(reference=object(), attention={}), timing=timing
        )
        assert deferred == [1.0], "the open's own snapshot wire build deferred"
    finally:
        bridge.attention_task = None
        module.shutdown_snapshot_pool()


@pytest.mark.asyncio
async def test_a_cold_facade_build_awaits_the_interactive_open_window(
    tmp_path, monkeypatch
) -> None:
    """``AttachedSession.cold`` calls the async deferral with its own session id."""
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    (tmp_path / "sessions").mkdir(parents=True, exist_ok=True)

    from local_operator.session.attached import AttachedSession

    calls: list[tuple[str | None, dict]] = []
    real = ti.defer_to_interactive_open_async

    async def spy(session_id=None, **kwargs):
        calls.append((session_id, kwargs))
        return await real(session_id=session_id, **kwargs)

    monkeypatch.setattr(ti, "defer_to_interactive_open_async", spy)

    async def _never():
        raise AssertionError("takeover was not expected")

    ti.note_interactive_open("some-other-session")
    viewer = await AttachedSession.cold(
        SID, config_dir=tmp_path, cwd=str(tmp_path), takeover_factory=_never
    )
    try:
        assert calls and calls[0][0] == SID, "cold() did not await the deferral"
    finally:
        await viewer.dispose()
