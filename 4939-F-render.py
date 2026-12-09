"""Render the installed console's restore warning over the actual cold-wake transcript."""
import asyncio
import importlib.util
import json
import os
from pathlib import Path
import sys
from typing import Any

import local_operator
from local_operator.agents import AgentRegistry
from local_operator.harness.types import ModelSpec
from local_operator.i18n.boot import activate_resolved_locale
from local_operator.session.session import Session
from local_operator.session.transcript import Transcript
from local_operator.teams import TeamRegistry
from local_operator.tui.app import OperatorApp
from local_operator.tui.widgets.transcript import NoticeBlock

R = Path(os.environ['FROOT'])
C = R / 'config'
assert Path(local_operator.__file__).is_relative_to(Path(os.environ['FBUILD']))
assert Path.home() == R / 'home'
assert not list(Path('/etc/local-operator/operators').iterdir())
spec = importlib.util.spec_from_file_location('release_visual_capture', R / 'visual_capture.py')
assert spec is not None and spec.loader is not None
capture = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = capture
spec.loader.exec_module(capture)
activate_resolved_locale()


async def no_model(*args: Any, **kwargs: Any):
    raise AssertionError('The rendering pass must never make a provider request')
    yield


async def render(sid: str, case: str, expected: str, *, frame: bool = False) -> None:
    session = Session(
        model=ModelSpec(provider='test', model_id='mock', context_window=100_000),
        stream_fn=no_model, tools=[], transcript=Transcript(C / 'sessions' / sid),
        cwd=str(R / 'work'), system_blocks_provider=lambda: [],
        agent_registry=AgentRegistry(C), team_registry=TeamRegistry(C),
    )
    assert session.attachment_restore_notice == expected, (case, session.attachment_restore_notice)
    assert session.active_team_name == ('release-proof-intact' if case == 'intact' else ''), case
    async def factory() -> Session:
        return session
    app = OperatorApp(factory)
    try:
        async with app.run_test(size=(84, 26)) as pilot:
            async with asyncio.timeout(10):
                while app._session is not session:
                    assert not app._boot_failed, case
                    await pilot.pause(0.025)
            await pilot.pause()
            await pilot.pause()
            matches = [b for b in app.query(NoticeBlock) if b.text() == expected]
            if expected:
                assert len(matches) == 1 and matches[0].notice_kind == 'warning' and not app._status._team, case
                notice = matches[0]
                geo = app.screen._compositor.find_widget(notice)
                assert geo.region.intersection(geo.clip) == geo.region, (geo.region, geo.clip)
                print('OPERATOR NOTICE', case, json.dumps({'text': notice.text(), 'grid': list(app.size), 'notice_region': list(geo.region), 'body_cells': notice.body_budget(notice._built_width)}, ensure_ascii=False), flush=True)
                if frame:
                    capture.save_capture(app, R / 'v0.118.36-f4939.svg')
            else:
                notices = [b.text() or '' for b in app.query(NoticeBlock)]
                assert not any('re-attach' in text or 'couldn’t be verified' in text for text in notices), notices
                print(f'OPERATOR NOTICE intact: none; session team={session.active_team_name!r}, band={app._status._team!r}', flush=True)
    finally:
        await session.dispose()


async def main():
    targets = json.loads((R / 'cold-wake-sids.json').read_text())
    for case, expected, frame in (
        ('changed', 'Team release-proof-changed changed and isn’t active here — review it, then run /team release-proof-changed to re-attach.', True),
        ('unverified', 'This session’s team isn’t active here because its attachment couldn’t be verified. Only the operator can re-attach it with /team.', False),
        ('intact', '', False),
    ):
        await render(targets[case], case, expected, frame=frame)


asyncio.run(main())
