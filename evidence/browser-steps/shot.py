"""One real TUI frame: an eval row batching browser steps, nested rows under it.

Real OperatorApp over a real Session (scripted stream, no model), the real
`browser` and `eval` tools, the scratch loopback host. HOME/config come from
run.sh's fresh sandbox. usage: shot.py out.svg [ok|fail] [COLSxROWS]
"""
import asyncio, os, signal, sys

import bench  # isolation asserts + sys.path
from bench import FILL, FORM, control, start_peer

os.environ["LOCAL_OPERATOR_NO_SHIMMER"] = "1"
os.environ["LOCAL_OPERATOR_NO_NOTIFICATIONS"] = "1"

from scripts.visual_capture import save_capture  # noqa: E402
from local_operator.harness.types import ToolContext  # noqa: E402
from local_operator.tools import registry  # noqa: E402
from local_operator.tui.app import OperatorApp  # noqa: E402
from tests.e2e.harness import (ScriptedStream, build_session, drain, text_turn,  # noqa: E402
                               tool_call_turn, transcript_text, wait_for_adoption)


async def main() -> None:
    out, mode = sys.argv[1], (sys.argv[2] if len(sys.argv) > 2 else "ok")
    cols, rows = (int(v) for v in (sys.argv[3] if len(sys.argv) > 3 else "120x40").split("x"))
    proc, port, key = start_peer()
    root = bench.Path(os.environ["HOME"])
    try:
        tools = registry.create_tools(ToolContext(cwd=str(root)), enabled=["browser", "eval"])
        calls = [("browser", {"action": "open", "url": FORM, "i": "Opening order form"}),
                 ("eval", {"code": f"tool.steps('browser', {FILL!r})", "i": "Filling and submitting order"})]
        stream = ScriptedStream(
            [tool_call_turn(text="", tool_name=n, tool_call_id=f"synthetic-{i}", arguments=a)
             for i, (n, a) in enumerate(calls, 1)]
            + [text_turn("Order FX-2026-004417 is confirmed.")])
        session = build_session(root / "sessions" / "synthetic-shot", stream, tools=tools, cwd=root)

        async def factory():
            return session

        app = OperatorApp(factory)
        async with app.run_test(size=(cols, rows)) as pilot:
            await wait_for_adoption(app, pilot)
            await drain(pilot)
            if mode == "fail":
                control(port, key, nextError={"method": "click", "code": "busy", "message": "x",
                                              "data": {"reason": "human_active"}})
            await session.prompt("Place the order for Ada Lovelace, 3 units.")
            await drain(pilot, 60)
            # The settled turn folds to one bar ("turn  7 actions · browser, eval");
            # open it the way a reader does (`+` on the bar) to show the rows.
            from local_operator.tui.widgets.transcript import FoldBarBlock
            bar = app.query(FoldBarBlock).first()
            if "--folded" not in sys.argv:
                bar.focus()
                await pilot.pause()
                bar.action_expand_turn()
                await drain(pilot, 30)
            save_capture(app, out)
            print(transcript_text(app))
        await session.dispose()
    finally:
        try:
            os.killpg(proc.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        proc.wait(timeout=10)


asyncio.run(main())
