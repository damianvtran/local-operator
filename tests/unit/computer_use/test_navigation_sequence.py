"""Replay a navigation turn through System 2 and the real Computer tool, offline."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Iterator
from pathlib import Path
from typing import Any

import pytest

from local_operator.computer_use.tool import build_computer_tool
from local_operator.harness.types import ToolExecutionEndEvent, ToolResult
from tests.computer_use import test_computer_empty_s2_turn as s2
from tests.computer_use.conftest import MockComputerHostServer, make_tiny_png_b64
from tests.unit.computer_use.test_command_op import (
    APP_A,
    _command_adapter,
    _err_details,
)

# Use the same offline ComputerSession setup as the other scripted S2 turns.
isolated_env = s2.isolated_env
_REQUEST = "Go to the random channel"
_CORRECTION = "Revised by hand"


class _Desktop(MockComputerHostServer):
    """The companion acknowledges inputs, even when a shortcut does nothing or paint lags."""

    def __init__(self, root: Path, scenario: str) -> None:
        super().__init__(root)
        self.scenario = scenario
        self.active = "general"
        self.focus = "composer"
        self.shortcuts = 0
        self.draft = ""
        self.selected = False
        self.edits: list[str] = []
        self.scrolls = 0
        self.hits: list[str] = []
        self.post: dict[str, str] = {}
        self.rows = {470: "general", 537: "news", 571: "design"}
        self.png = make_tiny_png_b64(1024, 662)

    def _apply(self, action: dict[str, Any]) -> None:
        kind = action["kind"]
        if kind == "scroll":
            self.scrolls += 1
            if self.scrolls == 2:
                self.rows[504] = "random-news" if self.scenario in {"missing", "late"} else "random"
                if self.scenario == "duplicate":
                    self.rows[537] = "random"
        elif kind == "click":
            # Hit test in desktop points, not against the proposed action or OCR source.
            x = action.get("u", (action["x"] + 0.5) / 1024) * 1728
            y = action.get("v", (action["y"] + 0.5) / 662) * 1117
            self.focus = "list"
            for cy, name in self.rows.items():
                if 95 <= x < 230 and abs(y - cy * 1117 / 662) < 18:
                    self.hits.append(name)
                    return
            self.hits.append("miss")
        elif action.get("keys") == ["meta", "k"]:
            self.shortcuts += 1  # accepted by the host, but the composer keeps focus
        else:
            self.edits.append(action.get("text") or "+".join(action.get("keys", [])) or kind)
            if self.focus == "composer":
                if kind == "type":
                    self.draft += action["text"]
                elif action.get("keys") == ["meta", "a"]:
                    self.selected = True
                elif action.get("keys") == ["backspace"]:
                    self.draft = "" if self.selected else self.draft[:-1]

    def _dispatch(self, path: str, env: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        params = env["params"]
        if path == "/act" and params.get("return_screenshot"):
            # The inline display image has no title and still shows the previous view.
            self.next_act_inline_screenshot_b64 = self.png
        status, body = super()._dispatch(path, env)
        if status != 200:
            return status, body
        result = body["result"]
        if path in {"/act", "/batch"}:
            for action in [params["action"]] if path == "/act" else params["actions"]:
                self._apply(action)
        if path == "/observe":
            if self.hits:
                if self.post and self.scenario != "stuck":
                    self.active = self.hits[-1]
                self.post[result["observation_id"]] = self.active
            result["window_title"] = f"{self.active} (Channel) - Workspace - Slack"
            result["tree"] = None
            if params["mode"] == "ax" and not (self.scenario == "unknown" and self.scrolls == 2):
                result["tree"] = {
                    "kind": "full",
                    "nodes": [
                        {"ref": "e1", "role": "AXWindow"},
                        {"ref": "e2", "parent": "e1", "role": "AXList"},
                        {
                            "ref": "e3",
                            "parent": "e2",
                            "role": "AXRow",
                            "name": "#general",
                            "actions": ["AXPress"],
                        },
                        {
                            "ref": "e4",
                            "parent": "e1",
                            "role": "AXTextArea",
                            "name": f"Message #{self.active}",
                            "value": self.draft if self.active == "general" else "",
                            "focused": self.focus == "composer",
                            "actions": ["AXSetValue"],
                        },
                    ],
                }
            if params.get("include_ocr"):
                if self.scenario == "stale" and self.scrolls == 2:
                    result["captured_at"] -= 100
                result["ocr_blocks"] = [
                    {
                        "text": f"# {name}",
                        "confidence": 0.98,
                        "bounds": {"x": 60, "y": cy - 5, "width": 68, "height": 10},
                        "normalized_bounds": {
                            "x": 60 / 1024,
                            "y": (cy - 5) / 662,
                            "width": 68 / 1024,
                            "height": 10 / 662,
                        },
                    }
                    for cy, name in sorted(self.rows.items())
                ]
        frame = result.get("frame") or result.get("screenshot")
        if frame:
            frame["data_b64"] = self.png
            geometry = frame["geometry"]
            geometry["native"].update(width=3456, height=2234)
            geometry["model_visible"].update(width=1024, height=662)
            geometry["capture_bounds"] = {"x": 0, "y": 0, "width": 1728, "height": 1117}
        return status, body


def _proposals(results: dict[str, ToolResult]) -> Iterator[tuple[str, dict[str, Any]]]:
    look = {"op": "observe", "mode": "window_screenshot"}
    yield "before", look
    before = (results["before"].details or {})["observation_id"]
    for name, action in [
        ("shortcut", {"kind": "key", "keys": ["meta", "k"]}),
        ("query", {"kind": "type", "text": "random"}),
        ("select", {"kind": "key", "keys": ["meta", "a"]}),
        ("delete", {"kind": "key", "keys": ["backspace"]}),
    ]:
        yield name, {"op": "act", "action": {**action, "observation_id": before}}
    yield "scroll", {"op": "command", "command": "Find and open the random channel"}
    yield "after", look
    observed = (results["after"].details or {})["observation_id"]
    for name, x, y in [("miss", 95, 563), ("retry", 92, 510)]:
        yield name, {
            "op": "act",
            "return_screenshot": True,
            "action": {"kind": "click", "observation_id": observed, "x": x, "y": y},
        }
        observed = (results[name].details or {}).get("post_observation_id") or observed


@pytest.fixture
def host(isolated_env: Path, scenario: str) -> Iterator[_Desktop]:
    desktop = _Desktop(isolated_env, scenario)
    try:
        yield desktop
    finally:
        desktop.close()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "scenario", ["stable", "shifted", "late", "missing", "unknown", "duplicate", "stale", "stuck"]
)
async def test_navigation_sequence(
    host: _Desktop, monkeypatch: pytest.MonkeyPatch, scenario: str
) -> None:
    sdir = host.config_root / "sessions" / "nav000000001"
    sdir.mkdir(parents=True)
    results: dict[str, ToolResult] = {}
    proposals = _proposals(results)

    async def stream(request: Any, signal: Any = None) -> AsyncIterator[Any]:
        proposal = next(proposals, None)
        events = (
            s2._tool_call(proposal[0], "computer", {"app_id": APP_A, **proposal[1]})
            if proposal
            else s2._text("Finished.")
        )
        for event in events:
            yield event

    def record(event: Any) -> None:
        if isinstance(event, ToolExecutionEndEvent):
            results[event.tool_call_id] = event.result
            if event.tool_call_id == "query":
                host.draft = _CORRECTION  # physical input does not revoke the lease
            if event.tool_call_id == "after" and scenario == "shifted":
                host.rows[504], host.rows[537] = host.rows[537], host.rows[504]
            if event.tool_call_id == "miss" and scenario == "late":
                host.rows[504] = "random"

    def timeout_check() -> dict[str, Any]:
        host.next_observe_error = (504, "timeout", "Destination check timed out", {})
        return {"done": True, "actions": [], "destination": "random"}

    session = s2._computer_session(sdir, stream)
    session.subscribe(record)
    try:
        worker = session._ensure_computer_worker()
        scroll = {"kind": "scroll", "x": 0.1, "y": 0.7, "delta_x": 0, "delta_y": -4}
        step = {"done": False, "actions": [scroll], "destination": None}
        adapter, _, queue = _command_adapter(
            [step, step, timeout_check], config_dir=host.config_root
        )
        monkeypatch.setattr(worker, "_system1_adapter", adapter)
        monkeypatch.setattr("local_operator.analytics.record_tool_call", lambda *args: None)
        tool = build_computer_tool(None)
        assert tool is not None
        session.refresh_tools([tool])
        await session.prompt("Open #random" if scenario == "shifted" else _REQUEST)
        assert "retry" in results, {k: v.text for k, v in results.items()}
        assert host.scrolls == 2 and not queue, results["scroll"].text
        assert host.next_observe_error is None
        assert results["scroll"].is_error
        assert _err_details(results["scroll"])["stop_reason"] == "unverified_target"
        assert host.shortcuts == 1
        assert (host.edits, host.draft) == ([], _CORRECTION), (host.edits, host.draft, host.hits)
        assert all(results[k].is_error for k in ("shortcut", "query", "select", "delete"))

        # A successful receipt is not a successful selection. The first live
        # read after a click still shows #general; a second click is never needed.
        opens = scenario in {"stable", "shifted", "late"}
        expected = ["random"] if opens or scenario == "stuck" else []
        assert host.hits == expected, (results["miss"].text, results["retry"].text)
        assert host.active == ("random" if opens else "general")
        if opens:
            assert list(host.post.values())[:2] == ["general", "random"]
            success = results["retry" if scenario == "late" else "miss"]
            assert not success.is_error, success.text
        for result in (results["miss"], results["retry"]):
            if not result.is_error:
                assert host.post[(result.details or {})["observation_id"]] == "random"
    finally:
        await session.dispose()


@pytest.mark.asyncio
@pytest.mark.parametrize("scenario", ["human", "generated"])
async def test_steer_after_parent_settlement(
    host: _Desktop, monkeypatch: pytest.MonkeyPatch, scenario: str
) -> None:
    host.rows[504] = "random"
    host.draft = _CORRECTION
    sdir = host.config_root / "sessions" / "nav000000002"
    sdir.mkdir(parents=True)
    ready = asyncio.get_running_loop().create_future()
    hold = asyncio.Event()

    async def runner(record: Any, tool: Any) -> str:
        ready.set_result((record, tool))
        await hold.wait()
        return "done"

    start = {"op": "worker_start", "app_id": APP_A, "goal": "Select the item", "max_steps": 15}
    stream = s2._scripted_stream([s2._tool_call("start", "computer", start), s2._text("Done.")])
    session = s2._computer_session(sdir, stream)
    controller = session._ensure_computer_worker()
    monkeypatch.setattr(controller, "_runner_factory", runner)
    monkeypatch.setattr("local_operator.analytics.record_tool_call", lambda *args: None)
    tool = build_computer_tool(None)
    assert tool is not None
    session.refresh_tools([tool])
    try:
        await session.prompt(_REQUEST, on_screen=True)
        record, worker_tool = await asyncio.wait_for(ready, 5)
        assert session.active_ledger is None

        async def run(name: str, **params: Any) -> ToolResult:
            return await worker_tool.execute(name, dict(app_id=APP_A, **params), None, None, None)

        assert not (await run("lease", op="lease_acquire", lease_mode="input")).is_error
        instruction = "Go to the design channel"
        if scenario == "human":
            session.steer(instruction, on_screen=True)
            await asyncio.gather(*session._bg_tasks)
        else:
            await controller.steer(record.worker_id, command="instruct", instruction=instruction)
        stale = await run("old", op="observe", mode="ax")
        assert stale.details and stale.details["code"] == "stale_observation"
        assert not (await run("fresh", op="observe", mode="ax")).is_error
        for action in [{"kind": "type", "text": "random"}, {"kind": "key", "keys": ["backspace"]}]:
            assert (await run(action["kind"], op="act", action=action)).is_error
        selected = await run("row", op="act", action={"kind": "click", "x": 95, "y": 537})
        assert not selected.is_error, selected.text
        assert host.hits == ["design" if scenario == "human" else "random"]
        assert host.active == host.hits[0] and not host.edits and host.draft == _CORRECTION
    finally:
        hold.set()
        await session.dispose()
