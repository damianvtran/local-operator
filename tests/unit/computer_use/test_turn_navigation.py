"""Scripted desktop, real Computer tool, policy, client and host transport."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from local_operator.computer_use.dual_process import TurnActionLedger
from tests.computer_use.conftest import make_tiny_png_b64
from tests.unit.computer_use.test_command_op import (
    APP_A,
    _command_env,
    _install_list_window,
    _sparse_window_tree,
)


def _turn(monkeypatch: pytest.MonkeyPatch, controller: Any, text: str) -> Any:
    ledger = TurnActionLedger(turn_id="ct-nav", generation=1, utterance=text)
    parent = SimpleNamespace(active_ledger=ledger)
    monkeypatch.setattr(controller, "_parent_session", lambda: parent)
    return parent


def _wire(host: Any) -> list[dict[str, Any]]:
    result = []
    for req in host.requests:
        params = req["envelope"]["params"]
        if req["path"] == "/act":
            result.append(params["action"])
        elif req["path"] == "/batch":
            result.extend(params["actions"])
    return result


@pytest.mark.asyncio
@pytest.mark.parametrize("op", ["act", "batch", "command"])
async def test_failed_picker_never_edits_or_cleans_up_a_draft(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, op: str
) -> None:
    actions = [
        {"kind": "key", "keys": ["meta", "k"]},
        {"kind": "type", "text": "harbor"},
        {"kind": "key", "keys": ["meta", "a"]},
        {"kind": "key", "keys": ["backspace"]},
    ]
    replies = [{"actions": actions[:2], "destination": None, "done": True}]
    async with _command_env(tmp_path, monkeypatch, replies=replies) as env:
        host, controller, tool, ctx, _, _ = env
        _turn(monkeypatch, controller, "Go to the harbor channel")
        _install_list_window(monkeypatch, host, composer=True)
        observed = await tool.execute(
            "look", {"op": "observe", "app_id": APP_A, "mode": "ax"}, None, None, ctx
        )
        assert not observed.is_error, observed.text
        bound = [dict(a, observation_id="obs-1") for a in actions]
        proposals = {
            "act": [{"action": a} for a in bound],
            "batch": [{"actions": bound}],
            "command": [{"command": "Use the open picker to enter the query"}],
        }[op]
        results = [
            await tool.execute(str(i), {"op": op, "app_id": APP_A, **params}, None, None, ctx)
            for i, params in enumerate(proposals)
        ]
        assert not _wire(host), _wire(host)
        assert all(r.is_error for r in results), [r.text for r in results]


@pytest.mark.asyncio
async def test_expired_lease_after_partial_batch_never_replays(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async with _command_env(tmp_path, monkeypatch) as (host, _, tool, ctx, _, _):
        dispatch = host._dispatch
        executions = []

        def serve(path: str, env: dict[str, Any]) -> tuple[int, dict[str, Any]]:
            if path == "/batch":
                executions.append(env["params"]["actions"][0]["text"])
                return host._err(
                    409,
                    env["request_id"],
                    "lease_expired",
                    "expired mid-batch",
                    details={"completed": 1, "failed_index": 1, "remaining": 1},
                )
            return dispatch(path, env)

        monkeypatch.setattr(host, "_dispatch", serve)
        result = await tool.execute(
            "batch",
            {
                "op": "batch",
                "app_id": APP_A,
                "actions": [
                    {"kind": "type", "text": "draft"},
                    {"kind": "key", "keys": ["enter"]},
                ],
            },
            None,
            None,
            ctx,
        )
        assert executions == ["draft"]
        assert result.is_error and result.details and result.details["details"]["completed"] == 1


@pytest.mark.asyncio
async def test_registering_speech_frame_again_keeps_newest_keyboard_binding(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async with _command_env(tmp_path, monkeypatch) as (host, controller, tool, ctx, _, _):
        for _ in range(2):
            result = await tool.execute(
                "look", {"op": "observe", "app_id": APP_A, "mode": "ax"}, None, None, ctx
            )
            assert not result.is_error
        warm = SimpleNamespace(
            observation_id="obs-1", observation_dict=controller.get_cached_observation("obs-1")
        )
        controller.register_warm_observation(warm)
        result = await tool.execute(
            "draft",
            {"op": "act", "app_id": APP_A, "action": {"kind": "type", "text": "draft"}},
            None,
            None,
            ctx,
        )
        assert not result.is_error
        assert _wire(host)[0]["observation_id"] == "obs-2"


@pytest.mark.asyncio
@pytest.mark.parametrize("op", ["act", "batch", "command"])
@pytest.mark.parametrize(
    "state", ["delayed", "stuck", "offscreen", "drift", "lagging_ax", "focus_loss", "superseded"]
)
async def test_exact_selection_ignores_display_guess_and_waits_for_title(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, op: str, state: str
) -> None:
    plan = {"done": True, "actions": [{"kind": "click", "x": 95 / 1023, "y": 563 / 661}]}
    async with _command_env(tmp_path, monkeypatch, replies=[plan]) as env:
        host, controller, tool, ctx, _, _ = env
        parent = _turn(
            monkeypatch, controller, "Go to the harbor channel" if op != "batch" else "Open #harbor"
        )
        dispatch = host._dispatch
        png = make_tiny_png_b64(1024, 662)
        labels = {
            422: "museum" if state == "offscreen" else "lobby",
            504: "harbor",
            521: "harbor-east",
            537: "plaza",
            554: "shops",
            571: "north",
        }
        hits: list[str] = []
        post_reads = 0
        ocr_reads = 0

        def serve(path: str, env: dict[str, Any]) -> tuple[int, dict[str, Any]]:
            nonlocal post_reads, ocr_reads
            status, body = dispatch(path, env)
            if status != 200:
                return status, body
            params = env["params"]
            if path == "/status" and ocr_reads:
                if state == "focus_loss":
                    body["result"]["frontmost_app_id"] = "com.example.Other"
                if state == "superseded":
                    parent.active_ledger = TurnActionLedger(
                        turn_id="ct-new", generation=2, utterance="Stop"
                    )
            if path in {"/batch", "/act"}:
                for a in params.get("actions", [params.get("action")]):
                    if a["kind"] == "click":
                        y = a["v"] * 662 if "v" in a else a["y"]
                        hits.append(
                            next((name for cy, name in labels.items() if abs(y - cy) <= 8), "miss")
                        )
                    else:
                        hits.append("north")  # stale AX ref now activates a different row
            if path == "/observe":
                obs = body["result"]
                mode = params["mode"]
                if hits:
                    post_reads += 1
                current = hits[-1] if hits and state != "stuck" and post_reads > 2 else "lobby"
                obs["tree"] = None
                if mode != "screenshot":
                    obs["window_title"] = f"{current} (Channel) - Island"
                if mode == "ax":
                    tree = _sparse_window_tree()
                    if state == "lagging_ax":
                        tree["nodes"].extend(
                            [
                                {"ref": "e40", "role": "AXList", "parent": "e1"},
                                *[
                                    {
                                        "ref": ref,
                                        "role": "AXRow",
                                        "name": name,
                                        "parent": "e40",
                                        "actions": ["AXPress"],
                                        "bounds": {"x": 120, "y": y, "width": 100, "height": 20},
                                    }
                                    for ref, name, y in [
                                        ("e41", "#lobby", 700),
                                        ("e42", "#harbor", 950),
                                    ]
                                ],
                            ]
                        )
                    obs["tree"] = tree
                if mode in {"screenshot", "window_screenshot"}:
                    frame = obs["frame"]
                    frame["data_b64"] = png
                    geom = frame["geometry"]
                    geom["native"].update(width=3456, height=2234)
                    geom["model_visible"].update(width=1024, height=662)
                    geom["capture_bounds"] = {"x": 0, "y": 0, "width": 1728, "height": 1117}
                    if params.get("include_ocr"):
                        ocr_reads += 1
                        if state == "drift":
                            obs["target"]["window_id"] = "sibling"
                        obs["ocr_blocks"] = [
                            {
                                "text": f"#{label}",
                                "confidence": 0.98,
                                "bounds": {"x": 60, "y": cy - 5, "width": 70, "height": 10},
                                "normalized_bounds": {
                                    "x": 60 / 1024,
                                    "y": (cy - 5) / 662,
                                    "width": 70 / 1024,
                                    "height": 10 / 662,
                                },
                            }
                            for cy, label in labels.items()
                        ]
            return status, body

        monkeypatch.setattr(host, "_dispatch", serve)
        look = await tool.execute(
            "display", {"op": "observe", "mode": "screenshot"}, None, None, ctx
        )
        assert not look.is_error, look.text
        click = {
            "kind": "click",
            "x": 95,
            "y": 563,
            "observation_id": "obs-1",
            "frame_id": "frame-1",
        }
        params = {
            "act": {"action": click},
            "batch": {"actions": [click]},
            "command": {"command": "Click the requested row"},
        }[op]
        result = await tool.execute(
            "select", {"op": op, "app_id": APP_A, **params}, None, None, ctx
        )
        if state in {"drift", "focus_loss", "superseded"}:
            assert not hits and result.is_error
            return
        assert hits == ["harbor"], (result.text, _wire(host))
        assert result.is_error == (state == "stuck"), result.text
        assert ocr_reads == 1 and post_reads >= 3
        actual = _wire(host)[0]
        assert actual["observation_id"] != "obs-1" and actual["frame_id"] != "frame-1"
        assert actual["y"] == pytest.approx(504, abs=1)
        if op != "command":
            await tool.execute(
                "stale",
                {"op": "act", "app_id": APP_A, "action": dict(click, x=92, y=510)},
                None,
                None,
                ctx,
            )
            assert hits == ["harbor"]


@pytest.mark.asyncio
@pytest.mark.parametrize("op", ["act", "batch", "command"])
async def test_selection_after_reveal_uses_one_current_window_and_never_types(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, op: str
) -> None:
    scroll = {"kind": "scroll", "delta_x": 0, "delta_y": -4, "x": 0.1, "y": 0.5}
    picker = {"kind": "key", "keys": ["meta", "k"]}
    replies = [
        {"done": False, "actions": [scroll]},
        {"done": False, "actions": [scroll]},
        {"done": True, "actions": [picker]},
    ]
    async with _command_env(tmp_path, monkeypatch, replies=replies) as env:
        host, controller, tool, ctx, calls, _ = env
        _turn(monkeypatch, controller, "Open the coastal album")
        hits = _install_list_window(
            monkeypatch,
            host,
            labels=("inland", "coastal", "coastal-road"),
            start_title="inland (Album) - Photos",
            post_title="coastal (Album) - Photos",
        )
        dispatch = host._dispatch
        reads = []
        position = 0

        def serve(path: str, env: dict[str, Any]) -> tuple[int, dict[str, Any]]:
            nonlocal position
            status, body = dispatch(path, env)
            params = env["params"]
            if path in {"/act", "/batch"}:
                position += sum(
                    a["kind"] == "scroll" for a in params.get("actions", [params.get("action")])
                )
            if path == "/observe" and status == 200:
                if params["mode"] == "ax":
                    body["result"]["tree"] = _sparse_window_tree()
                if params.get("include_ocr"):
                    reads.append(position)
                    if position != 2:
                        body["result"]["ocr_blocks"] = []
            return status, body

        monkeypatch.setattr(host, "_dispatch", serve)

        async def run(operation: str, **kwargs: Any) -> Any:
            return await tool.execute(
                operation, {"op": operation, "app_id": APP_A, **kwargs}, None, None, ctx
            )

        if op == "command":
            selected = await run(op, command="Reveal and select the requested row")
        else:
            assert not (await run("observe", mode="ax")).is_error
            for _ in range(2):
                assert not (await run("act", action=dict(scroll, x=150, y=480))).is_error
            selected = await run(
                op,
                **(
                    {"action": picker}
                    if op == "act"
                    else {
                        "actions": [
                            picker,
                            {"kind": "type", "text": "coastal"},
                            {"kind": "key", "keys": ["enter"]},
                        ]
                    }
                ),
                return_screenshot=True,
            )
        assert not selected.is_error, selected.text
        assert hits == ["coastal"] and reads == [2]
        assert [a["kind"] for a in _wire(host)] == ["scroll", "scroll", "click"]
        assert len(calls) == (3 if op == "command" else 0)
        if op != "command":
            assert (
                selected.details["frame_id"] and selected.details["verified_by"] == "window_title"
            )


@pytest.mark.asyncio
async def test_fresh_turn_allows_intentional_edit_and_no_unrelated_replay(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async with _command_env(tmp_path, monkeypatch) as (host, controller, tool, ctx, _, _):
        parent = _turn(monkeypatch, controller, "Go to the harbor channel")
        _install_list_window(monkeypatch, host, composer=True)
        for verb in ({"kind": "paste_text", "text": "harbor"}, {"kind": "key", "keys": ["enter"]}):
            result = await tool.execute(
                "reject", {"op": "act", "app_id": APP_A, "action": verb}, None, None, ctx
            )
            assert result.is_error
        parent.active_ledger = TurnActionLedger(
            turn_id="ct-edit", generation=2, utterance="Type #harbor"
        )
        result = await tool.execute(
            "edit",
            {"op": "act", "app_id": APP_A, "action": {"kind": "type", "text": "#harbor"}},
            None,
            None,
            ctx,
        )
        assert not result.is_error, result.text
        assert [a["text"] for a in _wire(host)] == ["#harbor"]


@pytest.mark.asyncio
@pytest.mark.parametrize("op", ["act", "batch", "command"])
async def test_focus_before_literal_edit_never_selects_the_payload(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, op: str
) -> None:
    focus = {"kind": "click", "x": 500, "y": 480}
    edit = {"kind": "type", "text": "#harbor"}
    replies = [
        {"done": False, "actions": [dict(focus, x=0.5, y=0.8)], "destination": None},
        {"done": True, "actions": [edit], "destination": None},
    ]
    async with _command_env(tmp_path, monkeypatch, replies=replies) as env:
        host, controller, tool, ctx, _, _ = env
        _turn(monkeypatch, controller, "Type #harbor in the current draft")
        _install_list_window(monkeypatch, host, labels=("#general-news", "#harbor", "#other"))
        proposals = {
            "act": [{"action": focus}, {"action": edit}],
            "batch": [{"actions": [focus, edit]}],
            "command": [{"command": "Focus the composer and type the literal text"}],
        }[op]
        for i, params in enumerate(proposals):
            result = await tool.execute(
                str(i), dict(op=op, app_id=APP_A, **params), None, None, ctx
            )
            assert not result.is_error, result.text
        click, write = _wire(host)
        assert click["kind"] == "click" and click["x"] >= 490
        assert write["kind"] == "type" and write["text"] == "#harbor"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "op", ["act", "batch", "command", "suffix", "untyped", "key", "paraphrase", "unknown"]
)
async def test_complete_label_from_titleless_observation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, op: str
) -> None:
    plan = {"done": True, "actions": [{"kind": "click", "x": 0.1, "y": 0.8}]}
    if op in {"suffix", "untyped"}:
        plan["destination"] = "york"
    async with _command_env(tmp_path, monkeypatch, replies=[plan]) as env:
        host, controller, tool, ctx, _, _ = env
        request = {
            "paraphrase": "Take me to the New York album",
            "untyped": "Open New York",
        }.get(op, "Open the New York album")
        _turn(monkeypatch, controller, request)
        hits = _install_list_window(
            monkeypatch,
            host,
            labels=("inland", "york", "new york"),
            start_title="inland (Album) - Photos",
            post_title="New York (Album) - Photos",
        )
        dispatch = host._dispatch

        def serve(path: str, env: dict[str, Any]) -> tuple[int, dict[str, Any]]:
            status, body = dispatch(path, env)
            if path == "/observe" and status == 200:
                mode = env["params"]["mode"]
                if mode == "ax":
                    body["result"]["tree"] = _sparse_window_tree()
                if mode == "screenshot":
                    # Match the model-visible geometry, not the default tiny
                    # transport placeholder (which would resize the frame).
                    body["result"]["frame"]["data_b64"] = make_tiny_png_b64(800, 500)
                if mode == "screenshot" or op == "unknown":
                    body["result"]["window_title"] = None
            return status, body

        monkeypatch.setattr(host, "_dispatch", serve)

        async def run(operation: str, **params: Any) -> Any:
            return await tool.execute(
                operation, dict(op=operation, app_id=APP_A, **params), None, None, ctx
            )

        if op in {"key", "paraphrase"}:
            for action in [
                {"kind": "key", "keys": ["meta", "f"]},
                {"kind": "type", "text": "new york"},
                {"kind": "key", "keys": ["backspace"]},
            ]:
                assert (await run("act", action=action)).is_error
            assert not _wire(host)
            return
        if op in {"command", "suffix", "untyped"}:
            result = await run("command", command="Open the album")
        else:
            display = await run("observe", mode="screenshot")
            assert not display.is_error
            click = dict(
                kind="click", x=95, y=484, observation_id=display.details["observation_id"]
            )
            result = (
                await run("batch", actions=[click])
                if op == "batch"
                else await run("act", action=click)
            )
        if op in {"unknown", "suffix", "untyped"}:
            assert result.is_error and not _wire(host)
            assert result.details["details"]["stop_reason"] == "unverified_target"
        else:
            assert not result.is_error and hits == ["new york"], (result.text, _wire(host))


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "request_text,payload,route,expected",
    [
        ("In #harbor, type hello", "hello", "act", None),
        ("In #harbor, type hello", "hello", "batch", None),
        ("Type hello in #harbor", "hello", "observed", None),
        ("In #harbor, type hello", "hello", "unverified_command", None),
        ("In #harbor, type hello", "hello", "missing", None),
        ("In #harbor or #plaza, type hello", "hello", "select", None),
        ("In #harbor, type hello in #plaza", "hello", "act", None),
        ("In #harbor, type hello", "hello", "drift", None),
        ("In the harbor channel, type #plaza", "#plaza", "select", "harbor"),
        ("Type #plaza in #harbor", "#plaza", "select", "harbor"),
        ("In #harbor, type #harbor", "#harbor", "command", "harbor"),
        ('Type "meet in #plaza" in #harbor', "meet in #plaza", "mixed", "harbor"),
        ("Type hello in the New York album", "hello", "select", "new york"),
        ('Type "meet in #harbor"', "meet in #harbor", "act", "lobby"),
    ],
)
async def test_scoped_literal_requires_live_location(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    request_text: str,
    payload: str,
    route: str,
    expected: str | None,
) -> None:
    edit = {"kind": "type", "text": payload}
    replies = [{"done": True, "actions": [edit], "destination": None}]
    if route == "command":
        replies.insert(0, {"done": False, "actions": [{"kind": "click", "x": 0.1, "y": 0.8}]})
    async with _command_env(tmp_path, monkeypatch, replies=replies) as env:
        host, controller, tool, ctx, _, _ = env
        _turn(monkeypatch, controller, request_text)
        category = "Album" if "album" in request_text else "Channel"
        target = "new york" if category == "Album" else "harbor"
        hits = _install_list_window(
            monkeypatch,
            host,
            labels=("lobby", "york" if route == "missing" else target, "plaza"),
            start_title=f"lobby ({category}) - Workspace",
            post_title=f"{target} ({category}) - Workspace",
        )
        dispatch = host._dispatch
        active = "lobby"
        writes: list[tuple[str, str]] = []

        def serve(path: str, env: dict[str, Any]) -> tuple[int, dict[str, Any]]:
            nonlocal active
            status, body = dispatch(path, env)
            params = env["params"]
            if path == "/observe" and status == 200:
                if params["mode"] == "ax":
                    body["result"]["tree"] = _sparse_window_tree()
                if hits:
                    active = hits[-1] if route != "drift" or active == "lobby" else "plaza"
                    body["result"]["window_title"] = f"{active} ({category}) - Workspace"
            if path in {"/act", "/batch"} and status == 200:
                for action in params.get("actions", [params.get("action")]):
                    if action["kind"] == "type":
                        writes.append((active, action["text"]))
            return status, body

        monkeypatch.setattr(host, "_dispatch", serve)

        async def run(op: str, **params: Any) -> Any:
            return await tool.execute(op, dict(op=op, app_id=APP_A, **params), None, None, ctx)

        if route == "observed":
            assert not (await run("observe", mode="ax")).is_error
        if route in {"select", "drift", "missing", "mixed"}:
            selected = await run("act", action={"kind": "key", "keys": ["meta", "k"]})
            if expected or route == "drift":
                assert not selected.is_error and hits == [target], selected.text
            else:
                assert selected.is_error and not hits
        if route in {"command", "unverified_command", "mixed"}:
            result = await run("command", command="Type the requested text")
        elif route == "batch":
            result = await run("batch", actions=[edit])
        else:
            result = await run("act", action=edit)
        assert writes == ([(expected, payload)] if expected else []), result.text
        assert result.is_error == (expected is None), result.text


@pytest.mark.asyncio
@pytest.mark.parametrize("op", ["act", "batch", "command"])
@pytest.mark.parametrize(
    "state",
    [
        "retitled",
        "before",
        "after",
        "ambiguous",
        "no_root",
        "lost_focus",
        "scope",
        "unnamed",
        "stale_roster",
        "edit",
        "switch_before_edit",
    ],
)
async def test_app_only_title_change_requires_continuous_physical_focus(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, op: str, state: str
) -> None:
    # Native AXControl retires the root ref when the same window changes
    # title. A sibling can display *the same title*, even on the same PID.
    planned = False

    def plan() -> dict[str, Any]:
        nonlocal planned
        planned = True
        return {"done": True, "actions": [{"kind": "click", "x": 0.085, "y": 0.7963}]}

    async with _command_env(tmp_path, monkeypatch, replies=[plan]) as env:
        host, controller, tool, ctx, _, _ = env
        editing = state in {"edit", "switch_before_edit"}
        request = "In #general, type hello" if editing else "Go to the general channel"
        _turn(monkeypatch, controller, request)
        initial = "lobby (Channel) - Island"
        final = "general (Channel) - " + ("Other" if state == "scope" else "Island")
        hits = _install_list_window(
            monkeypatch,
            host,
            labels=("#lobby", "#general", "#general-news"),
            start_title=initial,
            post_title=final,
        )
        dispatch = host._dispatch
        roster: list[str] = []
        ocr_seen = False
        selected = False

        def serve(path: str, env: dict[str, Any]) -> tuple[int, dict[str, Any]]:
            nonlocal ocr_seen
            status, body = dispatch(path, env)
            if status != 200:
                return status, body
            params, result = env["params"], body["result"]
            title = final if hits else initial
            if path == "/observe":
                assert not result["target"].get("window_id")
                ocr_seen |= bool(params.get("include_ocr"))
                if params["mode"] == "ax":
                    result["tree"] = {
                        "kind": "full",
                        "nodes": [
                            {
                                "ref": "e9" if hits else "e1",
                                "role": "AXApplication" if state == "no_root" else "AXWindow",
                                "name": None if state == "unnamed" else title,
                            }
                        ],
                    }
            if path == "/apps":
                switched = (
                    (state == "before" and (planned or ocr_seen))
                    or (state == "after" and hits)
                    or (state == "switch_before_edit" and selected)
                )
                wid = "sibling" if switched else "original"
                roster.append(wid)
                reported = initial if state == "stale_roster" else title
                windows = [dict(window_id=wid, title=reported, focused=True, onscreen=True)]
                if state == "ambiguous":
                    windows.append(
                        dict(window_id="other", title=title, focused=False, onscreen=True)
                    )
                result.update(
                    focused_window_id=wid,
                    apps=[
                        dict(
                            app_id=APP_A,
                            pid=42,
                            frontmost=not (state == "lost_focus" and hits),
                            windows=windows,
                        )
                    ],
                )
            return status, body

        monkeypatch.setattr(host, "_dispatch", serve)
        click = {"kind": "click", "x": 87, "y": 468}
        params = {
            "act": {"action": click},
            "batch": {"actions": [click]},
            "command": {"command": "Open the requested channel"},
        }[op]
        result = await tool.execute("row", dict(op=op, app_id=APP_A, **params), None, None, ctx)
        assert result.is_error == (state != "retitled" and not editing), (result.text, roster)
        expected = [] if state in {"before", "ambiguous", "no_root"} else ["#general"]
        assert hits == expected and len(_wire(host)) == len(hits), (result.text, roster, hits)
        if state == "retitled":
            assert roster == ["original"] * 3
        if state == "unnamed":
            assert not roster
        if editing:
            selected = True
            edit = dict(op="act", app_id=APP_A, action={"kind": "type", "text": "hello"})
            result = await tool.execute("edit", edit, None, None, ctx)
            assert result.is_error == (state == "switch_before_edit"), (result.text, roster)
            writes = [a["text"] for a in _wire(host) if a["kind"] == "type"]
            assert writes == (["hello"] if state == "edit" else [])


@pytest.mark.asyncio
@pytest.mark.parametrize("state", ["verified", "visible", "continuation"])
async def test_verified_turn_rechecks_instead_of_scrolling_past_selection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, state: str
) -> None:
    scroll = {"kind": "scroll", "delta_x": 0, "delta_y": -4, "x": 0.1, "y": 0.5}
    replies = [{"done": False, "actions": [scroll]}] * 2 + [{"done": True, "actions": []}]
    request = "Go to the harbor channel"
    if state == "continuation":
        request += ", then type hello"
        replies = [
            {"done": False, "actions": [{"kind": "click", "x": 0.1, "y": 0.8}]},
            {"done": True, "actions": [{"kind": "type", "text": "hello"}], "destination": None},
        ]
    async with _command_env(tmp_path, monkeypatch, replies=replies) as env:
        host, controller, tool, ctx, calls, _ = env
        _turn(monkeypatch, controller, request)
        hits = _install_list_window(
            monkeypatch,
            host,
            labels=("#lobby", "#harbor", "#harbor-east"),
            start_title="lobby (Channel) - Island",
            post_title="harbor (Channel) - Island",
        )
        dispatch = host._dispatch

        def serve(path: str, env: dict[str, Any]) -> tuple[int, dict[str, Any]]:
            status, body = dispatch(path, env)
            if path == "/observe" and env["params"]["mode"] == "ax" and status == 200:
                tree = _sparse_window_tree()
                if state != "verified":
                    tree["nodes"].append({"ref": "e4", "role": "AXList", "parent": "e1"})
                    for i, label in enumerate(("#lobby", "#harbor")):
                        tree["nodes"].append(
                            {
                                "ref": f"e{5+i}",
                                "parent": "e4",
                                "role": "AXRow",
                                "name": label,
                                "actions": ["AXPress"],
                                "bounds": {"x": 95, "y": 812 + 27 * i, "width": 135, "height": 20},
                            }
                        )
                body["result"]["tree"] = tree
            return status, body

        monkeypatch.setattr(host, "_dispatch", serve)
        if state == "verified":
            shortcut = await tool.execute(
                "shortcut",
                {"op": "act", "app_id": APP_A, "action": {"kind": "key", "keys": ["meta", "k"]}},
                None,
                None,
                ctx,
            )
            assert not shortcut.is_error and hits == ["#harbor"], shortcut.text
        repeated = await tool.execute(
            "replan",
            {"op": "command", "app_id": APP_A, "command": "Find and open the harbor channel"},
            None,
            None,
            ctx,
        )
        assert not repeated.is_error and repeated.details, repeated.text
        assert repeated.details["steps"][0]["verified_by"] == "window_title"
        assert hits == ["#harbor"]
        if state == "continuation":
            assert len(calls) == 2 and _wire(host)[-1]["text"] == "hello"
        else:
            assert [a["kind"] for a in _wire(host)] == ["click"]
            assert not calls
