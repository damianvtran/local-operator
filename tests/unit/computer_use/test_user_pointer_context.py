"""User-pointer context (design §4.14): wire models, tool surface, reflex prompt.

The macOS companion returns an additive ``user_pointer`` on ``/status`` and
``/observe`` and accepts ``observe.pointer_history_s`` to return the bounded
passive ``pointer_trail``. These tests pin the Python consumption: backwards-
compatible parsing, the ``user_pointer`` capability gate, ``status``/``observe``
text, the shared compact summaries, and the reflex prompt/context.
"""

from __future__ import annotations

import json
import os
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from local_operator.computer_use import state as state_store
from local_operator.computer_use.backend import (
    USER_POINTER_CAPABILITY,
    ComputerHostClient,
    ComputerHostUnreachable,
    requests_pointer_history,
)
from local_operator.computer_use.dual_process import (
    REFLEX_POINTER_HISTORY_S,
    DesktopContextCache,
    FrontmostContextSnapshot,
    build_reflex_user_prompt,
)
from local_operator.computer_use.pointer_context import (
    MAX_TRAIL_SUMMARY_POINTS,
    POINTER_TRAIL_WINDOW_MS,
    REFLEX_TRAIL_SUMMARY_POINTS,
    clip_pointer_trail,
    coerce_user_pointer,
    format_user_pointer,
    shift_pointer_trail,
    summarize_pointer_trail,
)
from local_operator.computer_use.protocol import (
    HostStatusResult,
    Observation,
    ObserveParams,
    PointerTrail,
    UserPointer,
)
from local_operator.computer_use.tool import build_computer_tool
from local_operator.computer_use.worker import ComputerUseWorkerController
from local_operator.harness.types import ToolContext
from tests.computer_use.conftest import MockComputerHostServer

APP = "com.example.Notes"

_USER_POINTER: dict[str, Any] = {
    "x": 412.0,
    "y": 233.0,
    "display_id": "main",
    "element": {"app_id": APP, "role": "AXButton", "name": "Save"},
}


def _trail(n: int = 100, *, span_s: float = 5.0) -> dict[str, Any]:
    """Oldest -> newest waypoints; ages run from ``span_s`` (oldest) down to 0."""
    points = [
        {"x": 100 + index, "y": 200 + (index % 7), "t_ms": int(span_s * 1000) - index * 50}
        for index in range(n)
    ]
    return {
        "span_s": span_s,
        "points": points,
        "clicks": [{"x": 150.0, "y": 204.0, "t_ms": 1200}],
        "bbox": {"x": 100.0, "y": 200.0, "width": float(n - 1), "height": 6.0},
        "dwells": [{"x": 150.0, "y": 204.0, "start_ms": 1900, "end_ms": 1300, "duration_ms": 600}],
    }


# ---------------------------------------------------------------------------
# Protocol parsing (backwards compatible)
# ---------------------------------------------------------------------------


def _minimal_observation_payload() -> dict[str, Any]:
    return {
        "observation_id": "obs-1",
        "target": {"app_id": APP},
        "mode": "ax",
        "tree": {"kind": "full", "nodes": [], "removed": [], "truncated": False},
    }


def test_observation_parses_without_pointer_fields() -> None:
    """Older companions omit user_pointer/pointer_trail: parsing must still succeed."""
    obs = Observation.model_validate(_minimal_observation_payload())
    assert obs.user_pointer is None
    assert obs.pointer_trail is None


def test_observation_parses_pointer_context_and_trail() -> None:
    payload = _minimal_observation_payload()
    payload["user_pointer"] = _USER_POINTER
    payload["pointer_trail"] = _trail(3)
    obs = Observation.model_validate(payload)
    assert obs.user_pointer is not None and obs.user_pointer.x == 412.0
    assert obs.user_pointer.element is not None
    assert obs.user_pointer.element.app_id == APP
    assert obs.user_pointer.element.role == "AXButton"
    assert obs.pointer_trail is not None
    assert len(obs.pointer_trail.points) == 3
    assert obs.pointer_trail.bbox is not None and obs.pointer_trail.bbox.width == 2.0
    assert obs.pointer_trail.dwells[0].duration_ms == 600
    # dwells is optional on the wire (omitted when empty)
    no_dwells = _trail(1)
    no_dwells.pop("dwells")
    assert PointerTrail.model_validate(no_dwells).dwells == ()
    # element / display_id are explicit nulls when unknown
    bare = UserPointer.model_validate({"x": 1.5, "y": 2.5, "display_id": None, "element": None})
    assert bare.element is None and bare.display_id is None


def test_status_result_parses_without_and_with_user_pointer() -> None:
    base = {
        "platform": "darwin",
        "arch": "arm64",
        "app_version": "0.1.0-test",
        "capabilities": ["ax"],
        "permissions": {
            "accessibility": "granted",
            "screen_recording": "granted",
            "microphone": "granted",
            "input": "granted",
        },
    }
    legacy = HostStatusResult.model_validate(base)
    assert legacy.user_pointer is None
    current = HostStatusResult.model_validate({**base, "user_pointer": _USER_POINTER})
    assert current.user_pointer is not None
    assert (current.user_pointer.x, current.user_pointer.y) == (412.0, 233.0)
    assert current.user_pointer.display_id == "main"


def test_observe_params_pointer_history_bounds() -> None:
    base = {"mode": "ax", "target": {"app_id": APP}}
    assert ObserveParams.model_validate(base).pointer_history_s is None
    assert ObserveParams.model_validate({**base, "pointer_history_s": 0}).pointer_history_s == 0
    assert ObserveParams.model_validate({**base, "pointer_history_s": 30}).pointer_history_s == 30.0
    for bad in (-0.1, 30.5, 100):
        with pytest.raises(Exception):
            ObserveParams.model_validate({**base, "pointer_history_s": bad})


# ---------------------------------------------------------------------------
# Shared summaries
# ---------------------------------------------------------------------------


def test_pointer_summaries_downsample_clip_shift_and_coerce() -> None:
    trail = PointerTrail.model_validate(_trail(100, span_s=12.0))
    summary = summarize_pointer_trail(trail)
    assert summary["point_count"] == 100
    assert len(summary["waypoints"]) == MAX_TRAIL_SUMMARY_POINTS
    # Oldest -> newest preserved: down-sampling keeps both ends.
    assert summary["waypoints"][0] == summary["first"]
    assert summary["waypoints"][-1] == summary["last"]
    assert summary["bbox"] == {"x": 100, "y": 200, "width": 99, "height": 6}
    assert summary["click_count"] == 1 and summary["dwell_count"] == 1

    # 10 s window: the oldest samples (age > 10_000 ms) drop out and bbox recomputes.
    clipped = clip_pointer_trail(trail, max_age_ms=POINTER_TRAIL_WINDOW_MS)
    assert len(clipped.points) < len(trail.points)
    assert all(point.t_ms <= POINTER_TRAIL_WINDOW_MS for point in clipped.points)
    assert clipped.bbox is not None and clipped.bbox.x > trail.bbox.x  # type: ignore[union-attr]
    windowed = summarize_pointer_trail(trail, max_age_ms=POINTER_TRAIL_WINDOW_MS)
    assert windowed["point_count"] == len(clipped.points)
    assert len(windowed["waypoints"]) <= MAX_TRAIL_SUMMARY_POINTS

    # Reflex view is tighter.
    reflex = summarize_pointer_trail(trail, max_points=REFLEX_TRAIL_SUMMARY_POINTS)
    assert len(reflex["waypoints"]) == REFLEX_TRAIL_SUMMARY_POINTS

    # Age re-basing: a trail captured earlier has every age grown by the elapsed ms.
    shifted = shift_pointer_trail(trail, 250)
    assert shifted.points[0].t_ms == trail.points[0].t_ms + 250
    assert shifted.clicks[0].t_ms == trail.clicks[0].t_ms + 250
    assert shifted.dwells[0].start_ms == trail.dwells[0].start_ms + 250
    assert shift_pointer_trail(trail, 0) is trail

    assert coerce_user_pointer(object()) is None
    assert coerce_user_pointer({"x": "nope"}) is None
    assert coerce_user_pointer(_USER_POINTER) is not None
    assert format_user_pointer(None) == "unavailable"
    assert (
        format_user_pointer(UserPointer.model_validate(_USER_POINTER))
        == '(412, 233) display=main element=com.example.Notes AXButton "Save"'
    )


def test_pointer_summary_caps_clicks_and_requests_gate_on_presence() -> None:
    # A rapid clicker cannot grow the summary: clicks are down-sampled like points.
    trail = _trail(10, span_s=5.0)
    trail["clicks"] = [{"x": 10.0 + i, "y": 20.0, "t_ms": 4000 - i} for i in range(100)]
    summary = summarize_pointer_trail(PointerTrail.model_validate(trail))
    assert summary["click_count"] == 100
    assert len(summary["clicks"]) == MAX_TRAIL_SUMMARY_POINTS
    assert summary["clicks"][0] == [10, 20, 4000]
    assert summary["clicks"][-1] == [109, 20, 3901]
    reflex = summarize_pointer_trail(
        PointerTrail.model_validate(trail), max_points=REFLEX_TRAIL_SUMMARY_POINTS
    )
    assert len(reflex["clicks"]) == REFLEX_TRAIL_SUMMARY_POINTS

    # The capability gate triggers on the parameter's presence, 0 included.
    assert requests_pointer_history("/observe", {"pointer_history_s": 0}) is True
    assert requests_pointer_history("/observe", {"pointer_history_s": 5.0}) is True
    assert requests_pointer_history("/observe", {"pointer_history_s": None}) is False
    assert requests_pointer_history("/observe", {}) is False
    assert requests_pointer_history("/act", {"pointer_history_s": 5}) is False


# ---------------------------------------------------------------------------
# Tool surface: status / observe
# ---------------------------------------------------------------------------


def _ctx(root: Path) -> ToolContext:
    return ToolContext(session_id="sess-pointer", memory_config_dir=str(root))


class _PointerHost(MockComputerHostServer):
    """Companion advertising ``user_pointer`` and returning it on /status."""

    def _dispatch(self, path: str, env: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        code, payload = super()._dispatch(path, env)
        if path == "/status" and code == 200:
            payload["result"]["user_pointer"] = dict(_USER_POINTER)
        return code, payload


class _LegacyPointerHost(MockComputerHostServer):
    """Companion predating the ``user_pointer`` capability."""

    @property
    def _caps(self) -> list[str]:
        return sorted(state_store.KNOWN_CAPABILITIES - {USER_POINTER_CAPABILITY})

    def publish_state(self) -> state_store.ComputerHostState:
        rec = state_store.ComputerHostState(
            instance_id=self.instance_id,
            pid=os.getpid(),
            port=self.port,
            session_key=self.session_key,
            platform="darwin",
            arch="arm64",
            app_version="0.80.14",
            capabilities=self._caps,
        )
        state_store.publish(rec, self.config_root)
        return rec

    def _dispatch(self, path: str, env: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        params = env.get("params") or {}
        if path == "/observe" and params.get("pointer_history_s"):
            # Old companions reject unknown params instead of ignoring them.
            return self._err(
                400, str(env.get("request_id", "req")), "invalid_request", "unknown param"
            )
        code, payload = super()._dispatch(path, env)
        if path == "/status" and code == 200:
            payload["result"]["capabilities"] = self._caps
        return code, payload


def _make_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, host_cls: type[Any]):
    root = tmp_path / "config"
    root.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(root))
    host = host_cls(root)
    controller = ComputerUseWorkerController(
        session_id="sess-pointer", config_dir=root, session_dir=tmp_path
    )
    tool = build_computer_tool(None, controller_override=controller)
    assert tool is not None
    return host, controller, tool, _ctx(root)


@pytest.fixture()
def mock_computer_host(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    root = tmp_path / "config"
    root.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(root))
    server = MockComputerHostServer(root)
    try:
        yield server
    finally:
        server.close()


@pytest.mark.asyncio
async def test_observe_pointer_history_passthrough_and_text_summary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    host, controller, tool, ctx = _make_env(tmp_path, monkeypatch, MockComputerHostServer)
    try:
        host.next_observe_overrides.append(
            {"user_pointer": dict(_USER_POINTER), "pointer_trail": _trail(100)}
        )
        result = await tool.execute(
            "tc-pointer-obs",
            {"op": "observe", "app_id": APP, "mode": "ax", "pointer_history_s": 5},
            None,
            None,
            ctx,
        )
        assert result.is_error is False, result.text
        sent = [r for r in host.requests if r["path"] == "/observe"]
        assert sent and sent[-1]["envelope"]["params"]["pointer_history_s"] == 5.0
        # Text the model reads: pointer line + compact trail summary.
        assert (
            'user_pointer: (412, 233) display=main element=com.example.Notes AXButton "Save"'
            in result.text
        )
        assert "[pointer_trail span=5s points=100 clicks=1 dwells=1 bbox=x=100 y=200 99x6]" in (
            result.text
        )
        assert "pointer_waypoints" in result.text
        waypoint_line = next(
            line for line in result.text.splitlines() if line.startswith("pointer_waypoints")
        )
        assert "showing 40 of 100" in waypoint_line
        assert "pointer_clicks (x,y,age_ms): 150,204,1200" in result.text
        assert "pointer_dwells (x,y,start_ms,end_ms,duration_ms): 150,204,1900,1300,600" in (
            result.text
        )
        # Raw data stays in structured details.
        assert result.details is not None
        assert result.details["user_pointer"]["element"]["name"] == "Save"
        assert len(result.details["pointer_trail"]["points"]) == 100
        assert result.details["pointer_trail"]["bbox"]["width"] == 99.0
    finally:
        await controller.dispose()
        host.close()


@pytest.mark.asyncio
async def test_observe_without_pointer_history_omits_param_and_trail(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    host, controller, tool, ctx = _make_env(tmp_path, monkeypatch, MockComputerHostServer)
    try:
        result = await tool.execute(
            "tc-pointer-obs-plain",
            {"op": "observe", "app_id": APP, "mode": "ax"},
            None,
            None,
            ctx,
        )
        assert result.is_error is False, result.text
        sent = [r for r in host.requests if r["path"] == "/observe"]
        assert sent and "pointer_history_s" not in sent[-1]["envelope"]["params"]
        assert "pointer_trail" not in result.text
        assert "pointer_waypoints" not in result.text
        # A companion that reports no pointer adds no pointer lines.
        assert "user_pointer" not in result.text
        assert result.details is not None
        assert result.details["user_pointer"] is None
        assert result.details["pointer_trail"] is None
    finally:
        await controller.dispose()
        host.close()


@pytest.mark.asyncio
async def test_pointer_history_s_gated_on_user_pointer_capability(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    host, controller, tool, ctx = _make_env(tmp_path, monkeypatch, _LegacyPointerHost)
    try:
        result = await tool.execute(
            "tc-pointer-legacy",
            {"op": "observe", "app_id": APP, "mode": "ax", "pointer_history_s": 5},
            None,
            None,
            ctx,
        )
        assert result.is_error is True
        assert result.details is not None
        assert result.details["code"] == "capability_unsupported"
        assert result.details["details"]["capability"] == USER_POINTER_CAPABILITY
        assert result.details["details"]["next_step"] == (
            "omit_pointer_history_s_or_update_companion"
        )
        assert "pointer_history_s" in result.text
        # The gated field never reaches an older companion.
        observes = [r for r in host.requests if r["path"] == "/observe"]
        assert all("pointer_history_s" not in r["envelope"]["params"] for r in observes)

        # Without pointer_history_s the same host observes normally.
        ok = await tool.execute(
            "tc-pointer-legacy-ok", {"op": "observe", "app_id": APP, "mode": "ax"}, None, None, ctx
        )
        assert ok.is_error is False, ok.text
        # A zero request names the field too, so it gates the same way.
        zero = await tool.execute(
            "tc-pointer-legacy-zero",
            {"op": "observe", "app_id": APP, "mode": "ax", "pointer_history_s": 0},
            None,
            None,
            ctx,
        )
        assert zero.is_error is True and zero.details is not None
        assert zero.details["code"] == "capability_unsupported"
        assert zero.details["details"]["capability"] == USER_POINTER_CAPABILITY
        assert all(
            "pointer_history_s" not in r["envelope"]["params"]
            for r in host.requests
            if r["path"] == "/observe"
        )
        status = await tool.execute("tc-pointer-legacy-status", {"op": "status"}, None, None, ctx)
        assert status.is_error is False, status.text
        assert "user_pointer" not in status.text
    finally:
        await controller.dispose()
        host.close()


@pytest.mark.asyncio
async def test_status_text_includes_user_pointer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    host, controller, tool, ctx = _make_env(tmp_path, monkeypatch, _PointerHost)
    try:
        result = await tool.execute("tc-pointer-status", {"op": "status"}, None, None, ctx)
        assert result.is_error is False, result.text
        assert (
            'user_pointer: (412, 233) display=main element=com.example.Notes AXButton "Save"'
            in result.text
        )
        assert result.details is not None
        assert result.details["user_pointer"]["x"] == 412.0
        assert result.details["user_pointer"]["element"]["app_id"] == APP
    finally:
        await controller.dispose()
        host.close()

    # Capability advertised but no pointer reported: say so, concisely.
    host2, controller2, tool2, ctx2 = _make_env(tmp_path / "b", monkeypatch, MockComputerHostServer)
    try:
        plain = await tool2.execute("tc-pointer-status-plain", {"op": "status"}, None, None, ctx2)
        assert plain.is_error is False, plain.text
        assert "user_pointer: unavailable" in plain.text
    finally:
        await controller2.dispose()
        host2.close()


# ---------------------------------------------------------------------------
# Reflex prompt / snapshot
# ---------------------------------------------------------------------------


def _reflex_snapshot(**overrides: Any) -> FrontmostContextSnapshot:
    base = FrontmostContextSnapshot(
        captured_at_ms=1,
        focus_epoch=None,
        app_id=APP,
        app_name="Notes",
        window_title="Notes",
        secure_input=False,
        running_apps=((APP, "Notes"),),
        active_worker_id=None,
        active_worker_goal=None,
        aida_name=None,
        companion_available=True,
    )
    return replace(base, **overrides) if overrides else base


def test_reflex_prompt_includes_pointer_context_compactly() -> None:
    snapshot = _reflex_snapshot(
        user_pointer=UserPointer.model_validate(_USER_POINTER),
        pointer_trail=PointerTrail.model_validate(_trail(100, span_s=12.0)),
    )
    rendered = build_reflex_user_prompt("switch this one", snapshot)
    lines = rendered.splitlines()
    assert (
        'User pointer: (412, 233) display=main element=com.example.Notes AXButton "Save"' in lines
    )
    trail_line = next(line for line in lines if line.startswith("Pointer trail (last "))
    trail_json = json.loads(trail_line[trail_line.index("{") :])
    # Clipped to the ~10 s window and down-sampled for the fast model.
    assert trail_json["point_count"] < 100
    assert len(trail_json["waypoints"]) <= REFLEX_TRAIL_SUMMARY_POINTS
    assert trail_json["span_s"] == 10
    assert trail_json["click_count"] == 1
    assert all(age <= POINTER_TRAIL_WINDOW_MS for _, _, age in trail_json["waypoints"])


def test_reflex_prompt_omits_pointer_lines_when_absent() -> None:
    rendered = build_reflex_user_prompt("What app is currently open?", _reflex_snapshot())
    assert "User pointer" not in rendered
    assert "Pointer trail" not in rendered


def test_reflex_prompt_omits_pointer_lines_when_snapshot_ungrounded() -> None:
    """A fail-closed snapshot says "not observed yet" and never shows a stale pointer."""
    stale = _reflex_snapshot(
        companion_available=False,
        user_pointer=UserPointer.model_validate(_USER_POINTER),
        pointer_trail=PointerTrail.model_validate(_trail(20)),
    )
    rendered = build_reflex_user_prompt("switch this one", stale)
    assert "not observed yet" in rendered
    assert "User pointer" not in rendered
    assert "Pointer trail" not in rendered
    # Companion reachable but frontmost never observed: still ungrounded.
    unobserved = replace(
        stale,
        companion_available=True,
        app_id=None,
        app_name=None,
        window_title=None,
        running_apps=(),
    )
    rendered_unobserved = build_reflex_user_prompt("switch this one", unobserved)
    assert "not observed yet" in rendered_unobserved
    assert "User pointer" not in rendered_unobserved
    assert "Pointer trail" not in rendered_unobserved


class _FailingStatusCompanion:
    """Companion whose status probe fails (not a timeout): fail-closed path."""

    async def status(self, **_kw: Any) -> Any:
        raise ComputerHostUnreachable("companion went away")

    async def apps(self, **_kw: Any) -> dict[str, Any]:
        return {"apps": []}

    async def aclose(self) -> None:
        return None


@pytest.mark.asyncio
async def test_fail_closed_snapshot_drops_cached_pointer_context(tmp_path: Path) -> None:
    """Repro: seed(cached pointer+trail) + snapshot(force_refresh) with status() failing."""
    cache = DesktopContextCache(
        config_dir=tmp_path,
        session_id="pointer-stale",
        client=_FailingStatusCompanion(),  # type: ignore[arg-type]
    )
    pointer = UserPointer.model_validate(_USER_POINTER)
    trail = PointerTrail.model_validate(_trail(30))
    cache.seed(_reflex_snapshot(user_pointer=pointer, pointer_trail=trail))
    try:
        snap = await cache.snapshot(force_refresh=True)
        assert snap.companion_available is False
        assert snap.user_pointer is None and snap.pointer_trail is None
        rendered = build_reflex_user_prompt("switch this one", snap)
        assert "not observed yet" in rendered
        assert "User pointer" not in rendered
        assert "Pointer trail" not in rendered
        # The cached snapshot itself was downgraded too (an immediate TTL read is safe).
        cached = cache.peek()
        assert cached is not None and cached.user_pointer is None
        assert cached.pointer_trail is None
    finally:
        await cache.aclose()


def test_peek_stale_snapshot_drops_pointer_context(tmp_path: Path) -> None:
    cache = DesktopContextCache(config_dir=tmp_path, session_id="pointer-peek")
    cache.seed(
        _reflex_snapshot(
            user_pointer=UserPointer.model_validate(_USER_POINTER),
            pointer_trail=PointerTrail.model_validate(_trail(10)),
        )
    )
    fresh = cache.peek()
    assert fresh is not None and fresh.user_pointer is not None and fresh.pointer_trail is not None
    cache._status_mono -= 10.0
    stale = cache.peek(max_age_s=1.0)
    assert stale is not None
    assert stale.companion_available is False
    assert stale.user_pointer is None and stale.pointer_trail is None
    rendered = build_reflex_user_prompt("switch this one", stale)
    assert "User pointer" not in rendered and "Pointer trail" not in rendered


@pytest.mark.asyncio
async def test_warm_observation_requests_pointer_history_and_feeds_snapshot(
    mock_computer_host: MockComputerHostServer,
) -> None:
    """Real path: prewarm(include_observation) -> warm obs trail -> reflex snapshot."""
    client = ComputerHostClient(mock_computer_host.config_root)
    cache = DesktopContextCache(
        config_dir=mock_computer_host.config_root,
        session_id="pointer-warm",
        client=client,
    )
    try:
        mock_computer_host.next_observe_overrides.append(
            {"user_pointer": dict(_USER_POINTER), "pointer_trail": _trail(20)}
        )
        await cache.prewarm(status_cap_s=2.0, force=True, include_observation=True)
        observes = [r for r in mock_computer_host.requests if r["path"] == "/observe"]
        assert observes and observes[-1]["envelope"]["params"]["pointer_history_s"] == (
            REFLEX_POINTER_HISTORY_S
        )
        warm = cache.peek_warm_observation()
        assert warm is not None
        assert warm.user_pointer is not None and warm.user_pointer.x == 412.0
        assert warm.pointer_trail is not None and len(warm.pointer_trail.points) == 20

        # The status probe carries no pointer from this fake host, so the snapshot
        # takes the warm observation's pointer + trail (ages re-based to now).
        snap = await cache.snapshot(force_refresh=True)
        assert snap.user_pointer is not None and snap.user_pointer.element is not None
        assert snap.pointer_trail is not None
        assert len(snap.pointer_trail.points) == 20
        rendered = build_reflex_user_prompt("switch this one", snap)
        assert "User pointer: (412, 233) display=main" in rendered
        assert "Pointer trail (last " in rendered
    finally:
        await cache.aclose()
        await client.aclose()


@pytest.mark.asyncio
async def test_warm_observation_omits_pointer_history_without_capability(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "config"
    root.mkdir()
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(root))
    host = _LegacyPointerHost(root)
    client = ComputerHostClient(root)
    cache = DesktopContextCache(config_dir=root, session_id="pointer-legacy", client=client)
    try:
        await cache.prewarm(status_cap_s=2.0, force=True, include_observation=True)
        observes = [r for r in host.requests if r["path"] == "/observe"]
        assert observes and all(
            "pointer_history_s" not in r["envelope"]["params"] for r in observes
        )
        warm = cache.peek_warm_observation()
        if warm is not None:
            assert warm.pointer_trail is None and warm.user_pointer is None
        snap = await cache.snapshot(force_refresh=True)
        assert snap.user_pointer is None and snap.pointer_trail is None
        rendered = build_reflex_user_prompt("switch this one", snap)
        assert "User pointer" not in rendered and "Pointer trail" not in rendered
    finally:
        await cache.aclose()
        await client.aclose()
        host.close()
