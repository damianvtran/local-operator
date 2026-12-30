"""Deterministic benchmark: the first send of a brand-new, TEAM-attached chat.

WHAT THIS MEASURES
==================
The operator's 2026-12-30 incident: a new desktop chat was created with a team
selected (``target={"kind": "team", ...}``), so ``attachment.json`` and
``local-team-binding.json`` existed at send time. The cold-first-prompt queue
predicate refused every attached chat, so the first ``POST .../messages`` fell
through to the blocking ``admit_prompt`` -> ``_ensure_bound`` path and the HTTP
send waited out the whole runtime boot (measured 10.9 s against a boot that
admitted its prompt 9.25 s in).

This script drives the REAL FastAPI routes, the REAL ``DesktopSessions`` pool,
the REAL receipt journal and the REAL inbox spool in-process, with a synthetic
empty session created through ``pool.create(..., target=...)`` and a synthetic
team/agent registry under an isolated config root. NO runtime process and NO
provider call is involved: the cold boot is a deterministic asyncio gate held
for ``--boot-ms``.

ARMS
====
``--arm current`` runs the tree's own eligibility predicate.
``--arm legacy`` swaps in the PRE-FIX predicate (any ``attachment.json`` naming
a team/agent, or any ``local-team-binding.json``, is ineligible) so the same rig
reports the before number. Both arms share everything else.

WHAT A ROW RECORDS
==================
* ``send_ms`` / ``send_status`` — the POST ``.../messages`` wall time and
  receipt (``queued`` vs ``admitted``).
* ``send_waited_for_boot`` — whether the send finished only after the boot gate
  opened (the blocking-vs-queued comparison).
* ``snapshot_ms`` — a concurrent ``GET /v1/desktop/sessions/{id}`` (the pane's
  first snapshot) issued 1 ms after the send, from its own start.
* ``snapshot_after_send_ms`` — send start -> snapshot response.
* ``delivered_once`` / ``delivery_order`` — the queued inbox row drained once,
  in order, by the real boot-drain function.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import shutil
import sys
import tempfile
import time
import uuid
from pathlib import Path
from types import SimpleNamespace
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

TOKEN = "bench-cold-newchat-token"


class _Gate:
    """The synthetic cold boot: parks until released, and records it."""

    def __init__(self) -> None:
        self.entered = asyncio.Event()
        self.release = asyncio.Event()
        self.ready_at: float | None = None
        self.warm_calls: list[bool] = []

    async def bind(self, _self: Any = None, *, foreground: bool = True) -> None:
        self.warm_calls.append(foreground)
        self.entered.set()
        await self.release.wait()
        self.ready_at = time.perf_counter()


class _DrainHandle:
    """The slice of ``ServingSessionHandle`` the boot inbox drain touches."""

    def __init__(self, directory: Path) -> None:
        self._session = SimpleNamespace(
            transcript=SimpleNamespace(directory=directory), is_streaming=False
        )
        self.calls: list[dict[str, Any]] = []

    async def prompt(self, text: str, *, command_id: str | None = None, **_: Any) -> str:
        self.calls.append({"text": text, "command_id": command_id})
        return "prompt admitted"


def _seed_targets(root: Path) -> None:
    from local_operator.agents import AgentEditFields, AgentRegistry
    from local_operator.teams import TeamEditFields, TeamRegistry

    agents = AgentRegistry(root)
    for name in ("manager", "scout"):
        agents.create_agent(AgentEditFields.model_validate({"name": name, "description": name}))
    TeamRegistry(root).create_team(TeamEditFields(name="lopdev", manager="manager"))


def _install_legacy_predicate() -> None:
    """Replace the cold-queue predicate with the PRE-FIX attachment exclusion."""
    from local_operator.server.routes import desktop_sessions

    original = desktop_sessions._cold_queue_session_eligible

    async def legacy(root: Path, session_id: str, body: Any, *, target: Any = None) -> bool:
        if not await original(root, session_id, body, target=target):
            return False
        directory = root / "sessions" / session_id
        return not (
            (directory / "attachment.json").exists()
            or (directory / "local-team-binding.json").exists()
        )

    desktop_sessions._cold_queue_session_eligible = legacy  # type: ignore[assignment]
    return original


async def _arm_run(root: Path, boot_ms: float, arm: str) -> dict[str, Any]:
    from fastapi import FastAPI
    from httpx import ASGITransport, AsyncClient

    from local_operator.config import ConfigManager
    from local_operator.server.routes import desktop_sessions
    from local_operator.server.utils.desktop_sessions import DesktopSessions
    from local_operator.session.runtime import process as child_mod
    from local_operator.session.runtime.inbox import peek_inbox
    from local_operator.wakes import spooled as spooled_module

    os.environ["LOCAL_OPERATOR_DESKTOP_TOKEN"] = TOKEN
    os.environ["LOCAL_OPERATOR_CONFIG_DIR"] = str(root)
    os.environ["HOME"] = str(root / "home")
    (root / "home").mkdir(parents=True, exist_ok=True)
    spooled_module._raise_reader = lambda *a, **k: None  # type: ignore[assignment]
    _seed_targets(root)
    restore = _install_legacy_predicate() if arm == "legacy" else None

    app = FastAPI()
    app.include_router(desktop_sessions.router)
    pool = DesktopSessions(root)
    app.state.desktop_sessions = pool
    app.state.config_manager = ConfigManager(config_dir=root)
    workspace = root / "workspace"
    workspace.mkdir(parents=True, exist_ok=True)
    client = AsyncClient(
        transport=ASGITransport(app=app),
        base_url="http://localhost",
        headers={"Authorization": f"Bearer {TOKEN}"},
    )
    try:
        session_id = await pool.create(str(workspace), target={"kind": "team", "name": "lopdev"})
        directory = root / "sessions" / session_id
        gate = _Gate()
        request_id = str(uuid.uuid4())
        async with pool.session(session_id) as bridge:
            assert bridge.remote is not None
            bridge.remote._ensure_bound = gate.bind  # type: ignore[method-assign]

            async def admit(text: str, **kwargs: Any) -> tuple[str, bool]:
                await gate.bind()
                return "prompt admitted", False

            bridge.remote.admit_prompt = admit  # type: ignore[method-assign]

            async def release_later() -> None:
                await asyncio.sleep(boot_ms / 1000.0)
                gate.release.set()

            releaser = asyncio.create_task(release_later())
            send_at = time.perf_counter()
            send_task = asyncio.create_task(
                client.post(
                    f"/v1/desktop/sessions/{session_id}/messages",
                    json={"request_id": request_id, "text": "bench: cold new chat"},
                )
            )

            async def snapshot() -> tuple[float, int]:
                await asyncio.sleep(0.001)
                t0 = time.perf_counter()
                response = await client.get(f"/v1/desktop/sessions/{session_id}")
                return time.perf_counter() - t0, response.status_code

            snap_task = asyncio.create_task(snapshot())
            response = await send_task
            send_ms = (time.perf_counter() - send_at) * 1000.0
            result = response.json().get("result", {})
            snapshot_s, snapshot_status = await snap_task
            snapshot_after_send_ms = (time.perf_counter() - send_at) * 1000.0
            send_waited_for_boot = (
                gate.ready_at is not None and gate.ready_at <= time.perf_counter()
            )
            await releaser
            await asyncio.wait_for(gate.release.wait(), timeout=1)
            # Let the background warm (current arm) finish once the gate opens.
            for _ in range(100):
                if bridge.warm_task is None or bridge.warm_task.done():
                    break
                await asyncio.sleep(0.02)

            delivered = 0
            delivery_order: list[str] = []
            rows = peek_inbox(directory)
            if rows:
                handle = _DrainHandle(directory)
                delivered = await asyncio.wait_for(child_mod._drain_inbox_into(handle), 10)
                delivery_order = [call["command_id"] for call in handle.calls]
            retry_status = None
            if rows:
                again = await client.post(
                    f"/v1/desktop/sessions/{session_id}/messages",
                    json={"request_id": request_id, "text": "bench: cold new chat"},
                )
                retry_status = again.json().get("result", {}).get("replayed")

        tasks = list(desktop_sessions._COLD_QUEUE_WARM_TASKS)
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)

        return {
            "arm": arm,
            "boot_ms": boot_ms,
            "session_id": session_id,
            "send_ms": round(send_ms, 1),
            "send_status": response.status_code,
            "send_receipt": result.get("status"),
            "send_waited_for_boot": bool(send_waited_for_boot),
            "snapshot_ms": round(snapshot_s * 1000.0, 1),
            "snapshot_after_send_ms": round(snapshot_after_send_ms, 1),
            "snapshot_status": snapshot_status,
            "queued_rows": len(rows),
            "delivered": delivered,
            "delivery_order": delivery_order,
            "delivered_once": delivered == len(rows),
            "retry_replayed": retry_status,
        }
    finally:
        if restore is not None:
            desktop_sessions._cold_queue_session_eligible = restore
        await client.aclose()
        await pool.close()


async def _main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=("current", "legacy", "both"), default="both")
    parser.add_argument("--boot-ms", type=float, default=1200.0)
    parser.add_argument("--json", type=str, default="")
    args = parser.parse_args()

    arms = ["legacy", "current"] if args.arm == "both" else [args.arm]
    rows: list[dict[str, Any]] = []
    for arm in arms:
        # ``.resolve()`` so the guard's root-walk sees no macOS /var symlink.
        root = Path(tempfile.mkdtemp(prefix="lop-cold-newchat-")).resolve()
        try:
            row = await _arm_run(root, args.boot_ms, arm)
        finally:
            shutil.rmtree(root, ignore_errors=True)
        rows.append(row)
        print(
            f"  {arm:8s} send={row['send_ms']:8.1f} ms status={row['send_status']} "
            f"receipt={row['send_receipt']!r} waited_for_boot={row['send_waited_for_boot']} "
            f"snapshot={row['snapshot_ms']:6.1f} ms delivered_once={row['delivered_once']}",
            flush=True,
        )
    if args.json:
        Path(args.json).write_text(json.dumps({"rows": rows}, indent=2), encoding="utf-8")
        print(f"wrote {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(_main()))
