"""A supervisor-relaunched runtime finishes its cache keep-alive ping before idle-exit.

The production failure (chief-of-staff session, 2026-12-01): the wake supervisor
relaunched her runtime on time for every overnight keep-alive row, and no ping
ever reached the analytics ledger. Two causes, both on this path: the fire
refused ``prefix_changed`` against an arm that hashed in-memory-only rows (the
unit regression in ``tests/unit/session/test_cache_keepalive.py``), and, once
past that, the runtime's idle reaper did not count the fire as work, so it
idle-exited 3 s after the wake pump and cancelled any slower ping (15% of
ping-shaped requests on her session take longer than 3 s).

Everything here is the production chain: a real ``wakes.supervisor --once``
engages a real runtime child for an overdue ordinary wake (whose turn end arms
the keep-alive row), then again for the overdue keep-alive row. The only
injection is a ``sitecustomize`` on the children's ``PYTHONPATH`` (the
``test_runtime_stall_watchdog`` pattern): the mock provider reports a 1-hour
cache write, without which nothing arms, and its keep-alive request takes
longer than the reaper's idle window.
"""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import pytest

from tests.e2e.harness import NO_NOTIFY_ENV

pytestmark = pytest.mark.e2e

SESSION_ID = "kafire000001"

#: Longer than the drain's 3 s idle window, well under the fire's bound.
PING_LATENCY_S = 6.0

_SITECUSTOMIZE = """\
import asyncio
import os

try:
    from local_operator.harness.types import StreamEndEvent, StreamUsageEvent
    from local_operator.providers import clients

    _original = clients.MockClient.stream

    async def _stream(self, request, api_key, oauth_access=None):
        if str(getattr(request, "purpose", "")) == "cache_keepalive":
            await asyncio.sleep(float(os.environ["KAFIRE_PING_LATENCY_S"]))
        async for event in _original(self, request, api_key, oauth_access):
            usage = getattr(event, "usage", None)
            if isinstance(event, (StreamUsageEvent, StreamEndEvent)) and usage is not None:
                usage.cache_read_tokens = 50_000
                usage.cache_write_tokens = 2_000
                usage.cache_write_1h_tokens = 2_000
                usage.context_tokens = 52_010
            yield event

    clients.MockClient.stream = _stream
except Exception as exc:  # a broken shim must fail the test loudly, not silently
    import sys

    print("kafire sitecustomize failed:", exc, file=sys.stderr)
"""


def _seed(config_dir: Path) -> None:
    directory = config_dir / "sessions" / SESSION_ID
    directory.mkdir(parents=True)
    seed = {
        "id": "seed",
        "ts": 1,
        "type": "message",
        "payload": {
            "kind": "message",
            "role": "user",
            "content": [{"type": "text", "text": "seed"}],
        },
    }
    (directory / "transcript.jsonl").write_text(json.dumps(seed) + "\n", encoding="utf-8")
    (config_dir / "config.yml").write_text(
        "values:\n  hosting: test\n  model_name: mock\n", encoding="utf-8"
    )
    # The default keep-alive mode covers the chief of staff only.
    (config_dir / "aida").mkdir()
    (config_dir / "aida" / "state.json").write_text(
        json.dumps({"schema_version": 1, "session_id": SESSION_ID}), encoding="utf-8"
    )


def _write_schedules(config_dir: Path, schedules: list[dict[str, Any]]) -> None:
    from local_operator.harness.wake import WAKE_SCHEDULES_CUSTOM_TYPE
    from local_operator.session.transcript import Transcript
    from local_operator.wakes.store import write_entry

    transcript = Transcript(config_dir / "sessions" / SESSION_ID)
    asyncio.run(transcript.append_custom(WAKE_SCHEDULES_CUSTOM_TYPE, {"schedules": schedules}))
    write_entry(config_dir, SESSION_ID, cwd=str(config_dir), schedules=schedules)


def _keepalive_rows(config_dir: Path) -> list[dict[str, Any]]:
    from local_operator.wakes.store import read_entry

    entry = read_entry(config_dir, SESSION_ID) or {}
    return [r for r in entry.get("schedules", []) if str(r.get("id", "")).startswith("cache-")]


def _exits(config_dir: Path) -> int:
    log = config_dir / "logs" / "runtime.log"
    return log.read_text(errors="replace").count("exiting (") if log.exists() else 0


def _supervise_and_wait_for_exit(config_dir: Path, env: dict[str, str]) -> None:
    before = _exits(config_dir)
    supervisor = subprocess.run(
        [sys.executable, "-m", "local_operator.wakes.supervisor", "--once"],
        env=env,
        capture_output=True,
        text=True,
        # A HANG BACKSTOP ONLY, never an assertion.
        timeout=300,
    )
    assert supervisor.returncode == 0, f"{supervisor.stdout}\n{supervisor.stderr}"
    assert f"started a runtime for {SESSION_ID}" in supervisor.stderr, supervisor.stderr
    # The runtime idle-exits on its own; waiting for that exit is what makes
    # the next relaunch a cold one, as overnight. A hang backstop, not a timing claim.
    deadline = time.monotonic() + 180
    while time.monotonic() < deadline and _exits(config_dir) <= before:
        time.sleep(0.5)
    assert _exits(config_dir) > before, "the runtime never exited"


def test_a_relaunched_runtime_finishes_a_slow_keepalive_ping(tmp_path: Path) -> None:
    config_dir = tmp_path / "store"
    home = tmp_path / "home"
    home.mkdir()
    _seed(config_dir)
    site = tmp_path / "site"
    site.mkdir()
    (site / "sitecustomize.py").write_text(_SITECUSTOMIZE, encoding="utf-8")
    env = {
        **os.environ,
        "HOME": str(home),
        "LOCAL_OPERATOR_CONFIG_DIR": str(config_dir),
        "PYTHONPATH": os.pathsep.join(
            [str(site), *filter(None, [os.environ.get("PYTHONPATH", "")])]
        ),
        "KAFIRE_PING_LATENCY_S": str(PING_LATENCY_S),
        **NO_NOTIFY_ENV,
    }
    # A forked runtime that inherits a real CMUX_WORKSPACE_ID renames the
    # operator's live cmux workspaces; LOP_* steer the child product.
    for name in [key for key in env if key.startswith(("CMUX_", "LOP_"))]:
        del env[name]

    # The arming turn: an ordinary overdue wake, run by a supervised runtime.
    now = int(time.time() * 1000)
    _write_schedules(
        config_dir,
        [{"id": "w1", "message": "arm", "next_due_at": now - 5_000, "created_at": now - 60_000}],
    )
    _supervise_and_wait_for_exit(config_dir, env)
    (armed,) = _keepalive_rows(config_dir)
    assert armed["attempt"] == 0

    # Overnight: the row comes due with no runtime alive.
    _write_schedules(config_dir, [{**armed, "next_due_at": int(time.time() * 1000) - 5_000}])
    _supervise_and_wait_for_exit(config_dir, env)

    rows = _keepalive_rows(config_dir)
    log = (config_dir / "logs" / "runtime.log").read_text(errors="replace")
    assert [r["attempt"] for r in rows] == [1], f"the ping never completed and re-armed:\n{log}"
    from local_operator.compaction import keepalive
    from local_operator.session.transcript import Transcript

    record = Transcript(config_dir / "sessions" / SESSION_ID).latest_custom(
        keepalive.KEEPALIVE_FIRE_CUSTOM_TYPE
    )
    assert record is not None and record["outcome"] == "sent", record
    assert record["row_id"] == armed["id"]
