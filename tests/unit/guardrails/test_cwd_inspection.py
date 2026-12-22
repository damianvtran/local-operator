"""Drive the Guard checkpoint and real cwd readers with a synthetic lsof boundary."""

from __future__ import annotations

import asyncio
import subprocess
import time
from contextvars import copy_context
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import pytest

from local_operator.guardrails import check
from local_operator.guardrails import provenance as prov


@pytest.fixture
def lsof(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Mock:
    monkeypatch.setattr(prov, "_PROC_ROOT", str(tmp_path / "missing-proc"))
    monkeypatch.setattr(prov.os, "getuid", lambda: 501, raising=False)
    monkeypatch.setattr(prov, "_cwd_inventory_cache", None)
    monkeypatch.setattr(prov, "_cwd_inventory_error", "")
    monkeypatch.setattr(prov, "_cwd_unreadable", {})
    run = Mock()
    monkeypatch.setattr(prov.subprocess, "run", run)
    return run


def _snapshot(path: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.CompletedProcess(["lsof"], 0, stdout=f"p4242\nn{path}\n")


async def _checkpoint() -> None:
    ctx = check.CallContext(cwd=None, env={}, scratchpad=None)
    outcome = await check.check_tool_call(
        "bash", {}, ctx, judge=None, settings=check.GuardSettings(rules_dirs=())
    )
    assert outcome is None  # the synthetic body completed without a fail-closed exception


@pytest.mark.asyncio
@pytest.mark.parametrize("cached", [None, "tree", "outside"])
async def test_timeout_stays_unknown_until_next_checkpoint(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, lsof: Mock, cached: str | None
) -> None:
    tree = str((tmp_path / "tree").resolve())
    if cached:
        entries = ((4242, str((tmp_path / cached).resolve())),)
        monkeypatch.setattr(prov, "_cwd_inventory_cache", (time.monotonic(), entries))
    # A retry would falsely explain the timeout as a holder that exited.
    timeout = subprocess.TimeoutExpired("lsof", prov._CWD_INVENTORY_TIMEOUT_S)
    lsof.side_effect = [timeout, _snapshot(tmp_path), timeout, _snapshot(tmp_path)]
    observations = []
    contexts = []

    async def inspect(*args: Any, **kwargs: Any) -> None:
        observations.append(prov._live_cwd_inside(tree, fresh=True))
        if len(observations) == 1:
            observations.append(prov._live_cwd_inside(tree))
            observations.append(prov.busy_detail(tree))
            contexts.append(copy_context())

    monkeypatch.setattr(check, "_check_tool_call", inspect)
    await _checkpoint()
    assert lsof.call_count == 1
    assert lsof.call_args.args[0][0] == "lsof"
    assert observations[:2] == [None, None]
    phrase, transient = observations[2]
    assert "busy=unknown" in phrase and "lsof timed out" in phrase and not transient
    await _checkpoint()
    assert observations[-1] is False and lsof.call_count == 2
    # A copied context outliving its call must neither inherit nor start a hold.
    assert contexts[0].run(prov._cwd_entries, fresh=True) is None
    assert contexts[0].run(prov._cwd_entries, fresh=True) is not None
    assert lsof.call_count == 4


@pytest.mark.asyncio
async def test_nested_checkpoint_cannot_clear_outer_timeout(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, lsof: Mock
) -> None:
    lsof.side_effect = [subprocess.TimeoutExpired("lsof", 20), _snapshot(tmp_path)]
    results = []

    async def inspect(*args: Any, **kwargs: Any) -> None:
        results.append(prov._cwd_entries(fresh=True))
        if len(results) == 1:
            await asyncio.create_task(_checkpoint())
            results.append(prov.busy_detail(str(tmp_path)))

    monkeypatch.setattr(check, "_check_tool_call", inspect)
    await _checkpoint()
    assert results[:2] == [None, ((4242, str(tmp_path.resolve())),)]
    phrase, transient = results[2]
    assert "lsof timed out" in phrase and not transient and lsof.call_count == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("exited", [False, True])
async def test_successful_holder_observation_still_gets_fresh_recheck(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, lsof: Mock, exited: bool
) -> None:
    tree = (tmp_path / "tree").resolve()
    lsof.side_effect = [_snapshot(tree), _snapshot(tmp_path if exited else tree)]
    monkeypatch.setattr(prov, "_process_table", lambda: {4242: (1, "example")})
    monkeypatch.setattr(prov, "_session_pids", lambda _: ({}, {}))
    monkeypatch.setattr(prov, "_still_exists", lambda _: True)
    observations = []

    async def inspect(*args: Any, **kwargs: Any) -> None:
        observations.append(prov._live_cwd_inside(str(tree)))
        observations.append(prov.busy_detail(str(tree)))

    monkeypatch.setattr(check, "_check_tool_call", inspect)
    await _checkpoint()
    assert observations[0] is True and lsof.call_count == 2
    phrase, transient = observations[1]
    expected = "holder exited" if exited else "4242"
    assert expected in phrase and transient
