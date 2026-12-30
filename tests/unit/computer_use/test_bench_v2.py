"""Computer v2 benchmark harness: smoke tier in-process + receipt schema (§4.13)."""

from __future__ import annotations

import importlib.util
import json
import os
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

from local_operator.computer_use import bench_scenarios
from local_operator.computer_use.bench_scenarios import (
    RECEIPT_SCHEMA,
    compare_receipts,
    select_scenarios,
)

SCRIPT = Path(__file__).resolve().parents[3] / "scripts" / "bench_computer_v2.py"


def _load_script() -> ModuleType:
    name = "bench_computer_v2_under_test"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture()
def bench_script() -> ModuleType:
    return _load_script()


@pytest.fixture()
def isolated_env(tmp_path: Path):
    """run_bench redirects HOME/config; restore the real environment afterwards."""
    saved = {k: os.environ.get(k) for k in ("HOME", "LOCAL_OPERATOR_CONFIG_DIR")}
    try:
        yield tmp_path
    finally:
        for key, value in saved.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def _rows(receipt: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {str(row["name"]): row for row in receipt["scenarios"]}


@pytest.mark.asyncio
async def test_smoke_tier_emits_a_complete_receipt(
    bench_script: ModuleType, isolated_env: Path
) -> None:
    """The smoke tier runs the fakes end to end and every scenario passes."""
    run = await bench_script.run_bench(
        smoke=True,
        workdir=isolated_env / "home",
        receipts_dir=isolated_env / "receipts",
    )
    receipt = run.receipt
    assert receipt["schema"] == RECEIPT_SCHEMA
    assert receipt["tier"] == "smoke"
    assert receipt["driver"]["companion"] == "fake"
    assert receipt["driver"]["model"] == "fake"
    assert run.exit_code == 0
    assert run.json_path.exists() and run.markdown_path.exists()
    assert json.loads((run.receipts_dir / "latest.json").read_text())["schema"] == RECEIPT_SCHEMA
    assert "| scenario | status | steps | elapsed ms | notes |" in run.markdown

    rows = _rows(receipt)
    smoke_names = {sc.name for sc in select_scenarios(smoke=True)}
    assert set(rows) == smoke_names
    leftovers = {name: row["notes"] for name, row in rows.items() if row["status"] != "passed"}
    assert leftovers == {}, leftovers
    assert receipt["totals"]["passed"] == len(smoke_names)
    assert receipt["totals"]["failed"] == 0
    assert receipt["totals"]["skipped"] == 0
    assert receipt["totals"]["steps"] > 0

    # Per-stage timings: observed stages carry samples, unobservable ones do not fake 0.
    timings = receipt["timings_ms"]
    assert set(timings) == set(bench_scenarios.STAGES)
    assert timings["ax_observe"]["n"] > 0 and timings["ax_observe"]["p50_ms"] > 0
    assert timings["action"]["n"] > 0 and timings["action"]["p50_ms"] > 0
    assert timings["transcript_to_first_feedback"]["n"] > 0
    assert timings["hotkey_to_mic"] == {"n": 0}
    assert timings["speech_end_to_transcript"] == {"n": 0}

    calls = receipt["model_calls"]
    assert calls["cost_basis"] == "fixture_rates"
    assert calls["by_tier"]["fast"]["calls"] >= 2  # reflex turn + failover reflex
    assert calls["by_tier"]["large"]["calls"] >= 1  # failover background loop
    assert calls["cost_usd"] > 0


@pytest.mark.asyncio
async def test_command_sequence_runs_multi_step_plan_in_one_call(
    bench_script: ModuleType, isolated_env: Path
) -> None:
    """``op='command'``: ONE tool call executes a >=2-step vision-planned sequence."""
    assert bench_scenarios.stage_for_tool_call({"op": "command"}) == bench_scenarios.STAGE_ACTION
    run = await bench_script.run_bench(
        scenarios=["command_sequence"],
        workdir=isolated_env / "home",
        receipts_dir=isolated_env / "receipts",
    )
    row = _rows(run.receipt)["command_sequence"]
    assert row["status"] == "passed", row["notes"]
    assert row["steps"] == 1, "the whole sequence must cost ONE assistant tool call"
    assert "3 actions in 2 batches" in row["notes"]
    assert run.exit_code == 0
    # Each decision round is one metered fast-tier vision call (3 rounds here).
    purposes = run.receipt["model_calls"]["by_purpose"]
    assert purposes["computer_command_plan"]["calls"] == 3


@pytest.mark.asyncio
async def test_failover_scenario_serves_both_loops_from_the_secondary(
    bench_script: ModuleType, isolated_env: Path
) -> None:
    run = await bench_script.run_bench(
        scenarios=["provider_failover", "screen_question_reflex"],
        workdir=isolated_env / "home",
        receipts_dir=isolated_env / "receipts",
    )
    rows = _rows(run.receipt)
    failover = rows["provider_failover"]
    assert failover["status"] == "passed", failover["notes"]
    metrics = failover["metrics"]
    assert metrics["primary_attempts"] >= 1
    assert metrics["secondary_attempts"] == 2
    assert metrics["reflex_served_by"] == "openai/gpt-5.4"
    assert metrics["background_served_by"] == "openai/gpt-5.4"
    assert metrics["route_after"] == "openai/gpt-5.4"

    reflex = rows["screen_question_reflex"]
    assert reflex["status"] == "passed"
    assert reflex["metrics"]["transcript_to_first_feedback_ms"] > 0


def test_pointer_scenarios_need_the_user_pointer_capability() -> None:
    """Pointer scenarios declare a capability no driver provides yet (no faked pass)."""
    pointer = select_scenarios(names=["pointer_resolves_element"])
    assert pointer[0].requires_any == (bench_scenarios.CAP_USER_POINTER,)
    assert "pointer_resolves_element" not in {sc.name for sc in select_scenarios(smoke=True)}
    assert all(sc.requires_any for sc in bench_scenarios.SCENARIOS)


@pytest.mark.asyncio
async def test_pointer_scenario_reports_the_missing_capability(
    bench_script: ModuleType, isolated_env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # An older host without the `user_pointer` capability must skip, never fake a pass.
    monkeypatch.setattr(
        bench_script.ToolBenchEnv,
        "_CAPS",
        frozenset(c for c in bench_script.ToolBenchEnv._CAPS if c != "user_pointer"),
    )
    run = await bench_script.run_bench(
        scenarios=["pointer_resolves_element", "pointer_trail_in_reflex_context"],
        workdir=isolated_env / "home",
        receipts_dir=isolated_env / "receipts",
    )
    assert run.exit_code == 1, "an unavailable requested scenario cannot certify a green run"
    for row in run.receipt["scenarios"]:
        assert row["status"] == "skipped"
        assert row["skip_reason"] == "missing capability: user_pointer"
        assert row["steps"] == 0


@pytest.mark.asyncio
async def test_pointer_scenarios_run_when_the_capability_is_present(
    bench_script: ModuleType, isolated_env: Path
) -> None:
    run = await bench_script.run_bench(
        scenarios=["pointer_resolves_element", "pointer_trail_in_reflex_context"],
        workdir=isolated_env / "home",
        receipts_dir=isolated_env / "receipts",
    )
    for row in run.receipt["scenarios"]:
        assert row["status"] == "passed", row
        assert row["skip_reason"] is None


def test_select_scenarios_tiers_and_unknown_names() -> None:
    smoke = [sc.name for sc in select_scenarios(smoke=True)]
    full = [sc.name for sc in select_scenarios(smoke=False)]
    assert set(smoke) < set(full)
    assert "pointer_resolves_element" not in smoke
    assert [sc.name for sc in select_scenarios(names=["edge_hung_app"])] == ["edge_hung_app"]
    with pytest.raises(KeyError):
        select_scenarios(names=["no_such_scenario"])


def _receipt(*rows: tuple[str, str]) -> dict[str, Any]:
    return {"scenarios": [{"name": name, "status": status} for name, status in rows]}


def test_compare_receipts_flags_regressions_and_improvements() -> None:
    baseline = _receipt(
        ("kept", "passed"),
        ("breaks", "passed"),
        ("downgraded", "passed"),
        ("fixed", "failed"),
        ("gone", "passed"),
    )
    current = _receipt(
        ("kept", "passed"),
        ("breaks", "failed"),
        ("downgraded", "skipped"),
        ("fixed", "passed"),
        ("brand_new", "failed"),
    )
    diff = compare_receipts(baseline, current)
    assert diff["ok"] is False
    regressed = {row["name"] for row in diff["regressions"]}
    assert regressed == {"breaks", "downgraded"}
    assert [row["name"] for row in diff["improvements"]] == ["fixed"]
    assert diff["new"] == [{"name": "brand_new", "current": "failed"}]
    assert diff["missing"] == ["gone"]
    clean = compare_receipts(baseline, baseline)
    assert clean["ok"] is True and not clean["regressions"]


@pytest.mark.asyncio
async def test_cli_compare_passes_on_same_head_and_fails_on_regression(
    bench_script: ModuleType, isolated_env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    first = await bench_script.run_bench(
        smoke=True,
        workdir=isolated_env / "home",
        receipts_dir=isolated_env / "receipts",
    )
    same = await bench_script.run_bench(
        smoke=True,
        workdir=isolated_env / "home",
        receipts_dir=isolated_env / "receipts",
        baseline=first.json_path,
        compare=True,
    )
    assert same.comparison is not None and same.comparison["ok"] is True
    assert same.exit_code == 0

    # A baseline where a scenario passed but this head skips it is a regression.
    # Run the pointer scenario on a host without its capability so it really
    # skips against a baseline that recorded a pass.
    tampered = json.loads(first.json_path.read_text(encoding="utf-8"))
    tampered["scenarios"].append(
        {"name": "pointer_resolves_element", "status": "passed", "notes": "baseline"}
    )
    baseline_path = isolated_env / "baseline.json"
    baseline_path.write_text(json.dumps(tampered), encoding="utf-8")
    monkeypatch.setattr(
        bench_script.ToolBenchEnv,
        "_CAPS",
        frozenset(c for c in bench_script.ToolBenchEnv._CAPS if c != "user_pointer"),
    )
    regressed = await bench_script.run_bench(
        scenarios=["pointer_resolves_element"],
        workdir=isolated_env / "home",
        receipts_dir=isolated_env / "receipts",
        baseline=baseline_path,
        compare=True,
    )
    assert regressed.comparison is not None and regressed.comparison["ok"] is False
    assert regressed.exit_code == 2
    names = [row["name"] for row in regressed.comparison["regressions"]]
    assert names == ["pointer_resolves_element"]


@pytest.mark.asyncio
async def test_default_invocation_writes_its_receipt_outside_the_scratch_root(
    bench_script: ModuleType,
    isolated_env: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`python scripts/bench_computer_v2.py --smoke` with no paths still writes a receipt.

    Receipts default to the user's real config root, captured before HOME is
    redirected into the scratch workdir that the run removes at the end.
    """
    home = isolated_env / "real-home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.delenv("LOCAL_OPERATOR_CONFIG_DIR", raising=False)

    run = await bench_script.run_bench(smoke=True)

    expected = (home / ".local-operator" / "bench" / "receipts").resolve()
    assert run.receipts_dir == expected
    assert run.json_path.parent == expected and run.json_path.exists()
    assert run.markdown_path.exists()
    assert json.loads((expected / "latest.json").read_text())["schema"] == RECEIPT_SCHEMA
    assert run.receipt["totals"]["failed"] == 0
    assert run.exit_code == 0
    # The scratch root, not the receipt, is what goes away at the end of the run.
    assert not run.receipts_dir.is_relative_to(Path(os.environ["LOCAL_OPERATOR_CONFIG_DIR"]))


@pytest.mark.asyncio
async def test_lease_contention_refuses_conflicts_without_preempting(
    bench_script: ModuleType, isolated_env: Path
) -> None:
    """Native lease semantics end to end: refusal, not preemption."""
    run = await bench_script.run_bench(
        scenarios=["lease_contention"],
        workdir=isolated_env / "home",
        receipts_dir=isolated_env / "receipts",
    )
    row = _rows(run.receipt)["lease_contention"]
    assert row["status"] == "passed", row["notes"]
    assert "desktop_busy" in row["notes"]
    assert run.exit_code == 0


def test_fake_companion_lease_conflicts_mirror_native_refusal(
    bench_script: ModuleType, tmp_path: Path
) -> None:
    """Background leases coexist; conflicting acquires are refused desktop_busy."""
    companion = bench_script.FakeCompanion(tmp_path)

    def acquire(
        mode: str,
        app_id: str,
        window_id: str | None = None,
        *,
        session: str,
    ) -> tuple[int, dict[str, Any]]:
        target: dict[str, Any] = {"app_id": app_id}
        if window_id is not None:
            target["window_id"] = window_id
        return companion._lease(
            "req", {"operation": "acquire", "mode": mode, "target": target}, session, None
        )

    status_a, body_a = acquire("background", "com.example.Notes", "w1", session="sess-a")
    status_b, body_b = acquire("background", "com.example.Mail", "w2", session="sess-b")
    assert (status_a, body_a["ok"]) == (200, True)
    assert (status_b, body_b["ok"]) == (200, True)
    held_a = body_a["result"]["lease_id"]
    held_b = body_b["result"]["lease_id"]
    assert set(companion.leases) == {held_a, held_b}

    # A device (input) lease conflicts with everything held.
    status, refusal = acquire("input", "com.example.Notes", session="sess-c")
    assert status == 409 and refusal["error"]["code"] == "desktop_busy"
    assert refusal["error"]["retryable"] is True
    expires_in = refusal["error"]["details"]["expires_in_s"]
    assert 0 < float(expires_in) <= 300

    # Same app, same window, and same window on another app all conflict.
    for app_id, window_id in (
        ("com.example.Notes", "w1"),
        ("com.example.Notes", "w9"),
        ("com.example.Other", "w2"),
    ):
        status, refusal = acquire("background", app_id, window_id, session="sess-c")
        assert status == 409, (app_id, window_id, refusal)
        assert refusal["error"]["code"] == "desktop_busy"
        assert refusal["error"]["details"]["expires_in_s"] > 0

    # Distinct app/window background leases still coexist (no preemption of the held two).
    status, body_other = acquire("background", "com.example.Other", "w3", session="sess-c")
    assert (status, body_other["ok"]) == (200, True)
    assert {held_a, held_b} < set(companion.leases)

    # The held leases survive the refusals and renew in place.
    pre_renew_expires_at = companion.leases[held_a]["expires_at"]
    renewed_status, renewed = companion._lease(
        "req", {"operation": "update", "action": "renew", "ttl_s": 120}, "sess-a", held_a
    )
    assert renewed_status == 200 and renewed["ok"]
    renewed_lease = renewed["result"]["lease"]
    assert renewed_lease["lease_id"] == held_a
    assert renewed_lease["ttl_s"] == 120
    assert renewed_lease["expires_at"] > pre_renew_expires_at

    # Renewing without ttl_s resets to the mode default (30 s), like native renew.
    default_status, default_renewed = companion._lease(
        "req", {"operation": "update", "action": "renew"}, "sess-a", held_a
    )
    assert default_status == 200 and default_renewed["ok"]
    assert default_renewed["result"]["lease"]["ttl_s"] == 30

    # Release is owner-checked like native; wrong session or unknown id is refused.
    wrong_status, wrong = companion._lease(
        "req", {"operation": "release", "lease_id": held_a}, "sess-b", held_a
    )
    assert wrong_status == 409 and wrong["error"]["code"] == "lease_owner_mismatch"
    missing_status, missing = companion._lease(
        "req", {"operation": "release", "lease_id": "no-such-lease"}, "sess-a", None
    )
    assert missing_status == 409 and missing["error"]["code"] == "lease_expired"

    # Release everything the held sessions own, then the desktop acquire succeeds.
    for lease_id, session in (
        (held_a, "sess-a"),
        (held_b, "sess-b"),
        (body_other["result"]["lease_id"], "sess-c"),
    ):
        status, released = companion._lease(
            "req", {"operation": "release", "lease_id": lease_id}, session, lease_id
        )
        assert status == 200 and released["ok"]
    assert companion.leases == {}
    status, body_desktop = acquire("input", "com.example.Notes", session="sess-c")
    assert (status, body_desktop["ok"]) == (200, True)
    assert body_desktop["result"]["lease"]["mode"] == "input"


@pytest.mark.asyncio
async def test_a_normalized_miss_cannot_pass_on_correct_legacy_pixels(
    bench_script: ModuleType, isolated_env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Corrupt only the native hit point after dispatch; keep OK receipts and x/y."""
    apply = bench_script.FakeCompanion._apply_tabs_action
    misses = []

    def miss(self: Any, app_id: str, action: dict[str, Any]) -> None:
        if app_id == bench_scenarios.APP_TABS and action.get("kind") == "click":
            misses.append((action.get("u"), action.get("v")))
            action = {**action, "u": 0.9, "v": 0.9}
        apply(self, app_id, action)

    monkeypatch.setattr(bench_script.FakeCompanion, "_apply_tabs_action", miss)
    run = await bench_script.run_bench(
        scenarios=["command_small_target_click"],
        workdir=isolated_env / "home",
        receipts_dir=isolated_env / "receipts",
    )
    assert misses and all(u is not None and v is not None for u, v in misses)
    row = _rows(run.receipt)["command_small_target_click"]
    assert run.exit_code == 1 and row["status"] == "failed"
    # Even if the planner retries via AX and switches the tab, the original
    # click failed and the measured one-click contract must turn red.
    assert "unexpected ref command steps" in row["notes"], row


def test_focusing_a_fixture_requires_the_same_turn_lease(
    bench_script: ModuleType, tmp_path: Path
) -> None:
    companion = bench_script.FakeCompanion(tmp_path)
    target = {"app_id": bench_scenarios.APP_MAIL}
    _, acquired = companion._lease(
        "lease",
        {"operation": "acquire", "mode": "input", "target": target},
        "owner",
        None,
        turn_id="first",
    )
    status, refused = companion._dispatch(
        "/apps",
        {"operation": "focus", "target": target},
        "focus",
        "owner",
        acquired["result"]["lease_id"],
        "desktop",
        turn_id="second",
    )
    assert status == 409 and refused["error"]["code"] == "lease_required"
    assert companion.frontmost_app_id == bench_scenarios.APP_NOTES
    assert not companion.focus_changes
