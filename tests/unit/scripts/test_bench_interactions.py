"""Test the monitor at its input/output boundary without starting a server."""

import json
import os
import signal
import sys
from types import SimpleNamespace

import pytest

from scripts import bench_interactions as bench


def test_rotated_logs_window_and_redaction(tmp_path):
    send = {"at": 1000, "op": "send", "status": 200, "ms": 12, "id": "private"}
    filename = tmp_path / "desktop-interactions.log"
    (tmp_path / (filename.name + ".1")).write_text(json.dumps(send) + "\n")
    filename.write_text(
        "\n".join(
            json.dumps(send | change)
            for change in (
                {"at": 999},
                {"at": 4601},
                {"ms": -2},
                {"ms": float("nan")},
                {"op": "private"},
                {"ms": 1001},
            )
        )
        + '\n{"partial":'
    )
    (tmp_path / "mobile-requests.log").write_text(
        json.dumps(
            {
                "method": "POST",
                "path": "/api/sessions/start",
                "at": 2000,
                "ms": 30001,
                "status": 409,
                "id": "private",
            }
        )
    )
    (tmp_path / "mobile-requests.log.1").write_text(
        json.dumps(
            {
                "method": "GET",
                "path": "/api/sessions/{session_id:str}/events",
                "at": 2000,
                "ms": 14,
                "status": None,
            }
        )
    )
    result = bench.report(bench.passive(4600, 1, (tmp_path,)), 5)
    assert result["metrics"]["mobile_events"]["interrupted"] == 1
    assert result["metrics"]["send"]["n"] == 2
    assert result["metrics"]["send"]["p95_ms"] is None
    assert result["metrics"]["send"]["over_1s"] == 1
    assert result["metrics"]["mobile_start"]["over_20s"] == 1
    assert result["regressions"] == ["mobile_start:failure", "mobile_start:slow", "send:slow"]
    assert "private" not in json.dumps(result)


def test_receipts_group_paint_e2e_by_surface_with_budget_counts(tmp_path):
    base = 5000
    rows = [
        {"at": base, "op": "receipt", "surface": "desktop", "paint_e2e_ms": 100.0},
        {"at": base, "op": "receipt", "surface": "desktop", "paint_e2e_ms": 320.0},
        {"at": base, "op": "receipt", "surface": "relay-web", "paint_e2e_ms": 180.0},
        {"at": base, "op": "receipt", "surface": "relay-web", "paint_e2e_ms": 300.0},
        {"at": base, "op": "receipt", "paint_e2e_ms": 250.0},  # unlabelled legacy row
        # An unknown/labelled-as-free-text surface is not trusted as a label.
        {"at": base, "op": "receipt", "surface": "free text", "paint_e2e_ms": 260.0},
        # Out of the reporting window.
        {"at": base - 9000, "op": "receipt", "surface": "desktop", "paint_e2e_ms": 5.0},
        {"at": base, "op": "receipt", "surface": "desktop"},  # no derived paint total
        {"at": base, "op": "switch", "surface": "desktop", "ms": 10},  # not a receipt
    ]
    (tmp_path / "desktop-interactions.log").write_text(
        "\n".join(json.dumps(r) for r in rows) + "\n"
    )
    (tmp_path / "desktop-interactions.log.1").write_text(
        json.dumps({"at": base, "op": "receipt", "surface": "native", "paint_e2e_ms": 42.0}) + "\n"
    )
    report = bench.receipt_report(bench.receipts(base + 1, 1, (tmp_path,)))
    assert report["desktop"] == {
        "n": 2,
        "p50_ms": 210.0,
        "p90_ms": 320.0,
        "max_ms": 320.0,
        "at_least_300_ms": 1,
    }
    assert report["relay-web"] == {
        "n": 2,
        "p50_ms": 240.0,
        "p90_ms": 300.0,
        "max_ms": 300.0,
        "at_least_300_ms": 1,
    }
    assert report["native"] == {
        "n": 1,
        "p50_ms": 42.0,
        "p90_ms": 42.0,
        "max_ms": 42.0,
        "at_least_300_ms": 0,
    }
    assert report["unlabelled"]["n"] == 2 and report["unlabelled"]["p50_ms"] == 255.0


def test_receipts_mode_prints_surface_table(monkeypatch, capsys, tmp_path):
    (tmp_path / "desktop-interactions.log").write_text(
        json.dumps({"at": 5000, "op": "receipt", "surface": "relay-web", "paint_e2e_ms": 120.0})
        + "\n"
    )
    monkeypatch.setattr(sys, "argv", ["benchmark", "--receipts", "--hours", "1"])
    monkeypatch.setattr(bench, "log_dirs", lambda: (tmp_path,))
    monkeypatch.setattr(bench.time, "time", lambda: 5001.0)
    assert bench.main() == 0
    out = json.loads(capsys.readouterr().out)
    assert out["mode"] == "receipts" and out["budget_ms"] == 300
    assert out["surfaces"]["relay-web"]["n"] == 1
    assert out["surfaces"]["relay-web"]["p50_ms"] == 120.0


def test_tail_and_failures_are_independent_of_the_median():
    samples: bench.Samples = {"answer": [(10.0, 200)] * 18 + [(1234.0, 200), (60000.0, 504)]}
    result = bench.report(samples, 5)
    metric = result["metrics"]["answer"]
    assert metric["p50_ms"] == 10 and metric["p95_ms"] == 1234
    assert metric["timeouts"] == metric["over_60s"] == metric["failures"] == 1
    assert result["regressions"] == ["answer:deadline", "answer:failure", "answer:slow"]


@pytest.mark.parametrize("rows,code", [([], 2), ([(5, 409)], 2), ([(2, 200)], 0), ([(4, 503)], 1)])
def test_monitor_exit_codes(monkeypatch, capsys, rows, code):
    monkeypatch.setattr(sys, "argv", ["benchmark", "--minimum", "1", "--signal"])
    monkeypatch.setattr(bench, "passive", lambda *_: {"switch": rows})
    assert bench.main() == code
    result = json.loads(capsys.readouterr().out)
    assert set(result) == {"status", "regressions", "insufficient"}
    assert result["status"] == ("ok", "regression", "insufficient")[code]


def test_probe_reaps_late_and_detached_children_even_on_failure(monkeypatch, tmp_path):
    from local_operator.session.runtime import reclaim
    from scripts import bench_desktop_open_attach_fixtures as fixtures
    from scripts.bench_desktop_open_attach import Server

    events = []
    harness = {os.getpid(): "probe"}
    stamp = ""

    async def build(*args):
        return "fixture"

    def start(server):
        nonlocal stamp
        stamp = "LOCAL_OPERATOR_BENCH_OWNER=" + server.env()["LOCAL_OPERATOR_BENCH_OWNER"]
        events.append("start")
        raise SystemExit("boot failed")

    def stop(server):
        events.append("stop")
        # A queued owner launches during shutdown, without a registry row.
        snapshots.extend(
            [
                {101: stamp, 102: stamp, 103: stamp + "-other", 104: "OTHER_" + stamp},
                {101: stamp, 105: stamp},
                {101: stamp},
                {},
            ]
        )
        raise RuntimeError("stop failed")

    snapshots = []
    clock = iter([0, 0.1, 1.1, 1.1, 1.2])
    monkeypatch.setattr(fixtures, "build", build)
    monkeypatch.setattr(Server, "start", start)
    monkeypatch.setattr(Server, "stop", stop)
    monkeypatch.setattr(reclaim, "process_envs", lambda: harness | snapshots.pop(0))
    # PID 102 changed hands between enumeration and signal.
    reused = iter([True, False])

    def environment(pid):
        if pid == 102:
            return stamp.encode() if next(reused) else b""
        return stamp.encode() if pid in (101, 105) else b""

    monkeypatch.setattr(bench, "_environment", environment)
    monkeypatch.setattr(
        bench, "time", SimpleNamespace(monotonic=clock.__next__, sleep=lambda _: None)
    )
    monkeypatch.setattr(os, "kill", lambda pid, sig: events.append((pid, sig)))
    with pytest.raises(RuntimeError, match="stop failed"):
        bench.probe(tmp_path, 1)
    assert not snapshots
    assert events == [
        "start",
        "stop",
        (101, signal.SIGTERM),
        (105, signal.SIGTERM),
        (101, signal.SIGKILL),
    ]


@pytest.mark.parametrize("platform", ["darwin", "linux"])
def test_probe_ignores_argv_and_embedded_environment_observers(monkeypatch, platform):
    from local_operator import procstate
    from local_operator.session.runtime import reclaim

    stamp = b"LOCAL_OPERATOR_BENCH_OWNER=fixture"
    # The flattened table cannot distinguish an observer's argument from
    # the same text embedded in an unrelated variable or a real owner.
    flattened = {os.getpid(): "probe", 101: stamp.decode(), 102: "OTHER=x " + stamp.decode()}
    monkeypatch.setattr(reclaim, "process_envs", lambda: flattened)
    monkeypatch.setattr(bench, "sys", SimpleNamespace(platform=platform, byteorder=sys.byteorder))
    environments = {
        101: b"A=1\0",
        102: b"OTHER=x " + stamp + b" y\0",
        103: stamp + b"\0",
        104: stamp + b"\0LOCAL_OPERATOR_BENCH_OWNER=other\0",
    }
    flattened[104] = stamp.decode() + " LOCAL_OPERATOR_BENCH_OWNER=other"
    if platform == "darwin":
        header = (2).to_bytes(4, sys.byteorder) + b"/bin/test\0\0test\0"

        def block(key):
            pid = key[-1]
            arg = stamp if pid == 101 else b"arg"
            return header + arg + b"\0" + environments[pid] + b"\0" + stamp + b"\0"

        monkeypatch.setattr(procstate, "_sysctl_read", block)
    else:

        def proc_file(path):
            return SimpleNamespace(read_bytes=lambda: environments[int(path.split("/")[2])])

        monkeypatch.setattr(bench, "Path", proc_file)
    monkeypatch.setattr(os, "kill", lambda *_: pytest.fail("signalled an observer"))
    assert bench._owns("fixture", 103)
    bench._reap_detached("fixture")


def test_probe_does_not_report_unreadable_census_as_clean(monkeypatch):
    from local_operator.session.runtime import reclaim

    monkeypatch.setattr(reclaim, "process_envs", lambda: {})
    with pytest.raises(RuntimeError, match="census unavailable"):
        bench._reap_detached("synthetic")


def test_probe_rejects_survivor_without_waiting_forever(monkeypatch):
    from local_operator.session.runtime import reclaim

    stamp = "LOCAL_OPERATOR_BENCH_OWNER=fixture"
    clock = iter([0, 2, 2, 7])
    signals = []
    monkeypatch.setattr(reclaim, "process_envs", lambda: {os.getpid(): "probe", 101: stamp})
    monkeypatch.setattr(bench, "_environment", lambda pid: stamp.encode())
    monkeypatch.setattr(
        bench, "time", SimpleNamespace(monotonic=clock.__next__, sleep=lambda _: None)
    )
    monkeypatch.setattr(os, "kill", lambda pid, sig: signals.append(sig))
    with pytest.raises(RuntimeError, match="still present"):
        bench._reap_detached("fixture")
    assert signals == [signal.SIGTERM, signal.SIGKILL]


@pytest.mark.parametrize("initial_owner", [True, False])
def test_per_sample_cleanup_rechecks_registry_pid(monkeypatch, tmp_path, initial_owner):
    from local_operator.mobile import attach_client
    from scripts import bench_cold_send_http as cold

    signals = []
    ownership = iter([initial_owner, False])
    monkeypatch.setattr(
        attach_client, "find_runtime_record", lambda *_: (SimpleNamespace(pid=101), None)
    )
    monkeypatch.setattr(cold, "time", SimpleNamespace(sleep=lambda _: None))
    monkeypatch.setattr(os, "kill", lambda pid, sig: signals.append(sig) if sig else None)
    cold._kill_runtime(tmp_path, "fixture", owns=lambda pid: next(ownership))
    assert signals == ([signal.SIGTERM] if initial_owner else [])
