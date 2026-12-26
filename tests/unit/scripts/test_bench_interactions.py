"""Test the monitor at its input/output boundary without starting a server."""

import json
import sys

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
