"""Unit tests for `scripts/collect_github_metrics.py`."""

from __future__ import annotations

import email.message
import io
import json
import urllib.error
from datetime import date, timedelta
from typing import Any
from unittest import mock

import pytest

from scripts import collect_github_metrics as metrics


def _day(date: str, count: int = 1, uniques: int = 1) -> dict[str, Any]:
    return {"date": date, "count": count, "uniques": uniques}


def test_normalize_traffic_days_converts_timestamps_to_utc_and_sorts() -> None:
    payload = {
        "views": [
            {"timestamp": "2026-12-20T00:00:00Z", "count": 12, "uniques": 5},
            # 01:00 at +02:00 is 23:00 UTC on Dec 19 (local string prefix is Dec 20).
            {"timestamp": "2026-12-20T01:00:00+02:00", "count": 4, "uniques": 2},
            {"timestamp": "2026-12-21T00:00:00Z", "count": 0, "uniques": 0},
        ]
    }
    result = metrics.normalize_traffic_days(payload, "views")
    assert result == [
        {"date": "2026-12-19", "count": 4, "uniques": 2},
        {"date": "2026-12-20", "count": 12, "uniques": 5},
        {"date": "2026-12-21", "count": 0, "uniques": 0},
    ]


def test_normalize_traffic_days_supports_clones_key() -> None:
    payload = {"clones": [{"timestamp": "2026-12-22T00:00:00Z", "count": 7, "uniques": 3}]}
    assert metrics.normalize_traffic_days(payload, "clones") == [
        {"date": "2026-12-22", "count": 7, "uniques": 3}
    ]


@pytest.mark.parametrize(
    "bad_row",
    [
        {"timestamp": "2026-12-20T00:00:00Z", "count": -1, "uniques": 0},
        {"timestamp": "2026-12-20T00:00:00Z", "count": 1, "uniques": -2},
        {"timestamp": "2026-12-20T00:00:00Z", "uniques": 2},
        {"timestamp": "2026-12-20T00:00:00Z", "count": 2},
        {"count": 2, "uniques": 2},
        {"timestamp": "not-a-timestamp", "count": 2, "uniques": 2},
        {"timestamp": "2026-12-20T00:00:00Z", "count": True, "uniques": 1},
        {"timestamp": "2026-12-20T00:00:00Z", "count": "2", "uniques": 1},
    ],
)
def test_normalize_traffic_days_rejects_invalid_rows(bad_row: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        metrics.normalize_traffic_days({"views": [bad_row]}, "views")


def test_normalize_traffic_days_rejects_missing_key_or_non_list() -> None:
    with pytest.raises(ValueError):
        metrics.normalize_traffic_days({}, "views")
    with pytest.raises(ValueError):
        metrics.normalize_traffic_days({"views": {}}, "views")


def test_merge_daily_series_overlap_overwrites_and_sorts_unsorted_input() -> None:
    existing = [
        _day("2026-12-03", count=3, uniques=2),
        _day("2026-12-01", count=1, uniques=1),
        _day("2026-12-02", count=2, uniques=2),
    ]
    incoming = [
        _day("2026-12-04", count=4, uniques=4),
        _day("2026-12-02", count=20, uniques=9),  # rolling-window day corrected
    ]
    merged = metrics.merge_daily_series(existing, incoming)
    assert merged == [
        _day("2026-12-01", 1, 1),
        _day("2026-12-02", 20, 9),
        _day("2026-12-03", 3, 2),
        _day("2026-12-04", 4, 4),
    ]


def test_merge_daily_series_caps_to_max_days_keeping_newest_and_is_idempotent() -> None:
    base = date(2025, 1, 1)
    existing = [_day((base + timedelta(days=i)).isoformat(), i, i) for i in range(500)]
    incoming = [_day((base + timedelta(days=i)).isoformat(), i + 1000, 1) for i in range(490, 502)]
    incoming.reverse()  # unsorted incoming

    merged = metrics.merge_daily_series(existing, incoming, max_days=400)
    assert len(merged) == 400
    assert merged[0]["date"] == (base + timedelta(days=102)).isoformat()
    assert merged[-1]["date"] == (base + timedelta(days=501)).isoformat()
    assert merged == sorted(merged, key=lambda row: row["date"])

    # Re-merging identical batch must produce byte-for-byte equal output.
    assert metrics.merge_daily_series(merged, incoming, max_days=400) == merged
    # max_days=0 must return [] rather than Python's [-0:] full slice.
    assert metrics.merge_daily_series(existing, incoming, max_days=0) == []


def test_build_snapshot_preserves_dates_beyond_14_day_window() -> None:
    base = date(2026, 11, 1)
    # Run 1 (day 14): covers days 1..14. Run 2 (day 15): 14-day window covers days 2..15,
    # so GitHub no longer returns day 1 — accumulated history must keep day 1.
    first_views = [_day((base + timedelta(days=i)).isoformat(), 10 + i, 5) for i in range(14)]
    first = metrics.build_snapshot(
        None, first_views, first_views, [], {metrics.CORE_REPO: 230}, "2026-11-14T00:00:00Z"
    )
    second_views = [_day((base + timedelta(days=i)).isoformat(), 10 + i, 5) for i in range(1, 15)]
    second = metrics.build_snapshot(
        first, second_views, second_views, [], {metrics.CORE_REPO: 234}, "2026-11-15T00:00:00Z"
    )

    assert len(second["traffic_views"]) == 15
    assert second["traffic_views"][0] == _day("2026-11-01", 10, 5)
    assert second["traffic_clones"][0]["date"] == "2026-11-01"
    assert second["stars_total"] == 234
    assert second["schema_version"] == 1
    assert second["updated_at"] == "2026-11-15T00:00:00Z"
    json.dumps(second)


def test_build_snapshot_handles_invalid_existing_and_maps_referrers_top_10() -> None:
    raw_referrers = [
        {"referrer": f"site-{i}", "count": i, "uniques": i // 2} for i in range(15)
    ]
    stars = {
        "damianvtran/local-operator": 234,
        "damianvtran/local-operator-ui": 12,
        "damianvtran/local-operator-docs": 7,
    }
    snap = metrics.build_snapshot(
        {"traffic_views": "corrupted", "traffic_clones": None},
        [_day("2026-12-24", 5, 2)],
        [],
        raw_referrers,
        stars,
        "2026-12-25T00:00:00Z",
    )
    assert len(snap["traffic_views"]) == 1
    assert snap["traffic_clones"] == []
    assert len(snap["referrers"]) == 10
    assert snap["referrers"][0] == {
        "referrer": "site-14",
        "count": 14,
        "uniques": 7,
        "views": 14,
    }
    for row in snap["referrers"]:
        assert row["count"] == row["views"]
    assert snap["stars_total"] == 234
    assert snap["stars_by_repo"] == stars
    assert json.loads(json.dumps(snap)) == snap


def test_fetch_json_retries_on_5xx_and_succeeds_without_sleep(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sleeps: list[float] = []
    monkeypatch.setattr(metrics.time, "sleep", lambda s: sleeps.append(s))

    error_503 = urllib.error.HTTPError(
        "https://api.github.com/x",
        503,
        "Service Unavailable",
        email.message.Message(),
        io.BytesIO(b"boom"),
    )
    ok_response = mock.MagicMock()
    ok_response.__enter__.return_value.read.return_value = b'{"ok": true}'

    with mock.patch(
        "urllib.request.urlopen", side_effect=[error_503, ok_response]
    ) as mocked_open:
        result = metrics.fetch_json("https://api.github.com/x", token="tok_123")

    assert result == {"ok": True}
    assert sleeps == [5]
    assert mocked_open.call_count == 2
    request = mocked_open.call_args_list[0][0][0]
    assert request.get_header("Authorization") == "Bearer tok_123"
    assert request.get_header("Accept") == "application/vnd.github+json"
    assert request.get_header("X-github-api-version") == "2022-11-28"


@pytest.mark.parametrize("status", [403, 404, 429, 500])
def test_fetch_json_error_never_leaks_token(status: int, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(metrics.time, "sleep", lambda s: None)
    secret_token = "ghp_SUPER_SECRET_TOKEN_999"
    err = urllib.error.HTTPError(
        f"https://api.github.com/repos/x?token={secret_token}",
        status,
        f"Forbidden {secret_token}",
        email.message.Message(),
        io.BytesIO(secret_token.encode()),
    )
    with mock.patch("urllib.request.urlopen", side_effect=err):
        with pytest.raises(RuntimeError) as exc_info:
            metrics.fetch_json("https://api.github.com/repos/x", token=secret_token)
    message = str(exc_info.value)
    assert secret_token not in message
    assert str(status) in message
    assert "/repos/x" in message


def test_main_requires_token(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.delenv("GITHUB_TOKEN", raising=False)
    rc = metrics.main()
    assert rc != 0
    assert "GITHUB_TOKEN" in capsys.readouterr().err
