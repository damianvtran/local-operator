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
    raw_referrers = [{"referrer": f"site-{i}", "count": i, "uniques": i // 2} for i in range(15)]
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

    with mock.patch("urllib.request.urlopen", side_effect=[error_503, ok_response]) as mocked_open:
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
    monkeypatch.delenv("METRICS_TRAFFIC_TOKEN", raising=False)
    rc = metrics.main([])
    assert rc != 0
    assert "GITHUB_TOKEN" in capsys.readouterr().err


PRIOR_VIEWS = [_day("2026-11-01", 10, 4), _day("2026-11-02", 12, 6)]
PRIOR_CLONES = [_day("2026-11-01", 50, 8), _day("2026-11-02", 60, 9)]
PRIOR_REFERRERS = [{"referrer": "github.com", "count": 30, "views": 30, "uniques": 20}]


def _prior_snapshot(tmp_path: Any) -> tuple[Any, Any]:
    prior = {
        "schema_version": 1,
        "updated_at": "2026-11-02T00:00:00Z",
        "traffic_views": PRIOR_VIEWS,
        "traffic_clones": PRIOR_CLONES,
        "referrers": PRIOR_REFERRERS,
        "stars_total": 230,
        "stars_by_repo": {"damianvtran/local-operator": 230},
    }
    existing_path = tmp_path / "existing.json"
    existing_path.write_text(json.dumps(prior))
    output_path = tmp_path / "out" / "next.json"
    return existing_path, output_path


def _mock_github(
    monkeypatch: pytest.MonkeyPatch,
    traffic_forbidden_urls: set[str],
    forbidden_status: int = 403,
) -> list[tuple[str, str | None]]:
    """Mock urllib.request.urlopen recording (url, token) and returning canned payloads."""
    calls: list[tuple[str, str | None]] = []

    def fake_urlopen(request: Any, timeout: int = 0) -> Any:
        url = request.full_url
        auth = request.get_header("Authorization") or ""
        token = auth.removeprefix("Bearer ") if auth.startswith("Bearer ") else None
        calls.append((url, token))
        status_to_forbid = (
            forbidden_status
            if any(url.endswith(suffix) for suffix in traffic_forbidden_urls)
            else None
        )
        if status_to_forbid is not None:
            raise urllib.error.HTTPError(
                url,
                status_to_forbid,
                "Forbidden",
                email.message.Message(),
                io.BytesIO(b'{"message": "Resource not accessible by integration"}'),
            )
        if url.endswith("/traffic/views"):
            payload: Any = {
                "views": [{"timestamp": "2026-12-24T00:00:00Z", "count": 40, "uniques": 20}]
            }
        elif url.endswith("/traffic/clones"):
            payload = {
                "clones": [{"timestamp": "2026-12-24T00:00:00Z", "count": 70, "uniques": 15}]
            }
        elif url.endswith("/traffic/popular/referrers"):
            payload = [{"referrer": "news.ycombinator.com", "count": 99, "uniques": 50}]
        elif url.endswith("/repos/damianvtran/local-operator"):
            payload = {"stargazers_count": 240}
        elif url.endswith("/repos/damianvtran/local-operator-ui"):
            payload = {"stargazers_count": 28}
        elif url.endswith("/repos/damianvtran/local-operator-docs"):
            payload = {"stargazers_count": 2}
        else:
            raise AssertionError(f"Unexpected URL {url}")
        resp = mock.MagicMock()
        resp.__enter__.return_value.read.return_value = json.dumps(payload).encode()
        return resp

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    monkeypatch.setattr(metrics.time, "sleep", lambda s: None)
    return calls


def test_main_uses_traffic_token_for_traffic_and_github_token_for_metadata(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Any, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("GITHUB_TOKEN", "gh_meta_token_111")
    monkeypatch.setenv("METRICS_TRAFFIC_TOKEN", "traffic_user_token_222")
    _, out_path = _prior_snapshot(tmp_path)
    monkeypatch.setenv("GITHUB_TRAFFIC_OUTPUT", str(out_path))
    monkeypatch.delenv("METRICS_EXISTING_PATH", raising=False)

    calls = _mock_github(monkeypatch, set())
    assert metrics.main([]) == 0

    traffic_calls = [c for c in calls if "/traffic/" in c[0]]
    meta_calls = [c for c in calls if "/traffic/" not in c[0]]
    assert len(traffic_calls) == 3
    assert len(meta_calls) == 3
    assert all(tok == "traffic_user_token_222" for _, tok in traffic_calls)
    assert all(tok == "gh_meta_token_111" for _, tok in meta_calls)

    snap = json.loads(out_path.read_text())
    assert snap["traffic_views"] == [_day("2026-12-24", 40, 20)]
    assert snap["referrers"][0]["referrer"] == "news.ycombinator.com"
    assert snap["stars_total"] == 240
    out = capsys.readouterr()
    assert "traffic_user_token_222" not in out.out + out.err
    assert "gh_meta_token_111" not in out.out + out.err


@pytest.mark.parametrize("traffic_token_env", [None, "", "   "])
def test_main_traffic_token_falls_back_to_github_token(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Any, traffic_token_env: str | None
) -> None:
    monkeypatch.setenv("GITHUB_TOKEN", "gh_fallback_token_333")
    if traffic_token_env is None:
        monkeypatch.delenv("METRICS_TRAFFIC_TOKEN", raising=False)
    else:
        monkeypatch.setenv("METRICS_TRAFFIC_TOKEN", traffic_token_env)
    out_path = tmp_path / "next.json"
    monkeypatch.setenv("GITHUB_TRAFFIC_OUTPUT", str(out_path))
    monkeypatch.delenv("METRICS_EXISTING_PATH", raising=False)

    calls = _mock_github(monkeypatch, set())
    assert metrics.main([]) == 0
    traffic_calls = [c for c in calls if "/traffic/" in c[0]]
    assert len(traffic_calls) == 3
    assert all(tok == "gh_fallback_token_333" for _, tok in traffic_calls)


@pytest.mark.parametrize(
    "forbidden_endpoints",
    [
        {"/traffic/views"},
        {"/traffic/clones"},
        {"/traffic/popular/referrers"},
        {"/traffic/views", "/traffic/clones", "/traffic/popular/referrers"},
    ],
)
def test_main_403_without_require_traffic_preserves_prior_and_updates_stars(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Any,
    capsys: pytest.CaptureFixture[str],
    forbidden_endpoints: set[str],
) -> None:
    monkeypatch.setenv("GITHUB_TOKEN", "gh_actions_installation_token")
    monkeypatch.delenv("METRICS_TRAFFIC_TOKEN", raising=False)
    existing_path, out_path = _prior_snapshot(tmp_path)
    monkeypatch.setenv("METRICS_EXISTING_PATH", str(existing_path))
    monkeypatch.setenv("GITHUB_TRAFFIC_OUTPUT", str(out_path))

    _mock_github(monkeypatch, forbidden_endpoints)
    rc = metrics.main([])
    assert rc == 0

    snap = json.loads(out_path.read_text())
    assert snap["traffic_views"] == PRIOR_VIEWS, "prior traffic_views must not be wiped"
    assert snap["traffic_clones"] == PRIOR_CLONES, "prior traffic_clones must not be wiped"
    assert snap["referrers"] == PRIOR_REFERRERS, "prior referrers must not be wiped"
    assert snap["stars_total"] == 240
    assert snap["stars_by_repo"] == {
        "damianvtran/local-operator": 240,
        "damianvtran/local-operator-ui": 28,
        "damianvtran/local-operator-docs": 2,
    }
    assert snap["updated_at"] != "2026-11-02T00:00:00Z"

    err = capsys.readouterr().err
    assert "::warning::" in err
    assert "Administration: read" in err
    assert "preserving prior" in err.lower()
    assert "gh_actions_installation_token" not in err


def test_main_403_without_require_traffic_and_no_prior_snapshot_writes_valid_stars(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Any
) -> None:
    monkeypatch.setenv("GITHUB_TOKEN", "gh_actions_token")
    monkeypatch.delenv("METRICS_TRAFFIC_TOKEN", raising=False)
    out_path = tmp_path / "next.json"
    monkeypatch.setenv("GITHUB_TRAFFIC_OUTPUT", str(out_path))
    monkeypatch.setenv("METRICS_EXISTING_PATH", str(tmp_path / "missing.json"))

    _mock_github(monkeypatch, {"/traffic/views"})
    assert metrics.main([]) == 0
    snap = json.loads(out_path.read_text())
    assert snap["traffic_views"] == []
    assert snap["stars_total"] == 240


def test_main_403_with_require_traffic_fails_and_writes_nothing(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Any, capsys: pytest.CaptureFixture[str]
) -> None:
    secret = "gh_secret_traffic_token_987"
    monkeypatch.setenv("GITHUB_TOKEN", secret)
    monkeypatch.setenv("METRICS_TRAFFIC_TOKEN", secret)
    existing_path, out_path = _prior_snapshot(tmp_path)
    monkeypatch.setenv("METRICS_EXISTING_PATH", str(existing_path))
    monkeypatch.setenv("GITHUB_TRAFFIC_OUTPUT", str(out_path))

    _mock_github(monkeypatch, {"/traffic/clones"})
    rc = metrics.main(["--require-traffic"])
    assert rc != 0
    assert not out_path.exists(), "output must not be written on --require-traffic 403"
    assert json.loads(existing_path.read_text())["traffic_views"] == PRIOR_VIEWS
    captured = capsys.readouterr()
    assert "--require-traffic" in captured.err
    assert "403" in captured.err
    assert secret not in captured.out + captured.err


@pytest.mark.parametrize("extra_args", [[], ["--require-traffic"]])
def test_main_401_on_traffic_is_fatal_even_without_require_traffic(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Any,
    capsys: pytest.CaptureFixture[str],
    extra_args: list[str],
) -> None:
    secret = "gh_revoked_user_token_401"
    monkeypatch.setenv("GITHUB_TOKEN", secret)
    monkeypatch.setenv("METRICS_TRAFFIC_TOKEN", secret)
    existing_path, out_path = _prior_snapshot(tmp_path)
    monkeypatch.setenv("METRICS_EXISTING_PATH", str(existing_path))
    monkeypatch.setenv("GITHUB_TRAFFIC_OUTPUT", str(out_path))

    _mock_github(monkeypatch, {"/traffic/views"}, forbidden_status=401)
    assert metrics.main(extra_args) != 0
    assert not out_path.exists()
    err = capsys.readouterr().err
    assert "401" in err
    assert secret not in err


def test_fetch_json_raises_typed_http_error_with_status(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(metrics.time, "sleep", lambda s: None)
    err = urllib.error.HTTPError(
        "https://api.github.com/x",
        403,
        "Forbidden",
        email.message.Message(),
        io.BytesIO(b"Resource not accessible by integration"),
    )
    with mock.patch("urllib.request.urlopen", side_effect=err):
        with pytest.raises(metrics.GitHubHTTPError) as exc_info:
            metrics.fetch_json(
                "https://api.github.com/repos/damianvtran/local-operator/traffic/views",
                token="tok",
            )
    assert exc_info.value.status == 403
    assert exc_info.value.path == "/repos/damianvtran/local-operator/traffic/views"
