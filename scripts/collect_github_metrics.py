#!/usr/bin/env python3
"""Collect GitHub traffic and star metrics into a rolling JSON snapshot.

WHY THIS EXISTS
---------------
GitHub's Traffic API only exposes a rolling 14-day window and requires
``Administration: read`` — a scope Actions' installation ``GITHUB_TOKEN``
cannot hold — while ``agent-server`` needs long-lived views/clones history and
current star counts from public ``raw.githubusercontent.com`` without tokens.
Traffic reads therefore use ``METRICS_TRAFFIC_TOKEN`` (falling back to
``GITHUB_TOKEN``) and merge into a rolling ``MAX_HISTORY_DAYS`` history, while
star counts use ``GITHUB_TOKEN``. On HTTP 403 from Traffic (without
``--require-traffic``), prior traffic/referrer series are preserved so stars
still update and stored history is never wiped by an unauthorized token.

Stdlib only so it runs on a bare ``ubuntu-latest`` ``python3`` with no install.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from typing import Any

API_BASE = "https://api.github.com"
CORE_REPO = "damianvtran/local-operator"
STAR_REPOS = (
    CORE_REPO,
    "damianvtran/local-operator-ui",
    "damianvtran/local-operator-docs",
)
MAX_HISTORY_DAYS = 400
MAX_REFERRERS = 10
REQUEST_TIMEOUT_S = 20
RETRY_BACKOFF_S = (5, 15)


def _non_negative_int(value: Any, field: str) -> int:
    # bool is an int subclass in Python; rejecting it avoids True -> 1 silent coercion.
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"Expected non-negative integer for {field}")
    return value


def _day_entry(date: Any, count: Any, uniques: Any) -> dict[str, Any]:
    if not isinstance(date, str) or not date:
        raise ValueError("Expected non-empty string date in daily traffic entry")
    return {
        "date": date,
        "count": _non_negative_int(count, "count"),
        "uniques": _non_negative_int(uniques, "uniques"),
    }


def normalize_traffic_days(payload: dict[str, Any], key: str) -> list[dict[str, Any]]:
    """Normalize a GitHub Traffic views/clones payload into sorted daily rows."""
    if not isinstance(payload, dict):
        raise ValueError("Traffic payload must be a JSON object")
    rows = payload.get(key)
    if not isinstance(rows, list):
        raise ValueError(f"Traffic payload is missing list field {key!r}")

    days: list[dict[str, Any]] = []
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError(f"Traffic entry in {key!r} must be an object")
        ts = row.get("timestamp")
        if not isinstance(ts, str) or not ts:
            raise ValueError(f"Traffic entry in {key!r} is missing timestamp")
        try:
            dt = datetime.fromisoformat(ts.replace("Z", "+00:00"))
        except ValueError:
            raise ValueError(f"Invalid traffic timestamp format in {key!r}") from None
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        day = dt.astimezone(timezone.utc).date().isoformat()
        days.append(_day_entry(day, row.get("count"), row.get("uniques")))

    days.sort(key=lambda item: item["date"])
    return days


def merge_daily_series(
    existing: list[dict[str, Any]],
    incoming: list[dict[str, Any]],
    max_days: int = MAX_HISTORY_DAYS,
) -> list[dict[str, Any]]:
    """Merge daily rows by date (incoming wins), sorted ascending and capped to newest.

    Older dates present only in ``existing`` survive until pushed out by newer
    dates beyond ``max_days``; only the excess tail of unique dates is dropped.
    Re-merging the same ``incoming`` batch yields an identical result.
    """
    by_date: dict[str, dict[str, Any]] = {}
    for source in (existing, incoming):
        if not isinstance(source, list):
            continue
        for item in source:
            if not isinstance(item, dict):
                continue
            try:
                entry = _day_entry(item.get("date"), item.get("count"), item.get("uniques"))
            except ValueError:
                # Never let a malformed historical row block fresh metrics collection.
                continue
            by_date[entry["date"]] = entry

    merged = [by_date[d] for d in sorted(by_date)]
    if max_days <= 0:
        return []
    return merged[-max_days:]


def build_snapshot(
    existing: dict[str, Any] | None,
    traffic_views: list[dict[str, Any]],
    traffic_clones: list[dict[str, Any]],
    referrers: list[dict[str, Any]],
    stars_by_repo: dict[str, int],
    now_iso: str,
) -> dict[str, Any]:
    """Build the JSON snapshot schema consumed by ``agent-server`` user metrics.

    ``referrers`` carries both ``count`` and ``views`` (equal values) alongside
    ``uniques`` so consumers keyed on either field name parse the same numbers.
    """
    prior = existing if isinstance(existing, dict) else {}
    prior_views = prior.get("traffic_views")
    prior_clones = prior.get("traffic_clones")

    if referrers is None:
        referrers = []
    if not isinstance(referrers, list):
        raise ValueError("Referrers payload must be a list")

    referrer_rows: list[dict[str, Any]] = []
    for item in referrers:
        if not isinstance(item, dict) or not isinstance(item.get("referrer"), str):
            raise ValueError("Each referrer entry must be an object with a string referrer")
        count = _non_negative_int(item.get("count"), "referrer count")
        uniques = _non_negative_int(item.get("uniques"), "referrer uniques")
        referrer_rows.append(
            {
                "referrer": item["referrer"],
                "count": count,
                "uniques": uniques,
                "views": count,
            }
        )
    # Stable sort keeps GitHub's relative order among equal-count referrers.
    referrer_rows.sort(key=lambda row: row["count"], reverse=True)
    top_referrers = referrer_rows[:MAX_REFERRERS]

    clean_stars: dict[str, int] = {}
    for repo, stars in (stars_by_repo or {}).items():
        clean_stars[str(repo)] = _non_negative_int(stars, f"stars for {repo}")

    return {
        "schema_version": 1,
        "updated_at": now_iso,
        "traffic_views": merge_daily_series(
            prior_views if isinstance(prior_views, list) else [],
            traffic_views,
            MAX_HISTORY_DAYS,
        ),
        "traffic_clones": merge_daily_series(
            prior_clones if isinstance(prior_clones, list) else [],
            traffic_clones,
            MAX_HISTORY_DAYS,
        ),
        "referrers": top_referrers,
        "stars_total": clean_stars.get(CORE_REPO, 0),
        "stars_by_repo": clean_stars,
    }


class GitHubHTTPError(RuntimeError):
    """HTTP failure from the GitHub API carrying status and path, never secrets."""

    def __init__(self, status: int, path: str) -> None:
        self.status = status
        self.path = path
        super().__init__(f"GitHub API request failed with HTTP {status} for {path}")


def fetch_json(url: str, token: str | None = None) -> Any:
    """GET JSON from GitHub with bounded retries and secret-safe errors.

    Raises ``GitHubHTTPError`` (a ``RuntimeError`` subclass) on HTTP status
    errors so callers can branch on ``status`` (e.g. 403 vs 401) without parsing
    strings. Only status code and URL path are reported — never the token,
    Authorization header, response body, or request object repr.
    """
    headers = {
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
        "User-Agent": "local-operator-metrics-snapshot",
    }
    if token:
        headers["Authorization"] = f"Bearer {token}"

    path = urllib.parse.urlsplit(url).path or "/"
    for attempt in range(len(RETRY_BACKOFF_S) + 1):
        request = urllib.request.Request(url, headers=headers, method="GET")
        try:
            with urllib.request.urlopen(request, timeout=REQUEST_TIMEOUT_S) as response:
                raw = response.read()
            try:
                return json.loads(raw.decode("utf-8"))
            except (UnicodeDecodeError, ValueError):
                raise RuntimeError(f"GitHub API returned invalid JSON for {path}") from None
        except urllib.error.HTTPError as exc:
            status = exc.code
            exc.close()
            if (status == 429 or 500 <= status < 600) and attempt < len(RETRY_BACKOFF_S):
                time.sleep(RETRY_BACKOFF_S[attempt])
                continue
            raise GitHubHTTPError(status, path) from None
        except (urllib.error.URLError, TimeoutError) as exc:
            # URLError covers connection resets; never include exc.reason verbatim in
            # case a custom handler embedded request metadata in it.
            del exc
            if attempt < len(RETRY_BACKOFF_S):
                time.sleep(RETRY_BACKOFF_S[attempt])
                continue
            raise RuntimeError(f"GitHub API request failed with network error for {path}") from None

    raise RuntimeError(f"GitHub API request failed for {path}")  # pragma: no cover


def _load_existing(path: str | None) -> dict[str, Any]:
    fallback: dict[str, Any] = {"traffic_views": [], "traffic_clones": []}
    if not path or not os.path.isfile(path):
        return fallback
    try:
        with open(path, encoding="utf-8") as handle:
            data = json.load(handle)
    except (OSError, ValueError):
        return fallback
    return data if isinstance(data, dict) else fallback


def _fetch_traffic(
    traffic_token: str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[Any]]:
    views_payload = fetch_json(f"{API_BASE}/repos/{CORE_REPO}/traffic/views", token=traffic_token)
    clones_payload = fetch_json(f"{API_BASE}/repos/{CORE_REPO}/traffic/clones", token=traffic_token)
    referrers_payload = fetch_json(
        f"{API_BASE}/repos/{CORE_REPO}/traffic/popular/referrers", token=traffic_token
    )
    if not isinstance(referrers_payload, list):
        raise RuntimeError("GitHub referrers response was not a JSON array")
    return (
        normalize_traffic_days(views_payload, "views"),
        normalize_traffic_days(clones_payload, "clones"),
        referrers_payload,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Collect GitHub traffic and stars into a JSON snapshot."
    )
    parser.add_argument(
        "--require-traffic",
        action="store_true",
        help="Exit non-zero without writing a snapshot if Traffic API returns HTTP 403.",
    )
    args = parser.parse_args(argv)

    github_token = os.environ.get("GITHUB_TOKEN", "").strip()
    if not github_token:
        print(
            "Error: GITHUB_TOKEN environment variable is required for repository metadata.",
            file=sys.stderr,
        )
        return 2
    traffic_token = os.environ.get("METRICS_TRAFFIC_TOKEN", "").strip() or github_token

    output_path = os.environ.get("GITHUB_TRAFFIC_OUTPUT") or "github-metrics.json"
    existing = _load_existing(os.environ.get("METRICS_EXISTING_PATH"))

    traffic_forbidden = False
    try:
        traffic_views, traffic_clones, referrers = _fetch_traffic(traffic_token)
    except GitHubHTTPError as exc:
        # 401 (bad/revoked token) and other statuses stay fatal. Only 403 means
        # the token type lacks Administration: read on Traffic endpoints.
        if exc.status != 403:
            print(
                f"Error: Traffic API request failed with HTTP {exc.status} for {exc.path}.",
                file=sys.stderr,
            )
            return 1
        if args.require_traffic:
            print(
                "Error: GitHub Traffic API returned HTTP 403 (token lacks Administration: read) "
                f"for {exc.path} and --require-traffic is set; snapshot not written.",
                file=sys.stderr,
            )
            return 3
        print(
            "::warning::GitHub Traffic API returned HTTP 403: GITHUB_TOKEN / "
            "METRICS_TRAFFIC_TOKEN (Actions installation token) lacks Traffic API "
            "Administration: read; preserving prior traffic_views, traffic_clones and "
            "referrers series and refreshing stars only.",
            file=sys.stderr,
        )
        traffic_forbidden = True
        traffic_views, traffic_clones, referrers = [], [], []

    stars_by_repo: dict[str, int] = {}
    for repo in STAR_REPOS:
        repo_info = fetch_json(f"{API_BASE}/repos/{repo}", token=github_token)
        if not isinstance(repo_info, dict):
            raise RuntimeError(f"Repository metadata response for {repo} was not an object")
        stars_by_repo[repo] = _non_negative_int(
            repo_info.get("stargazers_count"), f"stargazers_count for {repo}"
        )

    now_iso = datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")
    snapshot = build_snapshot(
        existing=existing,
        traffic_views=traffic_views,
        traffic_clones=traffic_clones,
        referrers=referrers,
        stars_by_repo=stars_by_repo,
        now_iso=now_iso,
    )
    if traffic_forbidden:
        # Preserve prior traffic/referrer payloads verbatim (never rebuild them
        # from the empty [] placeholders above, which would wipe stored history).
        for key in ("traffic_views", "traffic_clones", "referrers"):
            prior_value = existing.get(key)
            if prior_value is not None and isinstance(prior_value, list):
                snapshot[key] = prior_value

    # Atomic replace in the destination directory avoids readers ever seeing a
    # half-written JSON file (and keeps os.replace on the same filesystem).
    abs_output = os.path.abspath(output_path)
    os.makedirs(os.path.dirname(abs_output), exist_ok=True)
    tmp_path = f"{abs_output}.{os.getpid()}.tmp"
    try:
        with open(tmp_path, "w", encoding="utf-8") as handle:
            json.dump(snapshot, handle, indent=2, sort_keys=True)
            handle.write("\n")
        os.replace(tmp_path, abs_output)
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)

    print(
        f"Wrote GitHub metrics snapshot to {output_path} "
        f"(views_days={len(snapshot['traffic_views'])}, "
        f"clones_days={len(snapshot['traffic_clones'])}, "
        f"stars_total={snapshot['stars_total']})."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
