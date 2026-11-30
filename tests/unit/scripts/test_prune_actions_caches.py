"""Unit tests for `scripts/prune_actions_caches.py` and `cache-maintenance.yml`."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
import yaml

from scripts import prune_actions_caches as pac

REPO_ROOT = Path(__file__).resolve().parents[3]
NOW = datetime(2026, 11, 30, 22, 0, 0, tzinfo=timezone.utc)
NOW_S = NOW.timestamp()
MB = 1024 * 1024


def _iso_ago(hours: float) -> str:
    return (NOW - timedelta(hours=hours)).strftime("%Y-%m-%dT%H:%M:%SZ")


def test_cache_family_normalizes_uv_test_cache_mobile_web_and_node_keys() -> None:
    assert (
        pac.cache_family(
            "setup-uv-1-x86_64-unknown-linux-gnu-3.13.18-36c5acf02510f55a5e0b5554b540ce158d15fb2e"
        )
        == "setup-uv-1-x86_64-unknown-linux-gnu-3.13.18"
    )
    assert (
        pac.cache_family("test-cache-v1-linux-py3.13-4990b159742c-46511063903")
        == "test-cache-v1-linux-py3.13"
    )
    assert (
        pac.cache_family(
            "mobile-web-dist-v2-a91df5aed2ab366f5a2eddc73f7a8036b85913011a8314d8ccc67930a8cedabf"
        )
        == "mobile-web-dist-v2"
    )
    assert (
        pac.cache_family(
            "node-cache-Linux-x64-pnpm-812a3bad19161f1d1fd423f4ea563c7e88c9022432f17242d5df3a4b"
        )
        == "node-cache-Linux-x64-pnpm"
    )
    assert pac.is_tag_ref("refs/tags/v0.113.39") is True
    assert pac.is_tag_ref("refs/heads/main") is False
    assert pac.pull_request_number("refs/pull/4707/merge") == 4707
    assert pac.pull_request_number("refs/heads/main") is None


def test_plan_cache_prune_enforces_legacy_tag_pr_and_main_generation_bounds() -> None:
    caches = [
        # Legacy pip cache (461 MB) -> deleted immediately regardless of age
        {
            "id": 1,
            "key": "setup-python-Linux-x64-26.04-Ubuntu-python-3.12.16-pip-74179e4e5139",
            "ref": "refs/heads/main",
            "size_in_bytes": 461 * MB,
            "last_accessed_at": _iso_ago(1),
        },
        # 3 generations of uv cache on main -> newest 2 kept, oldest deleted
        {
            "id": 2,
            "key": "setup-uv-1-x86_64-unknown-linux-gnu-3.13.18-aaaaaaaaaaaa",
            "ref": "refs/heads/main",
            "size_in_bytes": 10 * MB,
            "last_accessed_at": _iso_ago(1),
        },
        {
            "id": 3,
            "key": "setup-uv-1-x86_64-unknown-linux-gnu-3.13.18-bbbbbbbbbbbb",
            "ref": "refs/heads/main",
            "size_in_bytes": 10 * MB,
            "last_accessed_at": _iso_ago(5),
        },
        {
            "id": 4,
            "key": "setup-uv-1-x86_64-unknown-linux-gnu-3.13.18-cccccccccccc",
            "ref": "refs/heads/main",
            "size_in_bytes": 10 * MB,
            "last_accessed_at": _iso_ago(12),
        },
        # Closed PR vs open fresh PR vs open stale PR (>48h)
        {
            "id": 5,
            "key": "mobile-web-dist-v2-111111111111",
            "ref": "refs/pull/4703/merge",
            "size_in_bytes": 2 * MB,
            "last_accessed_at": _iso_ago(2),
        },
        {
            "id": 6,
            "key": "mobile-web-dist-v2-222222222222",
            "ref": "refs/pull/4715/merge",
            "size_in_bytes": 2 * MB,
            "last_accessed_at": _iso_ago(3),
        },
        {
            "id": 7,
            "key": "mobile-web-dist-v2-333333333333",
            "ref": "refs/pull/4716/merge",
            "size_in_bytes": 2 * MB,
            "last_accessed_at": _iso_ago(72),
        },
        # Immutable tag (>12h) deleted
        {
            "id": 8,
            "key": "setup-uv-1-x86_64-unknown-linux-gnu-3.12.16-dddddddddddd",
            "ref": "refs/tags/v0.113.38",
            "size_in_bytes": 10 * MB,
            "last_accessed_at": _iso_ago(24),
        },
    ]

    plan = pac.plan_cache_prune(
        caches,
        now_s=NOW_S,
        keep_main_per_family=2,
        purge_prefixes=("setup-python-",),
        open_pull_requests={4715, 4716},
    )
    reasons = {int(d.cache["id"]): d.reason for d in plan.deletions}
    assert reasons == {
        1: "legacy-prefix",
        4: "superseded-main",
        5: "closed-pr",
        7: "stale-branch",
        8: "immutable-tag",
    }
    assert plan.after_count == 3


def test_quota_safety_valve_protects_newest_main_entry_and_cli_rejects_bad_values() -> None:
    caches = [
        {
            "id": 10,
            "key": "test-cache-v1-linux-py3.13-aaaa-100001",
            "ref": "refs/heads/main",
            "size_in_bytes": 400 * MB,
            "last_accessed_at": _iso_ago(1),
        },
        {
            "id": 11,
            "key": "test-cache-v1-linux-py3.13-bbbb-100000",
            "ref": "refs/heads/main",
            "size_in_bytes": 400 * MB,
            "last_accessed_at": _iso_ago(6),
        },
        {
            "id": 12,
            "key": "mobile-web-dist-v2-ffffffffffff",
            "ref": "refs/pull/4720/merge",
            "size_in_bytes": 400 * MB,
            "last_accessed_at": _iso_ago(2),
        },
    ]
    plan = pac.plan_cache_prune(
        caches,
        now_s=NOW_S,
        keep_main_per_family=2,
        max_total_mb=500,
        open_pull_requests={4720},
    )
    reasons = {int(d.cache["id"]): d.reason for d in plan.deletions}
    assert reasons == {
        12: "quota-pressure-branch",
        11: "quota-pressure-main-older",
    }
    assert plan.after_bytes == 400 * MB

    parser = pac.build_parser()
    for bad in (
        ["--keep-main-per-family", "0"],
        ["--keep-main-per-family", "bad"],
        ["--tag-max-age-hours", "-1"],
        ["--branch-max-age-hours", "nan"],
        ["--max-total-mb", "inf"],
    ):
        with pytest.raises(SystemExit):
            parser.parse_args(bad)


def test_list_all_caches_deduplicates_and_list_open_prs_fails_closed_when_truncated() -> None:
    pages = [
        {"actions_caches": [{"id": i} for i in range(1, 101)]},
        {"actions_caches": [{"id": 100}, {"id": 101}]},
    ]
    idx = 0

    def fetch_dup(_url: str, _tok: str, _method: str) -> object:
        nonlocal idx
        out = pages[idx]
        idx += 1
        return out

    deduped = pac.list_all_caches("o/r", "tok", fetch_fn=fetch_dup)
    assert len(deduped) == 101

    def fetch_full_pages(_url: str, _tok: str, _method: str) -> object:
        return [{"number": i} for i in range(1, 101)]

    assert pac.list_open_prs("o/r", "tok", fetch_fn=fetch_full_pages) is None


def test_extension_workflow_uses_uv_instead_of_legacy_pip_cache_and_gc_workflow_valid() -> None:
    ext = yaml.safe_load((REPO_ROOT / ".github/workflows/extension.yml").read_text("utf-8"))
    steps = ext["jobs"]["build"]["steps"]
    for step in steps:
        if str(step.get("uses", "")).startswith("actions/setup-python"):
            assert (step.get("with") or {}).get("cache") != "pip"
    assert any(str(s.get("uses", "")).startswith("astral-sh/setup-uv") for s in steps)

    gc = yaml.safe_load((REPO_ROOT / ".github/workflows/cache-maintenance.yml").read_text("utf-8"))
    job = gc["jobs"]["prune-caches"]
    assert job["permissions"]["actions"] == "write"
    assert any("scripts/prune_actions_caches.py" in str(s.get("run", "")) for s in job["steps"])
