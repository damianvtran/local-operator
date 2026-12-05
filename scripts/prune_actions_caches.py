#!/usr/bin/env python3
"""Prune stale, unshareable, and superseded GitHub Actions caches.

WHY THIS EXISTS
---------------
GitHub Actions enforces a 10 GB per-repository cache limit with automatic LRU
eviction. When immutable release-tag caches, stale/closed PR caches, legacy
`setup-python-*-pip-*` caches (461 MB each), or accumulated release-bump
generations pile up, they evict shared `refs/heads/main` caches and trigger a
cache-miss thrash across every branch.

This script enforces bounded retention while protecting the newest shared
`refs/heads/main` entry for every cache family:
1. Purge deprecated legacy prefixes (e.g. `setup-python-` pip caches).
2. Delete immutable `refs/tags/*` caches older than `--tag-max-age-hours` (12h).
3. Delete non-`main` caches whose PR is closed/merged or older than
   `--branch-max-age-hours` (48h).
4. Keep at most `--keep-main-per-family` (2) newest entries per normalized
   family on `refs/heads/main`.
5. Soft quota safety valve (`--max-total-mb`, default 6000 MB): trim oldest
   non-`main` caches first, then oldest secondary `main` generations, NEVER
   evicting the newest entry of any `main` family.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Callable, Mapping, Sequence

HOUR_S = 3600.0
MB = 1024 * 1024

_HASH_SEGMENT_RE = re.compile(r"^[0-9a-f]{12,}$", re.IGNORECASE)
_VERSION_SEGMENT_RE = re.compile(r"^v?\d+\.\d+\.\d+(?:[-+][\w.-]+)?$", re.IGNORECASE)
_RUN_ID_RE = re.compile(r"^\d{5,}$")
_UV_FAMILY_RE = re.compile(r"^(setup-uv-\d+-(?:[^-]+-){2,4}\d+\.\d+\.\d+)-")
_TEST_CACHE_FAMILY_RE = re.compile(r"^(test-cache-v\d+-[^-]+-py\d+\.\d+)-")
_NODE_FAMILY_RE = re.compile(r"^(node-cache-[^-]+-[^-]+-[^-]+)-")
_MOBILE_WEB_FAMILY_RE = re.compile(r"^(mobile-web-dist-v\d+)-")
_TAG_REF_RE = re.compile(r"(?:^|/)refs/tags/")
_PR_REF_RE = re.compile(r"^refs/pull/(\d+)/(?:merge|head)$")


def cache_family(key: str) -> str:
    """Normalize a cache key to its family by stripping trailing hashes/run IDs."""
    raw = str(key or "").strip()
    if not raw:
        return "unknown"
    for pat in (
        _UV_FAMILY_RE,
        _TEST_CACHE_FAMILY_RE,
        _NODE_FAMILY_RE,
        _MOBILE_WEB_FAMILY_RE,
    ):
        m = pat.match(raw)
        if m:
            return m.group(1)
    parts = raw.split("-")
    while len(parts) > 2:
        tail = parts[-1]
        if (
            _HASH_SEGMENT_RE.match(tail)
            or _VERSION_SEGMENT_RE.match(tail)
            or _RUN_ID_RE.match(tail)
        ):
            parts.pop()
        else:
            break
    return "-".join(parts)


def is_tag_ref(ref: str) -> bool:
    return bool(_TAG_REF_RE.search(str(ref or "")))


def pull_request_number(ref: str) -> int | None:
    m = _PR_REF_RE.match(str(ref or ""))
    return int(m.group(1)) if m else None


def _timestamp_s(cache: Mapping[str, Any]) -> float:
    raw = str(cache.get("last_accessed_at") or cache.get("created_at") or "").strip()
    if not raw:
        return 0.0
    try:
        if raw.endswith("Z"):
            raw = raw[:-1] + "+00:00"
        return datetime.fromisoformat(raw).timestamp()
    except ValueError:
        return 0.0


def _require_non_negative_float(value: float, name: str) -> float:
    if isinstance(value, bool) or not math.isfinite(value) or value < 0:
        raise ValueError(f"Invalid {name}: expected a finite number >= 0")
    return float(value)


def _require_positive_int(value: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"Invalid {name}: expected an integer >= 1")
    return value


@dataclass(frozen=True)
class PlannedDeletion:
    cache: Mapping[str, Any]
    reason: str


@dataclass(frozen=True)
class PrunePlan:
    deletions: tuple[PlannedDeletion, ...]
    before_count: int
    after_count: int
    before_bytes: int
    after_bytes: int
    planned_bytes: int


def plan_cache_prune(
    caches: Sequence[Mapping[str, Any]],
    *,
    now_s: float | None = None,
    default_branch: str = "main",
    tag_max_age_hours: float = 12.0,
    branch_max_age_hours: float = 48.0,
    keep_main_per_family: int = 2,
    max_total_mb: float = 6000.0,
    purge_prefixes: Sequence[str] = (),
    open_pull_requests: set[int] | None = None,
) -> PrunePlan:
    """Compute which GitHub Actions caches should be pruned and why."""
    now = _require_non_negative_float(
        datetime.now(timezone.utc).timestamp() if now_s is None else now_s,
        "now_s",
    )
    tag_max_age_s = _require_non_negative_float(tag_max_age_hours, "tag_max_age_hours") * HOUR_S
    branch_max_age_s = (
        _require_non_negative_float(branch_max_age_hours, "branch_max_age_hours") * HOUR_S
    )
    keep_main = _require_positive_int(keep_main_per_family, "keep_main_per_family")
    max_total_bytes = int(_require_non_negative_float(max_total_mb, "max_total_mb") * MB)
    default_ref = f"refs/heads/{default_branch or 'main'}"

    to_delete: dict[int, PlannedDeletion] = {}
    remaining_main: list[Mapping[str, Any]] = []
    remaining_other: list[Mapping[str, Any]] = []

    for c in caches:
        cid = int(c["id"])
        key = str(c.get("key") or "")
        ref = str(c.get("ref") or "")
        age_s = max(0.0, now - _timestamp_s(c))

        if any(prefix and key.startswith(prefix) for prefix in purge_prefixes):
            to_delete[cid] = PlannedDeletion(cache=c, reason="legacy-prefix")
            continue
        if is_tag_ref(ref):
            if age_s >= tag_max_age_s:
                to_delete[cid] = PlannedDeletion(cache=c, reason="immutable-tag")
            else:
                remaining_other.append(c)
            continue
        if ref == default_ref:
            remaining_main.append(c)
            continue
        pr_num = pull_request_number(ref)
        if (
            pr_num is not None
            and open_pull_requests is not None
            and pr_num not in open_pull_requests
        ):
            to_delete[cid] = PlannedDeletion(cache=c, reason="closed-pr")
            continue
        if age_s >= branch_max_age_s:
            to_delete[cid] = PlannedDeletion(cache=c, reason="stale-branch")
            continue
        remaining_other.append(c)

    # Cap refs/heads/<default_branch> entries per family (newest N kept).
    main_by_family: dict[str, list[Mapping[str, Any]]] = {}
    for c in remaining_main:
        fam = cache_family(str(c.get("key") or ""))
        main_by_family.setdefault(fam, []).append(c)

    kept_main: list[Mapping[str, Any]] = []
    for group in main_by_family.values():
        group.sort(key=lambda item: (_timestamp_s(item), int(item["id"])), reverse=True)
        for idx, item in enumerate(group):
            if idx < keep_main:
                kept_main.append(item)
            else:
                to_delete[int(item["id"])] = PlannedDeletion(cache=item, reason="superseded-main")

    # Soft quota safety valve: trim oldest non-main caches first, then oldest
    # secondary main generations (index >= 1), NEVER deleting index 0 of a main family.
    total_bytes = sum(int(c.get("size_in_bytes") or 0) for c in (*kept_main, *remaining_other))
    if total_bytes > max_total_bytes:
        for item in sorted(remaining_other, key=lambda c: (_timestamp_s(c), int(c["id"]))):
            if total_bytes <= max_total_bytes:
                break
            to_delete[int(item["id"])] = PlannedDeletion(cache=item, reason="quota-pressure-branch")
            total_bytes -= int(item.get("size_in_bytes") or 0)
    if total_bytes > max_total_bytes and keep_main > 1:
        secondary_main: list[Mapping[str, Any]] = []
        for group in main_by_family.values():
            secondary_main.extend(group[1:keep_main])
        for item in sorted(secondary_main, key=lambda c: (_timestamp_s(c), int(c["id"]))):
            if total_bytes <= max_total_bytes:
                break
            to_delete[int(item["id"])] = PlannedDeletion(
                cache=item, reason="quota-pressure-main-older"
            )
            total_bytes -= int(item.get("size_in_bytes") or 0)

    deletions = tuple(to_delete.values())
    before_bytes = sum(int(c.get("size_in_bytes") or 0) for c in caches)
    planned_bytes = sum(int(d.cache.get("size_in_bytes") or 0) for d in deletions)
    return PrunePlan(
        deletions=deletions,
        before_count=len(caches),
        after_count=len(caches) - len(deletions),
        before_bytes=before_bytes,
        after_bytes=max(0, before_bytes - planned_bytes),
        planned_bytes=planned_bytes,
    )


FetchFn = Callable[[str, str, str], Any]


def _gh_request(url: str, token: str, method: str = "GET") -> Any:
    req = urllib.request.Request(
        url,
        method=method,
        headers={
            "Accept": "application/vnd.github+json",
            "Authorization": f"Bearer {token}",
            "X-GitHub-Api-Version": "2022-11-28",
            "User-Agent": "local-operator-cache-gc",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            if method == "DELETE" or resp.status == 204:
                return None
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        if method == "DELETE" and exc.code == 404:
            return None
        body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"{method} {url} failed ({exc.code}): {body}") from exc


def list_all_caches(
    repo: str,
    token: str,
    *,
    ref: str = "",
    prefix: str = "",
    fetch_fn: FetchFn = _gh_request,
) -> list[dict[str, Any]]:
    by_id: dict[int, dict[str, Any]] = {}
    params = []
    if ref:
        params.append(f"ref={urllib.parse.quote(ref, safe='')}")
    if prefix:
        params.append(f"key={urllib.parse.quote(prefix, safe='')}")
    extra = ("&" + "&".join(params)) if params else ""
    for page in range(1, 21):
        data = fetch_fn(
            f"https://api.github.com/repos/{repo}/actions/caches?per_page=100&page={page}{extra}",
            token,
            "GET",
        )
        batch = (data or {}).get("actions_caches") or []
        for item in batch:
            if isinstance(item, dict) and isinstance(item.get("id"), int):
                by_id[item["id"]] = item
        if len(batch) < 100:
            break
    return list(by_id.values())


def list_open_prs(
    repo: str,
    token: str,
    *,
    fetch_fn: FetchFn = _gh_request,
) -> set[int] | None:
    open_prs: set[int] = set()
    for page in range(1, 11):
        batch = fetch_fn(
            f"https://api.github.com/repos/{repo}/pulls?state=open&per_page=100&page={page}",
            token,
            "GET",
        )
        if not isinstance(batch, list):
            break
        for pr in batch:
            if isinstance(pr, dict) and isinstance(pr.get("number"), int):
                open_prs.add(pr["number"])
        if len(batch) < 100:
            return open_prs
    # Page 10 returned 100 open PRs -> list may be truncated; fail closed to
    # age-only PR pruning rather than mistaking open PRs for closed ones.
    return None


def _non_negative_float_type(raw: str) -> float:
    try:
        val = float(raw)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"expected number >= 0, got {raw!r}") from exc
    if not math.isfinite(val) or val < 0:
        raise argparse.ArgumentTypeError(f"expected finite number >= 0, got {raw!r}")
    return val


def _positive_int_type(raw: str) -> int:
    try:
        val = int(raw)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"expected integer >= 1, got {raw!r}") from exc
    if val < 1:
        raise argparse.ArgumentTypeError(f"expected integer >= 1, got {raw!r}")
    return val


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Enforce retention and quota bounds on GitHub Actions caches."
    )
    p.add_argument("--repo", default=os.environ.get("GITHUB_REPOSITORY", ""))
    p.add_argument("--default-branch", default="main")
    p.add_argument("--tag-max-age-hours", type=_non_negative_float_type, default=12.0)
    p.add_argument("--branch-max-age-hours", type=_non_negative_float_type, default=48.0)
    p.add_argument("--keep-main-per-family", type=_positive_int_type, default=2)
    p.add_argument("--max-total-mb", type=_non_negative_float_type, default=6000.0)
    p.add_argument("--purge-prefix", action="append", default=[])
    p.add_argument(
        "--prune-prefix-only",
        default="",
        help=(
            "Only prune caches matching this key prefix on --default-branch, "
            "keeping --keep-main-per-family newest entries (used after saving a rolling cache)."
        ),
    )
    p.add_argument("--dry-run", action="store_true")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    token = os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN") or ""
    if not args.repo:
        print("prune_actions_caches: missing --repo or GITHUB_REPOSITORY", file=sys.stderr)
        return 2
    if not token:
        print("prune_actions_caches: missing GITHUB_TOKEN or GH_TOKEN", file=sys.stderr)
        return 2

    if args.prune_prefix_only:
        default_ref = f"refs/heads/{args.default_branch}"
        caches = list_all_caches(args.repo, token, ref=default_ref, prefix=args.prune_prefix_only)
        plan = plan_cache_prune(
            caches,
            default_branch=args.default_branch,
            keep_main_per_family=args.keep_main_per_family,
            max_total_mb=args.max_total_mb,
        )
    else:
        caches = list_all_caches(args.repo, token)
        try:
            open_prs = list_open_prs(args.repo, token)
        except Exception as exc:
            print(
                f"prune_actions_caches: could not list open PRs (falling back to age-only): {exc}",
                file=sys.stderr,
            )
            open_prs = None
        plan = plan_cache_prune(
            caches,
            default_branch=args.default_branch,
            tag_max_age_hours=args.tag_max_age_hours,
            branch_max_age_hours=args.branch_max_age_hours,
            keep_main_per_family=args.keep_main_per_family,
            max_total_mb=args.max_total_mb,
            purge_prefixes=args.purge_prefix,
            open_pull_requests=open_prs,
        )

    deleted_count = 0
    actual_deleted_bytes = 0
    failed_count = 0
    if not args.dry_run:
        for d in plan.deletions:
            cid = int(d.cache["id"])
            try:
                _gh_request(
                    f"https://api.github.com/repos/{args.repo}/actions/caches/{cid}",
                    token,
                    "DELETE",
                )
                deleted_count += 1
                actual_deleted_bytes += int(d.cache.get("size_in_bytes") or 0)
            except Exception as exc:
                failed_count += 1
                print(f"Failed deleting cache {cid}: {exc}", file=sys.stderr)

    by_reason: dict[str, tuple[int, int]] = {}
    for d in plan.deletions:
        cnt, b = by_reason.get(d.reason, (0, 0))
        by_reason[d.reason] = (cnt + 1, b + int(d.cache.get("size_in_bytes") or 0))

    def fmt_mb(nbytes: int) -> str:
        return f"{nbytes / MB:.1f} MB"

    final_count = plan.after_count if args.dry_run else max(0, plan.before_count - deleted_count)
    final_bytes = (
        plan.after_bytes if args.dry_run else max(0, plan.before_bytes - actual_deleted_bytes)
    )
    dry_tag = " [DRY RUN]" if args.dry_run else ""
    deleted_suffix = (
        ""
        if args.dry_run
        else f" — deleted {deleted_count} ({fmt_mb(actual_deleted_bytes)}), failed {failed_count}"
    )
    remaining_label = "Projected remaining" if args.dry_run else "Remaining"
    lines = [
        f"### GitHub Actions Cache Retention ({args.repo}){dry_tag}",
        f"- Before: **{plan.before_count}** caches (**{fmt_mb(plan.before_bytes)}**)",
        (
            f"- Planned deletions: **{len(plan.deletions)}** "
            f"(**{fmt_mb(plan.planned_bytes)}**){deleted_suffix}"
        ),
        f"- {remaining_label}: **{final_count}** caches (**{fmt_mb(final_bytes)}**)",
    ]
    for reason, (cnt, b) in sorted(by_reason.items()):
        lines.append(f"  - `{reason}`: {cnt} ({fmt_mb(b)})")
    report = "\n".join(lines) + "\n"
    sys.stdout.write(report)
    summary_path = os.environ.get("GITHUB_STEP_SUMMARY", "")
    if summary_path:
        with open(summary_path, "a", encoding="utf-8") as fh:
            fh.write(report + "\n")
    return 1 if failed_count > 0 else 0


if __name__ == "__main__":
    raise SystemExit(main())
