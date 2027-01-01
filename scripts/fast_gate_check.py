#!/usr/bin/env python3
"""Cost gate for the full suite: is fast CI green, and is this run still needed?

WHY THIS EXISTS (GH #4074). `full-suite.yml` costs ~380 runner-minutes per run
and ``ci.yml`` ~15. Before this helper a label armed on a head whose fast CI
was pending or red still paid the full price, and every merge to ``main``
started a run that the next merge made redundant. This script is the single
decision point for both, run by the ``precondition`` job BEFORE any heavy job.

WHAT IT DECIDES, by event (the job passes ``--event``):

* ``pull_request`` (a ``labeled`` arm): the newest ``ci.yml`` ``pull_request``
  run for the PR head SHA must have a ``CI Gate`` job whose latest attempt
  concluded ``success``. Pending / red / missing / ambiguous -> exit 1.
* ``workflow_dispatch`` (``train/*`` and WIDE-route branches): the newest
  ``ci.yml`` ``push``/``workflow_dispatch`` run on EXACTLY the dispatched SHA,
  branch and repository must be green. A carrier PR's ``pull_request`` run
  tests ``refs/pull/<n>/merge`` -- a different tree -- so it never counts.
* ``push`` to ``main`` (BATCHED, GH #4074 cut 1): an ordinary merge no longer
  pays for the full matrix. Measured 2026-11-17..23, main pushes ran the full
  suite 129 times a week (~7.5k runner-min/day) and each answer was subsumed
  by the next merge's. So an ordinary push is ``superseded`` at once (no
  settle): heavy jobs skip, the aggregate reports grey with ``BATCHED``, and
  the 6-hourly rolling schedule tests the newest tip instead. A verified
  1-line ``pyproject.toml`` release bump skips heavy work and reports clean
  green when ``HEAD^`` already has a green ``full-suite.yml`` verdict (and runs
  in full when ``HEAD^`` is not green or when tagged). Any other RELEASE commit
  (a ``chore(release)`` subject, or a ``Merge pull request`` commit whose PR
  title is ``chore(release)``) and any TAGGED commit (every tag ref resolved,
  annotated ones peeled) still run in full on their exact SHA. A tag lookup
  that cannot finish is UNKNOWN -> run in full.
* ``schedule`` with ``--schedule`` equal to ``HOURLY_CRON`` (now 6-hourly,
  ``41 */6 * * *``): the rolling batch run. It tests the main tip on Python
  3.13 + Linux ``tui-e2e`` UNLESS that exact SHA (or ``HEAD^`` for a verified
  1-line release bump) already has a full-suite run that carries a green/red
  verdict, has heavy jobs in flight, or is an OLDER scheduled/release run still
  deciding -- quiet windows then cost two tiny jobs. Anything unknown -> run.
* ``schedule`` with any other cron (the 07:17 nightly) and anything else:
  never gated, always full (the nightly is the Python 3.12+3.13, Linux+macOS,
  and 80% coverage backstop).

TWO CLIENT MODES that gate nothing in CI themselves:

* ``--release-check --sha <SHA>`` (``make release-check SHA=<sha>``): exit 0
  when a full-suite run on EXACTLY that main SHA concluded ``success`` with
  the FULL matrix (both Python legs of ``test`` and ``coverage-report``,
  linux and macOS ``tui-e2e``, a green ``Merge gate (full suite)``), OR when
  ``<sha>`` is a verified 1-line ``pyproject.toml`` release bump whose parent
  ``HEAD^`` already has a green 6-hourly batch or full-matrix verdict on
  ``main`` (``release-gate.yml`` still checks packaging/version/i18n on the
  exact bump SHA). The release owner runs it before ``gh release create``. A
  batched/superseded run is ``success`` at the run level with every heavy job
  skipped, which is why the jobs are read rather than the run conclusion. A
  SHA that is not 40 lowercase hex is a usage error (exit 2), not "no run yet".
* ``--red-range``: run by the aggregate of a RED main/rolling-batch run. Names
  ``<last green full main SHA>..<this SHA>`` and the merged PRs in it, so an
  owner can fix forward from a batch that mixed many merges. Fail-soft: it
  always exits 0 and the workflow step is ``continue-on-error``.

FAIL CLOSED. Any API error, unexpected payload, pagination overflow or unbound
fork/PR association is "not green" (exit 1) for the PR/dispatch gates, and
"run in full" for the push coalescer. There is deliberately no bypass input:
the only way through is a green ``CI Gate`` on that exact head.

TRUST. The workflow downloads THIS file from `gate_base` (the live main tip the
run tests against; PR events) or the run's own SHA (other events) through the
contents API, never from the PR checkout, so a pull request cannot rewrite its
own cost gate while holding the token. The token is the job's read-only
``GITHUB_TOKEN``; this module only
issues GET requests and needs nothing beyond the standard library, so a broken
install can never decide the gate.

The runner never waits for CI: a red gate fails in seconds and waiting belongs
on the client (``--local`` mode, run by ``make fast-gate``). A runner-side poll
was rejected (GH #4194/#4215/#4145): every observed early arm found ci.yml
``queued`` because the shared runner pool was saturated, and ci.yml pull_request
runs took median 46 / p90 137 / max 210 min created->completed (n=140,
2026-11-17..18), so a waiting precondition would hold a runner for up to hours
while competing with the very run it waits for. Instead ``make merge-gate``
runs this check BEFORE touching the label and refuses on exit 1.

EXIT CODES: 0 green; 1 decided NOT green (pending, red, absent, ambiguous,
unbound); 3 UNKNOWN (API or token unavailable, unexpected payload). The runner
treats every non-zero as fail-closed; only the client distinguishes 3, so a
local network/API outage does not block an arm the runner will judge anyway.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Iterator
from datetime import datetime, timedelta
from typing import Any

CI_WORKFLOW = "ci.yml"
CI_WORKFLOW_PATH = ".github/workflows/ci.yml"
FULL_WORKFLOW = "full-suite.yml"
GATE_JOB = "CI Gate"
#: Bounded pagination: 100 items per page, never an open-ended crawl.
MAX_PAGES = 3
PER_PAGE = 100
#: Total attempts per request (1 try + retries on 5xx / connection errors).
ATTEMPTS = 3
#: The 6-hourly batch cron. MUST equal the rolling schedule entry in
#: full-suite.yml (a hygiene test compares them): ``github.event.schedule`` is
#: the only thing that tells the rolling batch from the ungated nightly, and a
#: mismatch would silently make the batch ungated -- costly, never unsafe.
#: Kept as ``HOURLY_CRON`` for import compatibility; aliased as ``BATCH_CRON``.
HOURLY_CRON = "41 */6 * * *"
BATCH_CRON = HOURLY_CRON
#: The aggregate's check name; a run's verdict is read from this job.
MERGE_GATE_JOB = "Merge gate (full suite)"
#: The non-PR matrix axes a release-grade full run must show (full-suite.yml's
#: ``python-version`` and tui-e2e ``os`` on nightly/push/dispatch; pinned by a test).
RELEASE_PYTHONS = ("3.12", "3.13")
RELEASE_OSES = ("ubuntu-latest", "macos-latest")
#: Minimum axes for a rolling 6-hourly batch verdict (Python 3.13 + Linux e2e).
BATCH_PYTHONS = ("3.13",)
BATCH_OSES = ("ubuntu-latest",)
#: Exact version-line regex matching ``ci_scope.VERSION_LINE_RE``.
_VERSION_LINE_RE = re.compile(r"^version[ \t]*=")
_SHA40_RE = re.compile(r"^[0-9a-f]{40}$")
#: Events whose run tests the raw main SHA (a pull_request run tests a merge ref).
_MAIN_EVENTS = frozenset({"push", "schedule", "workflow_dispatch"})
_LIVE_STATUSES = frozenset({"queued", "in_progress", "waiting", "pending", "requested"})
#: Red-range bounds (PR #4527 R1/Q2). Under batching most main ``success``
#: runs are BATCHED pushes or HOURLY SKIPs that ran nothing (~70/day), so the
#: success list outgrows any "read it all" cap within days and a run-count
#: window covers only hours. The scan therefore walks the list newest-first a
#: page at a time and stops at the first ancestor run whose full matrix ran
#: green, bounded by PAGES and by AGE (both API-resource bounds that fit the
#: step's 3 min budget), never by how many no-op successes sit in between.
RED_RANGE_MAX_PAGES = 15
RED_RANGE_MAX_AGE_DAYS = 14
#: Job lookups (one API call each) for runs that survive the cheap filters.
MAX_GREEN_CANDIDATES = 60
#: A run that finished faster than this cannot have run the full matrix (its
#: test shards alone take far longer), so its jobs are not fetched. Only a
#: shortcut: a run without both timestamps is still inspected.
MIN_FULL_RUN_SECONDS = 240
#: Tag resolution bounds. ``matching-refs`` returns every tag in one JSON body
#: (~900 today, no ``Link``), so the page cap exists only for the day GitHub
#: starts paginating it; hitting any cap means UNKNOWN -> run in full, never a
#: half-resolved "untagged". These are API-resource bounds, not latency claims.
MAX_TAG_PAGES = 30
MAX_ANNOTATED_RESOLUTIONS = 200
MAX_TAG_CHAIN = 5
#: Wall-clock budget for ALL tag lookups, inside the job's 10 min timeout after
#: the precondition's other work. Exceeding it is UNKNOWN -> full, not a partial verdict.
TAG_BUDGET_SECONDS = 120
RELEASE_SUBJECT_PREFIX = "chore(release)"
#: See the module docstring: 1 = decided not green, 3 = could not decide.
EXIT_NOT_GREEN = 1
#: Bad invocation (argparse's own code), e.g. a malformed release SHA.
EXIT_USAGE = 2
EXIT_UNKNOWN = 3

#: ``fetch(path, headers_out=None)``; ``headers_out`` receives the ``link`` header.
Fetch = Callable[..., Any]


class ApiError(RuntimeError):
    """A GitHub API call that could not be completed or understood."""


def make_fetch(api_url: str, token: str) -> Fetch:
    """GET ``path`` as JSON with bounded retries; raise ``ApiError`` otherwise."""

    def fetch(path: str, headers_out: dict[str, str] | None = None) -> Any:
        request = urllib.request.Request(
            api_url.rstrip("/") + path,
            headers={
                "Authorization": f"Bearer {token}",
                "Accept": "application/vnd.github+json",
                "X-GitHub-Api-Version": "2022-11-28",
            },
        )
        last = "no attempt"
        for attempt in range(ATTEMPTS):
            try:
                with urllib.request.urlopen(request, timeout=20) as response:  # noqa: S310
                    if headers_out is not None:
                        headers_out["link"] = response.headers.get("Link") or ""
                    return json.loads(response.read().decode("utf-8"))
            except urllib.error.HTTPError as exc:
                last = f"HTTP {exc.code} for {path}"
                # 4xx (auth, missing, rate limit) will not heal in seconds.
                if exc.code < 500:
                    break
            except (urllib.error.URLError, TimeoutError, ValueError, OSError) as exc:
                last = f"{type(exc).__name__} for {path}: {exc}"
            if attempt + 1 < ATTEMPTS:
                time.sleep(1 + attempt)
        raise ApiError(last)

    return fetch


def _paged(fetch: Fetch, path: str, key: str) -> list[dict[str, Any]]:
    """Collect ``key`` items over at most ``MAX_PAGES`` pages; overflow is an error."""
    sep = "&" if "?" in path else "?"
    items: list[dict[str, Any]] = []
    for page in range(1, MAX_PAGES + 1):
        payload = fetch(f"{path}{sep}per_page={PER_PAGE}&page={page}")
        batch = payload.get(key) if isinstance(payload, dict) else None
        if not isinstance(batch, list):
            raise ApiError(f"unexpected payload for {path}")
        items.extend(b for b in batch if isinstance(b, dict))
        if len(batch) < PER_PAGE:
            return items
    raise ApiError(f"more than {MAX_PAGES * PER_PAGE} entries for {path}; refusing to guess")


def _next_link_path(link: str, api_url: str) -> str | None:
    """The ``rel="next"`` target as a path+query, or None when there is no next page.

    Only a URL on the SAME origin as the API we were configured with is
    followed: ``fetch`` sends the job token on every request, so a ``Link`` to
    any other host would be a token exfiltration primitive.
    """
    for part in link.split(","):
        pieces = part.split(";")
        if not any(p.strip().replace(" ", "") == 'rel="next"' for p in pieces[1:]):
            continue
        target = pieces[0].strip()
        if not (target.startswith("<") and target.endswith(">")):
            raise ApiError("malformed Link header")
        url, base = urllib.parse.urlsplit(target[1:-1]), urllib.parse.urlsplit(api_url)
        if (url.scheme, url.netloc) != (base.scheme, base.netloc):
            raise ApiError("Link next points off the GitHub API origin; refusing to follow")
        prefix = base.path.rstrip("/")
        path = url.path[len(prefix) :] if prefix and url.path.startswith(prefix) else url.path
        return path + (f"?{url.query}" if url.query else "")
    return None


def tags_point_at(
    fetch: Fetch, api_url: str, repo: str, targets: frozenset[str], deadline: float
) -> bool:
    """True when ANY tag (lightweight or annotated, any name) resolves to a ``targets`` commit.

    WHY NOT ``/tags?per_page=100``: that lists the newest 100 tags by version
    sort, so an old or non-semver tag on a commit was invisible and the commit
    was wrongly coalesced (repro: first 100 tags missed it). ``matching-refs``
    lists every tag ref. A lightweight tag's ref object IS the commit; an
    annotated one points at a tag object that must be peeled via
    ``/git/tags/<sha>`` until a commit appears. Each distinct tag object is
    resolved at most once for both targets. Any cap, cycle, deadline, malformed
    payload or HTTP error raises ``ApiError`` -> caller runs in full.
    """

    def check_time() -> None:
        if time.monotonic() > deadline:
            raise ApiError("tag lookup exceeded its time budget")

    path: str | None = f"/repos/{repo}/git/matching-refs/tags/"
    seen_pages: set[str] = set()
    annotated: set[str] = set()
    for _ in range(MAX_TAG_PAGES + 1):
        if path is None:
            break
        if path in seen_pages:
            raise ApiError("repeated Link page in tag listing")
        if len(seen_pages) >= MAX_TAG_PAGES:
            raise ApiError(f"tag listing exceeds {MAX_TAG_PAGES} pages")
        seen_pages.add(path)
        check_time()
        headers: dict[str, str] = {}
        refs = fetch(path, headers)
        if not isinstance(refs, list):
            raise ApiError("unexpected matching-refs payload")
        for ref in refs:
            obj = ref.get("object") if isinstance(ref, dict) else None
            if not isinstance(obj, dict) or not isinstance(obj.get("sha"), str):
                raise ApiError("malformed tag ref")
            if obj.get("type") == "commit":
                if obj["sha"] in targets:
                    return True
            elif obj.get("type") == "tag":
                annotated.add(obj["sha"])
            else:
                raise ApiError(f"tag ref of unknown type {obj.get('type')!r}")
        path = _next_link_path(headers.get("link", ""), api_url)
    else:
        raise ApiError("tag listing did not terminate")
    if len(annotated) > MAX_ANNOTATED_RESOLUTIONS:
        raise ApiError(f"more than {MAX_ANNOTATED_RESOLUTIONS} annotated tags")
    resolved: dict[str, str] = {}  # tag-object sha -> commit sha, shared by all chains
    for start in sorted(annotated):
        chain: list[str] = []
        cur = start
        while cur not in resolved:
            if cur in chain or len(chain) >= MAX_TAG_CHAIN:
                raise ApiError("annotated tag cycle or chain too deep")
            chain.append(cur)
            check_time()
            node = fetch(f"/repos/{repo}/git/tags/{cur}")
            obj = node.get("object") if isinstance(node, dict) else None
            if not isinstance(obj, dict) or not isinstance(obj.get("sha"), str):
                raise ApiError("malformed annotated tag")
            if obj.get("type") == "commit":
                resolved[cur] = obj["sha"]
            elif obj.get("type") == "tag":
                cur = obj["sha"]
            else:
                raise ApiError(f"annotated tag targets unknown type {obj.get('type')!r}")
        for link in chain:
            resolved[link] = resolved[cur]
        if resolved[cur] in targets:
            return True
    return False


def _newest(runs: list[dict[str, Any]]) -> dict[str, Any]:
    return max(runs, key=lambda r: (str(r.get("created_at")), int(r.get("id") or 0)))


def _gate_verdict(fetch: Fetch, repo: str, run: dict[str, Any]) -> tuple[bool, str]:
    """Require a finished run whose LATEST attempt has exactly one green ``CI Gate``."""
    rid, attempt = run.get("id"), run.get("run_attempt")
    if not isinstance(rid, int) or not isinstance(attempt, int):
        return False, "ci.yml run has no id/attempt"
    if run.get("status") != "completed":
        return False, f"ci.yml run {rid} is {run.get('status')}, not finished"
    # The explicit attempt endpoint: a rerun's jobs must never be mixed with
    # an older attempt's green.
    jobs = _paged(fetch, f"/repos/{repo}/actions/runs/{rid}/attempts/{attempt}/jobs", "jobs")
    gates = [j for j in jobs if j.get("name") == GATE_JOB]
    if len(gates) != 1:
        return False, f"ci.yml run {rid} attempt {attempt} has {len(gates)} `{GATE_JOB}` jobs"
    conclusion = gates[0].get("conclusion")
    if conclusion != "success":
        return (
            False,
            f"`{GATE_JOB}` on ci.yml run {rid} attempt {attempt} is {conclusion or 'pending'}",
        )
    return True, f"`{GATE_JOB}` green on ci.yml run {rid} attempt {attempt}"


def _full_name(run: dict[str, Any], field: str) -> str:
    value = run.get(field)
    return str(value.get("full_name")) if isinstance(value, dict) else ""


def _is_ci_path(run: dict[str, Any]) -> bool:
    path = str(run.get("path") or "")
    return path == CI_WORKFLOW_PATH or path.startswith(CI_WORKFLOW_PATH + "@")


def check_pull_request(
    fetch: Fetch, repo: str, pr: int, head_sha: str, head_repo: str
) -> tuple[bool, str]:
    """Fast CI must be green for THIS PR head. Unbound runs (forks) are ignored."""
    runs = _paged(
        fetch,
        f"/repos/{repo}/actions/workflows/{CI_WORKFLOW}/runs?"
        f"head_sha={head_sha}&event=pull_request",
        "workflow_runs",
    )
    bound = [
        r
        for r in runs
        if r.get("head_sha") == head_sha
        and r.get("event") == "pull_request"
        and _is_ci_path(r)
        and _full_name(r, "repository") == repo
        and _full_name(r, "head_repository") == head_repo
        # Fork runs carry an empty pull_requests list: unbound == unknown.
        and any(isinstance(p, dict) and p.get("number") == pr for p in r.get("pull_requests") or [])
    ]
    if not bound:
        return False, f"no ci.yml pull_request run bound to PR #{pr} at {head_sha}"
    return _gate_verdict(fetch, repo, _newest(bound))


def check_dispatch(fetch: Fetch, repo: str, ref_name: str, sha: str) -> tuple[bool, str]:
    """A dispatched full run needs a green ci.yml push/dispatch run on the SAME raw head."""
    runs = _paged(
        fetch,
        f"/repos/{repo}/actions/workflows/{CI_WORKFLOW}/runs?head_sha={sha}",
        "workflow_runs",
    )
    bound = [
        r
        for r in runs
        if r.get("head_sha") == sha
        and r.get("head_branch") == ref_name
        and r.get("event") in ("workflow_dispatch", "push")
        and _is_ci_path(r)
        and _full_name(r, "repository") == repo
        and _full_name(r, "head_repository") == repo
    ]
    if not bound:
        return False, f"no ci.yml push/dispatch run for {ref_name} at {sha}"
    return _gate_verdict(fetch, repo, _newest(bound))


def is_release_message(message: str) -> bool:
    """A ``chore(release)`` commit, squash-merged OR merged with a merge commit.

    WHY THE MERGE-COMMIT ARM: release bumps land both ways on main -- 0.112.6
    (23fb2955) as ``chore(release): bump ...`` but 0.112.1-0.112.4 (e.g.
    23ff4323) as ``Merge pull request #4460 from ...`` with the PR title on the
    first body line. A subject-only test misses the latter, and a missed
    release commit would be BATCHED instead of getting its own full run.
    """
    lines = [line.strip() for line in str(message).splitlines()]
    if not lines:
        return False
    if lines[0].startswith(RELEASE_SUBJECT_PREFIX):
        return True
    if lines[0].startswith("Merge pull request #"):
        body = [line for line in lines[1:] if line]
        return bool(body) and body[0].startswith(RELEASE_SUBJECT_PREFIX)
    return False


def is_release_bump_commit(commit: dict[str, Any]) -> tuple[bool, str | None]:
    """Verify ``commit`` is strictly a 1-file ``pyproject.toml`` version-line bump.

    Fail-closed: returns ``(True, parent_sha)`` ONLY when the commit message is
    a release message, ``parents`` names a valid 40-hex ``HEAD^``, ``files``
    contains solely a modified ``pyproject.toml`` with an untruncated patch, and
    every added/removed line in that patch matches ``_VERSION_LINE_RE``.
    Anything else (extra files, non-version edits, missing ``files``/``patch``)
    returns ``(False, None)`` so the caller falls back to running the full suite.
    """
    message = str((commit.get("commit") or {}).get("message") or "")
    if not is_release_message(message):
        return False, None
    parents = commit.get("parents")
    if not isinstance(parents, list) or not parents or not isinstance(parents[0], dict):
        return False, None
    parent_sha = str(parents[0].get("sha") or "")
    if not _SHA40_RE.fullmatch(parent_sha):
        return False, None
    files = commit.get("files")
    if not isinstance(files, list) or len(files) != 1 or not isinstance(files[0], dict):
        return False, None
    entry = files[0]
    if entry.get("filename") != "pyproject.toml" or entry.get("status") != "modified":
        return False, None
    patch = entry.get("patch")
    if not isinstance(patch, str) or not patch:
        return False, None
    removed: list[str] = []
    added: list[str] = []
    for line in patch.splitlines():
        if line.startswith(("+++", "---", "@@")):
            continue
        if line.startswith("+"):
            added.append(line[1:])
        elif line.startswith("-"):
            removed.append(line[1:])
    if not removed or not added:
        return False, None
    declared_changes = entry.get("changes")
    if isinstance(declared_changes, int) and declared_changes != len(removed) + len(added):
        return False, None
    if not all(_VERSION_LINE_RE.match(line) for line in removed + added):
        return False, None
    return True, parent_sha


def _find_green_main_verdict(
    fetch: Fetch, repo: str, sha: str, *, require_full_matrix: bool = False
) -> tuple[dict[str, Any] | None, list[str]]:
    """Return ``(run, problems_seen)`` for the newest green full/batch main run on ``sha``."""
    runs = sorted(_main_runs(fetch, repo, sha), key=lambda r: -int(r.get("id") or 0))
    seen: list[str] = []
    checker = full_matrix_problems if require_full_matrix else batch_or_full_problems
    for run in runs:
        rid = run.get("id")
        if run.get("status") != "completed" or run.get("conclusion") != "success":
            seen.append(f"run {rid} {run.get('status')}/{run.get('conclusion')}")
            continue
        problems = checker(_attempt_jobs(fetch, repo, run))
        if not problems:
            return run, seen
        seen.append(f"run {rid}: {'; '.join(problems)}")
    return None, seen


def _release_bump_incremental_ok(jobs: list[dict[str, Any]]) -> bool:
    """True when ``jobs`` is a green verified release-bump incremental/batch push run.

    An ordinary BATCHED push skips ``Merge gate (full suite)``, so requiring
    ``precondition == success``, ``Merge gate (full suite) == success``, and zero
    failed/cancelled jobs guarantees the run actually passed its verified delta
    (or Tier-0 inert-only delta since the last green ``main`` full-suite run).
    """
    gates = [j for j in jobs if j.get("name") == MERGE_GATE_JOB]
    if len(gates) != 1 or gates[0].get("conclusion") != "success":
        return False
    preconditions = [j for j in jobs if j.get("name") == "precondition"]
    if len(preconditions) != 1 or preconditions[0].get("conclusion") != "success":
        return False
    for job in jobs:
        if job.get("conclusion") not in ("success", "skipped"):
            return False
    return True


_ROOT_MD_RE = re.compile(r"^[^/]+\.md$")
_BUMP_INERT_PREFIXES = ("extension/", "local_operator/mobile/web/")
_BUMP_E2E_PREFIXES = (
    "local_operator/tui/",
    "local_operator/session/",
    "local_operator/harness/",
    "local_operator/mcp/",
    "tests/e2e/",
)
_BUMP_SAFE_PROD_PREFIXES = ("local_operator/", "i18n/", "tests/unit/", "tests/e2e/")
_BUMP_DENYLIST_EXACT = frozenset(
    {
        "conftest.py",
        "pyproject.toml",
        "uv.lock",
        "local_operator/__init__.py",
        "local_operator/paths.py",
        "local_operator/config.py",
        "local_operator/types.py",
        "local_operator/cli.py",
        "local_operator/operator.py",
        "local_operator/agent_shell.py",
        "local_operator/session_factory.py",
        # HUB_FILES from merge_gate_plan.py (Tier 3A 2-shard / smoke-pack files):
        # fall back to the full 3.13/Linux batch rather than risking an under-sharded
        # incremental release-bump plan.
        "local_operator/session/session.py",
        "local_operator/harness/types.py",
        "local_operator/harness/loop.py",
        "local_operator/tui/app.py",
        "local_operator/tui/local_operator.tcss",
        "local_operator/server/app.py",
        "tests/ci_order_owned_first.py",
        "tests/tree_identity.py",
    }
)
_REQUIRED_BATCH_UNIT_SHARDS = frozenset(
    {"0", "1", "2", "3", "4", "5", "6", "7", "8", "9", "10", "11"}
)
_REQUIRED_BATCH_E2E_SHARDS = frozenset({"0", "1", "2", "3"})


def _is_bump_inert(path: str) -> bool:
    # Match ci_scope.py: `docs/**/*.py` and `docs/**/*.pyi` are LIVE (flake8
    # walks them; merge_gate_plan classifies them as CAT_OTHER -> Tier 3B).
    if path.startswith("docs/"):
        return not path.endswith((".py", ".pyi"))
    return path.startswith(_BUMP_INERT_PREFIXES) or bool(_ROOT_MD_RE.match(path))


def _is_test_module_path(path: str) -> bool:
    name = path.rsplit("/", 1)[-1]
    return name.endswith(".py") and (name.startswith("test_") or name.endswith("_test.py"))


def _plan_release_bump_delta(changed_files: list[str] | None) -> dict[str, str]:
    """Pure-API, fail-safe shard plan for a release-bump delta since last green ``main``.

    Strictly conservative relative to ``scripts/merge_gate_plan.py``: returns an
    empty dict (falling back to full 6-shard 3.13 + 2-shard Linux batch)
    whenever the compare list is unavailable, truncated (>=300), large (>40
    files), touches any denylist/hub/conftest/script/workflow path, touches
    non-test helpers/fixtures under ``tests/unit/`` or ``tests/e2e/``, or
    touches non-Python data under ``local_operator/``.
    """
    if changed_files is None or len(changed_files) >= 300 or len(changed_files) > 40:
        return {}
    if not changed_files or all(_is_bump_inert(p) for p in changed_files):
        return {
            "tier": "0",
            "lane": "skip",
            "lane_reason": (
                f"release-bump delta ({len(changed_files)} inert file(s) since last green main)"
            ),
            "run_unit": "false",
            "shards_json": "[0]",
            "e2e_mode": "skip",
            "run_e2e": "false",
            "e2e_shards_json": "[0]",
            "run_serial_controls": "false",
        }
    for p in changed_files:
        if _is_bump_inert(p):
            continue
        if (
            p in _BUMP_DENYLIST_EXACT
            or p.startswith((".github/", "scripts/", "tests/shard_"))
            or p.endswith("/conftest.py")
            or p == "conftest.py"
            or not p.startswith(_BUMP_SAFE_PROD_PREFIXES)
        ):
            return {}
        # Top-level `local_operator/<x>` or non-Python data under `local_operator/`
        # may be unplaced or escalate to Tier 3B in `merge_gate_plan.py`.
        if p.startswith("local_operator/") and (p.count("/") == 1 or not p.endswith(".py")):
            return {}
        # Non-test helpers/fixtures under `tests/unit/` or `tests/e2e/` escalate
        # in `merge_gate_plan.py`; never under-shard or downgrade them.
        if p.startswith(("tests/unit/", "tests/e2e/")) and not _is_test_module_path(p):
            return {}
    live = [p for p in changed_files if not _is_bump_inert(p)]
    e2e_only = all(p.startswith("tests/e2e/") for p in live)
    tests_only = all(p.startswith("tests/unit/") for p in live)
    has_e2e = any(p.startswith(_BUMP_E2E_PREFIXES) for p in live)
    shards_json = "[0]" if (tests_only or len(live) <= 15) else "[0, 1]"
    # Tier 2/3A `merge_gate_plan` includes `CORE_SMOKE_PACK` (which selects
    # `test_session_factory.py`), so enable the ~15s shard-0 serial controls step
    # whenever unit tests run on an incremental prod delta.
    serial = (not e2e_only and not tests_only) or any(
        p
        in (
            "tests/unit/test_session_factory.py",
            "tests/unit/network/test_membership_convergence.py",
        )
        for p in live
    )
    return {
        "tier": "1" if (tests_only or e2e_only) else "2",
        "lane": "release_bump_tiered",
        "lane_reason": (
            f"release-bump incremental delta ({len(live)} live file(s) since last green main)"
        ),
        "run_unit": "false" if e2e_only else "true",
        "shards_json": shards_json,
        "e2e_mode": "release_bump_tiered" if has_e2e else "skip",
        "run_e2e": "true" if has_e2e else "false",
        "e2e_shards_json": "[0]",
        "run_serial_controls": "true" if serial else "false",
    }


def find_last_green_main_ancestor(
    fetch: Fetch,
    repo: str,
    sha: str,
    run_id: int = 0,
    *,
    max_age_days: int = 2,
    max_candidates: int = 20,
) -> tuple[str | None, list[str] | None]:
    """Return ``(green_sha, changed_files)`` for the newest green ``main`` ancestor.

    Bounded by ``max_age_days`` and ``max_candidates``. Fail-soft: returns
    ``(None, None)`` on any API error or when no verified green ancestor exists.
    """
    try:
        inspected = 0
        newest: datetime | None = None
        for run in _success_runs_newest_first(fetch, repo):
            created = _ts(run.get("created_at"))
            if created is not None:
                newest = newest or created
                if newest - created > timedelta(days=max_age_days):
                    break
            if not (
                run.get("head_branch") == "main"
                and run.get("event") in _MAIN_EVENTS
                and run.get("conclusion") == "success"
                and run.get("head_sha") != sha
                and run.get("id") != run_id
                and _full_name(run, "repository") == repo
            ) or _too_quick_for_full_run(run):
                continue
            if inspected >= max_candidates:
                break
            inspected += 1
            jobs = _attempt_jobs(fetch, repo, run)
            if not (
                _has_full_verdict(jobs)
                and (not full_matrix_problems(jobs) or not batch_or_full_problems(jobs))
            ):
                continue
            green = str(run.get("head_sha") or "")
            if not _SHA40_RE.fullmatch(green):
                continue
            compare = fetch(f"/repos/{repo}/compare/{green}...{sha}")
            if isinstance(compare, dict) and compare.get("status") == "ahead":
                raw_files = compare.get("files")
                files: list[str] | None = None
                if isinstance(raw_files, list):
                    names: list[str] = []
                    for entry in raw_files:
                        if isinstance(entry, dict):
                            fn = entry.get("filename")
                            if isinstance(fn, str) and fn:
                                names.append(fn)
                            prev = entry.get("previous_filename")
                            if isinstance(prev, str) and prev:
                                names.append(prev)
                    files = sorted(set(names))
                return green, files
    except (ApiError, KeyError, IndexError, TypeError, ValueError):
        return None, None
    return None, None


def classify_main_push_detail(
    fetch: Fetch,
    repo: str,
    sha: str,
    api_url: str = "https://api.github.com",
    run_id: int = 0,
) -> tuple[bool, bool, bool, bool, str, dict[str, str], str]:
    """Classify a ``push: main`` into batch/skip/incremental/full outputs."""
    try:
        commit = fetch(f"/repos/{repo}/commits/{sha}")
        message = str(commit["commit"]["message"])
        if is_release_message(message):
            is_bump, parent_sha = is_release_bump_commit(commit)
            if is_bump and parent_sha:
                if tags_point_at(
                    fetch, api_url, repo, frozenset({sha}), time.monotonic() + TAG_BUDGET_SECONDS
                ):
                    return True, False, False, False, "", {}, "tagged release commit: runs in full"
                parent_run, _ = _find_green_main_verdict(
                    fetch, repo, parent_sha, require_full_matrix=False
                )
                if parent_run is not None:
                    return (
                        False,
                        False,
                        True,
                        False,
                        "",
                        {},
                        f"RELEASE BUMP SKIP: {sha} is a version-only pyproject.toml bump and "
                        f"parent {parent_sha} already has a green full-suite verdict in run "
                        f"{parent_run.get('id')} ({parent_run.get('event')})",
                    )
                base_sha, delta_files = find_last_green_main_ancestor(
                    fetch, repo, parent_sha, run_id=run_id
                )
                base_str = base_sha or ""
                delta_plan = _plan_release_bump_delta(delta_files) if base_str else {}
                if delta_plan:
                    delta_plan = {**delta_plan, "release_bump_parent": parent_sha}
                detail = (
                    f"incremental delta {base_str[:12]}..{parent_sha[:12]} "
                    f"(lane={delta_plan.get('lane', 'full')})"
                    if base_str
                    else "full 3.13/Linux batch"
                )
                return (
                    True,
                    False,
                    False,
                    True,
                    base_str,
                    delta_plan,
                    f"RELEASE BUMP BATCH: {sha} is a version-only pyproject.toml bump whose "
                    f"parent {parent_sha} has no green main full-suite verdict yet; running "
                    f"3.13/Linux ({detail})",
                )
            return (
                True,
                False,
                False,
                False,
                "",
                {},
                "release commit: runs in full on its exact SHA",
            )
        if tags_point_at(
            fetch, api_url, repo, frozenset({sha}), time.monotonic() + TAG_BUDGET_SECONDS
        ):
            return True, False, False, False, "", {}, "tagged commit: runs in full"
    except (ApiError, KeyError, IndexError, TypeError, ValueError) as exc:
        return (
            True,
            False,
            False,
            False,
            "",
            {},
            f"cannot classify this push ({exc}): running in full",
        )
    return (
        False,
        True,
        False,
        False,
        "",
        {},
        f"BATCHED: ordinary push {sha}; the 6-hourly batch (cron '{HOURLY_CRON}') "
        "tests the newest main tip in full, so this SHA gets no verdict of its own",
    )


def classify_main_push(
    fetch: Fetch, repo: str, sha: str, api_url: str = "https://api.github.com"
) -> tuple[bool, bool, bool, str]:
    """``(ok, superseded, release_bump_skip, why)`` compatibility wrapper."""
    ok, superseded, release_bump_skip, _batch, _base, _plan, why = classify_main_push_detail(
        fetch, repo, sha, api_url
    )
    return ok, superseded, release_bump_skip, why


def check_main_push(
    fetch: Fetch, repo: str, sha: str, api_url: str = "https://api.github.com"
) -> tuple[bool, str]:
    """``(batched, why)`` compatibility wrapper over ``classify_main_push``."""
    _ok, superseded, _release_bump_skip, why = classify_main_push(fetch, repo, sha, api_url)
    return superseded, why


def _main_runs(fetch: Fetch, repo: str, sha: str) -> list[dict[str, Any]]:
    """Full-suite runs that tested EXACTLY ``sha`` on main (never a PR merge ref)."""
    runs = _paged(
        fetch,
        f"/repos/{repo}/actions/workflows/{FULL_WORKFLOW}/runs?head_sha={sha}",
        "workflow_runs",
    )
    return [
        r
        for r in runs
        if r.get("head_sha") == sha
        and r.get("head_branch") == "main"
        and r.get("event") in _MAIN_EVENTS
        and _is_full_path(r)
        and _full_name(r, "repository") == repo
    ]


def _is_full_path(run: dict[str, Any]) -> bool:
    path = str(run.get("path") or "")
    full = f".github/workflows/{FULL_WORKFLOW}"
    return path == full or path.startswith(full + "@")


def _attempt_jobs(fetch: Fetch, repo: str, run: dict[str, Any]) -> list[dict[str, Any]]:
    """Jobs of the run's LATEST attempt only: an old attempt's green never counts."""
    rid, attempt = run.get("id"), run.get("run_attempt")
    if not isinstance(rid, int) or not isinstance(attempt, int):
        raise ApiError("full-suite run has no id/attempt")
    return _paged(fetch, f"/repos/{repo}/actions/runs/{rid}/attempts/{attempt}/jobs", "jobs")


def _matrix_jobs(jobs: list[dict[str, Any]], prefix: str) -> list[dict[str, Any]]:
    # A SKIPPED matrix job is listed once under its bare id (`test`); an
    # expanded one as `test (3.12, 0)`. Only expanded jobs are real work.
    return [j for j in jobs if str(j.get("name") or "").startswith(prefix + " (")]


def _has_full_verdict(jobs: list[dict[str, Any]]) -> bool:
    """The full suite RAN and the aggregate judged it, green or red (not 1-shard incremental).

    A RED verdict with any real test job counts (an owner already has the failure);
    a GREEN verdict only counts when it covered either the full nightly matrix or
    a complete 6-shard 3.13 + 2-shard Linux batch, so a 1-2 shard incremental
    release-bump run never suppresses the 6-hourly batch or anchors future diffs.
    """
    gates = [j for j in jobs if j.get("name") == MERGE_GATE_JOB]
    if len(gates) != 1:
        return False
    conclusion = gates[0].get("conclusion")
    tests = _matrix_jobs(jobs, "test")
    if conclusion == "failure":
        return any(t.get("conclusion") in ("success", "failure") for t in tests)
    if conclusion == "success":
        return not full_matrix_problems(jobs) or not batch_or_full_problems(jobs)
    return False


def _matrix_axis_values(jobs: list[dict[str, Any]], prefix: str) -> set[str]:
    """Return the first matrix axis values seen in ``<prefix> (<axis>, ...)`` job names."""
    return {
        str(j.get("name"))[len(prefix) + 2 :].split(",")[0].rstrip(")").strip()
        for j in _matrix_jobs(jobs, prefix)
    }


_INACTIVE_LIVE_CONCLUSIONS = frozenset({"skipped", "cancelled", "timed_out"})


def _live_run_covers_batch(run: dict[str, Any], jobs: list[dict[str, Any]]) -> bool:
    """Whether a live run with expanded matrix jobs covers a full 6-hourly batch.

    ``schedule`` and ``workflow_dispatch`` runs never take the 1-2 shard
    ``release_bump_tiered`` path, so any active expanded matrix job proves
    full-batch coverage is in flight. A ``push`` run only covers the batch when
    its active expanded matrix includes full-matrix legs (Python 3.12 or macOS)
    or all 6 Python 3.13 unit shards and both Linux E2E shards; a 1-2 shard
    incremental ``release_bump_tiered`` push must never trigger ``HOURLY SKIP``.
    """
    tests = [
        j
        for j in _matrix_jobs(jobs, "test")
        if j.get("conclusion") not in _INACTIVE_LIVE_CONCLUSIONS
    ]
    e2es = [
        j
        for j in _matrix_jobs(jobs, "tui-e2e")
        if j.get("conclusion") not in _INACTIVE_LIVE_CONCLUSIONS
    ]
    if not tests and not e2es:
        return False
    if run.get("event") in ("schedule", "workflow_dispatch"):
        return True
    # Full-matrix release/tagged push (tiered runs are 3.13 + ubuntu-latest only).
    if "3.12" in _matrix_axis_values(tests, "test") or "macos-latest" in _matrix_axis_values(
        e2es, "tui-e2e"
    ):
        return True
    # Full 3.13/Linux release-bump batch fallback: requires all 6 unit + both Linux e2e shards.
    unit_shards = _matrix_shards(tests, "test", "3.13")
    e2e_shards = _matrix_shards(e2es, "tui-e2e", "ubuntu-latest")
    return _REQUIRED_BATCH_UNIT_SHARDS <= unit_shards and _REQUIRED_BATCH_E2E_SHARDS <= e2e_shards


def _live_run_already_declined(jobs: list[dict[str, Any]]) -> bool:
    """Whether a live run's precondition already failed or skipped all heavy matrix jobs."""
    precond = [j for j in jobs if j.get("name") == "precondition"]
    if precond and any(
        j.get("conclusion") in ("failure", "cancelled", "timed_out", "skipped") for j in precond
    ):
        return True
    skipped_bare = {
        str(j.get("name"))
        for j in jobs
        if j.get("name") in ("test", "tui-e2e") and j.get("conclusion") == "skipped"
    }
    return skipped_bare == {"test", "tui-e2e"}


def _fetch_commit_cached(
    fetch: Fetch, repo: str, sha: str, cache: dict[str, dict[str, Any] | None]
) -> dict[str, Any] | None:
    """Fetch ``/repos/<repo>/commits/<sha>`` once per SHA; return ``None`` on API doubt."""
    if sha not in cache:
        try:
            loaded = fetch(f"/repos/{repo}/commits/{sha}")
            cache[sha] = loaded if isinstance(loaded, dict) else None
        except ApiError:
            cache[sha] = None
    return cache[sha]


def _sha_is_covered(
    fetch: Fetch,
    repo: str,
    sha: str,
    run_id: int,
    commit_cache: dict[str, dict[str, Any] | None] | None = None,
) -> tuple[bool, str]:
    """Check whether ``sha`` already has a full verdict or a live covering run on ``main``."""
    cache = commit_cache if commit_cache is not None else {}
    for run in sorted(_main_runs(fetch, repo, sha), key=lambda r: -int(r.get("id") or 0)):
        rid = run.get("id")
        if rid == run_id:
            continue
        status = run.get("status")
        if status == "completed":
            # A cancelled/timed-out run is no verdict even if some shards finished.
            if run.get("conclusion") in ("success", "failure") and _has_full_verdict(
                _attempt_jobs(fetch, repo, run)
            ):
                return True, (
                    f"HOURLY SKIP: {sha} already has a full verdict "
                    f"({run.get('conclusion')}) in full-suite run {rid}"
                )
            continue
        if status not in _LIVE_STATUSES:
            continue
        jobs = _attempt_jobs(fetch, repo, run)
        if _matrix_jobs(jobs, "test") or _matrix_jobs(jobs, "tui-e2e"):
            if _live_run_covers_batch(run, jobs):
                return True, f"HOURLY SKIP: full-suite run {rid} is already testing {sha}"
            # Expanded matrix is an incremental release-bump subset (1-2 shards)
            # or already cancelled/skipped; never fall through to deciding.
            continue
        if _live_run_already_declined(jobs):
            continue
        message = str((run.get("head_commit") or {}).get("message") or "")
        deciding = run.get("event") == "schedule"
        if not deciding and run.get("event") == "push" and is_release_message(message):
            # Only a non-bump release commit is guaranteed to run the full matrix;
            # a verified 1-line pyproject.toml bump may run a 1-2 shard
            # ``release_bump_tiered`` subset (or skip if HEAD^ is already covered,
            # which check_hourly handles via the parent check). Fail safe on API
            # doubt: if the commit cannot be inspected, do not skip the batch.
            commit = _fetch_commit_cached(fetch, repo, sha, cache)
            if commit is not None:
                is_bump, _ = is_release_bump_commit(commit)
                deciding = not is_bump
        if deciding and isinstance(rid, int) and rid < run_id:
            return (
                True,
                f"HOURLY SKIP: older full-suite run {rid} ({run.get('event')}) covers {sha}",
            )
    return False, ""


def check_hourly(fetch: Fetch, repo: str, sha: str, run_id: int) -> tuple[bool, str]:
    """``(skip, why)`` for the 6-hourly batch on main tip ``sha``.

    Skip ONLY when another run already covers this exact SHA (or its parent
    ``HEAD^`` when ``sha`` is a verified version-only ``release_bump``):
      * a completed run with a full verdict. RED counts too, deliberately: a
        batch re-run of an unchanged red tip would burn runner-minutes
        re-proving a verdict owners already have (fix forward moves the tip,
        which the next batch tests; the nightly re-runs it once a day);
      * a live run whose expanded matrix covers the full batch/matrix (a 1-2
        shard incremental ``release_bump_tiered`` push never suppresses the
        6-hourly batch);
      * an OLDER (lower id) live schedule or non-bump release-push run still
        deciding -- each runs in full or itself defers to a real verdict. Only
        OLDER ones: two runs deciding at once must not each wait for the other.
    Anything else, including every API doubt, runs in full.
    """
    try:
        commit_cache: dict[str, dict[str, Any] | None] = {}
        covered, why = _sha_is_covered(fetch, repo, sha, run_id, commit_cache)
        if covered:
            return True, why
        # If the main tip is a verified 1-line release bump whose parent HEAD^
        # is already covered, skip re-running the batch on unchanged product code.
        commit = _fetch_commit_cached(fetch, repo, sha, commit_cache)
        if isinstance(commit, dict):
            is_bump, parent_sha = is_release_bump_commit(commit)
            if is_bump and parent_sha:
                parent_covered, parent_why = _sha_is_covered(
                    fetch, repo, parent_sha, run_id, commit_cache
                )
                if parent_covered:
                    return (
                        True,
                        f"HOURLY SKIP: {sha} is a version-only release bump and parent "
                        f"{parent_sha} is already covered ({parent_why})",
                    )
    except (ApiError, KeyError, IndexError, TypeError, ValueError) as exc:
        return False, f"cannot prove {sha} is covered ({exc}): running in full"
    return False, f"batch ({HOURLY_CRON}): {sha} has no full run yet: runs in full"


def _axis_problems(
    jobs: list[dict[str, Any]], axes: tuple[tuple[str, tuple[str, ...]], ...]
) -> list[str]:
    problems: list[str] = []
    gates = [j for j in jobs if j.get("name") == MERGE_GATE_JOB]
    if len(gates) != 1 or gates[0].get("conclusion") != "success":
        problems.append(f"`{MERGE_GATE_JOB}` is not exactly one green job")
    for prefix, axis in axes:
        expanded = _matrix_jobs(jobs, prefix)
        red = [str(j.get("name")) for j in expanded if j.get("conclusion") != "success"]
        if red:
            problems.append(f"{prefix} not green: {', '.join(sorted(red))}")
        # The first matrix value in the job name, e.g. `test (3.12, 0)` -> 3.12.
        seen = _matrix_axis_values(expanded, prefix)
        missing = [value for value in axis if value not in seen]
        if missing:
            problems.append(f"{prefix} never ran for {', '.join(missing)} (skipped or batched)")
    return problems


def full_matrix_problems(jobs: list[dict[str, Any]]) -> list[str]:
    """Why ``jobs`` (one attempt) is NOT a release-grade full-matrix run; empty when it is."""
    return _axis_problems(
        jobs,
        (
            ("test", RELEASE_PYTHONS),
            ("coverage-report", RELEASE_PYTHONS),
            ("tui-e2e", RELEASE_OSES),
        ),
    )


def _matrix_shards(jobs: list[dict[str, Any]], prefix: str, axis_value: str) -> set[str]:
    """Return shard identifiers seen in ``<prefix> (<axis_value>, <shard>)`` job names."""
    shards: set[str] = set()
    head = prefix + " ("
    for job in jobs:
        name = str(job.get("name") or "")
        if not name.startswith(head) or not name.endswith(")"):
            continue
        inner = name[len(head) : -1]
        parts = [p.strip() for p in inner.split(",")]
        if len(parts) >= 2 and parts[0] == axis_value:
            shards.add(parts[1])
    return shards


def batch_or_full_problems(jobs: list[dict[str, Any]]) -> list[str]:
    """Why ``jobs`` (one attempt) is NOT a real green full-suite verdict (6h batch or nightly).

    Accepts a full nightly matrix OR a complete 3.13/Linux batch covering all 6
    unit shards (`0..5`) and both Linux E2E shards (`0..1`). Rejects 1-2 shard
    incremental ``release_bump_tiered`` runs so they never masquerade as full
    coverage for ``check_hourly`` or ``find_last_green_main_ancestor``.
    """
    if not full_matrix_problems(jobs):
        return []
    problems = _axis_problems(
        jobs,
        (
            ("test", BATCH_PYTHONS),
            ("tui-e2e", BATCH_OSES),
        ),
    )
    unit_shards = _matrix_shards(jobs, "test", "3.13")
    missing_unit = sorted(_REQUIRED_BATCH_UNIT_SHARDS - unit_shards)
    if missing_unit:
        problems.append(
            f"test (3.13) missing full batch shards {', '.join(missing_unit)} (incremental subset)"
        )
    e2e_shards = _matrix_shards(jobs, "tui-e2e", "ubuntu-latest")
    missing_e2e = sorted(_REQUIRED_BATCH_E2E_SHARDS - e2e_shards)
    if missing_e2e:
        problems.append(
            f"tui-e2e (ubuntu-latest) missing full batch shards {', '.join(missing_e2e)} "
            "(incremental subset)"
        )
    return problems


def check_release(fetch: Fetch, repo: str, sha: str) -> tuple[bool, str]:
    """A release target needs a green full-suite run on ``sha``, or ``HEAD^`` for a bump."""
    if not re.fullmatch(r"[0-9a-f]{40}", sha):
        return False, f"release target must be a full 40-hex SHA, got {sha!r}"
    run, seen = _find_green_main_verdict(fetch, repo, sha, require_full_matrix=True)
    if run is not None:
        return (
            True,
            f"full-suite run {run.get('id')} ({run.get('event')}) on {sha} "
            "is green with the full matrix",
        )
    # If ``sha`` itself is a verified 1-line pyproject.toml release bump whose
    # parent ``HEAD^`` already has a green full-suite verdict on main, accept
    # that parent verdict (the bump changed zero runtime code; release-gate.yml
    # verifies packaging/version/i18n on the exact bump SHA).
    try:
        commit = fetch(f"/repos/{repo}/commits/{sha}")
    except ApiError:
        commit = None
    if isinstance(commit, dict):
        is_bump, parent_sha = is_release_bump_commit(commit)
        if is_bump and parent_sha:
            # Accept a green 3.13/Linux batch run (or verified incremental
            # release-bump push run) on the exact bump SHA itself before
            # falling back to checking parent HEAD^ (nightly covers 3.12/macOS/
            # coverage, and release-gate.yml verifies packaging/version/i18n).
            bump_batch_run, _ = _find_green_main_verdict(
                fetch, repo, sha, require_full_matrix=False
            )
            if bump_batch_run is not None:
                return (
                    True,
                    f"release-bump {sha} has green 3.13/Linux full-suite run "
                    f"{bump_batch_run.get('id')} ({bump_batch_run.get('event')})",
                )
            for bump_run in sorted(
                _main_runs(fetch, repo, sha), key=lambda r: -int(r.get("id") or 0)
            ):
                if (
                    bump_run.get("event") == "push"
                    and bump_run.get("status") == "completed"
                    and bump_run.get("conclusion") == "success"
                    and _release_bump_incremental_ok(_attempt_jobs(fetch, repo, bump_run))
                ):
                    return (
                        True,
                        f"release-bump {sha} has green verified incremental full-suite run "
                        f"{bump_run.get('id')} (push)",
                    )
            parent_run, parent_seen = _find_green_main_verdict(
                fetch, repo, parent_sha, require_full_matrix=False
            )
            if parent_run is not None:
                return (
                    True,
                    f"release-bump {sha} inherits green full-suite run {parent_run.get('id')} "
                    f"({parent_run.get('event')}) on parent {parent_sha}",
                )
            seen.append(
                f"parent {parent_sha}: "
                + (" | ".join(parent_seen) if parent_seen else "no full-suite run on main")
            )
    if not seen:
        return False, f"no full-suite run on main tested {sha}"
    return False, f"no green full-matrix run on {sha} ({' | '.join(seen)})"


_PR_MERGE = re.compile(r"^Merge pull request #(\d+)")
_PR_SQUASH = re.compile(r"\(#(\d+)\)\s*$")


def _pr_line(commit: dict[str, Any]) -> str:
    """``#N title (sha7)`` for a first-parent commit; the raw subject when no PR is named."""
    sha7 = str(commit.get("sha") or "")[:7]
    lines = [
        line.strip() for line in str((commit.get("commit") or {}).get("message") or "").splitlines()
    ]
    subject = lines[0] if lines else ""
    merge = _PR_MERGE.match(subject)
    if merge:
        body = [line for line in lines[1:] if line]
        return f"#{merge.group(1)} {body[0] if body else subject} ({sha7})"
    squash = _PR_SQUASH.search(subject)
    if squash:
        return f"#{squash.group(1)} {_PR_SQUASH.sub('', subject).strip()} ({sha7})"
    return f"{subject} ({sha7}, no PR number)"


def _ts(value: Any) -> datetime | None:
    try:
        return datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except ValueError:
        return None


def _too_quick_for_full_run(run: dict[str, Any]) -> bool:
    started, ended = _ts(run.get("run_started_at")), _ts(run.get("updated_at"))
    return bool(started and ended and (ended - started).total_seconds() < MIN_FULL_RUN_SECONDS)


def _success_runs_newest_first(fetch: Fetch, repo: str) -> Iterator[dict[str, Any]]:
    """Main ``success`` runs, newest first, lazily, within the page and age bounds.

    Unlike ``_paged`` an overflow is NOT an error: this caller wants the
    newest qualifying run, not the whole list, and stopping early is the point.
    """
    path = f"/repos/{repo}/actions/workflows/{FULL_WORKFLOW}/runs?branch=main&status=success"
    newest: datetime | None = None
    for page in range(1, RED_RANGE_MAX_PAGES + 1):
        payload = fetch(f"{path}&per_page={PER_PAGE}&page={page}")
        batch = payload.get("workflow_runs") if isinstance(payload, dict) else None
        if not isinstance(batch, list):
            raise ApiError(f"unexpected payload for {path}")
        for run in batch:
            if not isinstance(run, dict):
                continue
            created = _ts(run.get("created_at"))
            if created is not None:
                newest = newest or created
                if newest - created > timedelta(days=RED_RANGE_MAX_AGE_DAYS):
                    return
            yield run
        if len(batch) < PER_PAGE:
            return


def red_range(fetch: Fetch, repo: str, sha: str, run_id: int) -> str:
    """The text naming ``<last green full main SHA>..<sha>`` and its merged PRs.

    Raises on any API doubt or when no green full run lies within the bounds;
    ``main`` turns that into a fail-soft message.
    """
    inspected = 0
    for run in _success_runs_newest_first(fetch, repo):
        if not (
            run.get("head_branch") == "main"
            and run.get("event") in _MAIN_EVENTS
            and run.get("conclusion") == "success"
            and run.get("head_sha") != sha
            and run.get("id") != run_id
            and _full_name(run, "repository") == repo
        ) or _too_quick_for_full_run(run):
            continue
        if inspected >= MAX_GREEN_CANDIDATES:
            break
        inspected += 1
        # Run-level success includes BATCHED and RELEASE BUMP SKIP runs whose
        # heavy jobs all skipped; only a run whose suite actually ran green
        # (either full nightly matrix or 6-hourly batch) is a "last green".
        jobs = _attempt_jobs(fetch, repo, run)
        if not (
            _has_full_verdict(jobs)
            and (not full_matrix_problems(jobs) or not batch_or_full_problems(jobs))
        ):
            continue
        green = str(run.get("head_sha"))
        compare = fetch(f"/repos/{repo}/compare/{green}...{sha}")
        if compare.get("status") != "ahead":
            continue  # not an ancestor of this SHA (e.g. a newer green): keep looking
        by_sha = {c.get("sha"): c for c in compare.get("commits") or [] if isinstance(c, dict)}
        lines: list[str] = []
        cur: Any = sha
        while cur in by_sha and cur != green:
            commit = by_sha[cur]
            lines.append(f"- {_pr_line(commit)}")
            parents = commit.get("parents") or []
            cur = parents[0].get("sha") if parents and isinstance(parents[0], dict) else None
        partial = (
            ""
            if cur == green
            else (
                f"\n(partial: the compare API returned {len(by_sha)} of "
                f"{compare.get('total_commits')} commits; run the git command for the rest)"
            )
        )
        return (
            f"RED BATCH RANGE: {green}..{sha} ({len(lines)} first-parent commits since the "
            f"last green full main run {run.get('id')})\n"
            + "\n".join(lines)
            + partial
            + f"\nreproduce: git log --first-parent --oneline {green}..{sha}"
        )
    raise ApiError(
        f"no green full-matrix main ancestor within {RED_RANGE_MAX_PAGES} pages / "
        f"{RED_RANGE_MAX_AGE_DAYS} days ({inspected} runs' jobs inspected)"
    )


def _write(path: str | None, text: str) -> None:
    if path:
        with open(path, "a", encoding="utf-8") as handle:
            handle.write(text)


def _local_token() -> str:
    token = os.environ.get("GH_TOKEN") or os.environ.get("GITHUB_TOKEN")
    if token:
        return token
    return subprocess.run(  # noqa: S603
        ["gh", "auth", "token"],  # noqa: S607
        capture_output=True,
        text=True,
        check=True,
        timeout=20,
    ).stdout.strip()


def _parse(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fast-CI precondition for the full suite")
    parser.add_argument("--event", required=True)
    parser.add_argument("--repo", required=True)
    parser.add_argument(
        "--api-url", default=os.environ.get("GITHUB_API_URL", "https://api.github.com")
    )
    parser.add_argument("--pr", type=int)
    parser.add_argument("--head-sha", default="")
    parser.add_argument("--head-repo", default="")
    parser.add_argument("--ref-name", default="")
    parser.add_argument("--sha", default="")
    parser.add_argument("--ref", default="", help="full ref, e.g. refs/heads/main")
    parser.add_argument(
        "--schedule",
        default="",
        help="github.event.schedule: tells the hourly batch from the nightly",
    )
    parser.add_argument("--run-id", type=int, default=0, help="this run's id (never counts itself)")
    parser.add_argument(
        "--release-check", action="store_true", help="verify a green full-matrix run on --sha"
    )
    parser.add_argument(
        "--red-range",
        action="store_true",
        help="name the merge range of a red main run (fail-soft)",
    )
    parser.add_argument("--github-output")
    parser.add_argument("--summary")
    parser.add_argument("--local", action="store_true", help="token from env or `gh auth token`")
    return parser.parse_args(argv)


def _release_main(fetch: Fetch, args: argparse.Namespace) -> int:
    """``make release-check``: fail closed; exit 0 only on a verified full green run."""
    # A malformed SHA is an operator typo, not a missing run: answer with the
    # usage line (exit 2, like a missing SHA) instead of "wait for its run".
    if not re.fullmatch(r"[0-9a-f]{40}", args.sha or ""):
        print(
            f"usage: make release-check SHA=<40-hex main SHA> (got {args.sha!r}; "
            "use the full lowercase SHA from `git rev-parse origin/main`)",
            file=sys.stderr,
        )
        return EXIT_USAGE
    try:
        ok, why = check_release(fetch, args.repo, args.sha)
    except (ApiError, KeyError, IndexError, TypeError, ValueError) as exc:
        print(f"RELEASE CHECK UNKNOWN: GitHub API unavailable ({exc}); do not cut the release")
        return EXIT_UNKNOWN
    if ok:
        print(f"RELEASE CHECK OK: {why}")
        return 0
    print(
        f"RELEASE CHECK FAILED: {why}. Do not run `gh release create`. Next: wait for the "
        "release commit's own full-suite push run (gh run list --workflow full-suite.yml "
        f"--commit {args.sha}); if it is red, fix forward and cut on the new bump."
    )
    return EXIT_NOT_GREEN


def _red_range_main(fetch: Fetch, args: argparse.Namespace) -> int:
    """Fail-SOFT by contract: always exit 0, so it can never change a run's colour."""
    if args.event == "pull_request" or args.ref != "refs/heads/main" or not args.sha:
        text = "red range: not a main run (a PR gate names its own head); nothing to report"
    else:
        try:
            text = red_range(fetch, args.repo, args.sha, args.run_id)
        except Exception as exc:  # noqa: BLE001 -- fail-soft is the contract
            text = (
                # Not `gh run list --status success`: under batching most of
                # those are BATCHED/HOURLY-SKIP runs that tested nothing (R2).
                f"RED BATCH RANGE unavailable ({type(exc).__name__}: {exc}). Find the last "
                "green full main run: a full-suite main run whose test jobs RAN green "
                "(confirm a candidate SHA with `make release-check SHA=<sha>`, exit 0 "
                "= full matrix green on it), then git log --first-parent --oneline "
                f"<green>..{args.sha}"
            )
    print(text)
    try:
        _write(args.summary, f"### Red main run: merge range\n\n```\n{text}\n```\n")
    except OSError:
        pass
    return 0


def main(argv: list[str] | None = None, *, fetch: Fetch | None = None) -> int:
    args = _parse(argv)
    try:
        token = _local_token() if args.local else os.environ.get("GITHUB_TOKEN", "")
    except (subprocess.SubprocessError, OSError):
        token = ""
    if not token:
        if args.red_range:  # fail-soft: never colour a run over a missing token
            print("RED BATCH RANGE unavailable: no GitHub token")
            return 0
        print("::error title=Fast-CI precondition::no GitHub token available", file=sys.stderr)
        return EXIT_UNKNOWN
    if fetch is None:
        fetch = make_fetch(args.api_url, token)
    if args.release_check:
        return _release_main(fetch, args)
    if args.red_range:
        return _red_range_main(fetch, args)
    superseded = False
    release_bump_skip = False
    release_bump_batch = False
    release_bump_base = ""
    delta_plan: dict[str, str] = {}
    unknown = False
    rerun = ""
    try:
        if args.event == "pull_request":
            if not (args.pr and args.head_sha and args.head_repo):
                ok, why = False, "pull_request event without PR number/head SHA/head repo"
            else:
                ok, why = check_pull_request(
                    fetch, args.repo, args.pr, args.head_sha, args.head_repo
                )
            rerun = f"after CI Gate is green: make merge-gate PR={args.pr}"
        elif args.event == "workflow_dispatch":
            if not (args.ref_name and args.sha):
                ok, why = False, "dispatch without ref name/SHA"
            else:
                ok, why = check_dispatch(fetch, args.repo, args.ref_name, args.sha)
            rerun = (
                f"dispatch ci.yml on {args.ref_name} first: gh workflow run ci.yml "
                f"--ref {args.ref_name}; wait for CI Gate; then dispatch full-suite"
            )
        elif args.event == "push" and args.ref == "refs/heads/main" and args.sha:
            (
                ok,
                superseded,
                release_bump_skip,
                release_bump_batch,
                release_bump_base,
                delta_plan,
                why,
            ) = classify_main_push_detail(
                fetch, args.repo, args.sha, args.api_url, run_id=args.run_id
            )
        elif args.event == "schedule" and args.schedule == HOURLY_CRON and args.sha:
            # The 6-hourly batch shares the `superseded` output with the push
            # path: heavy jobs skip and the aggregate is grey, never green.
            superseded, why = check_hourly(fetch, args.repo, args.sha, args.run_id)
            ok = not superseded
        else:  # the nightly, tag pushes, anything else: never gated, always full.
            ok, why = True, f"{args.event}: not gated, runs in full"
    except ApiError as exc:
        ok, why = False, f"GitHub API unavailable ({exc}); unknown is not green"
        unknown = True
    extra_lines = "".join(f"{k}={v}\n" for k, v in delta_plan.items())
    _write(
        args.github_output,
        f"ok={'true' if ok else 'false'}\n"
        f"superseded={'true' if superseded else 'false'}\n"
        f"release_bump_skip={'true' if release_bump_skip else 'false'}\n"
        f"release_bump_batch={'true' if release_bump_batch else 'false'}\n"
        f"release_bump_base={release_bump_base}\n"
        f"{extra_lines}",
    )
    if superseded or release_bump_skip:
        line = why
    elif ok:
        line = f"FAST-CI OK: {why}"
    else:
        line = f"FAST-CI NOT GREEN: {why}. Full suite not started." + (
            f" Next: {rerun}." if rerun else ""
        )
    print(line)
    _write(args.summary, f"### Fast-CI precondition\n\n{line}\n")
    if not ok and not superseded and not release_bump_skip:
        print(f"::error title=Fast-CI precondition::{line}")
        return EXIT_UNKNOWN if unknown else EXIT_NOT_GREEN
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
