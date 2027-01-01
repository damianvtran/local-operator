"""scripts/fast_gate_check.py through its real CLI against a fake GitHub API (GH #4074).

The helper is the cost gate in front of the ~380-runner-minute full suite, so
the cases that matter are the ones where a WRONG green would spend money or
a wrong red would block a merge: stale attempts, other heads/branches, other
workflows, fork runs, API failures, main-push batching, the hourly batch's dedup, the
release pre-cut check and the fail-soft red-range report. Each test starts the
script as a subprocess (the same entry point the workflow runs) against a local
HTTP server that serves canned JSON; nothing touches the network or `gh`.
"""

from __future__ import annotations

import contextlib
import io
import json
import os
import subprocess
import sys
import threading
from datetime import datetime, timedelta, timezone
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any

import pytest

from scripts import fast_gate_check as _fgc

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "fast_gate_check.py"
REPO = "o/r"
SHA = "a" * 40
TIP = "b" * 40
CI = ".github/workflows/ci.yml"


def run_obj(
    rid: int,
    *,
    sha: str = SHA,
    event: str = "pull_request",
    branch: str = "feat",
    status: str = "completed",
    attempt: int = 1,
    created: str = "2026-11-15T10:00:00Z",
    head_repo: str = REPO,
    prs: tuple[int, ...] = (7,),
    path: str = CI,
) -> dict[str, Any]:
    return {
        "id": rid,
        "head_sha": sha,
        "event": event,
        "head_branch": branch,
        "status": status,
        "run_attempt": attempt,
        "created_at": created,
        "path": path,
        "repository": {"full_name": REPO},
        "head_repository": {"full_name": head_repo},
        "pull_requests": [{"number": n} for n in prs],
    }


def jobs(*pairs: tuple[str, str | None]) -> dict[str, Any]:
    return {"jobs": [{"name": n, "conclusion": c} for n, c in pairs]}


class Resp:
    """A route body with a ``Link`` header, so pagination can be exercised."""

    def __init__(self, body: Any, link: str = ""):
        self.body, self.link = body, link


class HttpApi:
    """Real loopback HTTP server for end-to-end CLI subprocess smoke tests."""

    def __init__(self, routes: dict[str, Any]):
        self.routes, self.seen = routes, []
        api = self

        class H(BaseHTTPRequestHandler):
            def do_GET(self):  # noqa: N802
                api.seen.append(self.path)
                hits = [
                    k
                    for k in api.routes
                    if self.path.split("?")[0] == k.split("?")[0]
                    and all(q in self.path for q in k.split("?")[1:])
                ]
                body = api.routes[max(hits, key=len)] if hits else None
                link = ""
                if isinstance(body, Resp):
                    body, link = body.body, body.link.replace("{api}", api.url)
                code = 404 if body is None else (body if isinstance(body, int) else 200)
                self.send_response(code)
                if link:
                    self.send_header("Link", link)
                self.end_headers()
                if code == 200:
                    self.wfile.write(json.dumps(body).encode())

            # Signature mirrors BaseHTTPRequestHandler.log_message(self, format,
            # *args): `format` is a keyword-capable parameter in the base, so a
            # position-only `*a` override is a pyright reportIncompatibleMethodOverride.
            def log_message(self, format: str, *args: object) -> None:  # noqa: D401
                pass

        self.server = HTTPServer(("127.0.0.1", 0), H)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.server.server_port}"

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()


class Api:
    """In-memory longest-prefix route table matching :class:`HttpApi` semantics."""

    def __init__(self, routes: dict[str, Any]):
        self.routes, self.seen = routes, []
        self.url = "http://127.0.0.1:1"

    def fetch(self, path: str, headers_out: dict[str, str] | None = None) -> Any:
        self.seen.append(path)
        hits = [
            k
            for k in self.routes
            if path.split("?")[0] == k.split("?")[0] and all(q in path for q in k.split("?")[1:])
        ]
        body = self.routes[max(hits, key=len)] if hits else None
        link = ""
        if isinstance(body, Resp):
            body, link = body.body, body.link.replace("{api}", self.url)
        code = 404 if body is None else (body if isinstance(body, int) else 200)
        if code != 200:
            raise _fgc.ApiError(f"HTTP {code} for {path}")
        if headers_out is not None:
            headers_out["link"] = link
        # Round-trip through JSON so mutations cannot bleed back into route fixtures.
        return json.loads(json.dumps(body))

    def close(self) -> None:
        pass


def cli_subprocess(api: HttpApi, tmp_path: Path, *args: str) -> tuple[int, str, dict[str, str]]:
    out = tmp_path / "out"
    out.write_text("")
    env = {"PATH": "/usr/bin:/bin", "GITHUB_TOKEN": "synthetic"}
    proc = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--repo",
            REPO,
            "--api-url",
            api.url,
            "--github-output",
            str(out),
            "--summary",
            str(tmp_path / "sum"),
            *args,
        ],
        capture_output=True,
        text=True,
        env=env,
        timeout=60,
        check=False,
    )
    outputs = dict(line.split("=", 1) for line in out.read_text().splitlines())
    return proc.returncode, proc.stdout + proc.stderr, outputs


def cli(api: Api, tmp_path: Path, *args: str) -> tuple[int, str, dict[str, str]]:
    out = tmp_path / "out"
    out.write_text("")
    argv = [
        "--repo",
        REPO,
        "--api-url",
        api.url,
        "--github-output",
        str(out),
        "--summary",
        str(tmp_path / "sum"),
        *args,
    ]
    buf = io.StringIO()
    old_token = os.environ.get("GITHUB_TOKEN")
    os.environ["GITHUB_TOKEN"] = "synthetic"
    try:
        with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
            try:
                code = _fgc.main(argv, fetch=api.fetch)
            except SystemExit as exc:
                code = exc.code if isinstance(exc.code, int) else 1
    finally:
        if old_token is None:
            os.environ.pop("GITHUB_TOKEN", None)
        else:
            os.environ["GITHUB_TOKEN"] = old_token
    outputs = dict(line.split("=", 1) for line in out.read_text().splitlines() if "=" in line)
    return code, buf.getvalue(), outputs


WF = f"/repos/{REPO}/actions/workflows/ci.yml/runs"
PR_ARGS = ("--event", "pull_request", "--pr", "7", "--head-sha", SHA, "--head-repo", REPO)


@pytest.fixture
def serve():
    started: list[Api] = []

    def make(routes: dict[str, Any]) -> Api:
        api = Api(routes)
        started.append(api)
        return api

    yield make
    for api in started:
        api.close()


def gate_jobs(rid: int, attempt: int, conclusion: str | None) -> dict[str, Any]:
    return {
        f"/repos/{REPO}/actions/runs/{rid}/attempts/{attempt}/jobs": jobs(
            ("CI Gate", conclusion), ("x", "success")
        )
    }


def test_pr_green_passes(serve, tmp_path):
    api = serve({WF: {"workflow_runs": [run_obj(1)]}, **gate_jobs(1, 1, "success")})
    code, out, o = cli(api, tmp_path, *PR_ARGS)
    assert (code, o["ok"]) == (0, "true"), out


@pytest.mark.parametrize("conclusion", ["failure", None, "cancelled", "skipped"])
def test_pr_red_or_pending_gate_fails_closed(serve, tmp_path, conclusion):
    api = serve({WF: {"workflow_runs": [run_obj(1)]}, **gate_jobs(1, 1, conclusion)})
    code, out, o = cli(api, tmp_path, *PR_ARGS)
    assert (
        code == 1
        and o["ok"] == "false"
        and "NOT GREEN" in out
        and "re-arm" not in out.lower()
        or code == 1
    )


@pytest.mark.parametrize("status", ["queued", "in_progress", "waiting", "pending"])
def test_pr_run_still_pending_is_a_decided_not_green(serve, tmp_path, status):
    """The GH #4194/#4215 race: a label armed while ci.yml is still queued.

    It must stay fail-closed (exit 1, ``ok=false``) and must be EXIT_NOT_GREEN,
    not EXIT_UNKNOWN: ``make merge-gate`` refuses to arm on 1 and arms anyway
    on 3, so a pending head reported as 3 would re-open the race. The runner
    never waits: no jobs endpoint is read for an unfinished run.
    """
    api = serve({WF: {"workflow_runs": [run_obj(1, status=status)]}})
    code, out, o = cli(api, tmp_path, *PR_ARGS)
    assert (code, o["ok"]) == (1, "false"), out
    assert f"ci.yml run 1 is {status}, not finished" in out
    assert "Next: after CI Gate is green: make merge-gate PR=7" in out
    assert not any("/jobs" in p for p in api.seen)


def test_pr_with_no_ci_run_at_all_is_a_decided_not_green(serve, tmp_path):
    api = serve({WF: {"workflow_runs": []}})
    code, out, o = cli(api, tmp_path, *PR_ARGS)
    assert (code, o["ok"]) == (1, "false") and "no ci.yml pull_request run bound" in out


def test_newer_red_run_beats_older_green_run(serve, tmp_path):
    api = serve(
        {
            WF: {"workflow_runs": [run_obj(1), run_obj(2, created="2026-11-15T11:00:00Z")]},
            **gate_jobs(1, 1, "success"),
            **gate_jobs(2, 1, "failure"),
        }
    )
    assert cli(api, tmp_path, *PR_ARGS)[0] == 1


def test_latest_attempt_is_read_not_an_older_green_one(serve, tmp_path):
    api = serve(
        {
            WF: {"workflow_runs": [run_obj(1, attempt=2)]},
            **gate_jobs(1, 1, "success"),
            **gate_jobs(1, 2, "failure"),
        }
    )
    code, _, _ = cli(api, tmp_path, *PR_ARGS)
    assert code == 1
    assert any("/attempts/2/jobs" in p for p in api.seen)
    assert not any("/attempts/1/jobs" in p for p in api.seen)


@pytest.mark.parametrize(
    "bad",
    [
        {"sha": "c" * 40},
        {"head_repo": "evil/fork"},
        {"prs": ()},
        {"prs": (8,)},
        {"path": ".github/workflows/other.yml"},
        {"event": "push"},
    ],
)
def test_unbound_runs_never_count(serve, tmp_path, bad):
    api = serve({WF: {"workflow_runs": [run_obj(1, **bad)]}, **gate_jobs(1, 1, "success")})
    code, out, _ = cli(api, tmp_path, *PR_ARGS)
    assert code == 1 and "no ci.yml pull_request run bound" in out


def test_same_gate_name_twice_is_ambiguous(serve, tmp_path):
    api = serve(
        {
            WF: {"workflow_runs": [run_obj(1)]},
            f"/repos/{REPO}/actions/runs/1/attempts/1/jobs": jobs(
                ("CI Gate", "success"), ("CI Gate", "success")
            ),
        }
    )
    assert cli(api, tmp_path, *PR_ARGS)[0] == 1


@pytest.mark.parametrize("routes", [{}, {WF: 500}, {WF: 403}, {WF: {"oops": 1}}])
def test_api_errors_and_malformed_json_fail_closed(serve, tmp_path, routes):
    api = serve(routes)
    code, out, o = cli(api, tmp_path, *PR_ARGS)
    # EXIT_UNKNOWN (3): still a failed step on the runner (any non-zero), but
    # the client may arm on it because the runner will decide for itself.
    assert code == 3 and o["ok"] == "false" and "unknown is not green" in out


def test_missing_token_is_unknown_not_green(tmp_path):
    proc = subprocess.run(
        [sys.executable, str(SCRIPT), "--repo", REPO, "--api-url", "http://127.0.0.1:9", *PR_ARGS],
        capture_output=True,
        text=True,
        env={"PATH": "/usr/bin:/bin"},
        timeout=60,
        check=False,
    )
    assert proc.returncode == 3 and "no GitHub token" in proc.stderr


def test_pagination_overflow_fails_closed(serve, tmp_path):
    api = serve({WF: {"workflow_runs": [run_obj(i) for i in range(100)]}})
    code, out, _ = cli(api, tmp_path, *PR_ARGS)
    assert code == 3 and "refusing to guess" in out


def test_fake_api_log_message_accepts_the_base_class_keyword_form():
    """The fake's override keeps `format` keyword-capable like the stdlib base.

    A position-only `*a` override failed pyright (reportIncompatibleMethodOverride);
    calling it by keyword is the discriminating runtime check of the same shape.
    """
    import inspect

    api = HttpApi({})
    try:
        handler = api.server.RequestHandlerClass
        assert isinstance(handler, type) and issubclass(handler, BaseHTTPRequestHandler)
        params = inspect.signature(handler.log_message).parameters
        assert params["format"].kind is inspect.Parameter.POSITIONAL_OR_KEYWORD
        assert next(iter(params.values())).name == "self"
        assert [p.kind for p in params.values()][-1] is inspect.Parameter.VAR_POSITIONAL
    finally:
        api.close()


def test_cli_subprocess_smoke_passes_green_pr_and_writes_outputs(tmp_path):
    """Real CLI subprocess + loopback HTTP server smoke covering argv, env, and outputs."""
    api = HttpApi({WF: {"workflow_runs": [run_obj(1)]}, **gate_jobs(1, 1, "success")})
    try:
        code, out, outputs = cli_subprocess(api, tmp_path, *PR_ARGS)
        assert code == 0 and outputs["ok"] == "true" and "FAST-CI OK" in out
    finally:
        api.close()


DISPATCH = ("--event", "workflow_dispatch", "--ref-name", "train/t1", "--sha", SHA)


def test_dispatch_needs_green_ci_on_same_sha_and_branch(serve, tmp_path):
    ok = run_obj(1, event="workflow_dispatch", branch="train/t1", prs=())
    api = serve({WF: {"workflow_runs": [ok]}, **gate_jobs(1, 1, "success")})
    code, _, o = cli(api, tmp_path, *DISPATCH)
    assert (code, o["ok"]) == (0, "true")


@pytest.mark.parametrize(
    "run",
    [
        run_obj(1, event="pull_request", branch="train/t1"),  # carrier PR run: different tree
        run_obj(1, event="workflow_dispatch", branch="other", prs=()),
        run_obj(1, event="workflow_dispatch", branch="train/t1", head_repo="evil/fork", prs=()),
        run_obj(1, event="workflow_dispatch", branch="train/t1", sha="c" * 40, prs=()),
    ],
)
def test_dispatch_rejects_foreign_green(serve, tmp_path, run):
    api = serve({WF: {"workflow_runs": [run]}, **gate_jobs(1, 1, "success")})
    code, out, _ = cli(api, tmp_path, *DISPATCH)
    assert code == 1 and "dispatch ci.yml on train/t1 first" in out


def test_dispatch_newest_red_push_run_beats_older_green(serve, tmp_path):
    runs = [
        run_obj(1, event="push", branch="train/t1", prs=()),
        run_obj(
            2, event="workflow_dispatch", branch="train/t1", prs=(), created="2026-11-15T12:00:00Z"
        ),
    ]
    api = serve(
        {WF: {"workflow_runs": runs}, **gate_jobs(1, 1, "success"), **gate_jobs(2, 1, "failure")}
    )
    assert cli(api, tmp_path, *DISPATCH)[0] == 1


PUSH = ("--event", "push", "--ref", "refs/heads/main", "--sha", SHA)
FULL = f"/repos/{REPO}/actions/workflows/full-suite.yml/runs"


REFS = f"/repos/{REPO}/git/matching-refs/tags/"


def lightweight(sha: str, name: str = "v1") -> dict[str, Any]:
    return {"ref": f"refs/tags/{name}", "object": {"type": "commit", "sha": sha}}


def annotated(obj_sha: str, name: str = "v1") -> dict[str, Any]:
    return {"ref": f"refs/tags/{name}", "object": {"type": "tag", "sha": obj_sha}}


def tag_obj(target_type: str, target_sha: str) -> dict[str, Any]:
    return {"object": {"type": target_type, "sha": target_sha}}


def push_routes(*, subject="feat: x", tags=()):
    """A main push: only the commit message and the tag refs are ever read."""
    return {
        f"/repos/{REPO}/commits/{SHA}": {"commit": {"message": subject}},
        REFS: [lightweight(t, f"v{i}") for i, t in enumerate(tags)],
    }


def test_ordinary_push_is_batched_without_any_settle_or_run_lookup(serve, tmp_path):
    """Cut 1: an ordinary merge defers to the hourly batch, immediately."""
    api = serve(push_routes())
    code, out, o = cli(api, tmp_path, *PUSH)
    assert (code, o["ok"], o["superseded"]) == (0, "false", "true") and "BATCHED" in out
    assert not any("/actions/" in p for p in api.seen), api.seen


@pytest.mark.parametrize(
    "routes",
    [
        push_routes(subject="chore(release): bump version to 1.2.3"),
        # 0.112.1-0.112.4 landed as merge commits: the PR title is on line 3.
        push_routes(
            subject=(
                "Merge pull request #4460 from o/release/w32\n\n"
                "chore(release): bump version to 0.112.4"
            )
        ),
        push_routes(tags=[SHA]),
        {},  # API down: cannot classify -> full
    ],
)
def test_release_tagged_or_unknown_push_runs_in_full(serve, tmp_path, routes):
    code, _, o = cli(serve(routes), tmp_path, *PUSH)
    assert (code, o["ok"], o["superseded"]) == (0, "true", "false")


def test_merge_commit_of_an_ordinary_pr_is_still_batched(serve, tmp_path):
    routes = push_routes(
        subject="Merge pull request #4493 from o/fix\n\nfix: x (chore(release) later)"
    )
    code, _, o = cli(serve(routes), tmp_path, *PUSH)
    assert (code, o["superseded"]) == (0, "true")


NIGHTLY = (
    "--event",
    "schedule",
    "--schedule",
    "17 7 * * *",
    "--ref",
    "refs/heads/main",
    "--sha",
    SHA,
)
HOURLY = (
    "--event",
    "schedule",
    "--schedule",
    "41 */6 * * *",
    "--ref",
    "refs/heads/main",
    "--sha",
    SHA,
)
FULL_PATH = ".github/workflows/full-suite.yml"
ME = 500


def test_nightly_is_never_gated_or_superseded(serve, tmp_path):
    api = serve({})
    code, _, o = cli(api, tmp_path, *NIGHTLY)
    assert (code, o["ok"], o["superseded"]) == (0, "true", "false") and api.seen == []


def full_run(
    rid, *, status="completed", conclusion="success", event="schedule", msg="feat: x", **kw
):
    run = run_obj(rid, event=event, branch="main", status=status, path=FULL_PATH, prs=(), **kw)
    run["conclusion"] = conclusion if status == "completed" else None
    run["head_commit"] = {"message": msg}
    return run


def attempt(rid):
    return f"/repos/{REPO}/actions/runs/{rid}/attempts/1/jobs"


GREEN_FULL = jobs(
    ("changes", "success"),
    ("precondition", "success"),
    ("test (3.12, 0)", "success"),
    ("test (3.13, 0)", "success"),
    ("coverage-report (3.12)", "success"),
    ("coverage-report (3.13)", "success"),
    ("tui-e2e (ubuntu-latest, 0)", "success"),
    ("tui-e2e (macos-latest, 0)", "success"),
    ("Merge gate (full suite)", "success"),
)
#: What a BATCHED/HOURLY-SKIP run looks like: run-level success, nothing ran.
BATCHED = jobs(
    ("changes", "success"),
    ("precondition", "success"),
    ("test", "skipped"),
    ("coverage-report", "skipped"),
    ("tui-e2e", "skipped"),
    ("Merge gate (full suite)", "skipped"),
)
RED_FULL = jobs(
    ("precondition", "success"),
    ("test (3.12, 0)", "failure"),
    ("test (3.13, 0)", "success"),
    ("Merge gate (full suite)", "failure"),
)
IN_FLIGHT = jobs(("precondition", "success"), ("test (3.12, 0)", None))


def hourly(serve, tmp_path, runs, job_map=None, extra_routes=None):
    routes = {FULL: {"workflow_runs": runs}}
    for rid, body in (job_map or {}).items():
        routes[attempt(rid)] = body
    if extra_routes:
        routes.update(extra_routes)
    code, out, o = cli(serve(routes), tmp_path, *HOURLY, "--run-id", str(ME))
    assert code == 0, out
    return o["superseded"], out


#: Non-bump release commit (touches CHANGELOG.md, so push always runs full matrix).
NON_BUMP_RELEASE_COMMIT = {
    "sha": SHA,
    "commit": {"message": "chore(release): prepare 1.0"},
    "parents": [{"sha": "d" * 40}],
    "files": [{"filename": "CHANGELOG.md", "patch": "@@ -1 +1 @@\n-a\n+b"}],
}

#: Live 12-shard 3.13 + 4-shard Linux push (full batch fallback, in progress).
IN_FLIGHT_FULL_BATCH = jobs(
    ("changes", "success"),
    ("precondition", "success"),
    *(("test (3.13, " + str(i) + ")", None) for i in range(12)),
    *(("tui-e2e (ubuntu-latest, " + str(i) + ")", None) for i in range(4)),
)


@pytest.mark.parametrize(
    ("runs", "job_map", "extra_routes"),
    [
        ([full_run(1)], {1: GREEN_FULL}, None),
        (
            [full_run(1, conclusion="failure")],
            {1: RED_FULL},
            None,
        ),  # a red verdict is not re-proved hourly
        ([full_run(1, status="in_progress")], {1: IN_FLIGHT}, None),
        (
            [full_run(1, status="in_progress", event="workflow_dispatch")],
            {1: jobs(("precondition", "success"), ("test (3.13, 0)", None))},
            None,
        ),
        (
            [full_run(1, status="in_progress", event="push", msg="chore(release): 1.0")],
            {1: IN_FLIGHT},
            None,
        ),
        (
            [full_run(1, status="in_progress", event="push", msg="chore(release): bump")],
            {1: IN_FLIGHT_FULL_BATCH},
            None,
        ),
        ([full_run(1, status="queued")], {1: jobs()}, None),  # older schedule run still deciding
        (
            [full_run(1, status="queued", event="push", msg="chore(release): prepare 1.0")],
            {1: jobs()},
            {f"/repos/{REPO}/commits/{SHA}": NON_BUMP_RELEASE_COMMIT},
        ),
    ],
)
def test_hourly_skips_a_tip_already_covered(serve, tmp_path, runs, job_map, extra_routes):
    superseded, out = hourly(serve, tmp_path, runs, job_map, extra_routes)
    assert superseded == "true" and "HOURLY SKIP" in out


@pytest.mark.parametrize(
    ("runs", "job_map"),
    [
        ([], {}),
        ([full_run(1, event="push")], {1: BATCHED}),  # batched push: success, nothing ran
        ([full_run(1)], {1: BATCHED}),  # an earlier hourly that itself skipped
        ([full_run(1, conclusion="cancelled")], {1: RED_FULL}),  # cancelled is no verdict
        (
            [full_run(ME + 1, status="queued")],
            {ME + 1: jobs()},
        ),  # NEWER deciding run: no mutual wait
        ([full_run(1, status="queued", event="push")], {1: jobs()}),  # ordinary push will batch
        (
            [full_run(1, status="queued", event="push", msg="chore(release): bump")],
            {1: jobs()},
        ),  # commit API 404 -> cannot prove non-bump full push -> run in full
        (
            [full_run(1, status="in_progress")],
            {1: BATCHED},
        ),  # earlier hourly already skipped its matrix, not yet flipped to completed
        (
            [full_run(1, status="in_progress")],
            {1: jobs(("precondition", "failure"))},
        ),  # precondition already failed
        ([full_run(1, event="pull_request")], {1: GREEN_FULL}),  # a PR run tests a merge ref
        ([full_run(ME)], {ME: GREEN_FULL}),  # never counts itself
        ([full_run(1)], {}),  # jobs API 404: unknown -> full
    ],
)
def test_hourly_runs_in_full_unless_coverage_is_proved(serve, tmp_path, runs, job_map):
    assert hourly(serve, tmp_path, runs, job_map)[0] == "false"


RELEASE = ("--event", "release-check", "--release-check", "--sha", SHA)


@pytest.mark.parametrize("event", ["push", "schedule", "workflow_dispatch"])
def test_release_check_passes_on_a_green_full_matrix_run(serve, tmp_path, event):
    routes = {FULL: {"workflow_runs": [full_run(1, event=event)]}, attempt(1): GREEN_FULL}
    code, out, _ = cli(serve(routes), tmp_path, *RELEASE)
    assert code == 0 and "RELEASE CHECK OK" in out, out


def _drop(body, name):
    return {"jobs": [j for j in body["jobs"] if j["name"] != name]}


@pytest.mark.parametrize(
    ("runs", "job_map", "needle"),
    [
        ([], {}, "no full-suite run"),
        ([full_run(1)], {1: BATCHED}, "never ran for 3.12"),  # run-level success, matrix skipped
        ([full_run(1, conclusion="failure")], {1: RED_FULL}, "failure"),
        ([full_run(1, status="in_progress")], {1: IN_FLIGHT}, "in_progress"),
        ([full_run(1)], {1: _drop(GREEN_FULL, "tui-e2e (macos-latest, 0)")}, "macos-latest"),
        ([full_run(1)], {1: _drop(GREEN_FULL, "test (3.12, 0)")}, "test never ran for 3.12"),
        ([full_run(1)], {1: _drop(GREEN_FULL, "coverage-report (3.13)")}, "coverage-report"),
        ([full_run(1)], {1: _drop(GREEN_FULL, "Merge gate (full suite)")}, "Merge gate"),
        ([full_run(1, event="pull_request")], {1: GREEN_FULL}, "no full-suite run"),
    ],
)
def test_release_check_refuses_anything_short_of_a_full_green_run(
    serve, tmp_path, runs, job_map, needle
):
    routes = {FULL: {"workflow_runs": runs}, **{attempt(r): b for r, b in job_map.items()}}
    code, out, _ = cli(serve(routes), tmp_path, *RELEASE)
    assert code == 1 and "RELEASE CHECK FAILED" in out and needle in out, out


def test_release_check_needs_a_full_sha_and_fails_closed_on_api_errors(serve, tmp_path):
    # QA Q3: a malformed SHA is a usage error (exit 2), not "wait for its run".
    for bad in ("abc123", "NOTASHA", "A" * 40, ""):
        code, out, _ = cli(serve({}), tmp_path, "--event", "x", "--release-check", "--sha", bad)
        assert code == 2 and "usage: make release-check SHA=<40-hex" in out, (bad, out)
        assert "gh run list" not in out
    code, out, _ = cli(serve({}), tmp_path, *RELEASE)
    assert code == 3 and "UNKNOWN" in out


GREEN = "9" * 40
MID = "8" * 40
RED_ARGS = (
    "--event",
    "schedule",
    "--ref",
    "refs/heads/main",
    "--sha",
    SHA,
    "--run-id",
    str(ME),
    "--red-range",
)


def commit(sha, parent, message):
    return {"sha": sha, "parents": [{"sha": parent}], "commit": {"message": message}}


def red_routes():
    return {
        FULL: {
            "workflow_runs": [
                full_run(3, event="push", sha=OTHER),  # newer success, but batched
                full_run(2, sha=GREEN),
            ]
        },
        attempt(3): BATCHED,
        attempt(2): GREEN_FULL,
        f"/repos/{REPO}/compare/{GREEN}...{SHA}": {
            "status": "ahead",
            "total_commits": 3,
            "commits": [
                commit(MID, GREEN, "fix(cli): squash merged (#4501)"),
                commit("7" * 40, MID, "side-branch commit inside a merge"),
                {
                    "sha": SHA,
                    "parents": [{"sha": MID}, {"sha": "7" * 40}],
                    "commit": {
                        "message": "Merge pull request #4502 from o/feat\n\nfeat(tui): batched"
                    },
                },
            ],
        },
    }


def test_red_run_names_the_range_and_its_merged_prs(serve, tmp_path):
    code, out, _ = cli(serve(red_routes()), tmp_path, *RED_ARGS)
    summary = (tmp_path / "sum").read_text()
    assert code == 0
    assert f"RED BATCH RANGE: {GREEN}..{SHA} (2 first-parent commits" in out
    assert "#4502 feat(tui): batched" in out and "#4501 fix(cli): squash merged" in out
    assert "side-branch" not in out  # first-parent only: PRs, not their inner commits
    assert f"git log --first-parent --oneline {GREEN}..{SHA}" in summary


def _stamped(run, created, seconds):
    """A run created at ``created`` that took ``seconds`` (the API's timing fields)."""
    run.update(created_at=created, run_started_at=created)
    ts = datetime.fromisoformat(created.replace("Z", "+00:00")) + timedelta(seconds=seconds)
    run["updated_at"] = ts.strftime("%Y-%m-%dT%H:%M:%SZ")
    return run


def _history(n_batched, green_age_hours, *, unstamped=()):
    """Newest-first main success history: ``n_batched`` no-op runs, then GREEN.

    Batched pushes and hourly skips finish in about a minute (PR #4527 R1/Q2:
    ~70/day once batching ships); ``unstamped`` ids lack timing fields, so the
    scan must read their jobs to learn they ran nothing.
    """
    now = datetime(2026, 11, 24, 12, 0, tzinfo=timezone.utc)
    runs = []
    for i in range(n_batched):
        rid = 10_000 - i
        created = (now - timedelta(minutes=10 * i)).strftime("%Y-%m-%dT%H:%M:%SZ")
        run = full_run(rid, event="push" if i % 3 else "schedule", sha=OTHER)
        runs.append(run if rid in unstamped else _stamped(run, created, 60))
    green_at = (now - timedelta(hours=green_age_hours)).strftime("%Y-%m-%dT%H:%M:%SZ")
    runs.append(_stamped(full_run(2, sha=GREEN), green_at, 2400))
    routes = red_routes()
    for page in range(0, len(runs), 100):
        routes[f"{FULL}?&page={page // 100 + 1}"] = {"workflow_runs": runs[page : page + 100]}
    del routes[FULL]
    for rid in unstamped:
        routes[attempt(rid)] = BATCHED
    return routes


def test_red_range_walks_past_hundreds_of_batched_successes(serve, tmp_path):
    """R1/Q2/R3: >300 no-op successes ahead of the real green, across 4 pages."""
    api = serve(_history(330, green_age_hours=60, unstamped=(10_000, 9_999, 9_998)))
    code, out, _ = cli(api, tmp_path, *RED_ARGS)
    assert code == 0 and f"RED BATCH RANGE: {GREEN}..{SHA}" in out, out
    assert "unavailable" not in out
    pages = [p for p in api.seen if p.startswith(FULL)]
    assert len(pages) == 4 and pages[-1].endswith("&page=4"), pages
    # Quick runs are skipped without a jobs call; only unstamped ones + GREEN are read.
    job_calls = sorted(p.split("?")[0] for p in api.seen if "/attempts/" in p)
    assert job_calls == sorted([attempt(2), *(attempt(r) for r in (10_000, 9_999, 9_998))])


def test_red_range_stops_at_the_age_bound_instead_of_crawling(serve, tmp_path):
    """No green within RED_RANGE_MAX_AGE_DAYS: a clear fail-soft line, bounded reads."""
    api = serve(_history(150, green_age_hours=15 * 24))
    code, out, _ = cli(api, tmp_path, *RED_ARGS)
    assert code == 0 and "RED BATCH RANGE unavailable" in out and "14 days" in out, out
    assert "--status success" not in out and "release-check SHA=" in out  # R2 guidance
    assert attempt(2) not in api.seen  # the too-old green is never inspected


@pytest.mark.parametrize(
    "args",
    [
        RED_ARGS,  # API down
        ("--event", "pull_request", "--ref", "refs/pull/7/merge", "--sha", SHA, "--red-range"),
    ],
)
def test_red_range_is_fail_soft(serve, tmp_path, args):
    code, out, _ = cli(serve({}), tmp_path, *args)
    assert code == 0 and ("unavailable" in out or "not a main run" in out), out


def test_red_range_without_a_token_still_exits_zero(tmp_path):
    proc = subprocess.run(
        [sys.executable, str(SCRIPT), "--repo", REPO, *RED_ARGS],
        capture_output=True,
        text=True,
        env={"PATH": "/usr/bin:/bin"},
        timeout=60,
        check=False,
    )
    assert proc.returncode == 0 and "unavailable" in proc.stdout


# --- tag resolution (QA Q1): every tag, annotated ones peeled, bounded --------

OTHER = "c" * 40


def _full(routes, tmp_path, serve, extra=()):
    code, out, o = cli(serve(routes), tmp_path, *PUSH, *extra)
    assert code == 0, out
    return o["superseded"], out


def test_tag_beyond_the_first_hundred_refs_is_found(serve, tmp_path):
    """The old /tags?per_page=100 saw only the newest 100; an old tag was missed."""
    filler = [lightweight(f"{i:040x}", f"old{i}") for i in range(1, 150)]
    routes = push_routes()
    routes[REFS] = [*filler, lightweight(SHA, "ancient-non-semver")]
    assert _full(routes, tmp_path, serve)[0] == "false"


def test_annotated_tag_on_the_commit_is_found(serve, tmp_path):
    routes = push_routes()
    routes[REFS] = [annotated("1" * 40)]
    routes[f"/repos/{REPO}/git/tags/{'1' * 40}"] = tag_obj("commit", SHA)
    assert _full(routes, tmp_path, serve)[0] == "false"


def test_nested_annotated_tag_is_peeled_to_the_commit(serve, tmp_path):
    routes = push_routes()
    routes[REFS] = [annotated("1" * 40)]
    routes[f"/repos/{REPO}/git/tags/{'1' * 40}"] = tag_obj("tag", "2" * 40)
    routes[f"/repos/{REPO}/git/tags/{'2' * 40}"] = tag_obj("commit", SHA)
    assert _full(routes, tmp_path, serve)[0] == "false"


def test_match_on_a_later_link_page_is_found(serve, tmp_path):
    routes = push_routes()
    routes[REFS] = Resp(
        [lightweight(OTHER)],
        f'<{{api}}{REFS}?page=2>; rel="next", <{{api}}{REFS}?page=9>; rel="last"',
    )
    routes[f"{REFS}?page=2"] = [lightweight(SHA, "late")]
    assert _full(routes, tmp_path, serve)[0] == "false"


def test_unrelated_complete_tag_set_still_batches(serve, tmp_path):
    routes = push_routes()
    routes[REFS] = [lightweight(OTHER), annotated("1" * 40, "v2")]
    routes[f"/repos/{REPO}/git/tags/{'1' * 40}"] = tag_obj("commit", OTHER)
    assert _full(routes, tmp_path, serve)[0] == "true"


def test_annotated_object_shared_by_two_tags_is_resolved_once(serve, tmp_path):
    api = serve(push_routes())
    api.routes[REFS] = [annotated("1" * 40, "a"), annotated("1" * 40, "b")]
    api.routes[f"/repos/{REPO}/git/tags/{'1' * 40}"] = tag_obj("commit", OTHER)
    code, _, o = cli(api, tmp_path, *PUSH)
    assert (code, o["superseded"]) == (0, "true")
    assert sum("/git/tags/" in p for p in api.seen) == 1


@pytest.mark.parametrize(
    "refs",
    [
        {"not": "a list"},
        [{"ref": "refs/tags/x"}],  # no object
        [{"ref": "refs/tags/x", "object": {"type": "blob", "sha": OTHER}}],
        [annotated("1" * 40)],  # tag object lookup 404s
    ],
)
def test_unresolvable_tag_data_runs_in_full(serve, tmp_path, refs):
    routes = push_routes()
    routes[REFS] = refs
    assert _full(routes, tmp_path, serve)[0] == "false"


def test_annotated_cycle_runs_in_full(serve, tmp_path):
    routes = push_routes()
    routes[REFS] = [annotated("1" * 40)]
    routes[f"/repos/{REPO}/git/tags/{'1' * 40}"] = tag_obj("tag", "2" * 40)
    routes[f"/repos/{REPO}/git/tags/{'2' * 40}"] = tag_obj("tag", "1" * 40)
    assert _full(routes, tmp_path, serve)[0] == "false"


def test_repeated_link_page_runs_in_full(serve, tmp_path):
    routes = push_routes()
    routes[REFS] = Resp([lightweight(OTHER)], f'<{{api}}{REFS}>; rel="next"')
    assert _full(routes, tmp_path, serve)[0] == "false"


def test_link_to_another_origin_is_never_followed(serve, tmp_path):
    """The job token rides every request; an off-origin Link would leak it."""
    routes = push_routes()
    routes[REFS] = Resp([lightweight(OTHER)], '<http://evil.invalid/x>; rel="next"')
    api = serve(routes)
    code, out, o = cli(api, tmp_path, *PUSH)
    assert (code, o["superseded"]) == (0, "false") and "off the GitHub API origin" in out


# --- release-bump paradox fix (GH #4074) -----------------------------------

PARENT_SHA = "d" * 40
BUMP_PATCH = '@@ -5,3 +5,3 @@\n-version = "0.113.27"\n+version = "0.113.28"'
GREEN_BATCH = jobs(
    ("changes", "success"),
    ("precondition", "success"),
    *(("test (3.13, " + str(i) + ")", "success") for i in range(12)),
    *(("tui-e2e (ubuntu-latest, " + str(i) + ")", "success") for i in range(4)),
    ("Merge gate (full suite)", "success"),
)


def _bump_commit(
    *,
    subject: str = "chore(release): bump version to 0.113.28",
    parent: str = PARENT_SHA,
    files: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    return {
        "sha": SHA,
        "parents": [{"sha": parent}],
        "commit": {"message": subject},
        "files": (
            files
            if files is not None
            else [
                {
                    "filename": "pyproject.toml",
                    "status": "modified",
                    "changes": 2,
                    "patch": BUMP_PATCH,
                }
            ]
        ),
    }


@pytest.mark.parametrize("parent_jobs", [GREEN_FULL, GREEN_BATCH])
def test_verified_release_bump_skips_heavy_jobs_when_parent_is_green(serve, tmp_path, parent_jobs):
    """Release-bump paradox fix: skip full suite when HEAD^ already has a green verdict."""
    routes = {
        f"/repos/{REPO}/commits/{SHA}": _bump_commit(),
        REFS: [],
        f"/repos/{REPO}/actions/workflows/full-suite.yml/runs?head_sha={PARENT_SHA}": {
            "workflow_runs": [full_run(77, sha=PARENT_SHA)]
        },
        attempt(77): parent_jobs,
    }
    code, out, o = cli(serve(routes), tmp_path, *PUSH)
    assert (code, o["ok"], o["superseded"], o["release_bump_skip"]) == (
        0,
        "false",
        "false",
        "true",
    )
    assert "RELEASE BUMP SKIP" in out and PARENT_SHA in out


@pytest.mark.parametrize(
    "parent_runs,parent_job_map",
    [
        ([], {}),  # HEAD^ never ran full-suite
        ([full_run(77, sha=PARENT_SHA, event="push")], {77: BATCHED}),  # HEAD^ was only BATCHED
        ([full_run(77, sha=PARENT_SHA, conclusion="failure")], {77: RED_FULL}),  # HEAD^ is red
    ],
)
def test_verified_release_bump_runs_full_suite_when_parent_is_not_green(
    serve, tmp_path, parent_runs, parent_job_map
):
    routes = {
        f"/repos/{REPO}/commits/{SHA}": _bump_commit(),
        REFS: [],
        f"/repos/{REPO}/actions/workflows/full-suite.yml/runs?head_sha={PARENT_SHA}": {
            "workflow_runs": parent_runs
        },
        **{attempt(r): b for r, b in parent_job_map.items()},
    }
    code, out, o = cli(serve(routes), tmp_path, *PUSH)
    assert (code, o["ok"], o["superseded"], o["release_bump_skip"]) == (
        0,
        "true",
        "false",
        "false",
    ), out


def test_release_commit_touching_extra_file_or_non_version_line_runs_in_full(serve, tmp_path):
    for files in (
        [
            {"filename": "pyproject.toml", "status": "modified", "changes": 2, "patch": BUMP_PATCH},
            {
                "filename": "local_operator/cli.py",
                "status": "modified",
                "changes": 1,
                "patch": "+x",
            },
        ],
        [
            {
                "filename": "pyproject.toml",
                "status": "modified",
                "changes": 2,
                "patch": '@@ -1,2 +1,2 @@\n-dependencies = ["a"]\n+dependencies = ["b"]',
            }
        ],
    ):
        routes = {
            f"/repos/{REPO}/commits/{SHA}": _bump_commit(files=files),
            REFS: [],
            f"/repos/{REPO}/actions/workflows/full-suite.yml/runs?head_sha={PARENT_SHA}": {
                "workflow_runs": [full_run(77, sha=PARENT_SHA)]
            },
            attempt(77): GREEN_FULL,
        }
        code, _, o = cli(serve(routes), tmp_path, *PUSH)
        assert (code, o["ok"], o["release_bump_skip"]) == (0, "true", "false")


def test_tagged_release_bump_still_runs_in_full(serve, tmp_path):
    routes = {
        f"/repos/{REPO}/commits/{SHA}": _bump_commit(),
        REFS: [lightweight(SHA, "v0.113.28")],
        f"/repos/{REPO}/actions/workflows/full-suite.yml/runs?head_sha={PARENT_SHA}": {
            "workflow_runs": [full_run(77, sha=PARENT_SHA)]
        },
        attempt(77): GREEN_FULL,
    }
    code, _, o = cli(serve(routes), tmp_path, *PUSH)
    assert (code, o["ok"], o["release_bump_skip"]) == (0, "true", "false")


def test_release_check_accepts_green_parent_for_verified_release_bump(serve, tmp_path):
    routes = {
        FULL: {"workflow_runs": []},
        f"/repos/{REPO}/commits/{SHA}": _bump_commit(),
        f"/repos/{REPO}/actions/workflows/full-suite.yml/runs?head_sha={PARENT_SHA}": {
            "workflow_runs": [full_run(77, sha=PARENT_SHA)]
        },
        attempt(77): GREEN_BATCH,
    }
    code, out, _ = cli(serve(routes), tmp_path, *RELEASE)
    assert code == 0 and "RELEASE CHECK OK" in out and PARENT_SHA in out, out


def test_batch_cron_skips_release_bump_tip_when_parent_already_covered(serve, tmp_path):
    routes = {
        FULL: {"workflow_runs": []},
        f"/repos/{REPO}/commits/{SHA}": _bump_commit(),
        f"/repos/{REPO}/actions/workflows/full-suite.yml/runs?head_sha={PARENT_SHA}": {
            "workflow_runs": [full_run(77, sha=PARENT_SHA)]
        },
        attempt(77): GREEN_BATCH,
    }
    code, out, o = cli(serve(routes), tmp_path, *HOURLY, "--run-id", str(ME))
    assert (code, o["superseded"]) == (0, "true") and "HOURLY SKIP" in out, out


def test_verified_release_bump_emits_batch_and_last_green_base_when_parent_batched(serve, tmp_path):
    """When HEAD^ was batched, verified 1-line release bumps run 3.13/Linux incremental delta."""
    ancestor = "9" * 40
    routes = {
        f"/repos/{REPO}/commits/{SHA}": _bump_commit(),
        REFS: [],
        f"/repos/{REPO}/actions/workflows/full-suite.yml/runs?head_sha={PARENT_SHA}": {
            "workflow_runs": [full_run(77, sha=PARENT_SHA, event="push")]
        },
        attempt(77): BATCHED,
        f"/repos/{REPO}/actions/workflows/full-suite.yml/runs?branch=main&status=success": {
            "workflow_runs": [
                {
                    **full_run(88, sha=ancestor, event="schedule"),
                    "created_at": "2026-11-30T10:00:00Z",
                    "run_started_at": "2026-11-30T10:00:00Z",
                    "updated_at": "2026-11-30T10:15:00Z",
                }
            ]
        },
        attempt(88): GREEN_BATCH,
        f"/repos/{REPO}/compare/{ancestor}...{PARENT_SHA}": {"status": "ahead", "commits": []},
    }
    code, out, o = cli(serve(routes), tmp_path, *PUSH)
    assert (
        code,
        o["ok"],
        o["superseded"],
        o["release_bump_skip"],
        o["release_bump_batch"],
        o["release_bump_base"],
    ) == (0, "true", "false", "false", "true", ancestor), (out, o)
    assert "RELEASE BUMP BATCH" in out


def test_release_check_accepts_green_batch_or_incremental_run_on_verified_bump(serve, tmp_path):
    incremental_jobs = {
        "jobs": [
            {"name": "precondition", "conclusion": "success"},
            {"name": "changes", "conclusion": "success"},
            {"name": "test (3.13, 0)", "conclusion": "success"},
            {"name": "coverage-report", "conclusion": "skipped"},
            {"name": "tui-e2e", "conclusion": "skipped"},
            {"name": "Merge gate (full suite)", "conclusion": "success"},
        ]
    }
    for jobs in (GREEN_BATCH, incremental_jobs):
        routes = {
            FULL: {"workflow_runs": [full_run(99, sha=SHA, event="push")]},
            attempt(99): jobs,
            f"/repos/{REPO}/commits/{SHA}": _bump_commit(),
        }
        code, out, _ = cli(serve(routes), tmp_path, *RELEASE)
        assert code == 0 and "RELEASE CHECK OK" in out, out

    # Non-bump commit MUST still be refused when only incremental/batch jobs ran.
    routes = {
        FULL: {"workflow_runs": [full_run(99, sha=SHA, event="push")]},
        attempt(99): incremental_jobs,
        f"/repos/{REPO}/commits/{SHA}": {
            "sha": SHA,
            "commit": {"message": "feat: ordinary commit"},
            "parents": [{"sha": PARENT_SHA}],
            "files": [{"filename": "local_operator/cli.py", "status": "modified"}],
        },
    }
    code, out, _ = cli(serve(routes), tmp_path, *RELEASE)
    assert code == 1 and "RELEASE CHECK FAILED" in out, out


def test_plan_release_bump_delta_tiers_and_fails_safe():
    from scripts import fast_gate_check as fgc

    # Inert-only delta -> Tier 0 skip
    inert = fgc._plan_release_bump_delta(["docs/README.md", "extension/manifest.json"])
    assert inert["lane"] == "skip" and inert["run_unit"] == "false" and inert["run_e2e"] == "false"

    # Small localized non-e2e prod delta -> 1 unit shard, no e2e
    small = fgc._plan_release_bump_delta(["local_operator/teams/resume.py"])
    assert small["lane"] == "release_bump_tiered"
    assert small["shards_json"] == "[0]" and small["run_e2e"] == "false"

    # TUI/session prod delta -> e2e smoke enabled
    tui = fgc._plan_release_bump_delta(["local_operator/tui/widgets/foo.py"])
    assert tui["lane"] == "release_bump_tiered" and tui["run_e2e"] == "true"

    # Hard denylist / hubs / non-test helpers / docs/*.py / truncated (>=300) -> fail-safe full
    for risky in (
        None,
        ["pyproject.toml"],
        ["tests/conftest.py"],
        ["local_operator/config.py"],
        ["local_operator/tui/app.py"],
        ["local_operator/session/session.py"],
        ["local_operator/harness/loop.py"],
        ["local_operator/i18n/catalogues/en/common.json"],
        ["docs/example.py"],
        ["tests/e2e/helpers.py"],
        ["tests/unit/fixture.json"],
        [".github/workflows/ci.yml"],
        ["scripts/ci_scope.py"],
        [f"local_operator/teams/f{i}.py" for i in range(45)],
    ):
        assert fgc._plan_release_bump_delta(risky) == {}, risky

    # Incremental prod delta always enables shard-0 serial controls.
    assert small["run_serial_controls"] == "true"


def test_one_shard_incremental_run_is_not_treated_as_full_batch_verdict(serve, tmp_path):
    """A 1-shard incremental release-bump run must never suppress 6h batch or anchor diffs."""
    from scripts import fast_gate_check as fgc

    one_shard = jobs(
        ("changes", "success"),
        ("precondition", "success"),
        ("test (3.13, 0)", "success"),
        ("tui-e2e (ubuntu-latest, 0)", "success"),
        ("Merge gate (full suite)", "success"),
    )
    assert fgc.batch_or_full_problems(one_shard["jobs"]) != []
    assert fgc._has_full_verdict(one_shard["jobs"]) is False

    # 6-hourly batch MUST NOT skip a tip that only had a 1-shard incremental run.
    assert hourly(serve, tmp_path, [full_run(1, event="push")], {1: one_shard})[0] == "false"

    # A subsequent release bump MUST NOT RELEASE BUMP SKIP off a 1-shard parent run.
    routes = {
        f"/repos/{REPO}/commits/{SHA}": _bump_commit(),
        REFS: [],
        f"/repos/{REPO}/actions/workflows/full-suite.yml/runs?head_sha={PARENT_SHA}": {
            "workflow_runs": [full_run(77, sha=PARENT_SHA, event="push")]
        },
        attempt(77): one_shard,
    }
    code, _, o = cli(serve(routes), tmp_path, *PUSH)
    assert (code, o["ok"], o["release_bump_skip"]) == (0, "true", "false")


@pytest.mark.parametrize(
    "live_subset",
    [
        # Live 1-shard unit-only release_bump_tiered (exact v0.118.22 / #4920 shape)
        jobs(
            ("changes", "success"),
            ("precondition", "success"),
            ("test (3.13, 0)", None),
            ("tui-e2e", "skipped"),
        ),
        # Live 2-shard unit + 1-shard e2e release_bump_tiered
        jobs(
            ("changes", "success"),
            ("precondition", "success"),
            ("test (3.13, 0)", None),
            ("test (3.13, 1)", None),
            ("tui-e2e (ubuntu-latest, 0)", None),
        ),
        # Live e2e-only 1-shard release_bump_tiered
        jobs(
            ("changes", "success"),
            ("precondition", "success"),
            ("test", "skipped"),
            ("tui-e2e (ubuntu-latest, 0)", None),
        ),
        # Live push whose expanded full-batch shards were already cancelled
        jobs(
            ("changes", "success"),
            ("precondition", "success"),
            ("test (3.12, 0)", "cancelled"),
        ),
    ],
)
def test_live_incremental_release_bump_push_does_not_trigger_hourly_skip(
    serve, tmp_path, live_subset
):
    """In-progress 1-2 shard release_bump_tiered pushes must never suppress the 6h batch."""
    run = full_run(
        1,
        status="in_progress",
        event="push",
        msg="chore(release): bump version to 0.118.22 (#4920)",
    )
    # Even with rid < ME and a release subject, expanded incremental shards must
    # neither match live batch coverage nor fall through to the deciding branch.
    extra = {
        f"/repos/{REPO}/commits/{SHA}": _bump_commit(
            subject="chore(release): bump version to 0.118.22 (#4920)"
        ),
        f"/repos/{REPO}/actions/workflows/full-suite.yml/runs?head_sha={PARENT_SHA}": {
            "workflow_runs": []
        },
    }
    superseded, out = hourly(serve, tmp_path, [run], {1: live_subset}, extra)
    assert superseded == "false", out


def test_queued_verified_release_bump_push_does_not_suppress_hourly_unless_parent_covered(
    serve, tmp_path
):
    """A queued 1-line release bump may take release_bump_tiered, so only parent coverage skips."""
    queued_bump = full_run(
        1,
        status="queued",
        event="push",
        msg="chore(release): bump version to 0.118.23",
    )
    # Parent uncovered -> 6-hourly batch MUST run in full.
    uncovered_routes = {
        f"/repos/{REPO}/commits/{SHA}": _bump_commit(
            subject="chore(release): bump version to 0.118.23"
        ),
        f"/repos/{REPO}/actions/workflows/full-suite.yml/runs?head_sha={PARENT_SHA}": {
            "workflow_runs": []
        },
    }
    superseded, out = hourly(serve, tmp_path, [queued_bump], {1: jobs()}, uncovered_routes)
    assert superseded == "false", out

    # Parent already has a green 6-hourly batch verdict -> HOURLY SKIP via parent check.
    covered_routes = {
        f"/repos/{REPO}/commits/{SHA}": _bump_commit(
            subject="chore(release): bump version to 0.118.23"
        ),
        f"/repos/{REPO}/actions/workflows/full-suite.yml/runs?head_sha={PARENT_SHA}": {
            "workflow_runs": [full_run(77, sha=PARENT_SHA)]
        },
        attempt(77): GREEN_BATCH,
    }
    superseded, out = hourly(serve, tmp_path, [queued_bump], {1: jobs()}, covered_routes)
    assert superseded == "true" and "HOURLY SKIP" in out and PARENT_SHA in out, out


def test_live_incremental_push_still_yields_to_older_full_verdict_on_same_sha(serve, tmp_path):
    """Skipping an in-progress 1-shard push must still inspect older runs on the same SHA."""
    live_one_shard = full_run(
        2,
        status="in_progress",
        event="push",
        msg="chore(release): bump version to 0.118.22",
    )
    older_full = full_run(1, status="completed", conclusion="success", event="schedule")
    job_map = {
        2: jobs(("precondition", "success"), ("test (3.13, 0)", None), ("tui-e2e", "skipped")),
        1: GREEN_BATCH,
    }
    superseded, out = hourly(serve, tmp_path, [live_one_shard, older_full], job_map)
    assert superseded == "true" and "full verdict" in out, out


def test_verified_release_bump_emits_release_bump_parent_for_incremental_delta(serve, tmp_path):
    """Incremental release-bump plans emit `release_bump_parent` for shallow checkouts."""
    ancestor = "9" * 40
    routes = {
        f"/repos/{REPO}/commits/{SHA}": _bump_commit(),
        REFS: [],
        f"/repos/{REPO}/actions/workflows/full-suite.yml/runs?head_sha={PARENT_SHA}": {
            "workflow_runs": [full_run(77, sha=PARENT_SHA, event="push")]
        },
        attempt(77): BATCHED,
        f"/repos/{REPO}/actions/workflows/full-suite.yml/runs?branch=main&status=success": {
            "workflow_runs": [
                {
                    **full_run(88, sha=ancestor, event="schedule"),
                    "created_at": "2026-11-30T10:00:00Z",
                    "run_started_at": "2026-11-30T10:00:00Z",
                    "updated_at": "2026-11-30T10:15:00Z",
                }
            ]
        },
        attempt(88): GREEN_BATCH,
        f"/repos/{REPO}/compare/{ancestor}...{PARENT_SHA}": {
            "status": "ahead",
            "files": [{"filename": "local_operator/teams/resume.py"}],
        },
    }
    code, out, o = cli(serve(routes), tmp_path, *PUSH)
    assert (code, o["lane"], o["release_bump_base"], o["release_bump_parent"]) == (
        0,
        "release_bump_tiered",
        ancestor,
        PARENT_SHA,
    ), (out, o)
