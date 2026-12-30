"""``GET``/``POST /v1/desktop/sessions/{id}/code-requests`` over HTTP.

Driven against the real route and the real scanner, because the things that can go wrong
are at the boundary: the index is a file another process writes (so absence, a stale
index and a journal that moved underneath all have to degrade to a ROW rather than to a
500), and the first read of a session that has never been scanned must not block on a
124 MB journal.
"""

from __future__ import annotations

import json
import os
import subprocess
import time
from pathlib import Path
from typing import Any

import pytest
import pytest_asyncio
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient

from local_operator.code_requests import cache as code_requests_cache
from local_operator.code_requests import ledger
from local_operator.code_requests.refs import HostContext, Remote, parse_any
from local_operator.config import ConfigManager
from local_operator.server.routes import desktop_code_requests

TOKEN = "desktop-code-requests-token"
SESSION = "abcdef123456"
CWD = HostContext(remotes=(Remote("origin", "github.com", "damianvtran/local-operator"),))
PR = "https://github.com/damianvtran/local-operator/pull/1904"


@pytest.fixture
def fetch_kicks(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    """Record ``service.schedule_session_refresh`` calls instead of running them.

    TWO ROLES, one patch. First, it is this module's network guard: the GET and
    POST paths schedule a background FETCH pass, and the real one resolves a
    credential first — a ``gh`` KEYCHAIN login is HOME-independent, so on a
    developer's machine it would succeed and the "fetch" would really talk to
    the forge, inside the unit suite. Second, it records WHAT was scheduled so
    a test can assert the scheduling contract. The fetch behaviour itself is
    exercised in ``tests/unit/code_requests`` against mock transports.

    ``desktop`` depends on this fixture, so every test in the module gets the
    patch whether or not it inspects the list.
    """
    kicks: list[dict[str, Any]] = []

    def _record(config_dir, session_id, rows, *, keys=None, force=False):
        kicks.append(
            {
                "session_id": session_id,
                "keys": [dict(row).get("key") for row in rows],
                "keys_filter": list(keys) if keys else None,
                "force": force,
            }
        )
        return True

    monkeypatch.setattr(desktop_code_requests.service, "schedule_session_refresh", _record)
    return kicks


@pytest_asyncio.fixture
async def desktop(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fetch_kicks):
    del fetch_kicks  # taken for its monkeypatch side effect; see its docstring
    monkeypatch.setenv("LOCAL_OPERATOR_DESKTOP_TOKEN", TOKEN)
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    monkeypatch.setenv("HOME", str(tmp_path))
    app = FastAPI()
    app.include_router(desktop_code_requests.router)
    app.state.config_manager = ConfigManager(tmp_path)
    async with AsyncClient(
        transport=ASGITransport(app=app),
        base_url="http://localhost",
        headers={"Authorization": f"Bearer {TOKEN}"},
    ) as client:
        yield client, tmp_path


def _seed_session(root: Path, session_id: str = SESSION, *, created: bool = True) -> Path:
    directory = root / "sessions" / session_id
    if not created:
        return directory
    directory.mkdir(parents=True, exist_ok=True)
    rows = [
        {
            "id": "a1",
            "ts": time.time() - 60,
            "type": "message",
            "payload": {
                "kind": "message",
                "role": "assistant",
                "content": [{"text": "opening the PR"}],
                "tool_calls": [
                    {"id": "c1", "name": "bash", "arguments": {"command": "gh pr create --title t"}}
                ],
            },
        },
        {
            "id": "t1",
            "ts": time.time() - 59,
            "type": "message",
            "payload": {
                "kind": "message",
                "role": "tool",
                "tool_name": "bash",
                "tool_call_id": "c1",
                "content": [
                    {"text": f"exit code: 0\n--- stdout ---\n{PR}\n\n--- stderr ---\n(empty)"}
                ],
            },
        },
    ]
    with (directory / "transcript.jsonl").open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, separators=(",", ":")) + "\n")
    return directory


@pytest.mark.asyncio
async def test_a_known_session_with_no_index_answers_an_empty_list(desktop):
    client, root = desktop
    # The session EXISTS but has nothing to scan: a directory and no journal. That is a
    # real state (a conversation that has not run a tool yet) and it must not 404.
    (root / "sessions" / SESSION).mkdir(parents=True)
    response = await client.get(f"/v1/desktop/sessions/{SESSION}/code-requests")
    assert response.status_code == 200
    body = response.json()["result"]
    assert body["rows"] == [] and body["session_id"] == SESSION


@pytest.mark.asyncio
async def test_a_scanned_session_answers_its_rows(desktop):
    client, root = desktop
    session_dir = _seed_session(root)
    ledger.refresh(root, SESSION, session_dir, context=CWD)
    response = await client.get(f"/v1/desktop/sessions/{SESSION}/code-requests")
    assert response.status_code == 200
    body = response.json()["result"]
    assert [row["key"] for row in body["rows"]] == ["github.com/damianvtran/local-operator#1904"]
    row = body["rows"][0]
    assert row["relation"] == "opened" and row["link_only"] is True
    assert row["summary"] is None and row["lanes"] is None
    # The never-fetched fetchable row is PENDING, and pending rows carry no
    # remedy: no hint, no reason, no sign-in anywhere (the operator defect).
    assert row["fetch_state"] == "pending"
    assert row["link_only_hint"] is None
    assert row["reason"] is None
    assert row["evidence"][-1]["rule"] == "gh-pr-create-stdout"
    assert body["revision"] > 0


@pytest.mark.asyncio
async def test_the_first_read_of_an_unscanned_session_does_not_block(desktop, monkeypatch):
    """A cold session answers immediately and kicks a scan; the next read is current."""
    client, root = desktop
    _seed_session(root)
    first = await client.get(f"/v1/desktop/sessions/{SESSION}/code-requests")
    assert first.status_code == 200
    body = first.json()["result"]
    assert body["scan_state"] in ("refreshing", "ready")
    # The scan ran in the background (the route returns without waiting for it): give it a
    # moment, then the rows are there.
    for _ in range(50):
        if ledger.read_index(root, SESSION) is not None:
            break
        await _tick()
    second = await client.get(f"/v1/desktop/sessions/{SESSION}/code-requests")
    assert second.json()["result"]["rows"][0]["number"] == 1904
    assert second.json()["result"]["scan_state"] == "ready"


async def _tick() -> None:
    import asyncio

    await asyncio.sleep(0.02)


@pytest.mark.asyncio
async def test_an_unknown_session_is_a_404(desktop):
    client, _root = desktop
    response = await client.get("/v1/desktop/sessions/ffffffffffff/code-requests")
    assert response.status_code == 404
    assert response.json()["detail"]["code"] == "session_not_found"


@pytest.mark.asyncio
async def test_a_malformed_session_id_is_refused_before_the_handler(desktop):
    client, _root = desktop
    assert (await client.get("/v1/desktop/sessions/nope/code-requests")).status_code == 422


@pytest.mark.asyncio
async def test_tool_output_mentions_expand_on_request(desktop):
    client, root = desktop
    session_dir = _seed_session(root)
    with (session_dir / "transcript.jsonl").open("a", encoding="utf-8") as handle:
        handle.write(
            json.dumps(
                {
                    "id": "t2",
                    "ts": time.time() - 30,
                    "type": "message",
                    "payload": {
                        "kind": "message",
                        "role": "tool",
                        "tool_name": "bash",
                        "tool_call_id": "c9",
                        "content": [
                            {
                                "text": (
                                    "exit code: 0\n--- stdout ---\n"
                                    "https://github.com/o/r/pull/5\n"
                                )
                            }
                        ],
                    },
                },
                separators=(",", ":"),
            )
            + "\n"
        )
    ledger.refresh(root, SESSION, session_dir, context=CWD, force=True)
    plain = await client.get(f"/v1/desktop/sessions/{SESSION}/code-requests")
    assert plain.json()["result"]["tool_output_only_count"] == 1
    assert len(plain.json()["result"]["rows"]) == 1
    expanded = await client.get(
        f"/v1/desktop/sessions/{SESSION}/code-requests", params={"include": "mentions_tool"}
    )
    assert len(expanded.json()["result"]["rows"]) == 2


@pytest.mark.asyncio
async def test_refresh_rescans_and_says_what_it_did_not_do(desktop):
    client, root = desktop
    session_dir = _seed_session(root)
    ledger.refresh(root, SESSION, session_dir, context=CWD)
    with (session_dir / "transcript.jsonl").open("a", encoding="utf-8") as handle:
        handle.write(
            json.dumps(
                {
                    "id": "a2",
                    "ts": time.time(),
                    "type": "message",
                    "payload": {
                        "kind": "message",
                        "role": "assistant",
                        "content": [{"text": "another"}],
                        "tool_calls": [
                            {
                                "id": "c2",
                                "name": "bash",
                                "arguments": {"command": "gh pr create --title two"},
                            }
                        ],
                    },
                },
                separators=(",", ":"),
            )
            + "\n"
        )
        handle.write(
            json.dumps(
                {
                    "id": "t3",
                    "ts": time.time(),
                    "type": "message",
                    "payload": {
                        "kind": "message",
                        "role": "tool",
                        "tool_name": "bash",
                        "tool_call_id": "c2",
                        "content": [
                            {
                                "text": (
                                    "exit code: 0\n--- stdout ---\n"
                                    "https://github.com/damianvtran/local-operator/pull/2001\n"
                                )
                            }
                        ],
                    },
                },
                separators=(",", ":"),
            )
            + "\n"
        )
    response = await client.post(
        f"/v1/desktop/sessions/{SESSION}/code-requests/refresh", json={"force": False}
    )
    assert response.status_code == 202
    receipt = response.json()["result"]
    assert receipt["accepted"] is True
    assert "queued a refresh" in receipt["note"]
    assert "link-only" in receipt["note"]
    listing = await client.get(f"/v1/desktop/sessions/{SESSION}/code-requests")
    assert {row["number"] for row in listing.json()["result"]["rows"]} == {1904, 2001}


@pytest.mark.asyncio
async def test_refresh_queues_a_fetch_pass_for_the_tracked_rows(desktop, fetch_kicks):
    client, root = desktop
    session_dir = _seed_session(root)
    ledger.refresh(root, SESSION, session_dir, context=CWD, force=True)
    response = await client.post(
        f"/v1/desktop/sessions/{SESSION}/code-requests/refresh", json={"force": True}
    )
    assert response.status_code == 202
    receipt = response.json()["result"]
    assert receipt["force"] is True
    assert fetch_kicks, "the fetch pass must be scheduled for the tracked rows"
    assert fetch_kicks[-1]["session_id"] == SESSION
    assert fetch_kicks[-1]["force"] is True


@pytest.mark.asyncio
async def test_get_kicks_a_fetch_pass_when_a_row_has_never_been_fetched(desktop, fetch_kicks):
    """The GET half of the design's refetch rule: missing entry → schedule one pass."""
    client, root = desktop
    session_dir = _seed_session(root)
    ledger.refresh(root, SESSION, session_dir, context=CWD, force=True)
    response = await client.get(f"/v1/desktop/sessions/{SESSION}/code-requests")
    assert response.status_code == 200
    # Fetch planning/kick is detached into a single-flight background task so
    # GET never blocks on planning; await it here to observe the scheduled pass.
    import asyncio

    from local_operator.server.routes import desktop_code_requests as dcr

    pending_kicks = list(dcr._FETCH_KICKS.values())
    if pending_kicks:
        await asyncio.gather(*pending_kicks)
    assert fetch_kicks, "a never-fetched row is eligible"
    assert fetch_kicks[-1]["session_id"] == SESSION


@pytest.mark.asyncio
async def test_cooling_hosts_are_reported_in_the_payload(desktop):
    client, root = desktop
    _seed_session(root)
    code_requests_cache._reset_for_tests()
    code_requests_cache.note_rate_limited("github.com")
    try:
        response = await client.get(f"/v1/desktop/sessions/{SESSION}/code-requests")
        body = response.json()["result"]
        assert set(body["cooling"]) == {"github.com"}
        assert body["cooling"]["github.com"] > time.time()
    finally:
        code_requests_cache._reset_for_tests()


@pytest.mark.asyncio
async def test_refresh_for_an_unknown_session_is_a_404(desktop):
    client, _root = desktop
    response = await client.post("/v1/desktop/sessions/ffffffffffff/code-requests/refresh", json={})
    assert response.status_code == 404


@pytest.mark.asyncio
async def test_refresh_refuses_an_unknown_body_field(desktop):
    client, root = desktop
    _seed_session(root)
    response = await client.post(
        f"/v1/desktop/sessions/{SESSION}/code-requests/refresh", json={"keis": ["x"]}
    )
    assert response.status_code == 422


@pytest.mark.asyncio
async def test_the_scan_uses_the_sessions_recorded_cwd(desktop):
    """F6: a self-hosted URL is confirmed by the CWD's remote, not by the session dir.

    The transcript holds one GitHub-Enterprise-shaped link. With no way to know the host
    the row is detect-and-link and carries a reason; once the session's recorded working
    directory names that host as a remote, the same scan confirms it. The scan must read
    the session's cwd from the wake index — scanning with ``<config>/sessions/<id>`` as
    the cwd made the remote half of host identification impossible to satisfy.
    """
    client, root = desktop
    session_dir = _seed_session(root)
    url = "https://ghe.internal.acme.io/acme/api/pull/9"
    with (session_dir / "transcript.jsonl").open("a", encoding="utf-8") as handle:
        handle.write(
            json.dumps(
                {
                    "id": "a9",
                    "ts": time.time() - 20,
                    "type": "message",
                    "payload": {
                        "kind": "message",
                        "role": "assistant",
                        "content": [{"text": f"tracked in {url}"}],
                    },
                },
                separators=(",", ":"),
            )
            + "\n"
        )

    from local_operator.code_requests.hook import load_context_async
    from local_operator.server.routes.desktop_code_requests import _context_cwd
    from local_operator.wakes import store as wake_store

    async def rows(*, force: bool = False) -> dict[str, Any]:
        # The ROUTE'S OWN cwd choice, which is what F6 is about. ``force`` on the second
        # leg because the scan cache is keyed on the JOURNAL's signature — the cwd is not
        # part of it, so a session that only gained a wake entry in the meantime is
        # otherwise answered from the last scan (which is the state a browser refresh
        # passes ``force`` to escape).
        await ledger.refresh_async(
            root,
            SESSION,
            session_dir,
            context=await load_context_async(_context_cwd(root, SESSION, session_dir)),
            force=force,
        )
        response = await client.get(f"/v1/desktop/sessions/{SESSION}/code-requests")
        # By NUMBER, not by position: the seeded create sorts before a mention.
        return next(row for row in response.json()["result"]["rows"] if row["number"] == 9)

    # 1. No recorded cwd: the host is unknown, so the row is link-only WITH a reason.
    blind = await rows()
    assert blind["number"] == 9 and blind["reason"]

    # 2. The session's own working directory names the host as a remote.
    # A REAL checkout: ``git -C <dir> config`` refuses a hand-written ``.git/config``
    # ("not a git repository"), which is exactly the read host identification makes.
    # ``GIT_CONFIG_NOSYSTEM=1`` and ``GIT_CONFIG_SYSTEM=/dev/null`` are hygiene for the
    # whole fleet: the system gitconfig installs the osxkeychain credential helper, and no
    # test on this machine should give a helper a reason to run. Both are needed on macOS,
    # where Apple Git reads a second system file that ``GIT_CONFIG_SYSTEM`` leaves alone.
    project = root / "checkouts" / "acme-api"
    project.mkdir(parents=True)
    git_env = {
        "PATH": os.environ.get("PATH", ""),
        "HOME": str(root),
        "GIT_CONFIG_NOSYSTEM": "1",
        "GIT_CONFIG_SYSTEM": "/dev/null",
        "GIT_TERMINAL_PROMPT": "0",
    }
    for command in (
        ["git", "init", "-q", str(project)],
        [
            "git",
            "-C",
            str(project),
            "remote",
            "add",
            "origin",
            "git@ghe.internal.acme.io:acme/api.git",
        ],
    ):
        subprocess.run(command, check=True, capture_output=True, text=True, env=git_env)
    wake_store.write_entry(
        root,
        SESSION,
        cwd=str(project),
        schedules=[{"kind": "at", "at": int(time.time() * 1000) + 600_000}],
    )
    confirmed = await rows(force=True)
    assert confirmed["number"] == 9
    assert confirmed["reason"] is None
    assert confirmed["host"] == "ghe.internal.acme.io"


def _seed_urls_session(root: Path, urls: list[str], *, session_id: str = SESSION) -> None:
    """A user message naming URLs: the scanner derives the rows, no tools run."""
    directory = root / "sessions" / session_id
    directory.mkdir(parents=True, exist_ok=True)
    row = {
        "id": "a1",
        "ts": time.time() - 60,
        "type": "message",
        "payload": {
            "kind": "message",
            "role": "user",
            "content": [{"text": "please look at " + " and ".join(urls)}],
        },
    }
    with (directory / "transcript.jsonl").open("w", encoding="utf-8") as handle:
        handle.write(json.dumps(row, separators=(",", ":")) + "\n")


async def _settled_rows(client, root):
    """GET once to kick the lazy scan, wait for the index, then read the rows."""
    await client.get(f"/v1/desktop/sessions/{SESSION}/code-requests")
    for _ in range(50):
        if ledger.read_index(root, SESSION) is not None:
            break
        await _tick()
    response = await client.get(f"/v1/desktop/sessions/{SESSION}/code-requests")
    return response.json()["result"]


@pytest.mark.asyncio
async def test_a_link_only_row_carries_its_per_forge_hint(desktop):
    """Q11: ``link_only_hint`` must reach the WIRE — the UI renders this field."""
    client, root = desktop
    _seed_urls_session(
        root,
        [
            "https://bitbucket.org/o/r/pull-requests/3",
            "https://ghe.example.com/o/r/pull/4",
            "https://git.unconfirmed.example/o/r/pulls/5",
        ],
    )
    body = await _settled_rows(client, root)
    rows = {row["host"]: row for row in body["rows"]}
    assert "bitbucket.org" in rows, body
    assert rows["bitbucket.org"]["link_only"] is True
    assert rows["bitbucket.org"]["link_only_hint"] == "Link only — this host isn't tracked yet."
    assert rows["bitbucket.org"]["fetch_state"] == "untracked"
    assert "gh CLI" in rows["ghe.example.com"]["link_only_hint"]
    assert "glab" not in rows["ghe.example.com"]["link_only_hint"]
    assert rows["ghe.example.com"]["fetch_state"] == "untracked"
    assert "tea CLI" in rows["git.unconfirmed.example"]["link_only_hint"]
    assert "tea login add --url https://git.unconfirmed.example" in (
        rows["git.unconfirmed.example"]["link_only_hint"]
    )
    assert rows["git.unconfirmed.example"]["fetch_state"] == "untracked"


@pytest.mark.asyncio
async def test_a_cooling_hosts_unfetched_row_states_the_wait(desktop):
    """Q13: the row itself must say a rate-limit wait, not an ordinary link-only."""
    client, root = desktop
    _seed_session(root)
    code_requests_cache._reset_for_tests()
    code_requests_cache.note_rate_limited("github.com", retry_after=120.0)
    try:
        body = await _settled_rows(client, root)
        row = body["rows"][0]
        assert row["link_only"] is True
        assert isinstance(row["cooling_until"], float)
        assert "cooling" in (row["reason"] or "")
        # Cooling is a fetch state of its own: still no data, but it must not
        # read as pending or as a resolved no-login outcome.
        assert row["fetch_state"] == "cooling"
    finally:
        code_requests_cache._reset_for_tests()


@pytest.mark.asyncio
async def test_failed_and_stale_rows_state_themselves_not_a_sign_in(desktop):
    """Rules 2/7 through the real route: a resolved NON-credential failure
    says ``failed`` (its copy is the failure sentence, never a sign-in), and a
    failed conditional revalidation of retained data says ``stale``."""
    client, root = desktop
    _seed_urls_session(root, ["https://github.com/o/r/pull/7", "https://github.com/o/r/pull/8"])
    await _settled_rows(client, root)
    failed_ref = parse_any("https://github.com/o/r/pull/7")
    stale_ref = parse_any("https://github.com/o/r/pull/8")
    assert failed_ref is not None and stale_ref is not None
    assert code_requests_cache.write_entry(
        root,
        {
            "pieces": {},
            "summary": None,
            "refresh_error": "refresh failed (server 503); keeping the last known data",
            "failure_kind": "server",
            "stale": True,
            "checked_at": time.time(),
        },
        ref=failed_ref,
    )
    assert code_requests_cache.write_entry(
        root,
        {
            "pieces": {"summary": {"raw_state": "open", "title": "t", "head_sha": "a" * 12}},
            "summary": {"state": "open", "title": "t", "head_sha": "a" * 12},
            "refresh_error": "refresh failed (network); keeping the last known data",
            "failure_kind": "network",
            "stale": True,
            "checked_at": time.time(),
        },
        ref=stale_ref,
    )
    response = await client.get(f"/v1/desktop/sessions/{SESSION}/code-requests")
    rows = {row["number"]: row for row in response.json()["result"]["rows"]}
    assert rows[7]["fetch_state"] == "failed"
    assert rows[7]["link_only"] is True
    assert "sign in" not in (rows[7]["reason"] or "")
    assert rows[8]["fetch_state"] == "stale"
    assert rows[8]["link_only"] is False and rows[8]["summary"] is not None


@pytest.mark.asyncio
async def test_fetched_row_serializes_body_excerpt_without_raw_body(desktop):
    """The listing wire projects a bounded ``summary.body_excerpt`` for hover
    previews and never leaks the raw cached markdown ``summary.body``."""
    client, root = desktop
    _seed_urls_session(root, ["https://github.com/o/r/pull/42"])
    await _settled_rows(client, root)
    ref = parse_any("https://github.com/o/r/pull/42")
    assert ref is not None
    assert code_requests_cache.write_entry(
        root,
        {
            "pieces": {"summary": {"raw_state": "open", "title": "Preview", "head_sha": "b" * 12}},
            "summary": {
                "state": "open",
                "draft": False,
                "title": "Preview",
                "head_sha": "b" * 12,
                "head_ref": "feat/preview",
                "base_ref": "main",
                "author": "damianvtran",
                "created_at": 1759366800.0,
                "updated_at": 1759366900.0,
                "body": (
                    "<!-- PR template -->\n"
                    "## Summary\n"
                    "Adds **inline** [hover previews](https://example.com) for PR pills.\n"
                    "```python\nignored()\n```\n"
                ),
            },
            "stale": False,
            "checked_at": time.time(),
            "fetched_at": time.time(),
        },
        ref=ref,
    )
    response = await client.get(f"/v1/desktop/sessions/{SESSION}/code-requests")
    assert response.status_code == 200
    rows = response.json()["result"]["rows"]
    assert len(rows) == 1
    summary = rows[0]["summary"]
    assert summary["body_excerpt"] == "Summary Adds inline hover previews for PR pills."
    assert "body" not in summary


@pytest.mark.asyncio
async def test_fetched_row_without_body_serializes_null_body_excerpt(desktop):
    """R1-4: a cached summary lacking ``body`` serializes ``summary.body_excerpt`` as null."""
    client, root = desktop
    _seed_urls_session(root, ["https://github.com/o/r/pull/43"])
    await _settled_rows(client, root)
    ref = parse_any("https://github.com/o/r/pull/43")
    assert ref is not None
    assert code_requests_cache.write_entry(
        root,
        {
            "pieces": {"summary": {"raw_state": "open", "title": "No body", "head_sha": "c" * 12}},
            "summary": {
                "state": "open",
                "draft": False,
                "title": "No body",
                "head_sha": "c" * 12,
                "head_ref": "feat/no-body",
                "base_ref": "main",
                "author": "damianvtran",
                "created_at": 1759366800.0,
                "updated_at": 1759366900.0,
            },
            "stale": False,
            "checked_at": time.time(),
            "fetched_at": time.time(),
        },
        ref=ref,
    )
    response = await client.get(f"/v1/desktop/sessions/{SESSION}/code-requests")
    assert response.status_code == 200
    rows = response.json()["result"]["rows"]
    assert len(rows) == 1
    summary = rows[0]["summary"]
    assert summary["body_excerpt"] is None
    assert "body" not in summary


@pytest.mark.asyncio
async def test_badge_burst_shares_pending_reads_but_not_auth_or_old_results(desktop, monkeypatch):
    import asyncio

    client, root = desktop
    ledger.refresh(root, SESSION, _seed_session(root), context=CWD)
    # Pin the old revision well before the touch, regardless of clock resolution.
    path = ledger.index_path(root, SESSION)
    index = json.loads(path.read_text(encoding="utf-8"))
    index["updated_at"] = 1.0
    path.write_text(json.dumps(index), encoding="utf-8")
    url = f"/v1/desktop/sessions/{SESSION}/code-requests"
    badge = f"{url}?summary_only=1"
    dispatched = asyncio.Event()
    release = asyncio.Event()
    original = desktop_code_requests.run_background
    modes = []

    async def observe(app, work, *args):
        if work is desktop_code_requests._read_poll:
            modes.append(args[-2:])
            if len(modes) == 1:
                result = await original(app, work, *args)
                dispatched.set()
                await release.wait()
                return result
        return await original(app, work, *args)

    monkeypatch.setattr(desktop_code_requests, "run_background", observe)
    # Match the server tests' deadlock guard. The assertion is the number
    # of actual reads, independent of how long a worker takes on a busy host.
    first = asyncio.create_task(client.get(badge))
    try:
        await asyncio.wait_for(dispatched.wait(), timeout=20.0)
        denied = await client.get(badge, headers={"Authorization": "Bearer invalid"})
        assert denied.status_code == 401
        # The first read has already captured the old revision. A refresh
        # arriving while it is in flight must be visible to the next readers.
        assert ledger.touch_index(root, SESSION)
        late = [asyncio.create_task(client.get(badge)) for _ in range(8)]
        # A badge for another session must queue behind this one, leaving
        # capacity to serve a full read without releasing the held badge.
        sibling = "edba09876543"
        (root / "sessions" / sibling).mkdir()
        queued = asyncio.create_task(client.get(badge.replace(SESSION, sibling)))
        full = await asyncio.wait_for(client.get(url), timeout=20.0)
        assert len(full.json()["result"]["rows"]) == 1
        assert modes == [(False, True), (False, False)]
    finally:
        release.set()
    previous = (await first).json()["result"]
    current = [reply.json()["result"] for reply in await asyncio.gather(*late)]
    assert all(item["summary_only"] and not item["rows"] for item in current)
    assert all(item["revision"] == full.json()["result"]["revision"] for item in current)
    assert previous["revision"] < current[0]["revision"]
    assert (await queued).json()["result"]["session_id"] == sibling
    assert modes.count((False, True)) == 3
    assert modes.count((False, False)) == 1
    await asyncio.gather(*list(desktop_code_requests._FETCH_KICKS.values()))


@pytest.mark.asyncio
async def test_failed_badge_projection_still_rescans_a_stale_index(desktop, monkeypatch):
    """A broken derived row must not prevent the journal from repairing it."""
    import asyncio

    client, root = desktop
    _seed_urls_session(root, [PR])
    directory = root / "sessions" / SESSION
    ledger.refresh(root, SESSION, directory, context=CWD)
    path = ledger.index_path(root, SESSION)
    index = json.loads(path.read_text(encoding="utf-8"))
    assert len(index["rows"]) == 1
    index["updated_at"] = "invalid"
    path.write_text(json.dumps(index), encoding="utf-8")
    journal = directory / "transcript.jsonl"
    row = json.loads(journal.read_text(encoding="utf-8"))
    row["id"] = "a2"
    row["payload"]["content"] = [{"text": PR.replace("/1904", "/1905")}]
    with journal.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row) + "\n")

    # Hold the real scanner until the first response fails, so it cannot race
    # the broken projection and make a missing repair indistinguishable from a hit.
    release = asyncio.Event()

    async def context(cwd: str) -> HostContext:
        await release.wait()
        return CWD

    monkeypatch.setattr(desktop_code_requests, "load_context_async", context)
    url = f"/v1/desktop/sessions/{SESSION}/code-requests?summary_only=1"
    try:
        with pytest.raises(ValueError, match="invalid"):
            await client.get(url)
        scan = desktop_code_requests._IN_FLIGHT.get((str(root), SESSION))
        assert scan is not None, "failed projection must not suppress journal repair"
    finally:
        release.set()
    assert await scan
    response = await client.get(url)
    assert response.status_code == 200
    assert response.json()["result"]["total_count"] == 2
    await asyncio.gather(*list(desktop_code_requests._FETCH_KICKS.values()))


def test_badge_projects_only_ranked_rows_and_observes_sibling_changes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Badge counts cover all rows; only the top five need full wire projection."""
    rows = []
    for n in range(1, 14):
        ref = parse_any(f"https://github.com/o/r/pull/{n}")
        assert ref is not None
        rows.append(
            {
                "key": ref.key,
                "ref": ref.to_payload(),
                "relation": "opened" if n == 1 else "mentioned",
                "last_at": {6: 4, 7: 1, 8: 5}.get(n, 2),
                "evidence": [{"rule": "full listing only"}],
            }
        )
        if n == 13:
            continue  # missing entry
        state = {10: "closed", 11: "merged"}.get(n, "open")
        entry = {
            "pieces": {} if n == 9 else {"summary": {}},
            "summary": None if n == 12 else {"state": state, "draft": n == 1, "body": "preview"},
            "ci": {"failed": 1} if n != 8 else {},
            "lanes": (
                [{"lane": "agent", "state": "findings_open", "detail": "extra"}] if n >= 7 else []
            ),
        }
        assert code_requests_cache.write_entry(tmp_path, entry, ref=ref)
    rows.append({"ref": {}})  # malformed ref is link-only
    path = ledger.index_path(tmp_path, SESSION)
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps({"schema": ledger.INDEX_SCHEMA, "rows": rows}), encoding="utf-8")
    projected: list[int] = []
    original = desktop_code_requests.service.view_row

    def observe(raw, entry):
        result = original(raw, entry)
        projected.append(result.get("number", 0))
        return result

    monkeypatch.setattr(desktop_code_requests.service, "view_row", observe)

    def listing(summary: bool) -> dict[str, Any]:
        return desktop_code_requests._listing(
            tmp_path, SESSION, include_tool_mentions=False, scan_state="ready", summary_only=summary
        ).model_dump()

    badge = listing(True)
    assert badge["counts"] == {
        "total": 14,
        "opened": 1,
        "mentioned": 13,
        "open": 8,
        "draft": 1,
        "closed": 1,
        "merged": 1,
        "link_only": 3,
        "ci_failed": 7,
        "findings_open": 2,
        "needs_attention": 8,
    }
    assert badge["attention_cause"] == "ci_failed"
    assert projected == [7, 6, 1, 2, 3]  # priority, timestamp, original index order
    assert [row["number"] for row in badge["rows"]] == projected
    assert badge["rows"][0]["summary"]["body_excerpt"] == "preview"
    assert badge["rows"][0]["lanes"] == [{"lane": "agent", "state": "findings_open"}]
    assert badge["rows"][0]["evidence"] == []

    # Replace just the fetch entry, leaving the session index revision alone.
    target = code_requests_cache.entry_path(tmp_path, host="github.com", project="o/r", number=7)
    sibling = target.with_suffix(".tmp")
    sibling.write_text(json.dumps({"schema": code_requests_cache.ENTRY_SCHEMA}), encoding="utf-8")
    sibling.replace(target)
    projected.clear()
    assert listing(True)["counts"]["needs_attention"] == 7
    assert projected == [6, 1, 2, 3, 4]
    projected.clear()
    assert len(listing(False)["rows"]) == len(projected) == 14
