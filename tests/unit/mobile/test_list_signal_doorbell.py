"""Mobile list-stream pickup of cross-process title, binding and birth changes.

Cross-process ``title.json`` rewrites leave ``sessions/`` mtime and registry
records untouched, and ``ensure_session_created_at`` on an existing directory
publishes ``created_at.json`` without moving ``sessions/`` mtime. These tests
drive a REAL subprocess writer against an idle daemon store and assert that the
scan-tick hook wakes list subscribers, drops the 10 s durable rows cache, and
rebuilds ``summaries`` / ``_list_frame`` with fresh names and new rows.
"""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
from starlette.testclient import TestClient

from local_operator import resume
from local_operator.mobile.daemon import MobileDaemon, build_app
from local_operator.session.creation import ensure_session_created_at

WORKTREE = Path(__file__).resolve().parents[3]
PASSWORD = "pw123"
SID = "1111aaaa2222"
BORN_SID = "3333bbbb4444"
EPOCH_REL = Path("run") / "session_list_epoch"


@pytest.fixture(autouse=True)
def _isolated_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    root = tmp_path / "config"
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(root))
    monkeypatch.setenv("LOCAL_OPERATOR_LOG_DIR", str(tmp_path / "logs"))
    for key in list(os.environ):
        if key.startswith("CMUX_"):
            monkeypatch.delenv(key, raising=False)
    (root / "sessions").mkdir(parents=True, exist_ok=True)
    # Real hosts always have <config>/run/; doorbell touches never create it.
    (root / "run").mkdir(parents=True, exist_ok=True)
    yield


def _write_child_session(sid: str, title: str) -> Path:
    sdir = Path(os.environ["LOCAL_OPERATOR_CONFIG_DIR"]) / "sessions" / sid
    sdir.mkdir(parents=True, exist_ok=True)
    (sdir / "transcript.jsonl").write_text(
        json.dumps({"type": "message", "role": "user", "content": f"opener for {sid}"}) + "\n",
        encoding="utf-8",
    )
    ensure_session_created_at(sdir, 1_700_000_000.0)
    resume.write_session_title(sdir, title, user_set=True, past_names=[])
    return sdir


def _subprocess_write(config_root: Path, code: str) -> None:
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith(("CMUX_", "LOP_")) and k != "XPC_FLAGS"
    }
    env["HOME"] = os.environ["HOME"]
    env["LOCAL_OPERATOR_CONFIG_DIR"] = str(config_root)
    env["LOCAL_OPERATOR_LOG_DIR"] = str(config_root / "logs")
    env["PYTHONPATH"] = str(WORKTREE)
    env["TERM"] = "xterm-256color"
    subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        cwd=str(WORKTREE),
        check=True,
        timeout=60,
    )


def _make_daemon() -> MobileDaemon:
    daemon = MobileDaemon(port=0, password=PASSWORD, dial_registrants=False)
    daemon._attention_bootstrapped = True
    return daemon


async def _tick_scan(daemon: MobileDaemon) -> None:
    from local_operator.session.attention import AttentionStore

    # Keep the attention-revision branch deterministic so a ring below can only
    # come from list-signal pickup, not an attention revision change.
    rev = await asyncio.to_thread(AttentionStore().revision)
    daemon._attention_revision = rev
    await daemon._scan_once()


def test_first_observation_baselines_without_ringing(tmp_path: Path) -> None:
    _write_child_session(SID, "Already titled at boot")

    async def scenario() -> None:
        daemon = _make_daemon()
        hook = getattr(daemon, "_refresh_list_signal_if_changed", None)
        assert hook is not None
        q: asyncio.Queue[None] = asyncio.Queue()
        daemon.table.list_subscribers.add(q)
        rev0 = daemon.table.list_revision
        await hook()
        assert q.empty(), "first observation must only baseline, never ring on boot"
        assert daemon.table.list_revision == rev0
        # Unchanged follow-up also silent.
        await hook()
        assert q.empty() and daemon.table.list_revision == rev0

    asyncio.run(scenario())


def test_cross_process_title_binding_and_birth_wake_and_rebuild_list() -> None:
    root = Path(os.environ["LOCAL_OPERATOR_CONFIG_DIR"])
    sdir = _write_child_session(SID, "Original Title")

    async def scenario() -> None:
        daemon = _make_daemon()
        # Baseline tick observes epoch once (no stampede), then build warm caches.
        await _tick_scan(daemon)
        initial = {r["session_id"]: r for r in await daemon.table.summaries()}
        assert initial[SID]["conversation_name"] == "Original Title"
        assert daemon.table._durable_rows_cache is not None

        q: asyncio.Queue[None] = asyncio.Queue()
        daemon.table.list_subscribers.add(q)
        rev0 = daemon.table.list_revision

        # 1) Cross-process rename of an IDLE session via subprocess.
        _subprocess_write(
            root,
            "from pathlib import Path; import local_operator as lo, sys; "
            f"assert str(lo.__file__).startswith({str(WORKTREE)!r}), lo.__file__; "
            "from local_operator.resume import write_session_title; "
            f"d = Path({str(sdir)!r}); "
            "write_session_title(d, 'Renamed By Another Process', user_set=True, past_names=[])",
        )
        # Negative control: WITHOUT the doorbell pass, the warm 10s TTL cache still
        # serves the old title and nobody has woken the list.
        stale = {r["session_id"]: r for r in await daemon.table.summaries()}
        assert stale[SID]["conversation_name"] == "Original Title"
        assert q.empty() and daemon.table.list_revision == rev0

        await _tick_scan(daemon)
        assert not q.empty(), "cross-process title write must ring list subscribers"
        assert daemon.table.list_revision > rev0
        while not q.empty():
            q.get_nowait()

        rebuilt = {r["session_id"]: r for r in await daemon.table.summaries()}
        assert rebuilt[SID]["conversation_name"] == "Renamed By Another Process"

        # 2) Manifest-only attachment rewrite does NOT ring; team change DOES.
        rev1 = daemon.table.list_revision
        _subprocess_write(
            root,
            "from pathlib import Path; "
            "from local_operator.resume import write_session_attachment; "
            f"d = Path({str(sdir)!r}); "
            "write_session_attachment(d, team='team-alpha', agent='coder', goal='', "
            "skill_manifest={'s': '1'}); "
            "write_session_attachment(d, team='team-alpha', agent='coder', goal='g', "
            "skill_manifest={'s': '2'}, skill_manifest_pinned=True)",
        )
        await _tick_scan(daemon)
        # The team change inside that subprocess legitimately rings; consume it,
        # then a pure manifest-only rewrite must stay silent.
        while not q.empty():
            q.get_nowait()
        rev_after_team = daemon.table.list_revision
        assert rev_after_team > rev1

        _subprocess_write(
            root,
            "from pathlib import Path; "
            "from local_operator.resume import write_session_attachment; "
            f"d = Path({str(sdir)!r}); "
            "write_session_attachment(d, team='team-alpha', agent='coder', goal='g2', "
            "skill_manifest={'s': '3'}, skill_manifest_pinned=False)",
        )
        await _tick_scan(daemon)
        assert q.empty(), "manifest/goal-only rewrite must NOT ring the list stream"
        assert daemon.table.list_revision == rev_after_team

        # 3) External birth: created_at published for an existing transcript dir
        # (sessions/ mtime preserved for created_at on existing dir? link changes
        # child dir mtime, NOT sessions/ mtime) rings and appears in the list.
        _subprocess_write(
            root,
            "import json, time; from pathlib import Path; "
            "from local_operator.session.creation import ensure_session_created_at; "
            "from local_operator.resume import write_session_title; "
            f"cfg = Path({str(root)!r}); d = cfg / 'sessions' / {BORN_SID!r}; "
            "d.mkdir(parents=True, exist_ok=True); "
            "(d / 'transcript.jsonl').write_text(json.dumps({'type': 'message', 'role': 'user', "
            "'content': 'external birth opener'}) + '\\n'); "
            f"ensure_session_created_at(d, {1_700_000_500.0!r}); "
            f"write_session_title(d, 'Born In Another Process', user_set=True, past_names=[])",
        )
        await _tick_scan(daemon)
        after_birth = {r["session_id"]: r for r in await daemon.table.summaries()}
        assert BORN_SID in after_birth, "cross-process session birth must appear in list"
        assert after_birth[BORN_SID]["conversation_name"] == "Born In Another Process"

        # 4) The REAL HTTP list frame (``_list_frame`` via ``/api/sessions``) agrees.
        client = TestClient(build_app(daemon), follow_redirects=False)
        login = client.post("/login", data={"password": PASSWORD})
        assert login.status_code in (200, 303)
        resp = client.get("/api/sessions")
        assert resp.status_code == 200, resp.text[:300]
        payload = resp.json()
        rows = payload["sessions"] if isinstance(payload, dict) else payload
        by_id = {r["session_id"]: r for r in rows}
        assert by_id[SID]["conversation_name"] == "Renamed By Another Process"
        assert by_id[BORN_SID]["conversation_name"] == "Born In Another Process"

    asyncio.run(scenario())
