"""Concise native Windows (and cross-platform) functional smoke suite.

Exercises real end-to-end tool, CLI, scratchpad, guardrail, harness-import,
secret-store, and runtime-control paths with zero mocks on OS boundaries.

MUST stay 100% self-contained (stdlib + ``pytest`` + ``local_operator.*`` only;
ZERO imports from ``tests/`` or repo fixtures) so ``release-gate.yml`` can copy
this single file out of the repository and run it directly against the built
release wheel on ``windows-latest``.
"""

from __future__ import annotations

import asyncio
import base64
import dataclasses
import errno
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import uuid
import venv
from collections.abc import Callable, Iterator
from contextlib import closing
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

import local_operator
from local_operator import disk_pressure, scratchpad
from local_operator.guardrails import classify, evidence, provenance
from local_operator.harness.rows import is_harness_notice_text
from local_operator.harness.types import ToolContext
from local_operator.secrets.keys import load_master_key
from local_operator.secrets.store import SecretStore
from local_operator.session import scratchpad_audit
from local_operator.session.runtime import control, registry
from local_operator.session.runtime.types import SessionRecord
from local_operator.tools import builtin, shell_env
from local_operator.tools.eval import build_eval_tool, close_session_kernel
from local_operator.tools.harness_import_tool import (
    _PREVIEWS,
    JOBS,
    execute_harness_import,
)

_HARNESS_IMPORT_ENV_OVERRIDES = (
    "CLAUDE_CONFIG_DIR",
    "CODEX_HOME",
    "PI_CODING_AGENT_DIR",
    "PI_CONFIG_DIR",
    "OMP_PROFILE",
    "PI_PROFILE",
)


def _find_sibling_launcher() -> Path | None:
    """Locate a ``lop`` / ``lop.exe`` console script installed beside ``sys.executable``."""
    name = "lop.exe" if sys.platform == "win32" else "lop"
    exe_dir = Path(sys.executable).resolve().parent
    for candidate in (exe_dir / name, exe_dir / "Scripts" / name):
        if candidate.is_file():
            return candidate
    return None


@pytest.fixture
def isolated_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[tuple[Path, Path]]:
    """Isolate HOME, USERPROFILE, and LOCAL_OPERATOR_CONFIG_DIR with zero repo conftest."""
    home = tmp_path / "home"
    cfg = tmp_path / "cfg"
    home.mkdir()
    cfg.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(cfg))
    for var in _HARNESS_IMPORT_ENV_OVERRIDES:
        monkeypatch.delenv(var, raising=False)
    shell_env.reset_policy_cache()
    try:
        yield home, cfg
    finally:
        shell_env.reset_policy_cache()


def test_creation_ledger_native_file_identity(isolated_home: tuple[Path, Path]) -> None:
    """A real Windows volume serial or file ID need not fit a SQLite INTEGER."""
    home, cfg = isolated_home
    target = home / "created-by-test.txt"
    target.write_text("x", encoding="utf-8")
    path = str(target.resolve())
    session = "aaaaaaaaaaaa"
    assert provenance.write_records(
        [(path, "file")], owners=[session], creator=session, command="test", state_root=cfg
    ) == [path]
    st = target.stat()
    record = provenance.owned_record(path, session, state_root=cfg)
    assert record is not None
    assert (record.dev, record.ino, record.stamp) == (
        st.st_dev,
        st.st_ino,
        provenance.creation_stamp(st),
    )
    assert provenance.exact_record(path, session, state_root=cfg) == record
    assert provenance.owned_record(path, "bbbbbbbbbbbb", state_root=cfg) is None


def test_cli_launcher_smoke(isolated_home: tuple[Path, Path]) -> None:
    home, cfg = isolated_home
    env = {
        **os.environ,
        "HOME": str(home),
        "USERPROFILE": str(home),
        "LOCAL_OPERATOR_CONFIG_DIR": str(cfg),
    }

    version_proc = subprocess.run(
        [sys.executable, "-m", "local_operator", "--version"],
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert version_proc.returncode == 0, version_proc.stderr
    assert re.search(r"\d+\.\d+", version_proc.stdout), version_proc.stdout

    config_proc = subprocess.run(
        [sys.executable, "-m", "local_operator", "config", "list"],
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert config_proc.returncode == 0, config_proc.stderr
    assert "bash.shell" in config_proc.stdout

    launcher = _find_sibling_launcher()
    if launcher is not None:
        launcher_proc = subprocess.run(
            [str(launcher), "--version"],
            env=env,
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        assert launcher_proc.returncode == 0, launcher_proc.stderr
        assert launcher_proc.stdout.strip() == version_proc.stdout.strip()


@pytest.mark.asyncio
async def test_guarded_bash_tool_functional_smoke(
    isolated_home: tuple[Path, Path], tmp_path: Path
) -> None:
    _home, cfg = isolated_home
    work = tmp_path / "work"
    work.mkdir()
    pad = cfg / "sessions" / "win-smoke-bash" / "scratchpad"
    ctx = ToolContext(cwd=str(work), session_id="win-smoke-bash", scratchpad_dir=str(pad))
    bash_tool = builtin.build_bash_tool(ctx)

    # Exact customer regression: plain echo through the real guarded bash tool.
    echo_res = await bash_tool.execute("smoke-echo", {"command": "echo hello"}, None, None, ctx)
    assert echo_res.is_error is False, echo_res.text
    assert "exit code: 0" in echo_res.text
    assert "hello" in echo_res.text

    # Variable expansion preserved intact.
    var_res = await bash_tool.execute(
        "smoke-var", {"command": "X=hello; printf '%s' \"$X\""}, None, None, ctx
    )
    assert var_res.is_error is False, var_res.text
    assert "hello" in var_res.text

    # Shell script containing "$@" invoked with positional arguments.
    args_cmd = (
        "cat <<'EOF' > args_probe.sh\n"
        'printf "[%s]\\n" "$@"\n'
        "EOF\n"
        "bash args_probe.sh alpha beta"
    )
    args_res = await bash_tool.execute("smoke-args", {"command": args_cmd}, None, None, ctx)
    assert args_res.is_error is False, args_res.text
    assert "[alpha]" in args_res.text
    assert "[beta]" in args_res.text

    # Backticks and $(...) command substitution both survive intact.
    sub_res = await bash_tool.execute(
        "smoke-sub",
        {"command": 'printf "%s|%s\\n" "`echo tick`" "$(echo world)"'},
        None,
        None,
        ctx,
    )
    assert sub_res.is_error is False, sub_res.text
    assert "tick|world" in sub_res.text

    # $LOCAL_OPERATOR_SCRATCHPAD exists and is writable inside the shell.
    pad_cmd = (
        'test -d "$LOCAL_OPERATOR_SCRATCHPAD" '
        '&& printf "pad-ok" > "$LOCAL_OPERATOR_SCRATCHPAD/smoke.txt" '
        '&& cat "$LOCAL_OPERATOR_SCRATCHPAD/smoke.txt"'
    )
    pad_res = await bash_tool.execute("smoke-pad", {"command": pad_cmd}, None, None, ctx)
    assert pad_res.is_error is False, pad_res.text
    assert "pad-ok" in pad_res.text
    assert (pad / "smoke.txt").read_text(encoding="utf-8") == "pad-ok"

    # When a sibling launcher sits beside sys.executable (or lop is on PATH),
    # `lop --version` resolves cleanly inside bash.
    sibling_name = "lop.exe" if sys.platform == "win32" else "lop"
    if (Path(sys.executable).parent / sibling_name).is_file() or shutil.which("lop") is not None:
        lop_res = await bash_tool.execute(
            "smoke-lop", {"command": "lop --version"}, None, None, ctx
        )
        assert lop_res.is_error is False, lop_res.text
        assert "exit code: 0" in lop_res.text
        assert re.search(r"\d+\.\d+", lop_res.text), lop_res.text

    # Negative case: invalid bash.shell refuses cleanly with an actionable error (no traceback).
    missing_shell = tmp_path / "missing-dir" / "no-such-bash.exe"
    yaml_quoted = str(missing_shell).replace("'", "''")
    (cfg / "config.yml").write_text(
        f"values:\n  bash:\n    shell: '{yaml_quoted}'\n", encoding="utf-8"
    )
    bad_res = await bash_tool.execute("smoke-bad-shell", {"command": "echo nope"}, None, None, ctx)
    assert bad_res.is_error is True, bad_res.text
    assert "Traceback" not in bad_res.text
    assert "failed unexpectedly" not in bad_res.text
    assert missing_shell.name in bad_res.text
    assert str(missing_shell) in bad_res.text or repr(str(missing_shell)) in bad_res.text


@pytest.mark.asyncio
async def test_eval_and_scratchpad_disk_checks_functional_smoke(
    isolated_home: tuple[Path, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _home, cfg = isolated_home
    work = tmp_path / "eval-work"
    work.mkdir()
    session_id = "win-smoke-eval"
    pad = cfg / "sessions" / session_id / "scratchpad"
    ctx = ToolContext(cwd=str(work), session_id=session_id, scratchpad_dir=str(pad))
    eval_tool = build_eval_tool()

    code = (
        "import os, pathlib\n"
        'p = pathlib.Path(os.environ["LOCAL_OPERATOR_SCRATCHPAD"]) / "from_eval.txt"\n'
        'p.write_bytes(b"e" * 256)\n'
        'f"eval-ok:{p.stat().st_size}"\n'
    )
    try:
        res = await eval_tool.execute("smoke-eval", {"code": code}, None, None, ctx)
    finally:
        await close_session_kernel(session_id)

    assert res.is_error is False, res.text
    assert "eval-ok:256" in res.text
    eval_file = pad / "from_eval.txt"
    assert eval_file.read_bytes() == b"e" * 256

    # Real host os.stat_result checks (no st_blocks on native Windows).
    held, over, truncated = scratchpad.scratchpad_footprint(pad, budget=100_000)
    assert held >= 256
    assert over is False
    assert truncated is False

    # Create, overwrite, and over-budget refusal scaled to host block allocation.
    budget = held + 1024
    monkeypatch.setattr(scratchpad, "scratchpad_budget_bytes", lambda: budget)
    scratchpad.check_scratchpad_write(pad / "new.txt", pad, "scratchpad://new.txt", size=128)
    scratchpad.check_scratchpad_write(eval_file, pad, "scratchpad://from_eval.txt", size=256)
    with pytest.raises(scratchpad.ScratchpadContentError):
        scratchpad.check_scratchpad_write(
            pad / "too_big.txt", pad, "scratchpad://too_big.txt", size=budget + 1024
        )

    walk = disk_pressure.walk_allocated(str(pad), max_entries=1000)
    assert walk.error == ""
    assert walk.truncated is False
    assert walk.allocated_bytes >= 256
    assert walk.entries >= 1

    audit_report = scratchpad_audit.audit_scratchpads(cfg / "sessions")
    assert audit_report.total_bytes >= 256
    assert any(entry.session == session_id for entry in audit_report.pads)


@pytest.mark.asyncio
async def test_guarded_file_tools_and_guardrail_checkpoints_smoke(
    isolated_home: tuple[Path, Path], tmp_path: Path
) -> None:
    _home, cfg = isolated_home
    work = tmp_path / "files-work"
    work.mkdir()
    session_id = "win-smoke-files"
    pad = cfg / "sessions" / session_id / "scratchpad"
    ctx = ToolContext(cwd=str(work), session_id=session_id, scratchpad_dir=str(pad))

    write_tool = builtin.build_write_tool()
    read_tool = builtin.build_read_tool()
    edit_tool = builtin.build_edit_tool()
    glob_tool = builtin.build_glob_tool()
    grep_tool = builtin.build_grep_tool()

    target = work / "sample.txt"
    w_res = await write_tool.execute(
        "smoke-write", {"path": str(target), "content": "alpha\nbeta\ngamma\n"}, None, None, ctx
    )
    assert w_res.is_error is False, w_res.text

    r_res = await read_tool.execute("smoke-read-1", {"path": str(target)}, None, None, ctx)
    assert r_res.is_error is False, r_res.text
    assert "beta" in r_res.text

    e_res = await edit_tool.execute(
        "smoke-edit",
        {"path": str(target), "old_text": "beta", "new_text": "BETA_UPDATED"},
        None,
        None,
        ctx,
    )
    assert e_res.is_error is False, e_res.text

    r_res2 = await read_tool.execute("smoke-read-2", {"path": str(target)}, None, None, ctx)
    assert r_res2.is_error is False, r_res2.text
    assert "BETA_UPDATED" in r_res2.text

    glob_res = await glob_tool.execute(
        "smoke-glob", {"pattern": "*.txt", "path": str(work)}, None, None, ctx
    )
    assert glob_res.is_error is False, glob_res.text
    assert "sample.txt" in glob_res.text

    grep_res = await grep_tool.execute(
        "smoke-grep", {"pattern": "BETA_UPDATED", "path": str(work)}, None, None, ctx
    )
    assert grep_res.is_error is False, grep_res.text
    assert "BETA_UPDATED" in grep_res.text

    # Guardrail checkpoints on real OS primitives (no O_NOFOLLOW/AttributeError crashes).
    sess_dir = cfg / "sessions" / session_id
    sess_dir.mkdir(parents=True, exist_ok=True)
    (sess_dir / "origin.json").write_text('{"origin":"operator"}\n', encoding="utf-8")
    assert provenance.read_origin(cfg, session_id) == {"origin": "operator"}

    st = work.stat()
    stamp = (st.st_dev, st.st_ino, st.st_mode, st.st_size, st.st_mtime_ns, st.st_ctime_ns)
    untracked = classify._next_env_untracked_on_disk(str(work), (stamp, stamp), {b"next-env.d.ts"})
    if sys.platform == "win32":
        assert untracked is False
    else:
        assert isinstance(untracked, bool)

    ev_set = evidence.gather(
        [str(target)],
        session_id=session_id,
        env=os.environ,
        stop=(str(cfg),),
        state_root=cfg,
    )
    assert isinstance(ev_set, evidence.EvidenceSet)


@pytest.mark.asyncio
async def test_harness_import_preview_exposes_token_smoke(
    isolated_home: tuple[Path, Path],
) -> None:
    home, _cfg = isolated_home
    sessions_dir = home / ".omp" / "agent" / "sessions" / "--win-smoke--"
    sessions_dir.mkdir(parents=True)
    records = [
        {
            "type": "title",
            "title": "Windows smoke omp session",
            "source": "auto",
            "v": 1,
            "pad": 0,
            "updatedAt": "2026-01-03T00:00:00.000Z",
        },
        {
            "type": "session",
            "version": 3,
            "id": "omp-win-smoke",
            "timestamp": "2026-01-03T00:00:01.000Z",
            "cwd": str(home),
        },
        {
            "type": "message",
            "id": "u1",
            "parentId": None,
            "timestamp": "2026-01-03T00:00:02.000Z",
            "message": {
                "role": "user",
                "timestamp": "2026-01-03T00:00:02.000Z",
                "content": [{"type": "text", "text": "hello from smoke"}],
            },
        },
        {
            "type": "message",
            "id": "a1",
            "parentId": "u1",
            "timestamp": "2026-01-03T00:00:03.000Z",
            "message": {
                "role": "assistant",
                "timestamp": "2026-01-03T00:00:03.000Z",
                "content": [{"type": "text", "text": "reply from smoke"}],
            },
        },
    ]
    (sessions_dir / "omp-win-smoke.jsonl").write_text(
        "\n".join(json.dumps(row) for row in records) + "\n", encoding="utf-8"
    )

    ctx = ToolContext(cwd=str(home), session_id="win-smoke-import")
    JOBS.jobs.clear()
    _PREVIEWS.clear()
    try:
        src_res = await execute_harness_import("call-src", {"op": "sources"}, None, None, ctx)
        assert src_res.is_error is False, src_res.text
        assert "omp" in src_res.text

        prev_res = await execute_harness_import(
            "call-prev",
            {"op": "preview", "session_ids": {"omp": ["omp-win-smoke"]}},
            None,
            None,
            ctx,
        )
        assert prev_res.is_error is False, prev_res.text
        assert "Preview handle: prev-" in prev_res.text
        assert re.search(r"(?m)^Preview handle: prev-[0-9a-f]{16}$", prev_res.text), prev_res.text
    finally:
        JOBS.jobs.clear()
        _PREVIEWS.clear()


def test_secrets_store_and_runtime_control_smoke(
    isolated_home: tuple[Path, Path], tmp_path: Path
) -> None:
    _home, cfg = isolated_home

    # Real encrypted secret store round-trip in isolated LOCAL_OPERATOR_CONFIG_DIR.
    master_key = load_master_key(cfg, create=True)
    store = SecretStore(master_key, base=cfg)
    store.initialize()
    store.set("WIN_SMOKE_SECRET", b"smoke-value-123", description="Windows functional smoke")

    meta = store.describe("WIN_SMOKE_SECRET")
    assert meta.name == "WIN_SMOKE_SECRET"
    assert meta.description == "Windows functional smoke"
    assert [row.name for row in store.list()] == ["WIN_SMOKE_SECRET"]
    assert store.get("WIN_SMOKE_SECRET") == b"smoke-value-123"

    target = store.prepare_delete("WIN_SMOKE_SECRET")
    store.delete("WIN_SMOKE_SECRET", expected=target)
    assert store.list() == []

    # Real runtime control same-account ownership check on current PID
    # (exercises Windows SID token check / POSIX getuid without fcntl/getuid crashes).
    record = SessionRecord(
        pid=os.getpid(),
        kind="exec",
        session_id="win-smoke-ctrl",
        conversation_name="win-smoke",
        cwd=str(tmp_path),
        model_label="smoke/model",
        control_port=0,
        control_key="smoke-control-key",
    )
    record_path = registry.publish(record, root=cfg)
    try:
        if os.name == "nt":
            # Elevated GitHub Actions Windows runners create Administrators-owned
            # files; verify that shared owner is refused, then set owner to the
            # token's own user SID and verify acceptance.
            from local_operator.operator import trust

            identity = subprocess.check_output(["whoami", "/user", "/fo", "csv", "/nh"])
            sid = identity.rsplit(b",", 1)[1].strip().strip(b'"').decode("ascii")
            assert control._windows_user_sid() == sid
            security = trust._windows_security(record_path)
            assert security is not None
            if security.owner != sid:
                assert control._same_uid(record) is False
                subprocess.run(["icacls", str(record_path), "/setowner", f"*{sid}"], check=True)
        assert control._same_uid(record) is True
    finally:
        registry.unpublish(os.getpid(), root=cfg)


def test_guard_path_walk_smoke(isolated_home: tuple[Path, Path]) -> None:
    """Run the synchronous guard in a disposable process: a regression must not hang pytest."""
    home, _cfg = isolated_home
    # No SMB server or share name: the bare double separators are themselves
    # fixed points on Windows. Exercise the caller too, observing the actual
    # missing sessions operand, not just the cached protected-root spellings.
    probe = r"""
import os
from pathlib import Path
from local_operator.guardrails import classify, provenance

home = Path.home()
case = classify._on_disk_case
for anchor in ("//", os.sep * 2):
    assert case(anchor) is None
    assert isinstance(classify._case_insensitive(anchor), bool)
if os.name == "nt":
    assert provenance._cwd_entries(fresh=True) is None
    assert "unavailable" in provenance._cwd_inventory_error
    mixed = home / "MixedCase"
    mixed.mkdir()
    if (home / "mixedcase").is_dir():
        cased = case(str(home / "mixedcase" / "missing"))
        assert cased and Path(cased).parts[-2:] == ("MixedCase", "missing"), cased

seen = []
def observe(path):
    seen.append(path)
    return case(path)

classify._on_disk_case = observe
verdict = classify.classify_bash(
    "echo hi > sessions/missing/notes.txt", cwd=str(home), env=os.environ, scratchpad=None
)
assert any(path.endswith("notes.txt") for path in seen), seen
assert not (home / "sessions" / "missing" / "notes.txt").exists()
assert classify.classify_bash(
    "echo ok", cwd=str(home), env=os.environ, scratchpad=None
).risk == classify.Risk.LOW
"""
    result = subprocess.run(
        [sys.executable, "-c", probe], capture_output=True, text=True, timeout=30, check=False
    )
    assert result.returncode == 0, result.stderr


# ---------------------------------------------------------------------------
# Operator capability proof across a real local spawn (issue #6215)
# ---------------------------------------------------------------------------
# The Windows regression: on a uv-tool install the interpreter ``launch``
# spawns is the venv's ``Scripts\\python.exe`` launcher (a redirector that
# CreateProcess's the real CPython as a child). ``launch`` registers the minted
# operator capability under the Popen pid (the launcher); the runtime publishes
# its discovery record keyed by its OWN ``os.getpid()`` (the grandchild), and
# ``AttachClient.connect`` resolves ``operator_cap_for(record.pid)`` -> None, so
# every frame goes out without a proof and the runtime stamps desktop card
# answers ``unverified`` while a typed chat answer stays ``chat``.
#
# These cells drive the REAL local spawn (``launch._spawn_runtime_local`` with
# the real discovery record), a REAL ``AttachClient`` handshake, the REAL
# runtime ask queue/``asks.jsonl`` and the runtime's own log. Only the model
# wire is scripted, by a loopback OpenAI-compatible server in this process.

_OPCAP_SESSION = "winoppcap01"
_OPCAP_MODEL = "win-opcap-fixture"
_OPCAP_TITLE_SYSTEM_PROMPT = "Name this conversation"
#: Markers the scripted provider turns into real ``ask`` tool calls, mapped to
#: the question id each ask carries (so each negative control answers its own).
_OPCAP_ASKS: dict[str, tuple[str, str]] = {
    "WOPCAP-CHAT-REMOTE-ASK": ("win_chat_remote", "Remote chat answer?"),
    "WOPCAP-UNPROVED-ASK": ("win_unproved", "Unproved local answer?"),
    "WOPCAP-WRONGCAP-ASK": ("win_wrongcap", "Wrong capability answer?"),
    "WOPCAP-DAEMON-ASK": ("win_daemon", "Phone-like daemon answer?"),
    "WOPCAP-REMOTE-ASK": ("win_remote", "Remote answer?"),
    "WOPCAP-CHAT-ASK": ("win_chat", "Do you approve the chat answer?"),
    "WOPCAP-CARD-ASK": ("win_card", "Which option should the Windows card pick?"),
}


def _opcap_tool_delta(call_id: str, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    return {
        "role": "assistant",
        "tool_calls": [
            {
                "index": 0,
                "id": call_id,
                "type": "function",
                "function": {"name": name, "arguments": json.dumps(arguments)},
            }
        ],
    }


def _opcap_last_user_text(body: dict[str, Any]) -> str:
    # An open Ask crossing a minute re-anchors its [session-state] AFTER the
    # typed answer. Peel off only trailing notices: a tool result or assistant
    # reply ends this input, even if another notice follows it.
    messages: list[object] = body.get("messages") or []
    for message in reversed(messages):
        if not isinstance(message, dict) or message.get("role") != "user":
            break
        content = message.get("content")
        if isinstance(content, list):
            content = "".join(
                str(block.get("text") or "") for block in content if isinstance(block, dict)
            )
        if not isinstance(content, str):
            break
        if not is_harness_notice_text(content):
            return content
    return ""


def _opcap_is_title_call(body: dict[str, Any]) -> bool:
    messages = body.get("messages") or []
    if not messages or messages[0].get("role") != "system":
        return False
    return str(messages[0].get("content") or "").startswith(_OPCAP_TITLE_SYSTEM_PROMPT)


class _OpcapProvider:
    """A scripted loopback OpenAI-compatible wire; only the model is scripted.

    Same request/prefix rules as the built-in mock provider's ``[ask]``
    marker, extended with an armed ``ask_withdraw(answered_in_chat)`` turn so
    the chat-answer lift is driven by the runtime's own tool loop.
    """

    def __init__(self) -> None:
        self.requests: list[dict[str, Any]] = []
        self.lock = threading.Lock()
        self.withdraw_ask = ""
        self.withdraw_qid = ""
        self.expect_text = ""
        provider = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return None

            def do_GET(self) -> None:  # noqa: N802
                body = json.dumps(
                    {"object": "list", "data": [{"id": _OPCAP_MODEL, "object": "model"}]}
                ).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_POST(self) -> None:  # noqa: N802
                length = int(self.headers.get("Content-Length") or 0)
                body = json.loads(self.rfile.read(length) or b"{}")
                with provider.lock:
                    provider.requests.append(body)
                delta, finish = provider.reply(body)
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                for piece, fin in ((delta, None), ({}, finish)):
                    chunk = {
                        "id": "fixture",
                        "object": "chat.completion.chunk",
                        "created": 1,
                        "model": _OPCAP_MODEL,
                        "choices": [{"index": 0, "delta": piece, "finish_reason": fin}],
                    }
                    self.wfile.write(("data: " + json.dumps(chunk) + "\n\n").encode())
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.port = int(self._server.server_port)
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()

    def arm_withdraw(self, ask_id: str, question_id: str, text: str) -> None:
        self.withdraw_ask = ask_id
        self.withdraw_qid = question_id
        self.expect_text = text

    def reply(self, body: dict[str, Any]) -> tuple[dict[str, Any], str]:
        if _opcap_is_title_call(body):
            return {"role": "assistant", "content": "<title>Windows opcap</title>"}, "stop"
        last_text = _opcap_last_user_text(body)
        if last_text:
            for marker, (qid, question) in _OPCAP_ASKS.items():
                if marker in last_text:
                    arguments = {
                        "questions": [
                            {
                                "id": qid,
                                "question": question,
                                "options": [{"label": "First"}, {"label": "Second"}],
                            }
                        ]
                    }
                    return _opcap_tool_delta(f"call_{qid}", "ask", arguments), "tool_calls"
            if self.withdraw_ask and last_text.strip() and last_text.strip() == self.expect_text:
                arguments = {
                    "ask_id": self.withdraw_ask,
                    "reason": "answered_in_chat",
                    "answers": {self.withdraw_qid: [last_text]},
                }
                return _opcap_tool_delta("call_ask_withdraw", "ask_withdraw", arguments), (
                    "tool_calls"
                )
        return {"role": "assistant", "content": "Fixture completed"}, "stop"

    def close(self) -> None:
        self._server.shutdown()
        self._server.server_close()
        self._thread.join(timeout=5)


def test_opcap_chat_answer_before_a_new_minute_reminder() -> None:
    answer = {"role": "user", "content": "Yes ship it"}
    reminder = {
        "role": "user",
        "content": [{"type": "text", "text": "[session-state]\n## Open asks\n<open-asks>"}],
    }
    with closing(_OpcapProvider()) as provider:
        provider.arm_withdraw("a-chat", "win_chat", answer["content"])
        delta, finish = provider.reply({"messages": [answer, reminder]})
        assert finish == "tool_calls"
        call = delta["tool_calls"][0]["function"]
        assert call["name"] == "ask_withdraw"
        assert json.loads(call["arguments"]) == {
            "ask_id": "a-chat",
            "reason": "answered_in_chat",
            "answers": {"win_chat": ["Yes ship it"]},
        }
        for role in ("assistant", "tool", "user"):
            newer = {"role": role, "content": "not the answer"}
            _, finish = provider.reply({"messages": [answer, newer, reminder]})
            assert finish == "stop", role


async def _opcap_read_record(
    read: Callable[[], str], *, windows: bool = sys.platform == "win32"
) -> str:
    # A heartbeat replaces the live record. Windows CRT opens can report a
    # sharing violation as plain EACCES without a winerror. Match the network
    # store's two brief waits; a persistent lock must still fail the leak check.
    for delay in (0.025, 0.05):
        try:
            return read()
        except PermissionError as exc:
            code = getattr(exc, "winerror", None)
            if not windows or exc.errno != errno.EACCES or code not in (None, 32, 33):
                raise
            await asyncio.sleep(delay)
    return read()


@pytest.mark.asyncio
async def test_opcap_record_requires_real_bytes_after_a_sharing_violation(tmp_path: Path) -> None:
    path = tmp_path / "record.json"
    path.write_text('{"pid": 123}', encoding="utf-8")
    attempts = 0

    def read() -> str:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise PermissionError(errno.EACCES, "locked")
        return path.read_text(encoding="utf-8")

    assert await _opcap_read_record(read, windows=True) == '{"pid": 123}'
    assert attempts == 2


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "windows,code,expected", [(True, 32, 3), (True, 33, 3), (True, 5, 1), (False, None, 1)]
)
async def test_opcap_record_never_hides_read_failure(
    windows: bool, code: int | None, expected: int
) -> None:
    failure = PermissionError(errno.EACCES, "cannot open")
    if code is not None:
        setattr(failure, "winerror", code)
    attempts = 0

    def read() -> str:
        nonlocal attempts
        attempts += 1
        raise failure

    with pytest.raises(PermissionError) as caught:
        await _opcap_read_record(read, windows=windows)
    assert caught.value is failure and attempts == expected


def _opcap_tail(path: Path, limit: int = 4000) -> str:
    try:
        return path.read_text(encoding="utf-8", errors="replace")[-limit:]
    except OSError:
        return ""


async def _opcap_until(
    predicate: Any, timeout_s: float, what: str, log_path: Path | None = None
) -> Any:
    """Wait for a durable observable; the deadline is a guard, not the assertion."""
    deadline = time.monotonic() + timeout_s
    while True:
        value = predicate()
        if value:
            return value
        if time.monotonic() >= deadline:
            tail = _opcap_tail(log_path) if log_path is not None else ""
            raise AssertionError(
                f"timed out after {timeout_s:.0f}s waiting for {what}. "
                f"runtime log tail:\n{tail}"
            )
        await asyncio.sleep(0.05)


def _opcap_events(asks_path: Path) -> list[dict[str, Any]]:
    if not asks_path.exists():
        return []
    rows: list[dict[str, Any]] = []
    for line in asks_path.read_text(encoding="utf-8", errors="replace").splitlines():
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except ValueError:
            continue
    return rows


def _opcap_find_queued(events: list[dict[str, Any]], qid: str, seen: set[str]) -> str:
    for event in events:
        if event.get("kind") != "queued":
            continue
        ask_id = str(event.get("ask_id") or "")
        if not ask_id or ask_id in seen:
            continue
        for question in event.get("questions") or ():
            if isinstance(question, dict) and question.get("id") == qid:
                return ask_id
    return ""


def _opcap_find_answered(events: list[dict[str, Any]], ask_id: str) -> dict[str, Any] | None:
    for event in events:
        if event.get("kind") == "answered" and event.get("ask_id") == ask_id:
            return event
    return None


def _opcap_stamp_line(log_text: str, ask_id: str) -> str:
    needle = f"ask='{ask_id}'"
    for line in log_text.splitlines():
        if "ask answer stamped:" in line and needle in line:
            return line.strip()
    return ""


def _opcap_contains_capability(text: str, cap: bytes) -> bool:
    """Whether a spelling of the capability value appears in ``text``.

    A helper rather than an inline ``in`` so a failing assertion never prints
    the secret through pytest's rewritten expression.
    """
    return cap.hex() in text or base64.b64encode(cap).decode("ascii") in text


async def _opcap_raw_connect(
    record: Any,
    *,
    kind: str = "attach",
    locality: str = "local",
    surface: str = "desktop",
    nonce: str = "",
) -> tuple[asyncio.StreamReader, asyncio.StreamWriter, dict[str, Any]]:
    """One raw authenticated dial (no AttachClient) to the runtime's control port."""
    reader, writer = await asyncio.open_connection("127.0.0.1", record.control_port, limit=1 << 20)
    auth: dict[str, Any] = {"key": record.control_key, "client": kind, "locality": locality}
    if kind == "attach" and surface == "desktop":
        auth["surface"] = "desktop"
    if nonce:
        auth["operator_nonce"] = nonce
    writer.write(json.dumps(auth).encode() + b"\n")
    await writer.drain()
    welcome = json.loads(await asyncio.wait_for(reader.readline(), timeout=15))
    assert isinstance(welcome, dict) and welcome.get("op") in ("projection", "welcome"), welcome
    return reader, writer, welcome


async def _opcap_raw_request(
    reader: asyncio.StreamReader, writer: asyncio.StreamWriter, req: int, frame: dict[str, Any]
) -> dict[str, Any]:
    writer.write(json.dumps({"req": req, **frame}).encode() + b"\n")
    await writer.drain()
    for _ in range(200):
        raw = await asyncio.wait_for(reader.readline(), timeout=20)
        if not raw:
            raise AssertionError("the runtime closed the connection before replying")
        if not raw.strip():
            continue
        reply = json.loads(raw)
        if isinstance(reply, dict) and reply.get("req") == req:
            return reply
    raise AssertionError("no reply to the raw request")


@pytest.fixture(scope="module")
def opcap_venv(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path]:
    """A real throwaway venv whose interpreter can import this ``local_operator``.

    On POSIX its ``bin/python3`` is a symlink (one process); on Windows its
    ``Scripts\\python.exe`` is the venv launcher redirector (two processes),
    which is the install shape the regression needs.
    """
    root = tmp_path_factory.mktemp("opcap-venv")
    venv.EnvBuilder(with_pip=False, system_site_packages=True, symlinks=(os.name != "nt")).create(
        root
    )
    site = (
        root / "Lib" / "site-packages"
        if os.name == "nt"
        else next((root / "lib").glob("python*/site-packages"))
    )
    # The venv must import the same tree and dependencies as this test process
    # (the CI Windows job installs them with ``uv pip install --system``).
    paths = [str(Path(local_operator.__file__).resolve().parent.parent)]
    paths += [p for p in sys.path if p and os.path.isabs(p) and Path(p).is_dir()]
    (site / "zz_opcap_imports.pth").write_text(
        "\n".join(dict.fromkeys(paths)) + "\n", encoding="utf-8"
    )
    python = root / ("Scripts/python.exe" if os.name == "nt" else "bin/python3")
    return root, python


@pytest.mark.skipif(
    sys.platform != "win32",
    reason="venv Scripts\\python.exe is a launcher redirector only on Windows",
)
def test_windows_venv_launcher_spawns_a_real_grandchild(
    opcap_venv: tuple[Path, Path],
) -> None:
    """Issue #6215 premise: on Windows the venv python is a two-process redirector.

    ``launch`` keys the operator capability on the ``Popen.pid`` it gets back;
    on a uv-tool install that pid is the launcher while the real runtime is the
    grandchild that publishes the discovery record. If this cell fails, this
    runner's venv python is not the two-stage shape the regression assumes.
    """
    root, python = opcap_venv
    probe = (
        "import json, os, sys, local_operator; "
        "print(json.dumps({'pid': os.getpid(), 'prefix': sys.prefix, "
        "'module': local_operator.__file__}))"
    )
    proc = subprocess.Popen(
        [str(python), "-c", probe],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    out, err = proc.communicate(timeout=120)
    assert proc.returncode == 0, err[-2000:]
    info = json.loads(out.strip().splitlines()[-1])
    assert info["pid"] != proc.pid, (
        "expected the venv launcher to spawn a real CPython grandchild, but the process "
        f"reported pid {info['pid']} under launcher pid {proc.pid}"
    )
    assert Path(info["prefix"]).resolve() == root.resolve()
    assert Path(info["module"]).exists()


@pytest.mark.skipif(
    sys.platform != "win32",
    reason="the --operator-fd inherited handle handoff is the Windows spawn shape",
)
def test_windows_venv_redirector_passes_the_operator_capability_handle(
    opcap_venv: tuple[Path, Path],
) -> None:
    """Issue #6215 leg (b): the redirector must pass the inherited handle through.

    ``launch`` hands the runtime an inheritable anonymous-pipe handle and turns
    ``close_fds`` off on Windows. On a real venv ``Scripts\\python.exe`` is a
    redirector that then CreateProcess's the real interpreter; CPython's
    launcher passes ``bInheritHandles=TRUE``, so the grandchild sees the same
    handle number in its argv. This drives that exact two-stage hop with the
    real handoff object and a real venv launcher: the child reads the
    capability back through ``read_operator_cap_from_argv`` and returns it over
    an in-memory pipe for comparison -- the value is never printed or logged.
    """
    from local_operator.harness import approval

    _root, python = opcap_venv
    cap = approval.mint_operator_cap()
    probe = (
        "import os, sys\n"
        "from local_operator.harness.approval import read_operator_cap_from_argv\n"
        "sys.stderr.write(str(os.getpid()) + chr(10))\n"
        "cap = read_operator_cap_from_argv(sys.argv[1:])\n"
        "sys.stdout.buffer.write(b'\\x01' + cap if cap is not None else b'\\x00')\n"
        "sys.stdout.buffer.flush()\n"
    )
    handoff = approval.open_operator_cap_handoff()
    proc = subprocess.Popen(
        [str(python), "-c", probe, *handoff.argv],
        executable=str(python),
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        close_fds=handoff.close_fds,
    )
    try:
        handoff.deliver(cap)
        received, err = proc.communicate(timeout=120)
    finally:
        handoff.close()
        if proc.poll() is None:
            proc.kill()
            proc.wait()
    assert proc.returncode == 0, err.decode(errors="replace")[-2000:]
    lines = err.decode(errors="replace").strip().splitlines()
    pid_lines = [int(line) for line in lines if line.strip().isdigit()]
    child_pid = pid_lines[0] if pid_lines else proc.pid
    assert child_pid != proc.pid, (
        "expected the venv launcher to spawn a real CPython grandchild, but the process "
        f"reported pid {child_pid} under launcher pid {proc.pid}"
    )
    assert received == b"\x01" + cap, (
        "the venv redirector's grandchild did not receive the operator capability over "
        f"the inherited --operator-fd handle ({len(received)} bytes came back)"
    )


@pytest.mark.asyncio
@pytest.mark.slow
async def test_local_desktop_answers_carry_the_operator_capability_proof(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, opcap_venv: tuple[Path, Path]
) -> None:
    """Issue #6215: desktop card and typed chat answers prove the local capability.

    A REAL local spawn (``launch._spawn_runtime_local`` with ``LOP_INSTALL_ROOT``
    naming the throwaway venv, the uv-tool install shape) boots a REAL runtime
    that publishes its discovery record. A REAL ``AttachClient`` (surface
    ``desktop``) dials that record and drives the runtime's REAL ask queue:

    * a desktop card answer (``ask_respond`` with ``operator_ask=True``) must
      be stamped ``surface=desktop proof=cap ... proved=True`` in the runtime
      log and record ``by.surface == "desktop"`` in ``asks.jsonl``;
    * a typed chat message on that proved connection, followed by the agent's
      ``ask_withdraw(answered_in_chat)`` quoting it, must lift to
      ``by.surface == "desktop"`` (never ``chat``);
    * negative controls stay unproved: an unproved local attach, a remote
      attach, a phone-daemon-like dial, a proof from another capability, a
      remote typed chat answer, an impostor endpoint and a stale record;
    * the capability value never appears in the record, logs, ask rows,
      transcript, spawn capture or any wire frame.

    No Touch ID/password prompt exists on this path: the proof is the
    in-memory capability, never a signature.
    """
    from local_operator.config import ConfigManager
    from local_operator.harness import approval
    from local_operator.mobile.attach_client import AttachClient, find_runtime_record
    from local_operator.procstate import terminate_process_tree
    from local_operator.session.runtime import launch

    venv_root, _venv_python = opcap_venv
    home = tmp_path / "home"
    config = tmp_path / "config"
    work = tmp_path / "work"
    for directory in (home, config, work):
        directory.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(config))
    if os.name == "nt":
        # Keep the runtime's platform-standard state dirs inside this test too
        # (elevated CI runners share the machine's real %LOCALAPPDATA%).
        roaming = home / "AppData" / "Roaming"
        local = home / "AppData" / "Local"
        for directory in (roaming, local):
            directory.mkdir(parents=True)
        monkeypatch.setenv("APPDATA", str(roaming))
        monkeypatch.setenv("LOCALAPPDATA", str(local))
    for key in tuple(os.environ):
        if key.startswith(("CMUX_", "LOP_", "HERDR_")):
            monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("LOP_SESSION_GRACE_S", "600")
    monkeypatch.setenv("LOCAL_OPERATOR_NO_NOTIFICATIONS", "1")
    monkeypatch.setenv("LOCAL_OPERATOR_NO_DESKTOP_LAUNCH", "1")
    monkeypatch.setenv("LOCAL_OPERATOR_NO_SOUND", "1")
    monkeypatch.setenv("LOCAL_OPERATOR_PATH_PRIMED", "1")
    monkeypatch.setenv("LOP_INSTALL_ROOT", str(venv_root))
    approval.reset_operator_caps_for_tests()

    provider = _OpcapProvider()
    session_dir = config / "sessions" / _OPCAP_SESSION
    session_dir.mkdir(parents=True)
    (session_dir / "transcript.jsonl").write_text(
        json.dumps(
            {
                "id": "seed",
                "ts": 1,
                "type": "message",
                "payload": {
                    "kind": "message",
                    "role": "user",
                    "content": [{"type": "text", "text": "seed"}],
                },
            }
        )
        + "\n",
        encoding="utf-8",
    )
    asks_path = session_dir / "asks.jsonl"
    log_path = config / "logs" / "runtime.log"
    ConfigManager(config).update_config(
        {
            "hosting": "openai-compatible",
            "model_name": _OPCAP_MODEL,
            "tool_approval_mode": "auto",
            "classification": {"auto": False},
            "providers": {
                "openai-compatible": {
                    "base_url": f"http://127.0.0.1:{provider.port}/v1",
                    "models": {_OPCAP_MODEL: {"context_window": 100000, "supports_tools": True}},
                }
            },
        }
    )

    child: Any = None
    record: Any = None
    client: Any = None
    try:
        child = launch._spawn_runtime_local(_OPCAP_SESSION, str(work), defer_materialise=False)

        def live_record() -> Any:
            for found, state in registry.scan(config):
                if found.session_id == _OPCAP_SESSION and state == "live":
                    return found
            return None

        record = await _opcap_until(
            live_record,
            90,
            "the spawned runtime's live discovery record",
            log_path,
        )
        expected_parent = child.pid if sys.platform == "win32" else os.getpid()
        assert record.parent_pid == expected_parent, (
            "the runtime record must publish its OS parent as the capability lookup hint "
            f"(spawn pid {child.pid}, record pid {record.pid}, "
            f"record parent {record.parent_pid}, expected {expected_parent})"
        )
        projections: list[Any] = []
        disconnects: list[str] = []
        client = AttachClient(
            lambda projection: projections.append(projection),
            lambda reason: disconnects.append(reason),
            surface="desktop",
        )
        await client.connect(record, _OPCAP_SESSION)
        proof_held = client.operator_ask_proof_held()
        print(
            f"OPCAP spawn_pid={child.pid} record_pid={record.pid} "
            f"parent_pid={record.parent_pid} two_stage={child.pid != record.pid} "
            f"proof_held={proof_held}"
        )

        seen_asks: set[str] = set()

        def events() -> list[dict[str, Any]]:
            return _opcap_events(asks_path)

        async def open_ask(marker: str) -> tuple[str, str]:
            qid, _question = _OPCAP_ASKS[marker]
            await client.prompt(marker, operator_message=True)
            ask_id = await _opcap_until(
                lambda: _opcap_find_queued(events(), qid, seen_asks),
                60,
                f"the ask queued for {marker}",
                log_path,
            )
            seen_asks.add(ask_id)
            return ask_id, qid

        # (a) Desktop card answer: ask_respond with the operator proof.
        ask_card, q_card = await open_ask("WOPCAP-CARD-ASK")
        await client.ask_respond(ask_card, {q_card: ["First"]}, operator_ask=True)
        answered_card = await _opcap_until(
            lambda: _opcap_find_answered(events(), ask_card),
            30,
            "the card answer to settle",
            log_path,
        )
        card_stamp = _opcap_stamp_line(
            log_path.read_text(encoding="utf-8", errors="replace") if log_path.exists() else "",
            ask_card,
        )
        assert proof_held, (
            "the local spawn's operator capability proof was not held after attach "
            f"(spawn pid {child.pid}, discovered record pid {record.pid}, "
            f"same={child.pid == record.pid}); "
            f"runtime stamp: {card_stamp or 'missing'}"
        )
        assert answered_card["by"] == {"surface": "desktop"}, (
            "a proved desktop card answer must record surface=desktop, got "
            f"{answered_card['by']!r}; runtime stamp: {card_stamp or 'missing'}"
        )
        assert (
            "op=ask_respond" in card_stamp
            and "surface=desktop" in card_stamp
            and "proof=cap" in card_stamp
            and "proved=True" in card_stamp
        ), f"the runtime stamp must show the capability proof, got {card_stamp or 'missing'}"

        # (b) Typed chat answer: operator prompt on the proved connection, then
        # the agent's ask_withdraw(answered_in_chat) quoting those words.
        ask_chat, q_chat = await open_ask("WOPCAP-CHAT-ASK")
        provider.arm_withdraw(ask_chat, q_chat, "Yes ship it")
        await client.prompt("Yes ship it", operator_message=True)
        answered_chat = await _opcap_until(
            lambda: _opcap_find_answered(events(), ask_chat),
            60,
            "the chat answer to settle",
            log_path,
        )
        assert answered_chat["by"] == {"surface": "desktop"}, (
            "a typed operator chat message on the proved local desktop connection must "
            "settle ask_withdraw(answered_in_chat) as surface=desktop, got "
            f"{answered_chat['by']!r}"
        )

        # (c) NEGATIVE: an unproved local attach is unverified, even if its
        # frame claims by=desktop.
        ask_local, q_local = await open_ask("WOPCAP-UNPROVED-ASK")
        reader, writer, _welcome = await _opcap_raw_connect(record)
        try:
            reply = await _opcap_raw_request(
                reader,
                writer,
                1,
                {
                    "op": "ask_respond",
                    "ask_id": ask_local,
                    "answers": {q_local: ["First"]},
                    "by": "desktop",
                },
            )
            assert reply.get("op") != "error", reply
        finally:
            writer.close()
            await writer.wait_closed()
        answered_local = await _opcap_until(
            lambda: _opcap_find_answered(events(), ask_local),
            30,
            "the unproved local answer to settle",
            log_path,
        )
        assert answered_local["by"] == {"surface": "unverified"}, (
            "an unproved local attach answer must record surface=unverified, got "
            f"{answered_local['by']!r}"
        )

        # (d) NEGATIVE: a remote/relayed attach answer stays remote.
        ask_remote, q_remote = await open_ask("WOPCAP-REMOTE-ASK")
        reader, writer, _welcome = await _opcap_raw_connect(record, locality="remote")
        try:
            reply = await _opcap_raw_request(
                reader,
                writer,
                1,
                {
                    "op": "ask_respond",
                    "ask_id": ask_remote,
                    "answers": {q_remote: ["First"]},
                    "by": "desktop",
                },
            )
            assert reply.get("op") != "error", reply
        finally:
            writer.close()
            await writer.wait_closed()
        answered_remote = await _opcap_until(
            lambda: _opcap_find_answered(events(), ask_remote),
            30,
            "the remote answer to settle",
            log_path,
        )
        assert answered_remote["by"].get("surface") == "remote", (
            "a remote/relayed attach answer must never be stamped as a local surface, got "
            f"{answered_remote['by']!r}"
        )

        # (e) NEGATIVE: a phone-daemon-like (non-attach) local dial stays remote.
        ask_daemon, q_daemon = await open_ask("WOPCAP-DAEMON-ASK")
        reader, writer, _welcome = await _opcap_raw_connect(record, kind="daemon", locality="local")
        try:
            reply = await _opcap_raw_request(
                reader,
                writer,
                1,
                {
                    "op": "ask_respond",
                    "ask_id": ask_daemon,
                    "answers": {q_daemon: ["First"]},
                    "by": "desktop",
                },
            )
            assert reply.get("op") != "error", reply
        finally:
            writer.close()
            await writer.wait_closed()
        answered_daemon = await _opcap_until(
            lambda: _opcap_find_answered(events(), ask_daemon),
            30,
            "the daemon-dial answer to settle",
            log_path,
        )
        assert answered_daemon["by"].get("surface") == "remote", (
            "a non-attach (phone-daemon/CLI) local dial must not be stamped desktop, got "
            f"{answered_daemon['by']!r}"
        )

        # (f) NEGATIVE: a proof computed from another capability (wrong runtime
        # pid / nonce) is rejected as unverified.
        ask_wrong, q_wrong = await open_ask("WOPCAP-WRONGCAP-ASK")
        nonce = approval.operator_nonce()
        reader, writer, welcome = await _opcap_raw_connect(record, nonce=nonce)
        try:
            salt = str(welcome.get("operator_salt") or "")
            assert salt, "a dial that offers an operator nonce must receive a handshake salt"
            other_cap = approval.mint_operator_cap()
            assert not approval.handshake_proof_ok(
                supplied=welcome.get("operator_proof"),
                held=other_cap,
                client_nonce=nonce,
                server_salt=salt,
            ), "the runtime answered a handshake with a proof for the wrong capability"
            forged = approval.request_proof(other_cap, client_nonce=nonce, server_salt=salt)
            reply = await _opcap_raw_request(
                reader,
                writer,
                1,
                {
                    "op": "ask_respond",
                    "ask_id": ask_wrong,
                    "answers": {q_wrong: ["First"]},
                    "operator_cap": forged,
                    "by": "desktop",
                },
            )
            assert reply.get("op") != "error", reply
        finally:
            writer.close()
            await writer.wait_closed()
        answered_wrong = await _opcap_until(
            lambda: _opcap_find_answered(events(), ask_wrong),
            30,
            "the wrong-capability answer to settle",
            log_path,
        )
        assert answered_wrong["by"].get("surface") == "unverified", (
            "a proof computed from another runtime's capability must be rejected as unverified, "
            f"got {answered_wrong['by']!r}"
        )

        # (g) NEGATIVE: a typed chat answer arriving over a remote connection
        # stays chat (it never becomes a verified desktop surface).
        ask_chat_remote, q_chat_remote = await open_ask("WOPCAP-CHAT-REMOTE-ASK")
        provider.arm_withdraw(ask_chat_remote, q_chat_remote, "Yes from remote")
        reader, writer, _welcome = await _opcap_raw_connect(record, locality="remote")
        try:
            reply = await _opcap_raw_request(
                reader,
                writer,
                1,
                {
                    "op": "prompt",
                    "text": "Yes from remote",
                    "command_id": str(uuid.uuid4()),
                    "images": [],
                },
            )
            assert reply.get("op") != "error", reply
        finally:
            writer.close()
            await writer.wait_closed()
        answered_chat_remote = await _opcap_until(
            lambda: _opcap_find_answered(events(), ask_chat_remote),
            60,
            "the remote chat answer to settle",
            log_path,
        )
        assert answered_chat_remote["by"] == {"surface": "chat"}, (
            "a chat message typed over a remote/relayed connection must stay chat, got "
            f"{answered_chat_remote['by']!r}"
        )

        # (h) NEGATIVE: an impostor endpoint that does not prove the capability
        # gets no proof, and its answers never make the client authority-bearing.
        seen_frames: list[dict[str, Any]] = []

        async def impostor(
            imp_reader: asyncio.StreamReader, imp_writer: asyncio.StreamWriter
        ) -> None:
            try:
                await imp_reader.readline()  # auth frame
                imp_writer.write(
                    json.dumps(
                        {
                            "op": "projection",
                            "data": {
                                "session_id": _OPCAP_SESSION,
                                "pid": record.pid,
                                "kind": "tui",
                            },
                        }
                    ).encode()
                    + b"\n"
                )
                await imp_writer.drain()
                while True:
                    line = await imp_reader.readline()
                    if not line:
                        return
                    try:
                        frame = json.loads(line)
                    except ValueError:
                        continue
                    seen_frames.append(frame)
                    imp_writer.write(
                        json.dumps(
                            {"op": "result", "req": frame.get("req"), "detail": "ok"}
                        ).encode()
                        + b"\n"
                    )
                    await imp_writer.drain()
            finally:
                imp_writer.close()

        impostor_server = await asyncio.start_server(impostor, "127.0.0.1", 0)
        impostor_port = int(impostor_server.sockets[0].getsockname()[1])
        fake_record = dataclasses.replace(record, control_port=impostor_port)
        impostor_client = AttachClient(lambda p: None, lambda r: None, surface="desktop")
        try:
            await impostor_client.connect(fake_record, _OPCAP_SESSION)
            assert (
                impostor_client.operator_ask_proof_held() is False
            ), "an endpoint that did not prove the capability cannot be treated as proved"
            assert (
                impostor_client.authority_proof(
                    "ask_respond",
                    {"ask_id": "a-fake", "answers": {"q": ["x"]}},
                    operator_ask=True,
                )
                is None
            ), "no proof may be presented to an endpoint that failed the handshake"
            await impostor_client.ask_respond("a-fake", {"q": ["x"]}, operator_ask=True)
        finally:
            await impostor_client.detach()
            impostor_client.close()
            impostor_server.close()
            await impostor_server.wait_closed()
        assert seen_frames, "the impostor endpoint received nothing"
        assert all(
            "operator_cap" not in frame for frame in seen_frames
        ), "a capability proof was presented to an endpoint that failed the handshake"

        # (i) NEGATIVE: after the runtime exits its record is gone and unreachable,
        # so a stale record can never carry a proof or accept a desktop answer.
        capture_path = getattr(child, "lop_capture_path", None)
        record_file = registry.record_path(record.pid, config)
        record_text = await _opcap_read_record(lambda: record_file.read_text(encoding="utf-8"))
        published = json.loads(record_text)
        assert (published["pid"], published["session_id"]) == (record.pid, _OPCAP_SESSION)
        await client.request_stop()
        await client.detach()
        client.close()
        await _opcap_until(
            lambda: all(state != "live" for _found, state in registry.scan(config)),
            60,
            "the runtime to withdraw its live record",
            log_path,
        )
        await asyncio.to_thread(child.wait, 60)
        stale, _owner = await asyncio.to_thread(find_runtime_record, config, _OPCAP_SESSION)
        assert stale is None, "a stopped runtime left a discoverable record behind"
        late = AttachClient(lambda p: None, lambda r: None, surface="desktop")
        with pytest.raises(ConnectionError):
            await late.connect(record, _OPCAP_SESSION)

        # (j) The capability value never left memory: not in the record, logs,
        # durable ask/transcript rows, the spawn capture or any wire frame.
        held = approval.operator_cap_for(record.pid) or approval.operator_cap_for(int(child.pid))
        assert held is not None, "the local spawn registered no operator capability at all"
        artifacts: dict[str, str] = {
            "the discovery record": record_text,
            "runtime.log": (
                log_path.read_text(encoding="utf-8", errors="replace") if log_path.exists() else ""
            ),
            "asks.jsonl": asks_path.read_text(encoding="utf-8") if asks_path.exists() else "",
            "transcript.jsonl": (
                (session_dir / "transcript.jsonl").read_text(encoding="utf-8")
                if (session_dir / "transcript.jsonl").exists()
                else ""
            ),
            "the provider requests": json.dumps(provider.requests),
            "the impostor frames": json.dumps(seen_frames),
        }
        if capture_path is not None and Path(capture_path).exists():
            artifacts["the spawn capture"] = Path(capture_path).read_text(
                encoding="utf-8", errors="replace"
            )
        for where, text in artifacts.items():
            assert not _opcap_contains_capability(
                text, held
            ), f"the operator capability value was written to {where}"
    finally:
        if client is not None:
            try:
                await client.detach()
            except Exception:  # noqa: BLE001 — teardown only
                pass
            client.close()
        for pid in (
            int(record.pid) if record is not None else 0,
            int(child.pid) if child is not None else 0,
        ):
            if pid:
                terminate_process_tree(pid, force=True)
        if child is not None:
            try:
                await asyncio.to_thread(child.wait, 15)
            except Exception:  # noqa: BLE001 — teardown only
                pass
            cap_path = getattr(child, "lop_capture_path", None)
            if cap_path is not None:
                Path(cap_path).unlink(missing_ok=True)
        registry.scan(config)
        provider.close()
        approval.reset_operator_caps_for_tests()
