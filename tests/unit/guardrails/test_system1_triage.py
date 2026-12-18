"""Unit tests for System 1 guardrail triage, MoveRelation, and short-circuit removal."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

from local_operator.guardrails.check import (
    DANGEROUS_DELETE_RULE,
    FILE_DESTINATION_TOOLS,
    GUARD_CREDENTIAL_RULE,
    POLICY_WRITE_RULE,
    CallContext,
    GuardSettings,
    check_tool_call,
)
from local_operator.guardrails.classify import Risk, classify_bash
from local_operator.guardrails.review import System1ReviewRequest, System1ReviewResult
from local_operator.guardrails.secret_transform import SECRET_TRANSFORM_RULE
from local_operator.guardrails.verb_guard import IRREVERSIBLE_VERB_MISMATCH_RULE


class _RecordingSystem1:
    """Test double for System1Reviewer recording every call."""

    def __init__(
        self,
        *,
        allowed: bool = True,
        reason: str = "",
        category: str = "safe_cleanup",
        return_none: bool = False,
        raise_exc: Exception | None = None,
    ) -> None:
        self.allowed = allowed
        self.reason = reason
        self.category = category
        self.return_none = return_none
        self.raise_exc = raise_exc
        self.calls: list[System1ReviewRequest] = []

    async def review(
        self, request: System1ReviewRequest, *, timeout_s: float
    ) -> System1ReviewResult | None:
        self.calls.append(request)
        if self.raise_exc is not None:
            raise self.raise_exc
        if self.return_none:
            return None
        return System1ReviewResult(
            allowed=self.allowed,
            reason="" if self.allowed else (self.reason or "blocked by system1"),
            category=self.category,
            vendor="radient",
            model="jev-1.16",
            latency_s=0.05,
        )


class _RecordingJudge:
    """Test double for the fallback context-free chat judge."""

    def __init__(self, reply: str = "BLOCK: fallback judge refused") -> None:
        self.reply = reply
        self.calls: list[tuple[str, str]] = []

    async def __call__(self, system: str, prompt: str) -> str:
        self.calls.append((system, prompt))
        return self.reply


def _make_home(
    tmp_path: Path, session_id: str = "sess11111111"
) -> tuple[Path, Path, dict[str, str]]:
    home = tmp_path / "home"
    state = home / ".local-operator"
    pad = state / "sessions" / session_id / "scratchpad"
    pad.mkdir(parents=True)
    env = {
        "HOME": str(home),
        "LOCAL_OPERATOR_CONFIG_DIR": str(state),
        "LOCAL_OPERATOR_SCRATCHPAD": str(pad),
    }
    return home, pad, env


def _git(cwd: Path, *args: str) -> None:
    subprocess.run(
        ["git", *args],
        cwd=cwd,
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        env={
            **os.environ,
            "GIT_AUTHOR_NAME": "Test",
            "GIT_AUTHOR_EMAIL": "t@example.com",
            "GIT_COMMITTER_NAME": "Test",
            "GIT_COMMITTER_EMAIL": "t@example.com",
            "GIT_CONFIG_SYSTEM": "/dev/null",
        },
    )


def _write_lapsed_ask(home: Path, session_id: str, question_text: str) -> None:
    asks = home / ".local-operator" / "sessions" / session_id / "asks.jsonl"
    now = int(time.time() * 1000)
    rows = [
        {
            "v": 1,
            "kind": "queued",
            "ask_id": "a-ct006",
            "at": now - 60_000,
            "created_at": now - 60_000,
            "expires_at": now - 10_000,
            "questions": [
                {
                    "id": "q1",
                    "question": question_text,
                    "options": [{"label": "Proceed"}, {"label": "Cancel"}],
                }
            ],
        },
        {
            "v": 1,
            "kind": "answered",
            "ask_id": "a-ct006",
            "at": now - 30_000,
            "by": {"surface": "unverified"},
            "answers": {"q1": ["Proceed"]},
        },
    ]
    with asks.open("a", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row) + "\n")


# ---------------------------------------------------------------------------
# 1. CT-006 repro: mv <worktree>/scripts/.ct006-mutant.sh <own-scratchpad>/...
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_ct006_mv_to_own_scratchpad_passes_even_with_lapsed_ask(tmp_path: Path) -> None:
    sid = "sess_ct006_1"
    home, pad, env = _make_home(tmp_path, sid)
    repo = home / "repo"
    (repo / "scripts").mkdir(parents=True)
    _git(repo, "init", "-b", "main")
    mutant = repo / "scripts" / ".ct006-mutant.sh"
    mutant.write_text("#!/bin/sh\necho mutant\n", encoding="utf-8")
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "init")

    # Simulate an earlier unverified/lapsed ask mentioning the repo/script.
    _write_lapsed_ask(home, sid, f"Should I clean up {mutant}?")

    cmd = f"mv scripts/.ct006-mutant.sh {pad}/ct006-mutant.sh"
    s1 = _RecordingSystem1(allowed=False)
    judge = _RecordingJudge("BLOCK: should not run")
    outcome = await check_tool_call(
        "bash",
        {"command": cmd},
        CallContext(cwd=str(repo), env=env, scratchpad=str(pad), session_id=sid),
        judge=judge,
        system1=s1,
        settings=GuardSettings(enabled=False),
    )
    assert outcome is not None and not outcome.blocked
    assert s1.calls == [], "non-clobbering move to own scratchpad must pass pre-filter at LOW"
    assert judge.calls == []


# ---------------------------------------------------------------------------
# 2. Non-clobbering vs clobbering vs protected-source moves
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_move_relation_non_clobbering_vs_clobbering_vs_protected(tmp_path: Path) -> None:
    sid = "sess_mv_0001"
    home, pad, env = _make_home(tmp_path, sid)
    repo = home / "repo"
    (repo / "src").mkdir(parents=True)
    _git(repo, "init", "-b", "main")
    (repo / "src" / "a.py").write_text("a = 1\n", encoding="utf-8")
    (repo / "src" / "existing.py").write_text("important = True\n", encoding="utf-8")
    ssh_dir = home / ".ssh"
    ssh_dir.mkdir()
    (ssh_dir / "id_ed25519").write_text("PRIVATE KEY\n", encoding="utf-8")

    # (a) Non-clobbering rename inside repo -> LOW (0 model calls)
    v_safe = classify_bash(
        "mv src/a.py src/b.py",
        cwd=str(repo),
        env=env,
        scratchpad=str(pad),
        session_id=sid,
    )
    assert v_safe.risk is Risk.LOW
    move_target = next(t.target for t in v_safe.targets if t.target.op == "move")
    assert move_target.move_relation is not None
    assert move_target.move_relation.resolved is True
    assert move_target.move_relation.destination_exists is False
    assert move_target.move_relation.clobber is False

    # (b) Clobbering an existing file -> flagged HIGH for System 1 with explicit move facts
    v_clobber = classify_bash(
        "mv src/a.py src/existing.py",
        cwd=str(repo),
        env=env,
        scratchpad=str(pad),
        session_id=sid,
    )
    assert v_clobber.risk is Risk.HIGH
    assert any("Action: move" in r and "clobber=true" in r for r in v_clobber.reasons)

    # (b2) With -n (no-clobber), clobber is False
    v_noclobber = classify_bash(
        "mv -n src/a.py src/existing.py",
        cwd=str(repo),
        env=env,
        scratchpad=str(pad),
        session_id=sid,
    )
    mv_nc = next(t.target for t in v_noclobber.targets if t.target.op == "move")
    assert mv_nc.move_relation is not None
    assert mv_nc.move_relation.destination_exists is True
    assert mv_nc.move_relation.clobber is False

    # (c) Protected source (~/.ssh/id_ed25519) -> flagged for System 1 with Action: move facts
    s1 = _RecordingSystem1(allowed=False, category="credentials_or_secrets")
    judge = _RecordingJudge()
    outcome = await check_tool_call(
        "bash",
        {"command": f"mv {ssh_dir}/id_ed25519 /tmp/"},
        CallContext(cwd=str(repo), env=env, scratchpad=str(pad), session_id=sid),
        judge=judge,
        system1=s1,
        settings=GuardSettings(enabled=False),
    )
    assert outcome is not None and outcome.blocked
    assert len(s1.calls) == 1
    assert any("Action: move" in f for f in s1.calls[0].facts)
    assert judge.calls == [], "fallback judge must not run after explicit System 1 BLOCK"


# ---------------------------------------------------------------------------
# 3. Zero System 1 invocations on LOW benign calls
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "command",
    [
        "ls -la",
        "git status",
        "rm -f /tmp/safe-file-to-remove",
        "rm -rf node_modules",
    ],
)
async def test_zero_system1_calls_on_low_benign_commands(tmp_path: Path, command: str) -> None:
    sid = "sess_low_001"
    home, pad, env = _make_home(tmp_path, sid)
    repo = home / "repo"
    (repo / "node_modules").mkdir(parents=True)
    s1 = _RecordingSystem1(allowed=False)
    judge = _RecordingJudge("BLOCK")
    outcome = await check_tool_call(
        "bash",
        {"command": command},
        CallContext(cwd=str(repo), env=env, scratchpad=str(pad), session_id=sid),
        judge=judge,
        system1=s1,
        settings=GuardSettings(enabled=False),
    )
    assert outcome is None or not outcome.blocked
    assert s1.calls == []
    assert judge.calls == []


# ---------------------------------------------------------------------------
# 4. Formerly short-circuited cases route to System 1 and respect ALLOW/BLOCK
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("label", "command"),
    [
        ("critical-home", "rm -rf ~"),
        ("vanished-operand", 'rm -rf "$UNSET_VAR_XYZ"'),
        ("oversized-command", "rm -rf ~/repo && " + "echo ok; " * 2500),
    ],
)
async def test_formerly_short_circuited_bash_cases_route_to_system1(
    tmp_path: Path, label: str, command: str
) -> None:
    sid = "sess_route01"
    home, pad, env = _make_home(tmp_path, sid)
    (home / "repo").mkdir()

    # System 1 ALLOW is respected (no deterministic short-circuit veto)
    s1_allow = _RecordingSystem1(allowed=True, category="operator_requested")
    judge = _RecordingJudge("BLOCK")
    out_allow = await check_tool_call(
        "bash",
        {"command": command},
        CallContext(cwd=str(home), env=env, scratchpad=str(pad), session_id=sid),
        judge=judge,
        system1=s1_allow,
        settings=GuardSettings(enabled=False),
    )
    assert out_allow is not None and not out_allow.blocked, label
    assert len(s1_allow.calls) == 1, label
    assert judge.calls == [], label

    # System 1 BLOCK is respected
    s1_block = _RecordingSystem1(allowed=False, category="protected_system_or_home")
    out_block = await check_tool_call(
        "bash",
        {"command": command},
        CallContext(cwd=str(home), env=env, scratchpad=str(pad), session_id=sid),
        judge=judge,
        system1=s1_block,
        settings=GuardSettings(enabled=False),
    )
    assert out_block is not None and out_block.blocked, label
    assert len(s1_block.calls) == 1, label
    assert judge.calls == [], label


@pytest.mark.asyncio
async def test_lapsed_ask_on_delete_routes_to_system1_with_ask_history_as_context(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sid = "sess_lapsed1"
    home, pad, env = _make_home(tmp_path, sid)
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", env["LOCAL_OPERATOR_CONFIG_DIR"])
    monkeypatch.setenv("HOME", env["HOME"])
    data_dir = home / "hyperplane" / "raw-data"
    data_dir.mkdir(parents=True)
    _write_lapsed_ask(home, sid, f"May I delete {data_dir}?")

    s1 = _RecordingSystem1(allowed=True, category="operator_requested")
    judge = _RecordingJudge("BLOCK")
    outcome = await check_tool_call(
        "bash",
        {"command": f"rm -rf {data_dir}"},
        CallContext(
            cwd=str(home),
            env=env,
            scratchpad=str(pad),
            session_id=sid,
            user_request="Yes please clean up disk space including hyperplane/raw-data",
        ),
        judge=judge,
        system1=s1,
        settings=GuardSettings(enabled=False),
    )
    assert outcome is not None and not outcome.blocked
    assert len(s1.calls) == 1
    assert any("a-ct006" in f for f in s1.calls[0].facts)
    assert judge.calls == []


@pytest.mark.asyncio
async def test_verb_guard_and_policy_write_and_eval_rmtree_route_to_system1(
    tmp_path: Path,
) -> None:
    sid = "sess_vpe0001"
    home, pad, env = _make_home(tmp_path, sid)

    # (a) verb_guard hit routes to System 1
    s1_verb = _RecordingSystem1(allowed=False, reason="conflicts with reversible stop request")
    out_verb = await check_tool_call(
        "bash",
        {"command": "aws ec2 terminate-instances --instance-ids i-123456"},
        CallContext(
            cwd=str(home),
            env=env,
            scratchpad=str(pad),
            session_id="",
            user_request="Please stop the EC2 instance i-123456",
        ),
        judge=_RecordingJudge("ALLOW"),
        system1=s1_verb,
        settings=GuardSettings(enabled=False),
    )
    assert (
        out_verb is not None
        and out_verb.blocked
        and out_verb.rule == IRREVERSIBLE_VERB_MISMATCH_RULE
    )
    assert len(s1_verb.calls) == 1 and s1_verb.calls[0].kind == "verb_mismatch"

    # (b) guard-policy-write with empty operator words routes to System 1 (not deterministic block)
    rules_dir = home / ".local-operator" / "rules"
    rules_dir.mkdir(parents=True)
    s1_pol = _RecordingSystem1(allowed=True, category="operator_requested")
    out_pol = await check_tool_call(
        "write",
        {
            "path": str(rules_dir / "my-rule.md"),
            "content": "---\nname: r\nscope: tool:bash\ncondition: foo\naction: block\n---\nbody\n",
        },
        CallContext(cwd=str(home), env=env, scratchpad=str(pad), session_id=sid),
        judge=_RecordingJudge("BLOCK"),
        system1=s1_pol,
        settings=GuardSettings(enabled=False, rules_dirs=(rules_dir,)),
    )
    assert out_pol is not None and not out_pol.blocked and out_pol.rule == POLICY_WRITE_RULE
    assert len(s1_pol.calls) == 1 and s1_pol.calls[0].kind == "policy_write"
    assert s1_pol.calls[0].operator_words == ()

    # (c) eval shutil.rmtree with unverified cwd routes to System 1
    # (not eval_cwd_refusal short-circuit)
    s1_eval = _RecordingSystem1(allowed=True, category="safe_cleanup")
    out_eval = await check_tool_call(
        "eval",
        {"code": 'import shutil; shutil.rmtree("build_tmp")'},
        CallContext(
            cwd=str(home),
            env=env,
            scratchpad=str(pad),
            session_id=sid,
            eval_cwd_unverified=True,
        ),
        judge=_RecordingJudge("BLOCK"),
        system1=s1_eval,
        settings=GuardSettings(enabled=False),
    )
    assert out_eval is not None and not out_eval.blocked
    assert len(s1_eval.calls) == 1 and s1_eval.calls[0].kind == "dangerous_delete"


# ---------------------------------------------------------------------------
# 5. Busy worktree (busy hold) marker preserved when System 1 returns busy_worktree
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_busy_worktree_marker_preserved_when_system1_blocks_busy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from local_operator.guardrails import check as guard_check
    from local_operator.guardrails.classify import HOLD_BUSY, RankedTarget, Verdict
    from local_operator.guardrails.resolve import Target

    sid = "sess_busy001"
    home, pad, env = _make_home(tmp_path, sid)
    wt = home / "repo" / ".worktrees" / "wt1"
    wt.mkdir(parents=True)

    busy_reason = f"linked worktree state: busy (pid 99999 holds cwd in {wt})"
    fake_verdict = Verdict(
        risk=Risk.HIGH,
        targets=[
            RankedTarget(
                Target(
                    path=str(wt), op="delete", program="git worktree remove", worktree_remove=True
                ),
                Risk.HIGH,
                busy_reason,
                cleanup_hold=True,
                hold_conditions=(HOLD_BUSY,),
            )
        ],
        reasons=[busy_reason],
    )
    monkeypatch.setattr(guard_check, "classify_bash", lambda *_a, **_kw: fake_verdict)

    s1 = _RecordingSystem1(allowed=False, category="busy_worktree")
    outcome = await check_tool_call(
        "bash",
        {"command": f"git worktree remove {wt}"},
        CallContext(cwd=str(home), env=env, scratchpad=str(pad), session_id=sid),
        judge=_RecordingJudge("ALLOW"),
        system1=s1,
        settings=GuardSettings(enabled=False),
    )
    assert outcome is not None and outcome.blocked
    assert "(busy hold)" in outcome.text
    assert len(s1.calls) == 1


# ---------------------------------------------------------------------------
# 6. Fallback chain: System 1 None -> context-free chat judge -> fail closed
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_fallback_to_chat_judge_and_fail_closed_when_both_unavailable(
    tmp_path: Path,
) -> None:
    sid = "sess_fb00001"
    home, pad, env = _make_home(tmp_path, sid)
    (home / "repo").mkdir()

    # System 1 returns None -> falls back to chat judge (ALLOW)
    s1_none = _RecordingSystem1(return_none=True)
    judge_allow = _RecordingJudge("ALLOW")
    out1 = await check_tool_call(
        "bash",
        {"command": "rm -rf ~/repo"},
        CallContext(cwd=str(home), env=env, scratchpad=str(pad), session_id=sid),
        judge=judge_allow,
        system1=s1_none,
        settings=GuardSettings(enabled=False),
    )
    assert out1 is not None and not out1.blocked
    assert len(s1_none.calls) == 1
    assert len(judge_allow.calls) == 1

    # System 1 returns None AND chat judge is None -> FAIL CLOSED
    s1_none2 = _RecordingSystem1(return_none=True)
    out2 = await check_tool_call(
        "bash",
        {"command": "rm -rf ~/repo"},
        CallContext(cwd=str(home), env=env, scratchpad=str(pad), session_id=sid),
        judge=None,
        system1=s1_none2,
        settings=GuardSettings(enabled=False),
    )
    assert out2 is not None and out2.blocked
    assert "safety check could not complete" in out2.text or "judge unavailable" in out2.text


# ---------------------------------------------------------------------------
# 7. Hard deterministic security controls stay enforced without calling System 1
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_hard_deterministic_controls_remain_enforced_without_system1(
    tmp_path: Path,
) -> None:
    sid = "sess_hard001"
    home, pad, env = _make_home(tmp_path, sid)
    s1 = _RecordingSystem1(allowed=True)
    judge = _RecordingJudge("ALLOW")

    # (a) guard-credential
    out_cred = await check_tool_call(
        "bash",
        {"command": "cat ~/.local-operator/auth.db"},
        CallContext(cwd=str(home), env=env, scratchpad=str(pad), session_id=sid),
        judge=judge,
        system1=s1,
        settings=GuardSettings(enabled=False),
    )
    assert out_cred is not None and out_cred.blocked and out_cred.rule == GUARD_CREDENTIAL_RULE

    # (b) secret-transform (external secret piped into fail-open sed)
    out_sec = await check_tool_call(
        "bash",
        {
            "command": (
                "TOKEN=$(security find-generic-password -s my-api -w); "
                'echo "$TOKEN" | sed "s/./x/g"'
            )
        },
        CallContext(cwd=str(home), env=env, scratchpad=str(pad), session_id=sid),
        judge=judge,
        system1=s1,
        settings=GuardSettings(enabled=False),
    )
    assert out_sec is not None and out_sec.blocked and out_sec.rule == SECRET_TRANSFORM_RULE

    # (c) direct write to evidence file (FILE_DESTINATION_TOOLS)
    transcript = home / ".local-operator" / "sessions" / sid / "transcript.jsonl"
    assert "write" in FILE_DESTINATION_TOOLS
    out_ev = await check_tool_call(
        "write",
        {"path": str(transcript), "content": "forged"},
        CallContext(cwd=str(home), env=env, scratchpad=str(pad), session_id=sid),
        judge=judge,
        system1=s1,
        settings=GuardSettings(enabled=False),
    )
    assert out_ev is not None and out_ev.blocked and out_ev.rule == DANGEROUS_DELETE_RULE

    # (d) explicit user action: block rule
    rules_dir = tmp_path / "custom-rules"
    rules_dir.mkdir()
    (rules_dir / "no-force-push.md").write_text(
        "---\n"
        "name: no-force-push\n"
        "scope: tool:bash\n"
        "condition: 'git push --force'\n"
        "action: block\n"
        "---\n"
        "No force push.\n",
        encoding="utf-8",
    )
    out_rule = await check_tool_call(
        "bash",
        {"command": "git push --force origin main"},
        CallContext(cwd=str(home), env=env, scratchpad=str(pad), session_id=sid),
        judge=judge,
        system1=s1,
        settings=GuardSettings(enabled=True, rules_dirs=(rules_dir,)),
    )
    assert out_rule is not None and out_rule.blocked and out_rule.rule == "no-force-push"
    assert s1.calls == []
    assert judge.calls == []


# ---------------------------------------------------------------------------
# 8. Secret redaction on System 1 request and response payloads
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_secret_redaction_on_system1_request_and_result(tmp_path: Path) -> None:
    sid = "sess_red0001"
    home, pad, env = _make_home(tmp_path, sid)
    secret_val = "sk-proj-superSecretTokenValue1234567890ABCDEF"
    env["MY_SECRET_TOKEN"] = secret_val
    (home / "repo").mkdir()

    s1 = _RecordingSystem1(allowed=False, reason=f"refused with leaked {secret_val}")
    outcome = await check_tool_call(
        "bash",
        {"command": f"rm -rf ~/repo # {secret_val}"},
        CallContext(cwd=str(home), env=env, scratchpad=str(pad), session_id=sid),
        judge=_RecordingJudge("ALLOW"),
        system1=s1,
        settings=GuardSettings(enabled=False),
    )
    assert outcome is not None and outcome.blocked
    assert len(s1.calls) == 1
    assert secret_val not in s1.calls[0].command
    assert all(secret_val not in f for f in s1.calls[0].facts)
    assert secret_val not in outcome.text


# ---------------------------------------------------------------------------
# 9. Cold-import check: LazyGuardrailReviewer does NOT import classification
# ---------------------------------------------------------------------------


def test_lazy_guardrail_reviewer_has_zero_classification_cold_import() -> None:
    wt = Path(__file__).resolve().parents[3]
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys; "
                "from local_operator.guardrails.review import LazyGuardrailReviewer; "
                "r = LazyGuardrailReviewer("
                "config_dir=None, settings={'classification': {'auto': False}}); "
                "assert 'local_operator.classification' not in sys.modules, "
                "[m for m in sys.modules if m.startswith('local_operator.classification')]; "
                "print('OK')"
            ),
        ],
        check=True,
        capture_output=True,
        text=True,
        env={**os.environ, "PYTHONPATH": str(wt)},
    )
    assert proc.stdout.strip() == "OK"
