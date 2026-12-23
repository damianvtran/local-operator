"""Unit tests for System 1 guardrail triage, MoveRelation, and short-circuit removal."""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import pytest

from local_operator.guardrails import check as check_mod
from local_operator.guardrails import provenance as prov
from local_operator.guardrails.check import (
    DANGEROUS_DELETE_RULE,
    FILE_DESTINATION_TOOLS,
    GUARD_CREDENTIAL_RULE,
    POLICY_WRITE_RULE,
    CallContext,
    GuardSettings,
    check_tool_call,
)
from local_operator.guardrails.classify import (
    HOLD_IGNORED_UNVERIFIED,
    Risk,
    classify_bash,
)
from local_operator.guardrails.preview import preview_tool_call
from local_operator.guardrails.resolve import Expanded, _no_clobber_new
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


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("action", "role"), [('rm -rf -- "$p"', "target"), ('mv "$p" renamed', "move source")]
)
async def test_opaque_operand_is_not_the_working_directory(
    tmp_path: Path, action: str, role: str
) -> None:
    sid = "aaaaaaaaaaaa"
    home, pad, env = _make_home(tmp_path, sid)
    work = home / "repo"
    work.mkdir()
    ctx = CallContext(cwd=str(work), env=env, scratchpad=str(pad), session_id=sid)
    args = {"command": f'p=$(cat "$s/qa-path"); {action}'}
    settings = GuardSettings(enabled=False)
    preview = preview_tool_call("bash", args, ctx, settings=settings)
    s1 = _RecordingSystem1(return_none=True)
    judge = _RecordingJudge()
    outcome = await check_tool_call("bash", args, ctx, judge=judge, system1=s1, settings=settings)
    assert outcome is not None and outcome.blocked
    assert preview.builtin_risk == "HIGH"
    assert len(s1.calls) == len(judge.calls) == 1
    label = f"unresolved {role}; analysis anchor only: {work}"
    assert preview.builtin_targets.startswith(label)
    briefs = (preview.render(), "\n".join(s1.calls[0].facts), judge.calls[0][1])
    for text in briefs:
        assert f"{label}: cannot be verified" in text
        assert f"\n{work}: cannot be verified" not in text
    for text in (preview.builtin_text, outcome.text, *briefs):
        assert label in text
        if role == "move source":
            assert f"Action: move (source=(unresolved), destination={work}/renamed" in text
            assert f"source={work}," not in text


@pytest.mark.parametrize("operands", ['. "$p"', '"$p" .'])
def test_anchor_does_not_replace_a_concrete_reason_or_proof_input(
    tmp_path: Path, operands: str
) -> None:
    sid = "aaaaaaaaaaaa"
    home, pad, env = _make_home(tmp_path, sid)
    work = home / "repo"
    work.mkdir()
    ctx = CallContext(cwd=str(work), env=env, scratchpad=str(pad), session_id=sid)
    verdict = classify_bash(
        f"p=$(cat qa-path); rm -rf {operands}",
        cwd=str(work),
        env=env,
        scratchpad=str(pad),
        session_id=sid,
    )
    case = check_mod.build_delete_case(verdict, ctx)
    assert case.paths == [str(work.resolve())]
    assert case.unverifiable == [str(work)]
    assert not case.evidence_basis()
    concrete = next(line for line in case.facts if line.startswith(f"{work.resolve()}: created"))
    assert "ranked because: a top-level directory of the home directory" in concrete
    assert any(f"analysis anchor only: {work}" in line for line in case.facts)


def test_opaque_move_without_relation_preserves_protected_risk(tmp_path: Path) -> None:
    home, pad, env = _make_home(tmp_path)
    # Unlike mv, rsync has no MoveRelation to describe the source or destination.
    preview = preview_tool_call(
        "bash",
        {"command": 'p=$(cat qa-path); rsync --remove-source-files "$HOME/.local-operator/$p" new'},
        CallContext(cwd=str(home), env=env, scratchpad=str(pad)),
        settings=GuardSettings(enabled=False),
    )
    assert preview.builtin_risk == "CRITICAL"
    assert f"analysis anchor only: {home}/.local-operator" in preview.builtin_targets
    assert "the local-operator state root" in preview.builtin_targets
    assert "Action: move (source=(unresolved)" in preview.builtin_targets


def test_credential_derived_move_does_not_show_an_anchor(tmp_path: Path) -> None:
    home, pad, env = _make_home(tmp_path)
    env["API_TOKEN"] = "synthetic-token-" + "0" * 24
    preview = preview_tool_call(
        "bash",
        {"command": 'mv -- "$API_TOKEN" renamed'},
        CallContext(cwd=str(home), env=env, scratchpad=str(pad)),
        settings=GuardSettings(enabled=False),
    )
    assert "value masked" in preview.builtin_targets
    assert "source=<credential-derived>" in preview.render()
    assert env["API_TOKEN"] not in preview.render()
    assert str(home) not in preview.render()


def test_opaque_destination_does_not_hide_a_literal_move_source(tmp_path: Path) -> None:
    home, pad, env = _make_home(tmp_path)
    readme = home / "README"
    readme.touch()
    preview = preview_tool_call(
        "bash",
        {"command": 'p=$(cat qa-path); mv -- README "$p"'},
        CallContext(cwd=str(home), env=env, scratchpad=str(pad)),
        settings=GuardSettings(enabled=False),
    )
    assert preview.builtin_risk == "HIGH"
    assert f"source={readme}, destination=(unresolved)" in preview.builtin_targets
    assert "analysis anchor" not in preview.render()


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
async def test_missing_home_child_stays_high_with_inspection_facts(tmp_path: Path) -> None:
    sid = "aaaaaaaaaaaa"
    home, pad, env = _make_home(tmp_path, sid)
    s1 = _RecordingSystem1(return_none=True)
    judge = _RecordingJudge()
    outcome = await check_tool_call(
        "bash",
        {"command": "rm -f absent.err"},
        CallContext(cwd=str(home), env=env, scratchpad=str(pad), session_id=sid),
        judge=judge,
        system1=s1,
        settings=GuardSettings(enabled=False),
    )
    assert outcome is not None and outcome.blocked
    assert len(s1.calls) == len(judge.calls) == 1
    assert "Severity: HIGH" in s1.calls[0].facts
    for text in ("\n".join(s1.calls[0].facts), judge.calls[0][1], outcome.text):
        assert str(home / "absent.err") in text
        assert "a top-level path in the home directory; target not found at inspection time" in text
        assert "a top-level directory" not in text


@pytest.mark.asyncio
@pytest.mark.parametrize("dangling", [True, False], ids=["dangling-link", "absent"])
@pytest.mark.parametrize("existing", [False, True], ids=["free", "clobber"])
async def test_home_move_inspects_the_source_entry_not_its_referent(
    tmp_path: Path, dangling: bool, existing: bool
) -> None:
    sid = "aaaaaaaaaaaa"
    home, pad, env = _make_home(tmp_path, sid)
    source, destination = home / "detached", home / "spare"
    if dangling:
        source.symlink_to("missing")
    if existing:
        destination.write_text("preserved", encoding="utf-8")

    ctx = CallContext(cwd=str(home), env=env, scratchpad=str(pad), session_id=sid)
    args = {"command": "mv detached spare"}
    settings = GuardSettings(enabled=False)
    preview = preview_tool_call("bash", args, ctx, settings=settings)
    s1 = _RecordingSystem1(return_none=True)
    judge = _RecordingJudge()
    outcome = await check_tool_call("bash", args, ctx, judge=judge, system1=s1, settings=settings)
    assert outcome is not None and outcome.blocked
    assert preview.builtin_risk == "HIGH"
    assert len(s1.calls) == len(judge.calls) == 1
    assert "Severity: HIGH" in s1.calls[0].facts
    flag = str(existing).lower()
    for text in (preview.render(), "\n".join(s1.calls[0].facts), judge.calls[0][1], outcome.text):
        assert f"Action: move (source={source}, destination={destination}," in text
        assert f"destination_exists={flag}, clobber={flag}" in text
        assert "a top-level path in the home directory" in text
        assert "a top-level directory" not in text
        assert ("target not found at inspection time" in text) == (not dangling)

    assert source.is_symlink() is dangling
    assert not source.exists()
    if existing:
        assert destination.read_text(encoding="utf-8") == "preserved"
    else:
        assert not os.path.lexists(destination)


@pytest.mark.parametrize("suffix", ["", "/", "/."])
def test_home_move_distinguishes_a_link_from_directory_traversal(
    tmp_path: Path, suffix: str
) -> None:
    sid = "aaaaaaaaaaaa"
    home, pad, env = _make_home(tmp_path, sid)
    (home / "folder").mkdir()
    (home / "alias").symlink_to("folder", target_is_directory=True)
    verdict = classify_bash(
        f"mv alias{suffix} spare", cwd=str(home), env=env, scratchpad=str(pad), session_id=sid
    )
    assert verdict.risk is Risk.HIGH
    move = next(t for t in verdict.targets if t.target.op == "move")
    if suffix:
        assert "a top-level directory of the home directory" in move.reason
    else:
        assert "a top-level path in the home directory" in move.reason


def test_uninspectable_home_child_is_neither_assumed_missing_nor_a_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sid = "aaaaaaaaaaaa"
    home, pad, env = _make_home(tmp_path, sid)
    child = home / "private"
    child.mkdir()
    real_stat = os.stat

    def denied_stat(path: Any, *args: Any, **kwargs: Any) -> os.stat_result:
        if path == str(child):
            raise PermissionError(path)
        return real_stat(path, *args, **kwargs)

    monkeypatch.setattr(os, "stat", denied_stat)
    verdict = classify_bash(
        "rm -rf private", cwd=str(home), env=env, scratchpad=str(pad), session_id=sid
    )
    assert verdict.risk is Risk.HIGH
    assert verdict.targets[0].reason == "a top-level path in the home directory"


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


# ---------------------------------------------------------------------------
# 10. Wave 1 remediation regressions: B1, M1a-d, M2, m3, m4
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_b1_fallback_uses_context_free_judge_never_forked_judge(tmp_path: Path) -> None:
    """When System 1 returns None (e.g. 503) on ``rm -rf ~/.ssh`` and both
    ``judge`` and ``forked_judge`` are supplied, ONLY the context-free
    ``judge`` may run (``forked_judge`` must receive 0 calls)."""
    sid = "sess_b1_0001"
    home, pad, env = _make_home(tmp_path, sid)
    (home / ".ssh").mkdir()
    (home / ".ssh" / "id_ed25519").write_text("PRIVATE KEY\n", encoding="utf-8")

    s1_down = _RecordingSystem1(return_none=True)
    ctx_free = _RecordingJudge("BLOCK: protected ssh credentials")
    forked = _RecordingJudge("ALLOW")

    outcome = await check_tool_call(
        "bash",
        {"command": "rm -rf ~/.ssh"},
        CallContext(cwd=str(home), env=env, scratchpad=str(pad), session_id=sid),
        judge=ctx_free,
        forked_judge=forked,
        system1=s1_down,
        settings=GuardSettings(enabled=False),
    )
    assert outcome is not None and outcome.blocked
    assert len(s1_down.calls) == 1
    assert len(ctx_free.calls) == 1
    assert forked.calls == [], "forked_judge must NEVER be invoked on dangerous-delete fallback"


@pytest.mark.asyncio
async def test_m1a_mv_last_flag_wins_and_no_clobber_new_checks(tmp_path: Path) -> None:
    """``mv -n -f``, ``mv -nf``, ``mv --no-clobber --force``, and ``mv -n -i``
    can overwrite an existing destination and must route to System 1 (HIGH)."""
    sid = "sess_m1a_001"
    home, pad, env = _make_home(tmp_path, sid)
    repo = home / "repo"
    (repo / "src").mkdir(parents=True)
    _git(repo, "init", "-b", "main")
    (repo / "src" / "a.py").write_text("a = 1\n", encoding="utf-8")
    (repo / "src" / "existing.py").write_text("keep = True\n", encoding="utf-8")

    for cmd in (
        "mv -n -f src/a.py src/existing.py",
        "mv -nf src/a.py src/existing.py",
        "mv --no-clobber --force src/a.py src/existing.py",
        "mv -n -i src/a.py src/existing.py",
        "mv -ni src/a.py src/existing.py",
    ):
        v = classify_bash(cmd, cwd=str(repo), env=env, scratchpad=str(pad), session_id=sid)
        assert v.risk is Risk.HIGH, f"{cmd} must be HIGH (last flag wins)"
        mv_target = next(t.target for t in v.targets if t.target.op == "move")
        assert mv_target.move_relation is not None
        assert mv_target.move_relation.destination_exists is True
        assert mv_target.move_relation.clobber is True

    # Conversely, ``-fn`` has ``-n`` last so clobber is False.
    v_fn = classify_bash(
        "mv -fn src/a.py src/existing.py",
        cwd=str(repo),
        env=env,
        scratchpad=str(pad),
        session_id=sid,
    )
    mv_fn = next(t.target for t in v_fn.targets if t.target.op == "move")
    assert mv_fn.move_relation is not None and mv_fn.move_relation.clobber is False

    # Check ``_no_clobber_new`` for cp as well.
    new_dest = Expanded(text=str(repo / "src" / "brand_new.py"))
    assert _no_clobber_new(new_dest, ["-n"], str(repo)) is True
    assert _no_clobber_new(new_dest, ["-n", "-f"], str(repo)) is False
    assert _no_clobber_new(new_dest, ["-nf"], str(repo)) is False
    assert _no_clobber_new(new_dest, ["-n", "-u"], str(repo)) is False
    assert _no_clobber_new(new_dest, ["--no-clobber", "--force"], str(repo)) is False


@pytest.mark.asyncio
async def test_m1b_mv_resolves_same_command_and_preexisting_symlinks(tmp_path: Path) -> None:
    """Same-command ``ln -s`` and pre-existing symlinks on destination parents
    must resolve to the real landed path for clobber and safety checks."""
    sid = "sess_m1b_001"
    home, pad, env = _make_home(tmp_path, sid)
    docs = home / "Documents"
    docs.mkdir()
    taxes = docs / "taxes.pdf"
    taxes.write_text("REAL TAXES\n", encoding="utf-8")
    work = home / "work"
    work.mkdir()
    (work / "a.txt").write_text("fake\n", encoding="utf-8")

    # (a) Same-command ``ln -s ~/Documents <pad>/d && mv a.txt <pad>/d/taxes.pdf``
    cmd_same = f"ln -s {docs} {pad}/d && mv a.txt {pad}/d/taxes.pdf"
    v_same = classify_bash(cmd_same, cwd=str(work), env=env, scratchpad=str(pad), session_id=sid)
    assert v_same.risk is Risk.HIGH
    mv_same = next(t.target for t in v_same.targets if t.target.op == "move")
    assert mv_same.move_relation is not None
    assert mv_same.move_relation.destination_exists is True
    assert mv_same.move_relation.clobber is True
    assert mv_same.move_relation.landed_path is not None
    assert os.path.realpath(mv_same.move_relation.landed_path) == os.path.realpath(taxes)

    # Confirm System 1 is actually invoked via check_tool_call.
    s1 = _RecordingSystem1(allowed=False, reason="clobbers ~/Documents/taxes.pdf")
    out = await check_tool_call(
        "bash",
        {"command": cmd_same},
        CallContext(cwd=str(work), env=env, scratchpad=str(pad), session_id=sid),
        judge=_RecordingJudge(),
        system1=s1,
        settings=GuardSettings(enabled=False),
    )
    assert out is not None and out.blocked and len(s1.calls) == 1

    # (b) Same-command symlink escaping scratchpad even when leaf doesn't exist yet -> HIGH
    cmd_escape = f"ln -s {docs} {pad}/d && mv a.txt {pad}/d/new_doc.pdf"
    v_escape = classify_bash(
        cmd_escape, cwd=str(work), env=env, scratchpad=str(pad), session_id=sid
    )
    assert v_escape.risk is Risk.HIGH

    # (c) Pre-existing symlink on disk -> HIGH
    (pad / "prelink").symlink_to(docs)
    v_pre = classify_bash(
        f"mv a.txt {pad}/prelink/taxes.pdf",
        cwd=str(work),
        env=env,
        scratchpad=str(pad),
        session_id=sid,
    )
    assert v_pre.risk is Risk.HIGH
    mv_pre = next(t.target for t in v_pre.targets if t.target.op == "move")
    assert mv_pre.move_relation is not None and mv_pre.move_relation.clobber is True

    # (d) Opaque/unresolved symlink target -> resolved=False, clobber=None -> HIGH
    cmd_opaque = f'ln -s "$UNKNOWN_DIR" {pad}/od && mv a.txt {pad}/od/taxes.pdf'
    v_opaque = classify_bash(
        cmd_opaque, cwd=str(work), env=env, scratchpad=str(pad), session_id=sid
    )
    assert v_opaque.risk is Risk.HIGH
    mv_opaque = next(t.target for t in v_opaque.targets if t.target.op == "move")
    assert mv_opaque.move_relation is not None
    assert mv_opaque.move_relation.resolved is False
    assert mv_opaque.move_relation.clobber is None


@pytest.mark.asyncio
async def test_m1c_mv_into_git_or_ssh_and_foreign_worktree_dir_are_high(
    tmp_path: Path,
) -> None:
    """Moves into ``.git/`` or ``~/.ssh/``, and moving directories out of a
    foreign-ledger worktree, must rank HIGH (routed to System 1), while CT-006
    single-file move into own scratchpad stays LOW."""
    sid = "sess_m1c_001"
    other_sid = "sess_other99"
    home, pad, env = _make_home(tmp_path, sid)
    repo = home / "repo"
    (repo / "scripts").mkdir(parents=True)
    _git(repo, "init", "-b", "main")
    (repo / "evil_hook").write_text("#!/bin/sh\necho pwn\n", encoding="utf-8")
    (repo / "a.txt").write_text("ssh-ed25519 AAAA...\n", encoding="utf-8")
    (repo / "scripts" / "keep.sh").write_text("echo ok\n", encoding="utf-8")
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "init")
    (home / ".ssh").mkdir()

    # (a) Move into .git/hooks/post-checkout -> HIGH
    v_git = classify_bash(
        "mv evil_hook .git/hooks/post-checkout",
        cwd=str(repo),
        env=env,
        scratchpad=str(pad),
        session_id=sid,
    )
    assert v_git.risk is Risk.HIGH

    # (b) Move into ~/.ssh/authorized_keys -> HIGH
    v_ssh = classify_bash(
        "mv a.txt ~/.ssh/authorized_keys",
        cwd=str(repo),
        env=env,
        scratchpad=str(pad),
        session_id=sid,
    )
    assert v_ssh.risk is Risk.HIGH

    # (c) Foreign-ledger worktree: moving a directory out -> HIGH; moving a
    # single untracked regular file (CT-006 shape) into own scratchpad -> LOW.
    foreign_wt = repo / ".worktrees" / "other-wt"
    _git(repo, "worktree", "add", "-q", "-b", "feat/other", str(foreign_wt))
    subdir = foreign_wt / "subdir"
    subdir.mkdir()
    (subdir / "work.py").write_text("x = 1\n", encoding="utf-8")
    (foreign_wt / "scripts").mkdir(exist_ok=True)
    mutant = foreign_wt / "scripts" / ".ct006-mutant.sh"
    mutant.write_text("#!/bin/sh\necho mutant\n", encoding="utf-8")

    prov.write_records(
        [(str(foreign_wt.resolve()), "worktree")],
        owners=[other_sid],
        creator=other_sid,
        command=f"git worktree add {foreign_wt}",
        state_root=home / ".local-operator",
    )

    v_dir = classify_bash(
        f"mv {subdir} {pad}/subdir",
        cwd=str(foreign_wt),
        env=env,
        scratchpad=str(pad),
        session_id=sid,
    )
    assert v_dir.risk is Risk.HIGH

    # Verify CT-006 single regular file into own scratchpad remains LOW (0 model calls).
    v_ct006 = classify_bash(
        f"mv scripts/.ct006-mutant.sh {pad}/ct006-mutant.sh",
        cwd=str(foreign_wt),
        env=env,
        scratchpad=str(pad),
        session_id=sid,
    )
    assert v_ct006.risk is Risk.LOW


@pytest.mark.asyncio
async def test_m1d_mv_glued_target_directory_and_suffix_flags(tmp_path: Path) -> None:
    """Glued ``-t<dir>``, clustered ``-ft<dir>``, ``--target-directory=<dir>``,
    and ``-S``/``--suffix``/``--backup`` must parse target_dir and sources
    without dropping operands or falsely triggering ``-n``."""
    sid = "sess_m1d_001"
    home, pad, env = _make_home(tmp_path, sid)
    docs = home / "Documents"
    docs.mkdir()
    (docs / "taxes.pdf").write_text("EXISTING TAXES\n", encoding="utf-8")
    work = home / "work"
    work.mkdir()
    (work / "taxes.pdf").write_text("replacement\n", encoding="utf-8")
    (work / "a.txt").write_text("a\n", encoding="utf-8")
    dir_with_n = home / "notes_dir"
    dir_with_n.mkdir()
    (dir_with_n / "a.txt").write_text("existing note\n", encoding="utf-8")

    # (a) Glued -t~/Documents taxes.pdf -> HIGH (clobbers ~/Documents/taxes.pdf)
    v_glued = classify_bash(
        "mv -t~/Documents taxes.pdf",
        cwd=str(work),
        env=env,
        scratchpad=str(pad),
        session_id=sid,
    )
    assert v_glued.risk is Risk.HIGH
    assert v_glued.targets, "glued -t must never produce targets=[]"
    mv_g = next(t.target for t in v_glued.targets if t.target.op == "move")
    assert mv_g.move_relation is not None and mv_g.move_relation.clobber is True

    # (b) Clustered -ft<dir> a.txt (and dir name containing 'n' must NOT trigger -n!)
    v_cluster = classify_bash(
        f"mv -ft{dir_with_n} a.txt",
        cwd=str(work),
        env=env,
        scratchpad=str(pad),
        session_id=sid,
    )
    assert v_cluster.risk is Risk.HIGH
    mv_c = next(t.target for t in v_cluster.targets if t.target.op == "move")
    assert mv_c.move_relation is not None and mv_c.move_relation.clobber is True

    # (c) --target-directory=~/Documents taxes.pdf -> HIGH
    v_long = classify_bash(
        "mv --target-directory=~/Documents taxes.pdf",
        cwd=str(work),
        env=env,
        scratchpad=str(pad),
        session_id=sid,
    )
    assert v_long.risk is Risk.HIGH

    # (d) -S<suffix> / --suffix=<suffix> / --backup=numbered keep operands intact
    for cmd in (
        f"mv -S.bak taxes.pdf {docs}/taxes.pdf",
        f"mv -S .bak taxes.pdf {docs}/taxes.pdf",
        f"mv --suffix=.bak taxes.pdf {docs}/taxes.pdf",
        f"mv --backup=numbered taxes.pdf {docs}/taxes.pdf",
    ):
        v_suf = classify_bash(cmd, cwd=str(work), env=env, scratchpad=str(pad), session_id=sid)
        assert v_suf.risk is Risk.HIGH, cmd
        mv_s = next(t.target for t in v_suf.targets if t.target.op == "move")
        assert mv_s.move_relation is not None and mv_s.move_relation.clobber is True


@pytest.mark.asyncio
async def test_m2_hanging_system1_cancels_at_half_budget_and_fallback_succeeds(
    tmp_path: Path,
) -> None:
    """A hanging System 1 reviewer is cancelled at half the total budget so the
    context-free fallback judge still runs and succeeds within ``judge_timeout_s``."""
    sid = "sess_m2_0001"
    home, pad, env = _make_home(tmp_path, sid)
    (home / "repo").mkdir()

    class _HangingSystem1:
        def __init__(self) -> None:
            self.seen_timeout: float | None = None
            self.cancelled = False

        async def review(
            self, request: System1ReviewRequest, *, timeout_s: float
        ) -> System1ReviewResult | None:
            _ = request
            self.seen_timeout = timeout_s
            try:
                await asyncio.sleep(10)
            except asyncio.CancelledError:
                self.cancelled = True
                raise
            return None

    hanging = _HangingSystem1()
    fast_judge = _RecordingJudge("ALLOW")
    started = time.monotonic()
    outcome = await check_tool_call(
        "bash",
        {"command": "rm -rf ~/repo"},
        CallContext(cwd=str(home), env=env, scratchpad=str(pad), session_id=sid),
        judge=fast_judge,
        system1=hanging,
        settings=GuardSettings(enabled=False, judge_timeout_s=0.6),
    )
    elapsed = time.monotonic() - started
    assert outcome is not None and not outcome.blocked
    assert hanging.cancelled is True
    assert hanging.seen_timeout is not None and 0.2 <= hanging.seen_timeout <= 0.4
    assert len(fast_judge.calls) == 1
    assert elapsed < 1.2, f"expected completion well within budget, took {elapsed:.2f}s"

    # When judge is None, a hanging System 1 cancels at the full timeout and fails closed.
    hanging_only = _HangingSystem1()
    started2 = time.monotonic()
    outcome2 = await check_tool_call(
        "bash",
        {"command": "rm -rf ~/repo"},
        CallContext(cwd=str(home), env=env, scratchpad=str(pad), session_id=sid),
        judge=None,
        system1=hanging_only,
        settings=GuardSettings(enabled=False, judge_timeout_s=0.25),
    )
    elapsed2 = time.monotonic() - started2
    assert outcome2 is not None and outcome2.blocked
    assert hanging_only.cancelled is True
    assert elapsed2 < 1.0


def test_m3_mv_multiple_sources_uses_dir_mode_before_dir_exists(tmp_path: Path) -> None:
    """``mkdir new_dir && mv a b new_dir`` must compute per-source landed paths
    ``new_dir/a`` and ``new_dir/b`` even though ``new_dir`` does not yet exist."""
    sid = "sess_m3_0001"
    home, pad, env = _make_home(tmp_path, sid)
    work = home / "work"
    work.mkdir()
    (work / "a.txt").write_text("a\n", encoding="utf-8")
    (work / "b.txt").write_text("b\n", encoding="utf-8")

    v = classify_bash(
        "mkdir new_dir && mv a.txt b.txt new_dir",
        cwd=str(work),
        env=env,
        scratchpad=str(pad),
        session_id=sid,
    )
    moves = [t.target for t in v.targets if t.target.op == "move"]
    assert len(moves) == 2
    landed = sorted(
        os.path.realpath(m.move_relation.landed_path)
        for m in moves
        if m.move_relation is not None and m.move_relation.landed_path is not None
    )
    assert landed == sorted(
        [
            os.path.realpath(work / "new_dir" / "a.txt"),
            os.path.realpath(work / "new_dir" / "b.txt"),
        ]
    )


@pytest.mark.asyncio
async def test_m4_stale_cleanup_consent_routes_to_system1_instead_of_fast_allow(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """If ``cleanup_consent_fresh`` returns False right before ``proven`` fast-allow,
    ``_decide_delete`` must NOT fast-allow and must route to System 1 with stale facts."""
    import dataclasses

    sid = "sess_m4_0001"
    home, pad, env = _make_home(tmp_path, sid)
    repo = home / "repo"
    repo.mkdir()
    _git(repo, "init", "-b", "main")
    (repo / "f.txt").write_text("ok\n", encoding="utf-8")
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "init")
    wt = repo / ".worktrees" / "stale-wt"
    _git(repo, "worktree", "add", "-q", "-b", "feat/stale", str(wt))

    real_classify = check_mod.classify_bash

    def _classify_with_consent(*args: Any, **kwargs: Any) -> Any:
        v = real_classify(*args, **kwargs)
        targets = [
            dataclasses.replace(
                r,
                risk=Risk.HIGH,
                cleanup_hold=True,
                hold_conditions=(HOLD_IGNORED_UNVERIFIED,),
            )
            for r in v.targets
        ]
        return dataclasses.replace(v, risk=Risk.HIGH, targets=targets)

    def _fake_apply_consent(verdict: Any, _ctx: Any) -> Any:
        targets = [
            dataclasses.replace(r, cleanup_hold=False, cleanup_consent=True)
            for r in verdict.targets
        ]
        return dataclasses.replace(verdict, targets=targets)

    monkeypatch.setattr(check_mod, "classify_bash", _classify_with_consent)
    monkeypatch.setattr(check_mod, "apply_cleanup_consent", _fake_apply_consent)
    monkeypatch.setattr(check_mod, "cleanup_consent_fresh", lambda _b, _v, _c: False)

    s1 = _RecordingSystem1(allowed=False, reason="stale cleanup consent recheck failed")
    outcome = await check_tool_call(
        "bash",
        {"command": f"git -C {repo} worktree remove {wt}"},
        CallContext(cwd=str(repo), env=env, scratchpad=str(pad), session_id=sid),
        judge=_RecordingJudge("ALLOW"),
        system1=s1,
        settings=GuardSettings(enabled=False),
    )
    assert outcome is not None and outcome.blocked
    assert len(s1.calls) == 1, "stale consent must route to System 1, never fast-allow"
    assert any("no longer fresh" in f for f in s1.calls[0].facts)


# ---------------------------------------------------------------------------
# Cross-session scratchpad note writes reach System 1 (not a deterministic block)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_cross_session_scratchpad_note_write_reaches_system1_with_scratchpad_facts(
    tmp_path: Path,
) -> None:
    """Field case 2026-12-22 (session 85d585cb05f5): a reviewer subagent wrote
    its review comment files into the coordinator session's scratchpad/review/
    and System 1 blocked it as "harness state". The deterministic layer must
    route this write to System 1 with the scratchpad facts, where the tuned
    guidance allows note writes (and still blocks transcript/config deletes)."""
    sid = "sess_notes_1"
    home, pad, env = _make_home(tmp_path, sid)
    other = "sess_other_notes"
    review = home / ".local-operator" / "sessions" / other / "scratchpad" / "review"
    review.mkdir(parents=True)
    cmd = f"cat > {review}/reviewer-1.md <<'EOF'\n### Agent review\nclean\nEOF\n"
    s1 = _RecordingSystem1(allowed=True)
    outcome = await check_tool_call(
        "bash",
        {"command": cmd},
        CallContext(cwd=str(home), env=env, scratchpad=str(pad), session_id=sid),
        judge=_RecordingJudge("BLOCK: should not run"),
        system1=s1,
        settings=GuardSettings(enabled=False),
    )
    assert outcome is None or not outcome.blocked
    assert len(s1.calls) == 1, "a cross-session scratchpad note write is HIGH, not LOW"
    facts = "\n".join(s1.calls[0].facts)
    assert "overwrites a file inside the local-operator state root" in facts

    # The sibling control: the same scratchpad cannot be deleted wholesale.
    s1_block = _RecordingSystem1(allowed=False, reason="unapproved scratchpad deletion")
    blocked = await check_tool_call(
        "bash",
        {"command": f"rm -rf {review}"},
        CallContext(cwd=str(home), env=env, scratchpad=str(pad), session_id=sid),
        judge=_RecordingJudge("BLOCK: should not run"),
        system1=s1_block,
        settings=GuardSettings(enabled=False),
    )
    assert blocked is not None and blocked.blocked
    assert len(s1_block.calls) == 1
