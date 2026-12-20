"""The context-free fallback judge's ALLOW contract on a HIGH dangerous delete.

With System 1 unavailable, the fallback judge makes the final call (#5464
removed the post-judge ``DeleteCase.verify`` citation veto). Two consequences,
pinned end to end through ``check_tool_call``:

* a hedged/conditional ALLOW ("ALLOW only if the operator confirms") is no
  verdict: it is re-asked once, and a second hedged answer fails closed;
* a citation after ALLOW is decoration, never verified: ``ALLOW evidence=e9``
  names an evidence id no brief ever listed and still allows. Zero false
  positives on legitimate work outranks policing the judge's footnotes.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from local_operator.guardrails.check import (
    DANGEROUS_DELETE_RULE,
    CallContext,
    GuardSettings,
    check_tool_call,
)
from local_operator.guardrails.classify import Risk, classify_bash

_SID = "sess_hedge001"
_COMMAND = "rm -rf ~/repo"


class _Judge:
    """A stub context-free judge that gives the same answer every time."""

    def __init__(self, answer: str) -> None:
        self.answer = answer
        self.calls: list[tuple[str, str]] = []

    async def __call__(self, system: str, prompt: str) -> str:
        self.calls.append((system, prompt))
        return self.answer


@pytest.fixture
def ctx(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> CallContext:
    home = tmp_path / "home"
    state = home / ".local-operator"
    pad = state / "sessions" / _SID / "scratchpad"
    pad.mkdir(parents=True)
    (home / "repo").mkdir()
    (home / "repo" / "notes.txt").write_text("user data\n", encoding="utf-8")
    env = {
        "HOME": str(home),
        "LOCAL_OPERATOR_CONFIG_DIR": str(state),
        "LOCAL_OPERATOR_SCRATCHPAD": str(pad),
    }
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    return CallContext(cwd=str(home), env=env, scratchpad=str(pad), session_id=_SID)


def _assert_high(ctx: CallContext) -> None:
    verdict = classify_bash(
        _COMMAND, cwd=ctx.cwd, env=ctx.env, scratchpad=ctx.scratchpad, session_id=_SID
    )
    assert verdict.risk is Risk.HIGH


@pytest.mark.asyncio
async def test_hedged_allow_twice_blocks_a_high_delete(ctx: CallContext) -> None:
    _assert_high(ctx)
    judge = _Judge("ALLOW only if the operator confirms")
    outcome = await check_tool_call(
        "bash",
        {"command": _COMMAND},
        ctx,
        judge=judge,
        system1=None,
        settings=GuardSettings(),
    )
    assert outcome is not None and outcome.blocked
    assert outcome.rule == DANGEROUS_DELETE_RULE
    # The one retry ran, and its second hedge failed closed as no verdict.
    assert len(judge.calls) == 2


@pytest.mark.asyncio
async def test_unverified_citation_allow_is_final(ctx: CallContext) -> None:
    # ``e9`` is cited by no brief: deliberately NOT a veto (see module doc).
    _assert_high(ctx)
    judge = _Judge("ALLOW evidence=e9")
    outcome = await check_tool_call(
        "bash",
        {"command": _COMMAND},
        ctx,
        judge=judge,
        system1=None,
        settings=GuardSettings(),
    )
    assert outcome is None or not outcome.blocked
    assert len(judge.calls) == 1
