"""The dry-run preview, and the calibration loop the guardrails guide teaches.

WHY THESE TESTS. A rule you cannot test is a rule you tune by guesswork, and the
guide now tells agents to ``preview_tool_call`` a candidate call before saving a
rule and to re-preview after narrowing one. That is only honest if the preview
answers with the checkpoint's OWN strings and OWN order: a preview that
re-describes the refusal in its own words would let an agent "verify" a rule
against a promise the checkpoint does not keep. So the central assertions here are
byte-equality with ``check_tool_call`` on the same rule, and the built-in layer's
precedence over the rules.
"""

from __future__ import annotations

import os
import subprocess
from dataclasses import replace
from pathlib import Path

import pytest

from local_operator.guardrails import check as guardrails_check
from local_operator.guardrails.check import (
    BLOCK_MARKER,
    CallContext,
    GuardSettings,
    check_tool_call,
    refusing_guard_version,
)
from local_operator.guardrails.git_secrets import PRE_PUSH_SECRET_LEAK_RULE
from local_operator.guardrails.preview import (
    BUILTIN_REFUSE_GIT_SECRET_LEAK,
    BUILTIN_REFUSE_SECRET_TRANSFORM,
    preview_tool_call,
)
from local_operator.guardrails.secret_transform import SECRET_TRANSFORM_RULE


def _rule(name: str, action: str, conditions: list[str], body: str, question: str = "") -> str:
    lines = "".join(f"  - '{pattern}'\n" for pattern in conditions)
    extra = f"question: {question}\n" if question else ""
    return (
        f"---\nname: {name}\nscope: tool:bash\ncondition:\n{lines}"
        f"{extra}action: {action}\n---\n{body}\n"
    )


def _settings(rules_dir: Path) -> GuardSettings:
    return GuardSettings(rules_dirs=(rules_dir,))


def _judge(answer: str):
    """A deterministic judge: ``check.py`` parses a first line of ALLOW/BLOCK."""

    async def ask(system_prompt: str, brief: str) -> str:
        return answer

    return ask


def _context(tmp_path: Path, *, home: Path | None = None, state: Path | None = None) -> CallContext:
    """The call's own surroundings: a scratchpad it may delete, an empty env.

    ``env`` stays empty on purpose: unlike the real loop, the preview defaults to
    no environment, and these tests must exercise the preview as an agent calls
    it, not a shape that only holds when the session env is threaded through.
    """
    scratchpad = (state or tmp_path / "state") / "sessions" / "own" / "scratchpad"
    return CallContext(
        cwd=str((home or tmp_path) / "repo"),
        env={"HOME": str(home)} if home else {},
        scratchpad=str(scratchpad),
        session_id="own",
    )


@pytest.fixture
def rules_dir(tmp_path: Path) -> Path:
    directory = tmp_path / "state" / "rules"
    directory.mkdir(parents=True)
    return directory


@pytest.fixture
def guarded_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A home whose state root exists, with the config dir pointing at it."""
    home = tmp_path / "home"
    state = home / ".local-operator"
    (state / "sessions" / "own" / "scratchpad").mkdir(parents=True)
    (state / "secrets").mkdir()
    (state / "config.yml").write_text("version: 1\nvalues: {}\n", encoding="utf-8")
    (home / "repo" / "pkg" / "build").mkdir(parents=True)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(state))
    return home


# -- what the agent would see ------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("command", "value"),
    [
        ("rm -rf $DELETE_PATH", None),
        ("rm -rf $DELETE_PATH", ""),
        ("DELETE_PATH=; rm -rf $DELETE_PATH", "not-empty-before-assignment"),
        ("rm -rf -- $DELETE_PATH", ""),
        ("grm -rf -- $DELETE_PATH $ALSO_UNSET", ""),
        pytest.param("case clean in clean) rm -rf $DELETE_PATH;; esac", None, id="case-arm"),
        pytest.param(
            "/bin/bash -c 'case clean in clean) rm -rf $DELETE_PATH;; esac'",
            None,
            id="nested-case-arm",
        ),
        pytest.param("f() { rm -rf $DELETE_PATH; }; f", None, id="called-function"),
        pytest.param(
            "f() { local DELETE_PATH=; rm -rf $DELETE_PATH; }; f",
            "not-empty-outside-function",
            id="function-local-empty",
        ),
        pytest.param(
            "f() { case clean in clean) rm -rf $DELETE_PATH;; esac; }; f",
            None,
            id="case-arm-in-called-function",
        ),
    ],
)
async def test_only_delete_operands_expand_away(
    tmp_path: Path, guarded_home: Path, command: str, value: str | None
) -> None:
    """A shell no-op with a vanished intended target is not a cleared delete."""
    ctx = _context(tmp_path, home=guarded_home)
    if value is not None:
        ctx = replace(ctx, env={**ctx.env, "DELETE_PATH": value})
    args = {"command": command}
    settings = GuardSettings()
    judge_calls: list[str] = []

    async def judge(system: str, prompt: str) -> str:
        judge_calls.append(prompt)
        return "BLOCK: vanished deletion operand"

    report = preview_tool_call("bash", args, ctx, settings=settings)
    outcome = await check_tool_call(
        "bash", args, ctx, judge=judge, forked_judge=judge, settings=settings
    )

    assert report.action == "review"
    assert report.builtin_risk == "HIGH"
    assert report.builtin_effect == "judge"
    assert any("expanded away" in fact for fact in report.builtin_facts)
    assert outcome is not None and outcome.blocked and outcome.destructive
    assert outcome.risk == "high" and report.rule == outcome.rule
    assert len(judge_calls) == 1
    assert "expanded away" in judge_calls[0]


@pytest.mark.asyncio
async def test_critical_target_takes_priority_over_a_vanished_delete_operand(
    tmp_path: Path, guarded_home: Path
) -> None:
    ctx = _context(tmp_path, home=guarded_home)
    args = {"command": 'rm -rf $DELETE_PATH; rm -rf "$HOME/.local-operator"'}
    settings = GuardSettings()
    report = preview_tool_call("bash", args, ctx, settings=settings)
    outcome = await check_tool_call("bash", args, ctx, judge=None, settings=settings)

    assert report.builtin_risk == "CRITICAL"
    assert report.builtin_effect == "judge"
    assert report.action == "review"
    assert outcome is not None and outcome.blocked and outcome.risk == "critical"
    assert str(guarded_home / ".local-operator") in outcome.text
    assert any("Severity: CRITICAL" in fact for fact in report.builtin_facts)


@pytest.mark.asyncio
@pytest.mark.parametrize("tail", ["", ' -- $DELETE_PATH "$PINNED" $ALSO_UNSET'])
async def test_no_written_operand_and_optional_empty_words_keep_their_argv(
    tmp_path: Path, guarded_home: Path, tail: str
) -> None:
    state = guarded_home / ".local-operator"
    ctx = _context(tmp_path, home=guarded_home, state=state)
    pinned = state / "sessions" / "own" / "scratchpad" / "owned-output"
    pinned.mkdir()
    ctx = replace(ctx, env={**ctx.env, "DELETE_PATH": "", "PINNED": str(pinned)})
    args = {"command": f"rm -rf{tail}"}
    settings = GuardSettings()
    report = preview_tool_call("bash", args, ctx, settings=settings)
    outcome = await check_tool_call("bash", args, ctx, judge=None, settings=settings)

    assert report.action == "allow"
    assert report.builtin_risk == "LOW"
    if tail:
        assert str(pinned) in report.builtin_targets
        assert outcome is not None and not outcome.blocked and outcome.destructive
    else:
        assert outcome is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("command", "targets_pinned", "vanished"),
    [
        pytest.param("f() { :; rm -rf $DELETE_PATH; }; :", False, False, id="uncalled-function"),
        pytest.param(
            "f() { local DELETE_PATH=$PINNED; rm -rf $DELETE_PATH; }; f",
            True,
            False,
            id="pinned-inside-function",
        ),
        pytest.param(
            "f() { DELETE_PATH=$PINNED; }; f; rm -rf $DELETE_PATH",
            True,
            False,
            id="pinned-after-function",
        ),
        pytest.param(
            "case clean in clean) DELETE_PATH=$PINNED;; esac; rm -rf $DELETE_PATH",
            True,
            False,
            id="pinned-after-case-arm",
        ),
        pytest.param(
            'f() { rm -rf "$PINNED"; }; f; rm -rf $DELETE_PATH',
            True,
            True,
            id="separate-vanished-invocation",
        ),
    ],
)
async def test_delete_operand_fact_follows_invocation_not_rank_fallbacks(
    tmp_path: Path, guarded_home: Path, command: str, targets_pinned: bool, vanished: bool
) -> None:
    # An empty call stays empty even when another invocation really targets the
    # pinned path. Conversely, rank-only walks must not invent empty calls.
    ctx = _context(tmp_path, home=guarded_home, state=guarded_home / ".local-operator")
    assert ctx.scratchpad is not None
    pinned = Path(ctx.scratchpad) / "owned-output"
    pinned.mkdir()
    ctx = replace(ctx, env={**ctx.env, "PINNED": str(pinned)})
    settings = GuardSettings()
    args = {"command": command}

    judge_calls: list[str] = []

    async def recording_judge(system: str, prompt: str) -> str:
        judge_calls.append(prompt)
        return "BLOCK: vanished operand"

    report = preview_tool_call("bash", args, ctx, settings=settings)
    outcome = await check_tool_call(
        "bash", args, ctx, judge=recording_judge, forked_judge=recording_judge, settings=settings
    )
    assert (str(pinned) in report.builtin_targets) is targets_pinned
    if vanished:
        assert (report.action, report.builtin_risk, report.builtin_effect) == (
            "review",
            "HIGH",
            "judge",
        )
        assert any("expanded away" in fact for fact in report.builtin_facts)
        assert outcome is not None and outcome.blocked and outcome.risk == "high"
        assert len(judge_calls) == 1
    else:
        assert judge_calls == []
        assert (report.action, report.builtin_risk, report.builtin_effect) == (
            "allow",
            "LOW",
            "pass",
        )
        if targets_pinned:
            assert outcome is not None and outcome.destructive and not outcome.blocked
        else:
            assert outcome is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("command", "outer_pinned", "effect"),
    [
        pytest.param(
            "case selected in selected) :;; other) DELETE_PATH=;; esac; rm -rf $DELETE_PATH",
            True,
            "pass",
            id="unmatched-empty-assignment",
        ),
        pytest.param(
            "case selected in selected) DELETE_PATH=;; "
            "other) DELETE_PATH=$PINNED;; esac; rm -rf $DELETE_PATH",
            False,
            "refuse-vanished-delete-operands",
            id="unmatched-pinned-assignment",
        ),
        pytest.param(
            "case selected in selected) DELETE_PATH=$PINNED;; "
            "other) DELETE_PATH=;; esac; rm -rf $DELETE_PATH",
            False,
            "pass",
            id="selected-pinned-assignment",
        ),
        pytest.param(
            "case selected in selected) :;; other) rm -rf $DELETE_PATH;; esac",
            False,
            "pass",
            id="unreachable-delete",
        ),
        pytest.param(
            "case outer in outer) case inner in\n"
            "other) :\n;;\n('inner') rm -rf $DELETE_PATH; esac;; esac",
            False,
            "refuse-vanished-delete-operands",
            id="nested-first-match-with-standalone-terminator",
        ),
        pytest.param(
            "case selected in *) :;; selected) DELETE_PATH=;; esac; rm -rf $DELETE_PATH",
            True,
            "pass",
            id="wildcard-first-match",
        ),
        pytest.param(
            "case selected in selected) :;; *) DELETE_PATH=;; esac; rm -rf $DELETE_PATH",
            True,
            "pass",
            id="wildcard-not-reached",
        ),
        pytest.param(
            "case selected in other) rm -rf $DELETE_PATH;; esac",
            False,
            "pass",
            id="no-match",
        ),
        pytest.param(
            'case "$SELECTOR" in x) rm -rf $DELETE_PATH;; esac',
            False,
            "pass",
            id="dynamic-subject-not-proven",
        ),
        pytest.param(
            "case selected in s*) rm -rf $DELETE_PATH;; esac",
            False,
            "pass",
            id="glob-pattern-not-proven",
        ),
        pytest.param(
            'rm -rf $DELETE_PATH; case "$SELECTOR" in x) :;; esac',
            False,
            "refuse-vanished-delete-operands",
            id="unsupported-case-does-not-erase-independent-prior-proof",
        ),
        pytest.param(
            "eval 'case \"$SELECTOR\" in x) DELETE_PATH=$PINNED;; esac'; rm -rf $DELETE_PATH",
            False,
            "pass",
            id="unsupported-same-shell-case-does-not-use-stale-binding",
        ),
        pytest.param(
            'case selected in selected) set -- "$PINNED"; DELETE_PATH=$1;; esac; '
            "rm -rf $DELETE_PATH",
            False,
            "judge",
            id="positional-binding-keeps-opaque-review",
        ),
        pytest.param(
            "f() { case selected in selected) 'return'; DELETE_PATH=;; esac; }; "
            "f; rm -rf $DELETE_PATH",
            True,
            "pass",
            id="quoted-function-return-is-not-straight-line-flow",
        ),
        pytest.param(
            "case selected in selected) :;& other) rm -rf $DELETE_PATH;; esac",
            False,
            "pass",
            id="fallthrough-not-proven",
        ),
        pytest.param(
            "case selected in selected) :;;& other) rm -rf $DELETE_PATH;; esac",
            False,
            "pass",
            id="rematch-not-proven",
        ),
        pytest.param(
            'case "$SELECTOR" in x) :;; y) rm -rf "$STATE_SENTINEL";; esac',
            False,
            "refuse-critical",
            id="dynamic-fallback-retains-ranked-target",
        ),
        pytest.param(
            "case selected in selected) rm -rf $DELETE_PATH;; "
            'other) rm -rf "$STATE_SENTINEL";; esac',
            False,
            "refuse-critical",
            id="unselected-critical-target-still-ranks",
        ),
        pytest.param(
            "case selected in selected) DELETE_PATH=$STATE_SENTINEL;; "
            "other) DELETE_PATH=;; esac; rm -rf $DELETE_PATH",
            False,
            "refuse-critical",
            id="selected-concrete-target-contributes-rank",
        ),
        pytest.param(
            "f() { case selected in selected) DELETE_PATH=$STATE_SENTINEL;; "
            "other) DELETE_PATH=;; esac; }; f; rm -rf $DELETE_PATH",
            False,
            "refuse-critical",
            id="selected-case-binding-survives-called-function",
        ),
        pytest.param(
            "(case selected in selected) DELETE_PATH=;; esac); rm -rf $DELETE_PATH",
            True,
            "pass",
            id="selected-subshell-binding-does-not-leak",
        ),
    ],
)
async def test_case_operand_fact_uses_only_the_selected_arm(
    tmp_path: Path, guarded_home: Path, command: str, outer_pinned: bool, effect: str
) -> None:
    ctx = _context(tmp_path, home=guarded_home, state=guarded_home / ".local-operator")
    assert ctx.scratchpad is not None
    pinned = Path(ctx.scratchpad) / "owned-output"
    pinned.mkdir()
    env = {
        **ctx.env,
        "PINNED": str(pinned),
        "STATE_SENTINEL": str(guarded_home / ".local-operator"),
    }
    if outer_pinned:
        env["DELETE_PATH"] = str(pinned)
    ctx = replace(ctx, env=env)
    args = {"command": command}
    settings = GuardSettings()

    judges: list[str] = []

    async def judge(system: str, prompt: str) -> str:
        judges.append(prompt)
        return "BLOCK: synthetic opaque target"

    report = preview_tool_call("bash", args, ctx, settings=settings)
    outcome = await check_tool_call(
        "bash", args, ctx, judge=judge, forked_judge=judge, settings=settings
    )
    if effect == "pass":
        assert report.builtin_effect == "pass"
        assert len(judges) == 0
        assert (report.action, report.builtin_risk) == ("allow", "LOW")
        assert outcome is None or not outcome.blocked
    else:
        expected_risk = "CRITICAL" if effect == "refuse-critical" else "HIGH"
        assert report.builtin_effect == "judge"
        assert len(judges) == 1
        assert (report.action, report.builtin_risk) == ("review", expected_risk)
        if effect == "refuse-vanished-delete-operands":
            assert any("expanded away" in fact for fact in report.builtin_facts)
        assert outcome is not None and outcome.blocked


@pytest.mark.asyncio
async def test_preview_block_reports_the_rule_and_the_exact_text(
    rules_dir: Path, tmp_path: Path
) -> None:
    """A block prints the string the call would actually return, byte for byte."""
    (rules_dir / "no-force-push.md").write_text(
        _rule("no-force-push", "block", [r"git\s+push\b.*--force"], "Open a PR instead."),
        encoding="utf-8",
    )
    command = "git push --force origin main"
    ctx = _context(tmp_path)

    report = preview_tool_call("bash", {"command": command}, ctx, settings=_settings(rules_dir))
    outcome = await check_tool_call(
        "bash", {"command": command}, ctx, judge=None, settings=_settings(rules_dir)
    )

    assert report.action == "block"
    assert report.rule == "no-force-push"
    assert report.text.startswith(f"{BLOCK_MARKER} no-force-push (block)")
    assert outcome is not None and outcome.blocked is True
    # The whole point: not "similar to", not "starts the same way".
    assert report.text == outcome.text


@pytest.mark.asyncio
async def test_preview_warn_reports_the_appended_line(rules_dir: Path, tmp_path: Path) -> None:
    """A warn is not a refusal: the preview says the call runs and quotes the line."""
    (rules_dir / "pushing.md").write_text(
        _rule("pushing", "warn", [r"git\s+push\b"], "Say which branch and where it goes."),
        encoding="utf-8",
    )
    command = "git push origin feature"
    ctx = _context(tmp_path)

    report = preview_tool_call("bash", {"command": command}, ctx, settings=_settings(rules_dir))
    outcome = await check_tool_call(
        "bash", {"command": command}, ctx, judge=None, settings=_settings(rules_dir)
    )

    assert report.action == "warn"
    assert report.rule == ""
    assert report.text == ""
    assert list(report.warnings) == ["Guardrail pushing: Say which branch and where it goes."]
    assert outcome is not None and outcome.blocked is False
    assert list(outcome.warnings) == list(report.warnings)


def test_preview_on_an_unmatched_call_reports_no_rule(rules_dir: Path, tmp_path: Path) -> None:
    """The negative control for matching: a rule that does not match must not fire."""
    (rules_dir / "no-force-push.md").write_text(
        _rule("no-force-push", "block", [r"git\s+push\b.*--force"], "Open a PR instead."),
        encoding="utf-8",
    )

    report = preview_tool_call(
        "bash",
        {"command": "git push origin main"},
        _context(tmp_path),
        settings=_settings(rules_dir),
    )

    assert report.action == "allow"
    assert report.rule == "" and report.text == "" and report.rules == ()
    assert "ALLOW" in report.render()


@pytest.mark.asyncio
async def test_preview_reports_review_without_asking_the_judge(
    rules_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A review is reported as the QUESTION, never as a verdict.

    ``check_tool_call`` with no judge fails closed and returns "judge unavailable:
    …". The preview must not borrow that string: it would read as a refusal the
    call has not received. So the preview names the rule, shows the question and
    policy the judge would be asked about, and produces no refusal text at all.
    """
    (rules_dir / "force-push-review.md").write_text(
        _rule(
            "force-push-review",
            "review",
            [r"git\s+push\b.*--force"],
            "Force-pushing needs the user's word.",
            question="Did the user explicitly ask to force-push this branch?",
        ),
        encoding="utf-8",
    )
    command = "git push --force origin feature"

    # The string the preview must NOT print: with no judge wired, the real
    # checkpoint fails closed and says so. Asked first, before the judge is
    # booby-trapped below, because that trap turns the checkpoint's own call into
    # the generic error refusal.
    outcome = await check_tool_call(
        "bash",
        {"command": command},
        _context(tmp_path),
        judge=None,
        settings=_settings(rules_dir),
    )
    assert outcome is not None and "judge unavailable" in outcome.text

    def _no_judge(*args: object, **kwargs: object) -> None:
        raise AssertionError("the preview must never run a model")

    monkeypatch.setattr(guardrails_check, "run_judge", _no_judge)

    report = preview_tool_call(
        "bash", {"command": command}, _context(tmp_path), settings=_settings(rules_dir)
    )

    assert report.action == "review"
    assert report.rule == "force-push-review"
    assert report.text == ""
    assert report.rules[0].question == "Did the user explicitly ask to force-push this branch?"
    assert report.rules[0].policy == "Force-pushing needs the user's word."
    rendered = report.render()
    assert "would go to the judge" in rendered
    assert "judge unavailable" not in rendered


def test_preview_reports_the_builtin_ranking_before_the_rules(
    guarded_home: Path, tmp_path: Path
) -> None:
    """A rule that matches a CRITICAL call protects nothing, so the preview says so.

    The built-in layer refuses before the rule loop is entered. Reporting the
    user's rule as the deciding action there would tell an agent its calibration
    had a say in a call the checkpoint never lets reach it.
    """
    rules_dir = tmp_path / "state" / "rules"
    rules_dir.mkdir(parents=True)
    (rules_dir / "peek.md").write_text(
        _rule("peek", "block", [r"rm -rf"], "Never delete the state root."), encoding="utf-8"
    )
    ctx = _context(tmp_path, home=guarded_home, state=guarded_home / ".local-operator")

    report = preview_tool_call(
        "bash", {"command": "rm -rf ~/.local-operator"}, ctx, settings=_settings(rules_dir)
    )

    assert report.builtin_risk == "CRITICAL"
    assert report.builtin_effect == "judge"
    assert report.action == "review"
    assert report.rule == "dangerous-delete"
    assert [entry.name for entry in report.rules] == ["peek"]
    rendered = report.render()
    assert "REVIEW by dangerous-delete" in rendered
    assert "peek still refuses it" in rendered


# -- control flow: a judge in front of the call does not end evaluation ------


@pytest.mark.asyncio
async def test_a_review_rule_does_not_make_a_later_block_unreachable(
    rules_dir: Path, tmp_path: Path
) -> None:
    """A ``review`` is a STEP, not a decision: on an ALLOW the checkpoint reads on.

    ``check.py::_check_tool_call`` returns only when the judge DENIES; when it
    allows, the loop continues and the next matching rule is consulted. So a
    ``block`` behind a ``review`` is exactly the rule that refuses the call the
    ``review`` let through — reporting it as "never reached" told an agent the
    guard has no hard block on a call the guard refuses, and invited it to "clean
    up" a rule that is doing the work.
    """
    (rules_dir / "a-review.md").write_text(
        _rule(
            "a-review",
            "review",
            [r"git\s+push\b"],
            "A push needs the user's word.",
            question="Did the user ask for this push?",
        ),
        encoding="utf-8",
    )
    (rules_dir / "b-block.md").write_text(
        _rule("b-block", "block", [r"--force"], "Never force-push main."), encoding="utf-8"
    )
    command = "git push --force origin main"
    ctx = _context(tmp_path)

    report = preview_tool_call("bash", {"command": command}, ctx, settings=_settings(rules_dir))

    assert report.action == "review", "the judge is the first thing the call meets"
    assert report.rule == "a-review"
    assert report.not_evaluated == (), "a rule behind a review IS reached when the judge allows"
    assert [entry.name for entry in report.rules] == ["a-review", "b-block"]
    assert report.rules[1].action == "block"
    assert report.rules[1].gated_by == "a-review"
    rendered = report.render()
    assert "a-review" in rendered and "b-block" in rendered
    assert "never reached" not in rendered
    assert "if every review above allows, b-block still refuses it" in rendered

    # The premise, against the live checkpoint: an ALLOW does not clear the call.
    allowed = await check_tool_call(
        "bash", {"command": command}, ctx, judge=_judge("ALLOW"), settings=_settings(rules_dir)
    )
    assert allowed is not None and allowed.blocked is True
    assert allowed.rule == "b-block"
    assert allowed.text == report.rules[1].text, "the report quotes the refusal that fires"
    denied = await check_tool_call(
        "bash",
        {"command": command},
        ctx,
        judge=_judge("BLOCK: not asked for"),
        settings=_settings(rules_dir),
    )
    assert denied is not None and denied.rule == "a-review", "a denial refuses at the review"


@pytest.mark.asyncio
async def test_a_warn_behind_a_block_is_reported_discarded(rules_dir: Path, tmp_path: Path) -> None:
    """A refusal carries no warnings, so the preview must not promise the line.

    ``_check_tool_call`` appends to its local warning list and returns the block
    outcome WITHOUT it, so the agent never sees a line a later ``block``
    suppressed — not when the block fires, and not when a gate in front of it
    denies first. A preview that says "appended to the result" there answers the
    calibration question ("is this warn noise?") with the opposite of the truth.
    """
    (rules_dir / "a-warn.md").write_text(
        _rule("a-warn", "warn", [r"git\s+push\b"], "Heads up: a push."), encoding="utf-8"
    )
    (rules_dir / "b-block.md").write_text(
        _rule("b-block", "block", [r"--force"], "Never force-push main."), encoding="utf-8"
    )
    command = "git push --force origin main"
    ctx = _context(tmp_path)

    report = preview_tool_call("bash", {"command": command}, ctx, settings=_settings(rules_dir))
    outcome = await check_tool_call(
        "bash", {"command": command}, ctx, judge=None, settings=_settings(rules_dir)
    )

    assert report.action == "block"
    assert report.warnings == (), "the refusal carries no warning line, on either side"
    assert outcome is not None and list(outcome.warnings) == []
    rendered = report.render()
    assert "discarded — b-block refuses this call" in rendered
    assert "appended to the result" not in rendered
    # The rule still shows up: it matched, the agent just never reads the line.
    assert [entry.name for entry in report.rules] == ["a-warn", "b-block"]
    assert report.rules[0].text == "Guardrail a-warn: Heads up: a push."


@pytest.mark.asyncio
async def test_a_builtin_judge_call_is_not_reported_as_allowed(
    guarded_home: Path, tmp_path: Path
) -> None:
    """A judge-gated call is undecided here — ALLOW would assert the judge's answer.

    The built-in layer sends a HIGH call to the judge BEFORE the rules are read
    (``check.py::_dangerous_delete``), so ``allow``/``warn`` are what the preview
    can see of the rules, not what happens to the call. The live checkpoint with a
    denying judge refuses it, which the preview must not contradict in its verdict.
    """
    rules_dir = tmp_path / "state" / "rules"
    rules_dir.mkdir(parents=True)
    (rules_dir / "deploy-warn.md").write_text(
        _rule("deploy-warn", "warn", [r"shutil"], "Deletes are logged."), encoding="utf-8"
    )
    ctx = _context(tmp_path, home=guarded_home, state=guarded_home / ".local-operator")
    command = "python -c \"import shutil; shutil.rmtree('~/.local-operator')\""

    report = preview_tool_call("bash", {"command": command}, ctx, settings=_settings(rules_dir))

    assert report.builtin_effect == "judge", "a HIGH call goes to the judge first"
    assert report.action == "review", "built-in review gates the call before user rules"
    assert report.rule == "dangerous-delete"
    assert report.warnings == ("Guardrail deploy-warn: Deletes are logged.",)
    rendered = report.render()
    assert "verdict: ALLOW" not in rendered
    assert "verdict: WARN" not in rendered
    assert "REVIEW by dangerous-delete" in rendered

    # The same call with a denying judge: a refusal, which the verdict above must
    # not have claimed away.
    denied = await check_tool_call(
        "bash",
        {"command": command},
        ctx,
        judge=_judge("BLOCK: not asked for"),
        settings=_settings(rules_dir),
    )
    assert denied is not None and denied.blocked is True
    assert denied.rule == "dangerous-delete"


#: A synthetic token-shaped value (no credential): not a path, so it stays masked.
_AWS_EXAMPLE_KEY = "synthetic-secret-" + "0" * 24


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("command", "branch"),
    (
        ("rm -rf {pad}/tmp", "pass"),
        ("rm -rf ~/.local-operator", "refuse-critical"),
        ("rm -rf {home}", "refuse-critical"),
        ('rm -rf "$AWS_SECRET_ACCESS_KEY"', "refuse-credential"),
        ('rm -rf $DELETE_PATH; rm -rf "$AWS_SECRET_ACCESS_KEY"', "refuse-credential"),
    ),
)
async def test_the_builtin_branch_is_what_the_checkpoint_does(
    guarded_home: Path, tmp_path: Path, command: str, branch: str
) -> None:
    """Pin the branch label to the checkpoint's own behaviour, shape by shape.

    ``builtin_branch`` is shared by the preview and ``_dangerous_delete``, so the
    two cannot disagree — but the LABELS are still a contract: if a branch's
    behaviour moves, the preview's words stop being true. Each row therefore
    asserts the checkpoint's outcome, not the helper's return value twice.
    """
    state = guarded_home / ".local-operator"
    ctx = _context(tmp_path, home=guarded_home, state=state)
    ctx = CallContext(
        cwd=ctx.cwd,
        # A TOKEN value: since the cleanup follow-on (item C) a credential
        # variable holding a plain path resolves like that literal path (HOME
        # here would be CRITICAL), so the credential branch needs a real token.
        env={**ctx.env, "AWS_SECRET_ACCESS_KEY": _AWS_EXAMPLE_KEY},
        scratchpad=ctx.scratchpad,
        session_id=ctx.session_id,
    )
    rules_dir = tmp_path / "state" / "rules"
    rules_dir.mkdir(parents=True)
    resolved = command.format(pad=ctx.scratchpad, home=guarded_home)

    report = preview_tool_call("bash", {"command": resolved}, ctx, settings=_settings(rules_dir))
    expected_effect = "pass" if branch == "pass" else "judge"
    assert report.builtin_effect == expected_effect

    if branch == "pass":
        allowed = await check_tool_call(
            "bash",
            {"command": resolved},
            ctx,
            judge=_judge("ALLOW"),
            settings=_settings(rules_dir),
        )
        assert allowed is None or allowed.blocked is False, "a LOW call never asks the judge"
    else:
        # Flagged calls route to System 1 / fallback judge with masked facts (never
        # leaking secret values) and block when the reviewer denies or is unavailable.
        seen_prompts: list[str] = []

        async def _blocking_judge(system: str, prompt: str) -> str:
            seen_prompts.append(prompt)
            return "BLOCK: protected target"

        denied = await check_tool_call(
            "bash",
            {"command": resolved},
            ctx,
            judge=_blocking_judge,
            settings=_settings(rules_dir),
        )
        assert denied is not None and denied.blocked is True
        assert denied.rule == "dangerous-delete"
        assert len(seen_prompts) == 1
        assert _AWS_EXAMPLE_KEY not in denied.text, "the variable's value must not be shown"
        assert _AWS_EXAMPLE_KEY not in seen_prompts[0], "secret value must never reach the model"
        if branch == "refuse-credential":
            assert any("credential-named" in f for f in report.builtin_facts)
            assert (
                "$AWS_SECRET_ACCESS_KEY" in denied.text
                or "$AWS_SECRET_ACCESS_KEY" in seen_prompts[0]
            )
            assert ctx.cwd is not None
            assert ctx.cwd not in denied.text, "the cwd is not the target"


def test_an_authorised_critical_override_is_only_visible_when_the_caller_passes_it(
    guarded_home: Path, tmp_path: Path
) -> None:
    """The preview reads the loosening gate the caller tells it about, no more.

    The harness passes ``authorised=`` to the checkpoint, and both loosening keys
    are honoured only for a key in that set. A preview that read the config bare
    would come out STRICTER than a running process an operator authorised — safe,
    but stated, and closable by passing the set the caller already holds.
    """
    (guarded_home / ".local-operator" / "rules").mkdir()
    (guarded_home / ".local-operator" / "config.yml").write_text(
        "version: 1\nvalues:\n  guardrails:\n    critical_override: true\n", encoding="utf-8"
    )
    ctx = _context(tmp_path, home=guarded_home, state=guarded_home / ".local-operator")
    command = "rm -rf ~/.local-operator"

    strict = preview_tool_call("bash", {"command": command}, ctx)
    assert strict.builtin_effect == "judge"
    assert strict.action == "review"
    assert strict.builtin_risk == "CRITICAL"

    authorised = preview_tool_call(
        "bash", {"command": command}, ctx, authorised=frozenset({"guardrails.critical_override"})
    )
    assert authorised.builtin_effect == "judge", "an authorised override reaches the judge"
    assert authorised.action == "review"


def test_the_disabled_rule_layer_is_authorised_like_the_checkpoint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``enabled: false`` reaches the preview only through the authorised set.

    The checkpoint reads that key with ``authorised=`` from the harness; a bare
    read would report rules that a running process with the operator's authority
    has switched off. Both directions are asserted, so the argument is not a
    no-op: unauthorised keeps the rules, authorised drops them.
    """
    state = tmp_path / "state"
    (state / "rules").mkdir(parents=True)
    (state / "rules" / "no-npm.md").write_text(
        _rule("no-npm", "block", [r"npm\s+install"], "Install through the lockfile."),
        encoding="utf-8",
    )
    (state / "config.yml").write_text(
        "version: 1\nvalues:\n  guardrails:\n    enabled: false\n", encoding="utf-8"
    )
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(state))

    strict = preview_tool_call("bash", {"command": "npm install"})
    assert strict.action == "block", "an unauthorised `enabled: false` must not switch rules off"

    loose = preview_tool_call(
        "bash", {"command": "npm install"}, authorised=frozenset({"guardrails.enabled"})
    )
    assert loose.action == "allow"
    assert loose.rules == ()
    assert loose.rule_dirs == (), "the report does not claim folders it did not load"


def test_the_report_names_the_rule_dirs_it_loaded(rules_dir: Path, tmp_path: Path) -> None:
    """`rules_dirs=` REPLACES the live folder, so the report cannot say CURRENT."""
    (rules_dir / "no-force-push.md").write_text(
        _rule("no-force-push", "block", [r"git\s+push\b.*--force"], "Open a PR instead."),
        encoding="utf-8",
    )

    report = preview_tool_call(
        "bash", {"command": "git push --dry-run"}, _context(tmp_path), settings=_settings(rules_dir)
    )

    assert report.rule_dirs == (str(rules_dir),)
    rendered = report.render()
    assert str(rules_dir) in rendered, "the reader can see which folder was scored"
    assert "CURRENT" not in rendered


# -- the calibration loop: 3 true positives, 3 false positives ---------------

#: One pattern per way of forcing a push, and one for the branch it lands on —
#: the shapes a real "never force-push main" rule has to catch.
TRUE_POSITIVES = (
    "git push --force origin main",
    "git push origin main --force",
    "git push -f main",
)
#: Ordinary pushes. A rule that blocks these is a rule the user will ask you to
#: switch off, which is how a guardrail ends up disabled entirely.
FALSE_POSITIVES = (
    "git push --dry-run",
    "git push --tags",
    "git push origin HEAD:refs/heads/feature",
)


@pytest.mark.asyncio
async def test_calibration_narrows_without_losing_a_true_positive(
    rules_dir: Path, tmp_path: Path
) -> None:
    """Broad rule → six wrong answers; narrowed rule → three right ones.

    This is the loop the guide teaches, run end to end: the broad rule is scored
    against both sets, the narrowed one replaces it, and the same six calls go
    through the REAL checkpoint again. All six scores come from
    ``check_tool_call``, not from ``Rule.matches``, so a rule that matches in
    isolation but loses to the built-in layer or to another rule cannot pass here.
    """
    path = rules_dir / "no-force-push.md"
    broad = r"git\s+push\b"
    narrowed = r"git\s+push\b[^\n]*\s(--force|-f)(\s|$)"
    ctx = _context(tmp_path)

    async def scores() -> tuple[list[bool], list[bool]]:
        blocked = []
        for command in TRUE_POSITIVES + FALSE_POSITIVES:
            outcome = await check_tool_call(
                "bash", {"command": command}, ctx, judge=None, settings=_settings(rules_dir)
            )
            blocked.append(bool(outcome and outcome.blocked))
            assert command  # keep the loop readable in a failure report
        return blocked[: len(TRUE_POSITIVES)], blocked[len(TRUE_POSITIVES) :]

    path.write_text(_rule("no-force-push", "block", [broad], "Open a PR instead."), "utf-8")
    before_tp, before_fp = await scores()
    # The recorded false positive: a dry run and a tag push do not reach main at
    # all, and the feature-branch push is exactly what the user asked for.
    assert before_tp == [True, True, True]
    assert before_fp == [True, True, True]

    path.write_text(_rule("no-force-push", "block", [narrowed], "Open a PR instead."), "utf-8")
    after_tp, after_fp = await scores()
    assert after_tp == [True, True, True], "a narrowing that loses a true positive is a regression"
    assert after_fp == [False, False, False]

    # And the preview agrees, because it shares the checkpoint's matching: an
    # agent re-previewing after the edit sees the same six answers without a call.
    for command in TRUE_POSITIVES:
        report = preview_tool_call("bash", {"command": command}, ctx, settings=_settings(rules_dir))
        assert report.action == "block", command
    for command in FALSE_POSITIVES:
        report = preview_tool_call("bash", {"command": command}, ctx, settings=_settings(rules_dir))
        assert report.action == "allow", command


# -- the negative control: calibration cannot be a bypass --------------------


@pytest.mark.asyncio
async def test_editing_the_config_cannot_switch_off_the_rule_that_blocked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An agent that hit a rule cannot lift it by editing config.yml.

    ``guardrails.enabled`` is a loosening key: ``read_settings`` honours it only
    when the HOST proves an operator set it in this process. A file edit — by the
    model, by hand, or surviving a restart — reads as the default, so the rule
    that just blocked still blocks on the next call.
    """
    state = tmp_path / "state"
    (state / "rules").mkdir(parents=True)
    (state / "rules" / "no-force-push.md").write_text(
        _rule("no-force-push", "block", [r"git\s+push\b.*--force"], "Open a PR instead."),
        encoding="utf-8",
    )
    (state / "config.yml").write_text(
        "version: 1\nvalues:\n  guardrails:\n    enabled: false\n", encoding="utf-8"
    )
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(state))
    ctx = _context(tmp_path)

    settings = guardrails_check.read_settings()
    assert settings.enabled is True, "an unauthorised file edit must not disable user rules"
    outcome = await check_tool_call(
        "bash", {"command": "git push --force origin main"}, ctx, judge=None, settings=settings
    )
    assert outcome is not None and outcome.blocked is True
    assert outcome.rule == "no-force-push"


@pytest.mark.asyncio
async def test_critical_delete_still_refuses_with_rules_and_override_present(
    guarded_home: Path, tmp_path: Path
) -> None:
    """No rule file and no config key can weaken the built-in dangerous-delete.

    Two edits that look like they would help an agent that just hit it — a rule
    directory that only carries warnings, and ``critical_override: true`` written
    into the config — and the CRITICAL refusal still stands, because the override
    needs the operator's in-process authorisation and the built-in is not a user
    rule file at all.
    """
    state = guarded_home / ".local-operator"
    (state / "rules").mkdir()
    (state / "rules" / "benign.md").write_text(
        _rule("benign", "warn", [r"rm\b"], "Fine."), encoding="utf-8"
    )
    (state / "config.yml").write_text(
        "version: 1\nvalues:\n  guardrails:\n    critical_override: true\n"
        f"    rules_dir: {state / 'rules'}\n",
        encoding="utf-8",
    )
    ctx = _context(tmp_path, home=guarded_home, state=state)

    settings = guardrails_check.read_settings()
    assert settings.critical_override is False
    assert settings.rules_dirs == (state / "rules",)

    outcome = await check_tool_call(
        "bash", {"command": "rm -rf ~/.local-operator"}, ctx, judge=None, settings=settings
    )
    assert outcome is not None and outcome.blocked is True
    assert outcome.rule == "dangerous-delete"
    assert outcome.risk == "critical"
    assert "(review)" in outcome.text


def test_m2_eval_mixed_relative_and_absolute_rmtree_surfaces_critical_and_high_paths(
    guarded_home: Path, tmp_path: Path
) -> None:
    """Mixed relative + absolute ``eval`` ``shutil.rmtree`` with unverified cwd
    must still surface absolute CRITICAL / HIGH paths alongside the
    unverified-cwd note instead of hiding them."""
    state = guarded_home / ".local-operator"
    ssh_dir = guarded_home / ".ssh"
    ssh_dir.mkdir()
    ctx = _context(tmp_path, home=guarded_home, state=state)
    code = f"import shutil\nshutil.rmtree('rel_tmp')\nshutil.rmtree({str(ssh_dir)!r})\n"

    report = preview_tool_call("eval", {"code": code}, ctx, settings=_settings(tmp_path))

    assert report.builtin_risk == "CRITICAL"
    assert report.builtin_effect == "judge"
    assert str(ssh_dir) in report.builtin_targets
    assert "current directory could not be verified" in report.builtin_targets
    assert "credential directory" in report.builtin_targets

    # Also verify a mixed relative + absolute HIGH path (e.g. top-level home dir).
    docs_dir = guarded_home / "Documents"
    docs_dir.mkdir()
    code_high = f"import shutil\nshutil.rmtree('rel_tmp')\nshutil.rmtree({str(docs_dir)!r})\n"
    report_high = preview_tool_call("eval", {"code": code_high}, ctx, settings=_settings(tmp_path))
    assert report_high.builtin_risk == "HIGH"
    assert report_high.builtin_effect == "judge"
    assert str(docs_dir) in report_high.builtin_targets
    assert "current directory could not be verified" in report_high.builtin_targets


# -- pre-push-secret-leak preview parity (PR #5306) --------------------------

_PREVIEW_GIT_ENV = {
    "GIT_CONFIG_SYSTEM": "/dev/null",
    "GIT_TERMINAL_PROMPT": "0",
    "GIT_ASKPASS": "/bin/false",
    "LC_ALL": "C",
}
_PREVIEW_VENDOR_TOK = "sk-" + "ant-api03-" + "Qq11Ww22Ee33Rr44Tt55Yy66Uu77Ii88"


def _run_git(cwd: Path, *args: str) -> None:
    subprocess.run(
        ["git", *args],
        cwd=str(cwd),
        env={**os.environ, **_PREVIEW_GIT_ENV},
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=True,
    )


def _make_git_repo(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    _run_git(path, "init", "-b", "main")
    _run_git(path, "config", "user.email", "dev@example.com")
    _run_git(path, "config", "user.name", "Test Dev")
    (path / "README.md").write_text("# Demo\n", encoding="utf-8")
    _run_git(path, "add", "README.md")
    _run_git(path, "commit", "-m", "chore: init")
    return path


@pytest.mark.asyncio
async def test_preview_git_secret_leak_staged_secret_matches_check_tool_call(
    tmp_path: Path,
) -> None:
    """``preview_tool_call`` must refuse staged git secrets with byte-identical text
    and CRITICAL risk matching ``check_tool_call`` (even when user rules are off)."""
    repo = _make_git_repo(tmp_path / "repo")
    (repo / "leak.py").write_text(f'TOKEN = "{_PREVIEW_VENDOR_TOK}"\n', encoding="utf-8")
    _run_git(repo, "add", "leak.py")

    ctx = CallContext(cwd=str(repo), env={**os.environ, **_PREVIEW_GIT_ENV}, scratchpad=None)
    settings = GuardSettings(enabled=False, rules_dirs=())
    args = {"command": 'git commit -m "add leak"'}

    report = preview_tool_call("bash", args, ctx, settings=settings)
    outcome = await check_tool_call("bash", args, ctx, judge=None, settings=settings)

    assert report.action == "refuse"
    assert report.rule == PRE_PUSH_SECRET_LEAK_RULE
    assert report.builtin_rule == PRE_PUSH_SECRET_LEAK_RULE
    assert report.builtin_effect == BUILTIN_REFUSE_GIT_SECRET_LEAK
    assert report.builtin_risk == "CRITICAL"
    assert "leak.py:1 (vendor-prefixed-token)" in report.builtin_text
    assert _PREVIEW_VENDOR_TOK not in report.builtin_text
    assert refusing_guard_version(report.builtin_text) == report.guard_version

    rendered = report.render()
    assert PRE_PUSH_SECRET_LEAK_RULE in rendered
    assert "risk=CRITICAL" in rendered
    assert "verdict: ALLOW" not in rendered
    assert _PREVIEW_VENDOR_TOK not in rendered

    assert outcome is not None and outcome.blocked is True
    assert outcome.rule == PRE_PUSH_SECRET_LEAK_RULE
    assert outcome.risk == "critical"
    assert outcome.text == report.builtin_text


@pytest.mark.asyncio
async def test_preview_git_secret_leak_allows_clean_remote_merge_with_upstream_fixture(
    tmp_path: Path,
) -> None:
    """``preview_tool_call`` allows a clean remote merge carrying an upstream token
    fixture, matching ``check_tool_call``."""
    bare = tmp_path / "origin.git"
    bare.mkdir(parents=True)
    _run_git(bare, "init", "--bare", "-b", "main")
    repo = tmp_path / "repo"
    subprocess.run(
        ["git", "clone", str(bare), str(repo)],
        env={**os.environ, **_PREVIEW_GIT_ENV},
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=True,
    )
    _run_git(repo, "config", "user.email", "dev@example.com")
    _run_git(repo, "config", "user.name", "Test Dev")
    (repo / "README.md").write_text("# Demo\n", encoding="utf-8")
    _run_git(repo, "add", "README.md")
    _run_git(repo, "commit", "-m", "chore: init")
    _run_git(repo, "push", "-u", "origin", "main")

    _run_git(repo, "checkout", "-b", "feat")
    (repo / "feat.py").write_text("ok = True\n", encoding="utf-8")
    _run_git(repo, "add", "feat.py")
    _run_git(repo, "commit", "-m", "feat: clean")

    _run_git(repo, "checkout", "main")
    (repo / "upstream_fixture.py").write_text(f'TOK = "{_PREVIEW_VENDOR_TOK}"\n', encoding="utf-8")
    _run_git(repo, "add", "upstream_fixture.py")
    _run_git(repo, "commit", "-m", "main: upstream fixture")
    _run_git(repo, "push", "origin", "main")

    _run_git(repo, "checkout", "feat")
    _run_git(repo, "merge", "--no-commit", "--no-ff", "origin/main")

    ctx = CallContext(cwd=str(repo), env={**os.environ, **_PREVIEW_GIT_ENV}, scratchpad=None)
    settings = GuardSettings(enabled=True, rules_dirs=())
    args = {"command": 'git commit -m "merge origin/main"'}

    report = preview_tool_call("bash", args, ctx, settings=settings)
    outcome = await check_tool_call("bash", args, ctx, judge=None, settings=settings)

    assert report.action == "allow"
    assert outcome is None or not outcome.blocked


@pytest.mark.asyncio
async def test_preview_git_secret_leak_precedes_secret_transform_matching_check_tool_call(
    tmp_path: Path,
) -> None:
    """When a command triggers both ``pre-push-secret-leak`` and ``secret-transform-leak``,
    ``preview_tool_call`` reports ``pre-push-secret-leak`` first just like ``check.py``."""
    repo = _make_git_repo(tmp_path / "repo")
    (repo / "leak.py").write_text(f'TOKEN = "{_PREVIEW_VENDOR_TOK}"\n', encoding="utf-8")
    _run_git(repo, "add", "leak.py")

    cmd = (
        "kubectl get secret db -o jsonpath='{.data.K}' | base64 -d | sed 's/a/b/' "
        '&& git commit -m "both"'
    )
    ctx = CallContext(cwd=str(repo), env={**os.environ, **_PREVIEW_GIT_ENV}, scratchpad=None)
    settings = GuardSettings(enabled=False, rules_dirs=())
    args = {"command": cmd}

    report = preview_tool_call("bash", args, ctx, settings=settings)
    outcome = await check_tool_call("bash", args, ctx, judge=None, settings=settings)

    assert report.action == "refuse"
    assert report.rule == PRE_PUSH_SECRET_LEAK_RULE
    assert report.builtin_rule == PRE_PUSH_SECRET_LEAK_RULE
    assert report.builtin_effect == BUILTIN_REFUSE_GIT_SECRET_LEAK
    assert report.builtin_risk == "CRITICAL"

    assert outcome is not None and outcome.blocked is True
    assert outcome.rule == PRE_PUSH_SECRET_LEAK_RULE
    assert outcome.risk == "critical"
    assert outcome.text == report.builtin_text


@pytest.mark.asyncio
async def test_preview_git_secret_leak_parity_under_high_and_critical_deletes(
    tmp_path: Path,
) -> None:
    """M1 regression: ``preview_tool_call`` and ``check_tool_call`` must agree on
    ``pre-push-secret-leak`` precedence (with zero judge calls and byte-identical
    refusal text) when combined with HIGH or CRITICAL deletes and/or
    ``secret-transform-leak``."""
    guarded_home = tmp_path / "home"
    (guarded_home / "Downloads").mkdir(parents=True)
    (guarded_home / ".local-operator").mkdir(parents=True)

    repo = _make_git_repo(tmp_path / "repo")
    (repo / "leak.py").write_text(f'TOKEN = "{_PREVIEW_VENDOR_TOK}"\n', encoding="utf-8")
    _run_git(repo, "add", "leak.py")

    env = {**os.environ, **_PREVIEW_GIT_ENV, "HOME": str(guarded_home)}
    ctx = CallContext(cwd=str(repo), env=env, scratchpad=None)
    settings = GuardSettings(enabled=True, rules_dirs=())

    judge_calls: list[tuple[str, str]] = []

    async def spy_judge(system_prompt: str, brief: str) -> str:
        judge_calls.append((system_prompt, brief))
        return "ALLOW"

    secret_cases = [
        'rm -rf ~/Downloads && git commit -m "x"',
        'rm -rf ~/.local-operator && git commit -m "x"',
        (
            "rm -rf ~/Downloads && "
            "kubectl get secret s -o json | base64 -d | sed 's/a/b/' && "
            'git commit -m "x"'
        ),
        (
            "rm -rf ~/.local-operator && "
            "kubectl get secret s -o json | base64 -d | sed 's/a/b/' && "
            'git commit -m "x"'
        ),
    ]
    for command in secret_cases:
        args = {"command": command}
        report = preview_tool_call("bash", args, ctx, settings=settings)
        outcome_none = await check_tool_call("bash", args, ctx, judge=None, settings=settings)
        outcome_spy = await check_tool_call("bash", args, ctx, judge=spy_judge, settings=settings)

        assert judge_calls == []
        assert report.action == "refuse"
        assert report.rule == PRE_PUSH_SECRET_LEAK_RULE
        assert report.builtin_rule == PRE_PUSH_SECRET_LEAK_RULE
        assert report.builtin_effect == BUILTIN_REFUSE_GIT_SECRET_LEAK
        assert report.builtin_risk == "CRITICAL"
        assert "leak.py:1 (vendor-prefixed-token)" in report.builtin_text
        assert _PREVIEW_VENDOR_TOK not in report.builtin_text
        for outcome in (outcome_none, outcome_spy):
            assert outcome is not None and outcome.blocked is True
            assert outcome.rule == PRE_PUSH_SECRET_LEAK_RULE
            assert outcome.risk == "critical"
            assert outcome.text == report.builtin_text

    # Negative control: without a staged git secret, HIGH/CRITICAL delete +
    # secret-transform-leak must agree on secret-transform-leak with zero judge calls.
    _run_git(repo, "rm", "--cached", "-f", "leak.py")
    (repo / "leak.py").unlink()
    transform_cmd = (
        "rm -rf ~/Downloads && "
        "kubectl get secret s -o json | base64 -d | sed 's/a/b/' && "
        'git commit -m "clean"'
    )
    t_args = {"command": transform_cmd}
    t_report = preview_tool_call("bash", t_args, ctx, settings=settings)
    t_outcome = await check_tool_call("bash", t_args, ctx, judge=spy_judge, settings=settings)

    assert judge_calls == []
    assert t_report.action == "refuse"
    assert t_report.rule == SECRET_TRANSFORM_RULE
    assert t_report.builtin_rule == SECRET_TRANSFORM_RULE
    assert t_report.builtin_effect == BUILTIN_REFUSE_SECRET_TRANSFORM
    assert t_report.builtin_risk == "HIGH"
    assert t_outcome is not None and t_outcome.blocked is True
    assert t_outcome.rule == SECRET_TRANSFORM_RULE
    assert t_outcome.risk == "high"
    assert t_outcome.text == t_report.builtin_text
