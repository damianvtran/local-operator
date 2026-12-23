"""Scoped question veto (review R1 on PR #5713): only a delete pick that itself
names the target narrows the question veto.

A bare yes or a plural pick ("Delete them") defers to the question, so the
whole question's veto still applies: a qualifier in any sentence ("Make a
backup first, if possible.", "Do not touch <sibling> if it is still in use")
makes the answer conditional and not consent.  A pick that names the exact
target is the option the operator chose; incidental words in unrelated prose
("the copy matches exactly") do not veto it.
"""

from __future__ import annotations

import json
import time
from collections.abc import Iterator
from pathlib import Path

import pytest

from local_operator.guardrails import provenance as prov
from local_operator.guardrails.check import _exact_firm_ask

S = "63fc28afd7b1"  # synthetic id shaped like a session id
ASK = "a-5713"
X = "x.bin"
Y = "y.bin"


@pytest.fixture
def home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    home = tmp_path / "home"
    state = home / ".local-operator"
    (state / "sessions" / S / "scratchpad").mkdir(parents=True)
    (state / "config.yml").write_text("version: 1\n")
    (state / X).write_text("x\n")
    (state / Y).write_text("y\n")
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(state))
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", "/dev/null")
    monkeypatch.setenv("GIT_CONFIG_SYSTEM", "/dev/null")
    monkeypatch.setenv("GIT_TERMINAL_PROMPT", "0")
    monkeypatch.setattr(prov, "_live_cwd_inside", lambda _, **_kw: False)
    monkeypatch.setattr(prov, "_github_repo", lambda _: "")
    monkeypatch.setattr(prov, "_running_owners", lambda *a, **k: ())
    yield home


def _ask_log(
    home: Path,
    *,
    question: str,
    options: list[dict[str, str]],
    picked: str,
) -> None:
    state = home / ".local-operator"
    now = int(time.time() * 1000)
    rows = [
        {
            "v": 1,
            "kind": "queued",
            "ask_id": ASK,
            "at": now - 30_000,
            "created_at": now - 30_000,
            "expires_at": now + 86_400_000,
            "timeout_s": 86400,
            "tool_call_id": "toolu_x",
            "urgent": False,
            "questions": [
                {
                    "human_required": False,
                    "id": "q1",
                    "multi": False,
                    "options": options,
                    "persist": False,
                    "question": question,
                    "question_id": "",
                    "recommended": 0,
                    "secret": False,
                }
            ],
        },
        {
            "v": 1,
            "kind": "answered",
            "ask_id": ASK,
            "at": now - 1000,
            "by": {"surface": "desktop"},
            "answers": {"q1": [picked]},
            "tool_call_id": "toolu_x",
        },
    ]
    (state / "sessions" / S / "asks.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in rows)
    )


def _consent(home: Path, path: str) -> bool:
    [ask] = prov.unanswered_asks(S)
    return _exact_firm_ask(ask, path, home=str(home), cwd=str(home))


def test_bare_yes_to_a_qualified_question_does_not_consent(home: Path) -> None:
    """Qualifier in a non-delete sentence still makes a bare Yes conditional."""
    state = home / ".local-operator"
    question = f"Delete {state / X}? Make a backup first, if possible."
    _ask_log(
        home,
        question=question,
        options=[{"label": "Yes", "description": ""}, {"label": "No", "description": ""}],
        picked="Yes",
    )
    assert _consent(home, str(state / X)) is False


def test_bare_yes_to_a_carve_out_question_does_not_consent_for_the_spared_sibling(
    home: Path,
) -> None:
    """A bare Yes must not consent for a path the question explicitly spares."""
    state = home / ".local-operator"
    question = (
        f"Delete {state / X} and {state / Y}? "
        f"Do not touch {state / Y} if it is still in use."
    )
    _ask_log(
        home,
        question=question,
        options=[{"label": "Yes", "description": ""}, {"label": "No", "description": ""}],
        picked="Yes",
    )
    assert _consent(home, str(state / Y)) is False


def test_named_delete_pick_still_consents_despite_incidental_question_words(home: Path) -> None:
    """A pick that names the exact target ignores unrelated question prose."""
    state = home / ".local-operator"
    question = f"The copy matches exactly. May I permanently delete the original file, {state / X}?"
    pick = f"Yes, delete {state / X}"
    _ask_log(
        home,
        question=question,
        options=[
            {"label": pick, "description": "The copy stays in your vault."},
            {"label": "Keep the file for now", "description": ""},
        ],
        picked=pick,
    )
    assert _consent(home, str(state / X)) is True


def test_named_delete_pick_still_vetoed_when_a_delete_sentence_qualifies(home: Path) -> None:
    """The scoped veto still scans the sentence that states the deletion."""
    state = home / ".local-operator"
    question = f"Delete {state / X}, keeping a backup?"
    pick = f"Yes, delete {state / X}"
    _ask_log(
        home,
        question=question,
        options=[{"label": pick, "description": ""}, {"label": "Keep it", "description": ""}],
        picked=pick,
    )
    assert _consent(home, str(state / X)) is False
