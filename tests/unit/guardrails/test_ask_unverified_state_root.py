"""Incident a-73d3 (session 439818272d84): an operator's answer stamped unverified.

The operator picked ``Yes, delete ~/.local-operator/<dummy>.key`` on the
desktop card, but the runtime (started by another process, so the desktop
backend held no operator capability) recorded the answer with
``by.surface = "unverified"``. The dangerous-delete guard refused the delete;
a nearly identical call and the byte-identical original were refused too.

These rows are SYNTHETIC and use a dummy file under a temporary state root
(``$HOME/.local-operator`` in the test): they pin the two halves of the
outcome on the live path:

* an ``unverified`` answer is not operator consent even though its picked
  label names the exact full path — the state-root target goes to the judge
  with the NOT-consent fact;
* the same answer stamped ``desktop`` (a proven/attested surface) settles the
  state-root delete deterministically with no judge — so neither the ``~``
  spelling nor the state-root ranking is the blocker.
"""

from __future__ import annotations

import json
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from local_operator.guardrails import provenance as prov
from local_operator.guardrails.check import CallContext, GuardSettings, check_tool_call

S = "63fc28afd7b1"  # synthetic id shaped like a session id
ASK = "a-73d3"
DUMMY = "dummy-vault-root.key"
QUESTION = (
    "The Vault's master key is now in your 1Password and the copy matches exactly. "
    f"May I permanently delete the original file, ~/.local-operator/{DUMMY}, from this Mac?"
)
OPTIONS = [
    {
        "label": f"Yes, delete ~/.local-operator/{DUMMY}",
        "description": (
            "Agents on this Mac can no longer read the file. The copy stays in your "
            'Personal vault as "Radient Vault G2 production root signing key". This '
            "can't be undone, so that would be the only copy we know of."
        ),
    },
    {
        "label": "Keep the file for now",
        "description": (
            "Every agent session on this Mac can still read the key until it's replaced."
        ),
    },
]
COMMAND = (
    "rm {home}/.local-operator/{dummy}; "
    "ls -la ~/.local-operator/{dummy} 2>&1 | head -2; echo x | wc -c"
)


@pytest.fixture
def home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    home = tmp_path / "home"
    state = home / ".local-operator"
    (state / "sessions" / S / "scratchpad").mkdir(parents=True)
    (state / "config.yml").write_text("version: 1\n")
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(state))
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", "/dev/null")
    monkeypatch.setenv("GIT_CONFIG_SYSTEM", "/dev/null")
    monkeypatch.setenv("GIT_TERMINAL_PROMPT", "0")
    # No forge or process lookups for synthetic trees.
    monkeypatch.setattr(prov, "_live_cwd_inside", lambda _, **_kw: False)
    monkeypatch.setattr(prov, "_github_repo", lambda _: "")
    monkeypatch.setattr(prov, "_running_owners", lambda *a, **k: ())
    yield home


def _ask_log(
    home: Path,
    *,
    surface: str,
    answer: str | None = None,
    options: list[dict[str, str]] | None = None,
) -> None:
    """The ask's queue + answer rows with the incident's surface stamp."""
    state = home / ".local-operator"
    (state / DUMMY).write_text("dummy, not a real key\n")
    now = int(time.time() * 1000)
    questions_options = options or OPTIONS
    picked = answer or OPTIONS[0]["label"]
    rows: list[dict[str, Any]] = [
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
                    "id": "vault_root_key_delete",
                    "multi": False,
                    "options": questions_options,
                    "persist": False,
                    "question": QUESTION,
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
            "by": {"surface": surface},
            "answers": {"vault_root_key_delete": [picked]},
            "tool_call_id": "toolu_x",
        },
    ]
    path = state / "sessions" / S / "asks.jsonl"
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


class _Judge:
    """Records every brief; answers BLOCK as the real reviewer did."""

    def __init__(self) -> None:
        self.prompts: list[str] = []
        self.systems: list[str] = []

    async def __call__(self, system: str, prompt: str) -> str:
        self.systems.append(system)
        self.prompts.append(prompt)
        return "BLOCK: harness_state_or_other_session"


def _command(home: Path) -> str:
    return COMMAND.format(home=home, dummy=DUMMY)


def _ctx(home: Path) -> CallContext:
    command = _command(home)
    return CallContext(
        cwd=str(home),
        env={"HOME": str(home), "LOCAL_OPERATOR_CONFIG_DIR": str(home / ".local-operator")},
        scratchpad=str(home / ".local-operator" / "sessions" / S / "scratchpad"),
        session_id=S,
        intent="delete the key file the operator approved removing",
        operator=prov.operator_brief([], session_id=S, cited=(command,)),
        messages=[],
    )


@pytest.mark.asyncio
async def test_unverified_answer_naming_exact_state_root_path_is_not_consent(home: Path) -> None:
    _ask_log(home, surface="unverified")
    [ask] = prov.unanswered_asks(S)
    assert ask.label == prov.UNPROVEN_SURFACE_LABEL
    assert ask.trusted_answer is False and ask.answer is None and ask.approved == ""
    assert ask.untrusted_yes is True

    judge = _Judge()
    command = _command(home)
    outcome = await check_tool_call(
        "bash",
        {"command": command},
        _ctx(home),
        judge=judge,
        settings=GuardSettings(),
        forked_judge=judge,
    )
    assert outcome is not None and outcome.blocked
    assert "inside the local-operator state root" in outcome.text
    assert len(judge.prompts) == 1
    brief = judge.prompts[0]
    assert ASK in brief and "NOT consent" in brief and "could not prove" in brief
    # The dummy state-root file is untouched; nothing ran.
    assert (home / ".local-operator" / DUMMY).is_file()


@pytest.mark.asyncio
async def test_proven_desktop_answer_for_the_same_state_root_path_settles_without_a_judge(
    home: Path,
) -> None:
    """Control: only the stamp changed; the path spelling and state-root rank are fine."""
    _ask_log(home, surface="desktop")
    [ask] = prov.unanswered_asks(S)
    assert ask.trusted_answer is True and ask.answer is not None
    assert ask.approved == OPTIONS[0]["label"]

    judge = _Judge()
    command = _command(home)
    outcome = await check_tool_call(
        "bash",
        {"command": command},
        _ctx(home),
        judge=judge,
        settings=GuardSettings(),
        forked_judge=judge,
    )
    assert outcome is None or not outcome.blocked, outcome and outcome.text
    assert judge.prompts == []


@pytest.mark.asyncio
async def test_a_real_no_naming_the_same_path_still_refuses(home: Path) -> None:
    """Negative control: a picked "No, keep …" naming the path is never consent."""
    no_label = f"No, keep ~/.local-operator/{DUMMY}"
    options = [OPTIONS[0], {"label": no_label, "description": "The file stays in place."}]
    _ask_log(home, surface="desktop", answer=no_label, options=options)
    assert prov.verified_ask(S, ASK) is None
    judge = _Judge()
    command = _command(home)
    outcome = await check_tool_call(
        "bash",
        {"command": command},
        _ctx(home),
        judge=judge,
        settings=GuardSettings(),
        forked_judge=judge,
    )
    assert outcome is not None and outcome.blocked
    assert len(judge.prompts) == 1
    assert (home / ".local-operator" / DUMMY).is_file()
