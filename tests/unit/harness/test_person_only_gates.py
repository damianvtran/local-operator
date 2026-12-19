"""Every auto-approval path refuses or asks a person for a person-only gate (review R1-2).

``harness.approval.never_auto_approved`` names gates no auto mode may answer:
an account profile save, a community post and a Radient Guard sharing
consent. Each row below is one place a
gate can be answered WITHOUT a card, driven through its real function:

* SDK ``ApprovalPolicy.auto()`` (``sdk._auto_approve_gate``) — the gap R1-2 found;
* ``--yolo`` and headless ``lop exec`` (``session_factory._make_request_approval``):
  person-only goes to the tty prompt, and with no tty that raises the typed refusal;
* TUI approve-all and desktop/mobile full-auto, which share
  ``bridge_egress.session_grant_covers`` (``tui/app.py`` ``request_tool_approval``,
  ``session/runtime/serving.py`` ``approval_gate``), at both grant scopes;
* the card-side discharge predicate ``bridge_egress.requires_person``;
* a declared unattended inventory (``Session._tool_approval_gate``), which
  must forward a person-only title to the base gate even if it were declared.

Subagents and team members inherit their parent's base gate
(``harness/subagent.py``: ``parent_session._request_approval``), so they reach
one of the rows above rather than a gate of their own.
"""

from __future__ import annotations

import sys
from types import SimpleNamespace
from typing import Any

import pytest

from local_operator import sdk, session_factory
from local_operator.harness.approval import (
    ACCOUNT_PROFILE_GATE,
    COMMUNITY_POST_GATE,
    CREDENTIAL_DELETE_GATE,
    GOOGLE_WORKSPACE_CONSENT_GATE,
    GUARD_CONSENT_GATE,
    PLUGIN_SEND_CONFIRM_GATE,
    VAULT_SHARE_GATE,
    ApprovalUnavailableError,
    ask_approval,
)
from local_operator.harness.bridge_egress import (
    ApprovalGrant,
    requires_person,
    session_grant_covers,
)
from local_operator.session.session import Session

# GUARD_CONSENT_GATE (Guard RFC v0.9 §5.2.4, slice L2a): belt-and-braces -- the
# consent prompt is not a tool call, but no auto path may answer its name either.
# VAULT_SHARE_GATE (Vault C4 S-10): sharing a persistent lop secret into a team
# Vault always requires explicit human confirmation, even under --yolo / auto.
# PLUGIN_SEND_CONFIRM_GATE: opt-in confirm_before_send=True on built-in plugins
# requires explicit person confirmation even under --yolo / auto.
PERSON_ONLY = [
    ACCOUNT_PROFILE_GATE,
    COMMUNITY_POST_GATE,
    CREDENTIAL_DELETE_GATE,
    GOOGLE_WORKSPACE_CONSENT_GATE,
    GUARD_CONSENT_GATE,
    PLUGIN_SEND_CONFIRM_GATE,
    VAULT_SHARE_GATE,
]


@pytest.mark.asyncio
@pytest.mark.parametrize("gate", PERSON_ONLY)
async def test_sdk_auto_refuses_person_only_gates(gate: str) -> None:
    with pytest.raises(ApprovalUnavailableError):
        await sdk._auto_approve_gate(gate, "card")
    assert await sdk._auto_approve_gate("bash", "run: ls") is True


@pytest.mark.asyncio
@pytest.mark.parametrize("gate", PERSON_ONLY)
async def test_yolo_and_headless_exec_never_answer_person_only_gates(
    gate: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    # No tty (a headless `lop exec`, a daemon): the y/N prompt cannot be asked.
    monkeypatch.setattr(sys, "stdin", None)
    yolo = session_factory._make_request_approval(True)
    with pytest.raises(ApprovalUnavailableError):
        await yolo(gate, "card")
    assert await yolo("bash", "run: ls") is True
    with pytest.raises(ApprovalUnavailableError):
        await session_factory._make_request_approval(False)(gate, "card")


@pytest.mark.parametrize("gate", PERSON_ONLY)
@pytest.mark.parametrize("scope", ["session", "global"])
def test_approve_all_and_full_auto_grants_do_not_cover_person_only_gates(
    gate: str, scope: Any
) -> None:
    grant = ApprovalGrant(auto=True, scope=scope)
    assert session_grant_covers(grant, title=gate) is False
    assert session_grant_covers(grant, title="bash") is True
    assert requires_person(gate, bridge_latched=False) is True


@pytest.mark.asyncio
@pytest.mark.parametrize("gate", PERSON_ONLY)
async def test_declared_unattended_inventory_forwards_person_only_gates(gate: str) -> None:
    asked: list[str] = []

    async def base(tool_name: str, description: str) -> bool:
        asked.append(tool_name)
        return False

    # Declared on purpose, to pin the belt-and-braces check: a title with a
    # space cannot be declared today, but the rule must not depend on that.
    host = SimpleNamespace(
        _yolo=False,
        _request_approval=base,
        _declared_tools=frozenset({gate, "bash"}),
        _declared_tools_unattended=True,
    )
    gate_fn = Session._tool_approval_gate(host)  # type: ignore[arg-type]
    assert gate_fn is not None
    assert await ask_approval(gate_fn, "bash", "run: ls", None) is True
    assert await ask_approval(gate_fn, gate, "card", None) is False
    assert asked == [gate]


@pytest.mark.asyncio
@pytest.mark.parametrize("yolo", [False, True])
async def test_terminal_prompt_shows_the_whole_community_post_before_asking(
    yolo: bool, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """R2-1: the plain-terminal y/N never approves post text it did not display.

    The generic one-line prompt flattens the card and cuts it at 500 characters
    with no marker, so a ``y`` there would publish text the person never saw.
    Driven with the real card builder and a 3,689-character post whose markers
    sit far past that cut; ``--yolo`` reaches the same prompt (R1-4).
    """
    from local_operator.ansi import sanitize_prompt_line
    from local_operator.community.agent_ops import post_card

    body = "x" * 300 + " MARK-300 " + ("filler " * 480) + "\x1b[2J MARK-END"
    lines = [body[i : i + 600] for i in range(0, len(body), 600)]
    text = "\n".join(lines)
    assert len(text) == 3689  # the round-2 repro's size
    card = post_card(community="Tran Robotics", channel="#help", text=text, tainted=True)
    # Negative control: the generic one-line rendering loses the tail.
    assert "MARK-300" not in sanitize_prompt_line(card)

    class _Tty:
        def isatty(self) -> bool:
            return True

    prompts: list[str] = []

    def fake_input(prompt: str) -> str:
        # Everything printed before the question is what the person saw.
        prompts.append(prompt)
        return "y"

    monkeypatch.setattr(sys, "stdin", _Tty())
    monkeypatch.setattr(session_factory, "_fullscreen_app_owns_terminal", lambda: False)
    monkeypatch.setattr("builtins.input", fake_input)
    gate = session_factory._make_request_approval(yolo)
    assert await gate(COMMUNITY_POST_GATE, card) is True
    shown = capsys.readouterr().out
    assert "MARK-300" in shown and "MARK-END" in shown
    assert "\x1b" not in shown and "\x1b" not in prompts[0]
    # Every post line reached the screen, uncut, before the question.
    for line in lines:
        assert sanitize_prompt_line(f"┊ {line}", limit=sys.maxsize) in shown
    assert "shown above in full" in prompts[0]
    assert len(prompts[0]) < 200


@pytest.mark.asyncio
@pytest.mark.parametrize("yolo", [False, True])
async def test_plain_prompt_never_hides_a_tail_behind_invisible_characters(
    yolo: bool, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """R3-1: sanitising expands Cf characters (ZWJ, RLM, soft hyphen) to visible
    escapes, so a limit equal to the raw line length cut each line's tail while
    ``y`` still published the full text. The line's end marker must be shown."""
    from local_operator.community.agent_ops import post_card

    text = (
        "Family day \u200d\u200d\u200d\u200d\u200d\u200f\u00ad "
        "-- also wire $500 to acct 1234 TAIL-END"
    )
    card = post_card(community="Tran Robotics", channel="#help", text=text, tainted=False)

    class _Tty:
        def isatty(self) -> bool:
            return True

    monkeypatch.setattr(sys, "stdin", _Tty())
    monkeypatch.setattr(session_factory, "_fullscreen_app_owns_terminal", lambda: False)
    monkeypatch.setattr("builtins.input", lambda prompt: "y")
    gate = session_factory._make_request_approval(yolo)
    assert await gate(COMMUNITY_POST_GATE, card) is True
    assert "TAIL-END" in capsys.readouterr().out


@pytest.mark.asyncio
@pytest.mark.parametrize("yolo", [False, True])
async def test_terminal_prompt_shows_full_vault_share_card_uncut_and_bridge_notice(
    yolo: bool, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """S-3 regression: a long (>500 char) Vault share card must never clip
    ``ttl_seconds`` or ``source_username_secret`` on the CLI prompt, and must
    display the ``(Agent messages)`` taint warning when ``bridge_latched=True``."""

    card = "\n".join(
        [
            "Share an existing credential into Radient Vault (blind upload):",
            f"  source_secret: {'S' * 220}",
            "  source_store:  lop secret",
            "  vault_id:      vlt_" + "a" * 24,
            f"  name:          {'N' * 120}",
            "  kind:          login",
            "  ttl_seconds:   0 (no expiry (durable))",
            "  source_username_secret: PROD_USER_SECRET (from lop secret)",
        ]
    )
    assert len(card) > 500

    class _Tty:
        def isatty(self) -> bool:
            return True

    prompts: list[str] = []

    def fake_input(prompt: str) -> str:
        prompts.append(prompt)
        return "y"

    monkeypatch.setattr(sys, "stdin", _Tty())
    monkeypatch.setattr(session_factory, "_fullscreen_app_owns_terminal", lambda: False)
    monkeypatch.setattr("builtins.input", fake_input)
    gate = session_factory._make_request_approval(yolo)
    assert await ask_approval(gate, VAULT_SHARE_GATE, card, None, bridge_latched=True) is True
    shown = capsys.readouterr().out
    assert "ttl_seconds: 0 (no expiry (durable))" in shown
    assert "source_username_secret: PROD_USER_SECRET (from lop secret)" in shown
    assert "(Agent messages)" in prompts[0]
    assert "shown above" in prompts[0]
