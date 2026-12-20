"""Explicit ``computer_hud`` tool registered exclusively on :class:`ComputerSession`.

Gives System 2 purposeful control over the on-screen Skydive HUD without
leaking raw intermediate tool narration or letting the model forge
``source="system1"`` or backtrack monotonic ``(generation, hud_seq)`` fences.
"""

from __future__ import annotations

import json
import re
import weakref
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from local_operator.harness.intent import apply_intent_schema
from local_operator.harness.types import (
    AgentTool,
    ComputerHudMode,
    ComputerHudState,
    TextContent,
    ToolResult,
)

#: The tool's wire name. Every :class:`ToolResult` this tool returns carries it
#: as ``tool_name``: the history row is built from the result, and Gemini's
#: ``functionResponse.name`` is REQUIRED -- a nameless row is rejected with HTTP
#: 400 ``REQUIRED_FIELD_MISSING`` on every later request of the session, which
#: is how one ``computer_hud`` call left Vertex System 2 turns silently empty.
COMPUTER_HUD_TOOL_NAME = "computer_hud"

#: Inline markdown the HUD would otherwise paint literally. The HUD card is
#: plain text, so ``**10** of 12`` arrives as asterisks around the number. Only
#: INLINE syntax is handled (emphasis, strike, code spans, links, images):
#: block structure (line breaks, list lines) already reads fine as plain text.
#: Emphasis follows CommonMark's flanking rule -- the delimiter must touch
#: non-space text on its inner side -- and ``_``/``*`` emphasis must not sit
#: inside a word, so ``6 * 7 * 8`` and ``snake_case_name`` are left alone.
_MD_CODE_SPAN_RE = re.compile(r"(`+)(.+?)\1", re.DOTALL)
_MD_IMAGE_RE = re.compile(r"!\[([^\]\n]*)\]\([^)\s]*(?:\s+\"[^\"\n]*\")?\)")
_MD_LINK_RE = re.compile(r"\[([^\]\n]+)\]\([^)\s]*(?:\s+\"[^\"\n]*\")?\)")
_MD_EMPHASIS_RES: tuple[re.Pattern[str], ...] = (
    re.compile(r"\*\*(?=\S)(.+?)(?<=\S)\*\*", re.DOTALL),
    re.compile(r"(?<![\w_])__(?=\S)(.+?)(?<=\S)__(?![\w_])", re.DOTALL),
    re.compile(r"~~(?=\S)(.+?)(?<=\S)~~", re.DOTALL),
    re.compile(r"(?<![\w*])\*(?=[^\s*])(.+?)(?<=[^\s*])\*(?![\w*])", re.DOTALL),
    re.compile(r"(?<![\w_])_(?=[^\s_])(.+?)(?<=[^\s_])_(?![\w_])", re.DOTALL),
)
#: Private-use sentinels holding a code span's content while the emphasis and
#: link passes run, so ``**`` INSIDE backticks stays literal text.
_MD_SPAN_OPEN, _MD_SPAN_CLOSE = "\ue000", "\ue001"
_MD_SPAN_TOKEN_RE = re.compile(f"{_MD_SPAN_OPEN}(\\d+){_MD_SPAN_CLOSE}")


def plain_hud_text(text: str) -> str:
    """Return ``text`` with inline markdown reduced to the words it decorates.

    Pure, and applied only to what the HUD paints: the stored transcript keeps
    the model's markdown (the chat view renders it). ``**10** of the 12`` ->
    ``10 of the 12``; ``[Docs](https://x)`` -> ``Docs``; `` `ls` `` -> ``ls``.
    """
    if not text:
        return text
    spans: list[str] = []

    def _hold_span(match: re.Match[str]) -> str:
        spans.append(match.group(2))
        return f"{_MD_SPAN_OPEN}{len(spans) - 1}{_MD_SPAN_CLOSE}"

    out = _MD_CODE_SPAN_RE.sub(_hold_span, text)
    out = _MD_IMAGE_RE.sub(r"\1", out)
    out = _MD_LINK_RE.sub(r"\1", out)
    for pattern in _MD_EMPHASIS_RES:
        # Repeat until stable so nested emphasis (``***x***``) unwraps fully.
        previous = None
        while previous != out:
            previous = out
            out = pattern.sub(r"\1", out)
    return _MD_SPAN_TOKEN_RE.sub(lambda m: spans[int(m.group(1))], out)


#: Maximum character length accepted for HUD card body text.
HUD_TEXT_MAX_CHARS: int = 2000
#: Maximum character length accepted for short Skydive progress labels.
HUD_STEP_MAX_CHARS: int = 120


class ComputerHudParams(BaseModel):
    """Strict schema for the ``computer_hud`` tool."""

    model_config = ConfigDict(extra="forbid")

    text: str = Field(
        default="",
        max_length=HUD_TEXT_MAX_CHARS,
        description="Concise user-facing Skydive card text (1-3 short lines).",
    )
    state: ComputerHudState = Field(
        default="answering",
        description="HUD lifecycle state (non-terminal states keep the live turn active).",
    )
    step: str | None = Field(
        default=None,
        max_length=HUD_STEP_MAX_CHARS,
        description="Short 2-5 word progress label (e.g. 'Opening Slack', 'Checking with Aida').",
    )
    speak: bool = Field(
        default=False,
        description="Hint to speak this update through the server voice path when active.",
    )
    mode: ComputerHudMode = Field(
        default="replace",
        description="How to apply text onto the current turn's HUD card.",
    )


def build_computer_hud_tool(session: Any) -> AgentTool:
    """Build the session-bound ``computer_hud`` tool for one :class:`ComputerSession`.

    Holds a weak reference to ``session`` so registering this tool in
    ``session._tools`` never creates a strong reference cycle (arch spec Fix #7).
    """

    # ``ComputerSession`` attaches this tool directly, bypassing ``create_tools``
    # (the one place builtin tools get the optional ``i`` intent declared). The
    # model sends ``i`` on every call because every other tool advertises it,
    # and under ``extra="forbid"`` an undeclared ``i`` failed validation -- the
    # card never painted. Declaring it the shared way lets the loop lift it off
    # before validation (``intent_is_injected``), exactly as for ``computer``.
    schema = apply_intent_schema(ComputerHudParams.model_json_schema())
    session_ref = weakref.ref(session)

    async def _execute(
        tool_call_id: str,
        raw_params: dict[str, Any],
        signal: Any = None,
        on_update: Any = None,
        call_context: Any = None,
    ) -> ToolResult:
        del signal, on_update, call_context
        live_session = session_ref()
        if live_session is None or getattr(live_session, "_disposed", False):
            return ToolResult(
                tool_call_id=tool_call_id,
                tool_name=COMPUTER_HUD_TOOL_NAME,
                content=[
                    TextContent(
                        text=json.dumps({"ok": False, "error": "computer session disposed"})
                    )
                ],
                is_error=True,
            )
        try:
            params = ComputerHudParams.model_validate(raw_params or {})
        except ValidationError as exc:
            return ToolResult(
                tool_call_id=tool_call_id,
                tool_name=COMPUTER_HUD_TOOL_NAME,
                content=[
                    TextContent(
                        text=json.dumps(
                            {"ok": False, "error": f"invalid computer_hud params: {exc}"}
                        )
                    )
                ],
                is_error=True,
            )

        # Host unconditionally stamps source="system2", turn_id, generation, and
        # monotonic hud_seq; the model can never forge system1 or backtrack seq.
        event = live_session.emit_hud_display(
            text=params.text,
            state=params.state,
            step=params.step,
            speak=params.speak,
            mode=params.mode,
            source="system2",
        )
        return ToolResult(
            tool_call_id=tool_call_id,
            tool_name=COMPUTER_HUD_TOOL_NAME,
            content=[
                TextContent(
                    text=json.dumps(
                        {
                            "ok": True,
                            "hud_seq": event.hud_seq,
                        }
                    )
                )
            ],
            is_error=False,
        )

    return AgentTool(
        name=COMPUTER_HUD_TOOL_NAME,
        label="Computer HUD",
        description=(
            "Update the on-screen Local Operator Computer Skydive HUD card directly. "
            "Use for crisp progress cues ('Opening Calendar', 'Checking with Aida'), "
            "concise 1-3 line final answers (state='done'), or clean delegation status "
            "(state='delegated')."
        ),
        parameters=schema,
        execute=_execute,
        approval_tier="read",
    )


__all__ = [
    "COMPUTER_HUD_TOOL_NAME",
    "plain_hud_text",
    "ComputerHudParams",
    "HUD_STEP_MAX_CHARS",
    "HUD_TEXT_MAX_CHARS",
    "build_computer_hud_tool",
]
