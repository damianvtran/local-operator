"""Explicit ``computer_hud`` tool registered exclusively on :class:`ComputerSession`.

Gives System 2 purposeful control over the on-screen Computer HUD without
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

#: Maximum character length accepted for HUD card body text.
HUD_TEXT_MAX_CHARS: int = 2000
#: Maximum character length accepted for short Computer progress labels.
HUD_STEP_MAX_CHARS: int = 120

#: Inline markdown the HUD would otherwise paint literally. The HUD card is
#: plain text, so ``**10** of 12`` arrives as asterisks around the number. Only
#: INLINE syntax is handled (emphasis, strike, code spans, links, images):
#: block structure (line breaks, list lines) already reads fine as plain text.
#: Emphasis follows CommonMark's flanking rule -- the delimiter must touch
#: non-space text on its inner side -- and ``_``/``*`` emphasis must not sit
#: inside a word, so ``6 * 7 * 8`` and ``snake_case_name`` are left alone.
#:
#: COST IS BOUNDED, because this runs on the event loop (a stall freezes the
#: HUD, Stop and steer): the input is clamped before any regex work (the HUD
#: paints at most ``HUD_TEXT_MAX_CHARS`` anyway), every repeated group has an
#: upper bound so a delimiter that never closes scans a bounded window rather
#: than the rest of the text, code spans are paired by a linear run scan
#: instead of a backtracking pattern, and the unwrap loop has a fixed cap.
#: Unbounded, 10k ``_`` took 5.3 s and 10k backticks 146 s (review M2).
_MD_SPAN_MAX = 400
# Labels and emphasis bodies EXCLUDE their own delimiter, so a scan that
# starts at an opener stops at the next delimiter instead of running a full
# window per opener: ``[[[[``, ``*a *a *a`` and ``_a _a`` all stay linear.
_MD_IMAGE_RE = re.compile(r"!\[([^\[\]\n]{0,400})\]\([^()\s]{0,500}(?:\s+\"[^\"\n]{0,200}\")?\)")
_MD_LINK_RE = re.compile(r"\[([^\[\]\n]{1,400})\]\([^()\s]{0,500}(?:\s+\"[^\"\n]{0,200}\")?\)")
_MD_EMPHASIS_RES: tuple[re.Pattern[str], ...] = (
    re.compile(r"\*\*(?=[^\s*])([^*]{1,%d}?)(?<=[^\s*])\*\*" % _MD_SPAN_MAX),
    re.compile(r"(?<![\w_])__(?=[^\s_])([^_]{1,%d}?)(?<=[^\s_])__(?![\w_])" % _MD_SPAN_MAX),
    re.compile(r"~~(?=[^\s~])([^~]{1,%d}?)(?<=[^\s~])~~" % _MD_SPAN_MAX),
    re.compile(r"(?<![\w*])\*(?=[^\s*])([^*]{1,%d}?)(?<=[^\s*])\*(?![\w*])" % _MD_SPAN_MAX),
    re.compile(r"(?<![\w_])_(?=[^\s_])([^_]{1,%d}?)(?<=[^\s_])_(?![\w_])" % _MD_SPAN_MAX),
)
#: Passes over the whole pattern list: one for the outer delimiter, one for a
#: nested one (``***x***`` -> ``*x*`` -> ``x``; ``**a *b* c**`` unwraps its
#: inner span first, then the outer), one spare. Fixed, never "until stable".
_MD_UNWRAP_PASSES = 3
_MD_BACKTICK_RUN_RE = re.compile(r"`+")
#: Private-use sentinels holding a code span's content while the emphasis and
#: link passes run, so ``**`` INSIDE backticks stays literal text.
_MD_SPAN_OPEN, _MD_SPAN_CLOSE = "\ue000", "\ue001"
_MD_SPAN_TOKEN_RE = re.compile(f"{_MD_SPAN_OPEN}(\\d+){_MD_SPAN_CLOSE}")


def _hold_code_spans(text: str, spans: list[str]) -> str:
    """Swap each code span for a sentinel token, in ONE linear pass.

    A span opens on a run of N backticks and closes on the next run of exactly
    N (CommonMark); a run with no partner stays literal. The partner of every
    run is precomputed right-to-left, so pairing is O(runs), never a rescan.
    """
    runs = [(m.start(), m.end()) for m in _MD_BACKTICK_RUN_RE.finditer(text)]
    if len(runs) < 2:
        return text
    partner: list[int | None] = [None] * len(runs)
    last_by_len: dict[int, int] = {}
    for index in range(len(runs) - 1, -1, -1):
        length = runs[index][1] - runs[index][0]
        partner[index] = last_by_len.get(length)
        last_by_len[length] = index
    pieces: list[str] = []
    cursor = 0
    index = 0
    while index < len(runs):
        close = partner[index]
        if close is None:
            index += 1
            continue
        open_start, open_end = runs[index]
        close_start, close_end = runs[close]
        pieces.append(text[cursor:open_start])
        spans.append(text[open_end:close_start])
        pieces.append(f"{_MD_SPAN_OPEN}{len(spans) - 1}{_MD_SPAN_CLOSE}")
        cursor = close_end
        index = close + 1
    pieces.append(text[cursor:])
    return "".join(pieces)


def plain_hud_text(text: str, *, max_chars: int = 2 * HUD_TEXT_MAX_CHARS) -> str:
    """Return ``text`` with inline markdown reduced to the words it decorates.

    Pure, and applied only to what the HUD paints: the stored transcript keeps
    the model's markdown (the chat view renders it). ``**10** of the 12`` ->
    ``10 of the 12``; ``[Docs](https://x)`` -> ``Docs``; `` `ls` `` -> ``ls``.
    ``text`` is first clamped to ``max_chars`` (twice what the HUD paints, so a
    span cut at the edge still has room to close); the caller clamps again.
    """
    if not text:
        return text
    # Private-use characters supplied by a model must never alias the
    # temporary tokens below (or expand one code span many times).
    text = text[:max_chars].replace(_MD_SPAN_OPEN, "").replace(_MD_SPAN_CLOSE, "")
    spans: list[str] = []
    out = _hold_code_spans(text, spans)
    out = _MD_IMAGE_RE.sub(r"\1", out)
    out = _MD_LINK_RE.sub(r"\1", out)
    for _ in range(_MD_UNWRAP_PASSES):
        before = out
        for pattern in _MD_EMPHASIS_RES:
            out = pattern.sub(r"\1", out)
        if out == before:
            break
    if not spans:
        return out
    return _MD_SPAN_TOKEN_RE.sub(lambda m: spans[int(m.group(1))], out)


class ComputerHudParams(BaseModel):
    """Strict schema for the ``computer_hud`` tool."""

    model_config = ConfigDict(extra="forbid")

    text: str = Field(
        default="",
        max_length=HUD_TEXT_MAX_CHARS,
        description="Concise user-facing Computer card text (1-3 short lines).",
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
    directive: str | None = Field(
        default=None,
        max_length=HUD_TEXT_MAX_CHARS,
        description=(
            "Optional next concrete on-screen step for the reflex loop (published as a "
            "turn-bus directive, e.g. 'click Send in the Slack dialog')."
        ),
    )
    goal: str | None = Field(
        default=None,
        max_length=HUD_TEXT_MAX_CHARS,
        description=(
            "Optional compact multi-step goal handed to the fast System-1 loop: it "
            "plans and runs several on-screen steps toward the goal itself (like "
            "op='command') while you keep thinking, e.g. 'search OpenTable for 2 at "
            "7pm and select the first available slot'."
        ),
    )
    plan_hint: str | None = Field(
        default=None,
        max_length=HUD_STEP_MAX_CHARS,
        description="Optional short plan hint to accompany the directive.",
    )
    action: dict[str, Any] | None = Field(
        default=None,
        description=(
            "Optional structured on-screen action for the directive, using the reflex "
            "decision fields (action_kind plus x/y, text_to_type or keys). The reflex "
            "loop executes it directly; without it the directive text is resolved by a "
            "fast-tier model call."
        ),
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

        # A steer can arrive after the old assistant message was emitted but
        # before its tool is dispatched. Don't stamp that call as a new answer.
        if getattr(live_session, "_pending_hud_steer", None) is not None:
            return ToolResult(
                tool_call_id=tool_call_id,
                tool_name=COMPUTER_HUD_TOOL_NAME,
                content=[TextContent(text=json.dumps({"ok": False, "superseded": True}))],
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
        directive_text = (params.directive or "").strip()
        goal_text = (params.goal or "").strip()
        if directive_text or goal_text:
            # Share the next concrete on-screen step (or a compact multi-step
            # goal the fast loop plans itself) with the reflex loop over the
            # per-conversation turn bus (no-op when no reflex loop is listening).
            publish = getattr(live_session, "publish_turn_directive", None)
            if callable(publish):
                if goal_text:
                    publish(
                        directive_text or goal_text,
                        (params.plan_hint or "").strip(),
                        action=params.action,
                        goal=goal_text,
                    )
                else:
                    publish(
                        directive_text,
                        (params.plan_hint or "").strip(),
                        action=params.action,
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
            "Update the on-screen Local Operator Computer HUD card directly. "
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
