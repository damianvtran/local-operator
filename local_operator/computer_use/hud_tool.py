"""Explicit ``computer_hud`` tool registered exclusively on :class:`ComputerSession`.

Gives System 2 purposeful control over the on-screen Skydive HUD without
leaking raw intermediate tool narration or letting the model forge
``source="system1"`` or backtrack monotonic ``(generation, hud_seq)`` fences.
"""

from __future__ import annotations

import json
import weakref
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError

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

    schema = ComputerHudParams.model_json_schema()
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
    "ComputerHudParams",
    "HUD_STEP_MAX_CHARS",
    "HUD_TEXT_MAX_CHARS",
    "build_computer_hud_tool",
]
