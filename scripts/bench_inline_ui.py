"""Cross-model inline-UI adoption benchmark through the real harness path.

Runs a real Session turn for each (model, prompt) pair on an explicit checkout
(--repo) with `input_surface="desktop"` and `inline_ui=True`, exactly as the
desktop viewer advertises. Outputs scalar results only (no credentials).

Usage:
  PYTHONPATH=<repo> python scripts/bench_inline_ui.py --repo <repo> --output <dir>
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import shutil
import sys
import tempfile
import time
import uuid
from pathlib import Path
from typing import Any

parser = argparse.ArgumentParser()
parser.add_argument("--repo", required=True, help="Checkout whose local_operator package to run")
parser.add_argument("--output", required=True)
parser.add_argument("--models", default="", help="Comma-separated provider/model ids")
parser.add_argument("--prompts", default="", help="Comma-separated prompt ids")
parser.add_argument("--timeout", type=float, default=240.0)
parser.add_argument("--repeat", type=int, default=1)
args = parser.parse_args()

REPO = Path(args.repo).resolve()
sys.path.insert(0, str(REPO))
import local_operator  # noqa: E402

assert Path(local_operator.__file__).resolve().is_relative_to(REPO), local_operator.__file__

from local_operator.harness.types import (  # noqa: E402
    AgentTool,
    ToolContext,
    ToolResult,
)
from local_operator.model.configure import (  # noqa: E402
    build_model_spec,
    create_stream_fn,
)
from local_operator.prompts_api import build_system_blocks  # noqa: E402
from local_operator.providers.auth_store import AuthStore  # noqa: E402
from local_operator.session.inline_ui_text import (  # noqa: E402
    INLINE_UI_V1,
    project_inline_ui,
)
from local_operator.session.session import Session  # noqa: E402
from local_operator.session.transcript import Transcript  # noqa: E402
from local_operator.tools.registry import create_tools  # noqa: E402

DEFAULT_MODELS = [
    "openrouter/deepseek/deepseek-v4.1-flash-1214",
    "openrouter/mistralai/mistral-5-flash",
    "openrouter/openai/gpt-6.3-astra",
    "openrouter/google/gemini-4-neon",
    "openrouter/anthropic/claude-opus-5.6",
]

PROMPTS: dict[str, dict[str, Any]] = {
    "benchmark": {
        "text": (
            "Here is the Artificial Analysis Intelligence Index v5.1.1 (max effort, "
            "Dec 24, 2026), in index points:\n\n"
            "Claude Opus 5.6: 78.4\nClaude Fable 5.2: 74.0\nGPT-6.3 Astra: 72.0\n"
            "Gemini 4 Neon: 68.0\nGemini Helium: 64.0\nClaude Opus 5.5: 62.0\n"
            "GPT-6.2 Sol: 60.0\nKimi K3.2 Flash: 44.0\nKimi K3.1 Pro: 42.0\n"
            "MiniMax M4: 41.0\nDeepSeek V4.1 Flash 1214: 38.0\n\n"
            "How does Kimi K3.2 Flash compare to the others?"
        ),
        "expect_visual": True,
        "expect_highlight": "Kimi K3.2 Flash",
    },
    "trend": {
        "text": (
            "Quarterly revenue (USD, millions) by region:\n\n"
            "Q1 2026: North America 42, Europe 28, APAC 15, LATAM 7\n"
            "Q2 2026: North America 45, Europe 30, APAC 19, LATAM 8\n"
            "Q3 2026: North America 44, Europe 33, APAC 26, LATAM 9\n"
            "Q4 2026: North America 48, Europe 35, APAC 34, LATAM 11\n\n"
            "Summarize the 2026 trend and say how APAC compares with the other regions."
        ),
        "expect_visual": True,
        "expect_highlight": None,
    },
    "table": {
        "text": (
            "Give me a table comparing these three hosting plans for a small team:\n\n"
            "Hobby: $0/month, 2 vCPU, 4 GB RAM, 1 project, community support\n"
            "Team: $49/month, 8 vCPU, 32 GB RAM, 20 projects, email support, SSO\n"
            "Enterprise: custom pricing, dedicated cluster, unlimited projects, "
            "24/7 support, SSO, audit logs\n\n"
            "Which plan should a 10-person team pick if they need SSO and audit logs?"
        ),
        "expect_visual": True,
        "expect_highlight": None,
        "expect_inline_table": True,
    },
    "control": {
        "text": "In two sentences, what is a mutex?",
        "expect_visual": False,
        "expect_highlight": None,
    },
}

FENCE_RE = re.compile(r"```lop-ui\b")


def split_model(selector: str) -> tuple[str, str]:
    provider, _, model = selector.partition("/")
    return provider, model


def last_assistant_text(events: list[Any]) -> tuple[str, int | None]:
    text = ""
    version: int | None = None
    for event in events:
        if type(event).__name__ != "MessageEndEvent":
            continue
        message = getattr(event, "message", None)
        if message is None or getattr(message, "role", None) != "assistant":
            continue
        blocks = getattr(message, "content", None) or []
        parts: list[str] = []
        for block in blocks:
            value = getattr(block, "text", None)
            if isinstance(value, str):
                parts.append(value)
        text = "".join(parts)
        version = getattr(message, "_inline_ui_source_version", None)
    return text, version


def score(
    text: str, tool_calls: list[dict[str, Any]], spec: dict[str, Any], version: int | None = None
) -> dict[str, Any]:
    projection = project_inline_ui(
        text, streaming=False, source_version=1, capabilities=frozenset({INLINE_UI_V1})
    )
    widgets = [w["payload"] for w in projection.get("inline_ui", {}).get("widgets", [])]
    types = [w.get("type") for w in widgets]
    highlights: list[Any] = []
    for widget in widgets:
        if "highlight" in widget:
            highlights.extend(widget["highlight"] if isinstance(widget["highlight"], list) else [])
        if "highlightSeries" in widget:
            highlights.extend(
                widget["highlightSeries"] if isinstance(widget["highlightSeries"], list) else []
            )
    read_guide = any(
        call.get("tool") == "read" and "guide://inline-ui" in json.dumps(call.get("args", {}))
        for call in tool_calls
    )
    expected_highlight = spec.get("expect_highlight")
    out: dict[str, Any] = {
        "fences": len(FENCE_RE.findall(text)),
        "valid_widgets": len(widgets),
        "types": types,
        "highlight_used": bool(highlights),
        "highlight_items": highlights,
        "read_guide": read_guide,
        "reply_chars": len(text),
        "source_version": version,
        "rendered": bool(widgets) and version == 1,
    }
    if expected_highlight is not None:
        out["highlight_target_correct"] = expected_highlight in highlights
    if spec.get("expect_inline_table"):
        out["inline_table_used"] = "table" in types
    verdict_visual = bool(widgets)
    if spec.get("expect_visual") is False:
        out["ok"] = not widgets
    else:
        out["ok"] = verdict_visual
    return out


async def run_case(
    selector: str, prompt_id: str, spec: dict[str, Any], output: Path, timeout: float
) -> dict[str, Any]:
    provider, model_id = split_model(selector)
    root = Path(tempfile.mkdtemp(prefix=f"lop-inlineui-{prompt_id}-"))
    workspace = root / "workspace"
    workspace.mkdir()
    (root / "config").mkdir()
    os.environ["LOCAL_OPERATOR_CONFIG_DIR"] = str(root / "config")
    auth = AuthStore(Path.home() / ".local-operator" / "auth.db")
    session_id = f"inlineui-{prompt_id}-{uuid.uuid4().hex[:8]}"
    settings = {
        "retry": {"enabled": False, "usageAwareFallback": False, "usageAwareAccountPick": False},
        "providers": {},
        "effort": {"auto": False},
    }
    stream = create_stream_fn(auth, settings, session_id=session_id)
    model_spec = build_model_spec(provider, model_id).model_copy(update={"max_output_tokens": 4096})
    tool_calls: list[dict[str, Any]] = []
    events: list[Any] = []
    started = time.monotonic()
    failure: str | None = None
    session = None
    try:
        from local_operator.guides.discovery import (
            discover_guides,
            guides_available,
            make_guide_resolver,
        )

        guides = guides_available(discover_guides(), None)
        guide_resolver = make_guide_resolver({guide.name: guide for guide in guides})
        tools = create_tools(
            ToolContext(
                cwd=str(workspace),
                session_id=session_id,
                resolve_internal_url=guide_resolver,
            ),
            enabled=["read", "write", "edit", "bash", "eval", "glob", "grep"],
        )

        async def _unused_ask(
            _call_id: str,
            _args: dict[str, Any],
            _signal: Any,
            _on_update: Any,
            _context: ToolContext,
        ) -> ToolResult:
            # The system prompt advertises the real desktop ask gate; the
            # benchmark never answers it and keeps the run unattended.
            return ToolResult(tool_call_id=_call_id, tool_name="ask", is_error=True)

        prompt_tools = [
            *tools,
            AgentTool(
                name="ask",
                description="Ask the operator to decide.",
                parameters={"type": "object", "properties": {}},
                execute=_unused_ask,
            ),
        ]
        blocks = build_system_blocks(
            prompt_tools,
            "",
            "A synthetic benchmark workspace. Operate only inside the current directory.",
            "2026-12-24",
            interactive=True,
        )
        session = Session(
            model=model_spec,
            stream_fn=stream,
            tools=prompt_tools,
            transcript=Transcript(root / "transcript"),
            session_id=session_id,
            cwd=str(workspace),
            yolo=True,
            system_blocks_provider=lambda: blocks,
            skill_resolver=guide_resolver,
        )
        session.subscribe(events.append)
        await asyncio.wait_for(
            session.prompt(spec["text"], input_surface="desktop", inline_ui=True), timeout=timeout
        )
    except Exception as exc:  # noqa: BLE001
        failure = f"{type(exc).__name__}: {str(exc)[:200]}"
    finally:
        if session is not None:
            try:
                await asyncio.wait_for(session.dispose(), timeout=10)
            except Exception:  # noqa: BLE001
                pass
        try:
            await stream.close()
        except Exception:  # noqa: BLE001
            pass
        auth.close()
    elapsed = time.monotonic() - started
    for event in events:
        if type(event).__name__ == "ToolExecutionStartEvent":
            tool_calls.append(
                {"tool": getattr(event, "tool_name", None), "args": getattr(event, "args", {})}
            )
    text, version = last_assistant_text(events)
    scored = (
        score(text, tool_calls, spec, version) if text else {"ok": False, "error": "empty reply"}
    )
    result = {
        "model": selector,
        "prompt": prompt_id,
        "failure": failure,
        "elapsed_s": round(elapsed, 2),
        "tool_calls": [
            {"tool": call.get("tool"), "args_preview": str(call.get("args"))[:160]}
            for call in tool_calls
        ],
        "score": scored,
        "reply_preview": text[:1200],
    }
    path = output / f"{selector.replace('/', '_')}--{prompt_id}.json"
    path.write_text(json.dumps(result, indent=2))
    shutil.rmtree(root, ignore_errors=True)
    return result


async def main() -> None:
    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    models = [m.strip() for m in args.models.split(",") if m.strip()] or DEFAULT_MODELS
    prompt_ids = [p.strip() for p in args.prompts.split(",") if p.strip()] or list(PROMPTS)
    results = []
    for repeat in range(args.repeat):
        for selector in models:
            for prompt_id in prompt_ids:
                result = await run_case(
                    selector, prompt_id, PROMPTS[prompt_id], output, args.timeout
                )
                results.append(result)
                print(
                    f"{selector} :: {prompt_id} :: ok={result['score'].get('ok')} "
                    f"valid={result['score'].get('valid_widgets', 0)} "
                    f"types={result['score'].get('types')} "
                    f"highlight={result['score'].get('highlight_items')} "
                    f"guide={result['score'].get('read_guide')} "
                    f"fail={result['failure']} ({result['elapsed_s']}s)",
                    flush=True,
                )
    summary = {
        "repo": str(REPO),
        "model_count": len(models),
        "prompt_count": len(prompt_ids),
        "ok": sum(1 for r in results if r["score"].get("ok")),
        "total": len(results),
        "rows": [
            {
                "model": r["model"],
                "prompt": r["prompt"],
                "score": r["score"],
                "failure": r["failure"],
            }
            for r in results
        ],
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps({"ok": summary["ok"], "total": summary["total"]}))


asyncio.run(main())
