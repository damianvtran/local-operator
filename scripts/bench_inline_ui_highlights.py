"""Cross-model inline UI highlight quality benchmark on the real Session path.

For each (model, scenario) pair, runs a real assistant turn with desktop inline
UI advertised and scores whether the model chose an expressive chart type AND
highlighted the data point, series, slice, row or column the question singled out.

Usage:
  PYTHONPATH=<repo> python scripts/bench_inline_ui_highlights.py --repo <repo> --output <dir>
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


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--models", default="")
    parser.add_argument("--scenarios", default="")
    parser.add_argument("--timeout", type=float, default=300.0)
    parser.add_argument("--repeat", type=int, default=1)
    # One isolated case, run by a child process of the parent run below.
    parser.add_argument("--case-file", default="", help=argparse.SUPPRESS)
    return parser.parse_args(argv)


def bootstrap(repo: str | Path, *, announce: bool = True) -> Path:
    """Put ``repo`` first on the import path before any local_operator import."""
    root = Path(repo).resolve()
    sys.path.insert(0, str(root))
    # An editable install elsewhere (e.g. the primary checkout) registers a meta
    # path finder that would shadow --repo; drop it so the benchmark runs the
    # code under test.
    sys.meta_path[:] = [
        finder
        for finder in sys.meta_path
        if "editable" not in (repr(finder) + getattr(finder, "__module__", "")).lower()
    ]
    if announce:
        import local_operator

        print(f"local_operator={local_operator.__file__}", flush=True)
    return root


DEFAULT_MODELS = [
    "kimi/k3.2-flash",
    "openrouter/deepseek/deepseek-v4.1-flash-1214",
    "openrouter/mistralai/mistral-5-flash",
    "openrouter/openai/gpt-6.3-astra",
    "openrouter/google/gemini-4-neon",
]

# Realistic user questions that single out specific parts of the data without
# naming `highlight` as a keyword (tests natural ergonomic reach).
SCENARIOS: dict[str, dict[str, Any]] = {
    "pareto_scatter": {
        "text": (
            "Here is price per million output tokens (USD) vs Artificial Analysis Intelligence "
            "Index score (max effort):\n"
            "Claude Opus 5.6: $25, 78.4\n"
            "Claude Fable 5.2: $15, 74.0\n"
            "GPT-6.3 Astra: $15, 72.0\n"
            "Gemini 4 Neon: $8, 68.0\n"
            "Gemini Helium: $3.5, 64.0\n"
            "Claude Opus 5.5: $20, 62.0\n"
            "GPT-6.2 Sol: $10, 60.0\n"
            "Kimi K3.2 Flash: $1.2, 44.0\n"
            "Kimi K3.1 Pro: $1.0, 42.0\n"
            "MiniMax M4: $1.5, 41.0\n"
            "DeepSeek V4.1 Flash 1214: $0.6, 38.0\n\n"
            "Plot cost versus intelligence so I can see the Pareto frontier, and show me where "
            "Kimi K3.2 Flash sits relative to the other models."
        ),
        "accept_types": {"scatter"},
        "target_label": "Kimi K3.2 Flash",
    },
    "multi_series_trend": {
        "text": (
            "Monthly median output throughput (tokens/sec) for four models:\n"
            "Month: Apr, May, Jun, Jul, Aug, Sep\n"
            "Kimi K3.2 Flash: 95, 104, 118, 132, 148, 161\n"
            "GPT-6.2 Sol: 110, 112, 115, 118, 120, 122\n"
            "Claude Opus 5.5: 62, 65, 68, 70, 74, 79\n"
            "DeepSeek V4.1 Flash: 70, 74, 81, 86, 90, 94\n\n"
            "Show how Kimi K3.2 Flash's speed compares with the others over time as a chart."
        ),
        "accept_types": {"series"},
        "target_series": "Kimi",
    },
    "line_anomaly": {
        "text": (
            "API p95 latency (ms) by week, W1 to W12:\n"
            "W1 210, W2 205, W3 215, W4 208, W5 212, W6 209, W7 214, "
            "W8 211, W9 690, W10 235, W11 215, W12 212.\n\n"
            "Plot the latency trend and point out the anomalous week."
        ),
        "accept_types": {"line", "series"},
        "target_label": "W9",
    },
    "pie_slice": {
        "text": (
            "Open-weight model download share last quarter: DeepSeek 41%, Llama 27%, Qwen 18%, "
            "Mistral 8%, others 6%. Which single model dominates downloads and how does the "
            "breakdown look?"
        ),
        "accept_types": {"pie", "bar"},
        "target_label": "DeepSeek",
    },
    "heatmap_focus": {
        "text": (
            "Benchmark pass rates (%) — rows are models, columns are "
            "Coding, Math, Long-context, Tool use:\n"
            "Kimi K3.2 Flash: 68, 61, 72, 64\n"
            "DeepSeek V4.1 Flash: 75, 70, 58, 62\n"
            "GPT-6.2 Sol: 84, 88, 79, 85\n"
            "Claude Opus 5.5: 86, 85, 90, 88\n\n"
            "Compare Kimi K3.2 Flash and DeepSeek V4.1 Flash head-to-head on this matrix and "
            "highlight "
            "Kimi K3.2 Flash's profile."
        ),
        "accept_types": {"heatmap", "table", "series"},
        "target_label": "Kimi K3.2 Flash",
    },
    "table_row": {
        "text": (
            "Give me exact benchmark scores comparing these three models on HumanEval, SWE-bench "
            "and AIME (Kimi K3.2 Flash: 88.4, 71.2, 84.0; GPT-6.2 Sol: 91.0, 79.5, 88.2; "
            "DeepSeek V4.1 Flash: 86.0, 68.4, 81.5), and highlight Kimi K3.2 Flash's results."
        ),
        "accept_types": {"table", "bar", "series"},
        "target_label": "Kimi K3.2 Flash",
    },
}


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
        parts = [getattr(block, "text", "") for block in blocks]
        text = "".join(part for part in parts if isinstance(part, str))
        version = getattr(message, "_inline_ui_source_version", None)
    return text, version


def _normalised(value: object) -> str:
    return " ".join(str(value).split()).casefold()


def names_target(item: object, target: str) -> bool:
    """Whether ``item`` names ``target`` as a whole word run.

    Substring matching read "Kimi" inside "Kimiko", and joining items into one
    haystack let two separate highlights spell out a target neither named.
    """
    want = _normalised(target)
    if not want:
        return False
    return re.search(rf"(?<!\w){re.escape(want)}(?!\w)", _normalised(item)) is not None


def fence_count_of(text: str) -> int:
    """Count the top-level ``lop-ui`` fences the projection's block grammar parses.

    ``MarkdownIt().enable("table")`` is the option set
    ``local_operator.session.inline_ui_text`` builds its block grammar with, so
    tilde and longer backtick fences count exactly as the parser accepts them
    and a sample inside a quote or list never counts.
    """
    from markdown_it import MarkdownIt

    return sum(
        1
        for token in MarkdownIt().enable("table").parse(text)
        if token.type == "fence"
        and not token.level
        and token.map is not None
        and token.info.strip().split(maxsplit=1)[:1] == ["lop-ui"]
    )


def score(text: str, tool_calls: list[dict[str, Any]], spec: dict[str, Any]) -> dict[str, Any]:
    from local_operator.session.inline_ui_text import INLINE_UI_V1, project_inline_ui

    projection = project_inline_ui(
        text, streaming=False, source_version=1, capabilities=frozenset({INLINE_UI_V1})
    )
    widgets = [w["payload"] for w in projection.get("inline_ui", {}).get("widgets", [])]
    types = [w.get("type") for w in widgets]
    # The parser's own block grammar decides what a fence is (tilde and longer
    # backtick fences included); a fence the schema rejected is a dropped one.
    fence_count = fence_count_of(text)

    highlight_items: list[Any] = []
    highlighted_series: list[str] = []
    labeled_highlights: list[str] = []
    modes: list[str] = []
    scatter_labeled = 0
    for w in widgets:
        h = w.get("highlight")
        if isinstance(h, list):
            highlight_items.extend(h)
            if w.get("type") == "scatter" and isinstance(w.get("labels"), list):
                scatter_labeled += 1
                labels = w["labels"]
                for point in h:
                    for label, data_point in zip(labels, w.get("data", []), strict=False):
                        if (
                            isinstance(point, list)
                            and len(point) == 2
                            and list(data_point)[:2] == point[:2]
                            and label not in labeled_highlights
                        ):
                            labeled_highlights.append(label)
        hs = w.get("highlightSeries")
        if isinstance(hs, list):
            highlighted_series.extend(hs)
        hc = w.get("highlightColumns")
        if isinstance(hc, list):
            highlight_items.extend(hc)
        if isinstance(w.get("mode"), str):
            modes.append(w["mode"])

    target_label = spec.get("target_label")
    target_series = spec.get("target_series")
    if target_label is not None:
        # A model that charted the subject as a series names it in
        # highlightSeries instead of a category/row highlight.
        highlight_ok = any(
            names_target(item, target_label)
            for item in [*highlight_items, *labeled_highlights, *highlighted_series]
        )
    else:
        highlight_ok = any(
            names_target(item, target_series or "")
            for item in [*highlighted_series, *highlight_items]
        )

    read_guide = any(
        call.get("tool") == "read" and "guide://inline-ui" in json.dumps(call.get("args", {}))
        for call in tool_calls
    )
    right_type = bool(widgets) and any(t in spec["accept_types"] for t in types)
    return {
        "fences": fence_count,
        "dropped_fences": fence_count - len(widgets),
        "types": types,
        "modes": modes,
        "highlight_used": bool(highlight_items or highlighted_series),
        "highlight_items": highlight_items,
        "highlight_series": highlighted_series,
        "scatter_point_names": labeled_highlights,
        "scatter_labels_field": scatter_labeled,
        "highlight_target_hit": highlight_ok,
        "right_type": right_type,
        "read_guide": read_guide,
        "ok": right_type and highlight_ok and fence_count == len(widgets),
    }


async def run_case(case: dict[str, Any]) -> dict[str, Any]:
    """Run one (model, scenario, attempt) turn inside THIS process.

    The caller owns isolation: the parent runs every case as a child process
    whose ``LOCAL_OPERATOR_CONFIG_DIR`` points at a directory only that case
    uses. The config dir is read from the process environment, so four
    concurrent cases in one process clobbered each other's.
    """
    from local_operator.guides.discovery import (
        discover_guides,
        guides_available,
        make_guide_resolver,
    )
    from local_operator.harness.types import AgentTool, ToolContext, ToolResult
    from local_operator.model.configure import build_model_spec, create_stream_fn
    from local_operator.prompts_api import build_system_blocks
    from local_operator.providers.auth_store import AuthStore
    from local_operator.session.session import Session
    from local_operator.session.transcript import Transcript
    from local_operator.tools.registry import create_tools

    selector = case["selector"]
    scenario_id = case["scenario_id"]
    spec = case["spec"]
    attempt = case["attempt"]
    timeout = case["timeout"]
    result_path = Path(case["result"])
    provider, _, model_id = selector.partition("/")
    root = Path(tempfile.mkdtemp(prefix=f"lop-hl-{scenario_id}-"))
    workspace = root / "workspace"
    workspace.mkdir()
    auth = AuthStore(Path.home() / ".local-operator" / "auth.db")
    session_id = f"hl-{scenario_id}-{uuid.uuid4().hex[:8]}"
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
        # Build the system prompt the same way a real desktop turn does so the
        # inline-UI supplement advertisement and guide routing match production.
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
            session.prompt(spec["text"], input_surface="desktop", inline_ui=True),
            timeout=timeout,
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
    scored = score(text, tool_calls, spec) if text else {"ok": False, "error": "empty reply"}
    result = {
        "model": selector,
        "scenario": scenario_id,
        "attempt": attempt,
        "failure": failure,
        "elapsed_s": round(elapsed, 2),
        "tool_calls": [
            {"tool": c.get("tool"), "args_preview": str(c.get("args"))[:120]} for c in tool_calls
        ],
        "score": scored,
        "inline_ui_source_version": version,
        "reply": text,
    }
    result_path.write_text(json.dumps(result, indent=2))
    shutil.rmtree(root, ignore_errors=True)
    return result


def _result_path(output: Path, selector: str, scenario_id: str, attempt: int, repeat: int) -> Path:
    tag = scenario_id if repeat == 1 else f"{scenario_id}-r{attempt}"
    return output / f"{selector.replace('/', '_')}--{tag}.json"


def _json_safe(value: Any) -> Any:
    """Make a scenario spec survive the JSON file boundary to the child process.

    Scenario definitions stay idiomatic Python (a set of accepted chart types),
    but a set has no JSON form and ``json.dumps`` refuses it, which used to
    crash the parent before any case subprocess was spawned. Sets travel as
    sorted lists; the scorer only asks membership of ``accept_types``, which a
    list answers the same way.
    """
    if isinstance(value, (set, frozenset)):
        return sorted(value)
    if isinstance(value, dict):
        return {key: _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    return value


def case_payload(
    selector: str,
    scenario_id: str,
    spec: dict[str, Any],
    output: Path,
    timeout: float,
    attempt: int,
    repeat: int,
) -> dict[str, Any]:
    return {
        "selector": selector,
        "scenario_id": scenario_id,
        "spec": _json_safe(spec),
        "timeout": timeout,
        "attempt": attempt,
        "repeat": repeat,
        "result": str(_result_path(output, selector, scenario_id, attempt, repeat)),
    }


def summary_line(selector: str, sid: str, attempt: int, result: dict[str, Any]) -> str:
    score_ = result["score"]
    round_tag = "" if attempt == 1 else f" r{attempt}"
    return (
        f"{selector} :: {sid}{round_tag} :: ok={score_.get('ok')} types={score_.get('types')} "
        f"modes={score_.get('modes')} hl={score_.get('highlight_items')} "
        f"hs={score_.get('highlight_series')} "
        f"named={score_.get('scatter_point_names')} target={score_.get('highlight_target_hit')} "
        f"dropped={score_.get('dropped_fences')} guide={score_.get('read_guide')} "
        f"fail={result.get('failure')} ({result.get('elapsed_s')}s)"
    )


async def spawn_case(
    repo: Path,
    output: Path,
    selector: str,
    sid: str,
    spec: dict[str, Any],
    timeout: float,
    attempt: int,
    repeat: int,
) -> dict[str, Any]:
    """Run one case in its own process, with a config dir only it uses."""
    root = Path(tempfile.mkdtemp(prefix=f"lop-hl-{sid}-"))
    (root / "config").mkdir()
    case = case_payload(selector, sid, spec, output, timeout, attempt, repeat)
    case_file = root / "case.json"
    case_file.write_text(json.dumps(case))
    # The child is a real local-operator session nobody is watching, so the
    # product's carrier declares this script a harness and attaches the
    # notification gate: a mock turn here must never reach the operator's lock
    # screen (`local_operator.agent_shell.harness_child_env`). Imported here
    # rather than at module level because `bootstrap` has to put `--repo` first
    # on the import path before any `local_operator` import resolves.
    from local_operator.agent_shell import harness_child_env

    env = harness_child_env({**os.environ, "LOCAL_OPERATOR_CONFIG_DIR": str(root / "config")})
    proc = None
    stdout = b""
    try:
        proc = await asyncio.create_subprocess_exec(
            sys.executable,
            str(Path(__file__).resolve()),
            "--repo",
            str(repo),
            "--output",
            str(output),
            "--case-file",
            str(case_file),
            env=env,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.STDOUT,
        )
        stdout, _ = await proc.communicate()
    finally:
        shutil.rmtree(root, ignore_errors=True)
    result_file = Path(case["result"])
    returncode = proc.returncode if proc is not None else None
    if returncode == 0 and result_file.is_file():
        return json.loads(result_file.read_text())
    tail = " / ".join((stdout or b"").decode("utf-8", "replace").strip().splitlines()[-5:])
    return {
        "model": selector,
        "scenario": sid,
        "attempt": attempt,
        "failure": f"case process exited {returncode}: {tail}"[:400],
        "elapsed_s": 0.0,
        "tool_calls": [],
        "score": {"ok": False, "error": "case process failed"},
        "reply": "",
    }


async def run_all(repo: Path, args: argparse.Namespace) -> None:
    models = [m.strip() for m in args.models.split(",") if m.strip()] or DEFAULT_MODELS
    scenario_ids = [s.strip() for s in args.scenarios.split(",") if s.strip()] or list(SCENARIOS)
    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    sem = asyncio.Semaphore(4)
    results: list[dict[str, Any]] = []
    lock = asyncio.Lock()

    async def one(selector: str, sid: str) -> None:
        async with sem:
            for attempt in range(1, args.repeat + 1):
                r = await spawn_case(
                    repo,
                    output,
                    selector,
                    sid,
                    dict(SCENARIOS[sid]),
                    args.timeout,
                    attempt,
                    args.repeat,
                )
                print(summary_line(selector, sid, attempt, r), flush=True)
                async with lock:
                    results.append(r)

    await asyncio.gather(*(one(m, s) for m in models for s in scenario_ids))
    summary = {
        "repo": str(repo),
        "total": len(results),
        "ok": sum(1 for r in results if r["score"].get("ok")),
        "visuals": sum(1 for r in results if r["score"].get("types")),
        "highlight_used": sum(1 for r in results if r["score"].get("highlight_used")),
        "dropped_total": sum(
            r["score"].get("dropped_fences", 0) for r in results if "dropped_fences" in r["score"]
        ),
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2))
    print("SUMMARY", json.dumps(summary), flush=True)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    if args.case_file:
        bootstrap(args.repo, announce=False)
        case = json.loads(Path(args.case_file).read_text())
        asyncio.run(run_case(case))
        return
    repo = bootstrap(args.repo)
    asyncio.run(run_all(repo, args))


if __name__ == "__main__":
    main()
