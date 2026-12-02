"""a–f checks for batching through eval + tool("browser", …). Real Session/loop,
real tools, scratch loopback host, isolated HOME. Prints one JSON report."""
from __future__ import annotations

import asyncio, json, os, subprocess, sys
from pathlib import Path
from typing import Any

import bench  # noqa: E402  (does the isolation asserts + sys.path)
from bench import BASE, FORM, STATUS, control, start_peer
from local_operator.harness.types import ModelSpec, ToolContext
from local_operator.session.session import Session
from local_operator.session.transcript import Transcript
from local_operator.tools import registry
from local_operator.variables import VariableStore
from tests.e2e.harness import ScriptedStream, text_turn, tool_call_turn

ROOT = Path(os.environ["HOME"])
CONFIG = Path(os.environ["LOCAL_OPERATOR_CONFIG_DIR"])
SECRET = "S3cr3t-bab-" + "Zq9" * 7  # synthetic; must never appear outside the wire

DUMP = """steps = {steps}
for n, s in enumerate(steps, 1):
    r = tool('browser', **s)
    print(json.dumps(dict(n=n, action=s['action'], is_error=r['is_error'], details=r.get('details'), keys=sorted(r), text=r['content'][0]['text'], size=len(json.dumps(r)))))
    if r['is_error']: break"""


def tools() -> list[Any]:
    return [t for t in registry.create_tools(ToolContext(cwd=str(ROOT))) if t.name in ("browser", "eval")]


def session(name: str, turns: list[Any], **extra: Any) -> tuple[Session, ScriptedStream]:
    stream = ScriptedStream(turns + [text_turn("done")])
    directory = ROOT / "sessions" / name
    s = Session(model=ModelSpec(provider="test", model_id="synthetic", context_window=100000),
                stream_fn=stream, tools=tools(), transcript=Transcript(directory),
                system_blocks_provider=lambda *_a: [], cwd=str(ROOT),
                variables=VariableStore(cwd=str(ROOT)), **{"yolo": True, **extra})
    return s, stream


def ev(steps: list[dict[str, Any]], i: str = "Running browser steps", **more: Any) -> Any:
    return {"code": "import json\n" + DUMP.format(steps=repr(steps)), "i": i, **more}


def last_results(stream: ScriptedStream) -> list[str]:
    return bench.result_texts(stream.requests[-1])


def parse(text: str) -> list[dict[str, Any]]:
    return [json.loads(line) for line in text.splitlines() if line.startswith("{")]


async def scenario(name: str, port: int, key: str, calls: list[tuple[str, dict[str, Any]]],
                   next_error: dict[str, Any] | None = None, **extra: Any) -> dict[str, Any]:
    turns = [tool_call_turn(text="", tool_name=n, tool_call_id=f"synthetic-{name}-{i}", arguments=a)
             for i, (n, a) in enumerate(calls, 1)]
    s, stream = session(f"synthetic-{name}", turns, **extra)
    if extra.get("prepare"):
        pass
    # Open first (un-instrumented), then arm the fault and capture the wire.
    return {"session": s, "stream": stream}


async def run_calls(name: str, port: int, key: str, calls: list[tuple[str, dict[str, Any]]],
                    *, arm: dict[str, Any] | None = None, setup: Any = None, **extra: Any) -> dict[str, Any]:
    turns = [tool_call_turn(text="", tool_name=n, tool_call_id=f"synthetic-{name}-{i}", arguments=a)
             for i, (n, a) in enumerate(calls, 1)]
    s, stream = session(f"synthetic-{name}", turns, **extra)
    if setup is not None:
        setup(s)
    control(port, key, captureCalls=True, nextError=arm)
    await s.prompt(f"run {name}")
    wire = [c for c in control(port, key, nextError=None)["calls"] if not c["method"].startswith("owner_")]
    out = {"results": last_results(stream), "wire": [(c["method"], c.get("intent"), c.get("text_len")) for c in wire],
           "exhausted": stream.exhausted_at}
    try:
        await s.dispose()
    except Exception as exc:  # noqa: BLE001
        out["dispose_error"] = f"{type(exc).__name__}: {exc}"
    return out


async def main() -> dict[str, Any]:
    proc, port, key = start_peer()
    report: dict[str, Any] = {}
    try:
        OPEN = ("browser", {"action": "open", "url": FORM, "i": "Opening order form"})
        # --- e. dict shape/size for click, type, read (happy path)
        r = await run_calls("shape", port, key, [OPEN, ("eval", ev([
            {"action": "type", "selector": "#name", "text": "Ada Lovelace", "i": "Entering name"},
            {"action": "click", "selector": "#submit", "i": "Submitting order"},
            {"action": "read", "selector": "h1", "i": "Reading heading"} if False else {"action": "read", "i": "Reading confirmation"},
        ]))])
        report["e_shape"] = [{k: row[k] for k in ("action", "keys", "details", "size")} | {"text_len": len(row["text"])} for row in parse(r["results"][1])]
        report["e_raw_eval_result"] = r["results"][1][:300]

        # --- d. failure classes, each: standalone error text vs nested dict; nothing after runs
        d: dict[str, Any] = {}
        faults = {
            "origin_not_allowed": ({"method": "goto", "code": "origin_not_allowed", "message": "origin http://fixture.test is not approved", "data": {"origin": BASE}},
                                   {"action": "goto", "url": STATUS, "i": "Opening status"}),
            "human_active": ({"method": "click", "code": "busy", "message": "the person is using this tab", "data": {"reason": "human_active"}},
                             {"action": "click", "selector": "#submit", "i": "Submitting order"}),
            "user_takeover": ({"method": "click", "code": "busy", "message": "the person took over", "data": {"reason": "user_takeover"}},
                              {"action": "click", "selector": "#submit", "i": "Submitting order"}),
            "stale_ref": (None, {"action": "click", "selector": "e7", "i": "Clicking stale ref"}),
        }
        for label, (arm, step) in faults.items():
            after = {"action": "read", "i": "Reading after"}
            nested = await run_calls(f"d-{label}", port, key, [OPEN, ("eval", ev([step, after]))], arm=arm)
            alone = await run_calls(f"d-{label}-alone", port, key, [OPEN, ("browser", step)], arm=arm)
            rows = parse(nested["results"][1])
            d[label] = {
                "nested_rows": [{k: row[k] for k in ("n", "action", "is_error", "details")} for row in rows],
                "nested_text_equals_standalone": bool(rows) and rows[0]["text"] == alone["results"][1],
                "standalone_text": alone["results"][1][:260],
                "wire_after_open": [m for m, *_ in nested["wire"]][1:],
                "eval_result_tail": nested["results"][1][-420:],
            }
        report["d_failures"] = d

        # --- a. guardrail user rule blocks nested exactly as standalone
        rules = CONFIG / "rules"
        rules.mkdir(parents=True, exist_ok=True)
        (rules / "bab-block-status.md").write_text(
            "---\nname: bab-block-status\nscope: tool:browser\naction: block\n"
            "condition: \"status\\\\.html\"\n---\nSynthetic probe rule: the status page is off limits.\n")
        step = {"action": "goto", "url": STATUS, "i": "Opening status"}
        nested = await run_calls("a-guard", port, key, [OPEN, ("eval", ev([step, {"action": "read", "i": "Reading after"}]))])
        alone = await run_calls("a-guard-alone", port, key, [OPEN, ("browser", step)])
        rows = parse(nested["results"][1])
        report["a_guard_rule"] = {
            "nested_rows": [{k: row[k] for k in ("n", "action", "is_error", "details")} for row in rows],
            "nested_text": rows[0]["text"][:300] if rows else nested["results"][1][:600],
            "nested_text_equals_standalone": bool(rows) and rows[0]["text"] == alone["results"][1],
            "wire_after_open": [m for m, *_ in nested["wire"]][1:],
            "standalone_wire_after_open": [m for m, *_ in alone["wire"]][1:],
        }
        (rules / "bab-block-status.md").unlink()

        # --- a. approval tier per step (gated session: record every approval ask)
        asked: list[tuple[str, str]] = []

        async def approve(*args: Any, **kwargs: Any) -> bool:
            asked.append((str(args[0]) if args else "", str(args[1])[:110] if len(args) > 1 else ""))
            return True

        await run_calls("a-approval", port, key, [OPEN, ("eval", ev([
            {"action": "type", "selector": "#name", "text": "Ada", "i": "Entering name"},
            {"action": "click", "selector": "#submit", "i": "Submitting order"}]))],
            yolo=False, request_approval=approve)
        report["a_approvals"] = asked
        # ... and a DENIED step stops the script, later steps never reach the wire
        denied: list[str] = []

        async def deny_click(*args: Any, **kwargs: Any) -> bool:
            summary = str(args[1]) if len(args) > 1 else ""
            denied.append(summary[:80])
            return "click" not in summary.lower()

        r = await run_calls("a-deny", port, key, [OPEN, ("eval", ev([
            {"action": "type", "selector": "#name", "text": "Ada", "i": "Entering name"},
            {"action": "click", "selector": "#submit", "i": "Submitting order"},
            {"action": "read", "i": "Reading after"}]))], yolo=False, request_approval=deny_click)
        rows = parse(r["results"][1])
        report["a_denied_step"] = {"rows": [{k: row[k] for k in ("n", "action", "is_error", "details")} for row in rows],
                                   "text": rows[-1]["text"] if rows else r["results"][1][:400],
                                   "wire_after_open": [m for m, *_ in r["wire"]][1:]}

        # --- b. secret_ref: the value reaches the wire and NOTHING else
        def store(s: Session) -> None:
            s.variables.store_credential("BAB_SECRET", SECRET)  # type: ignore[union-attr]

        code = ("import json\nr = tool('browser', action='type', selector='#name', secret_ref='BAB_SECRET', i='Entering password')\n"
                "print(json.dumps(r))\nr2 = tool('browser', action='read', i='Reading page back')\nprint(json.dumps(r2))")
        r = await run_calls("b-secret", port, key, [OPEN, ("eval", {"code": code, "i": "Typing stored secret"})], setup=store)
        hits = subprocess.run(["grep", "-rlF", SECRET, str(ROOT)], capture_output=True, text=True).stdout.split()
        report["b_secret"] = {
            "wire": r["wire"], "secret_len": len(SECRET),
            "secret_in_eval_result": SECRET in r["results"][1],
            "eval_result_head": r["results"][1][:500],
            "files_containing_secret_under_HOME": [h.replace(str(ROOT), "$HOME") for h in hits],
        }

        # --- f. background kernel refuses tool()
        r = await run_calls("f-background", port, key, [OPEN, ("eval", {"code": "r = tool('browser', action='read')\nprint(r)", "background": True, "i": "Reading in background"})])
        report["f_background_start"] = r["results"][1][:400]
        report["f_wire_after_open"] = [m for m, *_ in r["wire"]][1:]
    finally:
        import signal
        try:
            os.killpg(proc.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        proc.wait(timeout=10)
    return report


if __name__ == "__main__":
    print(json.dumps(asyncio.run(main()), indent=1, ensure_ascii=False, default=str))
