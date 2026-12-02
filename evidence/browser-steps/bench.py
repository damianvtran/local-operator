"""Deterministic browser-batching benchmark (no model): scripted tool calls
through a REAL Session/AgentLoop and the REAL `browser`/`eval` tools, against
the scratch loopback host in peer.mjs. Isolated HOME/config; never the
operator's bridge, app, tabs or cmux.

usage: bench.py <variant> [--json]   variant: main | eval | eval1
"""
from __future__ import annotations

import asyncio, json, os, secrets, shutil, signal, subprocess, sys, time
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
WORKTREE = Path(os.environ["BAB_WORKTREE"])
sys.path.insert(0, str(WORKTREE))

# Hard isolation asserts BEFORE anything is imported or dialled.
home = Path(os.environ["HOME"])
assert "lo-bab" in str(home), home  # run.sh's fresh sandbox, never a real HOME
assert os.environ["LOCAL_OPERATOR_CONFIG_DIR"].startswith(str(home))
assert shutil.which("cmux") is None and not os.environ.get("CMUX_BUNDLED_CLI_PATH")
assert not [k for k in os.environ if k.startswith(("CMUX_", "LOP_"))]

import local_operator  # noqa: E402
assert str(WORKTREE) in local_operator.__file__, local_operator.__file__

from local_operator.browser_bridge import state  # noqa: E402
from local_operator.browser_bridge.protocol import EXPECTED_EXTENSION_VERSION, PROTO_VERSION  # noqa: E402
from local_operator.harness.types import ToolContext  # noqa: E402
from local_operator.tools import registry  # noqa: E402
from tests.e2e.harness import ScriptedStream, build_session, text_turn, tool_call_turn  # noqa: E402

BASE = "http://fixture.test"
FORM, STATUS = f"{BASE}/form.html", f"{BASE}/status.html"

FILL = [
    {"action": "type", "selector": "#name", "text": "Ada Lovelace", "i": "Entering customer name"},
    {"action": "type", "selector": "#email", "text": "ada@example.test", "i": "Entering email"},
    {"action": "type", "selector": "#qty", "text": "3", "i": "Entering quantity"},
    {"action": "click", "selector": "#submit", "i": "Submitting order"},
    {"action": "read", "i": "Reading confirmation"},
]
SECOND = [
    {"action": "goto", "url": STATUS, "i": "Opening order status"},
    {"action": "read", "selector": "#eta", "i": "Extracting delivery date"},
]
OPEN = {"action": "open", "url": FORM, "i": "Opening order form"}

EVAL_PATTERN = '''steps = {steps}
for n, s in enumerate(steps, 1):
    r = tool("browser", **s)
    print(n, s["action"], r["content"][0]["text"])
    if r["is_error"]:
        break'''


# The documented pattern: single-quoted Python (no JSON escapes inside the code
# string), one dict per step, stop at the first failure.
EVAL_PATTERN_Q = """steps = {steps}
for n, s in enumerate(steps, 1):
    r = tool('browser', **s)
    print(n, s['action'], r['content'][0]['text'])
    if r['is_error']: break"""
QUOTED = True


def eval_call(steps: list[dict[str, Any]], intent: str) -> dict[str, Any]:
    if QUOTED:
        return {"code": EVAL_PATTERN_Q.format(steps=repr(steps)), "i": intent}
    return {"code": EVAL_PATTERN.format(steps=json.dumps(steps)), "i": intent}


def a_estimate() -> dict[str, Any]:
    """Paper estimate for design A (`actions` list on `browser`), same 3-call shape."""
    calls = [OPEN, {"actions": FILL, "i": "Filling and submitting order"},
             {"actions": SECOND, "i": "Reading delivery date"}]
    return {"model_calls": 3, "write_chars": sum(len(json.dumps(c, ensure_ascii=False)) for c in calls)}


def script(variant: str) -> list[tuple[str, dict[str, Any]]]:
    if variant == "main":
        return [("browser", a) for a in [OPEN, *FILL, *SECOND]]
    if variant == "eval":
        return [("browser", OPEN), ("eval", eval_call(FILL, "Filling and submitting order")),
                ("eval", eval_call(SECOND, "Reading delivery date"))]
    if variant == "steps":
        return [("browser", OPEN),
                ("eval", {"code": f"tool.steps('browser', {FILL!r})", "i": "Filling and submitting order"}),
                ("eval", {"code": f"tool.steps('browser', {SECOND!r})", "i": "Reading delivery date"})]
    if variant == "eval1":
        return [("eval", eval_call([OPEN, *FILL, *SECOND], "Placing order end to end"))]
    raise SystemExit(f"unknown variant {variant}")


def start_peer() -> tuple[subprocess.Popen[str], int, str]:
    key = secrets.token_urlsafe(32)
    env = {**os.environ, "BROWSER_FIXTURE_KEY": key, "PAGES_DIR": str(HERE / "pages"),
           "FIXTURE_MODULE": str(WORKTREE / "extension/tests/fixtures/ownership.mjs")}
    proc = subprocess.Popen(["node", str(HERE / "peer.mjs")], cwd=WORKTREE / "extension", env=env,
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                            start_new_session=True)  # own process group; reaped by PGID
    assert proc.stdout is not None
    greeting = proc.stdout.readline()
    if not greeting:
        raise RuntimeError("peer failed: " + (proc.stderr.read() if proc.stderr else ""))
    port = json.loads(greeting)["port"]
    state.publish(state.BridgeState(pid=proc.pid, port=port, session_key=key, proto=PROTO_VERSION,
                                    extension_connected=True, paired=True,
                                    extension_version=EXTENSION_VERSION, extension_proto=PROTO_VERSION),
                  Path(os.environ["LOCAL_OPERATOR_CONFIG_DIR"]))
    return proc, port, key


EXTENSION_VERSION = os.environ.get("BAB_EXT_VERSION", EXPECTED_EXTENSION_VERSION)


def control(port: int, key: str, **body: Any) -> dict[str, Any]:
    import httpx
    r = httpx.post(f"http://127.0.0.1:{port}/fixture", headers={"X-Bridge-Key": key}, json=body)
    r.raise_for_status()
    return r.json()


def result_texts(request: Any) -> list[str]:
    out = []
    for m in request.messages:
        if getattr(m, "role", "") in ("toolResult", "tool"):
            out.append("".join(getattr(b, "text", "") for b in m.content))
    return out


async def run(variant: str) -> dict[str, Any]:
    proc, port, key = start_peer()
    try:
        root = Path(os.environ["HOME"])
        tools = [t for t in registry.create_tools(ToolContext(cwd=str(root))) if t.name in ("browser", "eval")]
        assert {t.name for t in tools} == {"browser", "eval"}, [t.name for t in tools]
        calls = script(variant)
        turns = [tool_call_turn(text="", tool_name=n, tool_call_id=f"synthetic-{i}", arguments=a)
                 for i, (n, a) in enumerate(calls, 1)] + [text_turn("done")]
        stream = ScriptedStream(turns)
        session = build_session(root / "sessions" / f"synthetic-{variant}", stream, tools=tools, cwd=root)
        control(port, key, captureCalls=True)
        t0 = time.perf_counter()
        await session.prompt("run the fixed benchmark")
        wall = time.perf_counter() - t0
        assert stream.exhausted_at is None
        texts = result_texts(stream.requests[-1])
        wire = control(port, key)["calls"]
        try:
            await session.dispose()
        except Exception as exc:  # noqa: BLE001
            print("dispose:", type(exc).__name__, exc, file=sys.stderr)
        return {
            "variant": variant, "model_calls": len(calls),
            "write_chars": sum(len(json.dumps(a, ensure_ascii=False)) for _, a in calls),
            "read_chars": sum(len(t) for t in texts), "wall_s": round(wall, 3),
            "results": texts, "args": [json.dumps(a, ensure_ascii=False) for _, a in calls],
            "wire": [c for c in wire if not c["method"].startswith("owner_")],
            "wire_methods": [c["method"] for c in wire],
        }
    finally:
        try:
            os.killpg(proc.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        proc.wait(timeout=10)
        if os.environ.get("BAB_DEBUG") and proc.stderr is not None:
            print(proc.stderr.read()[:3000], file=sys.stderr)


if __name__ == "__main__":
    if sys.argv[1] == "a-est":
        print(a_estimate()); raise SystemExit(0)
    QUOTED = "--json-steps" not in sys.argv
    report = asyncio.run(run(sys.argv[1]))
    if "--json" in sys.argv:
        print(json.dumps(report, indent=1, ensure_ascii=False))
    else:
        print({k: report[k] for k in ("variant", "model_calls", "write_chars", "read_chars", "wall_s")})
