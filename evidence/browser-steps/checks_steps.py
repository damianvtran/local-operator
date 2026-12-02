"""Head QA: the a-f conditions through tool.steps('browser', [...]) on the real
loop + real tools + scratch loopback host. One PASS/FAIL line each."""
import asyncio, json, os, signal, subprocess
import bench
from bench import BASE, FORM, STATUS, control, start_peer
from checks import CONFIG, ROOT, SECRET, run_calls

OPEN = ("browser", {"action": "open", "url": FORM, "i": "Opening order form"})
TYPE = {"action": "type", "selector": "#name", "text": "Ada", "i": "Entering name"}
CLICK = {"action": "click", "selector": "#submit", "i": "Submitting order"}
READ = {"action": "read", "i": "Reading page"}
GOTO = {"action": "goto", "url": STATUS, "i": "Opening status"}


def steps(items, tail=""):
    return ("eval", {"code": f"r = tool.steps('browser', {items!r})" + (f"\n{tail}" if tail else ""), "i": "Running browser steps"})


def line(ok, label, detail=""):
    print(("PASS" if ok else "FAIL"), label, "|", detail)


async def main():
    proc, port, key = start_peer()
    try:
        # a. user rule
        rules = CONFIG / "rules"; rules.mkdir(parents=True, exist_ok=True)
        (rules / "bab.md").write_text("---\nname: bab-block-status\nscope: tool:browser\naction: block\ncondition: \"status\\\\.html\"\n---\nSynthetic probe rule.\n")
        alone = await run_calls("s-rule-alone", port, key, [OPEN, ("browser", GOTO)])
        nested = await run_calls("s-rule", port, key, [OPEN, steps([TYPE, GOTO, READ])])
        (rules / "bab.md").unlink()
        t = nested["results"][1]
        line(f"2 goto FAILED: {alone['results'][1]}" in t and "Stopped at step 2 of 3; 1 not run." in t
             and [m for m, *_ in nested["wire"]] == ["open", "type"],
             "a. guard rule blocks the step exactly as standalone; later step not run", f"wire={[m for m, *_ in nested['wire']]}")
        # a. approval per step, deny the click
        asked = []
        async def approve(*args, **kw):
            asked.append(str(args[1]) if len(args) > 1 else ""); return "click" not in asked[-1]
        r = await run_calls("s-approve", port, key, [OPEN, steps([TYPE, CLICK, READ])], yolo=False, request_approval=approve)
        cards = [a for a in asked if a.startswith("browser:")]
        line(cards == ["browser: type", "browser: click"] and "2 click FAILED: User denied approval for 'browser'." in r["results"][1]
             and [m for m, *_ in r["wire"]] == ["open", "type"], "a. one approval card per step; denied step stops the rest", f"cards={cards} wire={[m for m, *_ in r['wire']]}")
        # b. secret_ref, page echoes it on the confirmation page
        def store(s): s.variables.store_credential("BAB_SECRET", SECRET)
        sec = {"action": "type", "selector": "#name", "secret_ref": "BAB_SECRET", "i": "Entering password"}
        r = await run_calls("s-secret", port, key, [OPEN, steps([sec, CLICK, READ], "print(list(r))")], setup=store)
        hits = subprocess.run(["grep", "-rlF", SECRET, str(ROOT)], capture_output=True, text=True).stdout.split()
        t = r["results"][1]
        line(r["wire"][1] == ("type", "Entering password", len(SECRET)) and SECRET not in t and not hits and "Thank you," in t,
             "b. secret reaches the wire only (page echo redacted; no file under HOME holds it)", f"wire={r['wire'][1]} files={hits} echo_line={[l for l in t.splitlines() if 'Thank you' in l][:1]}")
        # c. intents + one turn
        r = await run_calls("s-intent", port, key, [OPEN, steps([TYPE, CLICK, READ])])
        line([i for _, i, _ in r["wire"]] == ["Opening order form", "Entering name", "Submitting order", "Reading page"],
             "c. each step's own intent on the wire", f"{[i for _, i, _ in r['wire']]}")
        # d. failure classes
        for label, arm, step, want in [
            ("origin_not_allowed", {"method": "goto", "code": "origin_not_allowed", "message": "x", "data": {"origin": BASE}}, GOTO, "('error_code', 'origin_not_allowed')"),
            ("human_active", {"method": "click", "code": "busy", "message": "x", "data": {"reason": "human_active"}}, CLICK, "('reason', 'human_active')"),
            ("user_takeover", {"method": "click", "code": "busy", "message": "x", "data": {"reason": "user_takeover"}}, CLICK, "('reason', 'user_takeover')"),
            ("stale_ref", None, {"action": "click", "selector": "e7", "i": "Clicking stale ref"}, "('error_code', 'element_not_found')"),
        ]:
            alone = await run_calls(f"s-{label}-alone", port, key, [OPEN, ("browser", step)], arm=arm)
            r = await run_calls(f"s-{label}", port, key, [OPEN, steps([TYPE, step, READ], "print(sorted(r[-1]['details'].items()))")], arm=arm)
            t = r["results"][1]
            line(f"2 {step['action']} FAILED: {alone['results'][1]}" in t and "Stopped at step 2 of 3; 1 not run." in t and want in t
                 and [m for m, *_ in r["wire"]] == ["open", "type", step["action"]], f"d. {label}: own text unchanged, typed code, read after it not run", f"wire={[m for m, *_ in r['wire']]}")
        print("--- sample failed-sequence result (human_active) ---")
        r = await run_calls("s-sample", port, key, [OPEN, steps([TYPE, CLICK, READ])], arm={"method": "click", "code": "busy", "message": "x", "data": {"reason": "human_active"}})
        print(r["results"][1])
    finally:
        try: os.killpg(proc.pid, signal.SIGTERM)
        except ProcessLookupError: pass
        proc.wait(timeout=10)

asyncio.run(main())
