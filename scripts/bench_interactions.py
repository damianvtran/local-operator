"""One bounded sample for a periodic monitor; no daemon or traffic by default.

    .venv/bin/python -m scripts.bench_interactions --hours 24
    .venv/bin/python -m scripts.bench_interactions --probe 5
    .venv/bin/python -m scripts.bench_interactions --receipts --hours 24

Passive mode reads only rotated timing logs. Desktop timings run from ASGI entry
through acknowledgement or first authoritative SSE frame, NOT rendering. Mobile
commands are multiplexed; their TTFB is context, not a desktop send measurement.
Probe mode instead races authenticated conversation opens against cold admissions
on a disposable test-provider server, and exercises model/effort RPCs during real
scripted turns. Never point it at an existing server. Run periodically, not in a
hot loop. Compare like modes and loads. Exit 0 OK, 1 regression, 2 insufficient;
alert on the stable `regressions` list, not on changes to timestamps or counts.
Receipts mode groups client-clock `op:"receipt"` rows' `paint_e2e_ms`
(click -> painted) by `surface` (desktop, relay-web, native) as n / p50 /
p90 / max / count >= 300 ms; relay-web rows share `desktop-interactions.log`.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import math
import os
import signal
import statistics
import subprocess
import sys
import tempfile
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from local_operator.paths import log_dirs
from local_operator.tunnels.request_log import FILE_MAX_BYTES

ROOT = Path(__file__).resolve().parents[1]
MOBILE = {
    ("POST", "/api/sessions/start"): "mobile_start",
    ("POST", "/api/sessions/{session_id:str}/command"): "mobile_command",
    ("GET", "/api/sessions/{session_id:str}/history"): "mobile_history",
    ("GET", "/api/sessions/{session_id:str}/events"): "mobile_events",
}
# A slow tail is actionable well before a client gives up at 60s. Use the
# established desktop open budget and the interactive one-second acknowledgement target.
BUDGET = {
    "answer": 1_000,
    "mobile_start": 1_000,
    "create": 1_000,
    "send": 1_000,
    "cold_send": 1_000,
    "first_handoff": 1_000,
    "switch": 300,
    "effort": 1_000,
    "model": 1_000,
}
Samples = dict[str, list[tuple[float, int]]]
#: Client-clock click -> painted budget (the <300 ms conversation-switch goal)
#: and the closed surface vocabulary of ``op:"receipt"`` rows. Relay-web rows
#: share ``desktop-interactions.log`` (posted to the relay daemon's
#: ``/api/interactions/receipt`` with the route-fixed surface ``relay-web``).
RECEIPT_BUDGET_MS = 300
RECEIPT_SURFACES = ("desktop", "relay-web", "native")
UNLABELLED_SURFACE = "unlabelled"


def receipts(now: float, hours: float, directories: tuple[Path, ...]) -> dict[str, list[float]]:
    """Group ``op:"receipt"`` rows' ``paint_e2e_ms`` (click -> painted) by surface.

    Reads the same bounded tail of ``desktop-interactions.log`` (+ one rotated
    backup) passive mode reads. A row without a known ``surface`` label (an
    older client) is grouped as ``unlabelled`` rather than guessed; a row with
    no derived ``paint_e2e_ms`` (missing click or painted stamp) is skipped
    like any other malformed row.
    """
    grouped: dict[str, list[float]] = {}
    for directory in directories:
        for suffix in (".1", ""):
            try:
                with (directory / ("desktop-interactions.log" + suffix)).open("rb") as f:
                    data = f.read(FILE_MAX_BYTES)
            except OSError:
                continue
            for line in data.splitlines():
                try:
                    row = json.loads(line)
                    if row.get("op") != "receipt":
                        continue
                    if not now - hours * 3600 <= row["at"] <= now:
                        continue
                    ms = row["paint_e2e_ms"]
                except (KeyError, TypeError, ValueError, OverflowError, RecursionError):
                    continue  # concurrent append, partial rotation or invalid row
                if isinstance(ms, bool) or not isinstance(ms, (int, float)):
                    continue
                if not math.isfinite(ms) or ms < 0:
                    continue
                surface = row.get("surface")
                label = surface if surface in RECEIPT_SURFACES else UNLABELLED_SURFACE
                grouped.setdefault(label, []).append(float(ms))
    return grouped


def receipt_report(grouped: dict[str, list[float]]) -> dict[str, Any]:
    """n / p50 / p90 / max and the count at or over the 300 ms budget per surface."""
    surfaces: dict[str, Any] = {}
    for label in sorted(grouped):
        times = sorted(grouped[label])
        n = len(times)
        surfaces[label] = {
            "n": n,
            "p50_ms": round(statistics.median(times), 1),
            "p90_ms": round(times[math.ceil(n * 0.9) - 1], 1),
            "max_ms": round(times[-1], 1),
            "at_least_300_ms": sum(ms >= RECEIPT_BUDGET_MS for ms in times),
        }
    return surfaces


def passive(now: float, hours: float, directories: tuple[Path, ...]) -> Samples:
    samples: Samples = {
        op: [] for op in (*BUDGET, *MOBILE.values()) if op not in ("cold_send", "first_handoff")
    }
    for directory in directories:
        for mobile, name in [(False, "desktop-interactions.log"), (True, "mobile-requests.log")]:
            for suffix in (".1", ""):
                try:
                    with (directory / (name + suffix)).open("rb") as f:
                        data = f.read(FILE_MAX_BYTES)
                except OSError:
                    continue
                for line in data.splitlines():
                    try:
                        row = json.loads(line)
                        op = MOBILE.get((row["method"], row["path"])) if mobile else row["op"]
                        if (
                            not op
                            or (not mobile and (op not in BUDGET or op == "mobile_start"))
                            or op not in samples
                        ):
                            continue
                        if not now - hours * 3600 <= row["at"] <= now:
                            continue
                        ms, status = row["ms"], row["status"]
                        if mobile and status is None:  # never reached response start
                            status = 499
                        if (
                            math.isfinite(ms)
                            and ms >= 0
                            and type(status) is int
                            and 100 <= status <= 599
                        ):
                            samples[op].append((ms, status))
                    except (KeyError, TypeError, ValueError, OverflowError, RecursionError):
                        continue  # concurrent append, partial rotation or invalid row
    return samples


def report(samples: Samples, minimum: int) -> dict[str, Any]:
    metrics = {}
    regressions, insufficient = [], []
    for op, rows in samples.items():
        times = sorted(ms for ms, _ in rows)
        n = len(times)
        # A handful of probes can establish a median, not a 95th percentile.
        median = round(statistics.median(times), 1) if times else None
        p95 = round(times[math.ceil(n * 0.95) - 1], 1) if n >= 20 else None
        failures = sum(
            code >= 500 or code in (408, 429) or (code == 409 and op == "mobile_start")
            for _, code in rows
        )
        metrics[op] = {
            "n": n,
            "p50_ms": median,
            "p95_ms": p95,
            "max_ms": max(times, default=None),
            "failures": failures,
            "timeouts": sum(code in (408, 504) for _, code in rows),
            "http_4xx": sum(400 <= code < 499 for _, code in rows),
            "interrupted": sum(code == 499 for _, code in rows),
            "over_1s": sum(ms >= 1000 for ms in times),
            "over_20s": sum(ms >= 20_000 for ms in times),
            "over_60s": sum(ms >= 60_000 for ms in times),
        }
        if op not in BUDGET:
            continue
        if failures:
            regressions.append(op + ":failure")
        if times and times[-1] >= 60_000:
            regressions.append(op + ":deadline")
        if sum(code < 400 for _, code in rows) < minimum:
            insufficient.append(op)
        if times and (p95 if p95 is not None else times[-1]) >= BUDGET[op]:
            regressions.append(op + ":slow")
    return {
        "status": "regression" if regressions else "insufficient" if insufficient else "ok",
        "regressions": sorted(regressions),
        "insufficient": sorted(insufficient),
        "metrics": metrics,
    }


def _switch(client: Any, sid: str) -> tuple[float, int]:
    import httpx

    start = time.monotonic()
    try:
        with client.stream(
            "GET", f"/v1/desktop/sessions/{sid}/events?open_frame=1&frontend_replace=1"
        ) as r:
            if r.is_error:
                return round((time.monotonic() - start) * 1000, 1), r.status_code
            for line in r.iter_lines():
                if line.startswith("data: ") and json.loads(line[6:])["type"] == "snapshot":
                    return round((time.monotonic() - start) * 1000, 1), r.status_code
                if time.monotonic() - start > 60:
                    break
    except httpx.HTTPError as exc:
        code = 504 if isinstance(exc, httpx.TimeoutException) else 503
        return round((time.monotonic() - start) * 1000, 1), code
    return round((time.monotonic() - start) * 1000, 1), 504


def _environment(pid: int) -> bytes:
    """NUL-delimited launch environment only. Never fall back to flattened ps text."""
    if sys.platform == "linux":
        try:
            return Path(f"/proc/{pid}/environ").read_bytes()
        except OSError:
            return b""
    if sys.platform != "darwin":
        return b""

    from local_operator import procstate

    # KERN_PROCARGS2: native argc, executable path, padding, argc strings,
    # environment, then padding and kernel metadata. Skip argv by COUNT:
    # an observer can carry the complete marker as an argument.
    block = procstate._sysctl_read((procstate._CTL_KERN, procstate._KERN_PROCARGS2, pid))
    if not block or len(block) < 4:
        return b""
    argc = int.from_bytes(block[:4], sys.byteorder, signed=True)
    path, _, tail = block[4:].partition(b"\0")
    if not path or not 0 < argc < len(tail):
        return b""
    fields = tail.lstrip(b"\0").split(b"\0", argc)
    if len(fields) != argc + 1:
        return b""
    env, end, _ = fields[-1].partition(b"\0\0")
    return env if end else b""


def _owns(owner: str, pid: int) -> bool:
    # Re-read at signal time: neither a registry row nor an earlier census
    # establishes that the pid still belongs to this invocation.
    if pid <= 1 or pid == os.getpid() or not owner:
        return False
    key = b"LOCAL_OPERATOR_BENCH_OWNER="
    entries = [item for item in _environment(pid).split(b"\0") if item.startswith(key)]
    return entries == [key + owner.encode()]  # conflicting entries are ambiguous


def _reap_detached(owner: str) -> None:
    from local_operator.session.runtime.reclaim import process_envs

    # Ingress must be down first. A queued admission may fork *during* stop,
    # before publishing a row, and a standby may change its argv on adoption.
    # Neither PPID nor the daemon's process group survives that transition.
    stamp = f"LOCAL_OPERATOR_BENCH_OWNER={owner}"

    def census() -> set[int]:
        envs = process_envs()
        if os.getpid() not in envs:
            raise RuntimeError("probe process census unavailable")
        # ps only shortlists candidates. Neither an argv match nor a substring
        # of a different variable counts as a survivor or authorizes a signal.
        return {pid for pid, env in envs.items() if stamp in env and _owns(owner, pid)}

    remaining = census()
    for sig, grace in ((signal.SIGTERM, 1.0), (signal.SIGKILL, 4.0)):
        deadline = time.monotonic() + grace
        signalled: set[int] = set()
        while remaining:
            for pid in remaining - signalled:
                if _owns(owner, pid):
                    with contextlib.suppress(ProcessLookupError):
                        os.kill(pid, sig)
                    signalled.add(pid)
            time.sleep(0.05)
            remaining = census()
            if time.monotonic() >= deadline:
                break
        if not remaining:
            return
    raise RuntimeError("probe descendants still present after teardown")


def probe(home: Path, count: int) -> Samples:
    import httpx

    from scripts.bench_cold_send_http import _kill_runtime
    from scripts.bench_desktop_open_attach import Server
    from scripts.bench_desktop_open_attach_fixtures import build

    samples: Samples = {op: [] for op in BUDGET if op not in ("answer", "mobile_start")}
    server = Server(home, ROOT)
    targets = [asyncio.run(build(server.config_dir, "p90", i)) for i in range(2)]
    base = "/v1/desktop/sessions"
    try:
        server.start()
        if not server.proc or not _owns(server.owner, server.proc.pid):
            raise RuntimeError("cannot verify probe server ownership")
        with server.client() as client, ThreadPoolExecutor(max_workers=1) as worker:
            for i in range(count):
                handoff = time.monotonic()
                sid = switch = None
                op = "create"
                start = handoff
                try:
                    created = client.post(
                        base, json={"request_id": str(uuid.uuid4()), "cwd": str(home / "work")}
                    )
                    sid = created.raise_for_status().json()["result"]["session_id"]
                    samples[op].append(
                        (round((time.monotonic() - start) * 1000, 1), created.status_code)
                    )
                    switch = worker.submit(_switch, client, targets[i % 2])
                    for op in ("cold_send", "send"):
                        start = time.monotonic()
                        sent = client.post(
                            f"{base}/{sid}/messages",
                            json={"request_id": str(uuid.uuid4()), "text": "bench"},
                        )
                        ms = round((time.monotonic() - start) * 1000, 1)
                        if sent.raise_for_status().json()["result"]["status"] not in (
                            "admitted",
                            "queued",
                        ):
                            raise ValueError("missing admission")
                        samples[op].append((ms, sent.status_code))
                        if op == "cold_send":
                            samples["first_handoff"].append(
                                (round((time.monotonic() - handoff) * 1000, 1), sent.status_code)
                            )
                except httpx.HTTPError as exc:
                    code = (
                        exc.response.status_code
                        if isinstance(exc, httpx.HTTPStatusError)
                        else 504 if isinstance(exc, httpx.TimeoutException) else 503
                    )
                    samples[op].append((round((time.monotonic() - start) * 1000, 1), code))
                    if op != "send":
                        samples["first_handoff"].append(
                            (round((time.monotonic() - handoff) * 1000, 1), code)
                        )
                finally:
                    if sid:
                        _kill_runtime(
                            server.config_dir, sid, owns=lambda pid: _owns(server.owner, pid)
                        )
                if switch is not None:
                    samples["switch"].append(switch.result())
    finally:
        try:
            server.stop()
        finally:
            _reap_detached(server.owner)
    # The standard mock has no effort ladder. Reuse the existing scripted busy
    # runtime instead of timing a validation refusal or enabling a real model.
    output = home / "rpc.json"
    with subprocess.Popen(
        [
            sys.executable,
            str(ROOT / "scripts/bench_model_switch.py"),
            "--defer",
            "--lanes",
            "3",
            "--roster",
            "30",
            "--transcript-mb",
            "2",
            "--probes",
            str(count),
            "--json",
            str(output),
        ],
        start_new_session=True,
        stdout=subprocess.DEVNULL,
    ) as child:
        try:
            if child.wait(timeout=120):
                raise RuntimeError("model/effort probe failed")
        finally:
            if child.poll() is None:
                os.killpg(child.pid, signal.SIGKILL)
    for row in json.loads(output.read_text())["rows"]:
        if row["kind"] in ("set_effort", "set_model"):
            samples[row["kind"][4:]].append((round(row["ack_ms"], 1), 500 if row["error"] else 200))
    return samples


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hours", type=float, default=24)
    parser.add_argument("--minimum", type=int, default=5)
    parser.add_argument("--probe", type=int, default=0, metavar="N")
    parser.add_argument(
        "--receipts",
        action="store_true",
        help='group op:"receipt" paint_e2e_ms rows by surface (n/p50/p90/>=300) and exit',
    )
    parser.add_argument("--signal", action="store_true", help="stable status and flags only")
    args = parser.parse_args()
    if not 0 < args.hours <= 24 * 365 or not 0 <= args.probe <= 30 or args.minimum < 1:
        parser.error("expected 0 < hours <= 8760, 0 <= probe <= 30 and minimum >= 1")
    if args.receipts:
        now = time.time()
        result = {
            "mode": "receipts",
            "at": int(now),
            "budget_ms": RECEIPT_BUDGET_MS,
            "surfaces": receipt_report(receipts(now, args.hours, log_dirs())),
        }
        print(json.dumps(result, sort_keys=True, allow_nan=False))
        return 0
    if args.probe:
        from unittest.mock import patch

        with (
            tempfile.TemporaryDirectory(
                prefix="lop-interactions-", dir=os.environ.get("LOCAL_OPERATOR_SCRATCHPAD")
            ) as temp,
            contextlib.chdir(temp),
            patch.dict(os.environ, clear=True),
        ):
            home = Path.cwd()
            os.environ.update(
                HOME=str(home),
                LOCAL_OPERATOR_CONFIG_DIR=str(home / ".local-operator"),
                LOCAL_OPERATOR_NO_NOTIFICATIONS="1",
                PATH=os.defpath,
                PYTHONPATH=str(ROOT),
                GIT_CONFIG_SYSTEM="/dev/null",
                GIT_TERMINAL_PROMPT="0",
                GIT_ASKPASS="/bin/false",
            )
            try:
                samples = probe(home, args.probe)
            except (Exception, SystemExit):
                print(
                    json.dumps(
                        {"mode": "probe", "status": "regression", "regressions": ["probe:error"]}
                    )
                )
                return 1
    else:
        samples = passive(time.time(), args.hours, log_dirs())
    result = report(samples, args.minimum)
    result.update(
        mode="probe" if args.probe else "passive",
        at=int(time.time()),
        load1=round(os.getloadavg()[0], 1) if hasattr(os, "getloadavg") else None,
    )
    if args.signal:
        result = {key: result[key] for key in ("status", "regressions", "insufficient")}
    print(json.dumps(result, sort_keys=True, allow_nan=False))
    return {"ok": 0, "regression": 1, "insufficient": 2}[result["status"]]


if __name__ == "__main__":
    sys.exit(main())
