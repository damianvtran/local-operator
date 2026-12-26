"""Measure concurrent, authenticated desktop /answers through a real loopback owner.

    .venv/bin/python -m scripts.bench_ask_answer --samples 10 --lanes 4 --history 100

Each sample is a burst of distinct queued text asks on one session. The HTTP
client, server and owner share a loop (includes loop contention, not rendering).
Only the model is scripted. Never targets a running daemon or an existing ask.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import secrets
import statistics
import tempfile
import time
from collections import Counter
from contextlib import chdir
from pathlib import Path
from unittest.mock import patch


def summary(values: list[float]) -> dict[str, float]:
    return {
        "n": len(values),
        "median_ms": round(statistics.median(values), 2),
        "p95_ms": round(sorted(values)[math.ceil(0.95 * len(values)) - 1], 2),
        "max_ms": round(max(values), 2),
    }


async def probe(
    root: Path, workspace: Path, token: str, samples: int, lanes: int, history: int
) -> dict[str, int | dict[str, float]]:
    # Delay app imports until HOME, config, credentials and cwd are isolated.
    from local_operator.asks import store
    from tests.e2e.harness import ScriptedStream, text_turn
    from tests.e2e.test_desktop_ask_images import (
        _questions,
        _running_app,
        _write_config,
    )
    from tests.unit.asks.test_store import _queued

    _write_config(root)
    stream = ScriptedStream([text_turn("Received.") for _ in range((samples + 1) * lanes)])
    async with _running_app(root, workspace, stream, token) as (client, target, session, sid):
        queue = session.ask_queue()
        # Withdrawn asks exercise the historical fold and projection without
        # owing the owner synthetic deliveries. Seed outside the timed region.
        for i in range(history):
            at = store.now_ms() - 2 * (history - i)
            key = f"a-prior-{i}"
            queued = _queued(key, at=at, questions=_questions())
            retired = {
                "v": store.EVENT_SCHEMA,
                "kind": store.EVENT_WITHDRAWN,
                "ask_id": key,
                "at": at + 1,
            }
            for event in (queued, retired):
                if not store.append_event(queue.session_dir, event):
                    raise RuntimeError("Unable to seed synthetic history")
        expected: list[str] = []
        accepted: list[float] = []
        refused: list[float] = []

        async def post(ask_id: str, status: int) -> float:
            body = {"ask_id": ask_id, "answers": {"q1": ["A"]}}
            start = time.perf_counter()
            response = await client.post(target + "/answers", json=body)
            elapsed = (time.perf_counter() - start) * 1000
            if response.status_code != status:
                raise RuntimeError(f"Expected {status}, got {response.status_code}")
            return elapsed

        for batch in range(samples + 1):
            ids = []
            for lane in range(lanes):
                questions = _questions()
                questions[0]["question"] = f"Which design for {batch}:{lane}?"
                ids.append(queue.enqueue(questions, None)["details"]["ask_id"])
            expected.extend(ids)
            times = await asyncio.gather(*(post(key, 200) for key in ids))
            # A replay must never be accepted or produce another settlement.
            duplicate = await post(ids[0], 409)
            if batch:  # exclude one warm-up burst
                accepted.extend(times)
                refused.append(duplicate)

        events = store.read_events(root / "sessions" / sid)
        settled = [row for row in events if row.get("kind") == store.EVENT_ANSWERED]
        if Counter(row["ask_id"] for row in settled) != Counter(expected) or any(
            row.get("answers") != {"q1": ["A"]} for row in settled
        ):
            raise RuntimeError("Durable settlements do not match submitted asks")
        if stream.exhausted_at is not None:
            raise RuntimeError("Scripted stream exhausted")
        return {
            "lanes": lanes,
            "history": history,
            "answer": summary(accepted),
            "replay": summary(refused),
        }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=int, default=10)
    parser.add_argument("--lanes", type=int, default=4)
    parser.add_argument("--history", type=int, default=100)
    args = parser.parse_args()
    if not 0 <= args.history <= 250:
        parser.error("choose 0–250 historical asks")
    if not 1 <= args.samples <= 50 or not 1 <= args.lanes <= 8:
        parser.error("choose 1–50 samples and 1–8 lanes (the open ask cap)")
    with tempfile.TemporaryDirectory(dir=os.environ.get("LOCAL_OPERATOR_SCRATCHPAD")) as tmp:
        home = Path(tmp).resolve()
        root, workspace = home / ".local-operator", home / "work"
        root.mkdir()
        workspace.mkdir()
        token = secrets.token_hex(32)
        with (
            chdir(workspace),
            patch.dict(
                os.environ,
                clear=True,
                HOME=str(home),
                PATH=os.defpath,
                LOCAL_OPERATOR_CONFIG_DIR=str(root),
                LOCAL_OPERATOR_DESKTOP_TOKEN=token,
                LOCAL_OPERATOR_NO_NOTIFICATIONS="1",
                GIT_CONFIG_SYSTEM=os.devnull,
                GIT_TERMINAL_PROMPT="0",
                GIT_ASKPASS="/bin/false",
            ),
        ):
            result = asyncio.run(
                probe(root, workspace, token, args.samples, args.lanes, args.history)
            )
        print(json.dumps(result))


if __name__ == "__main__":
    main()
