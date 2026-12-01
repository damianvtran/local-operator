"""An operator resume with attachments is ONE launch row (docs/SUBAGENT_COMPOSER.md §7).

Round 1, M4 (QA row 9): the text became the relaunch prompt and the picture
rode a second, text-less operator row buffered on the new record and steered
in at attach — so the child's FIRST provider call carried text only, the image
arrived on the second call, and when the first step was a tool the urgent
steer cancelled it. The attachments now ride the relaunch itself
(``run_subagent(launch_attachments=…)`` → ``_launch_media`` → ``child.prompt``),
so the first request the resumed child builds carries text AND image in one
user row, and no steer is queued on it at all.

Driven through a REAL parent ``Session`` and a REAL child launched by
``Session._launch_subagent`` on a scripted provider that records every
``ChatRequest`` — the same real path the reviewer's rig used.
"""

from __future__ import annotations

import asyncio
import os
from pathlib import Path
from typing import Any

import pytest

from local_operator.harness.comms import extract_operator_message
from local_operator.harness.types import (
    ChatRequest,
    ImageContent,
    Message,
    ModelSpec,
    StreamEndEvent,
    StreamTextDelta,
    TextContent,
)
from local_operator.session.session import Session
from local_operator.session.transcript import Transcript

MODEL = ModelSpec(provider="test", model_id="m", context_window=100_000)
PNG = ImageContent(data="iVBORw0KGgo=", mime_type="image/png")
# The parent's system prompt is this one sentinel block; a child built by
# ``run_subagent`` gets its own multi-block prompt, so ``system_blocks`` tells
# the two apart on a provider the parent and child SHARE.
PARENT_BLOCKS = ["parent"]


def _text(body: str):
    async def gen():
        yield StreamTextDelta(delta=body)
        yield StreamEndEvent(stop_reason="stop")

    return gen()


class RecordingProvider:
    """Answers one line per call and keeps every request's message list."""

    def __init__(self) -> None:
        self.requests: list[ChatRequest] = []

    def __call__(self, request: ChatRequest, signal: Any = None):
        self.requests.append(request)
        return _text(f"done {len(self.requests)}")


@pytest.fixture
def iso(tmp_path, monkeypatch):
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path / "config"))
    for key in list(os.environ):
        if key.startswith(("CMUX_", "LOP_")):
            monkeypatch.delenv(key, raising=False)
    return tmp_path


async def _wait(predicate, timeout: float = 15.0) -> None:
    for _ in range(int(timeout * 20)):
        if predicate():
            return
        await asyncio.sleep(0.05)
    raise AssertionError("condition never became true")


def _finished(parent: Session, job_id: str) -> bool:
    """Record settled AND the job row off ``running`` (resume checks both)."""
    job = parent.jobs.get(job_id)
    return (
        parent.subagent_comms.classify_target(job_id)[1] == "settled"
        and job is not None
        and job.status != "running"
    )


def _user_rows(request: ChatRequest) -> list[Message]:
    return [m for m in request.messages if isinstance(m, Message) and m.role == "user"]


def _child_calls(provider: RecordingProvider) -> list[ChatRequest]:
    """Only the CHILD's provider calls.

    The provider is shared with the parent, whose own wake turns (the
    completion notice, the "operator resumed your subagent" notice) are
    recorded too — and they land asynchronously AFTER the child's job row
    settles, so a raw ``len(provider.requests)`` read right after
    ``_finished`` flips is a race on the parent's wake scheduling (the
    convergence round saw it fail 2/9 alone). The child's own calls are all in
    by the time its job has settled, so counting only those is stable.
    """
    return [r for r in provider.requests if r.system_blocks != PARENT_BLOCKS]


@pytest.mark.asyncio
async def test_a_resume_with_an_image_lands_as_one_row_on_the_first_request(iso: Path) -> None:
    provider = RecordingProvider()
    parent = Session(
        model=MODEL,
        stream_fn=provider,
        tools=[],
        transcript=Transcript(iso / "parent"),
        system_blocks_provider=lambda: list(PARENT_BLOCKS),
        cwd=str(iso),
    )
    await parent.async_init()
    try:
        comms = parent.subagent_comms
        job_id = parent._launch_subagent(label="worker", prompt="first brief")
        await _wait(lambda: _finished(parent, job_id))
        first_run = _child_calls(provider)
        assert len(first_run) == 1, [r.system_blocks for r in provider.requests]

        out = await comms.operator_input(
            job_id,
            Message.user("carry on with this picture", [PNG], id="cmd-resume-1"),
            resume=True,
            surface="tui",
        )
        assert out["outcome"] == "resumed" and out["resumed_from"] == job_id
        new_id = out["job_id"]
        await _wait(lambda: _finished(parent, new_id))

        # The resumed child's calls are the child calls recorded after the
        # first run's one; they carry the operator envelope the relaunch
        # prompt is built from.
        child_calls = _child_calls(provider)[len(first_run) :]
        assert all(
            any(extract_operator_message(row.text) is not None for row in _user_rows(r))
            for r in child_calls
        ), [[row.text[:80] for row in _user_rows(r)] for r in child_calls]
        # ONE provider call for the resumed run: nothing was steered in to
        # buy a second one.
        assert len(child_calls) == 1, [len(_user_rows(r)) for r in child_calls]
        launch_row = _user_rows(child_calls[0])[-1]
        kinds = [type(block).__name__ for block in launch_row.content]
        assert "TextContent" in kinds and "ImageContent" in kinds, kinds
        text = "".join(b.text for b in launch_row.content if isinstance(b, TextContent))
        assert extract_operator_message(text) == "carry on with this picture"
        # The picture is on THAT row and nowhere else in any request.
        image_rows = [
            row
            for r in provider.requests
            for row in _user_rows(r)
            if any(isinstance(b, ImageContent) for b in row.content)
        ]
        assert image_rows == [launch_row]
        record = comms._record(new_id)
        assert record is not None and record.pending_operator == []
    finally:
        await asyncio.wait_for(parent.dispose(), timeout=30)
