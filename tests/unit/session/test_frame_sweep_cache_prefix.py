"""Consecutive Anthropic requests across a new-frame event keep the cached prefix.

WHY THIS EXISTS. Subagent prompt-cache prefix breaks were the largest single
cache cost on this fleet: 54% of all Anthropic cache-write tokens over 7 days
(analytics ``calls`` table, breaks = a call <5 min after the previous one whose
cache write is >= 20k tokens and >= 50% of context). Replaying the surviving
transcripts through ``AnthropicClient._build_body`` put the first divergent
byte of those breaks on a blank the session's boundary sweep had just written
over an EARLIER message: a stale screenshot or a superseded re-read, which the
previous request had already carried under a cache marker. Mutating it
invalidates every entry written since. A screenshot loop blanks one such frame
per call, so the provider's ~20-block lookback quickly runs out of reachable
entries and the read collapses to the system head.

Two defects combined, and this test pins both through the real path (Session
-> tool loop -> mid-turn boundary hook -> ``_plan_compaction`` sweep -> the
request the next call sends):

* ``_last_provider_request_ms`` was stamped only when a RUN ended, so for a
  subagent's single long run it stayed 0 and every boundary looked 90 minutes
  idle, which let the idle flush blank everything;
* the warm guard was a token budget (suffix < 8,000 tokens may be rewritten),
  which a frame directly behind the newest one always satisfies.

The assertion is the acceptance property itself: for every pair of
consecutive requests, the second one's encoded messages are byte-identical to
the first one's through the first one's FINAL cache marker. On the old code it
fails at the first new-frame boundary after two frames are resident.
"""

from __future__ import annotations

import base64
import json
import math
from typing import Any

import pytest

from local_operator.compaction.api import CompactionSettings
from local_operator.harness.types import (
    AgentTool,
    ChatRequest,
    ImageContent,
    ModelSpec,
    StreamEndEvent,
    StreamTextDelta,
    StreamToolCallDelta,
    TextContent,
    ToolResult,
    Usage,
)
from local_operator.providers.clients import AnthropicClient
from local_operator.session.session import Session
from local_operator.session.transcript import Transcript

#: Big enough that the context-size gate never fires a summary: this test is
#: about the prune sweep that runs at every boundary, not about compaction.
MODEL = ModelSpec(
    provider="anthropic",
    model_id="claude-opus-5-5",
    context_window=1_000_000,
    supports_images=True,
)

#: Screens the subagent cycles through, re-reading each, the shape of the
#: designer runs that produced the measured breaks (0d598f9ee38e re-read four
#: PNGs in rotation). DISTINCT bytes per screen so a blank is observable.
SCREENS = [f"/scratch/shot-{index}.png" for index in range(3)]
_PIXELS = {path: base64.b64encode(f"png:{path}".encode() * 64).decode() for path in SCREENS}

#: A production-sized brief (~480 KB of text). Load-bearing: the mid-turn
#: boundary reaches the sweep only when the cheap pre-gate cannot rule
#: compaction out, and that gate's ``messages_tokens_upper_bound`` counts text
#: at one token per BYTE. The measured subagents carried 150-280k-token
#: histories (~0.6-1.1 MB), which always cross the 400k trigger, so they swept
#: at every boundary. The exact estimate (~4 bytes/token, ~120k) stays under
#: the trigger, so no compaction pass runs: only the sweep is exercised. A
#: small fixture skips the sweep and passes on any code.
BRIEF = "Audit these screens. " + "context for the audit, " * 21_000


def _read_frame_tool() -> AgentTool:
    """A ``read`` tool returning an image, shaped like the real image read."""

    async def execute(tool_call_id, args, signal, on_update, context):
        path = args["path"]
        return ToolResult(
            tool_call_id=tool_call_id,
            tool_name="read",
            content=[
                TextContent(text=f"Image {path} (image/png, 1024x576)"),
                ImageContent(data=_PIXELS[path], mime_type="image/png"),
            ],
            details={"path": path, "mime_type": "image/png"},
        )

    return AgentTool(
        name="read",
        parameters={"type": "object", "properties": {"path": {"type": "string"}}},
        execute=execute,
    )


def _browser_tool() -> AgentTool:
    """A ``browser`` screenshot that WRITES a capture file, as both hosts do.

    Load-bearing: the stale-frame sweep is gated on the history showing a
    browser capture (``_history_captured_browser_views``: ``details`` carries
    the file ``path`` and its ``bytes``). The measured designer subagents
    screenshotted with ``browser`` and then ``read`` the PNGs back.
    """

    async def execute(tool_call_id, args, signal, on_update, context):
        return ToolResult(
            tool_call_id=tool_call_id,
            tool_name="browser",
            content=[TextContent(text=f"Screenshot saved to {SCREENS[0]} (226612 bytes).")],
            details={"path": SCREENS[0], "bytes": 226_612},
        )

    return AgentTool(
        name="browser",
        parameters={"type": "object", "properties": {"action": {"type": "string"}}},
        execute=execute,
    )


class RecordingStream:
    """Scripted provider: one frame read per call, then a closing answer.

    Each call reports usage, exactly as a real Anthropic stream does: that
    usage completing a call is what must advance the session's provider clock.
    """

    def __init__(self, reads: list[str], *, post_first_frame_text: str = "") -> None:
        self.reads = reads
        self.post_first_frame_text = post_first_frame_text
        self.requests: list[ChatRequest] = []
        #: Each turn request ENCODED AT SEND TIME. Load-bearing: the sweep
        #: blanks messages IN PLACE, and a recorded ChatRequest holds the same
        #: Message objects, so encoding it afterwards would show the blank in
        #: the earlier request too and hide exactly the divergence under test.
        self.sent: list[tuple[list[str], int]] = []
        #: Image-bearing messages per turn request, also counted at send time.
        self.frames_sent: list[int] = []

    def __call__(self, request: ChatRequest, signal: Any):
        self.requests.append(request)
        if request.purpose == "turn":
            self.sent.append(_encoded_messages(request))
            self.frames_sent.append(
                sum(
                    1
                    for message in request.messages
                    if any(isinstance(block, ImageContent) for block in message.content)
                )
            )
        index = len(self.requests) - 1
        usage = Usage(input_tokens=10, output_tokens=5, context_tokens=50_000 + index)

        async def gen():
            if request.purpose != "turn":
                yield StreamTextDelta(delta="summary")
                yield StreamEndEvent(stop_reason="stop", usage=usage)
                return
            if index == 0:
                yield StreamToolCallDelta(
                    index=0,
                    id="call-capture",
                    name="browser",
                    argument_delta=json.dumps({"action": "screenshot"}),
                )
                yield StreamEndEvent(stop_reason="toolUse", usage=usage)
            elif index <= len(self.reads):
                if index == 2 and self.post_first_frame_text:
                    yield StreamTextDelta(delta=self.post_first_frame_text)
                arguments = json.dumps({"path": self.reads[index - 1]})
                yield StreamToolCallDelta(
                    index=0, id=f"call-{index}", name="read", argument_delta=arguments
                )
                yield StreamEndEvent(stop_reason="toolUse", usage=usage)
            else:
                yield StreamTextDelta(delta="done")
                yield StreamEndEvent(stop_reason="stop", usage=usage)

        return gen()


def _encoded_messages(request: ChatRequest) -> tuple[list[str], int]:
    """The request's ``messages`` exactly as the Anthropic wire encodes them.

    Returns one canonical JSON string per message with ``cache_control``
    removed (markers MOVE between requests by design; the bytes they cover
    must not change), plus the index of the message holding the request's
    final message marker.
    """
    body = AnthropicClient()._build_body(request)
    encoded: list[str] = []
    final_marker = -1
    for index, message in enumerate(body["messages"]):
        content = message["content"]
        if isinstance(content, list) and any("cache_control" in block for block in content):
            final_marker = index
        stripped = {
            "role": message["role"],
            "content": (
                [
                    {key: value for key, value in block.items() if key != "cache_control"}
                    for block in content
                ]
                if isinstance(content, list)
                else content
            ),
        }
        encoded.append(json.dumps(stripped, sort_keys=True))
    return encoded, final_marker


@pytest.mark.asyncio
async def test_new_frame_never_rewrites_the_previous_cached_prefix(tmp_path, monkeypatch):
    reads = [SCREENS[index % len(SCREENS)] for index in range(8)]
    stream = RecordingStream(reads)
    session = Session(
        model=MODEL,
        stream_fn=stream,
        tools=[_browser_tool(), _read_frame_tool()],
        transcript=Transcript(tmp_path / "sess"),
        system_blocks_provider=lambda: ["stable instructions", "inventory", "env", "skills"],
        compaction_settings=CompactionSettings(),
    )
    sweeps: list[int] = []
    from local_operator.compaction import api as compaction_api

    real_sweep = compaction_api.prune_stale_frames_in_place

    def counting_sweep(*args: Any, **kwargs: Any):
        sweeps.append(1)
        return real_sweep(*args, **kwargs)

    monkeypatch.setattr(compaction_api, "prune_stale_frames_in_place", counting_sweep)
    try:
        await session.prompt(BRIEF)
    finally:
        await session.dispose()
    assert len(sweeps) >= len(reads), f"the frame sweep ran only {len(sweeps)} times"

    assert len(stream.sent) == len(reads) + 2
    for (before, final_marker), (after, _) in zip(stream.sent, stream.sent[1:]):
        assert final_marker >= 0
        covered = final_marker + 1
        assert after[:covered] == before[:covered], (
            "an earlier message changed between consecutive requests: the "
            "cached prefix through the previous final marker was rewritten"
        )

    # Negative control: the sweep RAN at every boundary (asserted above) with
    # stale frames available to elide. Every read stays resident while the
    # cache is warm (newest-two retention would otherwise leave 2), so the
    # append-only history is the guard holding, not a sweep that found nothing.
    assert stream.frames_sent[-1] == len(reads)


def _divergences(sent: list[tuple[list[str], int]]) -> list[int]:
    """Request indices whose cached prefix (through the previous final
    marker) differs from the request before them."""
    broken: list[int] = []
    for index in range(1, len(sent)):
        before, final_marker = sent[index - 1]
        after, _ = sent[index]
        covered = final_marker + 1
        if after[:covered] != before[:covered]:
            broken.append(index)
    return broken


def _session(
    tmp_path,
    stream,
    model: ModelSpec = MODEL,
    compaction_settings: CompactionSettings | None = None,
) -> Session:
    return Session(
        model=model,
        stream_fn=stream,
        tools=[_browser_tool(), _read_frame_tool()],
        transcript=Transcript(tmp_path / "sess"),
        system_blocks_provider=lambda: ["stable instructions", "inventory", "env", "skills"],
        compaction_settings=compaction_settings or CompactionSettings(),
    )


@pytest.mark.asyncio
async def test_stale_frames_flush_in_one_batch_at_the_ceiling(tmp_path):
    """On an unpriced/default route, warm stale frames are carried until
    STALE_FLUSH_MAX_FRAMES, then ALL go in one batch: exactly one prefix
    divergence, and byte-stable again after.

    Without the ceiling the guard let a screenshot loop climb to 58 resident
    frames and get summarized mid-task (PR #3004 review round 1, M1).
    """
    from local_operator.compaction.pruning import (
        SESSION_KEEP_RECENT_FRAMES,
        STALE_FLUSH_MAX_FRAMES,
    )

    unpriced_model = ModelSpec(
        provider="custom",
        model_id="unpriced-vision",
        context_window=1_000_000,
        supports_images=True,
    )
    reads = [
        SCREENS[index % len(SCREENS)]
        for index in range(STALE_FLUSH_MAX_FRAMES + SESSION_KEEP_RECENT_FRAMES + 4)
    ]
    stream = RecordingStream(reads)
    session = _session(tmp_path, stream, model=unpriced_model)
    try:
        await session.prompt(BRIEF)
    finally:
        await session.dispose()

    broken = _divergences(stream.sent)
    assert len(broken) == 1, f"expected one batch flush, got divergences at {broken}"
    flush_at = broken[0]
    # The batch fired when the stale set reached the ceiling. The sweep runs
    # BEFORE the request that would carry the ceiling-th stale frame, so the
    # most ever sent is one stale frame short of it, plus the retained window.
    assert (
        max(stream.frames_sent[:flush_at])
        == STALE_FLUSH_MAX_FRAMES - 1 + SESSION_KEEP_RECENT_FRAMES
    )
    assert stream.frames_sent[flush_at] <= SESSION_KEEP_RECENT_FRAMES + 1
    # And the history is append-only again after the flush.
    assert all(
        later >= earlier
        for earlier, later in zip(stream.frames_sent[flush_at:], stream.frames_sent[flush_at + 1 :])
    )


@pytest.mark.asyncio
async def test_high_discount_route_extends_stale_frame_ceiling_by_window(tmp_path):
    """A verified >=10x cache-discount route extends the stale-frame ceiling to
    80 on a 200k window and 180 on a 1M window, flushing cleanly in one batch
    without premature prefix breaks."""
    from local_operator.compaction.pruning import (
        SESSION_KEEP_RECENT_FRAMES,
        STALE_FLUSH_HIGH_DISCOUNT_LARGE_MAX_FRAMES,
        STALE_FLUSH_HIGH_DISCOUNT_MAX_FRAMES,
    )

    # 200k Anthropic route stays strictly capped at 80 frames (never > 90 images).
    model_200k = ModelSpec(
        provider="anthropic",
        model_id="claude-opus-5-5",
        context_window=200_000,
        supports_images=True,
    )
    paths_200k = [
        f"/scratch/hd200k-{index}.png"
        for index in range(STALE_FLUSH_HIGH_DISCOUNT_MAX_FRAMES + SESSION_KEEP_RECENT_FRAMES + 2)
    ]
    _PIXELS.update(
        {path: base64.b64encode(f"png:{path}".encode() * 8).decode() for path in paths_200k}
    )
    stream_200k = RecordingStream(
        paths_200k,
        # Heavy surviving post-victim text keeps economic breakeven > 18 turns
        # so this test exercises the route's extended hard ceiling (80 frames).
        post_first_frame_text="context " * 72_000,
    )
    session_200k = _session(
        tmp_path / "200k",
        stream_200k,
        model=model_200k,
        # Keep token compaction off while isolating the 80-frame batch-flush ceiling
        # with heavy post-victim surviving text (~170k tokens total on a 200k window).
        compaction_settings=CompactionSettings(threshold_percent=0.95),
    )
    try:
        await session_200k.prompt("Audit these 200k screens.")
    finally:
        await session_200k.dispose()
        for path in paths_200k:
            _PIXELS.pop(path, None)

    broken_200k = _divergences(stream_200k.sent)
    assert len(broken_200k) == 1, f"expected one batch flush at 80 frames, got {broken_200k}"
    flush_at_200k = broken_200k[0]
    assert (
        max(stream_200k.frames_sent[:flush_at_200k])
        == STALE_FLUSH_HIGH_DISCOUNT_MAX_FRAMES - 1 + SESSION_KEEP_RECENT_FRAMES
    )
    assert max(stream_200k.frames_sent) <= 90
    assert stream_200k.frames_sent[flush_at_200k] <= SESSION_KEEP_RECENT_FRAMES + 1

    # 1M Anthropic route carries past 80 frames and flushes once at 180.
    paths_1m = [
        f"/scratch/hd1m-{index}.png"
        for index in range(
            STALE_FLUSH_HIGH_DISCOUNT_LARGE_MAX_FRAMES + SESSION_KEEP_RECENT_FRAMES + 2
        )
    ]
    _PIXELS.update(
        {path: base64.b64encode(f"png:{path}".encode() * 8).decode() for path in paths_1m}
    )
    stream_1m = RecordingStream(
        paths_1m,
        post_first_frame_text="context " * 165_000,
    )
    session_1m = _session(
        tmp_path / "1m",
        stream_1m,
        model=MODEL,
        compaction_settings=CompactionSettings(threshold_tokens=600_000),
    )
    try:
        await session_1m.prompt("Audit these 1M screens.")
    finally:
        await session_1m.dispose()
        for path in paths_1m:
            _PIXELS.pop(path, None)

    broken_1m = _divergences(stream_1m.sent)
    assert len(broken_1m) == 1, f"expected one batch flush at 180 frames, got {broken_1m}"
    flush_at_1m = broken_1m[0]
    assert (
        max(stream_1m.frames_sent[:flush_at_1m])
        == STALE_FLUSH_HIGH_DISCOUNT_LARGE_MAX_FRAMES - 1 + SESSION_KEEP_RECENT_FRAMES
    )
    assert stream_1m.frames_sent[flush_at_1m] <= SESSION_KEEP_RECENT_FRAMES + 1


@pytest.mark.asyncio
async def test_a_run_after_a_91_minute_gap_flushes_before_its_first_request(tmp_path, monkeypatch):
    """The user's wait between runs is judged before the next run sends
    anything: stale frames go then, while the cache is provably cold, not
    after the cold request (which would cost a second rewrite) and not never
    (PR #3004 review M2, QA Q2)."""
    import local_operator.session.session as session_module

    clock = {"offset": 0.0}
    real_time = session_module.time.time
    monkeypatch.setattr(session_module.time, "time", lambda: real_time() + clock["offset"])

    reads = [SCREENS[index % len(SCREENS)] for index in range(4)]
    stream = RecordingStream(reads)
    session = _session(tmp_path, stream)
    try:
        await session.prompt(BRIEF)
        first_run = len(stream.sent)
        assert stream.frames_sent[-1] == len(reads)  # warm: all carried
        assert _divergences(stream.sent) == []

        clock["offset"] += 91 * 60
        await session.prompt("Anything else?")
    finally:
        await session.dispose()

    # The first request of the second run already carries only the retained
    # frames: the flush happened before it was built.
    from local_operator.compaction.pruning import SESSION_KEEP_RECENT_FRAMES

    assert stream.frames_sent[first_run] == SESSION_KEEP_RECENT_FRAMES
    assert _divergences(stream.sent) == [first_run]


@pytest.mark.asyncio
async def test_a_short_gap_between_runs_keeps_the_prefix(tmp_path, monkeypatch):
    """Negative control for the pre-run sweep: a user who answers inside the
    idle window keeps the cached prefix byte-identical."""
    import local_operator.session.session as session_module

    clock = {"offset": 0.0}
    real_time = session_module.time.time
    monkeypatch.setattr(session_module.time, "time", lambda: real_time() + clock["offset"])

    reads = [SCREENS[index % len(SCREENS)] for index in range(4)]
    stream = RecordingStream(reads)
    session = _session(tmp_path, stream)
    try:
        await session.prompt(BRIEF)
        clock["offset"] += 4 * 60
        await session.prompt("Anything else?")
    finally:
        await session.dispose()
    assert _divergences(stream.sent) == []


@pytest.mark.asyncio
async def test_a_long_run_on_a_200k_model_stays_under_the_image_limit(tmp_path):
    """One long run of small distinct frames on a 200k-window model, with a
    small brief: every compaction trigger stays closed (140 frames is ~170k
    estimated tokens only near the end, and a few MB), so the boundary sweep
    inside ``_plan_compaction`` is never reached. The batch-flush ceiling must
    be judged at the tool boundary anyway, or requests climb past Anthropic's
    100-images-per-request limit (PR #3004 QA round 2, Q5: peak 112 images,
    the frame sweep reached in 2 of 142 boundaries).
    """
    paths = [f"/scratch/small-{index}.png" for index in range(140)]
    pixels = {path: base64.b64encode(f"png:{path}".encode() * 8).decode() for path in paths}
    _PIXELS.update(pixels)
    small_model = ModelSpec(
        provider="anthropic",
        model_id="claude-haiku-4-5",
        context_window=200_000,
        supports_images=True,
    )
    stream = RecordingStream(paths)
    session = _session(tmp_path, stream, model=small_model)
    try:
        await session.prompt("Audit these screens.")
    finally:
        await session.dispose()
        for path in paths:
            _PIXELS.pop(path, None)

    from local_operator.compaction.pruning import (
        SESSION_KEEP_RECENT_FRAMES,
        STALE_FLUSH_HIGH_DISCOUNT_MAX_FRAMES,
    )

    assert len(stream.frames_sent) == len(paths) + 2
    # 90 is the provider limit (100) less the margin; on high-discount routes
    # (claude-haiku-4-5 has a 0.08 read/write ratio), the extended 80-frame
    # ceiling holds the run strictly below 90 (80 - 1 stale + 2 retained = 81).
    assert max(stream.frames_sent) <= 90
    assert (
        max(stream.frames_sent) <= STALE_FLUSH_HIGH_DISCOUNT_MAX_FRAMES + SESSION_KEEP_RECENT_FRAMES
    )


@pytest.mark.asyncio
async def test_mcp_screen_captures_batch_flush_without_premature_snapcompact_and_protect_reads(
    tmp_path,
):
    """End-to-end OSWorld-shaped MCP screen-capture loop: 16 large captured frames
    (~1.2 MB each, ~19.2 MB unpruned > 16 MB wire trigger) plus an unstamped
    ``read`` image and a user upload, with NO ``browser`` tool calls.

    Proves:
    1. ``_history_captured_browser_views`` enables the sweep on ``captured_frame``
       without requiring ``tool_name == "browser"``;
    2. ``stale_flush_due`` + ``prune_stale_frames_in_place`` flush superseded
       screen frames in clean batches so zero premature ``snapcompact`` passes fire;
    3. The unstamped ``read`` PNG and the user-uploaded PNG stay PROTECTED through
       the final request.
    """
    from local_operator.harness.types import CapturedFrame

    total_steps = 16
    screen_payload = base64.b64encode(b"S" * 900_000).decode("ascii")  # ~1.2 MB base64 per frame
    doc_payload = base64.b64encode(b"DOC-PNG-PROTECTED" * 64).decode("ascii")
    user_payload = base64.b64encode(b"USER-UPLOAD-PROTECTED" * 64).decode("ascii")
    scope = "mcp:sess-osworld:episode-actions:apply_actions"

    async def execute_action(tool_call_id, args, signal, on_update, context):
        step = args["step"]
        return ToolResult(
            tool_call_id=tool_call_id,
            tool_name="mcp__episode_actions_apply_actions",
            content=[
                TextContent(text=f"Step: {step}\nObservation ID: obs-{step}"),
                ImageContent(
                    data=screen_payload,
                    mime_type="image/png",
                    captured_frame=CapturedFrame(
                        stream_id="screen",
                        revision_id=f"obs-{step}",
                        producer_scope=scope,
                    ),
                ),
            ],
        )

    async def execute_read(tool_call_id, args, signal, on_update, context):
        path = args["path"]
        return ToolResult(
            tool_call_id=tool_call_id,
            tool_name="read",
            content=[
                TextContent(text=f"Image {path} (image/png, 800x600)"),
                ImageContent(data=doc_payload, mime_type="image/png"),
            ],
            details={"path": path, "mime_type": "image/png"},
        )

    action_tool = AgentTool(
        name="mcp__episode_actions_apply_actions",
        parameters={"type": "object", "properties": {"step": {"type": "integer"}}},
        execute=execute_action,
    )
    read_tool = AgentTool(
        name="read",
        parameters={"type": "object", "properties": {"path": {"type": "string"}}},
        execute=execute_read,
    )

    class McpScreenStream:
        def __init__(self) -> None:
            self.requests: list[ChatRequest] = []
            self.sent: list[tuple[list[str], int]] = []
            self.frames_sent: list[int] = []
            self.final_images: list[ImageContent] = []

        def __call__(self, request: ChatRequest, signal: Any):
            self.requests.append(request)
            if request.purpose == "turn":
                self.sent.append(_encoded_messages(request))
                images = [
                    block
                    for message in request.messages
                    for block in message.content
                    if isinstance(block, ImageContent)
                ]
                self.frames_sent.append(len(images))
                self.final_images = images
            index = len(self.requests) - 1
            usage = Usage(input_tokens=10, output_tokens=5, context_tokens=30_000 + index)

            async def gen():
                if request.purpose != "turn":
                    yield StreamTextDelta(delta="summary")
                    yield StreamEndEvent(stop_reason="stop", usage=usage)
                    return
                if index == 0:
                    yield StreamToolCallDelta(
                        index=0,
                        id="call-read-doc",
                        name="read",
                        argument_delta=json.dumps({"path": "/docs/spec.png"}),
                    )
                    yield StreamEndEvent(stop_reason="toolUse", usage=usage)
                elif index <= total_steps:
                    yield StreamToolCallDelta(
                        index=0,
                        id=f"call-act-{index}",
                        name="mcp__episode_actions_apply_actions",
                        argument_delta=json.dumps({"step": index}),
                    )
                    yield StreamEndEvent(stop_reason="toolUse", usage=usage)
                else:
                    yield StreamTextDelta(delta="finished")
                    yield StreamEndEvent(stop_reason="stop", usage=usage)

            return gen()

    stream = McpScreenStream()
    session = Session(
        model=MODEL,
        stream_fn=stream,
        tools=[action_tool, read_tool],
        transcript=Transcript(tmp_path / "sess-mcp"),
        system_blocks_provider=lambda: ["stable instructions", "inventory", "env", "skills"],
        compaction_settings=CompactionSettings(wire_bytes_trigger=16_000_000),
    )
    try:
        await session.prompt(
            "Complete the desktop task.",
            images=[ImageContent(data=user_payload, mime_type="image/png")],
        )
    finally:
        await session.dispose()

    # Zero compaction/snapcompact passes fired despite 16 x ~1.2 MB (>16 MB total) frames.
    assert all(req.purpose == "turn" for req in stream.requests)
    assert not any(entry.type == "compaction" for entry in session._transcript.entries())

    # Batch flushes bounded resident frames well below 16 + 2 = 18, governed by
    # whichever of STALE_FLUSH_MAX_FRAMES or STALE_FLUSH_WIRE_TRIGGER_SHARE hits first.
    from local_operator.compaction.pruning import (
        SESSION_KEEP_RECENT_FRAMES,
        STALE_FLUSH_MAX_FRAMES,
        STALE_FLUSH_WIRE_TRIGGER_SHARE,
    )

    wire_stale_cap = math.ceil(STALE_FLUSH_WIRE_TRIGGER_SHARE * 16_000_000 / len(screen_payload))
    max_expected_frames = (
        min(STALE_FLUSH_MAX_FRAMES, wire_stale_cap) - 1 + SESSION_KEEP_RECENT_FRAMES + 2
    )
    assert max(stream.frames_sent) <= max_expected_frames
    assert max(stream.frames_sent) < total_steps + 2
    broken = _divergences(stream.sent)
    assert len(broken) >= 1, "expected at least one batch flush across 16 large frames"
    assert len(broken) < total_steps // 2, f"expected batch flushes, not per-turn breaks: {broken}"

    # Unstamped read image, user upload, and the latest screen capture all survive intact.
    final_data = [img.data for img in stream.final_images]
    assert user_payload in final_data, "user upload must stay protected"
    assert doc_payload in final_data, "unstamped read image must stay protected"
    final_screen_revs = [
        img.captured_frame.revision_id
        for img in stream.final_images
        if img.captured_frame is not None
    ]
    assert f"obs-{total_steps}" in final_screen_revs


@pytest.mark.asyncio
async def test_stale_flush_skips_pricing_on_text_only_and_handles_openai_and_openrouter(
    tmp_path, monkeypatch
):
    """Pricing is skipped on text-only boundaries (zero stale images), OpenAI
    with verified service tier uses the conservative read/input bound, unknown
    service tiers fail closed, and OpenRouter Gemini uses max(write, input)."""
    from local_operator.compaction import api as compaction_api
    from local_operator.harness.types import Message

    stream = RecordingStream([])
    session = _session(tmp_path, stream, model=MODEL)
    try:
        price_calls: list[int] = []

        async def spy_ratio() -> float | None:
            price_calls.append(1)
            return 0.04

        monkeypatch.setattr(session, "_stale_flush_cache_ratio", spy_ratio)
        text_only = [
            Message(
                id="r1",
                role="tool",
                tool_call_id="c1",
                tool_name="read",
                content=[TextContent(text="alpha " * 500)],
                provider_payload={"details": {"path": "/repo/a.py"}},
            ),
            Message(id="a1", role="assistant", content=[TextContent(text="ok")]),
            Message(
                id="r2",
                role="tool",
                tool_call_id="c2",
                tool_name="read",
                content=[TextContent(text="beta")],
                provider_payload={"details": {"path": "/repo/a.py"}},
            ),
        ]
        await session._sweep_stale_outputs(
            compaction_api, CompactionSettings(), text_only, only_if_due=True
        )
        assert price_calls == [], "text-only boundary must not run route price lookup"
    finally:
        await session.dispose()

    # OpenAI verified tier falls back to conservative p_read / p_input bound;
    # unknown tier fails closed to None.
    openai_session = _session(
        tmp_path / "openai",
        RecordingStream([]),
        model=ModelSpec(
            provider="openai",
            model_id="gpt-6.2-sol",
            context_window=1_050_000,
            supports_images=True,
        ),
    )
    try:
        openai_session._last_usage = Usage(
            input_tokens=50_000, context_tokens=50_000, openai_service_tier="default"
        )
        ratio = await openai_session._stale_flush_cache_ratio()
        assert ratio is not None and ratio == pytest.approx(0.05, rel=1e-3)

        openai_session._last_usage = Usage(
            input_tokens=50_000, context_tokens=50_000, openai_service_tier="unknown"
        )
        assert await openai_session._stale_flush_cache_ratio() is None
    finally:
        await openai_session.dispose()

    # OpenRouter Gemini 4 has a tiny storage-surcharge cache_writes_price;
    # max(p_write, p_input) keeps the true 0.05 read/write discount ratio.
    or_gemini_session = _session(
        tmp_path / "or-gemini",
        RecordingStream([]),
        model=ModelSpec(
            provider="openrouter",
            model_id="google/gemini-4-neon",
            context_window=1_048_576,
            supports_images=True,
        ),
    )
    try:
        or_gemini_session._last_usage = Usage(input_tokens=50_000, context_tokens=50_000)
        ratio = await or_gemini_session._stale_flush_cache_ratio()
        assert ratio is not None and ratio == pytest.approx(0.05, rel=1e-3)
    finally:
        await or_gemini_session.dispose()


@pytest.mark.asyncio
async def test_exact_ten_x_routes_never_flip_on_non_round_token_counts(tmp_path):
    """Exact-0.10 routes must never flip to the 24-frame legacy ceiling due to
    micro-USD rounding or IEEE-754 float division drift across arbitrary token
    counts (PR #4838 review M1 / QA Q4)."""
    from typing import Literal

    from local_operator.compaction import api as compaction_api
    from local_operator.compaction.pruning import (
        SESSION_KEEP_RECENT_FRAMES,
        STALE_FLUSH_HIGH_DISCOUNT_LARGE_MAX_FRAMES,
        STALE_FLUSH_MAX_FRAMES,
        stale_flush_ceilings_for_route,
    )
    from local_operator.harness.types import CapturedFrame, Message

    routes: list[tuple[str, str, Literal["default", "fast", "unknown"] | None, int, list[int]]] = [
        ("openai", "gpt-6-sol", "default", 1_050_000, [5017, 20003, 20007]),
        ("openai", "gpt-5.4", "default", 1_050_000, [5017, 20003, 20007]),
        ("google", "gemini-2.5-pro", None, 1_048_576, [5017, 20003, 20007]),
        ("google", "gemini-2.5-flash", None, 1_048_576, [5017, 20003, 20007]),
    ]
    sweep_counts = list(range(20_000, 20_200))

    def _captured_frames(count: int) -> list[Message]:
        return [
            Message(
                id=f"f-{i}",
                role="tool",
                tool_call_id=f"c-{i}",
                tool_name="mcp__screen_capture",
                content=[
                    TextContent(text=f"shot {i}"),
                    ImageContent(
                        data="aGVsbG8=",
                        mime_type="image/png",
                        captured_frame=CapturedFrame(
                            stream_id="screen",
                            revision_id=f"obs-{i}",
                            producer_scope="mcp:test:screen",
                        ),
                    ),
                ],
            )
            for i in range(count)
        ]

    for provider, model_id, tier, window, spot_counts in routes:
        model = ModelSpec(
            provider=provider,
            model_id=model_id,
            context_window=window,
            supports_images=True,
        )
        session = _session(tmp_path / f"{provider}-{model_id}", RecordingStream([]), model=model)
        try:
            for ctx in [*spot_counts, *sweep_counts]:
                session._last_usage = Usage(
                    input_tokens=ctx, context_tokens=ctx, openai_service_tier=tier
                )
                ratio = await session._stale_flush_cache_ratio()
                assert ratio is not None, f"{provider}/{model_id} ctx={ctx} returned None"
                max_frames, _, _ = stale_flush_ceilings_for_route(
                    model=model, context_window=window, cache_read_to_write_ratio=ratio
                )
                assert max_frames == STALE_FLUSH_HIGH_DISCOUNT_LARGE_MAX_FRAMES, (
                    f"{provider}/{model_id} ctx={ctx} flipped to {max_frames} "
                    f"with ratio={ratio!r}"
                )

            # Live sweep check at non-round token count: with heavy surviving
            # post-victim text (so economic breakeven does not fire early), 24
            # stale frames (+2 retained) must NOT flush prematurely via legacy
            # max_frames=24, while 180 stale frames (+2 retained) DO flush.
            session._last_usage = Usage(
                input_tokens=spot_counts[1],
                context_tokens=spot_counts[1],
                openai_service_tier=tier,
            )
            heavy_24 = _captured_frames(STALE_FLUSH_MAX_FRAMES + SESSION_KEEP_RECENT_FRAMES)
            heavy_24.insert(1, Message.assistant("context " * 60_000))
            flushed_24 = await session._sweep_stale_outputs(
                compaction_api,
                CompactionSettings(),
                heavy_24,
                only_if_due=True,
            )
            assert flushed_24 is False, f"{provider}/{model_id} flushed prematurely at 24 frames"
            heavy_180 = _captured_frames(
                STALE_FLUSH_HIGH_DISCOUNT_LARGE_MAX_FRAMES + SESSION_KEEP_RECENT_FRAMES
            )
            heavy_180.insert(1, Message.assistant("context " * 60_000))
            flushed_180 = await session._sweep_stale_outputs(
                compaction_api,
                CompactionSettings(),
                heavy_180,
                only_if_due=True,
            )
            assert flushed_180 is True, f"{provider}/{model_id} failed to flush at 180 frames"
        finally:
            await session.dispose()


@pytest.mark.asyncio
async def test_openai_login_flavour_provenance_and_single_diagnosis_debug_pass(
    tmp_path, monkeypatch, caplog
):
    """Covers PR #4838 review m2 (canonical OpenAI provider check in
    ``_economic_price_provenance``) and m3 (single ``stale_flush_reason`` pass
    without duplicate diagnosis/DEBUG logs under ``DEBUG`` logging)."""
    import logging

    from local_operator.compaction import api as compaction_api
    from local_operator.compaction import pruning as pruning_module
    from local_operator.compaction.pruning import (
        SESSION_KEEP_RECENT_FRAMES,
        STALE_FLUSH_MAX_FRAMES,
    )
    from local_operator.harness.types import CapturedFrame, Message

    # m2: login flavour ``openai-device`` canonicalizes to ``openai`` so an
    # unverified service tier fails closed in ``_economic_price_provenance``.
    device_model = ModelSpec(
        provider="openai-device",
        model_id="gpt-6.2-sol",
        context_window=1_050_000,
        supports_images=True,
    )
    device_session = _session(tmp_path / "openai-device", RecordingStream([]), model=device_model)
    try:
        device_session._last_usage = Usage(
            input_tokens=50_000, context_tokens=50_000, openai_service_tier="unknown"
        )
        assert device_session._economic_price_provenance("openai-device") is None
        assert await device_session._stale_flush_cache_ratio() is None

        device_session._last_usage = Usage(
            input_tokens=50_000, context_tokens=50_000, openai_service_tier="default"
        )
        assert device_session._economic_price_provenance("openai-device") is not None
        ratio = await device_session._stale_flush_cache_ratio()
        assert ratio is not None and ratio == pytest.approx(0.05, rel=1e-6)
    finally:
        await device_session.dispose()

    # m3: under DEBUG logging, ``_sweep_stale_outputs`` runs
    # ``_stale_flush_diagnosis`` exactly once and emits one flush debug record.
    unpriced_model = ModelSpec(
        provider="custom",
        model_id="unpriced-vision",
        context_window=1_000_000,
        supports_images=True,
    )
    session = _session(tmp_path / "m3-debug", RecordingStream([]), model=unpriced_model)
    try:
        diagnosis_calls = 0
        real_diagnosis = pruning_module._stale_flush_diagnosis

        def counting_diagnosis(*args, **kwargs):
            nonlocal diagnosis_calls
            diagnosis_calls += 1
            return real_diagnosis(*args, **kwargs)

        monkeypatch.setattr(pruning_module, "_stale_flush_diagnosis", counting_diagnosis)
        frames = [
            Message(
                id=f"m3-{i}",
                role="tool",
                tool_call_id=f"m3-c-{i}",
                tool_name="mcp__screen_capture",
                content=[
                    TextContent(text=f"shot {i}"),
                    ImageContent(
                        data="aGVsbG8=",
                        mime_type="image/png",
                        captured_frame=CapturedFrame(
                            stream_id="screen",
                            revision_id=f"obs-{i}",
                            producer_scope="mcp:test:screen",
                        ),
                    ),
                ],
            )
            for i in range(STALE_FLUSH_MAX_FRAMES + SESSION_KEEP_RECENT_FRAMES)
        ]
        with caplog.at_level(logging.DEBUG):
            flushed = await session._sweep_stale_outputs(
                compaction_api, CompactionSettings(), frames, only_if_due=True
            )
        assert flushed is True
        assert diagnosis_calls == 1, f"expected 1 diagnosis pass, got {diagnosis_calls}"
        flush_logs = [
            r.getMessage()
            for r in caplog.records
            if "stale batch flush due:" in r.getMessage() or "stale flush due:" in r.getMessage()
        ]
        assert len(flush_logs) == 1, f"expected 1 flush debug log, got {flush_logs}"
        assert "reason=stale_frames" in flush_logs[0]
    finally:
        await session.dispose()


@pytest.mark.asyncio
async def test_openai_proxy_tier_invariant_fallback_and_fail_closed_controls(tmp_path):
    """Tier-invariant OpenAI proxy fallback in ``_stale_flush_cache_ratio``:

    - Behind a custom ``base_url`` proxy, ``openai_service_tier`` is ``None``.
      When ``cache_read_tokens > 0`` proves the proxy caches and the model is in
      ``_OPENAI_FAST_DOUBLE_MODELS`` (e.g. ``gpt-6.2-sol``), the ratio resolves
      to ``0.05`` and unlocks ``(180, 512_000, 200)`` on an 872k window while
      keeping ``_economic_price_provenance`` fail-closed for dollar pricing.
    - Negative controls fail closed to ``None`` -> legacy ``(24, 128_000, 50)``:
      uncached proxy (``cache_read_tokens=0``), explicit ``tier="unknown"``,
      non-double model (``gpt-5.4``), route mismatch, and uncached
      ``openai-device``.
    """
    from local_operator.compaction import api as compaction_api
    from local_operator.compaction.pruning import (
        SESSION_KEEP_RECENT_FRAMES,
        STALE_FLUSH_HIGH_DISCOUNT_LARGE_MAX_FRAMES,
        STALE_FLUSH_HIGH_DISCOUNT_LARGE_MAX_REQUEST_IMAGES,
        STALE_FLUSH_HIGH_DISCOUNT_LARGE_MAX_TEXT_BYTES,
        STALE_FLUSH_MAX_FRAMES,
        STALE_FLUSH_MAX_REQUEST_IMAGES,
        STALE_FLUSH_MAX_TEXT_BYTES,
        stale_flush_ceilings_for_route,
    )
    from local_operator.harness.types import CapturedFrame, Message

    legacy = (STALE_FLUSH_MAX_FRAMES, STALE_FLUSH_MAX_TEXT_BYTES, STALE_FLUSH_MAX_REQUEST_IMAGES)
    large = (
        STALE_FLUSH_HIGH_DISCOUNT_LARGE_MAX_FRAMES,
        STALE_FLUSH_HIGH_DISCOUNT_LARGE_MAX_TEXT_BYTES,
        STALE_FLUSH_HIGH_DISCOUNT_LARGE_MAX_REQUEST_IMAGES,
    )

    def _captured_frames(count: int) -> list[Message]:
        return [
            Message(
                id=f"proxy-f-{i}",
                role="tool",
                tool_call_id=f"proxy-c-{i}",
                tool_name="mcp__screen_capture",
                content=[
                    TextContent(text=f"shot {i}"),
                    ImageContent(
                        data="aGVsbG8=",
                        mime_type="image/png",
                        captured_frame=CapturedFrame(
                            stream_id="screen",
                            revision_id=f"obs-{i}",
                            producer_scope="mcp:test:screen",
                        ),
                    ),
                ],
            )
            for i in range(count)
        ]

    sol_872k = ModelSpec(
        provider="openai",
        model_id="gpt-6.2-sol",
        context_window=872_000,
        supports_images=True,
    )
    session = _session(tmp_path / "openai-proxy", RecordingStream([]), model=sol_872k)
    try:
        # 1. Direct OpenAI (tier="default") -> ratio=0.05 -> (180, 512_000, 200),
        #    and live sweep (with heavy surviving post-victim text so the
        #    economic breakeven check stays quiet) allows 150 stale frames and
        #    flushes at 180.
        session._last_usage = Usage(
            input_tokens=50_000, context_tokens=50_000, openai_service_tier="default"
        )
        direct_ratio = await session._stale_flush_cache_ratio()
        assert direct_ratio == pytest.approx(0.05, rel=1e-6)
        assert (
            stale_flush_ceilings_for_route(
                model=sol_872k,
                context_window=sol_872k.context_window,
                cache_read_to_write_ratio=direct_ratio,
            )
            == large
        )
        heavy_90 = _captured_frames(90 + SESSION_KEEP_RECENT_FRAMES)
        heavy_90.insert(1, Message.assistant("context " * 175_000))
        assert (
            await session._sweep_stale_outputs(
                compaction_api,
                CompactionSettings(),
                heavy_90,
                only_if_due=True,
            )
            is False
        )
        heavy_150 = _captured_frames(
            STALE_FLUSH_HIGH_DISCOUNT_LARGE_MAX_FRAMES + SESSION_KEEP_RECENT_FRAMES
        )
        heavy_150.insert(1, Message.assistant("context " * 175_000))
        assert (
            await session._sweep_stale_outputs(
                compaction_api,
                CompactionSettings(),
                heavy_150,
                only_if_due=True,
            )
            is True
        )

        # 2. Custom OpenAI proxy (tier=None, cache_read_tokens=5000) -> ratio=0.05
        #    -> (180, 512_000, 200), while dollar provenance stays fail-closed!
        session._last_usage = Usage(
            input_tokens=50_000,
            context_tokens=50_000,
            cache_read_tokens=5_000,
            openai_service_tier=None,
        )
        assert session._economic_price_provenance("openai") is None
        proxy_ratio = await session._stale_flush_cache_ratio()
        assert proxy_ratio == pytest.approx(0.05, rel=1e-6)
        assert (
            stale_flush_ceilings_for_route(
                model=sol_872k,
                context_window=sol_872k.context_window,
                cache_read_to_write_ratio=proxy_ratio,
            )
            == large
        )
        heavy_proxy_90 = _captured_frames(90 + SESSION_KEEP_RECENT_FRAMES)
        heavy_proxy_90.insert(1, Message.assistant("context " * 175_000))
        assert (
            await session._sweep_stale_outputs(
                compaction_api,
                CompactionSettings(),
                heavy_proxy_90,
                only_if_due=True,
            )
            is False
        )
        heavy_proxy_150 = _captured_frames(
            STALE_FLUSH_HIGH_DISCOUNT_LARGE_MAX_FRAMES + SESSION_KEEP_RECENT_FRAMES
        )
        heavy_proxy_150.insert(1, Message.assistant("context " * 175_000))
        assert (
            await session._sweep_stale_outputs(
                compaction_api,
                CompactionSettings(),
                heavy_proxy_150,
                only_if_due=True,
            )
            is True
        )

        # 3. Fail-closed: uncached proxy (tier=None, cache_read_tokens=0) -> None -> legacy.
        session._last_usage = Usage(
            input_tokens=50_000,
            context_tokens=50_000,
            cache_read_tokens=0,
            openai_service_tier=None,
        )
        uncached_ratio = await session._stale_flush_cache_ratio()
        assert uncached_ratio is None
        assert (
            stale_flush_ceilings_for_route(
                model=sol_872k,
                context_window=sol_872k.context_window,
                cache_read_to_write_ratio=uncached_ratio,
            )
            == legacy
        )

        # 4. Fail-closed: explicit tier="unknown" even with cache_read_tokens=5000 -> None.
        session._last_usage = Usage(
            input_tokens=50_000,
            context_tokens=50_000,
            cache_read_tokens=5_000,
            openai_service_tier="unknown",
        )
        unknown_ratio = await session._stale_flush_cache_ratio()
        assert unknown_ratio is None
        assert (
            stale_flush_ceilings_for_route(
                model=sol_872k,
                context_window=sol_872k.context_window,
                cache_read_to_write_ratio=unknown_ratio,
            )
            == legacy
        )

        # 5. Fail-closed: route mismatch -> None.
        session._last_usage = Usage(
            input_tokens=50_000,
            context_tokens=50_000,
            cache_read_tokens=5_000,
            openai_service_tier=None,
        )
        session._idle_cache_route = ("openai", "gpt-6-astra")
        assert await session._stale_flush_cache_ratio() is None
        session._idle_cache_route = None
    finally:
        await session.dispose()

    # 6. Fail-closed: non-double model (gpt-5.4) with tier=None, cache_read_tokens=5000 -> None.
    gpt54_model = ModelSpec(
        provider="openai",
        model_id="gpt-5.4",
        context_window=1_050_000,
        supports_images=True,
    )
    gpt54_session = _session(tmp_path / "gpt54-proxy", RecordingStream([]), model=gpt54_model)
    try:
        gpt54_session._last_usage = Usage(
            input_tokens=50_000,
            context_tokens=50_000,
            cache_read_tokens=5_000,
            openai_service_tier=None,
        )
        gpt54_ratio = await gpt54_session._stale_flush_cache_ratio()
        assert gpt54_ratio is None
        assert (
            stale_flush_ceilings_for_route(
                model=gpt54_model,
                context_window=gpt54_model.context_window,
                cache_read_to_write_ratio=gpt54_ratio,
            )
            == legacy
        )
    finally:
        await gpt54_session.dispose()

    # 7. Fail-closed: openai-device with tier=None, cache_read_tokens=0 -> None.
    device_model = ModelSpec(
        provider="openai-device",
        model_id="gpt-6.2-sol",
        context_window=872_000,
        supports_images=True,
    )
    device_session = _session(tmp_path / "device-uncached", RecordingStream([]), model=device_model)
    try:
        device_session._last_usage = Usage(
            input_tokens=50_000,
            context_tokens=50_000,
            cache_read_tokens=0,
            openai_service_tier=None,
        )
        assert await device_session._stale_flush_cache_ratio() is None
    finally:
        await device_session.dispose()


@pytest.mark.asyncio
async def test_large_window_high_discount_text_only_sweep_raises_text_ceiling_to_512kb(tmp_path):
    """On verified >=10x large-window routes (Anthropic 1M and cached-proxy
    OpenAI gpt-6.2-sol 872k), text-only superseded reads between 128 KB and
    512 KB stay resident without premature prefix breaks, then flush at 512 KB,
    while Anthropic 200k still flushes at 128 KB."""
    from local_operator.compaction import api as compaction_api
    from local_operator.compaction.pruning import (
        STALE_FLUSH_HIGH_DISCOUNT_LARGE_MAX_TEXT_BYTES,
    )
    from local_operator.harness.types import Message

    def _superseded_text(size_bytes: int) -> list[Message]:
        return [
            Message(
                id="txt-old",
                role="tool",
                tool_call_id="c-old",
                tool_name="read",
                content=[TextContent(text="x" * size_bytes)],
                provider_payload={"details": {"path": "/repo/big.log"}},
            ),
            Message(id="a-mid", role="assistant", content=[TextContent(text="checking")]),
            Message(
                id="txt-new",
                role="tool",
                tool_call_id="c-new",
                tool_name="read",
                content=[TextContent(text="fresh")],
                provider_payload={"details": {"path": "/repo/big.log"}},
            ),
        ]

    # Anthropic 1M (claude-sonnet-5-5): 200 KB stays resident; 512 KB flushes.
    sonnet_1m = ModelSpec(
        provider="anthropic",
        model_id="claude-sonnet-5-5",
        context_window=1_000_000,
        supports_images=True,
    )
    s_1m = _session(tmp_path / "text-1m", RecordingStream([]), model=sonnet_1m)
    try:
        s_1m._last_usage = Usage(input_tokens=50_000, context_tokens=50_000)
        assert (
            await s_1m._sweep_stale_outputs(
                compaction_api,
                CompactionSettings(),
                _superseded_text(200_000),
                only_if_due=True,
            )
            is False
        )
        assert (
            await s_1m._sweep_stale_outputs(
                compaction_api,
                CompactionSettings(),
                _superseded_text(STALE_FLUSH_HIGH_DISCOUNT_LARGE_MAX_TEXT_BYTES),
                only_if_due=True,
            )
            is True
        )
    finally:
        await s_1m.dispose()

    # OpenAI gpt-6.2-sol (872k) behind cached proxy: 200 KB stays resident; 512 KB flushes.
    sol_872k = ModelSpec(
        provider="openai",
        model_id="gpt-6.2-sol",
        context_window=872_000,
        supports_images=True,
    )
    s_openai = _session(tmp_path / "text-openai", RecordingStream([]), model=sol_872k)
    try:
        s_openai._last_usage = Usage(
            input_tokens=50_000,
            context_tokens=50_000,
            cache_read_tokens=5_000,
            openai_service_tier=None,
        )
        assert (
            await s_openai._sweep_stale_outputs(
                compaction_api,
                CompactionSettings(),
                _superseded_text(200_000),
                only_if_due=True,
            )
            is False
        )
        assert (
            await s_openai._sweep_stale_outputs(
                compaction_api,
                CompactionSettings(),
                _superseded_text(STALE_FLUSH_HIGH_DISCOUNT_LARGE_MAX_TEXT_BYTES),
                only_if_due=True,
            )
            is True
        )
    finally:
        await s_openai.dispose()

    # Anthropic 200k still flushes at 128 KB (200 KB triggers flush).
    sonnet_200k = ModelSpec(
        provider="anthropic",
        model_id="claude-sonnet-5-5",
        context_window=200_000,
        supports_images=True,
    )
    s_200k = _session(tmp_path / "text-200k", RecordingStream([]), model=sonnet_200k)
    try:
        s_200k._last_usage = Usage(input_tokens=50_000, context_tokens=50_000)
        assert (
            await s_200k._sweep_stale_outputs(
                compaction_api,
                CompactionSettings(),
                _superseded_text(200_000),
                only_if_due=True,
            )
            is True
        )
    finally:
        await s_200k.dispose()


@pytest.mark.asyncio
async def test_openai_proxy_fallback_rejects_foreign_and_post_switch_usage(tmp_path):
    """R1-M1 regression: ``_stale_flush_cache_ratio`` must NEVER borrow a
    departed route's cached ``Usage`` across ``set_model()``, failover route
    invalidation, or cold transcript resume when ``_idle_cache_route`` is
    ``None``, while still unlocking ``0.05`` -> ``(180, 512_000, 200)`` once
    the active ``openai/gpt-6.2-sol`` proxy route serves its own cached turn.
    """
    from local_operator.compaction import api as compaction_api
    from local_operator.compaction.pruning import (
        SESSION_KEEP_RECENT_FRAMES,
        STALE_FLUSH_HIGH_DISCOUNT_LARGE_MAX_FRAMES,
        STALE_FLUSH_HIGH_DISCOUNT_LARGE_MAX_REQUEST_IMAGES,
        STALE_FLUSH_HIGH_DISCOUNT_LARGE_MAX_TEXT_BYTES,
        STALE_FLUSH_MAX_FRAMES,
        stale_flush_ceilings_for_route,
    )
    from local_operator.harness.types import CapturedFrame, Message

    def _captured_frames(stale_count: int) -> list[Message]:
        return [
            Message(
                id=f"r1m1-f-{i}",
                role="tool",
                tool_call_id=f"r1m1-c-{i}",
                tool_name="mcp__screen_capture",
                content=[
                    TextContent(text=f"shot {i}"),
                    ImageContent(
                        data="aGVsbG8=",
                        mime_type="image/png",
                        captured_frame=CapturedFrame(
                            stream_id="screen",
                            revision_id=f"obs-{i}",
                            producer_scope="mcp:test:screen",
                        ),
                    ),
                ],
            )
            for i in range(stale_count + SESSION_KEEP_RECENT_FRAMES)
        ]

    sonnet_1m = ModelSpec(
        provider="anthropic",
        model_id="claude-sonnet-5-5",
        context_window=1_000_000,
        supports_images=True,
    )
    gpt54 = ModelSpec(
        provider="openai",
        model_id="gpt-5.4",
        context_window=1_050_000,
        supports_images=True,
    )
    sol_872k = ModelSpec(
        provider="openai",
        model_id="gpt-6.2-sol",
        context_window=872_000,
        supports_images=True,
    )
    expected_large = (
        STALE_FLUSH_HIGH_DISCOUNT_LARGE_MAX_FRAMES,
        STALE_FLUSH_HIGH_DISCOUNT_LARGE_MAX_TEXT_BYTES,
        STALE_FLUSH_HIGH_DISCOUNT_LARGE_MAX_REQUEST_IMAGES,
    )

    # 1. Cross-provider set_model: anthropic/claude-sonnet-5-5 -> openai/gpt-6.2-sol
    s_cross = _session(tmp_path / "r1m1-cross-provider", RecordingStream([]), model=sonnet_1m)
    try:
        s_cross._last_usage = Usage(
            provider="anthropic",
            model_id="claude-sonnet-5-5",
            input_tokens=10_000,
            cache_read_tokens=40_000,
            context_tokens=50_000,
            openai_service_tier=None,
        )
        s_cross._idle_cache_route = ("anthropic", "claude-sonnet-5-5")
        s_cross.set_model(sol_872k)
        assert s_cross._idle_cache_route is None
        assert await s_cross._stale_flush_cache_ratio() is None
        assert (
            await s_cross._sweep_stale_outputs(
                compaction_api,
                CompactionSettings(),
                _captured_frames(STALE_FLUSH_MAX_FRAMES),
                only_if_due=True,
            )
            is True
        )
    finally:
        await s_cross.dispose()

    # 2. Same-provider switch from non-double model: openai/gpt-5.4 -> openai/gpt-6.2-sol
    s_gpt54 = _session(tmp_path / "r1m1-gpt54-switch", RecordingStream([]), model=gpt54)
    try:
        s_gpt54._last_usage = Usage(
            provider="openai",
            model_id="gpt-5.4",
            input_tokens=10_000,
            cache_read_tokens=40_000,
            context_tokens=50_000,
            openai_service_tier=None,
        )
        s_gpt54._idle_cache_route = ("openai", "gpt-5.4")
        s_gpt54.set_model(sol_872k)
        assert s_gpt54._idle_cache_route is None
        assert await s_gpt54._stale_flush_cache_ratio() is None
        assert (
            await s_gpt54._sweep_stale_outputs(
                compaction_api,
                CompactionSettings(),
                _captured_frames(STALE_FLUSH_MAX_FRAMES),
                only_if_due=True,
            )
            is True
        )
    finally:
        await s_gpt54.dispose()

    # 3. Unstamped (and partially stamped) usage surviving a route switch
    #    (_idle_cache_route is None and _idle_cache_generation > 0) must fail closed.
    s_unstamped = _session(tmp_path / "r1m1-unstamped-switch", RecordingStream([]), model=gpt54)
    try:
        s_unstamped._last_usage = Usage(
            input_tokens=10_000,
            cache_read_tokens=40_000,
            context_tokens=50_000,
            openai_service_tier=None,
        )
        s_unstamped._idle_cache_route = ("openai", "gpt-5.4")
        s_unstamped.set_model(sol_872k)
        assert s_unstamped._idle_cache_route is None
        assert s_unstamped._idle_cache_generation > 0
        assert await s_unstamped._stale_flush_cache_ratio() is None
        assert (
            await s_unstamped._sweep_stale_outputs(
                compaction_api,
                CompactionSettings(),
                _captured_frames(STALE_FLUSH_MAX_FRAMES),
                only_if_due=True,
            )
            is True
        )
        # Partially stamped (provider="openai", model_id=None) also fails closed post-switch.
        s_unstamped._last_usage = Usage(
            provider="openai",
            input_tokens=10_000,
            cache_read_tokens=40_000,
            context_tokens=50_000,
            openai_service_tier=None,
        )
        assert await s_unstamped._stale_flush_cache_ratio() is None

        # Once the active openai/gpt-6.2-sol proxy route actually serves its OWN
        # cached response, _note_usage establishes _idle_cache_route and the
        # ratio resolves to 0.05 -> (180, 512_000, 200) (even unstamped!).
        own_reply = Message(
            id="own-sol-reply",
            role="assistant",
            content=[TextContent(text="ok")],
            usage=Usage(
                input_tokens=10_000,
                cache_read_tokens=5_000,
                context_tokens=50_000,
                openai_service_tier=None,
            ),
        )
        s_unstamped._note_usage([own_reply])
        assert s_unstamped._idle_cache_route == ("openai", "gpt-6.2-sol")
        own_ratio = await s_unstamped._stale_flush_cache_ratio()
        assert own_ratio == pytest.approx(0.05, rel=1e-6)
        assert (
            stale_flush_ceilings_for_route(
                model=sol_872k,
                context_window=sol_872k.context_window,
                cache_read_to_write_ratio=own_ratio,
            )
            == expected_large
        )
        heavy_own_24 = _captured_frames(STALE_FLUSH_MAX_FRAMES)
        heavy_own_24.insert(1, Message.assistant("context " * 35_000))
        assert (
            await s_unstamped._sweep_stale_outputs(
                compaction_api,
                CompactionSettings(),
                heavy_own_24,
                only_if_due=True,
            )
            is False
        )

        # Failover route invalidation clearing _idle_cache_route also fails
        # closed when _last_usage is unstamped before the fallback responds.
        s_unstamped._invalidate_idle_cache_route(gpt54)
        assert s_unstamped._idle_cache_route is None
        assert await s_unstamped._stale_flush_cache_ratio() is None
    finally:
        await s_unstamped.dispose()

    # 4. Cold transcript resume from anthropic/claude-sonnet-5-5 onto openai/gpt-6.2-sol
    #    (both stamped and legacy unstamped transcripts fail closed).
    stamped_path = tmp_path / "r1m1-resume-stamped"
    t_stamped = Transcript(stamped_path)
    await t_stamped.append_message(
        Message(
            id="anth-msg-1",
            role="assistant",
            content=[TextContent(text="prior anthropic answer")],
            usage=Usage(
                provider="anthropic",
                model_id="claude-sonnet-5-5",
                input_tokens=10_000,
                cache_read_tokens=40_000,
                context_tokens=50_000,
                openai_service_tier=None,
            ),
        )
    )
    s_resume_stamped = Session(
        model=sol_872k,
        stream_fn=RecordingStream([]),
        tools=[],
        transcript=Transcript(stamped_path),
        system_blocks_provider=lambda: ["stable"],
        compaction_settings=CompactionSettings(),
        model_source="flag",
    )
    try:
        assert s_resume_stamped._idle_cache_route is None
        assert s_resume_stamped._last_usage is not None
        assert s_resume_stamped._last_usage.provider == "anthropic"
        assert await s_resume_stamped._stale_flush_cache_ratio() is None
        assert (
            await s_resume_stamped._sweep_stale_outputs(
                compaction_api,
                CompactionSettings(),
                _captured_frames(STALE_FLUSH_MAX_FRAMES),
                only_if_due=True,
            )
            is True
        )
    finally:
        await s_resume_stamped.dispose()

    legacy_path = tmp_path / "r1m1-resume-legacy"
    t_legacy = Transcript(legacy_path)
    await t_legacy.append_message(
        Message(
            id="legacy-msg-1",
            role="assistant",
            content=[TextContent(text="prior legacy answer")],
            usage=Usage(
                input_tokens=10_000,
                cache_read_tokens=40_000,
                context_tokens=50_000,
                openai_service_tier=None,
            ),
        )
    )
    s_resume_legacy = Session(
        model=sol_872k,
        stream_fn=RecordingStream([]),
        tools=[],
        transcript=Transcript(legacy_path),
        system_blocks_provider=lambda: ["stable"],
        compaction_settings=CompactionSettings(),
        model_source="flag",
    )
    try:
        assert s_resume_legacy._idle_cache_route is None
        assert s_resume_legacy._last_usage is not None
        assert await s_resume_legacy._stale_flush_cache_ratio() is None
        assert (
            await s_resume_legacy._sweep_stale_outputs(
                compaction_api,
                CompactionSettings(),
                _captured_frames(STALE_FLUSH_MAX_FRAMES),
                only_if_due=True,
            )
            is True
        )
    finally:
        await s_resume_legacy.dispose()


@pytest.mark.asyncio
async def test_provider_aware_wire_byte_headroom_in_session_sweep_and_budget(tmp_path):
    """End-to-end Session proof for provider-aware wire-byte headroom:

    - Anthropic 1M (``claude-sonnet-5-5``): budget 24 MB, trigger 20 MB, stale
      wire ceiling 17.0 MB (0.85 * 20 MB) -> 16 MB of stale frames stay resident
      without flushing; 18 MB flushes cleanly.
    - OpenAI 872k (``gpt-6.2-sol`` direct & cached proxy): budget 36 MB, trigger
      28 MB, stale wire ceiling 23.8 MB (0.85 * 28 MB) -> 22 MB of stale frames
      stay resident; 24 MB flushes cleanly.
    - Explicit user ``wire_bytes_trigger`` / ``wire_bytes_budget`` stays strictly
      at the configured figure and legacy 0.65 share.
    - Route switch to Anthropic 200k immediately invalidates cached ratio and
      returns to 24 MB / 16 MB / 10.4 MB.
    """
    from local_operator.compaction import api as compaction_api
    from local_operator.harness.types import CapturedFrame, Message

    def _heavy_captured_frames(stale_count: int, b64_per_frame: int = 2_000_000) -> list[Message]:
        return [
            Message(
                id=f"wire-f-{i}",
                role="tool",
                tool_call_id=f"wire-c-{i}",
                tool_name="mcp__screen_capture",
                content=[
                    TextContent(text=f"shot {i}"),
                    ImageContent(
                        data="A" * b64_per_frame,
                        mime_type="image/png",
                        captured_frame=CapturedFrame(
                            stream_id="screen",
                            revision_id=f"obs-{i}",
                            producer_scope="mcp:test:screen",
                        ),
                    ),
                ],
            )
            for i in range(stale_count + 2)
        ]

    # 1. Anthropic 1M (claude-sonnet-5-5): 24 MB budget, 20 MB trigger, 17.0 MB stale ceiling.
    sonnet_1m = ModelSpec(
        provider="anthropic",
        model_id="claude-sonnet-5-5",
        context_window=1_000_000,
        supports_images=True,
    )
    s_anth = _session(tmp_path / "wire-anth-1m", RecordingStream([]), model=sonnet_1m)
    try:
        s_anth._last_usage = Usage(input_tokens=50_000, context_tokens=50_000)
        assert s_anth._wire_bytes_budget() == 24_000_000
        assert s_anth._wire_trigger_bytes(compaction_api, CompactionSettings()) == 20_000_000
        # 8 stale * 2 MB (~16 MB) stays under 17.0 MB (previously wiped at 10.4 MB!).
        assert (
            await s_anth._sweep_stale_outputs(
                compaction_api,
                CompactionSettings(),
                _heavy_captured_frames(8),
                only_if_due=True,
            )
            is False
        )
        # 9 stale * 2 MB (~18 MB) crosses 17.0 MB and flushes cleanly.
        assert (
            await s_anth._sweep_stale_outputs(
                compaction_api,
                CompactionSettings(),
                _heavy_captured_frames(9),
                only_if_due=True,
            )
            is True
        )
    finally:
        await s_anth.dispose()

    # 2. OpenAI gpt-6.2-sol (872k): 36 MB budget, 28 MB trigger, 23.8 MB stale ceiling.
    sol_872k = ModelSpec(
        provider="openai",
        model_id="gpt-6.2-sol",
        context_window=872_000,
        supports_images=True,
    )
    s_sol = _session(tmp_path / "wire-openai-sol", RecordingStream([]), model=sol_872k)
    try:
        s_sol._last_usage = Usage(
            input_tokens=50_000,
            context_tokens=50_000,
            cache_read_tokens=5_000,
            openai_service_tier="default",
        )
        assert s_sol._wire_bytes_budget() == 36_000_000
        assert s_sol._wire_trigger_bytes(compaction_api, CompactionSettings()) == 28_000_000
        # 11 stale * 2 MB (~22 MB) stays under 23.8 MB.
        assert (
            await s_sol._sweep_stale_outputs(
                compaction_api,
                CompactionSettings(),
                _heavy_captured_frames(11),
                only_if_due=True,
            )
            is False
        )
        # 12 stale * 2 MB (~24 MB) crosses 23.8 MB and flushes cleanly.
        assert (
            await s_sol._sweep_stale_outputs(
                compaction_api,
                CompactionSettings(),
                _heavy_captured_frames(12),
                only_if_due=True,
            )
            is True
        )
        # Explicit user custom trigger (16 MB pinned) keeps legacy 0.65 share (10.4 MB)!
        pinned = CompactionSettings(wire_bytes_trigger=16_000_000)
        assert s_sol._wire_trigger_bytes(compaction_api, pinned) == 16_000_000
        assert (
            await s_sol._sweep_stale_outputs(
                compaction_api,
                pinned,
                _heavy_captured_frames(6),  # 12 MB >= 10.4 MB
                only_if_due=True,
            )
            is True
        )
        # Route switch to Anthropic 200k drops immediately back to 24 MB / 16 MB / 10.4 MB.
        s_sol.set_model(
            ModelSpec(
                provider="anthropic",
                model_id="claude-sonnet-5-5",
                context_window=200_000,
                supports_images=True,
            )
        )
        assert s_sol._wire_bytes_budget() == 24_000_000
        assert s_sol._wire_trigger_bytes(compaction_api, CompactionSettings()) == 16_000_000
        assert (
            await s_sol._sweep_stale_outputs(
                compaction_api,
                CompactionSettings(),
                _heavy_captured_frames(6),
                only_if_due=True,
            )
            is True
        )
    finally:
        await s_sol.dispose()


@pytest.mark.asyncio
async def test_wire_headroom_resolves_login_flavor_provider_aliases_on_cold_paint_memo(
    tmp_path,
) -> None:
    """Sync ``_wire_route_cache_ratio()`` normalizes login-flavor provider IDs
    (``openai-device``, ``openai-api-key``, ``anthropic-key``) when
    ``_paint_memo`` is cold so they receive the same wire headroom as canonical
    ``openai`` / ``anthropic`` routes."""
    from local_operator.compaction import api as compaction_api
    from local_operator.compaction.thresholds import CompactionSettings
    from local_operator.model.configure import _paint_memo

    cases = [
        ("openai-device", "gpt-6.2-sol", 872_000, 36_000_000, 28_000_000),
        ("openai-api-key", "gpt-6.2-sol", 872_000, 36_000_000, 28_000_000),
        ("anthropic-key", "claude-sonnet-5-5", 1_000_000, 24_000_000, 20_000_000),
    ]
    for provider, model_id, window, expected_budget, expected_trigger in cases:
        _paint_memo.clear()
        spec = ModelSpec(
            provider=provider,
            model_id=model_id,
            context_window=window,
            supports_images=True,
        )
        session = _session(tmp_path / f"alias-{provider}", RecordingStream([]), model=spec)
        try:
            session._last_usage = Usage(
                input_tokens=50_000,
                context_tokens=50_000,
                cache_read_tokens=5_000,
                openai_service_tier="default" if provider.startswith("openai") else None,
            )
            assert session._wire_bytes_budget() == expected_budget
            assert (
                session._wire_trigger_bytes(compaction_api, CompactionSettings())
                == expected_trigger
            )
        finally:
            await session.dispose()


@pytest.mark.asyncio
async def test_explicit_none_cache_ratio_stays_fail_closed_in_wire_helpers_and_sweep(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Explicit ``cache_ratio=None`` must never fall back to
    ``_wire_route_cache_ratio()``: both wire helpers and ``_sweep_stale_outputs``
    must fail closed cleanly to ``24 MB / 16 MB / 10.4 MB`` with zero hybrid
    ``0.65 x 28 MB = 18.2 MB`` mismatch."""
    from local_operator.compaction import api as compaction_api
    from local_operator.compaction.thresholds import CompactionSettings
    from local_operator.harness.types import CapturedFrame, ImageContent, Message

    payload = "B" * 2_000_000

    def _heavy_captured_frames(stale_count: int) -> list[Message]:
        msgs: list[Message] = [Message.user("inspect")]
        for i in range(stale_count + 2):
            msgs.append(Message.assistant(f"step {i}"))
            msgs.append(
                Message(
                    id=f"fc-{i}",
                    role="tool",
                    tool_call_id=f"c-{i}",
                    tool_name="mcp__srv_shot",
                    content=[
                        ImageContent(
                            data=payload,
                            mime_type="image/jpeg",
                            captured_frame=CapturedFrame(
                                stream_id="screen",
                                revision_id=f"r{i}",
                                producer_scope="mcp:sess:srv:shot",
                            ),
                        )
                    ],
                )
            )
        msgs.append(Message.assistant("final"))
        return msgs

    sol_spec = ModelSpec(
        provider="openai",
        model_id="gpt-6.2-sol",
        context_window=872_000,
        supports_images=True,
    )
    session = _session(tmp_path / "fail-closed-none", RecordingStream([]), model=sol_spec)
    try:
        session._last_usage = Usage(
            input_tokens=50_000,
            context_tokens=50_000,
            cache_read_tokens=5_000,
            openai_service_tier="default",
        )
        # Sanity: omitted cache_ratio resolves the OpenAI 872k tier (36 MB / 28 MB).
        assert session._wire_bytes_budget() == 36_000_000
        assert session._wire_trigger_bytes(compaction_api, CompactionSettings()) == 28_000_000
        # Explicit cache_ratio=None MUST fail closed to legacy 24 MB / 16 MB.
        assert session._wire_bytes_budget(cache_ratio=None) == 24_000_000
        assert (
            session._wire_trigger_bytes(compaction_api, CompactionSettings(), cache_ratio=None)
            == 16_000_000
        )

        # When _stale_flush_cache_ratio() fails closed to None, 14 MB stale frames
        # MUST flush at 10.4 MB (0.65 x 16 MB), NOT sit below hybrid 18.2 MB!
        async def _none_ratio() -> float | None:
            return None

        monkeypatch.setattr(session, "_stale_flush_cache_ratio", _none_ratio)
        assert (
            await session._sweep_stale_outputs(
                compaction_api,
                CompactionSettings(),
                _heavy_captured_frames(7),  # 14 MB > 10.4 MB, < 18.2 MB
                only_if_due=True,
            )
            is True
        )
    finally:
        await session.dispose()


@pytest.mark.asyncio
async def test_economic_stale_image_flush_fires_on_thin_high_discount_visual_loop(
    tmp_path,
) -> None:
    """On a verified >=10x large-window route (max_frames=180), a thin visual
    loop with minimal surviving uncached history flushes economically at ~120
    stale frames rather than carrying 180 dead frames in cache reads, while an
    identical loop carrying a massive uncached user prompt (``BRIEF``) defers."""
    from local_operator.compaction.pruning import (
        SESSION_KEEP_RECENT_FRAMES,
        STALE_FLUSH_ECONOMIC_LARGE_WINDOW_MIN_FRAMES,
    )

    paths = [f"/scratch/econ-{i}.png" for i in range(248)]
    _PIXELS.update({path: base64.b64encode(f"png:{path}".encode() * 8).decode() for path in paths})
    stream = RecordingStream(paths)
    session = _session(tmp_path / "econ-1m", stream, model=MODEL)
    try:
        await session.prompt("Audit these screens.")
    finally:
        await session.dispose()

    broken = _divergences(stream.sent)
    assert len(broken) >= 2, f"expected periodic economic flushes across 248 frames, got {broken}"
    assert (
        max(stream.frames_sent)
        <= STALE_FLUSH_ECONOMIC_LARGE_WINDOW_MIN_FRAMES + SESSION_KEEP_RECENT_FRAMES
    )

    # Same loop with heavy uncached user prompt (BRIEF ~120k tokens) must defer
    # below the Gen 25 large-window max_frames=110 ceiling because rewriting
    # messages[0:] exceeds the large-window breakeven cap.
    heavy_paths = paths[:105]
    heavy_stream = RecordingStream(heavy_paths)
    heavy_session = _session(tmp_path / "econ-1m-heavy", heavy_stream, model=MODEL)
    try:
        await heavy_session.prompt(BRIEF)
    finally:
        await heavy_session.dispose()
        for path in paths:
            _PIXELS.pop(path, None)

    assert _divergences(heavy_stream.sent) == []


@pytest.mark.asyncio
async def test_session_reclaims_excess_read_images_without_browser_or_captured_frames(
    tmp_path,
) -> None:
    """Even when ``frames=False`` (no browser screenshots, no ``captured_frame``
    annotations), accumulating distinct ``read`` PNGs crosses the excess
    tool-read threshold, triggers flush via economic breakeven, invokes
    ``prune_stale_frames_in_place`` to blank older reads (keeping caption text),
    preserves the newest 4 ``read`` images and user uploads, and does not
    re-trigger on the next turn."""
    from local_operator.compaction import api as compaction_api
    from local_operator.compaction.pruning import (
        STALE_FRAME_NOTICE,
        STALE_TOOL_READ_IMAGES_KEEP,
    )
    from local_operator.harness.types import Message

    user_img = ImageContent(data="dXNlcg==", mime_type="image/png")
    user_msg = Message.user("Compare these screenshots", images=[user_img])
    read_msgs = [
        Message(
            id=f"read-img-{i}",
            role="tool",
            tool_call_id=f"call-read-img-{i}",
            tool_name="read",
            content=[
                TextContent(text=f"Image /tmp/page-{i}.png (1280x720 png)"),
                ImageContent(data=f"imgdata-{i}", mime_type="image/png"),
            ],
            provider_payload={"details": {"path": f"/tmp/page-{i}.png", "mime_type": "image/png"}},
        )
        for i in range(128)  # 128 >= 48 -> 120 reclaimable (hits 1M economic min 120), 8 kept
    ]
    history: list[Message] = [user_msg]
    for i, msg in enumerate(read_msgs):
        history.append(Message.assistant(f"inspect {i}"))
        history.append(msg)
    history.append(Message.assistant("summary"))

    sonnet_1m = ModelSpec(
        provider="anthropic",
        model_id="claude-sonnet-5-5",
        context_window=1_000_000,
        supports_images=True,
    )
    session = Session(
        model=sonnet_1m,
        stream_fn=RecordingStream([]),
        tools=[],
        transcript=Transcript(tmp_path / "read-only-images"),
        system_blocks_provider=lambda: ["stable"],
        compaction_settings=CompactionSettings(),
    )
    try:
        session._last_usage = Usage(input_tokens=20_000, context_tokens=20_000)
        session._last_provider_request_ms = int(__import__("time").time() * 1000)

        flushed = await session._sweep_stale_outputs(
            compaction_api,
            CompactionSettings(),
            history,
            only_if_due=True,
        )
        assert flushed is True

        # User image stays untouched.
        assert any(isinstance(b, ImageContent) for b in user_msg.content)
        # Oldest 20 read images were blanked with caption text preserved.
        for msg in read_msgs[:-STALE_TOOL_READ_IMAGES_KEEP]:
            assert not any(isinstance(b, ImageContent) for b in msg.content)
            assert STALE_FRAME_NOTICE in msg.text
            assert "/tmp/page-" in msg.text
            assert (msg.provider_payload or {}).get("pruned") is True
        # Newest 4 read images survive intact.
        for msg in read_msgs[-STALE_TOOL_READ_IMAGES_KEEP:]:
            assert any(isinstance(b, ImageContent) for b in msg.content)
            assert (msg.provider_payload or {}).get("pruned") is None

        # Next turn adds one more read image (5 active < 16) -> must NOT re-trigger.
        history.append(
            Message(
                id="read-img-next",
                role="tool",
                tool_call_id="call-read-img-next",
                tool_name="read",
                content=[
                    TextContent(text="Image /tmp/page-24.png (1280x720 png)"),
                    ImageContent(data="imgdata-24", mime_type="image/png"),
                ],
                provider_payload={
                    "details": {"path": "/tmp/page-24.png", "mime_type": "image/png"}
                },
            )
        )
        flushed_again = await session._sweep_stale_outputs(
            compaction_api,
            CompactionSettings(),
            history,
            only_if_due=True,
        )
        assert flushed_again is False
    finally:
        await session.dispose()


@pytest.mark.asyncio
async def test_session_economic_flush_defers_on_high_measured_wire_growth(tmp_path) -> None:
    """When wire prompt growth far exceeds visible text tokens (e.g. hidden
    server-retained thinking under Anthropic clear_thinking_20251015), Session
    feeds ``measured_conversation_tokens`` so economic flush defers instead of
    triggering repeated full-history cache rewrites."""
    from local_operator.compaction import api as compaction_api
    from local_operator.harness.types import Message

    read_msgs = [
        Message(
            id=f"think-img-{i}",
            role="tool",
            tool_call_id=f"call-think-img-{i}",
            tool_name="read",
            content=[
                TextContent(text=f"Image /tmp/slice-{i}.png (1280x720 png)"),
                ImageContent(data=f"slice-{i}", mime_type="image/png"),
            ],
            provider_payload={"details": {"path": f"/tmp/slice-{i}.png", "mime_type": "image/png"}},
        )
        for i in range(94)  # 94 - 6 = 88 reclaimable (< 150 hard ceiling, ~105.6k freed tokens)
    ]
    history: list[Message] = [Message.user("Inspect slices")]
    for i, msg in enumerate(read_msgs):
        history.append(Message.assistant(f"s{i}"))
        history.append(msg)

    sonnet_1m = ModelSpec(
        provider="anthropic",
        model_id="claude-sonnet-5-5",
        context_window=1_000_000,
        supports_images=True,
    )
    transcript = Transcript(tmp_path / "wire-growth-defer")
    await transcript.append_message(
        Message(role="assistant", content=[], usage=Usage(input_tokens=10, context_tokens=10_800))
    )
    session = Session(
        model=sonnet_1m,
        stream_fn=RecordingStream([]),
        tools=[],
        transcript=transcript,
        system_blocks_provider=lambda: ["stable"],
        compaction_settings=CompactionSettings(),
    )
    try:
        # 335,000 - 10,800 = 324,200 wire growth vs 144,000 freed -> 180,200 surviving
        # (breakeven ~15.64 turns at Sonnet 5.5 ratio=0.08 > 14.0) -> MUST defer.
        session._last_usage = Usage(input_tokens=10, context_tokens=335_000)
        session._last_provider_request_ms = int(__import__("time").time() * 1000)
        flushed = await session._sweep_stale_outputs(
            compaction_api,
            CompactionSettings(),
            history,
            only_if_due=True,
        )
        assert flushed is False

        # Control: with low wire growth (148,800 - 10,800 = 138,000 vs 108,000 freed ->
        # 30,000 surviving <= 50,000 Gen 30 cap, breakeven ~3.47 turns <= 12.0), the exact
        # same history flushes cleanly!
        session._last_usage = Usage(input_tokens=10, context_tokens=148_800)
        flushed_control = await session._sweep_stale_outputs(
            compaction_api,
            CompactionSettings(),
            history,
            only_if_due=True,
        )
        assert flushed_control is True
    finally:
        await session.dispose()


@pytest.mark.asyncio
async def test_session_forwards_cache_ratio_to_prune_tool_outputs_preventing_mid_turn_wipe(
    tmp_path,
) -> None:
    """``Session._sweep_stale_outputs`` forwards the route's
    ``cache_read_to_write_ratio`` to ``prune_tool_outputs``, preventing a
    15k-token superseded read inside a warm sent prefix from wiping the cache on
    a high-discount Sonnet 5.5 route."""
    from local_operator.compaction import api as compaction_api
    from local_operator.compaction.pruning import SUPERSEDED_NOTICE
    from local_operator.harness.types import Message

    old_read = Message(
        id="big-read-1",
        role="tool",
        tool_call_id="call-big-1",
        tool_name="read",
        content=[TextContent(text="token " * 15_000)],
        provider_payload={"details": {"path": "/repo/app.log"}},
    )
    new_read = Message(
        id="big-read-2",
        role="tool",
        tool_call_id="call-big-2",
        tool_name="read",
        content=[TextContent(text="fresh summary")],
        provider_payload={"details": {"path": "/repo/app.log"}},
    )
    history: list[Message] = [
        Message.user("inspect app.log"),
        old_read,
        Message.assistant("word " * 4_000),
        new_read,
        Message.assistant("reviewed"),
    ]
    sonnet_1m = ModelSpec(
        provider="anthropic",
        model_id="claude-sonnet-5-5",
        context_window=1_000_000,
        supports_images=True,
    )
    session = Session(
        model=sonnet_1m,
        stream_fn=RecordingStream([]),
        tools=[],
        transcript=Transcript(tmp_path / "oversized-ratio"),
        system_blocks_provider=lambda: ["stable"],
        compaction_settings=CompactionSettings(),
    )
    try:
        session._last_usage = Usage(input_tokens=20_000, context_tokens=20_000)
        session._last_provider_request_ms = int(__import__("time").time() * 1000)
        await session._sweep_stale_outputs(
            compaction_api,
            CompactionSettings(),
            history,
            only_if_due=False,
        )
        # 15k-token superseded read is preserved (no mid-turn warm prefix wipe on 12.5x/25x route).
        assert old_read.text != SUPERSEDED_NOTICE
    finally:
        await session.dispose()


@pytest.mark.asyncio
async def test_offline_openrouter_gpt_6_2_sol_keeps_warm_cache_at_30_and_82_frames(
    tmp_path, monkeypatch
) -> None:
    """End-to-end Session proof for offline OpenRouter ``openai/gpt-6.2-sol``:
    1. When live OpenRouter discovery is unavailable (clock-shifted host),
       ``_stale_flush_cache_ratio`` and ``_wire_route_cache_ratio`` resolve
       0.04 via shipped ``openai/gpt-6.2-sol`` fallback, unlocking large-window
       ceilings (180 frames) instead of wiping at 24 frames (t002).
    2. Below the Gen 19A 50-frame large-window economic floor (30 and 49 stale
       frames), warm cache stays intact. At 82 stale frames, profitable low
       surviving wire growth (~89.4k, breakeven ~11.3 <= 14.0) flushes
       economically, while high surviving wire growth (~144k, breakeven > 14.0)
       still defers cleanly until the 180-frame hard ceiling."""
    from local_operator.compaction import api as compaction_api
    from local_operator.harness.types import CapturedFrame, Message
    from local_operator.model import configure as configure_mod
    from local_operator.model import discovery as discovery_mod

    configure_mod.invalidate_model_info_cache()
    monkeypatch.setattr(configure_mod, "_from_price_catalogue", lambda p, m, info, **kw: info)
    monkeypatch.setattr(configure_mod, "_from_aggregator_catalogue", lambda p, m, info, **kw: info)
    monkeypatch.setattr(discovery_mod, "available_models", lambda provider_id, **kw: ([], "error"))

    def _capture_history(stale_count: int) -> list[Message]:
        msgs: list[Message] = [Message.user("Run GUI audit")]
        for i in range(stale_count + 2):
            msgs.append(Message.assistant(f"step {i}"))
            msgs.append(
                Message(
                    id=f"cap-{i}",
                    role="tool",
                    tool_call_id=f"call-cap-{i}",
                    tool_name="mcp__desktop_actions",
                    content=[
                        TextContent(text=f"frame {i}"),
                        ImageContent(
                            data="aGVsbG8=",
                            mime_type="image/jpeg",
                            captured_frame=CapturedFrame(
                                producer_scope="mcp:desktop_actions",
                                stream_id="screen",
                                revision_id=f"rev-{i}",
                            ),
                        ),
                    ],
                )
            )
        return msgs

    sol_spec = configure_mod.build_model_spec("openrouter", "openai/gpt-6.2-sol")
    assert sol_spec.context_window == 1_050_000
    assert sol_spec.model_id == "openai/gpt-6.2-sol"

    transcript = Transcript(tmp_path / "openrouter-sol-offline")
    await transcript.append_message(
        Message(role="assistant", content=[], usage=Usage(input_tokens=5_717, context_tokens=5_717))
    )
    session = Session(
        model=sol_spec,
        stream_fn=RecordingStream([]),
        tools=[],
        transcript=transcript,
        system_blocks_provider=lambda: ["stable"],
        compaction_settings=CompactionSettings(),
    )
    try:
        session._last_usage = Usage(
            input_tokens=88_000,
            cache_read_tokens=83_000,
            context_tokens=88_000,
            provider="openrouter",
            model_id="openai/gpt-6.2-sol",
        )
        session._last_provider_request_ms = int(__import__("time").time() * 1000)

        ratio_sync = session._wire_route_cache_ratio()
        ratio_async = await session._stale_flush_cache_ratio()
        assert ratio_sync == pytest.approx(0.04)
        assert ratio_async == pytest.approx(0.04)

        # t002 shape: 30 and 49 stale frames (< 50-frame floor) MUST NOT wipe cache.
        assert (
            await session._sweep_stale_outputs(
                compaction_api,
                CompactionSettings(),
                _capture_history(30),
                only_if_due=True,
            )
            is False
        )
        assert (
            await session._sweep_stale_outputs(
                compaction_api,
                CompactionSettings(),
                _capture_history(49),
                only_if_due=True,
            )
            is False
        )
        # At 82 stale frames (Gen 29 calibrated 1140 tok/img -> 93.5k freed at 88k ctx),
        # the economic gate flushes cleanly.
        assert (
            await session._sweep_stale_outputs(
                compaction_api,
                CompactionSettings(),
                _capture_history(82),
                only_if_due=True,
            )
            is True
        )
        # With high surviving wire growth (185k -> ~85.8k surviving after 93.5k freed,
        # exceeding STALE_FLUSH_HIGH_CONTEXT_MAX_REWRITE_TOKENS=50k), 82 stale frames
        # MUST still defer until the hard ceiling (180 frames).
        session._last_usage = Usage(
            input_tokens=185_000,
            cache_read_tokens=175_000,
            context_tokens=185_000,
            provider="openrouter",
            model_id="openai/gpt-6.2-sol",
        )
        assert (
            await session._sweep_stale_outputs(
                compaction_api,
                CompactionSettings(),
                _capture_history(82),
                only_if_due=True,
            )
            is False
        )
        # Hard ceiling (180 stale frames) still flushes cleanly.
        assert (
            await session._sweep_stale_outputs(
                compaction_api,
                CompactionSettings(),
                _capture_history(180),
                only_if_due=True,
            )
            is True
        )
    finally:
        await session.dispose()
        configure_mod.invalidate_model_info_cache()
