"""Live-side capture elision: superseded captures leave the projection; resume matches.

The shared-image-compaction contract: at a REAL compaction epoch (and only
there), captures carrying harness provenance whose stream has a newer capture
leave the SENT projection; user uploads, unknown images and every stream's
latest frame never do. The count is recorded on the pass payload so
``build_llm_history`` re-applies exactly the same frontier -- live and resumed
contexts stay equal, the property the preserved-turn machinery is already
pinned by. Real compaction throughout (no stubbed ``compaction.api``),
following the harness pattern of ``test_compaction_preserves_user_turns.py``.
"""

from __future__ import annotations

import base64

import pytest

from local_operator.compaction.api import CompactionSettings
from local_operator.compaction.marker import (
    capture_elision_frontier,
    capture_elision_identities,
)
from local_operator.harness.types import (
    CapturedFrame,
    ImageContent,
    Message,
    ModelSpec,
    StreamEndEvent,
    StreamTextDelta,
)
from local_operator.session.session import Session
from local_operator.session.transcript import Transcript

VISION_MODEL = ModelSpec(provider="test", model_id="sees", context_window=100_000)

#: Keeps the capture turns and the doc image inside the kept window (the
#: backwards walk prices each image at ``IMAGE_TOKEN_ESTIMATE`` = 1200) while
#: leaving the filler turns on the summarized side.
KEEP_RECENT = 3_000

#: Canonical base64 (the attachment pipeline decodes and re-encodes images,
#: so an invalid payload like a repeated "aGVsbG8=" would be normalised and no
#: longer match itself on resume). Distinct decoded bytes let the doc image be
#: found by data on resume, where snapcompact archive frames also render as
#: (unmarked) images.
_CAPTURE_DATA = base64.b64encode(b"cap!" * 12_000).decode()
_DOC_DATA = base64.b64encode(b"doc?" * 12_000).decode()


class ScriptedStream:
    """Replays one reply per call; summaries get the same inert string."""

    def __init__(self, replies: list[str]) -> None:
        self.replies = list(replies)
        self.requests: list[object] = []

    def __call__(self, request, signal):
        self.requests.append(request)
        index = len(self.requests) - 1
        reply = self.replies[index] if index < len(self.replies) else "reply"

        async def gen():
            yield StreamTextDelta(delta=reply)
            yield StreamEndEvent(stop_reason="stop")

        return gen()


def make_session(tmp_path, stream) -> Session:
    return Session(
        model=VISION_MODEL,
        stream_fn=stream,
        tools=[],
        transcript=Transcript(tmp_path / "sess"),
        system_blocks_provider=lambda: ["stable"],
        compaction_settings=CompactionSettings(keep_recent_tokens=KEEP_RECENT),
    )


def _capture(*, revision: str) -> ImageContent:
    return ImageContent(
        data=_CAPTURE_DATA,
        mime_type="image/png",
        captured_frame=CapturedFrame(
            stream_id="screen", revision_id=revision, producer_scope="mcp:sess:cam"
        ),
    )


def _plain() -> ImageContent:
    return ImageContent(data=_DOC_DATA, mime_type="image/png")


def _stream_capture(*, stream: str, revision: str) -> ImageContent:
    """A capture on a named stream with revision-DISTINCT bytes (see above)."""
    return ImageContent(
        data=base64.b64encode(f"{stream}-{revision}!".encode() * 9_000).decode(),
        mime_type="image/png",
        captured_frame=CapturedFrame(
            stream_id=stream, revision_id=revision, producer_scope="mcp:sess:cam"
        ),
    )


def _pairs(messages) -> list[tuple[str, str]]:
    return sorted(
        (image.captured_frame.stream_id, image.captured_frame.revision_id)
        for image in _images(messages)
        if image.captured_frame
    )


def _images(messages) -> list[ImageContent]:
    return [
        block
        for message in messages
        if isinstance(message, Message)
        for block in message.content
        if isinstance(block, ImageContent)
    ]


def _marked(messages) -> list[str]:
    return sorted(
        image.captured_frame.revision_id for image in _images(messages) if image.captured_frame
    )


def _has_doc(messages) -> bool:
    return any(
        image.captured_frame is None and image.data == _DOC_DATA for image in _images(messages)
    )


async def _talk(session: Session) -> None:
    """Filler first (summarized side), then the captures and doc (kept side).

    Built under the DEFAULT trigger so no pass fires mid-talk; the tests lower
    the trigger only AFTER, right before the manual pass under test.
    """
    await session.prompt("filler " + "detail " * 300)
    await session.prompt("filler two " + "detail " * 300)
    await session.prompt("older view", images=[_capture(revision="1")])
    await session.prompt("newer view", images=[_capture(revision="2")])
    await session.prompt("doc", images=[_plain()])


@pytest.mark.asyncio
async def test_an_epoch_elides_the_superseded_capture_and_resume_matches(tmp_path):
    """The money property: live projection and resumed history are the same."""
    session = make_session(tmp_path, ScriptedStream(["reply"] * 12))
    await _talk(session)
    # The pass under test is the manual one; the small trigger only defines
    # the rung's band (0.8 x 4000), far under the capture payloads.
    session._compaction_settings = CompactionSettings(
        keep_recent_tokens=KEEP_RECENT, wire_bytes_trigger=4_000
    )

    outcome = await session.compact_now()
    assert outcome.ran is True

    live = _images(session._context.messages)
    assert _marked(session._context.messages) == ["2"], "the superseded capture stays elided"
    assert len(live) == 2  # the unannotated doc image survives beside the latest capture
    assert _has_doc(session._context.messages)

    record = session._transcript.latest_entry("compaction")
    assert record is not None
    assert capture_elision_frontier(record.payload) == 1
    assert capture_elision_identities(record.payload) == (("mcp:sess:cam", "screen", "1", 0),)

    directory = session._transcript.directory
    await session.dispose()
    replayed = Transcript(directory).build_llm_history()
    assert _marked(replayed) == ["2"], "resume must re-apply exactly the recorded frontier"
    assert _has_doc(replayed)


@pytest.mark.asyncio
async def test_resume_re_elides_the_recorded_capture_after_a_retro_supersede(tmp_path):
    """The reviewer's C1 case, end to end: a later turn supersedes a capture
    the pass protected.

    Pass time: B's first capture was B's LATEST (protected, kept); A's first
    was superseded by A's second (the only eligible elision). A later turn
    adds B's second capture, retro-superseding the block the pass protected --
    which now PRECEDES A's first in canonical arrival order, so a
    count-re-derived replay would elide the wrong block. Resume must re-elide
    exactly the recorded address (A/1) and keep B/1.
    """
    session = make_session(tmp_path, ScriptedStream(["reply"] * 12))
    await session.prompt("start " + "detail " * 300)
    await session.prompt("b one", images=[_stream_capture(stream="b", revision="1")])
    await session.prompt("a one", images=[_stream_capture(stream="a", revision="1")])
    await session.prompt("a two", images=[_stream_capture(stream="a", revision="2")])
    session._compaction_settings = CompactionSettings(
        keep_recent_tokens=KEEP_RECENT, wire_bytes_trigger=4_000
    )
    outcome = await session.compact_now()
    assert outcome.ran is True
    session._compaction_settings = CompactionSettings(keep_recent_tokens=KEEP_RECENT)

    record = session._transcript.latest_entry("compaction")
    assert record is not None
    assert capture_elision_identities(record.payload) == (("mcp:sess:cam", "a", "1", 0),)
    assert _pairs(session._context.messages) == [("a", "2"), ("b", "1")]

    await session.prompt("b two", images=[_stream_capture(stream="b", revision="2")])

    directory = session._transcript.directory
    await session.dispose()
    replayed = Transcript(directory).build_llm_history()
    assert _pairs(replayed) == [
        ("a", "2"),
        ("b", "1"),
        ("b", "2"),
    ], "resume must re-elide exactly the recorded address and keep the retro-superseded block"


@pytest.mark.asyncio
async def test_a_pass_without_byte_pressure_never_elides(tmp_path):
    """Default (16 MB) trigger: no elision, no frontier key -- old behaviour."""
    session = make_session(tmp_path, ScriptedStream(["reply"] * 12))
    await _talk(session)

    outcome = await session.compact_now()
    assert outcome.ran is True

    assert _marked(session._context.messages) == ["1", "2"]
    assert len(_images(session._context.messages)) == 3

    record = session._transcript.latest_entry("compaction")
    assert record is not None
    assert capture_elision_frontier(record.payload) is None, "no pressure -> no elision recorded"

    directory = session._transcript.directory
    await session.dispose()
    replayed = Transcript(directory).build_llm_history()
    assert _marked(replayed) == ["1", "2"]
    assert _has_doc(replayed)


@pytest.mark.asyncio
async def test_a_disabled_byte_trigger_keeps_token_only_behaviour(tmp_path):
    """Trigger 0 disables the rung entirely, as it disables every byte gate."""
    session = make_session(tmp_path, ScriptedStream(["reply"] * 12))
    await _talk(session)
    session._compaction_settings = CompactionSettings(
        keep_recent_tokens=KEEP_RECENT, wire_bytes_trigger=0
    )

    outcome = await session.compact_now()
    assert outcome.ran is True

    assert _marked(session._context.messages) == ["1", "2"]
    assert len(_images(session._context.messages)) == 3
    record = session._transcript.latest_entry("compaction")
    assert record is not None
    assert capture_elision_frontier(record.payload) is None

    await session.dispose()


# ---------------------------------------------------------------------------
# Lossless same-stream consecutive duplicate frame wire elision
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_consecutive_duplicate_captured_frame_elided_on_wire_with_canonical_rematerialization(
    tmp_path,
):
    """End-to-end Session proof for lossless same-stream consecutive duplicate elision:

    1. Turn 2 sends frame A with pixels; Turn 3 receives identical frame A
       (pre-compression ``source_sha256`` stamped through ``format_mcp_result``
       even after PNG->JPEG wire compression!) and elides ONLY the newly
       arrived tool result's wire projection to the unchanged-capture notice,
       keeping the already-sent prefix byte-identical.
    2. Turn 4 (after T2 moves behind the newest assistant message!) STILL
       projects T2 as the unchanged-capture notice (zero prefix cache break!)
       while sending a changed frame B verbatim.
    3. Canonical durable history (``_context.messages`` AND transcript JSONL)
       retains T2's full ``ImageContent``.
    4. After compaction drops T1 (the anchor) and keeps T2, the new wire epoch
       rematerializes T2 with its canonical pixels!
    """
    import hashlib
    import io
    import random
    import time

    from PIL import Image

    from local_operator.harness.types import AgentTool, StreamToolCallDelta, Usage
    from local_operator.mcp.tool_bridge import CAPTURE_CLAIM_META_KEY, format_mcp_result
    from local_operator.session.session import DUPLICATE_CAPTURE_NOTICE_TEMPLATE

    def _png_bytes(seed: int) -> bytes:
        rng = random.Random(seed)
        img = Image.new("RGB", (320, 180))
        pix = img.load()
        assert pix is not None
        for y in range(180):
            for x in range(320):
                pix[x, y] = (
                    (x + seed * 17) % 256,
                    (y + seed * 31) % 256,
                    rng.randrange(256),
                )
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        return buf.getvalue()

    png_a = _png_bytes(1)
    png_b = _png_bytes(2)
    b64_a = base64.b64encode(png_a).decode("ascii")
    b64_b = base64.b64encode(png_b).decode("ascii")
    sha_a = hashlib.sha256(png_a).hexdigest()
    sha_b = hashlib.sha256(png_b).hexdigest()
    assert sha_a != sha_b

    # Scripted MCP screenshot tool returning A, A (duplicate), B (changed), A (non-consecutive).
    frame_queue = [
        ("r1", b64_a),
        ("r2", b64_a),
        ("r3", b64_b),
        ("r4", b64_a),
    ]

    async def execute_shot(tool_call_id, args, signal, on_update, context):
        rev, b64 = frame_queue.pop(0)
        return format_mcp_result(
            {
                "content": [
                    {"type": "text", "text": f"captured {rev}"},
                    {
                        "type": "image",
                        "data": b64,
                        "mimeType": "image/png",
                        "_meta": {
                            CAPTURE_CLAIM_META_KEY: {"stream_id": "screen", "revision_id": rev}
                        },
                    },
                ],
                "isError": False,
            },
            tool_call_id=tool_call_id,
            tool_name="mcp__desktop_screenshot",
            producer_scope="mcp:sess:desktop:screenshot",
        )

    shot_tool = AgentTool(
        name="mcp__desktop_screenshot",
        description="Capture desktop screen",
        parameters={"type": "object", "properties": {}},
        execute=execute_shot,
    )

    class ToolLoopStream:
        """Calls ``mcp__desktop_screenshot`` 4 times, snapshotting outbound wire messages."""

        def __init__(self) -> None:
            self.sent_messages: list[list[Message]] = []

        def __call__(self, request, signal):
            # Snapshot at send time so later in-place sweeps cannot retroactively
            # alter what an earlier wire request actually carried.
            self.sent_messages.append([m.model_copy(deep=True) for m in request.messages])
            idx = len(self.sent_messages)

            async def gen():
                if idx <= 4:
                    yield StreamToolCallDelta(
                        index=0,
                        id=f"c{idx}",
                        name="mcp__desktop_screenshot",
                        argument_delta="{}",
                    )
                    yield StreamEndEvent(
                        stop_reason="toolUse",
                        usage=Usage(input_tokens=5_000, output_tokens=20, context_tokens=5_000),
                    )
                else:
                    yield StreamTextDelta(delta="all four screenshots inspected")
                    yield StreamEndEvent(
                        stop_reason="endTurn",
                        usage=Usage(input_tokens=6_000, output_tokens=20, context_tokens=6_000),
                    )

            return gen()

    stream = ToolLoopStream()
    session = Session(
        model=VISION_MODEL,
        stream_fn=stream,
        tools=[shot_tool],
        transcript=Transcript(tmp_path / "dup-elide"),
        system_blocks_provider=lambda: ["stable"],
        compaction_settings=CompactionSettings(keep_recent_tokens=KEEP_RECENT),
    )
    session._last_provider_request_ms = int(time.time() * 1000)
    expected_notice = DUPLICATE_CAPTURE_NOTICE_TEMPLATE.format(stream_id="screen")
    try:
        await session.prompt("inspect screen repeatedly")
        assert len(stream.sent_messages) == 5

        # Request 2 (after T1=A): T1 carries real pixels.
        req2_msgs = stream.sent_messages[1]
        req2_tools = [m for m in req2_msgs if m.role == "tool"]
        assert len(req2_tools) == 1
        assert any(isinstance(b, ImageContent) for b in req2_tools[0].content)

        # Request 3 (after T2=A duplicate): T1 stays pixel-bearing (prefix untouched!),
        # T2 wire projection is replaced by the unchanged-capture notice.
        req3_msgs = stream.sent_messages[2]
        req3_tools = [m for m in req3_msgs if m.role == "tool"]
        assert len(req3_tools) == 2
        assert [m.model_dump() for m in req3_msgs[: len(req2_msgs)]] == [
            m.model_dump() for m in req2_msgs
        ]
        assert any(isinstance(b, ImageContent) for b in req3_tools[0].content)
        assert not any(isinstance(b, ImageContent) for b in req3_tools[1].content)
        assert expected_notice in req3_tools[1].text

        # Request 4 (after T3=B changed): T2 MUST STAY ELIDED in the sent prefix
        # (byte-identical to Request 3!), while T3 carries pixels for B.
        req4_msgs = stream.sent_messages[3]
        req4_tools = [m for m in req4_msgs if m.role == "tool"]
        assert len(req4_tools) == 3
        assert [m.model_dump() for m in req4_msgs[: len(req3_msgs)]] == [
            m.model_dump() for m in req3_msgs
        ], "sent prefix drifted after T2 entered it!"
        assert not any(isinstance(b, ImageContent) for b in req4_tools[1].content)
        assert expected_notice in req4_tools[1].text
        assert any(isinstance(b, ImageContent) for b in req4_tools[2].content)

        # Request 5 (after T4=A non-consecutive after B): T4 MUST go out verbatim with pixels!
        req5_msgs = stream.sent_messages[4]
        req5_tools = [m for m in req5_msgs if m.role == "tool"]
        assert len(req5_tools) == 4
        assert [m.model_dump() for m in req5_msgs[: len(req4_msgs)]] == [
            m.model_dump() for m in req4_msgs
        ], "warm prefix drifted on turn 5!"
        assert any(isinstance(b, ImageContent) for b in req5_tools[3].content)

        # Canonical durable history STILL has all 4 real ImageContent blocks (including T2)!
        canonical_tools = [
            m for m in session._context.messages if isinstance(m, Message) and m.role == "tool"
        ]
        assert len(canonical_tools) == 4
        assert all(any(isinstance(b, ImageContent) for b in m.content) for m in canonical_tools)
        assert canonical_tools[1].content[1].source_sha256 == sha_a  # type: ignore[union-attr]
        replayed = Transcript(session._transcript.directory).build_llm_history()
        replayed_tools = [m for m in replayed if isinstance(m, Message) and m.role == "tool"]
        assert len(replayed_tools) == 4
        assert all(any(isinstance(b, ImageContent) for b in m.content) for m in replayed_tools)

        # Now verify compaction rematerialization: drop T1 (anchor) via compaction commit
        # while keeping T2 -> cleared wire epoch rematerializes T2 with real pixels!
        t2_msg = canonical_tools[1]
        session._context.messages = [Message.user("summary"), t2_msg]
        session._duplicate_frame_wire_elisions.clear()
        post_compact = session._render_history(list(session._context.messages), read_only=True)
        assert any(isinstance(b, ImageContent) for b in post_compact[-1].content)
    finally:
        await session.dispose()


@pytest.mark.asyncio
async def test_duplicate_frame_elision_guards_pruned_prior_scope_sent_prefix_and_errors(
    tmp_path,
):
    """Negative & boundary controls for duplicate-frame elision:

    - Prior frame pruned -> newly arrived identical frame is sent verbatim.
    - Different ``stream_id`` or ``producer_scope`` -> sent verbatim.
    - Already-sent duplicate (before newest assistant) -> NEVER retroactively mutated.
    - Error tool result (``is_error=True``) -> NEVER elided.
    """
    from local_operator.compaction.pruning import STALE_FRAME_NOTICE
    from local_operator.harness.types import TextContent
    from local_operator.session.session import DUPLICATE_CAPTURE_NOTICE_TEMPLATE

    sha = "a" * 64
    b64 = base64.b64encode(b"fake-png-bytes").decode("ascii")

    def _tool_frame(
        msg_id: str,
        *,
        stream_id: str = "screen",
        scope: str = "mcp:sess:srv:shot",
        rev: str = "r1",
        is_error: bool = False,
    ) -> Message:
        return Message(
            id=msg_id,
            role="tool",
            tool_call_id=f"call-{msg_id}",
            tool_name="mcp__srv_shot",
            is_error=is_error,
            content=[
                TextContent(text=f"frame {rev}"),
                ImageContent(
                    data=b64,
                    mime_type="image/png",
                    captured_frame=CapturedFrame(
                        stream_id=stream_id, revision_id=rev, producer_scope=scope
                    ),
                    source_sha256=sha,
                ),
            ],
        )

    session = make_session(tmp_path, ScriptedStream(["ok"]))
    try:
        # 1. Prior frame pruned (no ImageContent left) -> new frame sent verbatim.
        pruned_prior = Message(
            id="t-pruned",
            role="tool",
            tool_call_id="c-pruned",
            tool_name="mcp__srv_shot",
            content=[TextContent(text=STALE_FRAME_NOTICE)],
            provider_payload={"pruned": True},
        )
        fresh = _tool_frame("t-fresh", rev="r2")
        rendered_pruned = session._render_history(
            [
                Message.user("go"),
                Message.assistant("a1"),
                pruned_prior,
                Message.assistant("a2"),
                fresh,
            ],
            read_only=True,
        )
        assert any(isinstance(b, ImageContent) for b in rendered_pruned[-1].content)

        # 2. Different stream_id and different producer_scope -> both sent verbatim.
        anchor = _tool_frame("t-anchor", stream_id="screen", scope="mcp:sess:srvA:shot", rev="r1")
        other_stream = _tool_frame(
            "t-other-stream", stream_id="screen:1", scope="mcp:sess:srvA:shot", rev="r2"
        )
        other_scope = _tool_frame(
            "t-other-scope", stream_id="screen", scope="mcp:sess:srvB:shot", rev="r3"
        )
        rendered_diff = session._render_history(
            [
                Message.user("go"),
                Message.assistant("a1"),
                anchor,
                Message.assistant("a2"),
                other_stream,
                other_scope,
            ],
            read_only=True,
        )
        assert any(isinstance(b, ImageContent) for b in rendered_diff[-2].content)
        assert any(isinstance(b, ImageContent) for b in rendered_diff[-1].content)

        # 3. Already-sent duplicate (index < sent_end) -> NEVER retroactively elided.
        sent_dup = _tool_frame("t-sent-dup", scope="mcp:sess:srvA:shot", rev="r2")
        rendered_sent = session._render_history(
            [
                Message.user("go"),
                Message.assistant("a1"),
                anchor,
                Message.assistant("a2"),
                sent_dup,
                Message.assistant("a3"),
            ],
            read_only=True,
        )
        assert any(isinstance(b, ImageContent) for b in rendered_sent[4].content)

        # 4. Error tool result carrying identical pixels -> NEVER elided.
        err_dup = _tool_frame("t-err-dup", scope="mcp:sess:srvA:shot", rev="r2", is_error=True)
        rendered_err = session._render_history(
            [Message.user("go"), Message.assistant("a1"), anchor, Message.assistant("a2"), err_dup],
            read_only=True,
        )
        assert any(isinstance(b, ImageContent) for b in rendered_err[-1].content)

        # 5. Positive control: non-error unsent same-(scope, stream) duplicate IS elided.
        unsent_dup = _tool_frame("t-unsent-dup", scope="mcp:sess:srvA:shot", rev="r2")
        rendered_dup = session._render_history(
            [
                Message.user("go"),
                Message.assistant("a1"),
                anchor,
                Message.assistant("a2"),
                unsent_dup,
            ],
            read_only=True,
        )
        assert not any(isinstance(b, ImageContent) for b in rendered_dup[-1].content)
        assert DUPLICATE_CAPTURE_NOTICE_TEMPLATE.format(stream_id="screen") in rendered_dup[-1].text
    finally:
        await session.dispose()


@pytest.mark.asyncio
async def test_stale_flush_prunes_and_journals_elided_duplicates_on_anchor_prune_and_resume(
    tmp_path,
):
    """When ``_sweep_stale_outputs`` prunes a superseded anchor ``t1``, all
    frozen elided duplicate frames referencing ``t1`` must also be pruned in
    canonical history and journaled to disk so they never resurrect as full
    ``ImageContent`` screenshots on session resume. While ``t1`` is NOT pruned,
    its duplicates remain untouched in canonical history."""
    from local_operator.compaction import api as compaction_api
    from local_operator.harness.types import TextContent

    sha_1 = "1" * 64
    sha_2 = "2" * 64
    sha_3 = "3" * 64
    b64_1 = base64.b64encode(b"frame-one-pixels" * 300).decode("ascii")
    b64_2 = base64.b64encode(b"frame-two-pixels" * 300).decode("ascii")
    b64_3 = base64.b64encode(b"frame-three-pixels" * 300).decode("ascii")
    scope = "mcp:sess:desktop:shot"

    def _tool_frame(msg_id: str, rev: str, b64: str, sha: str) -> Message:
        return Message(
            id=msg_id,
            role="tool",
            tool_call_id=f"call-{msg_id}",
            tool_name="mcp__desktop_shot",
            content=[
                TextContent(text=f"captured {rev}"),
                ImageContent(
                    data=b64,
                    mime_type="image/jpeg",
                    captured_frame=CapturedFrame(
                        stream_id="screen", revision_id=rev, producer_scope=scope
                    ),
                    source_sha256=sha,
                ),
            ],
        )

    transcript_dir = tmp_path / "resume-dup-prune"
    session = Session(
        model=VISION_MODEL,
        stream_fn=ScriptedStream(["ok"]),
        tools=[],
        transcript=Transcript(transcript_dir),
        system_blocks_provider=lambda: ["stable"],
        compaction_settings=CompactionSettings(keep_recent_tokens=KEEP_RECENT),
    )
    try:
        # Build history step-by-step like a real tool loop so t2..t6 freeze as
        # elided duplicates anchored to t1.
        t1 = _tool_frame("t1", "r1", b64_1, sha_1)
        history: list[Message] = [Message.user("watch"), Message.assistant("a0"), t1]
        session._context.messages = list(history)
        session._render_history(list(history))  # t1 sent with pixels

        dups: list[Message] = []
        for idx in range(2, 7):
            a_msg = Message.assistant(f"a{idx - 1}")
            dup = _tool_frame(f"t{idx}", f"r{idx}", b64_1, sha_1)
            dups.append(dup)
            history.extend([a_msg, dup])
            session._context.messages = list(history)
            projected = session._render_history(list(history))
            assert not any(isinstance(b, ImageContent) for b in projected[-1].content)

        # Persist everything accumulated so far into the transcript.
        for msg in history:
            await session._transcript.append_message(msg)

        # Control: while t1 is still the sole live view on the stream (NOT
        # superseded / NOT pruned), even an idle sweep leaves t1 and t2..t6
        # completely intact in canonical history and on disk.
        session._last_provider_request_ms = 1  # forces idle clock
        await session._sweep_stale_outputs(
            compaction_api,
            CompactionSettings(),
            session._render_for_compaction(),
        )
        assert not (t1.provider_payload or {}).get("pruned")
        assert all(any(isinstance(b, ImageContent) for b in d.content) for d in dups)
        assert len(session._duplicate_frame_wire_elisions) == 5

        # Now t7(H2) and t8(H3) arrive and supersede t1 on stream 'screen'.
        t7 = _tool_frame("t7", "r7", b64_2, sha_2)
        t8 = _tool_frame("t8", "r8", b64_3, sha_3)
        newer = [Message.assistant("a6"), t7, Message.assistant("a7"), t8, Message.assistant("a8")]
        history.extend(newer)
        session._context.messages = list(history)
        for msg in newer:
            await session._transcript.append_message(msg)

        # Sweep now prunes t1 AND must cascade-prune + journal t2..t6.
        await session._sweep_stale_outputs(
            compaction_api,
            CompactionSettings(),
            session._render_for_compaction(),
        )
        assert (t1.provider_payload or {}).get("pruned") is True
        for dup in dups:
            assert (dup.provider_payload or {}).get("pruned") is True
            assert not any(isinstance(b, ImageContent) for b in dup.content)
        assert not session._duplicate_frame_wire_elisions
        assert any(isinstance(b, ImageContent) for b in t7.content)
        assert any(isinstance(b, ImageContent) for b in t8.content)
    finally:
        await session.dispose()

    # Resume into a brand-new Session (empty _duplicate_frame_wire_elisions):
    # ONLY t7 and t8 may carry ImageContent on disk and on the wire!
    replayed = [m for m in Transcript(transcript_dir).build_llm_history() if isinstance(m, Message)]
    resumed_img_ids = [
        m.id for m in replayed if any(isinstance(b, ImageContent) for b in m.content)
    ]
    assert resumed_img_ids == ["t7", "t8"]

    resumed_session = Session(
        model=VISION_MODEL,
        stream_fn=ScriptedStream(["ok"]),
        tools=[],
        transcript=Transcript(transcript_dir),
        system_blocks_provider=lambda: ["stable"],
        compaction_settings=CompactionSettings(keep_recent_tokens=KEEP_RECENT),
    )
    try:
        resumed_wire = resumed_session._render_history(list(replayed))
        wire_img_ids = [
            m.id for m in resumed_wire if any(isinstance(b, ImageContent) for b in m.content)
        ]
        assert wire_img_ids == ["t7", "t8"]
    finally:
        await resumed_session.dispose()


@pytest.mark.asyncio
async def test_captured_frame_wire_elision_keeps_strip_diffs_and_elides_exact_duplicates(
    tmp_path,
):
    """Wire elision on ``captured_frame`` streams uses exact pre-compression
    ``source_sha256`` (or exact raw byte equality when ``source_sha256`` is
    absent) ONLY: exact duplicates are elided with frozen prefix stability,
    while top/bottom 4-5% strip diffs (dirty ``*`` indicators, clock/status
    bars, browser/sheet tabs) and subtle low-contrast selection highlights
    ALWAYS ship full pixels, and already-sent frames are never retroactively
    mutated."""
    import hashlib
    import io
    import time

    from PIL import Image, ImageDraw

    from local_operator.harness.types import AgentTool, StreamToolCallDelta, Usage
    from local_operator.mcp.tool_bridge import CAPTURE_CLAIM_META_KEY, format_mcp_result

    def _desktop_png(
        *,
        top_dirty_star: bool = False,
        bottom_status_badge: bool = False,
        top_tab_active: bool = False,
        bottom_sheet_active: bool = False,
        subtle_highlight: bool = False,
    ) -> bytes:
        img = Image.new("RGB", (640, 360), (242, 244, 248))
        draw = ImageDraw.Draw(img)
        # Top 4% (0..14px) tab/title strip; bottom 5% (342..360px) sheet/status strip.
        draw.rectangle((0, 0, 640, 12), fill=(32, 36, 44))
        if top_dirty_star:
            # Tiny 48x10 px dirty ``*`` / clock diff strictly inside top 4% bar -> MUST keep pixels.
            draw.rectangle((580, 2, 627, 11), fill=(220, 224, 232))
        if top_tab_active:
            # 201 px wide browser tab switch / title bar change -> MUST keep pixels.
            draw.rectangle((80, 2, 280, 11), fill=(255, 255, 255))
        draw.rectangle((0, 344, 640, 360), fill=(28, 32, 40))
        if bottom_status_badge:
            # Tiny 48x10 px status indicator strictly inside bottom 5% bar -> MUST keep pixels.
            draw.rectangle((580, 346, 627, 355), fill=(230, 234, 242))
        if bottom_sheet_active:
            # 201 px wide sheet/status bar change -> MUST keep pixels.
            draw.rectangle((40, 346, 240, 358), fill=(245, 248, 252))
        draw.rectangle((40, 36, 600, 320), fill=(255, 255, 255), outline=(180, 186, 196))
        if subtle_highlight:
            # Subtle light-mode selection highlight (luma delta ~21 < 48).
            draw.rectangle((80, 100, 320, 126), fill=(221, 232, 250))
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        return buf.getvalue()

    png_base = _desktop_png()
    png_top_strip = _desktop_png(top_dirty_star=True)
    png_bottom_strip = _desktop_png(bottom_status_badge=True)
    png_top_change = _desktop_png(top_tab_active=True)
    png_bottom_change = _desktop_png(bottom_sheet_active=True)
    png_subtle = _desktop_png(subtle_highlight=True)
    assert (
        len(
            {
                hashlib.sha256(p).hexdigest()
                for p in (
                    png_base,
                    png_top_strip,
                    png_bottom_strip,
                    png_top_change,
                    png_bottom_change,
                    png_subtle,
                )
            }
        )
        == 6
    )

    frames = [
        ("r1", base64.b64encode(png_base).decode("ascii")),
        ("r2", base64.b64encode(png_base).decode("ascii")),  # exact duplicate -> elide
        ("r3", base64.b64encode(png_top_strip).decode("ascii")),  # 48x10 top strip -> keep pixels
        ("r4", base64.b64encode(png_bottom_strip).decode("ascii")),  # 48x10 bottom strip -> keep
        ("r5", base64.b64encode(png_top_change).decode("ascii")),  # 201px top tab -> keep pixels
        ("r6", base64.b64encode(png_bottom_change).decode("ascii")),  # 201px bottom bar -> keep
        ("r7", base64.b64encode(png_subtle).decode("ascii")),  # subtle <48 luma highlight -> keep
    ]

    async def execute_shot(tool_call_id, args, signal, on_update, context):
        rev, b64 = frames.pop(0)
        return format_mcp_result(
            {
                "content": [
                    {"type": "text", "text": f"captured {rev}"},
                    {
                        "type": "image",
                        "data": b64,
                        "mimeType": "image/png",
                        "_meta": {
                            CAPTURE_CLAIM_META_KEY: {"stream_id": "screen", "revision_id": rev}
                        },
                    },
                ],
                "isError": False,
            },
            tool_call_id=tool_call_id,
            tool_name="mcp__desktop_screenshot",
            producer_scope="mcp:sess:desktop:screenshot",
        )

    shot_tool = AgentTool(
        name="mcp__desktop_screenshot",
        description="Capture desktop screen",
        parameters={"type": "object", "properties": {}},
        execute=execute_shot,
    )

    class SevenShotStream:
        def __init__(self) -> None:
            self.sent_messages: list[list[Message]] = []

        def __call__(self, request, signal):
            self.sent_messages.append([m.model_copy(deep=True) for m in request.messages])
            idx = len(self.sent_messages)

            async def gen():
                if idx <= 7:
                    yield StreamToolCallDelta(
                        index=0,
                        id=f"c{idx}",
                        name="mcp__desktop_screenshot",
                        argument_delta="{}",
                    )
                    yield StreamEndEvent(
                        stop_reason="toolUse",
                        usage=Usage(input_tokens=5_000, output_tokens=20, context_tokens=5_000),
                    )
                else:
                    yield StreamTextDelta(delta="done inspecting")
                    yield StreamEndEvent(
                        stop_reason="endTurn",
                        usage=Usage(input_tokens=6_000, output_tokens=20, context_tokens=6_000),
                    )

            return gen()

    stream = SevenShotStream()
    session = Session(
        model=VISION_MODEL,
        stream_fn=stream,
        tools=[shot_tool],
        transcript=Transcript(tmp_path / "exact-dup-only-elide"),
        system_blocks_provider=lambda: ["stable"],
        compaction_settings=CompactionSettings(keep_recent_tokens=KEEP_RECENT),
    )
    session._last_provider_request_ms = int(time.time() * 1000)
    try:
        await session.prompt("watch screen")
        assert len(stream.sent_messages) == 8

        # Request 2 (after r1): r1 carries real pixels.
        req2_tools = [m for m in stream.sent_messages[1] if m.role == "tool"]
        assert any(isinstance(b, ImageContent) for b in req2_tools[0].content)

        # Request 3 (after exact duplicate r2): r2 is elided with frozen prefix stability.
        req3_msgs = stream.sent_messages[2]
        req3_tools = [m for m in req3_msgs if m.role == "tool"]
        assert [m.model_dump() for m in req3_msgs[: len(stream.sent_messages[1])]] == [
            m.model_dump() for m in stream.sent_messages[1]
        ]
        assert not any(isinstance(b, ImageContent) for b in req3_tools[1].content)
        assert "Unchanged capture on stream 'screen'" in req3_tools[1].text

        # Requests 4..8 (48x10 top strip diff, 48x10 bottom strip diff, 201px top tab
        # switch, 201px bottom bar change, subtle highlight): ALL FIVE ship full pixels
        # while keeping the frozen elision of r2 prefix-stable.
        for req_idx, tool_idx in ((3, 2), (4, 3), (5, 4), (6, 5), (7, 6)):
            cur_msgs = stream.sent_messages[req_idx]
            prev_msgs = stream.sent_messages[req_idx - 1]
            assert [m.model_dump() for m in cur_msgs[: len(prev_msgs)]] == [
                m.model_dump() for m in prev_msgs
            ], f"sent prefix drifted at request {req_idx + 1}"
            cur_tools = [m for m in cur_msgs if m.role == "tool"]
            assert not any(isinstance(b, ImageContent) for b in cur_tools[1].content)
            assert any(
                isinstance(b, ImageContent) for b in cur_tools[tool_idx].content
            ), f"real UI change at r{tool_idx + 1} was falsely elided"

        # Anchor-loss rematerialization: if r1 (sha=base) leaves history while only
        # r3/r5 (different pixels) survive on the same stream, r2 MUST rematerialize
        # pixels (zero dangling pointers).
        from local_operator.harness.types import AgentMessage

        canonical_tools = [
            m for m in session._context.messages if isinstance(m, Message) and m.role == "tool"
        ]
        trimmed: list[AgentMessage] = [
            Message.user("trimmed"),
            Message.assistant("a2"),
            canonical_tools[1],  # r2 (sha=base, previously elided)
            Message.assistant("a3"),
            canonical_tools[2],  # r3 (top strip diff, different pixels)
            Message.assistant("a5"),
            canonical_tools[4],  # r5 (top tab change, different pixels)
        ]
        snapshot_before = dict(session._duplicate_frame_wire_elisions)
        out_trimmed = session._render_history(trimmed, read_only=True)
        # read_only=True must never mutate frozen wire elisions.
        assert session._duplicate_frame_wire_elisions == snapshot_before
        assert any(isinstance(b, ImageContent) for b in out_trimmed[2].content)
        assert any(isinstance(b, ImageContent) for b in out_trimmed[4].content)
        assert any(isinstance(b, ImageContent) for b in out_trimmed[6].content)

        # Forward-only invariant (MINOR-1): even if a LATER frame carries the
        # same SHA as r2 after r1 was dropped, r2 must rematerialize because no
        # PRIOR unpruned frame with that SHA precedes r2.
        later_same = canonical_tools[0].model_copy(
            update={"id": "later-same-base", "tool_call_id": "c-later-same"}
        )
        sliced_with_future_dup: list[AgentMessage] = [
            Message.user("sliced"),
            Message.assistant("a2"),
            canonical_tools[1],  # r2 (sha=base, anchor=r1 now missing)
            Message.assistant("a5"),
            canonical_tools[4],  # r5 (sha=top_change)
            Message.assistant("a6"),
            later_same,  # future frame with sha=base
        ]
        out_sliced = session._render_history(sliced_with_future_dup, read_only=True)
        assert any(isinstance(b, ImageContent) for b in out_sliced[2].content)
    finally:
        await session.dispose()


@pytest.mark.asyncio
async def test_read_image_never_uses_clock_only_diff_elision(tmp_path) -> None:
    """Clock-only strip diff elision is disabled across both ``captured_frame``
    and ``read`` streams — a ``read`` tool image with a tiny top-bar diff MUST
    always ship full pixels."""
    import io

    from PIL import Image, ImageDraw

    from local_operator.harness.types import AgentMessage, ToolContext
    from local_operator.tools.builtin import execute_read

    img_path = tmp_path / "doc_header.png"
    base = Image.new("RGB", (1280, 720), (242, 244, 248))
    buf1 = io.BytesIO()
    base.save(buf1, format="PNG")
    img_path.write_bytes(buf1.getvalue())

    ctx = ToolContext(cwd=str(tmp_path), session_id="read-no-clock-elide")
    res1 = await execute_read("tc-1", {"path": str(img_path)}, None, None, ctx)

    # Modify ONLY a 48x18 px box inside the top 4% strip
    # (matches imaging.is_clock_only_screen_diff).
    ticked = base.copy()
    ImageDraw.Draw(ticked).rectangle((1160, 4, 1207, 21), fill=(255, 255, 255))
    buf2 = io.BytesIO()
    ticked.save(buf2, format="PNG")
    img_path.write_bytes(buf2.getvalue())
    res2 = await execute_read("tc-2", {"path": str(img_path)}, None, None, ctx)

    session = make_session(tmp_path / "sess_read_no_clock", ScriptedStream(["ok"]))
    try:
        m1 = Message(
            id="r1",
            role="tool",
            tool_call_id="tc-1",
            tool_name="read",
            content=res1.content,
            provider_payload={"details": res1.details},
        )
        m2 = Message(
            id="r2",
            role="tool",
            tool_call_id="tc-2",
            tool_name="read",
            content=res2.content,
            provider_payload={"details": res2.details},
        )
        hist: list[AgentMessage] = [
            Message.user("inspect"),
            Message.assistant("a1"),
            m1,
            Message.assistant("a2"),
            m2,
        ]
        rendered = session._render_history(hist)
        assert any(isinstance(b, ImageContent) for b in rendered[2].content)
        assert any(isinstance(b, ImageContent) for b in rendered[4].content)
    finally:
        await session.dispose()


@pytest.mark.asyncio
async def test_captured_frame_without_source_sha_uses_identical_notice_for_equal_bytes(
    tmp_path,
) -> None:
    """When ``source_sha256`` is absent on a ``captured_frame`` stream, byte-identical
    frames still emit ``DUPLICATE_CAPTURE_NOTICE_TEMPLATE`` while a top-strip pixel
    diff (previously treated as clock-only) ships full pixels."""
    import io

    from PIL import Image, ImageDraw

    from local_operator.harness.types import AgentMessage, TextContent
    from local_operator.session.session import DUPLICATE_CAPTURE_NOTICE_TEMPLATE

    base = Image.new("RGB", (640, 360), (242, 244, 248))
    buf_base = io.BytesIO()
    base.save(buf_base, format="PNG")
    b64_base = base64.b64encode(buf_base.getvalue()).decode("ascii")

    ticked = base.copy()
    ImageDraw.Draw(ticked).rectangle((580, 2, 627, 11), fill=(255, 255, 255))
    buf_ticked = io.BytesIO()
    ticked.save(buf_ticked, format="PNG")
    b64_ticked = base64.b64encode(buf_ticked.getvalue()).decode("ascii")

    def _frame(mid: str, rev: str, b64: str) -> Message:
        return Message(
            id=mid,
            role="tool",
            tool_call_id=f"tc-{mid}",
            tool_name="mcp__desktop_shot",
            content=[
                TextContent(text=f"frame {rev}"),
                ImageContent(
                    data=b64,
                    mime_type="image/png",
                    captured_frame=CapturedFrame(
                        stream_id="screen", revision_id=rev, producer_scope="mcp:sess:shot"
                    ),
                    source_sha256=None,
                ),
            ],
        )

    session = make_session(tmp_path / "sess_no_sha", ScriptedStream(["ok"]))
    try:
        hist: list[AgentMessage] = [
            Message.user("u"),
            Message.assistant("a1"),
            _frame("f1", "r1", b64_base),
            Message.assistant("a2"),
            _frame("f2", "r2", b64_base),
        ]
        out1 = session._render_history(hist)
        assert not any(isinstance(b, ImageContent) for b in out1[4].content)
        assert DUPLICATE_CAPTURE_NOTICE_TEMPLATE.format(stream_id="screen") in out1[4].text

        hist.extend([Message.assistant("a3"), _frame("f3", "r3", b64_ticked)])
        out2 = session._render_history(hist)
        # f2 remains frozen-elided, while f3 (top-strip diff) MUST ship full pixels.
        assert not any(isinstance(b, ImageContent) for b in out2[4].content)
        assert any(isinstance(b, ImageContent) for b in out2[6].content)
    finally:
        await session.dispose()


@pytest.mark.asyncio
async def test_read_image_exact_sha_duplicate_elided_and_rematerialized(tmp_path) -> None:
    """Repeated ``read`` of an unchanged image path elides duplicate wire pixels,
    while modified bytes at the same path or different paths stay full pixels,
    and canonical pixels rematerialize if the original anchor leaves history."""
    import hashlib
    import io

    from PIL import Image

    from local_operator.harness.types import AgentMessage, ToolContext
    from local_operator.tools.builtin import execute_read

    img_a = tmp_path / "chart.png"
    img_b = tmp_path / "other.png"
    buf_a = io.BytesIO()
    Image.new("RGB", (128, 128), (20, 90, 180)).save(buf_a, format="PNG")
    raw_a = buf_a.getvalue()
    img_a.write_bytes(raw_a)

    buf_b = io.BytesIO()
    Image.new("RGB", (128, 128), (180, 40, 20)).save(buf_b, format="PNG")
    raw_b = buf_b.getvalue()
    img_b.write_bytes(raw_b)

    ctx = ToolContext(cwd=str(tmp_path), session_id="read-dedup-test")
    res_a1 = await execute_read("tc-r1", {"path": str(img_a)}, None, None, ctx)
    img_blk_a1 = next(b for b in res_a1.content if isinstance(b, ImageContent))
    assert img_blk_a1.captured_frame is None
    assert img_blk_a1.source_sha256 == hashlib.sha256(raw_a).hexdigest()

    res_a2 = await execute_read("tc-r2", {"path": str(img_a)}, None, None, ctx)
    assert any(isinstance(b, ImageContent) for b in res_a2.content)

    res_b1 = await execute_read("tc-r3", {"path": str(img_b)}, None, None, ctx)
    assert any(isinstance(b, ImageContent) for b in res_b1.content)

    # Modify chart.png on disk by 1 pixel -> must NOT elide.
    mod = Image.open(io.BytesIO(raw_a))
    mod.putpixel((10, 10), (255, 255, 255))
    buf_mod = io.BytesIO()
    mod.save(buf_mod, format="PNG")
    img_a.write_bytes(buf_mod.getvalue())
    res_a3 = await execute_read("tc-r4", {"path": str(img_a)}, None, None, ctx)
    img_blk_a3 = next(b for b in res_a3.content if isinstance(b, ImageContent))
    assert img_blk_a3.source_sha256 != img_blk_a1.source_sha256

    session = make_session(tmp_path / "sess_read_dedup", ScriptedStream(["ok"]))
    try:
        m_a1 = Message(
            id="r-a1",
            role="tool",
            tool_call_id="tc-r1",
            tool_name="read",
            content=res_a1.content,
            provider_payload={"details": res_a1.details},
        )
        m_a2 = Message(
            id="r-a2",
            role="tool",
            tool_call_id="tc-r2",
            tool_name="read",
            content=res_a2.content,
            provider_payload={"details": res_a2.details},
        )
        m_b1 = Message(
            id="r-b1",
            role="tool",
            tool_call_id="tc-r3",
            tool_name="read",
            content=res_b1.content,
            provider_payload={"details": res_b1.details},
        )
        m_a3 = Message(
            id="r-a3",
            role="tool",
            tool_call_id="tc-r4",
            tool_name="read",
            content=res_a3.content,
            provider_payload={"details": res_a3.details},
        )
        # 1. Exact duplicate read of chart.png after an assistant turn is elided.
        hist1: list[AgentMessage] = [
            Message.user("inspect"),
            Message.assistant("reading"),
            m_a1,
            Message.assistant("again"),
            m_a2,
        ]
        out1 = session._render_history(hist1)
        assert any(isinstance(b, ImageContent) for b in out1[2].content)
        assert not any(isinstance(b, ImageContent) for b in out1[4].content)
        assert any("Unchanged image read" in getattr(b, "text", "") for b in out1[4].content)

        # 2. Reading a different file (other.png) and a modified chart.png stay full pixels,
        #    while the frozen elision of m_a2 stays elided (cache-stable prefix!).
        hist2: list[AgentMessage] = [
            *hist1,
            Message.assistant("other"),
            m_b1,
            Message.assistant("updated"),
            m_a3,
        ]
        out2 = session._render_history(hist2)
        assert not any(isinstance(b, ImageContent) for b in out2[4].content)
        assert any(isinstance(b, ImageContent) for b in out2[6].content)
        assert any(isinstance(b, ImageContent) for b in out2[8].content)

        # 3. If the original anchor (m_a1) disappears from history while only the modified
        #    chart.png (m_a3, different SHA) survives, m_a2 MUST rematerialize its pixels.
        hist3: list[AgentMessage] = [
            Message.user("trimmed"),
            Message.assistant("again"),
            m_a2,
            Message.assistant("updated"),
            m_a3,
        ]
        out3 = session._render_history(hist3)
        assert any(isinstance(b, ImageContent) for b in out3[2].content)
        assert any(isinstance(b, ImageContent) for b in out3[4].content)
    finally:
        await session.dispose()


@pytest.mark.asyncio
async def test_read_image_elision_sweep_no_resurrection_desync_or_chain_rematerialization(
    tmp_path,
) -> None:
    """Regression for PR #4998 MAJOR-1 covering all four pruning interaction modes:

    1. Short-path superseded read anchor + elided duplicate -> duplicate pruned
       in both canonical history and transcript (no resurrection).
    2. Long-path elided duplicate pruned directly by ``prune_tool_outputs`` on
       ``swept`` -> canonical history synced with ``swept`` and transcript.
    3. Unchanged ``s1 -> s2 (elided) -> s3 (elided)`` chain when ``s1`` is
       pruned -> ``s2`` pruned, ONLY ``s3`` retains canonical pixels; and on
       direct history trim without ``s1``, ``s2`` rematerializes ONCE while
       ``s3`` stays elided via ``live_pixel_shas``.
    4. Excess distinct read-image cap pruning ``d0`` -> ``d0_dup`` is also
       pruned (never resurrects past the cap).
    """
    import io

    from PIL import Image

    from local_operator.compaction import api as compaction_api
    from local_operator.harness.types import AgentMessage, ToolContext, ToolResult
    from local_operator.tools.builtin import execute_read

    def _png(rgb: tuple[int, int, int]) -> bytes:
        buf = io.BytesIO()
        Image.new("RGB", (128, 128), rgb).save(buf, format="PNG")
        return buf.getvalue()

    ctx = ToolContext(cwd=str(tmp_path), session_id="read-sweep-test")

    def _tool_msg(mid: str, tcid: str, res: ToolResult) -> Message:
        return Message(
            id=mid,
            role="tool",
            tool_call_id=tcid,
            tool_name="read",
            content=res.content,
            provider_payload={"details": res.details},
        )

    # --- Mode 1 + 2: short-path & long-path superseded read with newer SHA ---
    short_img = tmp_path / "a.png"
    short_img.write_bytes(_png((10, 20, 30)))
    long_dir = tmp_path / ("nested_" * 25)
    long_dir.mkdir(parents=True, exist_ok=True)
    long_img = long_dir / ("very_long_filename_" * 5 + ".png")
    long_img.write_bytes(_png((40, 50, 60)))

    r_s1 = await execute_read("tc-s1", {"path": str(short_img)}, None, None, ctx)
    r_s2 = await execute_read("tc-s2", {"path": str(short_img)}, None, None, ctx)
    short_img.write_bytes(_png((11, 21, 31)))
    r_s3 = await execute_read("tc-s3", {"path": str(short_img)}, None, None, ctx)

    r_l1 = await execute_read("tc-l1", {"path": str(long_img)}, None, None, ctx)
    r_l2 = await execute_read("tc-l2", {"path": str(long_img)}, None, None, ctx)
    long_img.write_bytes(_png((41, 51, 61)))
    r_l3 = await execute_read("tc-l3", {"path": str(long_img)}, None, None, ctx)

    session = make_session(tmp_path / "sess_sweep_12", ScriptedStream(["ok"]))
    try:
        m_s1 = _tool_msg("m-s1", "tc-s1", r_s1)
        m_s2 = _tool_msg("m-s2", "tc-s2", r_s2)
        m_s3 = _tool_msg("m-s3", "tc-s3", r_s3)
        m_l1 = _tool_msg("m-l1", "tc-l1", r_l1)
        m_l2 = _tool_msg("m-l2", "tc-l2", r_l2)
        m_l3 = _tool_msg("m-l3", "tc-l3", r_l3)

        # Freeze wire elisions on m_s2 and m_l2.
        hist: list[AgentMessage] = [
            Message.user("check"),
            Message.assistant("r1"),
            m_s1,
            Message.assistant("r2"),
            m_s2,
        ]
        out = session._render_history(hist)
        assert not any(isinstance(b, ImageContent) for b in out[4].content)
        hist.extend([Message.assistant("r3"), m_l1, Message.assistant("r4"), m_l2])
        out = session._render_history(hist)
        assert not any(isinstance(b, ImageContent) for b in out[8].content)
        hist.extend(
            [
                Message.assistant("r5"),
                m_s3,
                Message.assistant("r6"),
                m_l3,
                Message.assistant("done"),
            ]
        )
        session._context.messages = list(hist)
        for msg in hist:
            if isinstance(msg, Message):
                await session._transcript.append_message(msg)

        # Idle flush prunes superseded reads cleanly across canonical + swept + transcript.
        session._last_provider_request_ms = 1
        await session._sweep_stale_outputs(
            compaction_api,
            CompactionSettings(),
            session._render_for_compaction(),
        )
        # Canonical messages m_s1, m_s2, m_l1, m_l2 must ALL be pruned (no desync).
        for pruned_msg in (m_s1, m_s2, m_l1, m_l2):
            assert (pruned_msg.provider_payload or {}).get("pruned") is True
            assert not any(isinstance(b, ImageContent) for b in pruned_msg.content)
        # Only newest m_s3 and m_l3 keep pixels on subsequent render.
        rendered = session._render_history(session._context.messages)
        live_image_ids = [
            m.id for m in rendered if any(isinstance(b, ImageContent) for b in m.content)
        ]
        assert live_image_ids == ["m-s3", "m-l3"]
    finally:
        await session.dispose()

    # --- Mode 3: unchanged chain s1 -> s2 (elided) -> s3 (elided) ---
    chain_img = tmp_path / "chain.png"
    chain_img.write_bytes(_png((90, 90, 90)))
    r_c1 = await execute_read("tc-c1", {"path": str(chain_img)}, None, None, ctx)
    r_c2 = await execute_read("tc-c2", {"path": str(chain_img)}, None, None, ctx)
    r_c3 = await execute_read("tc-c3", {"path": str(chain_img)}, None, None, ctx)

    # 3a: direct history trim without s1 rematerializes ONLY s2 (s3 stays elided).
    session_trim = make_session(tmp_path / "sess_chain_trim", ScriptedStream(["ok"]))
    try:
        m_c1 = _tool_msg("m-c1", "tc-c1", r_c1)
        m_c2 = _tool_msg("m-c2", "tc-c2", r_c2)
        m_c3 = _tool_msg("m-c3", "tc-c3", r_c3)
        h: list[AgentMessage] = [
            Message.user("u"),
            Message.assistant("a1"),
            m_c1,
            Message.assistant("a2"),
            m_c2,
        ]
        session_trim._render_history(h)
        h.extend([Message.assistant("a3"), m_c3])
        out_full = session_trim._render_history(h)
        assert not any(isinstance(b, ImageContent) for b in out_full[4].content)
        assert not any(isinstance(b, ImageContent) for b in out_full[6].content)

        trimmed: list[AgentMessage] = [
            Message.user("u"),
            Message.assistant("a2"),
            m_c2,
            Message.assistant("a3"),
            m_c3,
        ]
        out_trim = session_trim._render_history(trimmed)
        assert any(isinstance(b, ImageContent) for b in out_trim[2].content)
        assert not any(isinstance(b, ImageContent) for b in out_trim[4].content)
    finally:
        await session_trim.dispose()

    # 3b: sweep prunes s1 & s2 while keeping ONLY newest s3 live.
    session_chain = make_session(tmp_path / "sess_chain_sweep", ScriptedStream(["ok"]))
    try:
        m_c1 = _tool_msg("m-c1", "tc-c1", r_c1)
        m_c2 = _tool_msg("m-c2", "tc-c2", r_c2)
        m_c3 = _tool_msg("m-c3", "tc-c3", r_c3)
        h2: list[AgentMessage] = [
            Message.user("u"),
            Message.assistant("a1"),
            m_c1,
            Message.assistant("a2"),
            m_c2,
        ]
        session_chain._render_history(h2)
        h2.extend([Message.assistant("a3"), m_c3])
        session_chain._render_history(h2)
        h2.append(Message.assistant("done"))
        session_chain._context.messages = list(h2)
        for msg in h2:
            if isinstance(msg, Message):
                await session_chain._transcript.append_message(msg)

        session_chain._last_provider_request_ms = 1
        await session_chain._sweep_stale_outputs(
            compaction_api,
            CompactionSettings(),
            session_chain._render_for_compaction(),
        )
        assert (m_c1.provider_payload or {}).get("pruned") is True
        assert (m_c2.provider_payload or {}).get("pruned") is True
        assert not (m_c3.provider_payload or {}).get("pruned")
        rendered_chain = session_chain._render_history(session_chain._context.messages)
        live_chain_ids = [
            m.id for m in rendered_chain if any(isinstance(b, ImageContent) for b in m.content)
        ]
        assert live_chain_ids == ["m-c3"]
    finally:
        await session_chain.dispose()

    # --- Mode 4: excess distinct read-image cap prunes d0 AND d0_dup ---
    from local_operator.compaction.pruning import (
        STALE_TOOL_READ_IMAGES_KEEP,
        STALE_TOOL_READ_IMAGES_TRIGGER,
    )

    session_cap = make_session(tmp_path / "sess_cap", ScriptedStream(["ok"]))
    try:
        imgs = []
        for idx in range(STALE_TOOL_READ_IMAGES_TRIGGER):
            p = tmp_path / f"distinct_{idx}.png"
            p.write_bytes(_png(((idx * 17) % 256, (idx * 37) % 256, (200 - idx * 9) % 256)))
            imgs.append(p)
        r_d0 = await execute_read("tc-d0", {"path": str(imgs[0])}, None, None, ctx)
        r_d0_dup = await execute_read("tc-d0d", {"path": str(imgs[0])}, None, None, ctx)
        m_d0 = _tool_msg("m-d0", "tc-d0", r_d0)
        m_d0_dup = _tool_msg("m-d0-dup", "tc-d0d", r_d0_dup)
        hc: list[AgentMessage] = [
            Message.user("u"),
            Message.assistant("a0"),
            m_d0,
            Message.assistant("a0d"),
            m_d0_dup,
        ]
        out_cap0 = session_cap._render_history(hc)
        assert not any(isinstance(b, ImageContent) for b in out_cap0[4].content)
        for idx in range(1, STALE_TOOL_READ_IMAGES_TRIGGER):
            ri = await execute_read(f"tc-d{idx}", {"path": str(imgs[idx])}, None, None, ctx)
            hc.extend([Message.assistant(f"a{idx}"), _tool_msg(f"m-d{idx}", f"tc-d{idx}", ri)])
        hc.append(Message.assistant("done"))
        session_cap._context.messages = list(hc)
        for msg in hc:
            if isinstance(msg, Message):
                await session_cap._transcript.append_message(msg)

        session_cap._last_provider_request_ms = 1
        await session_cap._sweep_stale_outputs(
            compaction_api,
            CompactionSettings(),
            session_cap._render_for_compaction(),
        )
        assert (m_d0.provider_payload or {}).get("pruned") is True
        assert (m_d0_dup.provider_payload or {}).get("pruned") is True
        rendered_cap = session_cap._render_history(session_cap._context.messages)
        live_cap_ids = [
            m.id for m in rendered_cap if any(isinstance(b, ImageContent) for b in m.content)
        ]
        expected_keep = [
            f"m-d{idx}"
            for idx in range(
                STALE_TOOL_READ_IMAGES_TRIGGER - STALE_TOOL_READ_IMAGES_KEEP,
                STALE_TOOL_READ_IMAGES_TRIGGER,
            )
        ]
        assert live_cap_ids == expected_keep
    finally:
        await session_cap.dispose()


@pytest.mark.asyncio
async def test_multi_image_and_rich_document_read_stream_key_scoping(tmp_path) -> None:
    """Gen 14 Pillar 4.2: multi-image or ``rich_document`` ``read`` tool results
    scope wire-dedup stream keys by ``(path, range, pos)`` so identical/blank
    slides or pages inside one call never elide each other, different ranges
    never collide, repeated identical range reads still elide, and sweep
    reconciliation preserves the surviving multi-image read."""
    import hashlib
    import io

    from PIL import Image

    from local_operator.compaction import api as compaction_api
    from local_operator.harness.types import AgentMessage, Content, TextContent

    buf_blank = io.BytesIO()
    Image.new("RGB", (128, 128), (255, 255, 255)).save(buf_blank, format="PNG")
    raw_blank = buf_blank.getvalue()
    b64_blank = base64.b64encode(raw_blank).decode("ascii")
    sha_blank = hashlib.sha256(raw_blank).hexdigest()

    def _deck_read(
        mid: str,
        *,
        path: str = "/work/deck.pptx",
        range_spec: str | None = "1-4",
        rich_document: str | None = ".pptx",
        slides: int = 2,
    ) -> Message:
        details: dict[str, object] = {"path": path}
        if range_spec is not None:
            details["range"] = range_spec
        if rich_document is not None:
            details["rich_document"] = rich_document
        content: list[Content] = [TextContent(text=f"Rendered {path}")]
        for _ in range(slides):
            content.append(
                ImageContent(
                    data=b64_blank,
                    mime_type="image/png",
                    source_sha256=sha_blank,
                )
            )
        return Message(
            id=mid,
            role="tool",
            tool_call_id=f"tc-{mid}",
            tool_name="read",
            content=content,
            provider_payload={"details": details},
        )

    session = make_session(tmp_path / "sess_multi_img_read", ScriptedStream(["ok"]))
    try:
        # 1. One multi-image read with 2 identical blank slides: slide 2 MUST NOT
        #    elide against slide 1.
        m1 = _deck_read("deck-1", range_spec="1-4", slides=2)
        hist: list[AgentMessage] = [Message.user("inspect deck"), Message.assistant("a1"), m1]
        out1 = session._render_history(hist)
        imgs_m1 = [b for b in out1[2].content if isinstance(b, ImageContent)]
        assert len(imgs_m1) == 2

        # 2. A second identical read of the same range DOES elide each slide
        #    against its matching position from m1.
        m2 = _deck_read("deck-2", range_spec="1-4", slides=2)
        hist.extend([Message.assistant("a2"), m2])
        out2 = session._render_history(hist)
        assert len([b for b in out2[2].content if isinstance(b, ImageContent)]) == 2
        assert len([b for b in out2[4].content if isinstance(b, ImageContent)]) == 0
        assert "/work/deck.pptx#1-4#pos1" in out2[4].text
        assert "/work/deck.pptx#1-4#pos2" in out2[4].text

        # 3. A different range (5-8) with the same blank slide pixels MUST NOT
        #    elide against range 1-4.
        m3 = _deck_read("deck-3", range_spec="5-8", slides=2)
        hist.extend([Message.assistant("a3"), m3])
        out3 = session._render_history(hist)
        assert len([b for b in out3[6].content if isinstance(b, ImageContent)]) == 2

        # 4. Single-image rich_document reads of different pages (range 1 vs 2)
        #    with identical blank pixels do not collide, while repeating range 1 elides.
        pdf1 = _deck_read(
            "pdf-1", path="/work/doc.pdf", range_spec="1", rich_document=".pdf", slides=1
        )
        pdf2 = _deck_read(
            "pdf-2", path="/work/doc.pdf", range_spec="2", rich_document=".pdf", slides=1
        )
        pdf1_dup = _deck_read(
            "pdf-1-dup", path="/work/doc.pdf", range_spec="1", rich_document=".pdf", slides=1
        )
        hist.extend([Message.assistant("a4"), pdf1])
        session._render_history(hist)
        hist.extend([Message.assistant("a5"), pdf2])
        out_pdf2 = session._render_history(hist)
        assert len([b for b in out_pdf2[-1].content if isinstance(b, ImageContent)]) == 1
        hist.extend([Message.assistant("a6"), pdf1_dup])
        out_pdf1_dup = session._render_history(hist)
        assert len([b for b in out_pdf1_dup[-1].content if isinstance(b, ImageContent)]) == 0
        assert "/work/doc.pdf#1#pos1" in out_pdf1_dup[-1].text

        # 5. Multi-image read WITHOUT rich_document metadata still scopes by pos
        #    so identical images in one read result never elide each other.
        plain_multi = _deck_read(
            "plain-multi",
            path="/work/sheet.png",
            range_spec=None,
            rich_document=None,
            slides=2,
        )
        hist.extend([Message.assistant("a7"), plain_multi])
        out_multi = session._render_history(hist)
        assert len([b for b in out_multi[-1].content if isinstance(b, ImageContent)]) == 2

        # 6. Stale-output sweep reconciliation for multi-image rich_document read:
        #    pruning m1 (superseded by m2) rematerializes m2 cleanly instead of
        #    pruning both copies.
        sess_sweep = make_session(tmp_path / "sess_multi_img_sweep", ScriptedStream(["ok"]))
        try:
            s1 = _deck_read("s-deck-1", range_spec="1-4", slides=2)
            s2 = _deck_read("s-deck-2", range_spec="1-4", slides=2)
            hs: list[AgentMessage] = [
                Message.user("sweep"),
                Message.assistant("sa1"),
                s1,
                Message.assistant("sa2"),
                s2,
            ]
            assert (
                len(
                    [
                        b
                        for b in sess_sweep._render_history(hs)[4].content
                        if isinstance(b, ImageContent)
                    ]
                )
                == 0
            )
            hs.append(Message.assistant("done"))
            sess_sweep._context.messages = list(hs)
            for msg in hs:
                if isinstance(msg, Message):
                    await sess_sweep._transcript.append_message(msg)
            sess_sweep._last_provider_request_ms = 1
            await sess_sweep._sweep_stale_outputs(
                compaction_api,
                CompactionSettings(),
                sess_sweep._render_for_compaction(),
            )
            assert (s1.provider_payload or {}).get("pruned") is True
            assert not (s2.provider_payload or {}).get("pruned")
            rendered_after = sess_sweep._render_history(sess_sweep._context.messages)
            assert len([b for b in rendered_after[4].content if isinstance(b, ImageContent)]) == 2
        finally:
            await sess_sweep.dispose()
    finally:
        await session.dispose()


@pytest.mark.asyncio
async def test_partially_elided_multi_image_read_sweep_reconciliation(tmp_path) -> None:
    """Regression for PR #5320 MAJOR-1: ``_collect_wire_anchors`` must resolve
    stream keys against the canonical message so a partially elided multi-image
    ``read`` without ``details["rich_document"]`` keeps its ``#full#pos1`` key
    instead of drifting to the bare path when only 1 wire image remains."""
    import hashlib
    import io

    from PIL import Image

    from local_operator.compaction import api as compaction_api
    from local_operator.compaction.pruning import MIN_PRUNE_TOKENS
    from local_operator.compaction.tokens import estimate_tokens
    from local_operator.harness.types import AgentMessage, Content

    def _img(rgb: tuple[int, int, int]) -> ImageContent:
        buf = io.BytesIO()
        Image.new("RGB", (64, 64), rgb).save(buf, format="PNG")
        raw = buf.getvalue()
        return ImageContent(
            data=base64.b64encode(raw).decode("ascii"),
            mime_type="image/png",
            source_sha256=hashlib.sha256(raw).hexdigest(),
        )

    img_a = _img((10, 20, 30))
    img_b = _img((40, 50, 60))
    img_c = _img((70, 80, 90))
    img_d = _img((100, 110, 120))
    img_e = _img((130, 140, 150))

    def _multi_read(mid: str, images: list[ImageContent], *, path: str = "x") -> Message:
        # Plain multi-image read WITHOUT details["rich_document"].
        content: list[Content] = [img.model_copy() for img in images]
        return Message(
            id=mid,
            role="tool",
            tool_call_id=f"tc-{mid}",
            tool_name="read",
            content=content,
            provider_payload={"details": {"path": path}},
        )

    # Case 1: m1=[A,B] -> m2=[A,C] -> m3=[A,C] (wire < MIN_PRUNE_TOKENS) -> m4=[D,E].
    # Sweep must prune m1, m2, AND m3 cleanly with zero dangling elisions and zero
    # resurrection of superseded img_c.
    sess_superseded = make_session(tmp_path / "sess_partial_multi_sup", ScriptedStream(["ok"]))
    try:
        m1 = _multi_read("m1", [img_a, img_b])
        m2 = _multi_read("m2", [img_a, img_c])
        m3 = _multi_read("m3", [img_a, img_c])
        m4 = _multi_read("m4", [img_d, img_e])

        hist: list[AgentMessage] = [Message.user("u"), Message.assistant("a1"), m1]
        sess_superseded._render_history(hist)
        hist.extend([Message.assistant("a2"), m2])
        out_m2 = sess_superseded._render_history(hist)
        # m2[0] is elided to m1; m2[1] stays live (only 1 ImageContent on wire).
        assert [type(b).__name__ for b in out_m2[4].content] == ["TextContent", "ImageContent"]

        hist.extend([Message.assistant("a3"), m3])
        out_m3 = sess_superseded._render_history(hist)
        assert [type(b).__name__ for b in out_m3[6].content] == ["TextContent", "TextContent"]
        assert estimate_tokens(out_m3[6]) < MIN_PRUNE_TOKENS

        hist.extend([Message.assistant("a4"), m4, Message.assistant("done")])
        sess_superseded._render_history(hist)
        sess_superseded._context.messages = list(hist)
        for msg in hist:
            if isinstance(msg, Message):
                await sess_superseded._transcript.append_message(msg)

        sess_superseded._last_provider_request_ms = 1
        await sess_superseded._sweep_stale_outputs(
            compaction_api,
            CompactionSettings(),
            sess_superseded._render_for_compaction(),
        )

        assert (m1.provider_payload or {}).get("pruned") is True
        assert (m2.provider_payload or {}).get("pruned") is True
        assert (m3.provider_payload or {}).get("pruned") is True
        assert not (m4.provider_payload or {}).get("pruned")
        assert sess_superseded._duplicate_frame_wire_elisions == {}

        rendered = sess_superseded._render_history(sess_superseded._context.messages)
        live_image_shas = [
            (m.id, [b.source_sha256 for b in m.content if isinstance(b, ImageContent)])
            for m in rendered
            if any(isinstance(b, ImageContent) for b in m.content)
        ]
        assert live_image_shas == [("m4", [img_d.source_sha256, img_e.source_sha256])]
    finally:
        await sess_superseded.dispose()

    # Case 2: m1=[A,B] -> m2=[A,C] -> m3=[A,C] (m3 is newest surviving read).
    # Sweep must prune m1 & m2, drop all dangling elisions, and keep both [A, C] live on m3.
    sess_newest = make_session(tmp_path / "sess_partial_multi_newest", ScriptedStream(["ok"]))
    try:
        q1 = _multi_read("q1", [img_a, img_b])
        q2 = _multi_read("q2", [img_a, img_c])
        q3 = _multi_read("q3", [img_a, img_c])

        hist2: list[AgentMessage] = [Message.user("u"), Message.assistant("a1"), q1]
        sess_newest._render_history(hist2)
        hist2.extend([Message.assistant("a2"), q2])
        sess_newest._render_history(hist2)
        hist2.extend([Message.assistant("a3"), q3])
        out_q3 = sess_newest._render_history(hist2)
        assert [type(b).__name__ for b in out_q3[6].content] == ["TextContent", "TextContent"]

        hist2.append(Message.assistant("done"))
        sess_newest._context.messages = list(hist2)
        for msg in hist2:
            if isinstance(msg, Message):
                await sess_newest._transcript.append_message(msg)

        sess_newest._last_provider_request_ms = 1
        await sess_newest._sweep_stale_outputs(
            compaction_api,
            CompactionSettings(),
            sess_newest._render_for_compaction(),
        )

        assert (q1.provider_payload or {}).get("pruned") is True
        assert (q2.provider_payload or {}).get("pruned") is True
        assert not (q3.provider_payload or {}).get("pruned")
        assert sess_newest._duplicate_frame_wire_elisions == {}

        rendered2 = sess_newest._render_history(sess_newest._context.messages)
        live_image_shas2 = [
            (m.id, [b.source_sha256 for b in m.content if isinstance(b, ImageContent)])
            for m in rendered2
            if any(isinstance(b, ImageContent) for b in m.content)
        ]
        assert live_image_shas2 == [("q3", [img_a.source_sha256, img_c.source_sha256])]
    finally:
        await sess_newest.dispose()


@pytest.mark.asyncio
async def test_ranged_rich_document_read_sweep_superseded_vs_disjoint(tmp_path) -> None:
    """Regression for PR #5320 MAJOR-2: ``_reconcile_output_pruned_anchors``
    must prune superseded ranged ``rich_document`` duplicates when covered by a
    later wider-range (``1-1 -> 1-1 -> 1-2``) or full (``1-1 -> 1-1 -> full``)
    read, while preserving disjoint ranges (``1-1 -> 1-1 -> 2-2``)."""
    import hashlib
    import io

    from PIL import Image

    from local_operator.compaction import api as compaction_api
    from local_operator.compaction.pruning import MIN_PRUNE_TOKENS
    from local_operator.compaction.tokens import estimate_tokens
    from local_operator.harness.types import AgentMessage, Content

    def _page(rgb: tuple[int, int, int]) -> ImageContent:
        buf = io.BytesIO()
        Image.new("RGB", (64, 64), rgb).save(buf, format="PNG")
        raw = buf.getvalue()
        return ImageContent(
            data=base64.b64encode(raw).decode("ascii"),
            mime_type="image/png",
            source_sha256=hashlib.sha256(raw).hexdigest(),
        )

    page1 = _page((20, 40, 60))
    page1_v2 = _page((25, 45, 65))
    page2 = _page((80, 100, 120))

    def _pdf_read(
        mid: str,
        *,
        range_spec: str | None,
        pages: list[ImageContent],
        path: str = "/d.pdf",
    ) -> Message:
        details: dict[str, object] = {"path": path, "rich_document": ".pdf"}
        if range_spec is not None:
            details["range"] = range_spec
        content: list[Content] = [p.model_copy() for p in pages]
        return Message(
            id=mid,
            role="tool",
            tool_call_id=f"tc-{mid}",
            tool_name="read",
            content=content,
            provider_payload={"details": details},
        )

    async def _run_case(
        name: str,
        *,
        m3_range: str | None,
        m3_pages: list[ImageContent],
        expect_m2_pruned: bool,
    ) -> None:
        sess = make_session(tmp_path / f"sess_rich_{name}", ScriptedStream(["ok"]))
        try:
            m1 = _pdf_read("m1", range_spec="1-1", pages=[page1])
            m2 = _pdf_read("m2", range_spec="1-1", pages=[page1])
            m3 = _pdf_read("m3", range_spec=m3_range, pages=m3_pages)

            hist: list[AgentMessage] = [Message.user("u"), Message.assistant("a1"), m1]
            sess._render_history(hist)
            hist.extend([Message.assistant("a2"), m2])
            out_m2 = sess._render_history(hist)
            assert not any(isinstance(b, ImageContent) for b in out_m2[4].content)
            assert estimate_tokens(out_m2[4]) < MIN_PRUNE_TOKENS

            hist.extend([Message.assistant("a3"), m3, Message.assistant("done")])
            sess._render_history(hist)
            sess._context.messages = list(hist)
            for msg in hist:
                if isinstance(msg, Message):
                    await sess._transcript.append_message(msg)

            sess._last_provider_request_ms = 1
            await sess._sweep_stale_outputs(
                compaction_api,
                CompactionSettings(),
                sess._render_for_compaction(),
            )

            assert (m1.provider_payload or {}).get("pruned") is True
            assert not (m3.provider_payload or {}).get("pruned")
            assert sess._duplicate_frame_wire_elisions == {}

            rendered = sess._render_history(sess._context.messages)
            live_ids = [
                m.id for m in rendered if any(isinstance(b, ImageContent) for b in m.content)
            ]
            if expect_m2_pruned:
                assert (m2.provider_payload or {}).get("pruned") is True
                assert not any(isinstance(b, ImageContent) for b in m2.content)
                assert live_ids == ["m3"]
            else:
                assert not (m2.provider_payload or {}).get("pruned")
                assert any(isinstance(b, ImageContent) for b in m2.content)
                assert live_ids == ["m2", "m3"]
        finally:
            await sess.dispose()

    # Covering wider range (1-1 -> 1-1 -> 1-2): m2 must be pruned, not resurrected.
    await _run_case(
        "covering_wider", m3_range="1-2", m3_pages=[page1_v2, page2], expect_m2_pruned=True
    )
    # Covering full read (1-1 -> 1-1 -> full): m2 must be pruned, not resurrected.
    await _run_case(
        "covering_full", m3_range=None, m3_pages=[page1_v2, page2], expect_m2_pruned=True
    )
    # Disjoint range (1-1 -> 1-1 -> 2-2): m2 stays preserved and rematerialized.
    await _run_case("disjoint", m3_range="2-2", m3_pages=[page2], expect_m2_pruned=False)


@pytest.mark.asyncio
async def test_reconcile_output_pruned_anchors_partial_position_restore(tmp_path) -> None:
    """Regression for PR #5320 MINOR-1: restoring one preserved image position
    on a multi-image ``swept`` message must leave sibling positions still
    frozen-elided to unpruned anchors intact (e.g. behind Radient Saver's
    frozen frontier)."""
    import hashlib
    import io
    from types import SimpleNamespace

    from PIL import Image

    from local_operator.compaction import api as compaction_api
    from local_operator.harness.types import AgentMessage, Content, TextContent

    def _slide(rgb: tuple[int, int, int]) -> ImageContent:
        buf = io.BytesIO()
        Image.new("RGB", (64, 64), rgb).save(buf, format="PNG")
        raw = buf.getvalue()
        return ImageContent(
            data=base64.b64encode(raw).decode("ascii"),
            mime_type="image/png",
            source_sha256=hashlib.sha256(raw).hexdigest(),
        )

    img_a = _slide((10, 20, 30))
    img_x = _slide((40, 50, 60))
    img_b = _slide((100, 110, 120))

    def _deck(mid: str, s1: ImageContent, s2: ImageContent) -> Message:
        content: list[Content] = [
            TextContent(text="Rendered /work/deck.pptx"),
            s1.model_copy(),
            s2.model_copy(),
        ]
        return Message(
            id=mid,
            role="tool",
            tool_call_id=f"tc-{mid}",
            tool_name="read",
            content=content,
            provider_payload={
                "details": {
                    "path": "/work/deck.pptx",
                    "range": "1-2",
                    "rich_document": ".pptx",
                }
            },
        )

    # 1. Direct reconciliation test verifying swept_msg.content keeps pos=1 elided
    #    while restoring only pos=2 from canonical content.
    #    Sequence m1=[A, X] -> m2=[A, B] -> m3=[A, B] anchors m3[1] to m1 and m3[2] to m2.
    sess_direct = make_session(tmp_path / "sess_partial_restore_direct", ScriptedStream(["ok"]))
    try:
        m1 = _deck("m1", img_a, img_x)
        m2 = _deck("m2", img_a, img_b)
        m3 = _deck("m3", img_a, img_b)
        hist: list[AgentMessage] = [Message.user("u"), Message.assistant("a1"), m1]
        sess_direct._render_history(hist)
        hist.extend([Message.assistant("a2"), m2])
        sess_direct._render_history(hist)
        hist.extend([Message.assistant("a3"), m3])
        sess_direct._render_history(hist)
        hist.append(Message.assistant("done"))
        sess_direct._context.messages = list(hist)

        # Confirm m3 has pos=1 anchored to m1 and pos=2 anchored to m2.
        assert sess_direct._duplicate_frame_wire_elisions[("m3", 1)][2] == "m1"
        assert sess_direct._duplicate_frame_wire_elisions[("m3", 2)][2] == "m2"

        swept = sess_direct._render_for_compaction()
        swept_by_id = {m.id: m for m in swept if m.id}
        # Simulate prune_outputs pruning m2 (leaving m1 unpruned behind a frozen frontier).
        swept_m2 = swept_by_id["m2"]
        swept_m2.content = [TextContent(text="[pruned]")]
        swept_m2.provider_payload = {**(swept_m2.provider_payload or {}), "pruned": True}

        remat = sess_direct._reconcile_output_pruned_anchors(
            swept,
            {("m2", "builtin:read", "/work/deck.pptx#1-2#pos2")},
            compaction_api,
        )
        assert remat is True
        assert ("m3", 1) in sess_direct._duplicate_frame_wire_elisions
        assert ("m3", 2) not in sess_direct._duplicate_frame_wire_elisions

        swept_m3 = swept_by_id["m3"]
        assert isinstance(swept_m3.content[0], TextContent)
        assert isinstance(swept_m3.content[1], TextContent)
        assert isinstance(swept_m3.content[2], ImageContent)
        assert swept_m3.content[2].source_sha256 == img_b.source_sha256
    finally:
        await sess_direct.dispose()

    # 2. End-to-end sweep with Radient Saver freezing s1 behind the frontier:
    #    s2 is pruned by sweep, s3 restores pos=2 while keeping pos=1 frozen-elided to s1.
    sess_saver = make_session(tmp_path / "sess_partial_restore_saver", ScriptedStream(["ok"]))
    try:
        s1 = _deck("s1", img_a, img_x)
        s2 = _deck("s2", img_a, img_b)
        s3 = _deck("s3", img_a, img_b)
        hist2: list[AgentMessage] = [Message.user("u"), Message.assistant("a1"), s1]
        sess_saver._render_history(hist2)
        hist2.extend([Message.assistant("a2"), s2])
        sess_saver._render_history(hist2)
        hist2.extend([Message.assistant("a3"), s3])
        sess_saver._render_history(hist2)
        hist2.append(Message.assistant("done"))
        sess_saver._context.messages = list(hist2)
        for msg in hist2:
            if isinstance(msg, Message):
                await sess_saver._transcript.append_message(msg)

        # Freeze s1 behind Saver's frontier so sweep runs on [a2, s2, a3, s3, done].
        setattr(sess_saver._stream_fn, "_saver_chain", SimpleNamespace(frozen_ids={"s1"}))
        sess_saver._last_provider_request_ms = 1
        await sess_saver._sweep_stale_outputs(
            compaction_api,
            CompactionSettings(),
            sess_saver._render_for_compaction(),
        )

        assert not (s1.provider_payload or {}).get("pruned")
        assert (s2.provider_payload or {}).get("pruned") is True
        assert not (s3.provider_payload or {}).get("pruned")
        assert ("s3", 1) in sess_saver._duplicate_frame_wire_elisions
        assert ("s3", 2) not in sess_saver._duplicate_frame_wire_elisions

        rendered = sess_saver._render_history(sess_saver._context.messages)
        rendered_s3 = next(m for m in rendered if m.id == "s3")
        assert [type(b).__name__ for b in rendered_s3.content] == [
            "TextContent",
            "TextContent",
            "ImageContent",
        ]
        assert isinstance(rendered_s3.content[2], ImageContent)
        assert rendered_s3.content[2].source_sha256 == img_b.source_sha256
    finally:
        await sess_saver.dispose()


@pytest.mark.asyncio
async def test_zone_locked_clock_diff_elides_mcp_desktop_clock_tick_only(tmp_path) -> None:
    """Gen 15 zone-locked ``is_clock_only_screen_diff`` in ``_elide_duplicate_captured_frames``:

    1. MCP desktop frames (`1280x720`, WITH distinct `source_sha256`!) differing ONLY
       inside the top-center GNOME clock box, top-right macOS/XFCE clock box, or
       bottom-right Windows/KDE clock box ARE elided and frozen in `active_elisions`.
    2. Real UI state changes — app titlebar dirty `*` below `top_frac=0.028` (`y=34..42`),
       top-left window menu, or bottom-left Calc/WPS sheet tab — ALWAYS ship full pixels.
    3. `builtin:eval` (`show_image`) and `builtin:read` NEVER run clock-diff elision,
       even for full-desktop `1280x720` images differing only in the clock box.
    4. Non-image bytes with `source_sha256=None` STILL fail closed (not elided).
    """
    import hashlib
    import io

    from PIL import Image, ImageDraw

    from local_operator.harness.types import AgentMessage, TextContent
    from local_operator.session.session import DUPLICATE_CAPTURE_NOTICE_TEMPLATE

    def _desktop_1280(*, variant: str = "base") -> tuple[str, str]:
        img = Image.new("RGB", (1280, 720), (242, 244, 248))
        draw = ImageDraw.Draw(img)
        draw.rectangle((0, 0, 1280, 20), fill=(30, 34, 42))
        draw.rectangle((0, 695, 1280, 720), fill=(30, 34, 42))
        if variant == "top_center_clock":
            # Strictly inside top 2.8% (<=20px) and center [0.40W..0.60W] (512..768).
            draw.rectangle((610, 4, 650, 14), fill=(240, 240, 240))
        elif variant == "top_right_clock":
            # Strictly inside top 2.8% and right [0.85W..W] (1088..1280).
            draw.rectangle((1200, 4, 1240, 14), fill=(240, 240, 240))
        elif variant == "bottom_right_clock":
            # Strictly inside bottom 3.5% (695..720) and right [0.85W..W].
            draw.rectangle((1200, 702, 1240, 714), fill=(240, 240, 240))
        elif variant == "titlebar_dirty_star":
            # App titlebar dirty '*' at y=34..42 (below OS top bar!) -> MUST keep pixels.
            draw.rectangle((620, 34, 632, 42), fill=(220, 40, 40))
        elif variant == "bottom_left_sheet_tab":
            # Bottom-left Calc/WPS sheet tab inside bottom 3.5% -> MUST keep pixels.
            draw.rectangle((80, 702, 130, 714), fill=(255, 255, 255))
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        raw = buf.getvalue()
        return base64.b64encode(raw).decode("ascii"), hashlib.sha256(raw).hexdigest()

    b64_base, sha_base = _desktop_1280(variant="base")
    b64_tc, sha_tc = _desktop_1280(variant="top_center_clock")
    b64_tr, sha_tr = _desktop_1280(variant="top_right_clock")
    b64_br, sha_br = _desktop_1280(variant="bottom_right_clock")
    b64_dirty, sha_dirty = _desktop_1280(variant="titlebar_dirty_star")
    b64_tab, sha_tab = _desktop_1280(variant="bottom_left_sheet_tab")
    assert len({sha_base, sha_tc, sha_tr, sha_br, sha_dirty, sha_tab}) == 6

    def _cap_msg(
        mid: str,
        b64: str,
        sha: str | None,
        *,
        scope: str = "mcp:sess:desktop:actions",
        stream: str = "screen",
    ) -> Message:
        return Message(
            id=mid,
            role="tool",
            tool_call_id=f"tc-{mid}",
            tool_name="mcp__desktop_actions" if scope.startswith("mcp:") else "eval",
            content=[
                TextContent(text=f"frame {mid}"),
                ImageContent(
                    data=b64,
                    mime_type="image/png",
                    source_sha256=sha,
                    captured_frame=CapturedFrame(
                        producer_scope=scope, stream_id=stream, revision_id=mid
                    ),
                ),
            ],
        )

    session = make_session(tmp_path / "sess_zone_clock", ScriptedStream(["ok"]))
    try:
        # 1. MCP desktop frames with different SHAs differing only in OS clock boxes elide & freeze.
        hist: list[AgentMessage] = [
            Message.user("watch"),
            Message.assistant("a1"),
            _cap_msg("f1", b64_base, sha_base),
        ]
        out1 = session._render_history(hist)
        assert any(isinstance(b, ImageContent) for b in out1[2].content)

        for idx, (mid, b64, sha) in enumerate(
            [("f2", b64_tc, sha_tc), ("f3", b64_tr, sha_tr), ("f4", b64_br, sha_br)], start=2
        ):
            hist.extend([Message.assistant(f"a{idx}"), _cap_msg(mid, b64, sha)])
            out = session._render_history(hist)
            tool_msg = out[-1]
            assert not any(isinstance(b, ImageContent) for b in tool_msg.content)
            assert DUPLICATE_CAPTURE_NOTICE_TEMPLATE.format(stream_id="screen") in tool_msg.text
            assert (mid, 1) in session._duplicate_frame_wire_elisions

        # 2. App titlebar dirty '*' and bottom-left sheet tab MUST keep full pixels,
        #    while earlier frozen clock-elisions stay elided (zero cache drift).
        hist.extend([Message.assistant("a5"), _cap_msg("f5", b64_dirty, sha_dirty)])
        out5 = session._render_history(hist)
        assert not any(isinstance(b, ImageContent) for b in out5[4].content)  # f2 stays frozen
        assert any(isinstance(b, ImageContent) for b in out5[-1].content)  # f5 keeps pixels

        hist.extend([Message.assistant("a6"), _cap_msg("f6", b64_tab, sha_tab)])
        out6 = session._render_history(hist)
        assert any(isinstance(b, ImageContent) for b in out6[-1].content)  # f6 keeps pixels

        # 3. Anchor loss rematerializes clock-elided frame f2 when f1 is dropped.
        trimmed: list[AgentMessage] = [
            Message.user("trimmed"),
            Message.assistant("a2"),
            hist[4],  # f2 (anchor f1 dropped!)
        ]
        out_trimmed = session._render_history(trimmed, read_only=True)
        assert any(isinstance(b, ImageContent) for b in out_trimmed[2].content)

        # 4. builtin:eval NEVER runs clock-diff elision even for clock-only 1280x720 diffs.
        eval_hist: list[AgentMessage] = [
            Message.user("render"),
            Message.assistant("e1"),
            _cap_msg("ev1", b64_base, sha_base, scope="builtin:eval", stream="show_image:1"),
            Message.assistant("e2"),
            _cap_msg("ev2", b64_tc, sha_tc, scope="builtin:eval", stream="show_image:1"),
        ]
        out_eval = session._render_history(eval_hist)
        assert any(isinstance(b, ImageContent) for b in out_eval[2].content)
        assert any(isinstance(b, ImageContent) for b in out_eval[4].content)

        # 5. Non-image bytes with source_sha256=None still fail closed (not elided).
        bogus_b64 = base64.b64encode(b"not-an-image-payload" * 100).decode("ascii")
        bogus_hist: list[AgentMessage] = [
            Message.user("bogus"),
            Message.assistant("b1"),
            _cap_msg("bg1", bogus_b64, None, stream="bogus_stream"),
            Message.assistant("b2"),
            _cap_msg("bg2", bogus_b64, None, stream="bogus_stream"),
        ]
        out_bogus = session._render_history(bogus_hist)
        assert any(isinstance(b, ImageContent) for b in out_bogus[2].content)
        assert any(isinstance(b, ImageContent) for b in out_bogus[4].content)
    finally:
        await session.dispose()
