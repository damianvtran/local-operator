"""The render-seam byte guard and the graduated 413 recovery, end to end.

Companion to ``tests/unit/compaction/test_wire_bytes.py``, which covers the
pure ruler/trigger/shed. What is proved HERE is the part that was broken for
the user: a session whose history is already 34 MB on disk becomes sendable on
its next launch, without anyone knowing to type ``/compact``, and without the
transcript being rewritten.

The failure being regressed: 42 screenshots totalling 33.9 MB against
Anthropic's 32 MB cap wedged a session on ``invalid request (HTTP 413):
Request exceeds the maximum size``. Every later turn failed identically —
including ``/compact``, which has to SEND the history to summarise it — so the
session could not recover from the inside.
"""

from __future__ import annotations

import asyncio
import base64
import io
import logging
import types

import pytest
from PIL import Image

from local_operator.compaction import api
from local_operator.compaction.api import CompactionSettings
from local_operator.compaction.tokens import estimate_wire_bytes
from local_operator.harness.types import (
    AbortSignal,
    AgentMessage,
    CapturedFrame,
    ChatRequest,
    CompactionEndEvent,
    Content,
    DocumentContent,
    ImageContent,
    Message,
    ModelSpec,
    NoticeEvent,
    StreamEndEvent,
    StreamTextDelta,
    TextContent,
    ToolCall,
    Usage,
)
from local_operator.providers.failover import ProviderError
from local_operator.session.session import FRAMES_SHED_NOTICE, Session
from local_operator.session.transcript import Transcript

MODEL = ModelSpec(provider="test", model_id="m", context_window=1_000_000)

#: Median base64 length of the 42 frames in the session that wedged.
FRAME_B64 = 803_888


def make_session(tmp_path, stream, **kwargs) -> Session:
    return Session(
        model=kwargs.pop("model", MODEL),
        stream_fn=stream,
        tools=[],
        transcript=Transcript(tmp_path / "sess"),
        system_blocks_provider=lambda: ["stable"],
        **kwargs,
    )


def _frames(count: int, size: int = FRAME_B64) -> list[Message]:
    """A screenshot-driving history at the measured frame size.

    Stamped as one stream's captures, like a real screenshot-driving session:
    the render fallback degrades only SUPERSEDED captures now, so unstamped
    frames would be protected and the shed could never engage -- the tests
    that assert the recovery would pass over nothing.
    """
    out: list[Message] = []
    for index in range(count):
        out.append(
            Message(
                role="user",
                content=[
                    TextContent(text=f"shot {index}"),
                    ImageContent(
                        data="A" * size,
                        captured_frame=CapturedFrame(
                            stream_id="screen",
                            revision_id=f"shot-{index}",
                            producer_scope="test:wire",
                        ),
                    ),
                ],
            )
        )
        out.append(Message.assistant(f"ok {index}"))
    return out


def _image_blocks(request: ChatRequest) -> int:
    return sum(
        isinstance(block, ImageContent) for message in request.messages for block in message.content
    )


def _request_bytes(request: ChatRequest) -> int:
    from local_operator.compaction.api import estimate_wire_bytes

    return estimate_wire_bytes(request.messages)


class ScriptedOk:
    """Records every request and always succeeds."""

    def __init__(self) -> None:
        self.requests: list[ChatRequest] = []

    def __call__(self, request: ChatRequest, signal: AbortSignal | None):
        self.requests.append(request)

        async def gen():
            yield StreamTextDelta(delta="ok")
            yield StreamEndEvent(stop_reason="endTurn")

        return gen()


class RefusesOversizeRequests:
    """A provider with a HARD byte cap, like the real one.

    Refuses with Anthropic's literal 413 wording whenever the request it is
    handed exceeds ``cap``, which is what makes this a faithful reproduction:
    the refusal is a property of the request's SIZE, so it recurs on every
    turn until something actually sends fewer bytes.
    """

    def __init__(self, cap: int) -> None:
        self.cap = cap
        self.requests: list[ChatRequest] = []
        self.refusals = 0

    def __call__(self, request: ChatRequest, signal: AbortSignal | None):
        self.requests.append(request)
        too_big = _request_bytes(request) > self.cap
        if too_big:
            self.refusals += 1

        async def gen():
            if too_big:
                raise ProviderError(413, "Request exceeds the maximum size")
            yield StreamTextDelta(delta="ok")
            yield StreamEndEvent(stop_reason="endTurn")

        return gen()


# ---------------------------------------------------------------------------
# The render seam
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_an_oversize_history_is_shed_at_the_render_seam(tmp_path):
    """THE regression: a 34 MB history is sendable on the very next turn.

    No ``/compact``, no user action, no provider round trip — the shed is a
    local byte scan at the one seam every wire-history path converges on.
    """
    stream = ScriptedOk()
    session = make_session(tmp_path, stream)
    await session.seed_history(_frames(42))

    await session.prompt("continue")

    sent = _request_bytes(stream.requests[0])
    budget = session._wire_bytes_budget()
    assert budget == 24_000_000
    assert sent <= budget, f"the request went out at {sent} bytes, over the {budget} budget"
    # The RECENT frames — the ones the model is actually working with — stayed.
    assert 25 <= _image_blocks(stream.requests[0]) <= 30
    await session.dispose()


@pytest.mark.asyncio
async def test_the_shed_never_touches_the_transcript(tmp_path):
    """The contract that makes this safe: the stored frames survive, so
    ``/export``, forks, and a later session on a provider with a larger cap
    all still see every screenshot."""
    stream = ScriptedOk()
    session = make_session(tmp_path, stream)
    await session.seed_history(_frames(42))

    path = session._transcript.path
    before = path.read_bytes()

    await session.prompt("continue")

    assert _image_blocks(stream.requests[0]) < 42, "nothing was shed; the test proves nothing"

    # Counted over the RAW entries, not over ``build_llm_history``: the byte
    # trigger also fires a real compaction pass on a history this size, and
    # replay honours that pass's cut. What this test owns is the stronger and
    # narrower claim — the stored rows are untouched, so ``/export``, a fork,
    # and a later session on a larger-cap provider still have every frame.
    # Image blocks are externalized to content-addressed ATTACHMENT refs on
    # append (which is why a 34 MB history is under 1 MB on disk), so the
    # stored form is ``{"attachment": <digest>, ...}``, not ``type: image``.
    stored = sum(
        1
        for entry in session._transcript.entries()
        for block in entry.payload.get("content", []) or []
        if isinstance(block, dict) and ("attachment" in block or block.get("type") == "image")
    )
    assert stored == 42, f"the shed reached the transcript ({stored} of 42 frames left)"
    # Append-only rather than byte-identical: a history this size ALSO trips
    # the soft byte trigger, and that compaction pass appends its marker entry
    # legitimately. What must never happen is an existing row being rewritten,
    # which is what a prefix check proves and a length check would not.
    assert path.read_bytes().startswith(before), "an existing transcript row was rewritten"
    await session.dispose()


@pytest.mark.asyncio
async def test_a_session_under_budget_is_completely_unaffected(tmp_path):
    """The guarantee that this changes nothing for ordinary sessions: images
    a user pasted are distinct evidence and must never be shed for size of
    CONTEXT, only to keep a request legal."""
    stream = ScriptedOk()
    session = make_session(tmp_path, stream)
    await session.seed_history(_frames(4))

    notices: list[str] = []
    session.subscribe(lambda e: notices.append(e.text) if isinstance(e, NoticeEvent) else None)

    await session.prompt("continue")

    assert _image_blocks(stream.requests[0]) == 4, "an under-budget session lost a frame"
    assert FRAMES_SHED_NOTICE not in notices
    await session.dispose()


@pytest.mark.asyncio
async def test_the_user_is_told_once_that_old_screenshots_were_dropped(tmp_path):
    """Silent context loss is the main risk of shedding, so it is announced —
    and announced ONCE, because ``_render_history`` runs several times per
    turn and a per-render notice would repeat itself."""
    stream = ScriptedOk()
    session = make_session(tmp_path, stream)
    await session.seed_history(_frames(42))

    notices: list[str] = []
    session.subscribe(lambda e: notices.append(e.text) if isinstance(e, NoticeEvent) else None)

    await session.prompt("one")
    await session.prompt("two")
    await asyncio_yield()

    assert notices.count(FRAMES_SHED_NOTICE) == 1
    await session.dispose()


#: Deterministic screenshot-shaped frames, memoized per seed: a gradient with
#: seeded speckle, which is what keeps a frame's PNG in the hundreds of KB the
#: budget math needs (a flat fill compresses to nothing).
_REAL_FRAMES: dict[int, str] = {}


def _real_frame_b64(seed: int, size: tuple[int, int] = (1280, 800)) -> str:
    cached = _REAL_FRAMES.get(seed)
    if cached is not None:
        return cached
    import random

    rng = random.Random(seed)
    image = Image.new("RGB", size)
    pixels = image.load()
    assert pixels is not None
    for y in range(size[1]):
        base = (30 + y * 40 // size[1], 40 + y * 30 // size[1], 60 + y * 60 // size[1])
        for x in range(0, size[0], 2):
            pixels[x, y] = base
    for _ in range(size[0] * size[1] // 16):
        pixels[rng.randrange(size[0]), rng.randrange(size[1])] = (
            rng.randrange(256),
            rng.randrange(256),
            rng.randrange(256),
        )
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    _REAL_FRAMES[seed] = encoded
    return encoded


@pytest.mark.asyncio
async def test_older_screenshots_are_downscaled_at_the_seam_not_dropped(tmp_path, caplog):
    """The image-budget fidelity policy, end to end at the seam: over budget,
    older frames are re-rendered smaller and KEPT — the newest at full
    fidelity — nothing is dropped, and the log line says what the ladder did.

    This is the successor to the failure the shed tests above regress: there,
    every turn dripped one more frame out of the context while the request
    stayed pinned at the ceiling.
    """
    from local_operator.compaction.api import estimate_wire_bytes

    stream = ScriptedOk()
    frame = _real_frame_b64(seed=41)
    messages: list[Message] = []
    for index in range(6):
        messages.append(
            Message(
                role="user",
                content=[
                    TextContent(text=f"shot {index}"),
                    ImageContent(
                        data=frame,
                        captured_frame=CapturedFrame(
                            stream_id="screen",
                            revision_id=f"rev-{index}",
                            producer_scope="test:seam",
                        ),
                    ),
                ],
            )
        )
        messages.append(Message.assistant(f"ok {index}"))
    total = estimate_wire_bytes(messages)
    budget = int(total * 0.75)
    session = make_session(
        tmp_path, stream, compaction_settings=CompactionSettings(wire_bytes_budget=budget)
    )
    await session.seed_history(messages)

    notices: list[str] = []
    session.subscribe(lambda e: notices.append(e.text) if isinstance(e, NoticeEvent) else None)
    caplog.set_level(logging.WARNING, logger="local_operator.session.session")

    await session.prompt("continue")

    request = stream.requests[0]
    assert _image_blocks(request) == 6, "a frame was dropped although a rung fit"
    assert _request_bytes(request) <= budget
    blocks = [b for m in request.messages for b in m.content if isinstance(b, ImageContent)]
    assert blocks[-1].data == frame, "the newest frame lost fidelity"
    assert blocks[0].data != frame, "no older frame was re-rendered"
    assert FRAMES_SHED_NOTICE not in notices, "the user was told frames were dropped"
    assert "downscaled 5 screenshot(s) from the rendered context at the 1024 px rung" in caplog.text
    await session.dispose()


@pytest.mark.asyncio
async def test_the_newest_frame_descends_before_any_drop_at_the_seam(tmp_path, caplog):
    """The QA-round boundary, end to end: one frame too big to send full, with
    a budget its own ≤768 rung fits.

    Before the descent step the render seam dropped the frame and the model
    received no image at all; the fix hands it the frame's degraded
    re-rendering instead — and names it in the once-per-session log line.
    """
    from local_operator.compaction.api import estimate_wire_bytes
    from local_operator.compaction.pruning import downscale_stale_frames
    from local_operator.imaging import IMAGE_CONTEXT_EDGES, downscale_context_frame

    stream = ScriptedOk()
    frame = _real_frame_b64(seed=43)
    rendered = downscale_context_frame(frame, "image/png", max_edge=IMAGE_CONTEXT_EDGES[1])
    assert rendered is not None
    messages = [
        Message(role="user", content=[TextContent(text="shot 0"), ImageContent(data=frame)]),
        Message.assistant("ok 0"),
    ]
    candidate, _ = downscale_stale_frames(
        messages, keep_recent_frames=0, max_edge=IMAGE_CONTEXT_EDGES[1]
    )
    # Fits the ≤768 candidate but neither the full frame nor the ≤1024 rung,
    # with a small allowance for the prompt text the request adds.
    budget = estimate_wire_bytes(candidate) + 2_000
    session = make_session(
        tmp_path, stream, compaction_settings=CompactionSettings(wire_bytes_budget=budget)
    )
    await session.seed_history(messages)
    caplog.set_level(logging.WARNING, logger="local_operator.session.session")

    notices: list[str] = []
    session.subscribe(lambda e: notices.append(e.text) if isinstance(e, NoticeEvent) else None)

    await session.prompt("continue")

    request = stream.requests[0]
    blocks = [b for m in request.messages for b in m.content if isinstance(b, ImageContent)]
    assert len(blocks) == 1, "the only frame was dropped instead of descended"
    assert blocks[-1].data == rendered[0], "the model did not receive the frame's ≤768 render"
    assert _request_bytes(request) <= budget
    assert FRAMES_SHED_NOTICE not in notices
    assert (
        "downscaled 1 screenshot(s) from the rendered context at the "
        f"{IMAGE_CONTEXT_EDGES[1]} px rung" in caplog.text
    )
    await session.dispose()


@pytest.mark.asyncio
async def test_the_newest_descent_keeps_the_older_frames_at_the_seam(tmp_path, caplog):
    """Newest over budget AND older frames in context: the descent keeps them all.

    QA round 1's case (b) end to end: six frames where the protected walk's
    floor is still over budget. The seam must render all six at the floor —
    five dropped frames is the failure this repairs — and report the descent
    honestly (the log no longer claims only "older" frames were re-rendered).
    """
    from local_operator.compaction.api import estimate_wire_bytes
    from local_operator.compaction.pruning import downscale_stale_frames
    from local_operator.imaging import IMAGE_CONTEXT_EDGES

    stream = ScriptedOk()
    frame = _real_frame_b64(seed=44)
    messages: list[Message] = []
    for index in range(6):
        messages.append(
            Message(
                role="user",
                content=[TextContent(text=f"shot {index}"), ImageContent(data=frame)],
            )
        )
        messages.append(Message.assistant(f"ok {index}"))
    floor, _ = downscale_stale_frames(
        messages, keep_recent_frames=0, max_edge=IMAGE_CONTEXT_EDGES[-1]
    )
    budget = estimate_wire_bytes(floor) + 2_000
    session = make_session(
        tmp_path, stream, compaction_settings=CompactionSettings(wire_bytes_budget=budget)
    )
    await session.seed_history(messages)
    caplog.set_level(logging.WARNING, logger="local_operator.session.session")

    notices: list[str] = []
    session.subscribe(lambda e: notices.append(e.text) if isinstance(e, NoticeEvent) else None)

    await session.prompt("continue")

    request = stream.requests[0]
    got = [b.data for m in request.messages for b in m.content if isinstance(b, ImageContent)]
    expected = [b.data for m in floor for b in m.content if isinstance(b, ImageContent)]
    assert len(got) == 6, "frames were dropped although rendering all six fits"
    assert got == expected, "a frame did not receive its ≤512 re-rendering"
    assert _request_bytes(request) <= budget
    assert FRAMES_SHED_NOTICE not in notices
    assert (
        "downscaled 6 screenshot(s) from the rendered context at the "
        f"{IMAGE_CONTEXT_EDGES[-1]} px rung" in caplog.text
    )
    await session.dispose()


@pytest.mark.asyncio
async def test_the_shed_can_be_turned_off(tmp_path):
    """An operator on a provider with a larger cap keeps every frame."""
    stream = ScriptedOk()
    session = make_session(
        tmp_path, stream, compaction_settings=CompactionSettings(wire_bytes_budget=0)
    )
    await session.seed_history(_frames(42))

    await session.prompt("continue")

    assert _image_blocks(stream.requests[0]) == 42
    await session.dispose()


# ---------------------------------------------------------------------------
# The graduated 413 recovery
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_a_413_recovers_without_the_sticky_image_degrade(tmp_path):
    """The over-reaction guard, and the reason 413 got its own predicate.

    ``_images_rejected`` drops EVERY image for the whole session, forever. For
    a size problem where shedding a few frames restores the session that is
    catastrophically heavy-handed — and its own justification ("not a
    preventable condition on our side") does not apply, because a 413 is
    preventable by sending fewer bytes.
    """
    # A cap below the default budget, so the render seam's shed is not enough
    # on its own and the reactive ladder has to engage.
    stream = RefusesOversizeRequests(cap=12_000_000)
    session = make_session(tmp_path, stream)
    await session.seed_history(_frames(42))

    await session.prompt("first")
    assert stream.refusals == 1, "the fixture did not reproduce the refusal"
    assert not session._images_rejected, "a 413 tripped the sticky image degrade"
    assert session._wire_budget_override is not None, "the budget did not ratchet down"
    assert session._wire_budget_override < 24_000_000

    # The NEXT turn is correct without any re-entry into the failed turn.
    await session.prompt("second")
    assert _request_bytes(stream.requests[-1]) < _request_bytes(stream.requests[0])
    assert _image_blocks(stream.requests[-1]) > 0, "images survived; only the oldest went"
    await session.dispose()


@pytest.mark.asyncio
async def test_the_ratchet_converges_until_the_request_is_accepted(tmp_path):
    """Each refusal is a measurement of the real cap — a proxy in front of the
    API can refuse below the documented limit — so the budget tightens until
    the provider accepts, rather than guessing from a per-provider table."""
    stream = RefusesOversizeRequests(cap=8_000_000)
    session = make_session(tmp_path, stream)
    await session.seed_history(_frames(42))

    for attempt in range(6):
        await session.prompt(f"turn {attempt}")
        if _request_bytes(stream.requests[-1]) <= stream.cap:
            break

    assert _request_bytes(stream.requests[-1]) <= stream.cap, "never converged"
    assert not session._images_rejected
    await session.dispose()


@pytest.mark.asyncio
async def test_a_413_is_classified_with_an_actionable_hint(tmp_path):
    """Defect 4: the model was told ``unknown`` with an empty hint and retried
    the identical request. It is journaled as an incident the model can read."""
    from local_operator.incidents import classify_incident

    rendered = str(ProviderError(413, "Request exceeds the maximum size"))
    incident = classify_incident(rendered)

    assert incident.category == "context-length"
    assert incident.hint, "the model was given nothing actionable"
    assert "retry" in incident.hint.lower()


@pytest.mark.asyncio
async def test_an_ordinary_image_refusal_still_takes_the_sticky_degrade(tmp_path):
    """The size ladder must not swallow the failure mode it sits in front of:
    a genuine per-block refusal is still a poisoned image."""

    class RefusesImages:
        def __init__(self) -> None:
            self.calls = 0

        def __call__(self, request: ChatRequest, signal: AbortSignal | None):
            self.calls += 1
            first = self.calls == 1

            async def gen():
                if first:
                    raise ProviderError(400, "Could not process image")
                yield StreamTextDelta(delta="ok")
                yield StreamEndEvent(stop_reason="endTurn")

            return gen()

    session = make_session(tmp_path, RefusesImages())
    await session.seed_history(_frames(2))

    await session.prompt("go")

    assert session._images_rejected, "the sticky degrade stopped firing for real refusals"
    assert session._wire_budget_override is None, "a block refusal ratcheted the byte budget"
    await session.dispose()


# ---------------------------------------------------------------------------
# The byte-side anti-thrash band (the architect's top risk)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_a_byte_triggered_pass_still_over_budget_schedules_no_continuation(tmp_path):
    """Risk 4, the dead-loop guard.

    ``RECOVERY_BAND`` is defined on TOKENS. A byte-triggered pass leaves the
    token residual far inside that band — 154,690 tokens is 15% of a 1M
    window — so the token side alone would say "headroom created" and queue an
    auto-continue, whose next turn re-fires the byte trigger on a context
    nothing shrank. That is exactly the live dead loop ``RECOVERY_BAND`` was
    added to prevent, reached through the new trigger.
    """
    from local_operator.compaction import api as compaction_api
    from local_operator.session.session import _CompactionPlan

    stream = ScriptedOk()
    session = make_session(
        tmp_path,
        stream,
        # No shed, so the render used by the band check stays over budget.
        compaction_settings=CompactionSettings(wire_bytes_budget=0),
    )
    await session.seed_history(_frames(42))

    settings = CompactionSettings(wire_bytes_budget=0)
    plan = _CompactionPlan(
        compaction_api=compaction_api,
        settings=settings,
        strategy="snapcompact",
        llm_history=[],
        cut=1,
        context_tokens=154_690,
        tokens_before=154_690,
    )

    # The token band passes trivially: 154,690 is well under 0.8 * 600,000.
    threshold = compaction_api.resolve_threshold_tokens(1_000_000, settings)
    assert 154_690 <= compaction_api.RECOVERY_BAND * threshold

    # The byte band does not, because the render is still ~34 MB.
    assert session._cleared_wire_headroom(plan) is False
    await session.dispose()


@pytest.mark.asyncio
async def test_the_byte_band_allows_a_continuation_once_the_payload_is_small(tmp_path):
    """The band withholds only while the pass has genuinely not recovered."""
    from local_operator.compaction import api as compaction_api
    from local_operator.session.session import _CompactionPlan

    session = make_session(tmp_path, ScriptedOk())
    await session.seed_history(_frames(2))

    settings = CompactionSettings()
    plan = _CompactionPlan(
        compaction_api=compaction_api,
        settings=settings,
        strategy="snapcompact",
        llm_history=[],
        cut=1,
        context_tokens=1_000,
        tokens_before=1_000,
    )

    assert session._cleared_wire_headroom(plan) is True
    await session.dispose()


async def asyncio_yield() -> None:
    """Let background notice emissions land before asserting on them."""
    import asyncio

    await asyncio.sleep(0)
    await asyncio.sleep(0)


# ---------------------------------------------------------------------------
# The ladder's terminal rung (agent review round 1 R1/R2, QA round 1 Q1/Q2)
# ---------------------------------------------------------------------------
#
# Both round 1 gates independently reproduced a permanent wedge here, which is
# the exact failure class this whole change exists to delete. The two traps:
#
#   R1 — the handover was gated on ``at_floor AND frames_left == 0``, so at the
#        floor any surviving frame short-circuited it and the ladder returned
#        "handled" forever while changing nothing.
#   R2/Q1 — the terminal rung DELEGATED to ``_degrade_if_image_rejected``,
#        whose ``is_image_rejection`` guard is False for a 413 by construction,
#        so it was structurally unreachable.
#
# The previous tests missed both because their caps sat ABOVE
# ``_WIRE_BUDGET_FLOOR`` and their histories were all frames. These cover the
# cap BELOW the floor and the text-only history specifically.


@pytest.mark.asyncio
async def test_a_cap_below_the_floor_reaches_the_terminal_rung(tmp_path):
    """R1: at the floor the budget cannot move, so the ladder must hand over.

    A proxy capping below ``_WIRE_BUDGET_FLOOR`` is the ratchet docstring's own
    stated reason to exist. Before the fix this ratcheted to 4 MB and then
    returned "handled" on every subsequent turn with nothing changing —
    measured at 15 consecutive 413s.
    """
    from local_operator.session.session import _WIRE_BUDGET_FLOOR

    stream = RefusesOversizeRequests(cap=2_000_000)
    assert stream.cap < _WIRE_BUDGET_FLOOR, "the trap needs a cap below the floor"

    session = make_session(tmp_path, stream)
    await session.seed_history(_frames(42))

    for turn in range(12):
        await session.prompt(f"t{turn}")
        if stream.requests and _request_bytes(stream.requests[-1]) <= stream.cap:
            break

    assert session._images_rejected, "the terminal rung was never reached"
    assert _request_bytes(stream.requests[-1]) <= stream.cap, "never became sendable"
    assert _image_blocks(stream.requests[-1]) == 0
    await session.dispose()


@pytest.mark.asyncio
async def test_a_text_only_oversize_history_reaches_the_terminal_rung(tmp_path):
    """R2/Q2: with no frames to shed, tightening the budget buys nothing.

    The payload never moves while the budget ratchets away beneath it, and the
    user is told "send your message again" — advice that cannot work. The
    ladder must recognise it has no lever and stop claiming success.
    """
    stream = RefusesOversizeRequests(cap=1_000_000)
    session = make_session(tmp_path, stream)
    await session.seed_history([Message.user("T" * 5_000_000), Message.assistant("ack")])

    for turn in range(6):
        await session.prompt(f"t{turn}")

    # Nothing to shed means the FIRST refusal is already terminal: there is no
    # sequence of budget cuts that makes a text payload smaller.
    assert session._images_rejected, "the ladder kept ratchetting a budget it could not use"
    assert session._wire_budget_override is None, "the budget was tightened for no gain"
    await session.dispose()


@pytest.mark.asyncio
async def test_the_terminal_rung_is_reached_without_loosening_is_image_rejection(tmp_path):
    """The invariant, stated as a test: the ladder sets the sticky flag ITSELF.

    Both gates agreed that teaching ``is_image_rejection`` about 413 is the
    WRONG fix — it would give every size refusal the sticky whole-session
    degrade this ladder exists to avoid. So the predicate must still decline
    the very error that just drove the terminal rung.
    """
    from local_operator.providers.failover import is_image_rejection

    stream = RefusesOversizeRequests(cap=1_000_000)
    session = make_session(tmp_path, stream)
    await session.seed_history([Message.user("T" * 5_000_000)])

    await session.prompt("go")

    assert session._images_rejected, "the terminal rung did not fire"
    assert not is_image_rejection(ProviderError(413, "Request exceeds the maximum size"))
    await session.dispose()


@pytest.mark.asyncio
async def test_the_terminal_rung_does_not_repeat_its_notice(tmp_path):
    """Once terminal, later refusals must not re-announce the same degrade."""
    stream = RefusesOversizeRequests(cap=1_000)
    session = make_session(tmp_path, stream)
    await session.seed_history([Message.user("T" * 5_000_000)])

    notices: list[str] = []
    session.subscribe(lambda e: notices.append(e.text) if isinstance(e, NoticeEvent) else None)

    for turn in range(3):
        await session.prompt(f"t{turn}")

    # Matched on the terminal advice rather than a phrase, so the assertion is
    # about the notice firing once and not about its exact wording (which
    # branches on whether the history had frames at all — round 2, R9).
    degrade_notices = [n for n in notices if "/compact" in n]
    assert len(degrade_notices) == 1, f"the degrade announced itself {len(degrade_notices)}x"
    await session.dispose()


# ---------------------------------------------------------------------------
# Override lifetime (agent review round 1, R4)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_a_provider_switch_clears_the_measured_budget(tmp_path):
    """R4a: the cap belonged to the provider that demonstrated it.

    Keeping it pins the session to a departed connection's limit, shedding
    screenshots the new provider would have accepted.
    """
    stream = RefusesOversizeRequests(cap=12_000_000)
    session = make_session(tmp_path, stream)
    await session.seed_history(_frames(42))

    await session.prompt("first")
    assert session._wire_budget_override is not None, "no ratchet to clear"

    session.set_model(ModelSpec(provider="other", model_id="lax", context_window=1_000_000))
    assert session._wire_budget_override is None, "the departed provider's cap survived"
    assert session._wire_bytes_budget() == 24_000_000
    await session.dispose()


@pytest.mark.asyncio
async def test_a_same_model_knob_change_keeps_the_measured_budget(tmp_path):
    """The other half of R4a: an `/effort` keystroke is not a provider change,
    so it must not discard a limit that is still in force."""
    stream = RefusesOversizeRequests(cap=12_000_000)
    session = make_session(tmp_path, stream)
    await session.seed_history(_frames(42))

    await session.prompt("first")
    measured = session._wire_budget_override
    assert measured is not None

    session.set_model(MODEL.model_copy(update={"temperature": 0.5}))
    assert session._wire_budget_override == measured, "a knob change dropped a real limit"
    await session.dispose()


@pytest.mark.asyncio
async def test_raising_the_live_setting_clears_the_measured_budget(tmp_path):
    """R4b: the key is registered LIVE precisely so an operator watching a
    session shed can raise it without restarting. The ``min()`` against the
    ratchet made that a painted lie."""
    stream = RefusesOversizeRequests(cap=12_000_000)
    session = make_session(tmp_path, stream)
    await session.seed_history(_frames(42))

    await session.prompt("first")
    assert session._wire_budget_override is not None

    session._apply_config_change(
        types.SimpleNamespace(
            changed_keys=frozenset({"compaction.wire_bytes_budget"}),
            values={"compaction": {"wire_bytes_budget": 30_000_000}},
        )
    )

    assert session._wire_budget_override is None
    assert session._wire_bytes_budget() == 30_000_000, "the explicit edit was swallowed"
    await session.dispose()


# ---------------------------------------------------------------------------
# The size-driven strip is provider-scoped (agent review round 2, R8/R9)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_a_provider_switch_lifts_a_size_driven_image_strip(tmp_path):
    """R8: the strip was evidence about the DEPARTED provider's cap.

    R4 already established the principle for the budget. The sticky flag is
    set from the same evidence, so it needs the same lifetime — otherwise the
    session stays permanently blind on a provider that would have accepted
    every frame, which is the exact harm R4's comment argues against.
    """
    stream = RefusesOversizeRequests(cap=1_000)
    session = make_session(tmp_path, stream)
    await session.seed_history(_frames(6))

    # The ladder ratchets before it strips, so drive it to the terminal rung
    # rather than assuming one refusal reaches it.
    for turn in range(12):
        await session.prompt(f"t{turn}")
        if session._images_rejected:
            break
    assert session._images_rejected, "the size strip never fired"
    assert session._images_rejected_for_size

    session.set_model(ModelSpec(provider="other", model_id="lax", context_window=1_000_000))

    assert not session._images_rejected, "the departed provider's strip survived"
    assert not session._images_rejected_for_size
    assert session._wire_budget_override is None
    # The next render carries images again, which is the point of lifting it.
    rendered = session._render_history(list(session._context.messages))
    assert any(
        isinstance(block, ImageContent) for message in rendered for block in message.content
    ), "images did not come back for the new provider"
    await session.dispose()


@pytest.mark.asyncio
async def test_a_provider_switch_does_not_lift_a_refusal_driven_strip(tmp_path):
    """The other half of R8, and the more important one: a block the provider
    REFUSED is poisoned on any provider. Only the size-caused strip is
    provider-scoped; lifting the refusal-caused one would re-send the block
    that bricked the session in the first place."""

    class RefusesImages:
        def __init__(self) -> None:
            self.calls = 0

        def __call__(self, request: ChatRequest, signal: AbortSignal | None):
            self.calls += 1
            first = self.calls == 1

            async def gen():
                if first:
                    raise ProviderError(400, "Could not process image")
                yield StreamTextDelta(delta="ok")
                yield StreamEndEvent(stop_reason="endTurn")

            return gen()

    session = make_session(tmp_path, RefusesImages())
    await session.seed_history(_frames(2))

    await session.prompt("go")
    assert session._images_rejected
    assert not session._images_rejected_for_size, "a block refusal was marked as size-caused"

    session.set_model(ModelSpec(provider="other", model_id="lax", context_window=1_000_000))

    assert session._images_rejected, "a poisoned-block strip was lifted by a model switch"
    await session.dispose()


@pytest.mark.asyncio
async def test_a_provider_switch_lifts_an_image_count_strip(tmp_path):
    """An image-COUNT refusal ("Too much media: ... 101 images > 100") poisons
    no block: the request crossed THIS provider's per-request limit. The strip
    still lets the next turn succeed, but it is provider-scoped like the size
    strip, so switching to a provider with a higher limit lifts it (PR #3004
    agent review round 2, R2-m2)."""

    class RefusesCount:
        def __init__(self) -> None:
            self.calls = 0

        def __call__(self, request: ChatRequest, signal: AbortSignal | None):
            self.calls += 1
            first = self.calls == 1

            async def gen():
                if first:
                    raise ProviderError(400, "Too much media: 0 document pages + 101 images > 100")
                yield StreamTextDelta(delta="ok")
                yield StreamEndEvent(stop_reason="endTurn")

            return gen()

    session = make_session(tmp_path, RefusesCount())
    await session.seed_history(_frames(2))

    await session.prompt("go")
    assert session._images_rejected, "the count refusal did not strip images"
    assert session._images_rejected_for_size, "a count refusal was treated as a poisoned block"

    session.set_model(ModelSpec(provider="other", model_id="lax", context_window=1_000_000))

    assert not session._images_rejected, "the departed provider's count strip survived"
    await session.dispose()


@pytest.mark.asyncio
async def test_the_terminal_notice_does_not_claim_screenshots_on_a_text_history(tmp_path):
    """R9: this rung is reached on the FIRST refusal for a text-only history,
    where "dropping screenshots" describes something that never happened."""
    stream = RefusesOversizeRequests(cap=1_000)
    session = make_session(tmp_path, stream)
    await session.seed_history([Message.user("T" * 5_000_000)])

    notices: list[str] = []
    session.subscribe(lambda e: notices.append(e.text) if isinstance(e, NoticeEvent) else None)

    await session.prompt("go")

    assert session._images_rejected
    terminal = [n for n in notices if "/compact" in n]
    assert terminal, "no terminal notice was emitted"
    assert "screenshot" not in terminal[0].lower(), terminal[0]
    assert "images have been removed" not in terminal[0].lower(), terminal[0]
    await session.dispose()


# ---------------------------------------------------------------------------
# A surrogate on disk must not wedge the session (agent review round 3, R10)
# ---------------------------------------------------------------------------

#: Legal in a Python ``str`` and legal JSON, so it round-trips into the
#: transcript and is replayed verbatim on every resume.
LONE_SURROGATE = "bad \ud800 here"


@pytest.mark.asyncio
async def test_a_surrogate_in_history_does_not_kill_the_render(tmp_path):
    """R10: the sizer runs inside ``_render_history``, so raising there takes
    out every wire path including ``/compact`` — the escape hatch.

    Fails on 2b15c340 with UnicodeEncodeError.
    """
    stream = ScriptedOk()
    session = make_session(tmp_path, stream)
    call = Message.assistant("x")
    call.tool_calls = [ToolCall(id="1", name="write", arguments={"t": LONE_SURROGATE})]
    await session.seed_history([Message.user(f"look {LONE_SURROGATE}"), call])

    rendered = session._render_history(list(session._context.messages))

    assert len(rendered) == 2
    await session.prompt("hello")
    assert stream.requests, "the turn never reached the provider"
    await session.dispose()


@pytest.mark.asyncio
async def test_a_surrogate_persisted_to_disk_survives_a_resume(tmp_path):
    """The wedge shape specifically: the codepoint is IN the transcript, so a
    resumed session replays it on every turn forever.

    This is the case that made R10 a blocker rather than a crash — recovery
    from inside was impossible, exactly like the 413 this PR exists to fix.
    """
    directory = tmp_path / "sess"
    first = ScriptedOk()
    session = make_session(tmp_path, first)
    call = Message.assistant("x")
    call.tool_calls = [ToolCall(id="1", name="write", arguments={"t": LONE_SURROGATE})]
    await session.seed_history([Message.user("hi"), call])
    await session.prompt("one")
    await session.dispose()

    # The surrogate really is on disk, unescaped by the JSON round trip.
    assert "ud800" in (directory / "transcript.jsonl").read_text(encoding="utf-8")

    # A cold relaunch from that directory — what `--resume` does.
    second = ScriptedOk()
    resumed = Session(
        model=MODEL,
        stream_fn=second,
        tools=[],
        transcript=Transcript(directory),
        system_blocks_provider=lambda: ["stable"],
    )
    assert resumed._render_history(list(resumed._context.messages))
    await resumed.prompt("after resume")
    assert second.requests, "the resumed session could not send"
    await resumed.dispose()


# ---------------------------------------------------------------------------
# A genuine refusal downgrades the strip's scope (QA round 3, Q6)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_a_refusal_after_a_size_strip_makes_the_strip_permanent(tmp_path):
    """Q6: the size strip is provider-scoped, a refused BLOCK is not.

    When a real refusal arrives while a size strip is already in force, the
    strip stops being provider-scoped — otherwise the next ``/model`` switch
    lifts it and re-admits a block the provider actually refused, which is the
    one thing R8's own comment says must never happen.
    """
    stream = RefusesOversizeRequests(cap=1_000)
    session = make_session(tmp_path, stream)
    await session.seed_history(_frames(6))

    for turn in range(12):
        await session.prompt(f"t{turn}")
        if session._images_rejected:
            break
    assert session._images_rejected_for_size, "the size strip never fired"

    # A genuine image refusal now supersedes it.
    await session._degrade_if_image_rejected(ProviderError(400, "Could not process image"))
    assert session._images_rejected
    assert not session._images_rejected_for_size, "the strip is still marked provider-scoped"

    session.set_model(ModelSpec(provider="other", model_id="lax", context_window=1_000_000))

    assert session._images_rejected, "a refused block was re-admitted by a model switch"
    rendered = session._render_history(list(session._context.messages))
    assert not any(
        isinstance(block, ImageContent) for message in rendered for block in message.content
    )
    await session.dispose()


# ---------------------------------------------------------------------------
# The soft byte trigger on the MID-TURN path (fix/compaction-bytegate-midturn)
# ---------------------------------------------------------------------------


async def _settle_background(session: Session, tries: int = 300) -> None:
    """Let a detached pass finish, the way a real turn's next steps do."""
    for _ in range(tries):
        if not session._compaction_pass_in_flight:
            return
        await asyncio.sleep(0.01)


def _usage_at(context_tokens: int) -> Usage:
    return Usage(input_tokens=context_tokens, output_tokens=10, context_tokens=context_tokens)


@pytest.mark.asyncio
async def test_a_byte_heavy_history_compacts_at_a_mid_turn_boundary(tmp_path):
    """THE trigger gap: the mid-turn gate must see the byte figure.

    ``_on_turn_end`` runs the cheap pre-gate at every continuing tool-loop
    boundary and returns BEFORE ``_plan_compaction`` when it says "no pass
    due". That gate passed ``advisory_ok`` but not ``wire_bytes``, while both
    of the plan gate's own token gates pass it — so a screenshot history over
    the 16 MB soft trigger, and under every TOKEN threshold, was answered "no
    pass due" at each such boundary and the gate that would have compacted on
    size was never reached.

    The history here is deliberately UNDER the 24 MB hard budget: nothing is
    shed at the render seam, so the payload that reaches the gate is the whole
    24 frames and the soft trigger is the only thing that can fire. Both
    discriminators are asserted before the pass, because a history the token
    term could also have caught would pass this test with or without the fix.
    """
    stream = ScriptedOk()
    session = make_session(tmp_path, stream)
    await session.seed_history(_frames(24))

    events: list[object] = []
    session.subscribe(events.append)

    assistant = Message.assistant("mid-run reply")
    assistant.usage = _usage_at(60_000)
    messages = [*session._context.messages, assistant]

    settings = CompactionSettings()
    rendered = session._render_history(messages)
    payload = estimate_wire_bytes(rendered)
    byte_trigger = api.resolve_wire_bytes_trigger(settings)
    token_bound = api.messages_tokens_upper_bound(rendered)
    token_trigger = api.resolve_threshold_tokens(MODEL.context_window, settings)

    assert 0 < byte_trigger < payload < session._wire_bytes_budget(), (
        f"the fixture must sit between the soft trigger ({byte_trigger}) and the hard budget "
        f"({session._wire_bytes_budget()}) so the trigger is the only thing that can fire; "
        f"payload was {payload}"
    )
    assert (
        token_bound < token_trigger
    ), "the token term could fire on its own; the test proves nothing"
    assert (
        sum(isinstance(block, ImageContent) for m in rendered for block in m.content) == 24
    ), "the render seam shed frames; this would be testing the hard budget, not the trigger"

    await session._on_turn_end(messages)
    await _settle_background(session)

    ends = [e for e in events if isinstance(e, CompactionEndEvent)]
    assert ends, "a byte-heavy history reached a mid-turn boundary and never compacted"
    await session.dispose()


@pytest.mark.asyncio
async def test_a_byte_triggered_pass_is_not_credited_to_the_advisor(tmp_path):
    """The sibling site: ``_fires_on_size_alone`` was byte-blind too.

    It answers "would this have compacted with NO advice at all?", and that
    answer is carried onto the plan as ``advisor_hint`` — the receipt then
    names an advisor that did nothing, and ``_settle_advisor`` JUDGES the
    advisor by the pass's reclaim, so a pass the byte trigger caused by itself
    could switch the advisor off for the session. ``advisory_ok=False`` is the
    whole meaning of "alone" and bytes are not advice, so the byte figure has
    to be part of the question.

    Asserted on the plan rather than on a receipt string: ``advisor_hint`` on
    the plan IS what both consumers read, so this is the decision itself and
    not a rendering of it.
    """
    from local_operator.compaction.advisor import CompactionHint
    from local_operator.session.session import _CompactionPlan

    stream = ScriptedOk()
    settings = CompactionSettings(
        strategy="context-full",
        keep_recent_tokens=1_000,
        advisor_enabled=True,
        advisor_floor_tokens=200_000,
        advisor_trigger_tokens=300_000,
        advisor_every_n_turns=5,
    )
    session = make_session(tmp_path, stream, compaction_settings=settings)
    await session.seed_history(_frames(24))

    session._advisor_hint = CompactionHint(
        preserve_from_id=session._context.messages[-1].id,
        preserve_tokens=5000,
        compact_now=True,
        confidence=0.9,
        reason="task boundary reached",
        turn_index=session._generation,
    )
    session._last_usage = _usage_at(60_000)

    plan = await session._plan_compaction(respect_threshold=True)

    assert isinstance(plan, _CompactionPlan), "no pass was planned; the fixture proves nothing"
    assert plan.advisor_hint is None, (
        "a pass the byte trigger caused by itself was carried as an ADVISORY pass: "
        "the receipt blames the advisor and _settle_advisor judges it by this pass"
    )
    await session.dispose()


# ---------------------------------------------------------------------------
# A non-PDF attachment must never wedge the session
# ---------------------------------------------------------------------------

#: Two MP4s (29.6 MB and 4.9 MB) took one real session down: each was charged
#: one token per base64 character, so ``_effective_max_tokens`` refused every
#: request and compaction had nothing it could shed.
MP4_BYTES = 29_600_000


class RefusesWhatTheProviderClientRefuses:
    """A provider whose ONLY check is the client's own local size refusal.

    ``_effective_max_tokens`` is the function every wire client calls before it
    builds a body, and the one that raised ``prompt is too large`` in the
    wedged session; running it on each request reproduces that refusal without
    a network, so this fails on the byte-derived estimate for the right reason.
    """

    def __init__(self) -> None:
        self.requests: list[ChatRequest] = []
        self.refusals = 0

    def __call__(self, request: ChatRequest, signal: AbortSignal | None):
        from local_operator.providers.clients import _effective_max_tokens

        self.requests.append(request)
        refusal: ProviderError | None = None
        try:
            _effective_max_tokens(request)
        except ProviderError as exc:
            refusal = exc
            self.refusals += 1

        async def gen():
            if refusal is not None:
                raise refusal
            yield StreamTextDelta(delta="ok")
            yield StreamEndEvent(stop_reason="endTurn")

        return gen()


def _mp4_document(size: int = MP4_BYTES):
    from local_operator.harness.types import DocumentContent

    return DocumentContent(
        data=base64.b64encode(b"\x00" * size).decode("ascii"),
        mime_type="application/octet-stream",
        filename="demo.mp4",
        bytes=size,
        injection="reference",
    )


@pytest.mark.asyncio
async def test_a_session_with_a_29mb_mp4_attachment_still_gets_a_response(tmp_path):
    """THE regression for the wedged session: attach, then keep talking."""
    model = ModelSpec(provider="test", model_id="m", context_window=200_000, max_output_tokens=8192)
    stream = RefusesWhatTheProviderClientRefuses()
    session = make_session(tmp_path, stream, model=model)

    await session.prompt("what is in this?", documents=[_mp4_document()])
    await session.prompt("and now?")

    assert stream.refusals == 0, "the local size refusal fired on a ~50-token reference"
    assert len(stream.requests) >= 2
    await session.dispose()


@pytest.mark.asyncio
async def test_a_legacy_oversized_block_in_the_transcript_recovers_without_migration(tmp_path):
    """A transcript written while the attachment was over-charged is replayed as
    it is: the estimate is recomputed from the stored block, so the session
    answers on its very next turn."""
    model = ModelSpec(provider="test", model_id="m", context_window=200_000, max_output_tokens=8192)
    stream = RefusesWhatTheProviderClientRefuses()
    session = make_session(tmp_path, stream, model=model)
    await session.seed_history(
        [
            Message(role="user", content=[TextContent(text="old"), _mp4_document()]),
            Message.assistant("I could not read that"),
        ]
    )

    await session.prompt("try again")

    assert stream.refusals == 0
    assert stream.requests, "the prompt never reached the provider"
    await session.dispose()


def _first_message_document(kind: str, window: int):
    from local_operator.harness.types import DocumentContent

    if kind == "mp4":
        return _mp4_document()
    # An ASCII file whose window-blind charge exceeds the window: 2.4 bytes a
    # window token is ~1.2 tokens a window token at the 2-per-token ratio.
    raw = (b"line of log output 0123456789 abcdefghij\n" * 40_000)[: int(window * 2.4)]
    return DocumentContent(
        data=base64.b64encode(raw).decode("ascii"),
        mime_type="text/plain",
        filename="big.log",
        bytes=len(raw),
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("window", [128_000, 200_000])
@pytest.mark.parametrize("kind", ["text", "mp4"])
async def test_an_attachment_in_the_first_message_survives_compaction(tmp_path, kind, window):
    """Pre-existing dead end (also on origin/main): compaction preserves the
    FIRST user turn as text only, under the same message id, so the estimate
    cache kept the attachment's old charge on a few-line message and every later
    request was refused locally while ``Session.prompt`` returned normally.
    Six turns, no filler turn in front of the attachment, none refused."""
    model = ModelSpec(provider="test", model_id="m", context_window=window, max_output_tokens=8192)
    stream = RefusesWhatTheProviderClientRefuses()
    session = make_session(tmp_path, stream, model=model)

    await session.prompt("what is in this?", documents=[_first_message_document(kind, window)])
    for turn in range(1, 6):
        await session.prompt(f"follow-up {turn}")

    assert stream.refusals == 0, f"{stream.refusals} of {len(stream.requests)} requests refused"
    assert len(stream.requests) >= 6
    await session.dispose()


def test_a_rebuilt_message_does_not_inherit_the_original_id_estimate():
    """The mechanism under the test above, without a session: reusing a message
    id for rebuilt text drops the figure cached for the old content."""
    from local_operator.compaction.marker import replayed_user_message
    from local_operator.compaction.tokens import clear_estimate_cache, estimate_tokens

    clear_estimate_cache()
    original = Message(role="user", content=[_first_message_document("mp4", 128_000)])
    original.content.append(TextContent(text="x " * 50_000))
    big = estimate_tokens(original)
    rebuilt = replayed_user_message([TextContent(text="short")], original.id)
    assert rebuilt.id == original.id
    assert estimate_tokens(rebuilt) < big // 100
    clear_estimate_cache()


# ---------------------------------------------------------------------------
# Dense ASCII is a heuristic, not a bound: prove the session RECOVERS
# ---------------------------------------------------------------------------


def _dense_document(kind: str):
    import random

    from local_operator.harness.types import DocumentContent

    size = 2 * 1024 * 1024
    if kind == "base64":
        raw = base64.b64encode(random.Random(3).randbytes(size * 3 // 4))[:size]
    else:
        # A UTF-16 CSV read as UTF-8: a NUL between every ASCII character.
        rows = "id,name,value\n" + "".join(f"{i},item{i},{i * 7 % 1000}\n" for i in range(200_000))
        raw = rows.encode("utf-16le")[:size]
    return DocumentContent(
        data=base64.b64encode(raw).decode("ascii"),
        mime_type="text/plain",
        filename="data.txt",
        bytes=len(raw),
    )


class RefusesByRealTokenCount:
    """A provider that 400s on the REAL o200k token count of the body the real
    chat client builds, not on this repo's estimate, so it catches exactly the
    under-count the estimator cannot see in itself."""

    def __init__(self, window: int) -> None:
        import httpx
        import tiktoken

        from local_operator.providers.clients import OpenAICompatClient

        self.window = window
        self.encoding = tiktoken.get_encoding("o200k_base")
        self.statuses: list[int] = []
        self._client = OpenAICompatClient(
            "https://api.stub.example/v1",
            http_client=httpx.AsyncClient(transport=httpx.MockTransport(self._handle)),
        )

    def _handle(self, request):
        import json

        import httpx

        body = json.loads(request.content)
        text = []
        images = 0
        for message in body["messages"]:
            content = message.get("content")
            parts = content if isinstance(content, list) else [{"type": "text", "text": content}]
            for part in parts:
                if isinstance(part, dict) and part.get("type") == "text":
                    text.append(part.get("text") or "")
                elif isinstance(part, dict):
                    images += 1  # billed flat, never by the base64
        real = (
            len(self.encoding.encode("\n".join(text), disallowed_special=()))
            + 4 * len(body["messages"])
            + 1200 * images
        )
        reply = body.get("max_tokens") or body.get("max_completion_tokens") or 0
        if real + reply > self.window:
            self.statuses.append(400)
            return httpx.Response(
                400,
                json={
                    "error": {
                        "code": "context_length_exceeded",
                        "message": f"maximum context length is {self.window} tokens",
                    }
                },
            )
        self.statuses.append(200)
        chunks = [
            {"id": "c", "choices": [{"delta": {"content": "ok"}, "index": 0}]},
            {"id": "c", "choices": [{"delta": {}, "finish_reason": "stop", "index": 0}]},
            {"choices": [], "usage": {"prompt_tokens": real, "completion_tokens": 1}},
        ]
        sse = "".join("data: " + json.dumps(c) + "\n\n" for c in chunks) + "data: [DONE]\n\n"
        return httpx.Response(200, content=sse, headers={"content-type": "text/event-stream"})

    def __call__(self, request: ChatRequest, signal: AbortSignal | None):
        async def gen():
            async for event in self._client.stream(request, "sk-stub"):
                yield event

        return gen()


@pytest.mark.asyncio
@pytest.mark.parametrize("window", [128_000, 200_000])
@pytest.mark.parametrize("kind", ["base64", "utf16_csv"])
async def test_a_dense_ascii_attachment_is_recovered_from_not_a_dead_end(tmp_path, kind, window):
    """Dense ASCII costs more than the 0.5 token a character it is charged, so
    a provider can refuse a request the estimator admitted. That must be a
    transient: with ~60k tokens of history and a 2 MB dense file, the session
    sends an accepted request within two requests and every turn after it is
    accepted. A refusal on the REAL token count is the oracle."""
    pytest.importorskip("tiktoken")
    import random

    rng = random.Random(11)
    model = ModelSpec(
        provider="openai", model_id="stub", context_window=window, max_output_tokens=8192
    )
    stream = RefusesByRealTokenCount(window)
    session = make_session(tmp_path, stream, model=model)
    for index in range(6):
        words = " ".join(
            rng.choice(["alpha", "beta", "gamma", "omega"]) + str(rng.randrange(999))
            for _ in range(5000)
        )
        await session.prompt(f"history {index} {words}")

    before = len(stream.statuses)
    await session.prompt("what is in this file?", documents=[_dense_document(kind)])
    for turn in range(3):
        await session.prompt(f"follow-up {turn}")

    after = stream.statuses[before:]
    assert 200 in after[:2], f"no accepted request within two: {after}"
    assert after[-1] == 200 and after.count(400) <= 1, after
    await session.dispose()


# ---------------------------------------------------------------------------
# The last rung: an oversized document the estimator under-counted
# ---------------------------------------------------------------------------


class RefusesOverWindow:
    """A provider that refuses on the REAL o200k token count of the rendered
    request plus ``max_tokens``, with the real chat client building the body.

    Not the local estimator: the guard exists for the case where the estimator
    is wrong in itself, so the oracle must be independent of it. Refuses with a
    400 whose wording is a vendor's own ("maximum context length is N"), which
    the client renders as ``invalid request (HTTP 400): ...``.
    """

    def __init__(self, window: int) -> None:
        self.inner = RefusesByRealTokenCount(window)

    @property
    def statuses(self) -> list[int]:
        return self.inner.statuses

    def __call__(self, request: ChatRequest, signal: AbortSignal | None):
        return self.inner(request, signal)


async def _prompt_user_history(session, rng, count: int, tokens: int) -> None:
    """``count`` real USER turns of roughly ``tokens`` each. Real prompts, not
    ``seed_history``: compaction preserves a prompted user turn verbatim (that
    is what it cannot shrink), while seeded history it simply sheds, which hides
    the failure."""
    words = ["alpha", "beta", "gamma", "omega"]
    for index in range(count):
        body = " ".join(rng.choice(words) + str(rng.randrange(999)) for _ in range(tokens // 3))
        await session.prompt(f"history {index} {body}")


def _window_session(tmp_path, window: int, stream):
    model = ModelSpec(
        provider="openai", model_id="stub", context_window=window, max_output_tokens=8192
    )
    return make_session(tmp_path, stream, model=model)


def _document_kinds(session) -> list[str]:
    return [
        type(block).__name__
        for message in session._context.messages
        if isinstance(message, Message)
        for block in message.content
        if type(block).__name__ in {"DocumentContent"}
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("kind", "history_tokens"),
    # The history is sized just past the point where each file overflows 128k
    # on the REAL token count (base64 costs more per character than the CSV
    # but is charged the same, so it needs more history to cross the line).
    [("utf16_csv", 14_000), ("base64", 21_000)],
)
async def test_an_oversized_document_costs_at_most_one_refusal_then_the_session_works(
    tmp_path, kind, history_tokens
):
    """QA round 4: a 2 MB UTF-16-as-UTF-8 CSV at 128k beside user-turn history
    was refused on EVERY turn (25 in a row) because compaction cannot shrink a
    document in the live tail and the estimator under-counts dense ASCII.
    Six follow-ups: at most one refusal, then accepted."""
    pytest.importorskip("tiktoken")
    import random

    stream = RefusesOverWindow(128_000)
    session = _window_session(tmp_path, 128_000, stream)
    await _prompt_user_history(session, random.Random(5), 6, history_tokens)
    before = len(stream.statuses)

    await session.prompt("what is in this file?", documents=[_dense_document(kind)])
    for turn in range(6):
        await session.prompt(f"follow-up {turn}")

    statuses = stream.statuses[before:]
    assert statuses.count(400) <= 1, statuses
    assert statuses[-1] == 200, statuses
    # The guard, not luck, is why: the document is gone from the live context.
    assert _document_kinds(session) == [], "the oversized document was never degraded"
    await session.dispose()


@pytest.mark.asyncio
async def test_the_degrade_is_live_only_and_announced_once(tmp_path):
    """The transcript row keeps the document (``/export``, forks); the live
    context holds its reference line; the user is told exactly once. The
    turn-end persist pass skips a message id the transcript already holds, so
    it cannot write the mutated message back over the stored one."""
    pytest.importorskip("tiktoken")
    import random

    from local_operator.harness.types import NoticeEvent

    stream = RefusesOverWindow(128_000)
    session = _window_session(tmp_path, 128_000, stream)
    notices: list[str] = []
    session.subscribe(
        lambda event: notices.append(str(event.text)) if isinstance(event, NoticeEvent) else None
    )
    await _prompt_user_history(session, random.Random(5), 6, 14_000)

    await session.prompt("what is in this file?", documents=[_dense_document("utf16_csv")])
    for turn in range(4):
        await session.prompt(f"follow-up {turn}")

    assert _document_kinds(session) == [], "the live context still holds the document"
    live = [
        block.text
        for message in session._context.messages
        if isinstance(message, Message)
        for block in message.content
        if isinstance(block, TextContent) and "Document reference: data.txt" in block.text
    ]
    assert live and "dropped to fit the model's context window" in live[0]

    stored = [
        block
        for entry in session._transcript.entries()
        for block in entry.payload.get("content", []) or []
        if isinstance(block, dict)
        and (block.get("type") == "document" or "attachment" in block)
        and "reference" not in str(block.get("text", ""))
    ]
    assert stored, "the transcript lost the document row"
    # The reused "too large" notice does not name the file (the model does,
    # from the reference line); exactly one is emitted for the one degrade.
    from local_operator.i18n.keys import tui_notices as _nt
    from local_operator.i18n.text import tr

    expected = tr("tui.notices")(_nt.too_large_run_compact())
    assert notices.count(expected) == 1, notices
    await session.dispose()


def _text_document(name: str, size: int) -> DocumentContent:
    return DocumentContent(
        data=base64.b64encode(b"x" * size).decode(),
        mime_type="text/plain",
        filename=name,
        bytes=size,
    )


_CONTEXT_ERROR = "invalid request (HTTP 400): maximum context length is 128000; requested 999999"


def _live_documents(session) -> list[str]:
    return [
        b.filename
        for m in session._context.messages
        if isinstance(m, Message)
        for b in m.content
        if isinstance(b, DocumentContent)
    ]


@pytest.mark.asyncio
async def test_two_documents_degrade_largest_first_one_per_refusal(tmp_path):
    session = _window_session(tmp_path, 128_000, ScriptedOk())
    # Both are material (>= window // DOCUMENT_CULPRIT_SHARE = 8,000 tokens).
    await session.seed_history(
        [
            Message(
                role="user",
                content=[_text_document("small.txt", 40_000), _text_document("big.txt", 400_000)],
            ),
            Message.assistant("ok"),
        ]
    )

    assert await session._recover_if_request_too_large(_CONTEXT_ERROR) is True
    assert _live_documents(session) == ["small.txt"], "the larger document must go first"
    assert await session._recover_if_request_too_large(_CONTEXT_ERROR) is True
    assert not _live_documents(session)
    # Nothing left to give: the error surfaces as before.
    assert await session._recover_if_request_too_large(_CONTEXT_ERROR) is False
    await session.dispose()


@pytest.mark.asyncio
async def test_a_small_document_is_not_blamed_for_a_history_overflow(tmp_path):
    """QA Q-R5-1: a 1.2 KB note beside an overflowing history was replaced by
    its reference line while the real cause stayed, so the resend was refused
    again and the notice blamed the attachment."""
    session = _window_session(tmp_path, 128_000, ScriptedOk())
    await session.seed_history(
        [Message(role="user", content=[_text_document("tiny.txt", 1_200)]), Message.assistant("ok")]
    )
    assert await session._recover_if_request_too_large(_CONTEXT_ERROR) is False
    assert _live_documents(session) == ["tiny.txt"]
    await session.dispose()


@pytest.mark.asyncio
async def test_only_the_material_document_is_degraded_beside_a_small_one(tmp_path):
    session = _window_session(tmp_path, 128_000, ScriptedOk())
    await session.seed_history(
        [
            Message(
                role="user",
                content=[_text_document("tiny.txt", 1_200), _text_document("big.txt", 400_000)],
            ),
            Message.assistant("ok"),
        ]
    )
    assert await session._recover_if_request_too_large(_CONTEXT_ERROR) is True
    assert _live_documents(session) == ["tiny.txt"]
    # The small one is never blamed, even once it is all that is left.
    assert await session._recover_if_request_too_large(_CONTEXT_ERROR) is False
    assert _live_documents(session) == ["tiny.txt"]
    await session.dispose()


@pytest.mark.asyncio
async def test_the_culprit_threshold_is_a_sixteenth_of_the_window_inclusive(tmp_path):
    from local_operator.compaction.tokens import _document_token_estimate
    from local_operator.harness.document_limits import DOCUMENT_CULPRIT_SHARE

    window = 128_000
    threshold = window // DOCUMENT_CULPRIT_SHARE
    # Find the smallest size whose charge reaches the threshold rather than
    # restating the text charge formula here.
    size = 1_000
    while _document_token_estimate(_text_document("p.txt", size)) < threshold:
        size += 250
    just_below = size - 250
    assert _document_token_estimate(_text_document("p.txt", just_below)) < threshold

    for name, document_size, expect in (("below", just_below, False), ("at", size, True)):
        session = _window_session(tmp_path / name, window, ScriptedOk())
        await session.seed_history(
            [
                Message(role="user", content=[_text_document(f"{name}.txt", document_size)]),
                Message.assistant("ok"),
            ]
        )
        assert await session._recover_if_request_too_large(_CONTEXT_ERROR) is expect, name
        await session.dispose()


@pytest.mark.asyncio
async def test_the_sum_of_documents_has_its_own_higher_bar(tmp_path):
    """Each file is under the per-document bar (``window // 16``); a set is
    blamed only when it reaches ``window // 4``, one render-cap document's worth.
    Measured, not restated: find the file count whose total crosses the bar."""
    from local_operator.compaction.tokens import _document_token_estimate
    from local_operator.harness.document_limits import (
        DOCUMENT_CULPRIT_CEILING,
        DOCUMENT_CULPRIT_SHARE,
        DOCUMENT_WINDOW_SHARE,
    )

    window = 128_000
    each_bar = min(window // DOCUMENT_CULPRIT_SHARE, DOCUMENT_CULPRIT_CEILING)
    sum_bar = min(window // DOCUMENT_WINDOW_SHARE, DOCUMENT_CULPRIT_CEILING)
    each = _document_token_estimate(_text_document("p.txt", 15_000))
    assert each < each_bar < sum_bar
    at = -(-sum_bar // each)  # fewest files whose total reaches the bar
    assert (at - 1) * each < sum_bar <= at * each

    for name, count, expect in (("below", at - 1, False), ("at", at, True)):
        session = _window_session(tmp_path / name, window, ScriptedOk())
        files: list[Content] = [
            _text_document(f"part{index}.txt", 15_000) for index in range(count)
        ]
        await session.seed_history([Message(role="user", content=files), Message.assistant("ok")])
        assert await session._recover_if_request_too_large(_CONTEXT_ERROR) is expect, name
        assert len(_live_documents(session)) == (count - 1 if expect else count), name
        await session.dispose()


def _off_session(tmp_path, window: int, stream):
    """Compaction OFF: the guard is the only recovery, so a pass that would
    otherwise clear the documents cannot mask whether the guard works."""
    model = ModelSpec(
        provider="openai", model_id="stub", context_window=window, max_output_tokens=8192
    )
    return make_session(
        tmp_path, stream, model=model, compaction_settings=CompactionSettings(strategy="off")
    )


@pytest.mark.asyncio
async def test_a_collection_recovers_through_the_attachment_hint_copy(tmp_path):
    """Reviewer round 7 B1. The request is built from a COPY of each message
    (``<id>~ah``, the attachment-hint view) and the estimate is memoized under
    that id, so invalidating only the live id left the copy charged as the
    documents for ever: 17 x 15,000-char files, compaction off, were refused
    locally on every turn although 8 of them had been degraded. The guard drops
    one document per refused turn; once the copy's estimate follows, the session
    answers."""
    window = 128_000
    stream = RefusesByRealTokenCount(window)
    session = _off_session(tmp_path, window, stream)
    documents = [_text_document(f"part{index}.txt", 15_000) for index in range(17)]
    await session.prompt("what is in these files?", documents=documents)
    for turn in range(12):
        await session.prompt(f"follow-up {turn}")
    assert stream.statuses and stream.statuses[-1] == 200, stream.statuses
    assert len(_live_documents(session)) < 17
    await session.dispose()


@pytest.mark.asyncio
async def test_a_dense_collection_the_estimator_admits_costs_one_refusal(tmp_path):
    """QA Q-R7-1: 13 base64 files (estimate ~98,800, so local admission passes)
    whose REAL token count is over the window were a dead end (5 refusals in 5
    turns, nothing degraded). Compaction is off so only the guard can answer."""
    pytest.importorskip("tiktoken")
    import random

    window = 128_000
    stream = RefusesByRealTokenCount(window)
    session = _off_session(tmp_path, window, stream)
    documents = [
        DocumentContent(
            data=base64.b64encode(
                base64.b64encode(random.Random(index).randbytes(11_250))[:15_000]
            ).decode(),
            mime_type="text/plain",
            filename=f"part{index}.b64",
            bytes=15_000,
        )
        for index in range(13)
    ]
    await session.prompt("what is in these files?", documents=documents)
    for turn in range(6):
        await session.prompt(f"follow-up {turn}")
    # One document per refusal, so the number of refusals is the number of
    # files it takes to get under the window (2 here), not "every turn".
    assert 1 <= stream.statuses.count(400) <= 3, stream.statuses
    assert stream.statuses[-1] == 200, stream.statuses
    assert len(_live_documents(session)) < 13
    await session.dispose()


@pytest.mark.asyncio
async def test_modest_attachments_beside_a_history_overflow_are_left_alone(tmp_path):
    """Reviewer round 7 M1 / QA Q-R7-2: the sum gate stripped small attachments
    one per prompt when the HISTORY was the cause. Forty 1 KB notes total ~20k
    tokens, under ``window // 4``, so the guard declines."""
    window = 128_000
    session = _off_session(tmp_path, window, ScriptedOk())
    notes: list[Content] = [_text_document(f"note{index}.txt", 1_000) for index in range(40)]
    await session.seed_history([Message(role="user", content=notes), Message.assistant("ok")])
    assert await session._recover_if_request_too_large(_CONTEXT_ERROR) is False
    assert len(_live_documents(session)) == 40
    await session.dispose()


@pytest.mark.asyncio
async def test_a_huge_declared_window_does_not_disable_the_guard(tmp_path):
    """A 2M-declared route that enforces ~128k: ``window // 16`` is 125k tokens,
    which would decline a 100k-token document. The ceiling keeps it in play."""
    from local_operator.compaction.tokens import _document_token_estimate
    from local_operator.harness.document_limits import DOCUMENT_CULPRIT_CEILING

    big = _text_document("big.txt", 200_000)
    assert 2_000_000 // 16 > _document_token_estimate(big) >= DOCUMENT_CULPRIT_CEILING
    session = _window_session(tmp_path, 2_000_000, ScriptedOk())
    await session.seed_history([Message(role="user", content=[big]), Message.assistant("ok")])
    assert await session._recover_if_request_too_large(_CONTEXT_ERROR) is True
    assert _live_documents(session) == []
    await session.dispose()


@pytest.mark.asyncio
async def test_an_image_refusal_falls_through_to_documents_once_images_are_rejected(tmp_path):
    """The image handler declines when images are already rejected; a document
    that is the real cause must then still be answered."""
    session = _window_session(tmp_path, 128_000, ScriptedOk())
    await session.seed_history(
        [
            Message(role="user", content=[_text_document("big.txt", 400_000)]),
            Message.assistant("ok"),
        ]
    )
    error = "invalid request (HTTP 400): image exceeds the maximum size of 5 MB"
    assert await session._recover_if_request_too_large(error) is False
    session._images_rejected = True
    assert await session._recover_if_request_too_large(error) is True
    assert _live_documents(session) == []
    await session.dispose()


@pytest.mark.asyncio
async def test_an_image_refusal_is_left_to_the_image_handler(tmp_path):
    """ "Image exceeds the maximum size" matches the context markers too. The
    document guard must decline it so the sticky image degrade runs."""
    session = _window_session(tmp_path, 128_000, ScriptedOk())
    await session.seed_history(
        [
            Message(role="user", content=[_text_document("big.txt", 400_000)]),
            Message.assistant("ok"),
        ]
    )
    error = "invalid request (HTTP 400): image exceeds the maximum size of 5 MB"
    assert await session._recover_if_request_too_large(error) is False
    assert _live_documents(session) == ["big.txt"]
    # ...and the handler the caller then runs does engage.
    await session._degrade_if_image_rejected(error)
    assert session._images_rejected is True
    await session.dispose()


@pytest.mark.asyncio
async def test_a_context_error_with_no_documents_is_not_handled(tmp_path):
    session = make_session(tmp_path, ScriptedOk())
    await session.seed_history([Message.user("hello"), Message.assistant("hi")])
    assert (
        await session._recover_if_request_too_large(
            "invalid request (HTTP 400): maximum context length is 128000; requested 999999"
        )
        is False
    )
    # And an error that is not a context-length refusal never touches documents.
    from local_operator.harness.types import DocumentContent

    await session.seed_history([])
    session._context.messages.append(
        Message(
            role="user",
            content=[
                DocumentContent(
                    data=base64.b64encode(b"x" * 1000).decode(),
                    mime_type="text/plain",
                    filename="keep.txt",
                    bytes=1000,
                )
            ],
        )
    )
    for error in (
        "invalid request (HTTP 400): unsupported parameter temperature",
        "authentication failed (HTTP 401): maximum context length",
        "provider error (HTTP 500): context window",
    ):
        assert await session._recover_if_request_too_large(error) is False, error
    assert _document_kinds(session) == ["DocumentContent"]
    await session.dispose()


def test_a_degraded_message_is_estimated_as_its_reference_line():
    from local_operator.compaction.tokens import estimate_messages_tokens
    from local_operator.harness.types import DocumentContent
    from local_operator.providers.documents import _reference_text

    block = DocumentContent(
        data=base64.b64encode(b"x" * 400_000).decode(),
        mime_type="text/plain",
        filename="big.txt",
        bytes=400_000,
    )
    message = Message(role="user", content=[block])
    before = estimate_messages_tokens([message])
    message.content[0] = TextContent(text=_reference_text(block, reason="dropped"))
    from local_operator.compaction.tokens import invalidate_message_cache

    # Without the invalidation the cache would still answer ``before``.
    assert estimate_messages_tokens([message]) == before
    invalidate_message_cache(message)
    assert estimate_messages_tokens([message]) < 1000 < before


@pytest.mark.asyncio
async def test_a_resumed_session_replays_the_document_and_degrades_it_again(tmp_path):
    """The degrade is live-only (D5), so the transcript still holds the file and
    a resume pays at most one more refusal before the guard fires again."""
    pytest.importorskip("tiktoken")
    import random

    from local_operator.session.transcript import Transcript

    first = RefusesOverWindow(128_000)
    session = _window_session(tmp_path, 128_000, first)
    await _prompt_user_history(session, random.Random(5), 6, 14_000)
    await session.prompt("what is in this file?", documents=[_dense_document("utf16_csv")])
    await session.prompt("follow-up")
    assert _document_kinds(session) == []
    model = session._model
    await session.dispose()

    second = RefusesOverWindow(128_000)
    resumed = Session(
        model=model,
        stream_fn=second,
        tools=[],
        transcript=Transcript(tmp_path / "sess"),
        system_blocks_provider=lambda: ["stable"],
    )
    for turn in range(3):
        await resumed.prompt(f"resumed {turn}")
    assert second.statuses.count(400) <= 1, second.statuses
    assert second.statuses[-1] == 200, second.statuses
    await resumed.dispose()


@pytest.mark.asyncio
async def test_openrouter_404_multimodal_sheds_frames_while_text_only_degrades_document(tmp_path):
    """MINOR-2: Multimodal OpenRouter 404 routing exhaustion (Image + Context Length)
    must tighten the wire budget to shed old frames, whereas pure text+document
    OpenRouter 404 (Context Length without Image Support) must fall through to
    ``_degrade_largest_document_for_context`` without flipping ``_images_rejected``."""
    multimodal_err = str(
        ProviderError(
            404,
            "No endpoints found for anthropic/claude-sonnet-4-6. Every candidate endpoint "
            "was removed during routing: Filter by Image Support removed 1 endpoint; "
            "Filter by Context Length removed 3 endpoints",
        )
    )
    text_only_err = str(
        ProviderError(
            404,
            "No endpoints found for anthropic/claude-sonnet-4-6. Every candidate endpoint "
            "was removed during routing: Filter by Context Length removed all",
        )
    )

    # 1) Multimodal session: wire budget tightens and images stay enabled.
    mm_session = make_session(tmp_path / "mm", ScriptedOk())
    await mm_session.seed_history(_frames(42))
    assert await mm_session._recover_if_request_too_large(multimodal_err) is True
    assert mm_session._wire_budget_override is not None
    assert mm_session._wire_budget_override < 24_000_000
    assert mm_session._images_rejected is False
    await mm_session.dispose()

    # 2) Text-only session with oversized CSV: degrades document, never flips _images_rejected.
    doc_session = _window_session(tmp_path / "doc", 128_000, ScriptedOk())
    await doc_session.seed_history(
        [
            Message(role="user", content=[_text_document("huge.csv", 300_000)]),
            Message.assistant("ok"),
        ]
    )
    assert await doc_session._recover_if_request_too_large(text_only_err) is True
    assert _live_documents(doc_session) == []
    assert doc_session._images_rejected is False
    assert doc_session._wire_budget_override is None
    await doc_session.dispose()


# ---------------------------------------------------------------------------
# Provider-reported 413 byte-limit parsing and direct wire-budget snapping
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("error_text", "expected"),
    [
        # Bytes (plain and thousands-grouped)
        (
            "invalid request (HTTP 413): Request exceeds the maximum size of 8388608 bytes",
            8_388_608,
        ),
        ("HTTP 413: body limit of 8388608 bytes exceeded", 8_388_608),
        ("Request payload exceeds 10485760 bytes", 10_485_760),
        ("Request exceeds maximum size of 8,388,608 bytes.", 8_388_608),
        # Binary units (KiB / MiB / GiB)
        ("invalid request (HTTP 413): Request body exceeds the 8 MiB limit", 8 * 1024 * 1024),
        ("HTTP 413: max body size 16 MiB", 16 * 1024 * 1024),
        ("HTTP 413: limit of 512 KiB", 512 * 1024),
        ("HTTP 413: limit of 64 KiB", 65_536),
        ("HTTP 413: limit of 1024 MiB", 1_073_741_824),
        ("Request entity too large (12 MiB body limit)", 12 * 1024 * 1024),
        # Decimal units (KB / MB)
        ("invalid request (HTTP 413): payload exceeds 10 MB", 10_000_000),
        ("Request entity too large; limit: 4.5 MB", 4_500_000),
        ("max payload size 500 KB", 500_000),
        # Both observed request size and ceiling present -> extracts the ceiling
        ("Request body of 15 MiB exceeds the 8 MiB limit", 8 * 1024 * 1024),
        ("Payload exceeds the 8 MiB limit (received 12 MiB)", 8 * 1024 * 1024),
    ],
)
def test_parse_provider_request_byte_limit_valid(error_text: str, expected: int) -> None:
    from local_operator.session.session import _parse_provider_request_byte_limit

    assert _parse_provider_request_byte_limit(error_text) == expected


@pytest.mark.parametrize(
    "error_text",
    [
        "",
        "invalid request (HTTP 413): Request exceeds the maximum size",
        "Processed 10 MB in 2 seconds",
        "Downloaded 8 MiB from upstream",
        "Uploaded file report.txt is 10 MB",
        "HTTP 413 error id 10485760",
        "invalid request (HTTP 400): context length exceeds 128000 tokens",
        "HTTP 413: limit of 10 MBps",
        "HTTP 413: limit of -8 MiB",
        "HTTP 413: limit of 1.2.3 MB",
        # Outside plausible [64 KiB, 1 GiB] bounds
        "HTTP 413: limit of 0 bytes",
        "HTTP 413: limit of 65535 bytes",
        "HTTP 413: limit of 63 KiB",
        "HTTP 413: limit of 1025 MiB",
        "HTTP 413: limit of 2000 MB",
        "HTTP 413: limit of 2 GiB",
    ],
)
def test_parse_provider_request_byte_limit_rejects_noise_and_absurd_values(error_text: str) -> None:
    from local_operator.session.session import _parse_provider_request_byte_limit

    assert _parse_provider_request_byte_limit(error_text) is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("error_msg", "expected_override"),
    [
        # 8,388,608 bytes -> 90% = 7,549,747 (snaps below 25% ratchet of 18,000,000)
        ("Request exceeds the maximum size of 8388608 bytes", int(8_388_608 * 0.90)),
        # 8 MiB -> 90% = 7,549,747
        ("Request body exceeds the 8 MiB limit", int(8 * 1024 * 1024 * 0.90)),
        # 10 MB -> 90% = 9,000,000
        ("Payload exceeds 10 MB", int(10_000_000 * 0.90)),
        # No limit reported -> standard 25% ratchet from 24,000,000 -> 18,000,000
        ("Request exceeds the maximum size", 18_000_000),
        # Unrelated number without ceiling context -> ignored, falls back to 25% ratchet
        ("Request exceeds the maximum size (trace 10 MB)", 18_000_000),
    ],
)
async def test_recover_if_request_too_large_snaps_to_reported_limit(
    tmp_path, error_msg: str, expected_override: int
) -> None:
    session = make_session(tmp_path, ScriptedOk())
    await session.seed_history(_frames(42))
    notices: list[str] = []
    session.subscribe(lambda e: notices.append(e.text) if isinstance(e, NoticeEvent) else None)

    handled = await session._recover_if_request_too_large(ProviderError(413, error_msg))

    assert handled is True
    assert session._wire_budget_override == expected_override
    assert session._images_rejected is False
    assert len(notices) == 1
    await session.dispose()


@pytest.mark.asyncio
async def test_recover_if_request_too_large_repeat_413_at_snapped_limit_still_ratchets(
    tmp_path,
) -> None:
    """If framing overhead trips a second 413 with the same 8 MiB limit after
    snapping, ``min(ratcheted, snapped)`` ensures strict progress instead of wedging."""
    session = make_session(tmp_path, ScriptedOk())
    await session.seed_history(_frames(42))
    err = ProviderError(413, "Request body exceeds the 8 MiB limit")

    assert await session._recover_if_request_too_large(err) is True
    first = session._wire_budget_override
    assert first is not None
    assert first == int(8 * 1024 * 1024 * 0.90)

    assert await session._recover_if_request_too_large(err) is True
    second = session._wire_budget_override
    assert second is not None
    assert second == int(first * 0.75)
    assert second < first
    assert session._images_rejected is False
    await session.dispose()


@pytest.mark.asyncio
async def test_recover_if_request_too_large_clamps_low_reported_limit_to_floor_then_degrades(
    tmp_path,
) -> None:
    """A provider reporting a limit below ``_WIRE_BUDGET_FLOOR`` snaps to the
    floor on the first refusal and hands over to sticky image degrade on the next."""
    from local_operator.session.session import _WIRE_BUDGET_FLOOR

    session = make_session(tmp_path, ScriptedOk())
    await session.seed_history(_frames(42))
    err = ProviderError(413, "Request body exceeds the 2 MiB limit")

    # First 413 snaps straight down to the floor (instead of taking 7 ratchet turns).
    assert await session._recover_if_request_too_large(err) is True
    assert session._wire_budget_override == _WIRE_BUDGET_FLOOR
    assert session._images_rejected is False

    # Next 413 at the floor triggers the terminal sticky image degrade.
    assert await session._recover_if_request_too_large(err) is True
    assert session._images_rejected is True
    await session.dispose()


@pytest.mark.asyncio
async def test_provider_8mib_413_converges_on_next_turn_in_one_shot(tmp_path) -> None:
    """End-to-end: a provider with an 8 MiB cap announcing ``8388608 bytes``
    recovers on the very next turn with only a single refusal."""
    cap = 8 * 1024 * 1024

    class ExplicitCapStream:
        def __init__(self) -> None:
            self.requests: list[ChatRequest] = []
            self.refusals = 0

        def __call__(self, request: ChatRequest, signal: AbortSignal | None):
            self.requests.append(request)
            too_big = _request_bytes(request) > cap
            if too_big:
                self.refusals += 1

            async def gen():
                if too_big:
                    raise ProviderError(413, f"Request exceeds the maximum size of {cap} bytes")
                yield StreamTextDelta(delta="ok")
                yield StreamEndEvent(stop_reason="endTurn")

            return gen()

    stream = ExplicitCapStream()
    session = make_session(tmp_path, stream)
    await session.seed_history(_frames(42))

    await session.prompt("turn 1")
    assert stream.refusals == 1
    assert session._wire_budget_override == int(cap * 0.90)

    await session.prompt("turn 2")
    assert stream.refusals == 1
    assert _request_bytes(stream.requests[-1]) <= cap
    assert session._images_rejected is False
    await session.dispose()


def test_text_only_render_skips_the_image_and_wire_budget_passes(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A text-only render must not pay the image-only passes or the fit probe.

    The image census is the single gate: when it reports no image block,
    the passes whose only possible subject is images are no-ops and the
    ``_fit_frames_to_budget`` estimate walk cannot change the messages. Make
    each one fail if called, then render an ordinary two-message history.
    """
    import local_operator.session.session as session_mod

    session = make_session(tmp_path, ScriptedOk())
    forbidden = (
        "_without_unresolvable_frames",
        "_rebound_history_images",
        "_fit_frames_to_budget",
    )

    def refused(name):
        def fail(*args, **kwargs):
            raise AssertionError(f"text-only render called {name}")

        return fail

    for name in forbidden:
        monkeypatch.setattr(session_mod, name, refused(name))
    monkeypatch.setattr(
        Session,
        "_elide_duplicate_captured_frames",
        lambda self, messages, **kwargs: refused("_elide_duplicate_captured_frames")(),
    )

    messages: list[AgentMessage] = [Message.user("hello"), Message.assistant("hi")]
    rendered = session._render_history(messages)
    assert [message.text for message in rendered] == ["hello", "hi"]
