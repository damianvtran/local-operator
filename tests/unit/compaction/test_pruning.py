"""Cache-aware pruning: superseded reads, useless blanking, and every guard."""

import math
from typing import Any

from local_operator.compaction.pruning import (
    MIN_PRUNE_TOKENS,
    SESSION_KEEP_RECENT_FRAMES,
    STALE_FLUSH_MAX_FRAMES,
    STALE_FLUSH_WIRE_TRIGGER_SHARE,
    STALE_FRAME_NOTICE,
    SUPERSEDED_NOTICE,
    USELESS_NOTICE,
    apply_capture_elisions,
    capture_elision_entry,
    compute_suffix_tokens,
    partition_captures,
    prune_stale_frames_in_place,
    prune_tool_outputs,
    reclaim_captures_to_wire_budget,
    stale_flush_due,
)
from local_operator.compaction.tokens import estimate_tokens, estimate_wire_bytes
from local_operator.harness.types import (
    CapturedFrame,
    ImageContent,
    Message,
    TextContent,
)

_PAYLOAD_FIELD = "".join(["[redacted]", "_payload"])

NOW = 10_000_000
ACTIVE = NOW  # not idle
IDLE_AGO = 6_000_000  # > 5_400_000 ms idle window


def _read_result(path: str, words: int = 300) -> Message:
    """A tool-role message shaped like the loop converts a read ToolResult."""
    message = Message(role="tool", tool_call_id=f"call-{path}", tool_name="read")
    message.content = Message.user(f"content of {path} " + "data " * words).content
    message.provider_payload = {"details": {"path": path}}
    return message


def _assistant_big(words: int = 30_000) -> Message:
    return Message.assistant("filler " * words)


def test_superseded_read_blanked_with_pairing_intact():
    """A later read of the same path blanks the earlier result in place."""
    old_read = _read_result("/repo/a.py")
    messages = [Message.user("hi"), old_read, Message.user("again"), _read_result("/repo/a.py")]
    out, changed = prune_tool_outputs(messages, NOW, ACTIVE)
    assert changed is True
    assert len(out) == 4  # never deleted
    assert old_read.text == "[Superseded by a newer result for the same resource]"
    assert old_read.text == SUPERSEDED_NOTICE
    assert old_read.provider_payload is not None
    assert old_read.provider_payload["pruned"] is True
    assert old_read.provider_payload["details"]["path"] == "/repo/a.py"  # old details kept
    # The newer read is untouched.
    assert out[3].text.startswith("content of /repo/a.py")
    # Pairing survives.
    assert old_read.tool_call_id == "call-/repo/a.py"


def test_distinct_paths_do_not_supersede():
    messages = [_read_result("/a.py"), Message.user("x"), _read_result("/b.py")]
    _, changed = prune_tool_outputs(messages, NOW, ACTIVE)
    assert changed is False


def test_pathless_results_never_supersede():
    """Two bash outputs with no path are distinct results, not stale copies."""
    first = Message(role="tool", tool_call_id="b1", tool_name="bash")
    first.content = Message.user("out " * 300).content
    second = Message(role="tool", tool_call_id="b2", tool_name="bash")
    second.content = Message.user("more " * 300).content
    _, changed = prune_tool_outputs([first, Message.user("x"), second], NOW, ACTIVE)
    assert changed is False


def test_warm_suffix_guard_blocks_then_idle_flushes():
    """A superseded result with a large suffix sits in the warm cache prefix
    and is skipped — until the idle window proves the cache cold."""
    old_read = _read_result("/repo/a.py")
    messages = [
        old_read,
        _assistant_big(),  # large suffix after the victim
        _read_result("/repo/a.py"),
    ]
    suffix = compute_suffix_tokens(messages)
    assert suffix[0] > 8000  # victim is in the warm prefix

    out, changed = prune_tool_outputs(messages, NOW, ACTIVE)
    assert changed is False
    assert out[0].text.startswith("content of")

    # Same state, idle past the flush window: everything flushes.
    _, changed = prune_tool_outputs(messages, NOW, NOW - IDLE_AGO)
    assert changed is True
    assert messages[0].text == SUPERSEDED_NOTICE


def test_useless_flag_blanked():
    useless = Message(role="tool", tool_call_id="g1", tool_name="grep")
    useless.content = Message.user("nothing matched " * 100).content
    useless.provider_payload = {"useless": True, "details": {"pattern": "foo"}}
    messages = [Message.user("q"), useless, Message.user("next")]
    _, changed = prune_tool_outputs(messages, NOW, ACTIVE)
    assert changed is True
    assert useless.text == USELESS_NOTICE
    assert useless.provider_payload["pruned"] is True
    assert useless.provider_payload["useless"] is True  # prior payload preserved


def test_error_results_never_blanked():
    """is_error wins over both supersede and useless flags."""
    err_superseded = _read_result("/repo/a.py")
    err_superseded.is_error = True
    useless_err = Message(role="tool", tool_call_id="e2", tool_name="bash")
    useless_err.content = Message.user("boom " * 300).content
    useless_err.is_error = True
    useless_err.provider_payload = {"useless": True}
    messages = [
        err_superseded,
        Message.user("retry"),
        _read_result("/repo/a.py"),
        useless_err,
    ]
    _, changed = prune_tool_outputs(messages, NOW, ACTIVE)
    assert changed is False
    assert err_superseded.text.startswith("content of")
    assert useless_err.text.startswith("boom")


def test_min_prune_floor_skips_tiny_results():
    """Blanking below MIN_PRUNE_TOKENS costs more than it saves — skip."""
    tiny = _read_result("/repo/small.py", words=1)  # well under 50 tokens
    assert estimate_tokens(tiny) < MIN_PRUNE_TOKENS
    messages = [tiny, Message.user("reread"), _read_result("/repo/small.py", words=1)]
    _, changed = prune_tool_outputs(messages, NOW, ACTIVE)
    assert changed is False
    assert tiny.text.startswith("content of")


def test_skill_reads_protected():
    """skill:// reads and the skill tool are exempt — a pruned skill loops.

    Fixtures use the REAL read-tool shape: the loop stores
    ``provider_payload = {"details": result.details, ...}``, and builtin read
    reports internal-URL targets under ``details['url']`` (tools/builtin.py).
    Protection must match on BOTH ``path`` and ``url`` for read results, in
    BOTH prune passes (protected tools apply to superseded and useless).
    """
    # Internal-URL read: details['url'], not details['path'].
    skill_read = Message(role="tool", tool_call_id="call-s1", tool_name="read")
    skill_read.content = Message.user("skill content " * 400).content
    skill_read.provider_payload = {"details": {"url": "skill://deploy-guide"}}
    later_skill = Message(role="tool", tool_call_id="call-s1b", tool_name="read")
    later_skill.content = Message.user("skill content " * 400).content
    later_skill.provider_payload = {"details": {"url": "skill://deploy-guide"}}

    skill_tool = Message(role="tool", tool_call_id="s2", tool_name="skill")
    skill_tool.content = Message.user("skill body " * 300).content
    skill_tool.provider_payload = {"details": {"name": "x"}}
    later_skill_tool = Message(role="tool", tool_call_id="s3", tool_name="skill")
    later_skill_tool.content = Message.user("skill body " * 300).content

    # A USELESS-flagged skill read is equally protected (useless pass).
    useless_skill = Message(role="tool", tool_call_id="call-s2", tool_name="read")
    useless_skill.content = Message.user("stale skill " * 300).content
    useless_skill.provider_payload = {"useless": True, "details": {"url": "skill://other"}}

    messages = [
        skill_read,
        Message.user("x"),
        later_skill,
        skill_tool,
        later_skill_tool,
        useless_skill,
    ]
    _, changed = prune_tool_outputs(messages, NOW, ACTIVE)
    assert changed is False
    assert skill_read.text.startswith("skill content")
    assert skill_tool.text.startswith("skill body")
    assert useless_skill.text.startswith("stale skill")


def test_seconds_based_gap_does_not_idle_flush():
    """RC-8 regression: ``now_ms``/``last_activity_ms`` are MILLISECONDS. A
    90-minute gap expressed in seconds is far below the ms idle window, so it
    must NOT flush the warm prefix."""
    old_read = _read_result("/repo/a.py")
    messages = [
        old_read,
        _assistant_big(),  # large suffix: victim sits in the warm prefix
        _read_result("/repo/a.py"),
    ]
    assert compute_suffix_tokens(messages)[0] > 8000
    # 90 minutes in SECONDS = 5400 << idle_flush_ms; must stay gated.
    _, changed = prune_tool_outputs(messages, 1_000_000, 1_000_000 - 5_400)
    assert changed is False
    assert old_read.text.startswith("content of")
    # The SAME gap in milliseconds does flush.
    _, changed = prune_tool_outputs(messages, 1_000_000, 1_000_000 - 5_400_000)
    assert changed is True
    assert old_read.text == SUPERSEDED_NOTICE


def test_already_pruned_not_reprocessed():
    """A second pass is a no-op: changed=False, notice unchanged."""
    messages = [_read_result("/repo/a.py"), Message.user("x"), _read_result("/repo/a.py")]
    _, first = prune_tool_outputs(messages, NOW, ACTIVE)
    assert first is True
    notice = messages[0].text
    _, second = prune_tool_outputs(messages, NOW, ACTIVE)
    assert second is False
    assert messages[0].text == notice


def test_empty_input():
    out, changed = prune_tool_outputs([], NOW, ACTIVE)
    assert out == []
    assert changed is False


def test_suffix_tokens_strictly_after():
    """suffix[i] counts only messages strictly after i (reversed accumulate)."""
    a, b, c = Message.user("one"), Message.user("two two"), Message.user("three three three")
    suffix = compute_suffix_tokens([a, b, c])
    assert suffix[2] == 0
    assert suffix[1] == estimate_tokens(c)
    assert suffix[0] == estimate_tokens(b) + estimate_tokens(c)


def _ranged_read(path: str, range_spec: str, words: int = 120) -> Message:
    """A ranged read result (details carry path + range, like the real tool)."""
    message = Message(role="tool", tool_call_id=f"call-{path}-{range_spec}", tool_name="read")
    message.content = Message.user(f"content of {path}[{range_spec}] " + "data " * words).content
    message.provider_payload = {"details": {"path": path, "range": range_spec}}
    return message


def test_nested_range_read_supersedes_the_covered_earlier_range():
    """A later range that fully covers an earlier range of the same file
    blanks the earlier result — the model's re-read of a span already served."""
    covered = _ranged_read("/repo/a.py", "100-500")
    messages = [covered, _ranged_read("/repo/a.py", "1-800")]
    out, changed = prune_tool_outputs(messages, NOW, ACTIVE)
    assert changed is True
    assert covered.text == SUPERSEDED_NOTICE
    assert out[1].text.startswith("content of /repo/a.py[1-800]")


def test_adjacent_and_partial_overlap_ranges_are_both_kept():
    """Paging ranges (1-500 then 501-900) and partial overlaps (100-400 then
    300-700) carry distinct content — neither must be blanked."""
    a = _ranged_read("/repo/a.py", "1-500")
    b = _ranged_read("/repo/a.py", "501-900")
    out, changed = prune_tool_outputs([a, b], NOW, ACTIVE)
    assert changed is False
    assert a.text.startswith("content of /repo/a.py[1-500]")
    assert b.text.startswith("content of /repo/a.py[501-900]")

    c = _ranged_read("/repo/a.py", "100-400")
    d = _ranged_read("/repo/a.py", "300-700")
    out2, changed2 = prune_tool_outputs([c, d], NOW, ACTIVE)
    assert changed2 is False
    assert c.text.startswith("content of /repo/a.py[100-400]")


def test_identical_ranged_read_is_superseded_like_identical_full():
    """The identical-key supersede still applies to ranged reads."""
    first = _ranged_read("/repo/a.py", "100-500")
    messages = [first, _ranged_read("/repo/a.py", "100-500")]
    out, changed = prune_tool_outputs(messages, NOW, ACTIVE)
    assert changed is True
    assert first.text == SUPERSEDED_NOTICE


def _observer(call_id: str, name: str, details: dict[str, Any], body: str = "x" * 1200) -> Message:
    return Message(
        role="tool",
        tool_call_id=call_id,
        tool_name=name,
        content=[TextContent(text=f"{call_id} {body}")],
        provider_payload={"details": details},
    )


def _text_len(messages: list[Message]) -> int:
    """Total characters of TEXT content, ignoring non-text blocks."""
    return sum(
        len(block.text)
        for message in messages
        for block in (message.content if isinstance(message.content, list) else [])
        if isinstance(block, TextContent)
    )


def _first_text(message: Message) -> str:
    blocks = message.content if isinstance(message.content, list) else []
    return next((b.text for b in blocks if isinstance(b, TextContent)), "")


def test_a_declared_key_supersedes_re_reads_of_one_resource() -> None:
    """A tool may declare that its result is a re-read of one thing.

    ``details['supersede_key']`` names the CONTENT, so a later result carrying
    the same key describes the same resource in a newer state and the older one
    is dead weight. Polling one endpoint is the common case.
    """
    key = "https://api/status\x00rendered"
    messages = [Message.user("poll")] + [
        _observer(f"c{i}", "web_fetch", {"url": "https://api/status", "supersede_key": key})
        for i in range(6)
    ]
    before = _text_len(messages)

    pruned, changed = prune_tool_outputs(messages, now_ms=0, last_activity_ms=0)

    assert changed
    assert _text_len(pruned) < before * 0.35
    # The newest result must survive intact: it alone describes reality.
    assert "x" * 1200 in _first_text(pruned[-1])


def test_path_and_declared_key_namespaces_cannot_collide() -> None:
    """A path that resembles a declaration must remain a different resource."""
    path = _observer("path", "read", {"path": "declared:/etc/passwd"})
    declared = _observer("declared", "read", {"supersede_key": "/etc/passwd:full"})

    before = _text_len([path, declared])
    pruned, changed = prune_tool_outputs([path, declared], now_ms=0, last_activity_ms=0)

    assert changed is False
    assert _text_len(pruned) == before


def test_a_declared_key_never_blanks_a_different_result() -> None:
    """The saving must come from redundancy only, never from real content.

    This is the axis that makes inference unsafe and the opt-in necessary. A
    browser stamps ONE surface handle on every action it performs, so a key
    inferred from that handle collapses an accessibility snapshot, the console
    log, a scroll and a click into a single group -- and a 40-character click
    result then blanks the snapshot and the errors the agent gathered to decide
    what to click. Only results the tool DECLARES to be the same content may be
    grouped, and a differing declaration must keep them apart.
    """
    surface = {"surface_id": "s:1", "url": "https://app/form", "title": "Form"}
    flow = [
        Message.user("fill the form"),
        _observer("snapshot", "browser", dict(surface)),
        _observer("console", "browser", dict(surface)),
        _observer("scrolled", "browser", dict(surface)),
        _observer("clicked", "browser", dict(surface), body="y" * 40),
    ]
    before = _text_len(flow)
    pruned, _changed = prune_tool_outputs(flow, now_ms=0, last_activity_ms=0)
    assert _text_len(pruned) == before, (
        "a browser surface handle is stamped on every action, so it must not "
        "group them; blanking here loses the snapshot the click depended on"
    )

    # Renditions of one URL are different answers and must not blank each other.
    raw = _observer("raw", "web_fetch", {"url": "https://a", "supersede_key": "https://a\x00raw"})
    rendered = _observer(
        "rendered", "web_fetch", {"url": "https://a", "supersede_key": "https://a\x00rendered"}
    )
    mixed = [Message.user("go"), raw, rendered]
    before_mixed = _text_len(mixed)
    pruned_mixed, _ = prune_tool_outputs(mixed, now_ms=0, last_activity_ms=0)
    assert _text_len(pruned_mixed) == before_mixed

    # And results with no declaration at all stay exempt, as before.
    bare = [Message.user("go")] + [_observer(f"b{i}", "bash", {}) for i in range(8)]
    before_bare = _text_len(bare)
    pruned_bare, _ = prune_tool_outputs(bare, now_ms=0, last_activity_ms=0)
    assert _text_len(pruned_bare) == before_bare


# ---------------------------------------------------------------------------
# The session-side stale-frame sweep: retention window, narrowings, guards
# ---------------------------------------------------------------------------


def _frame(path: str, call_id: str | None = None) -> Message:
    """A tool-role message shaped like the loop converts a read image result."""
    message = Message(role="tool", tool_call_id=call_id or f"call-{path}", tool_name="read")
    message.content = [
        TextContent(text=f"Image {path} (640x480 png, 12 KB)"),
        ImageContent(data="aGVsbG8=", mime_type="image/png"),
    ]
    message.provider_payload = {"details": {"path": path, "mime_type": "image/png"}}
    return message


def test_a_stale_frame_is_blanked_and_its_caption_kept():
    """The sweep drops pixels, never the row: caption and pairing survive."""
    oldest, middle, newest = [_frame(f"/shots/{i}.png") for i in range(3)]
    messages = [Message.user("look"), oldest, middle, newest]

    dropped = prune_stale_frames_in_place(messages, now_ms=NOW, last_activity_ms=ACTIVE)

    assert dropped == 1
    assert not any(isinstance(block, ImageContent) for block in oldest.content)
    assert STALE_FRAME_NOTICE in oldest.text
    assert "Image /shots/0.png (640x480 png, 12 KB)" in oldest.text
    assert oldest.provider_payload is not None
    assert oldest.provider_payload["pruned"] is True
    assert oldest.provider_payload["details"]["path"] == "/shots/0.png"
    assert oldest.tool_call_id == "call-/shots/0.png"


def test_keep_newest_frames_survive_the_sweep():
    """The retention window is the module's own rule: newest two frames kept."""
    frames = [_frame(f"/shots/{i}.png") for i in range(5)]
    dropped = prune_stale_frames_in_place(frames, now_ms=NOW, last_activity_ms=ACTIVE)

    assert dropped == 3
    for victim in frames[:3]:
        assert not any(isinstance(block, ImageContent) for block in victim.content)
    for survivor in frames[3:]:
        assert any(isinstance(block, ImageContent) for block in survivor.content)
        assert STALE_FRAME_NOTICE not in survivor.text


def test_the_retention_window_is_the_callers_choice():
    """``keep_recent_frames`` is honored when a caller pins it wider."""
    frames = [_frame(f"/shots/{i}.png") for i in range(4)]
    dropped = prune_stale_frames_in_place(
        frames, now_ms=NOW, last_activity_ms=ACTIVE, keep_recent_frames=3
    )

    assert dropped == 1
    for survivor in frames[1:]:
        assert any(isinstance(block, ImageContent) for block in survivor.content)


def test_warm_suffix_defers_frames_until_idle():
    """A stale frame inside the warm cache prefix waits for the idle flush."""
    oldest, middle, newest = [_frame(f"/shots/{i}.png") for i in range(3)]
    messages = [oldest, _assistant_big(), middle, newest]
    suffix = compute_suffix_tokens(messages)
    assert suffix[0] > 8000  # the victim sits in the warm prefix

    dropped = prune_stale_frames_in_place(messages, now_ms=NOW, last_activity_ms=ACTIVE)
    assert dropped == 0
    assert any(isinstance(block, ImageContent) for block in oldest.content)

    # Same state, idle past the flush window: the cache is provably cold and
    # everything flushes.
    dropped = prune_stale_frames_in_place(messages, now_ms=NOW, last_activity_ms=NOW - IDLE_AGO)
    assert dropped == 1
    assert not any(isinstance(block, ImageContent) for block in oldest.content)


def test_a_sent_frame_waits_for_idle_even_behind_a_small_suffix():
    """The sent-prefix guard is structural, not a token budget.

    The old guard let a frame through whenever fewer than 8,000 estimated
    tokens followed it. In a screenshot loop that is every boundary: the frame
    blanked was the one the PREVIOUS request carried, and the provider then
    lost every cache entry written since (measured: 27,967-token head reads
    with 165k+ token re-writes on consecutive calls 5-8 s apart). A frame the
    provider has already been sent therefore waits for the idle flush, however
    little follows it.
    """
    oldest, middle = [_frame(f"/shots/{i}.png") for i in range(2)]
    newest = _frame("/shots/2.png")
    messages = [
        Message.user("look"),
        oldest,
        Message.assistant("next"),
        middle,
        Message.assistant("again"),
        newest,
    ]
    assert compute_suffix_tokens(messages)[1] < 8000  # the old guard let this through

    dropped = prune_stale_frames_in_place(messages, now_ms=NOW, last_activity_ms=ACTIVE)
    assert dropped == 0
    assert any(isinstance(block, ImageContent) for block in oldest.content)

    dropped = prune_stale_frames_in_place(messages, now_ms=NOW, last_activity_ms=NOW - IDLE_AGO)
    assert dropped == 1
    assert not any(isinstance(block, ImageContent) for block in oldest.content)


def test_unsent_tail_still_prunes_while_warm():
    """Candidates after the newest assistant message were never sent, so no
    cache entry covers them and the sweep blanks them at any time."""
    first, second, third = [_frame(f"/shots/{i}.png") for i in range(3)]
    messages = [Message.user("look"), Message.assistant("reading all three"), first, second, third]

    dropped = prune_stale_frames_in_place(messages, now_ms=NOW, last_activity_ms=ACTIVE)
    assert dropped == 1
    assert not any(isinstance(block, ImageContent) for block in first.content)


def test_a_sent_superseded_read_waits_for_idle_even_behind_a_small_suffix():
    """Same structural guard for the superseded pass: a re-read of a file blanks
    the earlier read only once the cache is cold, unless the victim outweighs
    its suffix (the oversized exception, covered separately)."""
    old_read = _read_result("/repo/a.py")
    messages = [
        Message.user("hi"),
        old_read,
        Message.assistant("again"),
        _read_result("/repo/a.py"),
    ]
    assert compute_suffix_tokens(messages)[1] < 8000

    _, changed = prune_tool_outputs(messages, NOW, ACTIVE)
    assert changed is False
    _, changed = prune_tool_outputs(messages, NOW, NOW - IDLE_AGO)
    assert changed is True
    assert old_read.text == SUPERSEDED_NOTICE


def test_image_count_ceiling_on_a_200k_window_model():
    """A 200k-window Anthropic model refuses more than 100 images per request
    (live: ``Too much media: ... 101 images > 100``, PR #3004 QA C2c). The
    batch flush fires at min(limit - margin, STALE_FLUSH_MAX_REQUEST_IMAGES)
    images, even when the stale-frame count ceiling has not been reached,
    because the images are mostly unflushable user pastes."""
    from local_operator.compaction.pruning import (
        PROVIDER_IMAGE_LIMIT_MARGIN,
        STALE_FLUSH_MAX_REQUEST_IMAGES,
        provider_image_limit,
    )

    ceiling = min(
        provider_image_limit(200_000) - PROVIDER_IMAGE_LIMIT_MARGIN,
        STALE_FLUSH_MAX_REQUEST_IMAGES,
    )
    assert provider_image_limit(200_000) == 100
    assert provider_image_limit(None) == 100  # unknown window: the safe, small limit
    assert ceiling <= 90  # always under the 100-image refusal

    def request(total_images: int) -> list[Message]:
        frames = [_frame(f"/shots/{i}.png") for i in range(3)]  # 1 stale, 2 retained
        pastes = [
            Message.user("ref", images=[ImageContent(data="aGVsbG8=", mime_type="image/png")])
            for _ in range(total_images - len(frames))
        ]
        return pastes + frames

    assert stale_flush_due(request(ceiling - 1), context_window=200_000) is False
    assert stale_flush_due(request(ceiling), context_window=200_000) is True


def test_image_ceiling_does_not_fire_with_nothing_to_flush():
    """Only images a flush can free make the flush due."""
    pastes = [
        Message.user("ref", images=[ImageContent(data="aGVsbG8=", mime_type="image/png")])
        for _ in range(60)
    ]
    assert stale_flush_due(pastes + [_frame("/shots/0.png")], context_window=200_000) is False


def test_stale_frame_count_ceiling():
    assert STALE_FLUSH_MAX_FRAMES == 24
    # (STALE_FLUSH_MAX_FRAMES - 1) stale + retained window stays below the ceiling.
    below_count = STALE_FLUSH_MAX_FRAMES - 1 + SESSION_KEEP_RECENT_FRAMES
    frames = [_frame(f"/shots/{i}.png") for i in range(below_count)]
    assert stale_flush_due(frames, context_window=1_000_000) is False
    # One more stale frame reaches STALE_FLUSH_MAX_FRAMES and triggers the batch flush.
    frames.append(_frame(f"/shots/{below_count}.png"))
    assert stale_flush_due(frames, context_window=1_000_000) is True


def test_stale_wire_bytes_ceiling():
    """A few huge stale frames flush before the wire trigger would summarize."""
    assert STALE_FLUSH_WIRE_TRIGGER_SHARE == 0.65

    big = [_frame(f"/shots/{i}.png") for i in range(4)]
    for message in big:
        message.content[1] = ImageContent(data="A" * 1_000_000, mime_type="image/png")
    # 2 stale frames (~2 MB): derive exact boundary triggers from STALE_FLUSH_WIRE_TRIGGER_SHARE.
    stale_bytes = estimate_wire_bytes(big[:2])
    trigger_at_boundary = math.floor(stale_bytes / STALE_FLUSH_WIRE_TRIGGER_SHARE)
    trigger_above_boundary = math.ceil(stale_bytes / STALE_FLUSH_WIRE_TRIGGER_SHARE) + 2
    assert (
        stale_flush_due(big, context_window=1_000_000, wire_bytes_trigger=trigger_at_boundary)
        is True
    )
    assert (
        stale_flush_due(big, context_window=1_000_000, wire_bytes_trigger=trigger_above_boundary)
        is False
    )
    assert stale_flush_due(big, context_window=1_000_000, wire_bytes_trigger=16_000_000) is False

    # On a 16 MB wire trigger (65% = 10.4 MB), 4 stale ~1 MB frames stay below
    # the share (no premature flush); 5 stale ~2 MB frames (~10 MB) still stay
    # below, and 6 stale ~2 MB frames (~12 MB) cross it before hitting STALE_FLUSH_MAX_FRAMES.
    four_stale_1mb = [_frame(f"/shots/m1-{i}.png") for i in range(6)]
    for message in four_stale_1mb:
        message.content[1] = ImageContent(data="A" * 1_000_000, mime_type="image/png")
    assert (
        stale_flush_due(four_stale_1mb, context_window=1_000_000, wire_bytes_trigger=16_000_000)
        is False
    )

    seven_frames_2mb = [_frame(f"/shots/m2-{i}.png") for i in range(7)]  # 5 stale (~10 MB)
    for message in seven_frames_2mb:
        message.content[1] = ImageContent(data="A" * 2_000_000, mime_type="image/png")
    assert (
        stale_flush_due(seven_frames_2mb, context_window=1_000_000, wire_bytes_trigger=16_000_000)
        is False
    )
    extra = _frame("/shots/m2-7.png")
    extra.content[1] = ImageContent(data="A" * 2_000_000, mime_type="image/png")
    seven_frames_2mb.append(extra)  # 6 stale (~12 MB >= 10.4 MB)
    assert (
        stale_flush_due(seven_frames_2mb, context_window=1_000_000, wire_bytes_trigger=16_000_000)
        is True
    )


def test_flush_lifts_the_sent_prefix_guard_for_both_sweeps():
    oldest, middle, newest = [_frame(f"/shots/{i}.png") for i in range(3)]
    messages = [
        Message.user("look"),
        oldest,
        Message.assistant("n"),
        middle,
        Message.assistant("m"),
        newest,
    ]
    assert prune_stale_frames_in_place(messages, now_ms=NOW, last_activity_ms=ACTIVE) == 0
    assert (
        prune_stale_frames_in_place(messages, now_ms=NOW, last_activity_ms=ACTIVE, flush=True) == 1
    )
    old_read = _read_result("/repo/a.py")
    reads = [Message.user("hi"), old_read, Message.assistant("again"), _read_result("/repo/a.py")]
    assert prune_tool_outputs(reads, NOW, ACTIVE)[1] is False
    assert prune_tool_outputs(reads, NOW, ACTIVE, flush=True)[1] is True


def test_user_frames_are_never_swept():
    """A paste is not a view of a surface the session drove.

    Never a candidate, even when it sits outside the newest window — and it
    still consumes a slot, exactly as it does in the module's own walk, so a
    newer paste shifts the window the way the module defines it.
    """
    read_a, read_b = [_frame(f"/shots/{i}.png") for i in range(2)]
    paste = Message.user("see this", images=[ImageContent(data="aGVsbG8=", mime_type="image/png")])

    # Newest frame is the user paste: one read falls out of the window and
    # folds; the paste and the other read survive.
    dropped = prune_stale_frames_in_place(
        [read_a, read_b, paste], now_ms=NOW, last_activity_ms=ACTIVE
    )
    assert dropped == 1
    assert not any(isinstance(block, ImageContent) for block in read_a.content)
    assert any(isinstance(block, ImageContent) for block in read_b.content)
    assert any(isinstance(block, ImageContent) for block in paste.content)

    # An OLDER paste is a victim by the retention rule, skipped by the role
    # filter: its pixels stay.
    older_paste = Message.user(
        "older", images=[ImageContent(data="aGVsbG8=", mime_type="image/png")]
    )
    read_c, read_d = [_frame(f"/other/{i}.png") for i in range(2)]
    dropped = prune_stale_frames_in_place(
        [older_paste, read_c, read_d], now_ms=NOW, last_activity_ms=ACTIVE
    )
    assert dropped == 0
    assert any(isinstance(block, ImageContent) for block in older_paste.content)
    assert any(isinstance(block, ImageContent) for block in read_c.content)


def test_error_frames_are_never_swept():
    """Errors are signal: the sweep takes the same never-errors guard
    ``prune_tool_outputs`` takes."""
    failed = _frame("/shots/failed.png")
    failed.is_error = True
    messages = [failed, _frame("/shots/1.png"), _frame("/shots/2.png")]

    dropped = prune_stale_frames_in_place(messages, now_ms=NOW, last_activity_ms=ACTIVE)

    assert dropped == 0
    assert any(isinstance(block, ImageContent) for block in failed.content)


def test_oversized_superseded_victim_blanks_despite_warm_suffix():
    """Fix C: a victim bigger than the warm suffix it invalidates is blanked.

    The warm-suffix guard defers small victims because re-writing the suffix
    costs more than they save. A victim larger than that suffix inverts the
    arithmetic — it would be re-billed on every request until compaction,
    while the suffix is re-written only once.
    """
    big = _read_result("/repo/big.py", words=30000)
    messages = [big, _assistant_big(words=10000), _read_result("/repo/big.py")]
    suffix = compute_suffix_tokens(messages)
    victim_tokens = estimate_tokens(big)
    assert suffix[0] > 8000
    assert victim_tokens > suffix[0], f"victim {victim_tokens} must exceed suffix {suffix[0]}"

    _, changed = prune_tool_outputs(messages, NOW, ACTIVE)
    assert changed is True
    assert big.text == SUPERSEDED_NOTICE


def test_oversized_victim_smaller_than_suffix_stays_despite_exceeding_floor():
    """R1 discriminating case: victim >= floor but victim < suffix must stay.

    This is the band the fixed-threshold rule got wrong: a 9k-token victim
    behind a 20k-token warm suffix was blanked even though the re-write it
    forces costs more than the victim saves on the next request. The two
    rules (fixed floor vs victim-vs-suffix) disagree ONLY here, so this is
    the test that distinguishes them. Word counts are tuned so the measured
    estimates land in the band; the asserts pin the band itself so a
    tokenizer change that moves the fixture out of it fails loudly instead
    of silently testing the wrong rule.
    """
    victim = _read_result("/repo/big.py", words=9000)
    messages = [victim, _assistant_big(words=20000), _read_result("/repo/big.py")]
    suffix = compute_suffix_tokens(messages)
    victim_tokens = estimate_tokens(victim)
    assert victim_tokens >= 8000, f"victim {victim_tokens} below the floor band"
    assert suffix[0] > victim_tokens, f"suffix {suffix[0]} must exceed victim {victim_tokens}"
    assert suffix[0] > 8000

    _, changed = prune_tool_outputs(messages, NOW, ACTIVE)
    assert changed is False
    assert victim.text.startswith("content of")


def test_oversized_useless_victim_stays_inside_warm_suffix():
    """R2: the oversized exception is supersede-only.

    A useless-flagged result is worthless once consumed by definition, so
    blanking it inside the warm suffix buys no re-billing repayment the way
    a superseded victim does. Even a useless victim larger than its suffix
    keeps the plain warm-suffix guard (it still blanks once idle, like every
    other candidate — that path is covered by the idle-flush tests).
    """
    useless = Message(role="tool", tool_call_id="g-big", tool_name="grep")
    useless.content = Message.user("nothing matched " * 8000).content
    useless.provider_payload = {"useless": True, "details": {"pattern": "foo"}}
    messages = [useless, _assistant_big(words=10000)]
    suffix = compute_suffix_tokens(messages)
    victim_tokens = estimate_tokens(useless)
    assert victim_tokens >= 8000
    assert suffix[0] > 8000
    assert victim_tokens > suffix[0], (
        f"useless victim {victim_tokens} must outweigh suffix {suffix[0]} — "
        "otherwise this does not prove the exception is supersede-only"
    )

    _, changed = prune_tool_outputs(messages, NOW, ACTIVE)
    assert changed is False
    assert useless.text.startswith("nothing matched")


def test_guide_reads_protected():
    """guide:// reads share the skill exemption (R4/R5-review).

    A filesystem guide read now carries ``details['url'] = guide://...``
    (Fix A); before the exemption was extended it stayed supersede-prunable
    under ``details['path']`` and a superseded shaped guide blanked into the
    re-read loop the skill exemption exists to prevent.
    """
    guide_read = Message(role="tool", tool_call_id="call-g1", tool_name="read")
    guide_read.content = Message.user("guide content " * 400).content
    guide_read.provider_payload = {
        "details": {"path": "/guides/browser/GUIDE.md", "url": "guide://browser"}
    }
    later_guide = Message(role="tool", tool_call_id="call-g1b", tool_name="read")
    later_guide.content = Message.user("guide content " * 400).content
    later_guide.provider_payload = {
        "details": {"path": "/guides/browser/GUIDE.md", "url": "guide://browser"}
    }
    messages = [guide_read, Message.user("x"), later_guide]
    _, changed = prune_tool_outputs(messages, NOW, ACTIVE)
    assert changed is False
    assert guide_read.text.startswith("guide content")


def _capture(*, stream: str, revision: str, scope: str) -> ImageContent:
    """One image carrying harness-stamped capture provenance."""
    return ImageContent(
        data="aGVsbG8=",
        mime_type="image/png",
        captured_frame=CapturedFrame(stream_id=stream, revision_id=revision, producer_scope=scope),
    )


def test_partition_reclaims_only_superseded_captures_and_keeps_the_latest():
    """Oldest-first, per stream: the newest capture of every stream stays."""
    messages = [
        Message.user("go", images=[_capture(stream="screen", revision="1", scope="mcp:s:a")]),
        Message.assistant("step"),
        Message.user("see", images=[_capture(stream="screen", revision="2", scope="mcp:s:a")]),
        Message.user("doc", images=[ImageContent(data="aGVsbG8=", mime_type="image/png")]),
        Message.user("poll", images=[_capture(stream="camera", revision="9", scope="mcp:s:a")]),
        Message.user("again", images=[_capture(stream="screen", revision="3", scope="mcp:s:a")]),
    ]

    partition = partition_captures(messages)

    # ``Message.user`` orders text then images, so each image sits at index 1.
    assert [(e.message_index, e.content_index) for e in partition.reclaimable] == [(0, 1), (2, 1)]
    assert [e.revision_id for e in partition.reclaimable] == ["1", "2"]
    assert all(e.producer_scope == "mcp:s:a" for e in partition.reclaimable)
    protected = set(partition.protected)
    # The latest screen capture, the camera capture and the unannotated image stay.
    assert {(3, 1), (4, 1), (5, 1)} <= protected
    assert (0, 1) not in protected and (2, 1) not in protected


def test_partition_scopes_supersession_per_producer():
    """Another producer's newer claim never supersedes this producer's captures.

    Identical stream/revision strings across scopes are deliberately used: the
    identity that matters is the scope the harness stamped, not the strings.
    """
    messages = [
        Message.user("a", images=[_capture(stream="screen", revision="1", scope="mcp:s:a")]),
        Message.user("b", images=[_capture(stream="screen", revision="1", scope="mcp:s:b")]),
        Message.user("a2", images=[_capture(stream="screen", revision="2", scope="mcp:s:a")]),
    ]

    partition = partition_captures(messages)

    assert [(e.message_index, e.producer_scope) for e in partition.reclaimable] == [(0, "mcp:s:a")]
    assert (1, 1) in set(partition.protected)  # B's own capture is B's latest


def test_partition_orders_by_arrival_not_revision_values():
    """Canonical arrival decides "latest"; revision strings are opaque."""
    messages = [
        Message.user("x", images=[_capture(stream="screen", revision="9", scope="mcp:s:a")]),
        Message.user("y", images=[_capture(stream="screen", revision="1", scope="mcp:s:a")]),
    ]

    partition = partition_captures(messages)

    assert [e.revision_id for e in partition.reclaimable] == ["9"]
    assert (1, 1) in set(partition.protected)


def test_partition_handles_several_blocks_in_one_message():
    """Two captures in one message: the older block is the reclaimable one."""
    messages = [
        Message.user(
            "pair",
            images=[
                _capture(stream="s", revision="1", scope="p"),
                _capture(stream="s", revision="2", scope="p"),
            ],
        )
    ]

    partition = partition_captures(messages)

    assert [(e.content_index, e.revision_id) for e in partition.reclaimable] == [(1, "1")]
    assert (0, 2) in set(partition.protected)


def test_partition_is_pure_and_deterministic():
    """Same source, same plan, no mutation: replay must reproduce the projection."""
    messages = [
        Message.user("go", images=[_capture(stream="screen", revision="1", scope="mcp:s:a")]),
        Message.user("again", images=[_capture(stream="screen", revision="2", scope="mcp:s:a")]),
    ]
    before = [message.model_dump() for message in messages]

    first = partition_captures(messages)
    second = partition_captures(messages)

    assert first == second
    assert [message.model_dump() for message in messages] == before


def _big_capture(*, stream: str, revision: str, scope: str) -> ImageContent:
    """A capture whose payload dominates the wire estimate."""
    return ImageContent(
        data="aGVsbG8=" * 30000,
        mime_type="image/png",
        captured_frame=CapturedFrame(stream_id=stream, revision_id=revision, producer_scope=scope),
    )


def test_reclaim_elides_superseded_captures_until_under_budget():
    """One superseded capture is enough: elide it, stop, leave the rest alone."""
    messages = [
        Message.user("go", images=[_big_capture(stream="screen", revision="1", scope="mcp:s:a")]),
        Message.user(
            "again", images=[_big_capture(stream="screen", revision="2", scope="mcp:s:a")]
        ),
    ]
    full = estimate_wire_bytes(messages)
    # Mirror exactly what one elision produces, measured by the SAME ruler, so
    # the budget sits strictly between "before" and "after".
    elided_once = [
        messages[0].model_copy(update={"content": [messages[0].content[0]]}),
        messages[1],
    ]
    after_one = estimate_wire_bytes(elided_once)
    assert after_one < full, "the capture payload must dominate the estimate"
    budget = (after_one + full) // 2

    out, elided = reclaim_captures_to_wire_budget(messages, budget=budget)

    assert len(elided) == 1
    assert (elided[0].stream_id, elided[0].revision_id) == ("screen", "1")
    assert estimate_wire_bytes(out) <= budget
    assert [type(block).__name__ for block in out[0].content] == ["TextContent"]
    assert out[1] is messages[1], "untouched messages keep sharing their objects"
    assert len(messages[0].content) == 2, "the SOURCE is never mutated"


def test_reclaim_below_budget_is_byte_identical_and_free():
    messages = [
        Message.user("go", images=[_big_capture(stream="screen", revision="1", scope="mcp:s:a")]),
        Message.user(
            "again", images=[_big_capture(stream="screen", revision="2", scope="mcp:s:a")]
        ),
    ]
    full = estimate_wire_bytes(messages)

    out, elided = reclaim_captures_to_wire_budget(messages, budget=full + 1)

    assert elided == ()
    assert out[0] is messages[0] and out[1] is messages[1]


def test_reclaim_refuses_when_only_protected_images_remain():
    """A single latest capture and an unannotated image are untouchable."""
    messages = [
        Message.user("only", images=[_big_capture(stream="screen", revision="1", scope="mcp:s:a")]),
        Message.user("doc", images=[ImageContent(data="aGVsbG8=" * 30000, mime_type="image/png")]),
    ]

    out, elided = reclaim_captures_to_wire_budget(messages, budget=1)

    assert elided == ()
    assert estimate_wire_bytes(out) == estimate_wire_bytes(messages)
    assert out[0] is messages[0] and out[1] is messages[1]


def test_reclaim_never_empties_a_message():
    """A superseded capture that is its message's ONLY block is skipped.

    An empty content list breaks wire and transcript invariants, so the
    function refuses deterministically and the caller records no-relief
    rather than receiving a message nothing can carry.
    """
    only = Message(role="user")
    only.content = [_big_capture(stream="screen", revision="1", scope="mcp:s:a")]
    latest = Message.user(
        "x", images=[_big_capture(stream="screen", revision="2", scope="mcp:s:a")]
    )
    messages = [only, latest]

    out, elided = reclaim_captures_to_wire_budget(messages, budget=1)

    assert elided == ()
    assert len(out[0].content) == 1
    assert out[0] is only


def test_reclaim_is_deterministic_and_pure():
    messages = [
        Message.user("go", images=[_big_capture(stream="screen", revision="1", scope="mcp:s:a")]),
        Message.user("mid", images=[_big_capture(stream="screen", revision="2", scope="mcp:s:a")]),
        Message.user("now", images=[_big_capture(stream="screen", revision="3", scope="mcp:s:a")]),
    ]
    before = [message.model_dump() for message in messages]

    first, first_elided = reclaim_captures_to_wire_budget(messages, budget=1)
    second, second_elided = reclaim_captures_to_wire_budget(messages, budget=1)

    assert len(first_elided) == len(second_elided) == 2  # superseded pair; latest stays
    assert [capture.revision_id for capture in first_elided] == ["1", "2"]
    assert first == second
    assert [message.model_dump() for message in messages] == before


def test_apply_capture_elisions_reproduces_the_byte_rung_projection():
    """The recorded addresses replay to the live projection: same source, same plan."""
    messages = [
        Message.user("go", images=[_big_capture(stream="screen", revision="1", scope="mcp:s:a")]),
        Message.user("mid", images=[_big_capture(stream="screen", revision="2", scope="mcp:s:a")]),
        Message.user("now", images=[_big_capture(stream="screen", revision="3", scope="mcp:s:a")]),
    ]
    rung, elided = reclaim_captures_to_wire_budget(messages, budget=1)
    assert [capture.revision_id for capture in elided] == ["1", "2"]
    entries = tuple(capture_elision_entry(messages, capture) for capture in elided)

    replayed, applied_back = apply_capture_elisions(messages, identities=entries)

    assert replayed == rung
    assert [capture.revision_id for capture in applied_back] == ["1", "2"]


def test_apply_capture_elisions_never_empties_a_message() -> None:
    """A recorded address whose block is its message's ONLY block is skipped,
    not turned into an empty content list (the same guard the live rung has)."""
    only = Message(role="user")
    only.content = [_big_capture(stream="screen", revision="1", scope="mcp:s:a")]
    latest = Message.user(
        "x", images=[_big_capture(stream="screen", revision="2", scope="mcp:s:a")]
    )
    messages = [only, latest]

    out, elided = apply_capture_elisions(messages, identities=[("mcp:s:a", "screen", "1", 0)])

    assert elided == ()
    assert len(out[0].content) == 1
    assert out[0] is only


def test_apply_capture_elisions_empty_or_unmatched_and_purity() -> None:
    messages = [
        Message.user("go", images=[_big_capture(stream="screen", revision="1", scope="mcp:s:a")]),
        Message.user("mid", images=[_big_capture(stream="screen", revision="2", scope="mcp:s:a")]),
        Message.user("now", images=[_big_capture(stream="screen", revision="3", scope="mcp:s:a")]),
    ]
    before = [message.model_dump() for message in messages]

    untouched, elided_none = apply_capture_elisions(messages, identities=())
    assert elided_none == ()
    assert untouched[0] is messages[0]

    unmatched, elided_unmatched = apply_capture_elisions(
        messages, identities=[("mcp:s:a", "screen", "99", 0)]
    )
    assert elided_unmatched == ()
    assert unmatched[2] is messages[2]

    again, elided_again = apply_capture_elisions(
        messages,
        identities=[("mcp:s:a", "screen", "1", 0), ("mcp:s:a", "screen", "2", 0)],
    )
    assert [capture.revision_id for capture in elided_again] == ["1", "2"]
    assert again[2] is messages[2]
    assert [message.model_dump() for message in messages] == before


def test_apply_capture_elisions_matches_the_recorded_occurrence_ordinal() -> None:
    """The C2 case: the ordinal names WHICH duplicate claim was elided.

    The live pass can skip a duplicate identity's first occurrence (its
    message carries nothing else -- the never-empty guard) and elide the
    second; a first-k replay match would target the skipped one and
    under-elide. The record's ordinal picks the elided block exactly.
    """
    only = Message(role="user")
    only.content = [_big_capture(stream="screen", revision="1", scope="mcp:s:a")]
    second = Message.user(
        "two", images=[_big_capture(stream="screen", revision="1", scope="mcp:s:a")]
    )
    messages = [only, second]
    identity = ("mcp:s:a", "screen", "1")

    replayed, elided = apply_capture_elisions(messages, identities=[(*identity, 1)])
    assert len(elided) == 1
    assert elided[0].message_index == 1, "the SECOND occurrence is the recorded one"
    assert replayed[0] is only, "the first occurrence stays untouched"
    assert len(replayed[1].content) == 1  # its image left

    untouched, elided_first = apply_capture_elisions(messages, identities=[(*identity, 0)])
    assert elided_first == (), "ordinal 0 names the only-block occurrence: the guard skips it"
    assert untouched[0] is only


def test_capture_elision_entry_records_the_occurrence_the_rung_actually_elided() -> None:
    """Live half of C2: the rung skips the only-block duplicate and elides the
    second -- the persisted entry must name the second, so replay elides
    exactly it rather than under-eliding against the skipped one."""
    only = Message(role="user")
    only.content = [_big_capture(stream="screen", revision="1", scope="mcp:s:a")]
    second = Message.user(
        "two", images=[_big_capture(stream="screen", revision="1", scope="mcp:s:a")]
    )
    newest = Message.user(
        "now", images=[_big_capture(stream="screen", revision="2", scope="mcp:s:a")]
    )
    messages = [only, second, newest]

    _, elided = reclaim_captures_to_wire_budget(messages, budget=1)
    assert [capture.message_index for capture in elided] == [1]
    entries = tuple(capture_elision_entry(messages, capture) for capture in elided)
    assert entries == (("mcp:s:a", "screen", "1", 1),)

    replayed, applied_back = apply_capture_elisions(messages, identities=entries)
    assert [capture.message_index for capture in applied_back] == [1]
    assert replayed[0] is only


def test_apply_capture_elisions_uses_recorded_addresses_not_a_fresh_prefix() -> None:
    """The reviewer's case: a later turn retro-supersedes a capture the pass
    protected. A count re-derived over the resumed segment would pick a
    different first-N -- the retro-superseded block PRECEDES the elided one
    in canonical arrival order -- so the recorded addresses must win."""
    b1 = Message.user("b1", images=[_big_capture(stream="screen", revision="1", scope="mcp:s:b")])
    a1 = Message.user("a1", images=[_big_capture(stream="screen", revision="1", scope="mcp:s:a")])
    a2 = Message.user("a2", images=[_big_capture(stream="screen", revision="2", scope="mcp:s:a")])
    at_pass = [b1, a1, a2]

    _, elided = reclaim_captures_to_wire_budget(at_pass, budget=1)
    assert [(capture.producer_scope, capture.revision_id) for capture in elided] == [
        ("mcp:s:a", "1")
    ]
    entries = tuple(capture_elision_entry(at_pass, capture) for capture in elided)

    # A later turn supersedes B1 -- the block the pass protected.
    b2 = Message.user("b2", images=[_big_capture(stream="screen", revision="2", scope="mcp:s:b")])
    resumed_segment = [b1, a1, a2, b2]
    assert (
        partition_captures(resumed_segment).reclaimable[0].producer_scope == "mcp:s:b"
    ), "the fixture must make the retro-superseded block the first fresh candidate"

    replayed, applied_back = apply_capture_elisions(resumed_segment, identities=entries)

    assert [(capture.producer_scope, capture.revision_id) for capture in applied_back] == [
        ("mcp:s:a", "1")
    ]
    kept_blocks: list[tuple[str, str]] = []
    for message in replayed:
        for block in message.content:
            if isinstance(block, ImageContent) and block.captured_frame is not None:
                frame = block.captured_frame
                kept_blocks.append((frame.producer_scope, frame.revision_id))
    assert kept_blocks == [("mcp:s:b", "1"), ("mcp:s:a", "2"), ("mcp:s:b", "2")]


def test_superseded_text_reads_flush_at_the_text_ceiling():
    """A text-only session that re-reads files is bounded too: the ceiling
    counts superseded reads, not only frames, and needs no browser capture
    (PR #3004 agent review round 2). Below the ceiling it stays quiet, so the
    warm prefix is kept."""
    from local_operator.compaction.pruning import STALE_FLUSH_MAX_TEXT_BYTES, stale_set

    def read(path: str, size: int) -> Message:
        return Message(
            role="tool",
            tool_call_id=f"call-{path}-{size}",
            tool_name="read",
            content=[TextContent(text="x" * size)],
            provider_payload={"details": {"path": path}},
        )

    chunk = 16_000
    copies = STALE_FLUSH_MAX_TEXT_BYTES // chunk
    below = [read("/src/a.py", chunk) for _ in range(copies)]  # copies-1 stale
    at = below + [read("/src/a.py", chunk)]  # copies stale
    assert len(stale_set(below, frames=False).reads) == copies - 1
    assert stale_flush_due(below, context_window=200_000) is False
    assert stale_flush_due(at, context_window=200_000) is True
    # Precomputed and computed agree (the session passes the former).
    assert stale_flush_due(at, stale=stale_set(at, frames=False)) is True


def _mcp_capture(
    call_id: str,
    *,
    stream_id: str = "screen",
    revision_id: str = "obs-1",
    producer_scope: str = "mcp:sess:episode-actions:apply_actions",
    data: str = "aGVsbG8=",
) -> Message:
    return Message(
        role="tool",
        tool_call_id=call_id,
        tool_name="mcp__episode_actions_apply_actions",
        content=[
            TextContent(text=f"Observation ID: {revision_id}"),
            ImageContent(
                data=data,
                mime_type="image/png",
                captured_frame=CapturedFrame(
                    stream_id=stream_id,
                    revision_id=revision_id,
                    producer_scope=producer_scope,
                ),
            ),
        ],
    )


def test_annotated_capture_sweep_protects_unstamped_reads_user_pastes_and_latest_streams():
    """In a history with ``captured_frame`` provenance, only superseded captures
    outside ``keep_recent_frames`` are reclaimed; unstamped ``read`` images,
    user uploads, and every stream's latest capture stay PROTECTED."""
    from local_operator.compaction.pruning import stale_set

    user_paste = Message.user(
        "reference", images=[ImageContent(data="dXNlcg==", mime_type="image/png")]
    )
    unstamped_read = _frame("/docs/diagram.png")
    cam2_latest = _mcp_capture("cam2-1", stream_id="cam2", revision_id="c1")
    screens = [_mcp_capture(f"s-{i}", stream_id="screen", revision_id=f"obs-{i}") for i in range(4)]
    messages = [user_paste, unstamped_read, cam2_latest, *screens]

    stale = stale_set(messages, frames=True)
    # Only screens[0] and screens[1] are superseded AND outside keep_recent_frames=2.
    assert stale.frames == (3, 4)

    dropped = prune_stale_frames_in_place(
        messages, now_ms=NOW, last_activity_ms=ACTIVE, flush=True, victims=stale.frames
    )
    assert dropped == 2
    for victim in screens[:2]:
        assert not any(isinstance(b, ImageContent) for b in victim.content)
        assert STALE_FRAME_NOTICE in victim.text
        assert (victim.provider_payload or {}).get("pruned") is True
    for survivor in (user_paste, unstamped_read, cam2_latest, screens[2], screens[3]):
        assert any(isinstance(b, ImageContent) for b in survivor.content)
        assert (survivor.provider_payload or {}).get("pruned") is None


def test_mixed_message_blanks_only_reclaimable_capture_and_protects_sibling_images():
    """A tool result carrying BOTH a superseded capture and a protected image
    blanks only the reclaimable block, keeping the protected sibling intact."""
    protected_unstamped = ImageContent(data="cHJvdGVjdGVk", mime_type="image/png")
    cam2_rev1 = ImageContent(
        data="Y2FtMi0x",
        mime_type="image/png",
        captured_frame=CapturedFrame(
            stream_id="cam2",
            revision_id="c1",
            producer_scope="mcp:sess:episode-actions:apply_actions",
        ),
    )
    screen_rev0 = ImageContent(
        data="c2NyZWVuLTA=",
        mime_type="image/png",
        captured_frame=CapturedFrame(
            stream_id="screen",
            revision_id="obs-0",
            producer_scope="mcp:sess:episode-actions:apply_actions",
        ),
    )
    mixed_with_unstamped = Message(
        role="tool",
        tool_call_id="call-mixed-unstamped",
        tool_name="mcp__episode_actions_apply_actions",
        content=[TextContent(text="mixed"), screen_rev0, protected_unstamped],
    )
    mixed_with_cam2 = Message(
        role="tool",
        tool_call_id="call-mixed-cam2",
        tool_name="mcp__episode_actions_apply_actions",
        content=[
            TextContent(text="dual"),
            ImageContent(
                data="c2NyZWVuLTE=",
                mime_type="image/png",
                captured_frame=CapturedFrame(
                    stream_id="screen",
                    revision_id="obs-1",
                    producer_scope="mcp:sess:episode-actions:apply_actions",
                ),
            ),
            cam2_rev1,
        ],
    )
    newer = [_mcp_capture(f"s-{i}", revision_id=f"obs-{i}") for i in range(2, 5)]
    messages = [mixed_with_unstamped, mixed_with_cam2, *newer]

    dropped = prune_stale_frames_in_place(messages, now_ms=NOW, last_activity_ms=ACTIVE, flush=True)
    # screen_rev0, screen_rev1, and obs-2 were reclaimed; obs-3 and obs-4 stay in keep_recent=2.
    assert dropped == 3

    # Unstamped sibling survives intact and is NOT marked ``pruned: True`` so text-only
    # prune replay cannot drop it on resume.
    remaining_unstamped = [b for b in mixed_with_unstamped.content if isinstance(b, ImageContent)]
    assert remaining_unstamped == [protected_unstamped]
    assert any(
        isinstance(b, TextContent) and STALE_FRAME_NOTICE in b.text
        for b in mixed_with_unstamped.content
    )
    assert (mixed_with_unstamped.provider_payload or {}).get("pruned") is None

    # Second sweep is idempotent when nothing new is superseded.
    assert (
        prune_stale_frames_in_place(messages, now_ms=NOW, last_activity_ms=ACTIVE, flush=True) == 0
    )

    # Once cam2 gets a newer capture later, cam2_rev1 becomes reclaimable and mixed_with_cam2
    # folds cleanly with ``pruned: True``.
    messages.extend(
        [
            _mcp_capture("cam2-2", stream_id="cam2", revision_id="c2"),
            _mcp_capture("s-5", revision_id="obs-5"),
        ]
    )
    dropped_second = prune_stale_frames_in_place(
        messages, now_ms=NOW, last_activity_ms=ACTIVE, flush=True
    )
    assert dropped_second >= 1
    assert not any(isinstance(b, ImageContent) for b in mixed_with_cam2.content)
    assert (mixed_with_cam2.provider_payload or {}).get("pruned") is True
    # Unstamped image in mixed_with_unstamped STILL survives.
    assert [b for b in mixed_with_unstamped.content if isinstance(b, ImageContent)] == [
        protected_unstamped
    ]


def test_stale_flush_due_counts_only_reclaimable_captures_not_protected_images():
    """Protected unstamped images neither pad the stale-frame count nor wire bytes."""
    unstamped = [_frame(f"/docs/doc-{i}.png") for i in range(5)]
    # (STALE_FLUSH_MAX_FRAMES - 1) superseded captures + retained window stays below ceiling.
    below_count = STALE_FLUSH_MAX_FRAMES - 1 + SESSION_KEEP_RECENT_FRAMES
    captures = [_mcp_capture(f"s-{i}", revision_id=f"obs-{i}") for i in range(below_count)]
    assert stale_flush_due(unstamped + captures, context_window=1_000_000) is False

    # Adding one more superseded capture crosses STALE_FLUSH_MAX_FRAMES.
    captures.append(_mcp_capture(f"s-{below_count}", revision_id=f"obs-{below_count}"))
    assert stale_flush_due(unstamped + captures, context_window=1_000_000) is True

    # A mixed message with a huge protected unstamped sibling and a tiny reclaimable capture
    # must NOT falsely trip the wire-byte ceiling on the protected sibling's bytes.
    mixed = Message(
        role="tool",
        tool_call_id="call-huge-protected",
        tool_name="mcp__episode_actions_apply_actions",
        content=[
            TextContent(text="mixed"),
            ImageContent(
                data="dGlueQ==",
                mime_type="image/png",
                captured_frame=CapturedFrame(
                    stream_id="screen",
                    revision_id="obs-0",
                    producer_scope="mcp:sess:episode-actions:apply_actions",
                ),
            ),
            ImageContent(data="A" * 5_000_000, mime_type="image/png"),
        ],
    )
    tail = [_mcp_capture(f"s-{i}", revision_id=f"obs-{i}") for i in range(1, 4)]
    # Pick a trigger whose share is strictly below the 5 MB protected sibling so
    # this negative control would fail if the protected sibling were counted.
    assert (
        stale_flush_due(
            [mixed, *tail],
            context_window=1_000_000,
            wire_bytes_trigger=int(5_000_000 / STALE_FLUSH_WIRE_TRIGGER_SHARE) - 500_000,
        )
        is False
    )


def test_error_captured_frame_is_never_swept():
    """An error tool result carrying a ``captured_frame`` stays protected."""
    failed = _mcp_capture("err-0", revision_id="obs-0")
    failed.is_error = True
    messages = [failed, *(_mcp_capture(f"s-{i}", revision_id=f"obs-{i}") for i in range(1, 5))]
    dropped = prune_stale_frames_in_place(messages, now_ms=NOW, last_activity_ms=ACTIVE, flush=True)
    assert dropped == 2  # obs-1 and obs-2 reclaimed; err-0, obs-3, obs-4 survive
    assert any(isinstance(b, ImageContent) for b in failed.content)


# ---------------------------------------------------------------------------
# Cache-economics stale-flush ceilings and reason attribution
# ---------------------------------------------------------------------------


def test_stale_flush_ceilings_for_route_high_discount_vs_legacy_defaults():
    """Verified >=10x cache-discount routes with >=200k windows extend frame and
    request-image ceilings: 200k / non-OpenAI <1M stay strictly at (80, base, 90),
    while >=1M routes and >=400k OpenAI routes unlock (180, 512_000, 200);
    unverified, small-window, or low-discount routes fail closed to legacy defaults."""
    import types

    from local_operator.compaction.pruning import (
        GEMINI_4_STALE_FLUSH_MAX_TEXT_BYTES,
        PROVIDER_IMAGE_LIMIT_OPENAI,
        STALE_FLUSH_HIGH_DISCOUNT_LARGE_MAX_FRAMES,
        STALE_FLUSH_HIGH_DISCOUNT_LARGE_MAX_REQUEST_IMAGES,
        STALE_FLUSH_HIGH_DISCOUNT_LARGE_MAX_TEXT_BYTES,
        STALE_FLUSH_HIGH_DISCOUNT_MAX_FRAMES,
        STALE_FLUSH_HIGH_DISCOUNT_MAX_REQUEST_IMAGES,
        STALE_FLUSH_MAX_REQUEST_IMAGES,
        STALE_FLUSH_MAX_TEXT_BYTES,
        provider_image_limit,
        stale_flush_ceilings_for_route,
    )

    anthropic_opus = types.SimpleNamespace(provider="anthropic", model_id="claude-opus-5-5")
    anthropic_sonnet = types.SimpleNamespace(provider="anthropic", model_id="claude-sonnet-5-5")
    gemini_4 = types.SimpleNamespace(provider="google", model_id="gemini-4-neon")
    openai_gpt6 = types.SimpleNamespace(provider="openai", model_id="gpt-6.2-sol")
    openai_device_gpt6 = types.SimpleNamespace(provider="openai-device", model_id="gpt-6.2-sol")
    openai_api_key_gpt6 = types.SimpleNamespace(provider="openai-api-key", model_id="gpt-6.2-sol")
    openrouter_openai_sol = types.SimpleNamespace(
        provider="openrouter", model_id="openai/gpt-6.2-sol"
    )
    openrouter_openai_4o = types.SimpleNamespace(provider="openrouter", model_id="openai/gpt-4o")
    openrouter_anthropic = types.SimpleNamespace(
        provider="openrouter", model_id="anthropic/claude-sonnet-5-5"
    )
    deepseek_v4 = types.SimpleNamespace(provider="deepseek", model_id="deepseek-flash")

    # Provider image limits: OpenAI (direct or aggregator openai/*) >=400k gets 500;
    # non-OpenAI / small-window / unknown <1M stays 100; >=1M gets 600.
    assert provider_image_limit(872_000, model=openai_gpt6) == PROVIDER_IMAGE_LIMIT_OPENAI
    assert provider_image_limit(1_050_000, model=openai_gpt6) == PROVIDER_IMAGE_LIMIT_OPENAI
    assert provider_image_limit(872_000, model=openai_device_gpt6) == PROVIDER_IMAGE_LIMIT_OPENAI
    assert provider_image_limit(872_000, model=openai_api_key_gpt6) == PROVIDER_IMAGE_LIMIT_OPENAI
    assert provider_image_limit(872_000, model=openrouter_openai_sol) == PROVIDER_IMAGE_LIMIT_OPENAI
    assert (
        provider_image_limit(1_050_000, model=openrouter_openai_sol) == PROVIDER_IMAGE_LIMIT_OPENAI
    )
    assert provider_image_limit(128_000, model=openrouter_openai_4o) == 100
    assert provider_image_limit(399_999, model=openrouter_openai_sol) == 100
    assert provider_image_limit(200_000, model=openai_gpt6) == 100
    assert provider_image_limit(399_999, model=openai_gpt6) == 100
    assert provider_image_limit(872_000, model=anthropic_sonnet) == 100
    assert provider_image_limit(872_000, model=openrouter_anthropic) == 100
    assert provider_image_limit(872_000) == 100
    assert provider_image_limit(1_000_000, model=anthropic_sonnet) == 600
    assert provider_image_limit(1_000_000, model=openrouter_anthropic) == 600

    large_expected = (
        STALE_FLUSH_HIGH_DISCOUNT_LARGE_MAX_FRAMES,
        STALE_FLUSH_HIGH_DISCOUNT_LARGE_MAX_TEXT_BYTES,
        STALE_FLUSH_HIGH_DISCOUNT_LARGE_MAX_REQUEST_IMAGES,
    )
    assert large_expected == (110, 512_000, 125)

    # Verified >=10x cache discount + >=1M window -> (180, 512_000, 200).
    assert (
        stale_flush_ceilings_for_route(
            model=anthropic_sonnet, context_window=1_000_000, cache_read_to_write_ratio=0.08
        )
        == large_expected
    )
    assert (
        stale_flush_ceilings_for_route(
            model=anthropic_opus, context_window=1_000_000, cache_read_to_write_ratio=0.04
        )
        == large_expected
    )
    assert (
        stale_flush_ceilings_for_route(
            model=deepseek_v4, context_window=1_000_000, cache_read_to_write_ratio=0.02
        )
        == large_expected
    )
    assert (
        stale_flush_ceilings_for_route(
            model=gemini_4, context_window=1_048_576, cache_read_to_write_ratio=0.05
        )
        == large_expected
    )

    # Verified >=10x cache discount + OpenAI >=400k (e.g. gpt-6.2-sol 872k/1.05M)
    # -> (180, 512_000, 200).
    assert (
        stale_flush_ceilings_for_route(
            model=openai_gpt6, context_window=872_000, cache_read_to_write_ratio=0.05
        )
        == large_expected
    )
    assert (
        stale_flush_ceilings_for_route(
            model=openai_device_gpt6, context_window=872_000, cache_read_to_write_ratio=0.05
        )
        == large_expected
    )
    assert (
        stale_flush_ceilings_for_route(
            model=openai_api_key_gpt6, context_window=872_000, cache_read_to_write_ratio=0.05
        )
        == large_expected
    )
    assert (
        stale_flush_ceilings_for_route(
            model=openrouter_openai_sol, context_window=872_000, cache_read_to_write_ratio=0.04
        )
        == large_expected
    )
    assert (
        stale_flush_ceilings_for_route(
            model=openrouter_openai_sol, context_window=1_050_000, cache_read_to_write_ratio=0.04
        )
        == large_expected
    )
    assert (
        stale_flush_ceilings_for_route(
            model=openai_gpt6, context_window=1_050_000, cache_read_to_write_ratio=0.10
        )
        == large_expected
    )
    # Exact-10x IEEE-754 division drift (e.g. 0.10 + 1e-16 / 0.10000000000000002)
    # still qualifies, while real >0.10 ratios (0.10 + 1e-8, 0.1001) stay rejected.
    assert (
        stale_flush_ceilings_for_route(
            model=openai_gpt6, context_window=1_050_000, cache_read_to_write_ratio=0.10 + 1e-16
        )
        == large_expected
    )
    assert (
        stale_flush_ceilings_for_route(
            model=openai_gpt6,
            context_window=1_050_000,
            cache_read_to_write_ratio=0.10000000000000002,
        )
        == large_expected
    )

    # Anthropic 200k, non-OpenAI <1M (Anthropic/OpenRouter/unknown), and OpenAI <400k
    # stay strictly at (80, 128_000, 90) — NEVER > 90 images!
    small_hd_expected = (
        STALE_FLUSH_HIGH_DISCOUNT_MAX_FRAMES,
        STALE_FLUSH_MAX_TEXT_BYTES,
        STALE_FLUSH_HIGH_DISCOUNT_MAX_REQUEST_IMAGES,
    )
    assert small_hd_expected == (80, 128_000, 90)
    assert (
        stale_flush_ceilings_for_route(
            model=anthropic_opus, context_window=200_000, cache_read_to_write_ratio=0.08
        )
        == small_hd_expected
    )
    assert (
        stale_flush_ceilings_for_route(
            model=anthropic_sonnet, context_window=872_000, cache_read_to_write_ratio=0.08
        )
        == small_hd_expected
    )
    assert (
        stale_flush_ceilings_for_route(
            model=openrouter_anthropic, context_window=872_000, cache_read_to_write_ratio=0.05
        )
        == small_hd_expected
    )
    assert (
        stale_flush_ceilings_for_route(
            model=openrouter_openai_sol, context_window=200_000, cache_read_to_write_ratio=0.04
        )
        == small_hd_expected
    )
    assert stale_flush_ceilings_for_route(
        model=openrouter_openai_4o, context_window=128_000, cache_read_to_write_ratio=0.04
    ) == (STALE_FLUSH_MAX_FRAMES, STALE_FLUSH_MAX_TEXT_BYTES, STALE_FLUSH_MAX_REQUEST_IMAGES)
    assert stale_flush_ceilings_for_route(
        model=openrouter_openai_sol, context_window=1_050_000, cache_read_to_write_ratio=None
    ) == (STALE_FLUSH_MAX_FRAMES, STALE_FLUSH_MAX_TEXT_BYTES, STALE_FLUSH_MAX_REQUEST_IMAGES)
    assert (
        stale_flush_ceilings_for_route(
            model=None, context_window=872_000, cache_read_to_write_ratio=0.05
        )
        == small_hd_expected
    )
    assert (
        stale_flush_ceilings_for_route(
            model=openai_gpt6, context_window=200_000, cache_read_to_write_ratio=0.05
        )
        == small_hd_expected
    )

    # Unpriced, non-positive, non-finite, >0.10 ratio, or <200k window fail closed.
    for bad_ratio in (None, 0.0, -0.05, 0.10 + 1e-8, 0.1001, 0.5, float("nan"), float("inf")):
        assert stale_flush_ceilings_for_route(
            model=anthropic_opus, context_window=1_000_000, cache_read_to_write_ratio=bad_ratio
        ) == (STALE_FLUSH_MAX_FRAMES, STALE_FLUSH_MAX_TEXT_BYTES, STALE_FLUSH_MAX_REQUEST_IMAGES)
    for bad_window in (None, 0, 128_000, 199_999):
        assert stale_flush_ceilings_for_route(
            model=anthropic_opus, context_window=bad_window, cache_read_to_write_ratio=0.04
        ) == (STALE_FLUSH_MAX_FRAMES, STALE_FLUSH_MAX_TEXT_BYTES, STALE_FLUSH_MAX_REQUEST_IMAGES)
    assert stale_flush_ceilings_for_route(
        model=gemini_4, context_window=1_048_576, cache_read_to_write_ratio=None
    ) == (
        STALE_FLUSH_MAX_FRAMES,
        GEMINI_4_STALE_FLUSH_MAX_TEXT_BYTES,
        STALE_FLUSH_MAX_REQUEST_IMAGES,
    )


def test_stale_flush_due_max_request_images_stays_capped_by_provider_limit():
    """Caller-supplied ``max_request_images`` respects provider- and window-aware
    limits and can NEVER bypass ``provider_image_limit(context_window, model=model) - margin``."""
    import types

    from local_operator.compaction.pruning import (
        PROVIDER_IMAGE_LIMIT_MARGIN,
        provider_image_limit,
        stale_flush_reason,
    )

    def request(total_images: int) -> list[Message]:
        frames = [_frame(f"/shots/{i}.png") for i in range(3)]  # 1 stale, 2 retained
        pastes = [
            Message.user("ref", images=[ImageContent(data="aGVsbG8=", mime_type="image/png")])
            for _ in range(total_images - len(frames))
        ]
        return pastes + frames

    safe_200k = provider_image_limit(200_000) - PROVIDER_IMAGE_LIMIT_MARGIN
    assert safe_200k == 90

    # Raised cap of 90 allows 89 images on 200k window and fires at 90.
    assert (
        stale_flush_due(request(89), context_window=200_000, max_frames=80, max_request_images=90)
        is False
    )
    assert (
        stale_flush_due(request(90), context_window=200_000, max_frames=80, max_request_images=90)
        is True
    )
    assert (
        stale_flush_reason(
            request(90), context_window=200_000, max_frames=80, max_request_images=90
        )
        == "request_images"
    )

    # Even if a caller asks for max_request_images=250 on a 200k window, the
    # provider hard cap (100 - 10 = 90) still forces a flush at 90.
    assert (
        stale_flush_due(request(90), context_window=200_000, max_frames=80, max_request_images=250)
        is True
    )
    # On a 1M window (provider cap 590), max_request_images=90 still binds at 90.
    assert (
        stale_flush_due(request(89), context_window=1_000_000, max_frames=80, max_request_images=90)
        is False
    )
    assert (
        stale_flush_due(request(90), context_window=1_000_000, max_frames=80, max_request_images=90)
        is True
    )

    # OpenAI gpt-6.2-sol (872k window) uses OpenAI's 500-image cap (490 safe),
    # so 150 frames stay un-flushed while 180 stale frames / 200 total images
    # flush cleanly. Without ``model`` (or on Anthropic 872k), 872k still
    # clamps safely at 90.
    openai_model = types.SimpleNamespace(provider="openai", model_id="gpt-6.2-sol")
    anthropic_model = types.SimpleNamespace(provider="anthropic", model_id="claude-sonnet-5-5")
    frames_150 = [_frame(f"/shots/o-{i}.png") for i in range(152)]  # 150 stale + 2 retained
    frames_180 = [_frame(f"/shots/o-{i}.png") for i in range(182)]  # 180 stale + 2 retained
    assert (
        stale_flush_due(
            frames_150,
            context_window=872_000,
            max_frames=180,
            max_request_images=200,
            model=openai_model,
        )
        is False
    )
    assert (
        stale_flush_reason(
            frames_180,
            context_window=872_000,
            max_frames=180,
            max_request_images=200,
            model=openai_model,
        )
        == "stale_frames"
    )
    assert (
        stale_flush_due(
            request(199),
            context_window=872_000,
            max_frames=180,
            max_request_images=200,
            model=openai_model,
        )
        is False
    )
    assert (
        stale_flush_reason(
            request(200),
            context_window=872_000,
            max_frames=180,
            max_request_images=200,
            model=openai_model,
        )
        == "request_images"
    )
    # Provider hard limit (500 - 10 = 490) still clamps even if caller asks for 600.
    assert (
        stale_flush_reason(
            request(490),
            context_window=872_000,
            max_frames=600,
            max_request_images=600,
            model=openai_model,
        )
        == "request_images"
    )
    # Without OpenAI model provenance, 872k stays safely clamped at 100 - 10 = 90.
    assert (
        stale_flush_reason(
            request(90),
            context_window=872_000,
            max_frames=180,
            max_request_images=200,
            model=anthropic_model,
        )
        == "request_images"
    )
    assert (
        stale_flush_reason(
            request(90),
            context_window=872_000,
            max_frames=180,
            max_request_images=200,
        )
        == "request_images"
    )


def test_stale_flush_reason_and_debug_logging(caplog):
    """Every flush trigger classifies and logs its exact reason for forensics."""
    import logging

    from local_operator.compaction.pruning import (
        STALE_FLUSH_MAX_TEXT_BYTES,
        stale_flush_reason,
    )

    frames = [_frame(f"/shots/{i}.png") for i in range(STALE_FLUSH_MAX_FRAMES + 2)]
    assert stale_flush_reason(frames, context_window=1_000_000) == "stale_frames"
    assert stale_flush_reason(frames[:5], context_window=1_000_000) is None

    big = [_frame(f"/shots/w-{i}.png") for i in range(4)]
    for message in big:
        message.content[1] = ImageContent(data="A" * 1_000_000, mime_type="image/png")
    assert (
        stale_flush_reason(big, context_window=1_000_000, wire_bytes_trigger=2_000_000)
        == "wire_bytes"
    )

    superseded_text = [
        Message(
            role="tool",
            tool_call_id="old-txt",
            tool_name="read",
            content=[TextContent(text="x" * STALE_FLUSH_MAX_TEXT_BYTES)],
            provider_payload={"details": {"path": "/repo/big.txt"}},
        ),
        Message(
            role="tool",
            tool_call_id="new-txt",
            tool_name="read",
            content=[TextContent(text="fresh")],
            provider_payload={"details": {"path": "/repo/big.txt"}},
        ),
    ]
    assert stale_flush_reason(superseded_text, context_window=1_000_000) == "text_bytes"

    with caplog.at_level(logging.DEBUG, logger="local_operator.compaction.pruning"):
        assert stale_flush_due(frames, context_window=1_000_000) is True
    assert any("reason=stale_frames" in record.getMessage() for record in caplog.records)


def test_stale_flush_wire_trigger_share_for_route_and_wire_ceiling():
    """Verified >=10x large-window routes unlock 0.85 stale-flush wire share
    (17.0 MB on 20 MB Anthropic 1M trigger; 23.8 MB on 28 MB OpenAI trigger),
    while legacy/small-window/unverified routes stay strictly at 0.65."""
    import types

    from local_operator.compaction.pruning import (
        STALE_FLUSH_HIGH_DISCOUNT_LARGE_WIRE_TRIGGER_SHARE,
        stale_flush_reason,
        stale_flush_wire_trigger_share_for_route,
    )

    assert STALE_FLUSH_WIRE_TRIGGER_SHARE == 0.65
    assert STALE_FLUSH_HIGH_DISCOUNT_LARGE_WIRE_TRIGGER_SHARE == 0.85

    anthropic_1m = types.SimpleNamespace(provider="anthropic", model_id="claude-sonnet-5-5")
    openai_sol = types.SimpleNamespace(provider="openai", model_id="gpt-6.2-sol")
    openrouter_sol = types.SimpleNamespace(provider="openrouter", model_id="openai/gpt-6.2-sol")
    openrouter_4o = types.SimpleNamespace(provider="openrouter", model_id="openai/gpt-4o")
    openrouter_anthropic = types.SimpleNamespace(
        provider="openrouter", model_id="anthropic/claude-sonnet-5-5"
    )

    # Verified >=10x large-window routes -> 0.85.
    assert (
        stale_flush_wire_trigger_share_for_route(
            model=anthropic_1m, context_window=1_000_000, cache_read_to_write_ratio=0.08
        )
        == 0.85
    )
    assert (
        stale_flush_wire_trigger_share_for_route(
            model=openai_sol, context_window=872_000, cache_read_to_write_ratio=0.05
        )
        == 0.85
    )
    assert (
        stale_flush_wire_trigger_share_for_route(
            model=openrouter_sol, context_window=872_000, cache_read_to_write_ratio=0.04
        )
        == 0.85
    )
    assert (
        stale_flush_wire_trigger_share_for_route(
            model=openrouter_sol, context_window=1_050_000, cache_read_to_write_ratio=0.04
        )
        == 0.85
    )
    assert (
        stale_flush_wire_trigger_share_for_route(
            model=openrouter_sol, context_window=1_050_000, cache_read_to_write_ratio=0.10
        )
        == 0.85
    )

    # Small windows, non-OpenAI <1M, or unverified/low-discount -> 0.65.
    for model, window, ratio in (
        (anthropic_1m, 200_000, 0.08),
        (anthropic_1m, 872_000, 0.08),
        (openrouter_anthropic, 872_000, 0.05),
        (openrouter_4o, 128_000, 0.04),
        (openrouter_sol, 399_999, 0.04),
        (openrouter_sol, 1_050_000, None),
        (openai_sol, 200_000, 0.05),
        (anthropic_1m, 1_000_000, None),
        (anthropic_1m, 1_000_000, 0.25),
        (openai_sol, 872_000, float("nan")),
    ):
        assert (
            stale_flush_wire_trigger_share_for_route(
                model=model, context_window=window, cache_read_to_write_ratio=ratio
            )
            == 0.65
        )

    # 8 stale 2 MB frames (~16 MB stale bytes) + 2 retained frames:
    # - Under legacy 16 MB * 0.65 = 10.4 MB -> flushes.
    # - Under Anthropic 1M 20 MB * 0.85 = 17.0 MB -> does NOT flush!
    frames_16mb = [_frame(f"/shots/hd-{i}.png") for i in range(10)]
    for message in frames_16mb:
        message.content[1] = ImageContent(data="A" * 2_000_000, mime_type="image/png")
    assert (
        stale_flush_reason(
            frames_16mb,
            context_window=1_000_000,
            wire_bytes_trigger=16_000_000,
        )
        == "wire_bytes"
    )
    assert (
        stale_flush_reason(
            frames_16mb,
            context_window=1_000_000,
            wire_bytes_trigger=20_000_000,
            wire_trigger_share=0.85,
        )
        is None
    )
    # Adding one more 2 MB stale frame (~18 MB >= 17.0 MB) crosses the 0.85 * 20 MB bar.
    extra = _frame("/shots/hd-10.png")
    extra.content[1] = ImageContent(data="A" * 2_000_000, mime_type="image/png")
    frames_16mb.append(extra)
    assert (
        stale_flush_reason(
            frames_16mb,
            context_window=1_000_000,
            wire_bytes_trigger=20_000_000,
            wire_trigger_share=0.85,
        )
        == "wire_bytes"
    )


# ---------------------------------------------------------------------------
# Economic breakeven stale-image flush & excess tool-read image reclamation
# ---------------------------------------------------------------------------


def test_economic_and_tool_read_constants_exported_across_compaction_surface():
    """All five new tuning constants are exported from pruning, api, and compaction."""
    import local_operator.compaction as compaction_pkg
    from local_operator.compaction import api as compaction_api
    from local_operator.compaction import pruning as pruning_mod

    expected = {
        # Gen 9 PR 1: raised min_frames 64 -> 80 and tightened breakeven
        # 10.0 -> 8.0 for default routes; Gen 29 P1.2 recalibrates OpenAI
        # fallback image tokens (750 -> 1140) to match measured 1280x720 Sol
        # vision billing (~1,104 header-sniffed); Gen 19A/20D large-window
        # high-discount floors (50 frames, 35,000 freed tokens, 10.0 turns).
        "OPENAI_IMAGE_TOKEN_ESTIMATE": 1140,
        "STALE_FLUSH_ECONOMIC_MIN_FRAMES": 80,
        "STALE_FLUSH_ECONOMIC_LARGE_WINDOW_MIN_FRAMES": 50,
        "STALE_FLUSH_ECONOMIC_MIN_FREED_TOKENS": 35_000,
        "STALE_FLUSH_ECONOMIC_MAX_BREAKEVEN_TURNS": 8.0,
        "STALE_FLUSH_ECONOMIC_LARGE_WINDOW_MAX_BREAKEVEN_TURNS": 10.0,
        "STALE_FLUSH_ECONOMIC_MAX_REWRITE_TOKENS": 32_000,
        "STALE_TOOL_READ_IMAGES_TRIGGER": 12,
        "STALE_TOOL_READ_IMAGES_KEEP": 4,
    }
    for name, value in expected.items():
        assert getattr(pruning_mod, name) == value
        assert getattr(compaction_api, name) == value
        assert getattr(compaction_pkg, name) == value
        assert name in pruning_mod.__all__
        assert name in compaction_api.__all__
        assert name in compaction_pkg.__all__


def test_excess_tool_read_images_reclaim_above_trigger_and_protect_below_and_users():
    """Below 16 unstamped ``read`` image messages nothing is reclaimed; at >=16
    all but the newest 4 become reclaimable (both with ``frames=False`` and
    alongside ``captured_frame`` annotations), while user images, errors,
    skill/guide reads, and non-``read`` tool images remain strictly protected."""
    from local_operator.compaction.pruning import (
        STALE_TOOL_READ_IMAGES_KEEP,
        STALE_TOOL_READ_IMAGES_TRIGGER,
        stale_set,
    )

    user_paste = Message.user(
        "user upload", images=[ImageContent(data="dXNlcg==", mime_type="image/png")]
    )
    other_tool = Message(
        role="tool",
        tool_call_id="other-1",
        tool_name="custom_vision",
        content=[
            TextContent(text="custom image"),
            ImageContent(data="Y3VzdG9t", mime_type="image/png"),
        ],
    )
    err_read = _frame("/docs/err.png", call_id="err-read")
    err_read.is_error = True
    skill_read = _frame("skill://diagram.png", call_id="skill-read")
    already_pruned = _frame("/docs/old.png", call_id="pruned-read")
    already_pruned.provider_payload = {**(already_pruned.provider_payload or {}), "pruned": True}

    # 15 eligible read images (< 16) + protected non-eligible images -> zero reclaimed.
    reads_15 = [_frame(f"/docs/page-{i}.png") for i in range(STALE_TOOL_READ_IMAGES_TRIGGER - 1)]
    below = [user_paste, other_tool, err_read, skill_read, already_pruned, *reads_15]
    stale_below = stale_set(below, frames=False)
    assert stale_below.frames == ()
    assert stale_below.reclaimable_frames is None

    # Same 15 read images alongside captured_frame annotations -> all 15 stay protected.
    captures = [_mcp_capture(f"cap-{i}", revision_id=f"r-{i}") for i in range(4)]
    stale_below_annotated = stale_set([*below, *captures], frames=True)
    assert stale_below_annotated.reclaimable_frames is not None
    read_indices_below = {below.index(m) for m in reads_15}
    assert not (set(stale_below_annotated.frames) & read_indices_below)

    # 16 eligible read images (frames=False) -> oldest 12 reclaimable, newest 4 kept.
    reads_16 = [_frame(f"/docs/p-{i}.png") for i in range(STALE_TOOL_READ_IMAGES_TRIGGER)]
    at_trigger = [user_paste, other_tool, err_read, skill_read, *reads_16]
    stale_at = stale_set(at_trigger, frames=False)
    expected_reclaim_count = STALE_TOOL_READ_IMAGES_TRIGGER - STALE_TOOL_READ_IMAGES_KEEP
    assert len(stale_at.frames) == expected_reclaim_count
    assert stale_at.reclaimable_frames is not None
    assert len(stale_at.reclaimable_frames) == expected_reclaim_count
    # None of the protected messages are victims.
    assert set(stale_at.frames).isdisjoint({0, 1, 2, 3})

    # Flushing blanks only the 12 oldest reads, keeps captions, and does NOT re-trigger.
    dropped = prune_stale_frames_in_place(
        at_trigger,
        now_ms=NOW,
        last_activity_ms=ACTIVE,
        flush=True,
        victims=stale_at.frames,
        reclaimable=stale_at.reclaimable_frames,
    )
    assert dropped == expected_reclaim_count
    for msg in reads_16[:-STALE_TOOL_READ_IMAGES_KEEP]:
        assert not any(isinstance(b, ImageContent) for b in msg.content)
        assert STALE_FRAME_NOTICE in msg.text
        assert "/docs/p-" in msg.text
        assert (msg.provider_payload or {}).get("pruned") is True
    for survivor in (
        user_paste,
        other_tool,
        err_read,
        skill_read,
        *reads_16[-STALE_TOOL_READ_IMAGES_KEEP:],
    ):
        assert any(isinstance(b, ImageContent) for b in survivor.content)

    # Next turn adds one more read (5 active < 16) -> no longer reclaimable.
    at_trigger.append(_frame("/docs/p-next.png"))
    stale_after = stale_set(at_trigger, frames=False)
    assert stale_after.frames == ()
    assert stale_after.reclaimable_frames is None

    # Annotated history + 16 unstamped reads: stale_set and prune_stale_frames_in_place agree.
    reads_mixed = [_frame(f"/docs/m-{i}.png") for i in range(STALE_TOOL_READ_IMAGES_TRIGGER)]
    mixed_caps = [_mcp_capture(f"mc-{i}", revision_id=f"obs-{i}") for i in range(4)]
    mixed = [user_paste, *reads_mixed, *mixed_caps]
    stale_mixed = stale_set(mixed, frames=True)
    # 12 oldest reads + 2 oldest superseded captures (newest 2 captures kept).
    assert len(stale_mixed.frames) == expected_reclaim_count + 2
    dropped_mixed = prune_stale_frames_in_place(
        mixed, now_ms=NOW, last_activity_ms=ACTIVE, flush=True
    )
    assert dropped_mixed == expected_reclaim_count + 2
    assert any(isinstance(b, ImageContent) for b in user_paste.content)
    for survivor in (*reads_mixed[-STALE_TOOL_READ_IMAGES_KEEP:], *mixed_caps[-2:]):
        assert any(isinstance(b, ImageContent) for b in survivor.content)

    # Regression for mixed desktop-capture + unstamped read-image loops: once
    # unstamped reads cross STALE_TOOL_READ_IMAGES_TRIGGER (12, keeping 2),
    # their excess images contribute to freed_image_tokens instead of inflating
    # surviving_rewrite_tokens, allowing stale_frames_economic to fire cleanly.
    from local_operator.compaction.pruning import stale_flush_reason

    mixed_long_reads = [
        _frame(f"/docs/slide-{i}.png") for i in range(STALE_TOOL_READ_IMAGES_TRIGGER)
    ]
    # 10 excess reads (12 - 2) + 39 stale captures (41 - 2) = 49 < 50 stays quiet;
    # 10 excess reads + 40 stale captures (42 - 2) = 50 >= 50 triggers cleanly.
    need_caps_for_49 = 50 - expected_reclaim_count + 1
    mixed_long_caps_below = [
        _mcp_capture(f"cap-long-{i}", revision_id=f"r-{i}") for i in range(need_caps_for_49)
    ]
    mixed_long_below = [user_paste, *mixed_long_reads, *mixed_long_caps_below]
    assert (
        stale_flush_reason(
            mixed_long_below,
            context_window=1_000_000,
            max_frames=180,
            max_request_images=200,
            cache_read_to_write_ratio=0.04,
        )
        is None
    )
    mixed_long_caps = [
        _mcp_capture(f"cap-long-{i}", revision_id=f"r-{i}") for i in range(need_caps_for_49 + 1)
    ]
    mixed_long = [user_paste, *mixed_long_reads, *mixed_long_caps]
    assert (
        stale_flush_reason(
            mixed_long,
            context_window=1_000_000,
            max_frames=180,
            max_request_images=200,
            cache_read_to_write_ratio=0.04,
        )
        == "stale_frames_economic"
    )


def test_stale_flush_economic_breakeven_fires_and_respects_boundaries(caplog):
    """Economic breakeven flush triggers at >=120 frames (<=6.0 turns) on
    verified high-discount >=400k routes and >=80 frames (<=8.0 turns) on
    smaller/low-discount routes, calibrates OpenAI images to 750 tok/img,
    defers on heavy surviving history or wire growth, excludes superseded read
    text from rewrite cost, and fails closed on missing/invalid ratios."""
    import logging
    import types

    from local_operator.compaction.pruning import (
        STALE_FLUSH_ECONOMIC_LARGE_WINDOW_MIN_FRAMES,
        STALE_FLUSH_ECONOMIC_MIN_FRAMES,
        stale_flush_reason,
    )

    def _frames(stale_count: int) -> list[Message]:
        return [
            _mcp_capture(f"e-{i}", revision_id=f"obs-{i}")
            for i in range(stale_count + SESSION_KEEP_RECENT_FRAMES)
        ]

    # Below 120 stale frames on a 1M high-discount route stays quiet.
    below = _frames(STALE_FLUSH_ECONOMIC_LARGE_WINDOW_MIN_FRAMES - 1)
    assert (
        stale_flush_reason(
            below,
            context_window=1_000_000,
            max_frames=180,
            max_request_images=200,
            cache_read_to_write_ratio=0.04,
        )
        is None
    )

    # Default 80-frame floor still applies on non-high-discount (ratio=0.25)
    # and smaller-window (200k) routes.
    assert (
        stale_flush_reason(
            _frames(STALE_FLUSH_ECONOMIC_MIN_FRAMES),
            context_window=1_000_000,
            max_frames=180,
            max_request_images=200,
            cache_read_to_write_ratio=0.25,
        )
        == "stale_frames_economic"
    )
    assert (
        stale_flush_reason(
            _frames(STALE_FLUSH_ECONOMIC_MIN_FRAMES - 1),
            context_window=1_000_000,
            max_frames=180,
            max_request_images=200,
            cache_read_to_write_ratio=0.25,
        )
        is None
    )

    # 120 stale frames (freed=144,000 tokens) with tiny surviving suffix pays
    # back cleanly within 6.0 turns at ratio=0.04 (25x) -> "stale_frames_economic".
    at_min = _frames(STALE_FLUSH_ECONOMIC_LARGE_WINDOW_MIN_FRAMES)
    assert (
        stale_flush_reason(
            at_min,
            context_window=1_000_000,
            max_frames=180,
            max_request_images=200,
            cache_read_to_write_ratio=0.04,
        )
        == "stale_frames_economic"
    )
    with caplog.at_level(logging.DEBUG, logger="local_operator.compaction.pruning"):
        assert (
            stale_flush_due(
                at_min,
                context_window=1_000_000,
                max_frames=180,
                max_request_images=200,
                cache_read_to_write_ratio=0.05,
            )
            is True
        )
    assert any("reason=stale_frames_economic" in r.getMessage() for r in caplog.records)

    # Heavy text BEFORE earliest_victim IS rewritten (providers without a frozen
    # marker right before earliest_victim invalidate back to system[-1]), so
    # economic flush MUST defer when pre-victim history is heavy!
    with_heavy_prefix = [
        Message.user("prefix " * 80_000),
        *_frames(STALE_FLUSH_ECONOMIC_LARGE_WINDOW_MIN_FRAMES),
    ]
    assert (
        stale_flush_reason(
            with_heavy_prefix,
            context_window=1_000_000,
            max_frames=180,
            max_request_images=200,
            cache_read_to_write_ratio=0.05,
        )
        is None
    )

    # Hidden server-retained thinking tokens (captured via
    # ``measured_conversation_tokens``) floor surviving rewrite tokens so an
    # expensive thinking-heavy history defers instead of triggering unprofitable
    # cache rewrites (50 stale frames = 60,000 freed vs 100,000 wire growth
    # -> 40,000 surviving * 25 / 60,000 = 16.67 turns > 14.0).
    assert (
        stale_flush_reason(
            at_min,
            context_window=1_000_000,
            max_frames=180,
            max_request_images=200,
            cache_read_to_write_ratio=0.04,
            measured_conversation_tokens=100_000,
        )
        is None
    )
    # A thin pure-GUI history with matching low wire growth still flushes cleanly
    # (80,000 wire - 60,000 freed = 20,000 surviving * 25 / 60,000 = 8.33 <= 10.0).
    assert (
        stale_flush_reason(
            at_min,
            context_window=1_000_000,
            max_frames=180,
            max_request_images=200,
            cache_read_to_write_ratio=0.04,
            measured_conversation_tokens=80_000,
        )
        == "stale_frames_economic"
    )

    # Gen 16 / Gen 19A / Gen 20D / Gen 29 P1.2: OpenAI vision calibration
    # (1,140 tok/img fallback vs 1,200 Anthropic) on both direct OpenAI and
    # OpenRouter openai/* routes:
    # (a) Heavy surviving history (82 stale frames = 93,480 freed vs 150,000
    #     wire -> 56,520 surviving * 25 / 93,480 = 15.12 turns > 10.0) defers!
    # (b) At 50 stale frames (freed=57,000 >= 35,000): 95,000 wire growth
    #     (38,000 surviving -> 16.67 turns > 10.0) defers, whereas 70,000 wire
    #     growth (13,000 surviving -> 5.70 turns <= 10.0) flushes cleanly!
    for openai_model in (
        types.SimpleNamespace(provider="openrouter", model_id="openai/gpt-6.2-sol"),
        types.SimpleNamespace(provider="openai", model_id="gpt-6.2-sol"),
    ):
        assert (
            stale_flush_reason(
                _frames(82),
                context_window=1_050_000,
                max_frames=180,
                max_request_images=200,
                model=openai_model,
                cache_read_to_write_ratio=0.04,
                measured_conversation_tokens=150_000,
            )
            is None
        )
        assert (
            stale_flush_reason(
                at_min,
                context_window=1_050_000,
                max_frames=180,
                max_request_images=200,
                model=openai_model,
                cache_read_to_write_ratio=0.04,
                measured_conversation_tokens=95_000,
            )
            is None
        )
        assert (
            stale_flush_reason(
                at_min,
                context_window=1_050_000,
                max_frames=180,
                max_request_images=200,
                model=openai_model,
                cache_read_to_write_ratio=0.04,
                measured_conversation_tokens=70_000,
            )
            == "stale_frames_economic"
        )
        # Hard max_frames ceiling still protects against genuine unbounded bloat.
        assert (
            stale_flush_reason(
                _frames(180),
                context_window=1_050_000,
                max_frames=180,
                max_request_images=200,
                model=openai_model,
                cache_read_to_write_ratio=0.04,
                measured_conversation_tokens=200_000,
            )
            == "stale_frames"
        )

    # Heavy surviving text AFTER earliest_victim pushes breakeven > 6.0 turns -> defers!
    with_heavy_suffix = _frames(STALE_FLUSH_ECONOMIC_LARGE_WINDOW_MIN_FRAMES)
    with_heavy_suffix.insert(1, Message.assistant("context " * 50_000))
    assert (
        stale_flush_reason(
            with_heavy_suffix,
            context_window=1_000_000,
            max_frames=180,
            max_request_images=200,
            cache_read_to_write_ratio=0.05,
        )
        is None
    )

    # If that heavy text is a SUPERSEDED read (blanked in the same flush), its
    # tokens do NOT survive the rewrite -> economic flush still fires (even when
    # measured_conversation_tokens includes that superseded read)!
    old_big_read = Message(
        role="tool",
        tool_call_id="big-old",
        tool_name="read",
        content=[TextContent(text="context " * 50_000)],
        provider_payload={"details": {"path": "/repo/huge.log"}},
    )
    new_small_read = Message(
        role="tool",
        tool_call_id="big-new",
        tool_name="read",
        content=[TextContent(text="fresh short")],
        provider_payload={"details": {"path": "/repo/huge.log"}},
    )
    with_superseded_heavy = _frames(STALE_FLUSH_ECONOMIC_LARGE_WINDOW_MIN_FRAMES)
    with_superseded_heavy.insert(1, old_big_read)
    with_superseded_heavy.append(new_small_read)
    # 50 stale frames (60k) + superseded old_big_read (50k) + ~10k surviving = 120k wire.
    # Without subtracting the superseded read, surviving would be 60k (20 turns > 14.0 -> None);
    # with subtraction, surviving is ~10k (~3.3 turns <= 14.0 -> fires!).
    assert (
        stale_flush_reason(
            with_superseded_heavy,
            context_window=1_000_000,
            max_frames=180,
            max_request_images=200,
            max_text_bytes=1_000_000,
            cache_read_to_write_ratio=0.05,
            measured_conversation_tokens=120_000,
        )
        == "stale_frames_economic"
    )

    # Omitted or invalid ratios skip economic check (backward compatible).
    for bad_ratio in (None, 0.0, -0.05, 1.01, float("nan"), float("inf")):
        assert (
            stale_flush_reason(
                at_min,
                context_window=1_000_000,
                max_frames=180,
                max_request_images=200,
                cache_read_to_write_ratio=bad_ratio,
            )
            is None
        )

    # Hard max_frames ceiling still takes precedence over stale_frames_economic.
    assert (
        stale_flush_reason(
            _frames(24),
            context_window=1_000_000,
            max_frames=24,
            cache_read_to_write_ratio=0.05,
        )
        == "stale_frames"
    )


def test_oversized_supersede_respects_high_discount_cache_ratio() -> None:
    """On high-discount prompt-cache routes (``cache_read_to_write_ratio <= 0.10``),
    ``prune_tool_outputs`` refuses to break a warm sent prefix mid-turn unless
    ``victim_tokens >= max(64_000, int(suffix_tokens[i] * 0.5 / ratio))``, while
    preserving legacy behavior when the ratio is omitted or > 0.10."""
    from local_operator.compaction.pruning import (
        OVERSIZED_SUPERSEDE_HIGH_DISCOUNT_MIN_TOKENS,
    )

    assert OVERSIZED_SUPERSEDE_HIGH_DISCOUNT_MIN_TOKENS == 64_000

    def _history(victim_words: int, suffix_words: int) -> list[Message]:
        victim = Message(
            role="tool",
            tool_call_id="read-1",
            tool_name="read",
            content=[TextContent(text="token " * victim_words)],
            provider_payload={"details": {"path": "/repo/big.log"}},
        )
        tail_msg = Message.assistant("word " * suffix_words)
        newer = Message(
            role="tool",
            tool_call_id="read-2",
            tool_name="read",
            content=[TextContent(text="fresh short")],
            provider_payload={"details": {"path": "/repo/big.log"}},
        )
        # Trailing assistant message puts ``victim`` inside the sent prefix.
        return [Message.user("inspect"), victim, tail_msg, newer, Message.assistant("ack")]

    # 1. ~15k-token victim over ~4k-token suffix:
    #    - Legacy (ratio=None) and low-discount (ratio=0.25): supersedes warm prefix.
    #    - High-discount 25x (ratio=0.04): requires max(64_000, int(4k * 12.5)) = 64_000.
    for ratio in (None, 0.25):
        msgs = _history(victim_words=15_000, suffix_words=4_000)
        _, changed = prune_tool_outputs(msgs, NOW, ACTIVE, cache_read_to_write_ratio=ratio)
        assert changed is True
        assert msgs[1].text == SUPERSEDED_NOTICE

    msgs_hd_small = _history(victim_words=15_000, suffix_words=4_000)
    _, changed_hd_small = prune_tool_outputs(
        msgs_hd_small, NOW, ACTIVE, cache_read_to_write_ratio=0.04
    )
    assert changed_hd_small is False
    assert msgs_hd_small[1].text != SUPERSEDED_NOTICE

    # 2. ~70k-token victim over ~4k-token suffix on 25x route (threshold 64_000): supersedes!
    msgs_hd_huge = _history(victim_words=70_000, suffix_words=4_000)
    _, changed_hd_huge = prune_tool_outputs(
        msgs_hd_huge, NOW, ACTIVE, cache_read_to_write_ratio=0.04
    )
    assert changed_hd_huge is True
    assert msgs_hd_huge[1].text == SUPERSEDED_NOTICE

    # 3. ~70k-token victim over ~10k-token suffix on 25x route
    #    (threshold = max(64_000, int(10_000 * 0.5 / 0.04)) = 125_000): preserved!
    msgs_hd_heavy_suffix = _history(victim_words=70_000, suffix_words=10_000)
    _, changed_heavy = prune_tool_outputs(
        msgs_hd_heavy_suffix, NOW, ACTIVE, cache_read_to_write_ratio=0.04
    )
    assert changed_heavy is False
    assert msgs_hd_heavy_suffix[1].text != SUPERSEDED_NOTICE

    # 4. Invalid ratios degrade safely to legacy threshold without dividing by zero.
    for bad_ratio in (0.0, -0.05, float("nan"), float("inf")):
        msgs_bad = _history(victim_words=15_000, suffix_words=4_000)
        _, changed_bad = prune_tool_outputs(
            msgs_bad, NOW, ACTIVE, cache_read_to_write_ratio=bad_ratio
        )
        assert changed_bad is True
