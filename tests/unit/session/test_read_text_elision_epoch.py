"""Wire-epoch duplicate text ``read`` elision: prefix-cache stability and rematerialization."""

from __future__ import annotations

import json
import time

import pytest

from local_operator.compaction import api as compaction_api
from local_operator.compaction.api import CompactionSettings
from local_operator.harness.types import (
    AgentMessage,
    ImageContent,
    Message,
    ModelSpec,
    StreamEndEvent,
    StreamTextDelta,
    StreamToolCallDelta,
    TextContent,
    Usage,
)
from local_operator.session.session import (
    DUPLICATE_READ_TEXT_MIN_CHARS,
    DUPLICATE_READ_TEXT_NOTICE_TEMPLATE,
    Session,
)
from local_operator.session.transcript import Transcript
from local_operator.tools.builtin import build_read_tool

VISION_MODEL = ModelSpec(provider="test", model_id="sees", context_window=100_000)
TEXT_ONLY_MODEL = ModelSpec(
    provider="test", model_id="text-only", context_window=100_000, supports_images=False
)


class _ScriptedStream:
    def __init__(self, replies: list[str] | None = None) -> None:
        self.replies = list(replies or ["ok"])
        self.requests: list[object] = []

    def __call__(self, request, signal):
        self.requests.append(request)
        idx = len(self.requests) - 1
        reply = self.replies[idx] if idx < len(self.replies) else "ok"

        async def gen():
            yield StreamTextDelta(delta=reply)
            yield StreamEndEvent(stop_reason="stop")

        return gen()


def _make_session(tmp_path, *, model: ModelSpec = VISION_MODEL, tools=None, stream=None) -> Session:
    return Session(
        model=model,
        stream_fn=stream or _ScriptedStream(),
        tools=tools or [],
        transcript=Transcript(tmp_path / "sess"),
        system_blocks_provider=lambda: ["stable"],
        compaction_settings=CompactionSettings(keep_recent_tokens=3_000),
    )


def _read_msg(
    msg_id: str,
    *,
    path: str | None = "/work/report.txt",
    text: str,
    tool_name: str = "read",
    details_extra: dict | None = None,
    is_error: bool = False,
    pruned: bool = False,
) -> Message:
    details: dict = {}
    if path is not None:
        details["path"] = path
    if details_extra:
        details.update(details_extra)
    payload: dict = {"details": details}
    if pruned:
        payload["pruned"] = True
    return Message(
        id=msg_id,
        role="tool",
        tool_call_id=f"tc-{msg_id}",
        tool_name=tool_name,
        is_error=is_error,
        content=[TextContent(text=text)],
        provider_payload=payload,
    )


@pytest.mark.asyncio
async def test_duplicate_read_text_elision_prefix_identity_and_compaction_rematerialization(
    tmp_path,
) -> None:
    """Real multi-turn Session loop with the built-in ``read`` tool:

    - Turn 1: reads ``report.txt`` (> 1,200 chars) -> sent verbatim.
    - Turn 2: re-reads identical ``report.txt`` -> elided to concise pointer on wire,
      preserving ``tool_call_id`` and metadata, with prefix byte-identical to Turn 1.
    - Turn 3: reads ``report.txt`` range ``1-40`` -> sent verbatim (different range),
      while Turn 2 stays frozen-elided (prefix byte-identical to Turn 2!).
    - Turn 4: after ``report.txt`` is edited on disk, reads ``report.txt`` -> sent
      verbatim (content SHA changed), while prefix stays byte-identical to Turn 3.
    - Durable history and transcript retain full canonical text for every turn.
    - After compaction drops the Turn 1 anchor, Turn 2 rematerializes canonical text.
    """
    target = tmp_path / "report.txt"
    lines_v1 = [f"row {i:03d}: alpha beta gamma delta epsilon zeta eta theta" for i in range(60)]
    target.write_text("\n".join(lines_v1) + "\n", encoding="utf-8")
    assert len(target.read_text(encoding="utf-8")) > DUPLICATE_READ_TEXT_MIN_CHARS

    read_tool = build_read_tool()

    class MultiReadStream:
        def __init__(self) -> None:
            self.sent_messages: list[list[Message]] = []
            self.calls = [
                {"path": str(target)},
                {"path": str(target)},
                {"path": str(target), "range": "1-40"},
                {"path": str(target)},
            ]

        def __call__(self, request, signal):
            self.sent_messages.append([m.model_copy(deep=True) for m in request.messages])
            step = len(self.sent_messages)

            async def gen():
                if step == 4:
                    # Modify the file before the 4th read call executes.
                    updated = list(lines_v1)
                    updated[5] = "row 005: UPDATED VALUE ON DISK"
                    target.write_text("\n".join(updated) + "\n", encoding="utf-8")
                if step <= len(self.calls):
                    yield StreamToolCallDelta(
                        index=0,
                        id=f"call-r{step}",
                        name="read",
                        argument_delta=json.dumps(self.calls[step - 1]),
                    )
                    yield StreamEndEvent(
                        stop_reason="toolUse",
                        usage=Usage(input_tokens=4_000, output_tokens=20, context_tokens=4_000),
                    )
                else:
                    yield StreamTextDelta(delta="all four reads inspected")
                    yield StreamEndEvent(
                        stop_reason="endTurn",
                        usage=Usage(input_tokens=5_000, output_tokens=20, context_tokens=5_000),
                    )

            return gen()

    stream = MultiReadStream()
    session = Session(
        model=VISION_MODEL,
        stream_fn=stream,
        tools=[read_tool],
        cwd=str(tmp_path),
        transcript=Transcript(tmp_path / "read-elide-loop"),
        system_blocks_provider=lambda: ["stable"],
        compaction_settings=CompactionSettings(keep_recent_tokens=3_000),
    )
    session._last_provider_request_ms = int(time.time() * 1000)
    expected_notice = DUPLICATE_READ_TEXT_NOTICE_TEMPLATE.format(
        path=str(target), range_label="full"
    )
    try:
        await session.prompt("inspect report.txt repeatedly")
        assert len(stream.sent_messages) == 5

        # Request 2 (after T1): full text sent verbatim.
        req2 = stream.sent_messages[1]
        req2_tools = [m for m in req2 if m.role == "tool"]
        assert len(req2_tools) == 1
        assert "row 005: alpha beta" in req2_tools[0].text
        assert len(req2_tools[0].text) >= DUPLICATE_READ_TEXT_MIN_CHARS

        # Request 3 (after T2 identical read): prefix byte-identical to req2;
        # T2 elided on wire while preserving tool_call_id & provider_payload.
        req3 = stream.sent_messages[2]
        req3_tools = [m for m in req3 if m.role == "tool"]
        assert len(req3_tools) == 2
        assert [m.model_dump() for m in req3[: len(req2)]] == [m.model_dump() for m in req2]
        assert req3_tools[1].tool_call_id == "call-r2"
        assert req3_tools[1].text == expected_notice
        assert (req3_tools[1].provider_payload or {}).get("details", {}).get("path") == str(target)

        # Request 4 (after T3 ranged read): prefix byte-identical to req3 (T2 stays elided!),
        # T3 ships full range text.
        req4 = stream.sent_messages[3]
        req4_tools = [m for m in req4 if m.role == "tool"]
        assert len(req4_tools) == 3
        assert [m.model_dump() for m in req4[: len(req3)]] == [m.model_dump() for m in req3]
        assert req4_tools[1].text == expected_notice
        assert "row 000: alpha beta" in req4_tools[2].text

        # Request 5 (after T4 modified file read): prefix byte-identical to req4,
        # T4 ships full updated text.
        req5 = stream.sent_messages[4]
        req5_tools = [m for m in req5 if m.role == "tool"]
        assert len(req5_tools) == 4
        assert [m.model_dump() for m in req5[: len(req4)]] == [m.model_dump() for m in req4]
        assert req5_tools[1].text == expected_notice
        assert "UPDATED VALUE ON DISK" in req5_tools[3].text

        # Canonical history and durable transcript retain full text on T2!
        canonical_tools = [
            m for m in session._context.messages if isinstance(m, Message) and m.role == "tool"
        ]
        assert len(canonical_tools) == 4
        assert "row 005: alpha beta" in canonical_tools[1].text
        replayed = [
            m
            for m in Transcript(session._transcript.directory).build_llm_history()
            if isinstance(m, Message) and m.role == "tool"
        ]
        assert len(replayed) == 4
        assert "row 005: alpha beta" in replayed[1].text

        # Real compaction commit clears _duplicate_read_text_wire_elisions and
        # rematerializes any surviving duplicate read whose prior anchor compacted out.
        assert session._duplicate_read_text_wire_elisions
        session._compaction_settings = CompactionSettings(keep_recent_tokens=500)
        outcome = await session.compact_now()
        assert outcome.ran is True
        assert not session._duplicate_read_text_wire_elisions

        # Direct check: keeping only T2 after compaction epoch reset rematerializes full text.
        session._context.messages = [Message.user("summary"), canonical_tools[1]]
        post_compact = session._render_history(list(session._context.messages), read_only=True)
        assert "row 005: alpha beta" in post_compact[-1].text
    finally:
        await session.dispose()


@pytest.mark.asyncio
async def test_duplicate_read_text_elision_exclusions_thresholds_and_normalization(
    tmp_path,
) -> None:
    """Verify every negative control & boundary condition:

    - Short read (< 1,200 chars) stays verbatim; >= 1,200 chars elides.
    - ``skill://``, ``guide://``, ``spill://``, ``memory://`` (via ``details.url`` OR
      ``details.path``) are NEVER elided.
    - Error results (``is_error=True``), image reads, and non-read tools are NEVER elided.
    - Already-sent duplicates (``index < sent_end``) are NEVER retroactively elided.
    - Non-consecutive content change (v1 -> v2 -> v1) sends the second v1 verbatim.
    - Normalized paths (``/work/sub/../a.txt`` == ``/work/a.txt``), ``read_file``,
      and text-only models all work identically.
    """
    big_a = "A" * DUPLICATE_READ_TEXT_MIN_CHARS
    big_b = "B" * DUPLICATE_READ_TEXT_MIN_CHARS
    short_a = "A" * (DUPLICATE_READ_TEXT_MIN_CHARS - 1)

    session = _make_session(tmp_path / "exclusions", model=TEXT_ONLY_MODEL)
    try:
        # 1. Threshold: 1,199 chars stays verbatim; 1,200 chars elides (even on text-only model!).
        s1 = _read_msg("s1", path="/work/short.txt", text=short_a)
        s2 = _read_msg("s2", path="/work/short.txt", text=short_a)
        out_short = session._render_history(
            [Message.user("u"), Message.assistant("a1"), s1, Message.assistant("a2"), s2],
            read_only=True,
        )
        assert out_short[4].text == short_a

        # 2. Path normalization + read_file tool name + offset/limit range key.
        p1 = _read_msg(
            "p1",
            path="/work/sub/../notes.txt",
            text=big_a,
            tool_name="read_file",
            details_extra={"offset": 10, "limit": 50},
        )
        p2 = _read_msg(
            "p2",
            path="/work/notes.txt",
            text=big_a,
            tool_name="read_file",
            details_extra={"offset": 10, "limit": 50},
        )
        p3_diff_offset = _read_msg(
            "p3",
            path="/work/notes.txt",
            text=big_a,
            tool_name="read_file",
            details_extra={"offset": 60, "limit": 50},
        )
        snap_before = dict(session._duplicate_read_text_wire_elisions)
        out_norm = session._render_history(
            [
                Message.user("u"),
                Message.assistant("a1"),
                p1,
                Message.assistant("a2"),
                p2,
                p3_diff_offset,
            ],
            read_only=True,
        )
        assert session._duplicate_read_text_wire_elisions == snap_before
        assert out_norm[4].text == DUPLICATE_READ_TEXT_NOTICE_TEMPLATE.format(
            path="/work/notes.txt", range_label="offset=10, limit=50"
        )
        assert out_norm[5].text == big_a

        # 3. Internal URI schemes: NEVER elided whether in details["url"] or details["path"],
        #    nor when a shaped on-disk guide carries both details["path"] and details["url"].
        for scheme in ("skill://foo/SKILL.md", "guide://delivery", "spill://abc123", "memory://m1"):
            u1 = _read_msg(f"u1-{scheme}", path=None, text=big_a, details_extra={"url": scheme})
            u2 = _read_msg(f"u2-{scheme}", path=None, text=big_a, details_extra={"url": scheme})
            out_u = session._render_history(
                [Message.user("u"), Message.assistant("a1"), u1, Message.assistant("a2"), u2],
                read_only=True,
            )
            assert out_u[4].text == big_a, f"{scheme} in details.url must not elide"

            k1 = _read_msg(f"k1-{scheme}", path=scheme, text=big_a)
            k2 = _read_msg(f"k2-{scheme}", path=scheme, text=big_a)
            out_k = session._render_history(
                [Message.user("u"), Message.assistant("a1"), k1, Message.assistant("a2"), k2],
                read_only=True,
            )
            assert out_k[4].text == big_a, f"{scheme} in details.path must not elide"

        shaped1 = _read_msg(
            "sh1",
            path="/work/SKILL.md",
            text=big_a,
            details_extra={"url": "skill://demo/SKILL.md"},
        )
        shaped2 = _read_msg(
            "sh2",
            path="/work/SKILL.md",
            text=big_a,
            details_extra={"url": "skill://demo/SKILL.md"},
        )
        out_shaped = session._render_history(
            [Message.user("u"), Message.assistant("a1"), shaped1, Message.assistant("a2"), shaped2],
            read_only=True,
        )
        assert out_shaped[4].text == big_a

        # 4. Error result, image-bearing read, and non-read tool: NEVER elided.
        anchor = _read_msg("anc", path="/work/f.txt", text=big_a)
        err_dup = _read_msg("err", path="/work/f.txt", text=big_a, is_error=True)
        out_err = session._render_history(
            [Message.user("u"), Message.assistant("a1"), anchor, Message.assistant("a2"), err_dup],
            read_only=True,
        )
        assert out_err[4].text == big_a

        img_read_1 = Message(
            id="ir1",
            role="tool",
            tool_call_id="tc-ir1",
            tool_name="read",
            content=[
                TextContent(text=big_a),
                ImageContent(data="AAAA", mime_type="image/png", source_sha256="1" * 64),
            ],
            provider_payload={"details": {"path": "/work/chart.png"}},
        )
        img_read_2 = Message(
            id="ir2",
            role="tool",
            tool_call_id="tc-ir2",
            tool_name="read",
            content=[
                TextContent(text=big_a),
                ImageContent(data="BBBB", mime_type="image/png", source_sha256="2" * 64),
            ],
            provider_payload={"details": {"path": "/work/chart.png"}},
        )
        out_img = session._render_history(
            [
                Message.user("u"),
                Message.assistant("a1"),
                img_read_1,
                Message.assistant("a2"),
                img_read_2,
            ],
            read_only=True,
        )
        assert any(isinstance(b, TextContent) and b.text == big_a for b in out_img[4].content)

        bash1 = _read_msg("b1", path="/work/f.txt", text=big_a, tool_name="bash")
        bash2 = _read_msg("b2", path="/work/f.txt", text=big_a, tool_name="bash")
        out_bash = session._render_history(
            [Message.user("u"), Message.assistant("a1"), bash1, Message.assistant("a2"), bash2],
            read_only=True,
        )
        assert out_bash[4].text == big_a

        # 5. Already-sent duplicate (index < sent_end): NEVER retroactively elided.
        sent_dup = _read_msg("sent-dup", path="/work/f.txt", text=big_a)
        out_sent = session._render_history(
            [
                Message.user("u"),
                Message.assistant("a1"),
                anchor,
                Message.assistant("a2"),
                sent_dup,
                Message.assistant("a3"),
            ],
            read_only=True,
        )
        assert out_sent[4].text == big_a

        # 6. Non-consecutive content change (v1 -> v2 -> v1): second v1 ships verbatim!
        v1 = _read_msg("v1", path="/work/evolve.txt", text=big_a)
        v2 = _read_msg("v2", path="/work/evolve.txt", text=big_b)
        v1_again = _read_msg("v1-again", path="/work/evolve.txt", text=big_a)
        out_evolve = session._render_history(
            [
                Message.user("u"),
                Message.assistant("a1"),
                v1,
                Message.assistant("a2"),
                v2,
                Message.assistant("a3"),
                v1_again,
            ],
            read_only=True,
        )
        assert out_evolve[6].text == big_a
    finally:
        await session.dispose()


@pytest.mark.asyncio
async def test_duplicate_read_text_anchor_pruning_chain_rematerialization_and_sweep_reconciliation(
    tmp_path,
) -> None:
    """Anchor-pruning & stale-output sweep invariants:

    1. Direct history trim removing anchor ``r1`` rematerializes ``r2`` ONCE while
       keeping ``r3`` elided (and forward-only: a later identical read never keeps
       ``r2`` elided when no prior anchor survives).
    2. Sweeping superseded ``r1 (v1) -> r2 (v1, elided) -> r3 (v2)`` prunes BOTH
       ``r1`` and ``r2`` in canonical history and transcript (no stale resurrection).
    3. Sweeping unchanged chain ``r1 (v1) -> r2 (v1, elided) -> r3 (v1, elided)``
       prunes ``r1`` & ``r2`` while rematerializing ONLY newest ``r3``.
    4. Sweeping ``r1 (range 1-40) -> r2 (range 1-40, elided) -> r3 (full)`` prunes
       BOTH ``r1`` and ``r2`` because ``r3`` supersedes earlier ranges.
    """
    big_v1 = ("line v1 " * 250).strip()
    big_v2 = ("line v2 " * 250).strip()
    assert len(big_v1) >= DUPLICATE_READ_TEXT_MIN_CHARS

    # --- 1. Direct trim & forward-only rematerialization ---
    sess_trim = _make_session(tmp_path / "trim")
    try:
        r1 = _read_msg("r1", path="/work/chain.txt", text=big_v1)
        r2 = _read_msg("r2", path="/work/chain.txt", text=big_v1)
        r3 = _read_msg("r3", path="/work/chain.txt", text=big_v1)
        h: list[AgentMessage] = [
            Message.user("u"),
            Message.assistant("a1"),
            r1,
            Message.assistant("a2"),
            r2,
        ]
        assert "[unchanged:" in sess_trim._render_history(h)[4].text
        h.extend([Message.assistant("a3"), r3])
        out_full = sess_trim._render_history(h)
        assert "[unchanged:" in out_full[4].text
        assert "[unchanged:" in out_full[6].text

        # Drop r1: r2 rematerializes canonical text, r3 stays elided via surviving r2!
        trimmed: list[AgentMessage] = [
            Message.user("u"),
            Message.assistant("a2"),
            r2,
            Message.assistant("a3"),
            r3,
        ]
        out_trim = sess_trim._render_history(trimmed)
        assert out_trim[2].text == big_v1
        assert "[unchanged:" in out_trim[4].text

        # Forward-only check: if r1 is pruned in place, r2 MUST rematerialize even
        # if a future r4 carries identical content.
        sess_fwd = _make_session(tmp_path / "fwd")
        try:
            f1 = _read_msg("f1", path="/work/fwd.txt", text=big_v1)
            f2 = _read_msg("f2", path="/work/fwd.txt", text=big_v1)
            f4 = _read_msg("f4", path="/work/fwd.txt", text=big_v1)
            sess_fwd._render_history(
                [Message.user("u"), Message.assistant("a1"), f1, Message.assistant("a2"), f2]
            )
            f1_pruned = _read_msg("f1", path="/work/fwd.txt", text="[pruned]", pruned=True)
            out_fwd = sess_fwd._render_history(
                [
                    Message.user("u"),
                    Message.assistant("a1"),
                    f1_pruned,
                    Message.assistant("a2"),
                    f2,
                    Message.assistant("a3"),
                    f4,
                ],
                read_only=True,
            )
            assert out_fwd[4].text == big_v1
        finally:
            await sess_fwd.dispose()
    finally:
        await sess_trim.dispose()

    # --- 2. Sweep superseded r1 (v1) -> r2 (v1, elided) -> r3 (v2) ---
    sess_sup = _make_session(tmp_path / "superseded")
    try:
        m1 = _read_msg("m1", path="/work/a.txt", text=big_v1)
        m2 = _read_msg("m2", path="/work/a.txt", text=big_v1)
        m3 = _read_msg("m3", path="/work/a.txt", text=big_v2)
        h2: list[AgentMessage] = [
            Message.user("u"),
            Message.assistant("a1"),
            m1,
            Message.assistant("a2"),
            m2,
        ]
        assert "[unchanged:" in sess_sup._render_history(h2)[4].text
        h2.extend([Message.assistant("a3"), m3, Message.assistant("done")])
        sess_sup._context.messages = list(h2)
        for msg in h2:
            if isinstance(msg, Message):
                await sess_sup._transcript.append_message(msg)

        sess_sup._last_provider_request_ms = 1
        await sess_sup._sweep_stale_outputs(
            compaction_api, CompactionSettings(), sess_sup._render_for_compaction()
        )
        assert (m1.provider_payload or {}).get("pruned") is True
        assert (m2.provider_payload or {}).get("pruned") is True
        assert not (m3.provider_payload or {}).get("pruned")
        after_render = sess_sup._render_history(sess_sup._context.messages)
        assert big_v1 not in after_render[4].text
        assert after_render[6].text == big_v2
    finally:
        await sess_sup.dispose()

    # --- 3. Sweep unchanged chain c1 -> c2 (elided) -> c3 (elided) ---
    sess_chain = _make_session(tmp_path / "chain_sweep")
    try:
        c1 = _read_msg("c1", path="/work/c.txt", text=big_v1)
        c2 = _read_msg("c2", path="/work/c.txt", text=big_v1)
        c3 = _read_msg("c3", path="/work/c.txt", text=big_v1)
        hc: list[AgentMessage] = [
            Message.user("u"),
            Message.assistant("a1"),
            c1,
            Message.assistant("a2"),
            c2,
        ]
        assert "[unchanged:" in sess_chain._render_history(hc)[4].text
        hc.extend([Message.assistant("a3"), c3])
        assert "[unchanged:" in sess_chain._render_history(hc)[6].text
        hc.append(Message.assistant("done"))
        sess_chain._context.messages = list(hc)
        for msg in hc:
            if isinstance(msg, Message):
                await sess_chain._transcript.append_message(msg)

        sess_chain._last_provider_request_ms = 1
        await sess_chain._sweep_stale_outputs(
            compaction_api, CompactionSettings(), sess_chain._render_for_compaction()
        )
        assert (c1.provider_payload or {}).get("pruned") is True
        assert (c2.provider_payload or {}).get("pruned") is True
        assert not (c3.provider_payload or {}).get("pruned")
        rendered_c = sess_chain._render_history(sess_chain._context.messages)
        assert rendered_c[6].text == big_v1
    finally:
        await sess_chain.dispose()

    # --- 4. Sweep ranged r1 (1-40) -> r2 (1-40, elided) -> r3 (full) ---
    sess_rng = _make_session(tmp_path / "range_sweep")
    try:
        g1 = _read_msg("g1", path="/work/g.txt", text=big_v1, details_extra={"range": "1-40"})
        g2 = _read_msg("g2", path="/work/g.txt", text=big_v1, details_extra={"range": "1-40"})
        g3 = _read_msg("g3", path="/work/g.txt", text=big_v2)
        hg: list[AgentMessage] = [
            Message.user("u"),
            Message.assistant("a1"),
            g1,
            Message.assistant("a2"),
            g2,
        ]
        assert "[unchanged:" in sess_rng._render_history(hg)[4].text
        hg.extend([Message.assistant("a3"), g3, Message.assistant("done")])
        sess_rng._context.messages = list(hg)
        for msg in hg:
            if isinstance(msg, Message):
                await sess_rng._transcript.append_message(msg)

        sess_rng._last_provider_request_ms = 1
        await sess_rng._sweep_stale_outputs(
            compaction_api, CompactionSettings(), sess_rng._render_for_compaction()
        )
        assert (g1.provider_payload or {}).get("pruned") is True
        assert (g2.provider_payload or {}).get("pruned") is True
        assert not (g3.provider_payload or {}).get("pruned")
    finally:
        await sess_rng.dispose()
