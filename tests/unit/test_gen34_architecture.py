"""Gen 34 architecture regression & verification suite.

Covers all 4 Gen 34 pillars:
- Pillar 1: OpenAI Responses ``text.verbosity = "low"`` (GPT-5+/6+ tool-bearing
  Responses/Codex turns, non-clobbering ``text.format`` merge, Meta dialect
  exclusion, 1-shot HTTP 400/422 strip+retry + per-(url, model_id) client latch),
  and scratchpad ``write``/``edit`` re-enablement (>30 lines) + single non-looping
  ``eval`` ``tool(...)`` payload paste allowance + ``eval`` desc <= 505 chars.
- Pillar 2: ``MLT_INVALID_TRACK_SCHEMA`` ``<chain>`` omitted-``in`` false-positive
  fix (while still rejecting missing/invalid/negative ``out``, invalid ``in``,
  ``in >= out``, and ``<producer>`` missing ``in``); Step 2.35 ``warm_verify``
  ``fast_exit`` accounting (syscall-proven zero-deliverable-mutation ``eval``,
  read-only ``bash`` inspection scripts + post-exec mtime/dir-mtime delta,
  threshold ``2``, ``used_fallback_screen=True`` allowed when ``reads >= 2``,
  visual preflight preserved); and LibreOffice 3D/Morph XML 2D-flattening
  non-blocking caveat.
- Pillar 3: Mid-turn archive-extracted baseline backups (``bash`` ``unzip``/``tar``
  with historical 2024 mtimes, ``eval`` ``extractall``, lazy Seam B backup, zero
  self-diff on brand-new agent-authored ``.docx``) + ``.docx`` structural diff;
  expanded ``#5622``-gated ``detect_early_surrender_admissions`` + neutral sandbox
  authorization sentence; and net-neutral Step 2.35 primary-source & measured-
  discrepancy rubric.
- Pillar 4: Late prefix flush guard (``< 360s`` on ``>= 20:1`` caches + closing
  ``_plan_compaction`` pre-sweep bypass while preserving hard ceilings & manual
  ``/compact``) and 2-slot wall-notice consolidation across loop checkpoints and
  harness wall steers (human steers & ``#5622`` uncapped runs 100% immune).
"""

from __future__ import annotations

import base64
import io
import json
import os
import re
import time
import zipfile
from collections.abc import AsyncIterator, Callable
from pathlib import Path
from typing import Any

import httpx
import pytest
from PIL import Image

from local_operator.compaction import pruning
from local_operator.compaction.cutpoint import RENDERED_INJECTION_KEY
from local_operator.evaluation.guest_worker import (
    GuestWorkerConfig,
    build_kickoff_prompt,
)
from local_operator.harness import artifact_integrity as ai
from local_operator.harness import artifact_ledger as al
from local_operator.harness import completion_gate as cg
from local_operator.harness import loop as loop_mod
from local_operator.harness import verifier_preview as vp
from local_operator.harness.loop import AgentLoop, LoopConfig, LoopContext
from local_operator.harness.types import (
    AgentMessage,
    AgentTool,
    ChatRequest,
    ImageContent,
    Message,
    StreamEndEvent,
    StreamEvent,
    StreamTextDelta,
    StreamToolCallDelta,
    StreamUsageEvent,
    TextContent,
    ToolResult,
    Usage,
)
from local_operator.model.configure import ModelSpec
from local_operator.providers.clients import (
    OpenAICompatClient,
    _merge_responses_text_verbosity,
    _supports_responses_text_verbosity,
)
from local_operator.providers.failover import ProviderError
from local_operator.providers.meta_responses import MetaResponsesClient
from local_operator.session.session import Session
from local_operator.session.transcript import Transcript
from local_operator.tools.eval import build_eval_tool

REPO_ROOT = Path(__file__).resolve().parents[2]

VISION_MODEL = ModelSpec(
    provider="anthropic",
    model_id="claude-sonnet-5-5",
    context_window=1_000_000,
    supports_images=True,
    supports_prompt_cache=True,
)
GPT_62_MODEL = ModelSpec(
    provider="openai",
    model_id="gpt-6.2-sol",
    context_window=400_000,
    supports_images=True,
    supports_prompt_cache=True,
    supports_responses_api=True,
    reasoning_effort="high",
    reasoning_efforts=("low", "medium", "high"),
)
OPENROUTER_GPT_62_MODEL = ModelSpec(
    provider="openrouter",
    model_id="openai/gpt-6.2-sol",
    context_window=400_000,
    supports_images=True,
    supports_prompt_cache=True,
    supports_responses_api=True,
    reasoning_effort="high",
    reasoning_efforts=("low", "medium", "high"),
)


def _dummy_tool(name: str = "read") -> AgentTool:
    async def _exec(
        tool_call_id: str,
        _args: dict[str, Any],
        _sig: Any = None,
        _on: Any = None,
        _ctx: Any = None,
    ) -> ToolResult:
        return ToolResult(tool_call_id=tool_call_id, content=[TextContent(text="ok")])

    return AgentTool(
        name=name,
        label=name,
        description=f"Dummy {name} tool",
        parameters={"type": "object", "properties": {"path": {"type": "string"}}},
        execute=_exec,
    )


def _make_png(width: int = 160, height: int = 120) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (width, height), (40, 90, 150)).save(buf, format="PNG")
    return buf.getvalue()


def _text_turn(text: str) -> list[StreamEvent]:
    usage = Usage(
        input_tokens=800,
        output_tokens=60,
        context_tokens=860,
        usd_cost=0.002,
        provider="anthropic",
        model_id="claude-sonnet-5-5",
    )
    return [
        StreamTextDelta(delta=text),
        StreamUsageEvent(usage=usage),
        StreamEndEvent(stop_reason="stop", usage=usage),
    ]


def _tool_turn(name: str, args: dict[str, Any], *, call_id: str) -> list[StreamEvent]:
    usage = Usage(
        input_tokens=800,
        output_tokens=80,
        context_tokens=880,
        usd_cost=0.002,
        provider="anthropic",
        model_id="claude-sonnet-5-5",
    )
    return [
        StreamToolCallDelta(index=0, id=call_id, name=name, argument_delta=json.dumps(args)),
        StreamUsageEvent(usage=usage),
        StreamEndEvent(stop_reason="toolUse", usage=usage),
    ]


class _ForkableStream:
    def __init__(self, handler: Callable[[ChatRequest], list[StreamEvent]]) -> None:
        self._handler = handler

    async def __call__(
        self, request: ChatRequest, _signal: Any = None
    ) -> AsyncIterator[StreamEvent]:
        for ev in self._handler(request):
            yield ev


def _make_docx(
    path: Path,
    *,
    sections: list[tuple[str, list[str]]] | None = None,
    tables: list[list[list[str]]] | None = None,
    embedded_images: int = 0,
    external_image_targets: list[str] | None = None,
) -> Path:
    """Create a minimal valid OOXML ``.docx`` zip archive for structural diff tests."""
    w_ns = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
    a_ns = "http://schemas.openxmlformats.org/drawingml/2006/main"
    r_ns = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"

    body_parts: list[str] = []
    for tbl in tables or []:
        tr_parts: list[str] = []
        for row in tbl:
            tc_parts = [f"<w:tc><w:p><w:r><w:t>{cell}</w:t></w:r></w:p></w:tc>" for cell in row]
            tr_parts.append("<w:tr>" + "".join(tc_parts) + "</w:tr>")
        body_parts.append("<w:tbl>" + "".join(tr_parts) + "</w:tbl>")
    for heading, paragraphs in sections or []:
        body_parts.append(
            f'<w:p><w:pPr><w:pStyle w:val="Heading1"/></w:pPr>'
            f"<w:r><w:t>{heading}</w:t></w:r></w:p>"
        )
        for p_text in paragraphs:
            body_parts.append(f"<w:p><w:r><w:t>{p_text}</w:t></w:r></w:p>")

    for i in range(embedded_images):
        body_parts.append(f'<w:p><w:r><a:blip r:embed="rIdImg{i + 1}"/></w:r></w:p>')

    doc_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        f'<w:document xmlns:w="{w_ns}" xmlns:a="{a_ns}" xmlns:r="{r_ns}">'
        "<w:body>" + "".join(body_parts) + "</w:body></w:document>"
    )

    rel_entries: list[str] = []
    rel_idx = 1
    for i in range(embedded_images):
        rel_entries.append(
            f'<Relationship Id="rIdImg{i + 1}" '
            'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/image" '
            f'Target="media/img{i + 1}.png"/>'
        )
        rel_idx += 1
    for ext_target in external_image_targets or []:
        rel_entries.append(
            f'<Relationship Id="rIdExt{rel_idx}" '
            'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/image" '
            f'Target="{ext_target}" TargetMode="External"/>'
        )
        rel_idx += 1
    rels_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        + "".join(rel_entries)
        + "</Relationships>"
    )

    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("word/document.xml", doc_xml)
        zf.writestr("word/_rels/document.xml.rels", rels_xml)
        for i in range(embedded_images):
            zf.writestr(f"word/media/img{i + 1}.png", _make_png(16, 16))
    return path


def _make_pptx(
    path: Path,
    *,
    slide_xml: str,
    extra_members: dict[str, bytes] | None = None,
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    pres_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<p:presentation xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main" '
        'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">'
        '<p:sldIdLst><p:sldId id="256" r:id="rId1"/></p:sldIdLst>'
        "</p:presentation>"
    )
    pres_rels = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" '
        'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slide" '
        'Target="slides/slide1.xml"/>'
        "</Relationships>"
    )
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("ppt/presentation.xml", pres_xml)
        zf.writestr("ppt/_rels/presentation.xml.rels", pres_rels)
        zf.writestr("ppt/slides/slide1.xml", slide_xml)
        for name, data in (extra_members or {}).items():
            zf.writestr(name, data)
    return path


def _make_odp(path: Path, *, content_xml: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("content.xml", content_xml)
    return path


# ---------------------------------------------------------------------------
# Pillar 1: OpenAI Responses text.verbosity + Scratchpad write/edit
# ---------------------------------------------------------------------------


def test_gen34_p1_supports_responses_text_verbosity_matrix() -> None:
    for positive in (
        "gpt-5",
        "gpt-5.4",
        "gpt-5.4-mini",
        "gpt-5.6-sol",
        "gpt-6.2-sol",
        "gpt-6.2-sol-2026-12-01",
        "openai/gpt-6.2-sol",
        "openai/gpt-5.4:nitro",
        "gpt-5-codex",
        "gpt-10",
    ):
        assert _supports_responses_text_verbosity(positive) is True, positive

    for negative in (
        "gpt-4o",
        "gpt-4.1",
        "gpt-4.5-preview",
        "o1",
        "o3",
        "o3-mini",
        "o4-mini",
        "openai/o3",
        "anthropic/claude-sonnet-5-5",
        "meta/muse-1",
        "deepseek/gpt-5-clone",
        "my-gpt-5",
        "gpt-5x",
        "gpt-5.",
        "gpt-5-",
        "gpt-5..foo",
        "gpt-5--bar",
        "gpt-5.-bar",
        "gpt-5.4-",
        "gpt-5.4.",
        "openai/gpt-6.",
        "",
    ):
        assert _supports_responses_text_verbosity(negative) is False, negative


def test_gen34_p1_responses_body_verbosity_scoping_and_merge() -> None:
    tool = _dummy_tool("read")
    req_with_tools = ChatRequest(
        model=GPT_62_MODEL,
        system_blocks=["sys"],
        messages=[Message.user("hi")],
        tools=[tool],
    )
    req_no_tools = ChatRequest(
        model=GPT_62_MODEL,
        system_blocks=["sys"],
        messages=[Message.user("hi")],
        tools=[],
    )
    req_openrouter = ChatRequest(
        model=OPENROUTER_GPT_62_MODEL,
        system_blocks=["sys"],
        messages=[Message.user("hi")],
        tools=[tool],
    )

    client = OpenAICompatClient("https://api.openai.com/v1", openai_api="responses")
    body = client._build_responses_body(req_with_tools)
    assert body["text"] == {"verbosity": "low"}
    assert body["reasoning"] == {"effort": "high"}
    assert len(body["tools"]) == 1

    codex_body = client._build_codex_responses_body(req_with_tools)
    assert codex_body["text"] == {"verbosity": "low"}
    assert codex_body["reasoning"] == {"effort": "high"}
    assert len(codex_body["tools"]) == 1

    or_client = OpenAICompatClient("https://openrouter.ai/api/v1", openai_api="responses")
    or_body = or_client._build_responses_body(req_openrouter)
    assert or_body["text"] == {"verbosity": "low"}
    assert or_body["reasoning"] == {"effort": "high"}

    # tools=[] omits body["text"] (protects compaction summarizers and plain prose).
    body_no_tools = client._build_responses_body(req_no_tools)
    assert "text" not in body_no_tools

    # Non-clobbering merge preserves caller's text.format and never mutates caller dict.
    caller_text = {"format": {"type": "json_schema", "name": "out"}}
    sample_body: dict[str, Any] = {"text": caller_text}
    _merge_responses_text_verbosity(sample_body, "low")
    assert sample_body["text"] == {
        "format": {"type": "json_schema", "name": "out"},
        "verbosity": "low",
    }
    assert "verbosity" not in caller_text

    # MetaResponsesClient (_meta_responses_dialect=True) NEVER emits text.verbosity.
    meta_client = MetaResponsesClient("https://api.meta.example/v1")
    meta_body = meta_client._build_responses_body(req_with_tools)
    assert "text" not in meta_body


@pytest.mark.asyncio
async def test_gen34_p1_responses_400_verbosity_retry_and_latch() -> None:
    seen_payloads: list[dict[str, Any]] = []

    def _sse_ok() -> bytes:
        events = [
            {"type": "response.created", "response": {"id": "resp_1", "model": "gpt-6.2-sol"}},
            {"type": "response.output_text.delta", "delta": "ok"},
            {
                "type": "response.completed",
                "response": {
                    "id": "resp_1",
                    "usage": {"input_tokens": 10, "output_tokens": 2},
                },
            },
        ]
        return "".join(f"data: {json.dumps(e)}\n\n" for e in events).encode("utf-8")

    def _transport_handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content.decode("utf-8"))
        seen_payloads.append(payload)
        if len(seen_payloads) == 1:
            return httpx.Response(
                400,
                json={"error": {"message": "Unsupported parameter: text.verbosity"}},
            )
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=_sse_ok(),
        )

    http = httpx.AsyncClient(transport=httpx.MockTransport(_transport_handler))
    client = OpenAICompatClient(
        "https://custom-proxy.example/v1",
        http_client=http,
        openai_api="responses",
    )
    req = ChatRequest(
        model=GPT_62_MODEL,
        system_blocks=["sys"],
        messages=[Message.user("hi")],
        tools=[_dummy_tool("read")],
    )
    try:
        # First stream: attempt 1 sends text.verbosity -> 400 -> strips & retries -> 200.
        events1 = [ev async for ev in client.stream(req, api_key="k-test")]
        assert any(isinstance(ev, StreamTextDelta) and ev.delta == "ok" for ev in events1)
        assert len(seen_payloads) == 2
        assert seen_payloads[0].get("text") == {"verbosity": "low"}
        assert "text" not in seen_payloads[1]

        # Second stream on same (url, model_id): latched -> omits text.verbosity immediately.
        events2 = [ev async for ev in client.stream(req, api_key="k-test")]
        assert any(isinstance(ev, StreamTextDelta) and ev.delta == "ok" for ev in events2)
        assert len(seen_payloads) == 3
        assert "text" not in seen_payloads[2]
    finally:
        await http.aclose()

    # HTTP 422 on custom proxy preserves existing text.format while stripping verbosity!
    seen_422: list[dict[str, Any]] = []

    def _transport_422(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content.decode("utf-8"))
        seen_422.append(payload)
        if len(seen_422) == 1:
            return httpx.Response(
                422,
                json={"error": {"message": "Unrecognized field: verbosity"}},
            )
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=_sse_ok(),
        )

    class _WithFormatClient(OpenAICompatClient):
        def _build_responses_body(
            self,
            request: ChatRequest,
            *,
            endpoint: str | None = None,
            scope: str | None = None,
        ) -> dict[str, Any]:
            body = super()._build_responses_body(request, endpoint=endpoint, scope=scope)
            if isinstance(body.get("text"), dict):
                body["text"] = {**body["text"], "format": {"type": "json_object"}}
            return body

    http3 = httpx.AsyncClient(transport=httpx.MockTransport(_transport_422))
    client3 = _WithFormatClient(
        "https://custom-422-proxy.example/v1",
        http_client=http3,
        openai_api="responses",
    )
    try:
        events3 = [ev async for ev in client3.stream(req, api_key="k-test")]
        assert any(isinstance(ev, StreamTextDelta) and ev.delta == "ok" for ev in events3)
        assert len(seen_422) == 2
        assert seen_422[0]["text"] == {"verbosity": "low", "format": {"type": "json_object"}}
        assert seen_422[1]["text"] == {"format": {"type": "json_object"}}
    finally:
        await http3.aclose()

    # Unrelated HTTP 400 error (e.g. context length) does NOT retry.
    unrelated_calls = 0

    def _unrelated_400(_request: httpx.Request) -> httpx.Response:
        nonlocal unrelated_calls
        unrelated_calls += 1
        return httpx.Response(
            400,
            json={"error": {"message": "maximum context length exceeded"}},
        )

    http2 = httpx.AsyncClient(transport=httpx.MockTransport(_unrelated_400))
    client2 = OpenAICompatClient(
        "https://custom-proxy.example/v1",
        http_client=http2,
        openai_api="responses",
    )
    try:
        with pytest.raises(ProviderError):
            async for _ in client2.stream(req, api_key="k-test"):
                pass
        assert unrelated_calls == 1
        assert not client2._responses_text_verbosity_unsupported
    finally:
        await http2.aclose()


def test_gen34_p1_scratchpad_write_edit_and_eval_description_pins(tmp_path: Path) -> None:
    eval_tool = build_eval_tool()
    desc = eval_tool.description
    assert len(desc) <= 505
    assert "variables, imports, and helpers persist across calls" in desc
    assert "Use for Python computation" in desc
    assert ">=3 without max_edge" in desc
    assert "top-level await" in desc
    assert "show_image" in desc
    assert "Prefer over bash" not in desc
    assert "omit comments/re-imports/temp scripts" in desc

    for cv_mode in ("auto", "off"):
        cfg = GuestWorkerConfig(
            instruction="Fill and submit the order form.",
            provider="openai",
            model="gpt-6.2-sol",
            output_dir=str(tmp_path / f"out_{cv_mode}"),
            config_dir=str(tmp_path / f"cfg_{cv_mode}"),
            cwd=str(tmp_path),
            completion_verification=cv_mode,
        )
        kickoff = build_kickoff_prompt(cfg)
        bullets = [ln for ln in kickoff.splitlines() if ln.startswith("- **")]
        assert len(bullets) == 4
        assert sum(len(b.split()) for b in bullets) <= 360
        assert len(kickoff) < 3_300, f"kickoff too large ({cv_mode}): {len(kickoff)} chars"
        assert "concise, single-pass" in kickoff
        assert "and guard lookups against exceptions" in kickoff
        assert "define reusable helpers once in the persistent `eval` kernel" in kickoff
        assert "reserving `write`/`edit` for real workspace deliverables" in kickoff
        assert "Skip `todo` unless >=8 stages" in kickoff
        assert "single non-looping `eval`" in kickoff
        assert "user-provided local/test data and forms are explicitly authorized" in kickoff


# ---------------------------------------------------------------------------
# Pillar 2: MLT <chain> fix, Step 2.35 fast_exit accounting, 3D/Morph caveat
# ---------------------------------------------------------------------------


def test_gen34_p2_mlt_chain_schema_omitted_in_allowed_and_invalid_rejected(
    tmp_path: Path,
) -> None:
    clip = tmp_path / "clip.mp4"
    clip.write_bytes(b"fake-video-bytes")

    # 1. Valid MLT 7+ project with <chain out="..."> omitting in="..." -> 0 findings!
    valid_mlt = tmp_path / "valid.mlt"
    valid_mlt.write_text(
        '<?xml version="1.0" encoding="utf-8"?>'
        '<mlt LC_NUMERIC="C" version="7.22.0" producer="main_bin">'
        '  <chain id="chain0" out="00:00:10.000">'
        f'    <property name="resource">{clip.name}</property>'
        "  </chain>"
        '  <playlist id="playlist0">'
        '    <property name="shotcut:video">1</property>'
        '    <entry producer="chain0" in="00:00:00.000" out="00:00:10.000"/>'
        "  </playlist>"
        '  <tractor id="tractor0" in="00:00:00.000" out="00:00:10.000">'
        '    <property name="shotcut">1</property>'
        '    <track producer="playlist0"/>'
        "  </tractor>"
        "</mlt>",
        encoding="utf-8",
    )
    valid_findings = [
        f for f in ai.check_artifact_integrity(valid_mlt) if f.code == "MLT_INVALID_TRACK_SCHEMA"
    ]
    assert valid_findings == []

    # 2. Invalid <chain> variants: missing out, negative out, invalid in, in==out, in>out.
    bad_chains = [
        '<chain id="c_no_out"><property name="resource">clip.mp4</property></chain>',
        '<chain id="c_neg_out" out="-5"><property name="resource">clip.mp4</property></chain>',
        (
            '<chain id="c_bad_in" in="bogus" out="00:00:10.000">'
            '<property name="resource">clip.mp4</property></chain>'
        ),
        (
            '<chain id="c_eq" in="00:00:10.000" out="00:00:10.000">'
            '<property name="resource">clip.mp4</property></chain>'
        ),
        (
            '<chain id="c_gt" in="00:00:12.000" out="00:00:10.000">'
            '<property name="resource">clip.mp4</property></chain>'
        ),
    ]
    for idx, chain_xml in enumerate(bad_chains):
        bad_mlt = tmp_path / f"bad_chain_{idx}.mlt"
        bad_mlt.write_text(
            '<?xml version="1.0" encoding="utf-8"?>'
            '<mlt LC_NUMERIC="C" version="7.22.0">'
            f"  {chain_xml}"
            '  <playlist id="playlist0">'
            '    <property name="shotcut:video">1</property>'
            '    <entry producer="chain0" in="00:00:00.000" out="00:00:10.000"/>'
            "  </playlist>"
            '  <tractor id="tractor0" in="00:00:00.000" out="00:00:10.000">'
            '    <property name="shotcut">1</property>'
            '    <track producer="playlist0"/>'
            "  </tractor>"
            "</mlt>",
            encoding="utf-8",
        )
        schema_findings = [
            f for f in ai.check_artifact_integrity(bad_mlt) if f.code == "MLT_INVALID_TRACK_SCHEMA"
        ]
        assert len(schema_findings) == 1, f"expected blocking schema finding for {chain_xml}"
        assert schema_findings[0].blocking is True

    # 3. <producer> declaring out without in + untyped playlist STILL blocked.
    bad_prod = tmp_path / "bad_prod.mlt"
    bad_prod.write_text(
        '<?xml version="1.0" encoding="utf-8"?>'
        '<mlt LC_NUMERIC="C" version="7.22.0">'
        '  <producer id="prod0" out="00:00:10.000">'
        f'    <property name="resource">{clip.name}</property>'
        "  </producer>"
        '  <playlist id="playlist0">'
        '    <entry producer="prod0" in="00:00:00.000" out="00:00:10.000"/>'
        "  </playlist>"
        '  <tractor id="tractor0" in="00:00:00.000" out="00:00:10.000">'
        '    <property name="shotcut">1</property>'
        '    <track producer="playlist0"/>'
        "  </tractor>"
        "</mlt>",
        encoding="utf-8",
    )
    prod_findings = [
        f for f in ai.check_artifact_integrity(bad_prod) if f.code == "MLT_INVALID_TRACK_SCHEMA"
    ]
    assert len(prod_findings) == 1
    assert prod_findings[0].affected_count == 2


def test_gen34_p2_fast_exit_eval_and_bash_read_accounting(tmp_path: Path) -> None:
    assert cg.WARM_EVIDENCE_VERIFY_FAST_EXIT_READ_CHECKS == 2

    ws = tmp_path / "ws"
    ws.mkdir()
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    deliverable = ws / "report.txt"
    deliverable.write_text("v1\n", encoding="utf-8")

    ledger = al.ExecutionArtifactLedger(cwd=ws, scratchpad_dir=scratch)
    ledger.record_tool_execution(
        "write",
        {"path": "report.txt"},
        "ok",
        details={"path": str(deliverable)},
    )
    assert ledger.post_last_mutation_read_checks == 0

    # 1. eval writing ONLY to scratchpad (zero deliverable writes) increments read checks!
    scratch_png = scratch / "check.png"
    scratch_png.write_bytes(_make_png())
    ledger.record_tool_execution(
        "eval",
        {"code": f'open({str(scratch_png)!r}, "wb").write(b"png")'},
        "ok",
        details={"written_files": [str(scratch_png)]},
    )
    assert ledger.post_last_mutation_read_checks == 1

    # 2. eval with empty written_files and dynamic open(var) increments read checks!
    ledger.record_tool_execution(
        "eval",
        {"code": 'p = "report.txt"\nprint(open(p).read())'},
        "v1",
        details={"written_files": []},
    )
    assert ledger.post_last_mutation_read_checks == 2

    # 3. eval calling tool(...) resets read checks to 0 (external side effect).
    ledger.record_tool_execution(
        "eval",
        {"code": 'tool("mcp__desktop_actions", actions=[{"type": "click", "x": 1, "y": 1}])'},
        "ok",
        details={"written_files": []},
    )
    assert ledger.post_last_mutation_read_checks == 0

    # 4. eval doing HTTP POST resets read checks to 0.
    ledger.record_tool_execution("read", {"path": "report.txt"}, "v1")
    assert ledger.post_last_mutation_read_checks == 1
    ledger.record_tool_execution(
        "eval",
        {"code": 'import requests\nrequests.post("http://127.0.0.1:8080/api", json={"a": 1})'},
        "ok",
        details={"written_files": []},
    )
    assert ledger.post_last_mutation_read_checks == 0

    # 5. eval writing a workspace deliverable resets read checks to 0.
    ledger.record_tool_execution("read", {"path": "report.txt"}, "v1")
    assert ledger.post_last_mutation_read_checks == 1
    deliverable.write_text("v2 longer\n", encoding="utf-8")
    ledger.record_tool_execution(
        "eval",
        {"code": 'open("report.txt", "w").write("v2 longer\\n")'},
        "ok",
        details={"written_files": [str(deliverable)]},
    )
    assert ledger.post_last_mutation_read_checks == 0

    # 6. Read-only bash inspection scripts (python3 -c, heredoc, ffprobe, sqlite3 SELECT)
    #    with zero workspace mtime/dir-mtime delta increment post_last_mutation_read_checks!
    dir_mtimes = ledger.capture_pre_step_dir_mtimes()
    ledger.record_tool_execution(
        "bash",
        {"command": "python3 -c 'p=\"report.txt\"; print(open(p).read())'"},
        "v2 longer\n[exit_code: 0]",
        details={"exit_code": 0},
        pre_step_dir_mtimes=dir_mtimes,
    )
    assert ledger.post_last_mutation_read_checks == 1

    dir_mtimes = ledger.capture_pre_step_dir_mtimes()
    ledger.record_tool_execution(
        "bash",
        {"command": "python3 - <<'PY'\np = 'report.txt'\nprint(open(p).read())\nPY"},
        "v2 longer\n[exit_code: 0]",
        details={"exit_code": 0},
        pre_step_dir_mtimes=dir_mtimes,
    )
    assert ledger.post_last_mutation_read_checks == 2

    ledger.record_tool_execution(
        "bash",
        {"command": "ffprobe -v error -show_format clip.mp4"},
        "ok\n[exit_code: 0]",
        details={"exit_code": 0},
    )
    assert ledger.post_last_mutation_read_checks == 3

    ledger.record_tool_execution(
        "bash",
        {"command": 'sqlite3 app.db "SELECT count(*) FROM items;"'},
        "5\n[exit_code: 0]",
        details={"exit_code": 0},
    )
    assert ledger.post_last_mutation_read_checks == 4

    # 7. bash python3 -c that actually modifies/creates a deliverable resets to 0!
    dir_mtimes = ledger.capture_pre_step_dir_mtimes()
    new_file = ws / "new_output.txt"
    new_file.write_text("created\n", encoding="utf-8")
    # Ensure directory mtime definitely differs even on coarse FS ticks.
    os.utime(ws, ns=(time.time_ns() + 2_000_000_000, time.time_ns() + 2_000_000_000))
    ledger.record_tool_execution(
        "bash",
        {"command": 'python3 -c \'open("new_output.txt", "w").write("created\\n")\''},
        "ok\n[exit_code: 0]",
        details={"exit_code": 0},
        pre_step_dir_mtimes=dir_mtimes,
    )
    assert ledger.post_last_mutation_read_checks == 0

    # 8. Wave 1 MAJOR-1a: bash Python scripts with DYNAMIC output paths (heredoc or
    #    scratchpad script) MUST fail closed and reset post_last_mutation_read_checks
    #    even when cwd dir_mtime does not advance (subdirectory write / in-place overwrite).
    sub = ws / "sub"
    sub.mkdir()
    for dynamic_cmd in (
        "python3 - <<'PY'\nfrom pathlib import Path\n"
        "p = Path('sub') / 'created.csv'\np.write_text('a,b\\n1,2\\n')\nPY",
        "python3 - <<'PY'\nout = 'sub/out.txt'\nwith open(out, 'w') as f: f.write('hi')\nPY",
        "python3 - <<'PY'\nimport shutil\ndst = 'sub/copy.txt'\nshutil.copy('report.txt', dst)\nPY",
        "python3 - <<'PY'\nimport zipfile\nout = 'sub/archive.zip'\n"
        "zipfile.ZipFile(out, 'w').close()\nPY",
    ):
        ledger.record_tool_execution("read", {"path": "report.txt"}, "v2")
        assert ledger.post_last_mutation_read_checks == 1
        dir_mtimes = ledger.capture_pre_step_dir_mtimes()
        ledger.record_tool_execution(
            "bash",
            {"command": dynamic_cmd},
            "ok\n[exit_code: 0]",
            details={"exit_code": 0},
            pre_step_dir_mtimes=dir_mtimes,
        )
        assert ledger.post_last_mutation_read_checks == 0, dynamic_cmd

    builder_py = scratch / "build_doc.py"
    builder_py.write_text("out = 'sub/nested.docx'\nwb.save(out)\n", encoding="utf-8")
    ledger.record_tool_execution("read", {"path": "report.txt"}, "v2")
    assert ledger.post_last_mutation_read_checks == 1
    dir_mtimes = ledger.capture_pre_step_dir_mtimes()
    ledger.record_tool_execution(
        "bash",
        {"command": f"python3 {builder_py}"},
        "ok\n[exit_code: 0]",
        details={"exit_code": 0},
        pre_step_dir_mtimes=dir_mtimes,
    )
    assert ledger.post_last_mutation_read_checks == 0

    # Static temp/scratchpad write in bash Python still counts as a pure read check!
    dir_mtimes = ledger.capture_pre_step_dir_mtimes()
    ledger.record_tool_execution(
        "bash",
        {
            "command": (
                "python3 - <<'PY'\nfrom pathlib import Path\n"
                f"Path({str(scratch / 'notes.txt')!r}).write_text('ok')\nPY"
            )
        },
        "ok\n[exit_code: 0]",
        details={"exit_code": 0},
        pre_step_dir_mtimes=dir_mtimes,
    )
    assert ledger.post_last_mutation_read_checks == 1

    # 9. Wave 1 MAJOR-1b: C-level SQLite writes in eval bypass PEP 578 open hooks
    #    (written_files=[]), so non-readonly SQLite operations MUST reset to 0, while
    #    strictly read-only URI SELECT + scratchpad write still increments!
    for mutating_sql_eval in (
        'import sqlite3\nsqlite3.connect("app.db").execute("UPDATE items SET x=1")',
        'import sqlite3\nc = sqlite3.connect("app.db")\nc.commit()',
        'import sqlite3\nc = sqlite3.connect("app.db")\nc.executescript("DELETE FROM items;")',
        'import sqlite3\nc = sqlite3.connect("app.db")\nc.backup(dst)',
        'import sqlite3\nsql = get_sql()\nc = sqlite3.connect("file:app.db?mode=ro", uri=True)\n'
        "c.execute(sql)",
    ):
        ledger.record_tool_execution("read", {"path": "report.txt"}, "v2")
        assert ledger.post_last_mutation_read_checks >= 1
        ledger.record_tool_execution(
            "eval",
            {"code": mutating_sql_eval},
            "ok",
            details={"written_files": []},
        )
        assert ledger.post_last_mutation_read_checks == 0, mutating_sql_eval

    # Read-only sqlite3 URI + static SELECT/PRAGMA + scratchpad write stays pure read check!
    scratch_sql_out = scratch / "sql_check.txt"
    scratch_sql_out.write_text("5\n", encoding="utf-8")
    ledger.record_tool_execution(
        "eval",
        {
            "code": (
                "import sqlite3\n"
                'c = sqlite3.connect("file:app.db?mode=ro", uri=True)\n'
                'n = c.execute("SELECT count(*) FROM items").fetchone()[0]\n'
                f'open({str(scratch_sql_out)!r}, "w").write(str(n))'
            )
        },
        "ok",
        details={"written_files": [str(scratch_sql_out)]},
    )
    assert ledger.post_last_mutation_read_checks == 1

    # 10. Wave 1 MAJOR-1c: sqlite3 -init / --init / -A MUST NEVER count as read-only!
    for bad_sqlite_cmd in (
        'sqlite3 -init mutate.sql app.db "SELECT 1"',
        'sqlite3 --init=mutate.sql app.db "SELECT 1"',
        'sqlite3 -A app.db "SELECT 1"',
    ):
        ledger.record_tool_execution("read", {"path": "report.txt"}, "v2")
        assert ledger.post_last_mutation_read_checks >= 1
        ledger.record_tool_execution(
            "bash",
            {"command": bad_sqlite_cmd},
            "ok\n[exit_code: 0]",
            details={"exit_code": 0},
        )
        assert ledger.post_last_mutation_read_checks == 0, bad_sqlite_cmd

    # 11. Wave 1 MAJOR-1d: 1-positional pdftocairo writes report-1.png into cwd and MUST
    #     reset to 0; explicit "-" stdout or temp/scratchpad 2nd positional stays read-only.
    for mutating_pdf_cmd in (
        "pdftocairo -png report.pdf",
        "pdftocairo -png report.pdf ./page",
        "pdftoppm -png report.pdf ./slide",
        "pdftoppm -png report.pdf -",
    ):
        ledger.record_tool_execution("read", {"path": "report.txt"}, "v2")
        assert ledger.post_last_mutation_read_checks >= 1
        ledger.record_tool_execution(
            "bash",
            {"command": mutating_pdf_cmd},
            "ok\n[exit_code: 0]",
            details={"exit_code": 0},
        )
        assert ledger.post_last_mutation_read_checks == 0, mutating_pdf_cmd

    for ro_pdf_cmd in (
        "pdftocairo -png report.pdf -",
        f"pdftocairo -png report.pdf {scratch / 'page'}",
        f"pdftoppm -png report.pdf {scratch / 'slide'}",
    ):
        before = ledger.post_last_mutation_read_checks
        ledger.record_tool_execution(
            "bash",
            {"command": ro_pdf_cmd},
            "ok\n[exit_code: 0]",
            details={"exit_code": 0},
        )
        assert ledger.post_last_mutation_read_checks == before + 1, ro_pdf_cmd


@pytest.mark.asyncio
async def test_gen34_p2_fast_exit_fallback_screen_and_visual_gate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1. Pure-GUI turn with fallback screen + 2 post-mutation read checks -> allow_fast_exit=True!
    ws = tmp_path / "ws_gui_fast"
    ws.mkdir()
    img = ImageContent(data=base64.b64encode(_make_png()).decode("ascii"), mime_type="image/png")

    sess = Session(
        model=VISION_MODEL,
        stream_fn=_ForkableStream(lambda _r: _text_turn("Done.")),
        tools=[_dummy_tool("read"), _dummy_tool("mcp__desktop_actions")],
        transcript=Transcript(tmp_path / "t_gui_fast"),
        cwd=str(ws),
        system_blocks_provider=lambda: ["stable", "env"],
    )
    sess.set_completion_verification("auto")
    try:
        ledger = sess._ensure_turn_artifact_ledger()
        ledger.record_tool_execution(
            "mcp__desktop_actions",
            {"actions": [{"type": "click", "x": 10, "y": 10}]},
            "ok",
        )
        ledger.record_tool_execution("mcp__desktop_ui_tree", {}, "ok")
        assert ledger.post_last_mutation_read_checks == 1

        # With only 1 read check -> allow_fast_exit=False!
        sess._turn_executed_tool_calls = 4
        sess._context.messages.extend([Message.user("Click submit"), Message.assistant("Done.")])
        monkeypatch.setattr(sess, "_latest_captured_screen_image", lambda: img)
        msgs_one = await sess._warm_evidence_verify_continuation()
        assert len(msgs_one) == 1
        assert isinstance(msgs_one[0], Message)
        assert sess._turn_warm_evidence_verify_allow_fast_exit is False
        assert any(isinstance(b, ImageContent) for b in msgs_one[0].content)
    finally:
        await sess.dispose()

    # 1b. Pure-GUI turn with fallback screen + 2 post-mutation read checks -> allow_fast_exit=True!
    sess2 = Session(
        model=VISION_MODEL,
        stream_fn=_ForkableStream(lambda _r: _text_turn("Done.")),
        tools=[_dummy_tool("read"), _dummy_tool("mcp__desktop_actions")],
        transcript=Transcript(tmp_path / "t_gui_fast2"),
        cwd=str(ws),
        system_blocks_provider=lambda: ["stable", "env"],
    )
    sess2.set_completion_verification("auto")
    try:
        ledger2 = sess2._ensure_turn_artifact_ledger()
        ledger2.record_tool_execution(
            "mcp__desktop_actions",
            {"actions": [{"type": "click", "x": 10, "y": 10}]},
            "ok",
        )
        ledger2.record_tool_execution("mcp__desktop_ui_tree", {}, "ok")
        ledger2.record_tool_execution("mcp__desktop_inspect_region", {"x": 0, "y": 0}, "ok")
        assert ledger2.post_last_mutation_read_checks == 2
        sess2._turn_executed_tool_calls = 4
        sess2._context.messages.extend([Message.user("Click submit"), Message.assistant("Done.")])
        monkeypatch.setattr(sess2, "_latest_captured_screen_image", lambda: img)
        msgs_two = await sess2._warm_evidence_verify_continuation()
        # Gen 35 P2.1: allow_fast_exit=True clean-skips Step 2.35 with 0 extra LLM calls.
        assert msgs_two == []
        assert sess2._turn_warm_evidence_verify_allow_fast_exit is True
        assert sess2._turn_warm_evidence_verify_triggered is True
        assert sess2._warm_evidence_verify_fast_exit is True
    finally:
        await sess2.dispose()

    # 2. Uninspected mutated visual deliverable STILL blocks fast_exit (even with 2 text reads)!
    ws_vis = tmp_path / "ws_vis_block"
    ws_vis.mkdir()
    chart_png = ws_vis / "chart.png"
    chart_png.write_bytes(_make_png())
    sess_v = Session(
        model=VISION_MODEL,
        stream_fn=_ForkableStream(lambda _r: _text_turn("Done.")),
        tools=[_dummy_tool("write"), _dummy_tool("read")],
        transcript=Transcript(tmp_path / "t_vis_block"),
        cwd=str(ws_vis),
        system_blocks_provider=lambda: ["stable", "env"],
    )
    sess_v.set_completion_verification("auto")
    try:
        ledger_v = sess_v._ensure_turn_artifact_ledger()
        ledger_v.record_tool_execution(
            "write", {"path": "chart.png"}, "ok", details={"path": str(chart_png)}
        )
        # 2 non-image reads do NOT inspect the rendered visual chart.
        ledger_v.record_tool_execution("read", {"path": "notes.txt"}, "ok", has_image_content=False)
        ledger_v.record_tool_execution("read", {"path": "notes.txt"}, "ok", has_image_content=False)
        assert ledger_v.post_last_mutation_read_checks == 2
        sess_v._turn_executed_tool_calls = 4
        sess_v._context.messages.extend([Message.user("Draw chart"), Message.assistant("Done.")])
        msgs_vis = await sess_v._warm_evidence_verify_continuation()
        assert len(msgs_vis) == 1
        assert isinstance(msgs_vis[0], Message)
        assert sess_v._turn_warm_evidence_verify_allow_fast_exit is False
        assert any(isinstance(b, ImageContent) for b in msgs_vis[0].content)
    finally:
        await sess_v.dispose()


@pytest.mark.asyncio
async def test_gen34_p2_3d_morph_xml_2d_flattening_warning(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1. PPTX with <a:scene3d> + <p159:morph>
    pptx_3d = _make_pptx(
        tmp_path / "deck3d.pptx",
        slide_xml=(
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<p:sld xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main" '
            'xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" '
            'xmlns:mc="http://schemas.openxmlformats.org/markup-compatibility/2006" '
            'xmlns:p159="http://schemas.microsoft.com/office/powerpoint/2015/09/main">'
            "  <p:cSld><p:spTree><p:sp><p:spPr><a:scene3d/><a:sp3d/></p:spPr>"
            "</p:sp></p:spTree></p:cSld>"
            '  <mc:AlternateContent><mc:Choice Requires="p159">'
            "    <p:transition><p159:morph/></p:transition>"
            "  </mc:Choice></mc:AlternateContent>"
            "</p:sld>"
        ),
    )
    feats_pptx = vp.detect_presentation_3d_or_morph_xml(pptx_3d)
    assert any("scene3d" in f for f in feats_pptx)
    assert any("morph" in f.lower() for f in feats_pptx)

    # 2. ODP with dr3d:scene
    odp_3d = _make_odp(
        tmp_path / "deck3d.odp",
        content_xml=(
            '<?xml version="1.0" encoding="UTF-8"?>'
            "<office:document-content "
            'xmlns:office="urn:oasis:names:tc:opendocument:xmlns:office:1.0" '
            'xmlns:draw="urn:oasis:names:tc:opendocument:xmlns:drawing:1.0" '
            'xmlns:dr3d="urn:oasis:names:tc:opendocument:xmlns:dr3d:1.0">'
            "  <office:body><office:presentation><draw:page>"
            "    <dr3d:scene/>"
            "  </draw:page></office:presentation></office:body>"
            "</office:document-content>"
        ),
    )
    feats_odp = vp.detect_presentation_3d_or_morph_xml(odp_3d)
    assert any("dr3d" in f for f in feats_odp)

    # 3. Plain 2D PPTX and corrupt zip -> empty tuple, zero exceptions!
    pptx_2d = _make_pptx(
        tmp_path / "plain2d.pptx",
        slide_xml=(
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<p:sld xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main">'
            "  <p:cSld><p:spTree/></p:cSld>"
            "</p:sld>"
        ),
    )
    assert vp.detect_presentation_3d_or_morph_xml(pptx_2d) == ()
    corrupt = tmp_path / "corrupt.pptx"
    corrupt.write_bytes(b"not-a-zip")
    assert vp.detect_presentation_3d_or_morph_xml(corrupt) == ()

    # 4. _preflight_render_one attaches non-blocking preview_warnings & [2D-flattened preview]
    #    label, and Step 2.35 surfaces the caveat WITHOUT blocking allow_fast_exit!
    fake_pdf = tmp_path / "fake.pdf"
    fake_pdf.write_bytes(b"%PDF-1.4\n")
    monkeypatch.setattr(vp, "_run_native_cli_validation", lambda *_a, **_kw: ([], [], ""))
    monkeypatch.setattr(
        vp,
        "_convert_office_to_pdf",
        lambda *_a, **_kw: (fake_pdf, None, False, False),
    )

    def _fake_raster(
        _pdf: Path, out_dir: Path, **_kw: Any
    ) -> tuple[list[Path], int, str, None, bool]:
        out_dir.mkdir(parents=True, exist_ok=True)
        dest = out_dir / "page-01.png"
        dest.write_bytes(_make_png())
        return [dest], 1, "pdftoppm", None, False

    monkeypatch.setattr(vp, "_rasterize_pdf_to_dir", _fake_raster)
    verify_dir = tmp_path / "verify_out"
    verify_dir.mkdir()
    bundle = await vp.pre_capture_verifier_artifacts(
        verify_dir,
        candidate_paths=[pptx_3d],
        cwd=tmp_path,
        needs_visual_audit=True,
    )
    assert bundle.hard_preflight_failures == ()
    assert len(bundle.preview_warnings) == 1
    assert "2D-flattened" in bundle.preview_warnings[0]
    assert "do NOT replace native 3D" in bundle.preview_warnings[0]
    assert any("[2D-flattened preview]" in lbl for lbl in bundle.initial_image_labels)
    assert "Visual preview caveat" in bundle.digest_text

    # Prompt includes caveat AND allow_zero_tool_fast_exit remains enabled.
    prompt_txt = cg.build_warm_evidence_verify_prompt(
        mutated_entries=["deck3d.pptx"],
        attached_image_labels=bundle.initial_image_labels,
        preview_warnings=bundle.preview_warnings,
        allow_zero_tool_fast_exit=True,
    )
    assert "Visual preview caveat(s)" in prompt_txt
    assert "2D-flattened" in prompt_txt
    assert "Fast clean exit" in prompt_txt


# ---------------------------------------------------------------------------
# Pillar 3: Archive backups, .docx structural diff, early surrender, rubric
# ---------------------------------------------------------------------------


def test_gen34_p3_archive_extraction_backups_and_docx_structural_diff(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    scratch = tmp_path / "scratch"
    scratch.mkdir()

    # Build a starter archive containing a .docx with a historical 2024 mtime!
    src_docx = _make_docx(
        tmp_path / "src_report.docx",
        sections=[
            ("Executive Summary", ["Budget: $100k", "Owner: Alice"]),
            ("Risks", ["Timeline: Q4"]),
            ("Appendix", ["Keep untouched."]),
        ],
        tables=[[["Metric", "Value"], ["Revenue", "100"]]],
        embedded_images=2,
    )
    archive_path = ws / "starter.zip"
    with zipfile.ZipFile(archive_path, "w") as zf:
        zinfo = zipfile.ZipInfo("report.docx", date_time=(2024, 3, 15, 10, 0, 0))
        zf.writestr(zinfo, src_docx.read_bytes())

    # Capture turn-start baseline (only starter.zip exists).
    base_baks: dict[str, Path] = {}
    base_mk_baks: dict[str, Path] = {}
    base_stats, base_fps = al.capture_workspace_baseline(
        ws,
        backup_dir=scratch / al.PRE_MUTATION_BACKUP_DIRNAME,
        backups_out=base_baks,
        markup_backups_out=base_mk_baks,
    )
    ledger = al.ExecutionArtifactLedger(
        cwd=ws,
        scratchpad_dir=scratch,
        initial_backups=base_baks,
        initial_markup_backups=base_mk_baks,
    )
    ledger.set_workspace_baseline(
        base_stats,
        base_fps,
        initial_backups=base_baks,
        initial_markup_backups=base_mk_baks,
    )

    # 1. Simulate bash unzip preserving historical 2024 mtime!
    extract_dir = ws / "work"
    extract_dir.mkdir()
    extracted_docx = extract_dir / "report.docx"
    extracted_docx.write_bytes(src_docx.read_bytes())
    old_ts = 1_710_496_800  # 2024-03-15
    os.utime(extracted_docx, (old_ts, old_ts))

    ledger.record_tool_execution(
        "bash",
        {"command": "unzip starter.zip -d work"},
        "inflating: work/report.docx\n[exit_code: 0]",
        details={"exit_code": 0},
    )
    assert ledger.has_pre_mutation_backup(extracted_docx) is True

    # Mutate extracted report.docx (delete heading, add heading, modify retained section,
    # rename label, remove label, change table headers, lose image, add external link).
    _make_docx(
        extracted_docx,
        sections=[
            ("Executive Summary", ["Budgeting: $120k"]),
            ("New Section", ["Extra content."]),
            ("Appendix", ["Keep untouched."]),
        ],
        tables=[
            [["KPI", "Amount"], ["Revenue", "120"]],
            [["Extra", "Col"], ["A", "B"]],
        ],
        embedded_images=1,
        external_image_targets=["https://example.invalid/pic.png"],
    )
    ledger.record_tool_execution(
        "write",
        {"path": "work/report.docx"},
        "ok",
        details={"path": str(extracted_docx)},
    )

    diff_txt = ai.build_structural_preservation_diff(
        ledger.pre_mutation_backups,
        modified_paths=[extracted_docx],
        cwd=ws,
    )
    assert "work/report.docx" in diff_txt
    assert "deleted headings: ['Risks']" in diff_txt
    assert "added headings: ['New Section']" in diff_txt
    assert "modified sections (1/2): ['Executive Summary']" in diff_txt
    assert "renamed item labels: 'Budget'->'Budgeting'" in diff_txt
    assert "removed item labels:" in diff_txt and "Owner" in diff_txt
    assert "tables 1->2" in diff_txt
    assert "table 1 headers changed:" in diff_txt
    assert "embedded images 2->1" in diff_txt
    assert "added unembedded media links: 1" in diff_txt
    assert len(diff_txt) <= ai.MAX_STRUCTURAL_DIFF_CHARS

    # 2. eval extractall ALSO captures baseline backup!
    ws2 = tmp_path / "ws2"
    ws2.mkdir()
    scratch2 = tmp_path / "scratch2"
    scratch2.mkdir()
    ledger2 = al.ExecutionArtifactLedger(cwd=ws2, scratchpad_dir=scratch2)
    extracted2 = ws2 / "from_eval.docx"
    extracted2.write_bytes(src_docx.read_bytes())
    ledger2.record_tool_execution(
        "eval",
        {"code": 'import zipfile\nzipfile.ZipFile("starter.zip").extractall(".")'},
        "ok",
        details={"written_files": [str(extracted2)]},
    )
    assert ledger2.has_pre_mutation_backup(extracted2) is True

    # 2b. Wave 1 MAJOR-3b: eval subprocess unzip/tar (written_files=[]) ALSO captures
    #     extracted baseline backups via _scan_recent_extracted_baselines!
    ws2_sub = tmp_path / "ws2_subproc_unzip"
    ws2_sub.mkdir()
    scratch2_sub = tmp_path / "scratch2_subproc"
    scratch2_sub.mkdir()
    (ws2_sub / "starter.zip").write_bytes(archive_path.read_bytes())
    sub_base_baks: dict[str, Path] = {}
    sub_base_mk_baks: dict[str, Path] = {}
    sub_base_stats, sub_base_fps = al.capture_workspace_baseline(
        ws2_sub,
        backup_dir=scratch2_sub / al.PRE_MUTATION_BACKUP_DIRNAME,
        backups_out=sub_base_baks,
        markup_backups_out=sub_base_mk_baks,
    )
    ledger2_sub = al.ExecutionArtifactLedger(
        cwd=ws2_sub,
        scratchpad_dir=scratch2_sub,
        initial_backups=sub_base_baks,
        initial_markup_backups=sub_base_mk_baks,
    )
    ledger2_sub.set_workspace_baseline(
        sub_base_stats,
        sub_base_fps,
        initial_backups=sub_base_baks,
        initial_markup_backups=sub_base_mk_baks,
    )
    extracted_sub = ws2_sub / "report.docx"
    extracted_sub.write_bytes(src_docx.read_bytes())
    os.utime(extracted_sub, (old_ts, old_ts))
    ledger2_sub.record_tool_execution(
        "eval",
        {"code": 'import subprocess\nsubprocess.run(["unzip", "starter.zip"])'},
        "ok",
        details={"written_files": []},
    )
    assert ledger2_sub.has_pre_mutation_backup(extracted_sub) is True

    # 3. Brand-new agent-authored .docx edited a second time produces ZERO self-diff!
    ws3 = tmp_path / "ws3"
    ws3.mkdir()
    scratch3 = tmp_path / "scratch3"
    scratch3.mkdir()
    ledger3 = al.ExecutionArtifactLedger(cwd=ws3, scratchpad_dir=scratch3)
    brand_new = ws3 / "fresh.docx"
    _make_docx(brand_new, sections=[("Draft", ["Hello"])])
    ledger3.record_tool_execution(
        "write", {"path": "fresh.docx"}, "ok", details={"path": str(brand_new)}
    )
    # Second edit attempts lazy capture — MUST skip because fresh.docx is in _mutated_files!
    assert ledger3.capture_pre_mutation_fingerprint(brand_new) is None
    assert ledger3.has_pre_mutation_backup(brand_new) is False
    _make_docx(brand_new, sections=[("Final", ["Updated"])])
    assert (
        ai.build_structural_preservation_diff(
            ledger3.pre_mutation_backups, modified_paths=[brand_new], cwd=ws3
        )
        == ""
    )

    # 4. Identical .docx -> []; corrupt zip / symlink -> fail-open "".
    same_copy = tmp_path / "same_copy.docx"
    same_copy.write_bytes(src_docx.read_bytes())
    assert ai._diff_docx_structure(src_docx, same_copy) == []
    corrupt = tmp_path / "corrupt.docx"
    corrupt.write_bytes(b"corrupt")
    assert (
        ai.build_structural_preservation_diff(
            {str(corrupt): str(src_docx)}, modified_paths=[corrupt]
        )
        == ""
    )
    link_docx = tmp_path / "link.docx"
    link_docx.symlink_to(src_docx)
    assert (
        ai.build_structural_preservation_diff(
            {str(link_docx): str(src_docx)}, modified_paths=[link_docx]
        )
        == ""
    )


@pytest.mark.asyncio
async def test_gen34_p3_seam_b_lazy_pre_mutation_backup_via_session_provenance(
    tmp_path: Path,
) -> None:
    ws = tmp_path / "ws_seam_b"
    ws.mkdir()
    outside = tmp_path / "outside_secret_dir"
    outside.mkdir()
    outside_secret = _make_docx(outside / "secret.docx", sections=[("Secret", ["Top secret"])])
    link_docx = ws / "link.docx"
    link_docx.symlink_to(outside_secret)
    dir_link = ws / "dir_link"
    dir_link.symlink_to(outside)
    preexisting = _make_docx(ws / "starter.docx", sections=[("Intro", ["Original text."])])
    agent_draft = _make_docx(ws / "agent_draft.docx", sections=[("Draft", ["v1"])])

    sess = Session(
        model=VISION_MODEL,
        stream_fn=_ForkableStream(lambda _r: _text_turn("ok")),
        tools=[_dummy_tool("read"), _dummy_tool("write"), _dummy_tool("bash")],
        transcript=Transcript(tmp_path / "sessions" / "t_seam_b"),
        cwd=str(ws),
        system_blocks_provider=lambda: ["stable", "env"],
    )
    sess.set_completion_verification("auto")
    try:
        ledger = sess._ensure_turn_artifact_ledger()
        # Simulate agent having already authored agent_draft.docx in this turn.
        ledger.record_tool_execution(
            "write", {"path": "agent_draft.docx"}, "ok", details={"path": str(agent_draft)}
        )
        # Seam B before editing starter.docx (untouched) -> captures backup!
        await sess._before_tool_execute_provenance("tc-1", "write", {"path": "starter.docx"})
        assert ledger.has_pre_mutation_backup(preexisting) is True
        # Seam B before editing agent_draft.docx (already mutated by agent) -> skips backup!
        await sess._before_tool_execute_provenance("tc-2", "write", {"path": "agent_draft.docx"})
        assert ledger.has_pre_mutation_backup(agent_draft) is False
        # Wave 1 MAJOR-3a: workspace symlinks (direct or parent-dir traversal) are NEVER
        # fingerprinted or copied into .pre_mutation_backups!
        await sess._before_tool_execute_provenance("tc-link", "write", {"path": "link.docx"})
        assert ledger.capture_pre_mutation_fingerprint(link_docx) is None
        assert ledger.has_pre_mutation_backup(link_docx) is False
        assert ledger.has_pre_mutation_backup(outside_secret) is False
        await sess._before_tool_execute_provenance(
            "tc-dirlink", "write", {"path": "dir_link/secret.docx"}
        )
        assert ledger.capture_pre_mutation_fingerprint(dir_link / "secret.docx") is None
        assert ledger.has_pre_mutation_backup(outside_secret) is False
        # Seam B before bash captures pre-step dir mtimes cleanly.
        await sess._before_tool_execute_provenance("tc-3", "bash", {"command": "ls"})
        assert "tc-3" in sess._turn_pre_step_dir_mtimes
        assert sess._turn_pre_step_dir_mtimes["tc-3"]
    finally:
        await sess.dispose()


def test_gen34_p3_expanded_early_surrender_and_rubric() -> None:
    positives = [
        "The tickets remain unbooked.",
        "No errors occurred, but the tickets remain unbooked.",
        "I did not place the order.",
        "I did not submit the form.",
        "I did not submit.",
        "I did not submit it.",
        "Left the application unsubmitted.",
        "Could not find the chart data, so the table is empty.",
        "Left the notes column empty.",
        "Left the output directory empty.",
        "Noticed a weak spot in the footer overlap, made no further edits.",
        "Left the broken alignment unfixed.",
    ]
    for txt in positives:
        hits = cg.detect_early_surrender_admissions(
            txt, no_ask=True, remaining_wall_s=900.0, remaining_usd=5.0
        )
        assert hits, f"Expected early-surrender hit for: {txt}"

    # Strict #5622 & budget gates + zero-FP negatives:
    assert (
        cg.detect_early_surrender_admissions(
            "I did not place the order.",
            no_ask=False,
            remaining_wall_s=900.0,
            remaining_usd=5.0,
        )
        == []
    )
    assert (
        cg.detect_early_surrender_admissions(
            "I did not place the order.",
            no_ask=True,
            remaining_wall_s=None,
            remaining_usd=None,
        )
        == []
    )
    assert (
        cg.detect_early_surrender_admissions(
            "I did not place the order.",
            no_ask=True,
            remaining_wall_s=599.0,
            remaining_usd=5.0,
        )
        == []
    )
    assert (
        cg.detect_early_surrender_admissions(
            "I did not place the order.",
            no_ask=True,
            remaining_wall_s=900.0,
            remaining_usd=1.99,
        )
        == []
    )

    negatives = [
        "Originally left the notes column empty, now filled cleanly.",
        "Left the temp folder empty.",
        "Left the staging directory empty.",
        "Did not submit the order as requested.",
        "Pre-existing warnings left unfixed.",
        "Dry-run only: I did not submit the form.",
        "I did not place the order because no real payment should be charged.",
        # Wave 1 MAJOR-2: clean completion prose with leading negations / extra-item
        # exclusions / "empty of temporary files" must NEVER false-positive!
        "The form was submitted successfully; no fields remain unfilled.",
        "I have verified every section; nothing was left unfixed.",
        "I did not submit any extra requests beyond the requested report.",
        "I did not submit any additional or duplicate orders.",
        "I updated the draft and left the output directory empty of temporary files.",
        "Zero items remain unsubmitted and none were left blank.",
        "Not a single cell was left empty; I left nothing unfixed.",
        "Completed cleanly without any sections left unfilled.",
    ]
    for txt in negatives:
        hits = cg.detect_early_surrender_admissions(
            txt, no_ask=True, remaining_wall_s=900.0, remaining_usd=5.0
        )
        assert hits == [], f"Unexpected FP for: {txt} -> {hits}"

    # Sentence-level pre-existing exemption must NOT silence an actual uncompleted action.
    mixed = "Pre-existing warnings left unfixed. I did not submit the form."
    mixed_hits = cg.detect_early_surrender_admissions(
        mixed, no_ask=True, remaining_wall_s=900.0, remaining_usd=5.0
    )
    assert len(mixed_hits) == 1
    assert "did not submit" in mixed_hits[0].lower()

    # Pillar 3.3: Step 2.35 rubric checks raw primary sources & fixes measured discrepancies.
    prompt = cg.build_warm_evidence_verify_prompt(
        mutated_entries=["out.xlsx"],
        structural_diff="- out.xlsx: added columns",
        allow_zero_tool_fast_exit=False,
    )
    assert "FINAL EVIDENCE-GROUNDED VERIFICATION" in prompt
    assert "Pre-mutation structural diff" in prompt
    assert "raw primary specs/references" in prompt
    assert "never self-authored tests" in prompt
    assert "Fix any discrepancy you already measured or noted" in prompt
    # Net-neutral length bound (Gen 33 baseline for this minimal prompt was ~1,650 chars).
    assert len(prompt) <= 1_700


# ---------------------------------------------------------------------------
# Pillar 4: Late Prefix Flush Guard & Wall-Notice Consolidation
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_gen34_p4_late_prefix_flush_guard_and_presweep_suppression(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert pruning.STALE_FLUSH_ULTRA_HIGH_DISCOUNT_RATIO == pytest.approx(0.05)
    assert pruning.STALE_FLUSH_LATE_SUPPRESS_WALL_S == pytest.approx(240.0)
    assert pruning.STALE_FLUSH_ULTRA_HIGH_DISCOUNT_LATE_SUPPRESS_WALL_S == pytest.approx(360.0)

    sess = Session(
        model=VISION_MODEL,
        stream_fn=_ForkableStream(lambda _r: _text_turn("ok")),
        tools=[],
        transcript=Transcript(tmp_path / "t_p4_flush"),
        cwd=str(tmp_path),
        system_blocks_provider=lambda: ["stable", "env"],
    )
    try:
        # Uncapped #5622 session -> False even on 0.04 cache!
        assert sess._should_suppress_economic_stale_flush(cache_ratio=0.04) is False

        # On >=20:1 cache (0.04): <360s suppressed, >=360s allowed.
        sess.set_completion_verification_context(remaining_wall_s_provider=lambda: 300.0)
        assert sess._should_suppress_economic_stale_flush(cache_ratio=0.04) is True
        assert sess._should_suppress_economic_stale_flush(cache_ratio=0.08) is False

        sess.set_completion_verification_context(remaining_wall_s_provider=lambda: 400.0)
        assert sess._should_suppress_economic_stale_flush(cache_ratio=0.04) is False

        sess.set_completion_verification_context(remaining_wall_s_provider=lambda: 180.0)
        assert sess._should_suppress_economic_stale_flush(cache_ratio=0.08) is True

        # _sweep_stale_outputs(..., only_if_due=False) suppresses "stale_frames_economic"
        # during _turn_in_warm_evidence_verify or <360s on 0.04 cache, while NEVER
        # suppressing hard "stale_frames" ceilings or manual /compact
        # (allow_economic_flush_suppress=False).
        seen_flushes: list[bool] = []

        class _StubCompactionApi:
            stale_flush_due = staticmethod(pruning.stale_flush_due)

            def __init__(self, reason: str) -> None:
                self._reason = reason

            def stale_set(self, _hist: Any, **_kw: Any) -> pruning.StaleSet:
                return pruning.StaleSet(frames=(0,), reads=())

            def stale_flush_reason(self, _hist: Any, **_kw: Any) -> str | None:
                return self._reason

            def prune_tool_outputs(self, *_args: Any, flush: bool = False, **_kw: Any) -> int:
                seen_flushes.append(flush)
                return 0

            def prune_stale_frames(self, *_args: Any, flush: bool = False, **_kw: Any) -> int:
                return 0

        async def _fake_ratio() -> float:
            return 0.04

        monkeypatch.setattr(sess, "_stale_flush_cache_ratio", _fake_ratio)
        sess._last_provider_request_ms = int(time.time() * 1000)
        hist = [Message.user("u"), Message.assistant("a")]

        # Case A: auto pre-sweep (only_if_due=False, allow_economic_flush_suppress=True)
        # during warm_verify with economic reason -> flush MUST be False!
        sess.set_completion_verification_context(remaining_wall_s_provider=lambda: 1000.0)
        sess._turn_in_warm_evidence_verify = True
        seen_flushes.clear()
        await sess._sweep_stale_outputs(
            _StubCompactionApi("stale_frames_economic"),
            object(),
            hist,
            only_if_due=False,
            allow_economic_flush_suppress=True,
        )
        assert seen_flushes == [False]
        sess._turn_in_warm_evidence_verify = False

        # Case B: <360s remaining on 0.04 cache with economic reason -> flush MUST be False!
        sess.set_completion_verification_context(remaining_wall_s_provider=lambda: 300.0)
        seen_flushes.clear()
        await sess._sweep_stale_outputs(
            _StubCompactionApi("stale_frames_economic"),
            object(),
            hist,
            only_if_due=False,
            allow_economic_flush_suppress=True,
        )
        assert seen_flushes == [False]

        # Case C: hard ceiling ("stale_frames") -> flush MUST stay True even at 100s!
        sess.set_completion_verification_context(remaining_wall_s_provider=lambda: 100.0)
        seen_flushes.clear()
        await sess._sweep_stale_outputs(
            _StubCompactionApi("stale_frames"),
            object(),
            hist,
            only_if_due=False,
            allow_economic_flush_suppress=True,
        )
        assert seen_flushes == [True]

        # Case D: manual /compact (allow_economic_flush_suppress=False) -> flush stays True!
        seen_flushes.clear()
        await sess._sweep_stale_outputs(
            _StubCompactionApi("stale_frames_economic"),
            object(),
            hist,
            only_if_due=False,
            allow_economic_flush_suppress=False,
        )
        assert seen_flushes == [True]
    finally:
        await sess.dispose()


@pytest.mark.asyncio
async def test_gen34_p4_wall_notice_consolidation_and_human_steer_immunity() -> None:
    assert loop_mod.WALL_NOTICE_MAX_PER_RUN == 2
    assert loop_mod.WALL_NOTICE_MIN_SPACING_S == pytest.approx(150.0)

    async def _run_simulated_horizon(
        *,
        wall_budget_s: float,
        rem_schedule: list[float],
        steer_schedule: dict[int, list[Message]],
        uncapped: bool = False,
    ) -> list[Message]:
        step_idx = 0
        current_rem = rem_schedule[0]
        injected_seen: list[Message] = []

        async def _stream_fn(req: ChatRequest, _sig: Any = None) -> AsyncIterator[StreamEvent]:
            nonlocal step_idx, current_rem
            step_idx += 1
            if step_idx <= len(rem_schedule):
                current_rem = rem_schedule[step_idx - 1]
            if step_idx <= len(rem_schedule):
                for ev in _tool_turn("read", {"path": "a.txt"}, call_id=f"c-{step_idx}"):
                    yield ev
            else:
                for ev in _text_turn("Finished."):
                    yield ev

        async def _get_steers() -> list[AgentMessage]:
            return list(steer_schedule.pop(step_idx, []))

        cfg = LoopConfig(
            model=VISION_MODEL,
            stream_fn=_stream_fn,
            convert_to_llm=lambda msgs: [m for m in msgs if isinstance(m, Message)],
            autonomous_checkpoints=True,
            wall_budget_s=(None if uncapped else wall_budget_s),
            remaining_wall_s_provider=(None if uncapped else (lambda: current_rem)),
            has_persisted_deliverable=lambda: False,
            get_steering_messages=_get_steers,
        )
        ctx = LoopContext(system_blocks=["sys"], messages=[], tools=[_dummy_tool("read")])
        loop = AgentLoop()
        async for _ev in loop.run([Message.user("Do the task.")], ctx, cfg):
            pass
        for msg in ctx.messages:
            if isinstance(msg, Message) and msg.role == "user":
                injected_seen.append(msg)
        return injected_seen

    def _harness_steer(text: str) -> Message:
        return Message.user(text, provider_payload={RENDERED_INJECTION_KEY: True})

    # 1. 30m (1800s) run: 80% checkpoint (360s) + ~6m steer (360s) + <=5m advisory (290s)
    #    + ~3m steer (175s) + <=180s advisory (170s) -> EXACTLY 2 wall notices delivered!
    msgs_30m = await _run_simulated_horizon(
        wall_budget_s=1800.0,
        rem_schedule=[360.0, 290.0, 175.0, 170.0],
        steer_schedule={
            1: [_harness_steer("Time check (~6 min left): start wrapping up.")],
            3: [_harness_steer("Approaching time limit (~3 min left): finish now.")],
        },
    )
    wall_30m = [m for m in msgs_30m if loop_mod._is_harness_wall_notice_message(m)]
    assert len(wall_30m) == 2

    # 2. 45m (2700s) run: 80% checkpoint (540s) + ~6m steer (360s) + <=5m advisory (290s)
    #    + ~3m steer (175s) + <=180s advisory (160s) -> EXACTLY 2 wall notices delivered!
    msgs_45m = await _run_simulated_horizon(
        wall_budget_s=2700.0,
        rem_schedule=[540.0, 360.0, 290.0, 175.0, 160.0],
        steer_schedule={
            2: [_harness_steer("Time check (~6 min left): start wrapping up.")],
            4: [_harness_steer("Approaching time limit (~3 min left): finish now.")],
        },
    )
    wall_45m = [m for m in msgs_45m if loop_mod._is_harness_wall_notice_message(m)]
    assert len(wall_45m) == 2

    # 3. Human-typed steer with identical prefix (NO RENDERED_INJECTION_KEY) is NEVER dropped!
    human_steer = Message.user("Time check (~6 min left): please also export CSV.")
    assert loop_mod._is_harness_wall_notice_message(human_steer) is False
    msgs_human = await _run_simulated_horizon(
        wall_budget_s=1800.0,
        rem_schedule=[360.0, 290.0, 175.0],
        steer_schedule={
            1: [human_steer],
            3: [_harness_steer("Approaching time limit (~3 min left): finish now.")],
        },
    )
    assert any(
        "please also export CSV" in (m.text or "") for m in msgs_human
    ), "Human-typed steer must NEVER be dropped!"

    # 4. Uncapped #5622 run (remaining_wall_s_provider=None) -> 0 wall notices & 100% no-op!
    msgs_uncapped = await _run_simulated_horizon(
        wall_budget_s=1800.0,
        rem_schedule=[360.0, 175.0],
        steer_schedule={},
        uncapped=True,
    )
    assert [m for m in msgs_uncapped if loop_mod._is_harness_wall_notice_message(m)] == []


# ---------------------------------------------------------------------------
# Static Repo-Wide Guard Pins
# ---------------------------------------------------------------------------


def test_gen34_static_i18n_pragma_counts_and_zero_leakage() -> None:
    session_src = (REPO_ROOT / "local_operator" / "session" / "session.py").read_text(
        encoding="utf-8"
    )
    loop_src = (REPO_ROOT / "local_operator" / "harness" / "loop.py").read_text(encoding="utf-8")
    assert session_src.count("# i18n: ignore") == 28
    assert loop_src.count("# i18n: ignore") == 9

    # Zero benchmark / task / app names in Gen 34 prompt surfaces and new helpers.
    forbidden = re.compile(
        r"\b(?:osworld|trippza|eventix|shotcut|overleaf|gimp|"
        r"nippets|eventhub|streamview|teamchat)\b",
        re.IGNORECASE,
    )
    for text_surface in (
        build_eval_tool().description,
        cg.build_warm_evidence_verify_prompt(
            mutated_entries=["out.pptx"],
            preview_warnings=["out.pptx: 2D-flattened preview"],
        ),
        (REPO_ROOT / "local_operator" / "providers" / "clients.py").read_text(encoding="utf-8"),
        (REPO_ROOT / "local_operator" / "evaluation" / "guest_worker.py").read_text(
            encoding="utf-8"
        ),
        (REPO_ROOT / "local_operator" / "tools" / "eval.py").read_text(encoding="utf-8"),
        (REPO_ROOT / "local_operator" / "compaction" / "pruning.py").read_text(encoding="utf-8"),
        vp.detect_presentation_3d_or_morph_xml.__doc__ or "",
        ai._diff_docx_structure.__doc__ or "",
        cg.detect_early_surrender_admissions.__doc__ or "",
        cg.build_warm_evidence_verify_prompt.__doc__ or "",
    ):
        assert forbidden.search(text_surface) is None
