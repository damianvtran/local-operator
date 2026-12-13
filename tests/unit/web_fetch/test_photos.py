"""Citation photos are a display-only, public-only capability of a single answer."""

from __future__ import annotations

import asyncio
import io
import json
from collections.abc import Awaitable, Callable

import httpx
import pytest
from PIL import Image

from local_operator.harness.loop import AgentLoop, LoopContext
from local_operator.harness.source_photos import cited_photos
from local_operator.harness.types import (
    AbortSignal,
    AttachmentContent,
    ChatRequest,
    LoopConfig,
    Message,
    MessageEndEvent,
    ModelSpec,
    StreamEndEvent,
    StreamTextDelta,
    StreamToolCallDelta,
    ToolContext,
    ToolResult,
)
from local_operator.mobile.projection import ProjectionFold
from local_operator.mobile.types import SessionProjection
from local_operator.session.attachments import attachment_digest
from local_operator.session.media import session_media
from local_operator.session.transcript import Transcript
from local_operator.web_fetch import photos, service, tool
from local_operator.web_fetch.models import WebFetchSettings

PAGE = "https://shop.example/item?color=blue&style=2"
CDN = "https://cdn.example/blue.jpg"


def jpeg(color="blue", size=(240, 320)):
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, "JPEG")
    return buf.getvalue()


@pytest.fixture
def origin(tmp_path, monkeypatch):
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    monkeypatch.setattr(
        service,
        "_resolve_host_ips",
        lambda host: ["127.0.0.1" if host == "local.example" else "93.184.216.34"],
    )
    # Private access is ON for ordinary fetches. It must never carry over to photos.
    monkeypatch.setattr(tool, "load_fetch_settings", lambda _: WebFetchSettings(allow_private=True))
    seen = []
    responses: dict[str, httpx.Response | Callable[[], Awaitable[httpx.Response]]] = {}

    async def handler(request):
        seen.append(request.url.path)
        response = responses[request.url.path]
        return await response() if callable(response) else response

    factory = photos.preview_fetcher
    monkeypatch.setattr(
        photos,
        "preview_fetcher",
        lambda settings, **kw: factory(settings, transport=httpx.MockTransport(handler)),
    )
    responses["/item"] = page(CDN)
    responses["/blue.jpg"] = httpx.Response(200, content=jpeg())
    return responses, seen


def page(image):
    return httpx.Response(
        200,
        headers={"content-type": "text/html"},
        text=(
            f'<head><meta property="og:image" content="{image}"></head>'
            '<body><p>In stock today</p><img src="/other.jpg"></body>'
        ),
    )


@pytest.mark.asyncio
async def test_auto_reads_the_actual_page_once_and_retains_only_a_local_picture(origin):
    responses, seen = origin
    responses["/item"] = httpx.Response(302, headers={"location": "/colors/detail"})
    responses["/colors/detail"] = page("../blue.jpg")
    result = await tool.execute_web_fetch("fetch", {"url": PAGE, "photo": "auto"})
    assert not result.is_error and "In stock today" in result.text
    assert seen == ["/item", "/colors/detail", "/blue.jpg"]
    assert result._source_photo is not None
    source, image = result._source_photo
    assert source == PAGE and image.source_url is None
    assert image.attachment and image.attachment == attachment_digest(jpeg())
    assert (image.content_type, image.width, image.height) == ("image/jpeg", 240, 320)
    assert image.attachment not in result.model_dump_json() and len(result.content) == 1
    assert ToolResult.model_validate_json(result.model_dump_json())._source_photo is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "target",
    [
        "/hero.jpg",
        "/logo.png",
        "/favicon.ico",
        "http://cdn.example/i",
        "https://local.example/i",
        "data:image/png,AA==",
    ],
)
async def test_no_generic_art_fallback_or_unsafe_requests(origin, target):
    responses, seen = origin
    responses["/item"] = page(target)
    result = await tool.execute_web_fetch("fetch", {"url": PAGE, "photo": "auto"})
    assert seen == ["/item"] and "In stock today" in result.text
    assert not result.is_error and not result._source_photo


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "failure", ["private", "downgrade", "svg", "truncated", "tiny", "oversize", "http", "missing"]
)
async def test_bad_photo_cannot_spoil_good_page_text(origin, failure, monkeypatch):
    responses, seen = origin
    response = {
        "private": httpx.Response(302, headers={"location": "https://local.example/oops"}),
        "downgrade": httpx.Response(302, headers={"location": "http://cdn.example/oops"}),
        "svg": httpx.Response(200, headers={"content-type": "image/png"}, content=b"<svg></svg>"),
        "truncated": httpx.Response(200, content=jpeg()[:-30]),
        "tiny": httpx.Response(200, content=jpeg(size=(1, 1))),
        "oversize": httpx.Response(200, content=jpeg()),
        "http": httpx.Response(404, content=jpeg()),
        "missing": httpx.Response(200, content=jpeg()),
    }[failure]
    responses["/blue.jpg"] = response
    if failure == "missing":
        monkeypatch.setattr(photos, "cache_media", lambda *a, **kw: None)
    if failure == "oversize":
        monkeypatch.setattr(photos, "IMAGE_MAX_PIXELS", 240 * 320 - 1)
    result = await tool.execute_web_fetch("fetch", {"url": PAGE, "photo": CDN})
    assert not result.is_error and "In stock today" in result.text
    assert seen == ["/blue.jpg", "/item"] and not result._source_photo


@pytest.mark.asyncio
async def test_byte_budget_applies_even_to_a_valid_download_prefix(origin):
    responses, seen = origin
    # A server may append arbitrarily much data to a decodable first image.
    # It must still be rejected when the transport reports truncation.
    responses["/blue.jpg"] = httpx.Response(200, content=jpeg() + b"more")
    result = await tool.execute_web_fetch(
        "fetch", {"url": PAGE, "photo": CDN, "max_bytes": len(jpeg())}
    )
    assert seen == ["/blue.jpg", "/item"]
    assert not result._source_photo and "In stock today" in result.text


@pytest.mark.asyncio
async def test_photo_obeys_network_switch_confinement_and_abort(origin, tmp_path, monkeypatch):
    _, seen = origin
    args = {"url": PAGE, "photo": CDN}
    signal = AbortSignal()
    signal.abort()
    assert (await tool.execute_web_fetch("a", args, signal)).is_error
    context = ToolContext(confinement_root=str(tmp_path), cwd=str(tmp_path))
    assert (await tool.execute_web_fetch("b", args, context=context)).is_error
    monkeypatch.setattr(tool, "load_fetch_settings", lambda _: WebFetchSettings(enabled=False))
    assert (await tool.execute_web_fetch("c", args)).is_error
    assert seen == []


@pytest.mark.asyncio
async def test_abort_cancels_the_image_leg_before_its_result_can_escape(origin):
    responses, seen = origin
    signal = AbortSignal()
    stopped = asyncio.Event()

    async def parked():
        try:
            signal.abort()
            await asyncio.Event().wait()
        finally:
            stopped.set()

    responses["/blue.jpg"] = parked
    result = await tool.execute_web_fetch("a", {"url": PAGE, "photo": "auto"}, signal)
    assert seen == ["/item", "/blue.jpg"] and stopped.is_set()
    assert result.is_error and not result._source_photo


@pytest.mark.asyncio
async def test_direct_photo_survives_a_source_outage_but_cannot_be_forged(origin):
    responses, seen = origin
    responses["/item"] = httpx.Response(404)
    result = await tool.execute_web_fetch("a", {"url": PAGE, "photo": CDN, "query": "price"})
    assert result.is_error and result._source_photo and "Photo ready" in result.text
    forged = await tool.execute_web_fetch("b", {"url": PAGE, "photo": "a" * 32})
    assert forged._source_photo is None
    refused = await tool.execute_web_fetch("c", {"url": "https://local.example/", "photo": CDN})
    assert refused.is_error and not refused._source_photo
    assert seen == ["/blue.jpg", "/item", "/item"]


def test_only_visible_markdown_links_compete_for_the_photo_slots():
    def candidate(i):
        return AttachmentContent(kind="image", attachment=f"{i:032x}")

    candidates = {f"{PAGE}#{i}": candidate(i) for i in range(7)}
    candidates[PAGE] = candidate(3)
    example = f"[ignore]({PAGE}#1)"
    answer = (
        f"`{example}` !{example} <{PAGE}#1>\n\n    {example}\n\n```md\n{example}\n```\n"
        f"[**Blue** shirt]({PAGE}#3) [duplicate]({PAGE}) [again]({PAGE}#3) "
        f"[Tan]({PAGE}#2) [Green][g] [Fourth]({PAGE}#5)\n\n[g]: {PAGE}#4"
    )
    found = cited_photos(answer, candidates)
    assert [(photo.name, photo.attachment) for photo in found] == [
        (name, candidate(i).attachment) for i, name in ((3, "Blue shirt"), (2, "Tan"), (4, "Green"))
    ]


@pytest.mark.asyncio
async def test_photos_are_settled_once_not_replayed_to_provider_or_next_answer(origin, tmp_path):
    responses, seen = origin
    other = PAGE.replace("blue", "red")
    responses["/red.jpg"] = httpx.Response(200, content=jpeg("red"))
    answer = f"[Red]({other}) and [Blue]({PAGE})"
    requests: list[ChatRequest] = []

    async def stream(request, signal):
        requests.append(request)
        # A tool-bearing intermediate explicitly cites an already available
        # photo, so the nonfinal assertion isn't vacuous.
        if len(requests) <= 2:
            source, target = (
                (PAGE, CDN) if len(requests) == 1 else (other, CDN.replace("blue", "red"))
            )
            if len(requests) == 2:
                yield StreamTextDelta(delta=answer)
            yield StreamToolCallDelta(
                index=0,
                id=f"f{len(requests)}",
                name="web_fetch",
                argument_delta=json.dumps({"url": source, "photo": target}),
            )
            yield StreamEndEvent(stop_reason="toolUse")
        else:
            yield StreamTextDelta(delta=answer)
            yield StreamEndEvent(stop_reason="stop")

    fetch = tool.build_web_fetch_tool()
    assert fetch is not None
    context = LoopContext(
        system_blocks=[], tools=[fetch], tool_context=ToolContext(session_id="photos")
    )
    config = LoopConfig(
        model=ModelSpec(provider="test", model_id="test"),
        stream_fn=stream,
        convert_to_llm=lambda ms: [m for m in ms if isinstance(m, Message)],
    )
    live = ProjectionFold(SessionProjection(session_id="photos", pid=1))
    loop = AgentLoop()
    async for event in loop.run([Message.user("compare")], context, config, None):
        live.fold_event(event)
        if (
            isinstance(event, MessageEndEvent)
            and isinstance(event.message, Message)
            and event.message.tool_calls
        ):
            assert not any(isinstance(b, AttachmentContent) for b in event.message.content)
    assert seen == ["/blue.jpg", "/red.jpg"]
    directory = tmp_path / "sessions" / "photos"
    directory.mkdir(parents=True, exist_ok=True)
    await Transcript(directory).append_messages(context.messages)
    history = Transcript(directory).build_llm_history()
    final = history[-1]
    assert isinstance(final, Message) and final.text == answer
    assert [b.name for b in final.content if isinstance(b, AttachmentContent)] == ["Red", "Blue"]
    cold = ProjectionFold(SessionProjection(session_id="photos", pid=1))
    cold.fold_history(history)
    assert (
        live.projection.transcript[-1].images
        == cold.projection.transcript[-1].images
        == [{"index": i, "mime_type": "image/jpeg"} for i in range(2)]
    )
    media = session_media(tmp_path, "photos", final.id, 0, "image")
    assert media is not None and media.read(0, media.total) == jpeg("red")
    assert session_media(tmp_path, "photos", final.id, 2, "image") is None
    context.messages[:] = history
    await loop.run_to_end([Message.user("again")], context, config, None)
    assert len(requests) == 4 and len(final.content) == 3
    for msg in [*requests[-1].messages, context.messages[-1]]:
        assert isinstance(msg, Message)
        assert not any(isinstance(b, AttachmentContent) for b in msg.content)
