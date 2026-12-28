"""Rung wire behaviour, against ``httpx.MockTransport`` — no network.

What is pinned here is the contract the design froze: Radient's status/result/
cancel reads take ``request_id`` ONLY and its failures switch on ``error_type``
never prose — including the SETTLED failure shape, where a failed generation
arrives as status ``COMPLETED`` carrying ``error``/``error_type`` (agent-server
``settledStatusResult``; the hub never emits a FAILED/ERROR word); FAL drives
its queue with the response-carried URLs (and derives
them from the app path when a response omits them); OpenAI decodes both
``b64_json`` and ``url`` items and has no provider-side cancel; and every
download is bounded.
"""

from __future__ import annotations

import asyncio
import base64
import json
from contextlib import asynccontextmanager
from typing import Any, Callable

import httpx
import pytest
from pydantic import SecretStr

from local_operator.clients._http import APIError
from local_operator.imagegen import ImageRoute
from local_operator.imagegen import rungs as image_rungs
from local_operator.imagegen.errors import REASON_CLASSES

#: A 73-byte 1x1 PNG (real bytes, so nothing has to decode anything).
PNG_1X1 = bytes.fromhex(
    "89504e470d0a1a0a0000000d49484452000000010000000108060000001f15c489"
    "0000000d49444154789c626001000000ffff03000006000557bfabd4"
    "0000000049454e44ae426082"
)


def _client(handler: Callable[[httpx.Request], httpx.Response]) -> httpx.AsyncClient:
    return httpx.AsyncClient(transport=httpx.MockTransport(handler))


async def _no_pause(seconds: float) -> None:  # pragma: no cover - trivial
    return


class _Recorder:
    """Handlers append ``(request, body)`` here for post-hoc assertions."""

    def __init__(self) -> None:
        self.requests: list[httpx.Request] = []
        self.bodies: list[Any] = []

    def record(self, request: httpx.Request) -> Any:
        self.requests.append(request)
        try:
            body = json.loads(request.content) if request.content else None
        except ValueError:
            body = None
        self.bodies.append(body)
        return body

    def paths(self) -> list[str]:
        return [request.url.path for request in self.requests]


# ---------------------------------------------------------------------------
# Radient
# ---------------------------------------------------------------------------


#: The listing the EDIT tests serve: the pre-slice shape (a video row + one
#: T2I ``default``) plus the edit default at its own price — the row an
#: un-pinned edit resolves, and the one the affordability probe must price.
_EDIT_MODELS: list[dict[str, Any]] = [
    {"id": "other-model", "type": "video"},
    {"id": "flux/dev", "type": "image", "default": True, "unit_price_usd": 0.05},
    {
        "id": "openai/gpt-image-2.5/sunburst/edit",
        "type": "image",
        "edit_default": True,
        "unit_price_usd": 0.08,
    },
]

#: A 1x1 PNG data URI, the shape the tool builds from a local source file.
_EDIT_SOURCE = "data:image/png;base64,AAAA"


def _radient_handler(
    recorder: _Recorder,
    *,
    statuses: list[dict[str, Any]] | None = None,
    result: dict[str, Any] | None = None,
    capacity: dict[str, Any] | None = None,
    capacity_status: int = 200,
    models: list[dict[str, Any]] | None = None,
) -> Callable[[httpx.Request], httpx.Response]:
    status_script = list(statuses or [{"status": "IN_QUEUE"}, {"status": "COMPLETED"}])

    def handler(request: httpx.Request) -> httpx.Response:
        recorder.record(request)
        path = request.url.path
        if path.endswith("/tools/media/models"):
            return httpx.Response(
                200,
                json={
                    "models": (
                        models
                        if models is not None
                        else [
                            {"id": "other-model", "type": "video"},
                            {
                                "id": "flux/dev",
                                "type": "image",
                                "default": True,
                                "unit_price_usd": 0.05,
                            },
                        ]
                    )
                },
            )
        if path.endswith("/me/billing-sources/capacity"):
            if capacity_status != 200:
                return httpx.Response(capacity_status, json={})
            return httpx.Response(200, json=capacity or {"total_balance": 10.0})
        if path.endswith("/tools/media/generate"):
            return httpx.Response(
                200,
                json={"request_id": "r1", "status": "IN_QUEUE", "cost_usd": 0.08},
            )
        if path.endswith("/tools/media/status"):
            payload = status_script.pop(0) if status_script else {"status": "COMPLETED"}
            return httpx.Response(200, json=payload)
        if path.endswith("/tools/media/result"):
            if result is not None:
                return httpx.Response(200, json=result)
            return httpx.Response(
                200,
                json={
                    "images": [
                        {
                            "url": "https://img.test/one.png",
                            "width": 1024,
                            "height": 1024,
                            "content_type": "image/png",
                        }
                    ]
                },
            )
        if request.url.host == "img.test":
            return httpx.Response(200, content=PNG_1X1, headers={"content-type": "image/png"})
        return httpx.Response(404, json={"error": "unexpected"})

    return handler


@pytest.mark.asyncio
async def test_radient_settled_status_figure_replaces_the_quote_and_is_billed() -> None:
    # agent-server: submit answers the QUOTE (0.08 in the fake), the terminal
    # status carries the SETTLED figure (``settled: true``) that equals the
    # ledger - that one is a charge, so it wins and is labelled ``billed``.
    recorder = _Recorder()
    async with _client(
        _radient_handler(
            recorder,
            statuses=[{"status": "COMPLETED", "settled": True, "cost_usd": 0.05, "units": 1}],
        )
    ) as client:
        result = await _run_radient(client)

    assert result.cost_usd == 0.05
    assert result.cost_source == "reported"
    assert result.billing_basis == "billed"
    assert result.cost_provenance is not None and "settled" in result.cost_provenance


@pytest.mark.asyncio
async def test_radient_settled_zero_is_a_billed_zero_not_the_quote() -> None:
    recorder = _Recorder()
    async with _client(
        _radient_handler(
            recorder, statuses=[{"status": "COMPLETED", "settled": True, "cost_usd": 0.0}]
        )
    ) as client:
        result = await _run_radient(client)

    assert result.cost_usd == 0.0
    assert result.billing_basis == "billed"


@pytest.mark.asyncio
async def test_radient_unsettled_status_cost_keeps_the_quote_as_estimated() -> None:
    # A ``cost_usd`` on a status payload WITHOUT ``settled: true`` is not a
    # charge: the quote and the ``estimated`` label stand.
    recorder = _Recorder()
    async with _client(
        _radient_handler(
            recorder, statuses=[{"status": "COMPLETED", "settled": False, "cost_usd": 9.99}]
        )
    ) as client:
        result = await _run_radient(client)

    assert result.cost_usd == 0.08
    assert result.billing_basis == "estimated"


async def _run_radient(client: httpx.AsyncClient):
    return await image_rungs.run_radient(
        prompt="a cat",
        base_url="https://hub.test",
        credential="cred",
        num_images=1,
        image_size="square_hd",
        seed=None,
        strength=None,
        source_urls=None,
        model=None,
        handle=image_rungs.CancelHandle(),
        emit=None,
        pause=_no_pause,
        client=client,
    )


@pytest.mark.asyncio
async def test_radient_happy_path_request_id_only_and_passthrough() -> None:
    recorder = _Recorder()
    handle = image_rungs.CancelHandle()
    progress: list[tuple[str, dict[str, Any]]] = []
    async with _client(
        _radient_handler(
            recorder,
            statuses=[
                {"status": "IN_QUEUE", "queue_position": 2},
                {
                    "status": "IN_PROGRESS",
                    "logs": [{"message": "step 1 of 4", "timestamp": 1700000000}],
                },
                {"status": "COMPLETED"},
            ],
        )
    ) as client:
        result = await image_rungs.run_radient(
            prompt="a cat",
            base_url="https://hub.test",
            credential="cred",
            num_images=2,
            image_size="square_hd",
            seed=42,
            strength=None,
            source_urls=None,
            model=None,
            handle=handle,
            emit=lambda text, details: progress.append((text, details)),
            pause=_no_pause,
            client=client,
        )

    assert result.model == "flux/dev", "the default is read off the live list"
    assert result.generation_id == "r1"
    assert result.cost_usd == 0.08
    # The status never said ``settled``: the figure is still the submit-time
    # QUOTE, so it is labelled ``estimated`` (the amount/source are unchanged).
    assert result.cost_source == "reported"
    assert result.billing_basis == "estimated"
    assert result.cost_provenance is not None and "quote" in result.cost_provenance
    assert len(result.assets) == 1
    asset = result.assets[0]
    assert asset.data == PNG_1X1
    assert asset.content_type == "image/png"
    assert (asset.width, asset.height) == (1024, 1024)

    # request_id ONLY on status/result — no model param (freeze note).
    for request in recorder.requests:
        if request.url.path.endswith(("/tools/media/status", "/tools/media/result")):
            assert list(request.url.params.keys()) == ["request_id"]

    # The bearer rides EVERY hub call — models, capacity, generate, status and
    # result. The 2026-10-08 defect was exactly a call missing it, so this is
    # pinned per-path rather than on the generate call alone.
    hub_requests = [r for r in recorder.requests if r.url.host == "hub.test"]
    assert {r.url.path for r in hub_requests} == {
        "/tools/media/models",
        "/me/billing-sources/capacity",
        "/tools/media/generate",
        "/tools/media/status",
        "/tools/media/result",
    }
    for request in hub_requests:
        assert request.headers["authorization"] == "Bearer cred", request.url.path
    # ...and NOTHING else does: asset downloads go to the provider's own origin
    # and must never receive the account bearer.
    downloads = [r for r in recorder.requests if r.url.host == "img.test"]
    assert downloads, "sanity: the asset download happened through the same client"
    for request in downloads:
        assert "authorization" not in request.headers

    generate_body = next(
        body
        for request, body in zip(recorder.requests, recorder.bodies)
        if request.url.path.endswith("/tools/media/generate")
    )
    assert generate_body == {
        "model": "flux/dev",
        "prompt": "a cat",
        "num_images": 2,
        "image_size": "square_hd",
        "seed": 42,
    }, "flat passthrough, nothing invented"

    stages = [details["stage"] for _, details in progress]
    assert "queued" in stages and "in_progress" in stages
    assert (
        "downloading" not in stages
    ), "the download phase folds into in_progress (Q7 canonical vocabulary)"
    # The canonical field set (Q7 wire scope) rides EVERY update; a value no
    # provider supplied is an honest None, never a synthesized stand-in.
    canonical = {"stage", "queue_position", "progress_fraction", "log_lines", "error", "error_type"}
    assert all(canonical <= set(details) for _, details in progress)
    assert all(
        details["progress_fraction"] is None for _, details in progress
    ), "no provider reports a fraction; None, never synthesized"
    assert all(
        details["error"] is None and details["error_type"] is None for _, details in progress
    )
    queued_update = next(details for _, details in progress if details["stage"] == "queued")
    assert queued_update["queue_position"] == 2
    assert queued_update["log_lines"] is None, "no logs on that payload -> null, not []"
    running_update = next(details for _, details in progress if details["stage"] == "in_progress")
    assert running_update["log_lines"] == [
        {"message": "step 1 of 4", "timestamp": 1700000000}
    ], "the provider's logs list passes through verbatim"
    assert all(details["provider"] == "radient" for _, details in progress)
    # Terminal: nothing left for a cancel to do.
    assert handle.provider is None


@pytest.mark.asyncio
async def test_an_edit_walks_the_wire_with_image_url_size_prompt_and_no_source_url() -> None:
    """The edit wire post-hub-slice: canonical ``image_url`` beside ALWAYS
    ``prompt`` + ``image_size``; the pre-slice ``source_url`` key is gone (the
    hub refuses it), and the settled terminal figure is billed.
    """
    recorder = _Recorder()
    handle = image_rungs.CancelHandle()
    async with _client(
        _radient_handler(
            recorder,
            models=_EDIT_MODELS,
            statuses=[{"status": "COMPLETED", "settled": True, "cost_usd": 0.05268, "units": 1}],
        )
    ) as client:
        result = await image_rungs.run_radient(
            prompt="Change the headline to Q3",
            base_url="https://hub.test",
            credential="cred",
            num_images=1,
            image_size="square_hd",
            seed=None,
            strength=None,
            source_urls=[_EDIT_SOURCE],
            model=None,
            handle=handle,
            emit=None,
            pause=_no_pause,
            client=client,
        )

    assert (
        result.model == "openai/gpt-image-2.5/sunburst/edit"
    ), "an un-pinned edit resolves the edit default, never the T2I default"
    assert result.cost_usd == 0.05268
    assert result.billing_basis == "billed"
    generate_body = next(
        body
        for request, body in zip(recorder.requests, recorder.bodies)
        if request.url.path.endswith("/tools/media/generate")
    )
    assert generate_body == {
        "model": "openai/gpt-image-2.5/sunburst/edit",
        "prompt": "Change the headline to Q3",
        "num_images": 1,
        "image_size": "square_hd",
        "image_url": _EDIT_SOURCE,
    }, "canonical image_url only; no source_url key and nothing invented"
    # The hub request id rides the result (``generation_id``); the handle was
    # CLEARED at the terminal state by design, so a late cancel reads
    # "nothing to cancel" instead of an ALREADY_COMPLETED round-trip.
    assert result.generation_id == "r1"
    assert handle.request_id is None, "the terminal clear() ran"


@pytest.mark.asyncio
async def test_a_multi_source_edit_sends_the_canonical_image_urls_list() -> None:
    """N>1 rides ``image_urls`` (D1); the single-source ``image_url`` spelling
    is not reused, and the list preserves the caller's order."""
    recorder = _Recorder()
    sources = ["data:image/png;base64,AAAA", "https://example.com/two.png"]
    async with _client(
        _radient_handler(
            recorder,
            models=_EDIT_MODELS,
            statuses=[{"status": "COMPLETED", "settled": True, "cost_usd": 0.08, "units": 1}],
        )
    ) as client:
        result = await image_rungs.run_radient(
            prompt="merge these",
            base_url="https://hub.test",
            credential="cred",
            num_images=1,
            image_size="square_hd",
            seed=None,
            strength=None,
            source_urls=list(sources),
            model=None,
            handle=image_rungs.CancelHandle(),
            emit=None,
            pause=_no_pause,
            client=client,
        )
    assert result.cost_usd == 0.08
    generate_body = next(
        body
        for request, body in zip(recorder.requests, recorder.bodies)
        if request.url.path.endswith("/tools/media/generate")
    )
    assert generate_body["image_urls"] == sources
    assert "image_url" not in generate_body


@pytest.mark.asyncio
async def test_a_multi_source_edit_above_the_pins_live_ceiling_skips_pre_send() -> None:
    """The pin's listed ``max_sources`` is read pre-send (D2): above it the
    rung SKIPS with the ceiling named, spending nothing."""
    recorder = _Recorder()
    models = [
        {
            "id": "openai/gpt-image-2.5/sunburst/edit",
            "type": "image",
            "edit_default": True,
            "unit_price_usd": 0.08,
            "max_sources": 2,
        },
    ]
    async with _client(_radient_handler(recorder, models=models)) as client:
        with pytest.raises(image_rungs.RungSkipped) as caught:
            await image_rungs.run_radient(
                prompt="merge three",
                base_url="https://hub.test",
                credential="cred",
                num_images=1,
                image_size="square_hd",
                seed=None,
                strength=None,
                source_urls=[
                    "data:image/png;base64,AAAA",
                    "data:image/png;base64,BBBB",
                    "data:image/png;base64,CCCC",
                ],
                model=None,
                handle=image_rungs.CancelHandle(),
                emit=None,
                pause=_no_pause,
                client=client,
            )
    assert caught.value.reason_class == "unsupported"
    assert (
        "Radient edit pin openai/gpt-image-2.5/sunburst/edit accepts up to 2 sources; "
        "3 requested"
    ) in str(caught.value)
    assert "pin a higher-ceiling model or reduce the sources." in str(caught.value)
    assert not any(
        path.endswith("/tools/media/generate") for path in recorder.paths()
    ), "nothing was submitted"


@pytest.mark.asyncio
async def test_a_multi_source_edit_with_an_unreadable_ceiling_still_sends() -> None:
    """A listing row without ``max_sources`` must not block: the hub is the
    fail-closed authority and its refusal is pre-vendor and free (D2)."""
    recorder = _Recorder()
    sources = ["data:image/png;base64,AAAA", "data:image/png;base64,BBBB"]
    async with _client(
        _radient_handler(
            recorder,
            models=_EDIT_MODELS,
            statuses=[{"status": "COMPLETED", "settled": True, "cost_usd": 0.08, "units": 1}],
        )
    ) as client:
        result = await image_rungs.run_radient(
            prompt="merge these",
            base_url="https://hub.test",
            credential="cred",
            num_images=1,
            image_size="square_hd",
            seed=None,
            strength=None,
            source_urls=list(sources),
            model=None,
            handle=image_rungs.CancelHandle(),
            emit=None,
            pause=_no_pause,
            client=client,
        )
    assert result.assets, "the send happened — no ceiling to read is not a refusal"
    generate_body = next(
        body
        for request, body in zip(recorder.requests, recorder.bodies)
        if request.url.path.endswith("/tools/media/generate")
    )
    assert generate_body["image_urls"] == sources


def test_hub_reason_error_appends_the_reason_and_keeps_the_typed_fields() -> None:
    exc = APIError(
        "request refused",
        status_code=400,
        code="media_rejected",
        details={"reason": "source ceiling of 16 exceeded"},
    )
    wrapped = image_rungs._hub_reason_error(exc)
    assert str(wrapped) == "request refused (source ceiling of 16 exceeded)"
    assert wrapped.status_code == 400
    assert wrapped.code == "media_rejected"
    assert wrapped.details == {"reason": "source ceiling of 16 exceeded"}


def test_hub_reason_error_omits_without_a_reason_or_when_already_present() -> None:
    """The field is consumed ADDITIVELY: an older hub (no field), a
    reasonless refusal, or a reason already in the message all pass through
    the same exception object."""
    plain = APIError("request refused", status_code=400, details={})
    assert image_rungs._hub_reason_error(plain) is plain
    empty = APIError("request refused", status_code=400, details={"reason": ""})
    assert image_rungs._hub_reason_error(empty) is empty
    already = APIError(
        "request refused: source ceiling of 16 exceeded",
        status_code=400,
        details={"reason": "source ceiling of 16 exceeded"},
    )
    assert image_rungs._hub_reason_error(already) is already


@pytest.mark.asyncio
async def test_a_refused_submit_surfaces_the_hubs_additive_reason() -> None:
    """The submit consumes ``details.reason`` end-to-end: the sentence is
    appended to the raised message, the typed fields stay put."""
    recorder = _Recorder()

    def handler(request: httpx.Request) -> httpx.Response:
        recorder.record(request)
        if request.url.path.endswith("/tools/media/models"):
            return httpx.Response(200, json={"models": _EDIT_MODELS})
        if request.url.path.endswith("/me/billing-sources/capacity"):
            return httpx.Response(200, json={"total_balance": 10.0})
        if request.url.path.endswith("/tools/media/generate"):
            return httpx.Response(
                400,
                json={
                    "error": "request refused",
                    "code": "media_rejected",
                    "details": {"reason": "source ceiling of 16 exceeded"},
                },
            )
        return httpx.Response(404, json={"error": "unexpected"})

    async with _client(handler) as client:
        with pytest.raises(APIError) as caught:
            await image_rungs.run_radient(
                prompt="too many",
                base_url="https://hub.test",
                credential="cred",
                num_images=1,
                image_size="square_hd",
                seed=None,
                strength=None,
                source_urls=[_EDIT_SOURCE],
                model=None,
                handle=image_rungs.CancelHandle(),
                emit=None,
                pause=_no_pause,
                client=client,
            )
    assert caught.value.status_code == 400
    assert caught.value.code == "media_rejected"
    assert caught.value.details["reason"] == "source ceiling of 16 exceeded"
    assert str(caught.value).endswith("(source ceiling of 16 exceeded)")


@pytest.mark.asyncio
async def test_a_transient_status_blip_is_retried_on_the_read_only() -> None:
    """D9: one bounded retry on the idempotent status read; the SUBMIT must
    still have run exactly once (a blip must not orphan a billed job, and a
    re-POST must never happen)."""
    recorder = _Recorder()
    calls = {"status": 0, "generate": 0}
    inner = _radient_handler(recorder, models=_EDIT_MODELS)

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/tools/media/generate"):
            calls["generate"] += 1
        if request.url.path.endswith("/tools/media/status"):
            calls["status"] += 1
            if calls["status"] == 1:
                recorder.record(request)
                return httpx.Response(503, json={"error": "blip"})
        return inner(request)

    async with _client(handler) as client:
        result = await image_rungs.run_radient(
            prompt="one more go",
            base_url="https://hub.test",
            credential="cred",
            num_images=1,
            image_size="square_hd",
            seed=None,
            strength=None,
            source_urls=[_EDIT_SOURCE],
            model=None,
            handle=image_rungs.CancelHandle(),
            emit=None,
            pause=_no_pause,
            client=client,
        )
    assert calls["status"] == 3, "the 503 was retried once, then polled to completion"
    assert calls["generate"] == 1, "the submit ran exactly once"
    assert result.assets, "the run completed after the retry"


@pytest.mark.asyncio
async def test_a_submit_failure_is_never_retried() -> None:
    """D9: a blind re-POST can double-queue and double-bill; failover is the
    remedy."""
    recorder = _Recorder()
    calls = {"generate": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        recorder.record(request)
        if request.url.path.endswith("/tools/media/models"):
            return httpx.Response(200, json={"models": _EDIT_MODELS})
        if request.url.path.endswith("/me/billing-sources/capacity"):
            return httpx.Response(200, json={"total_balance": 10.0})
        if request.url.path.endswith("/tools/media/generate"):
            calls["generate"] += 1
            return httpx.Response(500, json={"error": "boom"})
        return httpx.Response(404, json={"error": "unexpected"})

    async with _client(handler) as client:
        with pytest.raises(APIError):
            await image_rungs.run_radient(
                prompt="one try only",
                base_url="https://hub.test",
                credential="cred",
                num_images=1,
                image_size="square_hd",
                seed=None,
                strength=None,
                source_urls=[_EDIT_SOURCE],
                model=None,
                handle=image_rungs.CancelHandle(),
                emit=None,
                pause=_no_pause,
                client=client,
            )
    assert calls["generate"] == 1, "a submit is never replayed"


@pytest.mark.asyncio
async def test_an_edit_with_no_model_prices_the_edit_default_row() -> None:
    """Affordability reads the EDIT DEFAULT row's price, not the T2I one.

    Balance 0.06 sits between the two listed prices (≥ flux/dev's 0.05, <
    sunburst edit's 0.08): a picker or price read that followed
    ``default: true`` would PROCEED — only the post-flip reading skips.
    """
    recorder = _Recorder()
    async with _client(
        _radient_handler(recorder, models=_EDIT_MODELS, capacity={"total_balance": 0.06})
    ) as client:
        with pytest.raises(image_rungs.RungSkipped) as caught:
            await image_rungs.run_radient(
                prompt="Change the headline to Q3",
                base_url="https://hub.test",
                credential="cred",
                num_images=1,
                image_size="square_hd",
                seed=None,
                strength=None,
                source_urls=[_EDIT_SOURCE],
                model=None,
                handle=image_rungs.CancelHandle(),
                emit=None,
                pause=_no_pause,
                client=client,
            )
    assert caught.value.reason_class == "insufficient_balance"
    assert "0.0800" in str(caught.value), "the edit default's price was the one compared"
    assert not any(path.endswith("/tools/media/generate") for path in recorder.paths())


@pytest.mark.asyncio
async def test_an_edit_without_an_edit_default_fails_closed_never_the_t2i_default() -> None:
    """A listing with no ``edit_default`` row refuses the un-pinned edit.

    Falling back to ``default: true`` (a T2I pin) is the hub's own rejected
    class (silent billed text-to-image), so the client twin fails the same
    way: ``invalid_response`` before any generate call.
    """
    recorder = _Recorder()
    async with _client(_radient_handler(recorder)) as client:
        with pytest.raises(APIError) as caught:
            await image_rungs.run_radient(
                prompt="Change the headline to Q3",
                base_url="https://hub.test",
                credential="cred",
                num_images=1,
                image_size="square_hd",
                seed=None,
                strength=None,
                source_urls=[_EDIT_SOURCE],
                model=None,
                handle=image_rungs.CancelHandle(),
                emit=None,
                pause=_no_pause,
                client=client,
            )
    assert caught.value.code == "invalid_response"
    assert "edit default" in str(caught.value)
    assert not any(path.endswith("/tools/media/generate") for path in recorder.paths())


@pytest.mark.asyncio
async def test_a_caller_pinned_model_passes_verbatim_on_an_edit() -> None:
    """A pinned id is never second-guessed; its absence from the listing
    only drops the affordability comparison (a price this probe cannot read
    must not strand a working rung). A non-source pin pinned WITH a source
    fails forward at the hub (400 ``media_rejected``, no charge) instead.
    """
    recorder = _Recorder()
    async with _client(_radient_handler(recorder, models=_EDIT_MODELS)) as client:
        result = await image_rungs.run_radient(
            prompt="Change the headline to Q3",
            base_url="https://hub.test",
            credential="cred",
            num_images=1,
            image_size="square_hd",
            seed=None,
            strength=None,
            source_urls=[_EDIT_SOURCE],
            model="nano-banana-2/edit",
            handle=image_rungs.CancelHandle(),
            emit=None,
            pause=_no_pause,
            client=client,
        )
    assert result.model == "nano-banana-2/edit"
    generate_body = next(
        body
        for request, body in zip(recorder.requests, recorder.bodies)
        if request.url.path.endswith("/tools/media/generate")
    )
    assert generate_body["model"] == "nano-banana-2/edit"
    assert generate_body["image_url"] == _EDIT_SOURCE


@pytest.mark.asyncio
async def test_a_radient_edit_carries_strength_verbatim_and_never_flags_ignored() -> None:
    """The wire half of the N1 pin (agent review round 1): the passthrough
    the ``STRENGTH_ROUTES`` membership rests on.

    ``strength`` rides the hub's verbatim body passthrough (the sunburst
    schema is silent on it; no drop signal exists), so an edit must CARRY it
    and the result must not synthesize an ignored claim. Dropping the body
    line fails here; dropping RADIENT from ``STRENGTH_ROUTES`` fails the
    image_tool sibling (``test_a_radient_edit_records_no_ignored_marker``).
    """
    recorder = _Recorder()
    async with _client(
        _radient_handler(
            recorder,
            models=_EDIT_MODELS,
            statuses=[{"status": "COMPLETED", "settled": True, "cost_usd": 0.08, "units": 1}],
        )
    ) as client:
        result = await image_rungs.run_radient(
            prompt="Change the headline to Q3",
            base_url="https://hub.test",
            credential="cred",
            num_images=1,
            image_size="square_hd",
            seed=None,
            strength=0.6,
            source_urls=[_EDIT_SOURCE],
            model=None,
            handle=image_rungs.CancelHandle(),
            emit=None,
            pause=_no_pause,
            client=client,
        )
    assert result.strength_ignored is False, "Radient must never synthesize a drop it cannot see"
    generate_body = next(
        body
        for request, body in zip(recorder.requests, recorder.bodies)
        if request.url.path.endswith("/tools/media/generate")
    )
    assert generate_body["strength"] == 0.6, "the passthrough line is load-bearing"
    assert generate_body["image_url"] == _EDIT_SOURCE


def test_emit_progress_swallows_a_raising_emitter() -> None:
    """The rungs' guard (reviewer round-1 pin): progress never rides control flow.

    A raising emitter must never escape into its caller — the poll loop, the
    cascade's failure path, or a cancellation handler. ``None`` stays a no-op.
    """

    def raiser(text: str, details: dict[str, Any]) -> None:
        raise RuntimeError("emitter exploded")

    image_rungs.emit_progress(raiser, "line", stage="queued")  # must not raise
    image_rungs.emit_progress(None, "line", stage="queued")  # no-op


@pytest.mark.asyncio
async def test_radient_affordability_skips_the_rung() -> None:
    recorder = _Recorder()
    async with _client(_radient_handler(recorder, capacity={"total_balance": 0.01})) as client:
        with pytest.raises(image_rungs.RungSkipped) as caught:
            await image_rungs.run_radient(
                prompt="a cat",
                base_url="https://hub.test",
                credential="cred",
                num_images=1,
                image_size="square_hd",
                seed=None,
                strength=None,
                source_urls=None,
                model=None,
                handle=image_rungs.CancelHandle(),
                emit=None,
                pause=_no_pause,
                client=client,
            )
    assert caught.value.reason_class == "insufficient_balance"
    assert not any(path.endswith("/tools/media/generate") for path in recorder.paths())


@pytest.mark.asyncio
async def test_radient_capacity_probe_failure_proceeds_optimistically() -> None:
    """A probe that cannot answer must not strand a working rung."""
    recorder = _Recorder()
    async with _client(_radient_handler(recorder, capacity_status=404)) as client:
        result = await image_rungs.run_radient(
            prompt="a cat",
            base_url="https://hub.test",
            credential="cred",
            num_images=1,
            image_size="square_hd",
            seed=None,
            strength=None,
            source_urls=None,
            model=None,
            handle=image_rungs.CancelHandle(),
            emit=None,
            pause=_no_pause,
            client=client,
        )
    assert result.generation_id == "r1"
    assert any(path.endswith("/tools/media/generate") for path in recorder.paths())


@pytest.mark.asyncio
async def test_radient_affordability_reads_the_result_envelope() -> None:
    """The LIVE capacity shape nests ``total_balance`` under ``result``.

    Measured against production 2026-10-08: the hub answers
    ``{"msg": ..., "result": {"total_balance": ...}}``. A low balance inside
    the envelope must skip the rung exactly as a top-level one does — a
    silently unread balance would turn the affordability gate into a no-op.
    """
    recorder = _Recorder()
    envelope = {"msg": "Billing capacity retrieved", "result": {"total_balance": 0.01}}
    async with _client(_radient_handler(recorder, capacity=envelope)) as client:
        with pytest.raises(image_rungs.RungSkipped) as caught:
            await image_rungs.run_radient(
                prompt="a cat",
                base_url="https://hub.test",
                credential="cred",
                num_images=1,
                image_size="square_hd",
                seed=None,
                strength=None,
                source_urls=None,
                model=None,
                handle=image_rungs.CancelHandle(),
                emit=None,
                pause=_no_pause,
                client=client,
            )
    assert caught.value.reason_class == "insufficient_balance"
    assert not any(path.endswith("/tools/media/generate") for path in recorder.paths())


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "capacity",
    [
        {"total_balance": 0.0, "has_unlimited_source": True},
        {
            "msg": "Billing capacity retrieved",
            "result": {"total_balance": 0.0, "has_unlimited_source": True},
        },
        {
            "total_balance": 0.0,
            "sources": [
                {"billing_account_id": "ba_1", "available": True, "billing_mode": "postpaid"}
            ],
        },
        {"sources": [{"billing_account_id": "ba_2", "billing_mode": "comp"}]},
    ],
)
async def test_radient_unlimited_source_satisfies_the_affordability_probe(
    capacity: dict[str, Any],
) -> None:
    """A postpaid/comp source funds usage outside the balance: the probe passes
    with total_balance 0 (design §6.3 capacity probe)."""
    recorder = _Recorder()
    async with _client(_radient_handler(recorder, capacity=capacity)) as client:
        result = await image_rungs.run_radient(
            prompt="a cat",
            base_url="https://hub.test",
            credential="cred",
            num_images=1,
            image_size="square_hd",
            seed=None,
            strength=None,
            source_urls=None,
            model=None,
            handle=image_rungs.CancelHandle(),
            emit=None,
            pause=_no_pause,
            client=client,
        )
    assert result.generation_id == "r1"
    assert any(path.endswith("/tools/media/generate") for path in recorder.paths())


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "capacity",
    [
        {"total_balance": 0.01, "has_unlimited_source": False},
        {"total_balance": 0.01, "sources": [{"available": True, "billing_mode": "enterprise"}]},
        {"total_balance": 0.01, "sources": [{"available": True, "billing_mode": "prepaid"}]},
        {"total_balance": 0.01, "sources": [{"available": True, "billing_mode": "POSTPAID"}]},
        {"total_balance": 0.01, "sources": [{"available": False, "billing_mode": "postpaid"}]},
        {"total_balance": 0.01, "has_unlimited_source": "true"},
    ],
)
async def test_radient_unknown_mode_keeps_the_prepaid_affordability_gate(
    capacity: dict[str, Any],
) -> None:
    """Fail-safe: an unknown/prepaid mode or an inactive source never unlocks the probe."""
    recorder = _Recorder()
    async with _client(_radient_handler(recorder, capacity=capacity)) as client:
        with pytest.raises(image_rungs.RungSkipped) as caught:
            await image_rungs.run_radient(
                prompt="a cat",
                base_url="https://hub.test",
                credential="cred",
                num_images=1,
                image_size="square_hd",
                seed=None,
                strength=None,
                source_urls=None,
                model=None,
                handle=image_rungs.CancelHandle(),
                emit=None,
                pause=_no_pause,
                client=client,
            )
    assert caught.value.reason_class == "insufficient_balance"
    assert not any(path.endswith("/tools/media/generate") for path in recorder.paths())


def test_the_no_signal_backoff_is_bounded() -> None:
    """pause=None callers get 2 s -> 4 s -> 8 s(cap) — never an unbounded wait."""
    assert image_rungs._no_signal_poll_interval(0.0) == image_rungs.IMAGE_POLL_INTERVAL_S
    assert image_rungs._no_signal_poll_interval(30.0) == 4.0
    assert image_rungs._no_signal_poll_interval(60.0) == image_rungs.IMAGE_POLL_NO_SIGNAL_CAP_S
    assert image_rungs._no_signal_poll_interval(9_999.0) == image_rungs.IMAGE_POLL_NO_SIGNAL_CAP_S


@pytest.mark.asyncio
async def test_a_pauseless_poller_still_waits(monkeypatch: pytest.MonkeyPatch) -> None:
    """The round-1 pace pin: with ``pause=None`` (the no-signal caller) the poll
    loop consults the bounded pacer instead of racing back-to-back reads."""
    waited: list[float] = []

    def pacer(elapsed_s: float) -> float:
        waited.append(elapsed_s)
        return 0.0  # keep the test instant; the interval values are pinned just above

    monkeypatch.setattr(image_rungs, "_no_signal_poll_interval", pacer)
    recorder = _Recorder()
    async with _client(
        _radient_handler(recorder, statuses=[{"status": "IN_QUEUE"}, {"status": "COMPLETED"}])
    ) as client:
        result = await image_rungs.run_radient(
            prompt="a cat",
            base_url="https://hub.test",
            credential="cred",
            num_images=1,
            image_size="square_hd",
            seed=None,
            strength=None,
            source_urls=None,
            model=None,
            handle=image_rungs.CancelHandle(),
            emit=None,
            pause=None,
            client=client,
        )
    assert result.generation_id == "r1"
    assert waited, "the loop paced the poll instead of hot-polling"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("error_type", "expected_code"),
    [
        ("media_rejected", "media_rejected"),
        ("media_failed", "media_failed"),
        ("media_rate_limited", "media_rate_limited"),
        ("media_unavailable", "media_unavailable"),
        ("something_else", "upstream"),
    ],
)
async def test_radient_failed_switches_on_error_type_not_prose(
    error_type: str, expected_code: str
) -> None:
    recorder = _Recorder()
    failure = {"status": "FAILED", "error_type": error_type, "error": "the platform sentence"}
    async with _client(_radient_handler(recorder, statuses=[failure])) as client:
        with pytest.raises(APIError) as caught:
            await image_rungs.run_radient(
                prompt="a cat",
                base_url="https://hub.test",
                credential="cred",
                num_images=1,
                image_size="square_hd",
                seed=None,
                strength=None,
                source_urls=None,
                model=None,
                handle=image_rungs.CancelHandle(),
                emit=None,
                pause=_no_pause,
                client=client,
            )
    assert caught.value.code == expected_code
    assert str(caught.value) == "the platform sentence"


@pytest.mark.asyncio
@pytest.mark.parametrize("status", ["FAILED", "ERROR"])
async def test_radient_legacy_status_word_alone_still_classifies_upstream(status: str) -> None:
    # Extends the pinned FAILED-word pin above: the status WORD alone — no
    # ``error`` and no ``error_type`` at all — must still raise rather than be
    # read as progress, with the platform-neutral sentence as the message.
    recorder = _Recorder()
    async with _client(_radient_handler(recorder, statuses=[{"status": status}])) as client:
        with pytest.raises(APIError) as caught:
            await _run_radient(client)

    assert caught.value.code == "upstream"
    assert str(caught.value) == "Radient reported the generation as FAILED."


# ---------------------------------------------------------------------------
# Radient: the SETTLED failure shape — status COMPLETED carrying the failure
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_radient_completed_status_carrying_error_classifies_before_completed() -> None:
    # agent-server's REAL failure shape (``settledStatusResult`` for
    # MediaSettlementFailed): status ``COMPLETED`` carrying
    # ``error``/``error_type`` — the hub never emits a FAILED/ERROR word
    # (docs/MEDIA-PROVIDERS.md section 5.5, hold H9). The failure must be
    # classified BEFORE COMPLETED is treated as terminal: pre-fix this fell
    # through to the result read and surfaced as ``invalid_response``
    # ("completed the job but returned no asset URLs"), a real failure
    # misreported as a protocol error, and the walk failed forward.
    recorder = _Recorder()
    failure = {
        "status": "COMPLETED",
        "error": "This generation failed.",
        "error_type": "media_failed",
        "settled": True,
        "units": 0,
        "cost_usd": 0,
    }
    async with _client(
        _radient_handler(recorder, statuses=[{"status": "IN_QUEUE"}, failure])
    ) as client:
        with pytest.raises(APIError) as caught:
            await _run_radient(client)

    assert caught.value.code == "media_failed"
    assert str(caught.value) == "This generation failed."
    # Stopped AT the status read: no result read, no asset download — a failed
    # generation emits no result (no assets, and the settled zero on the
    # payload is never adopted as an amount).
    assert recorder.paths() == [
        "/tools/media/models",
        "/me/billing-sources/capacity",
        "/tools/media/generate",
        "/tools/media/status",
        "/tools/media/status",
    ]


@pytest.mark.asyncio
async def test_radient_completed_result_carrying_error_is_media_failed_never_downloads() -> None:
    # The result-side R1-2 branch: a clean COMPLETED status, then /result
    # answers COMPLETED + error/error_type with ``output`` omitted. The check
    # runs BEFORE the asset rows are read: the failure is classified and
    # nothing is downloaded or emitted (pre-fix this became the no-assets
    # ``invalid_response`` after a pointless /result read).
    recorder = _Recorder()
    result_failure = {
        "status": "COMPLETED",
        "error": "This generation failed.",
        "error_type": "media_failed",
    }
    async with _client(
        _radient_handler(
            recorder,
            statuses=[{"status": "IN_QUEUE"}, {"status": "COMPLETED"}],
            result=result_failure,
        )
    ) as client:
        with pytest.raises(APIError) as caught:
            await _run_radient(client)

    assert caught.value.code == "media_failed"
    assert str(caught.value) == "This generation failed."
    assert "/tools/media/result" in recorder.paths(), "sanity: the result read happened"
    assert not [
        r for r in recorder.requests if r.url.host == "img.test"
    ], "the result-side failure check runs before the asset download"


@pytest.mark.asyncio
async def test_radient_completed_error_text_only_is_upstream_not_a_swallowed_success() -> None:
    # Robustness, not claimed emitted (lane repro variant C): a COMPLETED
    # payload carrying only free-text ``error`` must not be read as success.
    # With no structured token the code is ``upstream``; prose rides through
    # as the message and is never parsed for classification.
    recorder = _Recorder()
    async with _client(
        _radient_handler(recorder, statuses=[{"status": "COMPLETED", "error": "something broke"}])
    ) as client:
        with pytest.raises(APIError) as caught:
            await _run_radient(client)

    assert caught.value.code == "upstream"
    assert str(caught.value) == "something broke"
    assert "/tools/media/result" not in recorder.paths()


@pytest.mark.asyncio
async def test_radient_completed_unknown_error_type_is_upstream_closed_vocabulary() -> None:
    # Variant D: a token outside RADIENT_ERROR_TYPES classifies as ``upstream``
    # — the closed vocabulary is never widened by an unknown token, and the
    # unknown token is never echoed as a code.
    recorder = _Recorder()
    async with _client(
        _radient_handler(
            recorder,
            statuses=[{"status": "COMPLETED", "error": "x", "error_type": "brand_new_kind"}],
        )
    ) as client:
        with pytest.raises(APIError) as caught:
            await _run_radient(client)

    assert caught.value.code == "upstream"
    assert str(caught.value) == "x"


@pytest.mark.asyncio
@pytest.mark.parametrize("error_type", sorted(image_rungs.RADIENT_ERROR_TYPES))
async def test_radient_completed_frozen_error_type_rides_through_verbatim(error_type: str) -> None:
    # Variant E: on the COMPLETED shape too, each frozen token is carried
    # verbatim as the code (same contract as the legacy FAILED word pins).
    recorder = _Recorder()
    failure = {"status": "COMPLETED", "error": "busy", "error_type": error_type}
    async with _client(_radient_handler(recorder, statuses=[failure])) as client:
        with pytest.raises(APIError) as caught:
            await _run_radient(client)

    assert caught.value.code == error_type
    assert str(caught.value) == "busy"


@pytest.mark.asyncio
async def test_radient_error_prose_quoting_an_error_type_is_never_parsed() -> None:
    # Prose is never parsed: an ``error`` sentence that happens to quote a
    # frozen token must not set the code — without ``error_type`` it is
    # ``upstream``, and the sentence rides through untouched as the message.
    recorder = _Recorder()
    async with _client(
        _radient_handler(
            recorder,
            statuses=[{"status": "COMPLETED", "error": "upstream said: media_rate_limited"}],
        )
    ) as client:
        with pytest.raises(APIError) as caught:
            await _run_radient(client)

    assert caught.value.code == "upstream"
    assert str(caught.value) == "upstream said: media_rate_limited"


# ---------------------------------------------------------------------------
# FAL
# ---------------------------------------------------------------------------


def _fal_handler(
    recorder: _Recorder,
    *,
    submit: dict[str, Any],
    derived: bool = False,
    statuses: list[dict[str, Any]] | None = None,
) -> Callable[[httpx.Request], httpx.Response]:
    status_script = list(statuses or [{"status": "COMPLETED"}])

    def handler(request: httpx.Request) -> httpx.Response:
        recorder.record(request)
        path = request.url.path
        if request.method == "POST":
            # Every FAL submit is a POST to the chosen app path (flux-class
            # or an edit-native app such as blackforestlabs/flux-3/edit-image);
            # polls/result/cancel are GET/PUT.
            return httpx.Response(200, json=submit)
        if path.endswith("/status"):
            payload = status_script.pop(0) if status_script else {"status": "COMPLETED"}
            return httpx.Response(200, json=payload)
        if path.endswith(("/custom/req1", "/requests/r1", "/requests/req1")):
            return httpx.Response(
                200,
                json={
                    "images": [{"url": "https://falimg.test/a.png", "width": 1024, "height": 1024}]
                },
            )
        if request.url.host == "falimg.test":
            return httpx.Response(200, content=PNG_1X1, headers={"content-type": "image/png"})
        return httpx.Response(404, json={"error": "unexpected", "path": path})

    return handler


@pytest.mark.asyncio
async def test_fal_uses_response_carried_urls_and_key_header() -> None:
    recorder = _Recorder()
    handle = image_rungs.CancelHandle()
    submit = {
        "request_id": "req1",
        "status": "IN_QUEUE",
        "status_url": "https://queue.fal.test/custom/req1/status",
        "response_url": "https://queue.fal.test/custom/req1",
        "cancel_url": "https://queue.fal.test/custom/req1/cancel",
    }
    progress: list[tuple[str, dict[str, Any]]] = []
    async with _client(
        _fal_handler(
            recorder,
            submit=submit,
            statuses=[{"status": "IN_QUEUE", "queue_position": 1}, {"status": "COMPLETED"}],
        )
    ) as client:
        result = await image_rungs.run_fal(
            prompt="a fox",
            key="fk",
            num_images=1,
            image_size="landscape_4_3",
            seed=7,
            strength=None,
            source_urls=None,
            model="fal-ai/flux/dev",
            handle=handle,
            emit=lambda text, details: progress.append((text, details)),
            pause=_no_pause,
            base_url="https://queue.fal.test",
            client=client,
        )
    assert result.model == "fal-ai/flux/dev"
    assert result.generation_id == "req1"
    assert (
        recorder.paths().count("/custom/req1/status") == 2
    ), "the carried status URL is used — both polls (queued, then completed)"
    assert "/custom/req1" in recorder.paths()
    submit_body = recorder.bodies[0]
    assert submit_body["sync_mode"] is False
    assert submit_body["image_size"] == "landscape_4_3"
    assert submit_body["seed"] == 7
    assert recorder.requests[0].headers["authorization"] == "Key fk"
    # The FAL branches emit the canonical set (reviewer round-1 pin): the poll
    # update carries queue_position, the download folds into in_progress —
    # both present every canonical key with honest nulls.
    stages = [details["stage"] for _, details in progress]
    assert stages == ["queued", "in_progress"]
    canonical = {"stage", "queue_position", "progress_fraction", "log_lines", "error", "error_type"}
    assert all(canonical <= set(details) for _, details in progress)
    assert progress[0][1]["queue_position"] == 1
    assert all(details["provider"] == "fal" for _, details in progress)
    assert all(
        details["error"] is None and details["error_type"] is None for _, details in progress
    )


@pytest.mark.asyncio
async def test_fal_derives_urls_from_the_app_path_when_the_response_omits_them() -> None:
    """The fallback reproduces the old client's derivation — from the app used.

    The legacy client hardcoded its app root while posting to ``model_path``;
    the derivation here reads the model actually posted, so a non-default app
    is polled at ITS OWN root (the latent bug the design records).
    """
    recorder = _Recorder()
    submit = {"request_id": "r1", "status": "IN_QUEUE"}
    async with _client(_fal_handler(recorder, submit=submit)) as client:
        await image_rungs.run_fal(
            prompt="a fox",
            key="fk",
            num_images=1,
            image_size="square_hd",
            seed=None,
            strength=None,
            source_urls=None,
            model="fal-ai/flux/schnell",
            handle=image_rungs.CancelHandle(),
            emit=None,
            pause=_no_pause,
            base_url="https://queue.fal.test",
            client=client,
        )
    assert "/fal-ai/flux/requests/r1/status" in recorder.paths()
    assert "/fal-ai/flux/requests/r1" in recorder.paths()


@pytest.mark.asyncio
async def test_fal_img2img_rides_the_image_to_image_route_with_image_url() -> None:
    recorder = _Recorder()
    submit = {"request_id": "req1", "status": "IN_QUEUE"}
    async with _client(_fal_handler(recorder, submit=submit)) as client:
        result = await image_rungs.run_fal(
            prompt="make it rain",
            key="fk",
            num_images=1,
            image_size="square_hd",
            seed=None,
            strength=0.6,
            source_urls=["data:image/png;base64,AAAA"],
            model="fal-ai/flux/dev",
            handle=image_rungs.CancelHandle(),
            emit=None,
            pause=_no_pause,
            base_url="https://queue.fal.test",
            client=client,
        )
    assert recorder.paths()[0].endswith("/fal-ai/flux/dev/image-to-image")
    body = recorder.bodies[0]
    assert body["image_url"] == "data:image/png;base64,AAAA"
    assert body["strength"] == 0.6
    assert "image_size" not in body, "the img2img route takes no image_size"
    assert result.strength_ignored is False, "the flux-class schema HONOURS strength"


@pytest.mark.asyncio
async def test_fal_multi_reference_editor_uses_image_urls_and_takes_no_strength() -> None:
    """A pinned edit-native app keeps ITS schema: ``image_urls``, no strength.

    The strength drop is RECORDED on the result (review round 1, D2/R1) —
    the tool turns it into the details receipt + caption note; nothing about
    it is silent.
    """
    recorder = _Recorder()
    submit = {"request_id": "req1", "status": "IN_QUEUE"}
    async with _client(_fal_handler(recorder, submit=submit)) as client:
        result = await image_rungs.run_fal(
            prompt="combine these",
            key="fk",
            num_images=1,
            image_size="square_hd",
            seed=None,
            strength=0.6,
            source_urls=["data:image/png;base64,AAAA"],
            model="blackforestlabs/flux-3/edit-image",
            handle=image_rungs.CancelHandle(),
            emit=None,
            pause=_no_pause,
            base_url="https://queue.fal.test",
            client=client,
        )
    assert recorder.paths()[0] == "/blackforestlabs/flux-3/edit-image"
    body = recorder.bodies[0]
    assert body["image_urls"] == ["data:image/png;base64,AAAA"]
    assert "image_url" not in body
    assert "strength" not in body, "the multi-reference schema documents no strength field"
    assert result.strength_ignored is True, "the drop rides the result, never silent"


@pytest.mark.asyncio
async def test_fal_an_edit_app_path_is_honoured_without_double_appending() -> None:
    """The old unconditional append corrupted already-correct edit-app pins."""
    recorder = _Recorder()
    submit = {"request_id": "req1", "status": "IN_QUEUE"}
    async with _client(_fal_handler(recorder, submit=submit)) as client:
        await image_rungs.run_fal(
            prompt="make it rain",
            key="fk",
            num_images=1,
            image_size="square_hd",
            seed=None,
            strength=None,
            source_urls=["data:image/png;base64,AAAA"],
            model="fal-ai/flux/dev/image-to-image",
            handle=image_rungs.CancelHandle(),
            emit=None,
            pause=_no_pause,
            base_url="https://queue.fal.test",
            client=client,
        )
    assert recorder.paths()[0] == "/fal-ai/flux/dev/image-to-image"
    assert recorder.bodies[0]["image_url"] == "data:image/png;base64,AAAA"


@pytest.mark.asyncio
async def test_fal_a_countless_edit_app_skips_a_multi_image_request() -> None:
    """No silently smaller delivery: a count the schema cannot carry is a skip."""
    recorder = _Recorder()
    async with _client(_fal_handler(recorder, submit={"request_id": "r1"})) as client:
        with pytest.raises(image_rungs.RungSkipped) as caught:
            await image_rungs.run_fal(
                prompt="combine",
                key="fk",
                num_images=2,
                image_size="square_hd",
                seed=None,
                strength=None,
                source_urls=["data:image/png;base64,AAAA"],
                model="blackforestlabs/flux-3/edit-image",
                handle=image_rungs.CancelHandle(),
                emit=None,
                pause=_no_pause,
                base_url="https://queue.fal.test",
                client=client,
            )
    assert caught.value.reason_class == "unsupported"
    assert caught.value.reason_class in REASON_CLASSES
    assert "no image count" in str(caught.value)
    assert recorder.requests == [], "skipped before the submit"


@pytest.mark.asyncio
async def test_fal_an_unpinned_multi_source_edit_runs_the_multi_reference_default() -> None:
    """D3/F4: N>1 with no pin resolves the default GPT Image 2.6 editor
    (``image_urls``) — the declaration and the wire land together, and the
    requested size rides because that app's schema reads it."""
    recorder = _Recorder()
    submit = {"request_id": "req1", "status": "IN_QUEUE"}
    async with _client(_fal_handler(recorder, submit=submit)) as client:
        result = await image_rungs.run_fal(
            prompt="combine these",
            key="fk",
            num_images=1,
            image_size="square_hd",
            seed=None,
            strength=None,
            source_urls=["data:image/png;base64,AAAA", "data:image/png;base64,BBBB"],
            model=None,
            handle=image_rungs.CancelHandle(),
            emit=None,
            pause=_no_pause,
            base_url="https://queue.fal.test",
            client=client,
        )
    assert recorder.paths()[0] == "/openai/gpt-image-2.6/sunburst/edit"
    body = recorder.bodies[0]
    assert body["image_urls"] == ["data:image/png;base64,AAAA", "data:image/png;base64,BBBB"]
    assert body["image_size"] == "square_hd"
    assert "image_url" not in body
    assert result.model == "openai/gpt-image-2.6/sunburst/edit"


@pytest.mark.asyncio
async def test_fal_a_pinned_single_reference_app_skips_a_multi_source_request() -> None:
    """A pin is caller intent: skip (naming the multi editor), never a
    silent model swap (D3)."""
    recorder = _Recorder()
    async with _client(_fal_handler(recorder, submit={"request_id": "r1"})) as client:
        with pytest.raises(image_rungs.RungSkipped) as caught:
            await image_rungs.run_fal(
                prompt="combine",
                key="fk",
                num_images=1,
                image_size="square_hd",
                seed=None,
                strength=None,
                source_urls=["data:image/png;base64,AAAA", "data:image/png;base64,BBBB"],
                model="fal-ai/flux/dev/image-to-image",
                handle=image_rungs.CancelHandle(),
                emit=None,
                pause=_no_pause,
                base_url="https://queue.fal.test",
                client=client,
            )
    assert caught.value.reason_class == "unsupported"
    assert "accepts 1 reference(s); 2 requested" in str(caught.value)
    assert "openai/gpt-image-2.6/sunburst/edit" in str(caught.value), "the remedy is named"
    assert recorder.requests == [], "skipped before the submit"


@pytest.mark.asyncio
async def test_fal_above_the_multi_reference_ceiling_skips() -> None:
    recorder = _Recorder()
    sources = [f"data:image/png;base64,{i:02d}" for i in range(17)]
    async with _client(_fal_handler(recorder, submit={"request_id": "r1"})) as client:
        with pytest.raises(image_rungs.RungSkipped) as caught:
            await image_rungs.run_fal(
                prompt="combine",
                key="fk",
                num_images=1,
                image_size="square_hd",
                seed=None,
                strength=None,
                source_urls=sources,
                model=None,
                handle=image_rungs.CancelHandle(),
                emit=None,
                pause=_no_pause,
                base_url="https://queue.fal.test",
                client=client,
            )
    assert caught.value.reason_class == "unsupported"
    assert "accepts 16 reference(s); 17 requested" in str(caught.value)
    assert recorder.requests == []


@pytest.mark.asyncio
async def test_fal_an_unregistered_edit_app_skips_a_multi_source_request() -> None:
    """A ``/edit``-shaped app the table does not register has an unknown
    multi-reference shape — skip, never guess (spec §3 case 3)."""
    recorder = _Recorder()
    async with _client(_fal_handler(recorder, submit={"request_id": "r1"})) as client:
        with pytest.raises(image_rungs.RungSkipped) as caught:
            await image_rungs.run_fal(
                prompt="combine",
                key="fk",
                num_images=1,
                image_size="square_hd",
                seed=None,
                strength=None,
                source_urls=["data:image/png;base64,AAAA", "data:image/png;base64,BBBB"],
                model="someone/else/edit",
                handle=image_rungs.CancelHandle(),
                emit=None,
                pause=_no_pause,
                base_url="https://queue.fal.test",
                client=client,
            )
    assert caught.value.reason_class == "unsupported"
    assert "not a registered multi-reference editor" in str(caught.value)
    assert recorder.requests == []


# ---------------------------------------------------------------------------
# OpenAI
# ---------------------------------------------------------------------------


def _openai_handler(
    recorder: _Recorder, response_body: dict[str, Any]
) -> Callable[[httpx.Request], httpx.Response]:
    def handler(request: httpx.Request) -> httpx.Response:
        recorder.record(request)
        if request.url.path.endswith(("/images/generations", "/images/edits")):
            return httpx.Response(200, json=response_body)
        if request.url.host == "oai.test":
            return httpx.Response(200, content=PNG_1X1, headers={"content-type": "image/png"})
        return httpx.Response(404, json={"error": "unexpected"})

    return handler


def test_openai_size_mapping() -> None:
    assert image_rungs.openai_size("square_hd", "gpt-image-1") == "1024x1024"
    assert image_rungs.openai_size("portrait_4_3", "gpt-image-1") == "1024x1536"
    assert image_rungs.openai_size("landscape_16_9", "gpt-image-1") == "1536x1024"
    assert image_rungs.openai_size("portrait_4_3", "dall-e-3") == "1024x1792"
    assert image_rungs.openai_size("landscape_4_3", "dall-e-3") == "1792x1024"
    assert image_rungs.openai_size("square", "dall-e-3") == "1024x1024"


@pytest.mark.asyncio
async def test_openai_decodes_b64_items() -> None:
    recorder = _Recorder()
    body = {"data": [{"b64_json": base64.b64encode(PNG_1X1).decode("ascii")}]}
    async with _client(_openai_handler(recorder, body)) as client:
        result = await image_rungs.run_openai(
            prompt="a cat",
            key="sk",
            num_images=1,
            image_size="square_hd",
            source_urls=None,
            model=None,
            emit=None,
            pause=_no_pause,
            base_url="https://oai.test/v1",
            client=client,
        )
    assert result.model == "gpt-image-2.6-sunburst"
    assert result.assets[0].data == PNG_1X1
    assert result.assets[0].content_type == "image/png"
    sent = recorder.bodies[0]
    assert sent == {
        "model": "gpt-image-2.6-sunburst",
        "prompt": "a cat",
        "n": 1,
        "size": "1024x1024",
    }


@pytest.mark.asyncio
async def test_openai_downloads_url_items() -> None:
    recorder = _Recorder()
    progress: list[tuple[str, dict[str, Any]]] = []
    body = {"data": [{"url": "https://oai.test/a.png"}]}
    async with _client(_openai_handler(recorder, body)) as client:
        result = await image_rungs.run_openai(
            prompt="a cat",
            key="sk",
            num_images=1,
            image_size="square_hd",
            source_urls=None,
            model="dall-e-3",
            emit=lambda text, details: progress.append((text, details)),
            pause=_no_pause,
            base_url="https://oai.test/v1",
            client=client,
        )
    assert result.assets[0].source_url == "https://oai.test/a.png"
    assert result.assets[0].data == PNG_1X1
    # The OpenAI url branch emits the canonical set too (reviewer round-1 pin):
    # one download-phase update, stage folded to in_progress.
    assert len(progress) == 1
    assert progress[0][1]["stage"] == "in_progress"
    assert progress[0][1]["provider"] == "openai"
    canonical = {"stage", "queue_position", "progress_fraction", "log_lines", "error", "error_type"}
    assert canonical <= set(progress[0][1])


@pytest.mark.asyncio
async def test_an_openai_edit_posts_multipart_with_the_source_bytes() -> None:
    """Edits are the multipart transport (``image[]``), decoded from the data URI."""
    seen: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["content_type"] = request.headers.get("content-type", "")
        seen["body"] = request.content
        return httpx.Response(
            200, json={"data": [{"b64_json": base64.b64encode(PNG_1X1).decode("ascii")}]}
        )

    async with _client(handler) as client:
        result = await image_rungs.run_openai(
            prompt="make it night",
            key="sk",
            num_images=1,
            image_size="square_hd",
            source_urls=[f"data:image/png;base64,{base64.b64encode(PNG_1X1).decode('ascii')}"],
            model=None,
            emit=None,
            pause=_no_pause,
            base_url="https://oai.test/v1",
            client=client,
        )
    body = seen["body"]
    assert seen["content_type"].startswith("multipart/form-data")
    assert b'name="image[]"' in body, "the documented file-part spelling"
    assert PNG_1X1 in body, "the RAW bytes ride the part, not the base64 string"
    assert b'name="model"' in body and b"gpt-image-2.6-sunburst" in body
    assert b'name="prompt"' in body and b"make it night" in body
    assert b"1024x1024" in body
    assert result.assets[0].data == PNG_1X1
    # No usage in the payload -> no figure, no labels (nothing invented).
    assert result.cost_usd is None
    assert result.cost_source is None
    assert result.billing_basis is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("model_id", "image_in_rate", "text_in_rate", "image_out_rate"),
    [("gpt-image-2.5-sunburst", 8.0, 5.0, 30.0), ("gpt-image-1", 10.0, 5.0, 40.0)],
)
async def test_an_openai_edit_estimates_from_reported_usage_tokens(
    model_id: str, image_in_rate: float, text_in_rate: float, image_out_rate: float
) -> None:
    """The ONLY computed figure: reported token counts x published rates."""
    payload = {
        "data": [{"b64_json": base64.b64encode(PNG_1X1).decode("ascii")}],
        "usage": {
            "input_tokens": 1200,
            "input_tokens_details": {"image_tokens": 1100, "text_tokens": 100},
            "output_tokens": 4000,
            "total_tokens": 5200,
        },
    }
    async with _client(_openai_handler(_Recorder(), payload)) as client:
        result = await image_rungs.run_openai(
            prompt="edit",
            key="sk",
            num_images=1,
            image_size="square_hd",
            source_urls=["data:image/png;base64,AAAA"],
            model=model_id,
            emit=None,
            pause=_no_pause,
            base_url="https://oai.test/v1",
            client=client,
        )
    expected = (1100 * image_in_rate + 100 * text_in_rate + 4000 * image_out_rate) / 1_000_000
    assert result.cost_usd == pytest.approx(expected)
    assert result.cost_source == "rate_table"
    assert result.billing_basis == "estimated"
    assert result.cost_provenance is not None and "estimate" in result.cost_provenance


@pytest.mark.asyncio
async def test_an_openai_edit_estimates_only_for_documented_models() -> None:
    """Usage present but the model outside the table -> no borrowed rates."""
    payload = {
        "data": [{"b64_json": base64.b64encode(PNG_1X1).decode("ascii")}],
        "usage": {
            "input_tokens": 1200,
            "input_tokens_details": {"image_tokens": 1100, "text_tokens": 100},
            "output_tokens": 4000,
            "total_tokens": 5200,
        },
    }
    async with _client(_openai_handler(_Recorder(), payload)) as client:
        result = await image_rungs.run_openai(
            prompt="edit",
            key="sk",
            num_images=1,
            image_size="square_hd",
            source_urls=["data:image/png;base64,AAAA"],
            model="mystery-image-9000",
            emit=None,
            pause=_no_pause,
            base_url="https://oai.test/v1",
            client=client,
        )
    assert result.cost_usd is None
    assert result.cost_source is None
    assert result.billing_basis is None


@pytest.mark.asyncio
async def test_an_openai_edit_requires_a_data_uri_source() -> None:
    recorder = _Recorder()
    async with _client(_openai_handler(recorder, {"data": []})) as client:
        with pytest.raises(APIError):
            await image_rungs.run_openai(
                prompt="edit",
                key="sk",
                num_images=1,
                image_size="square_hd",
                source_urls=["https://example.com/x.png"],
                model=None,
                emit=None,
                pause=_no_pause,
                base_url="https://oai.test/v1",
                client=client,
            )
    assert recorder.requests == [], "refused before the wire"


@pytest.mark.asyncio
async def test_a_multi_source_openai_edit_sends_one_image_part_per_source() -> None:
    """D6: a multi-source edit is the same ``image[]`` part repeated once per
    source, in order; filenames stay distinguishable (``source-{i}.{ext}``)."""
    seen: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["body"] = request.content
        return httpx.Response(
            200, json={"data": [{"b64_json": base64.b64encode(PNG_1X1).decode("ascii")}]}
        )

    first = f"data:image/png;base64,{base64.b64encode(PNG_1X1).decode('ascii')}"
    second = "data:image/jpeg;base64,QUJD"
    async with _client(handler) as client:
        await image_rungs.run_openai(
            prompt="merge two",
            key="sk",
            num_images=1,
            image_size="square_hd",
            source_urls=[first, second],
            model=None,
            emit=None,
            pause=_no_pause,
            base_url="https://oai.test/v1",
            client=client,
        )
    body = seen["body"]
    assert body.count(b'name="image[]"') == 2, "one part per source"
    assert b'filename="source-1.png"' in body
    assert b'filename="source-2.jpeg"' in body
    assert body.index(b"source-1.png") < body.index(b"source-2.jpeg"), "caller order kept"


@pytest.mark.asyncio
async def test_a_dall_e_pin_with_several_sources_skips_before_the_wire() -> None:
    """ "up to 16 images" is a GPT-image-model fact (D6): a dall-e pin with
    N>1 is a recorded skip, never a silent model swap."""
    recorder = _Recorder()
    async with _client(_openai_handler(recorder, {"data": []})) as client:
        with pytest.raises(image_rungs.RungSkipped) as caught:
            await image_rungs.run_openai(
                prompt="edit",
                key="sk",
                num_images=1,
                image_size="square_hd",
                source_urls=["data:image/png;base64,AAAA", "data:image/png;base64,BBBB"],
                model="dall-e-3",
                emit=None,
                pause=_no_pause,
                base_url="https://oai.test/v1",
                client=client,
            )
    assert caught.value.reason_class == "unsupported"
    assert "dall-e models accept a single source image" in str(caught.value)
    assert recorder.requests == []


# ---------------------------------------------------------------------------
# best_effort_cancel
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_cancel_reports_none_without_a_handle() -> None:
    assert await image_rungs.best_effort_cancel(None) == "none"
    assert await image_rungs.best_effort_cancel(image_rungs.CancelHandle()) == "none"


@pytest.mark.asyncio
async def test_radient_cancel_sends_request_id_only(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    recorder = _Recorder()

    def handler(request: httpx.Request) -> httpx.Response:
        recorder.record(request)
        return httpx.Response(200, json={"status": "CANCELLED"})

    monkeypatch.setattr(image_rungs, "_client_scope", _scope_for(handler))
    handle = image_rungs.CancelHandle(
        provider=ImageRoute.RADIENT,
        request_id="r1",
        model="flux/dev",
        base_url="https://hub.test",
        credential=SecretStr("cred"),
    )
    assert await image_rungs.best_effort_cancel(handle) == "cancelled"
    request = recorder.requests[0]
    assert request.method == "POST"
    assert request.url.path == "/tools/media/cancel"
    assert request.headers["authorization"] == "Bearer cred", "the cancel carries the bearer"
    assert recorder.bodies[0] == {"request_id": "r1"}, "request_id ONLY, never model"


@pytest.mark.asyncio
async def test_radient_cancel_already_completed_and_not_found(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for response, expected in (
        (httpx.Response(200, json={"status": "ALREADY_COMPLETED"}), "already_completed"),
        (httpx.Response(404, json={"error": "not found"}), "not_found"),
    ):
        handler = _static_handler(response)
        monkeypatch.setattr(image_rungs, "_client_scope", _scope_for(handler))
        handle = image_rungs.CancelHandle(
            provider=ImageRoute.RADIENT,
            request_id="r1",
            base_url="https://hub.test",
            credential=SecretStr("cred"),
        )
        assert await image_rungs.best_effort_cancel(handle) == expected


@pytest.mark.asyncio
async def test_fal_cancel_put_and_settled_statuses(monkeypatch: pytest.MonkeyPatch) -> None:
    for response, expected in (
        (httpx.Response(202, json={"detail": "CANCELLATION_REQUESTED"}), "cancelled"),
        (httpx.Response(400, json={"detail": "ALREADY_COMPLETED"}), "already_completed"),
        (httpx.Response(404, json={"detail": "not found"}), "not_found"),
    ):
        recorder = _Recorder()

        def handler(request: httpx.Request, response: httpx.Response = response) -> httpx.Response:
            recorder.record(request)
            return response

        monkeypatch.setattr(image_rungs, "_client_scope", _scope_for(handler))
        handle = image_rungs.CancelHandle(
            provider=ImageRoute.FAL,
            request_id="r1",
            cancel_url="https://queue.fal.test/fal-ai/flux/requests/r1/cancel",
            credential=SecretStr("fk"),
        )
        assert await image_rungs.best_effort_cancel(handle) == expected
        assert recorder.requests[0].method == "PUT"
        assert recorder.requests[0].headers["authorization"] == "Key fk"


@pytest.mark.asyncio
async def test_cancel_transport_failure_is_failed_not_raised(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("no route")

    monkeypatch.setattr(image_rungs, "_client_scope", _scope_for(handler))
    handle = image_rungs.CancelHandle(
        provider=ImageRoute.FAL,
        request_id="r1",
        cancel_url="https://queue.fal.test/x/cancel",
        credential=SecretStr("fk"),
    )
    assert await image_rungs.best_effort_cancel(handle) == "failed"


@pytest.mark.asyncio
async def test_cancel_abandons_silently_on_a_second_cancellation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Double-Esc: the shield lets the attempt run to its own bound; the outer
    await abandons — and never raises into (or masks) the cancellation path."""

    async def handler(request: httpx.Request) -> httpx.Response:
        await asyncio.sleep(1.0)
        return httpx.Response(200, json={"status": "CANCELLED"})

    monkeypatch.setattr(image_rungs, "_client_scope", _scope_for(handler))
    handle = image_rungs.CancelHandle(
        provider=ImageRoute.RADIENT,
        request_id="r1",
        base_url="https://hub.test",
        credential=SecretStr("cred"),
    )
    task = asyncio.ensure_future(image_rungs.best_effort_cancel(handle))
    await asyncio.sleep(0.05)
    task.cancel()
    assert await task == "abandoned"
    # Let the shielded attempt finish so nothing is left pending at loop close.
    await asyncio.sleep(1.1)


# ---------------------------------------------------------------------------
# Helpers for the cancel tests (injected scope over a mock transport)
# ---------------------------------------------------------------------------


def _scope_for(handler):
    @asynccontextmanager
    async def scope(client=None):
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as owned:
            yield owned

    return scope


def _static_handler(response: httpx.Response):
    def handler(request: httpx.Request) -> httpx.Response:
        return response

    return handler


# ---------------------------------------------------------------------------
# Frontier defaults (2026-11-19): every rung's unpinned default is a frontier,
# generate-AND-edit capable model. These pin the choice by name so a silent
# regression to a mid-tier default (FLUX.1 dev, gpt-image-1, seedream-4.5,
# the NB2.1 workhorse) fails here; the WHY is beside each constant.


def test_every_rung_defaults_to_a_frontier_model() -> None:
    from local_operator.imagegen import rungs_google, rungs_openrouter

    assert image_rungs.FAL_DEFAULT_MODEL == "openai/gpt-image-2.6/sunburst/text-to-image"
    assert image_rungs.FAL_EDIT_MODELS[image_rungs.FAL_DEFAULT_MODEL].app == (
        "openai/gpt-image-2.6/sunburst/edit"
    )
    assert image_rungs.FAL_MULTI_EDIT_DEFAULT.app == "openai/gpt-image-2.6/sunburst/edit"
    assert image_rungs.OPENAI_DEFAULT_IMAGE_MODEL == "gpt-image-2.6-sunburst"
    assert rungs_google.GOOGLE_DEFAULT_IMAGE_MODEL == "gemini-3-pro-image"
    assert rungs_openrouter.OPENROUTER_DEFAULT_IMAGE_MODEL == "openai/gpt-image-2.6-sunburst"


@pytest.mark.parametrize(
    ("pinned", "edit_app"),
    [
        ("openai/gpt-image-2.5/flare/text-to-image", "openai/gpt-image-2.5/flare/edit"),
        ("openai/gpt-image-2.5/sunburst/edit", "openai/gpt-image-2.5/sunburst/edit"),
        ("openai/gpt-image-2", "openai/gpt-image-2/edit"),
    ],
)
@pytest.mark.asyncio
async def test_fal_a_pinned_gpt_image_app_edits_on_its_own_family_editor(
    pinned: str, edit_app: str
) -> None:
    """A GPT Image pin derives its own ``/edit`` app (``image_urls`` + size +
    count) instead of the flux-class ``/image-to-image`` append, which would
    address an app that does not exist."""
    recorder = _Recorder()
    submit = {"request_id": "req1", "status": "IN_QUEUE"}
    async with _client(_fal_handler(recorder, submit=submit)) as client:
        await image_rungs.run_fal(
            prompt="make it dusk",
            key="fk",
            num_images=2,
            image_size="landscape_16_9",
            seed=None,
            strength=None,
            source_urls=["data:image/png;base64,AAAA", "data:image/png;base64,BBBB"],
            model=pinned,
            handle=image_rungs.CancelHandle(),
            emit=None,
            pause=_no_pause,
            base_url="https://queue.fal.test",
            client=client,
        )
    assert recorder.paths()[0] == f"/{edit_app}"
    body = recorder.bodies[0]
    assert body["image_urls"] == ["data:image/png;base64,AAAA", "data:image/png;base64,BBBB"]
    assert body["image_size"] == "landscape_16_9"
    assert body["num_images"] == 2


@pytest.mark.asyncio
async def test_fal_drops_a_seed_the_gpt_image_schema_cannot_carry() -> None:
    """The GPT Image apps document no seed; flux-class apps still get it."""
    for model, expect_seed in (
        (None, False),
        ("blackforestlabs/flux-3/text-to-image", False),
        ("fal-ai/flux/dev", True),
    ):
        recorder = _Recorder()
        submit = {"request_id": "req1", "status": "IN_QUEUE"}
        async with _client(_fal_handler(recorder, submit=submit)) as client:
            await image_rungs.run_fal(
                prompt="a cat",
                key="fk",
                num_images=1,
                image_size="square_hd",
                seed=7,
                strength=None,
                source_urls=None,
                model=model,
                handle=image_rungs.CancelHandle(),
                emit=None,
                pause=_no_pause,
                base_url="https://queue.fal.test",
                client=client,
            )
        assert ("seed" in recorder.bodies[0]) is expect_seed, model


@pytest.mark.parametrize(
    ("pinned", "app", "ceiling"),
    [
        ("fal-ai/nano-banana-pro", "fal-ai/nano-banana-pro/edit", 14),
        ("blackforestlabs/flux-3/text-to-image", "blackforestlabs/flux-3/edit-image", 10),
    ],
)
def test_fal_frontier_alternatives_edit_on_their_real_edit_apps(
    pinned: str, app: str, ceiling: int
) -> None:
    """The guide's frontier alternatives must not fall to the flux-class
    ``/image-to-image`` append (review round 1, R1-2)."""
    route = image_rungs._fal_edit_route(pinned, source_count=2)
    assert route.app == app
    assert route.field == "image_urls"
    assert route.max_sources == ceiling
    assert route.sends_size is False, "both size by aspect_ratio, not image_size"
