"""Live model discovery: layered over the registry, never underneath it.

The registry only knows the models that existed when it was last edited, so a
newly released model is unreachable until discovery surfaces it, and its real
limits are unknowable until a listing states them -- Anthropic's ``/v1/models``
is the only place ``claude-opus-5`` says 1M rather than the shipped family floor.
The danger runs both ways: a listing may also be POORER than the bundled data (a
lean OpenAI-compatible gateway sends an id and nothing else), so a naive
"live overwrites static" merge produces zero prices, missing output caps and a
``context_window`` of ``-1`` whose compaction threshold never fires.

These tests pin both halves: each transport parses a realistic captured payload,
and every merge rule is asserted on its specific field so that reverting the rule
fails a test rather than silently degrading a session.
"""

from __future__ import annotations

import json
import time
import types
from collections.abc import Sequence
from typing import Any

import httpx
import pytest

from local_operator.model import discovery
from local_operator.model.discovery import (
    DEFAULT_TIMEOUT_S,
    GEMINI_MAX_PAGES,
    LYING_MAX_TOKENS,
    DiscoveredModel,
    available_models,
    fetch_models,
    merge_models,
)
from local_operator.model.registry import ModelInfo, static_models
from local_operator.providers.registry import PROVIDER_REGISTRY


class _Response(httpx.Response):
    """The slice of ``httpx.Response`` the transports actually touch."""

    def __init__(self, status_code: int, body: object) -> None:
        super().__init__(status_code, request=httpx.Request("GET", "http://fixture.invalid/models"))
        self._body = body

    def json(self, **kwargs: Any) -> object:
        # A body that is an exception models a 200 whose payload will not decode,
        # which is a real provider failure mode (an HTML error page served with a
        # 200 by a proxy) and must land on the same ``None`` as a 500.
        if isinstance(self._body, Exception):
            raise self._body
        return self._body


class _StubClient(httpx.Client):
    """A stand-in for ``httpx.Client`` that never touches the network.

    Responses are consumed in order; an exception in the queue is raised from
    ``get`` to model a transport failure. Exhausting the queue is an assertion
    failure rather than a silent extra ``None``, so a test that expects N
    requests fails loudly if the code issues N+1.
    """

    def __init__(self, responses: Sequence[object], *, sticky: bool = False) -> None:
        self._responses = list(responses)
        self._sticky = sticky
        self.calls: list[tuple[str, dict[str, object], dict[str, object], float]] = []

    def get(
        self,
        url: Any,
        *,
        params: Any = None,
        headers: Any = None,
        timeout: Any = None,
        **kwargs: Any,
    ) -> _Response:
        self.calls.append((str(url), dict(headers or {}), dict(params or {}), timeout))
        if self._sticky:
            item = self._responses[0]
        else:
            assert self._responses, f"unexpected extra request to {url}"
            item = self._responses.pop(0)
        if isinstance(item, Exception):
            raise item
        assert isinstance(item, _Response)
        return item


def _info(model_id: str = "m", **overrides: object) -> ModelInfo:
    """A registry row with only the fields a test cares about spelled out."""
    fields: dict[str, object] = {
        "id": model_id,
        "name": f"Static {model_id}",
        "description": "bundled",
    }
    fields.update(overrides)
    return ModelInfo(**fields)  # type: ignore[arg-type]


# -- OpenAI-compatible transport ---------------------------------------------


#: Captured from ChatGPT's account-scoped Codex catalogue on 2026-08-09,
#: trimmed to one selectable row and one internal hidden row.
_OPENAI_CODEX_BODY = {
    "models": [
        {
            "slug": "gpt-5.6-sol",
            "display_name": "GPT-5.6-Sol",
            "visibility": "list",
            "context_window": 272_000,
            "max_context_window": 272_000,
            "input_modalities": ["text", "image"],
        },
        {
            "slug": "codex-auto-review",
            "display_name": "Codex Auto Review",
            "visibility": "hide",
            "context_window": 272_000,
            "input_modalities": ["text", "image"],
        },
    ]
}

_OPENROUTER_BODY = {
    "data": [
        {
            "id": "anthropic/claude-sonnet-4",
            "name": "Anthropic: Claude Sonnet 4",
            "context_length": 200_000,
            "pricing": {
                "prompt": "0.000003",
                "completion": "0.000015",
                "input_cache_read": "0.0000003",
                "input_cache_write": "0.00000375",
                "input_cache_write_1h": "0.000006",
            },
            "top_provider": {"context_length": 200_000, "max_completion_tokens": 64_000},
            "architecture": {"input_modalities": ["text", "image"], "modality": "text+image->text"},
        },
        {
            "id": "deepseek/deepseek-chat",
            "name": "DeepSeek V3",
            "context_length": 64_000,
            "pricing": {"prompt": "0.00000027", "completion": "0.0000011"},
            "architecture": {"input_modalities": ["text"]},
        },
    ]
}


def test_openai_compat_parses_a_captured_openrouter_payload() -> None:
    client = _StubClient([_Response(200, _OPENROUTER_BODY)])
    rows = fetch_models("openrouter", api_key="k", client=client)

    assert rows is not None
    assert [row.id for row in rows] == ["anthropic/claude-sonnet-4", "deepseek/deepseek-chat"]
    sonnet = rows[0]
    assert sonnet.name == "Anthropic: Claude Sonnet 4"
    assert sonnet.context_window == 200_000
    assert sonnet.max_tokens == 64_000
    # Per-token strings are scaled to the per-million unit the rest of the app
    # uses; failing to scale understates cost by a factor of a million.
    assert sonnet.input_price == pytest.approx(3.0)
    assert sonnet.output_price == pytest.approx(15.0)
    assert sonnet.cache_read_price == pytest.approx(0.3)
    # The five-minute write rate, scaled the same way; the `_1h` tier is ignored
    # because every write is billed at the 5m rate unless a caller asks otherwise.
    assert sonnet.cache_write_price == pytest.approx(3.75)
    assert sonnet.supports_images is True
    assert sonnet.supports_audio_input is False
    assert sonnet.supports_prompt_cache is True
    assert rows[1].supports_images is False
    assert rows[1].supports_audio_input is False
    assert rows[1].supports_prompt_cache is False
    assert rows[1].cache_write_price == 0.0
    # Both are priced, so neither claims to be free.
    assert [row.free for row in rows] == [False, False]


def test_a_quoted_zero_is_read_as_free_and_a_router_price_is_not() -> None:
    """OpenRouter spells THREE things in this field and two of them collapse to
    ``0.0`` once ``_positive_float`` is done, so the difference has to be read
    off the wire.

    ``"0"`` is a model that is genuinely free at the point of use (the 18
    ``:free`` routes, verified against the live listing); ``"-1"`` is a
    meta-route whose cost depends on the model it picks (``openrouter/auto``)
    and is emphatically NOT free; an absent leg is a listing that quoted
    nothing. Only the first may ever reach the picker's ``free`` label.
    """
    body = {
        "data": [
            {"id": "google/gemma:free", "pricing": {"prompt": "0", "completion": "0"}},
            {"id": "openrouter/auto", "pricing": {"prompt": "-1", "completion": "-1"}},
            {"id": "terse/model"},
            # Half-stated: a model you pay for on output. Calling it free would
            # understate it by the whole output bill.
            {"id": "half/stated", "pricing": {"prompt": "0", "completion": "0.000015"}},
        ]
    }
    rows = fetch_models("openrouter", api_key="k", client=_StubClient([_Response(200, body)]))

    assert rows is not None
    assert {row.id: row.free for row in rows} == {
        "google/gemma:free": True,
        "openrouter/auto": False,
        "terse/model": False,
        "half/stated": False,
    }
    # Every one of them still reports 0.0 on at least the input leg, which is
    # exactly why the flag rather than the price is what carries the answer.
    assert all(row.input_price == 0.0 for row in rows)


def test_a_token_zero_is_not_free_when_the_model_does_not_bill_in_tokens() -> None:
    """A quoted ``0`` per token is only a whole price for a model whose product
    IS tokens.

    Both lyria rows are real: OpenRouter quotes ``{"prompt": "0",
    "completion": "0"}`` for them while billing $0.08 per song and $0.04 per
    clip. The symmetric zero is a silence about the leg that charges, and
    reading it as ``free`` is the one error this column must not make. The wire
    discriminator is ``architecture.output_modalities`` — ``["text", "audio"]``
    on exactly those rows against ``["text"]`` on all 19 genuinely-free routes
    in the live listing — so the gate closes the class rather than two ids.
    """
    body = {
        "data": [
            {
                "id": "google/lyria-3-pro-preview",
                "pricing": {"prompt": "0", "completion": "0"},
                "architecture": {"output_modalities": ["text", "audio"]},
            },
            {
                "id": "google/lyria-3-clip-preview",
                "pricing": {"prompt": "0", "completion": "0"},
                "architecture": {"output_modalities": ["text", "audio"]},
            },
            # The genuinely-free shape, which must keep saying the word.
            {
                "id": "google/gemma:free",
                "pricing": {"prompt": "0", "completion": "0"},
                "architecture": {"output_modalities": ["text"]},
            },
            # Silence about modalities defaults to text: every lean
            # OpenAI-compatible gateway sends an id and little else, and the
            # conservative default would strip ``free`` from every real free
            # route on all of them.
            {"id": "terse/free", "pricing": {"prompt": "0", "completion": "0"}},
            # The older arrow encoding carries the same fact on the right.
            {
                "id": "legacy/audio",
                "pricing": {"prompt": "0", "completion": "0"},
                "architecture": {"modality": "text->text+audio"},
            },
            # A3: the arrow branch is case-folded like the list branch and like
            # ``_has_image_input``'s own arrow branch, so a gateway shouting the
            # output side does not cost a genuinely free route its label.
            {
                "id": "legacy/shouty-free",
                "pricing": {"prompt": "0", "completion": "0"},
                "architecture": {"modality": "TEXT->TEXT"},
            },
        ]
    }
    rows = fetch_models("openrouter", api_key="k", client=_StubClient([_Response(200, body)]))

    assert rows is not None
    assert {row.id: row.free for row in rows} == {
        "google/lyria-3-pro-preview": False,
        "google/lyria-3-clip-preview": False,
        "google/gemma:free": True,
        "terse/free": True,
        "legacy/audio": False,
        "legacy/shouty-free": True,
    }


def test_the_free_flag_survives_a_cache_round_trip(tmp_path) -> None:
    """A document is read back by a different function than the one that parsed
    the wire, and a field it forgets silently reverts to the unstated default —
    the same failure mode ``supports_images`` documents just below."""
    body = {"data": [{"id": "google/gemma:free", "pricing": {"prompt": "0", "completion": "0"}}]}
    client = _StubClient([_Response(200, body)])

    live, live_status = available_models(
        "openrouter", api_key=None, client=client, cache_dir=tmp_path
    )
    assert live_status == "ok" and live[0].free is True

    cached, cached_status = available_models(
        "openrouter", api_key=None, client=client, cache_dir=tmp_path
    )
    assert cached_status == "cached", "premise: served from disk, not refetched"
    assert len(client.calls) == 1
    assert cached[0].free is True, "the stated zero must survive the document"


def test_the_audio_flag_survives_a_cache_round_trip(tmp_path) -> None:
    """``_rows_from_payload`` reads the wire fields back field by field, so a
    new field is only as durable as its explicit read: without one, the second
    open of a picker would deny audio to every row the first one left
    'unstated' — the failure mode this round-trip pins."""
    body = {
        "data": [
            {"id": "voice", "architecture": {"input_modalities": ["text", "audio"]}},
            {"id": "silent"},
        ]
    }
    client = _StubClient([_Response(200, body)])

    live, live_status = available_models(
        "openrouter", api_key=None, client=client, cache_dir=tmp_path
    )
    cached, cached_status = available_models(
        "openrouter", api_key=None, client=client, cache_dir=tmp_path
    )

    assert (live_status, cached_status) == ("ok", "cached")
    assert len(client.calls) == 1
    for rows in (live, cached):
        assert {row.id: row.supports_audio_input for row in rows} == {
            "voice": True,
            "silent": None,
        }


def test_a_meta_route_is_flagged_routed_by_either_price_shape_or_id() -> None:
    """The router is a FOURTH answer, and the parser is where it is decided.

    ``"-1"`` is the principled signal and the one OpenRouter publishes. The id
    fallback exists for exactly one live defect: Radient quotes ``auto`` at
    ``{"prompt": "0", "completion": "0"}``, and a symmetric quoted zero is
    indistinguishable from a genuinely free route by price alone — so without
    it the router keeps advertising a frontier-model dispatch as free.
    """
    body = {
        "data": [
            {"id": "openrouter/auto", "pricing": {"prompt": "-1", "completion": "-1"}},
            # Radient's CURRENT shape, which has no price signal to read.
            {"id": "auto", "pricing": {"prompt": "0", "completion": "0"}},
            # A router by price alone, under an id nothing was told about.
            {"id": "some/future-router", "pricing": {"prompt": "-1", "completion": "-1"}},
            {"id": "google/gemma:free", "pricing": {"prompt": "0", "completion": "0"}},
            {"id": "priced/model", "pricing": {"prompt": "0.000003", "completion": "0.000015"}},
            {"id": "terse/model"},
        ]
    }
    rows = fetch_models("openrouter", api_key="k", client=_StubClient([_Response(200, body)]))

    assert rows is not None
    assert {row.id: row.routed for row in rows} == {
        "openrouter/auto": True,
        "auto": True,
        "some/future-router": True,
        "google/gemma:free": False,
        "priced/model": False,
        "terse/model": False,
    }
    # The two flags are mutually exclusive by construction: a router quoted at
    # zero must lose ``free``, which is the whole user-visible bug.
    assert {row.id: row.free for row in rows}["auto"] is False
    assert {row.id: row.free for row in rows}["google/gemma:free"] is True


def test_the_router_id_fallback_is_scoped_to_aggregators() -> None:
    """R1: this parser serves the ``openai-compat`` wire GENERALLY.

    ollama, deepseek, mistral, kimi, xai, zai, alibaba and openai all reach
    ``_row_from_openai_entry``, so an ungated id test is not confined to the two
    aggregators it was reasoned about. Ollama is the case that bites: its
    "listing" is the user's own filesystem, so a local model named ``auto`` is
    something a user can simply have — and ollama is the ONE provider with
    ``allows_missing_api_key``, whose quoted zero is a REAL free that
    ``_price`` deliberately preserves. Ungated, that row rendered
    ``usage-based`` where it had correctly read ``free``.

    The PRICE leg stays unscoped on purpose: a quoted ``-1`` is self-describing
    whoever sent it, so a hypothetical direct provider publishing one is
    telling the truth about itself.
    """
    body = {"data": [{"id": "auto"}, {"id": "qwen3:8b"}]}

    local = fetch_models("vllm", api_key=None, client=_StubClient([_Response(200, body)]))
    assert local is not None
    assert {row.id: row.routed for row in local} == {"auto": False, "qwen3:8b": False}
    assert {row.id: row.free for row in local} == {
        # The genuine free survives, which is the regression this guards.
        "auto": True,
        "qwen3:8b": True,
    }

    # The SAME id on an aggregator is a router, which is the whole point of the
    # fallback: the two differ only by which wire the entry came off.
    routed = fetch_models("radient", api_key=None, client=_StubClient([_Response(200, body)]))
    assert routed is not None
    assert {row.id: row.routed for row in routed} == {"auto": True, "qwen3:8b": False}

    # The price leg needs no provider: a stated ``-1`` is unambiguous anywhere.
    priced_body = {"data": [{"id": "x", "pricing": {"prompt": "-1", "completion": "-1"}}]}
    direct = fetch_models(
        "deepseek", api_key="k", client=_StubClient([_Response(200, priced_body)])
    )
    assert direct is not None
    assert direct[0].routed is True


def test_the_routed_flag_survives_a_cache_round_trip(tmp_path) -> None:
    """Same argument as the ``free`` round trip: the reader is a different
    function from the parser, and a field it forgets reverts to the unstated
    default — here that means the router silently goes back to reading
    ``free``."""
    body = {"data": [{"id": "auto", "pricing": {"prompt": "0", "completion": "0"}}]}
    client = _StubClient([_Response(200, body)])

    live, live_status = available_models("radient", api_key=None, client=client, cache_dir=tmp_path)
    assert live_status == "ok" and live[0].routed is True

    cached, cached_status = available_models(
        "radient", api_key=None, client=client, cache_dir=tmp_path
    )
    assert cached_status == "cached", "premise: served from disk, not refetched"
    assert len(client.calls) == 1
    assert cached[0].routed is True, "the router statement must survive the document"


def test_a_registry_price_clears_a_stale_free_flag() -> None:
    """The merge falls back to the bundled numbers for a silent listing, so a row
    that ends up quoting a real price must not also claim to be free — the two
    would render as a contradiction in one cell."""
    static = {"m": _info("m", input_price=3.0, output_price=15.0)}
    merged = merge_models(static, [DiscoveredModel(id="m", free=True)])

    assert (merged[0].input_price, merged[0].output_price) == (3.0, 15.0)
    assert merged[0].free is False, "priced rows are not free"

    # With nothing bundled to fall back to, the live statement stands.
    kept = merge_models({}, [DiscoveredModel(id="m", free=True)])
    assert kept[0].free is True


def test_openai_compat_reads_the_legacy_modality_string() -> None:
    body = {
        "data": [
            {"id": "vision", "architecture": {"modality": "text+image->text"}},
            {"id": "painter", "architecture": {"modality": "text->image"}},
        ]
    }
    rows = fetch_models("openrouter", api_key="k", client=_StubClient([_Response(200, body)]))

    assert rows is not None
    # Only the left of the arrow is input: a model that generates images is not
    # one you can send an image to.
    assert [row.supports_images for row in rows] == [True, False]


def test_openai_compat_reads_audio_input_from_both_encodings() -> None:
    """``_has_audio_input`` mirrors the image reader exactly: the modality
    list, the LEFT of the legacy ``modality`` string, and ``None`` for a listing
    that describes nothing — a gate that answered ``False`` there would deny the
    model-audio rung to every model on every lean OpenAI-compatible endpoint."""
    body = {
        "data": [
            {"id": "voice", "architecture": {"input_modalities": ["text", "audio"]}},
            {"id": "text-only", "architecture": {"input_modalities": ["text"]}},
            {"id": "legacy-voice", "architecture": {"modality": "text+audio->text"}},
            {"id": "legacy-synth", "architecture": {"modality": "text->audio"}},
            {"id": "silent"},
        ]
    }
    rows = fetch_models("openrouter", api_key="k", client=_StubClient([_Response(200, body)]))

    assert rows is not None
    assert {row.id: row.supports_audio_input for row in rows} == {
        "voice": True,
        "text-only": False,
        "legacy-voice": True,
        # Only the left of the arrow is INPUT: a model that GENERATES audio is
        # not one you can send audio to.
        "legacy-synth": False,
        "silent": None,
    }


def test_openai_compat_accepts_a_models_envelope() -> None:
    body = {"models": [{"id": "local-model", "context_window": 32_768}]}
    rows = fetch_models(
        "deepseek", api_key="fixture-key", client=_StubClient([_Response(200, body)])
    )

    assert rows is not None
    assert [(row.id, row.context_window) for row in rows] == [("local-model", 32_768)]


def test_openai_compat_accepts_a_bare_list() -> None:
    body = [{"id": "bare", "max_context_length": 8_192}]
    rows = fetch_models("deepseek", api_key="k", client=_StubClient([_Response(200, body)]))

    assert rows is not None
    assert [(row.id, row.context_window) for row in rows] == [("bare", 8_192)]


def test_openai_compat_sends_a_bearer_key_and_omits_it_when_keyless() -> None:
    keyed = _StubClient([_Response(200, {"data": []})])
    fetch_models("deepseek", api_key="sk-abc", client=keyed)
    assert keyed.calls[0][1]["Authorization"] == "Bearer sk-abc"

    keyless = _StubClient([_Response(200, {"data": []})])
    fetch_models("vllm", api_key=None, client=keyless)
    # A local Ollama rejects a bearer header it never issued, so a keyless
    # provider must send no Authorization at all rather than "Bearer None".
    assert "Authorization" not in keyless.calls[0][1]
    assert keyless.calls[0][0] == "http://localhost:8000/v1/models"


def test_openai_oauth_uses_the_account_scoped_codex_catalogue() -> None:
    """ChatGPT subscription tokens receive 403 from ``api.openai.com/v1/models``.

    The Codex catalogue is the endpoint OpenAI's own client uses for those
    tokens. It requires the account header and returns ``slug`` rows rather than
    the public API's ``id`` rows.
    """
    client = _StubClient([_Response(200, _OPENAI_CODEX_BODY)])
    rows = fetch_models(
        "openai",
        api_key="chatgpt-token",
        is_oauth=True,
        account_id="acct-42",
        client=client,
    )

    assert rows is not None
    assert [(row.id, row.name) for row in rows] == [("gpt-5.6-sol", "GPT-5.6-Sol")]
    assert rows[0].context_window == 272_000
    assert rows[0].supports_images is True
    url, headers, params, _timeout = client.calls[0]
    assert url == discovery.OPENAI_CHATGPT_MODELS_URL
    assert headers["Authorization"] == "Bearer chatgpt-token"
    assert headers["ChatGPT-Account-ID"] == "acct-42"
    assert params == {"client_version": discovery.OPENAI_MODELS_CLIENT_VERSION}


def test_openai_oauth_without_an_account_scope_falls_back_without_a_request() -> None:
    client = _StubClient([])

    assert (
        fetch_models(
            "openai",
            api_key="chatgpt-token",
            is_oauth=True,
            account_id=None,
            client=client,
        )
        is None
    )
    assert client.calls == []


def test_an_unrecognised_visibility_value_does_not_hide_every_model() -> None:
    """This listing may PRUNE the registry, so the visibility test is a denylist.

    Testing ``!= "list"`` dropped every row the moment the endpoint renamed or
    added a value, and a listing that parses to nothing then emptied the whole
    OpenAI picker. Showing one internal helper is the far smaller harm.
    """
    body = {
        "models": [
            {"slug": "gpt-5.6-sol", "display_name": "GPT-5.6-Sol", "visibility": "visible"},
            {"slug": "codex-auto-review", "visibility": "HIDE"},
        ]
    }
    rows = fetch_models(
        "openai",
        api_key="chatgpt-token",
        is_oauth=True,
        account_id="acct-42",
        client=_StubClient([_Response(200, body)]),
    )

    assert rows is not None
    assert [row.id for row in rows] == ["gpt-5.6-sol"], "unknown value hid a real model"


def test_a_codex_row_may_spell_its_id_the_public_way() -> None:
    """``slug`` with no fallback made one renamed key cost every row."""
    body = {"models": [{"id": "gpt-5.6-luna", "display_name": "GPT-5.6-Luna"}]}
    rows = fetch_models(
        "openai",
        api_key="chatgpt-token",
        is_oauth=True,
        account_id="acct-42",
        client=_StubClient([_Response(200, body)]),
    )

    assert rows is not None
    assert [row.id for row in rows] == ["gpt-5.6-luna"]


# -- Anthropic transport ------------------------------------------------------


#: Captured from ``GET https://api.anthropic.com/v1/models?limit=50`` on
#: 2026-08-07, trimmed to two entries and to the capability keys this transport
#: reads. The two are chosen to disagree: the 5 generation serves 1M with 128k of
#: output while Opus 4.5 serves 200k with 64k, so a transport that hardcoded
#: either — or that kept reporting zeros and left the family floor to answer —
#: fails on one of them.
_ANTHROPIC_BODY = {
    "data": [
        {
            "id": "claude-opus-5",
            "display_name": "Claude Opus 5",
            "created_at": "2026-06-01T00:00:00Z",
            "type": "model",
            "max_input_tokens": 1_000_000,
            "max_tokens": 128_000,
            "capabilities": {
                "image_input": {"supported": True},
                "pdf_input": {"supported": True},
                "thinking": {"supported": True, "types": {"adaptive": {"supported": True}}},
            },
        },
        {
            "id": "claude-opus-4-5-20251101",
            "display_name": "Claude Opus 4.5",
            "created_at": "2025-11-01T00:00:00Z",
            "type": "model",
            "max_input_tokens": 200_000,
            "max_tokens": 64_000,
            "capabilities": {"image_input": {"supported": True}},
        },
    ],
    "has_more": False,
}

#: The same endpoint as it answered before ``max_input_tokens`` existed, and as a
#: proxy pinned to an older API version still answers. Kept because the transport
#: must degrade to the registry here rather than zero the numbers a session runs on.
_ANTHROPIC_TERSE_BODY = {
    "data": [
        {
            "id": "claude-opus-5",
            "display_name": "Claude Opus 5",
            "created_at": "2026-06-01T00:00:00Z",
            "type": "model",
        }
    ],
    "has_more": False,
}


def test_anthropic_maps_the_window_output_cap_and_image_support() -> None:
    """The reported defect: a session on `claude-opus-5` showed `1.8%/200k`.

    The listing had the truth all along — 1,000,000 `max_input_tokens` — and the
    transport threw it away, so the 200k family floor answered instead and the
    compaction threshold came out at 160k on a model with 1M of room.
    """
    client = _StubClient([_Response(200, _ANTHROPIC_BODY)])
    rows = fetch_models("anthropic", api_key="sk-ant", client=client)

    assert rows is not None
    assert [row.id for row in rows] == ["claude-opus-5", "claude-opus-4-5-20251101"]
    assert rows[0].name == "Claude Opus 5"
    assert rows[0].context_window == 1_000_000
    assert rows[0].max_tokens == 128_000
    assert rows[0].supports_images is True
    # The generations disagree, so the second entry proves the numbers are read
    # per model rather than taken from the first row or a constant.
    assert rows[1].context_window == 200_000
    assert rows[1].max_tokens == 64_000
    # Still no prices on this wire, and a made-up one renders in the status band
    # as fact. Prompt caching is likewise not a listing field.
    assert rows[0].input_price == 0.0
    assert rows[0].output_price == 0.0
    assert rows[0].supports_prompt_cache is False
    assert client.calls[0][0] == "https://api.anthropic.com/v1/models"
    assert client.calls[0][2]["limit"] == 1000


def test_anthropic_reports_unknown_for_everything_the_listing_omits() -> None:
    """An older API version, or a proxy that strips fields, must cost the session
    nothing: the numbers come back as the zero that means "unknown" and the
    capability as ``None`` — "not stated", which the merge fills from the registry.
    Inventing a default here is what produced a session at `context_window = -1`,
    and reading the silence as ``False`` would deny image input no one denied."""
    client = _StubClient([_Response(200, _ANTHROPIC_TERSE_BODY)])
    rows = fetch_models("anthropic", api_key="sk-ant", client=client)

    assert rows is not None
    assert rows[0].context_window == 0
    assert rows[0].max_tokens == 0
    assert rows[0].supports_images is None


@pytest.mark.parametrize(
    "capabilities, stated, merged",
    [
        # Stated denial: the provider's answer, and it must survive a registry row
        # that says otherwise (review finding C-07).
        ({"image_input": {"supported": False}}, False, False),
        # Stated support.
        ({"image_input": {"supported": True}}, True, True),
        # The key exists but says nothing, which is not a denial.
        ({"image_input": {}}, None, True),
        # No capabilities object at all — an older API version, a stripping proxy.
        (None, None, True),
    ],
)
def test_anthropic_capability_states_survive_the_merge(
    tmp_path, capabilities, stated, merged
) -> None:
    """All three states, from the wire to the row a session resolves from.

    Capabilities are objects, not flags: `{"image_input": {"supported": false}}` is
    a text-only model advertising the key, and reading the object's truthiness
    would report every listed capability as supported. That precision only means
    something if it reaches the merge, which is what this pins end to end — the
    shipped `claude-opus-5` row carries `supports_images=True`, so an OR made the
    stated `false` unreachable.
    """
    entry: dict[str, Any] = {"id": "claude-opus-5", "display_name": "Claude Opus 5"}
    if capabilities is not None:
        entry["capabilities"] = capabilities
    body = {"data": [entry]}

    rows = fetch_models("anthropic", api_key="k", client=_StubClient([_Response(200, body)]))
    assert rows is not None
    assert rows[0].supports_images is stated

    resolved, status = available_models(
        "anthropic",
        api_key="k",
        client=_StubClient([_Response(200, body)]),
        cache_dir=tmp_path,
    )
    assert status == "ok"
    by_id = {row.id: row for row in resolved}
    assert static_models("anthropic")["claude-opus-5"].supports_images is True, "fixture drifted"
    assert by_id["claude-opus-5"].supports_images is merged


def test_a_cache_round_trip_does_not_turn_unstated_into_denied(tmp_path) -> None:
    """`dataclasses.asdict` stores the unstated capability as `null`, and reading
    that back as False would make the same model resolve differently from disk than
    live — the second open of a picker disagreeing with the first."""
    body = {"data": [{"id": "claude-opus-5", "display_name": "Claude Opus 5"}]}
    client = _StubClient([_Response(200, body)])

    live, live_status = available_models(
        "anthropic", api_key="k", client=client, cache_dir=tmp_path
    )
    cached, cached_status = available_models(
        "anthropic", api_key="k", client=client, cache_dir=tmp_path
    )

    assert (live_status, cached_status) == ("ok", "cached")
    assert len(client.calls) == 1
    stored = json.loads((tmp_path / "anthropic.listing.json").read_text())
    assert stored["payload"]["models"][0]["supports_images"] is None
    for rows in (live, cached):
        assert {row.id: row.supports_images for row in rows}["claude-opus-5"] is True


def test_anthropic_authenticates_an_api_key_with_x_api_key() -> None:
    client = _StubClient([_Response(200, _ANTHROPIC_BODY)])
    fetch_models("anthropic", api_key="sk-ant", client=client)

    headers = client.calls[0][1]
    assert headers["x-api-key"] == "sk-ant"
    assert "Authorization" not in headers
    assert headers["anthropic-version"] == discovery.ANTHROPIC_VERSION


def test_anthropic_authenticates_an_oauth_token_with_a_bearer_and_the_beta() -> None:
    client = _StubClient([_Response(200, _ANTHROPIC_BODY)])
    fetch_models("anthropic", api_key="oauth-access", is_oauth=True, client=client)

    headers = client.calls[0][1]
    # An OAuth access token sent as x-api-key is 401'd, and the beta opt-in is
    # required for the token to be accepted at all.
    assert headers["Authorization"] == "Bearer oauth-access"
    assert headers["anthropic-beta"] == discovery.ANTHROPIC_OAUTH_BETA
    assert "x-api-key" not in headers


def test_anthropic_base_url_override_does_not_double_the_version_segment() -> None:
    client = _StubClient([_Response(200, _ANTHROPIC_BODY)])
    fetch_models("anthropic", api_key="k", base_url="https://proxy.internal/v1", client=client)

    assert client.calls[0][0] == "https://proxy.internal/v1/models"


# -- Gemini transport ---------------------------------------------------------


def _gemini_page(*entries: dict[str, Any], next_token: str | None = None) -> _Response:
    page: dict[str, object] = {"models": list(entries)}
    if next_token:
        page["nextPageToken"] = next_token
    return _Response(200, page)


def _gemini_entry(model_id: str, **overrides: object) -> dict[str, object]:
    entry: dict[str, object] = {
        "name": f"models/{model_id}",
        "displayName": model_id.upper(),
        "inputTokenLimit": 1_048_576,
        "outputTokenLimit": 65_536,
        "supportedGenerationMethods": ["generateContent", "countTokens"],
    }
    entry.update(overrides)
    return entry


def test_gemini_strips_the_models_prefix_and_follows_pagination() -> None:
    client = _StubClient(
        [
            _gemini_page(_gemini_entry("gemini-2.5-pro"), next_token="page-2"),
            _gemini_page(_gemini_entry("gemini-2.5-flash")),
        ]
    )
    rows = fetch_models("google", api_key="AIza", client=client)

    assert rows is not None
    # The resource path prefix has to go: every other part of the system
    # addresses the bare id.
    assert [row.id for row in rows] == ["gemini-2.5-pro", "gemini-2.5-flash"]
    assert rows[0].context_window == 1_048_576
    assert rows[0].max_tokens == 65_536
    assert len(client.calls) == 2
    assert client.calls[0][2]["key"] == "AIza"
    assert "pageToken" not in client.calls[0][2]
    assert client.calls[1][2]["pageToken"] == "page-2"


def test_gemini_drops_entries_that_cannot_generate_content() -> None:
    client = _StubClient(
        [
            _gemini_page(
                _gemini_entry("gemini-2.5-pro"),
                _gemini_entry("text-embedding-004", supportedGenerationMethods=["embedContent"]),
                _gemini_entry("mystery-model", supportedGenerationMethods=None),
            )
        ]
    )
    rows = fetch_models("google", api_key="AIza", client=client)

    assert rows is not None
    # An embedding model in the picker 400s on every message, which is worse
    # than not offering it.
    assert [row.id for row in rows] == ["gemini-2.5-pro"]


def test_gemini_stops_at_the_page_cap() -> None:
    pages = [
        _gemini_page(_gemini_entry(f"gemini-{index}"), next_token=f"page-{index}")
        for index in range(GEMINI_MAX_PAGES + 5)
    ]
    client = _StubClient(pages)
    rows = fetch_models("google", api_key="AIza", client=client)

    assert rows is not None
    # Without the cap, a provider that always returns a fresh token makes opening
    # the picker an unbounded run of requests.
    assert len(client.calls) == GEMINI_MAX_PAGES
    assert len(rows) == GEMINI_MAX_PAGES


def test_gemini_stops_when_the_page_token_repeats() -> None:
    client = _StubClient(
        [_gemini_page(_gemini_entry("gemini-2.5-pro"), next_token="stuck")], sticky=True
    )
    rows = fetch_models("google", api_key="AIza", client=client)

    assert rows is not None
    # The first token advances (from none to "stuck"), so page two is fetched;
    # seeing the SAME token again is what proves the server is not paginating.
    # Without the guard this would burn all 25 pages re-reading one page.
    assert len(client.calls) == 2
    assert [row.id for row in rows] == ["gemini-2.5-pro"]


def test_gemini_fails_the_whole_listing_when_a_later_page_fails() -> None:
    client = _StubClient(
        [
            _gemini_page(_gemini_entry("gemini-2.5-pro"), next_token="page-2"),
            _Response(500, {}),
        ]
    )
    # A truncated catalogue presented as authoritative is indistinguishable from
    # a provider that dropped a model, so partial pagination is a failure.
    assert fetch_models("google", api_key="AIza", client=client) is None


def test_gemini_makes_no_request_without_a_key() -> None:
    client = _StubClient([])
    assert fetch_models("google", api_key=None, client=client) is None
    # The key is a query parameter, so a keyless request is a guaranteed 403.
    assert client.calls == []


class _SlowPaginator(httpx.Client):
    """A Gemini endpoint that is slow but ALIVE: every page answers inside the
    budget it was granted and hands back a fresh ``nextPageToken`` forever.

    Advances the clock ``discovery`` reads instead of sleeping, so the test can
    measure the elapsed time of a run that really takes minutes. ``share`` is the
    fraction of each granted ceiling the page consumes; 1.0 spends the lot.
    """

    def __init__(self, clock: list[float], *, share: float) -> None:
        self._clock = clock
        self._share = share
        self.calls: list[tuple[str, dict[str, object], dict[str, object], float]] = []

    def get(
        self,
        url: Any,
        *,
        params: Any = None,
        headers: Any = None,
        timeout: Any = None,
        **kwargs: Any,
    ) -> _Response:
        self.calls.append((str(url), dict(headers or {}), dict(params or {}), timeout))
        assert timeout > 0, "a request was issued with no budget left to spend"
        self._clock[0] += timeout * self._share
        page = len(self.calls)
        return _gemini_page(_gemini_entry(f"gemini-{page}"), next_token=f"page-{page}")


def _fake_clock(monkeypatch, clock: list[float]) -> None:
    # Only discovery's own reference is replaced: patching ``time.monotonic``
    # itself would reach every library the test session happens to touch.
    monkeypatch.setattr(discovery, "time", types.SimpleNamespace(monotonic=lambda: clock[0]))


def test_gemini_bounds_the_whole_pagination_run_by_one_timeout(monkeypatch) -> None:
    """``DEFAULT_TIMEOUT_S`` promises an unreachable -- or merely slow -- host
    fails in seconds, but it used to bound ONE request while this transport issues
    up to ``GEMINI_MAX_PAGES``. Measured before the fix with this stub: 25
    requests and 250 s for a single ``resolve_model_info()``, on the synchronous
    session-start path and the TUI's ``_cost_for``.
    """
    clock = [0.0]
    _fake_clock(monkeypatch, clock)
    client = _SlowPaginator(clock, share=0.9)

    fetch_models("google", api_key="AIza", client=client, timeout=DEFAULT_TIMEOUT_S)

    # The ceiling covers the RUN, not each hop: 1e-9 absorbs the accumulation
    # error of adding fractions of a float, not any real slack.
    assert clock[0] <= DEFAULT_TIMEOUT_S + 1e-9
    assert len(client.calls) <= GEMINI_MAX_PAGES
    # Every hop gets what is LEFT of the budget rather than a fresh ceiling.
    assert client.calls[1][3] < client.calls[0][3]


def test_gemini_fails_the_listing_when_the_deadline_cuts_pagination_short(monkeypatch) -> None:
    clock = [0.0]
    _fake_clock(monkeypatch, clock)
    client = _SlowPaginator(clock, share=1.0)

    rows = fetch_models("google", api_key="AIza", client=client, timeout=DEFAULT_TIMEOUT_S)

    # The same choice the failed-page path makes, for the same reason: the pages
    # that did arrive are not the catalogue, and offering them as one silently
    # deletes every model on the pages that did not.
    assert rows is None
    assert len(client.calls) == 1
    assert clock[0] == DEFAULT_TIMEOUT_S


# -- failure is not emptiness -------------------------------------------------


def test_a_server_error_is_a_failure_not_an_empty_listing() -> None:
    client = _StubClient([_Response(500, {"error": "boom"})])
    assert fetch_models("deepseek", api_key="k", client=client) is None


def test_an_unauthorized_response_is_a_failure_even_with_a_valid_body() -> None:
    # The body is a perfectly well-formed listing: only the STATUS says this is
    # not an answer. Gateways do serve a shaped envelope alongside a 401 or a
    # 429, and parsing it would let a rate-limited request replace the whole
    # catalogue with whatever placeholder the error page carries.
    client = _StubClient([_Response(401, {"data": [{"id": "leaked-placeholder"}]})])
    assert fetch_models("deepseek", api_key="k", client=client) is None


def test_a_timeout_is_a_failure() -> None:
    client = _StubClient([httpx.TimeoutException("timed out")])
    assert fetch_models("deepseek", api_key="k", client=client) is None


def test_an_undecodable_body_is_a_failure() -> None:
    client = _StubClient([_Response(200, ValueError("not json"))])
    assert fetch_models("deepseek", api_key="k", client=client) is None


def test_an_unrecognised_envelope_is_a_failure() -> None:
    client = _StubClient([_Response(200, {"object": "list", "results": []})])
    # An envelope we cannot read must degrade to the registry, not claim the
    # provider has no models.
    assert fetch_models("deepseek", api_key="k", client=client) is None


def test_a_successful_empty_listing_is_an_empty_list() -> None:
    client = _StubClient([_Response(200, {"data": []})])
    rows = fetch_models("deepseek", api_key="k", client=client)

    # Distinct from None: the provider answered, and the answer was "nothing".
    assert rows == []
    assert rows is not None


def test_an_entry_without_an_id_is_dropped_not_fatal() -> None:
    body = {"data": [{"name": "nameless"}, {"id": "usable"}]}
    rows = fetch_models("deepseek", api_key="k", client=_StubClient([_Response(200, body)]))

    assert rows is not None
    assert [row.id for row in rows] == ["usable"]


def test_a_provider_without_a_listing_endpoint_makes_no_request() -> None:
    client = _StubClient([])
    # A base_url is supplied on purpose: "no listing endpoint" is a property of
    # the provider, not merely an absent URL, so an override must not be able to
    # talk the mock wire into a request that has no server behind it.
    assert (
        fetch_models("test", api_key="k", base_url="https://example.invalid", client=client) is None
    )
    assert client.calls == []
    assert "test" in discovery.NO_LISTING_PROVIDERS
    assert "anthropic" not in discovery.NO_LISTING_PROVIDERS


def test_no_listing_providers_is_derived_from_the_provider_registry() -> None:
    expected = {
        definition.id
        for definition in PROVIDER_REGISTRY
        if definition.wire == "mock"
        or definition.id in discovery._UNLISTABLE_PROVIDERS
        or (
            not definition.base_url
            and not definition.local_setup
            # Bedrock lists with no base_url: its endpoint comes from the credential.
            and definition.wire != "bedrock"
        )
    }

    # Derived, not hardcoded: with a literal id list, the provider added next is
    # always the one that silently gets no listing.
    assert discovery.NO_LISTING_PROVIDERS == expected
    assert "google-vertex" not in discovery.NO_LISTING_PROVIDERS
    assert expected, "the registry should still contain at least one unlistable provider"


def test_an_unknown_provider_makes_no_request() -> None:
    client = _StubClient([])
    assert fetch_models("not-a-provider", api_key="k", client=client) is None
    assert client.calls == []


def test_a_credential_alias_reaches_the_same_listing() -> None:
    client = _StubClient(
        [
            _Response(200, {"data": [{"id": "grok-4"}]}),
            # The subscription route also asks the Grok CLI proxy for effort
            # metadata; an empty catalogue leaves the api.x.ai rows as they are.
            _Response(200, {"data": []}),
        ]
    )
    rows = fetch_models("xai-oauth", api_key="tok", is_oauth=True, client=client)

    assert rows is not None
    assert [row.id for row in rows] == ["grok-4"]
    assert client.calls[0][0] == "https://api.x.ai/v1/models"


def test_a_credential_alias_merges_the_vendor_registry_rows(tmp_path) -> None:
    client = _StubClient(
        [
            _Response(200, {"data": [{"id": "grok-4"}]}),
            _Response(200, {"data": []}),
        ]
    )
    models, status = available_models(
        "xai-oauth", api_key="tok", is_oauth=True, client=client, cache_dir=tmp_path
    )

    assert status == "ok"
    # xai-oauth is a login flavour of xai, not a separate catalogue. Without
    # following store_credentials_as it comes back with no static rows, so every
    # bundled Grok price and window is lost the moment the user logs in by OAuth.
    by_id = {row.id: row for row in models}
    assert set(static_models("xai")) <= set(by_id)
    priced = next(row for name, row in by_id.items() if name in static_models("xai"))
    assert priced.input_price > 0


# -- xAI: api.x.ai availability, Grok CLI proxy effort ladders ----------------


#: The subset of the two live xAI listings that matters here, captured
#: 2026-12-31: api.x.ai lists the subscription's models with NO effort fields
#: (twelve ids, image/video products included), while the Grok CLI proxy
#: answers four entries carrying ``reasoning_efforts`` option objects.
_XAI_API_BODY = {
    "data": [
        {"id": "grok-4.7"},
        {"id": "grok-4.5"},
        {"id": "grok-4.3"},
        {"id": "grok-4.20-0309-reasoning"},
        {"id": "grok-imagine-image"},
    ]
}
_XAI_PROXY_BODY = {
    "object": "list",
    "data": [
        {
            "id": "grok-4.7",
            "reasoning_effort": "high",
            "supports_reasoning_effort": True,
            # Descending on the wire, as the proxy sends it.
            "reasoning_efforts": [
                {"id": "xhigh", "value": "xhigh", "label": "Extra High", "default": False},
                {"id": "high", "value": "high", "label": "High", "default": True},
                {"id": "medium", "value": "medium", "label": "Medium", "default": False},
                {"id": "low", "value": "low", "label": "Low", "default": False},
            ],
        },
        {
            "id": "grok-4.5",
            "reasoning_effort": "high",
            "supports_reasoning_effort": True,
            "reasoning_efforts": [
                {"id": "high", "value": "high", "default": True},
                {"id": "medium", "value": "medium", "default": False},
                {"id": "low", "value": "low", "default": False},
            ],
        },
    ],
}


def test_the_subscription_listing_overlays_the_grok_cli_ladders_onto_api_ids() -> None:
    client = _StubClient([_Response(200, _XAI_API_BODY), _Response(200, _XAI_PROXY_BODY)])
    rows = fetch_models("xai-oauth", api_key="tok", is_oauth=True, client=client)

    assert rows is not None
    by_id = {row.id: row for row in rows}
    # Every id api.x.ai listed survives: the proxy's catalogue is NOT an
    # availability list (four CLI ids vs twelve subscription ids).
    assert set(by_id) == {
        "grok-4.7",
        "grok-4.5",
        "grok-4.3",
        "grok-4.20-0309-reasoning",
        "grok-imagine-image",
    }
    # Ascending after ingest, default off the flagged option.
    assert by_id["grok-4.7"].reasoning_efforts == ("low", "medium", "high", "xhigh")
    assert by_id["grok-4.7"].reasoning_default_effort == "high"
    assert by_id["grok-4.5"].reasoning_efforts == ("low", "medium", "high")
    assert by_id["grok-4.5"].reasoning_default_effort == "high"
    # Rows the proxy is silent about stay UNSTATED (None), never a denial, so
    # `model.effort`'s table still answers for them.
    assert by_id["grok-4.3"].reasoning_efforts is None
    assert by_id["grok-4.20-0309-reasoning"].reasoning_efforts is None
    assert by_id["grok-imagine-image"].reasoning_efforts is None
    assert client.calls[1][0] == discovery.XAI_GROK_CLI_CATALOGUE_URL
    assert client.calls[1][1]["X-XAI-Token-Auth"] == "xai-grok-cli"
    assert client.calls[1][1]["Authorization"] == "Bearer tok"


def test_the_api_key_route_never_spends_its_key_on_the_grok_cli_proxy() -> None:
    client = _StubClient([_Response(200, _XAI_API_BODY)])
    rows = fetch_models("xai", api_key="key", client=client)

    assert rows is not None
    assert [row.id for row in rows] == [
        "grok-4.7",
        "grok-4.5",
        "grok-4.3",
        "grok-4.20-0309-reasoning",
        "grok-imagine-image",
    ]
    assert [call[0] for call in client.calls] == ["https://api.x.ai/v1/models"]
    assert all(row.reasoning_efforts is None for row in rows)


def test_a_failed_grok_cli_proxy_keeps_the_api_listing_unladdered() -> None:
    client = _StubClient([_Response(200, _XAI_API_BODY), _Response(503, {})])
    rows = fetch_models("xai-oauth", api_key="tok", is_oauth=True, client=client)

    assert rows is not None
    assert [row.id for row in rows] == [
        "grok-4.7",
        "grok-4.5",
        "grok-4.3",
        "grok-4.20-0309-reasoning",
        "grok-imagine-image",
    ]
    assert all(row.reasoning_efforts is None for row in rows)


def test_a_proxy_timeout_never_discards_the_api_listing() -> None:
    """A transport error on the overlay must not escalate to "no listing".

    ``fetch_models`` maps any transport exception to ``None`` — which would throw
    away the api.x.ai rows already in hand and send the picker to the registry —
    so the proxy call swallows its own failures.
    """
    client = _StubClient([_Response(200, _XAI_API_BODY), httpx.ConnectTimeout("slow")])
    rows = fetch_models("xai-oauth", api_key="tok", is_oauth=True, client=client)

    assert rows is not None
    assert [row.id for row in rows] == [
        "grok-4.7",
        "grok-4.5",
        "grok-4.3",
        "grok-4.20-0309-reasoning",
        "grok-imagine-image",
    ]
    assert all(row.reasoning_efforts is None for row in rows)


def test_a_proxy_entry_denying_reasoning_effort_states_no_ladder() -> None:
    proxy = {
        "data": [
            {
                "id": "grok-4.7",
                "supports_reasoning_effort": False,
                "reasoning_efforts": [{"value": "high", "default": True}],
            }
        ]
    }
    client = _StubClient([_Response(200, _XAI_API_BODY), _Response(200, proxy)])
    rows = fetch_models("xai-oauth", api_key="tok", is_oauth=True, client=client)

    assert rows is not None
    assert next(row for row in rows if row.id == "grok-4.7").reasoning_efforts is None


def test_the_proxy_ladder_drops_unknown_rungs_and_an_off_ladder_default() -> None:
    proxy = {
        "data": [
            {
                "id": "grok-4.7",
                # Value is preferred over id; duplicate/unknown words drop out
                # and a default not on the resulting ladder is not carried.
                "reasoning_efforts": [
                    {"id": "ignored", "value": "high"},
                    {"id": "also-ignored", "value": "turbo", "default": True},
                ],
            }
        ]
    }
    client = _StubClient([_Response(200, _XAI_API_BODY), _Response(200, proxy)])
    rows = fetch_models("xai-oauth", api_key="tok", is_oauth=True, client=client)

    assert rows is not None
    row = next(row for row in rows if row.id == "grok-4.7")
    assert row.reasoning_efforts == ("high",)
    assert row.reasoning_default_effort is None


def test_the_top_level_reasoning_effort_is_the_default_when_none_is_flagged() -> None:
    proxy = {
        "data": [
            {
                "id": "grok-4.7",
                "reasoning_effort": "medium",
                "reasoning_efforts": [{"value": "low"}, {"value": "medium"}, {"value": "high"}],
            }
        ]
    }
    client = _StubClient([_Response(200, _XAI_API_BODY), _Response(200, proxy)])
    rows = fetch_models("xai-oauth", api_key="tok", is_oauth=True, client=client)

    assert rows is not None
    row = next(row for row in rows if row.id == "grok-4.7")
    assert row.reasoning_efforts == ("low", "medium", "high")
    assert row.reasoning_default_effort == "medium"


def test_the_xai_ladder_and_default_survive_the_listing_cache_round_trip(tmp_path) -> None:
    client = _StubClient([_Response(200, _XAI_API_BODY), _Response(200, _XAI_PROXY_BODY)])
    first, status = available_models(
        "xai-oauth", api_key="tok", is_oauth=True, client=client, cache_dir=tmp_path
    )
    assert status == "ok"

    # A fresh cache serves the document with no request; the ladder and its
    # default must read back identically (normalised, not re-derived).
    cached_client = _StubClient([])
    second, cached_status = available_models(
        "xai-oauth", api_key="tok", is_oauth=True, client=cached_client, cache_dir=tmp_path
    )
    assert cached_status == "cached"
    assert cached_client.calls == []
    a = {row.id: row for row in first}
    b = {row.id: row for row in second}
    assert b["grok-4.7"].reasoning_efforts == ("low", "medium", "high", "xhigh")
    assert b["grok-4.7"].reasoning_default_effort == "high"
    assert b["grok-4.7"].reasoning_efforts == a["grok-4.7"].reasoning_efforts
    assert b["grok-4.3"].reasoning_efforts is None


def test_the_merge_carries_the_overlaid_ladder_for_a_live_row() -> None:
    live = [
        DiscoveredModel(
            id="grok-4.7",
            reasoning_efforts=("low", "medium", "high", "xhigh"),
            reasoning_default_effort="high",
        ),
        DiscoveredModel(id="grok-4.3"),
    ]
    merged = merge_models(static_models("xai"), live)

    by_id = {row.id: row for row in merged}
    assert by_id["grok-4.7"].reasoning_efforts == ("low", "medium", "high", "xhigh")
    assert by_id["grok-4.7"].reasoning_default_effort == "high"
    # A static-only registry row (no live statement) keeps None rather than
    # inheriting another row's ladder.
    assert by_id["grok-4.3"].reasoning_efforts is None


# -- merge rules --------------------------------------------------------------


def test_merge_keeps_a_static_only_id_the_listing_omits() -> None:
    static = {"kept": _info("kept", context_window=200_000), "listed": _info("listed")}
    merged = merge_models(static, [DiscoveredModel(id="listed")])

    by_id = {row.id: row for row in merged}
    # Pruning static ids makes a model the user runs today unreachable, because
    # gateways filter listings by entitlement.
    assert "kept" in by_id
    assert by_id["kept"].context_window == 200_000


def test_merge_adds_a_live_only_id() -> None:
    merged = merge_models({"old": _info("old")}, [DiscoveredModel(id="brand-new")])

    assert {row.id for row in merged} == {"brand-new", "old"}


def test_merge_returns_the_whole_registry_when_the_fetch_failed() -> None:
    static = {"a": _info("a"), "b": _info("b")}
    merged = merge_models(static, None)

    # None means "keep what we had", so a failed listing must not shrink the list.
    assert {row.id for row in merged} == {"a", "b"}


def test_merge_puts_live_rows_before_registry_only_rows() -> None:
    static = {"old": _info("old"), "listed": _info("listed")}
    merged = merge_models(static, [DiscoveredModel(id="listed"), DiscoveredModel(id="fresh")])

    # Providers list newest-first, and a model released this week is the reason
    # discovery exists; burying it under the registry defeats the feature.
    assert [row.id for row in merged] == ["listed", "fresh", "old"]


def test_merge_drops_a_duplicated_live_id() -> None:
    merged = merge_models({}, [DiscoveredModel(id="dup"), DiscoveredModel(id="dup")])

    assert [row.id for row in merged] == ["dup"]


def test_merge_prefers_a_live_display_name() -> None:
    static = {"m": _info("m", name="Old Label")}
    merged = merge_models(static, [DiscoveredModel(id="m", name="New Label")])

    assert merged[0].name == "New Label"


def test_merge_keeps_the_static_name_when_the_live_name_is_blank() -> None:
    static = {"m": _info("m", name="Claude Sonnet 4")}
    merged = merge_models(static, [DiscoveredModel(id="m", name="   ")])

    assert merged[0].name == "Claude Sonnet 4"


def test_merge_keeps_the_static_name_when_the_live_name_echoes_the_id() -> None:
    static = {"claude-sonnet-4": _info("claude-sonnet-4", name="Claude Sonnet 4")}
    merged = merge_models(static, [DiscoveredModel(id="claude-sonnet-4", name="claude-sonnet-4")])

    # Endpoints that echo the id into `name` must not replace a real label with
    # the raw id.
    assert merged[0].name == "Claude Sonnet 4"


def test_merge_uses_the_echoed_name_when_the_registry_has_nothing_better() -> None:
    merged = merge_models({}, [DiscoveredModel(id="mystery", name="mystery")])

    # The echo rule is about protecting a better name, not about rejecting ids:
    # a live-only model still needs something to display.
    assert merged[0].name == "mystery"


def test_merge_prefers_a_live_context_window() -> None:
    static = {"m": _info("m", context_window=200_000)}
    merged = merge_models(static, [DiscoveredModel(id="m", context_window=1_000_000)])

    assert merged[0].context_window == 1_000_000


def test_merge_keeps_the_static_context_window_when_live_reports_zero() -> None:
    static = {"m": _info("m", context_window=200_000)}
    merged = merge_models(static, [DiscoveredModel(id="m", context_window=0)])

    # This is the compaction bug: a zeroed window yields a threshold that never
    # trips, and the session runs until the provider rejects the request.
    assert merged[0].context_window == 200_000


def test_merge_rejects_a_live_max_tokens_of_exactly_4096() -> None:
    static = {"m": _info("m", max_tokens=32_000)}
    merged = merge_models(static, [DiscoveredModel(id="m", max_tokens=LYING_MAX_TOKENS)])

    # 4096 is an OpenAI-compat listing default, not a limit; believing it caps a
    # 32k-output model at 4k.
    assert merged[0].max_tokens == 32_000


def test_merge_accepts_4096_when_the_registry_knows_less() -> None:
    static = {"m": _info("m", max_tokens=2_048)}
    merged = merge_models(static, [DiscoveredModel(id="m", max_tokens=LYING_MAX_TOKENS)])

    # The 4096 rule is scoped to "a larger static value exists"; otherwise the
    # live number is the best information available.
    assert merged[0].max_tokens == LYING_MAX_TOKENS


def test_merge_accepts_a_live_max_tokens_that_is_not_the_lying_default() -> None:
    static = {"m": _info("m", max_tokens=32_000)}
    merged = merge_models(static, [DiscoveredModel(id="m", max_tokens=64_000)])

    assert merged[0].max_tokens == 64_000


def test_merge_keeps_the_static_max_tokens_when_live_reports_zero() -> None:
    static = {"m": _info("m", max_tokens=32_000)}
    merged = merge_models(static, [DiscoveredModel(id="m", max_tokens=0)])

    assert merged[0].max_tokens == 32_000


def test_merge_keeps_known_prices_when_the_listing_reports_zero() -> None:
    static = {"m": _info("m", input_price=15.0, output_price=75.0, cache_reads_price=1.5)}
    merged = merge_models(static, [DiscoveredModel(id="m")])

    # A zero price is "unknown", never "free": the UI prints the literal word
    # `free` when both legs are zero, so this would advertise Opus as free.
    assert merged[0].input_price == pytest.approx(15.0)
    assert merged[0].output_price == pytest.approx(75.0)
    assert merged[0].cache_read_price == pytest.approx(1.5)


def test_merge_prefers_live_prices_when_they_are_present() -> None:
    static = {"m": _info("m", input_price=15.0, output_price=75.0, cache_reads_price=1.5)}
    live = [
        DiscoveredModel(id="m", input_price=3.0, output_price=15.0, cache_read_price=0.3),
    ]
    merged = merge_models(static, live)

    assert merged[0].input_price == pytest.approx(3.0)
    assert merged[0].output_price == pytest.approx(15.0)
    assert merged[0].cache_read_price == pytest.approx(0.3)


def test_merge_prefers_a_live_cache_write_price() -> None:
    static = {"m": _info("m", cache_reads_price=1.5, cache_writes_price=18.75)}
    live = [DiscoveredModel(id="m", cache_read_price=0.3, cache_write_price=3.75)]
    merged = merge_models(static, live)

    assert merged[0].cache_write_price == pytest.approx(3.75)


def test_merge_keeps_the_static_cache_write_price_when_live_is_zero() -> None:
    """Same rule as the read price: a zero is "not quoted", never "free"."""
    static = {"m": _info("m", cache_reads_price=1.5, cache_writes_price=18.75)}
    merged = merge_models(static, [DiscoveredModel(id="m", cache_read_price=0.3)])

    assert merged[0].cache_write_price == pytest.approx(18.75)


def test_a_cache_write_price_survives_the_disk_round_trip(tmp_path) -> None:
    """The document is `asdict` of the row; the reader must pick the field back up."""
    body = {
        "data": [
            {
                "id": "anthropic/claude-fable-5.1",
                "pricing": {
                    "prompt": "0.00001",
                    "completion": "0.00005",
                    "input_cache_read": "0.00000025",
                    "input_cache_write": "0.0000125",
                },
            }
        ]
    }
    client = _StubClient([_Response(200, body)])
    available_models("openrouter", api_key="k", client=client, cache_dir=tmp_path)
    models, status = available_models("openrouter", api_key="k", client=client, cache_dir=tmp_path)

    assert status == "cached"
    assert models[0].cache_write_price == pytest.approx(12.5)


def test_an_openrouter_document_from_capture_one_is_refetched_once(tmp_path) -> None:
    """A version-1 OpenRouter document has no write price; it must not be served for a day.

    Mirrors the Anthropic capture-two guard: the shape is fine and every field
    maps, so nothing but the stamp can notice the writer left a field at zero.
    """
    stale = tmp_path / "openrouter.listing.json"
    stale.write_text(
        json.dumps(
            {
                "fetched_at": time.time(),
                "payload": {
                    "capture": 1,
                    "models": [{"id": "anthropic/claude-fable-5.1", "input_price": 10.0}],
                },
            }
        ),
        encoding="utf-8",
    )
    body = {
        "data": [
            {
                "id": "anthropic/claude-fable-5.1",
                "pricing": {"prompt": "0.00001", "input_cache_write": "0.0000125"},
            }
        ]
    }
    client = _StubClient([_Response(200, body)])

    models, status = available_models("openrouter", api_key="k", client=client, cache_dir=tmp_path)

    assert status == "ok"
    assert len(client.calls) == 1
    assert models[0].cache_write_price == pytest.approx(12.5)
    assert json.loads(stale.read_text())["payload"]["capture"] == discovery.listing_capture_version(
        "openrouter"
    )


def test_an_unstated_capability_defers_to_the_registry() -> None:
    """Silence is not a denial. Every lean OpenAI-compatible gateway sends an id
    and nothing else, and reading that as "no images, no caching" would downgrade
    every bundled vision model and drop `cache_control` on the priciest ones."""
    static = {"m": _info("m", supports_images=True, supports_prompt_cache=True)}
    live = [DiscoveredModel(id="m")]
    assert live[0].supports_images is None, "the unstated default must be None, not False"
    merged = merge_models(static, live)

    assert merged[0].supports_images is True
    assert merged[0].supports_prompt_cache is True


def test_a_stated_capability_can_upgrade_the_registry() -> None:
    static = {"m": _info("m", supports_images=False, supports_prompt_cache=False)}
    live = [DiscoveredModel(id="m", supports_images=True, supports_prompt_cache=True)]
    merged = merge_models(static, live)

    assert merged[0].supports_images is True
    assert merged[0].supports_prompt_cache is True


def test_an_explicit_false_from_the_provider_beats_a_true_registry_row() -> None:
    """Review finding C-07. An OR made this state unreachable: every shipped
    Anthropic row carries `supports_images=True`, so a live
    `image_input.supported: false` merged straight back to True and a text-only
    model went on advertising vision — the provider's own denial, overruled by a
    hand-transcribed row it was meant to correct.

    Only `supports_images` gets the third state, and only because a wire states it.
    `supports_prompt_cache` has no such field anywhere, so its silence still ORs.
    """
    static = {"m": _info("m", supports_images=True, supports_prompt_cache=True)}
    live = [DiscoveredModel(id="m", supports_images=False)]
    merged = merge_models(static, live)

    assert merged[0].supports_images is False
    assert merged[0].supports_prompt_cache is True


def test_audio_silence_defers_to_the_registry_and_a_stated_false_wins() -> None:
    """The gpt-audio case, both ways. A direct OpenAI install gets an ids-only
    row (silence) that must inherit the hand-transcribed ``True``; a wire that
    STATES ``false`` must beat that same row, or the provider's denial would be
    unreachable behind a bundled guess."""
    static = {"m": _info("m", supports_audio_input=True)}

    merged = merge_models(static, [DiscoveredModel(id="m")])
    assert merged[0].supports_audio_input is True

    merged = merge_models(static, [DiscoveredModel(id="m", supports_audio_input=False)])
    assert merged[0].supports_audio_input is False


def test_audio_unstated_on_both_sides_stays_none() -> None:
    """No source stated anything; the third state must survive the merge rather
    than collapsing into a denial for a model nothing is known about."""
    merged = merge_models({"m": _info("m")}, [DiscoveredModel(id="m")])
    assert merged[0].supports_audio_input is None


def test_merge_normalises_the_registry_unknown_sentinels_to_zero() -> None:
    static = {"m": _info("m", context_window=-1, max_tokens=-1)}
    merged = merge_models(static, None)

    # -1 survives arithmetic and yields a plausible-looking threshold, which is
    # exactly how the compaction bug hid; 0 is falsy and cannot.
    assert merged[0].context_window == 0
    assert merged[0].max_tokens == 0


def test_anthropic_merge_keeps_static_numbers_and_surfaces_a_new_id() -> None:
    static = static_models("anthropic")
    known_id = "claude-sonnet-4-20250514"
    assert known_id in static, "registry no longer ships the id this test pins"
    known_static = static[known_id]
    new_id = "claude-opus-5-20260601"
    assert new_id not in static, "registry now ships the id this test uses as unknown"

    live = [
        DiscoveredModel(id=new_id, name="Claude Opus 5"),
        DiscoveredModel(id=known_id, name="Claude Sonnet 4"),
    ]
    by_id = {row.id: row for row in merge_models(static, live)}

    # A listing that omitted the limits (an older API version, a stripping proxy)
    # must leave the known model with everything the registry knows.
    assert by_id[known_id].context_window == known_static.context_window
    assert by_id[known_id].input_price == pytest.approx(known_static.input_price)
    assert by_id[known_id].output_price == pytest.approx(known_static.output_price)
    assert by_id[known_id].max_tokens == known_static.max_tokens
    # The new model is reachable, and honestly reports what the listing did not
    # say rather than inventing a window. Inheriting its family's window is a
    # RESOLUTION concern (`configure._registry_fallback`), not a merge one: the
    # picker must not claim a number the provider never sent for this id.
    assert by_id[new_id].name == "Claude Opus 5"
    assert by_id[new_id].context_window == 0


# -- available_models ---------------------------------------------------------


def test_available_models_reports_ok_and_merges_the_registry(tmp_path) -> None:
    client = _StubClient([_Response(200, _ANTHROPIC_BODY)])
    models, status = available_models(
        "anthropic", api_key="sk-ant", client=client, cache_dir=tmp_path
    )

    assert status == "ok"
    by_id = {row.id: row for row in models}
    # Live: in the payload, with the payload's window.
    assert by_id["claude-opus-5"].context_window == 1_000_000
    # Registry-only: the listing did not mention it, and a model the user can run
    # today must not vanish from the picker because of that.
    assert by_id["claude-3-5-sonnet-20241022"].context_window == 200_000


def test_openai_oauth_catalogue_is_authoritative_when_available(tmp_path) -> None:
    """A successful account-scoped response replaces the stale static id list."""
    client = _StubClient([_Response(200, _OPENAI_CODEX_BODY)])

    models, status = available_models(
        "openai",
        api_key="chatgpt-token",
        is_oauth=True,
        account_id="acct-42",
        client=client,
        cache_dir=tmp_path,
    )

    assert status == "ok"
    assert [model.id for model in models] == ["gpt-5.6-sol"]
    assert "gpt-4o" in static_models("openai"), "fixture no longer proves static ids were pruned"


def test_openai_oauth_falls_back_to_static_when_the_endpoint_is_unavailable(tmp_path) -> None:
    client = _StubClient([_Response(403, {"detail": "forbidden"})])

    models, status = available_models(
        "openai",
        api_key="chatgpt-token",
        is_oauth=True,
        account_id="acct-42",
        client=client,
        cache_dir=tmp_path,
    )

    assert status == "static"
    assert {model.id for model in models} == set(static_models("openai"))


def test_openai_api_key_and_oauth_catalogues_do_not_share_a_cache(tmp_path) -> None:
    """An API-key cache must not mask an account's newer OAuth-only models."""
    client = _StubClient(
        [
            _Response(200, {"data": [{"id": "api-only"}]}),
            _Response(200, _OPENAI_CODEX_BODY),
        ]
    )

    available_models(
        "openai",
        api_key="sk-api",
        client=client,
        cache_dir=tmp_path,
    )
    oauth_models, oauth_status = available_models(
        "openai",
        api_key="chatgpt-token",
        is_oauth=True,
        account_id="acct-42",
        client=client,
        cache_dir=tmp_path,
    )

    assert oauth_status == "ok"
    assert [model.id for model in oauth_models] == ["gpt-5.6-sol"]
    assert [call[0] for call in client.calls] == [
        "https://api.openai.com/v1/models",
        discovery.OPENAI_CHATGPT_MODELS_URL,
    ]


def test_an_unscoped_oauth_run_never_prunes_from_the_api_key_document(tmp_path) -> None:
    """The pruning decision must require the SAME account scope the cache key
    and the transport require.

    Without the account id ``_cache_key`` degrades to the shared unscoped
    document, so an OAuth run read the listing an API KEY wrote and then used
    it to prune the registry -- 11 bundled ids down to 1, with no HTTP request
    issued and a reassuring ``cached`` status. The same path accepted a
    document written before the account-scoped catalogue existed, so an upgrade
    hit it too.
    """
    client = _StubClient([_Response(200, {"data": [{"id": "api-only"}]})])

    available_models("openai", api_key="sk-api", client=client, cache_dir=tmp_path)
    models, status = available_models(
        "openai",
        api_key="chatgpt-token",
        is_oauth=True,
        account_id=None,
        client=client,
        cache_dir=tmp_path,
    )

    assert status == "static"
    listed = {model.id for model in models}
    assert set(static_models("openai")) <= listed, "an unscoped run pruned the registry"
    assert "api-only" not in listed
    assert all(model.context_window == 0 for model in models)
    assert len(client.calls) == 1, "the second run must not issue a request"


def test_a_codex_listing_that_parses_to_nothing_keeps_the_bundled_models(tmp_path) -> None:
    """Upstream schema drift must cost "no new models", never "no models".

    A 200 whose rows all drop (a renamed key, an unknown visibility value, a
    catalogue filtered by the pinned client version) pruned the registry to
    EMPTY and cached the emptiness for the 24h TTL, so the picker offered no
    OpenAI model at all and issued no request that could recover it.
    """
    client = _StubClient([_Response(200, {"models": []})])

    models, status = available_models(
        "openai",
        api_key="chatgpt-token",
        is_oauth=True,
        account_id="acct-42",
        client=client,
        cache_dir=tmp_path,
    )

    assert status == "empty"
    assert {model.id for model in models} == set(static_models("openai"))


def test_a_subscription_token_is_never_spent_on_the_generic_endpoint() -> None:
    """One predicate drives the endpoint choice, the cache scope AND the prune.

    They were spelled three separate ways and disagreed: the prune test omitted
    the account id and keyed off the credential-storage id rather than the
    provider actually fetched. Denying the predicate must therefore stop the
    request too, not fall through to ``api.openai.com/v1/models`` -- that wire
    rejects a subscription credential, so trying it would burn a request and
    report a listing outage for a token that was simply asked the wrong thing.
    """
    client = _StubClient([_Response(200, {"data": [{"id": "gpt-4.1"}]})])

    rows = fetch_models(
        "openai",
        api_key="chatgpt-token",
        is_oauth=True,
        account_id=None,
        client=client,
    )

    assert rows is None
    assert client.calls == [], "an unscoped OAuth listing must issue no request"


def test_listing_authority_requires_every_condition_the_request_needs() -> None:
    """The prune predicate is the only destructive one, so it may not be
    weaker than the predicate that decides the request is issuable.

    ``openai-device`` shares OpenAI's credential row and IS on the
    account-scoped route. A sibling that shared the row WITHOUT being on that
    route would receive a generic ``/v1/models`` snapshot -- explicitly a
    partial entitlement list -- and, under the old ``storage_id == "openai"``
    test, prune the bundled catalogue from it.
    """
    scoped = discovery._serves_account_scoped_catalogue
    kw = {"is_oauth": True, "api_key": "tok", "account_id": "acct-42"}

    assert scoped("openai", **kw) is True
    assert scoped("openai-device", **kw) is True
    # Not on the account-scoped route, whatever credential row it shares.
    assert scoped("openai-enterprise", **kw) is False
    assert scoped("openrouter", **kw) is False
    # Every condition the request itself needs is required here too.
    assert scoped("openai", is_oauth=False, api_key="tok", account_id="acct-42") is False
    assert scoped("openai", is_oauth=True, api_key=None, account_id="acct-42") is False
    assert scoped("openai", is_oauth=True, api_key="tok", account_id=None) is False


def test_openai_device_shares_the_account_scoped_document(tmp_path) -> None:
    """``store_credentials_as`` is what puts ``openai-device`` on the same
    account-scoped route and the same cache document as ``openai``.

    It has no bundled models of its own, so reading it off the provider id
    instead would list a device-flow login against an empty registry and cache
    the answer under a second name for the same account.
    """
    client = _StubClient([_Response(200, _OPENAI_CODEX_BODY)])

    models, status = available_models(
        "openai-device",
        api_key="chatgpt-token",
        is_oauth=True,
        account_id="acct-42",
        client=client,
        cache_dir=tmp_path,
    )

    assert status == "ok"
    assert [model.id for model in models] == ["gpt-5.6-sol"]
    assert client.calls[0][0] == discovery.OPENAI_CHATGPT_MODELS_URL
    written = sorted(path.name for path in tmp_path.glob("*.json"))
    assert written == ["openai.oauth.931c7c164da4.listing.json"], written


def test_available_models_serves_a_fresh_cache_without_a_request(tmp_path) -> None:
    client = _StubClient([_Response(200, _ANTHROPIC_BODY)])
    first_models, first_status = available_models(
        "anthropic", api_key="sk-ant", client=client, cache_dir=tmp_path
    )
    second_models, second_status = available_models(
        "anthropic", api_key="sk-ant", client=client, cache_dir=tmp_path
    )

    assert first_status == "ok"
    # A picker that re-listed on every keystroke would block on the network; the
    # cache is what makes the second open instant.
    assert second_status == "cached"
    assert len(client.calls) == 1
    assert [row.id for row in second_models] == [row.id for row in first_models]


def test_available_models_reports_stale_when_a_refetch_fails(tmp_path) -> None:
    client = _StubClient([_Response(200, _ANTHROPIC_BODY), httpx.ConnectError("offline")])
    available_models("anthropic", api_key="sk-ant", client=client, cache_dir=tmp_path)
    models, status = available_models(
        "anthropic", api_key="sk-ant", client=client, cache_dir=tmp_path, ttl_s=-1
    )

    # "stale", not "cached": a fetch was ATTEMPTED and failed, which is the one
    # thing a user hunting for this morning's model needs the footer to say.
    # The two were one status before, so the picker could not tell "fresh
    # enough" from "offline".
    assert status == "stale"
    # Stale beats absent: the numbers are days old at worst, and losing the
    # window because the network blipped is the regression this guards.
    by_id = {row.id: row for row in models}
    assert by_id["claude-opus-5"].context_window == 1_000_000


def _plant_anthropic_document(tmp_path, *, age_s: float, ids: Sequence[str]) -> None:
    """A capture-2 Anthropic document of the given age, listing exactly ``ids``."""
    (tmp_path / "anthropic.listing.json").write_text(
        json.dumps(
            {
                "fetched_at": time.time() - age_s,
                "payload": {
                    "capture": discovery.listing_capture_version("anthropic"),
                    "models": [{"id": model_id, "context_window": 1_000_000} for model_id in ids],
                },
            }
        ),
        encoding="utf-8",
    )


def test_a_missing_want_id_refetches_a_document_old_enough_to_be_wrong(tmp_path) -> None:
    """The incident: a 22h document (inside the hard TTL) without this morning's model.

    Without this trigger the id the user asked for stays unresolvable until the
    document expires, and the memo pins the answer for the day. One refetch,
    inside the caller's budget, for exactly the id being resolved.
    """
    _plant_anthropic_document(tmp_path, age_s=22 * 3600, ids=["claude-opus-5"])
    fresh = {
        "data": [
            {"id": "claude-fable-5-1", "display_name": "Claude Fable 5.1", "type": "model"},
            {"id": "claude-opus-5", "display_name": "Claude Opus 5", "type": "model"},
        ],
        "has_more": False,
    }
    client = _StubClient([_Response(200, fresh)])

    models, status = available_models(
        "anthropic",
        api_key="sk-ant",
        client=client,
        cache_dir=tmp_path,
        want_id="claude-fable-5-1",
    )

    assert status == "ok"
    assert len(client.calls) == 1
    assert "claude-fable-5-1" in {row.id for row in models}


def test_a_missing_want_id_is_believed_when_the_document_is_young(tmp_path) -> None:
    """A typo must not refetch on every resolution: a minute-old miss is a miss."""
    _plant_anthropic_document(tmp_path, age_s=60, ids=["claude-opus-5"])
    client = _StubClient([])

    models, status = available_models(
        "anthropic", api_key="sk-ant", client=client, cache_dir=tmp_path, want_id="claude-typo"
    )

    assert status == "cached"
    assert client.calls == []


def test_a_want_id_that_is_present_makes_no_request(tmp_path) -> None:
    # Past the miss floor (so a miss WOULD refetch) but inside the soft TTL, so
    # the only request this could make is the miss-triggered one.
    _plant_anthropic_document(tmp_path, age_s=20 * 60, ids=["claude-opus-5"])
    client = _StubClient([])

    _models, status = available_models(
        "anthropic",
        api_key="sk-ant",
        client=client,
        cache_dir=tmp_path,
        # Google's `models/` spelling and case count as present too — the same
        # normalisation the lookup applies, so a hit there is not a miss here.
        want_id="models/Claude-Opus-5",
    )

    assert status == "cached"
    assert client.calls == []


@pytest.mark.parametrize(
    ("listed", "wanted"),
    [
        # The R1-1 case: Anthropic's listing carries the dated snapshot only, the
        # user configures the undated alias its API accepts. Before, this was a
        # miss on EVERY process start older than the miss floor: a blocking
        # round trip on boot, forever, for a document the refetch could not fix.
        ("claude-sonnet-4-5-20250929", "claude-sonnet-4-5"),
        ("claude-opus-4-5-20251101", "claude-opus-4-5"),
        ("claude-haiku-4-5-20251001", "claude-haiku-4-5"),
        # The reverse: an alias-only listing (the aggregators' habit) asked for
        # a snapshot, and the dotted spelling either way.
        ("claude-opus-4-5", "claude-opus-4-5-20251101"),
        ("claude-opus-4.5", "claude-opus-4-5-20251101"),
        ("gpt-5.4", "gpt-5-4"),
    ],
)
def test_a_want_id_listed_under_another_spelling_makes_no_request(
    tmp_path, listed: str, wanted: str
) -> None:
    # Past the miss floor and inside the soft TTL: the only request possible
    # is the miss-triggered one, and there must not be one.
    _plant_anthropic_document(tmp_path, age_s=20 * 60, ids=[listed])
    client = _StubClient([])

    _models, status = available_models(
        "anthropic", api_key="sk-ant", client=client, cache_dir=tmp_path, want_id=wanted
    )

    assert status == "cached"
    assert client.calls == []


@pytest.mark.parametrize(
    ("listed", "wanted"),
    [
        # R2-1: a snapshot the document does not list yet, of a family it
        # does. Matching each side's derived spellings against the OTHER's
        # derived spellings made every two snapshots of a family coincide, so
        # the day a new snapshot landed the trigger built for exactly that
        # case stayed silent and the memo pinned the fallback for the day.
        ("claude-opus-4-5-20251101", "claude-opus-4-5-20260315"),
        ("claude-3-5-sonnet-20240620", "claude-3-5-sonnet-20241022"),
    ],
)
def test_an_unlisted_snapshot_of_a_listed_family_still_refetches(
    tmp_path, listed: str, wanted: str
) -> None:
    _plant_anthropic_document(tmp_path, age_s=20 * 60, ids=[listed])
    fresh = {
        "data": [{"id": wanted, "display_name": wanted, "type": "model"}],
        "has_more": False,
    }
    client = _StubClient([_Response(200, fresh)])

    models, status = available_models(
        "anthropic", api_key="sk-ant", client=client, cache_dir=tmp_path, want_id=wanted
    )

    assert status == "ok"
    assert len(client.calls) == 1
    assert wanted in {row.id for row in models}


def test_a_genuinely_unlisted_id_still_refetches_after_the_alias_widening(tmp_path) -> None:
    """The widening must not swallow the trigger it sits beside: a NEW family
    id that no spelling of any listed row matches is still a miss."""
    _plant_anthropic_document(tmp_path, age_s=20 * 60, ids=["claude-sonnet-4-5-20250929"])
    fresh = {
        "data": [{"id": "claude-fable-5-1", "display_name": "Claude Fable 5.1", "type": "model"}],
        "has_more": False,
    }
    client = _StubClient([_Response(200, fresh)])

    _models, status = available_models(
        "anthropic", api_key="sk-ant", client=client, cache_dir=tmp_path, want_id="claude-fable-5-1"
    )

    assert status == "ok"
    assert len(client.calls) == 1


def test_a_background_revalidation_gets_the_full_default_timeout(tmp_path) -> None:
    """R1-2: the caller's on-path budget (2 s from a repaint) bounds the SYNC
    fetch only. The background refresh is off-path and must get the provider's
    full default, or on any link slower than the caller's budget it fails every
    time and the document only ever advances via the 24 h sync path."""
    from local_operator.model import catalogue

    with catalogue._revalidate_lock:
        catalogue._revalidating.clear()
        catalogue._last_attempt.clear()
        catalogue._threads.clear()
    _plant_anthropic_document(tmp_path, age_s=2 * 3600, ids=["claude-opus-5"])
    client = _StubClient([_Response(200, _ANTHROPIC_BODY)])

    _models, status = available_models(
        "anthropic", api_key="sk-ant", client=client, cache_dir=tmp_path, timeout=2.0
    )
    assert status == "cached"
    for thread in catalogue._revalidation_threads():
        thread.join(timeout=5.0)

    assert len(client.calls) == 1
    _url, _headers, _params, timeout = client.calls[0]
    assert timeout == discovery.DEFAULT_TIMEOUT_S

    # And the SYNC path keeps the caller's budget: it is the one waiting.
    _plant_anthropic_document(tmp_path, age_s=25 * 3600, ids=["claude-opus-5"])
    client = _StubClient([_Response(200, _ANTHROPIC_BODY)])
    _models, status = available_models(
        "anthropic", api_key="sk-ant", client=client, cache_dir=tmp_path, timeout=2.0
    )
    assert status == "ok"
    # Foreground cache/lease work spends the same deadline as HTTP; unlike
    # revalidation above, the synchronous fetch cannot restart the full budget.
    assert 0 < client.calls[0][3] <= 2.0


def test_a_failed_want_id_refetch_keeps_the_document_and_reports_stale(tmp_path) -> None:
    _plant_anthropic_document(tmp_path, age_s=22 * 3600, ids=["claude-opus-5"])
    client = _StubClient([httpx.ConnectError("offline")])

    models, status = available_models(
        "anthropic",
        api_key="sk-ant",
        client=client,
        cache_dir=tmp_path,
        want_id="claude-fable-5-1",
    )

    assert status == "stale"
    assert "claude-opus-5" in {row.id for row in models}


def test_available_models_reports_static_when_a_cold_fetch_fails(tmp_path) -> None:
    client = _StubClient([httpx.ConnectError("offline")])
    models, status = available_models(
        "anthropic", api_key="sk-ant", client=client, cache_dir=tmp_path
    )

    assert status == "static"
    # Still usable offline: the registry alone is a working picker.
    assert {row.id for row in models} == set(static_models("anthropic"))


def test_available_models_reports_empty_on_a_zero_model_listing(tmp_path) -> None:
    client = _StubClient([_Response(200, {"data": []})])
    models, status = available_models("openrouter", api_key="k", client=client, cache_dir=tmp_path)

    # Distinct from "static": the provider answered, so the UI can say so rather
    # than implying the listing was never reached.
    assert status == "empty"
    assert models == []


def test_available_models_reports_static_without_a_listing_endpoint(tmp_path) -> None:
    client = _StubClient([])
    models, status = available_models("test", api_key="k", client=client, cache_dir=tmp_path)

    assert status == "static"
    assert client.calls == []
    assert models == []


def test_available_models_reports_unauthenticated_without_a_key(tmp_path) -> None:
    client = _StubClient([])
    models, status = available_models("anthropic", api_key=None, client=client, cache_dir=tmp_path)

    # The one status the user can act on, so it must not be folded into "static".
    assert status == "unauthenticated"
    assert client.calls == []
    assert {row.id for row in models} == set(static_models("anthropic"))


def test_available_models_lists_a_keyless_local_provider(tmp_path) -> None:
    body = {"data": [{"id": "qwen3:8b"}]}
    client = _StubClient([_Response(200, body)])
    models, status = available_models("vllm", api_key=None, client=client, cache_dir=tmp_path)

    # Ollama declares allows_missing_api_key, so a missing key is normal rather
    # than unauthenticated; treating it as unauthenticated makes every locally
    # pulled model invisible.
    assert status == "ok"
    assert [row.id for row in models] == ["qwen3:8b"]


def test_available_models_never_reads_a_document_written_by_the_old_layout(tmp_path) -> None:
    """An earlier release cached the provider client's RAW ``list_models()``
    payload under the bare provider id. This reader cannot interpret that shape,
    and the payload is written before anything maps it, so reusing the name would
    serve the failure as a fresh cache hit for a full day. The old documents are
    unreachable by name and swept off disk instead of left to rot there."""
    legacy_document = tmp_path / "openrouter.models.json"
    legacy_document.write_text('{"fetched_at": 0, "payload": {"data": []}}', encoding="utf-8")
    body = {"data": [{"id": "vendor/model", "context_length": 1_000}]}
    client = _StubClient([_Response(200, body)])

    models, status = available_models("openrouter", api_key="k", client=client, cache_dir=tmp_path)

    assert status == "ok"
    assert "vendor/model" in {row.id for row in models}
    assert not legacy_document.exists()
    # One suffix, applied once: the key and the filename builder both adding
    # ``.models`` is what produced ``openrouter.models.models.json``.
    assert [path.name for path in tmp_path.iterdir()] == ["openrouter.listing.json"]


def test_available_models_survives_a_broken_cache_layer(tmp_path, monkeypatch) -> None:
    def explode(*args: object, **kwargs: object) -> dict[str, Any]:
        raise OSError("cache is on fire")

    monkeypatch.setattr(discovery, "read_listing", explode)
    models, status = available_models(
        "anthropic", api_key="sk-ant", client=_StubClient([]), cache_dir=tmp_path
    )

    # A model picker must open even when the layer beneath it is broken; a
    # traceback here would take the whole session down.
    assert status == "static"
    assert {row.id for row in models} == set(static_models("anthropic"))


def test_a_cached_document_that_cannot_be_mapped_is_dropped_so_the_next_call_recovers(
    tmp_path,
) -> None:
    """The payload is cached BEFORE anything interprets it, so a document that
    passes the cache's shape checks and still yields no rows -- here ``models``
    arriving as an object -- would otherwise be served as a FRESH hit on every
    start for the full 24h TTL. Measured before the fix: three consecutive calls
    all returned ``static`` with zero fetches and the document stayed on disk.

    Dropping it was not enough either. The call that drops it has already been
    served from a fresh hit, so the fetch never ran, and the answer fell through
    to the registry's static rows -- of which an aggregator has NONE. So the same
    call re-enters the cache once and recovers immediately.
    """
    poisoned = tmp_path / "openrouter.listing.json"
    poisoned.write_text(
        json.dumps({"fetched_at": time.time(), "payload": {"models": {"not": "a list"}}}),
        encoding="utf-8",
    )
    body = {"data": [{"id": "vendor/model", "context_length": 1_000}]}
    client = _StubClient([_Response(200, body)])

    models, first_status = available_models(
        "openrouter", api_key="k", client=client, cache_dir=tmp_path
    )

    # The FIRST call recovers: the unusable document is dropped and refetched in
    # one pass, because "the next call will fix it" is an empty model list for
    # every provider whose registry has no static rows.
    assert first_status == "ok"
    assert len(client.calls) == 1
    assert "vendor/model" in {row.id for row in models}


def test_a_cached_document_from_an_older_capture_is_refetched_not_served(tmp_path) -> None:
    """The upgrade that fixed the numbers must not be invisible for a day.

    Version 1 of the Anthropic transport wrote every window as zero because it did
    not read ``max_input_tokens``. That document is perfectly well SHAPED, so
    without the capture stamp it is served as a fresh cache hit for the rest of its
    24h TTL: the install that reported ``1.8%/200k`` would have gone on reporting it
    after the fix shipped, which is indistinguishable from the fix not working.
    """
    stale = tmp_path / "anthropic.listing.json"
    stale.write_text(
        json.dumps(
            {
                "fetched_at": time.time(),
                "payload": {"models": [{"id": "claude-opus-5", "name": "Claude Opus 5"}]},
            }
        ),
        encoding="utf-8",
    )
    client = _StubClient([_Response(200, _ANTHROPIC_BODY)])

    models, first_status = available_models(
        "anthropic", api_key="sk-ant", client=client, cache_dir=tmp_path
    )

    # One pass: the stale document is dropped AND replaced, because a provider
    # with no static rows would otherwise be left with an empty catalogue until
    # something else happened to ask again.
    assert first_status == "ok"
    assert len(client.calls) == 1
    by_id = {row.id: row for row in models}
    assert by_id["claude-opus-5"].context_window == 1_000_000
    assert json.loads(stale.read_text())["payload"]["capture"] == discovery.listing_capture_version(
        "anthropic"
    )


def test_only_the_transport_that_changed_invalidates_its_cache(tmp_path) -> None:
    """A capture bump is per TRANSPORT, not global.

    A single global number invalidated every provider's cache on upgrade, and for
    an aggregator — whose registry has no static rows to fall back on — the
    replacement answer was an empty model list. Each stamp moves only when that
    transport's own reader starts needing something its writer did not record:
    Anthropic's at the capability read (2), the two aggregators' again at the
    stated-zero ``free`` read (3), which no other transport can express because
    no other listing in the tree quotes a price, and once more at the modality
    gate on that flag (4) — ``free`` is stored COMPUTED, so a version-3 document
    carries the ungated ``true`` for the per-song-billed rows and the reader has
    no modality left to re-judge it with. And once more (5) at the
    reasoning-effort ladder, a FIELD the version-4 writer never recorded, which
    only the two aggregators' wire carries at all. And once more (6) at the
    ``routed`` meta-route flag, stored COMPUTED like ``free``: a version-5
    document carries ``routed: false`` for the routers, so without the bump
    ``radient/auto`` keeps rendering the word ``free`` until its TTL rolls.
    And once more (7) at the audio-input modality read, a FIELD the version-6
    writer never recorded, and one no other transport's reader starts reading,
    so only these two pay the refetch.
    """
    assert discovery.listing_capture_version("anthropic") == 2
    assert discovery.listing_capture_version("openrouter") == 7
    assert discovery.listing_capture_version("radient") == 7
    assert discovery.listing_capture_version("radient-key") == 7
    # A generic local listing's capture stamp remains unchanged; endpoint
    # identity is carried by its cache key independently of payload version.
    assert discovery.listing_capture_version("vllm") == discovery.LISTING_CAPTURE_DEFAULT

    from local_operator.providers.local import endpoint_cache_key, resolve_base_url

    cached = tmp_path / f"{endpoint_cache_key('vllm', resolve_base_url('vllm'))}.json"
    cached.write_text(
        json.dumps(
            {
                "fetched_at": time.time(),
                "payload": {
                    "capture": discovery.LISTING_CAPTURE_DEFAULT,
                    "models": [{"id": "qwen3:8b", "context_window": 1_000}],
                },
            }
        ),
        encoding="utf-8",
    )
    client = _StubClient([])

    models, status = available_models("vllm", api_key=None, client=client, cache_dir=tmp_path)
    # Served from the cache, no fetch, rows intact — the upgrade did not touch it.
    assert status == "cached"
    assert not client.calls
    assert "qwen3:8b" in {row.id for row in models}


def test_an_unstamped_document_is_the_original_shape_not_a_stale_one(tmp_path) -> None:
    """Pre-upgrade caches carry no `capture` key at all.

    Reading that absence as version 0 rejected every document written before the
    stamp existed — for every transport, including the aggregators the
    per-transport map exists to spare, whose registry has no static rows to answer
    with. Measured before the fix: `static` with 0 models on any failed fetch.
    """
    # vLLM's basic listing stamp is still version 1; an unstamped document
    # remains readable inside the current endpoint's scope.
    from local_operator.providers.local import endpoint_cache_key, resolve_base_url

    cached = tmp_path / f"{endpoint_cache_key('vllm', resolve_base_url('vllm'))}.json"
    cached.write_text(
        json.dumps(
            {
                "fetched_at": time.time(),
                # Exactly what the pre-stamp writer produced: no `capture`.
                "payload": {"models": [{"id": "qwen3:8b", "context_window": 1_000}]},
            }
        ),
        encoding="utf-8",
    )
    client = _StubClient([])

    models, status = available_models("vllm", api_key=None, client=client, cache_dir=tmp_path)

    assert status == "cached"
    assert not client.calls
    assert "qwen3:8b" in {row.id for row in models}


# -- credential-change invalidation (ported from bbqben's #535) ---------------

#: The listing as it stood the day before ``claude-fable-5-1`` shipped, and as it
#: answers after. A cache written from the first is served until its TTL lapses;
#: what a re-auth adds is a way to drop it that no TTL provides.
_FABLE_BEFORE = {
    "data": [
        {
            "id": "claude-opus-5",
            "display_name": "Claude Opus 5",
            "created_at": "2026-06-01T00:00:00Z",
            "type": "model",
            "max_input_tokens": 1_000_000,
            "max_tokens": 128_000,
        }
    ],
    "has_more": False,
}
_FABLE_AFTER = {
    "data": [
        {
            "id": "claude-fable-5-1",
            "display_name": "Claude Fable 5.1",
            "created_at": "2026-09-01T00:00:00Z",
            "type": "model",
            "max_input_tokens": 1_000_000,
            "max_tokens": 128_000,
        },
        *_FABLE_BEFORE["data"],
    ],
    "has_more": False,
}


def test_a_dropped_listing_is_refetched_on_the_next_call(tmp_path) -> None:
    """End to end against the cache layer: a fresh document is served with NO
    request however often the picker opens inside its TTL; invalidation is
    what makes the next call list live again."""
    client = _StubClient([_Response(200, _FABLE_BEFORE), _Response(200, _FABLE_AFTER)])

    first, first_status = available_models(
        "anthropic", api_key="sk-ant", client=client, cache_dir=tmp_path
    )
    assert first_status == "ok"
    assert "claude-fable-5-1" not in {row.id for row in first}, "premise: not released yet"

    stale, stale_status = available_models(
        "anthropic", api_key="sk-ant", client=client, cache_dir=tmp_path
    )
    assert stale_status == "cached"
    assert len(client.calls) == 1, "a fresh cache issues no request at all"

    dropped = discovery.invalidate_listing("anthropic", cache_dir=tmp_path)
    assert dropped == 1

    fresh, fresh_status = available_models(
        "anthropic", api_key="sk-ant", client=client, cache_dir=tmp_path
    )
    assert fresh_status == "ok"
    assert len(client.calls) == 2
    assert "claude-fable-5-1" in {row.id for row in fresh}


def test_invalidation_follows_the_credential_identity_not_the_provider_id(tmp_path) -> None:
    """``openai-device`` is a login flavour of ``openai`` and they share ONE
    document (``_static_rows`` and ``_cache_key`` both follow
    ``store_credentials_as``). Invalidating under the literal id would leave the
    document the next listing actually reads in place -- the exact half-fix that
    makes a re-auth look like it did nothing."""
    (tmp_path / "openai.listing.json").write_text("{}", encoding="utf-8")

    assert discovery.invalidate_listing("openai-device", cache_dir=tmp_path) == 1
    assert list(tmp_path.glob("*.json")) == []


def test_invalidating_an_unknown_provider_does_not_raise(tmp_path) -> None:
    """A login path calls this; an unknown id must cost nothing, not an exception."""
    assert discovery.invalidate_listing("not-a-provider", cache_dir=tmp_path) == 0


# ---------------------------------------------------------------------------
# The listing's reasoning-effort ladder
# ---------------------------------------------------------------------------


def _effort_entry(**reasoning: object) -> dict[str, Any]:
    """One OpenAI-compatible listing entry carrying a ``reasoning`` object."""
    return {"id": "vendor/m", "reasoning": dict(reasoning)}


@pytest.mark.parametrize(
    ("supported", "expected"),
    [
        # The wire's own order is DESCENDING on every row measured, and the
        # contract downstream is ascending: `next_effort` indexes the ladder and
        # the loop's retreat walks it downward.
        (["high", "medium", "low"], ("low", "medium", "high")),
        # Sorted, not reversed — a reverse is a bet on the wire's ordering.
        (["medium", "max", "low"], ("low", "medium", "max")),
        # A word this build cannot RANK is dropped rather than carried: the
        # nearest-rung clamp indexes EFFORT_ORDER for every rung, and an unknown
        # one used to raise on the failover hop meant to rescue a turn.
        (["high", "turbo", "low"], ("low", "high")),
        # Case is the listing's, meaning is ours.
        (["HIGH", "Low"], ("low", "high")),
        # Entirely unrankable is UNSTATED, not a denial: `()` would strip the
        # table's answer, and the table is better than nothing.
        (["turbo", "warp"], None),
        ([], None),
        # A `reasoning` object that answers a different question is silence.
        (None, None),
    ],
)
def test_a_stated_ladder_is_normalised_at_ingest(supported, expected) -> None:
    """Normalisation happens ONCE, in the parser, so the picker, the merge and
    the spec builder cannot each normalise differently — and so a cache
    round-trip is an identity rather than a re-sort."""
    entry = _effort_entry() if supported is None else _effort_entry(supported_efforts=supported)
    row = discovery._row_from_openai_entry(entry)

    assert row is not None
    assert row.reasoning_efforts == expected


def test_a_reasoning_object_without_a_ladder_is_not_a_denial() -> None:
    """The one place this departs from the `supports_images` analogy, and it is
    deliberate. A stated `false` answers the yes/no question it was asked;
    `{"mandatory": false}` answers a DIFFERENT question and omits ours. Reading
    that omission as a denial would strip the o-series ladder — ten rows — on
    the strength of a key that was never about efforts."""
    row = discovery._row_from_openai_entry(_effort_entry(mandatory=False, default_enabled=True))

    assert row is not None
    assert row.reasoning_efforts is None, "silence must defer to the table, not deny"
    assert row.reasoning_default_effort is None


def test_a_default_off_its_own_ladder_is_dropped() -> None:
    """A default the ladder does not contain can be neither selected by
    `/effort` nor reached by `shift+tab`, so seeding it would strand the status
    band on a level the cycle can never return to. No row on the wire violates
    this today; the guard is for the day one does — including the day the rung
    is real but was dropped above as unrankable."""
    on_ladder = discovery._row_from_openai_entry(
        _effort_entry(supported_efforts=["high", "low"], default_effort="high")
    )
    off_ladder = discovery._row_from_openai_entry(
        _effort_entry(supported_efforts=["high", "low"], default_effort="medium")
    )
    dropped_rung = discovery._row_from_openai_entry(
        _effort_entry(supported_efforts=["high", "turbo"], default_effort="turbo")
    )

    assert on_ladder is not None and on_ladder.reasoning_default_effort == "high"
    assert off_ladder is not None and off_ladder.reasoning_default_effort is None
    assert dropped_rung is not None and dropped_rung.reasoning_default_effort is None


def test_the_merge_does_not_drop_the_ladder() -> None:
    """`_merge_one` CONSTRUCTS a fresh row, so a field it forgets to carry
    silently defaults — the exact class of bug this module's comments keep
    recording. The registry has no ladder of its own to merge against, so the
    live answer must simply survive."""
    static = {"vendor/m": _info("vendor/m")}
    live = [
        DiscoveredModel(
            id="vendor/m",
            reasoning_efforts=("low", "medium"),
            reasoning_default_effort="medium",
        )
    ]
    merged = merge_models(static, live)

    assert merged[0].reasoning_efforts == ("low", "medium")
    assert merged[0].reasoning_default_effort == "medium"


def test_a_registry_only_row_states_no_ladder() -> None:
    """Nothing in the shipped registry can state one, so the row stays silent
    and the spec builder falls back to the hand-transcribed table."""
    merged = merge_models({"m": _info("m")}, None)

    assert merged[0].reasoning_efforts is None


def test_a_cache_round_trip_keeps_an_unstated_ladder_unstated(tmp_path) -> None:
    """A stored `null` must read back as `None`, never as `()`. `()` would be a
    denial the wire never issued, and it would strip the table's answer — the
    same trap `supports_images` documents, in a field where the cost is a model
    resolving differently from disk than it did live."""
    body = {
        "data": [
            {
                "id": "vendor/stated",
                "reasoning": {
                    "supported_efforts": ["high", "medium", "low"],
                    "default_effort": "medium",
                },
            },
            {"id": "vendor/silent"},
        ]
    }
    client = _StubClient([_Response(200, body)])

    live, live_status = available_models(
        "openrouter", api_key="k", client=client, cache_dir=tmp_path
    )
    cached, cached_status = available_models(
        "openrouter", api_key="k", client=client, cache_dir=tmp_path
    )

    assert (live_status, cached_status) == ("ok", "cached")
    assert len(client.calls) == 1
    stored = json.loads((tmp_path / "openrouter.listing.json").read_text())
    by_stored = {row["id"]: row for row in stored["payload"]["models"]}
    assert by_stored["vendor/silent"]["reasoning_efforts"] is None
    assert by_stored["vendor/stated"]["reasoning_efforts"] == ["low", "medium", "high"]

    for rows in (live, cached):
        by_id = {row.id: row for row in rows}
        assert by_id["vendor/silent"].reasoning_efforts is None
        assert by_id["vendor/stated"].reasoning_efforts == ("low", "medium", "high")
        assert by_id["vendor/stated"].reasoning_default_effort == "medium"


def test_a_stale_document_degrades_to_the_table_rather_than_lying(tmp_path) -> None:
    """What the version bump buys, from the other side. A version-4 document has
    a perfectly valid shape in which every ladder is absent, and absent is
    "unstated" — so the fix would be INVISIBLE for up to a day rather than
    wrong. That invisibility is exactly what the stamp exists to prevent, which
    is why the bump is required rather than optional."""
    cached = tmp_path / "openrouter.listing.json"
    cached.write_text(
        json.dumps(
            {
                "fetched_at": time.time(),
                "payload": {"capture": 4, "models": [{"id": "vendor/m"}]},
            }
        )
    )
    body = {
        "data": [
            {"id": "vendor/m", "reasoning": {"supported_efforts": ["high", "low"]}},
        ]
    }
    client = _StubClient([_Response(200, body)])

    rows, status = available_models("openrouter", api_key="k", client=client, cache_dir=tmp_path)

    # The stale-stamped document is rejected and refetched rather than served.
    assert status == "ok"
    assert len(client.calls) == 1
    assert rows[0].reasoning_efforts == ("low", "high")


# -- implausible advertised output caps ---------------------------------------


def test_merge_reduces_an_output_cap_that_is_nine_tenths_of_the_window() -> None:
    """The muse-spark shape, verbatim from OpenRouter's listing.

    ``context_length: 1048576`` beside ``max_completion_tokens: 943718`` reserves
    90% of the window for output, leaving ~104k of prompt on a 1M model. A real
    session 400'd at ~113k of input. ~80 rows in the live catalogue carry this
    exact 0.9 ratio, so it is a gateway formula rather than a stated limit.
    """
    merged = merge_models(
        {},
        [DiscoveredModel(id="meta/muse-spark-1.3", context_window=1_048_576, max_tokens=943_718)],
    )

    assert merged[0].max_tokens == 524_288
    # The property that actually matters: prompt room is now half the window
    # rather than a tenth of it.
    assert merged[0].context_window - merged[0].max_tokens >= 500_000


def test_merge_leaves_a_legitimately_large_output_cap_alone() -> None:
    """A model genuinely serving 64k of output on a 200k window is 0.32 and must
    pass through untouched — the guard targets the window-fraction formula, not
    large caps as such."""
    merged = merge_models({}, [DiscoveredModel(id="m", context_window=200_000, max_tokens=64_000)])

    assert merged[0].max_tokens == 64_000


def test_merge_leaves_the_mistral_four_fifths_cluster_alone() -> None:
    """``mistralai/mistral-large`` is 128000/102400 — exactly 0.8, a dense and
    plainly deliberate cluster in the live catalogue that sits below the line."""
    merged = merge_models({}, [DiscoveredModel(id="m", context_window=128_000, max_tokens=102_400)])

    assert merged[0].max_tokens == 102_400


def test_merge_reduces_an_implausible_cap_even_beside_a_registry_row() -> None:
    """The guard runs on BOTH merge branches. A live-only row takes the early
    return, so a rule applied only to the reconciled branch would miss exactly
    the unshipped models this module exists to surface — and vice versa."""
    static = {"m": _info("m", context_window=500_000, max_tokens=8_192)}
    merged = merge_models(
        {**static}, [DiscoveredModel(id="m", context_window=500_000, max_tokens=450_000)]
    )

    assert merged[0].max_tokens == 250_000


def test_merge_keeps_a_static_output_cap_that_exceeds_the_ratio() -> None:
    """The ratio judges LISTINGS, never the bundled registry. 52 shipped rows
    exceed it legitimately — ``gpt-4o`` is 128000/128000 — because a
    hand-transcribed entry states the model's documented maximum. Reducing those
    would shrink specs that work correctly today."""
    static = {"m": _info("m", context_window=128_000, max_tokens=128_000)}
    merged = merge_models(static, None)

    assert merged[0].max_tokens == 128_000


def test_cached_available_models_reads_valid_disk_cache(tmp_path) -> None:
    """cached_available_models loads on-disk listing with no network requests."""
    cached = tmp_path / "openrouter.listing.json"
    cached.write_text(
        json.dumps(
            {
                "fetched_at": time.time(),
                "payload": {
                    "capture": discovery.listing_capture_version("openrouter"),
                    "models": [
                        {
                            "id": "meta/llama-3.3-70b",
                            "name": "Meta Llama 3.3 70B",
                            "context_window": 131072,
                            "input_price": 0.12,
                            "output_price": 0.30,
                            "free": False,
                        }
                    ],
                },
            }
        )
    )

    models, status = discovery.cached_available_models("openrouter", cache_dir=tmp_path)
    assert status == "cached"
    assert len(models) == 1
    assert models[0].id == "meta/llama-3.3-70b"
    assert models[0].context_window == 131072


def test_cached_available_models_falls_back_to_static_on_cache_miss(tmp_path) -> None:
    """cached_available_models returns static registry models when no cache exists."""
    models, status = discovery.cached_available_models("anthropic", cache_dir=tmp_path)
    assert status == "static"
    # Bundled static models are returned
    assert any(m.id == "claude-opus-5" for m in models)

    # Aggregators with no static models return an empty list
    agg_models, agg_status = discovery.cached_available_models("openrouter", cache_dir=tmp_path)
    assert agg_status == "static"
    assert agg_models == []


def test_a_router_listing_row_is_not_where_cache_support_comes_from() -> None:
    """The router's cache support cannot arrive through the listing merge, and does not.

    Review finding R1-1. The first version of this test asserted the merge restores
    the flag, which is a contract the shipped merge does not provide for this row:
    `_merge_one` ORs a listing row against a static registry row, and
    `discovery._static_rows("radient")` is empty — this provider bundles no rows —
    so the merge runs with `info=None` and `bool(row or None)` stays False.

    That is inert rather than broken, and the boundary is worth pinning in BOTH
    directions: the flag the request builder reads comes from the registry row via
    `configure.resolve_model_info` / `build_model_spec` (covered by
    `test_registry.py::test_aggregator_router_rows_advertise_prompt_caching`), and
    nothing reads this field on this row. If a future change starts reading it, the
    router route silently loses its cache key again — the defect the registry change
    fixed — so it should fail here first.
    """
    assert discovery._static_rows("radient") == {}, (
        "this test's premise is that this provider contributes no static rows to the "
        "merge; if that changed, re-derive the test rather than editing the assertion"
    )

    live = [DiscoveredModel(id="auto", supports_prompt_cache=False, cache_read_price=0.0)]
    merged = merge_models(discovery._static_rows("radient"), live)

    assert merged[0].supports_prompt_cache is False


def test_offered_model_ids_is_the_catalogues_answer_or_no_answer(tmp_path, monkeypatch) -> None:
    """The set a caller may REFUSE a pair on, and the providers with no set at all.

    ``None`` is the load-bearing half. Two provider shapes cannot be enumerated
    without the network — an aggregator with no cached document, and a local
    endpoint whose ids live behind a configured server — and a caller that read
    "not in the set" as "does not exist" would refuse exactly the picks the
    model picker had just offered it. So the contract is: a set when the
    catalogue is knowable offline, ``None`` when it is not, and a caller accepts
    the pair in the second case.

    The scope sweep is pinned here too, on a document a real fetch WROTE rather
    than on a hand-built one: an account-scoped catalogue is keyed per account,
    so a set built only from the plain reader would refuse every id the
    ChatGPT-login catalogue had just offered. The payload below is what the
    transport really stores; only its KEY is relocated to the account-scoped
    name ``invalidate_documents`` documents (``openai.oauth.<hash>.listing``),
    and the unscoped document is dropped so nothing else can answer for it.
    """
    monkeypatch.setattr(discovery, "default_cache_dir", lambda: tmp_path)

    # A fixed provider's catalogue IS the registry until a listing says more.
    shipped = discovery.offered_model_ids("anthropic")
    assert shipped is not None and "claude-opus-5" in shipped
    assert "claude-opus-9" not in shipped

    # Nothing to enumerate offline: an aggregator on a cold cache, a local
    # endpoint, and an id the registry does not know at all.
    assert discovery.offered_model_ids("openrouter") is None
    assert discovery.offered_model_ids("ollama") is None
    assert discovery.offered_model_ids("not-a-provider") is None

    client = _StubClient([_Response(200, {"data": [{"id": "gpt-6-account-only"}]})])
    available_models("openai", api_key="sk-api", client=client, cache_dir=tmp_path)
    unscoped = tmp_path / "openai.listing.json"
    assert unscoped.exists(), "the fixture depends on a real listing document being written"
    (tmp_path / "openai.oauth.deadbeef.listing.json").write_text(unscoped.read_text())
    unscoped.unlink()

    served = discovery.offered_model_ids("openai")
    assert served is not None
    assert "gpt-6-account-only" in served, "an account-scoped document was not swept"
    assert set(static_models("openai")) <= served, "static rows must survive a listing's answer"


def test_explicit_refresh_replaces_a_failed_or_stale_listing(tmp_path) -> None:
    """A new provider model appears on explicit refresh, not a later restart.

    This covers both cache boundaries that hid the reported release: a failed
    read arms backoff, which invalidation must clear, and a subsequently stale
    document must be replaced rather than merged with or served beside the new
    inventory. It also verifies that a cached API-key document cannot authorize
    an OAuth account's read.
    """
    calls = 0

    def transport(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls == 1:
            return httpx.Response(503, request=request)
        return httpx.Response(
            200,
            request=request,
            json={"data": [{"id": "gpt-6.1-sol", "context_window": 1_050_000}]},
        )

    client = _StubClient([])
    client.get = lambda url, **kwargs: transport(  # type: ignore[method-assign]
        httpx.Request("GET", url, params=kwargs.get("params"), headers=kwargs.get("headers"))
    )
    first, first_status = available_models(
        "openai", api_key="synthetic-token", client=client, cache_dir=tmp_path, ttl_s=0
    )
    assert first_status == "static"
    assert "gpt-6.1-sol" not in {row.id for row in first}
    discovery.invalidate_listing("openai", cache_dir=tmp_path)

    second, second_status = available_models(
        "openai", api_key="synthetic-token", client=client, cache_dir=tmp_path, ttl_s=0
    )
    assert calls == 2
    assert second_status == "ok"
    assert "gpt-6.1-sol" in {row.id for row in second}

    third, third_status = available_models(
        "openai", api_key="synthetic-token", client=client, cache_dir=tmp_path, ttl_s=0
    )
    assert calls == 3
    assert third_status == "ok"
    assert {row.id for row in third} == {row.id for row in second}

    # The same cache directory cannot silently substitute another credential's
    # document when the account-scoped subscription lookup is requested.
    subscription, subscription_status = available_models(
        "openai",
        api_key="synthetic-token",
        is_oauth=True,
        account_id="acct-42",
        client=_StubClient([]),
        cache_dir=tmp_path,
        ttl_s=0,
    )
    assert subscription_status == "static"
    assert "gpt-6.1-sol" not in {row.id for row in subscription}


def test_a_registry_schedule_survives_the_merge_and_is_never_invented() -> None:
    """The time-of-use schedule rides from the registry row to the picker's row.

    For DeepSeek this hop is the ONLY one the user's `/model` frame takes (the
    app paints `initial_catalogue`, which for a direct provider is
    `merge_models` over the bundled rows), so a schedule that stopped at
    `ModelInfo` would never reach the price column it exists for.

    A listing cannot state a schedule -- no provider publishes its peak/off-peak
    structure as a per-model field -- so a live-only id must come out with none
    rather than inheriting one from the id's neighbourhood.
    """
    static = static_models("deepseek")
    from_static = {row.id: row for row in merge_models(static, None)}
    assert from_static["deepseek-flash"].time_of_use == "deepseek-tou"
    assert from_static["deepseek-v4-pro"].time_of_use == "deepseek-tou"
    assert from_static["deepseek-chat"].time_of_use is None

    merged = {
        row.id: row
        for row in merge_models(
            static,
            [DiscoveredModel(id="deepseek-flash"), DiscoveredModel(id="deepseek-brand-new")],
        )
    }
    assert merged["deepseek-flash"].time_of_use == "deepseek-tou"
    assert merged["deepseek-brand-new"].time_of_use is None


def test_a_live_priced_deepseek_listing_keeps_its_schedule() -> None:
    """Pins TODAY's behaviour so the day it stops being right is a red test.

    `time_of_use` describes the PUBLISHED PEAK TABLE the registry prices came
    from. If DeepSeek ever starts quoting prices in `/models`, the merge lets
    that live price beat the bundled one, and the live number's relationship to
    the published table — peak? off-peak? something else? — is unknown, so
    pairing it with the schedule could double-discount or no-discount it. That
    branch is not worth building speculatively; this test is the alarm instead.
    """
    static = static_models("deepseek")
    live = DiscoveredModel(
        id="deepseek-flash",
        input_price=0.11,
        output_price=0.44,
        authoritative_fields=("input_price", "output_price"),
    )
    row = next(r for r in merge_models(static, [live]) if r.id == "deepseek-flash")
    assert row.input_price == 0.11, "the live price did not win — assumption changed"
    assert row.time_of_use == "deepseek-tou", (
        "a live-priced listing lost (or gained) a schedule: decide which price table "
        "`time_of_use` now describes before relaxing this"
    )


# -- Kimi's coding-plan wire: native capability keys ---------------------------

#: One verbatim-trimmed row off ``GET https://api.kimi.com/coding/v1/models``
#: (read 2026-10-24): the capability statements are Kimi's own, not
#: OpenRouter's, which is why every field below used to read as unstated.
_KIMI_ENTRY: dict[str, Any] = {
    "id": "k3.1-pro",
    "display_name": "K3.1 Pro",
    "type": "model",
    "context_length": 1_048_576,
    "supports_reasoning": True,
    "supports_image_in": True,
    "supports_video_in": True,
    "supports_dynamic_tools": True,
    "supports_thinking_type": "only",
    "think_efforts": {
        "support": True,
        "valid_efforts": ["low", "high", "max"],
        "default_effort": "high",
    },
    # The row's second statement of the same ladder, with its default nested
    # under ``effort`` rather than beside it. ``_row_from_openai_entry`` reads
    # a TOP-LEVEL ``reasoning.default_effort`` (the aggregator shape), so the
    # test below pins that this nested one is still not carried.
    "reasoning": {
        "type": "only",
        "effort": {"valid": ["low", "high", "max"], "default": "high"},
    },
    "modalities": {"input": ["text", "image", "video"], "output": ["text"]},
}


def test_the_kimi_listing_states_effort_and_image_capabilities_natively() -> None:
    """``k3.1-pro`` is a DYNAMIC row — no registry twin — so the listing is the
    only source for its ladder and its image support. Measured before this read:
    ``build_model_spec("kimi", "k3.1-pro")`` gave ``efforts=()`` and
    ``supports_images=False``, which hid the effort control and made the harness
    announce that the model would not accept images while the provider answered
    an image turn with HTTP 200.
    """
    row = discovery._row_from_openai_entry(_KIMI_ENTRY, "kimi")

    assert row is not None
    assert row.supports_images is True
    assert row.reasoning is True
    assert row.reasoning_efforts == ("low", "high", "max")
    # The listing states ``default_effort: "high"`` in TWO places
    # (``think_efforts`` and ``reasoning.effort.default``) and carrying either
    # would be a guess: the vendor doc says ``max``, and repeated measurements
    # of omission were inconsistent (one sample at the bottom of the ladder,
    # one between the rungs, one near ``max``), so neither is asserted here.
    assert row.reasoning_default_effort is None


def test_kimi_silence_is_unstated_not_a_denial() -> None:
    """Three-state discipline: a row that states none of the three keeps ``None``
    for each, which is what lets ``model.effort``'s table answer and lets the
    registry's own image row stand."""
    row = discovery._row_from_openai_entry({"id": "k3.1-pro"}, "kimi")

    assert row is not None
    assert row.supports_images is None
    assert row.reasoning is None
    assert row.reasoning_efforts is None
    assert row.reasoning_default_effort is None


def test_a_stated_kimi_image_denial_survives() -> None:
    """A stated ``false`` is the provider answering the question, so the merge
    may not overrule it with the registry's ``True``."""
    entry = {**_KIMI_ENTRY, "supports_image_in": False, "supports_reasoning": False}

    row = discovery._row_from_openai_entry(entry, "kimi")

    assert row is not None
    assert row.supports_images is False
    assert row.reasoning is False


def test_kimi_native_keys_are_ignored_on_another_providers_wire() -> None:
    """The reads are provider-gated on purpose: no other wire in the tree spells
    capabilities this way, and a future wire that happens to use one of these
    names need not mean the same thing. Same bytes, different provider: the
    fields stay unstated and the entry keeps the OpenRouter answer."""
    row = discovery._row_from_openai_entry(_KIMI_ENTRY, "openrouter")

    assert row is not None
    assert row.supports_images is None
    assert row.reasoning is None
    assert row.reasoning_efforts is None


def test_a_cached_kimi_document_from_before_the_native_read_is_refetched(tmp_path) -> None:
    """The upgrade must not be invisible for a day.

    Version 1 of the Kimi transport wrote rows whose ``supports_images``,
    ``reasoning`` and ``reasoning_efforts`` were all ``None`` — a perfectly
    well-shaped document that says "the listing stated nothing". Served as a
    fresh cache hit for the rest of its 24h TTL, the fix would ship and change
    nothing: no effort segment, images still stripped, on every install that
    already had a listing.
    """
    stale = tmp_path / "kimi.oauth.listing.json"
    stale.write_text(
        json.dumps(
            {
                "fetched_at": time.time(),
                "payload": {"models": [{"id": "k3", "name": "Kimi K3"}]},
            }
        ),
        encoding="utf-8",
    )
    client = _StubClient([_Response(200, {"data": [_KIMI_ENTRY]})])

    models, first_status = available_models(
        "kimi",
        api_key="oauth-access-token",
        is_oauth=True,
        base_url="https://api.kimi.com/coding/v1",
        client=client,
        cache_dir=tmp_path,
    )

    # One pass: the stale document is dropped AND replaced.
    assert first_status == "ok"
    assert len(client.calls) == 1
    by_id = {row.id: row for row in models}
    assert by_id["k3.1-pro"].reasoning_efforts == ("low", "high", "max")
    assert json.loads(stale.read_text())["payload"]["capture"] == 2


# --- Radient relays OpenRouter's ids but strips the ``reasoning`` object --------

_OR_LADDER_BODY = {
    "data": [
        {
            "id": "deepseek/deepseek-v4.1-flash",
            "reasoning": {"supported_efforts": ["none", "low", "high", "max"]},
        },
        {
            "id": "deepseek/deepseek-v4-flash",
            "reasoning": {
                "supported_efforts": ["none", "high", "xhigh"],
                "default_effort": "high",
            },
        },
        {"id": "meta/stated-by-both", "reasoning": {"supported_efforts": ["low", "high"]}},
        {"id": "plain/no-reasoning"},
    ]
}

_RADIENT_SILENT_BODY = {
    "data": [
        {"id": "deepseek/deepseek-v4.1-flash"},
        {"id": "deepseek/deepseek-v4-flash"},
        {"id": "meta/stated-by-both", "reasoning": {"supported_efforts": ["medium", "high"]}},
        {"id": "plain/no-reasoning"},
        {"id": "only/on-radient"},
        {"id": "auto"},
    ]
}


def _seed_openrouter(tmp_path) -> None:
    available_models(
        "openrouter",
        api_key=None,
        client=_StubClient([_Response(200, _OR_LADDER_BODY)]),
        cache_dir=tmp_path,
    )


def _radient_rows(tmp_path, provider: str = "radient", body=_RADIENT_SILENT_BODY):
    client = _StubClient([_Response(200, body)])
    rows, status = available_models(provider, api_key="k", client=client, cache_dir=tmp_path)
    assert status == "ok"
    assert len(client.calls) == 1, "borrowing must not issue a second request on an injected client"
    return {row.id: row for row in rows}


@pytest.mark.parametrize("provider", ["radient", "radient-key"])
def test_a_silent_radient_row_borrows_the_ladder_of_the_same_openrouter_id(
    tmp_path, provider
) -> None:
    """The reported gap: ``radient/deepseek/deepseek-v4.1-flash`` booted with no
    ladder because Radient's listing never carries OpenRouter's ``reasoning``
    object, while Radient accepts every rung OpenRouter states."""
    _seed_openrouter(tmp_path)

    by_id = _radient_rows(tmp_path, provider)

    assert by_id["deepseek/deepseek-v4.1-flash"].reasoning_efforts == (
        "none",
        "low",
        "high",
        "max",
    )
    # Exact id, not family: the sibling has its own ladder.
    assert by_id["deepseek/deepseek-v4-flash"].reasoning_efforts == ("none", "high", "xhigh")


def test_only_the_ladder_is_borrowed_never_the_default(tmp_path) -> None:
    """A listing default seeded on the wire switched reasoning ON for models that
    run without it when the key is omitted (measured on OpenRouter), so nothing
    but the rungs crosses over."""
    _seed_openrouter(tmp_path)

    row = _radient_rows(tmp_path)["deepseek/deepseek-v4-flash"]

    assert row.reasoning_efforts == ("none", "high", "xhigh")
    assert row.reasoning_default_effort is None


def test_a_ladder_radient_states_itself_wins_over_the_borrowed_one(tmp_path) -> None:
    _seed_openrouter(tmp_path)

    by_id = _radient_rows(tmp_path)

    assert by_id["meta/stated-by-both"].reasoning_efforts == ("medium", "high")


def test_a_model_openrouter_does_not_list_with_a_ladder_stays_unstated(tmp_path) -> None:
    _seed_openrouter(tmp_path)

    by_id = _radient_rows(tmp_path)

    # Absent from OpenRouter, present without a ladder, and the router: all
    # stay "the listing said nothing", which defers to the hand-written table.
    assert by_id["only/on-radient"].reasoning_efforts is None
    assert by_id["plain/no-reasoning"].reasoning_efforts is None
    assert by_id["auto"].reasoning_efforts is None


def test_a_cold_openrouter_cache_leaves_radient_rows_untouched_without_a_request(
    tmp_path,
) -> None:
    by_id = _radient_rows(tmp_path)

    assert by_id["deepseek/deepseek-v4.1-flash"].reasoning_efforts is None


def test_the_borrowed_ladder_is_not_written_into_radients_cached_document(tmp_path) -> None:
    """Applied at read time: the stored Radient document stays a copy of what
    Radient said, and a refreshed OpenRouter listing is picked up without
    refetching Radient's."""
    _seed_openrouter(tmp_path)
    _radient_rows(tmp_path)

    stored = json.loads((tmp_path / "radient.listing.json").read_text())["payload"]["models"]

    by_id = {entry["id"]: entry for entry in stored}
    assert not by_id["deepseek/deepseek-v4.1-flash"].get("reasoning_efforts")
    assert not by_id["deepseek/deepseek-v4-flash"].get("reasoning_efforts")
    # What Radient itself stated is stored, as before.
    assert by_id["meta/stated-by-both"]["reasoning_efforts"] == ["medium", "high"]

    cached, status = available_models(
        "radient", api_key="k", client=_StubClient([]), cache_dir=tmp_path
    )
    assert status == "cached"
    assert {row.id: row.reasoning_efforts for row in cached}["deepseek/deepseek-v4.1-flash"] == (
        "none",
        "low",
        "high",
        "max",
    )


def test_borrowing_is_scoped_to_the_radient_providers(tmp_path) -> None:
    _seed_openrouter(tmp_path)
    rows = [discovery.DiscoveredModel(id="deepseek/deepseek-v4.1-flash", name="x")]

    for provider in ("deepseek", "openai", "ollama"):
        assert (
            discovery._borrow_relayed_efforts(
                provider, rows, cache_dir=tmp_path, client=_StubClient([])
            )
            == rows
        )


def test_a_broken_source_listing_never_fails_the_radient_listing(tmp_path, monkeypatch) -> None:
    def boom(*_a: object, **_k: object) -> object:
        raise RuntimeError("cache exploded")

    monkeypatch.setattr(discovery, "peek_listing", boom)

    by_id = _radient_rows(tmp_path)

    assert by_id["deepseek/deepseek-v4.1-flash"].reasoning_efforts is None


# --- The borrow never costs the Radient read (review round 1, MAJOR-1) --------


@pytest.fixture
def _no_relayed_warm_state():
    """The warm bookkeeping is process-wide: isolate it per test."""
    discovery._relayed_warm_last.clear()
    discovery._relayed_warm_threads.clear()
    yield
    for thread in list(discovery._relayed_warm_threads.values()):
        thread.join(timeout=5)
    discovery._relayed_warm_last.clear()
    discovery._relayed_warm_threads.clear()


def _silent_radient_rows() -> list[discovery.DiscoveredModel]:
    return [
        discovery.DiscoveredModel(id="deepseek/deepseek-v4.1-flash"),
        discovery.DiscoveredModel(id="auto"),
    ]


def _openrouter_rows() -> list[discovery.DiscoveredModel]:
    return [
        discovery.DiscoveredModel(
            id="deepseek/deepseek-v4.1-flash", reasoning_efforts=("none", "low", "high", "max")
        ),
        # A router id a listing might one day carry: it must never shadow the
        # route ladder `configure.ROUTER_EFFORT_LADDERS` owns.
        discovery.DiscoveredModel(id="auto", reasoning_efforts=("low", "high")),
    ]


def test_a_cold_source_never_blocks_or_degrades_the_radient_read(
    tmp_path, monkeypatch, _no_relayed_warm_state
) -> None:
    """The defect: a synchronous OpenRouter fetch blocked the Radient read for
    the whole fetch ceiling when that host hangs, outran the caller's timeout,
    reported the Radient result as degraded and put OpenRouter's own document
    into backoff. The borrow now peeks; the fetch is a background warm."""
    import threading

    from local_operator.model import catalogue

    release = threading.Event()
    started = threading.Event()

    def hung(*_a: object, **_k: object) -> object:
        started.set()
        release.wait(timeout=10)
        raise TimeoutError("openrouter.ai never answered")

    monkeypatch.setattr(discovery, "fetch_models", hung)
    rows = _silent_radient_rows()

    try:
        with catalogue.collect_unavailable() as unavailable:
            # Returning at all while the fetch is still parked on `release` is
            # the structural proof that the caller does not wait on it.
            out = discovery._borrow_relayed_efforts(
                "radient", rows, cache_dir=tmp_path, client=None
            )
        assert not release.is_set(), "premise: the fetch was still parked when the call returned"
        assert out == rows, "a cold source leaves the rows untouched"
        assert unavailable == [], "the warm must not mark the caller's resolution degraded"
        assert started.wait(timeout=5), "premise: the warm really started a fetch"
    finally:
        release.set()
    for thread in list(discovery._relayed_warm_threads.values()):
        thread.join(timeout=5)
    assert not (tmp_path / "openrouter.listing.json").exists()
    # And the failed warm leaves no failure backoff on OpenRouter's own document.
    assert str(tmp_path / "openrouter.listing.json") not in catalogue._last_failure


def test_the_warm_fills_the_source_for_the_next_read(
    tmp_path, monkeypatch, _no_relayed_warm_state
) -> None:
    calls: list[str] = []

    def fake_fetch(provider_id: str, **_k: object) -> list[discovery.DiscoveredModel]:
        calls.append(provider_id)
        return _openrouter_rows()

    monkeypatch.setattr(discovery, "fetch_models", fake_fetch)

    first = discovery._borrow_relayed_efforts(
        "radient", _silent_radient_rows(), cache_dir=tmp_path, client=None
    )
    for thread in list(discovery._relayed_warm_threads.values()):
        thread.join(timeout=5)
    second = discovery._borrow_relayed_efforts(
        "radient", _silent_radient_rows(), cache_dir=tmp_path, client=None
    )

    assert first[0].reasoning_efforts is None
    assert second[0].reasoning_efforts == ("none", "low", "high", "max")
    assert calls == ["openrouter"], "one source fetch, and none for Radient"
    # Second read was served from the stored document: no second warm.
    assert len(discovery._relayed_warm_threads) == 1


def test_a_failed_warm_is_not_retried_by_every_read(
    tmp_path, monkeypatch, _no_relayed_warm_state
) -> None:
    attempts = 0

    def failing(*_a: object, **_k: object) -> object:
        nonlocal attempts
        attempts += 1
        raise ConnectionError("blocked")

    monkeypatch.setattr(discovery, "fetch_models", failing)

    for _ in range(4):
        discovery._borrow_relayed_efforts(
            "radient", _silent_radient_rows(), cache_dir=tmp_path, client=None
        )
        for thread in list(discovery._relayed_warm_threads.values()):
            thread.join(timeout=5)

    assert attempts == 1


def test_an_injected_client_never_starts_a_source_request(
    tmp_path, monkeypatch, _no_relayed_warm_state
) -> None:
    monkeypatch.setattr(
        discovery,
        "fetch_models",
        lambda *_a, **_k: pytest.fail(
            "a caller-injected transport must not trigger a source fetch"
        ),
    )

    out = discovery._borrow_relayed_efforts(
        "radient", _silent_radient_rows(), cache_dir=tmp_path, client=_StubClient([])
    )

    assert out[0].reasoning_efforts is None
    assert discovery._relayed_warm_threads == {}


def test_an_expired_source_is_used_and_refreshed_in_the_background(
    tmp_path, monkeypatch, _no_relayed_warm_state
) -> None:
    from local_operator.model.catalogue import DEFAULT_TTL_S

    _seed_openrouter(tmp_path)
    path = tmp_path / "openrouter.listing.json"
    document = json.loads(path.read_text())
    document["fetched_at"] = time.time() - DEFAULT_TTL_S - 60
    path.write_text(json.dumps(document), encoding="utf-8")
    refreshed: list[str] = []
    monkeypatch.setattr(
        discovery,
        "fetch_models",
        lambda provider_id, **_k: refreshed.append(provider_id) or _openrouter_rows(),
    )

    out = discovery._borrow_relayed_efforts(
        "radient", _silent_radient_rows(), cache_dir=tmp_path, client=None
    )
    for thread in list(discovery._relayed_warm_threads.values()):
        thread.join(timeout=5)

    # The stale ladder is still better than none, and the refresh was asked for.
    assert out[0].reasoning_efforts == ("none", "low", "high", "max")
    assert refreshed == ["openrouter"]


def test_a_router_id_is_never_given_a_borrowed_ladder(tmp_path, _no_relayed_warm_state) -> None:
    available_models(
        "openrouter",
        api_key=None,
        client=_StubClient(
            [
                _Response(
                    200,
                    {
                        "data": [
                            {"id": "auto", "reasoning": {"supported_efforts": ["low", "high"]}},
                            {
                                "id": "deepseek/deepseek-v4.1-flash",
                                "reasoning": {"supported_efforts": ["none", "high"]},
                            },
                        ]
                    },
                )
            ]
        ),
        cache_dir=tmp_path,
    )

    out = discovery._borrow_relayed_efforts(
        "radient", _silent_radient_rows(), cache_dir=tmp_path, client=_StubClient([])
    )

    by_id = {row.id: row for row in out}
    assert by_id["auto"].reasoning_efforts is None
    assert by_id["deepseek/deepseek-v4.1-flash"].reasoning_efforts == ("none", "high")


def test_a_failed_warm_does_not_back_off_openrouters_own_readers(
    tmp_path, monkeypatch, _no_relayed_warm_state
) -> None:
    """Review round 2, MAJOR-1: the warm's failure used to stand as OpenRouter's
    60 s failure backoff, so a user who then opened OpenRouter was answered
    ``stale`` for a minute because a Radient read had asked for ladders."""
    up = False
    calls: list[str] = []

    def fetch(provider_id: str, **_k: object) -> list[discovery.DiscoveredModel] | None:
        calls.append(provider_id)
        return _openrouter_rows() if up else None

    monkeypatch.setattr(discovery, "fetch_models", fetch)

    discovery._borrow_relayed_efforts(
        "radient", _silent_radient_rows(), cache_dir=tmp_path, client=None
    )
    for thread in list(discovery._relayed_warm_threads.values()):
        thread.join(timeout=5)
    assert calls == ["openrouter"], "premise: the warm ran and failed"

    up = True
    rows, status = available_models("openrouter", api_key=None, cache_dir=tmp_path)

    assert calls == ["openrouter", "openrouter"], "OpenRouter's own read was not suppressed"
    assert status == "ok"
    assert rows


def test_a_row_that_states_its_own_ladder_survives_a_duplicate_silent_id(tmp_path) -> None:
    _seed_openrouter(tmp_path)
    rows = [
        discovery.DiscoveredModel(id="deepseek/deepseek-v4.1-flash"),
        discovery.DiscoveredModel(id="deepseek/deepseek-v4.1-flash", reasoning_efforts=("low",)),
    ]

    out = discovery._borrow_relayed_efforts(
        "radient", rows, cache_dir=tmp_path, client=_StubClient([])
    )

    assert [row.reasoning_efforts for row in out] == [("none", "low", "high", "max"), ("low",)]
