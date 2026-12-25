"""``providers.key_check``: one bounded request decides valid / invalid / unknown.

Driven through ``httpx.MockTransport`` so no test reaches a provider. The
classification table is the contract the desktop's key-save route acts on:
``False`` refuses the save, ``None`` saves unverified, ``True`` saves verified.
"""

from __future__ import annotations

import asyncio

import httpx
import pytest

from local_operator.providers import key_check
from local_operator.providers.registry import get_provider_definition

SECRET = "sk-key-check-secret-never-echoed"


def _run(provider: str, handler, **kwargs) -> tuple[key_check.KeyCheck, list[httpx.Request]]:
    seen: list[httpx.Request] = []

    def record(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return handler(request)

    async def go() -> key_check.KeyCheck:
        async with httpx.AsyncClient(transport=httpx.MockTransport(record)) as client:
            return await key_check.check_api_key(provider, SECRET, client=client, **kwargs)

    return asyncio.run(go()), seen


@pytest.mark.parametrize(
    ("status", "body", "valid"),
    [
        (200, '{"data": []}', True),
        (401, '{"error": "Authentication Fails, Your api key: sk-... is invalid"}', False),
        # xAI and Google answer a malformed key with 400, measured 2026-09-24.
        (400, '{"error": "Incorrect API key provided."}', False),
        (403, '{"detail": "authentication_error"}', False),
        # Not about the key: a region block, a rate limit, an outage.
        (403, '{"error": "This region is not supported"}', None),
        (429, '{"error": "rate limited"}', None),
        (503, "upstream unavailable", None),
        (400, '{"error": "bad pageSize"}', None),
        # Review round 1, #3: OpenAI answers a VALID restricted key (Models
        # permission off) with 401 "insufficient permissions ... Missing scopes".
        # That key chats fine, so it must save unverified, not be refused.
        (
            401,
            '{"error": {"message": "You have insufficient permissions for this operation. '
            'Missing scopes: api.model.read."}}',
            None,
        ),
        (403, '{"error": "insufficient permissions: missing scope models.read"}', None),
        # Review round 1, #6: entitlement and region wording is not a key verdict,
        # even though it contains the "auth" stem the old matcher keyed on.
        (403, '{"error": "You are not authorized to access this model in your region"}', None),
        (403, '{"error": "unauthorized region"}', None),
        # ...while a 403 that names the key or authentication still refuses.
        (403, '{"error": "Invalid API key"}', False),
        (403, '{"error": "unauthenticated: bad credentials"}', False),
        # Review round 2, MINOR 1: a BARE 403 word is not a key verdict -- a
        # region or entitlement block says the same thing -- so it saves
        # unverified by decision (see ``_AUTHENTICATION_MARKERS``). A 401 with
        # the same words is still a rejection: 401 is the status for a bad key.
        (403, '{"error": "Unauthorized"}', None),
        (403, '{"error": "Forbidden"}', None),
        (403, '{"error": "authorization failed"}', None),
        (401, '{"error": "Unauthorized"}', False),
        (401, '{"error": "authorization failed"}', False),
        # ElevenLabs scopes keys per permission, measured 2026-09-28: a
        # speech-to-text-only key answers the models read with 401
        # "missing the permission models_read..." (status missing_permissions)
        # while transcribing fine -- unverified, never refused...
        (
            401,
            '{"detail": {"type": "authentication_error", "message": "The API key you '
            'used is missing the permission models_read to execute this operation.", '
            '"status": "missing_permissions"}}',
            None,
        ),
        # ...while the same route's invalid-key spelling still refuses.
        (
            401,
            '{"detail": {"type": "authentication_error", "message": "Invalid API key", '
            '"status": "invalid_api_key"}}',
            False,
        ),
    ],
)
def test_the_status_table(status: int, body: str, valid: bool | None) -> None:
    result, _ = _run("deepseek", lambda _r: httpx.Response(status, text=body))
    assert result.valid is valid
    if valid is True:
        assert result.reason is None
    else:
        # Every non-valid verdict explains itself in the user's terms, and never
        # carries the provider's body -- DeepSeek echoes the submitted key there.
        assert result.reason and "DeepSeek" in result.reason
        assert "sk-" not in result.reason


def test_a_network_failure_is_unknown_not_invalid() -> None:
    """An offline laptop is not evidence the key is wrong, so it must not refuse."""

    def fail(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectTimeout("timed out", request=request)

    result, _ = _run("mistral", fail)
    assert result.valid is None
    assert result.reason and "Could not reach Mistral AI" in result.reason
    assert SECRET not in result.reason


@pytest.mark.parametrize(
    ("provider", "url", "header"),
    [
        ("deepseek", "https://api.deepseek.com/v1/models", "authorization"),
        ("anthropic", "https://api.anthropic.com/v1/models", "x-api-key"),
        (
            "google",
            "https://generativelanguage.googleapis.com/v1beta/models?pageSize=1",
            "x-goog-api-key",
        ),
        # OpenRouter's /models is PUBLIC (200 for any key), so it cannot judge one.
        ("openrouter", "https://openrouter.ai/api/v1/key", "authorization"),
        # A login flavour checks against the provider it stores under.
        ("xai-oauth", "https://api.x.ai/v1/models", "authorization"),
        # ElevenLabs checks its models list with its own header, never Authorization.
        ("elevenlabs", "https://api.elevenlabs.io/v1/models", "xi-api-key"),
    ],
)
def test_the_key_goes_to_the_registry_host_in_a_header(
    provider: str, url: str, header: str
) -> None:
    result, seen = _run(provider, lambda _r: httpx.Response(200, json={}))
    assert result.valid is True
    assert len(seen) == 1, "exactly one request per check"
    request = seen[0]
    assert str(request.url) == url
    assert request.method == "GET"
    # In a header, never the query string (which access logs keep).
    assert SECRET in request.headers[header]
    assert SECRET not in str(request.url)


def test_a_provider_that_needs_no_key_is_not_checked() -> None:
    result, seen = _run("ollama", lambda _r: httpx.Response(500))
    assert result == key_check.KeyCheck(None, None)
    assert seen == []


def test_an_elevenlabs_speech_scoped_key_saves_unverified() -> None:
    """The exact key this feature needs must not be refused by its own login.

    Measured 2026-09-28: a key scoped to speech-to-text 401s on every read
    (models/user/voices) with ``missing_permissions`` while POSTing
    ``/v1/speech-to-text`` fine. Refusing that save would refuse every properly
    scoped BYO key, so the check must answer None (save unverified) -- and the
    invalid spelling from the same route must still refuse (the table above).
    """

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            401,
            json={
                "detail": {
                    "type": "authentication_error",
                    "message": (
                        "The API key you used is missing the permission models_read "
                        "to execute this operation."
                    ),
                    "status": "missing_permissions",
                }
            },
        )

    result, seen = _run("elevenlabs", handler)
    assert result.valid is None
    assert result.reason and "ElevenLabs" in result.reason
    assert SECRET not in result.reason
    assert str(seen[0].url) == "https://api.elevenlabs.io/v1/models"


def test_the_check_is_bounded() -> None:
    """The timeout reaches the request, so a hung provider cannot hold a save."""
    captured: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured.update(request.extensions.get("timeout", {}))
        return httpx.Response(200, json={})

    _run("deepseek", handler, timeout=2.5)
    assert captured and all(value == 2.5 for value in captured.values()), captured
    assert key_check.KEY_CHECK_TIMEOUT_S <= 10


def test_every_key_accepting_cloud_provider_has_a_check() -> None:
    """A new provider must not silently fall into "unsupported" (always unverified)."""
    from local_operator.providers.registry import (
        PROVIDER_REGISTRY,
        credential_provider_id,
    )

    for provider in PROVIDER_REGISTRY:
        storage = get_provider_definition(credential_provider_id(provider.id))
        if storage is None or storage.env_keys is None or storage.allows_missing_api_key:
            continue
        if storage.wire == "bedrock":
            # Bedrock validates through its own signed probe
            # (``providers/bedrock/check.py``), branched before ``_request``.
            continue
        assert key_check._request(storage, SECRET) is not None, storage.id


@pytest.mark.parametrize(
    "pasted",
    [
        SECRET + "\u200b",  # a zero-width space from a rich-text copy
        SECRET[:10] + "\u2026",  # a typographic ellipsis from a truncated display
        SECRET + "\x07",  # a control character
        "sk-with space",  # an inner space is not a key either
    ],
)
def test_a_key_with_impossible_characters_is_refused_before_any_request(pasted: str) -> None:
    """Review round 1, #4: these used to raise ``UnicodeEncodeError`` out of
    httpx's header encoding, which the save route turned into a 500."""
    sent: list[httpx.Request] = []

    def record(request: httpx.Request) -> httpx.Response:
        sent.append(request)
        return httpx.Response(200, json={})

    result, control = _run("deepseek", record)
    assert result.valid is True  # control: the clean key is fine
    assert len(control) == 1

    async def go() -> key_check.KeyCheck:
        async with httpx.AsyncClient(transport=httpx.MockTransport(record)) as client:
            return await key_check.check_api_key("deepseek", pasted, client=client)

    sent.clear()
    verdict = asyncio.run(go())
    assert verdict == key_check.KeyCheck(False, key_check.invalid_characters_reason())
    assert "Re-copy" in (verdict.reason or "")
    assert sent == [], "nothing is sent for a value that cannot be a key"


def test_an_unexpected_failure_is_unknown_and_logs_only_its_type(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """ "Never raises" is the route's contract: it has no guard of its own."""

    def explode(_request: httpx.Request) -> httpx.Response:
        raise RuntimeError(f"proxy exploded while sending {SECRET}")

    with caplog.at_level("DEBUG", logger=key_check.__name__):
        result, _ = _run("deepseek", explode)
    assert result.valid is None
    assert result.reason and SECRET not in result.reason
    assert "RuntimeError" in caplog.text
    assert SECRET not in caplog.text, "the message (which can carry the key) is never logged"


def test_every_verdict_sentence_is_catalogue_copy(monkeypatch: pytest.MonkeyPatch) -> None:
    """Desktop fr census row 11: the verdicts were f-strings no locale could reach.

    ``_text`` is the one render seam (``render_resolved``); replacing it with the
    message's identity proves every sentence now comes from
    ``wire.providers.connect`` with the provider name as a parameter.
    """
    monkeypatch.setattr(key_check, "_text", lambda message: (message.code, message.params))
    google = get_provider_definition("google")
    assert google is not None

    assert key_check.classify(google, 401, "").reason == (
        "wire.providers.connect.key_rejected",
        {"label": "Google"},
    )
    assert key_check.classify(google, 429, "").reason == (
        "wire.providers.connect.key_unverified",
        {"label": "Google", "status": "429"},
    )
    assert key_check.invalid_characters_reason() == (
        "wire.providers.connect.key_invalid_characters",
        {},
    )


def test_the_english_verdicts_are_unchanged() -> None:
    google = get_provider_definition("google")
    assert google is not None
    assert key_check.classify(google, 401, "").reason == (
        "Google rejected this API key. Check it and try again."
    )
    assert key_check.classify(google, 503, "").reason == (
        "Google could not check this key right now (HTTP 503). "
        "It was saved without being verified."
    )


def test_openrouter_key_check_uses_authenticated_key_endpoint_not_public_models(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """OpenRouter's `/models` answers 200 for anyone; `/key` is the real gate."""
    monkeypatch.delenv("OPENROUTER_API_BASE", raising=False)
    monkeypatch.delenv("OPENROUTER_BASE_URL", raising=False)

    def good(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/api/v1/key"
        assert request.headers.get("authorization") == f"Bearer {SECRET}"
        return httpx.Response(200, json={"data": {"usage": 1.0}})

    verdict, seen = _run("openrouter", good)
    assert verdict.valid is True
    assert [str(r.url) for r in seen] == ["https://openrouter.ai/api/v1/key"]

    def bad(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/api/v1/key"
        return httpx.Response(401, json={"error": {"message": "User not found."}})

    verdict, seen = _run("openrouter", bad)
    assert verdict.valid is False and verdict.reason
    assert SECRET not in verdict.reason

    def offline(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("offline")

    verdict, _ = _run("openrouter", offline)
    assert verdict.valid is None
