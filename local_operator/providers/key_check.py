"""Check a pasted API key with ONE cheap authenticated request before storing it.

Why this exists: the desktop's key-save route stored whatever it was handed and
reported "Signed in", so a mistyped or revoked key looked connected until the
user's first message came back as a raw provider 401 -- the worst moment to learn
it, and one that reads as the app being broken rather than the key being wrong.
Asking the provider "is this key accepted?" at save time costs one GET, and turns
that failure into an inline error beside the field the user is still looking at.

The verdict is three-valued, and the third value is the important design point:

* ``True``  -- the provider accepted the key (a 2xx from an authenticated route).
* ``False`` -- the provider DEFINITIVELY rejected it: HTTP 401, a 403 whose body
  talks about the key or authentication, or the 400 some providers use for a
  malformed key (xAI "Incorrect API key provided", Google "API key not valid").
  Measured 2026-09-24 against every key-accepting provider in the registry with a
  fabricated key; each answered one of those.
* ``None``  -- we could not tell: a timeout, no network, a 5xx, a rate limit, or a
  route that does not exist for this account. Saving must NOT be blocked on this:
  an offline laptop or a provider outage is not evidence the key is wrong, and
  refusing a good key is worse than storing an unchecked one.

Security constraints, which the tests pin: the key is sent only to the provider's
own registry-declared host, in a header (never a query string, which proxies and
server logs record), and nothing derived from the response BODY reaches the
caller. Several providers echo the submitted key back in their 401 body --
DeepSeek quotes it in full -- so the body is read only to classify, never
returned or logged.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import httpx

from local_operator.clients.radient_attribution import (
    is_radient_url,
    radient_client_headers,
)
from local_operator.providers.registry import (
    ProviderDefinition,
    credential_provider_id,
    get_provider_definition,
)

logger = logging.getLogger(__name__)

#: The whole check's budget. Long enough for a cold TLS handshake to a distant
#: region, short enough that a save the user is watching never feels hung; past
#: it the verdict is ``None`` and the key is saved anyway.
KEY_CHECK_TIMEOUT_S = 8.0

#: Anthropic's API version header, the same value discovery sends.
_ANTHROPIC_VERSION = "2023-06-01"


@dataclass(frozen=True)
class KeyCheck:
    """The verdict and a sentence for the user; ``reason`` is ``None`` when valid."""

    valid: bool | None
    reason: str | None
    #: Optional machine category for a REJECTION (``valid is False``), e.g.
    #: ``bedrock_sso_expired``. Only providers whose connect surface switches on
    #: it set one (Bedrock's desktop panel, design §7 route 4); every other
    #: provider leaves it ``None`` and its callers never read it.
    code: str | None = None


def _label(definition: ProviderDefinition) -> str:
    # "OpenAI (ChatGPT Plus/Pro)" names a login route; a sentence about a key
    # wants the company ("OpenAI rejected this API key").
    return definition.name.split(" (", 1)[0]


def _base_url(definition: ProviderDefinition) -> str | None:
    if definition.id == "radient":
        # The one provider whose host is configurable (staging vs production).
        # Checking a key against a host it was not issued for returns a
        # DEFINITIVE 401, which would refuse a good key -- so ask the same
        # resolver every other Radient surface asks.
        from local_operator.env import resolve_radient_api_base_url

        return resolve_radient_api_base_url()
    if definition.id == "openrouter":
        from local_operator.env import resolve_openrouter_api_base

        return resolve_openrouter_api_base()
    return definition.base_url


#: Minimal Vertex AI ``countTokens`` payload used to verify an API key.
#: Vertex AI exposes no ``GET /v1beta/models`` listing on ``aiplatform.googleapis.com``,
#: so ``countTokens`` is the cheapest authenticated read-only call (no tokens
#: generated, no billing for output).
_VERTEX_COUNT_TOKENS_MODEL = "gemini-3.8-flash"
_VERTEX_COUNT_TOKENS_BODY = {"contents": [{"role": "user", "parts": [{"text": "ping"}]}]}


def _request(definition: ProviderDefinition, key: str) -> tuple[str, dict[str, str]] | None:
    """The URL and headers of the cheapest authenticated request, or ``None``."""
    base = _base_url(definition)
    if not base:
        return None
    base = base.rstrip("/")
    if definition.wire == "anthropic":
        url = f"{base}/models" if base.endswith("/v1") else f"{base}/v1/models"
        return url, {"x-api-key": key, "anthropic-version": _ANTHROPIC_VERSION}
    if definition.id == "google-vertex":
        # Vertex AI has no /v1beta/models GET listing; countTokens is the
        # cheapest authenticated probe and takes the key in x-goog-api-key.
        return (
            f"{base}/v1/publishers/google/models/{_VERTEX_COUNT_TOKENS_MODEL}:countTokens",
            {"x-goog-api-key": key},
        )
    if definition.wire == "google":
        # The header form, not ``?key=``: a query string is what access logs keep.
        return f"{base}/v1beta/models?pageSize=1", {"x-goog-api-key": key}
    if definition.id == "openrouter":
        # OpenRouter's /models is PUBLIC -- it answers 200 to any key or none
        # (measured), so it cannot tell a good key from a bad one. /key is the
        # authenticated read of the key's own metadata.
        return f"{base}/key", {"Authorization": f"Bearer {key}"}
    if definition.id == "elevenlabs":
        # The models list is the cheapest authenticated read: measured 2026-09-28,
        # it is authentication-gated (a bogus key answers 401 "Invalid API key",
        # and no key at all 404s workspace_not_found), so the response is always
        # a verdict of some kind. The key rides ElevenLabs' own header --
        # xi-api-key, never Authorization.
        #
        # A SCOPED key is the case this read must not misjudge, and the same
        # measurement pinned it: a speech-only key 401s here with
        # "missing the permission models_read" while transcribing fine, so it
        # saves UNVERIFIED rather than being refused (see ``_PERMISSION_MARKERS``;
        # the invalid spelling -- "Invalid API key" -- still refuses).
        return f"{base}/models", {"xi-api-key": key}
    url = f"{base}/models"
    headers = {"Authorization": f"Bearer {key}"}
    if definition.id in ("radient", "radient-key") or is_radient_url(url):
        headers.update(radient_client_headers())
    return url, headers


def _mentions_key(body: str) -> bool:
    lowered = body.casefold()
    return "api key" in lowered or "api_key" in lowered or "apikey" in lowered


#: Wording that says the KEY is fine but lacks the permission to read the route we
#: probe. OpenAI answers a valid restricted key ("Model capabilities: Request"
#: only, Models permission off) with 401 "You have insufficient permissions for
#: this operation. Missing scopes: api.model.read" -- a key that chats fine. A
#: status code alone cannot tell it from a revoked key, so the body decides, and
#: this check runs BEFORE the 401 rule: refusing a good key is the worse error.
#:
#: ElevenLabs says the same thing in its own words, measured 2026-09-28 against a
#: speech-to-text-scoped key: 401 "The API key you used is missing the permission
#: models_read to execute this operation." with ``"status": "missing_permissions"``
#: -- while that SAME key returns 200 from ``/v1/speech-to-text``. Both spellings
#: are listed because the sentence and the machine status field carry them
#: separately, and this provider's whole point is that such keys exist.
_PERMISSION_MARKERS = (
    "insufficient permissions",
    "missing scope",
    "insufficient_scope",
    "missing the permission",
    "missing_permissions",
)

#: What a 403 must say to count as a verdict on the key itself. Deliberately not
#: the bare ``auth`` stem: "not authorized to access this model" and "unauthorized
#: region" are entitlement/region blocks, which say nothing about the key.
#:
#: A DECIDED trade, pinned in the status table (review round 2, MINOR 1): a 403
#: whose whole body is a bare ``Unauthorized``, ``Forbidden`` or ``authorization
#: failed`` saves UNVERIFIED rather than being refused. Those words are what an
#: entitlement or region block says too, so no substring separates them from a
#: bad key, and the two errors are not symmetric -- refusing a good key strands
#: the user, while an unverified bad key still fails with the provider's own
#: message on the first turn. It costs nothing measured: every key-accepting
#: provider in the registry answered a fabricated key with 401 or 400
#: (2026-09-24), never a bare 403.
_AUTHENTICATION_MARKERS = ("authentication", "unauthenticated", "invalid api key", "credential")

#: A key is printable ASCII: every provider issues base64/hex-ish tokens, and an
#: HTTP header cannot carry anything else (httpx raises ``UnicodeEncodeError``).
#: What actually arrives here outside that range is paste debris -- a zero-width
#: space, a typographic ellipsis from a truncated display -- so it is named as a
#: re-copy problem before any request is attempted.
_KEY_CHARACTERS = frozenset(chr(code) for code in range(0x21, 0x7F))


def has_invalid_characters(key: str) -> bool:
    """Whether ``key`` holds anything but printable, non-space ASCII."""
    return any(character not in _KEY_CHARACTERS for character in key)


def _text(message) -> str:  # noqa: ANN001
    """A verdict sentence in the language the config resolves NOW.

    ``KeyCheck.reason`` is finished prose: the desktop paints it from the
    ``{error}`` of its refusal envelope and the CLI/TUI print it, so no client
    can re-render a code later. ``render_resolved`` (not the active locale)
    because this runs in the server, the CLI and the TUI alike, the same choice
    ``providers/bedrock/check.py`` made for its sibling verdicts.
    """
    from local_operator.i18n.messages import render_resolved

    return render_resolved(message)


def _keys():  # noqa: ANN202
    # Lazy like the render: the save route imports this module, and the
    # generated key module is only needed once a verdict is phrased.
    from local_operator.i18n.keys import wire_providers_connect

    return wire_providers_connect


def invalid_characters_reason() -> str:
    """The sentence for :func:`has_invalid_characters`.

    A function rather than the old module constant so the sentence follows a
    language switch instead of freezing at import; shared so every refusal of a
    pasted key says the same thing.
    """
    return _text(_keys().key_invalid_characters())


def classify(definition: ProviderDefinition, status: int, body: str) -> KeyCheck:
    """The verdict for one response. Split out so it is testable without a socket."""
    label = _label(definition)
    rejected = KeyCheck(False, _text(_keys().key_rejected(label=label)))
    if 200 <= status < 300:
        return KeyCheck(True, None)
    lowered = body.casefold()
    if status in (401, 403) and any(marker in lowered for marker in _PERMISSION_MARKERS):
        # Authenticated, just not allowed to list models: a verdict of "unknown".
        return _unverified(label, status)
    if status == 401:
        return rejected
    if status == 403 and (
        _mentions_key(body) or any(marker in lowered for marker in _AUTHENTICATION_MARKERS)
    ):
        return rejected
    if status == 400 and _mentions_key(body):
        return rejected
    # Anything else -- a region block, a rate limit, an outage, a route this
    # account cannot read -- says nothing definite about the key.
    return _unverified(label, status)


def _unverified(label: str, status: int) -> KeyCheck:
    # ``status`` as a string: it is a protocol token, and ICU number formatting
    # would group it in locales that group three-digit numbers differently.
    return KeyCheck(None, _text(_keys().key_unverified(label=label, status=str(status))))


async def check_api_key(
    provider_id: str,
    key: str,
    *,
    timeout: float = KEY_CHECK_TIMEOUT_S,
    client: httpx.AsyncClient | None = None,
) -> KeyCheck:
    """Ask ``provider_id`` whether it accepts ``key``. Never raises.

    ``client`` is injectable for tests (an ``httpx.MockTransport``); production
    builds one per call, which is fine for a user-initiated save.
    """
    if has_invalid_characters(key):
        # Before anything else, including the provider lookup: this is a definite
        # "not a key" for every provider, and sending it would raise in httpx.
        return KeyCheck(False, invalid_characters_reason())
    definition = get_provider_definition(credential_provider_id(provider_id))
    if definition is None or definition.allows_missing_api_key:
        return KeyCheck(None, None)
    if definition.id == "meta":
        # A Muse Code SUBSCRIPTION key (``LLM|…``) on the pay-as-you-go row is
        # refused locally and never sent: Meta's listing endpoint may well
        # accept it, which would store a key of the wrong product under PAYG.
        # Lazy: the client module pulls in the wire stack.
        from local_operator.providers.meta_model_api_client import (
            reject_subscription_key,
        )

        refusal = reject_subscription_key(key)
        if refusal is not None:
            return KeyCheck(False, refusal)
    if definition.wire == "bedrock":
        # A connection descriptor or Bedrock API key, validated by a signed
        # control-plane read in the credential's Region (``_request`` would
        # aim it at a base_url Bedrock does not have). Lazy: botocore.
        from local_operator.providers.bedrock.check import check_connection

        return await check_connection(key, timeout, client=client)
    request = _request(definition, key)
    if request is None:
        return KeyCheck(None, None)
    url, headers = request
    label = _label(definition)
    owned = client is None
    http = client or httpx.AsyncClient(timeout=timeout)
    try:
        if definition.id == "google-vertex":
            response = await http.post(
                url,
                headers=headers,
                json=_VERTEX_COUNT_TOKENS_BODY,
                timeout=timeout,
            )
        else:
            response = await http.get(url, headers=headers, timeout=timeout)
        return classify(definition, response.status_code, response.text[:2048])
    except Exception as error:  # noqa: BLE001 -- "never raises" is the route's contract
        # Broad on purpose: the save route has no guard of its own, and an
        # unexpected failure here (an encoding error, a proxy misconfiguration)
        # must degrade to "saved unverified", not a 500. The exception TYPE only:
        # an error's message can carry the URL or header material, and logging
        # less is free.
        logger.debug("API key check for %s could not complete: %s", definition.id, type(error))
        return KeyCheck(None, _text(_keys().key_unreachable(label=label)))
    finally:
        if owned:
            await http.aclose()
