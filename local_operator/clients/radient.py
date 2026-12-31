import json
import math
import os
import re
import time
import unicodedata
import uuid
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import IO, Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple
from urllib.parse import quote

import requests
from pydantic import BaseModel, Field, SecretStr

from local_operator.agent_profiles import MAX_INSTRUCTIONS_CHARS
from local_operator.agents import MAX_AGENT_NAME_CHARS
from local_operator.clients import radient_correlation as _correlation
from local_operator.clients._http import (
    MODEL_LIST_TIMEOUT,
    APIError,
    NotModified,
    api_error_from_exception,
    api_error_from_response,
    redact_secrets,
    response_body,
    scrub_secrets,
    scrubbed_response_body,
)
from local_operator.clients.radient_attribution import radient_client_headers

# Preserve the synchronous client's imports without making the classifier
# import requests and the agent registry just to attach telemetry.
CORRELATION_HEADER_REQUEST_ID = _correlation.CORRELATION_HEADER_REQUEST_ID
CORRELATION_HEADER_SESSION_ID = _correlation.CORRELATION_HEADER_SESSION_ID
_correlation_headers = _correlation._correlation_headers
new_correlation_id = _correlation.new_correlation_id

# Radient Guard continuation cursor grammar (agent-server signed cursor codec):
# base64.RawURLEncoding(payloadJSON) + "." + base64.RawURLEncoding(hmac16). That
# admits only the base64url alphabet with exactly one ".", and the server refuses
# anything longer than 512 chars. Validating here, before any HTTP call, keeps an
# untrusted server string (or model-supplied text) from becoming an opaque
# replayed wire argument (S-1).
GUARD_CURSOR_MAX_LEN = 512
_GUARD_CURSOR_RE = re.compile(r"^[A-Za-z0-9_-]{1,510}\.[A-Za-z0-9_-]{1,510}$")


def is_valid_guard_cursor(value: object) -> bool:
    """True for an opaque Guard continuation cursor in the server's signed grammar."""

    return (
        isinstance(value, str)
        and len(value) <= GUARD_CURSOR_MAX_LEN
        and _GUARD_CURSOR_RE.fullmatch(value) is not None
    )


class ImageSize(str, Enum):
    """Image size options for the FAL API."""

    SQUARE_HD = "square_hd"
    SQUARE = "square"
    PORTRAIT_4_3 = "portrait_4_3"
    PORTRAIT_16_9 = "portrait_16_9"
    LANDSCAPE_4_3 = "landscape_4_3"
    LANDSCAPE_16_9 = "landscape_16_9"


# Image Generation Models
class RadientImage(BaseModel):
    """Image information returned by the Radient API.

    Attributes:
        url (str): URL of the generated image
        width (Optional[int]): Width of the image in pixels
        height (Optional[int]): Height of the image in pixels
    """

    url: str
    width: Optional[int] = None
    height: Optional[int] = None
    # Allow additional fields
    model_config = {"extra": "allow"}

    def dict(self, *args: Any, **kwargs: Any) -> Dict[str, Any]:
        """Convert model to dictionary, making it JSON serializable."""
        return super().model_dump(*args, **kwargs)


class RadientImageGenerationResponse(BaseModel):
    """Response from the Radient API for image generation.

    Attributes:
        request_id (str): ID of the request
        status (str): Status of the request (e.g., "completed", "processing")
        images (Optional[List[RadientImage]]): List of generated images if available
    """

    request_id: str
    status: str
    images: Optional[List[RadientImage]] = None
    # Allow additional fields
    model_config = {"extra": "allow"}

    def dict(self, *args: Any, **kwargs: Any) -> Dict[str, Any]:
        """Convert model to dictionary, making it JSON serializable."""
        return super().model_dump(*args, **kwargs)


class RadientImageGenerationProvider(BaseModel):
    """Information about an image generation provider.

    Attributes:
        id (str): Unique identifier for the provider
        name (str): Name of the provider
        description (str): Description of the provider
    """

    id: str
    name: str
    description: str
    # Allow additional fields
    model_config = {"extra": "allow"}

    def dict(self, *args: Any, **kwargs: Any) -> Dict[str, Any]:
        """Convert model to dictionary, making it JSON serializable."""
        return super().model_dump(*args, **kwargs)


class RadientImageGenerationProvidersResponse(BaseModel):
    """Response from the Radient API for listing image generation providers.

    Attributes:
        providers (List[RadientImageGenerationProvider]): List of available providers
    """

    providers: List[RadientImageGenerationProvider]
    # Allow additional fields
    model_config = {"extra": "allow"}

    def dict(self, *args: Any, **kwargs: Any) -> Dict[str, Any]:
        """Convert model to dictionary, making it JSON serializable."""
        return super().model_dump(*args, **kwargs)


# Web Search Models
class RadientSearchResult(BaseModel):
    """Individual search result from Radient API.

    Attributes:
        title (str): Title of the search result
        url (str): URL of the search result
        content (str): Snippet or summary of the content
        raw_content (Optional[str]): Full content of the result if requested
    """

    title: str
    url: str
    content: str
    raw_content: Optional[str] = None
    # Allow additional fields
    model_config = {"extra": "allow"}

    def dict(self, *args: Any, **kwargs: Any) -> Dict[str, Any]:
        """Convert model to dictionary, making it JSON serializable."""
        return super().model_dump(*args, **kwargs)


class RadientSearchResponse(BaseModel):
    """Complete response from Radient API search.

    Attributes:
        query (str): The original search query
        results (List[RadientSearchResult]): List of search results
    """

    query: str
    results: List[RadientSearchResult]
    #: The server's charge for this search (``amount_usd``, ``basis: "billed"``,
    #: ``usage_record_id``, ...). Declared rather than left to ``extra`` so callers
    #: can see what a search cost; ``None`` on servers that do not send it.
    cost: Optional[Dict[str, Any]] = None
    total_found: Optional[int] = None
    # Allow additional fields
    model_config = {"extra": "allow"}

    def dict(self, *args: Any, **kwargs: Any) -> Dict[str, Any]:
        """Convert model to dictionary, making it JSON serializable."""
        return super().model_dump(*args, **kwargs)


class RadientSearchProvider(BaseModel):
    """Information about a web search provider.

    Attributes:
        id (str): Unique identifier for the provider
        name (str): Name of the provider
        description (str): Description of the provider
    """

    id: str
    name: str
    description: str
    # Allow additional fields
    model_config = {"extra": "allow"}

    def dict(self, *args: Any, **kwargs: Any) -> Dict[str, Any]:
        """Convert model to dictionary, making it JSON serializable."""
        return super().model_dump(*args, **kwargs)


class RadientSearchProvidersResponse(BaseModel):
    """Response from the Radient API for listing web search providers.

    Attributes:
        providers (List[RadientSearchProvider]): List of available providers
    """

    providers: List[RadientSearchProvider]
    # Allow additional fields
    model_config = {"extra": "allow"}

    def dict(self, *args: Any, **kwargs: Any) -> Dict[str, Any]:
        """Convert model to dictionary, making it JSON serializable."""
        return super().model_dump(*args, **kwargs)


# Model Pricing Models
class RadientModelPricing(BaseModel):
    """Pricing information for a Radient model.

    Attributes:
        prompt (float): Cost per 1000 tokens for prompt processing.
        completion (float): Cost per 1000 tokens for completion generation.
    """

    prompt: float
    completion: float
    # Allow additional fields
    model_config = {"extra": "allow"}

    def dict(self, *args: Any, **kwargs: Any) -> Dict[str, Any]:
        """Convert model to dictionary, making it JSON serializable."""
        return super().model_dump(*args, **kwargs)


class RadientModelData(BaseModel):
    """Data for a Radient model.

    Attributes:
        id (str): Unique identifier for the model.
        name (str): Name of the model.
        description (str): Description of the model.
        pricing (RadientModelPricing): Pricing information for the model.
    """

    id: str
    name: str
    description: str
    pricing: RadientModelPricing
    # Allow additional fields
    model_config = {"extra": "allow"}

    def dict(self, *args: Any, **kwargs: Any) -> Dict[str, Any]:
        """Convert model to dictionary, making it JSON serializable."""
        return super().model_dump(*args, **kwargs)


class RadientListModelsResponse(BaseModel):
    """Response from the Radient list models API.

    Attributes:
        data (list[RadientModelData]): List of Radient models.
    """

    data: List[RadientModelData]
    # Allow additional fields
    model_config = {"extra": "allow"}

    def dict(self, *args: Any, **kwargs: Any) -> Dict[str, Any]:
        """Convert model to dictionary, making it JSON serializable."""
        return super().model_dump(*args, **kwargs)


# Email Sending Models
class RadientSendEmailRequest(BaseModel):
    """Request model for sending an email to self.

    Attributes:
        subject (str): The subject of the email.
        body (str): The body of the email (can be HTML or plain text).
    """

    subject: str
    body: str
    model_config = {"extra": "allow"}

    def dict(self, *args: Any, **kwargs: Any) -> Dict[str, Any]:
        """Convert model to dictionary, making it JSON serializable."""
        return super().model_dump(*args, **kwargs)


class RadientSendEmailResponseData(BaseModel):
    """Data part of the response when sending an email to self.

    Attributes:
        message (str): Confirmation message.
        message_id (Optional[str]): Message ID from the email provider, if available.
    """

    message: str
    message_id: Optional[str] = None
    model_config = {"extra": "allow"}

    def dict(self, *args: Any, **kwargs: Any) -> Dict[str, Any]:
        """Convert model to dictionary, making it JSON serializable."""
        return super().model_dump(*args, **kwargs)


class RadientSendEmailAPIResponse(BaseModel):
    """Overall API response structure for sending an email.

    Attributes:
        result (RadientSendEmailResponseData): The actual email sending result.
        error (Optional[str]): Error message if any.
        msg (Optional[str]): Additional message if any.
    """

    result: Optional[RadientSendEmailResponseData] = None
    error: Optional[str] = None
    msg: Optional[str] = None
    model_config = {"extra": "allow"}

    def dict(self, *args: Any, **kwargs: Any) -> Dict[str, Any]:
        """Convert model to dictionary, making it JSON serializable."""
        return super().model_dump(*args, **kwargs)


# Token Refresh Models


# Transcription Models
class RadientTranscriptionResponseData(BaseModel):
    """Data part of the response when creating a transcription.

    Attributes:
        text (str): The transcribed text from the audio.
        provider (str): The name of the provider that performed the transcription.
        status (str): The status of the transcription request.
        error (Optional[str]): An error message if the transcription failed.
        duration (Optional[float]): The duration of the transcribed audio in seconds.
    """

    text: str
    provider: str
    status: str
    error: Optional[str] = None
    duration: Optional[float] = None
    model: Optional[str] = None
    #: Additive cleanup provenance (LOH-5). ``none`` means no client rules ran;
    #: ``raw_text`` is the provider text before them. ``removed`` is a list of
    #: span dicts in raw-string coordinates.
    cleanup: str = "none"
    raw_text: Optional[str] = None
    raw_unavailable: str = ""
    language: Optional[str] = None
    language_code: Optional[str] = None
    language_probability: Optional[float] = None
    #: Stage A Voice Lock verification/filtering metadata (RFC §5.3).
    #: Intentionally un-coerced (``Optional[Any]``) so Pydantic's non-strict
    #: bool coercion and default ``degraded=False`` never defeat strict
    #: fail-closed validation in ``validate_voiceprint_response`` /
    #: ``SpeakerIsolationResult.from_mapping`` (and ``mode="off"`` callers
    #: tolerate unexpected shapes safely).
    speaker_isolation: Optional[Any] = None
    # Typing generics, not builtins: this class defines a `dict` method below,
    # and on Python 3.14+ (PEP 649) the annotation is evaluated after the class
    # body completes, where `dict` resolves to that method. `dict[str, Any]`
    # then raises "'function' object is not subscriptable" at import time.
    removed: List[Dict[str, Any]] = Field(default_factory=list)
    model_config = {"extra": "allow"}

    def dict(self, *args: Any, **kwargs: Any) -> Dict[str, Any]:
        """Convert model to dictionary, making it JSON serializable."""
        return super().model_dump(*args, **kwargs)


class RadientTranscriptionAPIResponse(BaseModel):
    """Overall API response structure for creating a transcription.

    Attributes:
        result (Optional[RadientTranscriptionResponseData]): The actual transcription result.
        error (Optional[str]): Error message if any.
        msg (Optional[str]): Additional message if any.
    """

    result: Optional[RadientTranscriptionResponseData] = None
    error: Optional[str] = None
    msg: Optional[str] = None
    model_config = {"extra": "allow"}

    def dict(self, *args: Any, **kwargs: Any) -> Dict[str, Any]:
        """Convert model to dictionary, making it JSON serializable."""
        return super().model_dump(*args, **kwargs)


class RadientTokenRefreshRequest(BaseModel):
    """Request model for refreshing an access token.

    Attributes:
        client_id (str): The client ID.
        grant_type (str): The grant type, typically "refresh_token".
        refresh_token (SecretStr): The refresh token.
    """

    client_id: str
    grant_type: str = "refresh_token"
    refresh_token: SecretStr
    model_config = {"extra": "allow"}

    def dict(self, *args: Any, **kwargs: Any) -> Dict[str, Any]:
        """Convert model to dictionary, making it JSON serializable."""
        payload = super().model_dump(*args, **kwargs)
        payload["refresh_token"] = self.refresh_token.get_secret_value()
        return payload


class RadientTokenResponse(BaseModel):
    """Response model for token-related operations.

    Attributes:
        access_token (SecretStr): The new access token.
        expires_in (int): The lifetime in seconds of the access token.
        token_type (str): The token type, typically "Bearer".
        refresh_token (Optional[SecretStr]): The new refresh token, if issued.
        id_token (Optional[SecretStr]): The ID token (OpenID Connect).
        scope (Optional[str]): The scope of the access token.
    """

    access_token: SecretStr
    expires_in: int
    token_type: str
    refresh_token: Optional[SecretStr] = None
    id_token: Optional[SecretStr] = None
    scope: Optional[str] = None
    model_config = {"extra": "allow"}

    def dict(self, *args: Any, **kwargs: Any) -> Dict[str, Any]:
        """Convert model to dictionary, making it JSON serializable."""
        payload = super().model_dump(*args, **kwargs)
        if self.access_token:
            payload["access_token"] = self.access_token.get_secret_value()
        if self.refresh_token:
            payload["refresh_token"] = self.refresh_token.get_secret_value()
        if self.id_token:
            payload["id_token"] = self.id_token.get_secret_value()
        return payload


class RadientTokenRefreshAPIResponse(BaseModel):
    """Overall API response structure for token refresh.

    Attributes:
        msg (str): Confirmation or status message.
        result (RadientTokenResponse): The actual token refresh result.
    """

    msg: str
    result: RadientTokenResponse
    model_config = {"extra": "allow"}

    def dict(self, *args: Any, **kwargs: Any) -> Dict[str, Any]:
        """Convert model to dictionary, making it JSON serializable."""
        return super().model_dump(*args, **kwargs)


def org_target_params(visibility: Optional[str], tenant_id: Optional[str]) -> Dict[str, str]:
    """The ``visibility``/``tenant_id`` query params an org-targeted call sends.

    Public because it has readers on both sides of the client boundary: this
    client's publish/republish AND the local server's routes, which apply the
    same rule before choosing which credential a call spends (review round 1:
    the rule is load-bearing for both refusal classes, so it is a reader, not an
    implementation detail reached into across the module boundary).

    Mirrors the hub's own input rule (agent-server ``parseOrgTarget``, §4.4):
    the two params travel together or not at all -- ``tenant_id`` without
    ``visibility=org``, ``visibility=org`` without a ``tenant_id``, or a third
    visibility value are each refused with the same sentence the hub answers
    400 with, so a malformed target fails locally instead of on the wire. No
    params (or an explicit ``"public"``) is the public hub: today's call
    exactly, which is why an absent target cannot silently change namespace.
    """

    if visibility in (None, "", "public"):
        if tenant_id:
            raise ValueError("tenant_id is only valid together with visibility=org")
        return {}
    if visibility == "org":
        if not tenant_id:
            raise ValueError("tenant_id is required when visibility=org")
        return {"visibility": "org", "tenant_id": tenant_id}
    raise ValueError('visibility must be "public" or "org"')


def team_target_params(visibility: Optional[str], tenant_id: Optional[str]) -> Dict[str, str]:
    """The ``visibility``/``tenant_id`` query params a TEAM call sends.

    Teams do NOT share ``parseOrgTarget``'s rule, and this helper exists so the
    difference lives in one place. The team routes' ``parseTeamTarget`` treats a
    lone ``tenant_id`` as the org spelling (the shape every caller sent before
    public teams existed), where the agent routes refuse it with
    ``tenant_id is only valid together with visibility=org``. The consequences,
    each mirrored here so a malformed target fails locally instead of on the
    wire:

    * absent visibility + a tenant -> ``{"tenant_id": t}``: today's org call,
      byte-identical;
    * ``"public"`` -> ``{}`` (no params; the hub's own default is the public
      hub), and a tenant alongside it is the server's 400;
    * ``"org"`` -> both params, tenant required;
    * a third value -> refused by name.
    """

    if visibility in (None, ""):
        if not tenant_id or not str(tenant_id).strip():
            raise ValueError("tenant_id is required to publish a team")
        return {"tenant_id": tenant_id}
    if visibility == "public":
        if tenant_id and str(tenant_id).strip():
            raise ValueError("tenant_id is only valid together with visibility=org")
        return {}
    if visibility == "org":
        if not tenant_id or not str(tenant_id).strip():
            raise ValueError("tenant_id is required when visibility=org")
        return {"visibility": "org", "tenant_id": tenant_id}
    raise ValueError('visibility must be "public" or "org"')


# The publish-preview protocol (agent-server design p2p3 §4). A preview is its own route family --
# an old server answers it 404 instead of publishing for real (design D5) -- and the commit is the
# ordinary write route carrying the pin in a HEADER. Header, not body, because both document
# decoders refuse unknown fields: a token inside the document would be a 422 rather than a
# mechanism.
#
# The envelope version is explicit so an older client (or a future one) is refused by name rather
# than half-understood. ``base_document`` is part of the envelope for the phase-3 `combine`
# resolver; v1's `overwrite` mode needs none, and the server accepts-and-ignores it today.
PREVIEW_ENVELOPE_VERSION = 1
PREVIEW_TOKEN_HEADER = "X-Radient-Preview-Token"
PREVIEW_ACCEPT_HEADER = "X-Radient-Accept-Unresolved"
#: The conditional-read validator a hub GET carries (RFC 9110 §13.1.2). The value is an opaque
#: ETag the client already holds -- quotes included, verbatim -- and a match makes the hub answer
#: ``304`` with no body. Sent only by callers that HAVE a validator; a first pull has nothing to
#: revalidate against and must stay an unconditional read.
IF_NONE_MATCH_HEADER = "If-None-Match"
#: The status behind :class:`NotModified`; named so the branch does not read as a magic number.
HTTP_NOT_MODIFIED = 304
#: The query parameter the internal-operations consent rides on (P1). It travels next to the
#: target it is only meaningful for -- never in the document -- and only on a COMMIT: a preview
#: route refuses it, because consent is confirmed after the diff is seen.
MODERATION_ALLOWANCE_PARAM = "moderation_allowance"
#: The lowest budget a preview may be given. The server's documented worst case is the
#: transform call's 25 s attempt plus transport slack (≈50 s, p2p3 §2.5), so a shorter
#: client budget can only abandon calls the hub was about to answer. A configured value
#: below this is clamped UP to it rather than honoured.
PREVIEW_TIMEOUT_FLOOR_SECONDS = 60.0
#: The preview budget when nothing overrides it. Deliberately well above the envelope above:
#: that envelope priced one fixed 25 s transform attempt, and a full team document no longer
#: fits it -- reported 2026-10-22 from ``lop teams push --org <tenant> <team>`` against the
#: radientdev tenant, where the hub's generalizer completed but took minutes and the 60 s
#: client bound reported the generic "Could not preview the team publication" instead of the
#: preview. A preview is non-mutating, so waiting costs the caller a slot rather than a
#: duplicate write.
PREVIEW_TIMEOUT_DEFAULT_SECONDS = 300.0
#: The environment variable that raises (or, down to the floor, lowers) the budget.
#: ``LOCAL_OPERATOR_``-prefixed like the other runtime knobs (``LOCAL_OPERATOR_MCP_TIMEOUT_MS``)
#: and read per call, because ``lop`` runs from a uv-tool install where an import-time value
#: would need a rebuild to change -- exactly what this knob exists to avoid.
PREVIEW_TIMEOUT_ENV = "LOCAL_OPERATOR_RADIENT_PREVIEW_TIMEOUT_SECONDS"


def resolve_preview_timeout_seconds() -> float:
    """The preview budget for one call, resolved at CALL time.

    Precedence: ``LOCAL_OPERATOR_RADIENT_PREVIEW_TIMEOUT_SECONDS`` > the default. A parsed
    value below :data:`PREVIEW_TIMEOUT_FLOOR_SECONDS` is clamped up to it (see the floor's
    comment for why). A value that is not a positive finite number -- a typo like ``5m``,
    an empty export, ``0`` or a negative -- falls back to the default rather than failing a
    paid command on an environment variable; the effective budget is named in the timeout
    error, so a typo surfaces there instead of silently changing nothing.

    WHY ``0`` IS NOT "NO TIMEOUT" HERE, unlike :func:`resolve_mcp_timeout_s`: an MCP
    server is a local transport the operator can see, while a preview is a paid call to a
    remote hub whose transform pauses the caller's slot. Unbounding that is not a setting
    anyone means to choose; it is a typo that would hold a paid call open indefinitely.
    The asymmetry is deliberate, not an oversight of the MCP precedent.

    Returns:
        float: How many seconds this preview may take.
    """
    raw = os.environ.get(PREVIEW_TIMEOUT_ENV)
    if raw is None or not raw.strip():
        return PREVIEW_TIMEOUT_DEFAULT_SECONDS
    try:
        seconds = float(raw)
    except ValueError:
        return PREVIEW_TIMEOUT_DEFAULT_SECONDS
    if not math.isfinite(seconds) or seconds <= 0:
        return PREVIEW_TIMEOUT_DEFAULT_SECONDS
    return max(seconds, PREVIEW_TIMEOUT_FLOOR_SECONDS)


#: The conditional-write validator a hub history write carries (RFC 9110 §13.1.1).
#: Rollback REQUIRES it -- a missing header is the server's 428
#: ``precondition_required`` -- while archive/restore accept it optionally. The
#: value is the opaque strong ETag the caller holds, quotes included, verbatim.
IF_MATCH_HEADER = "If-Match"
#: The hub's route stems for the three hub families (agents/teams/skills) the
#: history, archive and delete surface is addressed through.
HUB_FAMILY_ROUTES = {"agent": "agents", "team": "teams", "skill": "skills"}


def if_match_headers(if_match: Optional[str]) -> Dict[str, str]:
    """The ``If-Match`` header for one hub conditional write, or an EMPTY dict.

    A ``None``/blank value omits the header entirely rather than sending an
    empty validator: an unconditional write must be refused by the server's own
    precondition check (428 ``precondition_required``), never look conditional.
    The token travels byte-identical -- quotes included -- because it is the
    opaque ETag the server issued, not a value this client parses.
    """
    token = str(if_match).strip() if if_match is not None else ""
    return {IF_MATCH_HEADER: token} if token else {}


def sync_contract_from(result: Any) -> Dict[str, Any]:
    """The ``sync_contract`` a hub list/detail/revisions result advertises, or ``{}``.

    Every hub read that speaks the revision contract carries the server's own
    contract mapping beside the payload; a server that predates a capability (or
    any non-mapping answer) is honestly empty, never an inferred guess.
    """
    if not isinstance(result, Mapping):
        return {}
    contract = result.get("sync_contract")
    return dict(contract) if isinstance(contract, Mapping) else {}


def hub_item_path(
    family: str,
    item_id: str,
    *,
    visibility: Optional[str] = None,
    tenant_id: Optional[str] = None,
) -> str:
    """The path prefix for ONE hub item in its public or org namespace.

    The scope rule is the family's existing publish rule (``org_target_params``
    for agents/skills, ``team_target_params`` for teams), so a malformed target
    is refused locally instead of on the wire. An org target is addressed
    through the documented tenant path (``/tenants/:t/{family}/:id``) with no
    scope query; a public target uses ``/{family}/:id`` exactly as before.
    """
    if family not in HUB_FAMILY_ROUTES:
        raise ValueError(f"unknown hub family: {family!r}")
    if family == "team":
        # History/archive/delete address ONE item, so the absent target is the
        # public hub for teams too (team_target_params' "tenant required" rule
        # belongs to the publish paths, not to item reads/lifecycle).
        if visibility in (None, "") and not tenant_id:
            params = {}
        else:
            params = team_target_params(visibility, tenant_id)
    else:
        params = org_target_params(visibility, tenant_id)
    ident = str(item_id or "").strip()
    if not ident or ident in (".", "..") or "/" in ident or any(c.isspace() for c in ident):
        raise ValueError(f"invalid {family} id")
    stem = HUB_FAMILY_ROUTES[family]
    tenant = params.get("tenant_id")
    if tenant:
        return f"/tenants/{tenant}/{stem}/{ident}"
    return f"/{stem}/{ident}"


def _positive_revision(value: Any) -> int:
    """One ``content_revision`` as a positive integer (bool is NOT an integer here)."""
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError("content_revision must be a positive integer")
    return value


def preview_timeout_error(budget: float) -> APIError:
    """The error a preview that exhausted its budget raises.

    WHY IT IS NOT THE FALLBACK MESSAGE: "Could not preview the team publication" is
    indistinguishable from a refusal, a 500 or a dead socket, and the only useful next
    step -- wait longer -- is a setting the caller cannot guess. The message therefore
    names the variable and a concrete larger value. The budget reported is the one
    actually used, i.e. after any clamp, so a variable set below the floor reports the
    floor rather than the value that was ignored.

    Args:
        budget: The effective budget in seconds that the request exceeded.

    Returns:
        APIError: ``code="preview_timeout"``, no status (the request never got one).
    """
    suggested = max(budget * 2, PREVIEW_TIMEOUT_DEFAULT_SECONDS)
    return APIError(
        f"Preview exceeded {budget:g} s; raise {PREVIEW_TIMEOUT_ENV} to {suggested:g} "
        "and re-run (the hub's transform can take minutes on a full document).",
        status_code=None,
        code="preview_timeout",
    )


def _is_an_error_envelope(response: requests.Response) -> bool:
    """Is this successful response actually an error the upstream reported?

    Radient reports a provider failure in a 200 body as often as in an error
    status (the transcription path pins that behaviour), and this client's
    speech call hands its bytes straight back as audio. Audio never parses as
    JSON -- an mp3 opens with a frame sync or ``ID3``, a wav with ``RIFF``, an
    ogg stream with ``OggS`` -- so a JSON object or array here is an error
    envelope rather than a payload, whatever the content type claims.

    Args:
        response: A response whose status is already known to be 2xx.

    Returns:
        bool: True when the body is an error envelope, not audio.
    """
    if "json" in response.headers.get("Content-Type", "").lower():
        return True
    content = response.content
    # Cheap first: audio opens with a frame sync, `ID3`, `RIFF` or `OggS`, so a
    # body that does not open like JSON at all never needs decoding. Eight bytes
    # is the window because an envelope may be preceded by whitespace.
    if content[:8].lstrip()[:1] not in (b"{", b"["):
        return False
    try:
        payload = json.loads(content.decode("utf-8"))
    except (UnicodeDecodeError, ValueError):
        return False
    return isinstance(payload, (dict, list))


@dataclass(frozen=True)
class SkillBundleDownload:
    """One ``GET /skills/{id}/bundle`` answer.

    ``not_modified`` is a SUCCESS (the caller's ``If-None-Match`` matched): there
    is no body, and ``dest`` was not written to. Otherwise exactly one of
    ``data`` (a caller that asked for bytes) or the caller's stream holds the
    archive; ``server_hash`` is the ``X-Skill-Bundle-Sha256`` header, offered so
    a caller can compare it with the manifest before hashing the bytes itself.
    """

    data: Optional[bytes]
    etag: Optional[str] = None
    server_hash: Optional[str] = None
    not_modified: bool = False


def _no_ambient_credential(request: requests.PreparedRequest) -> requests.PreparedRequest:
    """``requests`` auth hook that leaves the request with NO ``Authorization``.

    WHY. ``requests`` (``trust_env=True``, the default) consults ``~/.netrc`` --
    or the file ``$NETRC`` names -- for every request that passes no ``auth``,
    and attaches ``Authorization: Basic ...`` for a matching host. A bearer-less
    request is therefore NOT credential-free on a machine with a netrc entry for
    the hub's host. Passing any explicit ``auth`` turns that lookup off
    (``Session.prepare_request``), and this hook additionally drops a header
    that might have reached the request some other way.

    CONSTRAINTS. Used where a caller needs the guarantee "this request carries
    no credential, ever" -- the legacy public-scope probe, whose 200 is read as
    PROOF that the hub serves a row publicly (a request that could have
    authenticated proves nothing), and every hub-sync update check of a PUBLIC
    team/agent link, which must neither leak a netrc secret to the hub nor
    record a signed-in answer as the public one. It is deliberately NOT ``trust_env=False``:
    that would also drop ``HTTP(S)_PROXY``/``NO_PROXY`` and ``REQUESTS_CA_BUNDLE``,
    which people behind a corporate proxy rely on, and the probe must reach the
    hub the same way the check does. Every caller of this hook also refuses
    redirects (``get_team`` always; ``get_agent`` because ``credential_free``
    implies it), so ``rebuild_auth``'s own netrc re-lookup on a redirect never
    runs either.
    """

    request.headers.pop("Authorization", None)
    return request


class _HandoffBody:
    """A request body that reports when its last byte has been handed to the socket.

    ``__len__`` keeps a ``Content-Length`` header (no chunked encoding), and the
    bytes are exactly what ``requests`` would have produced for ``json=``.
    """

    def __init__(self, data: bytes, on_handoff: Callable[[], None]) -> None:
        self._data = data
        self._on_handoff = on_handoff

    def __len__(self) -> int:
        return len(self._data)

    def __iter__(self):  # -> Iterator[bytes]
        for start in range(0, len(self._data), 16384):
            yield self._data[start : start + 16384]
        self._on_handoff()


class RadientClient:
    """Client for interacting with the Radient API.

    This client is used to fetch model pricing information from Radient and
    interact with the Radient Agent Hub.
    """

    def __init__(self, api_key: Optional[SecretStr], base_url: str) -> None:
        """Initializes the RadientClient.

        Args:
            api_key (SecretStr | None): The Radient API key. If None, it is assumed that
                the key is not needed for the specific operation (e.g., listing
                models or downloading agents).
            base_url (str): The base URL for the Radient API.
        """
        self.api_key = api_key
        self.base_url = base_url
        self.app_title = "Local Operator"
        self.http_referer = "https://local-operator.com"

    def _get_headers(
        self, content_type: Optional[str] = "application/json", require_api_key: bool = True
    ) -> Dict[str, str]:
        """Get the headers for the Radient API request.

        Args:
            content_type (Optional[str]): The Content-Type header value. If
            None, Content-Type is not set.
            require_api_key (bool): Whether to require the API key for this request.

        Returns:
            Dict[str, str]: Headers for the API request

        Raises:
            RuntimeError: If the API key is required but not set.
        """
        headers = {
            "X-Title": self.app_title,
            "HTTP-Referer": self.http_referer,
            # Every RadientClient HTTP method builds headers here (JSON,
            # multipart, raw downloads and bearer_headers), so attribution lives
            # at the one funnel rather than per-method copies. Never sets
            # Authorization or Content-Type, so multipart boundaries stay intact.
            **radient_client_headers(),
        }
        if require_api_key:
            if not self.api_key:
                raise RuntimeError("Radient API key is required for this operation")
            headers["Authorization"] = f"Bearer {self.api_key.get_secret_value()}"
        if content_type is not None:
            headers["Content-Type"] = content_type
        return headers

    def bearer_headers(self) -> Dict[str, str]:
        """The default JSON headers this client authenticates with, or raises.

        PUBLIC for the one caller outside this module that must speak the hub's
        write routes through ITS OWN dispatcher (hub_sync's abortable push
        transport, which cannot use this client's blocking ``requests`` calls):
        reusing this method keeps the credential and the client-identity headers
        in ONE place instead of a second spelling that could drift from every
        other request this client sends. Raises ``RuntimeError`` for an
        un-authorized client (there is nothing to publish with).
        """

        return self._get_headers(content_type="application/json", require_api_key=True)

    def _credential_values(self) -> List[str]:
        """This client's credential values, for removal from anything surfaced.

        One accessor so a second credential this client might hold is added in one
        place rather than at every message that quotes an upstream failure.
        """

        return [self.api_key.get_secret_value()] if self.api_key else []

    @staticmethod
    def _refuse_redirect(response: requests.Response) -> None:
        """Refuse an upstream redirect instead of following it (review round 1, S-2).

        ``allow_redirects=False`` on every org-capable call makes a 3xx visible
        here instead of ``requests`` following it -- and, when the target shares
        the hostname, silently RE-SENDING the caller's bearer to wherever it
        points. The desktop transport reads its own upstream the same way
        (``follow_redirects=False`` plus a 502 "unexpected redirect"), so the
        two transports refuse the same answer in the same direction; the local
        routes relay this as a hub_unavailable 502 rather than treating a 3xx
        body as a result.
        """

        if 300 <= response.status_code < 400:
            raise APIError(
                "Radient returned an unexpected redirect",
                status_code=response.status_code,
                code="unexpected_redirect",
            )

    def _surfaceable_body(self, body: str) -> str:
        """An upstream error body with this client's credential removed.

        An upstream is free to reflect the request it received -- the Authorization
        header included -- into its error body, and an error body is exactly what a
        useful failure message quotes. Quoting it verbatim would put the operator's
        credential into a message the desktop app renders and the log keeps, so
        anything about to be surfaced goes through here first. The body is kept
        otherwise: it is the only thing that says WHY a legacy call failed.

        Args:
            body: The decoded body about to be interpolated into a message.

        Returns:
            The body with this client's API key replaced by a marker.
        """

        return redact_secrets(body, self._credential_values())

    def upload_agent_to_marketplace(self, zip_path: Path) -> str:
        """
        Upload a new agent to the Radient Agent Hub.

        Args:
            zip_path (Path): Path to the ZIP file containing agent data.

        Returns:
            str: The new agent ID returned by the marketplace.

        Raises:
            RuntimeError: If the API key is not set or the upload fails.
        """
        url = f"{self.base_url}/agents/upload"
        headers = self._get_headers(content_type=None, require_api_key=True)
        files = {"file": (zip_path.name, open(zip_path, "rb"), "application/zip")}

        try:
            response = requests.post(url, headers=headers, files=files)
            response.raise_for_status()
            data = response.json()
            # The hub answers a created listing with an envelope, not a bare id
            # (`{"msg": "Agent imported successfully", "result": {"agent_id": …}}`,
            # HTTP 201, measured against the live hub on 2026-09-18). Returning
            # `next(iter(data.values()))` took the FIRST value, which is that
            # message — so the id a caller printed as "New agent ID" was the
            # sentence "Agent imported successfully", and the user had no handle
            # on the listing the push had just created. Read the id from where the
            # hub puts it and refuse to answer with anything that is not one: a
            # wrong string here is a listing nobody can find to delist.
            if not isinstance(data, dict) or not data:
                raise RuntimeError("Unexpected response from Radient agent upload")
            nested = data.get("result")
            listing_id = nested.get("agent_id") if isinstance(nested, dict) else None
            listing_id = listing_id or data.get("agent_id") or data.get("id")
            if not isinstance(listing_id, str) or not listing_id:
                raise RuntimeError(
                    f"Radient agent upload returned no listing id: keys {sorted(data)}"
                )
            return listing_id
        except requests.exceptions.RequestException as e:
            error_body = self._surfaceable_body(response_body(e))
            raise RuntimeError(
                f"Failed to upload agent to Radient Agent Hub: {str(e)},"
                f"Response Body: {error_body}"
            ) from e
        finally:
            files["file"][1].close()

    def overwrite_agent_in_marketplace(self, agent_id: str, zip_path: Path) -> None:
        """
        Overwrite an existing agent in the Radient Agent Hub.

        Args:
            agent_id (str): The agent ID to overwrite.
            zip_path (Path): Path to the ZIP file containing agent data.

        Raises:
            RuntimeError: If the API key is not set or the upload fails.
        """
        url = f"{self.base_url}/agents/{agent_id}/upload"
        headers = self._get_headers(content_type=None, require_api_key=True)
        files = {"file": (zip_path.name, open(zip_path, "rb"), "application/zip")}
        try:
            response = requests.put(url, headers=headers, files=files)
            response.raise_for_status()
        except requests.exceptions.RequestException as e:
            error_body = self._surfaceable_body(response_body(e))
            raise RuntimeError(
                f"Failed to overwrite agent in Radient Agent Hub: {str(e)},"
                f"Response Body: {error_body}"
            ) from e
        finally:
            files["file"][1].close()

    def download_agent_from_marketplace(
        self,
        agent_id: str,
        dest_path: Path,
        *,
        with_credential: bool = False,
        timeout: Optional[float] = None,
        credential_free: bool = False,
    ) -> None:
        """
        Download an agent from the Radient Agent Hub.

        Downloads are optional-auth on the hub: a PUBLIC row answers an
        anonymous request, which is why the default stays credentialless for
        every pre-organization caller (design §11 R-6). An ORGANIZATION row is
        answered 404 to anyone who cannot prove membership (§8.2), so the org
        pull passes ``with_credential=True`` and the same signed-in person's
        bearer the org reads use travels here too (§8.3).

        Args:
            agent_id (str): The agent ID to download.
            dest_path (Path): Path to save the downloaded ZIP file.
            with_credential (bool): Send this client's bearer with the request.
                Defaults to the anonymous public download.
            credential_free (bool): Guarantee the request carries NO
                credential at all -- not even an ambient ``~/.netrc`` entry,
                which ``requests`` would otherwise attach as Basic auth (see
                :func:`_no_ambient_credential`) -- and refuse a redirect, whose
                target ``requests`` would re-authenticate from netrc. The
                hub-sync check of a PUBLIC agent falls back to this download
                when its detail read fails or carries no instructions, and that
                answer must be the public one, never a signed-in one. Off by
                default, so interactive pulls keep ``requests``' environment
                behaviour. Refused together with the bearer switch above.

        Raises:
            RuntimeError: If the download fails.
            APIError: When ``credential_free`` refuses a redirect.
        """
        if credential_free and with_credential:
            raise ValueError("credential_free excludes with_credential")
        url = f"{self.base_url}/agents/{agent_id}/download"
        headers = self._get_headers(content_type=None, require_api_key=with_credential)
        try:
            # ``timeout`` is forwarded only when a caller sets one: the interactive
            # pulls keep their historical unbounded request, the background update
            # runner bounds every hub request (a stalled socket would otherwise
            # hold its tick, lock and lease, and a thread cannot be cancelled).
            extra: Dict[str, Any] = {} if timeout is None else {"timeout": timeout}
            if credential_free:
                extra["auth"] = _no_ambient_credential
                extra["allow_redirects"] = False
            response = requests.get(url, headers=headers, stream=True, **extra)
            response.raise_for_status()
            if credential_free:
                self._refuse_redirect(response)
            with open(dest_path, "wb") as f:
                for chunk in response.iter_content(chunk_size=8192):
                    if chunk:
                        f.write(chunk)
        except requests.exceptions.RequestException as e:
            error_body = self._surfaceable_body(response_body(e))
            raise RuntimeError(
                f"Failed to download agent from Radient Agent Hub: {str(e)},"
                f"Response Body: {error_body}"
            ) from e

    def get_agent(
        self,
        agent_id: str,
        *,
        with_credential: bool = False,
        timeout: Optional[float] = None,
        refuse_redirects: bool = False,
        credential_free: bool = False,
    ) -> Optional[Dict[str, Any]]:
        """Get agent details from the Radient Agent Hub by ID.

        The path joins this client's base like every sibling method does — no
        literal ``/v1`` of its own. A hard-coded version segment here means the
        base the product actually passes (``env_config.radient_api_base_url``,
        which already carries ``/v1``) is addressed as ``/v1/v1/agents/{id}``;
        the 404 that comes back is mapped to ``None`` below, and the only caller,
        :meth:`AgentRegistry.upload_agent_to_radient`, reads ``None`` as "the
        agent does not exist" — so a ``push --id`` silently POSTs a new listing
        instead of overwriting the one it was asked to.

        Args:
            agent_id (str): The agent ID to fetch.
            with_credential (bool): Send this client's bearer with the request.
                The public default stays anonymous (the same shape
                :meth:`download_agent_from_marketplace` keeps); an
                ORGANIZATION row is answered 404 to anyone who cannot prove
                membership (§8.2), so the org pull's tenant check passes
                ``True`` and reads the row as the signed-in person.
            timeout (float | None): Per-request socket timeout; ``None`` keeps
                the historical unbounded read for existing callers.
            refuse_redirects (bool): Raise on a 3xx instead of following it.
                The legacy public-scope repair reads this answer as PROOF
                that the configured hub serves the row publicly, and a
                redirect means some other URL answered -- which proves
                nothing about this one (``get_team`` refuses the same way).
                Off by default so existing callers keep their behaviour.
            credential_free (bool): Guarantee the request carries NO
                credential at all -- not even an ambient ``~/.netrc`` entry,
                which ``requests`` would otherwise attach as Basic auth (see
                :func:`_no_ambient_credential`). For the public-scope probe,
                whose answer is read as proof of public visibility, and for
                hub-sync checks of public links. Off by default, so other
                callers keep ``requests``' environment behaviour. Refused
                together with ``with_credential``; implies ``refuse_redirects``.

        Returns:
            Optional[Dict[str, Any]]: The agent details as a dictionary if found,
                                      None if the agent is not found (404).

        Raises:
            RuntimeError: If the API request fails for reasons other than 404.
        """
        if credential_free and with_credential:
            raise ValueError("credential_free excludes with_credential")
        # A followed redirect re-reads netrc for the new URL (``rebuild_auth``),
        # so "no credential, ever" also means "no redirect, ever".
        refuse_redirects = refuse_redirects or credential_free
        url = f"{self.base_url}/agents/{agent_id}"
        # Public by default: no credential unless the caller asks for one.
        headers = self._get_headers(
            content_type="application/json", require_api_key=with_credential
        )
        extra: Dict[str, Any] = {} if timeout is None else {"timeout": timeout}
        if refuse_redirects:
            extra["allow_redirects"] = False
        if credential_free:
            extra["auth"] = _no_ambient_credential
        try:
            response = requests.get(url, headers=headers, **extra)
            response.raise_for_status()  # Raise HTTPError for bad responses (4xx or 5xx)
            if refuse_redirects:
                self._refuse_redirect(response)
            return response.json()
        except requests.exceptions.HTTPError as e:
            # raise_for_status() always attaches the failing response, but HTTPError can
            # also be raised without one, in which case there is nothing to inspect and
            # this is reported the same way as any other response-less request failure.
            error_response = e.response
            if error_response is None:
                raise RuntimeError(
                    f"Failed to get agent {agent_id} from Radient Agent Hub due to a "
                    f"network error: {str(e)}"
                ) from e
            if error_response.status_code == 404:
                return None  # Agent not found
            # For other HTTP errors, raise a runtime error
            error_body = self._surfaceable_body(scrubbed_response_body(error_response))
            raise RuntimeError(
                f"Failed to get agent {agent_id} from Radient Agent Hub: "
                f"HTTP {error_response.status_code}, Response Body: {error_body}"
            ) from e
        except requests.exceptions.RequestException as e:
            # For non-HTTP request errors (e.g., connection issues)
            raise RuntimeError(
                f"Failed to get agent {agent_id} from Radient Agent Hub due to a network error: "
                f"{str(e)}"
            ) from e

    def publish_agent_instruction_set(
        self,
        document: Mapping[str, Any],
        *,
        visibility: Optional[str] = None,
        tenant_id: Optional[str] = None,
        preview_token: Optional[str] = None,
        accept_unresolved: Optional[Sequence[str]] = None,
        moderation_allowance: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Publish an agent to the Radient Agent Hub as an instruction-set document.

        The document is the version-1 JSON document of
        :func:`build_instruction_set_document` — a bare instruction set, not a zip.
        The legacy zip methods on this class stay as they are: they are how an
        agent published before this standard is updated and pulled, and an older
        desktop build still pushes through them.

        Organization sharing (§8.3): ``visibility="org"`` together with the
        target ``tenant_id`` publishes into an organization's private workspace
        instead of the public hub. The target rides on QUERY PARAMS and the
        document shape is unchanged — the hub's strict instruction-set schema
        keeps refusing unknown fields, so a scope cannot be smuggled inside it
        (§4.4). With neither param the call is exactly today's public
        publication.

        No client-side timeout, deliberately. The hub reviews the submission with a
        model before it accepts it (two attempts at 20s each is a legitimate
        duration), and a cutoff on a MUTATING request would leave the hub finishing
        a publication the caller has walked away from — the next attempt then sees
        its own name taken by the row that landed. A transport failure still
        surfaces as an :class:`APIError`; it is only the caller's own impatience
        that is not allowed to cancel the request.

        The COMMIT half of the preview protocol (p2p3 §4): with ``preview_token``
        set, this same route commits the previewed document — the server verifies
        these bytes against the pin and skips its transform — and
        ``accept_unresolved`` carries the preview's ``u``-ids (ids, never values) in
        the acknowledgement header. ``moderation_allowance`` adds the P1 consent
        query parameter (org targets only; a preview route refuses it because
        consent is confirmed at the commit). All three default to ``None``; with
        none set the request is byte-identical to what this method sent before the
        parameters existed.

        Args:
            document: The instruction-set document to publish.
            visibility: ``"org"`` to publish into an organization workspace;
                omit (or ``"public"``) for the public hub.
            tenant_id: The organization tenant to publish into; required with
                ``visibility="org"`` and refused without it.
            preview_token: The pin a preview issued (``None`` publishes without
                one; the server then runs its check and may refuse
                ``generalization_required``).
            accept_unresolved: The preview's unresolved ids to acknowledge, in
                order (``None`` acknowledges nothing).
            moderation_allowance: The consent-text version for an org-internal
                publish; only meaningful with ``visibility="org"``.

        Returns:
            The hub's publication result (``agent_id``, ``name``, ``version``,
            ``document_version`` and the review that admitted it).

        Raises:
            APIError: When the hub refuses the publication. ``code`` and
                ``details`` carry the hub's machine-readable refusal (contract
                §2.4) — ``name_taken``, ``name_reserved_builtin``,
                ``moderation_rejected``, ``moderation_unavailable``,
                ``invalid_instruction_set``, ``payload_too_large``, plus the commit
                family's ``generalization_required``, ``preview_mismatch``,
                ``preview_expired``, ``preview_stale`` and
                ``generalization_unresolved`` — so the caller can render a
                different next step for each without reading prose.
            RuntimeError: When no API key is configured for this client.
            ValueError: When ``visibility``/``tenant_id`` do not form a valid
                target (§4.4's rule, refused before the request is sent).
        """
        url = f"{self.base_url}/agents/publish"
        headers = self._get_headers(content_type="application/json")
        headers.update(self._preview_commit_headers(preview_token, accept_unresolved))
        params = org_target_params(visibility, tenant_id)
        if moderation_allowance is not None:
            params[MODERATION_ALLOWANCE_PARAM] = moderation_allowance
        try:
            response = requests.post(
                url, headers=headers, json=dict(document), params=params, allow_redirects=False
            )
            response.raise_for_status()
            self._refuse_redirect(response)
        except requests.exceptions.RequestException as e:
            raise api_error_from_response(
                e.response,
                fallback_message="Could not publish the agent to the Radient Agent Hub",
                secrets=self._credential_values(),
            ) from e
        return self._publication_result(response, action="publish the agent")

    def republish_agent_instruction_set(
        self,
        agent_id: str,
        document: Mapping[str, Any],
        *,
        visibility: Optional[str] = None,
        tenant_id: Optional[str] = None,
        preview_token: Optional[str] = None,
        accept_unresolved: Optional[Sequence[str]] = None,
        moderation_allowance: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Update an already-published agent with a new instruction-set document.

        Only the account that published the listing may: the hub answers
        ``403 not_owner`` for anyone else, with that code carrying the reason.

        Organization sharing (§4.4): ``visibility="org"`` with the target
        ``tenant_id`` updates a listing in an organization's private workspace,
        with the same rules the publish path applies. The target rides on QUERY
        PARAMS and the document shape is unchanged — the hub's strict schema
        keeps refusing unknown fields, so a scope cannot be smuggled inside it —
        and without either param the call is today's public republish exactly.

        The commit half of the preview protocol is identical to
        :meth:`publish_agent_instruction_set`: ``preview_token``,
        ``accept_unresolved`` and ``moderation_allowance`` ride exactly as they do
        there, and with all three ``None`` the request is byte-identical to
        today's.

        Args:
            agent_id: The id of the HUB listing to update (not a local agent id;
                the local registry keeps no link to the listing a row was
                published as, so the caller names it).
            document: The instruction-set document to send.
            visibility: ``"org"`` to update inside an organization workspace;
                omit (or ``"public"``) for the public hub.
            tenant_id: The organization whose workspace to update in; required
                with ``visibility="org"`` and invalid without it.
            preview_token: The pin a preview issued for THIS listing and target.
            accept_unresolved: The preview's unresolved ids to acknowledge.
            moderation_allowance: The consent-text version for an org-internal
                republish; only meaningful with ``visibility="org"``.

        Returns:
            The hub's publication result for the updated listing.

        Raises:
            APIError: As :meth:`publish_agent_instruction_set`, plus
                ``not_owner`` (403) and ``agent_not_found`` (404).
            RuntimeError: When no API key is configured for this client.
            ValueError: When ``visibility``/``tenant_id`` do not form a valid
                target (§4.4's rule, refused before the request is sent).
        """
        url = f"{self.base_url}/agents/{agent_id}/publish"
        headers = self._get_headers(content_type="application/json")
        headers.update(self._preview_commit_headers(preview_token, accept_unresolved))
        params = org_target_params(visibility, tenant_id)
        if moderation_allowance is not None:
            params[MODERATION_ALLOWANCE_PARAM] = moderation_allowance
        try:
            response = requests.put(
                url, headers=headers, json=dict(document), params=params, allow_redirects=False
            )
            response.raise_for_status()
            self._refuse_redirect(response)
        except requests.exceptions.RequestException as e:
            raise api_error_from_response(
                e.response,
                fallback_message="Could not update the agent on the Radient Agent Hub",
                secrets=self._credential_values(),
            ) from e
        return self._publication_result(response, action="update the agent")

    def _preview_commit_headers(
        self, preview_token: Optional[str], accept_unresolved: Optional[Sequence[str]]
    ) -> Dict[str, str]:
        """The two commit headers a publish call may carry, or nothing at all.

        Split out so the three publish methods add them identically, and so the
        ``None``/``None`` case is provably an EMPTY dict — the default every
        caller that does not use the preview protocol depends on (the request it
        produces must stay byte-identical to the pre-preview wire).
        """
        headers: Dict[str, str] = {}
        if preview_token:
            headers[PREVIEW_TOKEN_HEADER] = preview_token
        if accept_unresolved:
            headers[PREVIEW_ACCEPT_HEADER] = ",".join(str(entry) for entry in accept_unresolved)
        return headers

    def _preview_request(
        self,
        method: str,
        url: str,
        document: Mapping[str, Any],
        *,
        params: Dict[str, str],
        fallback_message: str,
    ) -> Dict[str, Any]:
        """The one request behind all four preview methods (p2p3 §4.1).

        WHY THE ENVELOPE: the preview body is ``{preview_version, document}`` and
        not the bare document (design D5). The version field is how a future
        envelope is refused by name instead of half-understood, and the wrapper is
        what lets the pin ride beside the document without either becoming a
        document field — the write decoder refuses unknown fields, so a token
        inside the document would be a 422 rather than a mechanism.

        WHY THE TIMEOUT: a preview is a paid, NON-mutating model call; unlike a
        publish, nothing lands if the caller gives up, so this side may bound itself.
        The budget is resolved per call (:func:`resolve_preview_timeout_seconds`,
        ``LOCAL_OPERATOR_RADIENT_PREVIEW_TIMEOUT_SECONDS``) over
        :data:`PREVIEW_TIMEOUT_DEFAULT_SECONDS`, because the transform is not a fixed
        cost: the original 60 s figure priced one 25 s attempt, and a team document
        big enough for the generalizer to walk takes minutes, so a client-side cut-off
        discards a preview the hub completed. Running out raises
        :func:`preview_timeout_error`, which names the variable and a larger budget --
        never the generic fallback. Commits keep their no-timeout stance: a commit the
        caller abandoned may still be landing on the hub.

        WHY NO REDIRECTS: same rule as every org call (S-2 of the security
        review) — a redirect to another origin would carry the credential with it;
        the response is refused rather than followed.

        ``params`` arrives already computed: the AGENT family targets with
        ``org_target_params`` and the TEAM family with ``team_target_params``
        (whose lone-tenant spelling differs), so the two cannot disagree with
        their own write routes about what a target means.
        """
        headers = self._get_headers(content_type="application/json")
        envelope: Dict[str, Any] = {
            "preview_version": PREVIEW_ENVELOPE_VERSION,
            "document": dict(document),
        }
        budget = resolve_preview_timeout_seconds()
        try:
            response = requests.request(
                method,
                url,
                headers=headers,
                json=envelope,
                params=params,
                timeout=budget,
                allow_redirects=False,
            )
            response.raise_for_status()
            self._refuse_redirect(response)
        except requests.exceptions.RequestException as e:
            # A READ timeout means the hub was reached and did not answer inside the
            # budget -- the case the knob exists for. A CONNECT timeout never got there
            # (refused, unreachable, DNS), so the budget is not what ran out and the
            # "raise it" advice would send the caller to a knob that cannot help; it keeps
            # the generic message. ConnectTimeout subclasses Timeout, so it has to be
            # excluded by name rather than by except-clause ordering.
            if isinstance(e, requests.exceptions.Timeout) and not isinstance(
                e, requests.exceptions.ConnectTimeout
            ):
                raise preview_timeout_error(budget) from e
            raise api_error_from_response(
                e.response,
                fallback_message=fallback_message,
                secrets=self._credential_values(),
            ) from e
        return self._publication_result(response, action="preview the publication")

    def preview_publish_agent_instruction_set(
        self,
        document: Mapping[str, Any],
        *,
        visibility: Optional[str] = None,
        tenant_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Preview a new agent publication (``POST /agents/publish/preview``).

        Runs the hub's reference transform and returns the generalized document
        plus the change list and the commit pin — and publishes NOTHING. The
        review has not run at this point (``review: "not_run"``): it runs at the
        commit, on exactly the bytes this returned.

        Returns the hub's preview object: ``status`` (``ready`` | ``needs_ack`` |
        ``unchanged``), ``document`` (the exact bytes a commit must send back),
        ``changes`` (values → placeholders, with occurrence counts), ``unresolved``
        (flagged values with ``u``-ids), ``advisories``, ``resolution`` and
        ``pin`` (token, expiry, header names, accept ids).

        A server without the preview routes answers 404 — the caller treats that
        as "old server" and falls back to a plain publication.

        Raises:
            APIError: When the hub refuses the preview (``invalid_preview_request``,
                ``invalid_instruction_set``, ``rate_limited``,
                ``moderation_unavailable``); a 404 means the route is absent.
            ValueError: When the target is malformed (refused locally).
        """
        url = f"{self.base_url}/agents/publish/preview"
        return self._preview_request(
            "POST",
            url,
            document,
            params=org_target_params(visibility, tenant_id),
            fallback_message="Could not preview the agent publication",
        )

    def preview_republish_agent_instruction_set(
        self,
        agent_id: str,
        document: Mapping[str, Any],
        *,
        visibility: Optional[str] = None,
        tenant_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Preview a republish of an existing agent listing (``PUT /agents/:id/publish/preview``).

        The republish twin of :meth:`preview_publish_agent_instruction_set`; its
        ``resolution`` reports what the submission would remove from the
        published copy (v1 overwrite: every published-only unit is a first-class
        removal the publisher confirms). The route runs the same authorization as
        the write it fronts — a non-member org preview answers the same 404 the
        write would, before any transform spend.
        """
        url = f"{self.base_url}/agents/{agent_id}/publish/preview"
        return self._preview_request(
            "PUT",
            url,
            document,
            params=org_target_params(visibility, tenant_id),
            fallback_message="Could not preview the agent republish",
        )

    def preview_publish_team_document(
        self,
        document: Mapping[str, Any],
        *,
        visibility: Optional[str] = None,
        tenant_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Preview a new team publication (``POST /teams/publish/preview``).

        The team preview is its own route family and uses the TEAM target rules
        (:func:`team_target_params`). A public target with a non-empty
        ``project`` is refused 422 ``invalid_team_document`` at this point, by
        design: the refusal is a cheap deterministic check that must run BEFORE
        the paid transform, so a public publisher is never billed for a document
        that cannot land.
        """
        url = f"{self.base_url}/teams/publish/preview"
        return self._preview_request(
            "POST",
            url,
            document,
            params=team_target_params(visibility, tenant_id),
            fallback_message="Could not preview the team publication",
        )

    def preview_republish_team_document(
        self,
        team_id: str,
        document: Mapping[str, Any],
        *,
        visibility: Optional[str] = None,
        tenant_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Preview a republish of an existing team (``PUT /teams/:id/publish/preview``).

        The pin this issues is bound to this team, this route kind and this
        target; committing it anywhere else answers 409 ``preview_expired``.
        """
        url = f"{self.base_url}/teams/{team_id}/publish/preview"
        return self._preview_request(
            "PUT",
            url,
            document,
            params=team_target_params(visibility, tenant_id),
            fallback_message="Could not preview the team republish",
        )

    def check_agent_name_availability(self, name: str) -> Dict[str, Any]:
        """Ask the hub whether a name can be published, before submitting one.

        Public on the hub — no API key — and advisory: it is answered from a point
        lookup, so a name reported available can still be taken by the time the
        publication lands. It exists so the desktop app can say "already
        published" while the user types rather than after they submit.

        Args:
            name: The name as the user typed it (the hub trims and normalises).

        Returns:
            ``{name, name_key, available, code?, details?}``. A name that cannot be
            published is a SUCCESSFUL answer: the question was "is this available",
            and ``available: false`` answers it, with ``code`` saying why
            (``name_taken`` / ``name_reserved_builtin``). The hub returns it as an
            error only when the name itself breaks the name rules.

        Raises:
            APIError: When the hub refuses the request itself (an illegal name, or a
                hub failure).
        """
        url = f"{self.base_url}/agent-name-availability"
        headers = self._get_headers(content_type="application/json", require_api_key=False)
        try:
            response = requests.get(url, headers=headers, params={"name": name})
            response.raise_for_status()
        except requests.exceptions.RequestException as e:
            raise api_error_from_response(
                e.response,
                fallback_message="Could not check the agent name on the Radient Agent Hub",
                secrets=self._credential_values(),
            ) from e
        return self._publication_result(response, action="check the agent name")

    def _publication_result(self, response: requests.Response, *, action: str) -> Dict[str, Any]:
        """Unwrap the hub's ``{msg, result}`` envelope around a publication response.

        The envelope is the hub's API-wide response shape, so a successful call that
        does not carry one means something other than the hub answered. That is
        reported as an :class:`APIError` WITHOUT the body: a response shape we do not
        recognise is exactly the case where the body may be someone else's HTML or
        an echo of the request, and neither belongs in a user-facing message.

        Args:
            response: The successful response.
            action: What the caller was trying to do, for the message.

        Returns:
            The ``result`` object.

        Raises:
            APIError: When the response is not the hub's envelope.
        """
        try:
            body = response.json()
        except ValueError:
            body = None
        if not isinstance(body, dict) or not isinstance(body.get("result"), dict):
            raise APIError(
                "The Radient Agent Hub returned an unrecognised response while trying "
                f"to {action} (HTTP {response.status_code}).",
                status_code=response.status_code,
            )
        return body["result"]

    # ------------------------------------------------------------------
    # Organization sharing (design §8.3): memberships and org-scoped hub reads.
    # Every method here requires a PERSON's bearer -- the stored Radient OAuth
    # access token -- never an application key (§2.2). The client sends whatever
    # credential it was constructed with; the CLI resolves the OAuth row for
    # these calls through ``providers/radient_credentials.py``.
    # ------------------------------------------------------------------

    def list_memberships(self) -> List[Dict[str, Any]]:
        """The signed-in account's organization memberships (``GET /me/memberships``).

        The org switcher's read (§4.1): a person's call, authenticated with the
        stored Radient OAuth access token (§8.3), and a membership the account
        no longer holds is simply absent. Each entry carries ``tenant_id``,
        ``tenant_name``, ``role``, ``status``, ``is_home`` and the tenant plan
        summary (``status``/``seats``).

        Returns:
            The ``memberships`` array, in the hub's order. No memberships is an
            empty list, not an error.

        Raises:
            APIError: When the hub refuses -- 401 for a missing or expired
                login, which the caller renders as the re-login remedy.
        """
        url = f"{self.base_url}/me/memberships"
        headers = self._get_headers(content_type="application/json")
        try:
            response = requests.get(url, headers=headers, allow_redirects=False, timeout=30)
            response.raise_for_status()
            self._refuse_redirect(response)
        except requests.exceptions.RequestException as e:
            raise api_error_from_response(
                e.response,
                fallback_message="Could not list your Radient organization memberships",
                secrets=self._credential_values(),
            ) from e
        result = self._publication_result(response, action="list your organization memberships")
        memberships = result.get("memberships")
        return list(memberships) if isinstance(memberships, list) else []

    # -- Radient Guard (Guard RFC v0.9 §5, slice L2a) ----------------------
    #
    # WHO CALLS THESE. Only ``local_operator.guard.consent``: ``guard_status``
    # from ``check_point``, which returns before constructing any client for an
    # account with no Team (or Team trial) membership in the locally cached
    # ``/me/memberships`` record -- a non-Team install makes ZERO ``/v1/guard/*``
    # requests; ``guard_grant`` only from inside an ``admit_increasing``-admitted
    # accept; ``guard_revoke`` from the member's own revoke. The server half
    # (agent-server A2) is not built yet; the shapes are the ones
    # ``guard/consent.py``'s module docstring fixes for A2 to pin.
    #
    # NO ``Origin`` HEADER, NO REDIRECTS. ``POST /v1/guard/consents`` refuses any
    # request carrying a browser ``Origin`` (§5.2.7); ``requests`` sends none,
    # and redirects are refused so the person's bearer is never re-sent.

    def _guard_call(
        self,
        method: str,
        path: str,
        *,
        action: str,
        stop_epoch: int | None = None,
        on_body_handoff: Callable[[], None] | None = None,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        url = f"{self.base_url}/guard/{path}"
        headers = self._get_headers(content_type="application/json")
        if on_body_handoff is not None and "json" in kwargs:
            # The Guard dispatch gate must be released when the BODY is handed to
            # the transport, not when the response arrives. ``requests`` offers no
            # such event for ``json=``, so send the identical bytes through an
            # iterable that reports its own exhaustion (Content-Length is kept via
            # ``__len__``, so the wire is unchanged).
            kwargs["data"] = _HandoffBody(
                json.dumps(kwargs.pop("json"), allow_nan=False).encode("utf-8"), on_body_handoff
            )
        if stop_epoch is not None:
            headers["Radient-Guard-Epoch"] = str(stop_epoch)
        try:
            response = requests.request(
                method, url, headers=headers, allow_redirects=False, timeout=30, **kwargs
            )
            self._refuse_redirect(response)
            response.raise_for_status()
        except requests.exceptions.RequestException as e:
            raise api_error_from_response(
                e.response,
                fallback_message=f"Could not {action}",
                secrets=self._credential_values(),
            ) from e
        if stop_epoch is not None:
            # A committed stop answers 200 with a nested result. The older
            # flat-body fallback is not evidence, nor is an ambiguous JSON echo.
            if response.status_code != 200:
                return {}
            try:
                body = response.json(
                    object_pairs_hook=self._guard_stop_json_object,
                    parse_constant=self._guard_stop_invalid_constant,
                )
            except ValueError:
                return {}
            result = body.get("result") if isinstance(body, dict) else None
            return result if isinstance(result, dict) else {}
        try:
            body = response.json()
        except ValueError:
            return {}
        if isinstance(body, dict) and isinstance(body.get("result"), dict):
            return body["result"]
        return body if isinstance(body, dict) else {}

    @staticmethod
    def _guard_stop_json_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        parsed = dict(pairs)
        if len(parsed) != len(pairs):
            raise ValueError("ambiguous Guard stop response")
        return parsed

    @staticmethod
    def _guard_stop_invalid_constant(_: str) -> Any:
        raise ValueError("invalid Guard stop response")

    def guard_status(
        self,
        tenant_id: str,
        *,
        install_id: str | None = None,
        offers: Sequence[str] | None = None,
    ) -> Dict[str, Any]:
        """``GET /v1/guard/status?tenant=[&install_id=][&offers=]``: ``{status, prompt?, ...}``.

        ``install_id`` is optional on the wire (agent-server A2): with it the
        server answers per (account, tenant, install) and can offer a
        ``new_device`` prompt; without it, per account. ``offers`` advertises
        recognized client optional-card rendering capabilities (never a grant).
        """

        params = {"tenant": tenant_id}
        if install_id:
            # Only this install can receive signed cards and prospective witnesses.
            # Legacy servers ignore the additive negotiation, never infer a grant.
            params["install_id"] = install_id
        if offers:
            # Deduplicate while preserving deterministic caller order; never send
            # unrecognized or blank tokens (RFC 433f0efb §2).
            seen: set[str] = set()
            clean_offers: list[str] = []
            for raw_token in offers:
                token = str(raw_token).strip()
                if token and token not in seen:
                    seen.add(token)
                    clean_offers.append(token)
            if clean_offers:
                params["offers"] = ",".join(clean_offers)
        return self._guard_call("GET", "status", action="read Radient Guard status", params=params)

    def guard_grant(self, envelope: Mapping[str, Any]) -> Dict[str, Any]:
        """``POST /v1/guard/consents``: the ONE install-key-signed enrol+grant request."""

        return self._guard_call(
            "POST", "consents", action="record your Radient Guard answer", json=dict(envelope)
        )

    def guard_ingest(
        self,
        envelope: Mapping[str, Any],
        *,
        on_body_handoff: Callable[[], None] | None = None,
    ) -> Dict[str, Any]:
        """``POST /v1/guard/ingest``: one install-key-signed batch (v2 work-only contract)."""

        return self._guard_call(
            "POST",
            "ingest",
            action="send Radient Guard stats",
            on_body_handoff=on_body_handoff,
            json=dict(envelope),
        )

    def guard_ingest_v2(self, envelope: Mapping[str, Any]) -> Dict[str, Any]:
        """``POST /v1/guard/ingest``: work-only v2 install-key-signed batch."""

        return self.guard_ingest(envelope)

    def guard_ingest_traces(
        self,
        envelope: Mapping[str, Any],
        *,
        on_body_handoff: Callable[[], None] | None = None,
    ) -> Dict[str, Any]:
        """``POST /v1/guard/traces``: work-only v2 install-key-signed trace batch."""

        return self._guard_call(
            "POST",
            "traces",
            action="send Radient Guard traces",
            on_body_handoff=on_body_handoff,
            json=dict(envelope),
        )

    def guard_create_report_action_v2(self, envelope: Mapping[str, Any]) -> Dict[str, Any]:
        """``POST /v1/guard/report-actions``: create a pending settings one-shot report action."""

        return self._guard_call(
            "POST",
            "report-actions",
            action="create a Radient Guard report action",
            json=dict(envelope),
        )

    def guard_consume_report_action_v2(self, envelope: Mapping[str, Any]) -> Dict[str, Any]:
        """``POST /v1/guard/report-actions/consume``: consume a pending report action atomically."""

        return self._guard_call(
            "POST",
            "report-actions/consume",
            action="send a Radient Guard report",
            json=dict(envelope),
        )

    def guard_create_insights_receipt(self, tenant_id: str) -> Dict[str, Any]:
        """``POST /v1/guard/insights-receipts``: mint a short-lived admin insights handoff URL."""

        return self._guard_call(
            "POST",
            "insights-receipts",
            action="open Radient Guard insights",
            json={"tenant_id": tenant_id},
        )

    def get_guard_me_insights(
        self,
        tenant_id: str,
        *,
        from_day: str | None = None,
        to_day: str | None = None,
        workflow_class: str | None = None,
    ) -> Dict[str, Any]:
        """``GET /v1/guard/me/insights``: caller's own Guard usage, health, and advisories."""

        params: dict[str, Any] = {"tenant_id": tenant_id}
        if from_day:
            params["from"] = from_day
        if to_day:
            params["to"] = to_day
        if workflow_class:
            params["workflow_class"] = workflow_class
        return self._guard_call(
            "GET",
            "me/insights",
            action="read your Radient Guard insights",
            params=params,
        )

    def get_guard_insights_usage(
        self,
        tenant_id: str,
        *,
        from_day: str | None = None,
        to_day: str | None = None,
        account_id: str | None = None,
        model: str | None = None,
        provider: str | None = None,
        harness: str | None = None,
        effort: str | None = None,
        team: str | None = None,
        workflow_class: str | None = None,
    ) -> Dict[str, Any]:
        """``GET /v1/guard/insights/usage``: admin model, harness, and team adoption view (Q2)."""

        # Closed server query grammar (agent-server usageFixedParams): wire keys are
        # ``model_id`` and ``team_label`` (not ``model``/``team``); unknown keys 400.
        params: dict[str, Any] = {"tenant_id": tenant_id}
        if from_day:
            params["from"] = from_day
        if to_day:
            params["to"] = to_day
        if account_id:
            params["account_id"] = account_id
        if model:
            params["model_id"] = model
        if provider:
            params["provider"] = provider
        if harness:
            params["harness"] = harness
        if effort:
            params["effort"] = effort
        if team:
            params["team_label"] = team
        if workflow_class:
            params["workflow_class"] = workflow_class
        return self._guard_call(
            "GET",
            "insights/usage",
            action="read Radient Guard usage and adoption insights",
            params=params,
        )

    def get_guard_insights_security_events(
        self,
        tenant_id: str,
        *,
        from_day: str | None = None,
        to_day: str | None = None,
        event_type: str | None = None,
        severity: str | None = None,
        guardrail_id: str | None = None,
        account_id: str | None = None,
        harness: str | None = None,
        team: str | None = None,
        model: str | None = None,
        limit: int | None = None,
    ) -> Dict[str, Any]:
        """``GET /v1/guard/insights/security-events``: admin credential/guardrail events (Q1)."""

        params: dict[str, Any] = {"tenant_id": tenant_id}
        if from_day:
            params["from"] = from_day
        if to_day:
            params["to"] = to_day
        if event_type:
            params["event_type"] = event_type
        if severity:
            params["severity"] = severity
        if guardrail_id:
            params["guardrail_id"] = guardrail_id
        if account_id:
            params["account_id"] = account_id
        if harness:
            params["harness"] = harness
        if team:
            params["team_label"] = team
        if model:
            params["model_id"] = model
        if limit is not None:
            params["limit"] = int(limit)
        return self._guard_call(
            "GET",
            "insights/security-events",
            action="read Radient Guard security events",
            params=params,
        )

    def get_guard_insights_notification_rules(
        self,
        tenant_id: str,
    ) -> Dict[str, Any]:
        """``GET /v1/guard/insights/notification-rules``: admin security alert broadcast rules."""

        return self._guard_call(
            "GET",
            "insights/notification-rules",
            action="read Radient Guard notification rules",
            params={"tenant_id": tenant_id},
        )

    def get_guard_insights_diagnostics(
        self,
        tenant_id: str,
        *,
        from_day: str | None = None,
        to_day: str | None = None,
        account_id: str | None = None,
        harness: str | None = None,
        team: str | None = None,
        cursor: str | None = None,
    ) -> Dict[str, Any]:
        """``GET /v1/guard/insights/diagnostics``: admin harness health & advisories (Q3)."""

        params: dict[str, Any] = {"tenant_id": tenant_id}
        if from_day:
            params["from"] = from_day
        if to_day:
            params["to"] = to_day
        if account_id:
            params["account_id"] = account_id
        if harness:
            params["harness"] = harness
        if team:
            params["team"] = team
        if cursor is not None:
            if not is_valid_guard_cursor(cursor):
                raise ValueError("Invalid Guard cursor")
            params["cursor"] = cursor
        return self._guard_call(
            "GET",
            "insights/diagnostics",
            action="read Radient Guard diagnostics and advisories",
            params=params,
        )

    def get_guard_insights_traces(
        self,
        tenant_id: str,
        *,
        from_day: str | None = None,
        to_day: str | None = None,
        account_id: str | None = None,
        model: str | None = None,
        provider: str | None = None,
        harness: str | None = None,
        effort: str | None = None,
        team: str | None = None,
        workflow_class: str | None = None,
        outcome: str | None = None,
        limit: int | None = None,
        cursor: str | None = None,
    ) -> Dict[str, Any]:
        """``GET /v1/guard/insights/traces``: admin work-session traces & latency breakdown."""

        # Closed server query grammar (agent-server tracesFixedParams): wire keys are
        # ``model_id`` and ``team_label`` (not ``model``/``team``); unknown keys 400.
        # ``cursor`` is the opaque ``next_cursor`` from a previous page (validated
        # locally first), and ``model_id=unknown`` / ``provider=unknown`` select the
        # rows whose model/provider is empty (the unknown/unknown bucket).
        params: dict[str, Any] = {"tenant_id": tenant_id}
        if from_day:
            params["from"] = from_day
        if to_day:
            params["to"] = to_day
        if account_id:
            params["account_id"] = account_id
        if model:
            params["model_id"] = model
        if provider:
            params["provider"] = provider
        if harness:
            params["harness"] = harness
        if effort:
            params["effort"] = effort
        if team:
            params["team_label"] = team
        if workflow_class:
            params["workflow_class"] = workflow_class
        if outcome is not None:
            from local_operator.guard.activity import TERMINAL_STATES

            if not isinstance(outcome, str) or outcome not in TERMINAL_STATES:
                raise ValueError("Invalid Guard trace outcome")
            params["outcome"] = outcome
        if limit is not None:
            params["limit"] = int(limit)
        if cursor is not None:
            if not is_valid_guard_cursor(cursor):
                raise ValueError("Invalid Guard cursor")
            params["cursor"] = cursor
        return self._guard_call(
            "GET",
            "insights/traces",
            action="read Radient Guard traces",
            params=params,
        )

    def get_guard_me_advisory_history(
        self,
        tenant_id: str,
        *,
        status: str | None = None,
        advisory_code: str | None = None,
        limit: int | None = None,
    ) -> Dict[str, Any]:
        """``GET /v1/guard/me/advisories/history``: caller's personal advisory states & history."""

        params: dict[str, Any] = {"tenant_id": tenant_id}
        if status:
            params["status"] = status
        if advisory_code:
            params["advisory_code"] = advisory_code
        if limit is not None:
            if isinstance(limit, bool) or not isinstance(limit, int):
                raise ValueError("limit must be an integer")
            params["limit"] = limit
        return self._guard_call(
            "GET",
            "me/advisories/history",
            action="read your Radient Guard advisory history",
            params=params,
        )

    def get_guard_insights_advisory_history(
        self,
        tenant_id: str,
        *,
        scope: str | None = None,
        status: str | None = None,
        advisory_code: str | None = None,
        target_account_id: str | None = None,
        limit: int | None = None,
    ) -> Dict[str, Any]:
        """``GET /v1/guard/insights/advisories/history``: admin advisory states & audit history."""

        params: dict[str, Any] = {"tenant_id": tenant_id}
        if scope:
            params["scope"] = scope
        if status:
            params["status"] = status
        if advisory_code:
            params["advisory_code"] = advisory_code
        if target_account_id:
            params["target_account_id"] = target_account_id
        if limit is not None:
            if isinstance(limit, bool) or not isinstance(limit, int):
                raise ValueError("limit must be an integer")
            params["limit"] = limit
        return self._guard_call(
            "GET",
            "insights/advisories/history",
            action="read Radient Guard advisory history",
            params=params,
        )

    def update_guard_me_advisory_state(
        self,
        tenant_id: str,
        *,
        advisory_code: str,
        status: str,
        note: str | None = None,
        snooze_days: int | None = None,
    ) -> Dict[str, Any]:
        """``PUT /v1/guard/me/advisories/state``: update caller's personal advisory state."""

        payload: dict[str, Any] = {
            "tenant_id": tenant_id,
            "advisory_code": advisory_code,
            "status": status,
        }
        if note is not None:
            payload["note"] = note
        if snooze_days is not None:
            if isinstance(snooze_days, bool) or not isinstance(snooze_days, int):
                raise ValueError("snooze_days must be an integer")
            payload["snooze_days"] = snooze_days
        return self._guard_call(
            "PUT",
            "me/advisories/state",
            action="update your Radient Guard advisory state",
            json=payload,
        )

    def update_guard_insights_advisory_state(
        self,
        tenant_id: str,
        *,
        scope: str,
        advisory_code: str,
        status: str,
        target_account_id: str | None = None,
        note: str | None = None,
        snooze_days: int | None = None,
    ) -> Dict[str, Any]:
        """``PUT /v1/guard/insights/advisories/state``: admin org/member advisory state."""

        payload: dict[str, Any] = {
            "tenant_id": tenant_id,
            "scope": scope,
            "advisory_code": advisory_code,
            "status": status,
        }
        if target_account_id:
            payload["target_account_id"] = target_account_id
        if note is not None:
            payload["note"] = note
        if snooze_days is not None:
            if isinstance(snooze_days, bool) or not isinstance(snooze_days, int):
                raise ValueError("snooze_days must be an integer")
            payload["snooze_days"] = snooze_days
        return self._guard_call(
            "PUT",
            "insights/advisories/state",
            action="update Radient Guard advisory state",
            json=payload,
        )

    def guard_revoke(self, tenant_id: str, *, namespace_epoch: int | None = None) -> Dict[str, Any]:
        """JWT-only tenant stop. A bound action must keep its original epoch on retries."""

        # The direct route accepts one canonical positive decimal in the server's
        # signed 64-bit range. This hint is a refusal fence, never authentication.
        if namespace_epoch is not None and (
            type(namespace_epoch) is not int or not 1 <= namespace_epoch < (1 << 63)
        ):
            raise ValueError("invalid Guard stop epoch")
        return self._guard_call(
            "POST",
            "consents/revoke",
            action="stop sharing Radient Guard stats",
            stop_epoch=namespace_epoch,
            json={"tenant": tenant_id},
        )

    def team_trial_eligibility(self) -> Dict[str, Any]:
        """``GET /v1/team-trial/eligibility``: ``{eligible, reason, trial_days}``.

        The Radient Guard non-Team card's only read (Guard RFC v0.9 §14',
        §0.13). The desktop backend proxies the same route
        (``server/routes/desktop_radient.py`` ``team_trial.eligibility``); the
        TUI reads it directly as the signed-in person. Not a ``/v1/guard/*``
        call, and it writes nothing.
        """
        url = f"{self.base_url}/team-trial/eligibility"
        headers = self._get_headers(content_type="application/json")
        try:
            response = requests.get(url, headers=headers, allow_redirects=False, timeout=30)
            self._refuse_redirect(response)
            response.raise_for_status()
        except requests.exceptions.RequestException as e:
            raise api_error_from_response(
                e.response,
                fallback_message="Could not read Radient Team trial eligibility",
                secrets=self._credential_values(),
            ) from e
        try:
            body = response.json()
        except ValueError:
            return {}
        if isinstance(body, dict) and isinstance(body.get("result"), dict):
            return body["result"]
        return body if isinstance(body, dict) else {}

    def list_org_agents(
        self, tenant_id: str, *, page: int = 1, per_page: int = 20, archived: bool = False
    ) -> Dict[str, Any]:
        """List an organization's shared agents (``GET /tenants/:tenantid/agents``).

        The org workspace's list (§4.4): member+ with an active plan (an owner
        is excepted, §3.2). The route lists exactly one namespace, so
        ``visibility=org`` is sent explicitly -- ``public`` there is invalid
        input, never a fallback that would silently answer a different question.

        Returns:
            The paginated result: ``records`` (ag listings without the
            instruction body) plus ``page``/``per_page``/``total_pages``/
            ``total_records`` -- the same envelope the public hub list uses.

        Raises:
            APIError: When the hub refuses (401 no login; 403
                ``not_a_member``/``insufficient_role``/``team_plan_required``;
                400 bad input).
        """
        url = f"{self.base_url}/tenants/{tenant_id}/agents"
        headers = self._get_headers(content_type="application/json")
        params: Dict[str, Any] = {"visibility": "org", "page": page, "per_page": per_page}
        if archived:
            # Opt-in only: absent means the active rows, exactly as before.
            params["archived"] = "true"
        try:
            response = requests.get(
                url,
                headers=headers,
                params=params,
                allow_redirects=False,
                timeout=30,
            )
            response.raise_for_status()
            self._refuse_redirect(response)
        except requests.exceptions.RequestException as e:
            raise api_error_from_response(
                e.response,
                fallback_message="Could not list the organization's shared agents",
                secrets=self._credential_values(),
            ) from e
        return self._publication_result(response, action="list the organization's shared agents")

    def list_org_teams(self, tenant_id: str, *, archived: bool = False) -> List[Dict[str, Any]]:
        """List an organization's shared teams (``GET /tenants/:tenantid/teams``).

        Member+ with an active plan, like the org agent list (§4.5). List rows
        omit the team brief (``instructions``); :meth:`get_team` is the pull
        path that carries it. ``archived=True`` asks for the archived-only page
        (``?archived=true``); the default stays the active-only list.

        Returns:
            The ``teams`` array; no teams is an empty list, not an error.

        Raises:
            APIError: When the hub refuses (401/403, §2.2's frozen vocabulary).
        """
        url = f"{self.base_url}/tenants/{tenant_id}/teams"
        headers = self._get_headers(content_type="application/json")
        extra: Dict[str, Any] = {"params": {"archived": "true"}} if archived else {}
        try:
            response = requests.get(
                url, headers=headers, allow_redirects=False, timeout=30, **extra
            )
            response.raise_for_status()
            self._refuse_redirect(response)
        except requests.exceptions.RequestException as e:
            raise api_error_from_response(
                e.response,
                fallback_message="Could not list the organization's shared teams",
                secrets=self._credential_values(),
            ) from e
        result = self._publication_result(response, action="list the organization's shared teams")
        teams = result.get("teams")
        return list(teams) if isinstance(teams, list) else []

    def list_org_skills(self, tenant_id: str, *, archived: bool = False) -> List[Dict[str, Any]]:
        """List an organization's shared skills (``GET /tenants/:tenantid/skills``).

        The skill sibling of :meth:`list_org_teams`, and the read the org
        catalogue (``hub_org.catalogue``) needs to show a member every kind the
        organization shares in one place. Member+ with an active plan. The
        envelope is ``{skills, sync_contract}`` with NO pagination (agent-server
        ``SkillsResponse``: the tenant list follows the tenant-teams
        convention), and list rows omit ``files`` -- :meth:`get_skill` is the
        pull path that carries them. A bundle row carries its ``bundle``
        identity on the list form too, which is how the catalogue can tell a
        bundle-form skill from a document-form one without a detail read.

        Returns:
            The ``skills`` array; no skills is an empty list, not an error.

        Raises:
            APIError: When the hub refuses (401/403, §2.2's frozen vocabulary).
        """
        url = f"{self.base_url}/tenants/{tenant_id}/skills"
        headers = self._get_headers(content_type="application/json")
        extra: Dict[str, Any] = {"params": {"archived": "true"}} if archived else {}
        try:
            # This list now shares the private discovery worker and lock with
            # teams and agents. Use the same request budget as those lists.
            response = requests.get(
                url, headers=headers, allow_redirects=False, timeout=30, **extra
            )
            response.raise_for_status()
            self._refuse_redirect(response)
        except requests.exceptions.RequestException as e:
            raise api_error_from_response(
                e.response,
                fallback_message="Could not list the organization's shared skills",
                secrets=self._credential_values(),
            ) from e
        result = self._publication_result(response, action="list the organization's shared skills")
        skills = result.get("skills")
        return list(skills) if isinstance(skills, list) else []

    def get_team(
        self,
        team_id: str,
        *,
        timeout: Optional[float] = None,
        with_credential: bool = True,
        credential_free: bool = False,
    ) -> Dict[str, Any]:
        """Pull one team by id (``GET /teams/:teamid``).

        The pull path (§8.2 / public-teams §7.1): no tenant in the URL so a client
        can pull by the id it holds, and the full document -- brief included --
        for a readable row. The route is optional-auth and resolves scope from the
        ROW: a public team is served to anyone (the publisher's email withheld by
        the public projection), an org team only to an entitled member. Everyone
        else is answered 404 (existence is not disclosed), which surfaces here as
        an :class:`APIError` with ``status_code == 404``.

        ``with_credential`` is the PUBLIC arm's switch: the default ``True`` sends
        this client's bearer (the org pull, and the only way an org row is
        readable at all), while ``False`` sends NONE -- the route serves public
        rows to anonymous callers, and the CLI's no-``--org`` pull is anonymous by
        design so it needs no login and cannot read an org row by accident.

        ``credential_free`` hardens that ``False`` into "no credential, ever":
        ``requests`` would otherwise attach an ambient ``~/.netrc`` entry for
        the hub's host as Basic auth (see :func:`_no_ambient_credential`). The
        public-scope probe asks for it -- its 200 is read as PROOF of public
        visibility -- and so does every hub-sync check of a public link; other
        callers keep ``requests``' environment behaviour. Refused together with ``with_credential``.

        Returns:
            The team document: ``id``, ``tenant_id``, ``name``, ``description``,
            ``manager``, ``members``, ``instructions``, ``project``,
            ``version`` and the moderation record.

        Raises:
            APIError: When the hub refuses (404 ``team_not_found`` for a missing
                team or a caller who may not read it; 403 ``team_plan_required``).
        """
        if credential_free and with_credential:
            raise ValueError("credential_free excludes with_credential")
        url = f"{self.base_url}/teams/{team_id}"
        headers = self._get_headers(
            content_type="application/json", require_api_key=with_credential
        )
        try:
            extra: Dict[str, Any] = {} if timeout is None else {"timeout": timeout}
            if credential_free:
                extra["auth"] = _no_ambient_credential
            response = requests.get(url, headers=headers, allow_redirects=False, **extra)
            response.raise_for_status()
            self._refuse_redirect(response)
        except requests.exceptions.RequestException as e:
            raise api_error_from_response(
                e.response,
                fallback_message="Could not pull the team from the Radient Agent Hub",
                secrets=self._credential_values(),
            ) from e
        return self._publication_result(response, action="pull the team")

    def get_skill(
        self,
        skill_id: str,
        *,
        timeout: Optional[float] = None,
        with_credential: bool = True,
        if_none_match: Optional[str] = None,
        credential_free: bool = False,
    ) -> Dict[str, Any]:
        """Pull one skill manifest by id (``GET /v1/skills/:skillid``).

        The skill sibling of :meth:`get_team`: no tenant in the URL so a client
        can pull by the id it holds, and the full strict manifest -- every
        reference/script/asset file -- for a readable row. Optional-auth and
        scope-resolved from the ROW: a public skill is served to anyone, an org
        skill only to an entitled member; everyone else is answered 404 so
        existence is not disclosed. ``with_credential=False`` is the anonymous
        public arm.

        ``if_none_match`` makes the read CONDITIONAL: the value is the opaque
        revision (an ETag, quotes verbatim) the caller already holds for this
        row, and it travels as ``If-None-Match``. When it still matches, the hub
        answers ``304`` with no body and this method raises
        :class:`~local_operator.clients._http.NotModified` -- the row is
        unchanged, so there is no document to parse and nothing was transferred.
        A caller with no revision to revalidate against omits it and gets the
        plain unconditional read it has always had. The choice is the CALLER's
        on purpose: "what revision do I hold" is link state (the baseline
        record), which a transport client must not be asked to know.

        ``credential_free`` hardens the anonymous arm into "no credential,
        ever", exactly as on :meth:`get_team`: ``requests`` would otherwise
        attach an ambient ``~/.netrc`` entry for the hub's host as Basic auth
        (see :func:`_no_ambient_credential`). The hub-sync check of a PUBLIC
        skill link asks for it; redirects are already refused on every call.
        Refused together with the bearer switch.

        Returns:
            The skill document: ``id``, ``tenant_id``, ``name``,
            ``description``, ``files`` (path/content pairs), ``version`` and the
            moderation record.

        Raises:
            NotModified: When the conditional read matched (HTTP 304). Not a
                failure: the caller's held representation is still current.
            APIError: When the hub refuses (404 for a missing skill or a caller
                who may not read it).
        """

        if credential_free and with_credential:
            raise ValueError("credential_free excludes with_credential")
        url = f"{self.base_url}/skills/{skill_id}"
        headers = self._get_headers(
            content_type="application/json", require_api_key=with_credential
        )
        if if_none_match:
            headers[IF_NONE_MATCH_HEADER] = if_none_match
        try:
            extra: Dict[str, Any] = {} if timeout is None else {"timeout": timeout}
            if credential_free:
                extra["auth"] = _no_ambient_credential
            response = requests.get(url, headers=headers, allow_redirects=False, **extra)
            response.raise_for_status()
            if response.status_code == HTTP_NOT_MODIFIED and if_none_match:
                # BEFORE ``_refuse_redirect``: that guard refuses every 3xx so a
                # redirect can never re-send the bearer, and a 304 is not a
                # redirect -- it is the success case of THIS conditional read.
                # Gated on ``if_none_match``: a 304 to a request that carried no
                # validator is a protocol violation, not "unchanged", and it must
                # keep the existing unexpected-redirect refusal rather than be
                # read as a row that did not move.
                raise NotModified(etag=response.headers.get("ETag"))
            self._refuse_redirect(response)
        except requests.exceptions.RequestException as e:
            raise api_error_from_response(
                e.response,
                fallback_message="Could not pull the skill from the Radient Agent Hub",
                secrets=self._credential_values(),
            ) from e
        return self._publication_result(response, action="pull the skill")

    def probe_skill_capabilities(
        self,
        *,
        params: Optional[Mapping[str, Any]] = None,
        timeout: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Observe the hub's advertised skill contract (``GET /skills?per_page=1``).

        WHY A LIST PROBE. The bundle publication refuses without a per-source
        ``skill_bundles`` attestation, and that attestation is normally recorded
        by a check. A FRESH machine has never checked, so its first bundle
        publication would otherwise be impossible; the smallest honest read is
        the skills list -- same route family, carries the response's
        ``sync_contract``, one row of it costs nothing.

        OBSERVATION, NEVER ASSERTION: the returned mapping is the server's own
        answer, ready for ``record_server_capabilities``. An older server that
        carries no contract answers ``{}`` (a normal answer, not an error), and a
        refusal/timeout raises so the caller can leave the store unchanged.

        Args:
            params: Query parameters; defaults to ``{"per_page": 1}``.
            timeout: Request timeout in seconds; the caller's budget bounds it.

        Returns:
            The observed ``sync_contract`` mapping, or ``{}`` when none was sent.

        Raises:
            APIError: When the hub refuses or the response is not the hub's JSON.
        """

        return self.probe_hub_capabilities("skill", params=params, timeout=timeout)

    def probe_hub_capabilities(
        self,
        family: str = "skill",
        *,
        params: Optional[Mapping[str, Any]] = None,
        timeout: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Observe the hub's advertised ``sync_contract`` from a family list read.

        The general form of :meth:`probe_skill_capabilities`: one cheap list GET
        (``GET /{agents|teams|skills}?per_page=1``) carrying the response's
        ``sync_contract`` -- the server's own answer, ready for
        ``record_server_capabilities``. An older server that carries no contract
        answers ``{}``; a refusal/timeout raises so the caller leaves its store
        unchanged. No redirect is ever followed, and a client without a key
        still reads the public list anonymously.

        Args:
            family: ``"agent"``, ``"team"`` or ``"skill"`` (or the plural stem).
            params: Query parameters; defaults to ``{"per_page": 1}``.
            timeout: Request timeout in seconds; the caller's budget bounds it.

        Returns:
            The observed ``sync_contract`` mapping, or ``{}`` when none was sent.

        Raises:
            APIError: When the hub refuses or the response is not the hub's JSON.
            ValueError: When ``family`` is not one of the three hub families.
        """
        stem = HUB_FAMILY_ROUTES.get(family.removesuffix("s"))
        if stem is None:
            raise ValueError(f"unknown hub family: {family!r}")
        query: Dict[str, Any] = dict(params) if params is not None else {"per_page": 1}
        url = f"{self.base_url}/{stem}"
        # Same posture as ``get_skill``: the bearer rides when the client has
        # one (a public list is readable without it), and a missing key is never
        # an error for a read. No redirect may be followed -- a 3xx is refused
        # rather than re-sending the caller's bearer elsewhere.
        headers = self._get_headers(content_type="application/json", require_api_key=False)
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key.get_secret_value()}"
        try:
            extra: Dict[str, Any] = {} if timeout is None else {"timeout": timeout}
            response = requests.get(
                url, headers=headers, params=query, allow_redirects=False, **extra
            )
            response.raise_for_status()
            self._refuse_redirect(response)
        except requests.exceptions.RequestException as e:
            raise api_error_from_response(
                e.response,
                fallback_message=(
                    f"Could not read the {stem} capability contract from the Radient Agent Hub"
                ),
                secrets=self._credential_values(),
            ) from e
        try:
            body = response.json()
        except ValueError:
            body = None
        if not isinstance(body, dict):
            # Same rule as ``_publication_result``: an unrecognised shape is
            # reported without echoing a body that may be someone else's HTML.
            raise APIError(
                "The Radient Agent Hub returned an unrecognised response while "
                f"reading its {stem} contract (HTTP {response.status_code}).",
                status_code=response.status_code,
            )
        result = body.get("result")
        contract = sync_contract_from(result)
        if not contract:
            # Tolerate a top-level placement too: the contract is additive and
            # older/newer envelopes may put it beside ``result``.
            contract = sync_contract_from(body)
        return contract

    def publish_skill_document(
        self,
        document: Mapping[str, Any],
        *,
        visibility: Optional[str] = None,
        tenant_id: Optional[str] = None,
        preview_token: Optional[str] = None,
        accept_unresolved: Optional[Sequence[str]] = None,
        moderation_allowance: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Publish a skill manifest to the public hub or into an organization.

        ``document`` is the version-1 skill manifest (``document_version``,
        ``name``, ``description``, ``files``) -- the same strict shape
        ``GET /skills/{id}`` serves and the pull path validates, never a bundle
        or a folder. The hub's decoder refuses unknown top-level fields, so the
        SCOPE travels on QUERY PARAMS exactly as it does for the agent and team
        publish families (``org_target_params``: public carries no tenant, org
        requires one); a scope smuggled inside the document would be a 422.

        The commit half of the preview protocol is identical to
        :meth:`publish_agent_instruction_set` (``preview_token``,
        ``accept_unresolved``, ``moderation_allowance``; the consent param is a
        commit-only, org-only control). With all three at their defaults the
        request is the plain POST an older server already answers. No
        client-side timeout, deliberately: the hub reviews the submission with a
        model before accepting it, and a cutoff on a MUTATING request would leave
        the hub finishing a publication the caller has walked away from.

        Returns:
            The publication result the UI's ``SkillPublicationResult`` projects:
            the created row (``skill``: ``id``/``name``) beside
            ``accepted_document``, the opaque ``revision``, the integer
            ``content_revision``, ``operation_id`` and ``sync_contract``.

        Raises:
            APIError: When the hub refuses -- ``name_taken``,
                ``name_reserved_builtin``, ``invalid_skill_document`` (with
                ``field``/``rule`` details), ``payload_too_large``,
                ``moderation_rejected``, ``moderation_unavailable``,
                ``not_a_member``, ``insufficient_role``, plus the commit
                family's ``preview_mismatch``, ``preview_expired`` and
                ``preview_stale``.
            ValueError: When ``visibility``/``tenant_id`` do not form a valid
                target (refused before the request is sent).
        """
        url = f"{self.base_url}/skills/publish"
        headers = self._get_headers(content_type="application/json")
        headers.update(self._preview_commit_headers(preview_token, accept_unresolved))
        params = org_target_params(visibility, tenant_id)
        if moderation_allowance is not None:
            params[MODERATION_ALLOWANCE_PARAM] = moderation_allowance
        try:
            response = requests.post(
                url,
                headers=headers,
                json=dict(document),
                params=params,
                allow_redirects=False,
            )
            response.raise_for_status()
            self._refuse_redirect(response)
        except requests.exceptions.RequestException as e:
            raise api_error_from_response(
                e.response,
                fallback_message="Could not publish the skill to the Radient Agent Hub",
                secrets=self._credential_values(),
            ) from e
        return self._publication_result(response, action="publish the skill")

    def upload_skill_bundle(
        self,
        data: bytes,
        *,
        visibility: Optional[str] = None,
        tenant_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Upload one skill bundle archive (``POST /skills/bundles``).

        The archive is sent as raw bytes with ``Content-Type: application/zip``
        and the target's visibility/tenant as query parameters -- the same target
        claim the document publish uses, so the server can refuse a mismatched
        tenant before storing anything. The response is the server-verified
        inventory (``hash``, ``size``, ``uncompressed_size``, ``file_count``,
        ``entrypoint``, ``tree_hash``, ``name``, ``description``): the caller
        publishes the manifest only after the server has accepted the bytes.

        Args:
            data: The archive bytes from ``skill_bundle.build_bundle``.
            visibility: ``public``, or an organization scope with ``tenant_id``.
            tenant_id: The organization the bundle is published into.

        Returns:
            The upload response body (the accepted inventory).

        Raises:
            ValueError: When the bytes are empty or exceed the carrier's bound.
                Refused locally: an oversized body is useless to send.
            APIError: When the hub refuses (validation, target claim, review).
        """
        # Lazy import: this low-level client is imported BY hub_sync (service,
        # push, adapters), so it must not import hub_sync while loading.
        from local_operator.hub_sync.skill_bundle import MAX_ARCHIVE_BYTES

        if not isinstance(data, (bytes, bytearray, memoryview)):
            raise TypeError("a skill bundle must be uploaded as bytes")
        payload = bytes(data)
        if not payload:
            raise ValueError("a skill bundle archive must not be empty")
        if len(payload) > MAX_ARCHIVE_BYTES:
            raise ValueError("a skill bundle archive must not exceed its 64 MiB bound")
        url = f"{self.base_url}/skills/bundles"
        headers = self._get_headers(content_type="application/zip")
        params = org_target_params(visibility, tenant_id)
        try:
            response = requests.post(
                url,
                headers=headers,
                data=payload,
                params=params,
                allow_redirects=False,
            )
            response.raise_for_status()
            self._refuse_redirect(response)
        except requests.exceptions.RequestException as e:
            raise api_error_from_response(
                e.response,
                fallback_message="Could not upload the skill bundle to the Radient Agent Hub",
                secrets=self._credential_values(),
            ) from e
        return self._publication_result(response, action="upload the skill bundle")

    def download_skill_bundle(
        self,
        skill_id: str,
        *,
        expected_revision: Optional[str] = None,
        max_bytes: Optional[int] = None,
        bearer: bool = True,
        dest: Optional[IO[bytes]] = None,
        timeout: Optional[float] = None,
    ) -> SkillBundleDownload:
        """Download one skill bundle archive (``GET /skills/{id}/bundle``).

        Streamed with an INCREMENTAL cap: the bound is enforced on bytes actually
        received, never on ``Content-Length`` (a hostile or broken hop can lie
        about it), and the connection is closed on every path. Nothing is
        redirected: the route serves the blob directly and a redirect is a
        refusal, not a hop to follow.

        Args:
            skill_id: The hub skill row id.
            expected_revision: Sent as ``If-None-Match``. A matching revision
                answers 304, which this method reports as ``not_modified``.
            max_bytes: The receive ceiling; defaults to the carrier's 64 MiB.
                Values above that or non-positive are refused locally.
            bearer: Send the bearer token. Public rows are readable without it;
                an org row needs it, and the server answers 404 otherwise.
            timeout: Background worker's per-request socket budget, if supplied.
            dest: A binary file object to stream into. When omitted the archive
                is returned in ``data``. On an over-cap or transport failure a
                partially written ``dest`` is the CALLER's to discard -- this
                method never truncates a stream it did not open.

        Returns:
            The archive bytes (or ``not_modified``), its ETag and the server's
            advertised sha256.

        Raises:
            ValueError: When ``max_bytes`` is outside the carrier's bounds.
            APIError: When the hub refuses (404 for a non-member, 413, 5xx).
        """
        # Lazy import, same reason as ``upload_skill_bundle``.
        from local_operator.hub_sync.skill_bundle import MAX_ARCHIVE_BYTES

        bound = MAX_ARCHIVE_BYTES if max_bytes is None else int(max_bytes)
        if bound <= 0 or bound > MAX_ARCHIVE_BYTES:
            raise ValueError("a skill bundle download bound must be within the carrier's limit")
        url = f"{self.base_url}/skills/{skill_id}/bundle"
        headers = self._get_headers(content_type=None, require_api_key=bearer)
        if expected_revision:
            headers["If-None-Match"] = expected_revision
        try:
            extra: Dict[str, Any] = {} if timeout is None else {"timeout": timeout}
            response = requests.get(
                url, headers=headers, stream=True, allow_redirects=False, **extra
            )
            if response.status_code == 304:
                return SkillBundleDownload(
                    None,
                    response.headers.get("ETag"),
                    None,
                    not_modified=True,
                )
            response.raise_for_status()
            self._refuse_redirect(response)
        except requests.exceptions.RequestException as e:
            raise api_error_from_response(
                e.response,
                fallback_message="Could not download the skill bundle from the Radient Agent Hub",
                secrets=self._credential_values(),
            ) from e
        etag = response.headers.get("ETag")
        server_hash = response.headers.get("X-Skill-Bundle-Sha256")
        received = 0
        buffer = bytearray()
        try:
            for chunk in response.iter_content(chunk_size=64 * 1024):
                if not chunk:
                    continue
                received += len(chunk)
                if received > bound:
                    # A named, local refusal: the hub is not trusted to honor the
                    # manifest's declared size, and a partial body must never be
                    # treated as an archive.
                    raise APIError(
                        "the hub served a skill bundle larger than its bound",
                        status_code=413,
                        code="payload_too_large",
                        details={"limit_bytes": bound},
                    )
                if dest is not None:
                    dest.write(chunk)
                else:
                    buffer.extend(chunk)
        finally:
            response.close()
        return SkillBundleDownload(
            None if dest is not None else bytes(buffer),
            etag,
            server_hash,
            not_modified=False,
        )

    def publish_team_document(
        self,
        document: Mapping[str, Any],
        tenant_id: Optional[str] = None,
        *,
        visibility: Optional[str] = None,
        preview_token: Optional[str] = None,
        accept_unresolved: Optional[Sequence[str]] = None,
        moderation_allowance: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Publish a team document to the public hub or into an organization.

        The team half of hub publishing (§4.5/§8.3; public-teams design §2.1):
        ``tenant_id`` names an organization (admin+ of that tenant -- the legacy
        spelling, one param), ``visibility="public"`` targets the public hub
        (any signed-in account), and a tenant alongside ``"public"`` is refused
        here as the server refuses it. On a public target the hub refuses a
        non-empty ``project`` (422 ``invalid_team_document``): ``project`` is the
        publisher's local context and a public team has no project, so the
        CALLER is the side that leaves it out -- visibly, never silently (the
        CLI says so before anything is sent). The hub re-runs the same reviewer
        pipeline agent publications run.

        The commit half of the preview protocol is identical to
        :meth:`publish_agent_instruction_set` (``preview_token``,
        ``accept_unresolved``, ``moderation_allowance``; the consent param is
        org-only and a preview route refuses it).

        Returns:
            The publication result: ``{"team": {"id", "name", "version"}}``.

        Raises:
            APIError: When the hub refuses -- ``name_taken``,
                ``name_reserved_builtin``, ``invalid_team_document`` (with
                ``field``/``rule`` details; ``project`` on a public target),
                ``moderation_rejected``, ``moderation_unavailable``,
                ``not_a_member``, ``insufficient_role``, ``team_plan_required``,
                plus the commit family's ``generalization_required``,
                ``preview_mismatch``, ``preview_expired``, ``preview_stale``
                and ``generalization_unresolved``.
            ValueError: When the target params are malformed (mirrors the
                server's 400s: a missing tenant for an org target, a tenant with
                ``visibility="public"``, an unknown visibility).
        """
        url = f"{self.base_url}/teams/publish"
        headers = self._get_headers(content_type="application/json")
        headers.update(self._preview_commit_headers(preview_token, accept_unresolved))
        params = team_target_params(visibility, tenant_id)
        if moderation_allowance is not None:
            params[MODERATION_ALLOWANCE_PARAM] = moderation_allowance
        try:
            response = requests.post(
                url,
                headers=headers,
                json=dict(document),
                params=params,
                allow_redirects=False,
            )
            response.raise_for_status()
            self._refuse_redirect(response)
        except requests.exceptions.RequestException as e:
            raise api_error_from_response(
                e.response,
                fallback_message="Could not publish the team to the Radient Agent Hub",
                secrets=self._credential_values(),
            ) from e
        return self._publication_result(response, action="publish the team")

    def republish_team_document(
        self,
        team_id: str,
        document: Mapping[str, Any],
        *,
        visibility: Optional[str] = None,
        tenant_id: Optional[str] = None,
        preview_token: Optional[str] = None,
        accept_unresolved: Optional[Sequence[str]] = None,
        moderation_allowance: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Update an already-published team (``PUT /teams/:teamid/publish``).

        The team twin of :meth:`republish_agent_instruction_set`, and the reason
        it exists (p2p3 §7.1): the server route has always been there, but a
        local team could only ever CREATE a hub row, so a second push of the same
        name answered ``name_taken`` instead of overwriting. The target must
        agree with the row (a public target against an org row is 404, and a
        mismatched tenant is 404 before any ownership comparison); who may is
        admin+ for an org row and ``row.AccountID == caller`` for a public one.

        ``preview_token`` / ``accept_unresolved`` / ``moderation_allowance``
        behave exactly as on the create method; with all three ``None`` this is
        the plain PUT.

        Raises:
            APIError: As :meth:`publish_team_document`, plus ``team_not_found``
                (404 for a missing row, a non-member, or a target/row scope
                mismatch) and ``not_owner`` (403) on a public row.
        """
        url = f"{self.base_url}/teams/{team_id}/publish"
        headers = self._get_headers(content_type="application/json")
        headers.update(self._preview_commit_headers(preview_token, accept_unresolved))
        params = team_target_params(visibility, tenant_id)
        if moderation_allowance is not None:
            params[MODERATION_ALLOWANCE_PARAM] = moderation_allowance
        try:
            response = requests.put(
                url,
                headers=headers,
                json=dict(document),
                params=params,
                allow_redirects=False,
            )
            response.raise_for_status()
            self._refuse_redirect(response)
        except requests.exceptions.RequestException as e:
            raise api_error_from_response(
                e.response,
                fallback_message="Could not update the team on the Radient Agent Hub",
                secrets=self._credential_values(),
            ) from e
        return self._publication_result(response, action="update the team")

    def list_public_teams(
        self, *, page: int = 1, per_page: int = 20, archived: bool = False
    ) -> Dict[str, Any]:
        """List the public hub's teams (``GET /teams``; anonymous).

        The public listing the teams-search surface reads: newest first, briefs
        omitted (``instructions`` absent on these rows), paginated on
        ``page``/``per_page`` (the hub clamps per_page to 100). No credential is
        required; a client that holds no API key sends none, and the route is
        anonymous so holding one changes nothing.

        Returns:
            The paginated envelope: ``page``, ``per_page``, ``total_pages``,
            ``total_records`` and ``records`` (the team rows).

        Raises:
            APIError: When the hub refuses or is unreachable.
        """
        url = f"{self.base_url}/teams"
        headers = self._get_headers(content_type="application/json", require_api_key=False)
        params: Dict[str, Any] = {"page": page, "per_page": per_page}
        if archived:
            params["archived"] = "true"
        try:
            response = requests.get(
                url,
                headers=headers,
                params=params,
                # No credential can ride this call, but the redirect refusal is
                # provenance, not just secrecy: following a 3xx would render (or
                # import) another origin's rows as "the public hub" (review
                # round 1, S-1). Every other hub call this slice adds pins both.
                allow_redirects=False,
            )
            response.raise_for_status()
            self._refuse_redirect(response)
        except requests.exceptions.RequestException as e:
            raise api_error_from_response(
                e.response,
                fallback_message="Could not list the public teams",
                secrets=self._credential_values(),
            ) from e
        return self._publication_result(response, action="list the public teams")

    # ------------------------------------------------------------------
    # Hub version history, rollback and archive lifecycle (design: agent-server
    # hub-history-archive §2/§7). Every family (agent/team/skill) in both
    # scopes answers the same route shapes, so one private core serves them
    # all and the public per-family methods stay thin and named.
    # ------------------------------------------------------------------

    def _hub_request(
        self,
        method: str,
        path: str,
        *,
        params: Optional[Mapping[str, Any]] = None,
        payload: Optional[Mapping[str, Any]] = None,
        if_match: Optional[str] = None,
        action: str,
        fallback_message: str,
    ) -> Dict[str, Any]:
        """One envelope-shaped hub call (GET/POST) with optional ``If-Match``.

        No redirect is ever followed (a 3xx could re-send the bearer), and an
        upstream refusal keeps its status/code/details through
        :func:`api_error_from_response` so callers can branch on
        ``archive_required`` / ``revision_not_found`` / ``precondition_required``.
        """
        url = f"{self.base_url}{path}"
        headers = self._get_headers(content_type="application/json")
        headers.update(if_match_headers(if_match))
        kwargs: Dict[str, Any] = {"headers": headers, "allow_redirects": False, "timeout": 30}
        if params:
            kwargs["params"] = dict(params)
        if payload is not None:
            kwargs["json"] = dict(payload)
        send = getattr(requests, method.lower())
        try:
            response = send(url, **kwargs)
            response.raise_for_status()
            self._refuse_redirect(response)
        except requests.exceptions.RequestException as e:
            raise api_error_from_response(
                e.response,
                fallback_message=fallback_message,
                secrets=self._credential_values(),
            ) from e
        return self._publication_result(response, action=action)

    def _hub_delete(self, path: str, *, fallback_message: str) -> None:
        """One hub DELETE (archive-first permanent delete), 204 on success."""
        url = f"{self.base_url}{path}"
        headers = self._get_headers(content_type=None)
        try:
            response = requests.delete(url, headers=headers, allow_redirects=False, timeout=30)
            response.raise_for_status()
            self._refuse_redirect(response)
        except requests.exceptions.RequestException as e:
            raise api_error_from_response(
                e.response,
                fallback_message=fallback_message,
                secrets=self._credential_values(),
            ) from e
        return None

    def _list_revisions(
        self,
        family: str,
        item_id: str,
        *,
        visibility: Optional[str],
        tenant_id: Optional[str],
        page: Optional[int],
        per_page: Optional[int],
    ) -> Dict[str, Any]:
        base = hub_item_path(family, item_id, visibility=visibility, tenant_id=tenant_id)
        query: Dict[str, Any] = {}
        if page is not None:
            query["page"] = page
        if per_page is not None:
            query["per_page"] = per_page
        return self._hub_request(
            "GET",
            f"{base}/revisions",
            params=query,
            action=f"list the {family}'s revisions",
            fallback_message=f"Could not list the {family}'s revisions",
        )

    def _get_revision(
        self,
        family: str,
        item_id: str,
        revision: int,
        *,
        visibility: Optional[str],
        tenant_id: Optional[str],
    ) -> Dict[str, Any]:
        base = hub_item_path(family, item_id, visibility=visibility, tenant_id=tenant_id)
        return self._hub_request(
            "GET",
            f"{base}/revisions/{_positive_revision(revision)}",
            action=f"read the {family} revision",
            fallback_message=f"Could not read the {family} revision",
        )

    def _rollback(
        self,
        family: str,
        item_id: str,
        *,
        content_revision: int,
        visibility: Optional[str],
        tenant_id: Optional[str],
        if_match: Optional[str],
    ) -> Dict[str, Any]:
        base = hub_item_path(family, item_id, visibility=visibility, tenant_id=tenant_id)
        return self._hub_request(
            "POST",
            f"{base}/rollback",
            payload={"content_revision": _positive_revision(content_revision)},
            if_match=if_match,
            action=f"roll back the {family}",
            fallback_message=f"Could not roll back the {family}",
        )

    def _set_archived(
        self,
        family: str,
        item_id: str,
        verb: str,
        *,
        visibility: Optional[str],
        tenant_id: Optional[str],
        if_match: Optional[str],
    ) -> Dict[str, Any]:
        base = hub_item_path(family, item_id, visibility=visibility, tenant_id=tenant_id)
        return self._hub_request(
            "POST",
            f"{base}/{verb}",
            if_match=if_match,
            action=f"{verb} the {family}",
            fallback_message=f"Could not {verb} the {family}",
        )

    # -- agents ---------------------------------------------------------

    def list_agent_revisions(
        self,
        agent_id: str,
        *,
        visibility: Optional[str] = None,
        tenant_id: Optional[str] = None,
        page: Optional[int] = None,
        per_page: Optional[int] = None,
    ) -> Dict[str, Any]:
        """List an agent's retained definition revisions (newest first).

        Returns the hub result: ``family``, ``item_id``, ``content_revision``,
        ``revision`` (current ETag), ``max_retained_revisions``, ``revisions``
        and optional ``archived_at``/``archived_by`` + ``sync_contract``.
        """
        return self._list_revisions(
            "agent",
            agent_id,
            visibility=visibility,
            tenant_id=tenant_id,
            page=page,
            per_page=per_page,
        )

    def get_agent_revision(
        self,
        agent_id: str,
        revision: int,
        *,
        visibility: Optional[str] = None,
        tenant_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Read one retained agent revision, its summary fields and document."""
        return self._get_revision(
            "agent", agent_id, revision, visibility=visibility, tenant_id=tenant_id
        )

    def rollback_agent(
        self,
        agent_id: str,
        *,
        content_revision: int,
        visibility: Optional[str] = None,
        tenant_id: Optional[str] = None,
        if_match: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Roll an agent back to ``content_revision`` (``POST .../rollback``).

        ``if_match`` is the REQUIRED current strong ETag; the server answers 428
        ``precondition_required`` when it is absent and 412
        ``remote-revision-changed`` when stale. Returns ``content_revision``,
        ``revision``, ``rolled_back_to`` and ``sync_contract``.
        """
        return self._rollback(
            "agent",
            agent_id,
            content_revision=content_revision,
            visibility=visibility,
            tenant_id=tenant_id,
            if_match=if_match,
        )

    def archive_agent(
        self,
        agent_id: str,
        *,
        visibility: Optional[str] = None,
        tenant_id: Optional[str] = None,
        if_match: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Archive an agent (hidden from lists, frozen against writes)."""
        return self._set_archived(
            "agent",
            agent_id,
            "archive",
            visibility=visibility,
            tenant_id=tenant_id,
            if_match=if_match,
        )

    def restore_agent(
        self,
        agent_id: str,
        *,
        visibility: Optional[str] = None,
        tenant_id: Optional[str] = None,
        if_match: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Restore an archived agent to the active list."""
        return self._set_archived(
            "agent",
            agent_id,
            "restore",
            visibility=visibility,
            tenant_id=tenant_id,
            if_match=if_match,
        )

    def delete_agent(
        self,
        agent_id: str,
        *,
        visibility: Optional[str] = None,
        tenant_id: Optional[str] = None,
    ) -> None:
        """Permanently delete an agent (it must be archived first, else 409
        ``archive_required``). Existing delete methods stay for compatibility.
        """
        base = hub_item_path("agent", agent_id, visibility=visibility, tenant_id=tenant_id)
        return self._hub_delete(base, fallback_message="Could not delete the agent")

    # -- teams ----------------------------------------------------------

    def list_team_revisions(
        self,
        team_id: str,
        *,
        visibility: Optional[str] = None,
        tenant_id: Optional[str] = None,
        page: Optional[int] = None,
        per_page: Optional[int] = None,
    ) -> Dict[str, Any]:
        """List a team's retained definition revisions (newest first)."""
        return self._list_revisions(
            "team",
            team_id,
            visibility=visibility,
            tenant_id=tenant_id,
            page=page,
            per_page=per_page,
        )

    def get_team_revision(
        self,
        team_id: str,
        revision: int,
        *,
        visibility: Optional[str] = None,
        tenant_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Read one retained team revision, its summary fields and document."""
        return self._get_revision(
            "team", team_id, revision, visibility=visibility, tenant_id=tenant_id
        )

    def rollback_team(
        self,
        team_id: str,
        *,
        content_revision: int,
        visibility: Optional[str] = None,
        tenant_id: Optional[str] = None,
        if_match: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Roll a team back to ``content_revision`` (``If-Match`` required)."""
        return self._rollback(
            "team",
            team_id,
            content_revision=content_revision,
            visibility=visibility,
            tenant_id=tenant_id,
            if_match=if_match,
        )

    def archive_team(
        self,
        team_id: str,
        *,
        visibility: Optional[str] = None,
        tenant_id: Optional[str] = None,
        if_match: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Archive a team."""
        return self._set_archived(
            "team",
            team_id,
            "archive",
            visibility=visibility,
            tenant_id=tenant_id,
            if_match=if_match,
        )

    def restore_team(
        self,
        team_id: str,
        *,
        visibility: Optional[str] = None,
        tenant_id: Optional[str] = None,
        if_match: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Restore an archived team."""
        return self._set_archived(
            "team",
            team_id,
            "restore",
            visibility=visibility,
            tenant_id=tenant_id,
            if_match=if_match,
        )

    def delete_team(
        self,
        team_id: str,
        *,
        visibility: Optional[str] = None,
        tenant_id: Optional[str] = None,
    ) -> None:
        """Permanently delete an archived team (409 ``archive_required`` otherwise)."""
        base = hub_item_path("team", team_id, visibility=visibility, tenant_id=tenant_id)
        return self._hub_delete(base, fallback_message="Could not delete the team")

    # -- skills ---------------------------------------------------------

    def list_skill_revisions(
        self,
        skill_id: str,
        *,
        visibility: Optional[str] = None,
        tenant_id: Optional[str] = None,
        page: Optional[int] = None,
        per_page: Optional[int] = None,
    ) -> Dict[str, Any]:
        """List a skill's retained definition revisions (newest first)."""
        return self._list_revisions(
            "skill",
            skill_id,
            visibility=visibility,
            tenant_id=tenant_id,
            page=page,
            per_page=per_page,
        )

    def get_skill_revision(
        self,
        skill_id: str,
        revision: int,
        *,
        visibility: Optional[str] = None,
        tenant_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Read one retained skill revision, its summary fields and document."""
        return self._get_revision(
            "skill", skill_id, revision, visibility=visibility, tenant_id=tenant_id
        )

    def rollback_skill(
        self,
        skill_id: str,
        *,
        content_revision: int,
        visibility: Optional[str] = None,
        tenant_id: Optional[str] = None,
        if_match: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Roll a skill back to ``content_revision`` (``If-Match`` required)."""
        return self._rollback(
            "skill",
            skill_id,
            content_revision=content_revision,
            visibility=visibility,
            tenant_id=tenant_id,
            if_match=if_match,
        )

    def archive_skill(
        self,
        skill_id: str,
        *,
        visibility: Optional[str] = None,
        tenant_id: Optional[str] = None,
        if_match: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Archive a skill."""
        return self._set_archived(
            "skill",
            skill_id,
            "archive",
            visibility=visibility,
            tenant_id=tenant_id,
            if_match=if_match,
        )

    def restore_skill(
        self,
        skill_id: str,
        *,
        visibility: Optional[str] = None,
        tenant_id: Optional[str] = None,
        if_match: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Restore an archived skill."""
        return self._set_archived(
            "skill",
            skill_id,
            "restore",
            visibility=visibility,
            tenant_id=tenant_id,
            if_match=if_match,
        )

    def delete_skill(
        self,
        skill_id: str,
        *,
        visibility: Optional[str] = None,
        tenant_id: Optional[str] = None,
    ) -> None:
        """Permanently delete an archived skill (409 ``archive_required`` otherwise)."""
        base = hub_item_path("skill", skill_id, visibility=visibility, tenant_id=tenant_id)
        return self._hub_delete(base, fallback_message="Could not delete the skill")

    def list_models(self) -> RadientListModelsResponse:
        """Lists all available models on Radient along with their pricing.

        Returns:
            RadientListModelsResponse: A list of available models and their pricing information.

        Raises:
            RuntimeError: If the API request fails.
        """
        url = f"{self.base_url}/models"
        headers = self._get_headers()

        try:
            # Bounded: an unanswered connection must not hold the caller (and, before
            # the route moved this off the loop, the whole server) for minutes.
            response = requests.get(url, headers=headers, timeout=MODEL_LIST_TIMEOUT)
            response.raise_for_status()  # Raise HTTPError for bad responses (4xx or 5xx)
            data = response.json()
            return RadientListModelsResponse.model_validate(data)
        except requests.exceptions.RequestException as e:
            raise RuntimeError(
                f"Failed to fetch Radient models due to a requests error: {str(e)},"
                f"Response Body: {self._surfaceable_body(response_body(e))}"
            ) from e
        except Exception as e:
            raise RuntimeError(f"Failed to fetch Radient models: {str(e)}") from e

    # Image Generation Methods

    def generate_image(
        self,
        prompt: str,
        num_images: int = 1,
        image_size: str = "square_hd",
        source_url: Optional[str] = None,
        strength: Optional[float] = None,
        sync_mode: bool = True,  # This parameter is passed to the Radient API
        provider: Optional[str] = None,
        max_wait_time: int = 60,
        poll_interval: int = 2,
        source_urls: Optional[List[str]] = None,
    ) -> RadientImageGenerationResponse:
        """Generate an image using the Radient API.

        Args:
            prompt (str): The prompt to generate an image from
            num_images (int, optional): Number of images to generate. Defaults to 1.
            image_size (str, optional): Size of the generated image. Defaults to
                "square_hd".
            source_url (Optional[str], optional): URL of the image to use as a base for
                image-to-image generation. Defaults to None.
            strength (Optional[float], optional): Strength parameter for image-to-image generation.
                Defaults to None.
            sync_mode (bool, optional): Whether to use sync_mode in the Radient API request.
                This affects how the Radient API handles the request but our function
                will always wait for the result. Defaults to True.
            provider (Optional[str], optional): The provider to use. Defaults to None.
            max_wait_time (int, optional): Maximum time to wait for image generation in seconds.
                Defaults to 60.
            poll_interval (int, optional): Time between status checks in seconds. Defaults to 2.
            source_urls (Optional[List[str]], optional): URLs of the images to edit, in
                order (multi-source). Mutually exclusive with ``source_url``. Defaults
                to None.

        Returns:
            RadientImageGenerationResponse: The generated image information with complete image data

        Raises:
            ValueError: If both ``source_url`` and ``source_urls`` are given (they
                spell the same edit request).
            RuntimeError: If the API request fails or times out (typed: upstream
                failures raise APIError, a RuntimeError subclass).
        """
        if source_url is not None and source_urls is not None:
            # Both spell the same edit request; combining them would have to
            # guess an order the canonical wire fields cannot express.
            raise ValueError("Pass source_url or source_urls, not both.")

        url = f"{self.base_url}/tools/images/generate"
        headers = self._get_headers()

        # Use the sync_mode parameter as provided
        payload = {
            "prompt": prompt,
            "num_images": num_images,
            "image_size": image_size,
            "sync_mode": sync_mode,
        }

        if source_urls:
            # Canonical source fields, the same rule as the engine's rung:
            # one source is ``image_url``, several are ``image_urls`` (the hub
            # maps them per pin). The legacy ``source_url`` payload key is
            # REFUSED by the hub today, so both spellings cross canonically.
            if len(source_urls) == 1:
                payload["image_url"] = source_urls[0]
            else:
                payload["image_urls"] = list(source_urls)
        elif source_url:
            payload["image_url"] = source_url

        if strength is not None:
            payload["strength"] = strength

        if provider:
            payload["provider"] = provider

        try:
            # Submit the initial request
            response = requests.post(url, headers=headers, json=payload)
            response.raise_for_status()
            data = response.json()
            result = RadientImageGenerationResponse.model_validate(data)

            # If the result already has images, return it immediately
            if result.images and len(result.images) > 0:
                return result

            # Otherwise, poll for the result
            request_id = result.request_id
            start_time = time.time()

            while time.time() - start_time < max_wait_time:
                # Get the current status
                status_response = self.get_image_generation_status(
                    request_id=request_id, provider=provider
                )

                # If the status is completed and we have images, return the result
                if status_response.status.upper() == "COMPLETED" and status_response.images:
                    return status_response

                # If the status is failed, raise an error
                if status_response.status.upper() == "FAILED":
                    raise APIError(
                        f"Radient API image generation failed: {request_id}", status_code=None
                    )

                # Wait before polling again
                time.sleep(poll_interval)

            # If we get here, the request timed out
            raise APIError(
                f"Radient API image generation timed out after {max_wait_time} seconds: "
                f"{request_id}",
                status_code=None,
            )

        except requests.exceptions.RequestException as e:
            raise api_error_from_exception(
                e,
                prefix="Failed to generate image",
                secrets=self._credential_values(),
            ) from e
        except Exception as e:
            raise APIError(f"Failed to generate image: {str(e)}", status_code=None) from e

    def get_image_generation_status(
        self, request_id: str, provider: Optional[str] = None
    ) -> RadientImageGenerationResponse:
        """Get the status of an image generation request.

        Args:
            request_id (str): ID of the request
            provider (Optional[str], optional): The provider to use. Defaults to None.

        Returns:
            RadientImageGenerationResponse: Status of the request

        Raises:
            RuntimeError: If the API request fails
        """
        url = f"{self.base_url}/tools/images/status"
        headers = self._get_headers()

        params = {"request_id": request_id}

        if provider:
            params["provider"] = provider

        try:
            response = requests.get(url, headers=headers, params=params)
            response.raise_for_status()
            data = response.json()
            return RadientImageGenerationResponse.model_validate(data)
        except requests.exceptions.RequestException as e:
            raise api_error_from_exception(
                e,
                prefix="Failed to get image generation status",
                secrets=self._credential_values(),
            ) from e
        except Exception as e:
            raise APIError(
                f"Failed to get image generation status: {str(e)}", status_code=None
            ) from e

    def list_image_generation_providers(self) -> RadientImageGenerationProvidersResponse:
        """List available image generation providers.

        Returns:
            RadientImageGenerationProvidersResponse: List of available providers

        Raises:
            RuntimeError: If the API request fails
        """
        url = f"{self.base_url}/tools/images/providers"
        headers = self._get_headers()

        try:
            response = requests.get(url, headers=headers)
            response.raise_for_status()
            data = response.json()
            return RadientImageGenerationProvidersResponse.model_validate(data)
        except requests.exceptions.RequestException as e:
            error_body = self._surfaceable_body(response_body(e))
            raise RuntimeError(
                f"Failed to list image generation providers: {str(e)}, Response Body: {error_body}"
            ) from e
        except Exception as e:
            raise RuntimeError(f"Failed to list image generation providers: {str(e)}") from e

    # Web Search Methods

    def search(
        self,
        query: str,
        max_results: int = 10,
        provider: Optional[str] = None,
        include_raw: bool = False,
        search_depth: Optional[str] = None,
        domains: Optional[List[str]] = None,
    ) -> RadientSearchResponse:
        """Execute a web search using the Radient API.

        Args:
            query (str): The search query string
            max_results (int, optional): Maximum number of results to return. Defaults to 10.
            provider (Optional[str], optional): The provider to use. Defaults to None.
            include_raw (bool, optional): Whether to include full content of results.
                Defaults to False.
            search_depth (Optional[str], optional): Depth of search. Defaults to None.
            domains (Optional[List[str]], optional): List of domains to include in search.
                Defaults to None.

        Returns:
            RadientSearchResponse: Structured search results from Radient API

        Raises:
            RuntimeError: If the API request fails
        """
        url = f"{self.base_url}/tools/search"
        headers = self._get_headers()

        # Build query parameters
        params = {
            "query": query,
            "max_results": max_results,
            "include_raw": str(include_raw).lower(),
        }

        if provider:
            params["provider"] = provider

        if search_depth:
            params["search_depth"] = search_depth

        if domains:
            params["domains"] = ",".join(domains)

        try:
            response = requests.get(url, headers=headers, params=params)
            response.raise_for_status()
            data = response.json()
            return RadientSearchResponse.model_validate(data)
        except requests.exceptions.RequestException as e:
            error_body = self._surfaceable_body(response_body(e))
            raise RuntimeError(
                f"Failed to execute search: {str(e)}, Response Body: {error_body}"
            ) from e
        except Exception as e:
            raise RuntimeError(f"Failed to execute search: {str(e)}") from e

    def list_search_providers(self) -> RadientSearchProvidersResponse:
        """List available web search providers.

        Returns:
            RadientSearchProvidersResponse: List of available providers

        Raises:
            RuntimeError: If the API request fails
        """
        url = f"{self.base_url}/tools/search/providers"
        headers = self._get_headers()

        try:
            response = requests.get(url, headers=headers)
            response.raise_for_status()
            data = response.json()
            return RadientSearchProvidersResponse.model_validate(data)
        except requests.exceptions.RequestException as e:
            error_body = self._surfaceable_body(response_body(e))
            raise RuntimeError(
                f"Failed to list search providers: {str(e)}, Response Body: {error_body}"
            ) from e
        except Exception as e:
            raise RuntimeError(f"Failed to list search providers: {str(e)}") from e

    def delete_agent_from_marketplace(self, agent_id: str) -> None:
        """
        Delete an agent from the Radient Agent Hub by ID.

        Args:
            agent_id (str): The agent ID to delete.

        Raises:
            RuntimeError: If the API key is not set or the delete fails.
        """
        url = f"{self.base_url}/agents/{agent_id}"
        headers = self._get_headers(content_type=None, require_api_key=True)
        try:
            response = requests.delete(url, headers=headers)
            if response.status_code == 204:
                return
            # If not 204, try to extract error details
            error_body = self._surfaceable_body(scrubbed_response_body(response))
            raise RuntimeError(
                f"Failed to delete agent from Radient Agent Hub: HTTP {response.status_code}, "
                f"Response Body: {error_body}"
            )
        except requests.exceptions.RequestException as e:
            error_body = self._surfaceable_body(response_body(e))
            raise RuntimeError(
                f"Failed to delete agent from Radient Agent Hub: {str(e)}, "
                f"Response Body: {error_body}"
            ) from e

    def delete_tenant_agent(self, tenant_id: str, agent_id: str) -> None:
        """
        Delete an organization agent through the documented tenant route.

        The public surface (``delete_agent_from_marketplace``) answers 404 for
        an org-scoped row -- it does not know it. The server's org-sharing API
        documents ``DELETE /v1/tenants/:tenantid/agents/:agentid`` (admin+),
        which is the only working path for those rows. Both ids land in the URL
        path, so they are validated BEFORE the request is built, and the rule is
        a CANONICAL UUID: literal separators are not enough because requests
        normalizes "." / ".." / percent-encoded components before sending, so a
        "safe-looking" id could still address a different resource (review R3:
        `--id ..` prepared a DELETE for the tenant root).

        Args:
            tenant_id (str): The organization owning the agent.
            agent_id (str): The agent ID to delete.

        Raises:
            ValueError: If either id is empty or path-unsafe.
            RuntimeError: If the API key is not set or the delete fails.
        """
        tenant = str(tenant_id or "").strip()
        agent = str(agent_id or "").strip()
        # UUID parsing refuses dots, percent-encoded traversal, slashes,
        # control characters and empty strings in one rule; the canonical-form
        # comparison additionally refuses braced/urn/compact spellings.
        for label, value in (("tenant_id", tenant), ("agent_id", agent)):
            try:
                canonical = str(uuid.UUID(value))
            except (ValueError, TypeError, AttributeError):
                canonical = ""
            if not value or value.lower() != canonical:
                raise ValueError(f"invalid {label}: a canonical UUID is required")
        url = f"{self.base_url}/tenants/{tenant}/agents/{agent}"
        headers = self._get_headers(content_type=None, require_api_key=True)
        try:
            response = requests.delete(url, headers=headers)
            if response.status_code == 204:
                return
            error_body = self._surfaceable_body(scrubbed_response_body(response))
            raise RuntimeError(
                f"Failed to delete organization agent from Radient: HTTP "
                f"{response.status_code}, Response Body: {error_body}"
            )
        except requests.exceptions.RequestException as e:
            error_body = self._surfaceable_body(response_body(e))
            raise RuntimeError(
                f"Failed to delete organization agent from Radient: {str(e)}, "
                f"Response Body: {error_body}"
            ) from e

    def send_email_to_self(self, subject: str, body: str) -> RadientSendEmailResponseData:
        """Send an email to the authenticated user's email address.

        Args:
            subject (str): The subject of the email.
            body (str): The body of the email (can be HTML or plain text).

        Returns:
            RadientSendEmailResponseData: Response data containing confirmation message.

        Raises:
            RuntimeError: If the API key is not set or the request fails.
        """
        url = f"{self.base_url}/email/self/send"  # Corrected path based on OpenAPI
        headers = self._get_headers(require_api_key=True)
        payload = RadientSendEmailRequest(subject=subject, body=body).dict()

        try:
            response = requests.post(url, headers=headers, json=payload)
            response.raise_for_status()  # Raise HTTPError for bad responses (4xx or 5xx)
            api_response_data = response.json()
            api_response = RadientSendEmailAPIResponse.model_validate(api_response_data)

            if api_response.error:
                raise RuntimeError(
                    f"Failed to send email: {api_response.error} - {api_response.msg}"
                )
            if not api_response.result:
                raise RuntimeError("Failed to send email: No result data in response.")
            return api_response.result
        except requests.exceptions.RequestException as e:
            error_body = self._surfaceable_body(response_body(e))
            raise RuntimeError(
                f"Failed to send email: {str(e)}, Response Body: {error_body}"
            ) from e
        except Exception as e:
            raise RuntimeError(f"Failed to send email: {str(e)}") from e

    # Token Refresh Methods
    def refresh_token(
        self, client_id: str, refresh_token: SecretStr, provider: Optional[str] = None
    ) -> RadientTokenResponse:
        """Refresh an access token using a refresh token.

        Args:
            client_id (str): The client ID.
            refresh_token (SecretStr): The refresh token.
            provider (Optional[str]): The provider ("google" or "microsoft").
                                      If None, uses the generic /auth/token endpoint.

        Returns:
            RadientTokenResponse: The new token information.

        Raises:
            RuntimeError: If the API request fails.
        """
        if provider and provider.lower() == "google":
            url = f"{self.base_url}/auth/google/refresh"
        elif provider and provider.lower() == "microsoft":
            url = f"{self.base_url}/auth/microsoft/refresh"
        else:
            url = f"{self.base_url}/auth/token"

        headers = self._get_headers(require_api_key=False)  # Refresh usually doesn't need API key
        payload = RadientTokenRefreshRequest(
            client_id=client_id, refresh_token=refresh_token
        ).dict()

        try:
            response = requests.post(url, headers=headers, json=payload)
            response.raise_for_status()
            api_response_data = response.json()
            api_response = RadientTokenRefreshAPIResponse.model_validate(api_response_data)

            # The actual token data is in api_response.result
            return api_response.result
        except requests.exceptions.RequestException as e:
            error_body = self._surfaceable_body(response_body(e))
            raise RuntimeError(
                f"Failed to refresh token: {str(e)}, Response Body: {error_body}"
            ) from e
        except Exception as e:
            raise RuntimeError(f"Failed to refresh token: {str(e)}") from e

    # Transcription Methods
    def create_transcription(
        self,
        file_path: str,
        model: Optional[str] = None,
        prompt: Optional[str] = None,
        response_format: Optional[str] = "json",
        temperature: Optional[float] = 0.0,
        language: Optional[str] = None,
        provider: Optional[str] = None,
        session_id: Optional[str] = None,
        client_request_id: Optional[str] = None,
        remove_disfluencies: Optional[bool] = None,
        include_audio_events: Optional[bool] = None,
        edit_instruction: Optional[str] = None,
        speaker_isolation: Optional[str] = None,
        voice_profile_id: Optional[str] = None,
        isolation_sensitivity: Optional[str] = None,
        isolation_fail_mode: Optional[str] = None,
        *,
        audio_bytes: Optional[bytes] = None,
        post: Optional[Callable[..., requests.Response]] = None,
    ) -> RadientTranscriptionResponseData:
        """Create an audio transcription using the Radient API.

        Args:
            file_path (str): Path to the audio file, or just the multipart filename
                when the caller already has the bytes.
            audio_bytes (bytes): Buffered mobile upload; no filesystem access.
            post: Optional HTTP POST callable (e.g. ``RadientSttTransport.post``)
                for keep-alive connection pooling on file-path or buffered uploads.
            model (Optional[str]): Transcription model id. Defaults to None, which
                                   sends no `model` field and leaves the choice to
                                   the Radient agent-server's configured default.
            prompt (Optional[str]): Optional text prompt to guide the model. Max 1000 chars.
            response_format (Optional[str]): Format of the response ('json', 'text', 'srt',
                                             'verbose_json', 'vtt'). Defaults to "json".
            temperature (Optional[float]): Sampling temperature (0-2). Defaults to 0.0.
            language (Optional[str]): Language of audio in ISO-639-1 format (e.g., "en").
            provider (Optional[str]): Transcription provider. Defaults to None, which
                                      sends no `provider` field and leaves the choice
                                      to the Radient agent-server's configured
                                      default. Most providers require a `model` id
                                      they actually serve, but nothing here enforces
                                      the pairing: whatever the caller passes is
                                      forwarded, and no model is invented for it.
            session_id (Optional[str]): Optional client correlation id (PR-3); sent
                as ``X-Radient-Client-Session-Id`` so the server's usage row can be
                read back against this session. Omitted, and the request stays
                byte-identical, when None or ungrammatical.
            client_request_id (Optional[str]): Optional correlation id for THIS
                call (``X-Radient-Client-Request-Id``); see ``session_id``.
            remove_disfluencies (Optional[bool]): Provider-neutral native cleanup
                control. None omits it; explicit false is serialized as false.
            include_audio_events (Optional[bool]): Native audio-event annotation control.
            edit_instruction (Optional[str]): Optional provider edit, max 2000 characters.
                Core cleanup mode ``edit`` remains refused; this is a transport capability.

        Returns:
            RadientTranscriptionResponseData: The transcription result.

        Raises:
            RuntimeError: If the API key is not set, or for an unforeseen internal
                fault. Deliberately a *plain* RuntimeError: the daemon's route
                reports it as a 500, so anything upstream-shaped must not use it.
            APIError: If Radient or the provider it called rejected the request.
                Subclasses RuntimeError, so existing handlers keep catching it,
                and carries the upstream status and body so the route can pick a
                status its own caller can act on.
            ValueError: If input parameters are invalid.
            FileNotFoundError: If the audio file does not exist.
        """
        if not self.api_key:
            raise RuntimeError("RADIENT_API_KEY is not configured. Cannot create transcription.")

        url = f"{self.base_url}/tools/transcriptions"
        # Headers for multipart/form-data will be set by requests library,
        # but we still need Authorization.
        headers = self._get_headers(content_type=None, require_api_key=True)
        headers.update(_correlation_headers(session_id, client_request_id))

        form_data: Dict[str, Any] = {}
        if model:
            form_data["model"] = model
        if prompt:
            if len(prompt) > 1000:
                raise ValueError("Prompt cannot exceed 1000 characters.")
            form_data["prompt"] = prompt
        if response_format:
            form_data["response_format"] = response_format
        if temperature is not None:
            if not (0 <= temperature <= 2):
                raise ValueError("Temperature must be between 0 and 2.")
            form_data["temperature"] = str(temperature)  # Form data sends as string
        if language:
            form_data["language"] = language
        if provider:
            form_data["provider"] = provider
        for name, value in (
            ("remove_disfluencies", remove_disfluencies),
            ("include_audio_events", include_audio_events),
        ):
            if value is not None:
                if not isinstance(value, bool):
                    raise ValueError(f"{name} must be a boolean.")
                # Multipart has no boolean primitive: explicit false must not
                # collapse into omission or a truthiness check.
                form_data[name] = "true" if value else "false"
        if edit_instruction is not None:
            if not isinstance(edit_instruction, str):
                raise ValueError("edit_instruction must be a string.")
            if len(edit_instruction) > 2000:
                raise ValueError("edit_instruction cannot exceed 2000 characters.")
            form_data["edit_instruction"] = edit_instruction

        normalized_isolation: Optional[str] = None
        if speaker_isolation is not None:
            if not isinstance(speaker_isolation, str) or speaker_isolation not in (
                "none",
                "first_speaker",
                "voiceprint",
            ):
                raise ValueError(
                    "speaker_isolation must be one of: none, first_speaker, voiceprint."
                )
            normalized_isolation = speaker_isolation
            form_data["speaker_isolation"] = normalized_isolation
        if voice_profile_id is not None:
            if not isinstance(voice_profile_id, str) or not voice_profile_id.strip():
                raise ValueError("voice_profile_id must be a non-empty string.")
            if normalized_isolation in ("none", "first_speaker"):
                raise ValueError(
                    "voice_profile_id may only be paired with speaker_isolation='voiceprint'."
                )
            form_data["voice_profile_id"] = voice_profile_id.strip()
        if isolation_sensitivity is not None:
            if not isinstance(isolation_sensitivity, str) or isolation_sensitivity not in (
                "relaxed",
                "standard",
                "strict",
            ):
                raise ValueError("isolation_sensitivity must be one of: relaxed, standard, strict.")
            form_data["isolation_sensitivity"] = isolation_sensitivity
        if isolation_fail_mode is not None:
            if not isinstance(isolation_fail_mode, str) or isolation_fail_mode not in (
                "closed",
                "degraded_passthrough",
            ):
                raise ValueError(
                    "isolation_fail_mode must be one of: closed, degraded_passthrough."
                )
            form_data["isolation_fail_mode"] = isolation_fail_mode
        effective_isolation = normalized_isolation or (
            "voiceprint" if "voice_profile_id" in form_data else "none"
        )
        if "isolation_sensitivity" in form_data and effective_isolation != "voiceprint":
            raise ValueError(
                "isolation_sensitivity is only valid when speaker_isolation='voiceprint'."
            )
        if effective_isolation != "none" and edit_instruction:
            raise ValueError("edit_instruction cannot be combined with speaker_isolation.")

        # Bound before the try so the parse-failure handler inside can still
        # report the upstream status and body when requests.post() itself never
        # returned a response.
        response: Optional[requests.Response] = None
        try:
            if audio_bytes is None:
                with open(file_path, "rb") as audio_file:
                    files = {"file": (file_path, audio_file)}
                    # Refuse 3xx redirects so neither the personal OAuth bearer
                    # nor raw audio bytes are ever replayed (S-2 / RFC §5.1).
                    response = (post or requests.post)(
                        url,
                        headers=headers,
                        data=form_data,
                        files=files,
                        allow_redirects=False,
                    )
                self._refuse_redirect(response)
            else:
                # A 307/308 would replay the recording, even with zero retries.
                response = (post or requests.post)(
                    url,
                    headers=headers,
                    data=form_data,
                    files={"file": (file_path, audio_bytes)},
                    allow_redirects=False,
                )
                if response.is_redirect:
                    raise requests.HTTPError("Unexpected transcription redirect", response=response)
            response.raise_for_status()
            try:
                api_response_data = response.json()
                api_response = RadientTranscriptionAPIResponse.model_validate(api_response_data)
            except ValueError as e:
                # A response that is not the documented shape. json() and
                # pydantic's model_validate both raise ValueError -- and requests'
                # own decode error is *also* an InvalidJSONError, i.e. a
                # RequestException. Caught here, while the response is still in
                # hand, so the body survives; the outer handler would report it
                # as a body-less transport failure.
                raise APIError(
                    f"Failed to create transcription: unexpected response from Radient ({e})",
                    status_code=response.status_code,
                    body=self._surfaceable_body(scrubbed_response_body(response)),
                ) from e

            if api_response.error:
                # Radient reports a provider failure in a 200 body as often as in
                # an error status, and this branch is where the provider's own
                # words arrive ("... (insufficient_quota): You have no credits
                # remaining"). That is an upstream failure, not a fault of ours,
                # so it is typed as one instead of being flattened into a 500.
                raise APIError(
                    f"Failed to create transcription: {api_response.error} - {api_response.msg}",
                    status_code=response.status_code,
                    body=self._surfaceable_body(scrubbed_response_body(response)),
                )
            if not api_response.result:
                raise APIError(
                    "Failed to create transcription: No result data in response.",
                    status_code=response.status_code,
                    body=self._surfaceable_body(scrubbed_response_body(response)),
                )
            return api_response.result
        except FileNotFoundError:
            raise FileNotFoundError(f"Audio file not found: {file_path}")
        except requests.exceptions.RequestException as e:
            raise api_error_from_exception(
                e,
                prefix="Failed to create transcription",
                secrets=self._credential_values(),
            ) from e
        except APIError:
            # Raised above from a 2xx body carrying an error. Re-raise it
            # unchanged: the catch-all below would otherwise wrap it a second
            # time and bury the status and body the route classifies on.
            raise
        except Exception as e:
            raise RuntimeError(f"Failed to create transcription: {str(e)}") from e

    # ------------------------------------------------------------------
    # Stage A Voice Lock — personal-JWT voice-profile CRUD / consent / test
    #
    # Callers MUST construct this client with a personal OAuth bearer from
    # ``resolve_radient_oauth_access`` (RFC §5.1 / B1): org API keys are never
    # authorized for biometric voice profiles, and redirects are refused so
    # neither the personal bearer nor raw audio bytes are ever replayed.
    # ------------------------------------------------------------------

    def _voice_profile_request_error(
        self, exc: requests.exceptions.RequestException, *, prefix: str
    ) -> APIError:
        """Convert a requests failure into an ``APIError`` keeping ``error_code`` and body."""
        err = api_error_from_exception(exc, prefix=prefix, secrets=self._credential_values())
        # agent-server emits ``{"error": "...", "error_code": "..."}`` in addition
        # to ``code``; surface ``error_code`` on ``err.code`` when absent so
        # proxy routes return the server's exact machine code.
        if not err.code and err.body:
            try:
                parsed = json.loads(err.body)
            except ValueError:
                parsed = None
            if isinstance(parsed, dict):
                raw_code = parsed.get("error_code") or parsed.get("code")
                if not raw_code and isinstance(parsed.get("detail"), dict):
                    raw_code = parsed["detail"].get("error_code") or parsed["detail"].get("code")
                if isinstance(raw_code, str) and raw_code.strip():
                    err.code = raw_code.strip()
        return err

    def _unwrap_voice_profile_result(
        self, response: requests.Response, *, action: str
    ) -> Dict[str, Any]:
        """Parse a Radient ``APIResponse`` envelope for a voice-profile route."""
        self._refuse_redirect(response)
        try:
            payload = response.json()
        except ValueError as e:
            raise APIError(
                f"Failed to {action}: unexpected response from Radient ({e})",
                status_code=response.status_code,
                body=self._surfaceable_body(scrubbed_response_body(response)),
            ) from e
        if not isinstance(payload, dict):
            raise APIError(
                f"Failed to {action}: Radient returned a non-object JSON payload.",
                status_code=response.status_code,
                body=self._surfaceable_body(scrubbed_response_body(response)),
            )
        if payload.get("error"):
            raw_code = payload.get("error_code") or payload.get("code")
            raise APIError(
                f"Failed to {action}: {payload.get('error')}",
                status_code=response.status_code,
                code=raw_code.strip() if isinstance(raw_code, str) and raw_code.strip() else None,
                body=self._surfaceable_body(scrubbed_response_body(response)),
            )
        result = payload.get("result")
        if not isinstance(result, dict):
            raise APIError(
                f"Failed to {action}: missing result object in Radient response.",
                status_code=response.status_code,
                body=self._surfaceable_body(scrubbed_response_body(response)),
            )
        return result

    def _require_profile_id(self, profile_id: str) -> str:
        cleaned = str(profile_id or "").strip()
        if (
            not cleaned
            or cleaned in (".", "..")
            or "/" in cleaned
            or "\\" in cleaned
            or ".." in cleaned
        ):
            raise ValueError("profile_id must be a non-empty identifier without path separators.")
        return quote(cleaned, safe="")

    def get_voice_profile_consent(self, *, timeout_s: float = 30.0) -> Dict[str, Any]:
        """Fetch Voice Lock consent disclosure (``GET /v1/tools/voice-profiles/consent``)."""
        if not self.api_key:
            raise RuntimeError("Radient personal credentials are required for Voice Lock.")
        url = f"{self.base_url}/tools/voice-profiles/consent"
        headers = self._get_headers(content_type="application/json", require_api_key=True)
        try:
            response = requests.get(url, headers=headers, allow_redirects=False, timeout=timeout_s)
            self._refuse_redirect(response)
            response.raise_for_status()
        except requests.exceptions.RequestException as e:
            raise self._voice_profile_request_error(
                e, prefix="Failed to get Voice Lock consent disclosure"
            ) from e
        return self._unwrap_voice_profile_result(
            response, action="get Voice Lock consent disclosure"
        )

    def list_voice_profiles(self, *, timeout_s: float = 30.0) -> Dict[str, Any]:
        """List metadata for enrolled voice profiles (``GET /v1/tools/voice-profiles``)."""
        if not self.api_key:
            raise RuntimeError("Radient personal credentials are required for Voice Lock.")
        url = f"{self.base_url}/tools/voice-profiles"
        headers = self._get_headers(content_type="application/json", require_api_key=True)
        try:
            response = requests.get(url, headers=headers, allow_redirects=False, timeout=timeout_s)
            self._refuse_redirect(response)
            response.raise_for_status()
        except requests.exceptions.RequestException as e:
            raise self._voice_profile_request_error(
                e, prefix="Failed to list voice profiles"
            ) from e
        return self._unwrap_voice_profile_result(response, action="list voice profiles")

    def create_voice_profile(
        self,
        files: Sequence[Tuple[str, bytes, Optional[str]]],
        *,
        consent_accepted: bool,
        consent_version: str,
        label: Optional[str] = None,
        sensitivity: Optional[str] = None,
        is_default: Optional[bool] = None,
        timeout_s: float = 60.0,
    ) -> Dict[str, Any]:
        """Enroll a profile from 1–2 memory-only clips (``POST /v1/tools/voice-profiles``)."""
        if not self.api_key:
            raise RuntimeError("Radient personal credentials are required for Voice Lock.")
        if not files or len(files) > 2:
            raise ValueError("Voice profile enrollment requires 1 to 2 audio samples.")
        if not consent_accepted:
            raise ValueError("consent_accepted must be true to enroll a voice profile.")
        version = str(consent_version or "").strip()
        if not version:
            raise ValueError("consent_version is required to enroll a voice profile.")

        url = f"{self.base_url}/tools/voice-profiles"
        headers = self._get_headers(content_type=None, require_api_key=True)
        form_data: Dict[str, str] = {
            "consent_accepted": "true",
            "consent_version": version,
        }
        if label is not None and label.strip():
            form_data["label"] = label.strip()
        if sensitivity is not None and sensitivity.strip():
            if sensitivity.strip() not in ("relaxed", "standard", "strict"):
                raise ValueError("sensitivity must be one of: relaxed, standard, strict.")
            form_data["sensitivity"] = sensitivity.strip()
        if is_default is not None:
            form_data["is_default"] = "true" if is_default else "false"

        multipart_files = [
            (
                "files",
                (
                    filename or f"sample-{idx + 1}.wav",
                    data,
                    content_type or "application/octet-stream",
                ),
            )
            for idx, (filename, data, content_type) in enumerate(files)
        ]
        try:
            response = requests.post(
                url,
                headers=headers,
                data=form_data,
                files=multipart_files,
                allow_redirects=False,
                timeout=timeout_s,
            )
            self._refuse_redirect(response)
            response.raise_for_status()
        except requests.exceptions.RequestException as e:
            raise self._voice_profile_request_error(
                e, prefix="Failed to create voice profile"
            ) from e
        return self._unwrap_voice_profile_result(response, action="create voice profile")

    def update_voice_profile(
        self,
        profile_id: str,
        *,
        label: Optional[str] = None,
        sensitivity: Optional[str] = None,
        is_default: Optional[bool] = None,
        timeout_s: float = 30.0,
    ) -> Dict[str, Any]:
        """Update owned voice profile metadata (``PATCH /v1/tools/voice-profiles/:id``)."""
        if not self.api_key:
            raise RuntimeError("Radient personal credentials are required for Voice Lock.")
        encoded_id = self._require_profile_id(profile_id)
        body: Dict[str, Any] = {}
        if label is not None:
            body["label"] = label
        if sensitivity is not None:
            if sensitivity not in ("relaxed", "standard", "strict"):
                raise ValueError("sensitivity must be one of: relaxed, standard, strict.")
            body["sensitivity"] = sensitivity
        if is_default is not None:
            body["is_default"] = bool(is_default)
        if not body:
            raise ValueError("At least one field (label, sensitivity, is_default) is required.")

        url = f"{self.base_url}/tools/voice-profiles/{encoded_id}"
        headers = self._get_headers(content_type="application/json", require_api_key=True)
        try:
            response = requests.patch(
                url, headers=headers, json=body, allow_redirects=False, timeout=timeout_s
            )
            self._refuse_redirect(response)
            response.raise_for_status()
        except requests.exceptions.RequestException as e:
            raise self._voice_profile_request_error(
                e, prefix="Failed to update voice profile"
            ) from e
        return self._unwrap_voice_profile_result(response, action="update voice profile")

    def add_voice_profile_sample(
        self,
        profile_id: str,
        *,
        filename: str,
        audio_bytes: bytes,
        content_type: Optional[str] = None,
        timeout_s: float = 60.0,
    ) -> Dict[str, Any]:
        """Append one calibration sample (``POST /v1/tools/voice-profiles/:id/samples``)."""
        if not self.api_key:
            raise RuntimeError("Radient personal credentials are required for Voice Lock.")
        encoded_id = self._require_profile_id(profile_id)
        if not audio_bytes:
            raise ValueError("audio_bytes must be non-empty.")

        url = f"{self.base_url}/tools/voice-profiles/{encoded_id}/samples"
        headers = self._get_headers(content_type=None, require_api_key=True)
        files = {
            "file": (
                filename or "sample.wav",
                audio_bytes,
                content_type or "application/octet-stream",
            )
        }
        try:
            response = requests.post(
                url, headers=headers, files=files, allow_redirects=False, timeout=timeout_s
            )
            self._refuse_redirect(response)
            response.raise_for_status()
        except requests.exceptions.RequestException as e:
            raise self._voice_profile_request_error(
                e, prefix="Failed to add voice profile sample"
            ) from e
        return self._unwrap_voice_profile_result(response, action="add voice profile sample")

    def delete_voice_profile(self, profile_id: str, *, timeout_s: float = 30.0) -> Dict[str, Any]:
        """Hard-delete an owned voice profile (``DELETE /v1/tools/voice-profiles/:id``)."""
        if not self.api_key:
            raise RuntimeError("Radient personal credentials are required for Voice Lock.")
        encoded_id = self._require_profile_id(profile_id)
        url = f"{self.base_url}/tools/voice-profiles/{encoded_id}"
        headers = self._get_headers(content_type="application/json", require_api_key=True)
        try:
            response = requests.delete(
                url, headers=headers, allow_redirects=False, timeout=timeout_s
            )
            self._refuse_redirect(response)
            response.raise_for_status()
        except requests.exceptions.RequestException as e:
            raise self._voice_profile_request_error(
                e, prefix="Failed to delete voice profile"
            ) from e
        return self._unwrap_voice_profile_result(response, action="delete voice profile")

    def test_voice_profile(
        self,
        profile_id: str,
        *,
        filename: str,
        audio_bytes: bytes,
        content_type: Optional[str] = None,
        sensitivity: Optional[str] = None,
        timeout_s: float = 60.0,
    ) -> Dict[str, Any]:
        """Dry-run score an audio clip (``POST /v1/tools/voice-profiles/:id/test``)."""
        if not self.api_key:
            raise RuntimeError("Radient personal credentials are required for Voice Lock.")
        encoded_id = self._require_profile_id(profile_id)
        if not audio_bytes:
            raise ValueError("audio_bytes must be non-empty.")

        url = f"{self.base_url}/tools/voice-profiles/{encoded_id}/test"
        headers = self._get_headers(content_type=None, require_api_key=True)
        form_data: Dict[str, str] = {}
        if sensitivity is not None and sensitivity.strip():
            if sensitivity.strip() not in ("relaxed", "standard", "strict"):
                raise ValueError("sensitivity must be one of: relaxed, standard, strict.")
            form_data["sensitivity"] = sensitivity.strip()
        files = {
            "file": (
                filename or "test.wav",
                audio_bytes,
                content_type or "application/octet-stream",
            )
        }
        try:
            response = requests.post(
                url,
                headers=headers,
                data=form_data or None,
                files=files,
                allow_redirects=False,
                timeout=timeout_s,
            )
            self._refuse_redirect(response)
            response.raise_for_status()
        except requests.exceptions.RequestException as e:
            raise self._voice_profile_request_error(e, prefix="Failed to test voice profile") from e
        return self._unwrap_voice_profile_result(response, action="test voice profile")

    # ------------------------------------------------------------------
    # Long-form chunked transcription sessions (``/v1/tools/transcriptions/sessions*``)
    #
    # Matches ``radient-ml/agent-server`` PR #782: accepts either a personal
    # OAuth bearer or a Radient API key, refuses redirects so credentials and
    # audio bytes are never replayed, and preserves upstream ``status_code``
    # and machine ``code`` (including ``501 transcription_sessions_disabled``
    # for dark-flag client fallback).
    # ------------------------------------------------------------------

    _TRANSCRIPTION_SESSION_ID_RE = re.compile(r"^tsess_[0-9a-fA-F-]+$")

    @classmethod
    def _require_transcription_session_id(cls, transcription_session_id: str) -> str:
        # Reject newlines explicitly because Python's ``$`` matches before a trailing ``\n``.
        if (
            not isinstance(transcription_session_id, str)
            or not transcription_session_id
            or "\n" in transcription_session_id
            or "\r" in transcription_session_id
            or not cls._TRANSCRIPTION_SESSION_ID_RE.fullmatch(transcription_session_id)
        ):
            raise ValueError("transcription_session_id must match ^tsess_[0-9a-fA-F-]+$.")
        return quote(transcription_session_id, safe="")

    def _transcription_session_error(
        self,
        response: Optional[requests.Response],
        *,
        fallback_message: str,
    ) -> APIError:
        """Build an ``APIError`` preserving ``status_code`` and machine ``code``.

        Uses :func:`api_error_from_response` so raw upstream bodies and
        credentials are never surfaced, while also recognizing ``error_code``
        and ``detail.{code,error_code,message}`` shapes emitted by agent-server.
        """
        secrets = self._credential_values()
        err = api_error_from_response(
            response,
            fallback_message=fallback_message,
            secrets=secrets,
        )
        if response is None:
            return err
        try:
            parsed = json.loads(response.content.decode(errors="replace"))
        except (TypeError, ValueError):
            return err
        if not isinstance(parsed, dict):
            return err

        if not err.code:
            raw_code = parsed.get("error_code") or parsed.get("code")
            detail = parsed.get("detail")
            if not raw_code and isinstance(detail, dict):
                raw_code = detail.get("error_code") or detail.get("code")
            if isinstance(raw_code, str) and raw_code.strip():
                err.code = scrub_secrets(raw_code.strip(), secrets)

        # If api_error_from_response fell back to the generic HTTP message because
        # the server sent ``msg``/``message``/``detail`` instead of ``error``,
        # surface that designed prose without quoting raw HTML or stack traces.
        default_msg = f"{fallback_message} (HTTP {response.status_code})"
        if str(err) == default_msg:
            prose: Optional[str] = None
            for key in ("msg", "message"):
                val = parsed.get(key)
                if isinstance(val, str) and val.strip():
                    prose = val.strip()
                    break
            if prose is None:
                detail = parsed.get("detail")
                if isinstance(detail, str) and detail.strip():
                    prose = detail.strip()
                elif isinstance(detail, dict):
                    for key in ("message", "error", "detail"):
                        val = detail.get(key)
                        if isinstance(val, str) and val.strip():
                            prose = val.strip()
                            break
            if prose:
                return APIError(
                    scrub_secrets(prose, secrets),
                    status_code=err.status_code,
                    code=err.code,
                    details=err.details,
                )
        return err

    def _unwrap_transcription_session_result(
        self, response: requests.Response, *, action: str
    ) -> Dict[str, Any]:
        """Parse a Radient ``{"result": ...}`` envelope for a transcription session call."""
        self._refuse_redirect(response)
        secrets = self._credential_values()
        try:
            payload = response.json()
        except ValueError as e:
            raise APIError(
                f"Failed to {action}: unexpected response from Radient ({e})",
                status_code=response.status_code,
            ) from e
        if not isinstance(payload, dict):
            raise APIError(
                f"Failed to {action}: Radient returned a non-object JSON payload.",
                status_code=response.status_code,
            )
        if payload.get("error"):
            raw_code = payload.get("error_code") or payload.get("code")
            safe_code = (
                scrub_secrets(raw_code.strip(), secrets)
                if isinstance(raw_code, str) and raw_code.strip()
                else None
            )
            raise APIError(
                scrub_secrets(f"Failed to {action}: {payload.get('error')}", secrets),
                status_code=response.status_code,
                code=safe_code,
            )
        result = payload.get("result")
        if not isinstance(result, dict):
            raise APIError(
                f"Failed to {action}: missing result object in Radient response.",
                status_code=response.status_code,
            )
        return result

    def create_transcription_session(
        self,
        *,
        provider: Optional[str] = None,
        model: Optional[str] = None,
        language: Optional[str] = None,
        vad_mode: Optional[str] = None,
        remove_disfluencies: Optional[bool] = None,
        include_audio_events: Optional[bool] = None,
        idempotency_key: Optional[str] = None,
        session_id: Optional[str] = None,
        client_request_id: Optional[str] = None,
        timeout_s: float = 30.0,
    ) -> Dict[str, Any]:
        """Start a chunked transcription session (``POST /v1/tools/transcriptions/sessions``)."""
        if not self.api_key:
            raise RuntimeError(
                "RADIENT_API_KEY is not configured. Cannot create transcription session."
            )

        url = f"{self.base_url}/tools/transcriptions/sessions"
        headers = self._get_headers(content_type="application/json", require_api_key=True)
        headers.update(_correlation_headers(session_id, client_request_id))

        body: Dict[str, Any] = {}
        if provider:
            body["provider"] = provider
        if model:
            body["model"] = model
        if language:
            body["language"] = language
        if vad_mode:
            body["vad_mode"] = vad_mode
        for name, value in (
            ("remove_disfluencies", remove_disfluencies),
            ("include_audio_events", include_audio_events),
        ):
            if value is not None:
                if not isinstance(value, bool):
                    raise ValueError(f"{name} must be a boolean.")
                body[name] = value
        if idempotency_key is not None and idempotency_key.strip():
            clean_key = idempotency_key.strip()
            headers["Idempotency-Key"] = clean_key
            body["idempotency_key"] = clean_key

        try:
            response = requests.post(
                url,
                headers=headers,
                json=body,
                allow_redirects=False,
                timeout=timeout_s,
            )
            self._refuse_redirect(response)
            response.raise_for_status()
        except requests.exceptions.RequestException as e:
            raise self._transcription_session_error(
                e.response,
                fallback_message="Failed to create transcription session",
            ) from e
        return self._unwrap_transcription_session_result(
            response, action="create transcription session"
        )

    def append_transcription_session_chunk(
        self,
        transcription_session_id: str,
        *,
        file_path: str,
        audio_bytes: bytes,
        chunk_index: int,
        idempotency_key: str,
        content_type: Optional[str] = None,
        session_id: Optional[str] = None,
        client_request_id: Optional[str] = None,
        post: Optional[Callable[..., requests.Response]] = None,
        timeout_s: float = 180.0,
    ) -> Dict[str, Any]:
        """Upload one complete container chunk (``POST .../transcriptions/sessions/:id/chunks``)."""
        if not self.api_key:
            raise RuntimeError(
                "RADIENT_API_KEY is not configured. Cannot upload transcription chunk."
            )
        encoded_id = self._require_transcription_session_id(transcription_session_id)
        if not audio_bytes:
            raise ValueError("audio_bytes must be non-empty.")
        if not isinstance(chunk_index, int) or isinstance(chunk_index, bool) or chunk_index < 0:
            raise ValueError("chunk_index must be a non-negative integer.")
        clean_key = str(idempotency_key or "").strip()
        if not clean_key:
            raise ValueError("idempotency_key is required for transcription session chunks.")

        url = f"{self.base_url}/tools/transcriptions/sessions/{encoded_id}/chunks"
        headers = self._get_headers(content_type=None, require_api_key=True)
        headers.update(_correlation_headers(session_id, client_request_id))
        headers["Idempotency-Key"] = clean_key

        form_data: Dict[str, str] = {
            "chunk_index": str(chunk_index),
            "idempotency_key": clean_key,
        }
        raw_name = os.path.basename((file_path or "").replace("\\", "/"))
        filename = raw_name if raw_name and raw_name not in (".", "..") else "chunk.webm"
        files = {
            "file": (
                filename,
                audio_bytes,
                content_type or "application/octet-stream",
            )
        }

        try:
            response = (post or requests.post)(
                url,
                headers=headers,
                data=form_data,
                files=files,
                allow_redirects=False,
                timeout=timeout_s,
            )
            self._refuse_redirect(response)
            response.raise_for_status()
        except requests.exceptions.RequestException as e:
            raise self._transcription_session_error(
                e.response,
                fallback_message="Failed to append transcription session chunk",
            ) from e
        return self._unwrap_transcription_session_result(
            response, action="append transcription session chunk"
        )

    def complete_transcription_session(
        self,
        transcription_session_id: str,
        *,
        session_id: Optional[str] = None,
        client_request_id: Optional[str] = None,
        timeout_s: float = 180.0,
    ) -> Dict[str, Any]:
        """Finalize a transcription session and flush trailing speech (``POST .../complete``)."""
        if not self.api_key:
            raise RuntimeError(
                "RADIENT_API_KEY is not configured. Cannot complete transcription session."
            )
        encoded_id = self._require_transcription_session_id(transcription_session_id)
        url = f"{self.base_url}/tools/transcriptions/sessions/{encoded_id}/complete"
        headers = self._get_headers(content_type=None, require_api_key=True)
        headers.update(_correlation_headers(session_id, client_request_id))
        try:
            response = requests.post(
                url,
                headers=headers,
                allow_redirects=False,
                timeout=timeout_s,
            )
            self._refuse_redirect(response)
            response.raise_for_status()
        except requests.exceptions.RequestException as e:
            raise self._transcription_session_error(
                e.response,
                fallback_message="Failed to complete transcription session",
            ) from e
        return self._unwrap_transcription_session_result(
            response, action="complete transcription session"
        )

    def get_transcription_session(
        self,
        transcription_session_id: str,
        *,
        session_id: Optional[str] = None,
        client_request_id: Optional[str] = None,
        timeout_s: float = 30.0,
    ) -> Dict[str, Any]:
        """Fetch current status and accumulated text for a transcription session."""
        if not self.api_key:
            raise RuntimeError(
                "RADIENT_API_KEY is not configured. Cannot get transcription session."
            )
        encoded_id = self._require_transcription_session_id(transcription_session_id)
        url = f"{self.base_url}/tools/transcriptions/sessions/{encoded_id}"
        headers = self._get_headers(content_type="application/json", require_api_key=True)
        headers.update(_correlation_headers(session_id, client_request_id))
        try:
            response = requests.get(
                url,
                headers=headers,
                allow_redirects=False,
                timeout=timeout_s,
            )
            self._refuse_redirect(response)
            response.raise_for_status()
        except requests.exceptions.RequestException as e:
            raise self._transcription_session_error(
                e.response,
                fallback_message="Failed to get transcription session",
            ) from e
        return self._unwrap_transcription_session_result(
            response, action="get transcription session"
        )

    def cancel_transcription_session(
        self,
        transcription_session_id: str,
        *,
        session_id: Optional[str] = None,
        client_request_id: Optional[str] = None,
        timeout_s: float = 30.0,
    ) -> Dict[str, Any]:
        """Cancel a transcription session and free buffers (``DELETE .../sessions/:id``)."""
        if not self.api_key:
            raise RuntimeError(
                "RADIENT_API_KEY is not configured. Cannot cancel transcription session."
            )
        encoded_id = self._require_transcription_session_id(transcription_session_id)
        url = f"{self.base_url}/tools/transcriptions/sessions/{encoded_id}"
        headers = self._get_headers(content_type="application/json", require_api_key=True)
        headers.update(_correlation_headers(session_id, client_request_id))
        try:
            response = requests.delete(
                url,
                headers=headers,
                allow_redirects=False,
                timeout=timeout_s,
            )
            self._refuse_redirect(response)
            response.raise_for_status()
        except requests.exceptions.RequestException as e:
            raise self._transcription_session_error(
                e.response,
                fallback_message="Failed to cancel transcription session",
            ) from e
        return self._unwrap_transcription_session_result(
            response, action="cancel transcription session"
        )

    # Speech Generation Methods
    def create_speech(
        self,
        input_text: str,
        model: Optional[str] = None,
        voice: Optional[str] = None,
        instructions: Optional[str] = None,
        response_format: Optional[str] = "mp3",
        speed: Optional[float] = 1.0,
        provider: Optional[str] = "openai",
        language_code: Optional[str] = None,
        voice_descriptor: Optional[Dict[str, Any]] = None,
        session_id: Optional[str] = None,
        client_request_id: Optional[str] = None,
    ) -> bytes:
        """Generate speech from text using the Radient API.

        Args:
            input_text (str): The text to convert to speech.
            model (Optional[str]): The TTS model to use. Omitted from the request
                when None, so the hub's own default applies (the ElevenLabs
                plane's model choice is the hub's to make).
            voice (Optional[str]): The voice, or a voice alias (e.g. "female"),
                to use. Omitted when None.
            instructions (Optional[str]): Additional prompt with instructions for the
                speech generation (OpenAI provider only; ignored by ElevenLabs).
            response_format (Optional[str]): The audio format. Defaults to "mp3".
            speed (Optional[float]): The speech speed. Defaults to 1.0.
            provider (Optional[str]): The provider. Defaults to "openai".
            language_code (Optional[str]): ISO 639-1 language code for the
                synthesis. Omitted when None so the provider can auto-detect.
            voice_descriptor (Optional[Dict[str, Any]]): The provider-neutral
                voicing descriptor (descriptor v1), omitted when the caller has
                none so the request is byte-identical to the pre-descriptor
                one. An explicit legacy field alongside it WINS for its own
                field (the hub's per-field pin rule), which is why the
                speak-aloud route sends neither voice nor speed.
            session_id (Optional[str]): Optional client correlation id (PR-3),
                forwarded to :meth:`create_speech_response`.
            client_request_id (Optional[str]): Optional per-call correlation id
                (PR-3), forwarded the same way.

        Returns:
            bytes: The binary audio data of the generated speech.

        Raises:
            APIError: When the hub refuses the request (the status, the
                designed ``error`` prose and any machine code are carried).
            RuntimeError: If the API request fails in any other way.
        """
        audio, _headers = self.create_speech_response(
            input_text=input_text,
            model=model,
            voice=voice,
            instructions=instructions,
            response_format=response_format,
            speed=speed,
            provider=provider,
            language_code=language_code,
            voice_descriptor=voice_descriptor,
            session_id=session_id,
            client_request_id=client_request_id,
        )
        return audio

    def create_speech_response(
        self,
        input_text: str,
        model: Optional[str] = None,
        voice: Optional[str] = None,
        instructions: Optional[str] = None,
        response_format: Optional[str] = "mp3",
        speed: Optional[float] = 1.0,
        provider: Optional[str] = "openai",
        language_code: Optional[str] = None,
        voice_descriptor: Optional[Dict[str, Any]] = None,
        session_id: Optional[str] = None,
        client_request_id: Optional[str] = None,
    ) -> Tuple[bytes, Dict[str, str]]:
        """As :meth:`create_speech`, also returning the hub's response headers.

        Split out rather than made a flag on ``create_speech`` because the two
        callers want different things and neither should have to unwrap the
        other's shape: the legacy routes want bytes, and the cascade executor
        wants the hub's own ``X-Radient-Speech-*`` headers so it can relay the
        leg that ACTUALLY served (the echoed-actual-path rule) instead of
        claiming one. The hub's words are the only place that fact exists —
        the request names no leg when it carries a descriptor.

        ``session_id`` and ``client_request_id`` are the client correlation
        ids (PR-3): sent as ``X-Radient-Client-Session-Id`` /
        ``X-Radient-Client-Request-Id`` when grammatical, and omitted entirely
        otherwise — an absent pair leaves the request byte-identical to the
        pre-correlation one, which is what tolerates an older hub.
        """
        if not self.api_key:
            raise RuntimeError("RADIENT_API_KEY is not configured. Cannot create speech.")

        url = f"{self.base_url}/tools/speech"
        headers = self._get_headers(require_api_key=True)
        # The client correlation headers (PR-3): the hub stores a valid pair on
        # its usage row, which is how a charge reconciles back to the session
        # that asked for it. Omitted when absent/ungrammatical, so an older
        # hub sees a request indistinguishable from the pre-correlation one.
        headers.update(_correlation_headers(session_id, client_request_id))

        # Create the payload, excluding None values for optional fields. Model
        # and voice are omitted rather than defaulted here: the hub owns the
        # speech model choice, and a caller that named no voice must not have
        # one invented client-side.
        payload_data = {
            "input": input_text,
            "instructions": instructions,
            "model": model,
            "voice": voice,
            "response_format": response_format,
            "speed": speed,
            "provider": provider,
            "language_code": language_code,
            "voice_descriptor": voice_descriptor,
        }
        payload = {k: v for k, v in payload_data.items() if v is not None}

        try:
            response = requests.post(url, headers=headers, json=payload)
            response.raise_for_status()
            if _is_an_error_envelope(response):
                # A provider failure reported in a 200 body, which is a shape
                # Radient uses. Without this the error body -- including any
                # credential the upstream echoed into it -- is returned as audio
                # bytes and served to this daemon's own client, where no
                # ``HTTPException`` handler ever sees it. Raised as an upstream
                # failure so the route reports it as one, through the same
                # scrubbed body every other surfaced failure goes through.
                raise APIError(
                    "Failed to generate speech: Radient returned an error body with a "
                    f"{response.status_code} status",
                    status_code=response.status_code,
                    body=self._surfaceable_body(scrubbed_response_body(response)),
                )
            return response.content, dict(response.headers)
        except APIError:
            # Raised above from a 2xx body carrying an error. Re-raise it
            # unchanged: the catch-all below would otherwise wrap it a second
            # time and bury the status and body the route reads.
            raise
        except requests.exceptions.RequestException as e:
            # Extract the hub's designed refusal -- its ``error`` field, code
            # and details -- from the response. The raw body is deliberately
            # not carried further: it can hold vendor framing and echoed
            # request material, and the route classifies on the status this
            # error carries rather than on the body's text
            # (``api_error_from_response``'s docstring is the long form).
            raise api_error_from_response(
                e.response,
                fallback_message="Failed to generate speech",
                secrets=self._credential_values(),
            ) from e
        except Exception as e:
            raise RuntimeError(f"Failed to generate speech: {str(e)}") from e


# --- Instruction-set publication (the hub's document transport) ---------------
#
# The unit of publication is a single JSON document, `document_version: 1`,
# carrying an agent's instruction set. WHY A DOCUMENT AND NOT THE ZIP: the
# substrate is one text field, so a bundle carries nothing a body does not; it
# removes the untrusted-archive parsing surface from the new path entirely; and it
# is hashable as-is, which is what the hub's moderation content hash is taken
# over. Everything here mirrors agent-server's validator (contract §1) rather than
# re-deciding it: the refusal a user sees must not depend on which side refused
# it, so the rule text below is the same string the hub puts in
# `details.rule`, and the caps are the same numbers.

#: The document discriminator. An unrecognised value is refused rather than
#: parsed best-effort: a document that is not what the reader thinks it is must
#: never be half-understood.
INSTRUCTION_SET_DOCUMENT_TYPE = "radient.agent-instruction-set"

#: The schema version this client writes. The hub refuses `> 1` with
#: `details.supported_versions`, so an older hub answers honestly instead of
#: partially parsing a newer document.
INSTRUCTION_SET_DOCUMENT_VERSION = 1

#: Caps, mirroring agent-server's validator. Two of them are REUSED rather than
#: restated, because a second number is how the two sides drift apart:
#: `MAX_INSTRUCTIONS_CHARS` and `MAX_AGENT_NAME_CHARS` (the hub's
#: `models.AgentNameMaxChars`, which the local registry refuses to exceed when it
#: invents a name of its own — see `_collision_free_name`).
#:
#: The instruction cap is the one place the two sides now DIFFER: this side admits
#: 10,000 so a real role brief survives, while the hub side still validates a
#: publication at 8,000 (the bound this constant mirrored until now) — so a body
#: between the two is accepted locally and refused at publish until agent-server's
#: validator follows. The asymmetry is deliberate and temporary, and the hub's
#: number is agent-server's to state, not this file's to mirror.
INSTRUCTION_SET_DESCRIPTION_MAX_CHARS = 2000
INSTRUCTION_SET_WHEN_TO_USE_MAX_CHARS = 2000
INSTRUCTION_SET_TOOLS_MAX_ITEMS = 64
INSTRUCTION_SET_TOOL_MAX_CHARS = 64
INSTRUCTION_SET_TAGS_MAX_ITEMS = 32
INSTRUCTION_SET_TAG_MAX_CHARS = 64
INSTRUCTION_SET_CATEGORIES_MAX_ITEMS = 8
INSTRUCTION_SET_EFFORT_MAX_CHARS = 16

#: Caps for the optional ``model_suggestion``, mirroring agent-server's
#: ``ModelSuggestionHostingMaxChars``/``ModelSuggestionModelMaxChars``. The local
#: preflight exists precisely so a push the hub would refuse spends no upload;
#: these two numbers must not drift from the server's, or the local refusal and
#: the hub's stop agreeing about the same document (the ``HUB_TEAM_*`` precedent).
INSTRUCTION_SET_SUGGESTION_HOSTING_MAX_CHARS = 64
INSTRUCTION_SET_SUGGESTION_MODEL_MAX_CHARS = 128

#: The two kinds a document may declare. `kind` is explicit in a published
#: document because the receiving side cannot infer it the way local-operator
#: does locally (from a registry tag or a category).
INSTRUCTION_SET_KINDS = ("role", "specialist")

#: The hub's category enum. A category outside it is refused, not dropped: the
#: hub's category rail filters on these strings, so a free-text category would
#: produce a published row no filter can ever surface.
HUB_AGENT_CATEGORIES = (
    "investment",
    "accounting",
    "healthcare",
    "legal",
    "software",
    "security",
    "role_play",
    "personal_assistance",
    "education",
    "marketing",
    "sales",
    "research",
    "analysis",
    "management",
    "social_media",
    "other",
)

#: The content fields a caller may supply, in the schema's order. `document_type`
#: and `document_version` are deliberately absent: the CLIENT owns the schema it
#: writes, and letting a caller declare a version this code does not implement is
#: how a document gets sent that neither side understands.
#:
#: `model_suggestion` is deliberately absent too, and NOT because it is refused:
#: it is a document field but not a CONTENT field. It is the author's advisory
#: recommendation (consumed client-side at import), never a pin the receiver
#: applies verbatim, and keeping it out of this tuple is what keeps the desktop
#: republish OVERRIDES path (`validate_document_overrides`) unable to set it in
#: v1 -- the suggestion stays row-derived, so every other override guarantee
#: holds unchanged.
INSTRUCTION_SET_CONTENT_FIELDS = (
    "name",
    "description",
    "instructions",
    "kind",
    "when_to_use",
    "tools",
    "effort",
    "delegate",
    "version",
    "categories",
    "tags",
)

#: Every key a version-1 document is allowed to carry. The publish body's key set
#: is asserted against this in the tests, because it is the property the whole
#: standard exists to restore: an agent is its instruction set, and nothing about
#: the machine it was authored on rides along -- the model suggestion is an
#: explicit, advisory recommendation the author CHOSE to make, distinct from the
#: local row's own `hosting`/`model` pin, which stays refused by name.
INSTRUCTION_SET_FIELDS = (
    "document_type",
    "document_version",
    *INSTRUCTION_SET_CONTENT_FIELDS,
    "model_suggestion",
)

#: The SHAPE each overridable content field must have. Anything absent is text.
#:
#: WHY A SHAPE TABLE AND NOT JUST THE BUILDER'S OWN CHECKS: the builder coerces --
#: ``bool(delegate)``, ``list(tags)`` -- and a coercion publishes something the
#: caller did not ask for, silently. ``{"delegate": "false"}`` published ``true``
#: (the string is truthy), ``{"tags": "osint"}`` published five one-character
#: tags, and a list or an int where text belongs escaped the builder entirely as
#: an ``AttributeError`` -- a 500 blaming this machine for a request the hub would
#: have refused at decode with ``invalid_instruction_set``. So the shape is refused
#: HERE, with the rule text and the field the hub would use, before the builder
#: can coerce anything.
#:
#: ``bool`` rather than "accepts 0/1": the wire says true or false, Python's
#: ``bool`` is the only value whose meaning is not a guess, and ``isinstance(1,
#: bool)`` is False, so an int is refused rather than reinterpreted.
INSTRUCTION_SET_FIELD_SHAPES: Dict[str, str] = {
    "tools": "list",
    "categories": "list",
    "tags": "list",
    "delegate": "bool",
}

#: The rule text per shape, phrased as the hub phrases the rules it states itself
#: ("must be at most N characters", "must hold at most N items"), because
#: ``details.rule`` is what the desktop app's inline error quotes.
INSTRUCTION_SET_SHAPE_RULES: Dict[str, str] = {
    "str": "must be a string",
    "list": "must be a list of strings",
    "bool": "must be true or false",
}


def _matches_field_shape(value: Any, shape: str) -> bool:
    """Whether an override value has the shape its field requires.

    A ``str`` is deliberately NOT a list, however sequence-like it is: that is
    the whole production bug -- ``list("osint")`` is five tags -- and a check
    written as ``isinstance(value, (list, tuple))`` cannot make that mistake.
    """

    if shape == "list":
        return isinstance(value, (list, tuple)) and all(isinstance(item, str) for item in value)
    if shape == "bool":
        return isinstance(value, bool)
    return isinstance(value, str)


#: Whitespace that is ALSO a control character: Go's `unicode.IsSpace ∩
#: unicode.IsControl`, which is the tab, the vertical tab, the form feed, the
#: line and carriage returns and NEL. Spelled out rather than written as
#: `character.isspace()`, because Python's `str.isspace()` additionally calls
#: U+001C..U+001F whitespace while Go reports those as control characters — and a
#: client that disagrees with the hub about WHICH rule a name broke is exactly
#: what this mirror exists to prevent.
_CONTROL_WHITESPACE = frozenset("\t\n\v\f\r\x85")


class InstructionSetError(ValueError):
    """A document refused before it was sent, in the hub's own vocabulary.

    ``field`` and ``rule`` are the same two values the hub returns as
    ``details`` for a refusal it makes, and the message is the same sentence the
    hub composes, so a caller renders a locally-refused document and a
    hub-refused one identically — one switch on one code, not two error paths.
    """

    def __init__(self, field: str, rule: str) -> None:
        super().__init__(f"The agent document is not valid: {field} {rule}.")
        self.field = field
        self.rule = rule

    @property
    def details(self) -> Dict[str, Any]:
        """The machine-readable half, shaped as the hub's ``details``."""

        return {"field": self.field, "rule": self.rule}


def _name_rule(name: str) -> Optional[str]:
    """The rule a published name breaks, or ``None`` when it is acceptable.

    Mirrors ``models.ValidateAgentName`` in agent-server: the same characters, the
    same order and the same rule text, because ``details.rule`` is what the
    desktop app's inline error quotes — a document refused here and one refused by
    the hub must read identically.

    THE ONE RULE THIS DELIBERATELY DOES NOT MIRROR IS THE WHITESPACE BAN.
    agent-server refuses any whitespace in a published name today, and is in the
    middle of relaxing exactly that (`dev-name-spaces`, `0a44f50`): the live
    marketplace is already spelled with ordinary spaces — 21 public rows, 13 of
    them in case-insensitive duplicate groups (Twitter, Product Manager, Codey,
    gitbot, Job automation for auto apply) — so the rule is being changed to
    "collapse every run of Unicode whitespace to one U+0020 and trim the ends".
    A client cannot mirror a rule that is moving: refusing an ordinary space here
    would refuse a name the hub is about to accept (a client bound stricter than
    the server is a bug report), and refusing it only after the change would mean
    the same release behaves differently against two hub versions. So whitespace
    is sent AS THE AUTHOR WROTE IT and the hub decides — today it answers 422
    ``invalid_instruction_set`` with ``details.field = "name"`` and the rule, which
    this route carries through unchanged, and after the relaxation it normalises
    and stores the name.

    Whitespace that is ALSO a control character (the tab, the vertical tab, the
    form feed, the line controls and NEL) stays refused, with the hub's own text
    for it: no legitimate name contains one, and the published-validator order
    reports those as whitespace rather than as control characters, so dropping the
    check would put a different ``details.rule`` on the same input than the hub's.

    Names are also file names on the machine that pulls them, and on a public
    marketplace a name whose rendered form differs from its bytes is a spoofing
    surface — that is what the bidi/control/format rules below are for, and why
    they are checked in the hub's order (bidi first, so its own rule text wins).
    """

    trimmed = name.strip()
    if not trimmed:
        return "must not be empty"
    if len(trimmed) > MAX_AGENT_NAME_CHARS:
        return f"must be at most {MAX_AGENT_NAME_CHARS} characters"
    if any(character in trimmed for character in ("/", "\\", ":")):
        return 'must not contain "/", "\\" or ":"'
    if any(
        "\u202a" <= character <= "\u202e" or "\u2066" <= character <= "\u2069"
        for character in trimmed
    ):
        return "must not contain Unicode bidirectional override characters"
    if any(character in _CONTROL_WHITESPACE for character in trimmed):
        return "must not contain whitespace"
    # `unicodedata.category == "Cc"` is Go's `unicode.IsControl` (the Cc table),
    # not `str.isprintable`: isprintable is False for every format character too,
    # which would report a name containing an invisible joiner as a control-char
    # violation and send its author looking for something that is not there.
    if any(unicodedata.category(character) == "Cc" for character in trimmed):
        return "must not contain control characters"
    # Format characters (Cf) render as nothing, so `reviewer` + U+200B and
    # `reviewer` draw identically while being two different keys: the shadowing an
    # exact local name lookup cannot see. The hub refuses them under this text
    # rather than folding them away, because folding would silently rewrite the
    # author's name.
    if any(unicodedata.category(character) == "Cf" for character in trimmed):
        return "must not contain invisible Unicode formatting characters"
    if trimmed[0] in "-." or trimmed[-1] in "-.":
        return 'must not begin or end with "-" or "."'
    return None


def _items_rule(values: Sequence[str], *, max_items: int, max_item_chars: int) -> Optional[str]:
    """The rule a list field breaks, or ``None``.

    One implementation for tools and tags: both are "at most N items of 1..M
    characters", and the hub reports the same two rules for both.
    """

    if len(values) > max_items:
        return f"must hold at most {max_items} items"
    for value in values:
        if not value.strip() or len(value) > max_item_chars:
            return f"must hold items of 1 to {max_item_chars} characters"
    return None


def build_instruction_set_document(
    *,
    name: str,
    description: str,
    instructions: str,
    kind: str,
    version: str,
    when_to_use: str = "",
    tools: Optional[Sequence[str]] = None,
    effort: str = "",
    delegate: bool = False,
    categories: Optional[Sequence[str]] = None,
    tags: Optional[Sequence[str]] = None,
    model_suggestion: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Build the version-1 instruction-set document the hub publishes.

    The signature is the field set: every argument is a field of the document,
    so there is no parameter through which anything else — a conversation, an
    execution history, a pickled context, a working directory, a security
    prompt — could reach the wire. That is the guarantee this standard exists to
    restore, and it is structural here rather than a filter applied afterwards.

    The one argument that can name a model at all is ``model_suggestion``, and
    it is not the exception that weakens that guarantee: an explicit, ADVISORY
    ``{hosting, model}`` pair the author chose to recommend, consumed
    client-side at import — distinct from the row's own ``hosting``/``model``
    pin, whose names stay refused by the hub (a receiver that applied a pin
    verbatim would run a model its operator never chose). It is validated HERE
    with the hub's rules and stored trimmed, because on the consuming machine
    both members are lookup keys: a stored ``" openrouter"`` would fail over
    for a reason its author cannot see.

    The check order matches the hub's validator, because the order decides which
    field a malformed document is refused for and a client that reports a
    different field than the server would is a bug report waiting to be filed.

    Args:
        name: The agent's published name (1..128 characters, after trim). The
            spelling is sent as the author wrote it: whitespace is the hub's to
            normalise (see :func:`_name_rule`).
        description: What the agent does (1..2000 characters).
        instructions: The instruction body (1..:data:`MAX_INSTRUCTIONS_CHARS`
            characters). This is the publication; it is also the only field the
            hub's reviewer treats as behavioural evidence.
        kind: ``"role"`` or ``"specialist"``.
        version: The AUTHOR's version of their agent's content, free-form.
        when_to_use: Optional routing text (0..2000 characters).
        tools: Optional tool names (<=64 items of 1..64 characters).
        effort: Optional effort hint (<=16 characters).
        delegate: Whether the agent may delegate further. Sent explicitly even
            when false: it is a statement about the agent, not an absence.
        categories: Optional hub categories (<=8, from :data:`HUB_AGENT_CATEGORIES`).
        tags: Optional discovery tags (<=32 items of 1..64 characters).
        model_suggestion: Optional advisory ``{"hosting": ..., "model": ...}``
            recommendation for the profile. Omitted from the document entirely
            when ``None``; validated LAST (after ``version``), mirroring the
            server's order so both sides refuse a broken document the same way.

    Returns:
        The document, carrying `document_type`/`document_version` and only the
        supplied optional fields.

    Raises:
        InstructionSetError: When a field breaks a rule of contract §1.4/§1.5.
            ``field``/``rule`` say which one, in the hub's own words.
    """

    rule = _name_rule(name)
    if rule:
        raise InstructionSetError("name", rule)
    if not description.strip():
        raise InstructionSetError("description", "must not be empty")
    if len(description) > INSTRUCTION_SET_DESCRIPTION_MAX_CHARS:
        raise InstructionSetError(
            "description", f"must be at most {INSTRUCTION_SET_DESCRIPTION_MAX_CHARS} characters"
        )
    if not instructions.strip():
        raise InstructionSetError("instructions", "must not be empty")
    if len(instructions) > MAX_INSTRUCTIONS_CHARS:
        raise InstructionSetError(
            "instructions", f"must be at most {MAX_INSTRUCTIONS_CHARS} characters"
        )
    if kind not in INSTRUCTION_SET_KINDS:
        raise InstructionSetError("kind", 'must be "role" or "specialist"')
    if len(when_to_use) > INSTRUCTION_SET_WHEN_TO_USE_MAX_CHARS:
        raise InstructionSetError(
            "when_to_use", f"must be at most {INSTRUCTION_SET_WHEN_TO_USE_MAX_CHARS} characters"
        )
    tool_list = list(tools or ())
    rule = _items_rule(
        tool_list,
        max_items=INSTRUCTION_SET_TOOLS_MAX_ITEMS,
        max_item_chars=INSTRUCTION_SET_TOOL_MAX_CHARS,
    )
    if rule:
        raise InstructionSetError("tools", rule)
    if len(effort) > INSTRUCTION_SET_EFFORT_MAX_CHARS:
        raise InstructionSetError(
            "effort", f"must be at most {INSTRUCTION_SET_EFFORT_MAX_CHARS} characters"
        )
    category_list = list(categories or ())
    if len(category_list) > INSTRUCTION_SET_CATEGORIES_MAX_ITEMS:
        raise InstructionSetError(
            "categories", f"must hold at most {INSTRUCTION_SET_CATEGORIES_MAX_ITEMS} items"
        )
    for category in category_list:
        if category not in HUB_AGENT_CATEGORIES:
            raise InstructionSetError("categories", "must name categories from the server enum")
    tag_list = list(tags or ())
    rule = _items_rule(
        tag_list,
        max_items=INSTRUCTION_SET_TAGS_MAX_ITEMS,
        max_item_chars=INSTRUCTION_SET_TAG_MAX_CHARS,
    )
    if rule:
        raise InstructionSetError("tags", rule)
    if not version.strip():
        raise InstructionSetError("version", "must not be empty")
    # LAST, mirroring where the server's validator places the suggestion (after
    # `version`): refusal ORDER is part of the local/server agreement, so an
    # existing refusal for an earlier field never moves because this one exists.
    suggestion_pair: Optional[Dict[str, str]] = None
    if model_suggestion is not None:
        if not isinstance(model_suggestion, Mapping):
            raise InstructionSetError("model_suggestion", "must be an object")
        raw_hosting = model_suggestion.get("hosting")
        raw_model = model_suggestion.get("model")
        suggestion_hosting = raw_hosting.strip() if isinstance(raw_hosting, str) else ""
        suggestion_model = raw_model.strip() if isinstance(raw_model, str) else ""
        # The hub's sentence for a suggestion half is ONE count-free rule over
        # both the empty and the over-cap arm -- "must carry a hosting of 1 to
        # 64 characters" in agent-server's ``instruction_set.go`` -- and
        # ``InstructionSetError`` promises a locally refused document renders
        # like a hub-refused one, so both arms raise that sentence, merged
        # rather than split per arm (agent review + copy round 1, M1/C1).
        if (
            not suggestion_hosting
            or len(suggestion_hosting) > INSTRUCTION_SET_SUGGESTION_HOSTING_MAX_CHARS
        ):
            raise InstructionSetError(
                "model_suggestion",
                f"must carry a hosting of 1 to {INSTRUCTION_SET_SUGGESTION_HOSTING_MAX_CHARS}"
                " characters",
            )
        if (
            not suggestion_model
            or len(suggestion_model) > INSTRUCTION_SET_SUGGESTION_MODEL_MAX_CHARS
        ):
            raise InstructionSetError(
                "model_suggestion",
                f"must carry a model of 1 to {INSTRUCTION_SET_SUGGESTION_MODEL_MAX_CHARS}"
                " characters",
            )
        suggestion_pair = {"hosting": suggestion_hosting, "model": suggestion_model}

    document: Dict[str, Any] = {
        "document_type": INSTRUCTION_SET_DOCUMENT_TYPE,
        "document_version": INSTRUCTION_SET_DOCUMENT_VERSION,
        "name": name.strip(),
        "description": description,
        "instructions": instructions,
        "kind": kind,
    }
    # Optional fields are OMITTED when empty rather than sent as "": an empty
    # string is a value the hub stores and a client renders, whereas an absent
    # field is the absence the schema documents. `delegate` is the exception —
    # a boolean states something either way — and it is always sent.
    if when_to_use:
        document["when_to_use"] = when_to_use
    if tool_list:
        document["tools"] = tool_list
    if effort:
        document["effort"] = effort
    document["delegate"] = bool(delegate)
    document["version"] = version
    if category_list:
        document["categories"] = category_list
    if tag_list:
        document["tags"] = tag_list
    if suggestion_pair is not None:
        document["model_suggestion"] = suggestion_pair
    return document


def validate_document_overrides(overrides: Mapping[str, Any]) -> Dict[str, Any]:
    """Return the content fields a caller may override, refusing anything else.

    Used for the desktop app's edits: the UI holds the fields it is publishing, and
    this is what keeps "the fields it is publishing" and "the document's fields"
    the same set. An unknown key is refused rather than dropped, for the reason the
    hub refuses one — silent field-dropping is how a publisher believes it
    published something it did not — and ``document_type``/``document_version``
    are not overridable at all. A known field carrying a value of the wrong SHAPE
    is refused the same way, so a coercion the builder would have performed on the
    caller's behalf (``bool("false")`` is ``True``, ``list("osint")`` is five
    tags) cannot publish something the caller did not ask for, and a shape the
    builder cannot coerce is a 422 rather than an ``AttributeError`` reported as a
    failure of this machine.

    The FIRST unknown key in the caller's order is the one reported, matching the
    hub's streaming scan (a map's iteration order would make the reported field
    non-deterministic, and a non-deterministic error is untestable). The shape pass
    runs after it, in the same caller order, for the same reason.

    Args:
        overrides: The caller-supplied document fields.

    Returns:
        The same fields, validated as a known-key mapping of correctly shaped values.

    Raises:
        InstructionSetError: When a key is not part of a version-1 document, or a
            known key's value is not the shape that field takes.
    """

    for key in overrides:
        if key not in INSTRUCTION_SET_CONTENT_FIELDS:
            raise InstructionSetError(key, "is not a recognised field")
    for key, value in overrides.items():
        shape = INSTRUCTION_SET_FIELD_SHAPES.get(key, "str")
        if not _matches_field_shape(value, shape):
            raise InstructionSetError(key, INSTRUCTION_SET_SHAPE_RULES[shape])
    return dict(overrides)
