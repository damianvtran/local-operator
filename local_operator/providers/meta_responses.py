"""The Meta Responses wire dialect shared by BOTH Meta routes.

Two providers speak ``https://api.meta.ai/v1/responses`` and they must stay
separate products (see ``providers/registry.py``):

* ``meta-muse`` -- the UNOFFICIAL Muse Code subscription route
  (``meta_muse_client.MetaMuseClient``): an ``LLM|…`` device-minted key and a
  per-request ``response.subscription_usage`` receipt, refused without one.
* ``meta`` -- the official pay-as-you-go Meta Model API
  (``meta_model_api_client.MetaModelApiClient``): an ``LLM_…`` dashboard key,
  billed per token, no receipt.

What they share is the WIRE, not the billing: which Responses fields the host
accepts, how tool names must be spelled, how reasoning is replayed and how the
prompt cache is keyed. That dialect lives here once so a fix to it reaches both
routes, while everything that decides WHO PAYS (key grammar, receipt gate,
refusal wording) stays in the subclasses. Nothing here reads a credential.

Dialect facts (the subscription route's were observed on the wire; the PAYG
route's are Meta's own docs, read 2026-12-09):

* ``store: false`` and ``include: ["reasoning.encrypted_content"]`` on every
  request. That is the STATELESS shape Meta's Zero Data Retention teams require
  (https://dev.meta.ai/help/policies-and-privacy/zero-data-retention: "On
  Responses, leave store unset or set it to false", no ``previous_response_id``,
  reasoning carried by replaying encrypted reasoning). The base client never
  sends ``previous_response_id`` or ``background``, so this body works on a ZDR
  team unchanged.
* Only automatic function-tool selection: ``tool_choice`` is never sent
  (``none`` is honoured by omitting tools), and custom tools are refused.
* Tool names are restricted to ``[A-Za-z0-9_]{1,64}``; invalid names get a
  deterministic alias on the way out and are restored on the way back.
* A stable per-lineage ``prompt_cache_key`` (see :func:`muse_prompt_cache_key`).
"""

from __future__ import annotations

import copy
import hashlib
import json
import logging
import re
import uuid
from collections.abc import AsyncIterator
from contextvars import ContextVar
from typing import TYPE_CHECKING, Any

import httpx

from local_operator.harness.types import (
    ChatRequest,
    StreamEndEvent,
    StreamEvent,
    StreamToolCallDelta,
)
from local_operator.providers.clients import OpenAICompatClient
from local_operator.providers.failover import ProviderError
from local_operator.providers.failure_evidence import (
    carry_failure_evidence,
    stamp_transport,
)
from local_operator.providers.replay import visible_fingerprint

if TYPE_CHECKING:
    from local_operator.providers.auth_store import OAuthAccess

logger = logging.getLogger(__name__)

#: Per-request observation state. Context-local (not an instance attribute) so
#: an aside or a concurrent call on the same client can never borrow another
#: request's receipt, request id or error diagnostics.
_ACTIVE_OBSERVATION: ContextVar[dict[str, Any] | None] = ContextVar(
    "meta_responses_observation", default=None
)

#: Meta's documented rate-limit headers (https://dev.meta.ai/docs/pricing-rate-limits,
#: "Read rate-limit headers", read 2026-12-09). Integers only: anything else in
#: these headers is not something we can reason about and is dropped.
RATE_LIMIT_HEADERS: tuple[str, ...] = (
    "x-ratelimit-limit-requests",
    "x-ratelimit-remaining-requests",
    "x-ratelimit-limit-tokens",
    "x-ratelimit-remaining-tokens",
)


def tool_aliases(request: ChatRequest) -> dict[str, str]:
    """Give invalid names deterministic, collision-free Meta-compatible spellings."""
    originals = {tool.name for tool in request.tools}
    # Reserve original valid names first: a-b must not shadow a_b, regardless
    # of tool registration order or the contents of a prior replay transcript.
    occupied = {name for name in originals if re.fullmatch(r"[A-Za-z0-9_]{1,64}", name)}
    mapping: dict[str, str] = {}
    for name in sorted(originals):
        alias = re.sub(r"[^A-Za-z0-9_]", "_", name)[:64] or "tool"
        if alias != name:
            stem = alias
            digest = hashlib.sha256(name.encode()).hexdigest()[:12]
            attempt = 0
            # A hash candidate can itself be a reserved ORIGINAL name. Check
            # every final spelling; numeric retries guarantee progress without
            # assuming distinct digests and stay stable across replay/order.
            while alias in occupied:
                suffix = "_" + digest + (f"_{attempt}" if attempt else "")
                alias = stem[: 64 - len(suffix)] + suffix
                attempt += 1
        occupied.add(alias)
        mapping[name] = alias
    return mapping


def muse_prompt_cache_key(lineage: str | None) -> str | None:
    """Meta's ``prompt_cache_key`` for one cache lineage, or ``None`` without one.

    WHY the key is sent at all: Meta's prompt cache is keyed. Measured live on
    api.meta.ai/v1 (2026-12-09, muse-ember-1.1, identical 4.2K-token prefix):
    with no key ``cached_tokens`` was 0 on 5/5 repeats; with a stable key it was
    4084/4198 from the second request on, and 94-99% of each turn of a growing
    multi-turn ``input`` was cached. The key also selects the backend -- the
    same prefix under a different key is cold -- so it must be ONE value per
    lineage (session, or a fork's parent), never per request. Meta's own Muse
    Code client sends ``prompt_cache_key`` the same way (one per session), so
    this is the subscription route's own contract, not a PAYG-only field.

    WHY a digest rather than the lineage itself: the lineage is the transcript
    directory name (``configure``'s ``_cache_lineage_id``), a local session
    label we never send to a third party verbatim -- the same rule
    ``_codex_affinity_headers`` follows. A UUIDv5 under a fixed namespace is
    opaque, fits Meta's ``[A-Za-z0-9._:-]{1,64}`` key grammar, and is stable
    across retries, resumes, model switches and fresh client instances, which
    is exactly the stability the backend affinity needs.

    The namespace string still says ``meta-muse`` for BOTH routes on purpose:
    changing it would cold every existing subscription session's cache, and a
    shared digest leaks nothing across routes -- Meta caches per team/account,
    so the same lineage under a PAYG key and a subscription key never meet.
    """
    if not lineage or not lineage.strip():
        return None
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"local-operator:meta-muse-cache:{lineage}"))


def _rename_items(value: Any, mapping: dict[str, str]) -> None:
    """Only function-call names change; never mutate opaque encrypted reasoning."""
    if isinstance(value, dict):
        if value.get("type") == "function_call" and isinstance(value.get("name"), str):
            value["name"] = mapping.get(value["name"], value["name"])
        for child in value.values():
            _rename_items(child, mapping)
    elif isinstance(value, list):
        for child in value:
            _rename_items(child, mapping)


def _visible_of(items: list[Any]) -> tuple[str, list[dict[str, Any]]] | None:
    """The (text, calls) pair the base client fingerprints a native replay by.

    Mirrors ``OpenAICompatClient``'s derivation (output_text of ``message``
    items; ``call_id``/``id``, ``name`` and parsed ``arguments`` of
    ``function_call`` items). ``None`` when an item is malformed.
    """
    text: list[str] = []
    calls: list[dict[str, Any]] = []
    for item in items:
        if not isinstance(item, dict):
            return None
        if item.get("type") == "message":
            text.extend(
                part.get("text", "")
                for part in item.get("content", [])
                if isinstance(part, dict) and part.get("type") == "output_text"
            )
        elif item.get("type") == "function_call":
            try:
                arguments = json.loads(item.get("arguments") or "{}")
            except (TypeError, ValueError):
                return None
            calls.append(
                {
                    "id": item.get("call_id") or item.get("id") or "",
                    "name": item.get("name"),
                    "args": arguments,
                }
            )
    return "".join(text), calls


def restore_replay_names(payload: dict[str, Any], reverse: dict[str, str]) -> dict[str, Any]:
    """``payload`` with wire tool aliases restored, its replay fingerprint kept valid.

    WHY: the base client fingerprints a native replay (``visible``) from the
    items as they came off the wire, i.e. under the ALIAS (``lookup_code``),
    while the transcript's tool calls carry the restored name (``lookup-code``).
    Renaming only the items left the fingerprint naming the alias, so
    ``replay.replay_items`` rejected every turn that called an aliased tool and
    silently dropped its encrypted reasoning from the next request (measured
    live 2026-12-09 on muse-ember-1.1: ``input`` came back without the
    ``reasoning`` item). The fingerprint is re-derived ONLY when the alias-side
    derivation reproduces the stored one, so if the base derivation ever drifts
    the replay degrades to the ordinary visible rendering instead of a replay
    built on a guessed fingerprint.
    """
    restored = copy.deepcopy(payload)
    replay = restored.get("native_replay")
    items = replay.get("items") if isinstance(replay, dict) else None
    before = _visible_of(items) if isinstance(items, list) else None
    _rename_items(restored, reverse)
    if isinstance(replay, dict) and isinstance(items, list) and before is not None:
        after = _visible_of(items)
        if after is not None and replay.get("visible") == visible_fingerprint(*before):
            replay["visible"] = visible_fingerprint(*after)
    return restored


def rate_limit_observation(headers: httpx.Headers) -> dict[str, int] | None:
    """The documented ``x-ratelimit-*`` integers on one response, or ``None``.

    Passive by construction: read off a response we already paid for, never a
    request of its own (Meta publishes no quota endpoint, and polling with
    inference would spend the very budget it reports on).
    """
    observed: dict[str, int] = {}
    for name in RATE_LIMIT_HEADERS:
        raw = headers.get(name)
        if raw is not None and re.fullmatch(r"[0-9]{1,15}", raw.strip()):
            observed[name.removeprefix("x-ratelimit-")] = int(raw.strip())
    return observed or None


class MetaResponsesClient(OpenAICompatClient):
    """The Meta Responses dialect, with every billing decision left to subclasses.

    Subclasses own exactly four things: ``_headers`` (which key grammar they
    accept), :meth:`_dialect_error` (refusal wording for the two dialect
    limits), :meth:`_wrap_provider_error`/:meth:`_connection_error` (what a
    failure says, never echoing a provider body), and :meth:`_finish_end_event`
    (the subscription route's receipt gate).
    """

    # Meta's shipped stability contract (tests/unit/providers/test_muse_prefix_stability.py)
    # requires every request body to extend the previous one byte for byte, so a
    # trailing inline-UI hint would break it on the very next request. See the
    # attribute on the base class for the trade-off; the hint rides the head of
    # ``input`` instead, where it is identical on every request.
    inline_ui_hint_rides_head = True
    # Known Meta Responses wire dialect (shared by ``meta`` and ``meta-muse``).
    # Enables Meta-only Responses replay rules (visible-fallback ``phase`` and
    # ``summary: []`` normalization) without stamping unknown compatible hosts.
    _meta_responses_dialect = True

    last_request_id: str | None = None
    #: The newest ``x-ratelimit-*`` observation this client saw (see
    #: :func:`rate_limit_observation`). Informational only: nothing throttles on
    #: it, and it is never persisted with a credential.
    last_rate_limit: dict[str, int] | None = None

    # -- subclass hooks -------------------------------------------------------

    def _dialect_error(self, kind: str) -> str:
        """The refusal for ``kind`` (``tool_choice_required``/``custom_tools``)."""
        raise NotImplementedError

    def _wrap_provider_error(self, original: ProviderError, state: dict[str, Any]) -> ProviderError:
        """Re-phrase ``original`` for the user without its provider body."""
        raise NotImplementedError

    def _connection_error(self, cause: BaseException | None = None) -> ProviderError:
        raise NotImplementedError

    def _stream_error(self) -> ProviderError:
        """A mid-stream provider fault (an error end that is not a refusal)."""
        raise NotImplementedError

    def _finish_end_event(self, event: StreamEndEvent, state: dict[str, Any]) -> StreamEndEvent:
        """Last look at the terminal event; the PAYG route passes it through."""
        return event

    def _new_observation(self) -> dict[str, Any]:
        return {"request_id": None, "rate_limit": None}

    # -- shared dialect -------------------------------------------------------

    def _observe_responses_headers(self, headers: httpx.Headers) -> None:
        request_id = headers.get("x-request-id") or headers.get("request-id")
        self.last_request_id = (
            request_id if request_id and re.fullmatch(r"[A-Za-z0-9_-]{1,128}", request_id) else None
        )
        observed = rate_limit_observation(headers)
        if observed is not None:
            self.last_rate_limit = observed
            # Integers only (the parser drops anything else), so this line can
            # carry no request text or credential material.
            logger.debug("meta rate-limit headers: %s", observed)
        state = _ACTIVE_OBSERVATION.get()
        if state is not None:
            state["request_id"] = self.last_request_id
            state["rate_limit"] = observed

    def _observe_responses_error(self, response: httpx.Response) -> None:
        """Retain schema identifiers, not the possibly credential-reflecting body.

        A grammar alone would admit arbitrary secrets as error codes/field names.
        Keep a finite protocol vocabulary and a small decode budget; unknown values
        deliberately disappear rather than becoming durable incident evidence.
        """
        if len(response.content) > 16_384:
            return
        try:
            payload = response.json()
        except (ValueError, RecursionError):
            return
        error = payload.get("error") if isinstance(payload, dict) else None
        if not isinstance(error, dict):
            return
        safe: dict[str, str] = {}
        for key, allowed in {
            "type": {
                "invalid_request_error",
                "authentication_error",
                "permission_error",
                "rate_limit_error",
                "server_error",
            },
            "code": {
                "invalid_value",
                "invalid_parameter",
                "unknown_parameter",
                "missing_required_parameter",
                "context_length_exceeded",
                "unsupported_parameter",
                "unsupported_value",
                "invalid_request",
                "invalid_api_key",
                "model_not_found",
                # Meta Model API's documented codes (error-handling guide,
                # read 2026-12-09); still a closed vocabulary.
                "rate_limit_exceeded",
                "server_shutting_down",
                "service_overloaded",
                "backend_unavailable",
                "payload_too_large",
                "gateway_timeout",
            },
        }.items():
            value = error.get(key)
            if isinstance(value, str) and value in allowed:
                safe[key] = value
        param = error.get("param")
        # Only known Responses schema paths qualify, including bounded array
        # offsets. Opaque IDs, tool names, payload values and prose never qualify.
        fields = {
            "model",
            "input",
            "instructions",
            "tools",
            "tool_choice",
            "reasoning",
            "effort",
            "include",
            "store",
            "stream",
            "max_output_tokens",
            "temperature",
            "top_p",
            "type",
            "content",
            "role",
            "name",
            "parameters",
            "strict",
            "call_id",
            "arguments",
            "output",
            "id",
            "encrypted_content",
            "summary",
            "text",
            "image_url",
            "image",
            "format",
            "properties",
            "required",
            "additionalProperties",
            "description",
            "items",
            "function",
            "phase",
            "prompt_cache_key",
            "prompt_cache_retention",
            "output_index",
        }
        if isinstance(param, str) and len(param) <= 160:
            parts = re.fullmatch(
                r"[A-Za-z_]+(?:\[[0-9]{1,4}\])?(?:\.[A-Za-z_]+(?:\[[0-9]{1,4}\])?)*", param
            )
            if parts and all(part in fields for part in re.findall(r"[A-Za-z_]+", param)):
                safe["param"] = param
        state = _ACTIVE_OBSERVATION.get()
        if state is not None:
            state["error_diagnostics"] = safe

    def _codex_responses_mode(self, oauth_access: "OAuthAccess | None") -> bool:
        return False

    def _build_responses_body(
        self, request: ChatRequest, *, endpoint: str | None = None, scope: str | None = None
    ) -> dict[str, Any]:
        if request.tool_choice == "required":
            # Dialect refusals are made while BUILDING the body: the 400 is ours
            # and nothing reached Meta, which ``agent_end.provider_failure``
            # must report as ``request_sent: false`` with no status. Refuse even
            # with no tools declared so an impossible ``required`` never hits the
            # wire.
            raise ProviderError(
                400,
                self._dialect_error("tool_choice_required"),
                retryable=False,
                request_sent=False,
            )
        body = super()._build_responses_body(request, endpoint=endpoint, scope=scope)
        body.pop("tool_choice", None)
        # Retention stays stripped: Muse Code never sends it, so its effect on
        # the subscription route is unverified, and its interaction with a ZDR
        # team is unverified too -- the stateless body is the documented one.
        body.pop("prompt_cache_retention", None)
        # Set (or replace) the key OUTSIDE the base builder's
        # ``supports_prompt_cache`` gate: Meta caches every Muse model once a key
        # is present, and a discovered row with no cache-read price must not
        # silently fall back to the measured 0% hit rate. See
        # ``muse_prompt_cache_key`` for the evidence and the digest.
        body.pop("prompt_cache_key", None)
        cache_key = muse_prompt_cache_key(request.prompt_cache_key)
        if cache_key is not None:
            body["prompt_cache_key"] = cache_key
        # Stateless on every request: what ZDR requires, and what lets the
        # encrypted reasoning items ride the next request's input instead of a
        # stored response. Never ``previous_response_id``/``background``.
        body["store"] = False
        body["include"] = ["reasoning.encrypted_content"]
        if request.tool_choice == "none":
            # Omitting tools is the only verified way to enforce a no-tools
            # aside. Sending tool_choice:none is rejected by this endpoint.
            body.pop("tools", None)
        aliases = tool_aliases(request)
        for tool in body.get("tools", []):
            if tool.get("type") != "function":
                raise ProviderError(
                    400, self._dialect_error("custom_tools"), retryable=False, request_sent=False
                )
            tool["name"] = aliases.get(tool["name"], tool["name"])
        _rename_items(body.get("input"), aliases)
        return body

    async def stream(
        self,
        request: ChatRequest,
        api_key: str | None,
        oauth_access: "OAuthAccess | None" = None,
    ) -> AsyncIterator[StreamEvent]:
        token = _ACTIVE_OBSERVATION.set(self._new_observation())
        try:
            async for event in self._stream_meta(request, api_key, oauth_access):
                yield event
        except ProviderError as original:
            # Classify upstream before dropping possibly reflected token text.
            # The typed evidence (status-line error, error.type/code, socket
            # phase) survives the re-wording: ``agent_end.provider_failure``
            # reads it, and our sentence is not evidence of anything.
            wrapped = self._wrap_provider_error(original, _ACTIVE_OBSERVATION.get() or {})
            raise carry_failure_evidence(original, wrapped) from None
        except httpx.HTTPError as exc:
            # The cause rides ``transport_cause`` (type and URL, never a body)
            # so a log can tell a refused connect from a client closed under
            # an in-flight request; the traceback chain stays suppressed. Its
            # socket phase is typed evidence too (a refused connect proves the
            # request was never sent).
            raise stamp_transport(self._connection_error(exc), exc) from None
        finally:
            _ACTIVE_OBSERVATION.reset(token)

    async def _stream_meta(
        self,
        request: ChatRequest,
        api_key: str | None,
        oauth_access: "OAuthAccess | None" = None,
    ) -> AsyncIterator[StreamEvent]:
        self.last_request_id = None
        reverse = {alias: name for name, alias in tool_aliases(request).items()}
        async for event in super().stream(request, api_key, oauth_access):
            if isinstance(event, StreamEndEvent) and event.error is not None:
                if event.stop_reason == "refusal":
                    # A refusal is the provider's ANSWER, not provider weather:
                    # pass it through so the loop renders it and the failover
                    # engine can never re-ask refused content on another route.
                    pass
                else:
                    # Error bodies can echo a submitted key. Preserve the status
                    # classification, never the provider body. Deliberately NOT
                    # fail-closed: an unknown mid-stream provider fault is
                    # exactly what a configured fallback is for, and the engine
                    # still refuses to replay once any content was forwarded.
                    raise self._stream_error()
            if isinstance(event, StreamToolCallDelta) and event.name:
                event = event.model_copy(update={"name": reverse.get(event.name, event.name)})
            elif isinstance(event, StreamEndEvent) and event.provider_payload:
                payload = restore_replay_names(event.provider_payload, reverse)
                event = event.model_copy(update={"provider_payload": payload})
            if isinstance(event, StreamEndEvent):
                event = self._finish_end_event(event, _ACTIVE_OBSERVATION.get() or {})
            yield event
