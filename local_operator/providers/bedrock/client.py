"""Claude on Amazon Bedrock: Anthropic Messages over ``InvokeModelWithResponseStream``.

WHY A SUBCLASS (design D1). Bedrock's InvokeModel accepts the Anthropic
Messages body almost verbatim, so ``AnthropicClient``'s whole tuned request
(cache breakpoints, Saver frozen prefix, 1h TTL policy, effort/adaptive
thinking, native thinking replay) and its event loop (usage incl. cache
counters, tool_use deltas, thinking signatures) are reused unchanged. Only the
transport hooks differ (and Sonnet 5.5 Messages has an additional local
native-prefix check):

* ``_messages_request``: URL ``/model/{id}/invoke-with-response-stream``, a
  small body transform (``anthropic_version``, betas moved from headers into
  ``anthropic_beta``, first-party-only keys dropped through an ALLOW-LIST so a
  future first-party key can never leak into a 400), and auth — bearer or
  SigV4 over the exact bytes sent.
* ``_iter_events``: ``application/vnd.amazon.eventstream`` frames, each
  ``chunk`` carrying one base64 Anthropic event; exception frames raise through
  the Bedrock error table; the final chunk's ``amazon-bedrock-invocationMetrics``
  becomes a usage-fill event so cost never under-reports.
* ``_raise_for_status``: ``x-amzn-ErrorType``-aware mapping.

``_base_url`` is the sentinel ``bedrock-runtime:{region}``, never
``ANTHROPIC_API_URL``, which (a) switches off first-party-only features gated
on that URL (cache diagnostics, wire TTL hints) and (b) scopes native thinking
replay per Region.

The Region comes from the credential (a stored connection carries its own; the
env/ambient tier resolves it per design §5.2), so one factory-built client
fans out to one regional instance per Region, all sharing the HTTP pool.
"""

from __future__ import annotations

import asyncio
import base64
import json
import re
from collections.abc import AsyncIterator, Callable, Mapping
from contextvars import ContextVar
from dataclasses import dataclass, field
from functools import partial
from typing import TYPE_CHECKING, Any
from urllib.parse import quote, unquote, urlsplit

import httpx

from local_operator.harness.types import ChatRequest, Message, ModelSpec
from local_operator.model.registry import bedrock_anthropic_id
from local_operator.providers.bedrock import auth as bauth
from local_operator.providers.bedrock import connection as bconn
from local_operator.providers.bedrock import errors as berrors
from local_operator.providers.bedrock.messages_binding import (
    THINKING,
    Prefix,
    read_witnesses,
)
from local_operator.providers.clients import (
    STREAM_READ_TIMEOUT_S,
    USAGE_FILL_EVENT,
    AnthropicClient,
    _AnthropicWirePrefix,
    _claude_rejects_assistant_prefill,
    _encode_json_body,
    _NativeCommit,
)
from local_operator.providers.context import ContextBinding, measure_request

if TYPE_CHECKING:
    from local_operator.harness.types import AgentTool
    from local_operator.providers.context import RequestMeasure
    from local_operator.session.warm_tool_prefix import _NativeDispatch, _WarmCall

# Experimental SDK-only transport witness. It follows this owning request's
# iterator, not a provider client shared by many sessions or the public ledger.
_warm_call: ContextVar[_WarmCall | None] = ContextVar("bedrock_sdk_warm_call", default=None)


@dataclass
class _NativeAttempt:
    request: ChatRequest
    render: Callable[[ChatRequest], dict[str, Any]]
    dispatch: _NativeDispatch | None = None


@dataclass
class _TerminalWrite:
    """Strict side witness: never change the shared Messages stream result."""

    model: str
    phase: str = "start"
    # Keep closed indices until message_stop; a replayed start is not a new block.
    block_open: dict[int, bool] = field(default_factory=dict)
    write: int = 0
    model_mismatch: bool = False

    def agrees(self, usage: object) -> bool:
        if not isinstance(usage, dict):
            return True
        if (
            "cache_creation_input_tokens" in usage
            and usage["cache_creation_input_tokens"] != self.write
        ):
            return False
        if "cache_creation" not in usage:
            return True
        creation = usage["cache_creation"]
        return (
            isinstance(creation, dict)
            and creation.get("ephemeral_5m_input_tokens") == self.write
            and creation.get("ephemeral_1h_input_tokens", 0) == 0
        )

    def accept(self, event: dict[str, Any]) -> None:
        kind = event.get("type")
        if kind == "ping":
            return
        if self.phase == "start" and kind == "message_start":
            message = event.get("message")
            expected = bedrock_anthropic_id(self.model)
            if (
                not isinstance(message, dict)
                or expected is None
                or message.get("model")
                not in (
                    expected,
                    self.model,
                )
            ):
                self.phase = "invalid"
                self.model_mismatch = True
                return
            usage = message.get("usage")
            creation = usage.get("cache_creation") if isinstance(usage, dict) else None
            if isinstance(creation, dict) and isinstance(usage, dict):
                five = creation.get("ephemeral_5m_input_tokens")
                hour = creation.get("ephemeral_1h_input_tokens", 0)
                total = usage.get("cache_creation_input_tokens")
                if (
                    type(five) is int
                    and type(total) is int
                    and type(hour) is int
                    and 0 < five == total
                    and hour == 0
                ):
                    self.write = five
            self.phase = "blocks"
            return
        if self.phase == "blocks":
            index = event.get("index")
            if type(index) is int and index >= 0:
                if kind == "content_block_start" and index not in self.block_open:
                    self.block_open[index] = True
                    return
                if self.block_open.get(index):
                    if kind == "content_block_delta":
                        return
                    if kind == "content_block_stop":
                        self.block_open[index] = False
                        return
            if kind == "message_delta" and not any(self.block_open.values()):
                delta = event.get("delta")
                if (
                    isinstance(delta, dict)
                    and delta.get("stop_reason") in ("end_turn", "stop_sequence")
                    and self.agrees(event.get("usage"))
                ):
                    self.phase = "terminal"
                    return
        if self.phase == "terminal" and kind == "message_stop":
            self.phase = "done"
            return
        self.phase = "invalid"


def _credential_namespace(auth: bauth.ResolvedAuth) -> str | None:
    # The public SigV4 signing key ID names an AWS-issued permanent credential,
    # not the access secret. Different IAM grants/roles on temporary credentials
    # and opaque bearer/API keys cannot be cheaply attested here: do not hash
    # the secret or infer identity from a descriptor, profile label, or row ID.
    creds = auth.credentials
    key_id = getattr(creds, "access_key", None)
    if (
        auth.bearer is None
        and getattr(creds, "token", None) is None
        and isinstance(key_id, str)
        and re.fullmatch(r"AKIA[A-Z0-9]{16}", key_id)
    ):
        return f"aws-permanent-sigv4:{key_id}"
    return None


#: Bedrock's Messages API version string (body field, not a header).
BEDROCK_ANTHROPIC_VERSION = "bedrock-2023-05-31"

#: Top-level body keys Bedrock's Anthropic Messages schema accepts. Bedrock
#: rejects unknown top-level keys with ``ValidationException``, so this is an
#: ALLOW-list: ``model``/``stream`` (URL + operation carry them), ``speed``
#: (first-party fast mode) and ``diagnostics`` (first-party cache diagnosis)
#: and anything a future ``_build_body`` adds are dropped by construction.
ALLOWED_BODY_KEYS = frozenset(
    {
        "anthropic_version",
        "anthropic_beta",
        "max_tokens",
        "system",
        "messages",
        "tools",
        "tool_choice",
        "thinking",
        "output_config",
        "temperature",
        "top_p",
        "top_k",
        "stop_sequences",
        "metadata",
    }
)

#: Betas that are first-party-only and must never reach Bedrock.
_DROPPED_BETAS = frozenset(
    {
        "oauth-2025-04-20",
        "context-management-2025-06-27",
        "structured-outputs-2025-11-13",
    }
)

# Request-local sidecar: the first selected block's native anchor belongs to
# this render, not to the client, a retry, or Bedrock's wire. The explicit
# allow-list in transform_body excludes it; the encoder rehashes actual blocks.
_NATIVE_SEED = "_bedrock_native_seed"

EVENTSTREAM_CONTENT_TYPE = "application/vnd.amazon.eventstream"


def region_sentinel(region: str) -> str:
    return f"bedrock-runtime:{region}"


def transform_body(body: Mapping[str, Any], headers: Mapping[str, str]) -> dict[str, Any]:
    """First-party Messages body + headers -> Bedrock InvokeModel body."""
    out = {key: value for key, value in body.items() if key in ALLOWED_BODY_KEYS}
    out["anthropic_version"] = BEDROCK_ANTHROPIC_VERSION
    betas = [
        beta.strip()
        for beta in (headers.get("anthropic-beta") or "").split(",")
        if beta.strip() and beta.strip() not in _DROPPED_BETAS
    ]
    if betas:
        out["anthropic_beta"] = betas
    return out


def invoke_url(region: str, model_id: str) -> str:
    """``/model/{id}/invoke-with-response-stream`` with the id fully escaped.

    ``safe=""`` so a versioned id's ``:`` becomes ``%3A`` — the same canonical
    URI botocore itself signs (pinned by the SigV4 parity test T3).
    """
    base = bconn.runtime_base(region)
    return f"{base}/model/{quote(model_id, safe='')}/invoke-with-response-stream"


async def _guarded_bytes(response: httpx.Response) -> AsyncIterator[bytes]:
    """``aiter_bytes`` with the same post-first-byte stall watchdog as SSE."""
    iterator = response.aiter_bytes().__aiter__()
    started = False
    while True:
        try:
            if started:
                chunk = await asyncio.wait_for(iterator.__anext__(), timeout=STREAM_READ_TIMEOUT_S)
            else:
                chunk = await iterator.__anext__()
        except StopAsyncIteration:
            return
        except (TimeoutError, asyncio.TimeoutError) as exc:
            raise httpx.ReadTimeout(
                f"stream stalled: no data for {STREAM_READ_TIMEOUT_S:.0f}s",
                request=response.request,
            ) from exc
        started = True
        yield chunk


def _metrics_usage(metrics: Mapping[str, Any]) -> dict[str, int]:
    """``amazon-bedrock-invocationMetrics`` -> Anthropic usage field names."""
    mapping = {
        "inputTokenCount": "input_tokens",
        "outputTokenCount": "output_tokens",
        "cacheReadInputTokenCount": "cache_read_input_tokens",
        "cacheWriteInputTokenCount": "cache_creation_input_tokens",
    }
    out: dict[str, int] = {}
    for src, dst in mapping.items():
        value = metrics.get(src)
        if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
            out[dst] = value
    return out


async def iter_eventstream_events(
    response: httpx.Response, *, model: str = "", region: str = ""
) -> AsyncIterator[Any]:
    """Decode an InvokeModelWithResponseStream body into Anthropic events."""
    from botocore.eventstream import EventStreamBuffer

    buffer = EventStreamBuffer()
    call = _warm_call.get()
    attempt = call.attempt if call is not None else None
    dispatch = attempt.dispatch if attempt is not None else None
    witness = _TerminalWrite(model) if dispatch is not None else None
    undecoded = 0
    async for chunk in _guarded_bytes(response):
        if witness is not None:
            undecoded += len(chunk)
        buffer.add_data(chunk)
        for message in buffer:
            if witness is not None:
                prelude = message.prelude
                if prelude is None:
                    witness.phase = "invalid"
                else:
                    undecoded -= prelude.total_length
            headers = message.headers
            message_type = headers.get(":message-type")
            if message_type == "exception" or message_type == "error":
                error_type = headers.get(":exception-type") or headers.get(":error-code") or ""
                try:
                    payload = json.loads(message.payload or b"{}")
                except ValueError:
                    payload = {}
                text = ""
                if isinstance(payload, dict):
                    text = str(payload.get("message") or payload.get("Message") or "")
                if not text:
                    text = str(headers.get(":error-message") or "")
                raise berrors.provider_error_for(
                    str(error_type), text, None, model=model, region=region
                )
            if message_type != "event" or headers.get(":event-type") != "chunk":
                if witness is not None:
                    witness.phase = "invalid"
                continue
            try:
                envelope = json.loads(message.payload)
                event = json.loads(base64.b64decode(envelope["bytes"]))
            except (ValueError, KeyError, TypeError):
                if witness is not None:
                    witness.phase = "invalid"
                continue
            if not isinstance(event, dict):
                if witness is not None:
                    witness.phase = "invalid"
                continue
            if witness is not None:
                witness.accept(event)
                if witness.model_mismatch and call is not None:
                    # The reported identity arrives only after send. Do not
                    # re-offer a speculative prefix after that contradiction.
                    call.hint.candidate = None
            metrics = event.pop("amazon-bedrock-invocationMetrics", None)
            if witness is not None and isinstance(metrics, Mapping):
                write = metrics.get("cacheWriteInputTokenCount", witness.write)
                if write != witness.write:
                    witness.phase = "invalid"
            yield event
            if isinstance(metrics, Mapping):
                fill = _metrics_usage(metrics)
                if fill:
                    yield {"type": USAGE_FILL_EVENT, "usage": fill}
    # EventStreamBuffer can stop on a partial final frame without an exception.
    # Count complete CRC-checked frame lengths, without inspecting its internals.
    if (
        call is not None
        and call.attempt is attempt
        and witness is not None
        and undecoded == 0
        and witness.phase == "done"
        and witness.write > 0
    ):
        call.proof = dispatch


class BedrockAnthropicClient(AnthropicClient):
    """Claude on Bedrock; see the module docstring for the design."""

    def __init__(
        self,
        *,
        region: str | None = None,
        http_client: httpx.AsyncClient | None = None,
        timeout: float = 600.0,
        cache_ttl_1h_min_context_tokens: int = 0,
        subagent_cache_ttl_1h_min_context_tokens: int = 0,
        credential_timeout: float = bauth.CREDENTIAL_TIMEOUT_S,
    ) -> None:
        super().__init__(
            base_url=region_sentinel(region or "auto"),
            http_client=http_client,
            timeout=timeout,
            cache_ttl_1h_min_context_tokens=cache_ttl_1h_min_context_tokens,
            subagent_cache_ttl_1h_min_context_tokens=subagent_cache_ttl_1h_min_context_tokens,
        )
        self._region = region
        self._credential_timeout = credential_timeout
        self._ttl_1h = cache_ttl_1h_min_context_tokens
        self._subagent_ttl_1h = subagent_cache_ttl_1h_min_context_tokens
        self._regional: dict[str, BedrockAnthropicClient] = {}

    def _for_region(self, region: str) -> "BedrockAnthropicClient":
        client = self._regional.get(region)
        if client is None:
            client = BedrockAnthropicClient(
                region=region,
                http_client=self._http,
                cache_ttl_1h_min_context_tokens=self._ttl_1h,
                subagent_cache_ttl_1h_min_context_tokens=self._subagent_ttl_1h,
                credential_timeout=self._credential_timeout,
            )
            self._regional[region] = client
        return client

    async def stream(self, request, api_key, oauth_access=None):  # type: ignore[override]
        if self._region is None:
            # The router: resolve the credential's Region (pure parse; a
            # profile's own region is a config-file read) and hand the turn to
            # that Region's instance, whose ``_base_url`` scopes replay.
            try:
                conn = bconn.parse(api_key or "")
            except bconn.DescriptorError:
                conn = None
            if conn is None:
                raise berrors.no_credentials_error()
            region = await asyncio.to_thread(bauth.region_for, conn)
            async for event in self._for_region(region).stream(request, api_key, oauth_access):
                yield event
            return
        async for event in super().stream(request, api_key, oauth_access):
            yield event

    def _rejects_assistant_prefill(self, model: ModelSpec) -> bool:
        if (
            model.provider != "bedrock"
            or self._region is None
            or bconn.runtime_base(self._region)
            != f"https://bedrock-runtime.{self._region}.amazonaws.com"
        ):
            return False
        # Some application profiles only expose Claude's family through the
        # discovered foundation IDs. An opaque ARN alone proves nothing.
        identities = (model.bedrock_metadata or {}).get("foundation_ids") or [model.model_id]
        return all(
            isinstance(identity, str)
            and _claude_rejects_assistant_prefill(bedrock_anthropic_id(identity) or "")
            for identity in identities
        )

    def _build_body(
        self,
        request: ChatRequest,
        *,
        oauth: bool = False,
        account: str = "",
        scope: str | None = None,
        continuation_ids: list[str] | None = None,
        unstrict_tools_out: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        call = _warm_call.get()
        if call is not None:
            call.proof = None
            call.attempt = None
        if call is not None and request.purpose == "turn" and not request.isolated:
            # Use the same replay policy. Track continuation IDs only on the
            # ordinary render: the tool-only re-render would append them twice.
            call.attempt = _NativeAttempt(
                request,
                partial(super()._build_body, oauth=oauth, account=account, scope=scope),
            )
        return super()._build_body(
            request,
            oauth=oauth,
            account=account,
            scope=scope,
            continuation_ids=continuation_ids,
            unstrict_tools_out=unstrict_tools_out,
        )

    def _cache_ttl_for(
        self,
        request: Any,
        body: dict[str, Any],
        *,
        oauth: bool = False,
        account: str = "",
    ) -> str | None:
        # Bedrock answers ``ValidationException`` to a ``ttl`` on a model that
        # only has the 5m cache. The shared policy picks 1h by context size;
        # keep it only for ids this build KNOWS carry the 1h tier (every row of
        # the static Bedrock catalogue — AWS Price List lists a 1h write SKU for
        # each, read 2026-11-18). An unknown/discovered id stays on 5m.
        from local_operator.model.registry import bedrock_supports_1h_cache

        # The transport sidecar is not part of the fallback's wire-size input.
        if _NATIVE_SEED in body:
            body = {key: value for key, value in body.items() if key != _NATIVE_SEED}
        ttl = super()._cache_ttl_for(request, body, oauth=oauth, account=account)
        if ttl and not bedrock_supports_1h_cache(request.model.model_id):
            return None
        return ttl

    @staticmethod
    def _prefix_bound(model_id: str) -> bool:
        base = bedrock_anthropic_id(model_id)
        return bool(base and re.fullmatch(r"claude-sonnet-5-5(?:-\d{8})?", base))

    @staticmethod
    def _binding_route(url: str) -> str:
        # The invocation path includes model/profile and Region. Never fold
        # URL auth material (e.g. from a relay override) into the digest.
        return str(
            httpx.URL(url).copy_with(username=None, password=None, query=None, fragment=None)
        )

    def _witnessed_native_replay(self, message: Message, model: ModelSpec) -> bool:
        if self._region is None or not self._prefix_bound(model.model_id):
            return False
        # A portable continuation anchor is only safe if every native block
        # in this already provenance-checked row has its own v2 suffix proof.
        replay = (message.provider_payload or {})["native_replay"]
        witnesses = read_witnesses(replay)
        return bool(witnesses) and all(
            (proof := witnesses.get(str(index))) is not None and proof.native is not None
            for index, block in enumerate(replay["items"])
            if block["type"] in THINKING
        )

    def _select_native_replay(
        self,
        request: ChatRequest,
        body: dict[str, Any],
        native_rows: dict[int, Message],
        scope: str | None,
        exact_checkpoints: dict[int, str],
    ) -> list[Any] | None:
        if self._region is None or not self._prefix_bound(request.model.model_id):
            return None
        messages = body["messages"]
        witnesses = {
            row: proof
            for row, message in native_rows.items()
            if (proof := read_witnesses((message.provider_payload or {})["native_replay"]))
        }
        if witnesses:
            route = self._binding_route(invoke_url(self._region, request.model.model_id))
            prefix = Prefix(route, scope, body)
            original: Prefix | None = None
            exact: _AnthropicWirePrefix | None = None
            last_proven = max(max(witnesses), max(exact_checkpoints, default=-1))
            for row, message in enumerate(messages):
                if row > last_proven:
                    break
                checkpoint = exact_checkpoints.get(row)
                stale_checkpoint = False
                if original is not None and checkpoint is not None:
                    # The provisional check proved this synthetic row belongs
                    # here, but an exact-only block must now prove the selected
                    # prefix. Advance over rows already pruned, never the fork.
                    if exact is None:
                        exact = _AnthropicWirePrefix(body.get("system", []))
                    stale_checkpoint = exact.through(messages, row) != checkpoint
                row_proof = witnesses.get(row, {})
                if not row_proof and not stale_checkpoint:
                    prefix.message(message)
                    if original is not None:
                        original.message(message)
                    continue
                prefix.begin(message["role"])
                if original is not None:
                    original.begin(message["role"])
                kept = []
                for index, block in enumerate(message["content"]):
                    expected = row_proof.get(str(index))
                    drop = block.get("type") in THINKING and (
                        stale_checkpoint
                        or (expected is not None and prefix.invalidates(expected, original))
                    )
                    if drop and original is None:
                        original = prefix.fork()
                    if original is not None:
                        original.block(block, expected)
                    if not drop:
                        kept.append(block)
                        prefix.block(block, expected)
                message["content"] = kept
                prefix.end()
                if original is not None:
                    original.end()
            if prefix.native_seed is not None:
                body[_NATIVE_SEED] = prefix.native_seed
        # Use these very blocks for admission, not the pre-filter payload.
        selected = {id(message): messages[row]["content"] for row, message in native_rows.items()}
        return [selected.get(id(message)) for message in request.messages]

    async def _messages_request(
        self,
        body: dict[str, Any],
        headers: dict[str, str],
        api_key: str | None,
        *,
        evidence_binding: Any = None,
        proof_scope: str | None = None,
    ) -> tuple[str, bytes, dict[str, str], _NativeCommit | None]:
        assert self._region is not None  # only regional instances send
        call = _warm_call.get()
        attempt = call.attempt if call is not None else None
        if call is not None and attempt is not None:
            # Includes in-client resends as well as the outer retry wrapper.
            call.proof = None
            attempt.dispatch = None
        model_id = str(body.get("model") or "")
        prefix_bound = self._prefix_bound(model_id)
        resolved = None if prefix_bound else await self._resolve(api_key)
        url = invoke_url(self._region, model_id)

        def encode(selected: dict[str, Any]) -> tuple[bytes, _NativeCommit | None]:
            wire_body = transform_body(selected, headers)
            content = _encode_json_body(wire_body)
            if proof_scope is None or not prefix_bound:
                return content, None
            prefix = Prefix(
                self._binding_route(url),
                proof_scope,
                wire_body,
                native_seed=selected.get(_NATIVE_SEED),
            )
            for message in wire_body["messages"]:
                prefix.message(message)
            return content, prefix.bind_assistant

        binding = attempt.request.context_binding if attempt is not None else None

        def render_warm(
            attempt: _NativeAttempt, tools: list[AgentTool]
        ) -> tuple[tuple[bytes, _NativeCommit | None], RequestMeasure | None]:
            request = attempt.request.model_copy(update={"tools": tools})
            context = None
            if isinstance(binding, ContextBinding):
                # Re-measure the alternate tools and kept native blocks, but
                # don't overwrite the ordinary measurement on a cold send.
                context = ContextBinding(binding.tracker, measure_request(request))
                request = request.model_copy(update={"context_binding": context})
            encoded = encode(attempt.render(request))
            return encoded, context.measured if context is not None else None

        # For a prefix-bound route, freeze BOTH projections before auth can
        # yield. Replacing tools can change the replay splice, its native tip
        # and cache markers; the selected wire bytes and binder must travel as
        # a pair. The warm projection isn't authorized until after auth.
        cold = encode(body)
        prebuilt = None
        if (
            prefix_bound
            and call is not None
            and attempt is not None
            and (preview := call.preview_tools()) is not None
        ):
            tools, publication = preview
            prebuilt = publication, render_warm(attempt, tools)
        if resolved is None:
            resolved = await self._resolve(api_key)
        if evidence_binding is not None:
            from local_operator.research_evidence import bedrock_wire_identity

            creds = resolved.credentials
            identity = bedrock_wire_identity(
                model_id,
                self._region,
                api_key or "",
                (
                    (resolved.bearer,)
                    if creds is None
                    else (creds.access_key, creds.secret_key, creds.token)
                ),
            )
            aws_runtime = f"https://bedrock-runtime.{self._region}.amazonaws.com/"
            if evidence_binding.expected is not None and (
                identity != evidence_binding.expected or not url.startswith(aws_runtime)
            ):
                # Before opening the HTTP stream: even a working alternative
                # credential or endpoint is not authorized for this evidence.
                raise berrors.no_credentials_error()
            evidence_binding.selected = identity if url.startswith(aws_runtime) else None
        content, commit = cold
        continuation_wire = None
        warm_measure = None
        if call is not None and attempt is not None:
            # This is the last await before HTTPX builds the request and calls
            # send. Only the standard HTTPS endpoint can attest this scope.
            endpoint = urlsplit(url)
            namespace = (
                _credential_namespace(resolved)
                if (
                    endpoint.scheme == "https"
                    and endpoint.netloc == f"bedrock-runtime.{self._region}.amazonaws.com"
                    and model_id == attempt.request.model.model_id
                    and bconn.endpoint_override() is None
                )
                else None
            )
            offered, attempt.dispatch = call.prepare(attempt.request, self._region, namespace)
            if offered is not None and attempt.dispatch is not None:
                if not prefix_bound:
                    # Render the full body so alternate tools also get the right TTL.
                    (content, commit), warm_measure = render_warm(attempt, offered)
                elif prebuilt is not None and prebuilt[0] == attempt.dispatch.publication:
                    (content, commit), warm_measure = prebuilt[1]
                    continuation_wire = json.loads(content)
                else:
                    attempt.dispatch = None
        # Exactly the headers botocore's own client sends for
        # ``invoke_model_with_response_stream(contentType=..., accept=...)``:
        # ``accept`` is the MODEL body's MIME type and travels as
        # ``X-Amzn-Bedrock-Accept`` (the response framing is always
        # event-stream). Mirroring botocore keeps our SignedHeaders identical
        # to the SDK's (pinned by the SigV4 parity test).
        base_headers = {
            "Content-Type": "application/json",
            "X-Amzn-Bedrock-Accept": "application/json",
        }
        signed = bauth.sign_headers(resolved, "POST", url, content, base_headers)
        if call is not None and attempt is not None and attempt.dispatch is not None:
            if not call.ready(attempt.dispatch):
                # Signing can spend the last of the lease even without yielding.
                attempt.dispatch = None
                content, commit = cold
                continuation_wire = None
                warm_measure = None
                signed = bauth.sign_headers(resolved, "POST", url, content, base_headers)
        if warm_measure is not None and isinstance(binding, ContextBinding):
            binding.measured = warm_measure
        if continuation_wire is not None:
            # The shared parser uses these rows to record continuation anchors
            # (and to map image errors). It must not checkpoint the cold splice.
            body["messages"] = continuation_wire["messages"]
            if "system" in continuation_wire:
                body["system"] = continuation_wire["system"]
        return url, content, signed, commit

    async def _resolve(self, api_key: str | None) -> bauth.ResolvedAuth:
        if not api_key:
            raise berrors.no_credentials_error()
        try:
            resolved = await bauth.resolve(api_key, timeout=self._credential_timeout)
        except bauth.BedrockCredentialError as exc:
            raise exc.provider_error from exc
        if resolved.region != self._region:
            # A regional instance signs for ITS Region: the router chose it from
            # this same credential, so a mismatch only happens if config moved
            # mid-turn. Sign for the instance's Region, which the URL names.
            resolved = bauth.ResolvedAuth(
                region=str(self._region), bearer=resolved.bearer, credentials=resolved.credentials
            )
        return resolved

    def _iter_events(self, response: httpx.Response) -> AsyncIterator[Any]:
        return iter_eventstream_events(
            response, model=_model_from_url(response), region=self._region or ""
        )

    def _raise_for_status(self, response: httpx.Response) -> None:
        berrors.raise_for_status(
            response, model=_model_from_url(response), region=self._region or ""
        )


def _model_from_url(response: httpx.Response) -> str:
    try:
        path = response.request.url.raw_path.decode("ascii").split("?", 1)[0]
    except (RuntimeError, AttributeError, UnicodeDecodeError):
        return ""
    parts = path.split("/")
    if "model" in parts:
        index = parts.index("model")
        if index + 1 < len(parts):
            return unquote(parts[index + 1])
    return ""
