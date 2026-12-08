"""Google AI Ultra: one stateless Gemini Interactions call on one plan account."""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import AsyncIterator, Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import httpx

from local_operator.harness.types import (
    ChatRequest,
    Message,
    StreamEndEvent,
    StreamEvent,
    StreamReasoningDelta,
    StreamTextDelta,
    StreamToolCallDelta,
    StreamUsageEvent,
    TextContent,
    Usage,
)
from local_operator.i18n.keys import providers_google_ai_ultra as messages
from local_operator.i18n.messages import render_resolved
from local_operator.i18n.text import active_locale
from local_operator.model.google_ai_ultra import MAX_OUTPUT_TOKENS, MODELS
from local_operator.providers.clients import (
    STREAM_HTTP_LIMITS,
    _charge_google_thought_signature,
    _iter_deepseek_sse_events,
    _reject_json_constant,
    _retry_after_from_header,
    _stream_timeout,
    _StreamOutputEnvelope,
)
from local_operator.providers.failover import ProviderError, sign_in_required_text

if TYPE_CHECKING:
    from local_operator.providers.auth_store import OAuthAccess

PROVIDER = "google-ai-ultra"
INTERACTIONS_URL = (
    "https://generativelanguage.googleapis.com/v1beta/interactions:createPerUserQuota"
)
ALLOWANCE_EXHAUSTED = "google_ai_ultra_monthly_allowance"
_ANTIGRAVITY = "https://antigravity.google/"
_SKIP_SIGNATURE = "skip_thought_signature_validator"


def _object(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _stream_error() -> ProviderError:
    return ProviderError(
        None,
        render_resolved(messages.inference_stream_incomplete()),
        provider=PROVIDER,
        fail_closed=True,
    )


def allowance_error(retry_after_ms: int | None, *, request_sent: bool = True) -> ProviderError:
    return ProviderError(
        429,
        render_resolved(messages.inference_allowance_exhausted(url=_ANTIGRAVITY)),
        provider=PROVIDER,
        kind="quota",
        retry_after_ms=retry_after_ms,
        fail_closed=True,
        error_code=ALLOWANCE_EXHAUSTED,
        action_url=_ANTIGRAVITY,
        request_sent=request_sent,
    )


def _failure(
    status: int | None, body: Any, headers: Mapping[str, str], *, request_sent: bool = True
) -> ProviderError:
    """Classify structure/text locally; never surface Google's raw error body."""
    error = _object(body)
    if status in (402, 403):
        return ProviderError(
            status,
            render_resolved(messages.inference_plan_unavailable()),
            provider=PROVIDER,
            kind="billing",
            fail_closed=True,
            request_sent=request_sent,
        )
    if status == 401:
        return ProviderError(
            status,
            sign_in_required_text(PROVIDER, None, locale=active_locale()),
            provider=PROVIDER,
            auth_error=True,
            fail_closed=True,
            request_sent=request_sent,
        )
    if status == 429:
        details = (
            [_object(detail) for detail in (error.get("details") or [])]
            if isinstance(error.get("details"), list)
            else []
        )
        violations: list[dict[str, Any]] = []
        for detail in details:
            items = detail.get("violations")
            if detail.get("@type") == "type.googleapis.com/google.rpc.QuotaFailure" and isinstance(
                items, list
            ):
                violations.extend(_object(item) for item in items)
        monthly = any(
            re.search(r"month|per30days", str(item.get("quotaId", "")), re.I)
            and str(item.get("quotaValue")) != "0"
            for item in violations
        ) or _monthly_exhaustion_text(error.get("message"))
        # On a confirmed monthly error Google can send a short placeholder
        # Retry-After; the published OpenCode integration (#69031) rejects
        # waits under 5 min for that verdict. Never infer monthly just from a wait.
        retry_ms = _retry_after_from_header(headers.get("Retry-After", ""))
        for detail in details:
            delay = detail.get("retryDelay")
            if (
                detail.get("@type") == "type.googleapis.com/google.rpc.RetryInfo"
                and isinstance(delay, str)
                and re.fullmatch(r"[0-9]+(?:\.[0-9]+)?s", delay)
            ):
                seconds = float(delay[:-1])
                if math.isfinite(seconds) and 0 < seconds <= (2**53 / 1000):
                    retry_ms = max(retry_ms or 0, math.ceil(seconds * 1000))
        if monthly:
            return allowance_error(retry_ms if retry_ms and retry_ms >= 300_000 else None)
        return ProviderError(
            429,
            render_resolved(messages.inference_request_failed(status="429")),
            provider=PROVIDER,
            kind="quota",
            retry_after_ms=retry_ms,
            fail_closed=True,
        )
    if status is None:
        return _stream_error()
    return ProviderError(
        status,
        render_resolved(messages.inference_request_failed(status=str(status))),
        provider=PROVIDER,
        fail_closed=True,
        request_sent=request_sent,
    )


def _monthly_exhaustion_text(value: object) -> bool:
    if not isinstance(value, str):
        return False
    # Some Google 429s are prose-only. Require both the time window and a
    # positive exhaustion verdict: a long delay alone is not monthly quota.
    return bool(
        re.search(
            r"\b(?:reached|exhausted|exceeded)\b.{0,60}\bmonthly\b.{0,30}\b(?:allowance|limit)\b"
            r"|\bmonthly\s+allowance\b.{0,50}\b(?:exhausted|exceeded|reached)\b"
            r"|\brate limit exceeded\b.{0,100}\b(?:tokens|requests|usage) per month\b",
            value,
            re.I,
        )
    )


def _in_band_status(error: Mapping[str, Any]) -> int | None:
    code = error.get("code") or error.get("status") or error.get("error_type")
    if type(code) is int and 400 <= code <= 599:
        return code
    if isinstance(code, str):
        return {
            "invalid_argument": 400,
            "unauthenticated": 401,
            "payment_required": 402,
            "permission_denied": 403,
            "not_found": 404,
            "resource_exhausted": 429,
            "internal": 500,
            "unavailable": 503,
        }.get(code.casefold())
    return None


def _blocks(text: str) -> list[dict[str, str]]:
    return [{"type": "text", "text": text}]


def _fingerprint(text: str, calls: list[dict[str, Any]]) -> str:
    # Compaction can rewrite an assistant row. Its former thought signature
    # authenticates the original output, not the new text or call arguments.
    shaped = [text, [[c["id"], c["name"], c["arguments"]] for c in calls]]
    return hashlib.sha256(json.dumps(shaped, sort_keys=True).encode()).hexdigest()


def _assistant_steps(message: Message, *, model: str, scope: str) -> list[dict[str, Any]]:
    text = message.text
    calls = [
        {"type": "function_call", "id": call.id, "name": call.name, "arguments": call.arguments}
        for call in message.tool_calls
    ]
    native = _object((message.provider_payload or {}).get(PROVIDER))
    layout = native.get("layout")
    if (
        scope
        and native.get("scope") == scope
        and native.get("model") == model
        and isinstance(layout, list)
        and native.get("fingerprint") == _fingerprint(text, calls)
    ):
        # Only the ordering and opaque signatures were persisted; all model
        # input still comes from the current, validated assistant Message.
        steps: list[dict[str, Any]] = []
        offset, next_call = 0, 0
        has_signature = False
        for item in layout:
            if not isinstance(item, list) or len(item) not in (2, 3):
                break
            kind, value, *extra = item
            if extra and (kind != "call" or not isinstance(extra[0], str) or not extra[0]):
                break
            if kind == "thought" and isinstance(value, str) and value:
                steps.append({"type": "thought", "signature": value})
                has_signature = True
            elif (
                kind == "text" and type(value) is int and value > 0 and offset + value <= len(text)
            ):
                steps.append(
                    {"type": "model_output", "content": _blocks(text[offset : offset + value])}
                )
                offset += value
            elif kind == "call" and next_call < len(calls) and calls[next_call]["id"] == value:
                call = dict(calls[next_call])
                if extra:
                    call["signature"] = extra[0]
                    has_signature = True
                elif not has_signature:
                    call["signature"] = _SKIP_SIGNATURE
                    has_signature = True
                steps.append(call)
                next_call += 1
            else:
                break
        else:
            if offset == len(text) and next_call == len(calls):
                return steps
    # Google documents the function-call placeholder for imported/edited
    # histories. Never replay a real signature across models or accounts.
    if calls:
        calls[0]["signature"] = _SKIP_SIGNATURE
    return [
        *([{"type": "model_output", "content": _blocks(text)}] if text else []),
        *calls,
    ]


def build_request(request: ChatRequest, scope: str) -> dict[str, Any]:
    model_id = request.model.model_id
    model = MODELS.get(model_id)
    if model is None or request.required_image_count:
        raise _failure(400, {}, {}, request_sent=False)
    steps: list[dict[str, Any]] = []
    system = list(request.system_blocks)
    names: dict[str, str] = {}
    for message in request.wire_messages():
        if message.role == "assistant":
            steps.extend(_assistant_steps(message, model=model_id, scope=scope))
            names.update((call.id, call.name) for call in message.tool_calls)
        elif message.role == "tool":
            call_id = message.tool_call_id
            name = names.get(call_id or "")
            if call_id and name:
                steps.append(
                    {
                        "type": "function_result",
                        "call_id": call_id,
                        "name": name,
                        "result": message.text,
                        **({"is_error": True} if message.is_error else {}),
                    }
                )
            elif message.text:
                # Compaction can leave a result without its originating call;
                # carry the text, but never tell Google it matches a fake id.
                steps.append({"type": "user_input", "content": _blocks(message.text)})
        elif message.role in ("system", "developer"):
            if message.text:
                system.append(message.text)
        else:
            content = [
                {"type": "text", "text": part.text}
                for part in message.content
                if isinstance(part, TextContent) and part.text
            ]
            if content:
                if steps and steps[-1]["type"] == "user_input":
                    steps[-1]["content"].extend(content)
                else:
                    steps.append({"type": "user_input", "content": content})
    if request.inline_ui_hint:
        steps.append({"type": "user_input", "content": _blocks(request.inline_ui_hint)})
    chosen = request.effort_override or request.model.reasoning_effort
    if chosen == "none":
        chosen = "minimal"  # harness spelling of the Flash-Lite minimum
    if chosen not in model.thinking_levels:
        chosen = model.default_thinking
    ceiling = request.effort_ceiling
    if ceiling == "none":
        ceiling = "minimal"
    if ceiling in model.thinking_levels and model.thinking_levels.index(
        chosen
    ) > model.thinking_levels.index(ceiling):
        chosen = ceiling
    generation: dict[str, Any] = {
        "max_output_tokens": min(request.max_tokens or MAX_OUTPUT_TOKENS, MAX_OUTPUT_TOKENS),
        "thinking_level": chosen,
        "thinking_summaries": "auto",
    }
    if request.stop_sequences:
        generation["stop_sequences"] = request.stop_sequences
    # Gemini 4 rejects or ignores caller-supplied sampling knobs. Flash-Lite
    # can receive overrides without changing the default for the Gemini 4 trio.
    if not model_id.startswith("gemini-4-"):
        for name in ("temperature", "top_p"):
            value = getattr(request, name)
            if value is not None:
                generation[name] = value
    body: dict[str, Any] = {
        "model": model_id,
        "input": steps,
        "store": False,
        "stream": True,
        "generation_config": generation,
    }
    if system:
        body["system_instruction"] = "\n\n".join(system)
    if request.tools:
        body["tools"] = [
            {
                "type": "function",
                "name": tool.name,
                "description": tool.description,
                "parameters": tool.parameters,
            }
            for tool in request.tools
        ]
        if request.tool_choice != "auto":
            generation["tool_choice"] = "any" if request.tool_choice == "required" else "none"
    return body


def _usage_report(raw: Any) -> Usage | None:
    usage = _object(raw)
    if not usage:
        return None

    def count(key: str) -> int:
        value = usage.get(key)
        return max(value, 0) if type(value) is int else 0

    thought = count("total_thought_tokens")
    return Usage(
        input_tokens=count("total_input_tokens") + count("total_tool_use_tokens"),
        cache_read_tokens=count("total_cached_tokens"),
        output_tokens=count("total_output_tokens") + thought,
        reasoning_tokens=thought,
    )


@dataclass
class _Step:
    kind: str
    text: list[str] = field(default_factory=list)
    signature: str = ""
    arguments: list[str] = field(default_factory=list)
    call_id: str = ""
    name: str = ""
    stopped: bool = False


async def _events(
    response: httpx.Response,
    *,
    scope: str,
    model: str,
    output_budget: int,
) -> AsyncIterator[StreamEvent]:
    steps: dict[int, _Step] = {}
    status = ""
    last_usage: Usage | None = None
    envelope = _StreamOutputEnvelope(output_budget)
    async for raw in _iter_deepseek_sse_events(response):
        try:
            event = _object(json.loads(raw, parse_constant=_reject_json_constant))
        except (ValueError, RecursionError):
            raise _stream_error() from None
        kind = event.get("event_type")
        if kind == "error":
            error = _object(event.get("error"))
            raise _failure(_in_band_status(error), error, response.headers)
        if kind == "interaction.status_update":
            value = event.get("status")
            if isinstance(value, str):
                status = value
            last_usage = _usage_report(event.get("usage")) or last_usage
        elif kind == "step.start":
            index, item = event.get("index"), _object(event.get("step"))
            step_type = item.get("type")
            if (
                type(index) is not int
                or index < 0
                or index in steps
                or not isinstance(step_type, str)
            ):
                raise _stream_error()
            step = steps[index] = _Step(step_type)
            signature = item.get("signature")
            if step_type in ("thought", "function_call") and isinstance(signature, str):
                _charge_google_thought_signature(signature, envelope)
                step.signature = signature
            if step_type == "thought":
                for summary in item.get("summary") or []:
                    text = _object(summary).get("text")
                    if isinstance(text, str) and text:
                        envelope.charge(text)
                        yield StreamReasoningDelta(delta=text)
            elif step_type == "model_output":
                for part in item.get("content") or []:
                    text = _object(part).get("text")
                    if isinstance(text, str) and text:
                        envelope.charge(text)
                        step.text.append(text)
                        yield StreamTextDelta(delta=text)
            elif step_type == "function_call":
                call_id, name = item.get("id"), item.get("name")
                if (
                    not isinstance(call_id, str)
                    or not call_id
                    or not isinstance(name, str)
                    or not name
                ):
                    raise _stream_error()
                envelope.charge(call_id)
                envelope.charge(name)
                step.call_id, step.name = call_id, name
                initial = item.get("arguments")
                if isinstance(initial, dict) and initial:
                    arguments = json.dumps(initial, ensure_ascii=False)
                    envelope.charge(arguments)
                    step.arguments.append(arguments)
            else:
                raise _stream_error()  # no advertised output modality beyond text and functions
        elif kind in ("step.delta", "step.stop"):
            index = event.get("index")
            step = steps.get(index) if type(index) is int else None
            if step is None or step.stopped:
                raise _stream_error()
            if kind == "step.stop":
                step.stopped = True
                continue
            delta = _object(event.get("delta"))
            delta_type = delta.get("type")
            if delta_type == "text" and step.kind == "model_output":
                text = delta.get("text")
                if isinstance(text, str) and text:
                    envelope.charge(text)
                    step.text.append(text)
                    yield StreamTextDelta(delta=text)
            elif delta_type == "thought_signature" and step.kind in ("thought", "function_call"):
                signature = delta.get("signature")
                if isinstance(signature, str):
                    _charge_google_thought_signature(signature, envelope)
                    step.signature = signature
            elif delta_type == "thought_summary" and step.kind == "thought":
                summary = _object(delta.get("content")).get("text")
                if isinstance(summary, str) and summary:
                    envelope.charge(summary)
                    yield StreamReasoningDelta(delta=summary)
            elif delta_type == "arguments_delta" and step.kind == "function_call":
                args = delta.get("arguments", delta.get("partial_arguments"))
                if isinstance(args, str):
                    envelope.charge(args)
                    step.arguments.append(args)
            elif delta_type != "text_annotation_delta":
                raise _stream_error()
        elif kind == "interaction.completed":
            completion = _object(event.get("interaction"))
            status = completion.get("status") or status or "completed"
            if status in ("failed", "cancelled"):
                errors = completion.get("errors")
                error = (
                    _object(errors[0]) if isinstance(errors, list) and errors else _object(errors)
                )
                raise _failure(_in_band_status(error), error, response.headers)
            if status not in ("completed", "requires_action", "incomplete"):
                # A transport continuation token isn't a tool result. Don't
                # claim success or retry a partial answer as another turn.
                raise _stream_error()
            usage = _usage_report(completion.get("usage")) or last_usage
            truncated = status == "incomplete"
            layout: list[list[str | int]] = []
            calls: list[dict[str, Any]] = []
            texts: list[str] = []
            ids: set[str] = set()
            for step in steps.values():
                if step.kind == "thought" and step.signature:
                    layout.append(["thought", step.signature])
                elif step.kind == "model_output" and step.text:
                    text = "".join(step.text)
                    texts.append(text)
                    layout.append(["text", len(text)])
                elif step.kind == "function_call" and not truncated:
                    if not step.stopped or step.call_id in ids:
                        raise _stream_error()
                    raw_args = "".join(step.arguments) or "{}"
                    try:
                        parsed = json.loads(raw_args, parse_constant=_reject_json_constant)
                    except (ValueError, RecursionError):
                        raise _stream_error() from None
                    if not isinstance(parsed, dict):
                        raise _stream_error()
                    ids.add(step.call_id)
                    calls.append(
                        {
                            "id": step.call_id,
                            "name": step.name,
                            "arguments": parsed,
                            "raw": raw_args,
                        }
                    )
                    layout.append(
                        ["call", step.call_id, step.signature]
                        if step.signature
                        else ["call", step.call_id]
                    )
            if (status == "requires_action" and not calls) or (
                not truncated and not calls and not texts
            ):
                raise _stream_error()
            for index, call in enumerate(calls):
                yield StreamToolCallDelta(
                    index=index, id=call["id"], name=call["name"], argument_delta=call["raw"]
                )
            if usage is not None:
                yield StreamUsageEvent(usage=usage)
            payload = (
                {
                    PROVIDER: {
                        "model": model,
                        "scope": scope,
                        "layout": layout,
                        "fingerprint": _fingerprint("".join(texts), calls),
                    }
                }
                if layout and not truncated
                else None
            )
            yield StreamEndEvent(
                stop_reason="length" if truncated else "toolUse" if calls else "stop",
                usage=usage,
                provider_payload=payload,
            )
            return
    raise _stream_error()


class GoogleAIUltraClient:
    def __init__(self, *, http_client: httpx.AsyncClient | None = None) -> None:
        self._http = http_client

    async def stream(
        self,
        request: ChatRequest,
        api_key: str | None,
        oauth_access: OAuthAccess | None = None,
    ) -> AsyncIterator[StreamEvent]:
        if oauth_access is None or oauth_access.kind != "oauth" or not oauth_access.credential_id:
            raise _failure(401, {}, {}, request_sent=False)
        scope = oauth_access.account_ref or ""
        body = build_request(request, scope)
        # Build the Request directly: AsyncClient defaults and settings must
        # never merge in a project header, API key, DPoP, or override the host.
        wire = httpx.Request(
            "POST",
            INTERACTIONS_URL,
            json=body,
            headers={
                "Authorization": f"Bearer {oauth_access.access_token}",
                "Accept": "text/event-stream",
            },
        )
        if self._http is not None:
            async for event in self._send(
                self._http,
                wire,
                scope=scope,
                model=request.model.model_id,
                output_budget=body["generation_config"]["max_output_tokens"],
            ):
                yield event
        else:
            async with httpx.AsyncClient(
                timeout=_stream_timeout(600.0), limits=STREAM_HTTP_LIMITS
            ) as http:
                async for event in self._send(
                    http,
                    wire,
                    scope=scope,
                    model=request.model.model_id,
                    output_budget=body["generation_config"]["max_output_tokens"],
                ):
                    yield event

    @staticmethod
    async def _send(
        http: httpx.AsyncClient, wire: httpx.Request, *, scope: str, model: str, output_budget: int
    ) -> AsyncIterator[StreamEvent]:
        try:
            response = await http.send(wire, stream=True, follow_redirects=False, auth=None)
            try:
                if response.status_code != 200:
                    # Read only the existing bounded upstream diagnostic budget;
                    # error prose is used for classification, never displayed.
                    data = bytearray()
                    async for chunk in response.aiter_bytes(chunk_size=8192):
                        data.extend(chunk)
                        if len(data) >= 8192:
                            break
                    try:
                        error = _object(json.loads(data)).get("error")
                    except (ValueError, RecursionError):
                        error = None
                    raise _failure(response.status_code, error, response.headers)
                if (
                    response.headers.get("Content-Type", "").split(";", 1)[0].strip().lower()
                    != "text/event-stream"
                ):
                    raise _stream_error()
                async for event in _events(
                    response, scope=scope, model=model, output_budget=output_budget
                ):
                    yield event
            finally:
                await response.aclose()
        except httpx.HTTPError:
            # No raw header, request, response, or traceback from the transport.
            raise _stream_error() from None
