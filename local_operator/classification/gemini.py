"""Gemini Decisions, not generateContent: typed answers on two local login routes."""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import Awaitable, Callable
from typing import TYPE_CHECKING, Any, NamedTuple
from urllib.parse import quote

import httpx
from pydantic import SecretStr

from local_operator.classification import accounting
from local_operator.classification.advisory import (
    GOOGLE_VERTEX,
    _check_status,
    _count,
    local_auth_store,
    resolve_advisory_access,
)
from local_operator.classification.types import (
    Answer,
    DecisionRequest,
    DecisionResponse,
)
from local_operator.classification.types import DecisionVendorError as VendorError
from local_operator.classification.types import Question

if TYPE_CHECKING:
    from pathlib import Path

    from local_operator.classification.advisory import AdvisoryAuthSource

MODEL = "gemini-decision-2"
STUDIO = "google"
DECISION_ROUTES = (GOOGLE_VERTEX, STUDIO)
_VERTEX_HOSTS = {
    "global": "aiplatform.googleapis.com",
    "us": "aiplatform.us.rep.googleapis.com",
    "eu": "aiplatform.eu.rep.googleapis.com",
}


class _Route(NamedTuple):
    url: str
    secret: SecretStr
    project: str = ""


def _studio_login(store: AdvisoryAuthSource, session_id: str | None) -> _Route | None:
    # get_persisted_api_key also accepts migrated and provider-store keys. Use
    # only the interactive-login tier, with its normal block and affinity rules.
    from local_operator.providers.auth_store import REFRESH_DELEGATE_KEY, AuthStore

    local = getattr(store, "local", store)
    if not isinstance(local, AuthStore):
        return None
    rows = local._usable_key_rows(
        STUDIO, "api_key", source="login", model_id=MODEL, session_id=session_id
    )
    for row in local._selection_order(rows, STUDIO, session_id, read_only=True, model_id=MODEL):
        if any(
            k in row.data for k in ("mesh_origin", REFRESH_DELEGATE_KEY, "endpoint", "api_endpoint")
        ):
            continue
        key = row.data.get("key")
        if isinstance(key, str) and key.strip():
            return _Route(
                "https://generativelanguage.googleapis.com/v1beta/decisions", SecretStr(key)
            )
    return None


def _body(request: DecisionRequest) -> dict[str, Any]:
    # A recommendation's state is an object. Decisions takes text or media
    # blocks; never interpret anything in the caller's state as a media URL.
    state = request.state
    questions: dict[str, Any] = {}
    for q in request.questions:
        item: dict[str, Any] = {"type": q.kind, "instructions": q.instructions}
        questions[q.id] = item
        if q.kind != "noul":
            item["criteria"] = q.criteria
        elif q.criteria:
            # No criteria field on Google's yes/no shape. Keep both definitions
            # (especially what counts as false) and the direction of P(true).
            item["instructions"] += "\nAnswer definitions: " + json.dumps(
                q.criteria, ensure_ascii=False
            )
    return {
        "model": MODEL,
        "input": state if isinstance(state, str) else json.dumps(state, ensure_ascii=False),
        "questions": questions,
    }


def _unique_object(items: list[tuple[str, Any]]) -> dict[str, Any]:
    # The default JSON decoder silently lets the last answer for an ID win.
    result = dict(items)
    if len(result) != len(items):
        raise ValueError
    return result


def _bounded(value: Any, upper: int = 1) -> float:
    # Reject booleans, numeric strings, NaN and infinities, not just outliers.
    if type(value) not in (int, float) or not 0 <= value <= upper:
        raise ValueError
    return float(value)


def _answer(q: Question, raw: dict[str, Any]) -> Answer:
    if raw["type"] != q.kind or (raw.keys() & {"noul", "choice", "score"}) != {q.kind}:
        raise ValueError
    value = raw[q.kind]
    if q.kind == "choice":
        if not isinstance(value, str) or value not in q.criteria:
            raise ValueError
        options = set(q.criteria)
    elif q.kind == "score":
        value = _bounded(value, len(q.criteria) - 1)
        legend = {str(i): level for i, level in enumerate(q.criteria)}
        if "legend" in raw and raw["legend"] != legend:
            raise ValueError
        options = set(legend)
    else:
        value = _bounded(value)
        options = set()
    probabilities = raw.get("probabilities", {})
    if "probabilities" in raw and probabilities.keys() != options:
        raise ValueError
    return Answer(
        id=q.id,
        kind=q.kind,
        value=value,
        probabilities={k: _bounded(v) for k, v in probabilities.items()},
        confidence=_bounded(raw["confidence"]) if "confidence" in raw else None,
    )


class GeminiDecisionVendor:
    """Cache the adapter, never a grant or a billing project across requests."""

    model_id = MODEL

    def __init__(
        self,
        name: str,
        config_dir: Path | None,
        *,
        client: httpx.AsyncClient | None,
        auth_store: AdvisoryAuthSource | None,
        session_id: str | None,
    ) -> None:
        self.name = name
        self._config_dir = config_dir
        self._client = client
        self._auth_store = auth_store
        self._session_id = session_id

    def _permitted(self, store: AdvisoryAuthSource) -> bool:
        permits = getattr(store, "permits_local_oauth", None)
        overrides = getattr(store, "override_keys", None)
        return (permits is None or permits(self.name)) and not (overrides and overrides(self.name))

    async def _route(self, config_dir: Path | None) -> _Route | None:
        try:
            store = local_auth_store(config_dir, self._auth_store)
            if store is None or not self._permitted(store):
                return None
            if self.name == STUDIO:
                return await asyncio.to_thread(_studio_login, store, self._session_id)
            access = await resolve_advisory_access(
                GOOGLE_VERTEX, MODEL, config_dir, auth_store=store, session_id=self._session_id
            )
            if (
                not access
                or access.kind != "oauth"
                or not access.access_token
                or access.api_endpoint
            ):
                return None
            from local_operator.providers.oauth.vertex import validate_project_id

            raw = access.raw or {}
            project = validate_project_id(raw.get("project_id", ""))
            # Only the login's project and location. In particular never move a
            # single-region account to global to make the preview work.
            location = raw.get("location")
            if not isinstance(location, str) or location not in _VERTEX_HOSTS:
                return None
            host = _VERTEX_HOSTS[location]
            url = (
                f"https://{host}/v1beta1/projects/{quote(project, safe='')}"
                f"/locations/{location}/decisions"
            )
            return _Route(url, SecretStr(access.access_token), project)
        except Exception:
            # Auth and validation exceptions can contain credential material.
            return None

    async def credential(self, config_dir: Path | None) -> SecretStr | None:
        route = await self._route(config_dir)
        return route.secret if route else None

    async def decide(
        self,
        request: DecisionRequest,
        *,
        timeout_s: float,
        check_radient: Callable[[], Awaitable[None]] | None = None,
    ) -> DecisionResponse:
        route = await self._route(self._config_dir)
        if check_radient is not None:
            await check_radient()
        if not route or (self._auth_store is not None and not self._permitted(self._auth_store)):
            # A lazily built fallback without a login is a skip, not a failed
            # attempt that should suppress the native retry walk.
            raise VendorError("no eligible local Google login", kind="unavailable")
        headers = (
            {
                "Authorization": f"Bearer {route.secret.get_secret_value()}",
                "X-Goog-User-Project": route.project,
            }
            if route.project
            else {"x-goog-api-key": route.secret.get_secret_value()}
        )
        started = time.monotonic()

        async def send(client: httpx.AsyncClient) -> httpx.Response:
            body = _body(request)
            accounting.note_post()
            return await client.post(
                route.url, headers=headers, json=body, timeout=timeout_s, follow_redirects=False
            )

        try:
            if self._client is None:
                async with httpx.AsyncClient() as client:
                    response = await send(client)
            else:
                response = await send(self._client)
            _check_status(response, "Gemini Decisions")
            data = response.json(object_pairs_hook=_unique_object)
            answers = data["answers"]
            if answers.keys() != {q.id for q in request.questions}:
                raise ValueError
            usage = data.get("usage", {})
            return DecisionResponse(
                vendor=self.name,
                model=MODEL,
                answers={q.id: _answer(q, answers[q.id]) for q in request.questions},
                input_tokens=_count(usage, "total_input_tokens"),
                output_tokens=_count(usage, "total_output_tokens"),
                latency_s=time.monotonic() - started,
            )
        except httpx.HTTPError as exc:
            raise VendorError(
                f"Gemini Decisions transport failure: {type(exc).__name__}",
                kind="transport",
                outcome_lost=not isinstance(
                    exc, (httpx.ConnectError, httpx.ConnectTimeout, httpx.PoolTimeout)
                ),
            ) from None
        except (AttributeError, KeyError, ValueError, TypeError, RecursionError):
            raise VendorError("invalid Gemini Decisions response", kind="response") from None
