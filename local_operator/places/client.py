"""Async HTTP client for Radient's ``agent-server`` Google Maps wrapper.

Security invariants:
- Bearer credential resolved from Radient credential store or ``RADIENT_API_KEY``
  env; NEVER printed, logged, or placed in URLs (Authorization header only).
- Coordinates live only in POST bodies — never in URLs, logs, or error strings.
- Credit refusals (402 or 403 ``funded_credits_required``) cache a 300 s cooldown
  keyed by (base_url, credential fingerprint); repeated calls inside the window
  raise ``MapsCreditError`` locally without touching the network. Any 2xx clears it.
- 429 rate limits: at most ONE retry, and ONLY when ``retry_after_s <= 4`` and the
  caller signal is not aborted. Otherwise surfaces ``MapsRateLimitError`` with
  ``retry_after_s`` so the tool returns a non-error ``rate_limited`` object.
- Never logs request/response bodies or coordinates (path + status only).
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
import os
import threading
import time
from pathlib import Path
from typing import Any

import httpx

from local_operator.places.cost import (
    extract_cost_basis,
    extract_cost_usd,
    staticmap_cost_from_headers,
)

logger = logging.getLogger(__name__)

#: Hard cap on a static-map PNG body (8 MiB) so an oversize upstream body is
#: refused cleanly instead of materialising unbounded memory.
STATICMAP_MAX_BYTES = 8 * 1024 * 1024

ROUTE_MAP = {
    "nearby": "/v1/maps/places/nearby",
    "search": "/v1/maps/places/search",
    "details": "/v1/maps/places/details",
    "eta": "/v1/maps/routes/eta",
    "matrix": "/v1/maps/routes/matrix",
    "geocode": "/v1/maps/geocode",
    "staticmap": "/v1/maps/staticmap",
}

MAPS_CREDIT_COOLDOWN_S = 300.0

_CREDIT_LOCK = threading.Lock()
_CREDIT_REFUSALS: dict[tuple[str, str], float] = {}


class MapsClientError(RuntimeError):
    code = "maps_error"
    http_status = 502
    retryable = False

    def __init__(self, message="", *, code=None, retry_after_s=None) -> None:
        safe = sanitize_upstream_message(message) or self.code.replace("_", " ")
        super().__init__(safe)
        if code:
            self.code = code
        self.retry_after_s = retry_after_s


class MapsCreditError(MapsClientError):
    code = "funded_credits_required"
    http_status = 402
    retryable = True


class MapsRateLimitError(MapsClientError):
    code = "rate_limited"
    http_status = 429
    retryable = True


class MapsNetworkAreaUncertainError(MapsClientError):
    code = "maps_network_area_uncertain"
    http_status = 422
    retryable = False


class MapsAuthScopeError(MapsClientError):
    """OAuth token lacks Maps scope (maps_oauth_scope_required / insufficient_scope)."""

    code = "maps_oauth_scope_required"
    http_status = 403
    retryable = False


class MapsNetworkAreaFirstPartyError(MapsClientError):
    """network_area rejected: first-party official clients only (never loop)."""

    code = "network_area_first_party_only"
    http_status = 403
    retryable = False


class MapsUpstreamError(MapsClientError):
    retryable = True


def sanitize_upstream_message(raw):
    """Bound and strip URLs/keys from upstream text (never echoes query strings)."""
    if not isinstance(raw, str) or not raw.strip():
        return ""
    text = raw.strip().replace("\n", " ")[:280]
    lower = text.lower()
    for marker in (
        "key=",
        "token=",
        "api_key=",
        "apikey=",
        "authorization:",
        "http://",
        "https://",
    ):
        idx = lower.find(marker)
        if idx != -1:
            text = text[:idx].rstrip(" ?&,") + (
                " [stripped]" if marker in ("key=", "token=") else ""
            )
            break
    return text


def _fingerprint_credential(secret_text):
    return hashlib.sha256(str(secret_text).encode("utf-8")).hexdigest()[:24]


def _parse_retry_after(payload, headers=None):
    err = payload.get("error") if isinstance(payload, dict) else None
    val = err.get("retry_after_s") if isinstance(err, dict) else None
    if val is None and isinstance(payload, dict):
        val = payload.get("retry_after_s")
    if val is None and headers is not None:
        try:
            val = headers.get("retry-after")
        except Exception:
            val = None
    try:
        if val is None or isinstance(val, bool):
            return None
        f = float(val)
        return max(0.0, f) if f == f else None
    except (TypeError, ValueError):
        return None


def maps_credit_refusal_remaining(base_url, cred=""):
    fp = _fingerprint_credential(cred) if cred else "*"
    now = time.monotonic()
    with _CREDIT_LOCK:
        for k, until in list(_CREDIT_REFUSALS.items()):
            if until <= now:
                _CREDIT_REFUSALS.pop(k, None)
        until = _CREDIT_REFUSALS.get((base_url, fp))
        if until is None and cred:
            until = _CREDIT_REFUSALS.get((base_url, "*"))
        return max(0.0, until - now) if until is not None else 0.0


def _remember_credit_refusal(base_url, fp):
    with _CREDIT_LOCK:
        _CREDIT_REFUSALS[(base_url, fp)] = time.monotonic() + MAPS_CREDIT_COOLDOWN_S


def _forget_credit_refusals(base_url):
    with _CREDIT_LOCK:
        for k in [k for k in _CREDIT_REFUSALS if k[0] == base_url]:
            _CREDIT_REFUSALS.pop(k, None)


def reset_maps_credit_cache_for_tests():
    with _CREDIT_LOCK:
        _CREDIT_REFUSALS.clear()


def build_places_rest_request(route_key, body, *, base_url="", credential=""):
    """Pure request spec builder for wrapper routes (never puts secrets in URL)."""
    path = ROUTE_MAP.get(
        route_key, route_key if route_key.startswith("/") else f"/v1/maps/{route_key}"
    )
    root = (base_url or "https://api.radienthq.com/v1").rstrip("/")
    if not root.endswith("/v1"):
        root = root + "/v1"
    # ``base_url`` carries the /v1 root while ``ROUTE_MAP`` paths start with /v1/;
    # concatenate without duplicating the version segment (would 404 /v1/v1/...).
    suffix = path[len("/v1") :] if path.startswith("/v1/") else path
    headers = {"Content-Type": "application/json", "Accept": "application/json"}
    if credential:
        headers["Authorization"] = f"Bearer {credential}"
    return {"method": "POST", "url": f"{root}{suffix}", "headers": headers, "json": dict(body)}


class MapsClient:
    """Bearer-authenticated async client for Radient Maps wrapper endpoints."""

    def __init__(
        self,
        *,
        config_dir=None,
        base_url=None,
        credential=None,
        transport=None,
        timeout_s: float = 20.0,
    ) -> None:
        self.config_dir = Path(config_dir) if config_dir is not None else None
        self._explicit_base_url = base_url.rstrip("/") if base_url else None
        self._explicit_credential = credential
        self._transport = transport
        self.timeout_s = timeout_s

    def is_available(self) -> bool:
        if self._explicit_credential and self._explicit_credential.strip():
            return True
        if str(os.environ.get("RADIENT_API_KEY") or "").strip():
            return True
        try:
            from local_operator.places.availability import places_radient_available

            return places_radient_available(self.config_dir)
        except Exception:  # noqa: BLE001
            return False

    def _base_url(self) -> str:
        if self._explicit_base_url:
            b = self._explicit_base_url
            return b if b.endswith("/v1") else b + "/v1"
        try:
            from local_operator.web_search.radient import _radient_base_url

            b = _radient_base_url(self.config_dir).rstrip("/")
            return b if b.endswith("/v1") else b + "/v1"
        except Exception:  # noqa: BLE001
            return "https://api.radienthq.com/v1"

    async def _credential(self) -> str:
        if self._explicit_credential is not None:
            return self._explicit_credential
        env_key = str(os.environ.get("RADIENT_API_KEY") or "").strip()
        if env_key:
            return env_key
        from local_operator.web_search.radient import _radient_base_url, _radient_token

        raw_base = _radient_base_url(self.config_dir)
        cred_str = await _radient_token(self.config_dir, raw_base)
        if not cred_str:
            raise MapsClientError("Sign in to Radient to use Google Maps.", code="unauthenticated")
        return cred_str

    async def _post_raw(self, path, body, *, signal=None, want_bytes=False):
        attempt = 0
        cred = await self._credential()
        base_url = self._base_url()
        fp = _fingerprint_credential(cred)
        remaining = maps_credit_refusal_remaining(base_url, cred)
        if remaining > 0:
            raise MapsCreditError(
                (
                    "Radient credits are required for Google Maps (cooldown "
                    "active; check your balance)."
                ),
                retry_after_s=remaining,
            )

        route_key = next((k for k, p in ROUTE_MAP.items() if p == path), None)
        spec = build_places_rest_request(
            route_key or path, body, base_url=base_url, credential=cred
        )
        timeout = httpx.Timeout(self.timeout_s)
        async with httpx.AsyncClient(transport=self._transport, timeout=timeout) as client:
            while True:
                if signal is not None and getattr(signal, "aborted", False):
                    raise MapsClientError("Google Maps request was cancelled.", code="cancelled")
                try:
                    resp = await client.post(
                        spec["url"], json=spec["json"], headers=spec["headers"]
                    )
                except httpx.TimeoutException as exc:
                    raise MapsClientError(
                        "Google Maps request timed out.", code="upstream_timeout", retry_after_s=5
                    ) from exc
                except httpx.HTTPError as exc:
                    raise MapsClientError(
                        "Google Maps service is unreachable right now.",
                        code="upstream_unavailable",
                        retry_after_s=30,
                    ) from exc

                status = resp.status_code
                logger.debug("places wrapper %s -> HTTP %s", path, status)
                ctype = (resp.headers.get("content-type") or "").lower()
                if 200 <= status < 300:
                    _forget_credit_refusals(base_url)
                    if want_bytes:
                        # Refuse declared oversize via Content-Length before
                        # touching the body, then bound the buffered length.
                        raw_len = resp.headers.get("content-length")
                        if raw_len is not None:
                            try:
                                if int(raw_len) > STATICMAP_MAX_BYTES:
                                    raise MapsUpstreamError(
                                        "Static map response exceeded size limit."
                                    )
                            except ValueError:
                                pass
                        body = resp.content
                        if (
                            not ctype.startswith("image/png")
                            or len(body) <= 0
                            or len(body) > STATICMAP_MAX_BYTES
                        ):
                            if len(body) > STATICMAP_MAX_BYTES:
                                raise MapsUpstreamError("Static map response exceeded size limit.")
                            raise MapsUpstreamError("Static map response was not an image.")
                        return (
                            body,
                            dict(resp.headers.items()),
                            staticmap_cost_from_headers(resp.headers),
                        )
                    try:
                        payload = resp.json()
                    except Exception as exc:  # noqa: BLE001
                        raise MapsUpstreamError(
                            "Google Maps returned an unreadable response."
                        ) from exc
                    if not isinstance(payload, dict):
                        raise MapsUpstreamError("Google Maps returned an unexpected payload.")
                    hdr_usd = staticmap_cost_from_headers(resp.headers)
                    if isinstance(payload.get("cost"), dict):
                        # Preserve upstream cost object (and its real basis) verbatim.
                        pass
                    elif hdr_usd is not None:
                        payload["cost"] = {"amount_usd": hdr_usd, "basis": "billed"}
                    elif payload.get("cost_usd") is not None:
                        cu = extract_cost_usd(payload)
                        payload["cost"] = {
                            "amount_usd": cu if cu is not None else 0.0,
                            "basis": extract_cost_basis(
                                payload, default="billed" if (cu or 0) > 0 else "not_tracked"
                            ),
                        }
                    else:
                        # Never fabricate a cost object when upstream omitted cost.
                        payload.pop("cost", None)
                    return payload, dict(resp.headers.items()), extract_cost_usd(payload)

                try:
                    payload = resp.json()
                except Exception:  # noqa: BLE001
                    payload = {}
                if not isinstance(payload, dict):
                    payload = {}
                err = payload.get("error") if isinstance(payload, dict) else None
                raw_err_str = err if isinstance(err, str) else ""
                err_code = ""
                if isinstance(err, dict):
                    err_code = str(err.get("code") or err.get("type") or "")
                if not err_code:
                    err_code = str(payload.get("code") or raw_err_str or "")
                code_l = err_code.strip().lower()
                err_msg = sanitize_upstream_message(
                    err.get("message") if isinstance(err, dict) else raw_err_str
                )
                retry_after = _parse_retry_after(payload, resp.headers)

                if status == 402 or code_l in (
                    "funded_credits_required",
                    "insufficient_credit",
                    "insufficient_credits",
                ):
                    if status == 402 or code_l == "funded_credits_required":
                        _remember_credit_refusal(base_url, fp)
                    raise MapsCreditError(
                        err_msg or "Radient credits are required for Google Maps.",
                        code="funded_credits_required",
                        retry_after_s=(
                            retry_after if retry_after is not None else MAPS_CREDIT_COOLDOWN_S
                        ),
                    )
                if code_l in (
                    "maps_oauth_scope_required",
                    "insufficient_scope",
                    "invalid_scope",
                    "oauth_scope_required",
                ) or (status in (401, 403) and "scope" in code_l):
                    exc_s = MapsAuthScopeError(
                        err_msg
                        or "Radient token is not authorized for Maps (re-run lop login radient).",
                        code=(code_l or "maps_oauth_scope_required"),
                        retry_after_s=retry_after,
                    )
                    exc_s.http_status = status
                    raise exc_s
                if code_l == "network_area_first_party_only":
                    exc_na = MapsNetworkAreaFirstPartyError(
                        err_msg
                        or (
                            "Approximate network location is only available from "
                            "official Local Operator clients."
                        ),
                        code="network_area_first_party_only",
                    )
                    exc_na.http_status = status
                    raise exc_na
                if status == 422 and code_l == "maps_network_area_uncertain":
                    raise MapsNetworkAreaUncertainError(
                        err_msg or "Approximate network area is uncertain."
                    )
                if status == 429:
                    ra = retry_after if retry_after is not None else 30.0
                    aborted = signal is not None and getattr(signal, "aborted", False)
                    if attempt < 1 and ra <= 4.0 and not aborted:
                        attempt += 1
                        await asyncio.sleep(min(ra, 4.0))
                        continue
                    raise MapsRateLimitError(
                        err_msg or "Google Maps is receiving too many requests right now.",
                        retry_after_s=ra,
                    )
                _err = MapsClientError(
                    err_msg or f"Google Maps request failed (HTTP {status}).",
                    code=err_code or f"http_{status}",
                    retry_after_s=retry_after,
                )
                _err.http_status = status
                raise _err

    async def post(self, route_key: str, body: dict[str, Any], *, signal=None) -> dict[str, Any]:
        path = ROUTE_MAP[route_key]
        payload, _headers, _cost_usd = await self._post_raw(path, body, signal=signal)
        if not isinstance(payload, dict):
            raise MapsUpstreamError("Google Maps returned an unexpected payload.")
        return payload

    async def post_staticmap(self, body: dict[str, Any], *, signal=None):
        raw, headers, cost_usd = await self._post_raw(
            ROUTE_MAP["staticmap"], body, signal=signal, want_bytes=True
        )
        return raw, cost_usd, headers
