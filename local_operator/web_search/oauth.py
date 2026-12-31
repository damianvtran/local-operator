"""Fixed, session-independent search grants. Never resolve a server by plugin name."""

from __future__ import annotations

import json
import re
import time
from contextlib import AsyncExitStack
from contextvars import ContextVar
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from logging import LogRecord

    from local_operator.providers.auth_store import AuthStore
    from local_operator.web_search.models import (
        SearchProviderId,
        SearchResponse,
        SearchSource,
    )


@dataclass(frozen=True)
class SearchEndpoint:
    url: str
    tool: str
    scope: str | None
    resource_metadata_url: str | None = None


# The URLs are also the exact MCP auth-store identities. In particular, ?login
# distinguishes the authenticated services from their keyless siblings.
OAUTH_ENDPOINTS = {
    "tavily": SearchEndpoint(
        "https://mcp.tavily.com/mcp/",
        "tavily_search",
        "openid offline_access",
        # Both legacy spellings challenge with the slashless resource.
        "https://mcp.tavily.com/.well-known/oauth-protected-resource/mcp",
    ),
    "exa": SearchEndpoint("https://mcp.exa.ai/mcp?login", "web_search_exa", "mcp:tools"),
    "parallel": SearchEndpoint(
        "https://mcp.parallel.ai/mcp?login",
        "web_search",
        None,
        # Parallel's 401 advertises this exact URL. The path-only PRM is a 404.
        "https://mcp.parallel.ai/.well-known/oauth-protected-resource/mcp?login",
    ),
    "perplexity": SearchEndpoint(
        "https://api.perplexity.ai/mcp",
        "perplexity_search",
        "perplexity_api offline_access",
        "https://api.perplexity.ai/.well-known/oauth-protected-resource",
    ),
    "keenable": SearchEndpoint(
        "https://api.keenable.ai/mcp-oauth", "search_web_pages", "openid offline_access"
    ),
}


def _grant_urls(provider: str) -> tuple[str, ...]:
    # Only legacy Tavily setup accepted two spellings. Both are independent
    # grants and both must be forgotten on an explicit provider logout.
    url = OAUTH_ENDPOINTS[provider].url
    return (url, url.rstrip("/")) if provider == "tavily" else (url,)


def _store(base: Path | None) -> AuthStore:
    from local_operator.providers.auth_store import shared_auth_store

    return shared_auth_store(base / "auth.db" if base else None, config_dir=base)


def signed_in_endpoints(base: Path | None) -> dict[str, SearchEndpoint]:
    """One local snapshot, never a connect, registration, refresh or config read."""
    from local_operator.paths import config_dir

    db = (base or config_dir()) / "auth.db"
    if not db.is_file():
        return {}
    from local_operator.mcp.auth import (
        MCP_OAUTH_PROVIDER,
        McpTokenStorage,
        payload_has_usable_grant,
    )
    from local_operator.providers.auth_store import AuthStore

    try:
        store = AuthStore(db, config_dir=base, read_only=True)
        try:
            eligible = {url for name in OAUTH_ENDPOINTS for url in _grant_urls(name)}
            urls: set[str] = set()
            for row in store.list_credentials(MCP_OAUTH_PROVIDER):
                if not row.identity_key or row.identity_key not in eligible:
                    continue
                if not payload_has_usable_grant(row.data):
                    continue
                # Access expiry alone is not logout. Only a non-renewable
                # grant whose known lifetime has elapsed needs new consent.
                if not row.data["tokens"].get("refresh_token"):
                    expiry = McpTokenStorage(row.identity_key, store).stored_token_expiry()
                    if expiry is not None and time.time() >= expiry:
                        continue
                urls.add(row.identity_key)
        finally:
            store.close()
    except Exception:  # An unavailable auth store must not disable free or keyed search.
        return {}
    found = {}
    for name, endpoint in OAUTH_ENDPOINTS.items():
        for url in _grant_urls(name):
            if url in urls:
                found[name] = replace(endpoint, url=url)
                break
    return found


def logout(provider: str, base: Path | None) -> bool:
    from local_operator.mcp.auth import McpTokenStorage, record_oauth_challenge

    if provider not in signed_in_endpoints(base):
        return False
    store = _store(base)
    removed = False
    for url in _grant_urls(provider):
        if McpTokenStorage(url, store).clear():
            record_oauth_challenge(url, oauth_available=True)
            removed = True
    return removed and provider not in signed_in_endpoints(base)


_SEARCH_OAUTH = ContextVar("search_oauth", default=False)


def _allow_sdk_log(record: LogRecord) -> bool:
    # The SDK logs its exception *before* propagating it. Its traceback can
    # include a raw callback description or token response. Keep unrelated
    # MCP sessions' diagnostics, including those running concurrently.
    return not (_SEARCH_OAUTH.get() and record.exc_info)


def _build_search_auth(
    url: str,
    cfg: Any,
    store: Any,
    *,
    base: Path | None,
    interactive: bool,
    endpoints: Any,
    custody_active: bool | None = None,
) -> tuple[Any, bool]:
    """The httpx2 auth for a search-provider exchange: ``(auth, is_custody)``.

    Under Radient Cloud refresh custody the local OAuth provider must not be
    built (its in-flow refresh would spend the token locally): return
    CustodyBearerAuth instead, which resolves from the lease service's /bearer.
    """
    from local_operator.remote_compute.credential_lease_custody import (
        custody_active_for_key,
    )

    if custody_active is None:
        custody_active = custody_active_for_key(f"mcp:{url}", base)
    if custody_active:
        if interactive:
            raise RuntimeError("search_oauth_custody_active")
        from local_operator.remote_compute.custody_bearer import CustodyBearerAuth

        return CustodyBearerAuth(key=f"mcp:{url}", url=url, config_dir=base), True
    from local_operator.mcp.auth import build_oauth_provider

    provider = build_oauth_provider(url, cfg, store, interactive=interactive, endpoints=endpoints)
    return provider, False


async def _exchange(
    provider: str, base: Path | None, arguments: dict[str, Any] | None, *, desktop: bool = False
) -> Any:
    """A transient SDK client; only an explicit login may run a consent flow.

    Enter and exit both anyio scopes in this task. A session manager would
    re-read ambient configuration by name and expose unrelated plugin tools.
    """
    # CLI parser construction reads the endpoint table; defer the async stack.
    import asyncio

    from mcp.client.auth import oauth2
    from mcp.client.session import ClientSession
    from mcp.client.streamable_http import (
        create_mcp_http_client,
        streamable_http_client,
    )

    from local_operator.mcp.auth import ensure_mcp_oauth_fresh, server_has_stored_grant
    from local_operator.mcp.config import MCPAuthConfig, MCPHttpServerConfig

    interactive = arguments is None
    endpoint = (await asyncio.to_thread(signed_in_endpoints, base)).get(provider)
    if endpoint is None:
        if not interactive:
            raise RuntimeError("search_oauth_required")
        endpoint = OAUTH_ENDPOINTS[provider]
    url = endpoint.url
    store = await asyncio.to_thread(_store, base)
    cfg = MCPHttpServerConfig(
        url=url, auth=MCPAuthConfig.model_validate({"type": "oauth", "scope": endpoint.scope})
    )
    from local_operator.remote_compute.credential_lease_custody import (
        custody_active_for_key,
    )

    custody_active = custody_active_for_key(f"mcp:{url}", base)
    if custody_active:
        # Single refresher (design §4.6.2, MAJOR 4): while Radient Cloud holds
        # refresh custody, this path must not build the local OAuth provider whose
        # in-flow refresh spends the refresh token. Search calls use the lease
        # service's /bearer; an explicit login is refused until handback.
        if interactive:
            raise RuntimeError("search_oauth_custody_active")
        endpoints = None
    else:
        endpoints = await ensure_mcp_oauth_fresh(
            url, cfg, store, resource_metadata_url=endpoint.resource_metadata_url
        )
        if endpoints is None:
            # Never send a refresh token to a guessed same-origin /token endpoint.
            raise RuntimeError("search_oauth_discovery_failed")
    auth, custody_bearer = _build_search_auth(
        url,
        cfg,
        store,
        base=base,
        interactive=interactive,
        endpoints=endpoints,
        custody_active=custody_active,
    )
    if not custody_bearer:
        # Desktop already has a validated one-time link via AUTHORIZATION_OBSERVER;
        # the terminal fallback must not copy it into a daemon log.
        auth._loopback_flow.notify_authorization = not desktop
    async with AsyncExitStack() as stack:
        # Logger.addFilter deduplicates the stable callable. A per-task flag
        # follows SDK child tasks without racing to remove a shared filter.
        oauth2.logger.addFilter(_allow_sdk_log)
        stack.callback(_SEARCH_OAUTH.reset, _SEARCH_OAUTH.set(True))
        # The SDK's callback normally closes the listener, but cancellation
        # during the browser launch can precede entry into that callback.
        if interactive and not custody_bearer:
            stack.push_async_callback(auth._loopback_flow._stop_server)
        http = await stack.enter_async_context(create_mcp_http_client(auth=auth))
        # The official endpoints answer directly. Do not follow a redirect
        # carrying the user's query or let a lost grant degrade to anonymous
        # execution (notably Keenable). Discovery and DCR have their own URLs.
        http.follow_redirects = False
        if not interactive:

            async def require_bearer(request: Any) -> None:
                if str(request.url) == url and not request.headers.get("authorization"):
                    raise RuntimeError("search_oauth_required")

            http.event_hooks["request"].append(require_bearer)
        async with streamable_http_client(url, http_client=http) as streams:
            async with ClientSession(streams[0], streams[1]) as session:
                await session.initialize()
                if not server_has_stored_grant(url, store):
                    raise RuntimeError("search_oauth_required")
                if interactive:
                    return None
                return await session.call_tool(endpoint.tool, arguments)


async def login(provider: str, base: Path | None, *, desktop: bool = False) -> None:
    import asyncio

    from local_operator.mcp.grants import GRANT_TIMEOUT_MS

    async with asyncio.timeout(GRANT_TIMEOUT_MS / 1000):
        await _exchange(provider, base, None, desktop=desktop)


async def run_operation(op: dict[str, Any], base: Path) -> None:
    import asyncio

    from local_operator.mcp.auth import AUTHORIZATION_OBSERVER
    from local_operator.mcp.desktop import observe_authorization

    token = AUTHORIZATION_OBSERVER.set(observe_authorization(op))
    try:
        if op["action"] == "logout":
            op["credential_removed"] = await asyncio.to_thread(logout, op["name"], base)
            if not op["credential_removed"]:
                op["status"] = "failed"
                return
        else:
            await login(op["name"], base, desktop=True)
        op["status"] = "complete"
    except Exception:
        # Transport exceptions and provider refusal bodies can quote secrets.
        op["status"] = "failed"
    finally:
        op["authorization_url"] = None
        AUTHORIZATION_OBSERVER.reset(token)


def _parse_tavily_mcp_text(text: str) -> dict[str, Any]:
    """Parse the official Tavily MCP's unescaped ``formatResults`` text."""
    answer: list[str] = []
    results: list[dict[str, str]] = []
    current: dict[str, str] = {}
    in_results = False
    phase: str | None = None
    previous_blank = False

    def finish() -> None:
        nonlocal current
        if current.get("url"):
            content = current.get("content")
            if content is not None:
                current["content"] = content.strip()
            results.append(current)
        current = {}

    for raw_line in text.replace("\r\n", "\n").splitlines():
        line = raw_line.strip()
        if not line:
            if phase == "content" and current.get("content"):
                current["content"] += "\n"
            previous_blank = True
            continue
        if line == "Detailed Results:":
            in_results = True
            phase = None
        elif not in_results and line.startswith("Answer:"):
            answer.append(line.removeprefix("Answer:").strip())
            phase = "answer"
        elif not in_results and phase == "answer":
            answer.append(line)
        elif in_results and previous_blank and line.startswith("Title:"):
            # Official records begin with a blank line before Title. Content is
            # unescaped, so Title:/URL: text inside an ordinary snippet must
            # remain content rather than becoming a forged source record.
            finish()
            current["title"] = line.removeprefix("Title:").strip()
            phase = "metadata"
        elif phase == "metadata" and line.startswith("ID:"):
            pass
        elif phase == "metadata" and line.startswith("URL:"):
            current["url"] = line.removeprefix("URL:").strip()
        elif phase == "metadata" and line.startswith("Content:"):
            current["content"] = line.removeprefix("Content:").strip()
            phase = "content"
        elif phase == "content":
            current["content"] = " ".join(part for part in (current.get("content"), line) if part)
        previous_blank = False
    finish()
    if not results:
        raise RuntimeError("Tavily OAuth MCP returned no parseable results")
    return {"answer": " ".join(answer).strip() or None, "results": results}


def _arguments(provider: str, query: str, limit: int) -> dict[str, Any]:
    if provider == "exa":
        return {"query": query, "numResults": limit}
    if provider == "parallel":
        return {"objective": query, "search_queries": [query]}
    args: dict[str, Any] = {"query": query, "max_results": limit}
    if provider == "tavily":
        args["search_depth"] = "basic"
    if provider == "keenable":
        args["output_format"] = "json"
    return args


def _perplexity_sources(text: str, limit: int) -> list[SearchSource]:
    """Perplexity's formatSearchResults uses numbered bold headings, then URL."""
    from local_operator.web_search.providers import _source

    sources = []
    for block in re.split(r"(?m)^\d+\. \*\*", text)[1:]:
        lines = block.splitlines()
        if len(lines) < 2 or not lines[1].strip().startswith("URL:"):
            continue
        snippet = []
        date = None
        for line in lines[2:]:
            if line.strip().startswith("Date:"):
                date = line.strip()[5:].strip()
            elif not line.strip().startswith("Last updated:"):
                snippet.append(line.strip())
        source = _source(
            title=lines[0].removesuffix("**"),
            url=lines[1].strip()[4:],
            snippet=" ".join(snippet),
            published_date=date,
        )
        if source:
            sources.append(source)
            if len(sources) == limit:
                break
    return sources


async def search(
    provider: SearchProviderId, base: Path | None, query: str, limit: int
) -> SearchResponse:
    from local_operator.web_search.models import SearchResponse, SearchUsage
    from local_operator.web_search.providers import (
        parse_exa_mcp_text,
        parse_keenable_mcp_json,
        parse_parallel_mcp_text,
        tavily_response_from_payload,
    )

    result = await _exchange(provider, base, _arguments(provider, query, limit))
    if result.is_error:
        raise RuntimeError("search_oauth_tool_failed")
    text = "\n".join(part.text for part in result.content if part.type == "text")
    structured = result.structured_content
    if isinstance(structured, dict) and isinstance(structured.get("results"), str):
        text = structured["results"]
    elif isinstance(structured, dict) and isinstance(structured.get("results"), list):
        text = json.dumps(structured)
    if provider == "tavily":
        try:
            payload = json.loads(text)
        except json.JSONDecodeError:
            payload = _parse_tavily_mcp_text(text)
        return tavily_response_from_payload(payload, auth_mode="oauth-mcp", limit=limit)
    if provider == "parallel":
        sources = parse_parallel_mcp_text(text, limit)
    elif provider == "keenable":
        sources = parse_keenable_mcp_json(text, limit)
    elif provider == "exa":
        sources = parse_exa_mcp_text(text, limit)
    elif provider == "perplexity":
        sources = _perplexity_sources(text, limit)
    else:
        raise ValueError("unsupported_provider")
    # Perplexity Search is not the keyed Sonar model. No Sonar token or
    # request price can be inferred from the hosted tool's result.
    return SearchResponse(
        provider=provider,
        auth_mode="oauth-mcp",
        sources=sources,
        usage=None if provider == "perplexity" else SearchUsage(),
    )
