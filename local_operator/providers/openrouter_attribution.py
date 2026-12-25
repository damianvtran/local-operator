"""Shared OpenRouter app attribution headers and host detection (stdlib-only).

WHY THIS EXISTS
===============

OpenRouter credits app rankings — ``openrouter.ai/rankings`` Top Apps, per-model
``#apps`` tabs, and the ``openrouter.ai/apps/category/...`` marketplace —
exclusively from ``HTTP-Referer`` plus the optional title and category headers
present on each HTTP request. Tokens sent to ``openrouter.ai`` without
``HTTP-Referer`` fall into "Rest of OpenRouter" and never credit Local Operator's
public app page (``https://openrouter.ai/apps?url=https://local-operator.com``).

It also has to live somewhere tiny. Chat inference, native web search (Responses),
image generation, guardrail decision calls, model-list validation, and embeddings
all hit OpenRouter from different subsystems; putting the constants here (with
zero ``local_operator`` imports) gives every one of them ONE source of truth
without importing the multi-thousand-line ``providers/clients.py`` module.

Scope and safety:
- Only OpenRouter hosts receive ``X-OpenRouter-*`` headers. Radient fronts
  OpenRouter but is intentionally attributed to Radient, and other gateways
  (Moonshot/Kimi, OpenAI, etc.) must never see provider-specific OpenRouter
  headers — hence ``is_openrouter_url`` matches the parsed hostname exactly.
- ``X-OpenRouter-Categories`` carries at most 2 categories per request. OpenRouter
  merges categories server-side (up to 10 across an app), and apps with multiple
  callers stop taking header-based title/category updates once another account
  calls them — so every caller sends the same canonical pair rather than
  drifting per surface.
- ``X-OpenRouter-App-Visibility`` is deliberately NOT sent: OpenRouter's default
  (public) visibility is what we want.
"""

from urllib.parse import urlsplit

OPENROUTER_REFERER = "https://local-operator.com"
OPENROUTER_APP_TITLE = "Local Operator"
OPENROUTER_CATEGORIES = "cli-agent,personal-agent"

__all__ = [
    "OPENROUTER_APP_TITLE",
    "OPENROUTER_CATEGORIES",
    "OPENROUTER_REFERER",
    "is_openrouter_url",
    "openrouter_attribution_headers",
]


def openrouter_attribution_headers() -> dict[str, str]:
    """Return a fresh dict of Local Operator's canonical OpenRouter headers.

    ``X-OpenRouter-Title`` is the preferred modern title header and ``X-Title``
    its backward-compatible alias; both are sent alongside ``HTTP-Referer``
    (the primary ranking key) and the two marketplace category tags.
    """
    return {
        "HTTP-Referer": OPENROUTER_REFERER,
        "X-OpenRouter-Title": OPENROUTER_APP_TITLE,
        "X-Title": OPENROUTER_APP_TITLE,
        "X-OpenRouter-Categories": OPENROUTER_CATEGORIES,
    }


def is_openrouter_url(url: str | None) -> bool:
    """Whether ``url`` is an ``http``/``https`` URL on ``openrouter.ai`` or a subdomain.

    Matches the parsed hostname (``urlsplit`` lowercases it), never a substring:
    lookalikes such as ``openrouter.ai.evil.example``, ``myopenrouter.ai``, userinfo
    tricks (``https://openrouter.ai@evil.example``), schemeless strings, non-HTTP
    schemes, and malformed URLs all return ``False`` rather than raising.
    """
    if not isinstance(url, str) or not url:
        return False
    try:
        parts = urlsplit(url)
        if parts.scheme not in ("http", "https"):
            return False
        hostname = parts.hostname
        # urlsplit parses ports lazily: touching `.port` rejects `:badport` and
        # out-of-range ports here instead of accepting a URL httpx cannot dial.
        parts.port
    except ValueError:
        # Invalid IPv6 brackets, NFKC-confusing netlocs, or bad ports.
        return False
    if not hostname:
        return False
    # Strip a single DNS root dot (FQDN form ``openrouter.ai.`` is the same host),
    # then require a non-empty label boundary so ``.openrouter.ai`` cannot match.
    host = hostname.lower().rstrip(".")
    if not host:
        return False
    return host == "openrouter.ai" or (
        host.endswith(".openrouter.ai") and len(host) > len(".openrouter.ai")
    )
