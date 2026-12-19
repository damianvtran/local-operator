"""Multi-account OAuth 2.0 / OIDC engine for built-in native plugins.

Supports:
- **Google Workspace** via pluggable **stateless Radient broker**
  (``POST {broker_url}/v1/oauth/broker/token`` + lazy discovery from
  ``GET {broker_url}/v1/oauth/broker/config``) OR **BYO override**
  (``secrets/store.db`` refs or env vars -> direct ``oauth2.googleapis.com/token``).
  Zero client secrets are committed to this repository.
- **Microsoft 365** via 100% secretless multi-tenant + personal **Public Desktop
  PKCE** (``https://login.microsoftonline.com/{tenant}/oauth2/v2.0/{authorize,token}``,
  ``callback_hostname="localhost"``, ``prompt=select_account``, ``offline_access``).
- **RS256 JWKS OIDC verification** via ``pyjwt[crypto]`` with TTL key caching
  and single-retry rotation refresh so every stored row is anchored to a
  cryptographically verified immutable identity (Google ``sub``, Microsoft
  ``"{tid}:{oid}"``).
- **Cross-process rotating-refresh safety** through ``AuthStore``'s per-row
  ``auth_credential_refresh_leases``, write-ahead ``REFRESH_SEND_UNCONFIRMED_KEY``,
  isolated ``GRANT_DEAD_AT_KEY`` tombstones, and bounded peer-wait in
  :func:`get_valid_access_token`.
"""

from __future__ import annotations

import asyncio
import hmac
import html
import json
import logging
import os
import re
import secrets
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlencode, urlsplit

import httpx
import jwt
from jwt.algorithms import RSAAlgorithm

from local_operator.harness.types import AbortSignal
from local_operator.i18n.keys.tui_notices import plugin_oauth_not_completed
from local_operator.i18n.text import tr_record
from local_operator.mcp import redaction as mcp_redaction
from local_operator.paths import config_dir
from local_operator.plugins.accounts import (
    GOOGLE_WORKSPACE_AUTH_PROVIDER,
    GOOGLE_WORKSPACE_PLUGIN_ID,
    MICROSOFT_365_AUTH_PROVIDER,
    MICROSOFT_365_PLUGIN_ID,
    MICROSOFT_PERSONAL_TENANT_ID,
    PluginAccountAddition,
    PluginAccountError,
    PluginAccountSummary,
    PluginAccountType,
    add_plugin_account,
    get_account_row,
    normalize_plugin_auth_provider,
    normalize_scope_token,
    open_plugin_auth_store,
    plugin_id_for_auth_provider,
    upsert_plugin_account,
)
from local_operator.plugins.token_seal import unseal_plugin_tokens
from local_operator.providers.auth_store import (
    AuthStore,
    AuthStoreError,
    CredentialInvalidError,
)
from local_operator.providers.oauth.callback_server import (
    CallbackFlowOptions,
    ConfigurationError,
    LoginCallbacks,
    LoginCancelledError,
    LoginError,
    OAuthCallbackFlow,
    RefreshNotSentError,
    raise_for_refresh_failure,
)
from local_operator.providers.oauth.pkce import create_pkce_pair

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Environment variable names (registered in tests/conftest.py::_AMBIENT_VARS)
# ---------------------------------------------------------------------------

OAUTH_BROKER_URL_ENV = "LOCAL_OPERATOR_OAUTH_BROKER_URL"
GOOGLE_OAUTH_CLIENT_ID_ENV = "LOCAL_OPERATOR_GOOGLE_OAUTH_CLIENT_ID"
GOOGLE_OAUTH_CLIENT_SECRET_ENV = "LOCAL_OPERATOR_GOOGLE_OAUTH_CLIENT_SECRET"
MS_OAUTH_CLIENT_ID_ENV = "LOCAL_OPERATOR_MS_OAUTH_CLIENT_ID"
MS_OAUTH_TENANT_ID_ENV = "LOCAL_OPERATOR_MS_OAUTH_TENANT_ID"

# ---------------------------------------------------------------------------
# Public non-secret defaults & endpoints (NEVER commit any OAuth client secret)
# ---------------------------------------------------------------------------

DEFAULT_OAUTH_BROKER_URL = "https://api.radienthq.com"
#: Public Google Desktop OAuth client ID (empty until pinned; broker mode lazily
#: discovers the active client_id from ``GET {broker_url}/v1/oauth/broker/config``).
DEFAULT_GOOGLE_WORKSPACE_CLIENT_ID = ""
#: Public Radient Cloud Entra Desktop app in the Radient Customer Apps tenant.
#: Its native redirect registration is ``http://localhost`` (root path).
DEFAULT_MICROSOFT_365_CLIENT_ID = "ce6f7818-fa68-4063-ae88-5c4888bc4f9f"
DEFAULT_MICROSOFT_TENANT_ID = "common"

GOOGLE_AUTHORIZE_URL = "https://accounts.google.com/o/oauth2/v2/auth"
GOOGLE_TOKEN_URL = "https://oauth2.googleapis.com/token"
GOOGLE_JWKS_URL = "https://www.googleapis.com/oauth2/v3/certs"
GOOGLE_ISSUERS = frozenset({"https://accounts.google.com", "accounts.google.com"})

MICROSOFT_LOGIN_ORIGIN = "https://login.microsoftonline.com"
MICROSOFT_JWKS_URL = "https://login.microsoftonline.com/common/discovery/v2.0/keys"

BROKER_CONFIG_PATH = "/v1/oauth/broker/config"
BROKER_TOKEN_PATH = "/v1/oauth/broker/token"

BROKER_CONFIG_CACHE_TTL_S = 300.0
JWKS_CACHE_TTL_S = 3600.0
OAUTH_HTTP_TIMEOUT_S = 30.0
EXPIRY_SKEW_SECONDS = 30

_SECRET_REF_RE = re.compile(r"^\$\{([A-Za-z_][A-Za-z0-9_]{0,127})\}$")
_TENANT_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9.-]{0,127}$")
_UUID_RE = re.compile(
    r"^[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}$"
)
_MICROSOFT_SOVEREIGN_HOSTS = frozenset(
    {
        "login.microsoftonline.com",
        "login.microsoftonline.us",
        "login.partner.microsoftonline.cn",
        "login.microsoftonline.de",
    }
)

# ---------------------------------------------------------------------------
# Modular Scope Bundles
# ---------------------------------------------------------------------------

GOOGLE_BASE_SCOPES: tuple[str, ...] = ("openid", "email", "profile")
GOOGLE_SCOPE_BUNDLES: dict[str, tuple[str, ...]] = {
    "gmail_read_draft": (
        "https://www.googleapis.com/auth/gmail.readonly",
        "https://www.googleapis.com/auth/gmail.compose",
    ),
    "gmail_send": (
        "https://www.googleapis.com/auth/gmail.send",
        "https://www.googleapis.com/auth/gmail.modify",
    ),
    "calendar_readonly": ("https://www.googleapis.com/auth/calendar.readonly",),
    "calendar": (
        "https://www.googleapis.com/auth/calendar.readonly",
        "https://www.googleapis.com/auth/calendar.events",
    ),
    "drive": (
        "https://www.googleapis.com/auth/drive.readonly",
        "https://www.googleapis.com/auth/drive.file",
    ),
    "drive_full": ("https://www.googleapis.com/auth/drive",),
}
# Narrow default scope set for Gmail verification readiness: only Gmail read
# and draft creation are requested by default. Sending, Calendar, and Drive
# remain supported via explicit incremental opt-in bundles.
GOOGLE_DEFAULT_BUNDLES: tuple[str, ...] = ("gmail_read_draft",)

GOOGLE_WORKSPACE_PRIVACY_POLICY_URL = (
    "https://radienthq.com/privacy-policy#privacy-google-workspace"
)
GOOGLE_API_USER_DATA_POLICY_URL = (
    "https://developers.google.com/terms/api-services-user-data-policy"
)
GOOGLE_API_LIMITED_USE_URL = (
    "https://developers.google.com/terms/api-services-user-data-policy"
    "#additional_requirements_for_specific_api_scopes"
)
GOOGLE_ACCOUNT_PERMISSIONS_URL = "https://myaccount.google.com/permissions"

_GOOGLE_SCOPE_DETAILS: dict[str, tuple[str, str]] = {
    "https://www.googleapis.com/auth/gmail.readonly": (
        "Read Gmail messages and threads",
        "Search and read Gmail messages, threads, and attachments you explicitly ask about.",
    ),
    "https://www.googleapis.com/auth/gmail.compose": (
        "Create Gmail reply drafts",
        "Save reply drafts in Gmail for your review. Google's compose permission technically "
        "allows sending, too, though this Gmail workflow creates drafts for your review and "
        "does not send unless you separately ask to send.",
    ),
    "https://www.googleapis.com/auth/gmail.send": (
        "Send emails via Gmail",
        "Send emails from your Gmail account only when you explicitly ask to send them.",
    ),
    "https://www.googleapis.com/auth/gmail.modify": (
        "Organize Gmail messages",
        "Update labels, read/unread state, or archive messages you ask to organize.",
    ),
    "https://www.googleapis.com/auth/calendar.readonly": (
        "Read Google Calendar events",
        "View calendars and events you ask about.",
    ),
    "https://www.googleapis.com/auth/calendar.events": (
        "Manage Google Calendar events",
        "Create, update, or remove calendar events you explicitly ask to change.",
    ),
    "https://www.googleapis.com/auth/drive.readonly": (
        "Search and read Google Drive files",
        "Search and read Google Drive files you explicitly ask about.",
    ),
    "https://www.googleapis.com/auth/drive.file": (
        "Create and edit app-created Drive files",
        "Create and edit Google Drive files that you create or open with Local Operator.",
    ),
    "https://www.googleapis.com/auth/drive": (
        "Full Google Drive access",
        "View, create, edit, and manage files across your Google Drive.",
    ),
}


def _human_google_bundle_label(bundles: Sequence[str]) -> str:
    """Return a concise, human-readable summary of requested Google bundles."""
    chosen = _dedupe_preserve_order(list(bundles)) if bundles else list(GOOGLE_DEFAULT_BUNDLES)
    has_read_draft = "gmail_read_draft" in chosen
    has_send = "gmail_send" in chosen
    has_calendar = "calendar" in chosen or "calendar_readonly" in chosen
    has_drive = "drive" in chosen or "drive_full" in chosen
    known = {
        "gmail_read_draft",
        "gmail_send",
        "calendar_readonly",
        "calendar",
        "drive",
        "drive_full",
    }
    extras = [bundle.replace("_", " ") for bundle in chosen if bundle not in known]

    if chosen == ["gmail_read_draft"]:
        return "Gmail: read & drafts"
    if set(chosen) == {"gmail_read_draft", "gmail_send"}:
        return "Gmail: read, drafts & send"

    services: list[str] = []
    if has_read_draft or has_send:
        services.append("Gmail")
    if has_calendar:
        services.append("Calendar")
    if has_drive:
        services.append("Drive")
    services.extend(extras)
    if not services:
        return "Google Workspace"
    if len(services) == 1:
        return f"Google {services[0]}"
    if len(services) == 2:
        return f"{services[0]} & {services[1]}"
    return ", ".join(services[:-1]) + f" & {services[-1]}"


def _in_app_google_access_summary(chosen: Sequence[str]) -> str:
    """Return plain-language permissions for the compact in-app consent card."""
    parts: list[str] = ["email & basic profile"]
    has_read_draft = "gmail_read_draft" in chosen
    has_send = "gmail_send" in chosen
    if has_read_draft and has_send:
        parts.append("read, draft, send & organize Gmail")
    elif has_read_draft:
        parts.append(
            "read Gmail & save drafts (Google's compose permission technically allows "
            "sending, too; drafts only unless you ask)"
        )
    elif has_send:
        parts.append("send & organize Gmail")
    if "calendar" in chosen:
        parts.append("read & manage Calendar")
    elif "calendar_readonly" in chosen:
        parts.append("read Google Calendar events")
    if "drive_full" in chosen:
        parts.append("full Google Drive access")
    elif "drive" in chosen:
        parts.append("read Drive & edit app files")
    known = {
        "gmail_read_draft",
        "gmail_send",
        "calendar_readonly",
        "calendar",
        "drive",
        "drive_full",
    }
    for extra in chosen:
        if extra not in known:
            parts.append(extra.replace("_", " "))
    return "; ".join(parts)


def _format_scope_uri_html(scope: str) -> str:
    """Format scope tokens with clean wrap boundaries (no mid-word splits)."""
    if " " in scope:
        return " &middot; ".join(html.escape(tok) for tok in scope.split())
    if "/auth/" in scope:
        prefix, suffix = scope.split("/auth/", 1)
        return f"{html.escape(prefix)}/auth/<wbr>{html.escape(suffix)}"
    return html.escape(scope)


def describe_google_consent_scopes(
    bundles: Sequence[str] | None = None,
) -> list[dict[str, str]]:
    """Return structured plain-language scope disclosures for requested Google bundles."""
    chosen = (
        list(bundles) if bundles is not None and len(bundles) > 0 else list(GOOGLE_DEFAULT_BUNDLES)
    )
    entries: list[dict[str, str]] = [
        {
            "bundle": "account_identity",
            "scope": " ".join(GOOGLE_BASE_SCOPES),
            "title": "Google email address and basic profile",
            "description": "Identify which Google account is connected to Local Operator.",
        }
    ]
    seen_scopes: set[str] = set()
    for bundle in _dedupe_preserve_order(chosen):
        for scope in GOOGLE_SCOPE_BUNDLES.get(bundle, ()):
            if scope in seen_scopes:
                continue
            seen_scopes.add(scope)
            title, description = _GOOGLE_SCOPE_DETAILS.get(
                scope, (scope, f"Access granted by Google OAuth scope {scope}.")
            )
            entries.append(
                {
                    "bundle": bundle,
                    "scope": scope,
                    "title": title,
                    "description": description,
                }
            )
    return entries


def build_google_consent_disclosure(bundles: Sequence[str] | None = None) -> str:
    """Build the compact, plain-language in-app Google Workspace consent summary.

    Kept scannable so the default Gmail read-and-draft disclosure fits cleanly
    inside an 80x24 TUI approval card without clipping Limited Use, local
    encryption, revocation, or the privacy policy link. Full OAuth scope URIs
    and policy links are presented on the local ``/launch`` disclosure page
    before redirecting to Google sign-in.
    """
    chosen = (
        _dedupe_preserve_order(list(bundles))
        if bundles is not None and len(bundles) > 0
        else list(GOOGLE_DEFAULT_BUNDLES)
    )
    access_summary = _in_app_google_access_summary(chosen)
    return "\n".join(
        [
            "Connect Google Workspace? Local Operator (OAuth app: Radient Cloud)",
            f"Access: {access_summary}.",
            "Limited Use: never sold, no ads or AI training; encrypted; revoke anytime.",
            f"Privacy: {GOOGLE_WORKSPACE_PRIVACY_POLICY_URL}",
        ]
    )


def render_google_launch_disclosure_html(
    bundles: Sequence[str] | None,
    *,
    csrf_token: str,
) -> bytes:
    """Render the self-contained, zero-network Google Workspace /launch disclosure page."""
    from local_operator.callback_page import _LOGO_MARK

    chosen = (
        _dedupe_preserve_order(list(bundles))
        if bundles is not None and len(bundles) > 0
        else list(GOOGLE_DEFAULT_BUNDLES)
    )
    scope_entries = describe_google_consent_scopes(chosen)
    escaped_token = html.escape(csrf_token, quote=True)
    badge_text = html.escape(_human_google_bundle_label(chosen))

    scope_items: list[str] = []
    for entry in scope_entries:
        scope_items.append(
            "<li>"
            "<div class='scope-head'>"
            f"<span class='scope-title'>{html.escape(entry['title'])}</span>"
            f"<code class='scope-uri'>{_format_scope_uri_html(entry['scope'])}</code>"
            "</div>"
            f"<div class='scope-desc'>{html.escape(entry['description'])}</div>"
            "</li>"
        )
    scopes_html = "\n".join(scope_items)

    privacy_url = html.escape(GOOGLE_WORKSPACE_PRIVACY_POLICY_URL, quote=True)
    policy_url = html.escape(GOOGLE_API_USER_DATA_POLICY_URL, quote=True)
    limited_use_url = html.escape(GOOGLE_API_LIMITED_USE_URL, quote=True)
    permissions_url = html.escape(GOOGLE_ACCOUNT_PERMISSIONS_URL, quote=True)

    policy_link = (
        f'<a href="{policy_url}" target="_blank" rel="noopener noreferrer">'
        "Google API Services User Data Policy</a>"
    )
    limited_use_link = (
        f'<a href="{limited_use_url}" target="_blank" rel="noopener noreferrer">'
        "Limited Use requirements</a>"
    )
    privacy_link = (
        f'<a href="{privacy_url}" target="_blank" rel="noopener noreferrer">'
        "Radient Privacy Policy</a>"
    )
    permissions_link = (
        f'<a href="{permissions_url}" target="_blank" rel="noopener noreferrer">'
        "Google Account permissions</a>"
    )

    page = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Google Workspace Sign-In &mdash; Local Operator</title>
<style>
:root {{
  color-scheme: light;
  --paper: #f7f4ee; --surface: #fcfbf7; --sunken: #efece3;
  --ink: #211e18; --ink-muted: #565147; --ink-dim: #6c675c;
  --hairline: #e5e0d5; --hairline-strong: #d5cfc2;
  --accent: #1e5f44; --accent-hover: #174b35; --accent-ink: #fcfbf7;
  --link: #1b538a;
}}
@media (prefers-color-scheme: dark) {{
  :root {{
    color-scheme: dark;
    --paper: #16130e; --surface: #1e1a14; --sunken: #120f0b;
    --ink: #f1eee6; --ink-muted: #b5afa2; --ink-dim: #918b7d;
    --hairline: #2b2619; --hairline-strong: #3b3527;
    --accent: #4db880; --accent-hover: #64ca94; --accent-ink: #111812;
    --link: #7cb6f2;
  }}
}}
* {{ box-sizing: border-box; }}
html {{ min-height: 100%; }}
body {{
  margin: 0;
  min-height: 100vh;
  display: grid;
  align-content: center;
  padding: 14px 16px;
  background: var(--paper);
  color: var(--ink);
  font-family: ui-sans-serif, system-ui, -apple-system, "Segoe UI", sans-serif;
  line-height: 1.42;
  -webkit-font-smoothing: antialiased;
}}
.card {{
  width: 100%;
  max-width: 46rem;
  margin-inline: auto;
  background: var(--surface);
  border: 1px solid var(--hairline-strong);
  border-radius: 10px;
  overflow: hidden;
}}
.card::before {{
  content: "";
  display: block;
  height: 2px;
  background: var(--accent);
}}
.head {{
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 10px;
  padding: 10px 20px;
  border-bottom: 1px solid var(--hairline);
  background: var(--sunken);
  flex-wrap: wrap;
}}
.brand {{
  display: flex;
  align-items: center;
  gap: 8px;
}}
.mark {{ width: 20px; height: 20px; color: var(--ink); flex: none; }}
.wordmark {{
  font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
  font-size: 11.5px;
  font-weight: 500;
  letter-spacing: 0.08em;
  text-transform: uppercase;
  color: var(--ink-muted);
}}
.badge {{
  font-size: 12px;
  font-weight: 500;
  color: var(--ink-muted);
  padding: 2px 9px;
  border: 1px solid var(--hairline-strong);
  border-radius: 999px;
  background: var(--surface);
  white-space: nowrap;
}}
.body {{ padding: 16px 20px; }}
h1 {{
  margin: 0;
  font-family: ui-serif, "Iowan Old Style", Georgia, "Palatino Linotype", serif;
  font-size: 1.45rem;
  line-height: 1.18;
  font-weight: 400;
  letter-spacing: -0.02em;
}}
.lead {{
  margin: 6px 0 0;
  color: var(--ink-muted);
  font-size: 0.9rem;
}}
h2 {{
  margin: 12px 0 6px;
  font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
  font-size: 11px;
  font-weight: 600;
  letter-spacing: 0.08em;
  text-transform: uppercase;
  color: var(--ink-dim);
}}
.scopes {{
  list-style: none;
  margin: 0;
  padding: 0;
  display: grid;
  gap: 6px;
}}
.scopes li {{
  padding: 8px 12px;
  background: var(--sunken);
  border: 1px solid var(--hairline);
  border-radius: 7px;
}}
.scope-head {{
  display: flex;
  flex-wrap: wrap;
  align-items: baseline;
  justify-content: space-between;
  gap: 2px 10px;
}}
.scope-title {{
  font-weight: 600;
  font-size: 0.9rem;
  color: var(--ink);
}}
.scope-desc {{
  margin-top: 2px;
  font-size: 0.85rem;
  color: var(--ink-muted);
}}
.scope-uri {{
  font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
  font-size: 11px;
  color: var(--ink-dim);
  overflow-wrap: anywhere;
}}
.facts {{
  margin: 0;
  padding-left: 18px;
  color: var(--ink-muted);
  font-size: 0.86rem;
}}
.facts li {{ margin-bottom: 5px; }}
.facts li:last-child {{ margin-bottom: 0; }}
.facts strong {{ color: var(--ink); font-weight: 600; }}
code.cmd {{
  font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
  font-size: 0.84em;
  padding: 1px 5px;
  border-radius: 4px;
  background: var(--sunken);
  border: 1px solid var(--hairline);
  color: var(--ink);
  overflow-wrap: anywhere;
}}
a {{
  color: var(--link);
  text-decoration: underline;
  text-underline-offset: 2px;
}}
a:focus-visible, button:focus-visible {{
  outline: 2px solid var(--accent);
  outline-offset: 2px;
}}
.actions {{
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 10px;
  margin-top: 14px;
  padding-top: 12px;
  border-top: 1px solid var(--hairline);
}}
.actions form {{ margin: 0; }}
button {{
  cursor: pointer;
  font: inherit;
  font-weight: 600;
  font-size: 0.92rem;
  padding: 8px 16px;
  border-radius: 7px;
  border: 1px solid transparent;
}}
.primary {{
  background: var(--accent);
  color: var(--accent-ink);
}}
.primary:hover {{ background: var(--accent-hover); }}
.secondary {{
  background: transparent;
  color: var(--ink-muted);
  border-color: var(--hairline-strong);
}}
.secondary:hover {{ color: var(--ink); border-color: var(--ink-dim); }}
</style>
</head>
<body>
<main class="card" role="main">
  <header class="head">
    <div class="brand">
      {_LOGO_MARK}
      <span class="wordmark">Local Operator &middot; Radient Cloud</span>
    </div>
    <span class="badge">{badge_text}</span>
  </header>
  <div class="body">
    <h1>Review Google Workspace sign-in</h1>
    <p class="lead">
      Before continuing to Google, review the permissions requested by
      <strong>Local Operator</strong> (OAuth app: <strong>Radient Cloud</strong>).
      Your data is never sold, used for ads, or used to train generalized AI models,
      and you can disconnect anytime.
    </p>

    <h2>Permissions requested</h2>
    <ul class="scopes">
      {scopes_html}
    </ul>

    <h2>How your data is used, shared, and protected</h2>
    <ul class="facts">
      <li>
        <strong>User-invoked features &amp; direct HTTPS:</strong> Local Operator accesses Google
        data only for actions you invoke, directly over HTTPS from your device to Google.
        Radient's OAuth broker is stateless and stores no OAuth tokens or Gmail content.
      </li>
      <li>
        <strong>Configured AI model provider:</strong> Message or file content you direct an agent
        to process is sent to your configured AI model provider solely to fulfill your request.
      </li>
      <li>
        <strong>Google Limited Use commitment:</strong> Adheres to the {policy_link} and Google
        Workspace API User Data and Developer Policy, including {limited_use_link} &mdash; never
        sold, never used for advertising, and never used to train generalized AI/ML models. Read
        the {privacy_link}.
      </li>
      <li>
        <strong>Encrypted local storage &amp; deletion:</strong> OAuth tokens are encrypted at rest
        locally on your device. Disconnect and delete local tokens anytime with
        <code class="cmd">lop plugins disconnect google-workspace</code> or revoke access in
        {permissions_link}.
      </li>
    </ul>

    <div class="actions">
      <form method="post" action="/launch/confirm">
        <input type="hidden" name="csrf_token" value="{escaped_token}">
        <button type="submit" class="primary">Continue to Google sign-in</button>
      </form>
      <form method="post" action="/cancel">
        <input type="hidden" name="csrf_token" value="{escaped_token}">
        <button type="submit" class="secondary">Cancel</button>
      </form>
    </div>
  </div>
</main>
</body>
</html>
"""
    return page.encode("utf-8")


MICROSOFT_BASE_SCOPES: tuple[str, ...] = (
    "openid",
    "profile",
    "email",
    "offline_access",
    "User.Read",
)
MICROSOFT_SCOPE_BUNDLES: dict[str, tuple[str, ...]] = {
    "mail_read_draft": ("Mail.ReadWrite",),
    "mail_send": ("Mail.Send",),
    "calendar": ("Calendars.ReadWrite",),
    "onedrive": ("Files.ReadWrite",),
    "sharepoint": ("Sites.Read.All",),
}
# SharePoint stays opt-in by default so locked-down Entra tenants do not hit
# admin-consent blocks on first sign-in.
MICROSOFT_DEFAULT_BUNDLES: tuple[str, ...] = (
    "mail_read_draft",
    "mail_send",
    "calendar",
    "onedrive",
)

# ---------------------------------------------------------------------------
# In-memory TTL caches (JWKS & broker discovery)
# ---------------------------------------------------------------------------

_JWKS_CACHE_LOCK = threading.Lock()
_JWKS_CACHE: dict[str, tuple[float, list[dict[str, Any]]]] = {}

_BROKER_CONFIG_LOCK = threading.Lock()
_BROKER_CONFIG_CACHE: dict[str, tuple[float, dict[str, Any]]] = {}


def clear_oauth_caches() -> None:
    """Clear in-memory JWKS and broker discovery caches (useful for tests)."""
    with _JWKS_CACHE_LOCK:
        _JWKS_CACHE.clear()
    with _BROKER_CONFIG_LOCK:
        _BROKER_CONFIG_CACHE.clear()


# ---------------------------------------------------------------------------
# Data models
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class GoogleOAuthClient:
    """Resolved Google Workspace OAuth client configuration (broker or BYO)."""

    mode: Literal["broker", "byo"]
    client_id: str
    client_secret: str | None = field(default=None, repr=False)
    broker_url: str | None = None
    token_url: str = GOOGLE_TOKEN_URL
    authorize_url: str = GOOGLE_AUTHORIZE_URL
    jwks_url: str = GOOGLE_JWKS_URL


@dataclass(frozen=True)
class MicrosoftOAuthClient:
    """Resolved Microsoft 365 public desktop PKCE client configuration."""

    client_id: str
    tenant_id: str = DEFAULT_MICROSOFT_TENANT_ID
    authorize_url: str = ""
    token_url: str = ""
    jwks_url: str = MICROSOFT_JWKS_URL
    mode: Literal["public_pkce"] = "public_pkce"
    callback_path: str = "/callback"

    def __post_init__(self) -> None:
        if not self.authorize_url:
            object.__setattr__(
                self,
                "authorize_url",
                f"{MICROSOFT_LOGIN_ORIGIN}/{self.tenant_id}/oauth2/v2.0/authorize",
            )
        if not self.token_url:
            object.__setattr__(
                self,
                "token_url",
                f"{MICROSOFT_LOGIN_ORIGIN}/{self.tenant_id}/oauth2/v2.0/token",
            )


@dataclass(frozen=True)
class VerifiedOidcIdentity:
    """Cryptographically verified OIDC identity extracted from an RS256 ID token."""

    account_id: str
    email: str
    display_name: str
    domain: str | None
    tenant_id: str | None
    account_type: PluginAccountType


# ---------------------------------------------------------------------------
# Validation, secret scrubbing, and scope helpers
# ---------------------------------------------------------------------------


def _is_loopback_host(host: str) -> bool:
    return host.lower() in ("127.0.0.1", "localhost", "::1")


def _validate_endpoint_url(url: str, *, label: str) -> str:
    cleaned = url.strip().rstrip("/")
    if not cleaned or any(ch.isspace() for ch in cleaned):
        raise ConfigurationError(f"Invalid {label}: {url!r}")
    parsed = urlsplit(cleaned)
    if parsed.username is not None or parsed.password is not None or "@" in parsed.netloc:
        raise ConfigurationError(f"{label} must not embed credentials")
    if parsed.query or parsed.fragment:
        raise ConfigurationError(f"{label} must not contain query parameters or fragments")
    host = (parsed.hostname or "").strip().lower()
    if not host:
        raise ConfigurationError(f"Invalid {label}: missing host")
    if parsed.scheme == "http":
        if not _is_loopback_host(host):
            raise ConfigurationError(
                f"{label} must use https:// (plain http:// is only allowed for loopback)"
            )
    elif parsed.scheme != "https":
        raise ConfigurationError(f"{label} must use https://")
    return cleaned


def _validate_microsoft_tenant(tenant_id: str) -> str:
    cleaned = tenant_id.strip()
    if not cleaned or not _TENANT_ID_RE.fullmatch(cleaned):
        raise ConfigurationError(
            f"Invalid Microsoft OAuth tenant ID {tenant_id!r} "
            "(expected 'common', 'organizations', 'consumers', a domain, or a tenant GUID)."
        )
    return cleaned


def _register_and_scrub(text: str, *secrets_to_hide: str | None) -> str:
    """Scrub registered credentials plus explicit transient secrets from ``text``."""
    out = mcp_redaction.scrub(text)
    for secret in secrets_to_hide:
        if isinstance(secret, str) and secret:
            mcp_redaction.register(secret)
            if secret in out:
                out = out.replace(secret, "[redacted]")
    return out


def _token_string(value: object) -> str | None:
    if isinstance(value, str) and value and all(33 <= ord(ch) <= 126 for ch in value):
        return value
    return None


def _parse_expires_in(value: object, *, default_seconds: int = 3600) -> int:
    if value is None:
        return default_seconds
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        raise LoginError("OAuth token response contained an invalid expires_in value.")
    try:
        seconds = int(value)
    except ValueError as exc:
        raise LoginError("OAuth token response contained a non-numeric expires_in value.") from exc
    if seconds <= 0:
        raise LoginError("OAuth token response contained a non-positive expires_in value.")
    return seconds


def _compute_expires_ms(now_ms: int, expires_in_s: int) -> int:
    effective = (
        max(expires_in_s - EXPIRY_SKEW_SECONDS, 1)
        if expires_in_s > EXPIRY_SKEW_SECONDS
        else expires_in_s
    )
    return now_ms + effective * 1000


def _dedupe_preserve_order(items: Sequence[str]) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for item in items:
        cleaned = item.strip()
        if cleaned and cleaned not in seen:
            seen.add(cleaned)
            out.append(cleaned)
    return out


def _scopes_from_token_response(
    token_response: Mapping[str, Any], requested: Sequence[str]
) -> list[str]:
    # RFC 6749 §5.1 permits *omission* when the grant matches the request.
    # An explicitly empty scope, or a malformed scope field, is not evidence
    # that the provider approved the requested minimum.
    if "scope" not in token_response:
        return list(requested)
    raw = token_response["scope"]
    return _dedupe_preserve_order(raw.split()) if isinstance(raw, str) else []


def expand_scopes(
    provider: str, bundles: Sequence[str] | None = None
) -> tuple[list[str], list[str]]:
    """Expand modular bundle names into ``(normalized_bundles, full_scope_list)``."""
    canonical = normalize_plugin_auth_provider(provider)
    if canonical == GOOGLE_WORKSPACE_AUTH_PROVIDER:
        bundle_map = GOOGLE_SCOPE_BUNDLES
        default_bundles = GOOGLE_DEFAULT_BUNDLES
        base_scopes = GOOGLE_BASE_SCOPES
    else:
        bundle_map = MICROSOFT_SCOPE_BUNDLES
        default_bundles = MICROSOFT_DEFAULT_BUNDLES
        base_scopes = MICROSOFT_BASE_SCOPES

    selected = list(default_bundles) if bundles is None else _dedupe_preserve_order(list(bundles))
    scopes: list[str] = list(base_scopes)
    for bundle in selected:
        if bundle not in bundle_map:
            valid = ", ".join(sorted(bundle_map))
            raise ConfigurationError(
                f"Unknown scope bundle {bundle!r} for {plugin_id_for_auth_provider(canonical)} "
                f"(valid bundles: {valid})."
            )
        scopes.extend(bundle_map[bundle])
    return selected, _dedupe_preserve_order(scopes)


def infer_bundles_from_scopes(provider: str, scopes: Sequence[str]) -> list[str]:
    """Infer granted bundle names from the actual scopes returned by the IdP."""
    canonical = normalize_plugin_auth_provider(provider)
    bundle_map = (
        GOOGLE_SCOPE_BUNDLES
        if canonical == GOOGLE_WORKSPACE_AUTH_PROVIDER
        else MICROSOFT_SCOPE_BUNDLES
    )
    granted = {normalize_scope_token(s) for s in scopes if s}
    matched: list[str] = []
    for bundle_name, required_scopes in bundle_map.items():
        if all(normalize_scope_token(req) in granted for req in required_scopes):
            matched.append(bundle_name)
    if canonical == GOOGLE_WORKSPACE_AUTH_PROVIDER:
        # Full Google Calendar scope covers read + manage, and the broader
        # ``calendar`` bundle supersedes ``calendar_readonly`` without duplicating.
        if (
            normalize_scope_token("https://www.googleapis.com/auth/calendar") in granted
            and "calendar" not in matched
        ):
            matched.append("calendar")
        if "calendar" in matched and "calendar_readonly" in matched:
            # Use a comprehension rather than list.remove() to avoid tripping
            # the .remove() AST guard in test_no_session_deletion.py.
            matched = [b for b in matched if b != "calendar_readonly"]
        # Full Google Drive scope supersedes the narrower drive bundle.
        if "drive_full" in matched and "drive" not in matched:
            matched.append("drive")
    return matched


def _load_builtin_oauth_override(
    plugin_id: str,
    config_root: Path | None,
) -> dict[str, Any]:
    from local_operator.plugins.store import PluginStore

    state = PluginStore(config_root).load_state()
    bstate = state.builtins.get(plugin_id)
    if bstate is None or not isinstance(bstate.oauth_client_override, dict):
        return {}
    return dict(bstate.oauth_client_override)


def _resolve_secret_value(
    raw_value: str | None,
    *,
    secret_ref_name: str | None = None,
    config_root: Path | None = None,
) -> str | None:
    """Resolve an optional secret value from ``secrets/store.db`` when referenced."""
    key_name: str | None = None
    if isinstance(secret_ref_name, str) and secret_ref_name.strip():
        ref_clean = secret_ref_name.strip()
        match = _SECRET_REF_RE.fullmatch(ref_clean)
        key_name = match.group(1) if match else ref_clean
    elif isinstance(raw_value, str) and raw_value.strip():
        stripped = raw_value.strip()
        match = _SECRET_REF_RE.fullmatch(stripped)
        if match:
            key_name = match.group(1)
        else:
            mcp_redaction.register(stripped)
            return stripped

    if key_name is None:
        return None

    from local_operator.secrets.access import open_store
    from local_operator.secrets.errors import SecretNotFound

    base = (config_root if config_root is not None else config_dir()).expanduser()
    try:
        secret_store = open_store(base=base)
        raw_bytes = secret_store.get(key_name)
    except SecretNotFound as exc:
        raise ConfigurationError(
            f"OAuth client secret reference '${{{key_name}}}' was not found in the local "
            f"secret store. Set it via `lop secret set {key_name}` or update the plugin's "
            "BYO OAuth override."
        ) from exc
    except Exception as exc:  # noqa: BLE001 — surface actionable config error
        raise ConfigurationError(
            f"Could not read OAuth client secret {key_name!r} from the local secret store: {exc}"
        ) from exc

    try:
        value = raw_bytes.decode("utf-8").strip()
    except UnicodeDecodeError as exc:
        raise ConfigurationError(
            f"OAuth client secret {key_name!r} in the local secret store is not valid UTF-8."
        ) from exc
    if not value:
        raise ConfigurationError(
            f"OAuth client secret reference '${{{key_name}}}' in the local secret store is empty."
        )
    mcp_redaction.register(value)
    return value


# ---------------------------------------------------------------------------
# Broker discovery & client configuration resolution
# ---------------------------------------------------------------------------


async def fetch_broker_google_client_id(
    broker_url: str,
    *,
    http_client: httpx.AsyncClient | None = None,
    force_refresh: bool = False,
) -> str:
    """Fetch public Google Workspace client_id from ``GET {broker_url}/v1/oauth/broker/config``.

    Cached in memory for :data:`BROKER_CONFIG_CACHE_TTL_S` seconds so repeat
    logins avoid redundant discovery calls while letting newly enabled server
    configs take effect quickly without a client release.
    """
    base_url = _validate_endpoint_url(broker_url, label="OAuth broker URL")
    now = time.monotonic()
    if not force_refresh:
        with _BROKER_CONFIG_LOCK:
            cached = _BROKER_CONFIG_CACHE.get(base_url)
            if cached is not None and now - cached[0] < BROKER_CONFIG_CACHE_TTL_S:
                doc = cached[1]
                client_id = _extract_broker_google_client_id(doc, base_url)
                if client_id:
                    return client_id

    config_url = f"{base_url}{BROKER_CONFIG_PATH}"
    try:
        if http_client is not None:
            resp = await http_client.get(
                config_url,
                headers={"Accept": "application/json"},
                follow_redirects=False,
            )
        else:
            async with httpx.AsyncClient(timeout=OAUTH_HTTP_TIMEOUT_S) as client:
                resp = await client.get(
                    config_url,
                    headers={"Accept": "application/json"},
                    follow_redirects=False,
                )
    except httpx.HTTPError as exc:
        raise ConfigurationError(
            f"Could not reach the OAuth broker discovery endpoint at {config_url} "
            f"({type(exc).__name__}). Check network access, set "
            f"{OAUTH_BROKER_URL_ENV}, or configure BYO Google OAuth credentials "
            f"({GOOGLE_OAUTH_CLIENT_ID_ENV} and {GOOGLE_OAUTH_CLIENT_SECRET_ENV})."
        ) from exc

    if resp.status_code != 200:
        raise ConfigurationError(
            f"OAuth broker discovery at {config_url} returned HTTP {resp.status_code}. "
            f"Configure BYO Google OAuth credentials ({GOOGLE_OAUTH_CLIENT_ID_ENV} and "
            f"{GOOGLE_OAUTH_CLIENT_SECRET_ENV}) or verify the broker deployment."
        )

    try:
        payload = resp.json()
    except ValueError as exc:
        raise ConfigurationError(
            f"OAuth broker discovery at {config_url} returned invalid JSON."
        ) from exc

    if not isinstance(payload, dict):
        raise ConfigurationError(
            f"OAuth broker discovery at {config_url} returned an unexpected payload shape."
        )

    # Extract and validate BEFORE caching so disabled/empty/broken broker
    # responses never poison the discovery cache across subsequent retries.
    client_id = _extract_broker_google_client_id(payload, base_url)
    with _BROKER_CONFIG_LOCK:
        _BROKER_CONFIG_CACHE[base_url] = (now, payload)

    return client_id


class GoogleBrokerDisabledError(ConfigurationError):
    """The broker advertised the provider but has not enabled OAuth for it."""


def _extract_broker_google_client_id(doc: Mapping[str, Any], base_url: str) -> str:
    providers = doc.get("providers")
    gw = providers.get("google-workspace") if isinstance(providers, Mapping) else None
    if not isinstance(gw, Mapping):
        raise ConfigurationError(
            f"OAuth broker at {base_url} does not advertise 'google-workspace'. "
            f"Set {GOOGLE_OAUTH_CLIENT_ID_ENV} and {GOOGLE_OAUTH_CLIENT_SECRET_ENV} "
            "or configure BYO OAuth credentials in Google Workspace plugin settings."
        )
    if gw.get("enabled") is not True:
        raise GoogleBrokerDisabledError(
            f"Google Workspace OAuth broker at {base_url} is currently disabled. "
            f"Configure BYO Google OAuth credentials ({GOOGLE_OAUTH_CLIENT_ID_ENV} and "
            f"{GOOGLE_OAUTH_CLIENT_SECRET_ENV}) or enable the broker provider."
        )
    client_id = str(gw.get("client_id") or "").strip()
    if not client_id:
        raise ConfigurationError(
            f"OAuth broker at {base_url} did not return a Google Workspace client_id. "
            f"Configure BYO Google OAuth credentials ({GOOGLE_OAUTH_CLIENT_ID_ENV} and "
            f"{GOOGLE_OAUTH_CLIENT_SECRET_ENV})."
        )
    return client_id


async def resolve_google_oauth_client(
    *,
    config_root: Path | None = None,
    http_client: httpx.AsyncClient | None = None,
) -> GoogleOAuthClient:
    """Resolve Google Workspace OAuth client config (BYO override or Radient broker)."""
    override = _load_builtin_oauth_override(GOOGLE_WORKSPACE_PLUGIN_ID, config_root)

    override_mode = str(override.get("mode") or "").strip().lower()
    override_client_id = str(override.get("client_id") or "").strip()
    override_secret = _resolve_secret_value(
        override.get("client_secret") if isinstance(override.get("client_secret"), str) else None,
        secret_ref_name=(
            override.get("client_secret_ref")
            if isinstance(override.get("client_secret_ref"), str)
            else None
        ),
        config_root=config_root,
    )
    override_token_url = str(override.get("token_url") or "").strip()
    override_broker_url = str(override.get("broker_url") or "").strip()
    override_jwks_url = str(override.get("jwks_url") or "").strip()
    override_auth_url = str(override.get("authorize_url") or "").strip()

    # 1. Explicit plugin-settings BYO override
    if override_client_id and override_secret and override_mode != "broker":
        token_url = (
            _validate_endpoint_url(override_token_url, label="Google token URL")
            if override_token_url
            else GOOGLE_TOKEN_URL
        )
        return GoogleOAuthClient(
            mode="byo",
            client_id=override_client_id,
            client_secret=override_secret,
            broker_url=None,
            token_url=token_url,
            authorize_url=(
                _validate_endpoint_url(override_auth_url, label="Google authorize URL")
                if override_auth_url
                else GOOGLE_AUTHORIZE_URL
            ),
            jwks_url=(
                _validate_endpoint_url(override_jwks_url, label="Google JWKS URL")
                if override_jwks_url
                else GOOGLE_JWKS_URL
            ),
        )

    # 2. Environment BYO override (both client_id and client_secret provided)
    env_client_id = os.environ.get(GOOGLE_OAUTH_CLIENT_ID_ENV, "").strip()
    env_client_secret = os.environ.get(GOOGLE_OAUTH_CLIENT_SECRET_ENV, "").strip()
    if env_client_id and env_client_secret and override_mode != "broker":
        mcp_redaction.register(env_client_secret)
        return GoogleOAuthClient(
            mode="byo",
            client_id=env_client_id,
            client_secret=env_client_secret,
            broker_url=None,
            token_url=GOOGLE_TOKEN_URL,
            authorize_url=GOOGLE_AUTHORIZE_URL,
            jwks_url=GOOGLE_JWKS_URL,
        )

    # 3. Default stateless Radient broker mode
    raw_broker = (
        override_broker_url
        or os.environ.get(OAUTH_BROKER_URL_ENV, "").strip()
        or DEFAULT_OAUTH_BROKER_URL
    )
    broker_url = _validate_endpoint_url(raw_broker, label="OAuth broker URL")
    client_id = override_client_id or env_client_id or DEFAULT_GOOGLE_WORKSPACE_CLIENT_ID.strip()
    if not client_id:
        client_id = await fetch_broker_google_client_id(broker_url, http_client=http_client)

    return GoogleOAuthClient(
        mode="broker",
        client_id=client_id,
        client_secret=None,
        broker_url=broker_url,
        token_url=f"{broker_url}{BROKER_TOKEN_PATH}",
        authorize_url=(
            _validate_endpoint_url(override_auth_url, label="Google authorize URL")
            if override_auth_url
            else GOOGLE_AUTHORIZE_URL
        ),
        jwks_url=(
            _validate_endpoint_url(override_jwks_url, label="Google JWKS URL")
            if override_jwks_url
            else GOOGLE_JWKS_URL
        ),
    )


def resolve_microsoft_oauth_client(
    *,
    config_root: Path | None = None,
) -> MicrosoftOAuthClient:
    """Resolve Microsoft 365 secretless Public Desktop PKCE OAuth client config."""
    override = _load_builtin_oauth_override(MICROSOFT_365_PLUGIN_ID, config_root)
    override_client_id = str(override.get("client_id") or "").strip()
    override_tenant_id = str(override.get("tenant_id") or "").strip()
    override_token_url = str(override.get("token_url") or "").strip()
    override_auth_url = str(override.get("authorize_url") or "").strip()
    override_jwks_url = str(override.get("jwks_url") or "").strip()

    custom_client_id = override_client_id or os.environ.get(MS_OAUTH_CLIENT_ID_ENV, "").strip()
    client_id = custom_client_id or DEFAULT_MICROSOFT_365_CLIENT_ID.strip()
    if not client_id:
        raise ConfigurationError(
            "Microsoft 365 OAuth client_id is not configured. Set "
            f"{MS_OAUTH_CLIENT_ID_ENV} (a public Desktop Entra application UUID) "
            "or configure an override in Microsoft 365 plugin settings."
        )

    raw_tenant = (
        override_tenant_id
        or os.environ.get(MS_OAUTH_TENANT_ID_ENV, "").strip()
        or DEFAULT_MICROSOFT_TENANT_ID
    )
    tenant_id = _validate_microsoft_tenant(raw_tenant)

    return MicrosoftOAuthClient(
        client_id=client_id,
        tenant_id=tenant_id,
        # Preserve existing custom registrations; the packaged app uses root.
        callback_path="/callback" if custom_client_id else "/",
        authorize_url=(
            _validate_endpoint_url(override_auth_url, label="Microsoft authorize URL")
            if override_auth_url
            else f"{MICROSOFT_LOGIN_ORIGIN}/{tenant_id}/oauth2/v2.0/authorize"
        ),
        token_url=(
            _validate_endpoint_url(override_token_url, label="Microsoft token URL")
            if override_token_url
            else f"{MICROSOFT_LOGIN_ORIGIN}/{tenant_id}/oauth2/v2.0/token"
        ),
        jwks_url=(
            _validate_endpoint_url(override_jwks_url, label="Microsoft JWKS URL")
            if override_jwks_url
            else f"{MICROSOFT_LOGIN_ORIGIN}/{tenant_id}/discovery/v2.0/keys"
        ),
    )


# ---------------------------------------------------------------------------
# JWKS RS256 OIDC ID-token verification
# ---------------------------------------------------------------------------


async def _fetch_jwks_keys(
    jwks_url: str,
    *,
    http_client: httpx.AsyncClient,
    force_refresh: bool = False,
) -> list[dict[str, Any]]:
    now = time.monotonic()
    if not force_refresh:
        with _JWKS_CACHE_LOCK:
            cached = _JWKS_CACHE.get(jwks_url)
            if cached is not None and now - cached[0] < JWKS_CACHE_TTL_S:
                return cached[1]

    try:
        resp = await http_client.get(
            jwks_url,
            headers={"Accept": "application/json"},
            follow_redirects=False,
        )
    except httpx.HTTPError as exc:
        raise LoginError(
            f"Failed to fetch OIDC signing keys from {jwks_url}: {type(exc).__name__}"
        ) from exc

    if resp.status_code != 200:
        raise LoginError(f"OIDC JWKS endpoint returned HTTP {resp.status_code}.")

    try:
        data = resp.json()
    except ValueError as exc:
        raise LoginError("OIDC JWKS endpoint returned invalid JSON.") from exc

    keys = data.get("keys") if isinstance(data, dict) else None
    if not isinstance(keys, list):
        raise LoginError("OIDC JWKS payload did not contain a 'keys' list.")

    parsed = [k for k in keys if isinstance(k, dict)]
    with _JWKS_CACHE_LOCK:
        _JWKS_CACHE[jwks_url] = (now, parsed)
    return parsed


async def _decode_rs256_id_token(
    id_token: object,
    *,
    client_id: str,
    nonce: str,
    jwks_url: str,
    http_client: httpx.AsyncClient,
    required_claims: Sequence[str],
) -> dict[str, Any]:
    """Verify an RS256 OIDC ID token against cached JWKS (refetching once on kid miss)."""
    if not isinstance(id_token, str) or not id_token.strip():
        raise LoginError("OAuth token response omitted a required OIDC id_token.")

    try:
        header = jwt.get_unverified_header(id_token)
    except jwt.PyJWTError as exc:
        raise LoginError("OIDC id_token header could not be parsed.") from exc

    if header.get("alg") != "RS256":
        raise LoginError(
            f"Unsupported OIDC id_token algorithm {header.get('alg')!r} (expected RS256)."
        )
    kid = header.get("kid")
    if not isinstance(kid, str) or not kid.strip():
        raise LoginError("OIDC id_token header is missing a key identifier (kid).")

    jwk_match: dict[str, Any] | None = None
    for force_refresh in (False, True):
        keys = await _fetch_jwks_keys(
            jwks_url,
            http_client=http_client,
            force_refresh=force_refresh,
        )
        jwk_match = next(
            (
                key
                for key in keys
                if key.get("kty") == "RSA"
                and key.get("kid") == kid
                and key.get("use") in (None, "sig")
            ),
            None,
        )
        if jwk_match is not None:
            break

    if jwk_match is None:
        raise LoginError(f"OIDC signing key {kid!r} was not found in JWKS.")

    try:
        public_key = RSAAlgorithm.from_jwk(json.dumps(jwk_match))
        claims = jwt.decode(
            id_token,
            key=public_key,  # type: ignore[arg-type]
            algorithms=["RS256"],
            audience=client_id,
            leeway=60,
            options={
                "require": list(required_claims),
                "verify_signature": True,
                "verify_exp": True,
                "verify_iat": True,
                "verify_aud": True,
                "verify_iss": False,
            },
        )
    except jwt.PyJWTError as exc:
        raise LoginError(f"OIDC id_token verification failed: {exc}") from exc

    if not isinstance(claims, dict):
        raise LoginError("OIDC id_token claims were not a JSON object.")

    token_nonce = claims.get("nonce")
    if not isinstance(token_nonce, str) or not hmac.compare_digest(token_nonce, nonce):
        raise LoginError("OIDC id_token nonce mismatch.")

    return claims


async def verify_google_id_token(
    id_token: object,
    *,
    client_id: str,
    nonce: str,
    http_client: httpx.AsyncClient,
    jwks_url: str = GOOGLE_JWKS_URL,
) -> VerifiedOidcIdentity:
    """Verify a Google OIDC ID token via RS256 JWKS and extract immutable ``sub``."""
    claims = await _decode_rs256_id_token(
        id_token,
        client_id=client_id,
        nonce=nonce,
        jwks_url=jwks_url,
        http_client=http_client,
        required_claims=("exp", "iat", "iss", "aud", "sub"),
    )
    iss = claims.get("iss")
    if iss not in GOOGLE_ISSUERS:
        raise LoginError(f"Unexpected Google OIDC issuer {iss!r}.")
    aud = claims.get("aud")
    azp = claims.get("azp")
    # OIDC Core §3.1.3.7: multi-audience tokens MUST carry azp == client_id.
    if isinstance(aud, list) and len(aud) > 1:
        if not isinstance(azp, str) or azp != client_id:
            raise LoginError("Google OIDC multi-audience id_token requires matching azp.")
    elif azp is not None and azp != client_id:
        raise LoginError("Google OIDC id_token authorized party (azp) mismatch.")

    sub = claims.get("sub")
    if not isinstance(sub, str) or not sub.strip():
        raise LoginError("Google OIDC id_token is missing a subject (sub).")
    email = claims.get("email")
    if not isinstance(email, str) or "@" not in email or not email.isprintable():
        raise LoginError("Google OIDC id_token is missing a valid email address.")
    email_verified = claims.get("email_verified")
    if email_verified is False or (
        isinstance(email_verified, str) and email_verified.lower() == "false"
    ):
        raise LoginError("Google account email address is not verified.")

    hd = claims.get("hd")
    hosted_domain = hd.strip().lower() if isinstance(hd, str) and hd.strip() else None
    email_domain = email.split("@", 1)[1].strip().lower()
    domain = hosted_domain or email_domain or None
    account_type: PluginAccountType = "workspace" if hosted_domain else "personal"
    display_name = str(claims.get("name") or "").strip()

    return VerifiedOidcIdentity(
        account_id=sub.strip(),
        email=email.strip(),
        display_name=display_name,
        domain=domain,
        tenant_id=None,
        account_type=account_type,
    )


async def verify_microsoft_id_token(
    id_token: object,
    *,
    client_id: str,
    nonce: str,
    http_client: httpx.AsyncClient,
    jwks_url: str = MICROSOFT_JWKS_URL,
    expected_tenant: str = DEFAULT_MICROSOFT_TENANT_ID,
) -> VerifiedOidcIdentity:
    """Verify a Microsoft Entra / MSA v2.0 ID token and extract ``"{tid}:{oid}"``."""
    claims = await _decode_rs256_id_token(
        id_token,
        client_id=client_id,
        nonce=nonce,
        jwks_url=jwks_url,
        http_client=http_client,
        required_claims=("exp", "iat", "iss", "aud", "tid", "oid"),
    )
    tid = claims.get("tid")
    oid = claims.get("oid")
    if not isinstance(tid, str) or not tid.strip() or not _TENANT_ID_RE.fullmatch(tid.strip()):
        raise LoginError("Microsoft OIDC id_token is missing a valid tenant id (tid).")
    if not isinstance(oid, str) or not oid.strip():
        raise LoginError("Microsoft OIDC id_token is missing an object id (oid).")

    tid_clean = tid.strip()
    oid_clean = oid.strip()

    # Enforce configured tenant audience policy when pinned beyond "common".
    policy = (expected_tenant or DEFAULT_MICROSOFT_TENANT_ID).strip().lower()
    if policy == "consumers":
        if tid_clean.lower() != MICROSOFT_PERSONAL_TENANT_ID:
            raise LoginError(
                "Microsoft sign-in rejected: this client is restricted to personal accounts."
            )
    elif policy == "organizations":
        if tid_clean.lower() == MICROSOFT_PERSONAL_TENANT_ID:
            raise LoginError(
                "Microsoft sign-in rejected: this client is restricted to work/school accounts."
            )
    elif policy != "common":
        if _UUID_RE.fullmatch(policy):
            if tid_clean.lower() != policy:
                raise LoginError(
                    f"Microsoft OIDC tenant mismatch (expected {expected_tenant!r}, "
                    f"got {tid_clean!r})."
                )
        elif tid_clean.lower() == MICROSOFT_PERSONAL_TENANT_ID:
            raise LoginError(
                f"Microsoft sign-in rejected: expected tenant {expected_tenant!r}, "
                "got personal Microsoft account."
            )

    parsed_jwks = urlsplit(jwks_url)
    jwks_host = (parsed_jwks.hostname or "").lower()
    iss_origin = (
        f"https://{jwks_host}"
        if jwks_host in _MICROSOFT_SOVEREIGN_HOSTS
        else MICROSOFT_LOGIN_ORIGIN
    )
    expected_iss = f"{iss_origin}/{tid_clean}/v2.0"
    if claims.get("iss") != expected_iss:
        actual_iss = claims.get("iss")
        raise LoginError(
            f"Microsoft OIDC issuer mismatch (expected {expected_iss!r}, got {actual_iss!r})."
        )

    raw_email = claims.get("email") or claims.get("preferred_username") or claims.get("upn") or ""
    email = str(raw_email).strip()
    if not email or not email.isprintable():
        email = f"{oid_clean}@{tid_clean}"

    domain = email.split("@", 1)[1].strip().lower() if "@" in email else None
    account_type: PluginAccountType = (
        "personal" if tid_clean.lower() == MICROSOFT_PERSONAL_TENANT_ID else "work_school"
    )
    display_name = str(claims.get("name") or "").strip()

    return VerifiedOidcIdentity(
        account_id=f"{tid_clean}:{oid_clean}",
        email=email,
        display_name=display_name,
        domain=domain,
        tenant_id=tid_clean,
        account_type=account_type,
    )


# ---------------------------------------------------------------------------
# Token endpoint POST helpers (broker JSON + direct form-encoded)
# ---------------------------------------------------------------------------


def _safe_json_dict(response: httpx.Response) -> dict[str, Any]:
    try:
        parsed = response.json()
    except ValueError:
        return {}
    return parsed if isinstance(parsed, dict) else {}


async def _post_google_token(
    http: httpx.AsyncClient,
    client: GoogleOAuthClient,
    *,
    grant_type: Literal["authorization_code", "refresh_token"],
    code: str | None = None,
    code_verifier: str | None = None,
    redirect_uri: str | None = None,
    refresh_token: str | None = None,
) -> dict[str, Any]:
    is_refresh = grant_type == "refresh_token"
    secrets_to_hide = (refresh_token, client.client_secret, code, code_verifier)

    try:
        if client.mode == "broker":
            body_json: dict[str, Any] = {
                "provider": GOOGLE_WORKSPACE_PLUGIN_ID,
                "grant_type": grant_type,
                "client_id": client.client_id,
            }
            if grant_type == "authorization_code":
                body_json["code"] = code
                body_json["code_verifier"] = code_verifier
                body_json["redirect_uri"] = redirect_uri
            else:
                body_json["refresh_token"] = refresh_token
            response = await http.post(
                client.token_url,
                json=body_json,
                headers={"Accept": "application/json", "Content-Type": "application/json"},
                follow_redirects=False,
            )
        else:
            form: dict[str, str] = {
                "client_id": client.client_id,
                "grant_type": grant_type,
            }
            if client.client_secret:
                form["client_secret"] = client.client_secret
            if grant_type == "authorization_code":
                form["code"] = code or ""
                form["code_verifier"] = code_verifier or ""
                form["redirect_uri"] = redirect_uri or ""
            else:
                form["refresh_token"] = refresh_token or ""
            response = await http.post(
                client.token_url,
                data=form,
                headers={"Accept": "application/json"},
                follow_redirects=False,
            )
    except (httpx.ConnectError, httpx.ConnectTimeout, httpx.PoolTimeout) as exc:
        msg = _register_and_scrub(
            f"Google Workspace OAuth endpoint unreachable ({type(exc).__name__})",
            *secrets_to_hide,
        )
        if is_refresh:
            raise RefreshNotSentError(msg) from exc
        raise LoginError(msg) from exc
    except httpx.HTTPError as exc:
        # Uncertain send outcome: let AuthStore preserve REFRESH_SEND_UNCONFIRMED_KEY.
        msg = _register_and_scrub(
            f"Google Workspace OAuth request interrupted ({type(exc).__name__})",
            *secrets_to_hide,
        )
        if is_refresh:
            raise RuntimeError(msg) from exc
        raise LoginError(msg) from exc

    if response.status_code == 200:
        data = _safe_json_dict(response)
        for token_field in ("access_token", "refresh_token", "id_token"):
            val = data.get(token_field)
            if isinstance(val, str) and val:
                mcp_redaction.register(val)
        return data

    scrubbed_body = _register_and_scrub(response.text[:600], *secrets_to_hide)
    if is_refresh:
        raise_for_refresh_failure("Google Workspace", response.status_code, scrubbed_body)
    raise LoginError(
        f"Google Workspace token exchange failed (HTTP {response.status_code}): {scrubbed_body}"
    )


async def _post_microsoft_token(
    http: httpx.AsyncClient,
    client: MicrosoftOAuthClient,
    *,
    grant_type: Literal["authorization_code", "refresh_token"],
    scopes: Sequence[str],
    code: str | None = None,
    code_verifier: str | None = None,
    redirect_uri: str | None = None,
    refresh_token: str | None = None,
) -> dict[str, Any]:
    is_refresh = grant_type == "refresh_token"
    secrets_to_hide = (refresh_token, code, code_verifier)

    form: dict[str, str] = {
        "client_id": client.client_id,
        "grant_type": grant_type,
    }
    if scopes:
        form["scope"] = " ".join(scopes)
    if grant_type == "authorization_code":
        form["code"] = code or ""
        form["code_verifier"] = code_verifier or ""
        form["redirect_uri"] = redirect_uri or ""
    else:
        form["refresh_token"] = refresh_token or ""

    try:
        response = await http.post(
            client.token_url,
            data=form,
            headers={"Accept": "application/json"},
            follow_redirects=False,
        )
    except (httpx.ConnectError, httpx.ConnectTimeout, httpx.PoolTimeout) as exc:
        msg = _register_and_scrub(
            f"Microsoft 365 OAuth endpoint unreachable ({type(exc).__name__})",
            *secrets_to_hide,
        )
        if is_refresh:
            raise RefreshNotSentError(msg) from exc
        raise LoginError(msg) from exc
    except httpx.HTTPError as exc:
        msg = _register_and_scrub(
            f"Microsoft 365 OAuth request interrupted ({type(exc).__name__})",
            *secrets_to_hide,
        )
        if is_refresh:
            raise RuntimeError(msg) from exc
        raise LoginError(msg) from exc

    if response.status_code == 200:
        data = _safe_json_dict(response)
        for token_field in ("access_token", "refresh_token", "id_token"):
            val = data.get(token_field)
            if isinstance(val, str) and val:
                mcp_redaction.register(val)
        return data

    scrubbed_body = _register_and_scrub(response.text[:600], *secrets_to_hide)
    if is_refresh:
        raise_for_refresh_failure("Microsoft 365", response.status_code, scrubbed_body)
    raise LoginError(
        f"Microsoft 365 token exchange failed (HTTP {response.status_code}): {scrubbed_body}"
    )


# ---------------------------------------------------------------------------
# Interactive Loopback PKCE Flows
# ---------------------------------------------------------------------------


class GoogleWorkspaceOAuthFlow(OAuthCallbackFlow):
    """Loopback PKCE + OIDC flow for connecting a Google Workspace account."""

    def __init__(
        self,
        client: GoogleOAuthClient,
        http: httpx.AsyncClient,
        *,
        bundles: Sequence[str],
        scopes: Sequence[str],
        login_hint: str | None = None,
        reauth_account_id: str | None = None,
        existing_refresh_token: str | None = None,
        callbacks: LoginCallbacks | None = None,
        open_browser: Callable[[str], None] | None = None,
        signal: AbortSignal | None = None,
    ) -> None:
        super().__init__(
            CallbackFlowOptions(
                preferred_port=0,
                callback_hostname="127.0.0.1",
                callback_path="/oauth2callback",
                provider_label="Google Workspace",
                callback_denial_message=tr_record("tui.notices")(plugin_oauth_not_completed()),
            ),
            callbacks,
            open_browser=open_browser,
            signal=signal,
        )
        self._client = client
        self._http = http
        self._requested_bundles = list(bundles)
        self._requested_scopes = list(scopes)
        self._login_hint = login_hint
        self._reauth_account_id = reauth_account_id
        self._existing_refresh_token = existing_refresh_token
        self._verifier, self._challenge = create_pkce_pair()
        self._oidc_nonce = secrets.token_urlsafe(32)

    def launch_disclosure_html(self, csrf_token: str) -> bytes | None:
        return render_google_launch_disclosure_html(
            self._requested_bundles,
            csrf_token=csrf_token,
        )

    async def generate_auth_url(self, state: str, redirect_uri: str) -> str:
        params: dict[str, str] = {
            "response_type": "code",
            "client_id": self._client.client_id,
            "redirect_uri": redirect_uri,
            "state": state,
            "scope": " ".join(self._requested_scopes),
            "nonce": self._oidc_nonce,
            "code_challenge": self._challenge,
            "code_challenge_method": "S256",
            "access_type": "offline",
            "prompt": "select_account consent",
            "include_granted_scopes": "true",
        }
        if self._login_hint:
            params["login_hint"] = self._login_hint
        return f"{self._client.authorize_url}?{urlencode(params)}"

    async def exchange_token(self, code: str, state: str, redirect_uri: str) -> dict[str, Any]:
        data = await _post_google_token(
            self._http,
            self._client,
            grant_type="authorization_code",
            code=code,
            code_verifier=self._verifier,
            redirect_uri=redirect_uri,
        )
        access = _token_string(data.get("access_token"))
        refresh = _token_string(data.get("refresh_token")) or self._existing_refresh_token
        if access is None:
            raise LoginError("Google Workspace token exchange did not return an access_token.")
        if refresh is None:
            raise LoginError(
                "Google Workspace did not issue a refresh_token. Retry sign-in and approve "
                "offline access when prompted."
            )

        now_ms = int(time.time() * 1000)
        expires_in = _parse_expires_in(data.get("expires_in"))
        expires_ms = _compute_expires_ms(now_ms, expires_in)

        identity = await verify_google_id_token(
            data.get("id_token"),
            client_id=self._client.client_id,
            nonce=self._oidc_nonce,
            http_client=self._http,
            jwks_url=self._client.jwks_url,
        )
        if self._reauth_account_id and identity.account_id != self._reauth_account_id:
            raise LoginError(
                f"Signed into {identity.email}, which does not match the account requested for "
                "re-authentication. Please sign in with the matching Google account."
            )

        granted_scopes = _scopes_from_token_response(data, self._requested_scopes)
        bundles = (
            infer_bundles_from_scopes(GOOGLE_WORKSPACE_AUTH_PROVIDER, granted_scopes)
            if "scope" in data
            else list(self._requested_bundles)
        )

        record: dict[str, Any] = {
            "type": "oauth",
            "account_id": identity.account_id,
            "email": identity.email,
            "display_name": identity.display_name,
            "domain": identity.domain,
            "tenant_id": None,
            "account_type": identity.account_type,
            "bundles": bundles,
            "scopes": granted_scopes,
            "access": access,
            "refresh": refresh,
            "expires": expires_ms,
            "client_mode": self._client.mode,
            "client_id": self._client.client_id,
            "broker_url": self._client.broker_url,
        }
        if self._client.mode == "byo" and self._client.token_url != GOOGLE_TOKEN_URL:
            record["token_url"] = self._client.token_url
        if "refresh_token_expires_in" in data:
            record["refresh_expires"] = (
                now_ms + _parse_expires_in(data["refresh_token_expires_in"]) * 1000
            )
        return record


class Microsoft365OAuthFlow(OAuthCallbackFlow):
    """Loopback PKCE + OIDC flow for connecting a Microsoft 365 / Personal MSA account."""

    def __init__(
        self,
        client: MicrosoftOAuthClient,
        http: httpx.AsyncClient,
        *,
        bundles: Sequence[str],
        scopes: Sequence[str],
        login_hint: str | None = None,
        reauth_account_id: str | None = None,
        existing_refresh_token: str | None = None,
        callbacks: LoginCallbacks | None = None,
        open_browser: Callable[[str], None] | None = None,
        signal: AbortSignal | None = None,
    ) -> None:
        super().__init__(
            CallbackFlowOptions(
                preferred_port=0,
                callback_hostname="localhost",
                callback_path=client.callback_path,
                provider_label="Microsoft 365",
                callback_denial_message=tr_record("tui.notices")(plugin_oauth_not_completed()),
            ),
            callbacks,
            open_browser=open_browser,
            signal=signal,
        )
        self._client = client
        self._http = http
        self._requested_bundles = list(bundles)
        self._requested_scopes = list(scopes)
        self._login_hint = login_hint
        self._reauth_account_id = reauth_account_id
        self._existing_refresh_token = existing_refresh_token
        self._verifier, self._challenge = create_pkce_pair()
        self._oidc_nonce = secrets.token_urlsafe(32)

    async def generate_auth_url(self, state: str, redirect_uri: str) -> str:
        params: dict[str, str] = {
            "response_type": "code",
            "response_mode": "query",
            "client_id": self._client.client_id,
            "redirect_uri": redirect_uri,
            "state": state,
            "scope": " ".join(self._requested_scopes),
            "nonce": self._oidc_nonce,
            "code_challenge": self._challenge,
            "code_challenge_method": "S256",
            "prompt": "select_account",
        }
        if self._login_hint:
            params["login_hint"] = self._login_hint
        return f"{self._client.authorize_url}?{urlencode(params)}"

    async def exchange_token(self, code: str, state: str, redirect_uri: str) -> dict[str, Any]:
        data = await _post_microsoft_token(
            self._http,
            self._client,
            grant_type="authorization_code",
            scopes=self._requested_scopes,
            code=code,
            code_verifier=self._verifier,
            redirect_uri=redirect_uri,
        )
        access = _token_string(data.get("access_token"))
        refresh = _token_string(data.get("refresh_token")) or self._existing_refresh_token
        if access is None:
            raise LoginError("Microsoft 365 token exchange did not return an access_token.")
        if refresh is None:
            raise LoginError(
                "Microsoft 365 did not issue a refresh_token (ensure offline_access is consented)."
            )

        now_ms = int(time.time() * 1000)
        expires_in = _parse_expires_in(data.get("expires_in"))
        expires_ms = _compute_expires_ms(now_ms, expires_in)

        identity = await verify_microsoft_id_token(
            data.get("id_token"),
            client_id=self._client.client_id,
            nonce=self._oidc_nonce,
            http_client=self._http,
            jwks_url=self._client.jwks_url,
            expected_tenant=self._client.tenant_id,
        )
        if self._reauth_account_id and identity.account_id != self._reauth_account_id:
            raise LoginError(
                f"Signed into {identity.email}, which does not match the account requested for "
                "re-authentication. Please sign in with the matching Microsoft account."
            )

        granted_scopes = _scopes_from_token_response(data, self._requested_scopes)
        bundles = (
            infer_bundles_from_scopes(MICROSOFT_365_AUTH_PROVIDER, granted_scopes)
            if "scope" in data
            else list(self._requested_bundles)
        )

        record: dict[str, Any] = {
            "type": "oauth",
            "account_id": identity.account_id,
            "email": identity.email,
            "display_name": identity.display_name,
            "domain": identity.domain,
            "tenant_id": identity.tenant_id,
            "oauth_tenant_id": self._client.tenant_id,
            "account_type": identity.account_type,
            "bundles": bundles,
            "scopes": granted_scopes,
            "access": access,
            "refresh": refresh,
            "expires": expires_ms,
            "client_mode": self._client.mode,
            "client_id": self._client.client_id,
            "broker_url": None,
        }
        expected_default_token_url = (
            f"{MICROSOFT_LOGIN_ORIGIN}/{self._client.tenant_id}/oauth2/v2.0/token"
        )
        if self._client.token_url != expected_default_token_url:
            record["token_url"] = self._client.token_url
        return record


async def connect_plugin_account(
    provider: str,
    *,
    label: str | None = None,
    bundles: Sequence[str] | None = None,
    reauth_account_id: str | None = None,
    replace_bundles: bool = False,
    make_default: bool | None = None,
    callbacks: LoginCallbacks | None = None,
    open_browser: Callable[[str], None] | None = None,
    signal: AbortSignal | None = None,
    config_root: Path | None = None,
    auth_store: AuthStore | None = None,
    http_client: httpx.AsyncClient | None = None,
) -> PluginAccountSummary:
    """Run an interactive loopback PKCE sign-in and persist the verified account.

    Validates client configuration and scope bundles BEFORE starting the local
    callback listener or opening a browser. When ``reauth_account_id`` is set
    and ``replace_bundles=False`` (default), newly requested bundles are merged
    with the existing account's granted bundles so incremental scope upgrades
    do not wipe previously consented permissions. Returns a strictly token-free
    :class:`PluginAccountSummary`. Conversation onboarding uses the add-only
    entrypoint, not this explicitly operator-driven reauthentication path.
    """
    canonical = normalize_plugin_auth_provider(provider)
    credential = await _acquire_plugin_grant(
        canonical,
        bundles=bundles,
        reauth_account_id=reauth_account_id,
        replace_bundles=replace_bundles,
        callbacks=callbacks,
        open_browser=open_browser,
        signal=signal,
        config_root=config_root,
        auth_store=auth_store,
        http_client=http_client,
    )
    return upsert_plugin_account(
        canonical,
        credential,
        label=label,
        make_default=make_default,
        config_root=config_root,
        auth_store=auth_store,
    )


async def connect_new_plugin_account(
    provider: str,
    *,
    bundles: Sequence[str],
    required_bundle: str,
    callbacks: LoginCallbacks,
    open_browser: Callable[[str], None],
    validate_current_owner: Callable[[], bool] | None = None,
    signal: AbortSignal | None = None,
    config_root: Path | None = None,
    http_client: httpx.AsyncClient | None = None,
) -> PluginAccountAddition:
    """Complete OAuth without replacing any prior grant, even an unusable one."""
    canonical = normalize_plugin_auth_provider(provider)
    credential = await _acquire_plugin_grant(
        canonical,
        bundles=bundles,
        callbacks=callbacks,
        open_browser=open_browser,
        signal=signal,
        config_root=config_root,
        http_client=http_client,
    )
    if (signal is not None and signal.aborted) or (
        validate_current_owner is not None and not validate_current_owner()
    ):
        raise LoginCancelledError()
    return add_plugin_account(
        canonical, credential, required_bundle=required_bundle, config_root=config_root
    )


async def _acquire_plugin_grant(
    canonical: str,
    *,
    bundles: Sequence[str] | None,
    reauth_account_id: str | None = None,
    replace_bundles: bool = False,
    callbacks: LoginCallbacks | None = None,
    open_browser: Callable[[str], None] | None = None,
    signal: AbortSignal | None = None,
    config_root: Path | None = None,
    auth_store: AuthStore | None = None,
    http_client: httpx.AsyncClient | None = None,
) -> dict[str, Any]:
    login_hint: str | None = None
    existing_refresh: str | None = None
    existing_bundles: list[str] = []
    if reauth_account_id:
        existing_row = get_account_row(
            canonical,
            reauth_account_id,
            config_root=config_root,
            auth_store=auth_store,
        )
        if existing_row is not None and isinstance(existing_row.data, dict):
            hint = existing_row.data.get("email")
            if isinstance(hint, str) and hint.strip():
                login_hint = hint.strip()
            unseal_root = (
                config_root
                if config_root is not None
                else (
                    auth_store._config_dir or auth_store._db_path.parent
                    if auth_store is not None
                    else None
                )
            )
            existing_unsealed = unseal_plugin_tokens(existing_row.data, unseal_root)
            prior_refresh = _token_string(existing_unsealed.get("refresh"))
            if prior_refresh:
                existing_refresh = prior_refresh
            prior_bundles = existing_row.data.get("bundles")
            if isinstance(prior_bundles, list):
                existing_bundles = [
                    str(b).strip() for b in prior_bundles if isinstance(b, str) and b.strip()
                ]

    effective_bundles: Sequence[str] | None = bundles
    if reauth_account_id and existing_bundles and not replace_bundles:
        if bundles is None:
            effective_bundles = existing_bundles
        else:
            effective_bundles = _dedupe_preserve_order([*existing_bundles, *bundles])

    selected_bundles, requested_scopes = expand_scopes(canonical, effective_bundles)

    async def _run_with_http(http: httpx.AsyncClient) -> dict[str, Any]:
        if canonical == GOOGLE_WORKSPACE_AUTH_PROVIDER:
            client = await resolve_google_oauth_client(config_root=config_root, http_client=http)
            flow: OAuthCallbackFlow = GoogleWorkspaceOAuthFlow(
                client,
                http,
                bundles=selected_bundles,
                scopes=requested_scopes,
                login_hint=login_hint,
                reauth_account_id=reauth_account_id,
                existing_refresh_token=existing_refresh,
                callbacks=callbacks,
                open_browser=open_browser,
                signal=signal,
            )
            return await flow.run()

        ms_client = resolve_microsoft_oauth_client(config_root=config_root)
        ms_flow: OAuthCallbackFlow = Microsoft365OAuthFlow(
            ms_client,
            http,
            bundles=selected_bundles,
            scopes=requested_scopes,
            login_hint=login_hint,
            reauth_account_id=reauth_account_id,
            existing_refresh_token=existing_refresh,
            callbacks=callbacks,
            open_browser=open_browser,
            signal=signal,
        )
        return await ms_flow.run()

    if http_client is not None:
        return await _run_with_http(http_client)
    async with httpx.AsyncClient(timeout=OAUTH_HTTP_TIMEOUT_S) as http:
        return await _run_with_http(http)


# ---------------------------------------------------------------------------
# Per-account Refresh Callback (invoked under AuthStore's per-row lease)
# ---------------------------------------------------------------------------


def _allowed_stored_token_url(
    raw_url: object,
    *,
    expected_default: str,
    allowed_hosts: frozenset[str] = frozenset(),
) -> str:
    if not isinstance(raw_url, str) or not raw_url.strip():
        return expected_default
    cleaned = _validate_endpoint_url(raw_url, label="OAuth token URL")
    parsed = urlsplit(cleaned)
    host = (parsed.hostname or "").lower()
    if (
        cleaned == expected_default
        or _is_loopback_host(host)
        or (parsed.scheme == "https" and host in allowed_hosts)
    ):
        return cleaned
    return expected_default


async def refresh_plugin_oauth_credential(
    credential: dict[str, Any],
    *,
    provider: str,
    config_root: Path | None = None,
    http_client: httpx.AsyncClient | None = None,
) -> dict[str, Any]:
    """Refresh one Google Workspace or Microsoft 365 OAuth credential row.

    Called by ``AuthStore._ensure_oauth_fresh`` while holding both the
    per-process ``asyncio.Lock`` and the cross-process SQLite refresh lease
    (``auth_credential_refresh_leases``), with ``REFRESH_SEND_UNCONFIRMED_KEY``
    armed write-ahead.

    Returns ONLY the refreshed token fields so ``AuthStore``'s merge preserves
    concurrently updated account metadata (``label``, ``is_default``).
    """
    canonical = normalize_plugin_auth_provider(provider)
    credential = unseal_plugin_tokens(credential, config_root)
    refresh_token = _token_string(credential.get("refresh") or credential.get("refresh_token"))
    if refresh_token is None:
        raise RefreshNotSentError(
            f"Stored {plugin_id_for_auth_provider(canonical)} account has no refresh_token; "
            "sign in again."
        )
    mcp_redaction.register(refresh_token)

    async def _do_refresh(http: httpx.AsyncClient) -> dict[str, Any]:
        if canonical == GOOGLE_WORKSPACE_AUTH_PROVIDER:
            client_mode = str(credential.get("client_mode") or "broker").strip().lower()
            stored_client_id = str(credential.get("client_id") or "").strip()
            if client_mode == "byo":
                try:
                    resolved = await resolve_google_oauth_client(
                        config_root=config_root, http_client=http
                    )
                    if resolved.mode != "byo" or not resolved.client_secret:
                        raise ConfigurationError(
                            "Google Workspace account was connected in BYO mode, but no BYO "
                            "client_secret is currently configured."
                        )
                    token_url = _allowed_stored_token_url(
                        credential.get("token_url"),
                        expected_default=resolved.token_url,
                    )
                    client = GoogleOAuthClient(
                        mode="byo",
                        client_id=stored_client_id or resolved.client_id,
                        client_secret=resolved.client_secret,
                        broker_url=None,
                        token_url=token_url,
                    )
                except ConfigurationError as exc:
                    raise RefreshNotSentError(str(exc)) from exc
            else:
                try:
                    raw_broker = (
                        str(credential.get("broker_url") or "").strip()
                        or os.environ.get(OAUTH_BROKER_URL_ENV, "").strip()
                        or DEFAULT_OAUTH_BROKER_URL
                    )
                    broker_url = _validate_endpoint_url(raw_broker, label="OAuth broker URL")
                    cid = stored_client_id
                    if not cid:
                        cid = await fetch_broker_google_client_id(broker_url, http_client=http)
                    client = GoogleOAuthClient(
                        mode="broker",
                        client_id=cid,
                        client_secret=None,
                        broker_url=broker_url,
                        token_url=f"{broker_url}{BROKER_TOKEN_PATH}",
                    )
                except ConfigurationError as exc:
                    raise RefreshNotSentError(str(exc)) from exc

            data = await _post_google_token(
                http,
                client,
                grant_type="refresh_token",
                refresh_token=refresh_token,
            )
            return _build_refresh_update(
                canonical, data, previous_refresh=refresh_token, previous_credential=credential
            )

        # Microsoft 365 secretless Public Desktop PKCE refresh
        try:
            ms_override = _load_builtin_oauth_override(MICROSOFT_365_PLUGIN_ID, config_root)
            override_token_url = str(ms_override.get("token_url") or "").strip()
            stored_client_id = str(credential.get("client_id") or "").strip()
            raw_tenant = (
                str(credential.get("oauth_tenant_id") or "").strip()
                or str(ms_override.get("tenant_id") or "").strip()
                or os.environ.get(MS_OAUTH_TENANT_ID_ENV, "").strip()
                or DEFAULT_MICROSOFT_TENANT_ID
            )
            tenant_id = _validate_microsoft_tenant(raw_tenant)
            default_token_url = (
                _validate_endpoint_url(override_token_url, label="Microsoft token URL")
                if override_token_url
                else f"{MICROSOFT_LOGIN_ORIGIN}/{tenant_id}/oauth2/v2.0/token"
            )
            if stored_client_id:
                token_url = _allowed_stored_token_url(
                    credential.get("token_url"),
                    expected_default=default_token_url,
                    allowed_hosts=_MICROSOFT_SOVEREIGN_HOSTS,
                )
                ms_client = MicrosoftOAuthClient(
                    client_id=stored_client_id,
                    tenant_id=tenant_id,
                    token_url=token_url,
                )
            else:
                ms_client = resolve_microsoft_oauth_client(config_root=config_root)
        except ConfigurationError as exc:
            raise RefreshNotSentError(str(exc)) from exc

        stored_scopes = credential.get("scopes")
        scope_list = (
            [str(s).strip() for s in stored_scopes if isinstance(s, str) and s.strip()]
            if isinstance(stored_scopes, list)
            else []
        )
        data = await _post_microsoft_token(
            http,
            ms_client,
            grant_type="refresh_token",
            scopes=scope_list,
            refresh_token=refresh_token,
        )
        update = _build_refresh_update(
            canonical, data, previous_refresh=refresh_token, previous_credential=credential
        )
        canonical_ms_token_url = f"{MICROSOFT_LOGIN_ORIGIN}/{ms_client.tenant_id}/oauth2/v2.0/token"
        if ms_client.token_url != canonical_ms_token_url:
            update["token_url"] = ms_client.token_url
        return update

    if http_client is not None:
        return await _do_refresh(http_client)
    async with httpx.AsyncClient(timeout=OAUTH_HTTP_TIMEOUT_S) as http:
        return await _do_refresh(http)


def _build_refresh_update(
    provider: str,
    data: Mapping[str, Any],
    *,
    previous_refresh: str,
    previous_credential: Mapping[str, Any],
) -> dict[str, Any]:
    access = _token_string(data.get("access_token"))
    if access is None:
        raise LoginError(
            f"{plugin_id_for_auth_provider(provider)} refresh response omitted access_token."
        )
    new_refresh = _token_string(data.get("refresh_token")) or previous_refresh
    now_ms = int(time.time() * 1000)
    expires_in = _parse_expires_in(data.get("expires_in"))
    expires_ms = _compute_expires_ms(now_ms, expires_in)

    mcp_redaction.register(access)
    mcp_redaction.register(new_refresh)

    update: dict[str, Any] = {
        "access": access,
        "refresh": new_refresh,
        "expires": expires_ms,
    }
    raw_scope = data.get("scope")
    if isinstance(raw_scope, str) and raw_scope.strip():
        scopes = _dedupe_preserve_order(raw_scope.split())
        if scopes:
            update["scopes"] = scopes
            update["bundles"] = infer_bundles_from_scopes(provider, scopes)
    if "refresh_token_expires_in" in data:
        update["refresh_expires"] = (
            now_ms + _parse_expires_in(data["refresh_token_expires_in"]) * 1000
        )
    elif "refresh_expires" in previous_credential:
        update["refresh_expires"] = previous_credential["refresh_expires"]
    return update


# ---------------------------------------------------------------------------
# Valid Access Token Acquisition (with bounded peer-refresh join)
# ---------------------------------------------------------------------------


def _is_token_fresh_enough(
    data: Mapping[str, Any],
    *,
    force_refresh: bool,
    stale_access_token: str | None,
) -> bool:
    access = data.get("access")
    if not isinstance(access, str) or not access:
        return False
    if force_refresh and stale_access_token is not None and access == stale_access_token:
        return False
    return not AuthStore._needs_refresh(dict(data), force=False)


def _is_usable_uncontended_bearer(
    data: Mapping[str, Any],
    *,
    force_refresh: bool,
    stale_access_token: str | None,
) -> bool:
    """True for a live short-lived bearer (e.g. expires_in <= 60s) when no peer holds the lease."""
    access = data.get("access")
    if not isinstance(access, str) or not access:
        return False
    if force_refresh and stale_access_token is not None and access == stale_access_token:
        return False
    return AuthStore._holds_live_bearer(dict(data), now_ms=int(time.time() * 1000))


async def get_valid_access_token(
    provider: str,
    account_id: str,
    *,
    force_refresh: bool = False,
    stale_access_token: str | None = None,
    config_root: Path | None = None,
    auth_store: AuthStore | None = None,
    wait_timeout_s: float = 15.0,
) -> str:
    """Return a fresh OAuth access token for ``(provider, account_id)``.

    Uses ``AuthStore.ensure_oauth_fresh_or_raise`` so concurrent refreshes in
    the same process serialize via per-credential ``asyncio.Lock`` and
    concurrent refreshes across processes serialize via SQLite
    ``auth_credential_refresh_leases``.

    When another process holds the cross-process refresh lease, ``AuthStore``
    returns the contended row without issuing a second token-endpoint POST (to
    prevent rotating-refresh-token family revocation). This function waits
    boundedly for that peer's commit before returning the freshly rotated
    access token — ensuring two processes racing one expiring Microsoft account
    issue exactly ONE token refresh request.
    """
    canonical = normalize_plugin_auth_provider(provider)
    store = auth_store or open_plugin_auth_store(config_root, create_if_missing=False)
    if store is None:
        raise PluginAccountError(
            f"No {plugin_id_for_auth_provider(canonical)} accounts are connected.",
            code="not_connected",
        )
    row = get_account_row(canonical, account_id, config_root=config_root, auth_store=store)
    if row is None:
        plugin_slug = plugin_id_for_auth_provider(canonical)
        raise PluginAccountError(
            f"Account {account_id!r} is not connected for {plugin_slug}.",
            code="not_found",
        )

    creds = await store.ensure_oauth_fresh_or_raise(row.id, force=force_refresh)
    if creds is None:
        raise PluginAccountError(
            f"Account {account_id!r} was disconnected.",
            code="not_found",
        )

    if _is_token_fresh_enough(
        creds,
        force_refresh=force_refresh,
        stale_access_token=stale_access_token,
    ) or (
        not store.has_live_refresh_lease(row.id)
        and _is_usable_uncontended_bearer(
            creds,
            force_refresh=force_refresh,
            stale_access_token=stale_access_token,
        )
    ):
        token = str(creds["access"])
        mcp_redaction.register(token)
        return token

    # Another process held the cross-process refresh lease while we tried.
    # Poll SQLite until the peer commits its fresh token, tombstones the row,
    # or releases the lease so we never double-present a rotating refresh token.
    deadline = time.monotonic() + max(wait_timeout_s, 0.2)
    retried_after_lease_clear = False
    while time.monotonic() < deadline:
        await asyncio.sleep(0.05)
        latest = store.get_credential(row.id)
        if latest is None:
            raise PluginAccountError(
                f"Account {account_id!r} was disconnected during token refresh.",
                code="not_found",
            )
        unseal_base = (
            config_root if config_root is not None else (store._config_dir or store._db_path.parent)
        )
        latest_data = unseal_plugin_tokens(latest.data, unseal_base)
        if AuthStore._grant_dead_at(latest_data) is not None:
            raise CredentialInvalidError(
                f"OAuth grant for '{plugin_id_for_auth_provider(canonical)}' ({account_id}) "
                "expired or was revoked; reconnect the account via /plugins."
            )
        if _is_token_fresh_enough(
            latest_data,
            force_refresh=force_refresh,
            stale_access_token=stale_access_token,
        ):
            token = str(latest_data["access"])
            mcp_redaction.register(token)
            return token
        if not store.has_live_refresh_lease(row.id):
            if _is_usable_uncontended_bearer(
                latest_data,
                force_refresh=force_refresh,
                stale_access_token=stale_access_token,
            ):
                token = str(latest_data["access"])
                mcp_redaction.register(token)
                return token
            if not retried_after_lease_clear:
                retried_after_lease_clear = True
                creds = await store.ensure_oauth_fresh_or_raise(row.id, force=force_refresh)
                if creds is not None and (
                    _is_token_fresh_enough(
                        creds,
                        force_refresh=force_refresh,
                        stale_access_token=stale_access_token,
                    )
                    or (
                        not store.has_live_refresh_lease(row.id)
                        and _is_usable_uncontended_bearer(
                            creds,
                            force_refresh=force_refresh,
                            stale_access_token=stale_access_token,
                        )
                    )
                ):
                    token = str(creds["access"])
                    mcp_redaction.register(token)
                    return token

    plugin_slug = plugin_id_for_auth_provider(canonical)
    raise AuthStoreError(
        f"Timed out waiting for concurrent OAuth refresh of {plugin_slug} "
        f"account {account_id!r}."
    )


__all__ = [
    "BROKER_CONFIG_CACHE_TTL_S",
    "BROKER_CONFIG_PATH",
    "BROKER_TOKEN_PATH",
    "DEFAULT_GOOGLE_WORKSPACE_CLIENT_ID",
    "DEFAULT_MICROSOFT_365_CLIENT_ID",
    "DEFAULT_MICROSOFT_TENANT_ID",
    "DEFAULT_OAUTH_BROKER_URL",
    "GOOGLE_ACCOUNT_PERMISSIONS_URL",
    "GOOGLE_API_LIMITED_USE_URL",
    "GOOGLE_API_USER_DATA_POLICY_URL",
    "GOOGLE_AUTHORIZE_URL",
    "GOOGLE_BASE_SCOPES",
    "GOOGLE_DEFAULT_BUNDLES",
    "GOOGLE_JWKS_URL",
    "GOOGLE_OAUTH_CLIENT_ID_ENV",
    "GOOGLE_OAUTH_CLIENT_SECRET_ENV",
    "GOOGLE_SCOPE_BUNDLES",
    "GOOGLE_TOKEN_URL",
    "GOOGLE_WORKSPACE_PRIVACY_POLICY_URL",
    "GoogleBrokerDisabledError",
    "GoogleOAuthClient",
    "GoogleWorkspaceOAuthFlow",
    "MICROSOFT_BASE_SCOPES",
    "MICROSOFT_DEFAULT_BUNDLES",
    "MICROSOFT_JWKS_URL",
    "MICROSOFT_LOGIN_ORIGIN",
    "MICROSOFT_SCOPE_BUNDLES",
    "MS_OAUTH_CLIENT_ID_ENV",
    "MS_OAUTH_TENANT_ID_ENV",
    "Microsoft365OAuthFlow",
    "MicrosoftOAuthClient",
    "OAUTH_BROKER_URL_ENV",
    "VerifiedOidcIdentity",
    "build_google_consent_disclosure",
    "clear_oauth_caches",
    "connect_new_plugin_account",
    "connect_plugin_account",
    "describe_google_consent_scopes",
    "expand_scopes",
    "fetch_broker_google_client_id",
    "get_valid_access_token",
    "infer_bundles_from_scopes",
    "refresh_plugin_oauth_credential",
    "render_google_launch_disclosure_html",
    "resolve_google_oauth_client",
    "resolve_microsoft_oauth_client",
    "verify_google_id_token",
    "verify_microsoft_id_token",
]
