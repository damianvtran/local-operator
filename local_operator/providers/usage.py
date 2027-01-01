"""Provider usage-quota fetchers, normalized to one ``UsageReport`` shape.

A compact per-provider usage layer with a single normalized output shape.
The design is deliberately small because local-operator is mostly a
per-token billing product: most providers here are pay-per-token API keys
with **no** public balance endpoint, so live quota exists only where the
vendor actually publishes one.

What local-operator DOES fetch, grouped by the credential it needs:

- With the plain API key the registry already stores:

  - ``openrouter`` — `GET /api/v1/key` → USD credit usage/limit plus
    free-tier state. The one every local-operator user has.
  - ``kimi`` — Moonshot `GET /v1/users/me/balance`, on whichever host the
    provider is CONFIGURED for, so the key that reaches the chat API is the
    key that reaches the balance. The region also fixes the currency.
  - ``deepseek`` — `GET /user/balance` → one balance per currency, each with
    the vendor's granted/topped-up split and its ``is_available`` serving flag.
    DeepSeek publishes **no** usage or spend endpoint — `/user/balance` is the
    only account route in their API docs — so there is no window to report and
    none is invented here. What these sessions cost locally is
    `/analytics`' question, answered from recorded token counts.

- With an OAuth access token, when the user logged in via OAuth:
  ``anthropic`` (`/api/oauth/usage`), ``openai``/``openai-device`` (ChatGPT
  backend `/wham/usage`), ``kimi`` (`/coding/v1/usages`), ``xai``/
  ``xai-oauth`` (billing), ``radient`` (authenticated tenant credit balance).

``meta-muse`` (Muse Code) has no verified read-only quota endpoint. Its login
already stores a passive allowance receipt; the usage route reads that receipt
without spending an inference request. Stream receipts are request provenance,
not stored account snapshots. A signed-in
account with no receipt still reports a provider row, but no invented numbers.

``kimi`` is the only provider with both, and its two routes are different
endpoints on different hosts rather than two ways of authenticating one.

Providers with no vendor quota endpoint (like ``google`` AI Studio, Vertex,
Bedrock, Mistral) report their local metered API-key spend and run rate from
lop's own ``analytics.db`` call ledger instead (``api_key_spend`` module), so
only providers with neither a native quota route nor metered ledger spend are
absent from usage.

``alibaba-token-plan`` has TWO routes for one provider, which is a different
case from Kimi's two credential kinds. The BSS gateway answers with the OAuth
management token for accounts the official CLI can see; a personal Token Plan
subscription is invisible there (empty seat summary, zero instances) and is
read from the console gateway with a browser session cookie, stored in its own
``qwencloud-console`` namespace. The console route runs first and falls
through to BSS on None, so a teams account keeps its monthly window.

**Vendors report utilization, not spend.** Every subscription endpoint here
quotes a PERCENTAGE — ``utilization`` (Anthropic), ``used_percent``
(OpenAI/Codex), ``creditUsagePercent`` (xAI) — nested inside a per-window
object, and the numeric ones (Kimi) quote strings. Four of the five fetchers
were originally written against invented ``{"used": N, "limit": N}`` shapes that
no vendor sends, which parsed to nothing and returned ``None``: a live 200 with
full data rendered "no usage data", indistinguishable from having no endpoint at
all. The parsers below are pinned to captured live payloads for that reason, and
their tests carry the real bodies rather than hand-written ones.

Every fetcher returns the SAME ``UsageReport`` (or ``None`` when the
provider/credential cannot report) so the TUI renders one shape and is
never coupled to a provider's response schema. A missing endpoint is not an
error — it is a ``None`` report that the caller leaves off the table.

Anything that hits the network uses a caller-provided ``httpx.AsyncClient``
so the TUI can share one connection pool and cancel fetches cleanly; no
code path here owns a client.
"""

from __future__ import annotations

import asyncio
import json
import logging
import math
import re
import time
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Literal, TypeGuard
from urllib.parse import urlsplit

import httpx

from local_operator.clients.radient_attribution import radient_client_headers
from local_operator.providers.billing_mode import POSTPAID, unlimited_mode
from local_operator.providers.quota_runout import QuotaRunoutEstimate
from local_operator.providers.registry import (
    credential_provider_id,
    get_provider_definition,
)
from local_operator.providers.spend_run_rate import (
    SpendRunRate,
    balance_drawdown_run_rate,
    openrouter_run_rate,
    radient_series_run_rate,
    radient_spend_summary,
)

logger = logging.getLogger(__name__)

#: Human labels for the unit a usage amount is measured in. The renderer reads
#: this rather than interpolating the raw key, so an amount prints ``519.86 USD``
#: and ``30%`` instead of ``519.86 usd`` and ``30 percent``.
#:
#: This is the RENDERER's vocabulary, not the vendor's: a currency with no entry
#: here (a CNY balance) is reported ``unknown`` with the currency in the limit's
#: label, which prints a bare number rather than one mislabelled as dollars.
UNIT_LABELS = {
    "usd": "USD",
    "percent": "%",
    "tokens": "tokens",
    "requests": "req",
    "credits": "credits",
    "unknown": "",
}

#: OpenRouter's key endpoint doubles as the credit statement. Returns 200 with
#: ``data`` for a valid key, 401 for an invalid one.
#:
#: The DOCUMENTED path, deliberately. `/api/v1/auth/key` still answers with an
#: identical body but is no longer in the docs, so it is an undocumented alias —
#: the kind of thing that keeps working right up until it does not, in a fetcher
#: whose failure mode is a silently empty table.
OPENROUTER_KEY_URL = "https://openrouter.ai/api/v1/key"

#: Account-wide purchased credits and lifetime usage, plus active grant totals.
#: Like `OPENROUTER_KEY_URL`, pinned to the official OpenRouter host — NEVER
#: derived from `OPENROUTER_API_BASE`, so an OAuth-minted OpenRouter bearer is
#: never disclosed to a third-party gateway override. Organization-managed or
#: non-admin keys can receive 403 here ("Only management keys can perform this
#: operation" / org-admin requirement); callers must degrade to key-scoped
#: spend rather than treating that as $0 balance.
OPENROUTER_CREDITS_URL = "https://openrouter.ai/api/v1/credits"

#: Anthropic OAuth usage (subscription plan). OAuth-only; server unreachable
#: with a raw API key.
ANTHROPIC_USAGE_URL = "https://api.anthropic.com/api/oauth/usage"

#: OpenAI ChatGPT backend usage windows (OAuth device-code / ChatGPT Plus).
OPENAI_WHAM_USAGE_URL = "https://chatgpt.com/backend-api/wham/usage"

#: Spend one ChatGPT/Codex usage-reset credit (OAuth).
#:
#: The ``credits`` balance the usage payload also carries is a DIFFERENT
#: product: that one is payable balance, spent by inference. A reset credit is
#: a one-shot event that clears a rate-limit window, and only this route spends
#: it.
#:
#: Contract taken from the reference implementation shipping in ChatGPT.app --
#: codex-rs ``backend-client/src/client/rate_limit_resets.rs``, codex-cli
#: 0.163.0-alpha.10.2 -- and verified live, not assumed: the SAME
#: bearer/account headers as the usage GET, a JSON body carrying only an opaque
#: idempotency id (the server picks which credit to spend), and a 200 answering
#: ``{"code": ..., "windows_reset": N}`` where ``code`` is ``reset`` /
#: ``nothing_to_reset`` / ``no_credit`` / ``already_redeemed``. Replaying one
#: ``redeem_request_id`` is the documented-safe retry because the server answers
#: ``already_redeemed`` rather than spending a second credit.
OPENAI_WHAM_RESET_CONSUME_URL = (
    "https://chatgpt.com/backend-api/wham/rate-limit-reset-credits/consume"
)

#: Kimi coding-plan usage (OAuth).
#:
#: The .com API host is deliberately NOT split alongside the OAuth hosts: the
#: login host does not determine where the coding plan is served. Measured
#: 2026-10-24 with a stored overseas grant (JWT region=overseas, issuer not
#: proven): /coding/v1/usages on api.kimi.com AND api.kimi.ai both answered 200
#: with the same quota window. See providers/registry.py ``oauth_base_url``.
KIMI_USAGE_URL = "https://api.kimi.com/coding/v1/usages"

#: Moonshot/Kimi account balance, reachable with the PLAIN API key the registry
#: already stores. Appended to the provider's own ``base_url`` rather than
#: hardcoded: Moonshot runs TWO platforms — mainland ``api.moonshot.cn`` and
#: international ``api.moonshot.ai`` — with separate accounts and separate keys.
#: The registry configures ``kimi`` for ``https://api.moonshot.cn/v1``, so a
#: hardcoded ``.ai`` host 401s on the only key a user can hold, the fetch returns
#: None and the table is empty forever — the exact failure this fetcher exists to
#: fix.
MOONSHOT_BALANCE_PATH = "/users/me/balance"

#: Used only if the registry ever loses its ``kimi`` definition; the mainland host
#: is what the registry, the validation descriptor and the model registry all use.
MOONSHOT_DEFAULT_BASE_URL = "https://api.moonshot.cn/v1"

#: DeepSeek account balance — plain Bearer with the key already in the registry.
DEEPSEEK_BALANCE_URL = "https://api.deepseek.com/user/balance"

# The first-party account endpoint resolves the token's tenant. A model proxy
# or an unverified JWT claim must never select a different billing account.
RADIENT_API_URL = "https://api.radienthq.com/v1"

#: xAI Grok subscription usage (OAuth).
XAI_BILLING_URL = "https://cli-chat-proxy.grok.com/v1/billing"

#: QwenCloud Token Plan consumption through the first-party management
#: gateway — the same flat BSS surface the official ``qwencloud-cli`` posts
#: to. The management token comes from the device-flow login
#: (``/login alibaba-token-plan-oauth``); the ``sk-sp-…`` inference key
#: cannot read quota. Verified against production: HTTP 200 with
#: ``code == "200"`` on success and ``ConsoleNeedLogin`` for a dead token.
QWENCLOUD_BSS_URL = "https://cli.qwencloud.com/data/v2/api.json"
QWENCLOUD_BSS_PRODUCT = "BssOpenAPI-V3"
QWENCLOUD_REGION = "ap-southeast-1"
#: Token Plan commodity codes on the international product (qwencloud-cli
#: ``site.ts``): personal = 7-day credit window, teams = monthly seat
#: credits, addon = Credit Packs outside every window. QwenCloud documents
#: NO 5-hour Token Plan window, so none is synthesized.
QWENCLOUD_TOKEN_PLAN_COMMODITIES = {
    "teams": "sfm_tokenplanteams_dp_intl",
    "personal": "sfm_tokenplanpersonal_dp_intl",
    "addon": "sfm_tokenplanteamsaddon_dp_intl",
}

#: The QwenCloud *console* data gateway. A different host, product and
#: authentication from the BSS gateway above: BSS takes a Bearer management
#: token, this one takes a browser console session cookie and nothing else.
#: Verified by bisection against a live account (2026-09-11): the single
#: cookie ``login_qwencloud_ticket`` is sufficient, and ``sec_token`` is
#: echoed but never validated (a wrong value and an empty one both returned
#: live data). The Bearer management token CANNOT reach this host — it
#: answers ``BailianGateway.Login.NotLogined``.
QWENCLOUD_CONSOLE_URL = "https://cs-data.qwencloud.com/data/api.json"
QWENCLOUD_CONSOLE_PRODUCT = "sfm_bailian"
QWENCLOUD_CONSOLE_ACTION = "IntlBroadScopeAspnGateway"
QWENCLOUD_CONSOLE_API = "zeldaHttp.apikeyMgr./tokenplan/personal/api/v2/usage"
QWENCLOUD_CONSOLE_ORIGIN = "https://home.qwencloud.com"
QWENCLOUD_CONSOLE_REFERER = "https://home.qwencloud.com/analytics/token-plan/individual"

#: The fetcher a provider id routes to. Naming the kinds keeps the dispatch
#: table and the if-chain in :func:`fetch_usage` in lockstep.
FetcherKind = Literal[
    "openrouter",
    "anthropic-oauth",
    "openai-oauth",
    "kimi-oauth",
    "moonshot-balance",
    "deepseek-balance",
    "xai-oauth",
    "qwencloud-token-plan",
    "qwencloud-console-usage",
    "zai-quota",
    "radient-balance",
    "radient-spend",
    "meta-muse-observation",
    "google-ai-ultra-observation",
    "metered-api-spend",
]

#: Provider id (canonical) -> ``(oauth_fetcher, api_key_fetcher)``.
#:
#: A PAIR, because a provider's two credential kinds often mean two different
#: endpoints rather than two ways of authenticating one. Kimi is the clearest
#: case: the coding-plan usage route wants an OAuth token, while the account
#: balance wants the plain API key the registry already stores, and they live on
#: different hosts and return different shapes. Under the old one-fetcher-per-
#: provider mapping the API-key half was simply unreachable — `/provider`
#: advertised that Kimi and xAI report quota and both rendered an empty table
#: forever, because the single fetcher hard-returned None without a token.
#:
#: ``None`` in either slot means "that credential kind has no route here", which
#: is what :func:`usage_kinds` reports so the UI can say WHICH credential is
#: missing instead of showing nothing.
#:
#: ``zai`` was previously absent for exactly this reason: it had a working
#: fetcher and a passing test, but no ``ProviderDefinition`` — so `/login zai`
#: raised, its env var was never read, and no code path could insert the
#: credential row the fetcher needed. It is present now because the registry
#: entry, the credential path and this fetcher landed together; the pairing is
#: the point, and re-adding one without the others would recreate the defect.
_FETCHERS: dict[str, tuple[FetcherKind | None, FetcherKind | None]] = {
    "radient": ("radient-balance", "radient-spend"),
    # Muse's OAuth row owns the passive receipt, not a public balance API.
    # Register it here so enumeration, shared caching and every surface use
    # the same report; probing inference for quota would spend the allowance.
    "meta-muse": ("meta-muse-observation", None),
    # Google AI Ultra's OAuth row owns passive allowance observations recorded
    # from normal inference rather than a public quota API. Register it here so
    # enumeration, usage_kinds, and dispatch stay in lockstep without probing Google.
    "google-ai-ultra": ("google-ai-ultra-observation", None),
    # Both slots run the SAME fetcher: OpenRouter OAuth mints an ordinary
    # durable `sk-or-v1-...` API key stored in `access`, identical in shape and
    # permissions to a pasted key (`zai` precedent below).
    "openrouter": ("openrouter", "openrouter"),
    # API-key slots on dual-mode providers report lop's local metered ledger
    # (`billing_basis='billed'` rows), never a quota endpoint the vendor does not
    # offer for API keys. OAuth slots still prefer the native subscription route.
    "anthropic": ("anthropic-oauth", "metered-api-spend"),
    "openai": ("openai-oauth", "metered-api-spend"),
    "openai-device": ("openai-oauth", "metered-api-spend"),
    "kimi": ("kimi-oauth", "moonshot-balance"),
    "deepseek": (None, "deepseek-balance"),
    "xai": ("xai-oauth", "metered-api-spend"),
    "xai-oauth": ("xai-oauth", None),
    # Google AI Studio is a metered API key, distinct from `google-ai-ultra`'s
    # passive subscription observation; Vertex OAuth / SA / API-key credentials
    # all bill GCP (never subscription) and share the `google-vertex` storage id.
    "google": (None, "metered-api-spend"),
    "google-vertex": (None, "metered-api-spend"),
    "alibaba-token-plan": ("qwencloud-token-plan", None),
    "alibaba-token-plan-oauth": ("qwencloud-token-plan", None),
    # Both slots run the SAME fetcher, because both credential kinds are the
    # same secret: the `zai-oauth` browser sign-in ends by minting an ordinary
    # durable `id.secret` coding-plan key and stores it in `access`, which is
    # exactly what the quota endpoint authenticates with. Leaving the OAuth slot
    # empty made `/provider` advertise Z.AI usage and then report nothing at all
    # for anyone who signed in rather than pasting a key.
    "zai": ("zai-quota", "zai-quota"),
    "zai-oauth": ("zai-quota", "zai-quota"),
}


def _register_metered_api_key_routes() -> None:
    """Add generic ledger-backed API-key routes from registry metadata.

    Driven by ``API_ONLY_PROVIDER_IDS`` over chat ``ProviderDefinition`` rows
    (folded onto their storage id) rather than a hand-maintained provider list,
    so metered providers like Bedrock, Mistral, Together, DashScope and Meta's
    PAYG API are enumerated and fetched without per-vendor fetcher code. Native
    entries already in ``_FETCHERS`` always win.
    """
    from local_operator.providers.registry import (
        API_ONLY_PROVIDER_IDS,
        LOCAL_BILLING_PROVIDER_IDS,
        PROVIDER_REGISTRY,
        SUBSCRIPTION_LOGIN_FLAVOURS,
    )

    for definition in PROVIDER_REGISTRY:
        storage = definition.store_credentials_as or definition.id
        if storage in _FETCHERS or storage in LOCAL_BILLING_PROVIDER_IDS:
            continue
        if storage in SUBSCRIPTION_LOGIN_FLAVOURS or storage not in API_ONLY_PROVIDER_IDS:
            continue
        if definition.store_credentials_as and definition.id not in API_ONLY_PROVIDER_IDS:
            # A login flavour aliasing into a storage row only implies metered
            # billing when the storage owner itself is metered.
            continue
        capabilities = getattr(definition, "capabilities", None) or frozenset({"chat"})
        if "chat" not in capabilities or getattr(definition, "speech_only", False):
            continue
        if getattr(definition, "local_setup", False):
            continue
        _FETCHERS[storage] = (None, "metered-api-spend")


_register_metered_api_key_routes()

#: Providers whose usage reports project passive observations stored on their
#: auth row rather than polling a live quota endpoint. Callers consult this set
#: to skip network refreshes and avoid claiming a live probe exists.
PASSIVE_USAGE_PROVIDERS: frozenset[str] = frozenset({"meta-muse", "google-ai-ultra"})

#: Providers with a quota source (live or passive), for callers that only need the question
#: "does this provider report usage?" answered without importing every fetcher.
#:
#: DERIVED from the dispatch table, never hand-listed. This is the set that gates
#: the UI, so a hand-written duplicate that drifted one way would silently unreach
#: a provider with a working fetcher, and the other way would advertise a provider
#: no fetcher serves.
USAGE_PROVIDERS: frozenset[str] = frozenset(_FETCHERS)


@dataclass
class UsageAmount:
    """One window's numeric usage, with any two of used/limit/remaining."""

    used: float | None = None
    limit: float | None = None
    remaining: float | None = None
    used_fraction: float | None = None  # explicit 0..1, precedence over derived
    unit: str = "usd"  # one of UNIT_LABELS

    def fraction(self) -> float | None:
        """Best-effort consumed fraction 0..1, or None when unmeasurable."""
        if self.used_fraction is not None:
            return self.used_fraction
        if self.used is not None and self.limit and self.limit > 0:
            return self.used / self.limit
        if (
            self.used is not None
            and self.remaining is not None
            and (self.used + self.remaining) > 0
        ):
            denom = self.used + self.remaining
            return self.used / denom
        return None

    def status(self) -> str:
        """ok / warning / exhausted derived from the fraction."""
        frac = self.fraction()
        if frac is None:
            return "unknown"
        if frac >= 1.0:
            return "exhausted"
        if frac >= 0.85:
            return "warning"
        return "ok"


@dataclass
class UsageLimit:
    """One named allowance on one rolling window."""

    id: str
    label: str
    amount: UsageAmount
    window: str = ""
    status: str | None = None  # default derived from amount
    resets_at: str | None = None
    #: Epoch ms the window rolls over, parsed from ``resets_at`` when the vendor
    #: sends a timestamp we understand. Kept ALONGSIDE the raw string rather than
    #: replacing it: the renderer wants "resets in 3h 40m", which needs a number,
    #: while a vendor string we could not parse is still worth passing through
    #: rather than dropping.
    resets_at_ms: int | None = None
    #: The model family a per-model cap belongs to (Anthropic's scoped weekly
    #: rows: ``opus``, ``sonnet``, ``fable``). Empty for account-wide windows.
    #: The renderer groups on this so a tier cap is never mistaken for the
    #: umbrella limit that actually gates every request.
    tier: str = ""
    #: True for the account-wide umbrella windows. A tier row hitting 100% stops
    #: one model family; a shared row hitting 100% stops the account, and the two
    #: must not look alike in a list where the user is deciding whether to switch
    #: models or stop working.
    shared: bool = False
    #: One line of vendor-supplied composition for this allowance, rendered
    #: under its row (DeepSeek's ``100.00 USD paid · 20.00 USD granted``). It
    #: exists because a single total hides the part that EXPIRES: granted
    #: credit is promotional and dated, so an account reading ``120.00 USD
    #: left`` may have far less durable balance than the number suggests.
    #: Free-form display text, never parsed back — a fetcher that has no split
    #: to report leaves it empty and the renderer emits no line.
    detail: str = ""
    #: Optional localized plain-language explanation of what ``detail`` means,
    #: surfaced behind an info tooltip on hover-capable surfaces. ``detail``
    #: stays the compact composition line; ``detail_hint`` is display-only
    #: (never parsed back or read by ``usage_health``/``binding_limit``), and a
    #: fetcher with no extra explanation leaves it empty.
    detail_hint: str = ""
    #: Paid allowance is an ALTERNATIVE to included quota, never an additional
    #: gate. Eligibility must be explicit vendor evidence, not inferred from an
    #: id suffix or a positive wallet the account cannot actually spend.
    paid_fallback: bool = False
    available: bool | None = None
    #: Only providers whose paid allowance explicitly covers model-family caps
    #: may bypass those caps. Unknown scope conservatively retains them.
    supersedes_tiers: bool = False
    #: Uncapped is distinct from missing/malformed amounts; it requires explicit
    #: endpoint evidence and never manufactures a denominator or percentage.
    unlimited: bool = False
    #: Backend-estimated quota burn / run-out ETA for this window, or ``None``
    #: when unknown, non-primary, or not yet past the signal gates. Rendered
    #: inline ONLY when ``quota_runout.surface`` is True; deliberately never read
    #: by ``usage_health``, ``binding_limit`` or failover (a projected run-out is
    #: a budget hint, not a quota gate).
    quota_runout: QuotaRunoutEstimate | None = None

    def paid_usable(self) -> bool:
        """Definite eligibility AND definite headroom; unknown cannot unblock."""
        if not self.paid_fallback or self.available is not True:
            return False
        if self.unlimited:
            return True
        fraction = self.amount.fraction()
        if fraction is not None:
            return math.isfinite(fraction) and 0 <= fraction < 1
        remaining = self.amount.remaining
        return remaining is not None and math.isfinite(remaining) and remaining > 0

    def effective_status(self) -> str:
        return self.status or self.amount.status()

    def resets_in_ms(self, now_ms: float | None = None) -> int | None:
        """Milliseconds until the window rolls over, or None if unknown/past."""
        if self.resets_at_ms is None:
            return None
        now = time.time() * 1000 if now_ms is None else now_ms
        remaining = self.resets_at_ms - now
        return int(remaining) if remaining > 0 else None


@dataclass
class UsageReport:
    """The normalized quota state for one provider at one instant."""

    provider: str
    fetched_at: int = field(default_factory=lambda: int(time.time() * 1000))
    limits: list[UsageLimit] = field(default_factory=list)
    notes: str | None = None
    #: Pass-through identity so the TUI can annotate which account reported.
    identity: str | None = None
    #: Consecutive usage-endpoint failures for THIS account. Cleared on a live
    #: 200. Carried on the report so the shared per-provider cache payload can
    #: merge at account grain without a second on-disk store: a 429 for one
    #: login must not erase its siblings, and must not erase this login's last
    #: good numbers. 0 after a successful fetch.
    consecutive_failures: int = 0
    #: True once :data:`USAGE_ACCOUNT_MAX_FAILURES` consecutive probes have
    #: failed. The account stays on ``/usage`` (the login is still real) and
    #: re-probes on a jittered :data:`USAGE_UNAVAILABLE_RETRY_MS` cadence, so
    #: a provider that recovers is discovered without the user pressing ``r``.
    #: Distinct from an exhausted window: a 200 with 100% weekly is quota, not
    #: unavailability.
    usage_unavailable: bool = False
    #: Earliest epoch-ms this account may be probed again. Set from the
    #: per-account exponential backoff on a transient miss, from the jittered
    #: :data:`USAGE_UNAVAILABLE_RETRY_MS` cadence once the unavailable ceiling
    #: trips, or from the jittered TTL on success. ``None`` on a report that
    #: has never been through the cache merge.
    next_probe_at_ms: int | None = None
    #: True when this account's stored OAuth grant was refused as permanently
    #: dead (RFC 6749 SS5.2 ``invalid_grant`` and friends). Distinct from
    #: ``usage_unavailable``, which means "probes keep failing" and implies the
    #: numbers may return: this one cannot resolve itself, so the panel names
    #: the remedy (``/login <provider>``) and the account never enters the
    #: retry backoff. Last-known limits are preserved either way -- the login
    #: is still real and its final numbers are still the truth about it.
    credential_invalid: bool = False
    #: Vendor "usage reset" credits still on this account, or ``None``.
    #:
    #: ``None`` means either the provider has no reset-credit product at all
    #: (every provider but OpenAI today -- Anthropic ships none) OR the payload
    #: omitted the field; ``0`` means the product exists and nothing is left to
    #: spend. The distinction is the whole reason this is not a plain ``int``:
    #: a surface may offer the redeem affordance only where a credit can
    #: actually be spent, and must not offer it on every account of every
    #: provider.
    #:
    #: Deliberately NOT an input to :func:`usage_health`, :func:`binding_limit`
    #: or any paid/eligibility calculation. A reset credit is an event that
    #: clears a spent window, not quota the account can serve requests with, so
    #: counting it as headroom would report an exhausted plan as serviceable.
    resets_available: int | None = None
    #: The stable per-CREDENTIAL ref this report was fetched with, or ``None``
    #: on reports that came from anywhere else (the API-key route, the Muse
    #: projection, a cache row written before this field existed).
    #:
    #: ``identity`` cannot do this job. It is a DISPLAY label
    #: (:func:`credential_identity`: email, then account id, then org name) and
    #: an email is not unique in the store, which dedupes on
    #: ``org_id -> account_id -> email``: two legitimately stored logins can
    #: share one label. Spending a reset credit resolves to a credential ROW,
    #: so the panel needs a ref that names that row, not the label it shares.
    #:
    #: Same spelling the usage cache key and the account fingerprint already
    #: build for a row -- ``identity_key`` when the store has one, else
    #: ``cred:<row id>`` (see ``ProviderController._credential_ref``). Carried on
    #: the report because the panel only has reports: it never sees the store.
    credential_ref: str | None = None
    #: Policy cause recorded alongside ``credential_invalid`` when the IdP told
    #: us why the grant died (e.g. ``mfa_enrollment_required`` /
    #: ``mfa_reauth_required`` / ``session_policy``). Carried on the report so
    #: ``/usage`` can render the specific two-step verification copy without
    #: reopening the credential store. Cleared whenever ``credential_invalid``
    #: clears.
    grant_dead_reason: str | None = None
    #: Sanitized organization name recorded alongside ``grant_dead_reason``,
    #: when the enforcing org was named by the IdP. Cleared whenever
    #: ``credential_invalid`` clears.
    grant_dead_org_name: str | None = None
    #: Backend-computed estimated daily/monthly USD run rate on the user's OWN
    #: key or account spend — never total org spend. Deliberately a report
    #: field rather than a ``limits`` row so routing, failover, ``usage_health``,
    #: ``binding_limit`` and meter tallies never read it as a quota gate.
    spend_run_rate: SpendRunRate | None = None


def usage_report_state(report: UsageReport) -> str:
    """The one display state of a cached/live report, for every remote surface.

    ``reauth_required`` (the grant is dead -- only a new login fixes it) wins
    over ``unavailable`` (no limits, or probes keep failing), which wins over
    ``partial`` (last-good numbers kept after a recent failed probe). ONE rule,
    because the desktop quota catalogue and the paired phone both label
    accounts with it, and two copies of an ordering like this drift.
    """
    if report.credential_invalid:
        return "reauth_required"
    if report.usage_unavailable or not report.limits:
        return "unavailable"
    return "partial" if report.consecutive_failures else "available"


@dataclass(frozen=True)
class QuotaHealth:
    """Whether a provider account can accept another message."""

    state: Literal["healthy", "reserve", "depleted", "unknown"]
    remaining_fraction: float | None = None
    reset_after_ms: int | None = None
    scope: Literal["account", "model", "unknown"] = "unknown"
    #: Labels of the windows at or under the reserve threshold (the ones that
    #: set ``remaining_fraction`` and ``reset_after_ms``). The preflight uses
    #: these to tell "everything is spent" from "one secondary window is spent"
    #: without re-deriving the binding set from the raw report.
    binding_labels: tuple[str, ...] = ()
    #: Family slugs of the SCOPED windows in the binding set (Anthropic's
    #: ``7 day (Fable)`` yields ``("fable",)``). This is the dimension a
    #: credential block must be scoped to: a verdict whose only binding
    #: windows are family caps stops THAT family on the account, not every
    #: model the account serves — the shared 5-hour / 7-day windows still
    #: gate the rest. Empty when the binding set is account-wide or the
    #: report carries no family-scoped rows.
    binding_families: tuple[str, ...] = ()


def usage_health(
    report: UsageReport,
    model_id: str,
    *,
    reserve_percent: float = 10.0,
    now_ms: float | None = None,
) -> QuotaHealth:
    """Included plan OR payable headroom, with independent model caps retained.

    A depleted paid meter cannot close an unexhausted included plan. Conversely,
    balance-only credits can keep an exhausted plan serving without a fictional
    percentage; reserve thresholds only apply to amounts with real denominators.
    """
    lowered_model = model_id.lower()
    now = time.time() * 1000.0 if now_ms is None else float(now_ms)
    # Expired included windows (resets_at_ms <= now) have already rolled over;
    # keep paid_fallback untouched so paid_usable() stays strictly fail-closed.
    included = [
        limit
        for limit in report.limits
        if not limit.paid_fallback
        and not (
            limit.resets_at_ms is not None
            and math.isfinite(limit.resets_at_ms)
            and limit.resets_at_ms <= now
        )
    ]
    relevant = [
        limit
        for limit in included
        if limit.shared or not limit.tier or limit.tier.lower() in lowered_model
    ]
    plan = _usage_windows_health(relevant, reserve_percent=reserve_percent, now_ms=now)
    if plan.state == "healthy":
        return plan
    best = plan
    for paid in report.limits:
        if not paid.paid_usable():
            continue
        tiers = [limit for limit in relevant if limit.tier and not limit.shared]
        if not paid.supersedes_tiers and tiers:
            cap = _usage_windows_health(tiers, reserve_percent=reserve_percent, now_ms=now_ms)
            if cap.state == "depleted":
                # Shared exhaustion is already bypassed by this paid path. The
                # remaining restriction is the family cap, so an account-wide
                # block would incorrectly hide these credits from other models.
                if best.state == "depleted":
                    best = cap
                continue
        else:
            cap = QuotaHealth("healthy")
        paid_health = (
            _usage_windows_health([paid], reserve_percent=reserve_percent, now_ms=now_ms)
            if paid.amount.fraction() is not None and not paid.unlimited
            else QuotaHealth("healthy")
        )
        if cap.state == "reserve" and (
            paid_health.remaining_fraction is None
            or (cap.remaining_fraction or 0) < paid_health.remaining_fraction
        ):
            paid_health = cap
        if paid_health.state == "healthy":
            return paid_health
        if paid_health.state == "reserve" and best.state not in ("healthy", "reserve"):
            best = paid_health
    return best


def _usage_windows_health(
    relevant: list[UsageLimit], *, reserve_percent: float, now_ms: float | None
) -> QuotaHealth:
    """Reduce conjunctive windows after choosing the included or paid path."""
    measured: list[tuple[UsageLimit, float]] = []
    for limit in relevant:
        fraction = limit.amount.fraction()
        if fraction is not None and math.isfinite(fraction):
            measured.append((limit, max(0.0, min(1.0, 1.0 - fraction))))
    if not measured:
        # Balance-only endpoints (Moonshot/Kimi and DeepSeek) expose an
        # absolute ``remaining`` amount but no total, so a positive balance
        # cannot honestly be converted to a percentage. Exact zero is
        # different: it is definitive exhaustion regardless of the missing
        # denominator. Recognize only that boundary; positive amounts remain
        # unknown/fail-open rather than inventing a quota percentage (review
        # F3).
        # Paired with the narrowed amount rather than filtered to bare limits:
        # the filter already establishes ``remaining is not None``, but that
        # narrowing does not survive the comprehension, so a later
        # ``limit.amount.remaining > 0`` needs its own redundant None guard to
        # type-check. Carrying the value the filter proved is what lets the
        # positive-balance test below read as the single condition it is
        # (review F9).
        balances = [
            (limit, limit.amount.remaining)
            for limit in relevant
            if limit.amount.remaining is not None
        ]
        # DeepSeek returns one row per currency. One empty wallet does not
        # exhaust an account that still has funds in another, so exact-zero is
        # definitive only when EVERY denominator-less balance row is non-
        # positive. A mixed zero/positive report remains unknown rather than
        # being skipped (review F6).
        if not balances or any(remaining > 0 for _limit, remaining in balances):
            return QuotaHealth("unknown")
        # Past this guard every entry in ``balances`` is a zeroed window, so
        # the list IS the binding set the verdict below is built from.
        # This branch is unconditionally a depleted verdict (every balance is
        # zeroed), and a depleted account is usable again the moment ANY spent
        # window reopens -- a request needs only one window with headroom -- so
        # the honest "try again at" is the SOONEST reset among the zeroed
        # windows, not the latest. A two-zeroed-window DeepSeek/Kimi account
        # reopens at the earliest of its resets; keying to the latest would pin
        # a days-long block to the slowest window. The cap in block_credential
        # is the backstop; this is the estimate.
        reset_after = min(
            (
                value
                for value in (limit.resets_in_ms(now_ms) for limit, _ in balances)
                if value is not None
            ),
            default=None,
        )
        scope: Literal["account", "model", "unknown"]
        if all(limit.tier and not limit.shared for limit, _ in balances):
            scope = "model"
        else:
            scope = "account"
        return QuotaHealth(
            "depleted",
            remaining_fraction=0.0,
            reset_after_ms=reset_after,
            scope=scope,
            binding_labels=tuple(limit.label for limit, _ in balances),
            binding_families=tuple(
                dict.fromkeys(limit.tier for limit, _ in balances if limit.tier)
            ),
        )

    remaining = min(value for _limit, value in measured)
    threshold = min(100.0, max(0.0, float(reserve_percent))) / 100.0
    state: Literal["healthy", "reserve", "depleted", "unknown"]
    if remaining <= 0:
        state = "depleted"
    elif remaining <= threshold:
        state = "reserve"
    else:
        state = "healthy"
    binding = [limit for limit, value in measured if value <= threshold]
    # ``reset_after_ms`` answers "when does the condition the STATE names
    # clear", and the horizon must come from the windows that produced that
    # state. A depleted verdict feeds a block that lasts this long, so it may
    # only count fully-spent windows: mixing in a window that is merely in
    # reserve stretched a three-hour 5h-window block out to that window's
    # seven-day reset — a days-long outage written against an account that
    # was usable again the same afternoon.
    if state == "depleted":
        horizon = [limit for limit, value in measured if value <= 0]
    else:
        horizon = binding
    horizon_resets = [limit.resets_in_ms(now_ms) for limit in horizon]
    present = [value for value in horizon_resets if value is not None]
    if state == "depleted":
        # The account is usable again the moment ANY spent window reopens -- a
        # request needs only one window with headroom -- so the honest "try
        # again at" is the SOONEST reset among fully-spent windows, not the
        # latest. Keying to the latest (the old max) pinned a block to the
        # 7-day window when the 5-hour window reopened first. The cap in
        # block_credential is the backstop; this is the estimate. The reserve
        # (else) branch keeps max: for a low-but-usable account the display
        # wants "when does the binding window recover", i.e. the latest.
        reset_after = min(present, default=None)
    else:
        reset_after = max(present, default=None)
    if not binding:
        scope: Literal["account", "model", "unknown"] = "unknown"
    elif all(limit.tier and not limit.shared for limit in binding):
        scope = "model"
    else:
        scope = "account"
    return QuotaHealth(
        state,
        remaining_fraction=remaining,
        reset_after_ms=reset_after,
        scope=scope,
        binding_labels=tuple(limit.label for limit in binding),
        binding_families=tuple(dict.fromkeys(limit.tier for limit in binding if limit.tier)),
    )


def shared_tier_saturation(
    report: UsageReport,
    *,
    reserve_percent: float = 10.0,
    now_ms: float | None = None,
) -> tuple[float | None, bool]:
    """How full the shared windows are, and whether they are the binding limit.

    ``usage_health`` reduces a report to the single tightest window, so a
    scoped cap that belongs to a model tier the user never runs (Anthropic's
    ``7 day (Fable)`` against a ``claude-opus`` request) can dominate the
    verdict and hide real headroom in the shared 5-hour / 7-day windows. This
    re-reads the report the other way: the min remaining fraction across the
    SHARED windows alone, and whether at least one scoped (per-tier) window is
    at or under the reserve threshold. "Account exhausted" is only honest when
    the shared windows are binding too; a report whose tight window is scoped
    while the shared windows still hold quota is a tier cap, not an empty
    account, and rotating or failing over on it strands usable reserve.

    The shared fraction is ``None`` when no shared window carries a numeric
    amount — an INDETERMINATE answer, not "full headroom", so a caller cannot
    mistake an unparseable report for a licence to spend.
    """
    threshold = min(100.0, max(0.0, float(reserve_percent))) / 100.0
    now = time.time() * 1000.0 if now_ms is None else float(now_ms)
    shared: list[float] = []
    tier_binding = False
    for limit in report.limits:
        # A payable meter is an ALTERNATIVE to the plan, not part of the shared
        # plan pool: counting it here collapsed the shared headroom this
        # function exists to measure (regression the tier-spent notice tests
        # caught). The legacy ``:extra`` id is the same concept on rows written
        # before the explicit marker existed (``anthropic:extra``), kept so a
        # pre-marker wire shape reads the way it always did.
        if limit.paid_fallback or limit.id.endswith(":extra"):
            continue
        if (
            limit.resets_at_ms is not None
            and math.isfinite(limit.resets_at_ms)
            and limit.resets_at_ms <= now
        ):
            continue
        fraction = limit.amount.fraction()
        if fraction is None or not math.isfinite(fraction):
            continue
        remaining = max(0.0, min(1.0, 1.0 - fraction))
        if limit.shared or not limit.tier:
            shared.append(remaining)
        elif remaining <= threshold:
            tier_binding = True
    return (min(shared) if shared else None), tier_binding


# ---------------------------------------------------------------------------
# Per-provider fetchers. Each returns a ``UsageReport`` or ``None``.
# ---------------------------------------------------------------------------


def _bearer(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


RenewBearer = Callable[[], Awaitable[str | None]]


async def _get_json(
    client: httpx.AsyncClient,
    url: str,
    headers: dict[str, str],
    *,
    timeout: float = 10.0,
    renew_bearer: RenewBearer | None = None,
) -> dict[str, Any] | None:
    """GET and return the JSON body, or None on any transport/status failure.

    Only a rejected bearer warrants a renewal, never a full quota or a
    failed connection. Replay the read once, preserving the account header.
    """
    try:
        resp = await client.get(url, headers=headers, timeout=timeout)
        if resp.status_code == 401 and renew_bearer is not None:
            replacement = await renew_bearer()
            if replacement:
                resp = await client.get(
                    url, headers=headers | _bearer(replacement), timeout=timeout
                )
    except httpx.HTTPError:
        return None
    if resp.status_code != 200:
        return None
    try:
        payload = resp.json()
    except ValueError:
        return None
    return payload if isinstance(payload, dict) else None


def _or_usd(value: float) -> str:
    """Preformatted USD string for ICU message params (`$74.75`)."""
    return f"${value:.2f}"


def _or_window(value: Any) -> str:
    """Normalize OpenRouter reset interval to `UsageLimit.window` vocabulary."""
    return value if value in ("daily", "weekly", "monthly") else "lifetime"


def _or_budget_label(scope: str, k: Any) -> str:
    from local_operator.i18n.messages import render_resolved

    if scope == "workspace":
        return render_resolved(k.usage_workspace_budget())
    if scope in ("member", "workspace_default_member", "workspace_default_key"):
        return render_resolved(k.usage_member_budget())
    if scope == "api_key":
        return render_resolved(k.usage_guardrail_budget())
    if scope == "key_limit":
        return render_resolved(k.usage_key_limit())
    return render_resolved(k.usage_budget_fallback())


async def fetch_openrouter(client: httpx.AsyncClient, api_key: str) -> UsageReport | None:
    """OpenRouter credit balance, key budget, and consumption statement.

    Reads BOTH official OpenRouter endpoints concurrently (8s timeout each):

    - ``GET /api/v1/key`` (required): per-key consumption (`usage`, `usage_daily`,
      `usage_weekly`, `usage_monthly`), per-key spending cap (`limit`,
      `limit_remaining`, `limit_reset`), free-tier flag, and the enforced
      `effective_budget` layer (workspace/member/guardrail budgets that can
      block requests BEFORE account credit balance or the key's own limit).
      Any failure here returns ``None`` so `UsageCacheStore.write_failure`
      preserves last-good numbers and applies normal probe backoff.
    - ``GET /api/v1/credits`` (best-effort): cumulative lifetime credits
      purchased/auto-topped-up into the account/org wallet (`total_credits`)
      and lifetime wallet spend (`total_usage`), so remaining wallet balance
      is `total_credits - total_usage` (matching OpenRouter's dashboard
      "Organization credits → Total available"). `total_credits` GROWS on
      every top-up — it is NOT a fixed budget cap or quota denominator.
      Active grant pools (`grant_credits`, `grant_usage`) are SEPARATE from
      `total_credits` per OpenRouter's OpenAPI schema (never double-counted
      into `total_credits`; surfaced in `detail` because grants can expire
      or be restricted). Organization-managed / non-admin keys can get 403
      here: we still return the key report and state in `notes` (allowlisted
      for desktop too) that account credit balance is unavailable — NEVER a
      fake `$0 remaining`.

    `openrouter:balance` reports REMAINING (`total_credits - total_usage`) only,
    with explicit `status` like `fetch_deepseek_balance`/`fetch_radient_balance`.
    Pairing `total_usage` and `total_credits` as `used`/`limit` used to render
    lifetime spend as the balance, paint a false ~96% near-limit warning whose
    bar filled further with every top-up, and poison `usage_health` into
    `reserve` (4% remaining) on a funded wallet. Denominator-less remaining
    gives `fraction()` None (dotted bar, no bogus percentage binding) and
    positive balances fail open (`unknown`) in `usage_health`.

    Spend summaries (`openrouter:spend` for this API key, `openrouter:total-spend`
    for the whole account/org wallet from `total_usage`) deliberately carry only
    `used` (no `limit` or `remaining`), so `UsageAmount.fraction()` is None and
    neither spend row feeds `usage_health` a fabricated quota meter. A binding
    budget row (`effective_budget`) or an exhausted key/account cap DOES carry
    its real fraction, matching OpenRouter's actual 402/403 enforcement.
    """
    from local_operator.i18n.keys import providers_openrouter as k
    from local_operator.i18n.messages import render_resolved

    if not api_key:
        return None
    key_res, credits_res = await asyncio.gather(
        _get_json(client, OPENROUTER_KEY_URL, _bearer(api_key), timeout=8.0),
        _get_json(client, OPENROUTER_CREDITS_URL, _bearer(api_key), timeout=8.0),
        return_exceptions=True,
    )
    payload = key_res if isinstance(key_res, dict) else None
    if payload is None:
        return None
    data = payload.get("data")
    if not isinstance(data, dict):
        return None

    # Upstream numeric fields are USD floats; clamp tiny negative rounding noise
    # on spend and reject negative caps rather than rendering negative meters.
    # Keep the UNCLAMPED / missing-None raw window figures for anchor math:
    # the display rows below clamp missing windows to $0 for rendering, but
    # turning a missing `usage_daily` into 0.0 would fabricate a midnight
    # cumulative anchor at lifetime `usage` and inject a false spend spike.
    raw_usage_cum = _num(data.get("usage"))
    raw_daily_win = _num(data.get("usage_daily"))
    raw_weekly_win = _num(data.get("usage_weekly"))
    raw_monthly_win = _num(data.get("usage_monthly"))
    usage = max(0.0, raw_usage_cum if raw_usage_cum is not None else 0.0)
    usage_daily = max(0.0, raw_daily_win if raw_daily_win is not None else 0.0)
    usage_weekly = max(0.0, raw_weekly_win if raw_weekly_win is not None else 0.0)
    usage_monthly = max(0.0, raw_monthly_win if raw_monthly_win is not None else 0.0)
    limit = _num(data.get("limit"))
    if limit is not None and limit < 0:
        limit = None
    limit_remaining = _num(data.get("limit_remaining"))
    limit_reset = data.get("limit_reset") if isinstance(data.get("limit_reset"), str) else None
    is_free_tier = data.get("is_free_tier") is True
    effective_budget = (
        data.get("effective_budget") if isinstance(data.get("effective_budget"), dict) else None
    )

    credits_payload = credits_res if isinstance(credits_res, dict) else None
    credits_data = (
        credits_payload.get("data")
        if isinstance(credits_payload, dict) and isinstance(credits_payload.get("data"), dict)
        else None
    )
    total_credits = _num(credits_data.get("total_credits")) if credits_data else None
    total_usage_raw = _num(credits_data.get("total_usage")) if credits_data else None
    # Clamp negative lifetime spend for the same reason as `usage` above: upstream
    # rounding noise must never inflate remaining past lifetime purchased credits
    # or paint a negative `Total spend`. Keep None when missing/unparseable so a
    # partial /credits payload still invalidates `credits_valid` instead of $0.
    total_usage = max(0.0, total_usage_raw) if total_usage_raw is not None else None
    credits_valid = total_credits is not None and total_usage is not None and total_credits >= 0
    grant_credits = _num(credits_data.get("grant_credits")) if credits_data else None
    grant_usage = _num(credits_data.get("grant_usage")) if credits_data else None
    grant_remaining: float | None = None
    if grant_credits is not None and grant_usage is not None and grant_credits > 0:
        grant_remaining = max(0.0, grant_credits - grant_usage)

    limits: list[UsageLimit] = []
    note_parts: list[str] = []

    # 1. Account-wide credits balance (remaining wallet funds) when /credits answered.
    if credits_valid and total_credits is not None and total_usage is not None:
        remaining_purchased = max(0.0, total_credits - total_usage)
        detail_parts: list[str] = []
        if total_credits > 0:
            detail_parts.append(
                render_resolved(k.usage_purchased_total(amount=_or_usd(total_credits)))
            )
        if grant_remaining is not None and grant_remaining > 0:
            detail_parts.append(
                render_resolved(k.usage_grant_remaining(amount=_or_usd(grant_remaining)))
            )
        detail = " · ".join(detail_parts)
        if remaining_purchased > 0:
            # Positive purchased headroom: remaining-only with no `used`/`limit`/
            # `used_fraction`, so `format_amount` prints "X USD left", `fraction()`
            # is None, and `usage_health` treats a positive balance as fail-open.
            limits.append(
                UsageLimit(
                    id="openrouter:balance",
                    label=render_resolved(k.usage_credits_balance()),
                    amount=UsageAmount(remaining=remaining_purchased, unit="usd"),
                    window="lifetime",
                    status="ok",
                    detail=detail,
                )
            )
        elif grant_remaining is not None and grant_remaining > 0:
            # Purchased pool is 0 (or fully consumed) but active grants still pay:
            # report denominator-less grant headroom so `usage_health` sees
            # positive spendable funds rather than a 100%-used fraction that
            # would falsely mark the account depleted. Also covers grant-only
            # (`total_credits == 0`) accounts.
            limits.append(
                UsageLimit(
                    id="openrouter:balance",
                    label=render_resolved(k.usage_credits_balance()),
                    amount=UsageAmount(remaining=grant_remaining, unit="usd"),
                    window="lifetime",
                    status="ok",
                    detail=detail,
                )
            )
        elif not is_free_tier:
            # Zero purchased remaining and no active grants on a non-free-tier
            # key: explicit 0 remaining, no limit=0 denominator.
            limits.append(
                UsageLimit(
                    id="openrouter:balance",
                    label=render_resolved(k.usage_credits_balance()),
                    # used_fraction=1.0 makes the exact-zero verdict visible to
                    # `usage_health` even when another window (e.g. an unused key
                    # cap) has a measurable fraction, without inventing a limit.
                    amount=UsageAmount(remaining=0.0, unit="usd", used_fraction=1.0),
                    window="lifetime",
                    status="exhausted",
                    detail=detail,
                )
            )

    # 2. Enforced effective budget gate when it can bind before the key's own cap
    #    (or there is no key cap at all). OpenRouter docs: remaining_usd <= 0
    #    rejects requests with 403 until reset.
    if effective_budget is not None:
        eb_scope = (
            effective_budget.get("scope") if isinstance(effective_budget.get("scope"), str) else ""
        )
        if eb_scope != "key_limit" or limit is None:
            limit_usd = _num(effective_budget.get("limit_usd"))
            spend_usd = _num(effective_budget.get("spend_usd"))
            remaining_usd = _num(effective_budget.get("remaining_usd"))
            label = _or_budget_label(eb_scope, k)
            reset_interval = effective_budget.get("reset_interval")
            if limit_usd is not None and limit_usd > 0:
                used_b = (
                    spend_usd
                    if spend_usd is not None
                    else (
                        max(0.0, limit_usd - remaining_usd) if remaining_usd is not None else None
                    )
                )
                rem_b = (
                    remaining_usd
                    if remaining_usd is not None
                    else (max(0.0, limit_usd - used_b) if used_b is not None else None)
                )
                limits.append(
                    UsageLimit(
                        id="openrouter:effective-budget",
                        label=label,
                        amount=UsageAmount(
                            used=used_b, limit=limit_usd, remaining=rem_b, unit="usd"
                        ),
                        window=_or_window(reset_interval),
                        resets_at_ms=_parse_iso_ms(effective_budget.get("resets_at")),
                        shared=True,
                    )
                )
            elif limit_usd == 0 and (remaining_usd is None or remaining_usd <= 0):
                # Explicit zero-dollar budget gate: denominator-less exact-zero
                # remaining so usage_health recognizes it as depleted.
                limits.append(
                    UsageLimit(
                        id="openrouter:effective-budget",
                        label=label,
                        amount=UsageAmount(remaining=0.0, unit="usd", used_fraction=1.0),
                        window=_or_window(reset_interval),
                        resets_at_ms=_parse_iso_ms(effective_budget.get("resets_at")),
                        status="exhausted",
                        shared=True,
                    )
                )

    # 3. Key's own budget cap (`limit_reset` window). Use `limit - limit_remaining`
    #    when OpenRouter sends `limit_remaining` — `usage` is LIFETIME key spend and
    #    would overstate consumption on a daily/weekly/monthly resetting cap.
    #    `limit=0` without `limit_remaining` is legacy/unset mock shape (spend-only).
    if limit is not None and (limit > 0 or limit_remaining is not None):
        window = _or_window(limit_reset)
        if limit_remaining is not None:
            used_for_window = max(0.0, limit - limit_remaining)
        else:
            # Fall back to the spend matching the cap's reset window rather than
            # lifetime `usage` when upstream omits `limit_remaining`.
            period_fallback = {
                "daily": usage_daily,
                "weekly": usage_weekly,
                "monthly": usage_monthly,
            }
            used_for_window = period_fallback.get(window, usage)
        resets_at_ms: int | None = None
        if effective_budget is not None and effective_budget.get("scope") == "key_limit":
            resets_at_ms = _parse_iso_ms(effective_budget.get("resets_at"))
            if window == "lifetime":
                window = _or_window(effective_budget.get("reset_interval"))
        limits.append(
            UsageLimit(
                id="openrouter:credits",
                label=render_resolved(k.usage_key_limit()),
                amount=UsageAmount(
                    used=used_for_window,
                    limit=limit,
                    remaining=max(0.0, limit - used_for_window),
                    unit="usd",
                ),
                window=window,
                resets_at_ms=resets_at_ms,
            )
        )

    # 4. Key consumption summary (all-time `used` on the meter, period spend in
    #    `detail`). No `limit`/`remaining` so it is informational, never a gate.
    if not is_free_tier or usage > 0:
        limits.append(
            UsageLimit(
                id="openrouter:spend",
                label=render_resolved(k.usage_key_spend()),
                amount=UsageAmount(used=usage, unit="usd"),
                window="lifetime",
                detail=render_resolved(
                    k.usage_spend_periods(
                        daily=_or_usd(usage_daily),
                        weekly=_or_usd(usage_weekly),
                        monthly=_or_usd(usage_monthly),
                    )
                ),
            )
        )

    # 5. Account/organization-wide lifetime spend (`total_usage` from /credits),
    #    placed after `openrouter:spend` (Key spend). Like `openrouter:spend`,
    #    `used` only (no `limit`/`remaining`) keeps `fraction()` None so this
    #    informational total never gates `usage_health` or `binding_limit`.
    if credits_valid and total_usage is not None and (total_usage > 0 or not is_free_tier):
        limits.append(
            UsageLimit(
                id="openrouter:total-spend",
                label=render_resolved(k.usage_total_spend()),
                amount=UsageAmount(used=total_usage, unit="usd"),
                window="lifetime",
                detail="",
            )
        )

    if is_free_tier:
        note_parts.append(render_resolved(k.usage_free_tier_note()))
    elif not credits_valid:
        # Partial-failure honesty: /key succeeded, /credits did not. Tell the
        # user balance is unknown — never invent `$0 remaining`.
        note_parts.append(render_resolved(k.usage_credits_unavailable()))

    report = UsageReport(
        provider="openrouter",
        limits=limits,
        notes=" · ".join(note_parts) if note_parts else None,
    )
    report.spend_run_rate = await _safe_openrouter_run_rate(
        api_key,
        report.fetched_at,
        raw_usage_cum,
        raw_daily_win,
        raw_weekly_win,
        raw_monthly_win,
    )
    return report


async def _safe_openrouter_run_rate(
    api_key: str,
    t_ms: int,
    usage_cum: float | None,
    usage_daily: float | None,
    usage_weekly: float | None,
    usage_monthly: float | None,
) -> SpendRunRate | None:
    """Attach OpenRouter counter run rate without ever failing quota reporting."""
    if usage_cum is None or not math.isfinite(usage_cum) or usage_cum < 0:
        return None
    try:
        return await asyncio.to_thread(
            openrouter_run_rate,
            api_key,
            t_ms,
            usage_cum,
            usage_daily,
            usage_weekly,
            usage_monthly,
        )
    except Exception:  # noqa: BLE001 — informational estimate never breaks usage
        logger.debug("openrouter run-rate estimation failed", exc_info=True)
        return None


async def _safe_balance_run_rate(
    provider: str,
    secret: str,
    t_ms: int,
    balance_usd: float,
) -> SpendRunRate | None:
    """Attach USD balance drawdown run rate without ever failing balance reporting."""
    try:
        return await asyncio.to_thread(
            balance_drawdown_run_rate, provider, secret, t_ms, balance_usd
        )
    except Exception:  # noqa: BLE001 — informational estimate never breaks usage
        logger.debug("balance drawdown run-rate estimation failed", exc_info=True)
        return None


def moonshot_balance_target(base_url: str | None = None) -> tuple[str, str, str]:
    """``(balance_url, unit, currency_symbol)`` for a Moonshot ``base_url``.

    Moonshot's two platforms are separate products, not two hostnames for one:
    ``api.moonshot.cn`` (mainland) and ``api.moonshot.ai`` (international) have
    separate accounts, separate keys and separate currencies. The balance response
    carries NO currency field, so the HOST is the currency — a mainland balance
    rendered as dollars is off by roughly a factor of seven.

    ``base_url`` defaults to whatever the registry configures for ``kimi``, which
    is the same value the chat client and the key validator use. That is the whole
    point: the endpoint follows the key the user must actually hold.
    """
    if base_url is None:
        definition = get_provider_definition("kimi")
        base_url = (definition.base_url if definition else None) or MOONSHOT_DEFAULT_BASE_URL
    base = base_url.rstrip("/")
    host = (urlsplit(base).hostname or "").lower()
    if host.endswith(".cn"):
        # No UNIT_LABELS entry for CNY, so the currency rides in the label and the
        # amount prints bare rather than wearing a dollar sign it did not earn.
        return base + MOONSHOT_BALANCE_PATH, "unknown", "¥"
    return base + MOONSHOT_BALANCE_PATH, "usd", "$"


async def fetch_moonshot_balance(
    client: httpx.AsyncClient, api_key: str, base_url: str | None = None
) -> UsageReport | None:
    """Moonshot/Kimi account balance from the PLAIN API key.

    The counterpart to :func:`fetch_kimi_oauth`, and the one most Kimi users can
    actually reach: the registry stores ``KIMI_API_KEY`` and the coding-plan
    endpoint only accepts an OAuth token, so an API-key user had a provider that
    claimed to report quota and never did.

    ``available_balance`` is the actionable number — it already nets the voucher
    and cash components the response also breaks out — so it is reported as
    ``remaining`` with no limit. There is no spend figure to pair it with, and
    inventing ``used = limit - remaining`` from a limit we were never given would
    draw a progress bar out of an assumption.
    """
    url, unit, symbol = moonshot_balance_target(base_url)
    currency = UNIT_LABELS.get(unit) or "CNY"
    payload = await _get_json(client, url, _bearer(api_key))
    if payload is None:
        return None
    data = payload.get("data")
    if not isinstance(data, dict):
        return None
    available = _num(data.get("available_balance"))
    if available is None:
        return None
    notes: str | None = None
    voucher = _num(data.get("voucher_balance"))
    cash = _num(data.get("cash_balance"))
    if voucher is not None and cash is not None:
        notes = f"voucher {symbol}{voucher:.2f} + cash {symbol}{cash:.2f}"
    report = UsageReport(
        provider="kimi",
        limits=[
            UsageLimit(
                id="kimi:balance",
                label=f"Balance ({currency})",
                amount=UsageAmount(remaining=available, unit=unit),
                window="lifetime",
            )
        ],
        notes=notes,
    )
    # USD wallets only: a mainland (.cn) balance is CNY with `unit="unknown"`
    # and must never draw down into a dollar run rate.
    if unit == "usd" and math.isfinite(available) and available >= 0:
        report.spend_run_rate = await _safe_balance_run_rate(
            "kimi", api_key, report.fetched_at, available
        )
    return report


def _radient_series_t_ref_ms(result: dict[str, Any], buckets: list[Any]) -> int | None:
    """Reference clock for a spend series: ``window.as_of`` or a non-future fallback.

    When ``window.as_of`` is absent, ``window.end`` / tail bucket end is the END of a
    possibly still-incomplete hour bucket (which can lie ahead of real time). Clamp
    the fallback to ``min(window.end or max_end, last_bucket_end, local_now_ms)`` so
    ``as_of_ms`` is never future-dated relative to local wall-clock time.
    """
    local_now_ms = int(time.time() * 1000)
    starts = []
    for item in buckets:
        if isinstance(item, dict):
            ts = _parse_iso_ms(item.get("timestamp"))
            if ts is not None:
                starts.append(ts)
    max_end = max(starts) + 3_600_000 if starts else None
    window = result.get("window")
    if isinstance(window, dict):
        as_of = _parse_iso_ms(window.get("as_of"))
        if as_of is not None:
            return as_of
        end_ms = _parse_iso_ms(window.get("end"))
        if end_ms is not None:
            candidates = [end_ms, local_now_ms]
            if max_end is not None:
                candidates.append(max_end)
            return int(min(candidates))
    if max_end is not None:
        return int(min(max_end, local_now_ms))
    return None


def _valid_usd_series_result(result: Any) -> TypeGuard[dict[str, Any]]:
    """True when a `/me/spend/series` result is a well-formed USD bucket payload."""
    if not isinstance(result, dict):
        return False
    currency = result.get("currency")
    if not isinstance(currency, str) or currency.upper() != "USD":
        return False
    return isinstance(result.get("buckets"), list)


async def _radient_spend_row_and_rate(
    result: dict[str, Any],
    *,
    row_id: str,
    label: str,
    run_scope: str,
) -> tuple[UsageLimit, SpendRunRate | None] | None:
    """Build the spend row and run-rate estimate from validated USD hourly buckets."""
    buckets = result["buckets"]
    t_ref_ms = _radient_series_t_ref_ms(result, buckets)
    if t_ref_ms is None:
        return None
    last_30d, last_24h, last_7d = radient_spend_summary(buckets, t_ref_ms)
    from local_operator.i18n.keys import providers_radient as kr
    from local_operator.i18n.messages import render_resolved

    row = UsageLimit(
        id=row_id,
        label=label,
        # Mirror OpenRouter `Key spend`: `used` only (no limit/remaining) so
        # `fraction()` is None and the row never reads as exhausted on an
        # unbounded wallet, and never enters `usage_health` as a meter. `used`
        # is the trailing 30-day sum, tagged truthfully as `window="30d"` with
        # all three period windows named explicitly in `detail`.
        amount=UsageAmount(used=last_30d, unit="usd"),
        window="30d",
        detail=render_resolved(
            kr.usage_spend_periods(
                monthly=_or_usd(last_30d),
                daily=_or_usd(last_24h),
                weekly=_or_usd(last_7d),
            )
        ),
    )
    try:
        run_rate = await asyncio.to_thread(
            radient_series_run_rate, buckets, t_ref_ms, scope=run_scope
        )
    except Exception:  # noqa: BLE001 — run-rate failure must not drop spend row
        logger.debug("radient spend series run-rate estimation failed", exc_info=True)
        run_rate = None
    return row, run_rate


async def fetch_radient_spend(client: httpx.AsyncClient, secret: str) -> UsageReport | None:
    """Radient spend for an API key from ``GET /me/spend/series``.

    ``agent-server`` resolves the bearer credential: an API key yields the
    key's OWN spend (``scope="api_key"`` -> ``scope="key"``), never total org
    spend. Any non-200 (including a 404/401 while `agent-server` is still
    rolling out) or malformed payload returns ``None`` so the shared usage
    cache's normal failure/backoff path handles it. Tokens and bodies are
    never logged.
    """
    from local_operator.i18n.keys import providers_radient as kr
    from local_operator.i18n.messages import render_resolved

    if not secret:
        return None
    try:
        response = await client.get(
            RADIENT_API_URL + "/me/spend/series?rollup=hourly&hours=840",
            headers={**_bearer(secret), **radient_client_headers()},
            timeout=10,
            follow_redirects=False,
        )
        if response.status_code != 200:
            logger.debug("radient spend series returned status %s", response.status_code)
            return None
        payload = response.json()
    except (httpx.HTTPError, ValueError):
        logger.debug("radient spend series request failed", exc_info=True)
        return None
    result = payload.get("result") if isinstance(payload, dict) else None
    if not _valid_usd_series_result(result) or result.get("scope") not in ("api_key", "account"):
        return None
    server_scope = result["scope"]
    # Branch row identity on server scope: a non-OAuth token resolved at account
    # scope must never wear "Key spend" above an account-scope run-rate hint.
    is_account = server_scope == "account"
    pair = await _radient_spend_row_and_rate(
        result,
        row_id="radient:user-spend" if is_account else "radient:key-spend",
        label=render_resolved(kr.usage_user_spend() if is_account else kr.usage_key_spend()),
        run_scope="account" if is_account else "key",
    )
    if pair is None:
        return None
    row, run_rate = pair
    return UsageReport(
        provider="radient",
        limits=[row],
        spend_run_rate=run_rate,
    )


async def fetch_radient_balance(client: httpx.AsyncClient, access_token: str) -> UsageReport | None:
    """Read real credit without activating or reconciling tunnel subscriptions.

    Resolve the current account with /me before using its tenant-scoped billing
    endpoint. These two existing read endpoints work even when tunnels are off.
    The usage cache is informational; enrollment rechecks its exact login with
    ``lop tunnel billing --json`` immediately before any setup mutation.

    Also fetches the signed-in user's OWN account spend series
    (``/me/spend/series`` with a personal JWT filters by the human ``account_id``
    on `agent-server`, NEVER ``tenant_id`` org spend). That second request is
    strictly additive and best-effort: a non-200 (e.g. 404 before `agent-server`
    deploys) or malformed payload leaves the original `radient:balance` row and
    ``UsageReport`` semantics untouched.

    ``billing_mode`` on the credits read names a postpaid or comp tenant, whose
    usage is not funded from the prepaid balance. For them the USD
    ``radient:balance`` row is dropped (leftover prepaid credit is not what pays
    for the next request) and one unlimited ``UsageLimit`` row takes its place —
    the exact shape ``usage_health`` reads healthy — while the spend row stays
    exactly as it is for every tenant. Any other mode — absent on an older
    backend, corrupt, or ``prepaid`` — keeps today's balance path unchanged.
    """

    async def read(path: str) -> dict[str, Any] | None:
        try:
            response = await client.get(
                RADIENT_API_URL + path,
                headers={**_bearer(access_token), **radient_client_headers()},
                timeout=10,
                follow_redirects=False,
            )
            if response.status_code != 200:
                return None
            payload = response.json()
        except (httpx.HTTPError, ValueError):
            return None
        result = payload.get("result") if isinstance(payload, dict) else None
        return result if isinstance(result, dict) else None

    me = await read("/me")
    account = me.get("account") if me else None
    if not isinstance(account, dict):
        return None
    tenant = account.get("tenant_id")
    if not isinstance(tenant, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,128}", tenant):
        return None
    credits_res, series_res = await asyncio.gather(
        read(f"/tenants/{tenant}/billing/credits"),
        read("/me/spend/series?rollup=hourly&hours=840"),
        return_exceptions=True,
    )
    credits = credits_res if isinstance(credits_res, dict) else None
    mode = unlimited_mode(credits)
    raw = credits.get("balance") if credits else None
    balance = None if isinstance(raw, bool) else _num(raw)
    if not mode and balance is None:
        return None

    from local_operator.i18n.keys import providers_radient as kr
    from local_operator.i18n.messages import render_resolved

    limits: list[UsageLimit] = []
    if mode:
        # The row `usage_health` reads healthy from (design §6.3 M2): a paid
        # fallback that is explicitly available and unlimited, with no
        # denominator so `fraction()` is None and no meter percentage is
        # invented, tier empty and shared so no tier cap applies. The label
        # names how the tenant is billed instead of quoting a balance.
        limits.append(
            UsageLimit(
                id="radient:unlimited",
                label=render_resolved(
                    kr.usage_metered_label() if mode == POSTPAID else kr.usage_complimentary_label()
                ),
                amount=UsageAmount(),
                window="lifetime",
                paid_fallback=True,
                available=True,
                unlimited=True,
                shared=True,
            )
        )
    elif balance is not None:
        limits.append(
            UsageLimit(
                id="radient:balance",
                label=render_resolved(kr.usage_credit_balance()),
                amount=UsageAmount(remaining=balance),
                window="lifetime",
                status="ok" if balance > 0 else "exhausted",
                shared=True,
            )
        )
    if not limits:
        # Nothing left to report: the existing "no data" path returns None
        # rather than an empty UsageReport.
        return None
    run_rate: SpendRunRate | None = None
    if isinstance(series_res, dict) and _valid_usd_series_result(series_res):
        if series_res.get("scope") == "account":
            pair = await _radient_spend_row_and_rate(
                series_res,
                row_id="radient:user-spend",
                label=render_resolved(kr.usage_user_spend()),
                run_scope="account",
            )
            if pair is not None:
                limits.append(pair[0])
                run_rate = pair[1]
    else:
        logger.debug("radient spend series unavailable; returning credit balance only")

    return UsageReport(
        provider="radient",
        limits=limits,
        spend_run_rate=run_rate,
    )


async def fetch_deepseek_balance(client: httpx.AsyncClient, api_key: str) -> UsageReport | None:
    """DeepSeek account balance from the key the registry already stores.

    DeepSeek returns one entry per currency, so the currency is part of the limit
    id rather than assumed: a CNY balance rendered as USD would be wrong by roughly
    a factor of seven. ``is_available`` is the provider's own "can this account
    still serve requests" flag and is worth surfacing, because a zero balance and a
    suspended account look identical in the numbers alone.

    Every row carries an EXPLICIT status. A balance-only amount has no
    denominator, so ``UsageAmount.status()`` can only ever answer ``unknown``
    for it — which rendered a number the endpoint had just reported as a
    number we do not have (hollow mark) and tallied it in the footer as "not
    reported". The account flag and the sign of the total are the two facts
    that decide whether this wallet can pay for the next request, and they are
    what the status is derived from here. Same shape
    :func:`fetch_radient_balance` already uses.
    """
    payload = await _get_json(client, DEEPSEEK_BALANCE_URL, _bearer(api_key))
    if payload is None:
        return None
    infos = payload.get("balance_infos")
    if not isinstance(infos, list):
        return None
    # Strictly a JSON ``false``, and that IS a behaviour change for the other
    # falsy values: the old truthiness test read ``null``, ``0`` and ``""`` as
    # unavailable, so a schema change that started sending any of them reddened
    # every row of a healthy account. Only the documented boolean decides now;
    # a missing key or a non-boolean stays fail-open.
    available = payload.get("is_available") is not False
    limits: list[UsageLimit] = []
    for item in infos:
        if not isinstance(item, dict):
            continue
        total = _num(item.get("total_balance"))
        if total is None:
            continue
        currency = str(item.get("currency") or "").upper() or "USD"
        limits.append(
            UsageLimit(
                id=f"deepseek:balance:{currency.lower()}",
                label=f"Balance ({currency})",
                # `unit` is the renderer's vocabulary, not the vendor's: only USD
                # has a symbol here, so a CNY balance is reported unitless with the
                # currency in the label rather than mislabelled as dollars.
                amount=UsageAmount(remaining=total, unit="usd" if currency == "USD" else "unknown"),
                window="lifetime",
                # `exhausted` is what the PANEL reads; it is not failover's
                # signal. `usage_health` (the router, reached from `failover.py`
                # and `auth_store.py`) reads `amount`, `shared` and `tier` and
                # never `status`, so a funded-but-suspended account is drawn dead
                # here and still routes normally. The display can afford to be
                # blunt about a wallet that cannot pay; the router cannot.
                status="ok" if available and total > 0 else "exhausted",
                detail=_deepseek_split(item, currency),
            )
        )
    if not limits:
        return None
    notes = None if available else "account not available for requests"
    report = UsageReport(provider="deepseek", limits=limits, notes=notes)
    usd_balances = [
        lim.amount.remaining
        for lim in limits
        if lim.amount.unit == "usd"
        and lim.amount.remaining is not None
        and math.isfinite(lim.amount.remaining)
        and lim.amount.remaining >= 0
    ]
    if usd_balances:
        report.spend_run_rate = await _safe_balance_run_rate(
            "deepseek", api_key, report.fetched_at, usd_balances[0]
        )
    return report


def _deepseek_split(item: dict[str, Any], currency: str) -> str:
    """``100.00 USD paid · 20.00 USD granted`` for one balance entry.

    The vendor reports the total as the sum of a topped-up part the user bought
    and a granted part that was given and EXPIRES, which is why the split is
    worth a line: the same ``120.00 USD left`` means something different
    depending on how much of it is dated promotional credit.

    The currency is repeated on each number rather than factored out, because
    the row above states it only in its label — a CNY amount is deliberately
    unitless in ``amount.unit`` (see the fetcher), so this line is the only
    place a number and its currency appear together.

    Built from whichever parts parsed: a body carrying neither field produces
    no line at all rather than an empty scaffold.
    """
    parts = [
        (_num(item.get("topped_up_balance")), "paid"),
        (_num(item.get("granted_balance")), "granted"),
    ]
    return " · ".join(
        f"{value:.2f} {currency} {name}" for value, name in parts if value is not None
    )


#: Z.AI's coding-plan quota endpoint. Lives on the API host but OUTSIDE the
#: `/api/coding/paas/v4` inference prefix, so it is spelled absolutely here
#: rather than derived from the provider's ``base_url``.
ZAI_QUOTA_URL = "https://api.z.ai/api/monitor/usage/quota/limit"


def _is_zai_chat_model(code: str) -> bool:
    """Whether a ``usageDetails`` code names a GLM chat model.

    A SHAPE test rather than a lookup against the shipped catalogue, and the
    distinction is the whole point: every id in ``glm_models`` already starts
    with ``glm``, so a registry check would answer nothing the prefix does not
    while dragging ``model.registry`` (~300 ms cold) onto a path that runs
    inside a quota parse. What the prefix buys is the ids that do NOT exist
    yet — a model launched after this release must not be mistaken for a
    feature code.

    Case-folded because the codes are vendor strings, not identifiers we mint,
    and ``GLM-6`` naming a model while ``glm-6`` does not would be a
    classification that turns on capitalisation.

    The known feature codes (``search-prime``, ``web-reader``, ``zread``) share
    no prefix with the model family, so the test is unambiguous today; it is
    the tie-break for unknown codes that matters, and it resolves them to
    "feature", which fails toward leaving the account cap alone.
    """
    return code.strip().lower().startswith("glm")


#: The `unit` enum Z.AI uses to describe a quota window's period. Only the
#: values observed on live coding-plan accounts are mapped; anything else falls
#: through to a generic label rather than being guessed at, because mislabelling
#: a monthly cap as hourly would make an exhausted plan look like it resets soon.
#:
#: Only the NAME is carried. An earlier revision paired each unit with a
#: duration in seconds, which nothing read: the reset time arrives as an
#: absolute ``nextResetTime`` from the vendor, so a locally derived window
#: length would be a second, unreconciled answer to a question already
#: answered — and the one that drifts if a window is redefined.
_ZAI_WINDOW_UNITS: dict[int, str] = {
    3: "hour",
    4: "day",
    5: "month",
    6: "week",
}


def _zai_window(item: dict[str, Any]) -> tuple[str, int | None]:
    """``(window_label, resets_at_ms)`` for one Z.AI limit row.

    ``unit`` names the period and ``number`` how many of them, so a 5-hour
    window arrives as ``unit=3, number=5``. ``nextResetTime`` is epoch
    milliseconds on live payloads, but is accepted in seconds too and
    disambiguated by magnitude, matching how the other fetchers here treat
    ambiguous vendor timestamps.
    """
    # `_num` rather than a bare cast on EVERY field, including the ones read
    # only to build a label: a quota fetcher must never raise (the caller drops
    # a None report, but an exception escapes to the UI), and `int()` is the
    # trap — `json.loads` accepts bare NaN/Infinity and an oversized integer,
    # all of which blow up on conversion rather than returning something odd.
    # `_num` rejects both the unconvertible and the non-finite, so anything that
    # reaches an `int()` below is already known-safe. Strings are coerced too,
    # since a vendor that starts quoting `"unit": "3"` would otherwise silently
    # lose the window name while still reporting the numbers.
    count = _num(item.get("number")) or 1
    unit = _num(item.get("unit"))
    mapped = _ZAI_WINDOW_UNITS.get(int(unit)) if unit is not None else None
    label = "quota" if mapped is None else f"{int(count)} {mapped}"
    reset = _num(item.get("nextResetTime"))
    resets_ms: int | None = None
    if reset is not None and reset > 0:
        resets_ms = int(reset if reset > 1_000_000_000_000 else reset * 1000)
    return label, resets_ms


async def fetch_zai_quota(client: httpx.AsyncClient, api_key: str) -> UsageReport | None:
    """Z.AI GLM Coding Plan quota from the monitor endpoint.

    Two row types share one payload and mean different things:

    - ``TOKENS_LIMIT`` is the token allowance for a rolling window. On live
      coding-plan accounts these rows carry ONLY ``percentage`` — no absolute
      used/limit/remaining — so the report is built from the fraction and the
      unit is ``percent``. Inventing token counts from a percentage would put a
      fabricated number in front of the user.
    - ``TIME_LIMIT`` is a REQUEST allowance despite the name. Its ``usage`` field
      is the LIMIT and ``currentValue`` is the amount consumed — inverted
      relative to every other vendor here, which is the trap worth naming.

    A ``TIME_LIMIT`` row whose ``usageDetails`` name NO chat model is the
    separate Zread feature bucket rather than the account-wide request cap, so
    it is tagged as a tier and NOT marked shared: exhausting it stops those
    tools, not the plan. The test is spelled in the negative on purpose — see
    the note at the classification site.
    """
    payload = await _get_json(client, ZAI_QUOTA_URL, _bearer(api_key))
    if payload is None:
        return None
    # The envelope reports business-level failure with a 200, so an unsuccessful
    # body is not a usable report even though the transport succeeded.
    if payload.get("success") is not True:
        return None
    data = payload.get("data")
    if not isinstance(data, dict):
        return None
    rows = data.get("limits")
    if not isinstance(rows, list):
        return None

    limits: list[UsageLimit] = []
    for item in rows:
        if not isinstance(item, dict):
            continue
        row_type = item.get("type")
        window, resets_ms = _zai_window(item)
        percentage = _num(item.get("percentage"))
        used = _num(item.get("currentValue"))
        limit_value = _num(item.get("usage"))
        remaining = _num(item.get("remaining"))

        if row_type == "TOKENS_LIMIT":
            if percentage is None and used is None:
                continue
            amount = UsageAmount(
                used=used,
                limit=limit_value,
                remaining=remaining,
                used_fraction=(
                    min(max(percentage / 100.0, 0.0), 1.0) if percentage is not None else None
                ),
                # Absolute token counts are absent on coding-plan rows, so the
                # renderer is told to speak in percent unless the vendor gave
                # real numbers to show.
                unit="tokens" if limit_value else "percent",
            )
            limits.append(
                UsageLimit(
                    id=f"zai:tokens:{window.replace(' ', '')}",
                    label=f"Token quota ({window})",
                    amount=amount,
                    window=window,
                    resets_at_ms=resets_ms,
                    shared=True,
                )
            )
        elif row_type == "TIME_LIMIT":
            details = item.get("usageDetails")
            codes = (
                {
                    str(d.get("modelCode"))
                    for d in details
                    if isinstance(d, dict) and d.get("modelCode")
                }
                if isinstance(details, list)
                else set()
            )
            # A row is the feature bucket when its breakdown lists NO chat
            # model — the question is asked in the negative deliberately.
            #
            # Every positive formulation is a maintenance dependency on a vendor
            # enum, and each fails the moment that enum moves. Requiring all
            # known feature codes breaks when Z.AI renames one; requiring the
            # listed codes to be a SUBSET of the known ones breaks on a rename
            # AND on an addition (a new tool code is not in our set, so the row
            # stops looking like a feature bucket). Both fail in the direction
            # that stops work: the row is reclassified as the account-wide cap
            # with ``shared=True``, `usage_health` applies it to EVERY model,
            # and a user with most of their token quota intact is told the
            # account is depleted because the vendor shipped a new tool.
            # Matching ANY known code fails the other way instead, demoting a
            # genuine account cap that merely mentions a feature into a tier.
            #
            # Chat model ids are the stable property: the account-wide request
            # cap is denominated in them, and a feature bucket never lists one.
            # So an unrecognised code is read as a new FEATURE rather than a new
            # model, which keeps a renamed or added tool inside the tier and
            # leaves the account cap alone. An empty breakdown is not a feature
            # bucket.
            is_feature = bool(codes) and not any(_is_zai_chat_model(code) for code in codes)
            if percentage is None and used is None:
                continue
            amount = UsageAmount(
                used=used,
                limit=limit_value,
                remaining=remaining,
                used_fraction=(
                    min(max(percentage / 100.0, 0.0), 1.0) if percentage is not None else None
                ),
                unit="requests" if limit_value else "percent",
            )
            limits.append(
                UsageLimit(
                    id=(
                        f"zai:features:zread:{window.replace(' ', '')}"
                        if is_feature
                        else f"zai:requests:{window.replace(' ', '')}"
                    ),
                    # "Zread quota", not "Zread feature quota": the usage
                    # panel caps its label column at 24 cells (a third of the
                    # panel's own 76-cell maximum), so the longer form truncated
                    # mid-parenthesis at EVERY terminal width and the window was
                    # unreachable — the only row on the panel that could not say
                    # which period it resets over. The word "feature" is the
                    # redundant one: the tier indent and the dimmed label ramp
                    # already say this is not the account-wide cap.
                    #
                    # The bucket covers the non-chat tools together (today:
                    # search-prime, web-reader, zread), so the label names one
                    # member of a set. Kept because "Zread" is the name Z.AI's
                    # own plan page gives this allowance, so it is the word a
                    # user will recognise from their dashboard.
                    label=("Zread quota" if is_feature else "Request quota") + f" ({window})",
                    amount=amount,
                    window=window,
                    resets_at_ms=resets_ms,
                    tier="zread" if is_feature else "",
                    shared=not is_feature,
                )
            )

    # Two rows of the same type and window collide on a generated id, and a
    # duplicate id renders as two identical panel rows that disagree about
    # nothing — the same defensive dedupe `fetch_xai_oauth` applies, for the
    # same reason: the id is derived from vendor fields, so uniqueness is the
    # vendor's promise rather than ours. First occurrence wins.
    seen: set[str] = set()
    limits = [limit for limit in limits if not (limit.id in seen or seen.add(limit.id))]
    if not limits:
        return None
    level = data.get("level")
    notes = f"coding plan: {level}" if isinstance(level, str) and level else None
    return UsageReport(provider="zai", limits=limits, notes=notes)


def _parse_iso_ms(value: Any) -> int | None:
    """An ISO-8601 timestamp as epoch ms, or None when it is not one.

    Anthropic sends ``2026-08-12T03:59:59.196163+00:00``. ``fromisoformat``
    handles that on 3.11+; the ``Z`` suffix other vendors use is rewritten
    because 3.11's parser rejects it outright rather than treating it as UTC.
    """
    if not isinstance(value, str) or not value.strip():
        return None
    text = value.strip()
    if text.endswith(("Z", "z")):
        text = text[:-1] + "+00:00"
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return int(parsed.timestamp() * 1000)


def _anthropic_bucket(value: Any) -> tuple[float, int | None] | None:
    """``(utilization_percent, resets_at_ms)`` from one Anthropic usage bucket.

    The bucket is ``{"utilization": 2.0, "resets_at": "..."}``. It is ``None``
    for every window the account does not have, which is most of them — the
    payload lists a dozen internal codenames (``tangelo``, ``nimbus_quill``,
    ``omelette_promotional``) alongside the two real ones, so "absent" has to be
    ordinary rather than exceptional.

    A bucket with no ``utilization`` is dropped rather than reported as zero:
    Anthropic sends ``resets_at``-only buckets, and rendering those as an empty
    bar says "you have used nothing" when the truth is "nothing was said".
    """
    if not isinstance(value, dict):
        return None
    utilization = _num(value.get("utilization"))
    if utilization is None:
        return None
    return utilization, _parse_iso_ms(value.get("resets_at"))


def _anthropic_live_five_hour(
    bucket: tuple[float, int | None] | None,
) -> tuple[float, int | None] | None:
    """The five-hour bucket, or ``None`` when it describes no running window.

    Anthropic removed the five-hour window for verified Ultra accounts
    (support.claude.com/en/articles/17728952; payload measured 2026-10-30),
    but the usage endpoint did not drop the key: measured live on verified
    Ultra accounts it
    still sends ``five_hour: {"utilization": 0.0, "resets_at": null, ...}`` and
    a ``limits[]`` ``session`` entry at ``percent: 0`` with ``resets_at: null``
    and ``is_active: false``. The payload carries no plan, tier or verification
    field to key on, and the Help Center's own rule is visual — "no Current
    session bar means verified" — so the shape itself is the signal: zero
    utilization AND no reset is "not reported".

    Rendering that bucket as a "5 hour 0%" row shows a window that does not
    exist, and worse, a measured window with no reset makes
    ``account_policy.reset_candidate`` call a stale report "unknown" instead of
    letting the exhausted weekly window bind — so failover could re-pick a
    weekly-depleted account.

    Tradeoff: an idle Max (or unverified Ultra) account, whose window has not
    started yet, reports the same 0%/no-reset shape and loses its 0% row until
    a request opens the window. That row carried no constraint information —
    nothing used, nothing to wait for. Non-zero utilization is always kept,
    even without a reset, and so is any bucket that names a reset.

    Edge consequence: a payload whose ONLY window is the idle five-hour bucket
    (no weekly, model-scoped or extra-usage data) now yields no report at all —
    ``/usage`` shows the account as unavailable and ``reset_candidate`` reads
    it as ``unknown`` rather than ``healthy``. Accepted because no current plan
    sends that shape, ``unknown`` still routes through the neutral tie pool,
    and a 0%/no-reset bucket proves no headroom anyway.
    """
    if bucket is None:
        return None
    utilization, resets_at_ms = bucket
    if utilization == 0 and resets_at_ms is None:
        return None
    return bucket


def _anthropic_limit(
    limit_id: str,
    label: str,
    bucket: tuple[float, int | None] | None,
    *,
    window: str,
    tier: str = "",
    shared: bool = False,
) -> UsageLimit | None:
    """One Anthropic window as a ``UsageLimit``, or None when not reported.

    Utilization arrives as a PERCENT (``100.0`` means the cap is reached), so it
    is carried as ``used`` against a limit of 100 with the fraction stated
    explicitly. Deriving the fraction from used/limit alone would work here, but
    stating it removes any doubt about whether ``2.0`` meant 2% or 200%.
    """
    if bucket is None:
        return None
    utilization, resets_ms = bucket
    clamped = max(0.0, min(100.0, utilization))
    return UsageLimit(
        id=limit_id,
        label=label,
        amount=UsageAmount(
            used=clamped,
            limit=100.0,
            remaining=100.0 - clamped,
            used_fraction=clamped / 100.0,
            unit="percent",
        ),
        window=window,
        resets_at_ms=resets_ms,
        tier=tier,
        shared=shared,
    )


def _anthropic_scoped_weekly(raw_limits: Any) -> list[UsageLimit]:
    """Per-model weekly caps from the generic ``limits[]`` array.

    As of mid-2026 Anthropic returns ``null`` for the legacy ``seven_day_opus`` /
    ``seven_day_sonnet`` buckets and publishes model-scoped caps only here, as
    ``kind: "weekly_scoped"`` entries naming the family in
    ``scope.model.display_name``. Reading only the legacy keys is why every
    per-model row vanished.

    ``is_active`` is deliberately ignored. Live payloads mark only the currently
    BINDING limit active — this account's 100% weekly row is active while its 2%
    session row is not — so filtering on it would hide every window except the
    one already blocking, which is the opposite of what a usage view is for.
    """
    limits: list[UsageLimit] = []
    seen: set[str] = set()
    if not isinstance(raw_limits, list):
        return limits
    for item in raw_limits:
        if not isinstance(item, dict) or item.get("kind") != "weekly_scoped":
            continue
        scope = item.get("scope")
        model = scope.get("model") if isinstance(scope, dict) else None
        display = model.get("display_name") if isinstance(model, dict) else None
        if not isinstance(display, str) or not display.strip():
            continue
        name = display.strip()
        slug = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")
        if not slug or slug in seen:
            continue
        seen.add(slug)
        percent = _num(item.get("percent"))
        if percent is None:
            continue
        limit = _anthropic_limit(
            f"anthropic:7d:{slug}",
            f"7 day ({name})",
            (percent, _parse_iso_ms(item.get("resets_at"))),
            window="7 day",
            tier=slug,
        )
        if limit is not None:
            limits.append(limit)
    return limits


def _anthropic_money(value: Any) -> float | None:
    """A ``{amount_minor, exponent, currency}`` object as whole units of USD.

    Minor units with an explicit exponent, so ``20000`` at exponent 2 is
    ``$200.00``. A non-USD currency returns None rather than a number wearing the
    wrong symbol.
    """
    if not isinstance(value, dict):
        return None
    minor = value.get("amount_minor")
    exponent = value.get("exponent")
    if not isinstance(minor, int) or not isinstance(exponent, int):
        return None
    if minor < 0 or exponent < 0:
        return None
    currency = value.get("currency")
    if currency is not None and str(currency).upper() != "USD":
        return None
    return minor / (10**exponent)


def _anthropic_extra_usage(payload: dict[str, Any]) -> UsageLimit | None:
    """The pay-as-you-go credit meter that tops up an exhausted plan.

    Two shapes exist. The newer ``spend`` object uses minor units; the older
    ``extra_usage`` uses ``used_credits`` with ``decimal_places``. ``spend`` wins
    when present because it is what current accounts get.

    Reported ONLY when the account has extra usage enabled. A disabled meter is
    a $0.00/$200.00 row that reads as spare headroom the account cannot actually
    draw on — this account has exactly that, ``enabled: false`` with a
    ``disabled_reason`` — so it becomes a note instead of a bar.
    """
    spend = payload.get("spend")
    if isinstance(spend, dict):
        if spend.get("enabled") is not True:
            return None
        used = _anthropic_money(spend.get("used"))
        if used is None:
            return None
        cap = _anthropic_money(spend.get("limit"))
        return UsageLimit(
            id="anthropic:extra",
            label="Extra usage",
            amount=UsageAmount(
                used=used,
                limit=cap if cap and cap > 0 else None,
                remaining=(cap - used) if cap and cap > 0 else None,
                unit="usd",
            ),
            window="1 month",
            paid_fallback=True,
            available=(cap is not None and cap > 0)
            or ("limit" in spend and spend["limit"] is None),
            unlimited=("limit" in spend and spend["limit"] is None),
            supersedes_tiers=True,
        )
    extra = payload.get("extra_usage")
    if not isinstance(extra, dict) or extra.get("is_enabled") is not True:
        return None
    places = extra.get("decimal_places", 2)
    # Reject invalid precision before exponentiation: a malformed vendor object
    # must neither grant uncapped spend nor overflow the float normalization.
    if type(places) is not int or not 0 <= places <= 308:
        return None
    used = _num(extra.get("used_credits"))
    if used is None or used < 0 or isinstance(extra.get("used_credits"), bool):
        return None
    monthly = _num(extra.get("monthly_limit"))
    if isinstance(extra.get("monthly_limit"), bool):
        return None
    divisor = 10**places
    # Both legacy amounts are minor units; scaling only the cap falsely
    # exhausts an account with $12.50 used of $100.00 at 1250% utilization.
    used /= divisor
    cap = monthly / divisor if monthly and monthly > 0 else None
    return UsageLimit(
        id="anthropic:extra",
        label="Extra usage",
        amount=UsageAmount(
            used=used,
            limit=cap,
            remaining=(cap - used) if cap else None,
            unit="usd",
        ),
        window="1 month",
        paid_fallback=True,
        available=(cap is not None and cap > 0)
        or ("monthly_limit" in extra and extra["monthly_limit"] is None),
        unlimited=("monthly_limit" in extra and extra["monthly_limit"] is None),
        supersedes_tiers=True,
    )


def _anthropic_notes(payload: dict[str, Any]) -> str | None:
    """Why the extra-usage meter is off, when it is off and would have shown.

    An account sitting at 100% weekly with no visible credit meter looks like a
    dead end; naming the reason ("extra usage disabled — out of credits") is the
    difference between a user waiting for a reset they cannot avoid and one
    buying credits they did not know existed.
    """
    for key in ("spend", "extra_usage"):
        section = payload.get(key)
        if not isinstance(section, dict):
            continue
        enabled = section.get("enabled") if key == "spend" else section.get("is_enabled")
        if enabled is True or enabled is None:
            continue
        reason = section.get("disabled_reason")
        if isinstance(reason, str) and reason.strip():
            return f"extra usage disabled — {reason.strip().replace('_', ' ')}"
        return "extra usage disabled"
    return None


async def fetch_anthropic_oauth(client: httpx.AsyncClient, access_token: str) -> UsageReport | None:
    """Anthropic subscription usage (7d windows, model-scoped tiers, and the
    5h window where the account reports one).

    The response reports each window as a ``utilization`` PERCENT inside a
    ``{"utilization": ..., "resets_at": ...}`` bucket. This fetcher previously
    looked for ``used``/``limit`` keys that the endpoint has never sent, so every
    bucket was skipped, ``limits`` came back empty, and the report was dropped —
    ``/usage`` said "no usage data" for an account whose weekly window was at
    100%. Verified against the live endpoint: a 200 with full data rendered
    nothing.

    The generic ``limits[]`` array is read for the model-scoped weekly caps only.
    Its ``session`` and ``weekly_all`` entries duplicate ``five_hour`` and
    ``seven_day``, so they are a FALLBACK for when the named buckets are absent
    rather than extra rows — reading both unconditionally listed every window
    twice.

    The five-hour window is not universal: verified Ultra accounts have none,
    and the endpoint reports that as an idle 0%/no-reset bucket rather than
    omitting it (see ``_anthropic_live_five_hour``), so no ``anthropic:5h`` row
    is emitted for it. An idle Max or unverified-Ultra account, whose window
    has not started yet, sends the same shape and likewise gets no row, so a
    missing ``anthropic:5h`` row does not by itself mean verified Ultra.
    """
    payload = await _get_json(client, ANTHROPIC_USAGE_URL, _bearer(access_token))
    if payload is None:
        return None

    raw_limits = payload.get("limits")
    by_kind: dict[str, tuple[float, int | None]] = {}
    if isinstance(raw_limits, list):
        for item in raw_limits:
            if not isinstance(item, dict):
                continue
            kind = item.get("kind")
            percent = _num(item.get("percent"))
            if not isinstance(kind, str) or kind in by_kind or percent is None:
                continue
            by_kind[kind] = (percent, _parse_iso_ms(item.get("resets_at")))

    # Filter both sources: a verified Ultra account reports the idle shape in
    # ``five_hour`` AND in the ``session`` entry, so falling back unfiltered
    # would resurrect the row the bucket check just dropped.
    five_hour = _anthropic_live_five_hour(
        _anthropic_bucket(payload.get("five_hour"))
    ) or _anthropic_live_five_hour(by_kind.get("session"))
    seven_day = _anthropic_bucket(payload.get("seven_day")) or by_kind.get("weekly_all")

    candidates = [
        _anthropic_limit("anthropic:5h", "5 hour", five_hour, window="5 hour", shared=True),
        _anthropic_limit("anthropic:7d", "7 day", seven_day, window="7 day", shared=True),
        _anthropic_limit(
            "anthropic:7d:opus",
            "7 day (Opus)",
            _anthropic_bucket(payload.get("seven_day_opus")),
            window="7 day",
            tier="opus",
        ),
        _anthropic_limit(
            "anthropic:7d:sonnet",
            "7 day (Sonnet)",
            _anthropic_bucket(payload.get("seven_day_sonnet")),
            window="7 day",
            tier="sonnet",
        ),
    ]
    limits = [limit for limit in candidates if limit is not None]
    seen_tiers = {limit.tier for limit in limits if limit.tier}
    limits.extend(
        limit for limit in _anthropic_scoped_weekly(raw_limits) if limit.tier not in seen_tiers
    )
    extra = _anthropic_extra_usage(payload)
    if extra is not None:
        limits.append(extra)

    if not limits:
        return None
    return UsageReport(
        provider="anthropic",
        limits=limits,
        notes=_anthropic_notes(payload),
    )


def _window_label(seconds: float | None, fallback: str) -> str:
    """``5 hour`` / ``7 day`` from a window length in seconds.

    The endpoint quotes the window as a DURATION (``17940`` seconds is the five
    hour window, a minute short) rather than as a name, so the label is rounded
    from it. Anything under a day reads in hours, at or above in days — the two
    units ChatGPT plans actually use.
    """
    if seconds is None or seconds <= 0:
        return fallback
    if seconds >= 86_400:
        days = round(seconds / 86_400)
        return f"{days} day"
    hours = max(1, round(seconds / 3600))
    return f"{hours} hour"


def _openai_window(raw: Any, now_ms: float) -> tuple[float | None, str, int | None] | None:
    """``(used_percent, window_label, resets_at_ms)`` from one Codex window.

    Two reset encodings exist and both appear in live payloads: an absolute
    ``reset_at`` (seconds OR milliseconds — disambiguated by magnitude, since a
    seconds value large enough to be confused with ms is a year past 33000) and a
    relative ``reset_after_seconds``. A window with neither, and no percentage,
    is not a window.
    """
    if not isinstance(raw, dict):
        return None
    used = _num(raw.get("used_percent"))
    seconds = _num(raw.get("limit_window_seconds"))
    resets_ms: int | None = None
    reset_at = _num(raw.get("reset_at"))
    if reset_at is not None and reset_at > 0:
        resets_ms = int(reset_at if reset_at > 1_000_000_000_000 else reset_at * 1000)
    else:
        after = _num(raw.get("reset_after_seconds"))
        if after is not None and after > 0:
            resets_ms = int(now_ms + after * 1000)
    if used is None and resets_ms is None:
        return None
    return used, _window_label(seconds, "window"), resets_ms


def _openai_limit(
    limit_id: str,
    label: str,
    parsed: tuple[float | None, str, int | None] | None,
    *,
    tier: str = "",
    shared: bool = False,
) -> UsageLimit | None:
    """One Codex window as a ``UsageLimit``, or None when not reported."""
    if parsed is None:
        return None
    used, window, resets_ms = parsed
    if used is None:
        return None
    clamped = max(0.0, min(100.0, used))
    return UsageLimit(
        id=limit_id,
        label=label if label else window,
        amount=UsageAmount(
            used=clamped,
            limit=100.0,
            remaining=100.0 - clamped,
            used_fraction=clamped / 100.0,
            unit="percent",
        ),
        window=window,
        resets_at_ms=resets_ms,
        tier=tier,
        shared=shared,
    )


def _openai_extra_slug(entry: dict[str, Any]) -> tuple[str, str]:
    """``(slug, display_name)`` for one ``additional_rate_limits`` entry.

    ``codex_bengalfox`` is the internal codename for the Spark model; the entry
    also carries the customer-facing ``limit_name``, so the slug is normalised
    to ``spark`` while the label keeps whatever OpenAI called it.
    """
    limit_name = str(entry.get("limit_name") or "").strip()
    metered = str(entry.get("metered_feature") or "").strip()
    probe = f"{limit_name} {metered}".lower()
    if "spark" in probe or "bengalfox" in probe:
        return "spark", limit_name or "Spark"
    source = (metered or limit_name or "extra").lower()
    slug = re.sub(r"[^a-z0-9]+", "-", re.sub(r"^codex[-_]", "", source)).strip("-") or "extra"
    return slug, limit_name or slug.replace("-", " ").title()


def _openai_credit_estimates(credits: dict[str, Any], unlimited: bool) -> tuple[str, str]:
    """Localized extra-credit message estimates as ``(detail, detail_hint)``.

    WHAM's ``approx_local_messages`` / ``approx_cloud_messages`` are ``[low, high]``
    min–max ranges of how many messages the remaining extra-credit balance can
    buy (low = heavier per-message cost, high = lighter), NOT ``used/limit`` pairs
    — joining them with ``/`` made ``[0, 0]`` read ``0/0`` ("0 out of zero") and
    made real ranges look like fractions. Zero-capacity bounds and unlimited-
    credit accounts carry no meaningful estimate, so they emit no line at all.
    """
    if unlimited:
        return "", ""

    from local_operator.i18n.keys import providers_openai as ko
    from local_operator.i18n.messages import render_resolved

    parts: list[str] = []
    for key, kind in (("approx_local_messages", "local"), ("approx_cloud_messages", "cloud")):
        counts = credits.get(key)
        # ``type(n) is int`` (not ``isinstance``): ``True``/``False`` are ints in
        # Python and must never be read as a message count.
        if (
            not isinstance(counts, list)
            or len(counts) not in (1, 2)
            or not all(type(n) is int and n >= 0 for n in counts)
        ):
            continue
        lo, hi = min(counts), max(counts)
        if hi == 0:
            continue
        if kind == "local":
            msg = (
                ko.usage_est_local_one(count=lo)
                if lo == hi
                else ko.usage_est_local_range(low=lo, high=hi)
            )
        else:
            msg = (
                ko.usage_est_cloud_one(count=lo)
                if lo == hi
                else ko.usage_est_cloud_range(low=lo, high=hi)
            )
        parts.append(render_resolved(msg))
    if not parts:
        return "", ""
    return " · ".join(parts), render_resolved(ko.usage_credits_estimate_hint())


async def fetch_openai_oauth(
    client: httpx.AsyncClient,
    access_token: str,
    account_id: str | None = None,
    *,
    renew_bearer: RenewBearer | None = None,
) -> UsageReport | None:
    """OpenAI ChatGPT/Codex plan rate-limit windows.

    The windows are nested under ``rate_limit`` as ``primary_window`` and
    ``secondary_window``. This fetcher read top-level ``primary``/``secondary``
    keys that the endpoint does not send, so it never built a single limit and
    `/usage openai` reported nothing for a logged-in ChatGPT Pro account — the
    same failure as the Anthropic fetcher, one level of nesting deeper.

    ``additional_rate_limits`` carries the per-model caps (Spark). They are
    reported as TIER rows: like Anthropic's model-scoped weekly caps, an
    exhausted Spark window stops one model rather than the account, and merging
    the two is how a usable plan reads as a dead one.
    """
    headers = _bearer(access_token)
    headers["User-Agent"] = "LocalOperator/1.0"
    if account_id:
        headers["ChatGPT-Account-Id"] = account_id
    payload = await _get_json(client, OPENAI_WHAM_USAGE_URL, headers, renew_bearer=renew_bearer)
    if payload is None or (account_id and payload.get("account_id", account_id) != account_id):
        return None
    now_ms = time.time() * 1000

    limits: list[UsageLimit] = []
    rate_limit = payload.get("rate_limit")
    if isinstance(rate_limit, dict):
        for key in ("primary", "secondary"):
            limit = _openai_limit(
                f"openai:{key}",
                "",
                _openai_window(rate_limit.get(f"{key}_window"), now_ms),
                shared=True,
            )
            if limit is not None:
                limits.append(limit)

    extra = payload.get("additional_rate_limits")
    if isinstance(extra, list):
        for entry in extra:
            if not isinstance(entry, dict):
                continue
            nested = entry.get("rate_limit")
            if not isinstance(nested, dict):
                continue
            slug, display = _openai_extra_slug(entry)
            for key in ("primary", "secondary"):
                limit = _openai_limit(
                    f"openai:{slug}:{key}",
                    "",
                    _openai_window(nested.get(f"{key}_window"), now_ms),
                    tier=slug,
                )
                if limit is not None:
                    # The window names itself ("5 hour"); the tier says which
                    # model it counts, and without it two identical rows differ
                    # only by an id the user never sees.
                    limit.label = f"{limit.window} ({display})"
                    limits.append(limit)

    credits = payload.get("credits")
    spend = payload.get("spend_control")
    if isinstance(credits, dict):
        # WHAM's balance is decimal credits, not money. Message estimates are
        # advisory only; reset-credit counts are a different product entirely.
        balance = _num(credits.get("balance"))
        if isinstance(credits.get("balance"), bool) or (balance is not None and balance < 0):
            balance = None
        eligible = (
            credits.get("has_credits") is True
            and isinstance(credits.get("unlimited"), bool)
            and credits.get("overage_limit_reached") is False
            and isinstance(spend, dict)
            and spend.get("reached") is False
        )
        unlimited = credits.get("unlimited") is True
        detail, detail_hint = _openai_credit_estimates(credits, unlimited)
        from local_operator.i18n.keys import providers_openai as ko
        from local_operator.i18n.messages import render_resolved

        limits.append(
            UsageLimit(
                id="openai:credits",
                label=render_resolved(ko.usage_extra_credits()),
                amount=UsageAmount(remaining=balance, unit="credits"),
                paid_fallback=True,
                available=eligible,
                unlimited=unlimited,
                detail=detail,
                detail_hint=detail_hint,
                # No evidence that credits supersede additional Spark caps.
                supersedes_tiers=False,
            )
        )
    if not limits:
        return None
    plan = payload.get("plan_type")
    notes = f"plan: {plan}" if isinstance(plan, str) and plan.strip() else None
    reset_credits = payload.get("rate_limit_reset_credits")
    resets_available: int | None = None
    if isinstance(reset_credits, dict):
        raw_count = reset_credits.get("available_count")
        # EXACT type, not ``isinstance``: ``bool`` is an ``int`` in Python, and
        # ``"2"`` / ``2.0`` are plausible wire spellings of the same field. An
        # untrusted count reaches a button that SPENDS something, so anything
        # but a non-negative int reads as "not reported" and the surface simply
        # does not offer the action.
        if type(raw_count) is int and raw_count >= 0:
            resets_available = raw_count
    return UsageReport(
        provider="openai",
        limits=limits,
        notes=notes,
        resets_available=resets_available,
    )


@dataclass(frozen=True)
class ResetConsumeResult:
    """The outcome of ONE attempt to spend a ChatGPT usage-reset credit.

    ``outcome`` is the server's own vocabulary when it answered -- ``reset``,
    ``nothing_to_reset``, ``no_credit``, ``already_redeemed`` -- plus
    ``failed`` for everything this client could not establish.

    The distinction the caller needs is not success versus failure but SPENT
    versus UNKNOWN. Only ``reset`` proves a credit was used; ``failed`` may or
    may not have spent one (a timeout can hide a 200), so a retry must reuse
    the same ``redeem_request_id`` -- the server then answers
    ``already_redeemed`` instead of spending a second credit. ``detail`` is a
    short machine-ish cause (``HTTP 500``, an exception class name), safe to
    render in a confirmation dialog.
    """

    outcome: str
    windows_reset: int = 0
    detail: str = ""
    #: True when this ``failed`` was decided BEFORE anything was put on the
    #: wire -- no stored login, an ambiguous label, an unmintable token, a
    #: provider with no reset product. The credit certainly survived, so the
    #: panel must say "nothing was spent" rather than the unknown-outcome copy
    #: that a transport error earns. Only the caller that knows nothing was
    #: sent sets it; every transport/HTTP/parse failure leaves it False.
    refused: bool = False


#: The answer codes the consume endpoint is documented to return. Anything else
#: is a wire change, so it is reported as a failure with the code in ``detail``
#: rather than silently mapped onto a guess: misreading ``no_credit`` as
#: ``reset`` would tell the user a window was cleared when none was.
RESET_CONSUME_OUTCOMES = frozenset({"reset", "nothing_to_reset", "no_credit", "already_redeemed"})


async def consume_openai_reset_credit(
    client: httpx.AsyncClient,
    access_token: str,
    *,
    account_id: str | None,
    redeem_request_id: str,
) -> ResetConsumeResult:
    """Spend one usage-reset credit on this ChatGPT account. Never raises.

    Transport errors, a non-200, a body that is not JSON and an unknown answer
    code all come back as ``outcome="failed"`` with a short ``detail``. A
    raised exception would leave the caller unable to tell whether the credit
    went, and this runs behind a confirmation dialog -- the one place a
    traceback is not an acceptable answer.

    ``credit_id`` is deliberately omitted so the server picks which credit to
    spend: the usage payload only reports an account-wide COUNT, so naming one
    would need the per-credit details endpoint and a choice the panel has no
    information to make.
    """
    # The same header set the usage GET sends (see ``fetch_openai_oauth``): the
    # bearer, the account the credit belongs to, and a product User-Agent.
    headers = _bearer(access_token)
    headers["User-Agent"] = "LocalOperator/1.0"
    if account_id:
        headers["ChatGPT-Account-Id"] = account_id
    try:
        response = await client.post(
            OPENAI_WHAM_RESET_CONSUME_URL,
            headers=headers,
            json={"redeem_request_id": redeem_request_id},
            timeout=10.0,
        )
    except Exception as error:  # noqa: BLE001 -- a verdict, not a raise, is the contract
        return ResetConsumeResult(outcome="failed", detail=type(error).__name__)
    if response.status_code != 200:
        return ResetConsumeResult(outcome="failed", detail=f"HTTP {response.status_code}")
    try:
        payload = response.json()
    except ValueError:
        return ResetConsumeResult(outcome="failed", detail="unparseable response")
    if not isinstance(payload, dict):
        return ResetConsumeResult(outcome="failed", detail="unparseable response")
    code = payload.get("code")
    if not isinstance(code, str) or code not in RESET_CONSUME_OUTCOMES:
        # Bounded before it reaches a dialog: ``detail`` is rendered to the
        # user and an unknown code is untrusted input from the wire.
        return ResetConsumeResult(outcome="failed", detail=f"unexpected code: {str(code)[:40]!r}")
    windows = payload.get("windows_reset")
    windows_reset = windows if type(windows) is int and windows >= 0 else 0
    return ResetConsumeResult(outcome=code, windows_reset=windows_reset)


def _kimi_reset_ms(data: dict[str, Any], now_ms: float) -> int | None:
    """The reset instant from whichever key this Kimi object happens to use.

    The payload mixes snake_case and camelCase for the same field across nesting
    levels (``resetTime`` on a detail, ``reset_at`` elsewhere), and expresses it
    as an ISO string, an epoch, or a relative number of seconds. All are read
    here so the caller never has to know which shape it received.
    """
    for key in ("reset_at", "resetAt", "reset_time", "resetTime"):
        value = data.get(key)
        if isinstance(value, str) and value.strip():
            parsed = _parse_iso_ms(value)
            if parsed is not None:
                return parsed
        elif isinstance(value, (int, float)):
            return int(value if value > 1_000_000_000_000 else value * 1000)
    for key in ("reset_in", "resetIn", "ttl"):
        seconds = _num(data.get(key))
        if seconds is not None and seconds > 0:
            return int(now_ms + seconds * 1000)
    return None


def _kimi_window_label(window: dict[str, Any]) -> str:
    """``5h limit`` from ``{"duration": 300, "timeUnit": "TIME_UNIT_MINUTE"}``.

    Minutes are folded into hours when they divide evenly, because the plan's
    own name for the window is "5h" and ``300m limit`` is the same number said
    in a way no Kimi user would recognise.
    """
    duration = _num(window.get("duration"))
    unit = str(window.get("timeUnit") or window.get("time_unit") or "").upper()
    if duration is None or not unit:
        return ""
    amount = int(duration)
    if "MINUTE" in unit:
        return f"{amount // 60}h limit" if amount >= 60 and amount % 60 == 0 else f"{amount}m limit"
    if "HOUR" in unit:
        return f"{amount}h limit"
    if "DAY" in unit:
        return f"{amount}d limit"
    if "SECOND" in unit:
        return f"{amount}s limit"
    return ""


def _kimi_row(data: dict[str, Any], now_ms: float) -> tuple[UsageAmount, int | None] | None:
    """``(amount, resets_at_ms)`` for one Kimi quota object.

    Kimi quotes ``limit``/``used``/``remaining`` as STRINGS, and often omits
    ``used`` while sending the other two — the five hour window arrives as
    ``{"limit": "100", "remaining": "100"}``. Deriving the missing half is what
    makes that row renderable at all; requiring ``used`` is why it was dropped.
    """
    limit = _num(data.get("limit"))
    used = _num(data.get("used"))
    remaining = _num(data.get("remaining"))
    if used is None and remaining is not None and limit is not None:
        used = limit - remaining
    if used is None and limit is None:
        return None
    amount = UsageAmount(used=used, limit=limit, remaining=remaining, unit="unknown")
    if limit is not None and used is not None and limit > 0:
        amount.used_fraction = max(0.0, min(1.0, used / limit))
    return amount, _kimi_reset_ms(data, now_ms)


#: Period words in a ``usages`` key as the plan itself names them. ``month`` is
#: the membership's monthly total quota and ``week`` survives only on legacy
#: plans, which quote that window as ``7d``.
_KIMI_RATIO_WORDS = {"month": "monthly", "week": "weekly", "7d": "weekly", "day": "daily"}


def _kimi_ratio_label(key: str) -> str:
    """A row label derived from a ``usages`` key (``limit_month_total``).

    The body carries no display names for these windows — the KEY is the only
    name Kimi gives them — so exposing the raw keys would be the sole
    alternative. Deriving instead of mapping means an unfamiliar but readable
    future key still renders, which is the difference between a legacy weekly
    window appearing as "Weekly total" and one that silently vanishes.
    """
    tokens = [token for token in key.strip().lower().removeprefix("limit_").split("_") if token]
    if not tokens:
        return ""
    words = [_KIMI_RATIO_WORDS.get(token, token) for token in tokens]
    label = " ".join(words)
    # A bare period names a window ("Weekly limit", "Monthly limit"); a key
    # with a qualifier already names the quota ("Monthly total").
    if len(words) == 1:
        label += " limit"
    return label[:1].upper() + label[1:]


def _kimi_ratio_value(entry: dict[str, Any]) -> float | None:
    """The consumed fraction from one ``usages`` entry, or None.

    These windows are quoted only as ``used_ratio`` (0.0006 == 0.06% consumed),
    never as absolute counts. ``usedRatio`` is read beside the documented
    snake_case field for the same reason :func:`_kimi_reset_ms` reads four reset
    spellings: this endpoint mixes camelCase and snake_case across its nesting
    levels.

    A ratio outside 0..1, or a non-finite one, is schema drift rather than a
    clampable reading: 1.5 and -0.2 do not describe a window, so rendering them
    as 100% or 0% would state a fact the vendor never sent. The entry is
    skipped instead.
    """
    raw = entry.get("used_ratio", entry.get("usedRatio"))
    # ``float(True) == 1.0``, so a bool would otherwise claim a full window.
    if isinstance(raw, bool):
        return None
    ratio = _num(raw)
    if ratio is None or not 0.0 <= ratio <= 1.0:
        return None
    return ratio


def _kimi_window_seconds(window: dict[str, Any]) -> int | None:
    """The window's length in seconds, or None when it is not parseable.

    Dedupe needs a duration, not the display label: the same 5-hour window can
    arrive as 300 minutes in ``limits[]`` and as ``5h`` in ``usages``, and a
    label-equality check missed it. This is the machine-readable counterpart to
    :func:`_kimi_window_label` and never replaces it on a rendered row.
    """
    duration = _num(window.get("duration"))
    unit = str(window.get("timeUnit") or window.get("time_unit") or "").upper()
    if duration is None or not unit or duration < 0:
        return None
    seconds = int(duration)
    if "MINUTE" in unit:
        return seconds * 60
    if "HOUR" in unit:
        return seconds * 3600
    if "DAY" in unit:
        return seconds * 86400
    if "SECOND" in unit:
        return seconds
    return None


def _kimi_ratio_period_seconds(key: str) -> int | None:
    """Canonical period of a ``usages`` key, for DEDUPE only.

    ``month`` maps to 30 days because that is how a monthly pool is recognised
    against a ``limits[]`` window quoted in days; a calendar month is not a
    fixed duration, and this number never feeds a displayed amount, a reset or
    a countdown. Duration tokens (``5h``, ``7d``) parse from their suffix.
    """
    units = {"s": 1, "m": 60, "h": 3600, "d": 86400}
    for token in key.strip().lower().removeprefix("limit_").split("_"):
        if token == "month":
            return 30 * 86400
        if token == "week":
            return 7 * 86400
        if len(token) >= 2 and token[-1] in units and token[:-1].isdigit():
            return int(token[:-1]) * units[token[-1]]
    return None


def _kimi_ratio_window(key: str) -> str:
    """Canonical period token for a ratio row's ``window`` field.

    ``window`` is read by downstream surfaces as a period, not as display copy:
    a label such as "Weekly limit" there is an unknown value. The label carries
    the user-facing name; this carries the machine-ish one.
    """
    tokens = key.strip().lower().removeprefix("limit_").split("_")
    if "month" in tokens:
        return "monthly"
    if "week" in tokens or "7d" in tokens:
        return "weekly"
    if "5h" in tokens:
        return "5h"
    if "day" in tokens or "1d" in tokens:
        return "daily"
    return ""


async def fetch_kimi_oauth(client: httpx.AsyncClient, access_token: str) -> UsageReport | None:
    """Kimi coding-plan usage windows (OAuth).

    Two things were wrong. The rows live at the TOP level of the response
    (``usage`` for the plan total, ``limits[]`` for each window) rather than
    under a ``data`` envelope, so the fetcher returned None before parsing
    anything. And each ``limits[]`` entry splits its numbers across
    ``detail`` and its window length across ``window``, neither of which the old
    flat read reached.
    """
    # OAuth binds the bearer to this device's fingerprint. The usage endpoint
    # enforces the same identity as login and inference, so Authorization alone
    # is an authenticated-looking 401 that _get_json would hide as no report.
    # Import locally to keep provider startup and the OAuth module acyclic.
    from local_operator.providers.oauth.kimi import kimi_common_headers

    headers = {**kimi_common_headers(), **_bearer(access_token)}
    payload = await _get_json(client, KIMI_USAGE_URL, headers)
    if payload is None:
        return None
    # An envelope is tolerated but not required: some deployments wrap the body
    # in `data`, and unwrapping it here costs one line and covers both.
    envelope = payload.get("data")
    data: dict[str, Any] = envelope if isinstance(envelope, dict) else payload
    now_ms = time.time() * 1000

    limits: list[UsageLimit] = []
    summary = data.get("usage")
    if isinstance(summary, dict):
        row = _kimi_row(summary, now_ms)
        if row is not None:
            amount, resets = row
            limits.append(
                UsageLimit(
                    id="kimi:total",
                    label="Total quota",
                    amount=amount,
                    window="plan",
                    resets_at_ms=resets,
                    shared=True,
                )
            )

    # Window names and durations the absolute rows above actually rendered, so
    # the ratio object can be deduplicated against them below. Periods are the
    # real key: labels miss the same window quoted in different units or under a
    # custom name, and a legacy weekly window can appear in both shapes at once.
    rendered_windows: set[str] = set()
    rendered_periods: set[int] = set()

    raw_limits = data.get("limits")
    if isinstance(raw_limits, list):
        for index, item in enumerate(raw_limits):
            if not isinstance(item, dict):
                continue
            raw_detail = item.get("detail")
            detail: dict[str, Any] = raw_detail if isinstance(raw_detail, dict) else item
            raw_window = item.get("window")
            window_data: dict[str, Any] = raw_window if isinstance(raw_window, dict) else {}
            window_label = _kimi_window_label(window_data)
            label = (
                str(item.get("name") or item.get("title") or "").strip()
                or window_label
                or f"Limit {index + 1}"
            )
            row = _kimi_row(detail, now_ms)
            if row is None:
                continue
            if window_label:
                rendered_windows.add(window_label.casefold())
            # Custom `name`/`title` rows have no derived window label; their
            # final label is what a ratio label can collide with.
            rendered_windows.add(label.casefold())
            window_seconds = _kimi_window_seconds(window_data)
            if window_seconds is not None:
                rendered_periods.add(window_seconds)
            amount, detail_reset = row
            # The WINDOW's own reset wins when it has one; Kimi usually leaves it
            # on the detail instead, which is why the fallback exists at all —
            # without it the 5h row renders with no countdown.
            window_reset = _kimi_reset_ms(window_data, now_ms) or detail_reset
            limits.append(
                UsageLimit(
                    id=f"kimi:{index}",
                    label=label,
                    amount=amount,
                    window=_kimi_window_label(window_data) or "window",
                    resets_at_ms=window_reset,
                    shared=True,
                )
            )
    # The ratio object is a SECOND spelling of some windows, not another quota.
    # On live accounts its `limit_5h` disagrees with `limits[]`, and the Kimi
    # website matches `limits[]` — so the map's 5h entry is ignored whenever an
    # absolute 5h row rendered, never merged or overridden. Period catches the
    # same window even when it is quoted in different units (300 minutes vs
    # 18000 seconds vs 5h); the label catches a custom-named row that carries no
    # parseable window.
    raw_usages = data.get("usages")
    if isinstance(raw_usages, dict):
        monthly = raw_usages.get("limit_month_total")
        if isinstance(monthly, dict):
            ratio = _kimi_ratio_value(monthly)
            monthly_period = _kimi_ratio_period_seconds("limit_month_total")
            already_rendered = "monthly total" in rendered_windows or (
                monthly_period is not None and monthly_period in rendered_periods
            )
            if ratio is not None and not already_rendered:
                limits.append(
                    UsageLimit(
                        id="kimi:monthly-total",
                        label="Monthly total",
                        amount=UsageAmount(
                            used=ratio * 100.0,
                            remaining=(1.0 - ratio) * 100.0,
                            used_fraction=ratio,
                            unit="percent",
                        ),
                        window="monthly",
                        resets_at_ms=_kimi_reset_ms(monthly, now_ms),
                        shared=True,
                    )
                )
        # `limit_month_code` is the Kimi Code slice INSIDE that same shared
        # monthly pool, not a second allowance: adding it to the total would
        # double-count, and printing it as its own window would claim a quota
        # the plan does not have. ai-usagebar pins this with
        # `the_code_slice_is_never_added_to_the_monthly_pool`. It is dropped
        # rather than restored as a "missing" row.
        for key, entry in raw_usages.items():
            if not isinstance(key, str) or not isinstance(entry, dict):
                continue
            if key in ("limit_month_total", "limit_month_code"):
                continue
            label = _kimi_ratio_label(key)
            if not label or label.casefold() in rendered_windows:
                continue
            period = _kimi_ratio_period_seconds(key)
            if period is not None and period in rendered_periods:
                continue
            ratio = _kimi_ratio_value(entry)
            if ratio is None:
                continue
            limits.append(
                UsageLimit(
                    id=f"kimi:{key}",
                    label=label,
                    amount=UsageAmount(used_fraction=ratio, unit="percent"),
                    window=_kimi_ratio_window(key),
                    resets_at_ms=_kimi_reset_ms(entry, now_ms),
                    shared=True,
                )
            )
    return UsageReport(provider="kimi", limits=limits) if limits else None


def _xai_amount(value: Any) -> float | None:
    """xAI quota amounts, which arrive WRAPPED as ``{"val": 300}``.

    Read as a bare number, the wrapper coerces to None and the monthly rows lost
    both their used and their limit — the report still rendered, with a label and
    no numbers, which is the failure that looks like a working feature.
    """
    if isinstance(value, dict):
        amount = _num(value.get("val"))
    else:
        amount = _num(value)
    return amount if amount is not None and amount >= 0 else None


def _xai_percent_limit(
    limit_id: str, label: str, percent: float, window: str, resets_ms: int | None, *, tier: str = ""
) -> UsageLimit:
    clamped = max(0.0, min(100.0, percent))
    return UsageLimit(
        id=limit_id,
        label=label,
        amount=UsageAmount(
            used=clamped,
            limit=100.0,
            remaining=100.0 - clamped,
            used_fraction=clamped / 100.0,
            unit="percent",
        ),
        window=window,
        resets_at_ms=resets_ms,
        tier=tier,
        shared=not tier,
    )


def _xai_on_demand(config: dict[str, Any]) -> UsageLimit | None:
    """The pay-as-you-go cap that backs an exhausted subscription.

    Same reasoning as Anthropic's extra-usage meter: when an account is out of
    included quota, whether it has on-demand headroom is the difference between
    "wait for the reset" and "keep working".
    """
    cap = _xai_amount(config.get("onDemandCap"))
    used = _xai_amount(config.get("onDemandUsed"))
    if cap is None or cap <= 0 or used is None:
        return None
    return UsageLimit(
        id="xai:on-demand",
        label="On-demand",
        amount=UsageAmount(
            used=used,
            limit=cap,
            remaining=max(0.0, cap - used),
            used_fraction=min(1.0, used / cap),
            unit="unknown",
        ),
        window="1 month",
        shared=True,
        paid_fallback=True,
        available=True,
    )


def _xai_weekly_limits(config: dict[str, Any]) -> list[UsageLimit]:
    """SuperGrok's legacy weekly credit shape (``?format=credits``)."""
    percent = _num(config.get("creditUsagePercent"))
    if percent is None or not 0 <= percent <= 100:
        return []
    period = config.get("currentPeriod")
    resets_ms = None
    if isinstance(period, dict):
        resets_ms = _parse_iso_ms(period.get("end"))
    limits = [_xai_percent_limit("xai:credits:1w", "Weekly credits", percent, "1 week", resets_ms)]
    products = config.get("productUsage")
    if isinstance(products, list):
        for item in products:
            if not isinstance(item, dict):
                continue
            name = str(item.get("product") or "").strip()
            product_percent = _num(item.get("usagePercent"))
            if not name or product_percent is None:
                continue
            slug = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")
            if not slug:
                continue
            # Per-PRODUCT rows are tier rows: one being spent does not stop the
            # others, so they must not read as the account-wide credit pool.
            limits.append(
                _xai_percent_limit(
                    f"xai:product:{slug}:1w",
                    f"{name} (weekly)",
                    product_percent,
                    "1 week",
                    resets_ms,
                    tier=slug,
                )
            )
    return limits


def _xai_monthly_limits(config: dict[str, Any]) -> list[UsageLimit]:
    """The unified-billing monthly quota — capped, or bare spend when uncapped.

    Some unified-billing accounts are billed by their subscription plan rather
    than metered against a numeric allowance: the bare billing URL answers
    ``monthlyLimit: {"val": 0}`` while still counting ``used`` up (verified
    against production 2026-08-18 — ``used: {"val": 443}`` on a live SuperGrok
    account). Requiring a positive cap dropped the only number such an account
    reports, every other row was already empty for it, and the whole report
    collapsed to None — so the provider vanished from the usage view,
    indistinguishable from a missing credential.

    A used-only row keeps the account visible and honest: no cap means no
    fraction, so it renders as an unmeasurable row (dotted bar, bare number)
    rather than inventing a denominator, and :func:`usage_health` keeps
    treating the account as "unknown" instead of guessing at depletion.
    """
    limit = _xai_amount(config.get("monthlyLimit"))
    used = _xai_amount(config.get("used"))
    if used is None:
        return []
    resets_ms = _parse_iso_ms(config.get("billingPeriodEnd"))
    if limit is None or limit <= 0:
        return [
            UsageLimit(
                id="xai:usage:1mo",
                label="Monthly usage",
                amount=UsageAmount(used=used, unit="unknown"),
                window="1 month",
                resets_at_ms=resets_ms,
                shared=True,
            )
        ]
    return [
        UsageLimit(
            id="xai:included:1mo",
            label="Monthly included",
            amount=UsageAmount(
                used=used,
                limit=limit,
                remaining=max(0.0, limit - used),
                used_fraction=min(1.0, used / limit),
                unit="unknown",
            ),
            window="1 month",
            resets_at_ms=resets_ms,
            shared=True,
        )
    ]


async def _xai_billing_config(
    client: httpx.AsyncClient, access_token: str, url: str
) -> dict[str, Any] | None:
    """The ``config`` object from one billing URL, or None."""
    headers = _bearer(access_token)
    headers["Accept"] = "application/json"
    headers["X-XAI-Token-Auth"] = "xai-grok-cli"
    payload = await _get_json(client, url, headers)
    if payload is None:
        return None
    config = payload.get("config")
    return config if isinstance(config, dict) else None


async def fetch_xai_oauth(client: httpx.AsyncClient, access_token: str) -> UsageReport | None:
    """xAI Grok subscription usage, across BOTH billing shapes.

    xAI serves two different payloads on one endpoint. ``?format=credits`` is the
    legacy SuperGrok weekly shape (a credit percentage plus a per-product
    breakdown); accounts migrated to unified billing get a monthly included quota
    (``monthlyLimit``/``used``) on the bare URL instead, and report
    ``isUnifiedBillingUser``.

    Only the first was requested before, and its amounts were read as bare
    numbers when xAI wraps them as ``{"val": N}`` — so a unified-billing account
    got an empty report and a weekly one got labels with no numbers. The credits
    URL is still probed first, and the monthly URL only when the account needs
    it, which keeps the common case at one request.
    """
    credits_url = f"{XAI_BILLING_URL}?format=credits"
    config = await _xai_billing_config(client, access_token, credits_url)

    limits: list[UsageLimit] = []
    unified = False
    if config is not None:
        unified = config.get("isUnifiedBillingUser") is True
        limits.extend(_xai_weekly_limits(config))

    if not limits or unified:
        monthly_config = await _xai_billing_config(client, access_token, XAI_BILLING_URL)
        if monthly_config is not None:
            limits.extend(_xai_monthly_limits(monthly_config))
            # Each response owns its paid meter. Keeping the first config
            # alone hides a monthly on-demand allowance when credits returned
            # only the migration flag (the two endpoints need not duplicate it).
            monthly_paid = _xai_on_demand(monthly_config)
            if monthly_paid is not None:
                limits.append(monthly_paid)
            config = config or monthly_config

    if config is not None:
        on_demand = _xai_on_demand(config)
        if on_demand is not None:
            limits.append(on_demand)

    # Recompute the unified flag from the *effective* config once both URLs have
    # had their chance. The pre-fetch value above only gates whether the monthly
    # URL is probed; when the credits URL 401s but the bare monthly URL answers
    # for an uncapped unified account, that config carries isUnifiedBillingUser
    # too, and without this the explanatory note would be dropped — an
    # unmeasurable bar with no reason reads exactly like the rendering defect
    # this code warns against. Deriving it here keeps both note branches below
    # on the same live signal.
    unified = config is not None and config.get("isUnifiedBillingUser") is True

    # Ids are unique by construction, but both shapes can carry the same
    # on-demand cap when an account reports weekly and monthly at once.
    seen: set[str] = set()
    deduped = [limit for limit in limits if not (limit.id in seen or seen.add(limit.id))]
    if not deduped:
        if config is None:
            # Nothing ANSWERED — transport failure or a dead token. None here
            # lets the caller fall through to other routes and, failing those,
            # report "no usage data", which is the truthful message.
            return None
        # The endpoint answered, but the shape carried nothing renderable
        # (e.g. a unified-billing config with neither ``used`` nor a cap).
        # Returning None here is what made an ANSWERING account disappear from
        # the panel entirely; an empty report keeps the provider block on
        # screen ("no windows reported") with a note saying why, which is the
        # difference between "your login is broken" and "xAI has nothing to
        # meter for this plan".
        note = (
            "unified billing — no metered windows reported"
            if unified
            else "no measurable windows reported"
        )
        return UsageReport(provider="xai", limits=[], notes=note)
    notes = None
    if unified and all(limit.amount.fraction() is None for limit in deduped):
        # Every surviving row is unmeasurable (the uncapped-spend shape): say
        # why the bars are dotted, or the row reads like a rendering defect.
        notes = "unified billing — spend is reported without a metered cap"
    return UsageReport(provider="xai", limits=deduped, notes=notes)


def _num(value: Any, default: float | None = None) -> float | None:
    """Coerce numeric/str fields defensively; None on garbage.

    ``OverflowError`` is caught alongside the obvious two because a JSON body
    may carry an integer too large for a float (``10**400`` parses fine and
    then raises on conversion). Every vendor field in this module reaches a
    fetcher through here, so catching it at the coercion boundary is what keeps
    the "a quota fetcher never raises" contract true for all of them rather
    than for the call sites someone remembered to guard.

    Non-finite values are rejected rather than returned: ``json.loads`` accepts
    bare ``NaN``/``Infinity``, and a float that survives coercion only to blow
    up at the ``int()`` that formats it has merely moved the crash somewhere
    harder to see. ``None`` here means "no usable number", which every caller
    already handles.
    """
    try:
        if value is None or isinstance(value, bool):
            # bool is an int subclass: `True` must never coerce to 1.0 spend.
            return default
        parsed = float(value)
    except (TypeError, ValueError, OverflowError):
        return default
    return parsed if math.isfinite(parsed) else default


async def _qwencloud_bss_call(
    client: httpx.AsyncClient, token: str, action: str, params: dict[str, Any]
) -> dict[str, Any] | None:
    """One flat BSS call through the official gateway; None on any failure."""
    flattened = {
        key: (
            value
            if isinstance(value, str)
            else str(value) if isinstance(value, int) else json.dumps(value)
        )
        for key, value in params.items()
    }
    try:
        response = await client.post(
            QWENCLOUD_BSS_URL,
            json={
                "product": QWENCLOUD_BSS_PRODUCT,
                "action": action,
                "region": QWENCLOUD_REGION,
                "params": flattened,
            },
            headers=_bearer(token),
        )
    except httpx.HTTPError:
        return None
    if response.status_code != 200:
        return None
    payload = response.json() if response.content else {}
    data = payload.get("data")
    if payload.get("code") != "200" or not isinstance(data, dict):
        return None
    return data


def _qwencloud_fr_status(item: dict[str, Any]) -> str:
    """``valid`` from an instance's Status, which is a string or {Code: …}."""
    status = item.get("Status")
    if isinstance(status, dict):
        code = status.get("Code")
        return str(code).lower() if code else ""
    return str(status).lower() if status is not None else ""


def _qwencloud_credits_limit(
    limit_id: str, label: str, window: str, total: float, remaining: float, resets_at_ms: int | None
) -> UsageLimit | None:
    """One subscription window in absolute credits (used falls out of total−remaining)."""
    if not total or total <= 0:
        return None
    return UsageLimit(
        id=limit_id,
        label=label,
        amount=UsageAmount(
            used=max(0.0, total - remaining), limit=total, remaining=remaining, unit="unknown"
        ),
        window=window,
        resets_at_ms=resets_at_ms,
        shared=True,
    )


async def fetch_qwencloud_token_plan(client: httpx.AsyncClient, token: str) -> UsageReport | None:
    """QwenCloud Token Plan credits via the management OAuth token.

    Mirrors the official CLI's data path: accounts migrated to seat-based
    subscriptions (``QuerySubscriptionGray`` → true) answer through
    ``GetSeatSubscriptionSummary`` with a monthly window; everyone else
    reports per-commodity ``DescribeFrInstances``, where the personal
    commodity carries the 7-day credit window (``InitCapacityBaseValue``
    total, ``CurrCapacityBaseValue`` remaining, ``EndTime`` reset) and team
    seats a monthly one. Add-on instances sum into a window-less Credit
    Packs limit — packs draw down outside the subscription window.
    """

    async def instances(commodity: str, page_size: int = 10) -> list[dict[str, Any]]:
        data = await _qwencloud_bss_call(
            client,
            token,
            "DescribeFrInstances",
            {
                "Group": "tokenPlan",
                "CommodityCode": commodity,
                "PageNum": 1,
                "PageSize": page_size,
            },
        )
        rows = data.get("Data") if data else None
        return [row for row in rows if isinstance(row, dict)] if isinstance(rows, list) else []

    gray = await _qwencloud_bss_call(client, token, "QuerySubscriptionGray", {})
    if gray is None:
        return None
    packs_rows = await instances(QWENCLOUD_TOKEN_PLAN_COMMODITIES["addon"], 100)
    packs = sum(
        _num(row.get("CurrCapacityBaseValue"), 0.0) or 0.0
        for row in packs_rows
        if _qwencloud_fr_status(row) == "valid"
    )
    limits: list[UsageLimit] = []

    if gray.get("IsGray") is True:
        seat = await _qwencloud_bss_call(
            client,
            token,
            "GetSeatSubscriptionSummary",
            {"productCode": QWENCLOUD_TOKEN_PLAN_COMMODITIES["teams"]},
        )
        if seat is None:
            return None
        # BSS sometimes nests the summary under a second Data envelope.
        nested = seat.get("Data")
        inner: dict[str, Any] = nested if isinstance(nested, dict) else seat
        groups = inner.get("SubscriptionGroupList")
        total = 0.0
        remaining = 0.0
        for group in groups if isinstance(groups, list) else []:
            if not isinstance(group, dict):
                continue
            equity_list = group.get("EquityList")
            equity = (
                equity_list[0]
                if isinstance(equity_list, list)
                and equity_list
                and isinstance(equity_list[0], dict)
                else {}
            )
            total += _num(equity.get("TotalValue") or group.get("TotalValue"), 0.0) or 0.0
            remaining += _num(equity.get("SurplusValue") or group.get("SurplusValue"), 0.0) or 0.0
        end = _num(inner.get("EndTime"))
        limit = _qwencloud_credits_limit(
            "credits-monthly",
            "Monthly Credits",
            "monthly",
            total,
            remaining,
            int(end) if end and end > 0 else None,
        )
        if limit is not None:
            limits.append(limit)
    else:
        teams_rows = await instances(QWENCLOUD_TOKEN_PLAN_COMMODITIES["teams"])
        personal_rows = await instances(QWENCLOUD_TOKEN_PLAN_COMMODITIES["personal"])
        # Teams first, mirroring the CLI: a team seat outranks a personal
        # subscription on the same account for which window is THE constraint.
        pick = next((row for row in teams_rows if _qwencloud_fr_status(row) == "valid"), None)
        window = "monthly"
        if pick is None:
            pick = next(
                (row for row in personal_rows if _qwencloud_fr_status(row) == "valid"),
                personal_rows[0] if personal_rows else None,
            )
            window = "7d"
        if pick is not None:
            monthly_shift = pick.get("CapacityTypeCode") == "periodMonthlyShift"
            total = _num(pick.get("InitCapacityBaseValue"), 0.0) or 0.0
            remaining = (
                (_num(pick.get("periodCapacityBaseValue")) if monthly_shift else None)
                or _num(pick.get("CurrCapacityBaseValue"), 0.0)
                or 0.0
            )
            end = _num(pick.get("EndTime"))
            if window == "7d" and not monthly_shift:
                limit = _qwencloud_credits_limit(
                    "credits-7d",
                    "7 Day Credits",
                    "7d",
                    total,
                    remaining,
                    int(end) if end and end > 0 else None,
                )
            else:
                limit = _qwencloud_credits_limit(
                    "credits-monthly",
                    "Monthly Credits",
                    "monthly",
                    total,
                    remaining,
                    int(end) if end and end > 0 else None,
                )
            if limit is not None:
                limits.append(limit)

    if packs > 0:
        limits.append(
            UsageLimit(
                id="credits-packs",
                label="Credit Packs",
                amount=UsageAmount(remaining=packs, unit="credits"),
                paid_fallback=True,
                available=True,
            )
        )
    return UsageReport(provider="alibaba-token-plan", limits=limits) if limits else None


async def fetch_qwencloud_console_usage(
    client: httpx.AsyncClient, ticket: str
) -> UsageReport | None:
    """Personal Token Plan usage via the browser console gateway.

    The BSS route above answers for accounts whose plan is visible to the
    official CLI. A personal Token Plan subscription is not: for a live
    account ``QuerySubscriptionGray`` returns ``{"IsGray": true}`` while
    ``GetSeatSubscriptionSummary`` returns an empty ``Data`` and every
    ``DescribeFrInstances`` commodity returns ``TotalCount: 0``. The console
    endpoint the web UI itself calls is the only route that reports the
    7-day window for such an account.

    The credential is a full-account console session cookie, so this fetcher
    is deliberately the narrowest thing that works: one request, one cookie,
    and a parse that fails closed.
    """
    # NOTE: for the account shape this fetcher serves -- IsGray true, an empty
    # seat summary, TotalCount 0 on every commodity -- `fetch_qwencloud_token_plan`
    # returns None rather than a window-less report: `_qwencloud_credits_limit`
    # bails on `total == 0`, so `limits` stays empty and the fetcher's
    # `... if limits else None` answers None. That is WHY this route runs first:
    # `fetch_usage` returns on the first route it can attempt and has no
    # fall-through between the OAuth and API-key pair, so BSS first would end the
    # fetch at None and never reach here. A window-less BSS report is reachable
    # only on the narrower shape that also holds add-on Credit Packs
    # (`packs > 0`), and there running first is what keeps the 7-day window on
    # the panel -- at the cost of the packs row `fetch_usage` documents as a
    # KNOWN LIMITATION. Out of scope here.
    params = {
        "Api": QWENCLOUD_CONSOLE_API,
        "Data": {
            "cornerstoneParam": {
                "domain": "home.qwencloud.com",
                "consoleSite": "QWENCLOUD",
                "console": "ONE_CONSOLE",
                "xsp_lang": "en-US",
                "protocol": "V2",
                "productCode": "p_efm",
            }
        },
        "V": "1.0",
    }
    try:
        response = await client.post(
            QWENCLOUD_CONSOLE_URL,
            data={
                "product": QWENCLOUD_CONSOLE_PRODUCT,
                "action": QWENCLOUD_CONSOLE_ACTION,
                "region": QWENCLOUD_REGION,
                # Echoed back by the gateway and never validated; an empty
                # string is accepted. Sending a plausible-looking fake would
                # only obscure that this field carries no authentication.
                "sec_token": "",
                "params": json.dumps(params),
            },
            headers={
                "content-type": "application/x-www-form-urlencoded",
                "origin": QWENCLOUD_CONSOLE_ORIGIN,
                "referer": QWENCLOUD_CONSOLE_REFERER,
                # A header rather than ``cookies=``, which httpx deprecates
                # per-request (0.28 warns, 1.x drops it) precisely because
                # persistence is ambiguous. The client is caller-owned and
                # shared across providers (module docstring above), so the
                # cookie must NOT reach its jar: a full-account console
                # session cookie would then ride along on every other
                # provider's request on that pool.
                "cookie": f"login_qwencloud_ticket={ticket}",
            },
        )
    except httpx.HTTPError:
        return None
    if response.status_code != 200:
        return None
    try:
        payload = response.json() if response.content else {}
    except ValueError:
        return None
    if not isinstance(payload, dict):
        return None

    # FOUR envelopes, and the failure mode is the reason each one is checked
    # rather than walked with .get() chains: a dead ticket answers HTTP 200
    # with `code: "200"` and `data.success: false` carrying
    # `errorCode: "BailianGateway.Login.NotLogined"`. A "200 means success"
    # read parses that as data and reports a fabricated window. Both
    # `success` flags must be True and the number must be present.
    outer = payload.get("data")
    if not isinstance(outer, dict) or outer.get("success") is not True:
        return None
    data_v2 = outer.get("DataV2")
    if not isinstance(data_v2, dict):
        return None
    inner = data_v2.get("data")
    if not isinstance(inner, dict) or inner.get("success") is not True:
        return None
    usage = inner.get("data")
    if not isinstance(usage, dict):
        return None

    fraction = _num(usage.get("per1WeekPercentage"))
    if fraction is None:
        return None
    # A vendor FRACTION (0.2405 == 24.05% used), not a 0-100 percentage.
    percent = max(0.0, min(100.0, fraction * 100.0))
    reset = _num(usage.get("per1WeekResetTime"))
    limit = UsageLimit(
        id="credits-7d",
        label="7 Day Credits",
        amount=UsageAmount(
            used=percent,
            limit=100.0,
            remaining=100.0 - percent,
            used_fraction=percent / 100.0,
            unit="percent",
        ),
        window="7d",
        resets_at_ms=int(reset) if reset and reset > 0 else None,
        shared=True,
    )
    return UsageReport(provider="alibaba-token-plan", limits=[limit])


#: Fetcher kinds whose native reports already own spend/run-rate semantics and
#: never receive a duplicate ledger ``:key-spend`` row or a replaced run rate.
_NATIVE_SPEND_FETCHER_KINDS = frozenset(
    {
        "openrouter",
        "radient-balance",
        "radient-spend",
        "deepseek-balance",
        "moonshot-balance",
    }
)

#: Native API-key fetcher kinds that return wallet balance only, not spend.
#: Local per-key ``billed`` ledger spend complements them without duplicating
#: native vendor spend rows (unlike OpenRouter's ``Key spend`` or Radient spend).
_NATIVE_BALANCE_ONLY_API_KINDS = frozenset({"deepseek-balance", "moonshot-balance"})


def metered_only_usage(provider: str) -> bool:
    """Only local token billing, with no native OAuth subscription route."""
    routes = _FETCHERS.get(provider) or _FETCHERS.get(credential_provider_id(provider))
    return routes == (None, "metered-api-spend")


def _metered_spend_row(storage_id: str, ledger: Any, *, account: bool = False) -> UsageLimit:
    """Non-quota spend row mirroring Radient's ``Key spend`` row shape.

    ``used`` only (no ``limit``/``remaining`` and ``used_fraction=None``) makes
    ``UsageAmount.fraction()`` return ``None``, so this row never paints
    exhausted, never affects ``usage_health``/``binding_limit`` or failover, and
    never serves as paid fallback.
    """
    from local_operator.i18n.keys import providers_radient as kr
    from local_operator.i18n.keys import relay_shell as krs
    from local_operator.i18n.messages import render_resolved

    return UsageLimit(
        id=f"{storage_id}:user-spend" if account else f"{storage_id}:key-spend",
        label=render_resolved(kr.usage_user_spend() if account else krs.usage_api_key_spend()),
        amount=UsageAmount(used=ledger.last_30d_usd, unit="usd"),
        window="30d",
        detail=render_resolved(
            kr.usage_spend_periods(
                monthly=_or_usd(ledger.last_30d_usd),
                daily=_or_usd(ledger.last_24h_usd),
                weekly=_or_usd(ledger.last_7d_usd),
            )
        ),
        detail_hint="" if account else render_resolved(krs.usage_api_key_spend_hint()),
    )


async def _safe_metered_ledger_spend(
    storage_id: str,
    t_ref_ms: int,
    *,
    allow_plan_label_for_priced: bool = False,
    db_path: Any = None,
    account_ref: Any = None,
    scope: str = "key",
) -> Any:
    """Off-loop, never-raising read of local metered ledger spend."""
    from local_operator.providers.api_key_spend import (
        ledger_provider_slugs,
        read_metered_ledger_spend,
    )

    try:
        return await asyncio.to_thread(
            read_metered_ledger_spend,
            ledger_provider_slugs(storage_id),
            t_ref_ms,
            db_path=db_path,
            allow_plan_label_for_priced=allow_plan_label_for_priced,
            account_ref=account_ref,
            scope=scope,
        )
    except Exception:  # noqa: BLE001 — ledger failure must never break usage reporting
        logger.debug("metered ledger read failed for %s", storage_id, exc_info=True)
        return None


async def _augment_oauth_report_with_api_key_spend(
    report: UsageReport,
    storage_id: str,
    *,
    t_ref_ms: int | None = None,
    account_ref: str | None = None,
    account_id: str | None = None,
    secret: str = "",
) -> UsageReport:
    """Attach local ``billed`` metered spend to an OAuth/quota report in place.

    Strictly ``billing_basis='billed'`` rows scoped to one verified per-key
    ``account_ref``: a pure subscription user (or a pool/unattributed sum whose
    ``account_ref`` is NULL or shared across multiple keys) never gets a
    ``scope='key'`` single-key run rate or an ``API key spend`` row. Native
    non-None ``report.spend_run_rate`` and native spend rows are never overwritten.
    """
    from local_operator.providers.api_key_spend import resolve_metered_key_scope

    refs, run_scope = resolve_metered_key_scope(
        storage_id,
        account_id=account_id,
        secret=secret,
        account_ref=account_ref,
    )
    if refs is None or run_scope != "key":
        return report
    ref = int(t_ref_ms) if t_ref_ms is not None else (report.fetched_at or int(time.time() * 1000))
    ledger = await _safe_metered_ledger_spend(
        storage_id,
        ref,
        allow_plan_label_for_priced=False,
        account_ref=refs,
        scope=run_scope,
    )
    if ledger is None:
        return report
    row_id = f"{storage_id}:key-spend"
    if not any(limit.id == row_id for limit in report.limits):
        report.limits.append(_metered_spend_row(storage_id, ledger))
    if report.spend_run_rate is None and ledger.run_rate is not None:
        report.spend_run_rate = ledger.run_rate
    return report


async def fetch_metered_api_key_report(
    provider_id: str,
    account_id: str | None = None,
    *,
    client: httpx.AsyncClient | None = None,
    secret: str = "",
    account_ref: str | None = None,
    metered_oauth: bool = False,
    allow_plan_label_for_priced: bool | None = None,
    t_ref_ms: int | None = None,
    db_path: Any = None,
) -> UsageReport | None:
    """Usage report for metered API-key spend observed in lop's local ledger.

    Never requires a specific key prefix and never puts ``secret`` in the report
    (or logs it). ``account_ref`` (or the stored credential row matched by
    ``secret`` / ``account_id``) scopes ledger rows to this key's ``account_ref``
    only: rows with ``account_ref=None`` or another key's ref are never summed
    into a ``scope='key'`` figure, and when per-key identity cannot be isolated
    the fallback suppresses rather than mislabelling a multi-key pool sum as
    ``API key spend``. Returns ``None`` when no qualifying spend exists or the
    observed span is under 24h (spend row still renders with ``spend_run_rate=None``).

    Z.AI special case: coding-plan windows come from the live ``fetch_zai_quota``
    probe, so they are returned even when ``secret`` has no stored ``AuthStore``
    row or ledger ``account_ref``. ``zai`` is also in ``PLAN_ONLY_PROVIDER_IDS``,
    so local rows from a pay-as-you-go key are stamped
    ``subscription_api_equivalent``. Only when the coding-plan probe finds NO
    coding-plan windows for ``secret`` (or the caller explicitly passes
    ``allow_plan_label_for_priced=True``) do we admit token-priced Z.AI rows.
    """
    from local_operator.providers.api_key_spend import (
        canonical_storage_provider,
        resolve_metered_key_scope,
    )
    from local_operator.providers.registry import LOCAL_BILLING_PROVIDER_IDS

    storage_id = canonical_storage_provider(provider_id)
    if not storage_id or storage_id in LOCAL_BILLING_PROVIDER_IDS:
        return None
    t_ref_int = int(t_ref_ms) if t_ref_ms is not None else int(time.time() * 1000)

    allow_priced_plan = bool(allow_plan_label_for_priced) and storage_id == "zai"
    if (
        storage_id == "zai"
        and allow_plan_label_for_priced is None
        and client is not None
        and secret
    ):
        try:
            plan_report = await fetch_zai_quota(client, secret)
        except Exception:  # noqa: BLE001 — probe failure must not crash usage fetch
            logger.debug("zai coding-plan probe failed", exc_info=True)
            plan_report = None
        if plan_report is not None:
            # Coding-plan windows are live HTTP quota, not ledger rows, so never
            # gate them on resolving a per-key ledger ``account_ref`` (an env or
            # otherwise unstored plan key has none). Never attach subscription
            # allowance token prices as cash burn; the augment helper returns
            # ``plan_report`` unchanged unless a verified per-key ref yields
            # genuine `billed` spend (and never overwrites native run rates).
            return await _augment_oauth_report_with_api_key_spend(
                plan_report,
                storage_id,
                t_ref_ms=t_ref_int,
                account_ref=account_ref,
                account_id=account_id,
                secret=secret,
            )
        allow_priced_plan = True

    refs, run_scope = resolve_metered_key_scope(
        storage_id,
        account_id=account_id,
        secret=secret,
        account_ref=account_ref,
        metered_oauth=metered_oauth,
    )
    if refs is None or (run_scope != "key" and not metered_oauth):
        return None

    ledger = await _safe_metered_ledger_spend(
        storage_id,
        t_ref_int,
        allow_plan_label_for_priced=allow_priced_plan,
        db_path=db_path,
        account_ref=refs,
        scope=run_scope,
    )
    if ledger is None:
        return None
    return UsageReport(
        provider=storage_id,
        fetched_at=t_ref_int,
        limits=[_metered_spend_row(storage_id, ledger, account=run_scope == "account")],
        spend_run_rate=ledger.run_rate,
    )


async def fetch_usage(
    client: httpx.AsyncClient,
    provider: str,
    api_key: str | None = None,
    access_token: str | None = None,
    account_id: str | None = None,
    oauth_creds: dict[str, Any] | None = None,
    extra_creds: dict[str, Any] | None = None,
    *,
    renew_openai: RenewBearer | None = None,
    account_ref: str | None = None,
) -> UsageReport | None:
    """Dispatch a provider id to whichever fetcher its credentials can reach.

    ``api_key`` is the resolved API-key cascade value; ``access_token`` is the
    OAuth access token. The OAuth route is preferred when both are present,
    because for every provider that has both it reports the SUBSCRIPTION the user
    is actually spending (plan windows) while the API-key route reports a
    pay-as-you-go balance that a subscription user does not draw down.
    ``oauth_creds`` is the raw stored OAuth row for split-token providers whose
    wire bearer is not the token the quota endpoint wants.

    Local metered API-key spend from ``analytics.db`` complements OAuth reports
    only when genuine ``billing_basis='billed'` spend exists, and is the primary
    report for pure API-key routes with ``metered-api-spend`` (and generic
    metered providers without a native quota endpoint). When ``access_token``
    is present and a native OAuth fetch fails (returns ``None``), ``None`` is
    returned unchanged so the last-good OAuth report in ``UsageCacheStore`` is
    never overwritten by a ledger-only substitute (anti-cache-poisoning).
    """
    from local_operator.providers.api_key_spend import canonical_storage_provider
    from local_operator.providers.registry import LOCAL_BILLING_PROVIDER_IDS

    storage_id = canonical_storage_provider(provider)
    routes = _FETCHERS.get(provider)
    if routes is None and storage_id != provider:
        routes = _FETCHERS.get(storage_id)
    oauth_kind: FetcherKind | None = routes[0] if routes is not None else None
    api_kind: FetcherKind | None = routes[1] if routes is not None else None
    # Console route FIRST, and gated on the TICKET's presence rather than on
    # the absence of an access token: the two credentials coexist on this
    # account (a dead OAuth row and a live console cookie), so keying off
    # "no access_token" would never fire. Falling through on None is what
    # keeps a teams account working — the personal endpoint is absent or
    # zero there, and BSS still reports the monthly window below.
    #
    # The PROVIDER gate is not redundant with the ticket check. Without it any
    # caller passing ``extra_creds`` generically would spend a full-account
    # console session cookie on every unrelated provider's fetch AND get back a
    # report labelled ``alibaba-token-plan`` for, say, ``openrouter`` — the
    # caller then files QwenCloud's 7-day window into another provider's slot.
    # Compared on the STORAGE id so the ``alibaba-token-plan-oauth`` login
    # flavour, which ``_FETCHERS`` deliberately carries as its own key, still
    # reports.
    if (
        credential_provider_id(provider) == "alibaba-token-plan"
        and extra_creds
        and extra_creds.get("ticket")
    ):
        report = await _run_fetcher(
            client, "qwencloud-console-usage", "", account_id, creds=extra_creds
        )
        if report is not None:
            # KNOWN LIMITATION, and the tradeoff is deliberate. Returning here
            # rather than merging both routes' limits is what makes exactly one
            # ``credits-7d`` row possible: both routes build that id, and
            # concatenating them would render the same window twice. The cost is
            # that a HYBRID account -- a personal Token Plan that also holds BSS
            # Credit Packs -- loses its ``credits-packs`` row, because the BSS
            # path that reports packs never runs. Unusual, since packs are the
            # teams addon commodity (``sfm_tokenplanteamsaddon_dp_intl``), and
            # not the live account this was verified against (BSS returns
            # ``TotalCount: 0`` for it). If a packs row ever goes missing for an
            # account whose 7-day window reports fine, this is why.
            return report
    # Passive observation routes project the stored OAuth row without touching
    # the network, so an OAuth row with no active bearer token still yields its
    # passive report when ``oauth_creds`` is supplied.
    if oauth_kind is not None and (
        access_token or (oauth_creds is not None and provider in PASSIVE_USAGE_PROVIDERS)
    ):
        if oauth_kind in ("meta-muse-observation", "google-ai-ultra-observation"):
            return await _run_fetcher(
                client,
                oauth_kind,
                access_token or "",
                account_id,
                creds=oauth_creds,
                renew_openai=renew_openai,
            )
        # Native OAuth report route. On failure (``None``) NEVER substitute a
        # ledger-only report: doing so would overwrite ``UsageCacheStore``'s
        # last-good subscription report with non-subscription data.
        report = await _run_fetcher(
            client,
            oauth_kind,
            access_token or "",
            account_id,
            creds=oauth_creds,
            renew_openai=renew_openai,
        )
        if report is None or oauth_kind in _NATIVE_SPEND_FETCHER_KINDS:
            return report
        return await _augment_oauth_report_with_api_key_spend(
            report,
            storage_id,
            t_ref_ms=report.fetched_at,
            account_ref=account_ref,
        )

    if api_kind == "metered-api-spend":
        # Safe even when ``access_token`` is set PROVIDED no native OAuth report
        # route exists (``oauth_kind is None`` — e.g. Vertex cloud OAuth / SA
        # bearer, which is metered GCP billing, never a subscription plan).
        if not access_token or oauth_kind is None:
            return await fetch_metered_api_key_report(
                storage_id,
                account_id,
                client=client,
                secret=api_key or access_token or "",
                account_ref=account_ref,
                metered_oauth=bool(access_token and not api_key),
            )
    elif api_key and api_kind is not None:
        if storage_id == "zai" and api_kind == "zai-quota":
            return await fetch_metered_api_key_report(
                storage_id,
                account_id,
                client=client,
                secret=api_key,
                account_ref=account_ref,
                allow_plan_label_for_priced=None,
            )
        if api_kind in _NATIVE_BALANCE_ONLY_API_KINDS:
            report = await _run_fetcher(client, api_kind, api_key, account_id)
            if report is None:
                # Preserve native failure semantics: never overwrite
                # ``UsageCacheStore`` last-good with a ledger-only substitute.
                return None
            # ``account_id`` stays None here: ``account_ref`` (when the controller
            # resolved one for this non-OAuth row) or ``secret`` identifies this
            # exact stored API key in ``resolve_metered_key_scope``.
            return await _augment_oauth_report_with_api_key_spend(
                report,
                storage_id,
                t_ref_ms=report.fetched_at,
                account_ref=account_ref,
                secret=api_key,
            )
        # Native spend API-key routes (OpenRouter, Radient spend) keep their
        # native report and failure semantics without local ledger duplication.
        return await _run_fetcher(client, api_kind, api_key, account_id)

    # Generic final fallback for metered providers without a native quota route
    # (or without an API-key fetcher): local ``billed`` ledger rows are the
    # self-gating source and return None when none exist. Never runs while an
    # OAuth ``access_token`` is in play (anti-cache-poisoning) nor for local LLMs.
    if (
        not access_token
        and storage_id
        and storage_id not in LOCAL_BILLING_PROVIDER_IDS
        and provider not in PASSIVE_USAGE_PROVIDERS
    ):
        return await fetch_metered_api_key_report(
            storage_id, account_id, account_ref=account_ref, secret=api_key or ""
        )
    return None


# These are local, fixed provenance statements, not arbitrary upstream notes.
# Public usage serialization may safely retain ONLY these strings for Muse;
# other providers' notes can contain untrusted endpoint/error vocabulary.
META_MUSE_ALLOWANCE_NOTE = (
    "Stale sign-in allowance; current usage unknown; refresh does not query Muse."
)


def google_ai_ultra_observation(credential: Mapping[str, Any]) -> tuple[int, int | None] | None:
    """Return a current-timing or historical observation, never a guessed reset."""
    raw = credential.get("allowance_observation")
    if not isinstance(raw, dict):
        return None
    observed = raw.get("observed_at")
    resets = raw.get("resets_at")
    now = int(time.time() * 1000)
    if type(observed) is not int or not 0 < observed <= now:
        return None
    if type(resets) is int:
        return (observed, resets) if resets > now else None
    return observed, None


def google_ai_ultra_usage_report(credential: Mapping[str, Any]) -> UsageReport:
    from local_operator.i18n.keys import providers_google_ai_ultra as k
    from local_operator.i18n.messages import render_resolved

    report = UsageReport(provider="google-ai-ultra", fetched_at=0)
    observed = google_ai_ultra_observation(credential)
    if observed is None:
        report.notes = render_resolved(k.usage_allowance_unknown())
        return report
    report.fetched_at, resets = observed
    if resets is None:
        # Unbounded history is not a current quota verdict: do not paint a
        # perpetually exhausted meter when Google supplied no reset timing.
        report.notes = render_resolved(k.usage_exhaustion_observed())
    else:
        report.limits = [
            UsageLimit(
                id="google-ai-ultra:monthly",
                label=render_resolved(k.usage_monthly_allowance()),
                amount=UsageAmount(used_fraction=1.0, unit="percent"),
                window="monthly",
                status="exhausted",
                shared=True,
                resets_at_ms=resets,
            )
        ]
    return report


def passive_usage_note(report: UsageReport) -> str | None:
    """Allowlist only local explanatory copy, no provider prose or identity."""
    # Cached provider data is not necessarily the annotated string. Keep the
    # pre-Ultra guard so malformed values never reach the hash-based allowlist.
    if not isinstance(report.notes, str):
        return None
    if report.provider == "meta-muse" and report.notes in META_MUSE_USAGE_NOTES:
        return report.notes
    if report.provider == "google-ai-ultra":
        from local_operator.i18n.keys import providers_google_ai_ultra as k
        from local_operator.i18n.messages import render_resolved

        if report.notes in (
            render_resolved(k.usage_allowance_unknown()),
            render_resolved(k.usage_exhaustion_observed()),
        ):
            return report.notes
    if report.provider == "openrouter":
        # fetch_openrouter's `notes` are built ONLY from two fixed local
        # catalogue strings joined by " · " (never upstream response text).
        # Allowlisting each segment lets desktop `_usage_result` retain the
        # free-tier / balance-unavailable explanation instead of nulling notes.
        from local_operator.i18n.keys import providers_openrouter as k
        from local_operator.i18n.messages import render_resolved

        allowed = {
            render_resolved(k.usage_free_tier_note()),
            render_resolved(k.usage_credits_unavailable()),
        }
        if report.notes and all(part in allowed for part in report.notes.split(" · ")):
            return report.notes
    return None


def phone_usage_label(report: UsageReport, limit: UsageLimit) -> str | None:
    """Allowlist locally-rendered usage labels for the phone.

    Labels come SOLELY from local ``providers.openrouter`` / ``providers.radient``
    / ``providers.openai`` / ``relay.shell`` catalogue strings rendered via
    ``render_resolved`` (never upstream/vendor prose, which could carry account
    or workspace identifiers), and only on their matching row ids. The phone's
    message locale follows backend ``language``/``backendLocale``, so these
    labels match the locale the phone sheet itself renders in. ``None`` means
    omit ``label`` on the wire so the phone falls back to its own labels.
    """
    if not isinstance(limit.label, str) or not limit.label:
        return None
    limit_id = limit.id if isinstance(limit.id, str) else ""
    if limit_id.endswith(":user-spend") and metered_only_usage(report.provider):
        from local_operator.i18n.keys import providers_radient as kr
        from local_operator.i18n.messages import render_resolved

        return limit.label if limit.label == render_resolved(kr.usage_user_spend()) else None
    if limit_id.endswith(":key-spend"):
        from local_operator.i18n.keys import relay_shell as krs
        from local_operator.i18n.messages import render_resolved

        if limit.label == render_resolved(krs.usage_api_key_spend()):
            return limit.label
    if report.provider == "openai" and limit_id == "openai:credits":
        from local_operator.i18n.keys import providers_openai as ko
        from local_operator.i18n.messages import render_resolved

        return limit.label if limit.label == render_resolved(ko.usage_extra_credits()) else None
    if report.provider == "radient":
        from local_operator.i18n.keys import providers_radient as kr
        from local_operator.i18n.messages import render_resolved

        if not isinstance(limit.label, str) or not limit.label:
            return None
        allowed_radient = {
            render_resolved(kr.usage_credit_balance()),
            render_resolved(kr.usage_key_spend()),
            render_resolved(kr.usage_user_spend()),
            render_resolved(kr.usage_metered_label()),
            render_resolved(kr.usage_complimentary_label()),
        }
        return limit.label if limit.label in allowed_radient else None
    if report.provider != "openrouter":
        return None
    if not isinstance(limit.label, str) or not limit.label:
        return None
    from local_operator.i18n.keys import providers_openrouter as k
    from local_operator.i18n.messages import render_resolved

    allowed = {
        render_resolved(k.usage_credits_balance()),
        render_resolved(k.usage_key_limit()),
        render_resolved(k.usage_key_spend()),
        render_resolved(k.usage_total_spend()),
        render_resolved(k.usage_workspace_budget()),
        render_resolved(k.usage_member_budget()),
        render_resolved(k.usage_guardrail_budget()),
        render_resolved(k.usage_budget_fallback()),
    }
    return limit.label if limit.label in allowed else None


META_MUSE_PASSIVE_NOTE = "Last response allowance; refresh does not query Muse."
META_MUSE_STALE_NOTE = (
    "Stale response allowance; current usage unknown; refresh does not query Muse."
)
META_MUSE_NO_OBSERVATION_NOTE = "No allowance observation recorded; refresh does not query Muse."
META_MUSE_USAGE_NOTES = frozenset(
    {
        META_MUSE_ALLOWANCE_NOTE,
        META_MUSE_PASSIVE_NOTE,
        META_MUSE_STALE_NOTE,
        META_MUSE_NO_OBSERVATION_NOTE,
    }
)
META_MUSE_OBSERVATION_TTL_MS = 5 * 60 * 1000


def meta_muse_usage_report(creds: dict[str, Any] | None) -> UsageReport:
    """Expose recent passive Responses quota, never a login snapshot as current.

    The real account's key-mint receipt remained 0/0 while Responses SSE carried
    47/72 used-percent. No inference is purchased merely to refresh /usage:
    failover persists receipts from ordinary requests on their owning auth row.
    Limit their display lifetime to five minutes (or their reset, if sooner),
    preserving the actual observation timestamp even when meters become unknown.
    """
    from local_operator.providers.meta_muse_usage import subscription_observation

    note = META_MUSE_PASSIVE_NOTE
    # No observation is not a just-fetched reading. Zero is the existing
    # non-observation stamp: freshness/quota consumers require fetched_at > 0.
    unknown = UsageReport(provider="meta-muse", fetched_at=0, notes=META_MUSE_NO_OBSERVATION_NOTE)
    raw = (creds or {}).get("subscription_observation")
    if not isinstance(raw, dict):
        return unknown
    stamp = raw.get("observedAtMs")
    if isinstance(stamp, bool) or not isinstance(stamp, (int, float)):
        return unknown
    observed_at = _num(stamp)
    if observed_at is None or not 0 < observed_at <= time.time() * 1000:
        return unknown
    try:
        receipt = subscription_observation(raw)
    except (OverflowError, ValueError):
        # The store can outlive parser versions. Corrupt metadata must not
        # disappear via the controller's exception isolation or invent a meter.
        return unknown
    if receipt is None:
        return unknown
    # A sign-in receipt is not evidence of current quota, even when it
    # contains explicit zeros. Hide unverified/expired meters rather than
    # letting them look like fresh capacity; keep the stamp for the age label.
    stale_note = None
    if raw.get("source") != "responses":
        stale_note = META_MUSE_ALLOWANCE_NOTE
    elif time.time() * 1000 - observed_at > META_MUSE_OBSERVATION_TTL_MS:
        stale_note = META_MUSE_STALE_NOTE
    elif any(
        isinstance(entry, dict)
        and entry.get("resetsAtMs") is not None
        and entry["resetsAtMs"] <= time.time() * 1000
        for entry in (receipt.get("window"), receipt.get("weekly"))
    ):
        stale_note = META_MUSE_STALE_NOTE
    if stale_note:
        return UsageReport(provider="meta-muse", fetched_at=int(observed_at), notes=stale_note)
    limits: list[UsageLimit] = []
    for name in ("window", "weekly"):
        entry = receipt.get(name)
        if not isinstance(entry, dict):
            continue
        # Meta omits the duration on its weekly receipt; the named weekly
        # bucket is seven days, not a missing/unmapped second allowance.
        duration = entry.get("windowDurationMins", 10080 if name == "weekly" else 300)
        label = _window_label(
            duration * 60 if duration is not None else None,
            "Weekly" if name == "weekly" else "Window",
        )
        limits.append(
            UsageLimit(
                id=f"meta-muse:{name}",
                label=label,
                amount=UsageAmount(used_fraction=entry["usedPercent"] / 100, unit="percent"),
                window="weekly" if name == "weekly" else "rolling",
                resets_at_ms=entry.get("resetsAtMs"),
                # Both windows gate the subscription account, not one model.
                shared=True,
            )
        )
    return UsageReport(provider="meta-muse", fetched_at=int(observed_at), limits=limits, notes=note)


async def _run_fetcher(
    client: httpx.AsyncClient,
    kind: FetcherKind,
    secret: str,
    account_id: str | None,
    *,
    creds: dict[str, Any] | None = None,
    renew_openai: RenewBearer | None = None,
    provider_id: str = "",
) -> UsageReport | None:
    """One fetcher by kind. Split out so the credential choice above stays legible."""
    if kind == "metered-api-spend":
        pid = provider_id or (
            str(creds.get("provider_id") or "") if isinstance(creds, dict) else ""
        )
        return await fetch_metered_api_key_report(
            pid,
            account_id,
            client=client,
            secret=secret,
            allow_plan_label_for_priced=None,
        )
    if kind == "meta-muse-observation":
        return meta_muse_usage_report(creds)
    if kind == "google-ai-ultra-observation":
        return google_ai_ultra_usage_report(creds or {})
    if kind == "openrouter":
        return await fetch_openrouter(client, secret)
    if kind == "anthropic-oauth":
        return await fetch_anthropic_oauth(client, secret)
    if kind == "openai-oauth":
        return await fetch_openai_oauth(client, secret, account_id, renew_bearer=renew_openai)
    if kind == "kimi-oauth":
        return await fetch_kimi_oauth(client, secret)
    if kind == "moonshot-balance":
        return await fetch_moonshot_balance(client, secret)
    if kind == "deepseek-balance":
        return await fetch_deepseek_balance(client, secret)
    if kind == "radient-balance":
        return await fetch_radient_balance(client, secret)
    if kind == "radient-spend":
        return await fetch_radient_spend(client, secret)
    if kind == "zai-quota":
        return await fetch_zai_quota(client, secret)
    if kind == "xai-oauth":
        return await fetch_xai_oauth(client, secret)
    if kind == "qwencloud-console-usage":
        # Neither credential kind in the `_FETCHERS` pair: a console session
        # cookie stored in its own namespace. ``secret`` is unused.
        ticket = (creds or {}).get("ticket")
        if not ticket:
            return None
        return await fetch_qwencloud_console_usage(client, ticket)
    if kind == "qwencloud-token-plan":
        # Split-token provider: the wire bearer is the sk-sp key, but quota
        # needs the management token from the raw row. ``secret`` is the
        # mapped (wire) key, so only rows carrying ``access`` can report.
        management = (creds or {}).get("access")
        if not management:
            return None
        return await fetch_qwencloud_token_plan(client, management)
    return None


def usage_supported(provider: str) -> bool:
    """Whether ``provider`` has a live quota endpoint at all (either credential)."""
    return provider in USAGE_PROVIDERS


def usage_kinds(provider: str) -> tuple[bool, bool]:
    """``(has_oauth_route, has_api_key_route)`` for ``provider``.

    Exists so a UI can distinguish "this provider has no quota endpoint" from
    "it has one but not for the credential you hold". Those look identical in an
    empty table, and the second is the one the user can act on.
    """
    oauth_kind, api_kind = _FETCHERS.get(provider, (None, None))
    return oauth_kind is not None, api_kind is not None
