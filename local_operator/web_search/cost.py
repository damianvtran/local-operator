"""What a web search costs, and the ledger that remembers it.

Search spend is real money that the model-token accounting never saw: DeepSeek's
native search bills a whole model turn, Tavily bills credits, and the paid
engines bill per query. A session's displayed cost that omits them understates
what the operator actually spent, and can understate it by a lot on a
search-heavy session -- so this module owns both halves of the problem:

* :func:`estimate_search_cost` prices ONE search from whatever the provider
  reported (tokens for DeepSeek/Perplexity, a published per-query rate for the
  rest, nothing for the free transports); and
* :class:`SearchSpendLedger` accumulates per-session and per-provider totals so
  ``/session`` and ``/analytics`` can show search spend as its own line rather
  than folding it into model cost.

Two conventions matter for honesty:

* ``None`` means "no published rate for this provider", which is NOT ``0.0``
  ("this search was free, and we know it"). The free transports of a keyed
  provider -- Tavily keyless, Perplexity anonymous, DuckDuckGo, SearXNG -- are
  genuinely ``0.0`` with a basis that says which free tier served them.
* Every cost carries a :class:`SearchCostBasis`. A token-derived figure is an
  ESTIMATE from list prices: measured against the DeepSeek account balance, the
  ledger moved more than the token arithmetic predicts, and that gap is not
  resolved (see the note on the provider's balance probe). Labelling the number
  is how the display can stay honest about that.

Prices are the vendors' published list rates as of 2026-09 and are inputs to an
estimate, not a bill.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

from local_operator.model import tariff
from local_operator.web_search.models import SearchCost, SearchResponse, SearchUsage

__all__ = [
    "DEEPSEEK_PEAK_INPUT_USD_PER_TOKEN",
    "DEEPSEEK_PEAK_OUTPUT_USD_PER_TOKEN",
    "DEEPSEEK_PEAK_CACHE_HIT_USD_PER_TOKEN",
    "PROVIDER_PRICE_NOTES",
    "PROVIDER_USD_PER_SEARCH",
    "SEARCH_SPEND",
    "SearchSpendLedger",
    "deepseek_is_peak_hour",
    "estimate_search_cost",
    "emit_search_spend",
]

#: deepseek-flash list price during PEAK hours, USD per token (i.e. per-1M rates
#: divided by 1e6). Peak is 01:00-04:00 and 06:00-10:00 UTC, Monday to Friday;
#: every other hour is half price. Source: api-docs.deepseek.com/quick_start/pricing.
#:
#: Kept here rather than read off the registry because this route is
#: Anthropic-wire and prices its OWN buckets (see ``_deepseek_cost``): its
#: input/cache semantics are not the chat route's, so borrowing the row's four
#: fields would silently import the other wire's arithmetic. They are the same
#: numbers as ``deepseek_models["deepseek-flash"]`` divided by 1e6, and
#: tests/unit/web_search/test_cost.py asserts exactly that, so the duplication
#: cannot drift unnoticed.
DEEPSEEK_PEAK_INPUT_USD_PER_TOKEN = 0.30 / 1_000_000
DEEPSEEK_PEAK_OUTPUT_USD_PER_TOKEN = 1.20 / 1_000_000
DEEPSEEK_PEAK_CACHE_HIT_USD_PER_TOKEN = 0.006 / 1_000_000

#: Published per-query rate, USD, for providers that bill per request rather than
#: per token. ``None`` for the free transports and for providers whose real cost
#: depends on their response usage.
PROVIDER_USD_PER_SEARCH: dict[str, float | None] = {
    "duckduckgo": 0.0,  # credential-free HTML search
    "tavily": 0.008,  # pay-as-you-go, 1 credit per basic search
    "deepseek": None,  # token-priced: see estimate_search_cost
    "perplexity": None,  # token-priced on Sonar; free when anonymous
    "brave": 0.004,  # $4 per 1,000 queries (Brave's own pricing page, 2026-09)
    "exa": 0.005,  # ≈$5 per 1,000 searches (list, 2026-09)
    # No rate we can verify for Parallel's KEYED Search API, so it is unpriced
    # rather than "free": the credential-free MCP tier is free (see the keyless
    # branch below), but the metered one must never render as $0.00.
    "parallel": None,
    "keenable": 0.004,  # $4 per 1,000 after the monthly free allowance (docs.keenable.ai/credits)
    "serpapi": 0.015,  # ≈$15 per 1,000 at the 5,000-search plan
    # Radient's hosted Tavily search: $0.01 per search from Radient credits. Only
    # the FALLBACK when a response arrives without the server's ``cost`` object --
    # a normal response carries the billed amount and the transport records it.
    "radient": 0.01,
    "searxng": 0.0,  # self-hosted
    # The native-search family prices ITSELF (``web_search.native.pricing``: the
    # vendor's per-search fee plus the host turn's tokens) and always sets
    # ``SearchResponse.cost``, so these are never read for a served search. None,
    # not a fee: a flat number here would understate the token half.
    "openai": None,  # $10 / 1,000 web_search calls + tokens; plan leg: no cash
    "anthropic": None,  # $10 / 1,000 searches + tokens
    "xai": None,  # $5 / 1,000 web_search calls + tokens
    "alibaba": None,  # Singapore $10 / 1,000 calls + tokens
    "google": None,  # $14 / 1,000 grounded queries + tokens (after a monthly free allowance)
    "kimi": None,  # $0.002 per non-empty search, no model turn
    "zai": None,  # GLM Coding Plan quota: no cash
    "mistral": None,  # $30 / 1,000 web_search calls + tokens
    "openrouter": None,  # billed usage.cost (engine fee + tokens), read per response
}

#: Why a provider's number looks the way it does. Rendered next to the estimate
#: so an operator can tell a list price from a measurement.
PROVIDER_PRICE_NOTES: dict[str, str] = {
    "duckduckgo": "credential-free; costs no money",
    "tavily": (
        "$0.008 per credit (1 per basic search); keyless mode is free within its monthly tier"
    ),
    "deepseek": "one model turn billed as tokens at deepseek-flash list price",
    "perplexity": "anonymous mode is free; Sonar bills tokens plus a per-request fee",
    "brave": "$4 per 1,000 queries, subscription",
    "exa": (
        "≈$5 per 1,000 searches on the REST API; the keyless MCP tier is free within its rate limit"
    ),
    "parallel": ("keyless MCP tier is free; no published rate for the keyed Search API"),
    "keenable": (
        "keyless MCP tier is free; with a key, 100,000 free requests a month, then $4 per 1,000"
    ),
    "radient": "$0.01 per search from Radient credits (Tavily), billed by Radient",
    "serpapi": "subscription plans; ≈$15 per 1,000 searches",
    "searxng": "self-hosted; costs no money",
    "openai": "$10 per 1,000 searches plus tokens on an API key; a ChatGPT plan moves no cash",
    "anthropic": (
        "$10 per 1,000 searches plus tokens; a Claude sign-in is priced as the API "
        "equivalent and drawn from extra usage"
    ),
    "xai": "$5 per 1,000 searches plus tokens",
    "alibaba": "$10 per 1,000 searches plus tokens (Singapore)",
    "google": (
        "$14 per 1,000 grounded queries plus tokens; Google's monthly free allowance "
        "is not visible here, so the figure is an upper estimate"
    ),
    "kimi": "$0.002 per search that returns results; empty or failed searches are free",
    "zai": "included in the GLM Coding Plan; moves no cash",
    "mistral": "$30 per 1,000 searches plus tokens",
    "openrouter": "billed by OpenRouter per response (search engine fee plus tokens)",
}

#: Basis strings, kept as constants so the display and the tests agree.
BASIS_FREE = "free"
BASIS_PER_SEARCH = "published per-search rate"
BASIS_TOKENS = "tokens at list price (estimate)"
BASIS_UNKNOWN = "no published rate"
#: Prefix for a cost the provider itself BILLED and reported (``billed by Radient
#: (tavily)``): a charge, not an estimate, so it is labelled apart from the
#: list-price bases above.
BASIS_BILLED = "billed by"


def deepseek_is_peak_hour(moment: datetime | None = None) -> bool:
    """Whether DeepSeek charges full price at ``moment`` (UTC, Mon-Fri).

    Peak is 01:00-04:00 and 06:00-10:00 UTC on weekdays; the rates halve outside
    it. The window is evaluated in UTC because that is how DeepSeek states it --
    pricing in local time would silently mis-price every off-hours session.

    A thin re-export of the shared schedule, kept under its own name (and in its
    own module) because tests and this module's own callers name it: the rule has
    ONE owner now (``local_operator.model.tariff``), so the search route's copy
    and the chat route's copy cannot drift into disagreeing about what peak
    means.
    """
    return tariff.is_peak(tariff.DEEPSEEK_TOU, moment)


#: Providers with a documented credential-free tier, so a ``keyless`` usage flag
#: means "free tier", not "unknown price". Kept as a set rather than one inline
#: ``provider_id == "tavily"`` test because the two MCP providers joined the same
#: class: each documents anonymous access as its free tier (tavily's official
#: keyless mode; Exa's "rate-limited free-tier access for users without a key";
#: Parallel's "free to use -- no API key required").
KEYLESS_FREE_PROVIDERS = frozenset({"tavily", "exa", "parallel", "keenable"})


def _deepseek_cost(usage: SearchUsage, moment: datetime | None) -> SearchCost:
    peak = deepseek_is_peak_hour(moment)
    scale = tariff.scale_at(tariff.DEEPSEEK_TOU, moment)
    # The search route is the ANTHROPIC Messages wire, whose ``input_tokens``
    # EXCLUDES the cached reads -- the distinction ``model/configure.py`` spells
    # out in ``_cache_tokens_are_inside_input``. (That helper keys off the MODEL
    # provider's wire, and the model-side ``deepseek`` provider is
    # OpenAI-compatible, so it would answer the wrong question here: this
    # endpoint is Anthropic-shaped regardless of who serves the chat route.) The
    # two counts are therefore ADDED. Subtracting them -- the OpenAI-shaped
    # reading -- charged nothing for fresh input on a cache-dominated turn, which
    # under-charged every enriched search and every page read.
    usd = (
        (usage.input_tokens or 0) * DEEPSEEK_PEAK_INPUT_USD_PER_TOKEN
        + (usage.cache_read_tokens or 0) * DEEPSEEK_PEAK_CACHE_HIT_USD_PER_TOKEN
        + (usage.output_tokens or 0) * DEEPSEEK_PEAK_OUTPUT_USD_PER_TOKEN
    ) * scale
    window = "peak" if peak else "off-peak"
    return SearchCost(
        usd=round(usd, 6),
        basis=f"{BASIS_TOKENS}, {window}",
        priced_from_usage=True,
    )


def emit_search_spend(callback: Any, response: SearchResponse) -> None:
    """Both search tools account for the leg that answered, not a configured key.

    Tavily, for example, can be keyed, keyless, OAuth-MCP or the vendor
    behind Radient. Only Radient's own receipt upgrades an estimate to a bill.
    """
    from local_operator.session.channel_spend import emit_web_spend

    funding = {"api-key": "api_key", "plan": "subscription"}.get(response.auth_mode)
    if response.provider == "radient" or response.auth_mode == "radient-credits":
        funding = "usage_based"
    elif response.extra_usage:
        funding = "extra_credits"
    server_basis = response.cost.server_basis if response.cost else None
    emit_web_spend(
        callback,
        channel="search",
        provider=response.provider,
        funding=funding,
        usd=response.cost.usd if response.cost else None,
        server_basis=server_basis,
        usage_record_id=(response.request_id or "") if server_basis is not None else "",
    )


def estimate_search_cost(
    provider_id: str,
    usage: SearchUsage | None = None,
    *,
    moment: datetime | None = None,
) -> SearchCost:
    """Price one search on ``provider_id`` from its published rate or its usage.

    ``usage`` wins wherever a provider reports tokens, because a billed token
    count beats any per-query approximation. Providers whose transport has no
    usage to report fall back to the published per-query rate, and a provider
    with neither is reported as unpriced (``usd=None``) rather than as free.
    """
    if provider_id == "deepseek":
        if usage is not None and (usage.input_tokens or usage.output_tokens):
            return _deepseek_cost(usage, moment)
        # No usage captured: UNPRICED, not a guessed median. An earlier comment
        # here claimed a "measured median" fallback that the code never had, and
        # promising a number the ledger cannot defend is the one thing this
        # module refuses to do -- the row is counted in ``unpriced_searches`` so
        # the total reads as the floor it is.
        return SearchCost(
            usd=None,
            basis=f"{BASIS_TOKENS}; usage not captured",
            priced_from_usage=False,
        )

    if provider_id == "perplexity":
        if usage is not None and not usage.keyless:
            # A KEYED request is Sonar, and Sonar bills: $1/1M input and output
            # tokens plus a per-request search fee that varies with context size
            # (published prices, verified against Perplexity's rate pages; the
            # fee is the $5/1,000 the note already carried). The anonymous tier
            # below is the free one -- keyed traffic was reaching it by accident,
            # because the keyed response reported no usage at all.
            fee = 0.005
            # Clamped at zero: a negative token count cannot make a request cost
            # less than its own fee, and an unclamped sum priced ``(-100, -100)``
            # at $0.0048 -- BELOW the fee -- while claiming ``priced_from_usage``
            # (round-2 review NIT-1).
            tokens = max(0, usage.input_tokens or 0) + max(0, usage.output_tokens or 0)
            if not tokens:
                # The API answered without a usage block: the request fee is
                # still real, and the tokens are unknown rather than zero, so
                # this is a FLOOR -- which ``priced_from_usage=False`` marks.
                return SearchCost(
                    usd=fee,
                    basis="Sonar list price: request fee; token usage not reported",
                    priced_from_usage=False,
                )
            return SearchCost(
                usd=round(fee + tokens * 1e-6, 6),
                basis="Sonar list price: $5/1,000 requests + $1/1M tokens",
                priced_from_usage=True,
            )
        if usage is None:
            # No usage AND no tier flag: the estimator cannot tell the free
            # anonymous tier from a keyed call whose usage was lost, and guessing
            # "free" is the claim round-1 MAJOR-1 was about. Unpriced is the
            # honest third answer, and it is the module's stated default for a
            # provider with nothing to price from (round-2 review R2-MINOR-1).
            return SearchCost(
                usd=None,
                basis="no usage reported; tier unknown",
                priced_from_usage=False,
            )
        return SearchCost(usd=0.0, basis=f"{BASIS_FREE} (anonymous)", priced_from_usage=False)

    if provider_id in KEYLESS_FREE_PROVIDERS and usage is not None and usage.keyless:
        return SearchCost(usd=0.0, basis=f"{BASIS_FREE} (keyless tier)", priced_from_usage=False)

    rate = PROVIDER_USD_PER_SEARCH.get(provider_id)
    if rate is None:
        return SearchCost(usd=None, basis=BASIS_UNKNOWN, priced_from_usage=False)
    if rate == 0.0:
        return SearchCost(usd=0.0, basis=BASIS_FREE, priced_from_usage=False)
    credits = usage.credits if usage is not None and usage.credits else 1
    return SearchCost(
        usd=round(rate * credits, 6),
        basis=f"{BASIS_PER_SEARCH} ({PROVIDER_PRICE_NOTES.get(provider_id, '')})".strip(),
        priced_from_usage=False,
    )


@dataclass
class ProviderSearchSpend:
    """One provider's contribution to a search-spend total."""

    provider: str
    searches: int = 0
    usd: float = 0.0
    #: Unpriced OPERATIONS, searches and reads alike: the field counts both
    #: kinds because the money is what it exists to qualify, and the name is a
    #: reminder of which kind is the common one rather than a filter. Read
    #: ``unpriced_reads`` beside it to split them.
    unpriced_searches: int = 0
    #: Unpriced READ operations, so a note can attach the tally to the kind it
    #: belongs to instead of pairing a search count with a read's missing price.
    unpriced_reads: int = 0
    #: Operations this provider served at a KNOWN price of exactly zero (a free
    #: tier), and those it served for a known non-zero price. Counted at the
    #: WRITE, where the price of each individual call is still in hand: the
    #: stored ``usd`` is a sum, so a provider that mixed a free and a paid call
    #: could not be split correctly at render time.
    free_operations: int = 0
    paid_operations: int = 0
    #: The same split in MONEY, accumulated at the write for the reason the
    #: counts are: a summed ``usd`` cannot be divided back into its free and
    #: paid parts at render time, and "how much of this was free?" is the
    #: question the counts alone only half answer.
    free_usd: float = 0.0
    paid_usd: float = 0.0
    bases: set[str] = field(default_factory=set)
    #: ``search`` or ``read``. A page read is not a search -- it runs no query
    #: and bills no provider search -- and it is recorded under its own provider
    #: key so the money lands in the total without inflating the search count.
    #: The kind is what lets a caller LABEL it correctly; a row that exists to
    #: separate reads from searches must not be rendered as one of them.
    kind: str = "search"
    reads: int = 0

    def add(self, usd: float | None, basis: str, *, kind: str = "search") -> None:
        if kind == "read":
            self.reads += 1
        else:
            self.searches += 1
        if usd is None:
            self.unpriced_searches += 1
            if kind == "read":
                self.unpriced_reads += 1
        else:
            self.usd += usd
            if usd > 0:
                self.paid_operations += 1
                self.paid_usd += usd
            else:
                self.free_operations += 1
                self.free_usd += usd
        if basis:
            self.bases.add(basis)

    @property
    def count(self) -> int:
        """Everything this row covers, whichever kind it is."""
        return self.searches + self.reads

    def as_dict(self) -> dict[str, Any]:
        return {
            "provider": self.provider,
            "kind": self.kind,
            "searches": self.searches,
            "reads": self.reads,
            "count": self.count,
            "usd": round(self.usd, 6),
            "unpriced_searches": self.unpriced_searches,
            "unpriced_reads": self.unpriced_reads,
            "free_operations": self.free_operations,
            "paid_operations": self.paid_operations,
            "free_usd": round(self.free_usd, 6),
            "paid_usd": round(self.paid_usd, 6),
            "basis": "; ".join(sorted(self.bases)),
        }


@dataclass
class SearchSpendTotals:
    """Search spend across one session, or across the whole process."""

    searches: int = 0
    usd: float = 0.0
    unpriced_searches: int = 0
    #: Page reads (``web_read``), counted apart from searches because they are
    #: not queries: the money belongs in the total, the count does not belong in
    #: the search count.
    reads: int = 0
    #: Unpriced reads, so the total's note can name the kind the missing price
    #: belongs to (see ``ProviderSearchSpend.unpriced_searches``).
    unpriced_reads: int = 0
    #: Free and paid operations, counted exactly (see
    #: ``ProviderSearchSpend.free_operations``). This is the pair that answers
    #: "how much of this was free?", which the money alone cannot: $0.0000 of
    #: spend and no search at all look identical in dollars.
    free_operations: int = 0
    paid_operations: int = 0
    #: The same split in MONEY, accumulated at the write for the reason the
    #: counts are: a summed ``usd`` cannot be divided back into its free and
    #: paid parts at render time, and "how much of this was free?" is the
    #: question the counts alone only half answer.
    free_usd: float = 0.0
    paid_usd: float = 0.0
    by_provider: dict[str, ProviderSearchSpend] = field(default_factory=dict)

    @property
    def priced_searches(self) -> int:
        return self.searches - self.unpriced_searches

    @property
    def operations(self) -> int:
        """Searches plus reads: everything that cost money here."""
        return self.searches + self.reads

    def as_dict(self) -> dict[str, Any]:
        return {
            "searches": self.searches,
            "reads": self.reads,
            "operations": self.operations,
            "free_operations": self.free_operations,
            "paid_operations": self.paid_operations,
            "free_usd": round(self.free_usd, 6),
            "paid_usd": round(self.paid_usd, 6),
            "usd": round(self.usd, 6),
            "unpriced_searches": self.unpriced_searches,
            "by_provider": [entry.as_dict() for entry in self.by_provider.values()],
        }


class SearchSpendLedger:
    """Process-wide, session-keyed search spend.

    Deliberately process-wide rather than passed down: the tool that spends the
    money and the panels that display it are constructed far apart (the tool has
    a ``ToolContext``; the panels have the app), and threading a ledger through
    the whole harness for a display total would touch every layer in between.
    ``session_id`` is what keeps it honest -- a total is always asked for BY
    session, and ``overall()`` exists for the cross-session view.

    Not persisted here: a resumed session re-reads its spend from the transcript
    (the tool result carries the cost) exactly as it recovers model cost. This
    ledger is the live-session view.
    """

    def __init__(self) -> None:
        self._sessions: dict[str, SearchSpendTotals] = {}
        self._lock = threading.Lock()

    def record(
        self,
        session_id: str,
        provider: str,
        cost: SearchCost | None,
        *,
        searches: int = 1,
        kind: str = "search",
    ) -> ProviderSearchSpend:
        key = session_id or "unattributed"
        usd = cost.usd if cost is not None else None
        basis = cost.basis if cost is not None else ""
        with self._lock:
            totals = self._sessions.setdefault(key, SearchSpendTotals())
            entry = totals.by_provider.setdefault(
                provider, ProviderSearchSpend(provider=provider, kind=kind)
            )
            for _ in range(max(searches, 1)):
                if kind == "read":
                    totals.reads += 1
                else:
                    totals.searches += 1
                if usd is None:
                    totals.unpriced_searches += 1
                    if kind == "read":
                        totals.unpriced_reads += 1
                else:
                    totals.usd += usd
                    if usd > 0:
                        totals.paid_operations += 1
                        totals.paid_usd += usd
                    else:
                        totals.free_operations += 1
                        totals.free_usd += usd
                entry.add(usd, basis, kind=kind)
            return entry

    def session(self, session_id: str) -> SearchSpendTotals:
        with self._lock:
            return self._sessions.get(session_id or "unattributed", SearchSpendTotals())

    def overall(self) -> SearchSpendTotals:
        with self._lock:
            merged = SearchSpendTotals()
            for totals in self._sessions.values():
                merged.searches += totals.searches
                merged.reads += totals.reads
                merged.usd += totals.usd
                merged.unpriced_searches += totals.unpriced_searches
                merged.unpriced_reads += totals.unpriced_reads
                merged.free_operations += totals.free_operations
                merged.paid_operations += totals.paid_operations
                merged.free_usd += totals.free_usd
                merged.paid_usd += totals.paid_usd
                for provider, entry in totals.by_provider.items():
                    target = merged.by_provider.setdefault(
                        provider, ProviderSearchSpend(provider=provider, kind=entry.kind)
                    )
                    target.searches += entry.searches
                    target.reads += entry.reads
                    target.usd += entry.usd
                    target.unpriced_searches += entry.unpriced_searches
                    target.unpriced_reads += entry.unpriced_reads
                    target.free_operations += entry.free_operations
                    target.paid_operations += entry.paid_operations
                    target.free_usd += entry.free_usd
                    target.paid_usd += entry.paid_usd
                    target.bases |= entry.bases
            return merged

    def forget(self, session_id: str) -> None:
        with self._lock:
            self._sessions.pop(session_id or "unattributed", None)

    def reset(self) -> None:
        with self._lock:
            self._sessions.clear()


#: The process-wide ledger the tool writes and the panels read.
SEARCH_SPEND = SearchSpendLedger()
