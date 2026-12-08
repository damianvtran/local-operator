"""Web-search configuration, status, and load-balanced execution."""

from __future__ import annotations

import threading
from collections.abc import Awaitable, Callable, Mapping
from pathlib import Path
from typing import Any

import httpx
from pydantic import ValidationError
from rich.cells import cell_len, set_cell_size

from local_operator.config import ConfigManager
from local_operator.i18n.keys import web_search as web_search_copy
from local_operator.i18n.messages import render
from local_operator.web_search.io import WebReadIO
from local_operator.web_search.models import (
    DEFAULT_WEB_SEARCH_CONFIG,
    PROVIDER_IDS,
    SearchProviderId,
    SearchResponse,
    SearchStrategy,
    WebSearchSettings,
)
from local_operator.web_search.providers import (
    LEG_MODE,
    PROVIDERS,
    ChainLeg,
    ProviderRefusedError,
    provider_refusal,
    provider_refusal_code,
    resolve_provider_bands,
    resolve_providers,
)

_ROUND_ROBIN_LOCK = threading.Lock()
_ROUND_ROBIN_OFFSET = 0


def coerce_search_settings(raw: object) -> WebSearchSettings:
    """Validate loose YAML while preserving safe defaults for malformed fields."""
    merged = dict(DEFAULT_WEB_SEARCH_CONFIG)
    if isinstance(raw, Mapping):
        merged.update(raw)

    providers = merged.get("providers")
    if not isinstance(providers, list):
        merged["providers"] = list(DEFAULT_WEB_SEARCH_CONFIG["providers"])  # type: ignore[arg-type]
    else:
        # Stable de-duplication also drops stale provider ids from older/future
        # configs. One typo must not prevent every other provider from loading.
        merged["providers"] = list(
            dict.fromkeys(value for value in providers if value in PROVIDER_IDS)
        )

    # Same de-dupe and unknown-id drop as the priority list, with one deliberate
    # difference: a malformed value (a string, a mapping, None) reads as "nothing
    # excluded" rather than raising. The absent key and its empty list mean the
    # same thing -- no exclusions -- so there is no migration to write and no
    # config that a hand-edited typo can turn into a disabled chain.
    excluded = merged.get("excluded_providers")
    if not isinstance(excluded, list):
        merged["excluded_providers"] = []
    else:
        merged["excluded_providers"] = list(
            dict.fromkeys(value for value in excluded if value in PROVIDER_IDS)
        )

    try:
        settings = WebSearchSettings.model_validate(merged)
    except ValidationError:
        settings = WebSearchSettings.model_validate(DEFAULT_WEB_SEARCH_CONFIG)
    settings.timeout_seconds = min(max(settings.timeout_seconds, 1.0), 120.0)
    return settings


def load_search_settings(manager: ConfigManager) -> WebSearchSettings:
    """Read the current search mapping from a configuration manager."""
    return coerce_search_settings(manager.get_config_value("web_search", None))


def save_search_settings(manager: ConfigManager, settings: WebSearchSettings) -> None:
    """Persist only the stable public search fields under ``values.web_search``."""
    manager.set_config_value("web_search", settings.model_dump(mode="json"))


def set_search_enabled(manager: ConfigManager, enabled: bool) -> WebSearchSettings:
    settings = load_search_settings(manager)
    settings.enabled = enabled
    save_search_settings(manager, settings)
    return settings


def set_provider_enabled(
    manager: ConfigManager,
    provider_id: SearchProviderId,
    enabled: bool,
) -> WebSearchSettings:
    """Enable = clear the exclusion; disable = commit one.

    ONE writer per fact. ``enable`` deliberately does NOT append to
    ``web_search.providers`` any more: that append would promote the provider into
    the priority prefix -- for a metered provider (deepseek, or a keyed exa) that
    is a spend decision the user did not make. ``set_provider_order`` is the verb
    for priority, and `search enable` now only says "not excluded".

    ``disable`` does not remove the id from ``providers`` either: removal could
    empty the prefix into a value the settings registry rejects, and exclusion
    already beats listing at resolve time -- so the stored list stays readable and
    both status surfaces print the row as ``excluded``.
    """
    settings = load_search_settings(manager)
    if enabled:
        settings.excluded_providers = [
            value for value in settings.excluded_providers if value != provider_id
        ]
    elif provider_id not in settings.excluded_providers:
        settings.excluded_providers = [*settings.excluded_providers, provider_id]
    save_search_settings(manager, settings)
    return settings


def set_search_strategy(
    manager: ConfigManager,
    strategy: SearchStrategy,
) -> WebSearchSettings:
    settings = load_search_settings(manager)
    settings.strategy = strategy
    save_search_settings(manager, settings)
    return settings


def set_provider_order(
    manager: ConfigManager,
    providers: list[SearchProviderId],
) -> WebSearchSettings:
    """Replace the priority prefix; callers validate ids before this point.

    Naming a provider here also CLEARS its exclusion: it is an explicit request to
    use it, and honouring an older "never" over the user's most recent instruction
    is the same class of lie this ordering model exists to fix.
    """
    settings = load_search_settings(manager)
    ordered = list(dict.fromkeys(providers))
    settings.providers = ordered
    settings.excluded_providers = [
        value for value in settings.excluded_providers if value not in ordered
    ]
    save_search_settings(manager, settings)
    return settings


def set_searxng_endpoint(manager: ConfigManager, endpoint: str) -> WebSearchSettings:
    settings = load_search_settings(manager)
    settings.searxng_endpoint = endpoint.rstrip("/")
    save_search_settings(manager, settings)
    return settings


def _next_offset(size: int) -> int:
    """Return one process-wide fair starting offset for a provider set."""
    global _ROUND_ROBIN_OFFSET
    if size <= 1:
        return 0
    with _ROUND_ROBIN_LOCK:
        offset = _ROUND_ROBIN_OFFSET % size
        _ROUND_ROBIN_OFFSET += 1
    return offset


def reset_round_robin_for_tests() -> None:
    """Reset deterministic state. Kept explicit so tests never reach into globals."""
    global _ROUND_ROBIN_OFFSET
    with _ROUND_ROBIN_LOCK:
        _ROUND_ROBIN_OFFSET = 0


TavilyOAuthSearch = Callable[[str, int], Awaitable[SearchResponse]]


def _tainted_refusal() -> str:
    from local_operator.harness.bridge_egress import SEARCH_PROVIDER_REFUSAL

    return SEARCH_PROVIDER_REFUSAL


class WebSearchService:
    """Resolve this install's provider chain and execute one search with fallback.

    The chain is ``prefix ++ rotating band ++ free-fallback band ++ metered band``
    (see ``providers.resolve_provider_bands``). ``round_robin`` rotates the start
    of the ROTATING band only -- never a band boundary, so a metered leg can never
    be rotated in front of a free one -- which spreads successful traffic across
    the free pool without sacrificing availability when a free tier is rate-limited
    or a scraper is challenged. ``ordered`` always walks the bands in declared
    order.
    """

    def __init__(
        self,
        settings: WebSearchSettings,
        config_dir: Path | None,
        *,
        transport: httpx.AsyncBaseTransport | None = None,
        tavily_oauth_search: TavilyOAuthSearch | None = None,
        io: WebReadIO | None = None,
        restrict_to: frozenset[str] | None = None,
    ) -> None:
        self.settings = settings
        #: Tighten-only provider allowlist, set while the session holds Team
        #: Bridge content (``harness/bridge_egress.py``, S-43/S-53). ``None``
        #: means unrestricted. When set, :meth:`candidates` removes every other
        #: provider (never adds or reorders) and REFUSES rather than falling
        #: back to an excluded one: an answer engine can dereference an
        #: attacker URL, so exhausting the index-only chain is an answer, not a
        #: reason to widen it. No approval lifts this.
        self.restrict_to = restrict_to
        #: The config root the store-first key readers resolve under. A bare path
        #: rather than the deleted ``CredentialManager``: the readers only ever
        #: read ``config_dir`` off it (PR2b).
        self.config_dir = config_dir
        self.transport = transport
        self.tavily_oauth_search = tavily_oauth_search
        self.io = io

    def resolve(self) -> list[SearchProviderId]:
        """The chain as this session will walk it, before rotation.

        NON-rotating on purpose: the singleflight key and every status surface
        need a value that is stable within a call (the rotation offset moves).
        """
        return resolve_providers(self.settings, self.config_dir)

    def candidates(self, forced_provider: SearchProviderId | None = None) -> list[SearchProviderId]:
        """The provider of every leg this call would walk, in order.

        A provider can appear TWICE (a keyed Tavily: its free leg in the pool and
        its keyed leg in the API_KEY band); the walk itself uses
        :meth:`candidate_legs`.
        """
        return [leg.provider for leg in self.candidate_legs(forced_provider)]

    def candidate_legs(self, forced_provider: SearchProviderId | None = None) -> list[ChainLeg]:
        if not self.settings.enabled:
            raise RuntimeError("Web search is disabled. Run `local-operator search on`.")
        bands = resolve_provider_bands(self.settings, self.config_dir)
        if forced_provider is not None:
            # Allowed iff it is in the resolved chain, so an EXCLUDED provider is
            # still refused (the forced path is also web_read's pin, and a pin must
            # not override an explicit "never"), while an available provider that
            # auto-joined a later band is allowed. The refusal says WHY and names
            # the command that can actually fix it (round-1 U3). Every leg of the
            # forced provider is walked, in band order: forcing a keyed Tavily
            # still tries its free tier before the key.
            forced = [leg for leg in bands.legs() if leg.provider == forced_provider]
            if not forced:
                # MODEL-FACING: English at this boundary, with a stable code for
                # machine consumers (tests match `.code`, never the prose).
                raise ProviderRefusedError(
                    forced_provider,
                    provider_refusal_code(forced_provider, self.settings),
                    "Search provider "
                    + provider_refusal(
                        forced_provider, self.settings, self.config_dir, locale="en"
                    ),
                )
            if self.restrict_to is not None and forced_provider not in self.restrict_to:
                raise RuntimeError(_tainted_refusal())
            return forced
        if self.restrict_to is not None:
            allowed = self.restrict_to
            restricted = [
                leg for leg in self._unrestricted_candidates() if str(leg.provider) in allowed
            ]
            if not restricted:
                raise RuntimeError(_tainted_refusal())
            return restricted
        return self._unrestricted_candidates()

    def _unrestricted_candidates(self) -> list[ChainLeg]:
        bands = resolve_provider_bands(self.settings, self.config_dir)
        # ONE rotating free pool: the listed free legs in their listed order, then
        # the auto-joined free band. Rotating only the auto band pinned the first
        # attempt to providers[0] on every install (round-1 M1/Q1/D2/U1).
        pool = [*bands.prefix, *bands.rotate]
        if self.settings.strategy == "round_robin" and len(pool) > 1:
            offset = _next_offset(len(pool))
            pool = pool[offset:] + pool[:offset]
        # THE BAND INVARIANT: FREE < NATIVE < RADIENT < API_KEY, and nothing after
        # the free pool rotates. A listed paid leg is resolved INTO its band rather
        # than left in the prefix, so no configuration crosses a band boundary.
        return [*pool, *bands.fallback, *bands.native, *bands.radient, *bands.metered]

    async def search(
        self,
        query: str,
        *,
        limit: int = 5,
        forced_provider: SearchProviderId | None = None,
    ) -> SearchResponse:
        clean_query = query.strip()
        if not clean_query:
            raise ValueError("Search query must not be empty")
        limit = min(max(limit, 1), 20)
        failures: list[str] = []
        candidates = self.candidate_legs(forced_provider)
        if not candidates:
            raise RuntimeError(
                "No web search providers are in this session's chain. Run "
                "`local-operator search enable duckduckgo`, or `local-operator search "
                "list` to see what is excluded."
            )

        timeout = httpx.Timeout(self.settings.timeout_seconds)
        owner = self.io or WebReadIO()
        try:
            return await self._search_with_client(
                owner, timeout, candidates, clean_query, limit, failures
            )
        finally:
            if self.io is None:
                await owner.aclose()

    async def _search_with_client(
        self,
        owner: WebReadIO,
        timeout: httpx.Timeout,
        candidates: list[ChainLeg],
        clean_query: str,
        limit: int,
        failures: list[str],
    ) -> SearchResponse:
        async with owner.client(
            ("search", self.settings.timeout_seconds, id(self.transport)),
            timeout=timeout,
            follow_redirects=True,
            transport=self.transport,
        ) as client:
            for leg in candidates:
                provider_id = leg.provider
                label = leg.label
                # The OAuth MCP delegate is Tavily's FREE tier on the user's own
                # account, so it runs on the free leg only -- never in front of
                # the keyed leg in the API_KEY band.
                if (
                    provider_id == "tavily"
                    and leg.band in ("rotate", "fallback")
                    and self.tavily_oauth_search is not None
                ):
                    try:
                        oauth_response = await self.tavily_oauth_search(clean_query, limit)
                    except Exception as error:
                        # OAuth MCP is an optional higher-trust transport. Its
                        # failure must not suppress Tavily's keyless/API path.
                        failures.append(f"tavily OAuth MCP: {error}")
                    else:
                        if oauth_response.sources or (oauth_response.answer or "").strip():
                            oauth_response.failures = list(failures)
                            return oauth_response
                        failures.append("tavily OAuth MCP: returned no results")
                if not leg.mode:
                    # Kept INSIDE the loop on purpose: a provider the user LISTED but
                    # that has no usable credential stays in the chain and reports
                    # `not configured` here, rather than being silently dropped from
                    # the chain the status surfaces describe.
                    if provider_id == "radient":
                        # Radient has no `search setup` credential, so the generic
                        # placeholder named nothing to do; its sign-in refusal names
                        # `local-operator login radient` (PR #4553 review round 1,
                        # R1-8). English: failure reasons reach the model.
                        failures.append(
                            f"{label}: "
                            + render(web_search_copy.radient_not_signed_in().code, {}, locale="en")
                        )
                    else:
                        failures.append(f"{label}: not configured")
                    continue
                # Pin the leg's mode for the transport (``providers.LEG_MODE``):
                # the free leg of a keyed provider must not spend the key.
                token = LEG_MODE.set(leg.mode)
                try:
                    response = await PROVIDERS[provider_id].search(
                        client,
                        self.config_dir,
                        self.settings,
                        clean_query,
                        limit,
                    )
                except Exception as error:  # one provider failure is the fallback trigger
                    # `str(error) or type(error).__name__`: a transport error whose
                    # message is empty -- httpx.ReadTimeout is the one that happens --
                    # used to render as a bare `exa: ` in the digest and, once the
                    # lead moved to the last leg, as an empty LEAD sentence in the
                    # cropped card (round-2 N4/Q2-2, round-1 Q3).
                    failures.append(f"{label}: {str(error) or type(error).__name__}")
                    continue
                finally:
                    LEG_MODE.reset(token)
                if not response.sources and not (response.answer or "").strip():
                    failures.append(f"{label}: returned no results")
                    continue
                # Price the search in ONE place for every provider: the
                # transports report usage, the price table and the token
                # arithmetic live in web_search.cost, and a transport that
                # already knows its own cost (it recorded usage mid-flight)
                # keeps it.
                if response.cost is None:
                    from local_operator.web_search.cost import estimate_search_cost

                    response.cost = estimate_search_cost(provider_id, response.usage)
                # The provider's OWN failures are preserved alongside the
                # chain's. Replacing them hid a provider's partial degradation
                # (a search that succeeded but whose optional enrichment pass
                # failed) at exactly the moment the caller needed to know why
                # the result looked thinner than expected.
                response.failures = [*failures, *response.failures]
                return response

        summary = "; ".join(failures) or "no candidates"
        # Name only what was TRIED, and put the COUNT first: a six-leg chain makes
        # the whole-prefix summary a ~1200-cell string, and the collapsed tool card
        # paints about 25 cells of it, so anything after the opening clause is always
        # cropped. Two rounds of measurement got here -- round 1 dropped the false
        # "All configured …" preamble, round 2 measured that the count sitting at
        # cell ~57 could never appear (`D2-1`), so the shape is now
        # `6/6 providers failed: <reason> (<tried list>)`: count, cause, and the
        # list for the expansion.
        #
        # One candidate covers both the forced call and the one-provider install,
        # and this function cannot tell them apart -- so the message says what is
        # true of either: this provider failed and no other was tried.
        if len(candidates) == 1:
            only = candidates[0].label
            detail = summary
            redundant = f"{only}: "
            if detail.startswith(redundant):
                detail = detail[len(redundant) :]
            raise RuntimeError(
                f"Web search failed: {detail} ({only!r} was the only provider tried)"
            )
        # Split each entry back into its provider and its reason. The reasons are in
        # the order the legs were TRIED, which is the order a reader wants them in.
        tried = [entry.partition(": ")[::2] for entry in failures]
        # Lead with the first reason that says something. `not configured` is a
        # placeholder (the leg was never going to run) and an empty reason is a
        # formatting artefact -- leading with either is how the cropped card came to
        # show `Web search failed: not configured` while the leg that actually failed
        # on the wire was named later (round-2 N4/Q2-2).
        lead = _short_reason(
            next(
                (reason for _provider, reason in tried if reason and reason != "not configured"),
                tried[-1][1] if tried else "no candidates",
            ),
            LEAD_REASON_CELLS,
        )
        # COUNT FIRST, because the collapsed tool card paints ~25 cells of this
        # string and the trailing list is always cropped: `6/6 providers failed: …`
        # puts the count, the fact and the start of the cause inside that budget,
        # and the tried list stays for the expansion (round-2 D2-1).
        # ...and every leg stays named after it, each with a SHORT reason: the
        # expansion is where a diagnostic belongs, and round 2 asked for the
        # per-leg breakdown back (`tried:` names the order the legs were attempted
        # in, which under round-robin is this call's order and not a stable chain
        # order). Short because six legs carrying their FULL reason text blew the
        # card's 432-cell reason budget and re-truncated the expansion the round-2
        # shape had just fixed (round-3 D3-2) -- the lead already carries one reason
        # in full, and the rest only have to be recognisable.
        # Per-leg cap derived from the chain being printed (the lift the caps'
        # comment spells out): a native/Radient/keyed-leg chain can be 13 legs,
        # and a fixed 30-cell cap would fold its tail out of the card. Never
        # above 30, so a six-leg chain keeps the measured shape it had.
        ids = sum(cell_len(provider_id) for provider_id, _reason in tried)
        legs = max(len(tried), 1)
        per_leg = max(
            MIN_PER_LEG_REASON_CELLS,
            min(
                PER_LEG_REASON_CELLS,
                (REASON_MAX_CELLS - 32 - LEAD_REASON_CELLS - ids - 4 * legs) // legs,
            ),
        )
        breakdown = "; ".join(
            f"{provider_id}: {_short_reason(reason, per_leg)}" for provider_id, reason in tried
        )
        # The count is of PROVIDERS, as the sentence says: a keyed dual-mode
        # provider is walked twice (free leg, then key), so counting legs printed
        # "13/13 providers" for 11 providers. The tried list still names every
        # leg (`tavily`, `tavily (key)`) (PR #4553 review round 1, R1-7).
        providers = len({leg.provider for leg in candidates})
        raise RuntimeError(
            f"{providers}/{providers} providers failed: {lead} " f"(tried: {breakdown})"
        )


#: How much of a reason the failure digest keeps, per part of the message.
#:
#: The tool card renders the whole message inside `REASON_MAX_CELLS` (432 CELLS /
#: 8 rows, `tui/widgets/tool_card.py`), so every figure here -- and the crop that
#: honours it -- is in CELLS, never characters: a double-width script spends two
#: cells per character, and a character-counted crop left a CJK reason at roughly
#: twice the budget (round-4 N8). Six legs quoting their FULL reason is ~1400
#: cells, which is what truncated round 3's expansion at `… 11 more lines` and hid
#: which other legs failed (round-3 D3-2). Measured, not guessed: the fixed text is
#: 32 cells, a leg costs `cell_len(id) + 2 + cap + 2`, and the lead gets the rest --
#: six legs on the operator's chain measure 406 of 432 cells for an ASCII 503 body
#: and 407 for a CJK one, where the character-counted crop measured 636 and the
#: card folded again.
#:
#: THE BOUND IS THE CHAIN LENGTH, not the message shape: these two caps are computed
#: for SIX legs, which is the operator's chain and the longest one a fixed cap covers.
#: The cost is linear in the leg count -- a seventh leg measures 445 cells and nine
#: measure 527, against the same 432-cell budget -- so a longer chain folds the TAIL
#: of the expansion (`… N more lines`) while the collapsed row keeps the count and the
#: cause it always carried. A seventh leg is one key away on an install with a
#: DeepSeek login and a Brave key; it is recorded here rather than papered over
#: (round-4 N9), because lifting it changes what the common case costs the reader.
#: The lift is one line in `_search_with_client` where the digest is composed:
#: derive the per-leg cap from the chain about to be printed rather than fixing it at
#: 30 -- spend the fixed text (32 cells), the lead, the ids and the four cells of
#: per-leg punctuation, then divide what is left by the leg count:
#: `cap = (REASON_MAX_CELLS - 32 - LEAD_REASON_CELLS - ids - 4 * n) // n`. Computed
#: on this catalogue that is 33 cells at the current six legs, 27 at seven, 22 at
#: eight and 19 at nine -- so it names every leg, and past six it stops fitting the
#: common transport reason (30 cells) whole. That trade is the reason this is its own
#: change rather than a widening here.
#:
#: The lead keeps the most room because it is what the collapsed card shows; the
#: per-leg cap is 30 because that is exactly the common transport reason
#: (`All connection attempts failed`), so the usual case is not truncated at all.
LEAD_REASON_CELLS = 128
PER_LEG_REASON_CELLS = 30
#: The tool card's whole reason budget (``tui.widgets.tool_card.REASON_MAX_CELLS``),
#: restated because importing the TUI widget module into the search service
#: would put the TUI on every CLI search's import path;
#: ``test_service`` pins the two values equal.
REASON_MAX_CELLS = 432
#: Floor for the computed per-leg cap: below ~8 cells a reason stops being
#: recognisable at all, and the leg ids alone still name every leg.
MIN_PER_LEG_REASON_CELLS = 8


def _short_reason(reason: str, cap: int) -> str:
    """A reason cut to ``cap`` CELLS, with an ellipsis when it was cut.

    Cells rather than characters because the budget this exists to respect is the
    card's ``REASON_MAX_CELLS``, and the card measures it with ``cell_len``: a
    character-counted crop spent 1 cell per CJK character where the terminal paints
    2, so a six-leg digest in a double-width script measured 636 cells against the
    432-cell budget and folded again -- the exact failure the caps were added to
    fix, surviving in the one case where the reader is furthest from the source
    (round-4 N8; the same digest measures 407 cells with the CJK body the test uses,
    which is the number the caps' comment carries). Measuring here with the card's own
    function is what keeps the two from disagreeing about what fits.

    ``set_cell_size`` is rich's cell-aware crop (it never adds an ellipsis of its
    own, and the early return above rules out its padding branch), so the result is
    ``cap`` cells including the ellipsis.
    """
    if cell_len(reason) <= cap:
        return reason
    return set_cell_size(reason, cap - 1).rstrip() + "…"


def search_settings_dict(settings: WebSearchSettings) -> dict[str, Any]:
    """JSON-friendly settings view for server/CLI callers."""
    return settings.model_dump(mode="json")
