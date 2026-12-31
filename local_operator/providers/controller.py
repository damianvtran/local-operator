"""ProviderController — the TUI's window into providers, credentials, models
and usage.

One narrow facade over the provider, credential, model and usage layers: it
is exactly what the slash-command UX needs and nothing the TUI must not
reach. The app gets ONE instance injected by ``cli.py``; it owns
no terminal I/O (login is invoked with caller-provided callbacks, the same
interactive-login control flow) and no session state.

Read/credential surfaces are sync and I/O-free. Anything that touches the
network (usage fetches, OAuth refresh during login) is async and belongs in
a ``run_worker`` so the Textual message thread never blocks.
"""

from __future__ import annotations

import asyncio
import dataclasses
import logging
import os
import random
import sqlite3
import time
from typing import (
    TYPE_CHECKING,
    Any,
    Callable,
    ClassVar,
    Collection,
    Mapping,
    Protocol,
    cast,
)
from weakref import WeakKeyDictionary

import httpx

from local_operator.harness.types import AbortSignal, ModelSpec
from local_operator.model.catalogue import DEFAULT_TTL_S
from local_operator.model.configure import (  # noqa: F401  (used by callers)
    build_model_spec,
)
from local_operator.model.discovery import (
    FAILED_LISTING_STATUSES,
    NO_LISTING_PROVIDERS,
    DiscoveredModel,
    available_models,
    cached_available_models,
    invalidate_listing,
    is_meta_route_id,
)
from local_operator.model.naming import is_missing_or_echo_name, model_label
from local_operator.model.registry import static_models
from local_operator.providers.quota_runout import (
    attach_quota_runout,
    refresh_cached_estimates,
)
from local_operator.providers.qwencloud_console import (
    QWENCLOUD_CONSOLE_PROVIDER,
    QWENCLOUD_TICKET_SECRET_NAME,
)
from local_operator.providers.registry import (
    AGGREGATOR_PROVIDERS,
    PROVIDER_REGISTRY,
    ProviderDefinition,
    credential_provider_id,
    get_provider_definition,
    is_decision_only,
    is_media_only,
    is_speech_only,
    list_login_providers,
    resolve_env_key,
    stored_env_key_configures,
    stored_provider_env_keys,
)
from local_operator.providers.usage import (
    USAGE_PROVIDERS,
    ResetConsumeResult,
    UsageReport,
    consume_openai_reset_credit,
    fetch_usage,
    metered_only_usage,
    usage_kinds,
    usage_supported,
)
from local_operator.providers.usage_cache import (
    USAGE_ACCOUNT_MAX_FAILURES,
    USAGE_FAILURE_BACKOFF_MS,
    USAGE_REPORT_TTL_MS,
    USAGE_UNAVAILABLE_RETRY_MS,
    UsageCacheStore,
    account_backoff_ms,
    account_preflight_key,
    credential_ref_for_row,
    default_cache_path,
    fingerprint_accounts,
    fingerprint_secret,
    provider_cache_key,
    report_identity_key,
)

if TYPE_CHECKING:  # auth_store stays off this module's runtime import graph
    from pathlib import Path

    from local_operator.providers.auth_store import (
        AuthStore,
        OAuthAccess,
        StoredCredential,
    )
    from local_operator.providers.oauth.callback_server import LoginCallbacks

LoginCallbackFactory = Callable[[ProviderDefinition], "LoginCallbacks"]

logger = logging.getLogger("local_operator.providers.controller")

#: Bounded per-provider concurrency cap for parallel OAuth account usage fetches.
_ACCOUNT_FETCH_CONCURRENCY = 4


class _UsageFlightLeaderCancelled(Exception):
    """Internal signal that a single-flight ``fetch_usage`` leader was cancelled."""


#: How long an empty refresh keeps deferring to old data before it is believed.
#: The empty-over-data heuristic reads a blank answer over non-empty history as
#: an outage — but a provider that GENUINELY went quota-less (plan lapsed,
#: account emptied) would otherwise be re-fetched on every cool-down forever,
#: because each ``write_failure`` keeps the old row alive. Once the last real
#: data is this old, consecutive empty answers are accepted as the truth and
#: negative-cached at full TTL. Half an hour: long enough to ride out any
#: plausible rate-limit window, short enough that a lapsed plan stops burning
#: a request per warm tick the same day.
EMPTY_OVER_DATA_ACCEPT_MS = 30 * 60_000

#: Provider ids whose usage-reset credits this facade can spend.
#:
#: Both spellings of the ChatGPT login: ``openai`` and its device-code flavour
#: ``openai-device`` share one stored credential set (see
#: ``auth_store._storage_id``), and reports may carry either id, so refusing one
#: spelling would make the affordance dead for half the users. Anthropic is
#: absent on purpose -- its plan has no reset-credit product, so there is
#: nothing to redeem and no endpoint to call.
_RESET_CREDIT_PROVIDERS = frozenset({"openai", "openai-device"})

#: The listing TTL the ``/model`` picker asks :meth:`live_catalogue` for. The
#: user is asking NOW, and the fetch already runs off-loop behind rows painted
#: from the registry, so a short TTL costs nothing visible. Fifteen minutes is
#: short enough that a release announced during a working session shows on the
#: next open, and long enough that scrolling in and out of the picker does not
#: re-list nine providers. Boot and repaint paths keep the default 24h hard TTL
#: (with an hourly background refresh) because there a request IS visible.
PICKER_TTL_S = 15 * 60

#: The reason every provider named by :meth:`ProviderController.catalogue_failures`
#: carries. Deliberately the ONE generic sentence and never the provider's own
#: error: the surfaces that consume it read only the KEYS, and a provider
#: exception can carry a response body or a credential URL, so an unvetted reason
#: string must never reach a wire (or a screenshot) from here.
CATALOGUE_FAILURE_REASON = "Model listing unavailable"

#: The listing status a provider gets when its STORED sign-in is dead: the IdP
#: refused the refresh for good (``auth_store.GRANT_DEAD_AT_KEY``), so the
#: store hands out no listing token and discovery could only answer
#: ``unauthenticated`` and fall back to the bundled registry rows.
#:
#: WHY a status of its own rather than leaving ``unauthenticated``: that value
#: means "no credential was ever given" and every surface treats it as silent
#: (the user never asked for this provider). A dead stored grant is the
#: opposite case -- the user DID sign in, the rows used to be live, and they
#: keep looking connected while every turn on them would fail. Only a fresh
#: ``/login`` fixes it, so the surfaces must say "sign in again" instead of
#: painting stale bundled rows as a working account.
#:
#: Produced ONLY by :meth:`ProviderController.live_catalogue` (discovery never
#: sees credentials, so it cannot tell the two cases apart) and published,
#: credential-free, by :meth:`ProviderController.provider_notices`.
REAUTH_REQUIRED_STATUS = "reauth_required"

#: The listing statuses :meth:`ProviderController.provider_notices` publishes.
#: Deliberately narrow: only states the user can act on and that no other
#: field already says. ``stale``/``empty`` stay with ``catalogue_failures``.
NOTICE_STATUSES = frozenset({REAUTH_REQUIRED_STATUS})

#: Discovery statuses whose rows came from an actual upstream or cached
#: listing rather than a static fallback, missing/dead auth, or empty answer.
#: Only these statuses may trigger a live ``models.dev`` refresh: offline,
#: static, and dead-grant catalogue reads (for example mobile's dead Vertex
#: sign-in check) must perform zero network I/O while still allowing disk-only
#: ``_enrich_prices`` over every row.
PRICE_REFRESH_LISTING_STATUSES = frozenset({"ok", "cached", "stale"})

#: Notes for the QwenCloud console-ticket states the user can ACT ON. All are
#: painted by ``usage_panel.py``'s body builder, which prefixes a two-cell
#: indent and then truncates to ``_body_content_width()``.
#:
#: **The budget is a ladder, not a number, and 47 cells is only its top rung.**
#: Measured by rendering the real panel, never derived from the width
#: constants — the app's own chrome means ``overlay.screen_size`` reports 58
#: for a 60-column terminal, so the arithmetic chain (panel 54, content 50,
#: body 49, less the two-cell indent) starts two cells lower than the terminal
#: width suggests and gives 49 where the frame gives 47.
#:
#: Rendered budget by terminal width: 60→47, 58→45, 55→42, 50→37, 45→32,
#: 40→27, and 36 and below→25, where ``PANEL_MIN_WIDTH`` floors the card. An
#: earlier 47-cell locked note therefore fit ONLY at 60+: it lost its remedy
#: at every width from 32 to 59, which is most of the range a split pane
#: actually gets. Sizing to the top rung is the same mistake as deriving it.
#:
#: The budget belongs to the REMEDY: a truncated command still looks like an
#: instruction and then fails when followed, which is worse than no command —
#: ``_fit_status_note``'s own ladder says so for the dead-grant note. So each
#: string here is sized to survive as far DOWN the ladder as its remedy can be
#: spelled, and the state is dropped before the command is. Pinned by
#: ``test_the_note_survives_truncation_at_narrow_widths``, which renders the
#: panel at each width rather than counting characters.
#:
#: No backticks: the panel's own remedy note is ``sign-in expired — /login
#: kimi``, and a backtick costs two cells that buy no clarity in a dim,
#: unstyled row.
QWENCLOUD_TICKET_LOCKED_NOTE = "locked — lop secret unlock"
QWENCLOUD_TICKET_ORPHAN_NOTE = "no ticket — lop qwencloud-ticket set"

#: The three states above are the user's own to fix. These two are the store
#: telling the operator something is WRONG with it, and both docstrings
#: (:class:`~local_operator.secrets.errors.InsecurePermissions`,
#: :class:`~local_operator.secrets.errors.BrokerIncompatible`) forbid
#: swallowing them: the first says the exposure already happened and the
#: operator needs to know, the second that "live but unusable" laundered into
#: "unreachable" is what silently disarmed the redaction notice. A silent
#: ``None`` here is exactly that laundering, one layer up.
#:
#: Both remedies were run against a throwaway store rather than assumed:
#: ``lop secret status`` prints the offending path with its ``chmod 0600``
#: fix, and ``lop secret broker stop`` clears version skew and is what the
#: broker's own mismatch error names. Not ``restart``: that is a roll since
#: PR #4389, and a roll refuses a broker speaking another protocol (CR4).
QWENCLOUD_TICKET_EXPOSED_NOTE = "unsafe modes — lop secret status"
QWENCLOUD_TICKET_BROKER_NOTE = "old broker — lop secret broker stop"


@dataclasses.dataclass(frozen=True)
class CatalogueEntry:
    """One offerable model, provider-qualified, with the provider's auth state.

    Deliberately a flat record of PRESENTABLE values rather than a `ModelInfo`:
    the TUI's picker needs a display label and two prices and must not have to
    know that a context window of `-1` means unknown while `0` also does. The
    normalization happens once, here, where the registry's conventions are known.
    """

    provider: str
    model_id: str
    label: str
    context_window: int
    input_price: float
    output_price: float
    connected: bool
    default_context_window: int | None = dataclasses.field(default=None, kw_only=True)
    max_context_window: int | None = dataclasses.field(default=None, kw_only=True)
    #: The listing's OWN human name for this model, before ``model_label``'s
    #: honesty rule decides whether it may stand alone. Empty when the source
    #: named nothing.
    #:
    #: WHY this is carried beside ``label`` rather than recovered from it. That
    #: rule (``naming._unambiguous_name``) returns "" for a RESELLER, so a
    #: reseller's ``label`` degrades to the selector — deliberately, because the
    #: two shipped aggregators share ~398 of ~400 names and a name alone cannot
    #: say which route is answering. That is right for the TUI, whose row paints
    #: a separate selector column, and wrong for a surface with two slots (name,
    #: provider) where the route is ALREADY spelled by the provider slot: there
    #: the same rule leaves the name slot holding a slug, which is how 916 of 996
    #: phone rows came to read ``anthropic/claude-opus-5`` where the desktop
    #: reads ``Claude Opus 5``.
    #:
    #: So the name is carried, not re-derived. A consumer that can disambiguate
    #: the route by other means renders this; one that cannot keeps using
    #: ``label``. Nothing about ``label`` or the ranking changes.
    listing_name: str = dataclasses.field(default="", kw_only=True)
    #: Optional native details. Zero/None means unknown, never an inferred plan.
    max_output_tokens: int = dataclasses.field(default=0, kw_only=True)
    supports_tools: bool | None = dataclasses.field(default=None, kw_only=True)
    supports_images: bool | None = dataclasses.field(default=None, kw_only=True)
    supports_audio_input: bool | None = dataclasses.field(default=None, kw_only=True)
    reasoning: bool | None = dataclasses.field(default=None, kw_only=True)
    reasoning_efforts: tuple[str, ...] | None = dataclasses.field(default=None, kw_only=True)
    reasoning_default_effort: str | None = dataclasses.field(default=None, kw_only=True)
    family: str | None = dataclasses.field(default=None, kw_only=True)
    release_date: str | None = dataclasses.field(default=None, kw_only=True)
    modalities: dict[str, list[str]] | None = dataclasses.field(default=None, kw_only=True)
    variants: dict[str, dict[str, object]] | None = dataclasses.field(default=None, kw_only=True)
    #: This provider RESELLS the model rather than serving it. The picker ranks
    #: the direct route first when the same model is reachable both ways.
    aggregated: bool = False
    #: This entry is a META-ROUTE: its price depends on the model it dispatches
    #: to, so there is no pair of numbers that describes it.
    #:
    #: WHY this travels when ``free`` deliberately does not. ``free`` stops at
    #: the boundary below because the price pair can already carry it: ``0.0``
    #: means stated-free and ``-1.0`` means unknown, so the flag would be a
    #: second spelling of a fact the floats already hold, free to drift from
    #: them. That argument does not extend here, and the reason is that the
    #: float vocabulary is FULL. A router has no price, so it can only arrive
    #: as ``-1.0``/``-1.0`` — which is already spoken for by "nobody quoted
    #: this", a genuinely different answer that must keep rendering as a blank
    #: cell. Encoding a fourth meaning would mean inventing a fourth sentinel
    #: (``-2.0``) and teaching every reader of these two floats about it, which
    #: is the "smuggle a new meaning into an existing channel" move that
    #: ``format_price_pair`` and ``_price`` both warn against at length.
    #:
    #: So it is carried as its own bit, the way ``DiscoveredModel.routed`` is,
    #: and the prices stay honestly unknown underneath it. Nothing but the
    #: display reads it.
    routed: bool = False
    #: The time-of-use schedule NAME the two prices above are quoted at, if any
    #: (``ModelInfo.time_of_use`` -> ``DiscoveredModel.time_of_use``). Carried so
    #: the picker can render the rate IN FORCE rather than the stored PEAK rate —
    #: a DeepSeek figure shown off-peak at the peak number is 2x the truth for
    #: ~79% of the week. ``None`` is every provider with no time-of-day structure,
    #: and it is what keeps such a row rendering byte-identically to before.
    time_of_use: str | None = None

    @property
    def selector(self) -> str:
        """``provider/id`` — what ``/model`` accepts."""
        return f"{self.provider}/{self.model_id}"


class ControllerAuthStore(Protocol):
    """The credential-store slice this facade uses.

    Structural so a host can supply its own store; every member is called
    exactly as declared here (no extra keywords), which keeps the contract
    small enough for lightweight stand-ins.
    """

    def list_credentials(
        self, provider: str | None = None
    ) -> list["StoredCredential"]: ...  # pragma: no cover

    def upsert_credential(
        self, provider: str, credential: dict[str, Any]
    ) -> "StoredCredential": ...  # pragma: no cover

    def complete_radient_login(
        self, result: dict[str, Any]
    ) -> "StoredCredential": ...  # pragma: no cover

    def retained_radient_login_ids(self) -> tuple[int, ...]: ...  # pragma: no cover

    def delete_credentials_for_provider(
        self, provider: str, disabled_cause: str = ...
    ) -> int: ...  # pragma: no cover

    def disable_credential(self, credential_id: int, cause: str) -> None: ...  # pragma: no cover

    def active_local_credential(
        self, provider: str, endpoint: str
    ) -> "StoredCredential | None": ...  # pragma: no cover

    async def get_oauth_access(
        self, provider: str, *, read_only: bool = False
    ) -> "OAuthAccess | None": ...  # pragma: no cover

    async def get_catalogue_access(
        self, provider: str
    ) -> "OAuthAccess | None": ...  # pragma: no cover

    async def list_oauth_accesses(
        self, provider: str
    ) -> list["OAuthAccess"]: ...  # pragma: no cover

    async def ensure_oauth_fresh(
        self, credential_id: int
    ) -> dict[str, Any] | None: ...  # pragma: no cover

    def list_oauth_identities(self, provider: str) -> list["OAuthAccess"]: ...  # pragma: no cover

    async def get_api_key(
        self, provider: str, *, read_only: bool = False
    ) -> str | None: ...  # pragma: no cover


def _chat_providers() -> list[ProviderDefinition]:
    """The registry rows that may contribute CHAT models to a catalogue.

    Decision-only providers (``registry.is_decision_only`` — TypeSafe's Jev),
    speech-only ones (``registry.is_speech_only`` — ElevenLabs and ``openai-key``,
    whose wires serve speech and no chat route at all) and media-only ones
    (``registry.is_media_only`` — FAL, whose queue serves generative media and no
    chat route at all) are dropped HERE, at the one place
    every catalogue is assembled, rather than inside the three builders below or
    in each consumer of them. A provider whose wire rejects ``chat/completions``
    on every host must not appear as a model the user can pick: selecting one
    produced a session that could not answer a single turn, which is a dead end
    the picker cannot explain (see ``ProviderDefinition.decision_only`` and
    ``ProviderDefinition.speech_only``).

    It also keeps the LIVE fetch honest: :func:`available_models` would otherwise
    be asked to list a decision endpoint's models — or to list a speech
    provider's voice models as chat choices — spending a network round trip to
    build a list that must not be shown.

    LOGIN FLAVOURS ARE DROPPED HERE TOO, and this is the ONE place that rule
    lives: a flavour declares ``store_credentials_as`` naming the provider it
    actually authenticates, and it adds NO catalogue its base does not already
    add. The two resolve to the SAME credential and therefore the SAME listing —
    ``_listing_credential`` follows ``store_credentials_as`` for the api_key,
    the ``is_oauth`` flag and the account scope alike — so the base row already
    carries everything the flavour row would.

    WHAT THIS FIXES, measured on the operator's catalogue: the picker offered a
    duplicated Radient listing under two labels. A key-only install saw 444
    ``radient/`` rows AND 444 ``radient-key/`` rows, the identical listing twice;
    querying ``auto`` returned ``radient/auto`` beside ``radient-key/auto``. The
    requirement is a single ``radient/`` namespace whenever the account is usable
    in EITHER form.

    WHY IT IS NOT RADIENT-SPECIFIC, and why an OAuth-only gate would be wrong.
    The credential-view suppression in :meth:`usable_providers` (
    ``store_credentials_as`` and the storage id in ``oauth_providers``) only
    hides a flavour when an OAUTH row exists — so a key-only install, before
    this, was offered BOTH labels (measured 2026-09-22 with a seeded
    ``upsert_credential("radient-key", {"type": "api_key", ...})``). And the
    duplication is not a Radient peculiarity: every flavour in
    ``PROVIDER_REGISTRY`` carries it — ``openai``/``openai-device``,
    ``xai``/``xai-oauth``, ``zai``/``zai-oauth``,
    ``alibaba-token-plan``/``alibaba-token-plan-oauth`` as well. Those four are
    already de-duplicated on the DESKTOP picker by the connected-only filter, but
    the filter that does it is NOT "only the base is usable": the flavour is
    suppressed only when an OAUTH row exists, so a KEY-ONLY OpenAI install has
    BOTH ``openai`` and ``openai-device`` in ``usable_providers`` (measured
    2026-09-22: ``usable_openai_key_only`` has both, while adding an OAuth row
    drops ``openai-device``). What actually keeps the desktop clean on every
    install is this catalogue filter, which is the point — the four flavours still
    reached the LIVE catalogue and the phone's sheet, so naming radient here would
    have been a special case of a general rule. The flavour's target is always a
    non-decision-only registry row, so a flavour is dropped exactly when its base
    is in the chat providers — which is always.

    A caller that names a flavour explicitly is served the BASE catalogue ONLY IF
    IT ALSO NAMES THE BASE. A flavour-ONLY ``providers`` set matches no chat
    provider (the flavour is already gone from the registry above), so
    ``live_catalogue(providers={"radient-key"})`` returns ``rows: []`` and
    ``statuses: {}``. The alias is NOT resolved in the narrowing step: that
    argument is a credential-admission filter and an empty answer is the CORRECT
    one for a CHAT catalogue request naming only a row that can never feed one —
    the same answer an empty collection gets, honoured literally. No in-tree
    caller hits it: the phone passes :meth:`persisted_providers`, whose answer CAN
    name the flavour (a key-only install measures ``['radient', 'radient-key']``)
    but ALWAYS names the BASE alongside it — the stored row lands under the base,
    and the flavour is admitted only because that base row is present — so a
    flavour-ONLY set never arises. Adding a translation there would put a second
    spelling of ``store_credentials_as`` on the admission path, which is what this
    filter exists to avoid.

    A flavour IS a hosting that ``configure_model`` accepts — ``get_provider_definition``
    resolves all five, so a spec can be built and the sentence that used to stand
    here ("flavours are not hostings ``configure_model`` accepts, so nothing may
    run under one") was false. A session that names one RUNS: the spec carries the
    flavour's own id (measured: ``build_model_spec("radient-key", "auto")`` yields
    ``provider="radient-key"`` at ``https://api.radienthq.com/v1``) and the stream
    path resolves the credential through the auth store's own alias cascade, which
    is why ``get_api_key`` returns the same key under both spellings (measured:
    ``radient-key`` and ``radient`` both yield the stored key). Dropping the
    flavour ROW is therefore lossless for a different reason than "nothing can run
    under it": the base and the flavour resolve to ONE credential and therefore ONE
    listing, so the base row already carries every model the flavour row would.
    """
    chat = [
        definition
        for definition in PROVIDER_REGISTRY
        if not is_decision_only(definition.id)
        and not is_speech_only(definition.id)
        and not is_media_only(definition.id)
    ]
    ids = {definition.id for definition in chat}
    return [
        definition
        for definition in chat
        if not (definition.store_credentials_as and definition.store_credentials_as in ids)
    ]


#: The MACHINE form of the states a provider view row can carry, in the
#: vocabulary the wire publishes as ``state``. The TUI's own three-plus-two
#: states (``logged in`` / ``env key`` / ``needs login`` / ``configure server``
#: / ``configured server``) are the COPY for these; keeping copy out of the
#: enum is what lets the desktop render the same fact its own way.
VIEW_STATES = (
    "logged_in",
    "env_key",
    "needs_login",
    "local_ready",
    "local_unconfigured",
)


@dataclasses.dataclass(frozen=True)
class ProviderViewRow:
    """One provider's credential view, assembled from ONE store pass.

    The single derivation behind every surface that answers "where does this
    provider stand": the desktop's census rows (``GET /v1/auth/providers``),
    the TUI's ``/login`` and ``/logout`` pickers, ``/provider``, the settings
    pane and ``/model``'s access note. Each surface renders its own copy of
    ``state`` (see :data:`VIEW_STATES`); none re-derives the state itself, which
    is how the picker and ``/provider`` had already drifted once.

    ``stored_credentials`` and ``account_count`` are the same number under two
    names: the first is the wire's existing field, the second the
    identity-bearing name the composer's account list reads. Both are the rows
    under ``storage_id``, so a login flavour (``xai-oauth``) counts the
    account its base (``xai``) holds -- one account, not two.
    """

    definition: ProviderDefinition
    #: The id the credential is STORED under (``credential_provider_id``), which
    #: is how a flavour and its base collapse into one account.
    storage_id: str
    #: One of :data:`VIEW_STATES`.
    state: str
    #: The stored account's label, when this provider holds EXACTLY ONE
    #: credential row; ``None`` otherwise (multi-account -> the account-level
    #: picker, and an unknown identity must not be invented from the dedupe
    #: key).
    identity: str | None
    #: How many stored rows sit under ``storage_id``.
    stored_credentials: int
    #: ``stored_credentials``, under the name the account list reads.
    account_count: int
    #: A credential this app could actually run on -- the store OR an
    #: environment key (never ``allows_missing_api_key``, which is ``usable``'s
    #: business and not a credential).
    has_credential: bool
    #: The wider predicate the catalogue filters on: the store, an environment
    #: key, or a provider that needs no credential at all (a local server).
    usable: bool
    #: The ``credential_type`` of each stored row, in store order -- what a
    #: ``/logout`` row's detail column says it will remove.
    credential_types: tuple[str, ...]
    #: Optional surface copy for a distinction the machine ``state`` cannot make.
    #: Kimi's two sign-ins share ONE account; the sibling that did not issue the
    #: recorded grant says ``shared Kimi login`` instead of looking like a second
    #: connected account. The wire's state enum remains unchanged.
    state_detail: str | None = None
    #: Additive sign-in overlay: True only for a wholly dead effective OAuth
    #: set, False when an applicable OAuth read is not wholly dead, and None
    #: when no authoritative derivation applies. This is not token verification.
    sign_in_required: bool | None = None


def _provider_sign_in_required(
    definition: ProviderDefinition,
    storage_id: str,
    rows: list[Any],
    *,
    env_key: bool,
    local: bool,
) -> bool | None:
    """Derive the redacted overlay from the view's existing credential rows."""
    if local or definition.allows_missing_api_key:
        return None
    try:
        from local_operator.providers.auth_store import (
            AuthStore,
            aggregate_dead_grant_rows,
        )

        enabled = [row for row in rows if getattr(row, "disabled_cause", None) is None]
        if not any(row.credential_type == "oauth" for row in enabled):
            # API-key-only, environment-only, keyless, and empty reads do not
            # answer an OAuth sign-in question.
            return None

        def row_is_dead(row: Any) -> bool:
            data = getattr(row, "data", None)
            return isinstance(data, dict) and AuthStore._grant_dead_at(data) is not None

        if storage_id == "google-ai-ultra":
            # Ultra has no generic sibling/env/API-key fallback in this
            # verdict: its explicitly selected (or first enabled) OAuth account
            # is the entire effective sign-in set.
            selected = AuthStore.google_ai_ultra_account(rows)
            return None if selected is None else row_is_dead(selected)

        if env_key or any(row.credential_type == "api_key" for row in enabled):
            return False
        dead, _reason = aggregate_dead_grant_rows(
            enabled,
            storage_id,
            row_is_dead=row_is_dead,
        )
        return dead
    except Exception:  # noqa: BLE001 - an additive hint must not break the census
        # A malformed custom row is not authoritative. The pre-existing state,
        # counts, and usability fields still come from the successful store read.
        return None


class ReadOnlyUsageMetadataStore(Protocol):
    """The metadata-only slice the read-only usage seam needs from a store.

    Narrow on purpose: the paired-phone route must not reach a write, a refresh
    or a broker call, so this contract exposes read-only accessors only and is
    satisfied by :meth:`AuthStore.open_read_only` and by a lightweight test
    stand-in with no database at all.
    """

    def list_credentials(
        self, provider: str | None = None
    ) -> list["StoredCredential"]: ...  # pragma: no cover


@dataclasses.dataclass
class ReadOnlyUsageSnapshot:
    """One read-only cached-usage answer, with its own freshness.

    A bare list could not express the three states the phone route must tell
    apart, so this carries them explicitly:

    - ``unavailable``: the store or cache could not be read (corrupt, foreign
      schema, no required columns). Distinct from empty; MUST NOT render as zero
      credits.
    - ``reports``: the cached reports for the persisted account(s), identity
      stripped. ``[]`` with ``unavailable=False`` is a genuine "nothing cached".
    - ``may_be_stale`` / ``cached_at``: freshness. Where the seam cannot read
      a WAL without creating a file it opens ``immutable=1``, which cannot see
      uncheckpointed frames — so a non-empty ``-wal`` beside such a snapshot is
      the signal that ``reports`` may be behind, possibly still naming an
      account a committed DELETE removed. (The auth store reads a live
      writer's WAL directly and is then current; see
      ``AuthStore._connect_read_only``.) Staleness is DISCLOSED, not withheld: the
      reports are still returned (a blank phone /usage on a busy desktop would
      be the worse failure), flagged so the surface renders "cached, as of T
      (may be out of date)" and can exclude a removed account. ``cached_at``
      (on-disk mtime, the "as of" immutable honours) is that timestamp.
    """

    reports: list[UsageReport] = dataclasses.field(default_factory=list)
    unavailable: bool = False
    may_be_stale: bool = False
    cached_at: int | None = None
    #: ``(account_index, account_count)`` per entry of ``reports`` (parallel),
    #: in login order. Computed before identity is stripped -- the only point
    #: at which accounts can be told apart. Empty when the seam returned an
    #: early (Muse-only) answer; consumers then treat each report as account 0
    #: of 1 within its provider group.
    account_positions: list[tuple[int, int]] = dataclasses.field(default_factory=list)


class ProviderController:
    """Provider/model/credential/usage facade for interactive front ends."""

    def __init__(
        self,
        auth_store: ControllerAuthStore,
        config_dir: "Path | None" = None,
        *,
        login_callbacks: LoginCallbackFactory | None = None,
        usage_cache: UsageCacheStore | None = None,
        strict_reads: bool = False,
        strict_provider: str | None = None,
    ) -> None:
        self.auth_store = auth_store
        # The config ROOT the store-first readers resolve under. Only the path is
        # kept: PR2b deleted the ``CredentialManager`` whose ``config_dir`` this
        # used to be read off, and a second carrier of a path ``ConfigManager``
        # already owns is the "second way of doing things" the working
        # principles call a defect.
        self.config_dir = config_dir
        # Terminal-bound login callbacks. The CLI's print/input callbacks are
        # used by default; an embedding host (e.g. a Textual app) injects
        # callbacks that yield the terminal before the flow runs.
        self._login_callbacks = login_callbacks
        # Shared on-disk usage cache (see providers.usage_cache). Built lazily
        # so a host that never asks for usage pays nothing, and injectable so
        # tests can aim it at a temp file. Deliberately SHARED across every
        # lop session on this machine: several terminals run at once, and one
        # process's refresh is every process's answer.
        self._usage_cache = usage_cache
        #: Incident evidence opts into strict account/cache reads. Interactive
        #: desktop/TUI callers keep their established fail-open behavior.
        self._strict_reads = strict_reads
        #: Strict incident reads cover ONLY the failing provider's account set;
        #: unrelated registry rows cannot poison or satisfy this incident.
        self._strict_provider = credential_provider_id(strict_provider) if strict_provider else None
        #: Selected account scopes captured by live catalogue reads. The
        #: first-frame path uses these plus nonsecret store metadata, never
        #: bearer decryption, token rotation or inference quota evidence.
        self._catalogue_scopes: dict[str, str] = {}
        #: Set ONLY by :meth:`for_persisted_usage_refresh`. A usage refresh in
        #: this mode probes stored logins alone and writes under the persisted
        #: cache key the paired phone reads. A constructor-time mode rather than
        #: a per-call flag, so no call site can forget it (see that factory).
        self._persisted_usage_only = False

    def set_login_callbacks(self, factory: "LoginCallbackFactory | None") -> None:
        """Install host-specific login callbacks after construction.

        The CLI builds this controller before it knows whether a TUI will run,
        and a TUI's callbacks are fundamentally different in kind rather than in
        wording: it renders the authorization URL into its own transcript and
        must NEVER read from the real stdin, because doing so either fights the
        app for the terminal or requires suspending it.
        """
        self._login_callbacks = factory

    # -- discovery ---------------------------------------------------------
    def login_providers(self) -> list[ProviderDefinition]:
        """Providers offering an interactive login, registry order."""
        return list_login_providers()

    def provider(self, provider_id: str) -> ProviderDefinition | None:
        return get_provider_definition(provider_id)

    # -- provider view ------------------------------------------------------
    def view_rows(self) -> list["ProviderViewRow"] | None:
        """Every registry provider's credential view, in registry order.

        ONE derivation and ONE store pass, replacing the per-provider reads the
        census and the TUI pickers used to make: ``has_any_credential`` +
        ``is_usable`` + ``list_credentials`` per row meant a picker keystroke
        paid three scans per provider on a table that exists to answer this one
        question. Everything the state machine needs comes from the single
        ``list_credentials`` call plus config and environment reads that touch
        no store at all (``resolve_env_key`` is ``os.environ``).

        ``None`` -- distinct from a list -- when the store could not be read at
        all (locked, busy, corrupt, unreadable on disk), the same contract and
        the same deliberately narrow guard as :meth:`usable_providers`:
        ``sqlite3.ProgrammingError`` is misuse of the sqlite API and is
        re-raised rather than dressed up as an environment failure. A caller
        that cannot tell "no credentials" from "I cannot tell" would offer an
        empty logout list that reads as a finished cleanup.

        The rows cover the WHOLE registry (``test`` included) so a
        single-provider lookup -- ``/model``'s access note asks about whatever
        provider the model spec names -- never misses; the login-only surfaces
        (``/login``, ``/logout``, ``/provider``) filter against
        :meth:`login_providers` themselves, and :meth:`logout_rows` does that
        filtering where a destructive list is built.
        """
        from local_operator.providers.auth_store import credential_identity
        from local_operator.providers.local import LOCAL_PROVIDER_IDS

        try:
            stored_rows = self.auth_store.list_credentials(provider=None)
        except sqlite3.ProgrammingError:
            # Misuse of the sqlite API -- see :meth:`usable_providers`. Re-raised
            # BEFORE the degradation because it subclasses ``DatabaseError``.
            raise
        except (sqlite3.Error, OSError):
            return None
        by_storage: dict[str, list["StoredCredential"]] = {}
        for row in stored_rows:
            by_storage.setdefault(row.provider, []).append(row)
        # ONE config read, and only when a LOCAL provider is in the registry at
        # all -- the rule ``static_catalogue`` states: ``provider_settings``
        # builds a ``ConfigManager`` per call otherwise, and this method runs on
        # the keystroke that opens a picker.
        values: Mapping[str, Any] | None = None
        rows: list[ProviderViewRow] = []
        for definition in PROVIDER_REGISTRY:
            storage = credential_provider_id(definition.id)
            mine = by_storage.get(storage, [])
            count = len(mine)
            env_key = bool(resolve_env_key(definition.id))
            usable = definition.allows_missing_api_key or count > 0 or env_key
            if definition.id in LOCAL_PROVIDER_IDS:
                if values is None:
                    from local_operator.providers.local import config_values

                    values = config_values()
                from local_operator.providers.local import provider_settings

                # The SAME predicate ``_credential_state`` used: a local
                # provider's state is its configured endpoint, never its store
                # row -- an unconfigured server with a token is still unusable.
                configured = bool(provider_settings(definition.id, values).get("base_url"))
                state = "local_ready" if configured else "local_unconfigured"
            elif count > 0:
                state = "logged_in"
            elif usable:
                # ``usable`` with no stored row is an environment key (or a
                # no-credential-needed provider outside ``LOCAL_PROVIDER_IDS``,
                # the mock host): a working credential that is not a login.
                state = "env_key"
            else:
                state = "needs_login"
            state_detail = None
            if definition.id in {"kimi", "kimi-wechat"} and count > 0:
                # Only a shared OAuth grant records an issuer. A pasted Kimi key
                # (and every other provider) keeps its ordinary state; choosing
                # by raw provider id here would hide this distinction behind a
                # presentation special case rather than the stored credential.
                from local_operator.providers.oauth.kimi import (
                    AUTH_HOST_KEY,
                    DEFAULT_AUTH_HOST,
                )

                oauth_rows = [row for row in mine if row.credential_type == "oauth"]
                if len(oauth_rows) == 1:
                    auth_host = str(oauth_rows[0].data.get(AUTH_HOST_KEY) or "").rstrip("/")
                    # Match only a complete host, never an arbitrary suffix or
                    # path. Missing/tampered hosts take the legacy .com default;
                    # they do not become an excuse to claim a second login.
                    active_id = "kimi" if auth_host == DEFAULT_AUTH_HOST else "kimi-wechat"
                    if definition.id != active_id:
                        state_detail = "shared Kimi login"
            sign_in_required = _provider_sign_in_required(
                definition,
                storage,
                mine,
                env_key=env_key,
                local=definition.id in LOCAL_PROVIDER_IDS,
            )
            rows.append(
                ProviderViewRow(
                    definition=definition,
                    storage_id=storage,
                    state=state,
                    # EXACTLY one row, or nothing: with two accounts stored, a
                    # label would silently pick one of them (and the identity a
                    # row can show is the dedupe-surviving email, not the
                    # account the user is about to remove) -- multi-account
                    # choices stay in the account-level picker.
                    identity=credential_identity(mine[0]) if count == 1 else None,
                    stored_credentials=count,
                    account_count=count,
                    has_credential=count > 0 or env_key,
                    usable=usable,
                    credential_types=tuple(row.credential_type for row in mine),
                    state_detail=state_detail,
                    sign_in_required=sign_in_required,
                )
            )
        return rows

    def logout_rows(self) -> list["ProviderViewRow"] | None:
        """The ``/logout`` projection: what a keystroke could actually remove.

        Three filters, all of them rules a previous caller used to hold
        privately:

        - LOGIN providers only (:meth:`login_providers`), because ``/logout``
          is the reverse of ``/login`` and a provider with no login flow has
          nothing the command could name.
        - ``stored_credentials > 0``. This is the "store AND facade agree"
          rule the old two-read filter expressed: the store read listed what
          would be deleted, and the facade's predicate confirmed the provider's
          rule about storage aliasing and disabled rows. Both now come from
          :meth:`view_rows`' single pass, so they cannot disagree -- the count
          IS the facade's rule -- and the filter is kept here rather than
          dropped so the rule that decides a DESTRUCTIVE row's existence has
          one home. An environment key is excluded by construction: it cannot
          be removed, so a row offering one would end in a no-op notice.
        - ONE row per storage id. A flavour and its base share a credential
          row, so both would log the same account out; two rows for one
          outcome is a choice the user cannot make correctly.
        """
        rows = self.view_rows()
        if rows is None:
            return None
        login_ids = {definition.id for definition in self.login_providers()}
        seen: set[str] = set()
        projected: list[ProviderViewRow] = []
        for row in rows:
            if row.definition.id not in login_ids or row.stored_credentials <= 0:
                continue
            if row.storage_id in seen:
                continue
            seen.add(row.storage_id)
            projected.append(row)
        return projected

    def credentials(self) -> list["StoredCredential"]:
        """Every active stored credential (StoredCredential rows)."""
        return self.auth_store.list_credentials()

    def change_google_ai_ultra_account(self, credential_id: int, *, remove: bool) -> bool:
        method = "remove_google_ai_ultra_account" if remove else "select_google_ai_ultra_account"
        change = getattr(self.auth_store, method, None)
        return bool(change(credential_id)) if callable(change) else False

    def credential_rows_for_evidence(self, provider: str) -> list["StoredCredential"]:
        """Read one provider's rows, with authoritative IDs in strict mode.

        Interactive callers retain their historical provider-scoped read.
        Incident evidence instead always reads the storage provider and requires
        the store's independent inventory to name EXACTLY the same enabled rows;
        a partial or malformed result must never become account evidence.
        """
        storage = credential_provider_id(provider)
        if self._strict_reads and storage != self._strict_provider:
            # Check BEFORE reading: even an unrelated provider's metadata is
            # outside this incident's authority and must not satisfy its evidence.
            raise RuntimeError("strict incident evidence provider scope mismatch")
        rows = self.auth_store.list_credentials(storage)
        if not self._strict_reads:
            return rows
        if not isinstance(rows, list):
            raise ValueError("ambiguous credential-row evidence")
        current_ids = getattr(self.auth_store, "current_credential_ids", None)
        if not callable(current_ids):
            raise RuntimeError("strict incident evidence lacks authoritative inventory")
        authoritative = current_ids(storage)
        if authoritative is None:
            raise RuntimeError("strict incident evidence inventory is unavailable")
        if not isinstance(authoritative, (set, frozenset)) or any(
            type(credential_id) is not int or credential_id <= 0 for credential_id in authoritative
        ):
            raise ValueError("ambiguous authoritative inventory evidence")
        row_ids = [getattr(row, "id", None) for row in rows]
        if any(type(credential_id) is not int or credential_id <= 0 for credential_id in row_ids):
            raise ValueError("ambiguous credential-row identity evidence")
        if len(set(row_ids)) != len(row_ids) or set(row_ids) != set(authoritative):
            raise ValueError("ambiguous credential inventory evidence")
        return rows

    def _override_keys_for_evidence(self, provider: str) -> tuple[str, ...]:
        """Return override secrets without letting a bad read prove absence."""
        override_keys = getattr(self.auth_store, "override_keys", None)
        if not callable(override_keys):
            return ()
        try:
            secrets = override_keys(provider)
        except Exception:  # noqa: BLE001 — overrides are optional interactive context
            if self._strict_reads:
                raise
            return ()
        if self._strict_reads and (
            not isinstance(secrets, (list, tuple))
            or any(not isinstance(secret, str) for secret in secrets)
        ):
            raise ValueError("ambiguous override-key evidence")
        if not isinstance(secrets, (list, tuple)):
            return ()
        return tuple(secrets)

    def has_any_credential(self, provider: str) -> bool:
        """Whether ``provider`` (or its storage id) has a stored credential."""
        storage = credential_provider_id(provider)
        if self._strict_reads:
            rows = self.credential_rows_for_evidence(provider)
        else:
            # Interactive behavior is unchanged, including its registry-wide read.
            rows = self.auth_store.list_credentials(provider=None)
        if storage == "meta-muse" and not self._strict_reads:
            # Strict evidence is metadata-only and never invokes an OAuth secret
            # extractor. The interactive catalogue keeps its established behavior.
            try:
                extractor_factory = getattr(self.auth_store, "_oauth_key_fn", None)
                extractor = extractor_factory(storage) if extractor_factory is not None else None
                return any(c.provider == storage and extractor and extractor(c.data) for c in rows)
            except Exception:  # noqa: BLE001 - locked/inaccessible is not usable
                return False
        return any(c.provider == storage for c in rows)

    def is_usable(self, provider: str) -> bool:
        """Whether ``provider`` has a credential the session could actually run on.

        Wider than :meth:`has_any_credential`, which only sees the AuthStore. A key
        in the ENVIRONMENT is a working credential by every measure that matters —
        it is the one the stream-time cascade resolves, so a session started that
        way runs fine — and reporting such a provider as "needs a login" was both
        wrong and unactionable, since there is no login to perform.

        ``allows_missing_api_key`` providers (a local Ollama) are usable with no
        credential at all, which is the whole point of running one.
        """
        definition = get_provider_definition(provider)
        if definition is not None and definition.allows_missing_api_key:
            return True
        if definition is not None and definition.store_credentials_as:
            # The SAME flavour rule :meth:`usable_providers` applies: a login
            # flavour (``radient-key``, ``anthropic-key``) is not a separate
            # usable alternative while its base provider holds an OAuth sign-in.
            # The two predicates had silently disagreed on that case; it only
            # became reachable once a key flavour existed for a provider with a
            # subscription login (``anthropic-key``), and one answer to one
            # question is the contract both docstrings state.
            storage = credential_provider_id(provider)
            try:
                if any(
                    row.credential_type == "oauth"
                    for row in self.credential_rows_for_evidence(storage)
                ):
                    return False
            except (sqlite3.Error, OSError):
                if self._strict_reads:
                    raise
        if self.has_any_credential(provider):
            return True
        return bool(resolve_env_key(provider))

    def usable_providers(self) -> set[str] | None:
        """Every provider id a turn could run on now — or ``None`` when unknowable.

        ``None`` is not "none of them": it means the credential store could not be
        read at all, which is a different answer and the only one that is honest
        when SQLite is locked. A caller that filters on this set has to show
        EVERYTHING in that case, because an empty model list reads as "you own no
        models" — a claim the app cannot make when it read zero rows.

        One store scan for the whole registry, where :meth:`is_usable` costs one
        per provider: the catalogue asks this question about a dozen providers on
        the keystroke that opens the picker.

        The ``except`` is deliberately NARROW. It used to be a bare
        ``except Exception``, which caught ``sqlite3.ProgrammingError`` from
        calling a connection across threads and reported it as "store
        unreadable" — so :meth:`initial_catalogue` took its show-everything
        degradation and every model in the catalogue was labelled connected on a
        machine with no credentials at all (D18). A locked or corrupt store is an
        ENVIRONMENT fact this method must survive; a connection used from the
        wrong thread is a BUG in the caller, and a bug that dresses itself as a
        plausible degraded state is one nobody finds. Only the environment
        failures degrade here; everything else raises and gets fixed.
        """
        try:
            if self._strict_reads:
                if self._strict_provider is None:
                    raise RuntimeError("strict incident evidence has no provider scope")
                stored_rows = self.credential_rows_for_evidence(self._strict_provider)
            else:
                stored_rows = self.auth_store.list_credentials(provider=None)
            stored = {row.provider for row in stored_rows}
            if "meta-muse" in stored and not self.has_any_credential("meta-muse"):
                stored.discard("meta-muse")
            oauth_providers = {
                row.provider for row in stored_rows if row.credential_type == "oauth"
            }
        except sqlite3.ProgrammingError:
            # Misuse of the sqlite API — a connection crossing threads, a closed
            # handle. Re-raised BEFORE the degradation below because it subclasses
            # `DatabaseError`, so any except clause broad enough to cover a corrupt
            # store would swallow it again.
            raise
        except (sqlite3.Error, OSError):
            # Locked, busy, corrupt, or unreadable on disk — genuinely unknowable.
            if self._strict_reads:
                raise
            return None
        usable: set[str] = set()
        for definition in PROVIDER_REGISTRY:
            storage = credential_provider_id(definition.id)
            if (
                self._strict_reads
                and self._strict_provider is not None
                and storage != self._strict_provider
            ):
                continue
            # If the user has an active OAuth sign-in under the base provider
            # (e.g. `radient` OAuth), suppress secondary legacy API-key flavours
            # (`radient-key`) from being treated as usable alternatives.
            if definition.store_credentials_as and storage in oauth_providers:
                continue
            if (
                definition.allows_missing_api_key  # a local Ollama needs no credential
                or storage in stored
                or resolve_env_key(definition.id)
            ):
                usable.add(definition.id)
        return usable

    def persisted_providers(self) -> set[str] | None:
        """Every provider id backed by a STORED credential — or ``None``, unknowable.

        :meth:`usable_providers` minus two rungs, and the difference is a
        security boundary rather than a nicety. That method counts a key in the
        ENVIRONMENT and an ``allows_missing_api_key`` local server as usable,
        which is right for a local session: the stream-time cascade resolves
        both, so a turn started that way runs. It is wrong for a REMOTE picker.
        The mobile daemon is typically launched by a service manager whose
        environment the phone's user never chose and cannot see, so an ambient
        ``ANTHROPIC_API_KEY`` inherited from a shell profile would silently add
        an account to a picker reachable over a tunnel — and a keyless local
        server would advertise models against an endpoint that may not even be
        running. Only what the owner deliberately persisted authorizes a listing
        there.

        BOTH persisted stores count, because the two sanctioned flows write
        different ones: ``/login`` writes the AuthStore (auth.db) and ``lop
        credential update`` writes a provider-class ROW in the encrypted secret
        store. A reader consulting only the first hides every API-key provider
        the owner configured by hand; only the second hides every OAuth login,
        which on a current install is most of them.

        The plaintext ``credentials.env`` file is NO LONGER READ here (PR2a);
        the provider-class store rows below are the consolidated source it used
        to supplement, so this method's answer is unchanged for any host whose
        keys live in the store or in auth.db.

        Everything else is deliberately IDENTICAL to ``usable_providers``,
        including the oauth-flavour suppression (an active ``radient`` OAuth
        sign-in hides the legacy ``radient-key`` flavour, so one account is not
        offered twice), the narrow ``sqlite3.ProgrammingError`` re-raise (a
        connection crossing threads is a caller BUG and must not dress itself as
        the unreadable-store degradation — see that method's note on D18), and
        the ``None`` return for an environment failure, which callers must read
        as "cannot tell", never as "none".
        """
        try:
            stored_rows = self.auth_store.list_credentials(provider=None)
            stored = {row.provider for row in stored_rows}
            if "meta-muse" in stored and not self.has_any_credential("meta-muse"):
                stored.discard("meta-muse")
            oauth_providers = {
                row.provider for row in stored_rows if row.credential_type == "oauth"
            }
        except sqlite3.ProgrammingError:
            raise
        except (sqlite3.Error, OSError):
            return None
        # The store's provider-class rows, keyed by env-key NAME to match the
        # rung list ``credential_file_names`` returns. This is the consolidated
        # source; the plaintext file it used to union is gone.
        #
        # Through the controller's OWN root (R4): a controller built against a
        # non-default config root must consult the store under that root, not the
        # HOME-derived default.
        legacy: set[str] = set(stored_provider_env_keys(self.config_dir))
        persisted: set[str] = set()
        for definition in PROVIDER_REGISTRY:
            storage = credential_provider_id(definition.id)
            if definition.store_credentials_as and storage in oauth_providers:
                continue
            if storage in stored:
                persisted.add(definition.id)
                continue
            # ``credential_file_names`` rather than ``env_key_name`` because the
            # latter answers only the plain-string ``env_keys`` form and returns
            # ``None`` for the callable one — ``anthropic`` — so a key written by
            # ``lop credential update ANTHROPIC_API_KEY`` matched no rung here
            # and the phone served an empty sheet to an install the desktop
            # listed 18 models for. It is alias-aware for the same reason
            # ``resolve_env_key`` is: a login flavour declares no key name of its
            # own, but the provider it stores under does, and that name is what
            # the store holds. Through the per-name value gate, so a foreign key
            # left under ``meta``'s generic ``MODEL_API_KEY`` does not admit
            # Meta rows the cascade will then refuse to send (#5036 m-4).
            if stored_env_key_configures(definition.id, legacy, base=self.config_dir):
                persisted.add(definition.id)
        return persisted

    def usage_enabled_providers(self) -> list[str]:
        """Provider ids with a live quota endpoint, sorted.

        "Has an endpoint", not "can reach it" — see :meth:`can_report_usage` for
        the question every UI surface actually asks.
        """
        return sorted(USAGE_PROVIDERS)

    def can_report_usage(self, provider: str) -> bool:
        """Whether the credentials ON HAND can reach ``provider``'s quota endpoint.

        ONE predicate, because there are three surfaces asking it — `/provider`'s
        "reports quota" list, bare `/usage`'s target list and `/usage <provider>`'s
        up-front warning — and any two of them disagreeing is the defect this
        replaces: with only ``ANTHROPIC_API_KEY`` set, `/provider` advertised
        anthropic, bare `/usage` rendered "no usage data", and `/usage anthropic`
        correctly said it needs a login.

        :meth:`is_usable` alone is too coarse here. It answers "is there any
        credential", including one resolved from the environment, but five of the
        eight usage providers are OAuth-only for usage — an API key cannot reach
        their endpoint at all, so an ``ANTHROPIC_API_KEY`` user holds a credential
        that runs the model and cannot read the quota. The API-key route has to
        exist (``usage_kinds(p)[1]``) before an env/API key counts.
        """
        if not self.is_usable(provider):
            return False
        return self.has_any_credential(provider) or usage_kinds(provider)[1]

    def usage_reportable_providers(self) -> list[str]:
        """Sorted provider ids that both have an endpoint and a way to reach it."""
        return [p for p in self.usage_enabled_providers() if self.can_report_usage(p)]

    # -- read-only cached usage (paired-phone seam) ------------------------
    @classmethod
    def read_only_for_persisted_usage(
        cls,
        auth_db_path: "Path | None" = None,
        usage_cache_path: "Path | None" = None,
    ) -> "ProviderController":
        """A controller that reads persisted cached usage and WRITES NOTHING.

        Built for the paired-phone route, where a GET of quota must honour a
        no-writes promise. The default :class:`AuthStore` constructor opens
        (mkdir + O_CREAT + WAL PRAGMA + schema DDL + commit + chmod) and
        :class:`UsageCacheStore` does the same on first use, so a route that
        merely avoided calling write methods would still have mutated disk. The
        metadata-only opens happen INSIDE this factory, so there is no window in
        which a default writing store exists for the route to hold by mistake.
        """
        from local_operator.providers.auth_store import AuthStore

        store = AuthStore.open_read_only(auth_db_path)
        return cls(
            store,
            None,
            usage_cache=(
                UsageCacheStore(usage_cache_path, read_only=True)
                if usage_cache_path is not None
                else None
            ),
        )

    @classmethod
    def for_persisted_usage_refresh(
        cls,
        auth_db_path: "Path | None" = None,
        usage_cache: "UsageCacheStore | None" = None,
    ) -> "ProviderController":
        """A controller that REFRESHES usage for stored logins only.

        Built for the paired phone's ``POST /api/usage/refresh``. The ordinary
        :meth:`fetch_usage` targets every report-able provider, including one
        configured only through the environment, and keys its cache row by a
        fingerprint that folds the env/runtime/config key in. On a daemon with
        ``ANTHROPIC_API_KEY`` set that would (a) probe an ambient account the
        operator never logged in with and (b) land the result under a key the
        phone's read (:meth:`cached_persisted_usage_reports_read_only`, keyed by
        :meth:`_persisted_account_fingerprint`) never looks at.

        So this mode branches at exactly three sites -- the target list, the
        cache key and the API-key fallback in :meth:`_fetch_one` -- and reuses
        everything else (``_fetch_provider_cached``/``_refresh_provider_usage``:
        lease, last-good retention, empty-never-overwrites). A plain
        :class:`AuthStore` has no runtime/config overrides, and OAuth
        enumeration already reads stored rows only.

        Unlike the read-only factory this one WRITES: the usage cache row and
        lease, and rotated OAuth tokens in ``auth.db`` -- the same writes the
        TUI's background warmer makes. Build and use it on one thread (the
        SQLite handles are thread-affine).
        """
        from local_operator.providers.auth_store import AuthStore

        controller = cls(AuthStore(auth_db_path), None, usage_cache=usage_cache)
        controller._persisted_usage_only = True
        return controller

    async def refresh_persisted_usage(self, force: bool = False) -> list[UsageReport]:
        """Refresh every stored login's usage; reports KEEP their identity.

        Identity is kept because the caller must order accounts by login order
        (:meth:`order_persisted_usage_reports`) before stripping it for the
        wire. Only meaningful on a :meth:`for_persisted_usage_refresh`
        controller; on any other it would probe ambient accounts, so refuse.
        """
        if not self._persisted_usage_only:
            raise RuntimeError("refresh_persisted_usage needs for_persisted_usage_refresh()")
        return await self.fetch_usage(None, force_refresh=force)

    def order_persisted_usage_reports(
        self,
        reports: list[UsageReport],
        store: "ReadOnlyUsageMetadataStore | None" = None,
    ) -> list[tuple[UsageReport, int, int]]:
        """``(report, account_index, account_count)`` in stable login order.

        The phone labels a provider's accounts "Account 1..N" without ever
        seeing an email, so the numbering has to be stable across reads: the
        cache payload's order is merge order, which shuffles when one account
        fails and another succeeds. Login order (credential row id) is stable --
        adding a login never renumbers the existing ones.

        A report is matched to its row by the SAME label
        :meth:`_expected_oauth_identities` derives (email, then account_id,
        then identity_key, then ``cred:<id>``), plus the row's
        :func:`credential_identity` for non-OAuth rows. Unmatched reports go
        last, sorted by identity, so the order is still deterministic. Must run
        BEFORE identity is stripped -- afterwards nothing can be matched.
        Provider order is preserved (first appearance); the phone sorts
        providers itself.
        """
        from local_operator.providers.auth_store import credential_identity

        metadata = store if store is not None else self.auth_store
        rank_cache: dict[str, dict[str, int]] = {}

        def ranks(provider: str) -> dict[str, int]:
            storage = self._storage_id(provider)
            if storage not in rank_cache:
                found: dict[str, int] = {}
                try:
                    rows = metadata.list_credentials(storage)
                except Exception:  # noqa: BLE001 — labels only; unmatched sorts last
                    rows = []
                for row in sorted(rows, key=lambda r: getattr(r, "id", 0)):
                    row_id = int(getattr(row, "id", 0) or 0)
                    data = getattr(row, "data", None)
                    data = data if isinstance(data, dict) else {}
                    labels = [
                        data.get("email"),
                        data.get("account_id"),
                        getattr(row, "identity_key", None),
                        f"cred:{row_id}",
                    ]
                    try:
                        labels.append(credential_identity(row))
                    except Exception:  # noqa: BLE001 — a fake row shape is unlabelled
                        pass
                    for label in labels:
                        if label:
                            found.setdefault(str(label), row_id)
                rank_cache[storage] = found
            return rank_cache[storage]

        grouped: dict[str, list[UsageReport]] = {}
        for report in reports:
            grouped.setdefault(report.provider, []).append(report)
        out: list[tuple[UsageReport, int, int]] = []
        unmatched = float("inf")
        for provider, group in grouped.items():
            table = ranks(provider)
            ordered = sorted(
                group,
                key=lambda r: (
                    table.get(r.identity or "", unmatched),
                    r.identity or "",
                ),
            )
            out.extend((report, index, len(ordered)) for index, report in enumerate(ordered))
        return out

    @staticmethod
    def _persisted_account_fingerprint(store: "ReadOnlyUsageMetadataStore", provider: str) -> str:
        """The fingerprint of the PERSISTED account set for ``provider``.

        Like :meth:`_account_fingerprint`, but WITHOUT the env/runtime/config
        override keys. A phone read must describe the account the user actually
        logged in with; an ambient ``ANTHROPIC_API_KEY`` winning the fetch in an
        interactive session is not that login, and folding it into the key would
        let the phone read a different account's numbers or miss its own.
        """
        parts: list[str] = []
        try:
            rows = store.list_credentials(provider)
        except Exception:  # noqa: BLE001 — unreadable store fingerprints empty
            rows = []
        for row in rows:
            if getattr(row, "credential_type", None) == "oauth":
                identity = getattr(row, "identity_key", None)
                parts.append(identity or f"cred:{getattr(row, 'id', 0)}")
            else:
                data = getattr(row, "data", None) or {}
                key = data.get("key") if isinstance(data, dict) else None
                if key:
                    parts.append(fingerprint_secret(str(key)))
        return fingerprint_accounts(parts) if parts else "none"

    def cached_persisted_usage_reports_read_only(
        self, provider: str | None = None, *, keep_refs: bool = False
    ) -> "ReadOnlyUsageSnapshot":
        """Cached usage for the CURRENT PERSISTED account, read-only.

        ONE method, because a two-flag variant (``read_only=``/
        ``persisted_only=``) has a footgun: a caller that forgets the second flag
        silently reintroduces the env/runtime/config override leak this exists to
        avoid. Here the safe call is the only call.

        ``provider=None`` returns the persisted-provider INVENTORY; ``provider``
        names one. Both return a :class:`ReadOnlyUsageSnapshot`, which carries the
        three states a bare list could not: an UNAVAILABLE read
        (``unavailable=True``, never rendered as zero credits), a genuine empty
        result (``reports == []``, ``unavailable=False``), and freshness
        (``may_be_stale``/``cached_at``).

        ``keep_refs`` keeps each report's ``credential_ref``. The default strips
        it, because it names ONE stored login; the phone's usage projection is
        the one caller that needs it, and only to publish it for the rows whose
        credits it offers to spend (``_phone_usage_projection`` decides that
        per row -- a row with no spendable credit gets no ref).

        Freshness is load-bearing, not decorative: an ``immutable=1`` snapshot
        (taken where a WAL read would create a file) cannot see an uncheckpointed
        WAL, so a non-empty ``-wal`` beside it means the numbers may be behind —
        and an INVENTORY built from them could name an account a committed
        DELETE removed. Staleness is therefore DISCLOSED, not withheld: the
        snapshot is RETURNED with ``may_be_stale=True`` (and ``cached_at``),
        both for the inventory and for an explicit provider, so a busy desktop
        never blanks the phone's ``/usage`` exactly when the user wants to see
        credits. A flagged, clearly-labelled snapshot is never PRESENTED as
        current — the surface renders "cached, as of T (may be out of date)" and
        may exclude a removed account — which satisfies the safety rule without
        hiding usable data. The one state that stays UNAVAILABLE is an
        unreadable/foreign schema, where nothing trustworthy exists to return at
        all.

        The returned reports carry NO account identity: identity and vendor notes
        are stripped here rather than trusted to the renderer.
        """
        try:
            store = self.auth_store
        except Exception:  # noqa: BLE001 — no store = unavailable
            return ReadOnlyUsageSnapshot(unavailable=True)
        # NEVER trust the injected cache to be read-only: an ordinary writable
        # UsageCacheStore handed in by an embedding host would create usage.db
        # on first use. The seam opens its own read-only handle unconditionally.
        try:
            cache = UsageCacheStore(self._usage_read_only_path(), read_only=True)
        except Exception:  # noqa: BLE001
            return ReadOnlyUsageSnapshot(unavailable=True)
        # A store or cache that cannot be read is UNAVAILABLE, not empty — the
        # distinction the auth path used to collapse into ``[]``. An ABSENT
        # database is genuinely empty (and nothing was created to find out).
        if getattr(store, "read_only_unavailable", lambda: False)():
            return ReadOnlyUsageSnapshot(unavailable=True)
        if not cache.read_only_available():
            if cache._db_path.exists():
                return ReadOnlyUsageSnapshot(unavailable=True)
            # Passive reports have no derived usage-cache row. Read them even
            # on a first run on which usage.db has never existed.
            from local_operator.providers.usage import PASSIVE_USAGE_PROVIDERS

            targets = [self._storage_id(provider)] if provider else sorted(PASSIVE_USAGE_PROVIDERS)
            try:
                reports = [
                    report
                    for target in targets
                    if target in PASSIVE_USAGE_PROVIDERS
                    for report in self._passive_usage_reports(target)
                ]
            except Exception:  # noqa: BLE001 — unreadable metadata is unavailable
                return ReadOnlyUsageSnapshot(unavailable=True)
            return ReadOnlyUsageSnapshot(
                reports=[self._without_identity(report, keep_ref=keep_refs) for report in reports],
                may_be_stale=bool(
                    reports and getattr(store, "read_only_sidecar_present", lambda: False)()
                ),
                cached_at=max((report.fetched_at for report in reports), default=None),
            )

        may_be_stale = cache.read_only_sidecar_present() or bool(
            getattr(store, "read_only_sidecar_present", lambda: False)()
        )
        cached_at = cache.read_only_cached_at()
        providers = (
            [self._storage_id(provider)]
            if provider is not None
            else self._persisted_providers(store)
        )
        from local_operator.providers.usage import PASSIVE_USAGE_PROVIDERS

        out: list[UsageReport] = []
        for storage in providers:
            if storage in PASSIVE_USAGE_PROVIDERS:
                try:
                    out.extend(self._passive_usage_reports(storage))
                except Exception:  # noqa: BLE001 — unreadable metadata is unavailable
                    return ReadOnlyUsageSnapshot(unavailable=True)
                continue
            key = provider_cache_key(storage, self._persisted_account_fingerprint(store, storage))
            readable, loaded = cache.read_reports_read_only(key, include_expired=True)
            if not readable:
                # A failed query or undecodable payload: UNAVAILABLE, never a
                # silently-shortened list that reads as "no quota".
                return ReadOnlyUsageSnapshot(unavailable=True)
            out.extend(loaded)
        # Staleness is DISCLOSED, not withheld. A busy desktop almost always has
        # a non-empty ``-wal``, so withholding here would blank the phone's
        # /usage exactly when the user wants to see credits. The rule is "never
        # present a possibly-deleted account AS CURRENT", which a flagged,
        # clearly-labelled snapshot satisfies: the surface renders it as "cached,
        # as of T (may be out of date)" and can exclude a removed account. The
        # one state that stays UNAVAILABLE is an unreadable/foreign schema, where
        # nothing trustworthy exists to return at all.
        # Order by login BEFORE identity is stripped: afterwards the phone's
        # "Account N" labels could not be tied to a stable login.
        ordered = self.order_persisted_usage_reports(out, store)
        return ReadOnlyUsageSnapshot(
            reports=[
                self._without_identity(report, keep_ref=keep_refs) for report, _, _ in ordered
            ],
            may_be_stale=may_be_stale,
            cached_at=cached_at,
            account_positions=[(index, count) for _, index, count in ordered],
        )

    def _usage_read_only_path(self) -> "Path":
        """The database path the read-only seam should read.

        An injected cache's own path is honoured (tests aim it at a temp file);
        the default is the shared cache's.
        """
        existing = self._usage_cache
        if isinstance(existing, UsageCacheStore):
            return existing.db_path
        return default_cache_path()

    def _persisted_providers(self, store: "ReadOnlyUsageMetadataStore") -> list[str]:
        """Storage ids with at least one persisted credential, sorted."""
        try:
            rows = store.list_credentials(provider=None)
        except Exception:  # noqa: BLE001 — unreadable store = no inventory
            return []
        return sorted(
            {getattr(row, "provider", "") for row in rows if getattr(row, "provider", "")}
        )

    @staticmethod
    def _without_identity(report: UsageReport, *, keep_ref: bool = False) -> UsageReport:
        """A copy of ``report`` with the account identity removed for the wire.

        ``keep_ref`` is opt-in and used ONLY by the phone's usage projection: it
        publishes the ref for the rows whose reset credits it offers, so the
        phone can name the login it confirmed after a login churn (an index
        alone names a position, not an account). Everything else -- and every
        row with nothing spendable -- still crosses the tunnel ref-free.
        """
        from local_operator.providers.usage import passive_usage_note

        notes = passive_usage_note(report)
        # ``credential_ref`` is an identity by another name -- a stable pointer at
        # ONE stored login -- so it is stripped with the label it stands in for,
        # unless the caller is the phone projection (see ``keep_ref``).
        return dataclasses.replace(
            report,
            identity=None,
            notes=notes,
            credential_ref=report.credential_ref if keep_ref else None,
            grant_dead_org_name=None,
        )

    @staticmethod
    def _stored_row_label(row: Any) -> str | None:
        """The display label :meth:`_expected_oauth_identities` gives a row.

        The SAME chain, so "two stored logins share a label" is decided from
        the spelling the fetch and the reports actually use. Only the label is
        wanted here -- never raises out of a method that reads stored shapes.
        """
        data = getattr(row, "data", None)
        label = None
        if isinstance(data, dict):
            label = data.get("email") or data.get("account_id")
        label = label or getattr(row, "identity_key", None) or f"cred:{getattr(row, 'id', 0)}"
        if not label or str(label).startswith("oauth:"):
            return None
        return str(label)

    @staticmethod
    def _credential_ref(row: Any) -> str:
        """The stable ref naming ONE stored credential row, DAEMON-SIDE ONLY.

        ``identity_key`` when the store has one, else ``cred:<row id>`` -- the
        same spelling :meth:`_account_fingerprint` and
        :meth:`order_persisted_usage_reports` already use, so the ref a report
        carries is the ref the cache key was built from. Its whole job is to be
        UNIQUE per row: ``credential_identity`` is a display label and two
        stored logins may share one, while a reset credit can only be spent on
        one row.

        IT IS NEVER PUBLISHED. ``identity_key`` is the vendor account id, and
        for a legacy row with none it is the EMAIL -- which is why the phone
        only ever receives an HMAC alias of this value
        (:func:`local_operator.mobile.daemon._phone_reset_alias`, Q7).

        The spelling lives in :func:`usage_cache.credential_ref_for_row` so the
        routing preflight (which cannot import this module) stamps its cache
        rows with the identical ref.
        """
        return credential_ref_for_row(row)

    @staticmethod
    def _row_account_id(row: Any) -> str | None:
        """``account_id`` off a stored row, or ``None`` when the row cannot say.

        The consume request uses it as the ``ChatGPT-Account-Id`` discriminator,
        so a row whose ``data`` is not a mapping (corrupt, hand-migrated) must
        read as "not reported" rather than raise out of a method that promises
        never to raise.
        """
        data = getattr(row, "data", None)
        if not isinstance(data, dict):
            return None
        value = data.get("account_id")
        return str(value) if value else None

    # -- model -------------------------------------------------------------
    def resolve_model(self, provider: str, model_id: str) -> ModelSpec:
        """Build a ModelSpec for a provider/model pair (raises on unknown
        provider/hosting). Used by ``/model <provider>/<id>``."""
        return build_model_spec(provider, model_id)

    # -- login / logout ----------------------------------------------------
    def _default_callbacks(self, definition: ProviderDefinition) -> LoginCallbacks:
        """Fall back to the CLI's terminal print/input callbacks."""
        from local_operator.providers.auth_cli import _callbacks_interactive

        return _callbacks_interactive(definition)

    async def _configure_local(
        self, definition: ProviderDefinition, *, surface: str = "tui"
    ) -> str:
        import httpx

        from local_operator.config import ConfigManager
        from local_operator.paths import config_dir
        from local_operator.providers.local import normalize_base_url, resolve_base_url
        from local_operator.providers.local_discovery import discover_local
        from local_operator.providers.oauth.callback_server import LoginCancelledError

        callbacks = (self._login_callbacks or self._default_callbacks)(definition)
        setup_input = callbacks.on_setup_input
        if setup_input is None:
            if surface == "cli":
                raise ValueError("Local setup requires an interactive terminal prompt.")
            raise ValueError("Configure this server in the app with /login, or use /settings.")

        async def prompt(label: str, default: str, secret: bool) -> str | None:
            import inspect

            value = setup_input(label, default, secret)
            return await value if inspect.isawaitable(value) else value

        manager = ConfigManager(self.config_dir or config_dir())
        previous = resolve_base_url(definition.id, values=manager.get_config().values)
        endpoint_input = await prompt(
            "Server URL", previous if definition.id != "openai-compatible" else "", False
        )
        if endpoint_input is None:
            raise LoginCancelledError("Setup cancelled; previous configuration kept.")
        endpoint = normalize_base_url(endpoint_input)
        token = await prompt("API token (optional)", "", True)
        if token is None:
            raise LoginCancelledError("Setup cancelled; previous configuration kept.")
        clear_token = token == "-"
        if not token and endpoint == previous:
            token = await self.auth_store.get_api_key(definition.id) or ""
        elif token == "-":
            token = ""
        if callbacks.on_progress:
            callbacks.on_progress(f"Checking {endpoint} and model list…")

        def probe():
            with httpx.Client() as client:
                return discover_local(definition.id, endpoint, token or None, client, 5.0)

        manual = False
        try:
            models = await asyncio.to_thread(probe)
        except httpx.HTTPStatusError as error:
            if error.response.status_code in {401, 403}:
                raise ValueError(
                    "Server rejected the token; check its authentication settings "
                    "(nothing changed)."
                ) from None
            if error.response.status_code in {404, 405}:
                models, manual = [], True
            else:
                raise ValueError(
                    f"Server returned HTTP {error.response.status_code}; "
                    "check the API root and server logs (nothing changed)."
                ) from None
        except ValueError:
            raise ValueError(
                "Invalid model list — verify this URL serves an OpenAI-compatible API "
                "(nothing changed)."
            ) from None
        except httpx.HTTPError:
            raise ValueError(
                "Cannot reach the server — start it and verify its URL and port "
                "(nothing changed)."
            ) from None
        if not models and not manual:
            raise ValueError(
                "Server is reachable but lists no chat models — load a chat model first "
                "(nothing changed)."
            )
        if callbacks.on_progress:
            callbacks.on_progress(
                "Model listing unavailable; enter an exact served model ID."
                if manual
                else "Available models: " + ", ".join(model.id for model in models[:30])
            )
        current = (
            manager.get_config_value("model_name", "")
            if manager.get_config_value("hosting") == definition.id
            else ""
        )
        model_id = await prompt("Model ID", current or (models[0].id if models else ""), False)
        if model_id is None:
            raise LoginCancelledError("Setup cancelled; previous configuration kept.")
        model_id = model_id.strip()
        if not model_id:
            raise ValueError("Enter the exact model ID served by this endpoint (nothing changed).")
        if models and model_id not in {model.id for model in models}:
            raise ValueError(
                "That model is not in the server's list — choose one of the listed IDs "
                "(nothing changed)."
            )
        if callbacks.on_progress:
            callbacks.on_progress(f"Selected model: {model_id}\nServer: {endpoint}")
        confirm = await prompt("Activate and save as default? (yes/no)", "yes", False)
        if confirm is None or confirm.strip().lower() != "yes":
            raise LoginCancelledError("Setup cancelled; previous configuration kept.")
        # All prompts and network reads finish before either durable write. A
        # cancelled or failed probe must never displace a working connection.
        providers = dict(manager.get_config_value("providers", {}) or {})
        settings = dict(providers.get(definition.id, {}) or {})
        settings["base_url"] = endpoint
        providers[definition.id] = settings
        if token:
            self.auth_store.upsert_credential(
                definition.id,
                {"key": token, "source": "login", "type": "api_key", "endpoint": endpoint},
            )
        elif clear_token:
            # Clearing a connection is not erasing its credential history. The
            # store's latest-token policy treats this tombstone as authoritative
            # instead of reviving a previously replaced key on the next lookup.
            for row in self.auth_store.list_credentials(definition.id):
                if row.data.get("endpoint") == endpoint:
                    self.auth_store.disable_credential(row.id, "local-token-cleared")
        manager.update_config(
            {"providers": providers, "hosting": definition.id, "model_name": model_id}
        )
        _invalidate_cached_listing(definition.id)
        if surface == "cli":
            return (
                f"Configured {definition.name}: {model_id}. Saved as the default. "
                "Run `lop config edit model_name <id>` to switch models later."
            )
        return (
            f"Configured {definition.name}: {model_id}. Saved as the default. "
            "Use /model to switch models or /settings for model overrides."
        )

    async def login(
        self,
        provider_id: str,
        *,
        open_browser: Callable[[str], None] | None = None,
        signal: AbortSignal | None = None,
        validate_api_key: bool = True,
        surface: str = "tui",
    ) -> str:
        """Run the provider's login flow and report a human summary.

        Must be called with the terminal yielded to the flow (a Textual app
        wraps this in ``App.suspend()``). Returns a message like
        ``Logged in to 'anthropic' (you@example.com).``; raises
        ``ValueError`` / ``LoginError`` on failure.

        ``signal`` makes a PENDING login cancellable. Every layer beneath this
        one already had the machinery -- ``OAuthCallbackFlow._await_code``
        races an abort watcher against its capture futures, the device flow
        polls it, and the registry's lazy thunks forward it -- but nothing ever
        constructed one, so all of it was unreachable and a user whose browser
        never came back had no way out but the 300 s
        ``DEFAULT_TIMEOUT_SECONDS``. This parameter is the missing end of that
        chain, not a new mechanism.

        Forwarded to EVERY login callable, including the paste-a-key providers
        and ``local_setup``, which ignore it: they all accept ``**kwargs``, and
        keeping the call shape uniform is what stops a host having to know
        which flavour of provider it is talking to before it can offer a
        cancel.
        """
        definition = get_provider_definition(provider_id)
        if definition is None:
            raise ValueError(f"Unknown provider: {provider_id}")
        if definition.local_setup:
            # Endpoint setup has no loopback listener and no timeout to escape:
            # it is a sequence of prompts, and its cancel is the host declining
            # one (each `prompt` returning None raises LoginCancelledError
            # already). The signal is accepted and dropped here rather than
            # threaded through, so a caller can pass one to any provider.
            return await self._configure_local(definition, surface=surface)
        if definition.login is None:
            raise ValueError(f"Provider '{provider_id}' has no interactive login.")

        factory = self._login_callbacks or self._default_callbacks
        callbacks = factory(definition)
        # Desktop hosts hand the URL to their own main-process browser opener.
        # Inject it per flow: changing webbrowser globally would steal another
        # session's concurrent login. Muse's device flow also owns an opener;
        # its desktop injection must survive this layer to avoid duplicate
        # browser launches. Other device flows still only publish their URL.
        options: dict[str, Any] = {}
        if open_browser is not None and (
            definition.callback_port is not None or provider_id == "meta-muse"
        ):
            options["open_browser"] = open_browser
        if definition.id == "radient" and self.config_dir is not None:
            # The sign-in builds this machine's credential-transfer device under
            # a config root; without this a host on a non-default root (an
            # isolated or embedded server) would publish it under the DEFAULT
            # root, and its own sessions would never see a device.
            options["config_dir"] = self.config_dir
        if getattr(definition.login, "__lo_api_key_login__", False):
            options["provider_id"] = definition.store_credentials_as or provider_id
            options["retry_provider"] = provider_id
            options["surface"] = surface
            options["validate_key"] = validate_api_key
        # Passed UNCONDITIONALLY, including when it is None, so there is exactly
        # one call shape. Every login callable in the registry takes it: the
        # lazy OAuth thunks name it explicitly, and `create_api_key_login`'s
        # paste-only login swallows it through `**_kwargs`.
        result = await definition.login(callbacks, signal=signal, **options)
        if signal is not None and signal.aborted:
            # The login returned AFTER its host abandoned it: a flow that ignores
            # the signal (the paste-only logins do, by design) or absorbs its
            # task's cancellation can still come back with a credential. The
            # user has walked away from this sign-in -- the desktop may already
            # have started a newer one for another provider -- so storing it now
            # would silently add an account they cancelled (review round 3,
            # MINOR 2). Raised as the ordinary cancel outcome every host already
            # handles.
            from local_operator.providers.oauth.callback_server import (
                LoginCancelledError,
            )

            raise LoginCancelledError(signal.reason or "Login cancelled")

        storage = definition.store_credentials_as or provider_id
        if isinstance(result, str):
            if result:
                self.auth_store.upsert_credential(
                    storage, {"key": result, "source": "login", "type": "api_key"}
                )
                _invalidate_cached_listing(storage)
                return f"Stored API key for '{storage}'."
            return f"Login for '{storage}' produced no key; nothing stored."

        result.setdefault("authorized_at", int(time.time() * 1000))
        completed_radient = None
        if storage == "radient":
            # The flow has awaited /me verification; the cancellation guard
            # above and the receipt's own final recheck both precede writes.
            completed_radient = self.auth_store.complete_radient_login(result)
        else:
            self.auth_store.upsert_credential(storage, result)
        if completed_radient is not None and completed_radient.disabled_cause is not None:
            from local_operator.providers.oauth.radient import RadientLoginDisabled

            # A closed typed outcome lets desktop distinguish preserved local
            # disablement without forwarding arbitrary provider exception text.
            raise RadientLoginDisabled()
        # The new credential may list DIFFERENT models than the one it replaced
        # -- a different account, a different plan, or a catalogue listed
        # anonymously before there was a credential at all. No TTL can observe
        # that, so the login event has to say so itself. Same hook as the CLI's
        # ``run_login``; the TUI's ``/login`` arrives here.
        _invalidate_cached_listing(storage)
        # The cached usage row is wrong for the same reason and one more: a
        # completed login is positive evidence this account's grant is alive,
        # which directly contradicts any ``credential_invalid`` verdict the row
        # still carries. Re-authenticating an ALREADY-stored OAUTH account keeps
        # the account fingerprint (and so the cache key) identical, so nothing
        # else in the system observes this event and only this drop clears the
        # verdict -- see ``UsageCacheStore.invalidate``. An api_key re-login
        # dedupes on nothing and inserts a second row, so there the key MOVES
        # and the drop is redundant rather than load-bearing (the orphaned row
        # is never served and the new key misses to a live fetch). The
        # asymmetry is spelled out in full on ``auth_cli._invalidate_cached_usage``.
        self.invalidate_cached_usage(storage)
        if storage == "radient":
            # The sign-in proved who the operator is: put it in the stable
            # prefix every session reads (``aida.profile`` docstring). Same
            # call as ``auth_cli.run_login`` so the two hosts agree.
            from local_operator.aida.profile import record_radient_login

            record_radient_login(result, config_dir=self.config_dir)
        # The one label derivation (email -> account_id -> org_name, and an
        # Amazon Bedrock connection's own label first), so the receipt names a
        # Bedrock connection "dev · us-east-1", never its storage identity.
        from local_operator.providers.auth_store import credential_identity

        identity = credential_identity(result) or ""
        suffix = f" ({identity})" if identity else ""
        msg = f"Logged in to '{storage}'{suffix}."
        if storage == "radient":
            from local_operator.providers.auth_cli import format_retained_radient_logins

            retained = format_retained_radient_logins(self.auth_store.retained_radient_login_ids())
            if retained:
                msg += "\n" + "\n".join(retained)
        if result.get("grant_note"):
            msg += f" Note: {result['grant_note']}"
        return msg

    async def logout(self, provider_id: str) -> str:
        """Remove stored credentials (alias + storage id) for a provider."""
        definition = get_provider_definition(provider_id)
        if definition is None:
            raise ValueError(f"Unknown provider: {provider_id}")
        targets = {provider_id, definition.store_credentials_as or provider_id}
        removed = 0
        for target in sorted(targets):
            removed += self.auth_store.delete_credentials_for_provider(
                target, disabled_cause="logged-out"
            )
        if removed == 0:
            raise ValueError(f"No stored credentials for '{provider_id}'.")
        # Symmetrical with login: a catalogue fetched under the credential just
        # removed must not decide what the NEXT credential can select. One call
        # per STORAGE id: alias and storage id (``zai-oauth``/``zai``) resolve
        # to the same document set, so iterating both would glob twice.
        for storage_id in sorted({credential_provider_id(t) for t in targets}):
            _invalidate_cached_listing(storage_id)
        return f"Removed {removed} credential(s) for '{provider_id}'."

    #: Class-level in-process single-flight table for :meth:`fetch_usage`,
    #: scoped per event loop so tests with separate loops never collide and
    #: keyed by ``(auth_db_path, targets, force_refresh, persisted_usage_only)``.
    #: ``force_refresh=True`` NEVER coalesces onto ``force_refresh=False``.
    _usage_flights: ClassVar[
        WeakKeyDictionary[
            asyncio.AbstractEventLoop,
            dict[tuple[str, tuple[str, ...], bool, bool], asyncio.Future[list[UsageReport]]],
        ]
    ] = WeakKeyDictionary()

    def resolve_usage_targets(self, provider_ids: list[str] | None = None) -> list[str]:
        """Resolve and deduplicate target provider ids for a usage fetch."""
        targets = list(provider_ids) if provider_ids else []
        if not targets:
            # The SAME predicate `/provider` and `/usage <provider>` use. An env key
            # counts (it is the tier the stream cascade resolves), but only where an
            # API-key route to the quota endpoint exists — see
            # :meth:`can_report_usage` for why each half is needed.
            targets = (
                # Stored logins only: an env-only provider is an ambient
                # account the phone's operator never logged in with.
                [p for p in self._persisted_providers(self.auth_store) if p in USAGE_PROVIDERS]
                if self._persisted_usage_only
                else self.usage_reportable_providers()
            )
        # De-duplicate aliases that share a storage id (openai vs
        # openai-device; xai vs xai-oauth) so one request/one report per row.
        return self._dedupe_targets(targets)

    def _auth_store_flight_key(self) -> str:
        raw = getattr(self.auth_store, "db_path", None) or getattr(
            self.auth_store, "_db_path", None
        )
        if raw is not None:
            try:
                return os.path.realpath(os.fspath(raw))
            except (OSError, TypeError):
                return str(raw)
        return f"mem:{id(self.auth_store)}"

    async def _run_fetch_usage(
        self, targets: list[str], *, force_refresh: bool
    ) -> list[UsageReport]:
        reports: list[UsageReport] = []
        async with httpx.AsyncClient() as client:
            results = await asyncio.gather(
                *(
                    self._fetch_provider_cached(client, provider, force_refresh)
                    for provider in targets
                ),
                return_exceptions=True,
            )
        for result in results:
            # Isolate one broken provider: an exception here drops that row
            # rather than aborting the whole report (the old per-provider try).
            if isinstance(result, BaseException):
                continue
            reports.extend(result)
        return refresh_cached_estimates(reports)

    # -- usage -------------------------------------------------------------
    async def fetch_usage(
        self,
        provider_ids: list[str] | None = None,
        *,
        force_refresh: bool = False,
    ) -> list[UsageReport]:
        """Fetch normalized usage reports for the requested (or all
        report-able) providers. Never raises: a provider with no reachable
        credential or endpoint is simply absent from the result, and one
        malformed provider never aborts the others.

        Three accelerators sit in front of the network (see
        :mod:`local_operator.providers.usage_cache`):

        - A **shared on-disk cache** keyed per provider + account set, so a
          fresh entry answers with no network at all — and because it is shared
          across every lop session on this machine, one session's refresh is
          every session's answer.
        - **In-process single-flight coalescing** keyed by auth store, targets,
          ``force_refresh``, and ``_persisted_usage_only``, so concurrent
          ``/v1/desktop/usage?live=true`` requests share one fan-out without
          ever coalescing ``force_refresh=True`` onto ``force_refresh=False``.
        - **Parallel fan-out** across providers (and across OAuth accounts
          within a provider). The old loop awaited each provider in turn, so
          the panel waited for the SUM of the round trips; now it waits for the
          slowest one.

        ``force_refresh`` bypasses the fresh-cache check (the panel's ``r``)
        but still writes its result back, so the next read — in this session or
        any other — is instant.
        """
        if provider_ids:
            targets = self._dedupe_targets(list(provider_ids))
        else:
            targets = await asyncio.to_thread(self.resolve_usage_targets, None)
        if not targets:
            return []

        loop = asyncio.get_running_loop()
        flights = ProviderController._usage_flights.get(loop)
        if flights is None:
            flights = {}
            ProviderController._usage_flights[loop] = flights
        flight_key = (
            self._auth_store_flight_key(),
            tuple(targets),
            bool(force_refresh),
            bool(self._persisted_usage_only),
        )

        while True:
            running = flights.get(flight_key)
            if running is not None:
                try:
                    shared = await asyncio.shield(running)
                    return list(shared)
                except _UsageFlightLeaderCancelled:
                    # Leader was cancelled before finishing; retry so this live
                    # caller starts (or joins) a fresh flight on its own store.
                    continue

            flight: asyncio.Future[list[UsageReport]] = loop.create_future()
            flights[flight_key] = flight
            try:
                result = await self._run_fetch_usage(targets, force_refresh=force_refresh)
            except asyncio.CancelledError:
                if not flight.done():
                    flight.set_exception(_UsageFlightLeaderCancelled())
                    flight.exception()
                raise
            except BaseException as exc:
                if not flight.done():
                    flight.set_exception(exc)
                    flight.exception()
                raise
            else:
                if not flight.done():
                    flight.set_result(result)
                return list(result)
            finally:
                if flights.get(flight_key) is flight:
                    del flights[flight_key]

    #: In-flight redeems by ``(provider, target, redeem_request_id)``, and the
    #: locks that SERIALIZE distinct attempts on one target.
    #:
    #: Class-level, deliberately, and the deviation is the whole point: this
    #: class is built per request (``DesktopAuth.controller()``), so an
    #: instance attribute would be a lock of one -- every concurrent request
    #: would hold its OWN lock and all of them would reach the vendor. The
    #: resource being protected is one stored login's credits, which is
    #: process-wide, so the guard has to be too. Cross-PROCESS overlap stays
    #: the vendor's job: ``redeem_request_id`` is its idempotency key, and two
    #: lop processes share no memory this could reach.
    _reset_flights: ClassVar[dict[tuple[str, str, str], asyncio.Future[ResetConsumeResult]]] = {}
    _reset_locks: ClassVar[dict[tuple[str, str], asyncio.Lock]] = {}
    #: Bound on the lock registry: a caller may name an account that does not
    #: exist, and each such call would otherwise leave a lock behind forever.
    #: Only UNHELD locks are dropped, so eviction can never admit a second
    #: redeem onto a target someone is currently inside.
    _RESET_LOCKS_MAX = 64

    @classmethod
    def _reset_lock(cls, provider: str, target: str) -> asyncio.Lock:
        """The lock serializing redeems on ONE ``(provider, target)`` login."""
        key = (provider, target)
        lock = cls._reset_locks.get(key)
        if lock is None:
            if len(cls._reset_locks) >= cls._RESET_LOCKS_MAX:
                for stale, candidate in list(cls._reset_locks.items()):
                    if not candidate.locked():
                        del cls._reset_locks[stale]
            lock = cls._reset_locks[key] = asyncio.Lock()
        return lock

    async def consume_usage_reset(
        self,
        provider: str,
        identity: str | None,
        redeem_request_id: str,
        credential_ref: str | None = None,
    ) -> ResetConsumeResult:
        """Spend one vendor usage-reset credit on ONE named account. Never raises.

        SINGLE FLIGHT, in two layers, because a credit is the one thing here
        that cannot be refunded:

        * the SAME attempt arriving twice at once (same provider, same target,
          same ``redeem_request_id``) JOINS the running call and is answered
          with its result -- the vendor sees one request, not two. That is the
          double-submit the desktop can produce when two surfaces (or one
          double click) fire the confirm; the alternative, letting the second
          through, spends the vendor's idempotency on a race the client never
          meant to run and still costs a round trip.
        * DIFFERENT attempts on the same login are SERIALIZED, so a client that
          minted two ids for one account cannot race two credits into flight;
          the second one runs against the post-reset state and the vendor's own
          answer settles it.

        A joiner of a call that was cancelled (or that raised past this layer's
        guards) is answered ``failed`` rather than an exception: the method's
        contract is a verdict, and an unknown fate is exactly what ``failed``
        means.

        ``identity`` is the label the reports carry (``credential_identity``:
        email, then account id, then org name) and it -- not the registry id,
        not the cascade's currently selected account -- chooses the credential.
        THAT is the whole point of the argument: the cascade resolves to
        whichever sibling outranks the others, while a reset spends something
        that cannot be refunded on the wrong login. A user with two ChatGPT
        accounts asks about the one they can see, and this credits that one or
        nothing at all.

        ``credential_ref`` is how the caller says WHICH login it means when the
        label cannot: an email is not unique in the store (it dedupes on
        ``org_id -> account_id -> email``), so two stored logins can share one
        label. A ref -- the ``credential_ref`` the report carried -- resolves to
        exactly one row. Without one, a label that matches several rows is
        REFUSED as ambiguous rather than resolved by store order: silently
        taking the first is how a credit gets spent on an account the user
        never confirmed.

        Never raises; every unusable state is a ``ResetConsumeResult`` with
        ``outcome="failed"`` and a short detail the confirmation dialog can
        show. ``redeem_request_id`` is the caller's opaque idempotency id: pass
        the SAME one when retrying an ambiguous failure, and a fresh one for a
        genuinely new attempt (see :func:`consume_openai_reset_credit`).

        ``identity`` and ``credential_ref`` are each OPTIONAL and either may be
        given alone: a ref names one row by itself (the desktop contract sends
        exactly one of the two), while a label alone resolves as before. With
        NEITHER there is nothing to spend on, so the call REFUSES rather than
        falling back to the cascade's current account -- guessing here is how a
        credit lands on a login the user never named.

        On a spent or already-redeemed credit the cached usage row for the
        provider is dropped, because that row now states a count and set of
        windows that are no longer true and the cache is shared by every lop
        session on the machine -- a stale row would make the panel look like
        the button did nothing.
        """
        target = credential_ref or identity or ""
        flight_key = (provider, target, redeem_request_id)
        flights = ProviderController._reset_flights
        running = flights.get(flight_key)
        if running is not None:
            # ``shield``: THIS caller giving up (a desktop request abandoned on
            # a closed panel) must not cancel the attempt whose outcome the
            # other caller is still waiting for.
            return await asyncio.shield(running)
        flight: asyncio.Future[ResetConsumeResult] = asyncio.get_running_loop().create_future()
        flights[flight_key] = flight
        try:
            async with self._reset_lock(provider, target):
                result = await self._redeem_usage_reset(
                    provider, identity, redeem_request_id, credential_ref
                )
        except asyncio.CancelledError:
            flight.set_result(ResetConsumeResult(outcome="failed", detail="cancelled"))
            raise
        except BaseException:  # noqa: BLE001 -- see the never-raises contract above
            flight.set_result(ResetConsumeResult(outcome="failed", detail="internal error"))
            raise
        else:
            # BEFORE the ``finally`` drops the registry entry, so a joiner
            # already inside this key can never miss an outcome and mint a
            # second call.
            flight.set_result(result)
            return result
        finally:
            flights.pop(flight_key, None)

    async def _redeem_usage_reset(
        self,
        provider: str,
        identity: str | None,
        redeem_request_id: str,
        credential_ref: str | None = None,
    ) -> ResetConsumeResult:
        """The redeem itself, run single-flight by :meth:`consume_usage_reset`.

        Split out so the wrapper above has exactly one thing to run: everything
        below is the pre-flight resolution, the vendor call and the cache drop,
        and it must run ONCE per attempt.
        """
        from local_operator.providers.auth_store import credential_identity

        if provider not in _RESET_CREDIT_PROVIDERS:
            # `refused=True` on every pre-flight refusal below: the panel must
            # not tell the user a credit's fate is unknown when nothing was
            # ever sent (Q3).
            return ResetConsumeResult(
                outcome="failed", detail=f"{provider} has no usage-reset credits", refused=True
            )
        try:
            rows = self.auth_store.list_credentials(provider)
        except Exception:  # noqa: BLE001 -- an unreadable store is a refusal, not a crash
            rows = []
        # Every row whose LABEL matches, collected rather than short-circuited:
        # ``next(...)`` over a single label was the bug this resolution exists to
        # remove, because it answered with whichever row the store listed first.
        # ``credential_identity`` is guarded per row -- a corrupt or
        # hand-migrated payload that is not a mapping must read as unlabelled,
        # not raise through a method whose contract is "never raises".
        matches: list[Any] = []
        for candidate in rows:
            if getattr(candidate, "credential_type", None) != "oauth":
                continue
            try:
                label = credential_identity(candidate)
            except Exception:  # noqa: BLE001 -- an unlabelled row matches nothing
                label = None
            if identity and label == identity:
                matches.append(candidate)
        if credential_ref:
            # A ref names exactly ONE row on its own, so a caller that sends a
            # ref and no label is resolved here rather than refused for the
            # absent label it was never asked to supply: the desktop contract
            # carries either identifier. With BOTH, the label still narrows the
            # candidates first, which is what keeps a stale ref from crossing
            # accounts.
            pool = (
                matches
                if identity
                else [
                    candidate
                    for candidate in rows
                    if getattr(candidate, "credential_type", None) == "oauth"
                ]
            )
            row = next(
                (
                    candidate
                    for candidate in pool
                    if self._credential_ref(candidate) == credential_ref
                ),
                None,
            )
            if row is None:
                return ResetConsumeResult(
                    outcome="failed",
                    detail=(
                        f"no stored login for '{identity}'"
                        if identity
                        else "no stored login for that credential"
                    ),
                    refused=True,
                )
        elif not identity:
            # Neither identifier: refuse BEFORE anything is sent. Falling back
            # to a store row or the cascade would spend an unrecoverable credit
            # on an account the caller did not name.
            return ResetConsumeResult(outcome="failed", detail="no account named", refused=True)
        elif len(matches) > 1:
            return ResetConsumeResult(outcome="failed", detail="ambiguous login", refused=True)
        elif matches:
            row = matches[0]
        else:
            return ResetConsumeResult(
                outcome="failed", detail=f"no stored login for '{identity}'", refused=True
            )  # The row's OWN token, refreshed on the row rather than resolved through
        # the cascade: the same accessor the usage fetcher's per-account path
        # uses, so the request authenticates as the account whose numbers the
        # panel showed.
        creds = None
        try:
            creds = await self.auth_store.ensure_oauth_fresh(row.id)
        except Exception:  # noqa: BLE001 -- an unmintable token is a refusal, not a crash
            creds = None
        access_token = (creds or {}).get("access")
        if not access_token:
            return ResetConsumeResult(
                outcome="failed",
                detail=f"could not refresh login for '{identity}'",
                refused=True,
            )
        account_id = (creds or {}).get("account_id") or self._row_account_id(row)
        async with httpx.AsyncClient() as client:
            result = await consume_openai_reset_credit(
                client,
                access_token,
                account_id=account_id,
                redeem_request_id=redeem_request_id,
            )
        if result.outcome in ("reset", "already_redeemed"):
            cache = self._usage_cache_store()
            if cache is not None:
                try:
                    cache.invalidate(self._usage_cache_key(provider))
                except Exception:  # noqa: BLE001 -- teardown of a stale row, never fatal
                    logger.debug("usage cache drop after reset failed", exc_info=True)
        return result

    # -- usage cache plumbing ------------------------------------------------

    def close(self) -> None:
        """Release the shared usage cache handle (idempotent, never raises)."""
        if self._usage_cache is not None:
            try:
                self._usage_cache.close()
            except Exception:  # noqa: BLE001 — teardown, never fatal
                pass
            self._usage_cache = None

    def usage_cache_age_ms(self, provider: str) -> int | None:
        """Milliseconds since the cached usage row for ``provider`` was fetched.

        ``None`` when there is no cached row for the provider's CURRENT account
        set (never fetched, or the account set changed since). This is the
        question the TUI's background warmer asks before deciding whether to
        spend a refresh: a warm row means `/usage` will answer from disk, so
        the warmer only fires when the row is missing or going stale.

        Synchronous and cheap (one indexed SQLite read), safe to call from an
        interval callback.
        """
        from local_operator.providers.usage import PASSIVE_USAGE_PROVIDERS

        if self._storage_id(provider) in PASSIVE_USAGE_PROVIDERS:
            # Every read projects local receipt metadata. There is nothing for
            # a prefetch worker to warm, even when the receipt itself is stale:
            # it must wait for ordinary inference, not purchase a quota probe.
            return 0
        cache = self._usage_cache_store()
        if cache is None:
            return None
        key = self._usage_cache_key(provider)
        fetched_at = cache.fetched_at_ms(key)
        if fetched_at is None or fetched_at <= 0:
            return None
        now_ms = int(time.time() * 1000)
        return max(0, now_ms - fetched_at)

    def _read_usage_cache(self, cache: UsageCacheStore, key: str) -> list[UsageReport] | None:
        """Read one cache row under the controller's fail-open/strict contract.

        Strict incident evidence distinguishes an absent row from an unreadable
        or partially undecodable payload. Existing interactive callers retain
        the original exception-safe ``get`` behavior.
        """
        if self._strict_reads:
            readable, reports = cache.read_reports_read_only(key, include_expired=True, strict=True)
            if not readable:
                raise RuntimeError("strict incident evidence could not read usage cache")
            return reports
        try:
            return cache.get(key, include_expired=True)
        except Exception:  # noqa: BLE001 — a bad read is an empty open
            return None

    def cached_usage_reports(self, provider: str | None = None) -> list[UsageReport]:
        """The cached usage reports for ``provider`` (or all providers), any age.

        The panel's instant-open half: when a row exists, `/usage` can paint it
        immediately (its age stated in the title) while the fetch worker runs in
        the background to confirm or replace it. Reads the shared cache only —
        never crosses the network — so it is safe to call synchronously on the
        keystroke that opens the panel.
        """
        from local_operator.providers.usage import PASSIVE_USAGE_PROVIDERS

        cache = self._usage_cache_store()
        targets = (
            [self._storage_id(provider)]
            if provider
            else self._dedupe_targets(self.usage_reportable_providers())
        )
        reports: list[UsageReport] = []
        for target in targets:
            if target in PASSIVE_USAGE_PROVIDERS:
                reports.extend(self._passive_usage_reports(target))
                continue
            if cache is None:
                if self._strict_reads:
                    raise RuntimeError("strict incident evidence has no usage cache")
                continue
            key = self._usage_cache_key(target)
            cached = self._read_usage_cache(cache, key)
            reports.extend(self._with_preflight_readings(target, cached or [], cache))
        return refresh_cached_estimates(reports)

    def _with_preflight_readings(
        self, provider: str, reports: list[UsageReport], cache: UsageCacheStore | None
    ) -> list[UsageReport]:
        """``reports`` with each account's NEWER routing-preflight reading swapped in.

        The routing preflight probes one account at a time into its own ``:pf:``
        row (``ModelConfigurator._cached_account_usage``), on every message
        boundary while usage-aware fallback is on. That is often the freshest
        reading of an account on the machine, yet the panel read only its own
        provider-set row: an account whose panel probe kept missing (a 429 under
        the fan-out) showed "Last known 1h ago" beside a minutes-old reading in
        the next row of the same file.

        Invariants:

        * Only an account the store still names (``_expected_oauth_identities``)
          is consulted, by the SAME label the preflight keys its row on, so a row
          for a logged-out account never invents a card.
        * A label two stored logins share is skipped: its row cannot say which
          login it measured.
        * A reading that names a DIFFERENT account is ignored, never moved.
        * The swap happens only when the preflight reading is strictly newer, and
          it moves only the reading's DATA (limits, notes, reset credits,
          ``fetched_at``). The card keeps its ``identity``/``credential_ref`` so
          the panel attaches it to that card (and its reset chip still spends on
          that row), and keeps its failure streak, backoff schedule and
          unavailable ceiling: those pace the PANEL's own probe, and a preflight
          200 resetting them every message boundary made a failing probe retry on
          every warm instead of following its backoff ladder.
        * A card carrying a dead-grant verdict (``credential_invalid``) is never
          filled. The verdict has no timestamp of its own -- ``_mark_account_invalid``
          keeps the last success's ``fetched_at`` -- so a newer-looking preflight
          200 may predate the grant's death (a writer that sets the verdict
          without this merge, e.g. an older ``lop`` on the same cache file), and
          swapping it in would erase the only line telling the user to re-login.
          The panel's own next 200 clears the verdict (``_mark_account_success``).
        * A card the set row lacks gets its ``credential_ref`` from the stored
          row (:func:`credential_ref_for_row`), not only from the reading: a row
          the preflight wrote before readings were tagged carries none, and a
          card without a ref offers no reset chip.

        Read-only and exception-safe: any failure leaves ``reports`` as they were.
        """
        if cache is None:
            return reports
        expected = self._expected_oauth_identities(provider)
        if not expected:
            return reports
        storage = self._storage_id(provider)
        rows_by_label: dict[str, list[Any]] = {}
        try:
            for row in self.credential_rows_for_evidence(storage):
                if getattr(row, "credential_type", None) != "oauth":
                    continue
                label = self._stored_row_label(row)
                if label:
                    rows_by_label.setdefault(label, []).append(row)
        except Exception:  # noqa: BLE001 — refs are labels; the fill still runs
            if self._strict_reads:
                raise
            rows_by_label = {}
        merged = list(reports)
        position = {report.identity: i for i, report in enumerate(merged) if report.identity}
        for identity in dict.fromkeys(expected):
            if expected.count(identity) > 1:
                if self._strict_reads:
                    raise ValueError("ambiguous expected-account evidence")
                continue
            stored = rows_by_label.get(identity, [])
            if self._strict_reads and len(stored) != 1:
                raise ValueError("ambiguous preflight account mapping")
            row = stored[0] if len(stored) == 1 else None
            # A row with no email or account id is labelled by its identity_key
            # here, but the preflight's accesses carry no such fallback and key
            # it ``cred:<id>``; reading only this label left its card stale.
            labels = [identity]
            if row is not None and getattr(row, "id", 0):
                labels.append(f"cred:{row.id}")
            reading = None
            for label in dict.fromkeys(labels):
                rows = self._read_usage_cache(cache, account_preflight_key(storage, label))
                if rows and not (rows[0].identity and rows[0].identity != label):
                    reading = rows[0]
                    break
            if reading is None:
                continue
            at = position.get(identity)
            card = merged[at] if at is not None else None
            if card is not None and (
                card.credential_invalid or reading.fetched_at <= card.fetched_at
            ):
                continue
            ref = (
                (card.credential_ref if card is not None else None)
                or (credential_ref_for_row(row) if row is not None else None)
                or reading.credential_ref
            )
            if card is None:
                filled = dataclasses.replace(reading, identity=identity, credential_ref=ref)
            else:
                filled = dataclasses.replace(
                    card,
                    fetched_at=reading.fetched_at,
                    limits=list(reading.limits),
                    notes=reading.notes,
                    resets_available=reading.resets_available,
                    spend_run_rate=reading.spend_run_rate,
                    credential_ref=ref,
                )
            if at is None:
                position[identity] = len(merged)
                merged.append(filled)
            else:
                merged[at] = filled
        return merged

    def invalidate_cached_usage(self, storage_id: str) -> None:
        """Best-effort drop of ``storage_id``'s cached usage row after a login.

        Never raises, for the reason ``_invalidate_cached_listing`` gives: a
        login that actually succeeded must not be reported as failed because a
        cache write went wrong afterwards. The next fetch re-derives the state
        from a live refresh either way; this only removes the stale answer that
        would otherwise be served ahead of it.

        Public because the shell ``local-operator login`` (``auth_cli.run_login``)
        has to drop the same row: it writes the credential through a bare
        ``AuthStore`` with no controller of its own, and a ``sign-in expired``
        verdict that ``/login`` clears but a shell login leaves standing for the
        cache TTL is the R1 asymmetry in its other entry point (#618 R11). The
        key is derived HERE rather than re-spelled by the CLI because it folds
        in the storage-id aliasing and the account fingerprint
        (:meth:`_usage_cache_key`); a second derivation would drift.
        """
        try:
            cache = self._usage_cache_store()
            if cache is not None:
                cache.invalidate(self._usage_cache_key(storage_id))
        except Exception:  # noqa: BLE001 — a stale row is not worth failing a login
            logger.debug("usage cache: post-login invalidate failed", exc_info=True)

    def _usage_cache_store(self) -> UsageCacheStore | None:
        """The shared usage cache, built lazily on first use.

        Lazy so a host that never asks for usage pays nothing. Injectable via
        the constructor so tests can aim it at a temp file instead of the real
        ``~/.local-operator/usage_cache.db``.
        """
        if self._usage_cache is None:
            try:
                self._usage_cache = UsageCacheStore()
            except Exception:  # noqa: BLE001 — no cache = live fetch, never fatal
                return None
        return self._usage_cache

    def _storage_id(self, provider: str) -> str:
        """The credential storage id for ``provider`` (aliases collapse).

        ``openai-device`` logs in under ``openai``, ``xai-oauth`` under ``xai``;
        the registry's ``store_credentials_as`` says so. Cache keys must follow
        the SAME aliasing or the two spellings of one account would hold two
        rows — one of them permanently stale.
        """
        definition = get_provider_definition(provider)
        return (definition.store_credentials_as or provider) if definition else provider

    def _usage_cache_key(self, provider: str) -> str:
        """The shared-cache key for ``provider``'s current account set."""
        storage = self._storage_id(provider)
        if self._persisted_usage_only:
            # The EXACT key the phone's read-only GET reads, so a phone refresh
            # lands where the phone looks (env keys deliberately excluded).
            return provider_cache_key(
                storage, self._persisted_account_fingerprint(self.auth_store, storage)
            )
        return provider_cache_key(storage, self._account_fingerprint(provider))

    def _account_fingerprint(self, provider: str) -> str:
        """A synchronous fingerprint of WHICH accounts ``provider`` would fetch.

        Built from the stored credential rows (identity keys for OAuth, a hash
        for API keys) plus any env key — no OAuth refresh, no network. Folding
        the account set into the cache key is what makes login/logout
        self-invalidating: the moment the set changes, the key changes and the
        stale row stops matching. See :mod:`usage_cache` for why the key names
        the account rather than the (rotating) access token.
        """
        storage = self._storage_id(provider)
        parts: list[str] = []
        # Cascade tiers 1/2 (runtime `--api-key`, models.yml pointer) can WIN
        # the fetch — `get_api_key` resolves them ahead of every stored row —
        # so they belong in the fingerprint too, or two sessions running on
        # different override keys would share one cache row and read each
        # other's numbers. `override_keys` is AuthStore's public accessor for
        # exactly this question; guarded because the narrow store protocol
        # does not require it, and a store without it has no overrides to name.
        for secret in self._override_keys_for_evidence(provider):
            parts.append(fingerprint_secret(str(secret)))
        try:
            rows = self.credential_rows_for_evidence(storage)
        except Exception:  # noqa: BLE001 — an unreadable store fingerprints empty
            if self._strict_reads:
                raise
            rows = []
        for row in rows:
            if getattr(row, "credential_type", None) == "oauth":
                identity = getattr(row, "identity_key", None)
                parts.append(identity or f"cred:{getattr(row, 'id', 0)}")
            else:
                data = getattr(row, "data", None) or {}
                key = data.get("key") if isinstance(data, dict) else None
                if key:
                    parts.append(fingerprint_secret(str(key)))
        try:
            env_key = resolve_env_key(storage)
        except Exception:  # noqa: BLE001
            if self._strict_reads:
                raise
            env_key = None
        if self._strict_reads and env_key is not None and not isinstance(env_key, str):
            raise ValueError("ambiguous environment-key evidence")
        if env_key:
            parts.append(fingerprint_secret(env_key))
        return fingerprint_accounts(parts)

    async def _qwencloud_console_creds(
        self, provider: str
    ) -> tuple[dict[str, Any] | None, str | None]:
        """The console session cookie for QwenCloud Token Plan, and why not.

        Returns ``(creds, note)``. ``note`` is non-None only for a state the
        user can ACT ON, and it becomes :attr:`UsageReport.notes` so the
        provider block stays on screen with a reason instead of vanishing --
        the same move ``usage.py``'s xAI path makes for an answering account
        with no metered window. A silent ``None`` for a locked store would be
        the "plausible degraded state" failure this class already warns about
        at :class:`ProviderController`'s own 268-278.

        A SEPARATE namespace (``qwencloud-console``) rather than a row under
        ``alibaba-token-plan``, because :meth:`has_any_credential` matches on
        the provider column with no type or field filter: a row there would
        flip ``is_usable`` and then ``can_report_usage``, and local-operator
        would believe it could CHAT through alibaba-token-plan on a read-only
        console cookie. It would also join the cache fingerprint and sit one
        field name away from the API-key cascade's ``data["key"]`` read.

        ``qwencloud-console`` is deliberately NOT in ``PROVIDER_REGISTRY``;
        it is a row namespace, following the ``mcp-oauth`` precedent.

        The VALUE lives in the encrypted secret store; only its metadata is in
        ``auth.db``. The retrieval is guarded on ``store_path().exists()``
        because ``retrieve_secret`` against a base with no store SPAWNS A
        BROKER DAEMON before failing -- measured, with a stray process left
        behind, on the very common host that has never run ``lop secret set``.

        **Async for the retrieval hop, not for the arithmetic.** The blocking
        work is off-loaded to :func:`asyncio.to_thread` below; the overhead of
        the hop measured at noise (-0.1 ms against a warm store), and what it
        buys is the 10 s case. A broker that will not start makes
        ``retrieve_secret`` poll to ``STARTUP_TIMEOUT_S`` twice, and this runs
        inside the ``asyncio.gather`` that paints the panel on an auto-refresh
        the user never asked for -- so without the hop the whole TUI is frozen
        for it, which is the shape of blocking call ``client.py``'s own #401
        note records this codebase already freezing the TUI with. The freeze
        and the note are not alternatives: the hardened-locked path now
        RETURNS a note, so a user who sees it waited the full stall first.
        """
        if credential_provider_id(provider) != "alibaba-token-plan":
            return None, None
        try:
            rows = self.auth_store.list_credentials(QWENCLOUD_CONSOLE_PROVIDER)
        except Exception:  # noqa: BLE001 — an unreadable store has no ticket
            # The METADATA store, not the secret store. This is the hint path,
            # not the security gate: no row really does mean no ticket here.
            return None, None
        for row in rows:
            data = getattr(row, "data", None)
            if not isinstance(data, dict):
                continue
            if data.get("ticket"):
                # Pre-migration row with the value still in plaintext. A user
                # who has not run `lop qwencloud-ticket migrate` keeps a
                # working /usage; do not break them to make a point.
                return dict(data), None
            if not data.get("secret_name"):
                continue
            # Imported INSIDE the function, not at module scope.
            # `qwencloud_console.py` is stdlib-only so it is cycle-safe for
            # this module, and `access.py` uses the same idiom for the same
            # reason. A module-scope import here reintroduces the cycle the
            # stdlib-only import list exists to protect.
            from local_operator.secrets import access
            from local_operator.secrets.client import BrokerDenied, BrokerLocked
            from local_operator.secrets.errors import (
                BrokerIncompatible,
                InsecurePermissions,
                SecretNotFound,
                SecretStoreError,
            )
            from local_operator.secrets.keys import store_path

            if not store_path(None).exists():
                # No secret store on this host. Returning here is what keeps a
                # plain TUI user from spawning a daemon they have no use for
                # on every refresh.
                return None, None
            try:
                # The one blocking call on this path, and the reason the method
                # is async at all -- see the docstring. `store_path().exists()`
                # above stays on the loop: it is a single stat, and hopping for
                # it would cost more than it saves.
                value = await asyncio.to_thread(
                    access.retrieve_secret, QWENCLOUD_TICKET_SECRET_NAME, None
                )
            except (BrokerDenied, BrokerLocked):
                # Caught BEFORE SecretStoreError: both subclass it. The store's
                # own message on THIS path is the raw wire text ("no lop
                # session is registered with the broker") -- the re-wording
                # that names `lop secret unlock` lives in `master_key_for` and
                # does not fire on the retrieval path. So the actionable
                # message is ours.
                return None, QWENCLOUD_TICKET_LOCKED_NOTE
            except SecretNotFound:
                return None, QWENCLOUD_TICKET_ORPHAN_NOTE
            except InsecurePermissions:
                # The store is readable by another account. Its own docstring
                # calls this "a condition to stop on, not one to quietly
                # repair -- the exposure already happened and the operator
                # needs to know", so swallowing it into a vanished window is
                # precisely the prohibited behaviour. `lop secret status`
                # prints the offending path and its `chmod 0600` fix; verified
                # by running it against a 0644 throwaway store rather than
                # assumed.
                return None, QWENCLOUD_TICKET_EXPOSED_NOTE
            except BrokerIncompatible:
                # A daemon left running across a runtime update. This class
                # exists BECAUSE collapsing "live but unusable" into
                # "unreachable" silently disarmed a safety property (its own
                # round-4 Q4 note), and answering a silent None here repeats
                # that collapse one layer up. It is also self-inflicted and
                # trivially fixable, which is what makes it worth a row.
                return None, QWENCLOUD_TICKET_BROKER_NOTE
            except (SecretStoreError, OSError):
                # Deliberately still silent, and deliberately NOT given a note.
                # The two classes that dominate this clause are
                # `BrokerUnavailable` and `SecretCorrupt`, and neither has a
                # remedy this note could name:
                #
                # - `BrokerUnavailable` is transient by construction -- the
                #   daemon starts lazily and exits on its own idle timer, so
                #   "nothing answered" is usually a race the next auto-refresh
                #   wins. A note telling the user to act on it would ask them
                #   to fix something that has already fixed itself.
                # - `SecretCorrupt` has no repair verb at all. Measured against
                #   a store with one tampered record: `set` raises
                #   `SecretExists`, `update` and even `lop secret rm` raise
                #   `SecretCorrupt` and exit 2, and the record survives. Naming
                #   any of them would be a remedy that fails when followed,
                #   which `_fit_status_note` calls worse than no command.
                #
                # A note is a promise the user can act; where there is nothing
                # to run, silence is the honest answer.
                return None, None
            try:
                ticket = value.decode()
            except UnicodeDecodeError:
                # A value that cannot decode was never sendable as a `cookie:`
                # header, so it is the unreadable case, not a locked one.
                return None, None
            creds = dict(data)
            creds.pop("secret_name", None)
            creds.pop("length", None)
            creds["ticket"] = ticket
            return creds, None
        return None, None

    def _expected_oauth_identities(self, provider: str) -> list[str]:
        """Stored OAuth identities for ``provider``, including refresh-failed.

        The expected set for ``/usage`` is the logged-in rows, not the subset
        that happened to mint a bearer this cycle. A sibling enumerator
        (:meth:`AuthStore.list_oauth_identities`) is preferred because it
        never calls ``_ensure_oauth_fresh``. An empty return from that
        sibling is authoritative — a runtime/config override short-circuits
        to ``[]`` so stored identity does not apply, and falling through to
        ``list_credentials`` (which does not honour overrides) would paint
        those OAuth emails as last-known stubs and skip the API-key route
        the session is actually using. ``list_credentials`` is only the
        shim for a store protocol that has not grown the sibling.
        """
        storage = self._storage_id(provider)
        # Strict evidence uses the validated rows directly. The interactive
        # enumerator has its own read and cannot prove that a partial result is
        # the complete account set; override tiers still short-circuit OAuth.
        rows = self.credential_rows_for_evidence(storage) if self._strict_reads else None
        if self._strict_reads and self._override_keys_for_evidence(storage):
            return []
        try:
            enumerator = None if self._strict_reads else self.auth_store.list_oauth_identities
        except AttributeError:
            enumerator = None
        if enumerator is not None:
            try:
                accesses = enumerator(storage)
            except Exception:  # noqa: BLE001 — identities are labels, never fatal
                if self._strict_reads:
                    raise
                return []
            identities: list[str] = []
            for access in accesses:
                label = (
                    getattr(access, "email", None)
                    or getattr(access, "account_id", None)
                    or (
                        f"cred:{getattr(access, 'credential_id', 0)}"
                        if getattr(access, "credential_id", 0)
                        else None
                    )
                )
                if label:
                    identities.append(str(label))
            return identities
        if rows is None:
            try:
                rows = self.auth_store.list_credentials(storage)
            except Exception:  # noqa: BLE001
                if self._strict_reads:
                    raise
                return []
        labels: list[str] = []
        for row in rows:
            if getattr(row, "credential_type", None) != "oauth":
                continue
            data = getattr(row, "data", None) or {}
            label = None
            if isinstance(data, dict):
                label = data.get("email") or data.get("account_id")
            label = label or getattr(row, "identity_key", None) or f"cred:{getattr(row, 'id', 0)}"
            if label and not str(label).startswith("oauth:"):
                labels.append(str(label))
            elif getattr(row, "id", 0):
                labels.append(f"cred:{row.id}")
        return labels

    def expected_oauth_identities(self, provider: str) -> list[str]:
        """Public spelling of :meth:`_expected_oauth_identities`.

        The pre-emptive quota notice (``providers/quota_notice.py``) applies
        the loader's own per-account rule — "one fresh report per account, or
        say nothing" — so it must enumerate accounts the SAME way the fetcher
        does (:meth:`_fetch_provider`), from the same source. A second
        derivation (reading the store directly, say) would drift the two
        coverage checks apart, and a missing account would read as a dead
        one exactly when the notice must stay silent.
        """
        return self._expected_oauth_identities(provider)

    @staticmethod
    def _account_in_backoff(previous: UsageReport | None, now_ms: int, *, force: bool) -> bool:
        """Whether this account should be served from last-good, not re-probed.

        ``r`` always retries. An unavailable account is skipped only until its
        scheduled retry (``next_probe_at_ms``, set to a jittered
        :data:`USAGE_UNAVAILABLE_RETRY_MS` when the ceiling trips), then probed
        like any other — so a provider that recovers is discovered without
        ``r``. Otherwise the per-account ``next_probe_at_ms`` is the gate;
        siblings that are fresh still refresh on the same provider lease.
        """
        if force or previous is None:
            return False
        # NOTE: ``credential_invalid`` deliberately does NOT gate here, and
        # that is load-bearing rather than an omission.
        #
        # Skipping the cycle for a dead grant looks like it saves the retry
        # budget, and measurably saves nothing: ``list_oauth_accesses`` is
        # awaited before this loop and refreshes EVERY row, so the refresh
        # POST is already spent by the time the gate is consulted, and the
        # usage probe is short-circuited separately by the
        # ``access.credential_invalid`` branch, so no usage request is made
        # either. Measured on three consecutive cycles with and without the
        # skip: 1 refresh POST and 0 usage probes, identically.
        #
        # What the skip did buy was a one-way latch. The only writer that
        # clears the flag is ``_mark_account_success``, which is reached only
        # through a fetch this gate prevented -- so after the user followed
        # the panel's own ``/login`` advice, every automatic poll re-rendered
        # ``sign-in expired`` against a freshly-minted valid grant, and only
        # ``r`` could break the loop. That is this defect with its polarity
        # reversed: a permanent message that the user cannot act their way
        # out of. The verdict must be re-derived from the live refresh each
        # cycle, never remembered as a terminal state.
        # Only a FAILURE cool-down skips the probe. An unavailable account is
        # no longer latched forever: ``_mark_account_failure`` schedules a
        # jittered ``USAGE_UNAVAILABLE_RETRY_MS`` retry when the ceiling trips,
        # so the account falls through to the same ``next_probe_at_ms`` gate as
        # a transient miss and is probed once that time passes. A successful
        # account leaves ``next_probe_at_ms`` unset so a sibling's shorter
        # backoff can expire the provider row without freezing the healthy
        # logins.
        if previous.consecutive_failures <= 0:
            return False
        nxt = previous.next_probe_at_ms
        return nxt is not None and nxt > now_ms

    def _reset_account_for_force(self, report: UsageReport) -> UsageReport:
        """``r`` clears the failure streak so a maxed-out account is retried.

        ``credential_invalid`` is deliberately NOT cleared here. The streak
        and the unavailable ceiling are guesses about a provider that may have
        recovered, so ``r`` is right to drop them; a dead grant is a verdict
        the IdP returned, and clearing it optimistically would blank the one
        line telling the user to re-login until the fetch re-derived it.
        ``_mark_account_success`` clears it when a bearer actually works.
        """
        report.consecutive_failures = 0
        report.usage_unavailable = False
        report.next_probe_at_ms = None
        return report

    def _mark_account_success(self, report: UsageReport, now_ms: int) -> UsageReport:
        """A live 200: clear the failure streak and schedule the next probe."""
        report.consecutive_failures = 0
        report.usage_unavailable = False
        report.next_probe_at_ms = None
        # A 200 proves the grant minted a working bearer, so whatever the
        # cached row said about it is stale by definition. Clearing here is
        # what makes the state self-healing after the user re-logs in.
        report.credential_invalid = False
        report.grant_dead_reason = None
        report.grant_dead_org_name = None
        return report

    def _mark_account_invalid(
        self,
        previous: UsageReport | None,
        *,
        provider: str,
        identity: str,
        now_ms: int,
        reason: str | None = None,
        org_name: str | None = None,
    ) -> UsageReport:
        """The grant is dead: state it, and stop spending retries on it.

        Deliberately NOT ``_mark_account_failure`` with an extra flag. That
        path exists to decide when a run of transient misses has gone on long
        enough to stop trusting the numbers, and every part of it is wrong
        here: the failure streak measures an outage's length, the exponential
        backoff schedules a retry that cannot succeed, and
        ``usage_unavailable`` renders as ``usage unavailable - last known 2d
        ago``, which tells the user to wait when they need to act.

        So the streak is left untouched and ``next_probe_at_ms`` stays None.
        The account is not in a cool-down -- there is simply nothing to
        re-probe until the credential is replaced, and
        ``_account_in_backoff`` skips it on that flag alone. Last-known limits
        stay on the report: they remain the last true reading of a login the
        user still owns.
        """
        from local_operator.providers.oauth.callback_server import sanitize_org_name

        report = (
            previous
            if previous is not None
            else UsageReport(provider=provider, fetched_at=now_ms, identity=identity)
        )
        report.credential_invalid = True
        report.usage_unavailable = False
        report.next_probe_at_ms = None
        report.grant_dead_reason = reason if isinstance(reason, str) and reason else None
        report.grant_dead_org_name = (
            sanitize_org_name(org_name) if report.grant_dead_reason else None
        )
        return report

    def _mark_account_failure(
        self,
        previous: UsageReport | None,
        *,
        provider: str,
        identity: str,
        now_ms: int,
    ) -> UsageReport:
        """Keep last-good (if any) and bump this account's consecutive misses.

        After :data:`USAGE_ACCOUNT_MAX_FAILURES` the account is marked
        usage-unavailable and its next probe is scheduled on the jittered
        :data:`USAGE_UNAVAILABLE_RETRY_MS` cadence rather than latched dark:
        a provider whose quota resets or whose incident closes is discovered
        on its own, and the background warmer retries it every ~10 min instead
        of never. Last-good numbers, when they exist, stay on the report so
        the operator can still see they are logged in and what the last
        successful check said.

        A transient miss also CLEARS any dead-grant verdict, which is not the
        contradiction it first looks like. Reaching here means the store
        handed back a usable bearer and the usage endpoint was what failed --
        so the grant refreshed, which is direct evidence it is alive. Leaving
        the flag set let one endpoint blip re-latch a healthy credential as
        ``sign-in expired``, telling the user to re-authenticate when nothing
        was wrong with their login. A cycle that genuinely still sees
        ``invalid_grant`` sets it again on the spot.
        """
        failures = (previous.consecutive_failures if previous is not None else 0) + 1
        unavailable = failures >= USAGE_ACCOUNT_MAX_FAILURES
        if previous is not None:
            report = previous
        else:
            report = UsageReport(provider=provider, fetched_at=now_ms, identity=identity)
        report.consecutive_failures = failures
        report.usage_unavailable = unavailable
        report.credential_invalid = False
        report.grant_dead_reason = None
        report.grant_dead_org_name = None
        report.next_probe_at_ms = (
            now_ms + self._jittered_unavailable_retry_ms()
            if unavailable
            else now_ms + account_backoff_ms(failures)
        )
        return report

    def _payload_expires_at_ms(self, reports: list[UsageReport], now_ms: int) -> int:
        """When the shared row should go stale so the next due account is probed.

        A mixed payload used to inherit the full 5-minute success TTL, which
        swallowed the 10 s / 20 s / … per-account backoff: the failed login
        sat un-retried until the whole set expired. Expiry is the soonest
        ``next_probe_at_ms`` still in the future. An unavailable account now
        carries a scheduled retry too, so a wholly-latched payload expires at
        the :data:`USAGE_UNAVAILABLE_RETRY_MS` cadence (~10 min) and the
        background warmer re-probes it — which is the point: recovery is
        discoverable without ``r``. The full jittered TTL is the fallback only
        when no account has a future probe scheduled at all.
        """
        soonest: int | None = None
        for report in reports:
            nxt = report.next_probe_at_ms
            if nxt is None or nxt <= now_ms:
                continue
            if soonest is None or nxt < soonest:
                soonest = nxt
        return soonest if soonest is not None else now_ms + self._jittered_ttl_ms()

    def _merge_account_reports(
        self,
        *,
        provider: str,
        expected: list[str],
        live: dict[str, UsageReport],
        previous: dict[str, UsageReport],
        now_ms: int,
        force: bool,
        refs: dict[str, list[str]] | None = None,
        ambiguous_labels: set[str] | None = None,
    ) -> list[UsageReport]:
        """Union of this fetch's successes and last-good for everyone else.

        A provider-level ``cache.set`` of only the accounts that succeeded
        this round is the #277 leftover that dropped a 429'd login from
        ``/usage``: the next warm read served a 3-account payload over a
        4-account login set. Expected order is the stored-row order so the
        panel does not reshuffle under the reader.
        """
        merged: list[UsageReport] = []
        seen: set[str] = set()
        for identity in expected:
            seen.add(identity)
            if identity in live:
                merged.append(self._settle_live_report(live[identity], now_ms))
                continue
            prior = previous.get(identity)
            if self._account_in_backoff(prior, now_ms, force=force) and prior is not None:
                # Still inside this account's cool-down (or already
                # unavailable): serve last-good without incrementing. A
                # force refresh never takes this branch.
                merged.append(prior)
                continue
            merged.append(
                self._mark_account_failure(
                    prior, provider=provider, identity=identity, now_ms=now_ms
                )
            )
        # An API-key report (or an identity the store no longer names) still
        # belongs on the panel if it succeeded this fetch; do not invent
        # stubs for leftovers that are no longer logged in.
        for identity, report in live.items():
            if identity in seen:
                continue
            merged.append(self._settle_live_report(report, now_ms))
        # The stable per-row ref, stamped HERE rather than at each of the four
        # points a per-account report is built: this is the one place that sees
        # the finished list, so no construction path can forget it.
        #
        # ONE REF PER ROW, never one per label. Two stored logins can share an
        # email (personal + workspace), and a label-keyed stamp gave both panel
        # rows the same ref -- so either chip spent on the same login and the
        # other login's credit was unreachable (Q1). ``refs`` therefore carries
        # the label's rows as a LIST in login order, and each report takes the
        # next unused entry. A report the list does not reach keeps no ref at
        # all: it can then be neither offered nor spent by label, because the
        # label names more than one row (the controller refuses it as
        # ambiguous).
        #
        # The report is COPIED when it is stamped: two expected labels that
        # share one email both resolve to the same label-keyed live report, so
        # `merged` holds the SAME object twice, and a shared object can only
        # carry the last ref written to it.
        cursor: dict[str, int] = {}
        stamped: list[UsageReport] = []
        for report in merged:
            identity = report.identity or ""
            pool = (refs or {}).get(identity) or ()
            index = cursor.get(identity, 0)
            cursor[identity] = index + 1
            if identity in (ambiguous_labels or ()) or len(pool) > 1:
                # More than one stored login answers to this label, so the
                # fetch asked ONE of their bearers for every report carrying
                # it (see ``accesses_by_id``). None of those reports is the
                # row it sits beside, so none may carry a ref: a ref is a
                # spendable handle, and this one would spend on a login whose
                # numbers the reader cannot be shown (R9/Q1).
                stamped.append(dataclasses.replace(report, credential_ref=None))
                continue
            if index < len(pool):
                stamped.append(dataclasses.replace(report, credential_ref=pool[index]))
                continue
            if pool:
                # More reports than stored rows for this label: this one cannot
                # be aimed at a row, so it must not be spendable. Defensive
                # only -- a label with two rows is caught by
                # ``ambiguous_labels`` above, before the pool is consulted.
                stamped.append(dataclasses.replace(report, credential_ref=None))
                continue
            # No ref knowledge this cycle (the account did not fetch, or a
            # provider whose rows are not listed): keep the ref it came in
            # with, and a cache row written before the field existed keeps
            # ``None`` -- the panel then resolves by label and refuses if that
            # is ambiguous.
            stamped.append(report)
        return stamped

    def _settle_live_report(self, report: UsageReport, now_ms: int) -> UsageReport:
        """Finish a report this cycle produced, honouring a dead-grant verdict.

        Everything in ``live`` used to be a 200 by construction, so the merge
        could call ``_mark_account_success`` on all of it. A dead-grant entry
        is also produced by this cycle (it is a fresh verdict, not last-good)
        but it is the opposite of a success, and passing it through the
        success path would clear the very flag it was created to carry.

        A console-ticket note is the same shape of fresh non-success: it
        carries a scheduled re-probe so the note clears itself once the user
        runs the remedy, and ``_mark_account_success`` would null exactly that.
        """
        if report.credential_invalid:
            return report
        if report.notes and report.next_probe_at_ms is not None and not report.limits:
            return report
        return self._mark_account_success(report, now_ms)

    @staticmethod
    def _jittered_ttl_ms() -> int:
        """Base TTL spread ±25%, so several accounts/providers do not all expire
        into the same refresh window (the per-IP burst that earns a 429)."""
        jitter = USAGE_REPORT_TTL_MS * (random.random() * 0.5 - 0.25)
        return int(USAGE_REPORT_TTL_MS + jitter)

    @staticmethod
    def _jittered_unavailable_retry_ms() -> int:
        """Unavailable-retry cadence spread ±25%, the same way
        :func:`_jittered_ttl_ms` spreads the TTL, so N latched accounts do not
        re-probe in lockstep into the same per-IP 429."""
        jitter = USAGE_UNAVAILABLE_RETRY_MS * (random.random() * 0.5 - 0.25)
        return int(USAGE_UNAVAILABLE_RETRY_MS + jitter)

    def _muse_usage_reports(self) -> list[UsageReport]:
        """Project current account metadata, without decrypting or querying Muse.

        A derived quota cache can outlive the passive receipt or conceal a newer
        SSE receipt. Read the small sanitized auth metadata on every open/refresh
        so old 0/0 login-cache entries never flash as current capacity.
        """
        from local_operator.providers.auth_store import credential_identity
        from local_operator.providers.usage import meta_muse_usage_report

        reports = []
        for row in self.auth_store.list_credentials("meta-muse"):
            if row.credential_type != "oauth" or row.disabled_cause:
                continue
            report = meta_muse_usage_report(row.data)
            report.identity = credential_identity(row)
            reports.append(report)
        return reports

    def _passive_usage_reports(self, provider: str) -> list[UsageReport]:
        if provider == "meta-muse":
            return self._muse_usage_reports()
        if provider != "google-ai-ultra":
            return []
        from local_operator.providers.auth_store import (
            GRANT_DEAD_ORG_NAME_KEY,
            GRANT_DEAD_REASON_KEY,
            AuthStore,
            credential_identity,
        )
        from local_operator.providers.oauth.callback_server import sanitize_org_name
        from local_operator.providers.usage import google_ai_ultra_usage_report

        reports = []
        for row in self.auth_store.list_credentials(provider):
            if row.credential_type == "oauth" and row.disabled_cause is None:
                report = google_ai_ultra_usage_report(row.data)
                report.identity = credential_identity(row)
                dead = AuthStore._grant_dead_at(row.data) is not None
                report.credential_invalid = dead
                if dead:
                    raw_reason = row.data.get(GRANT_DEAD_REASON_KEY)
                    report.grant_dead_reason = (
                        raw_reason if isinstance(raw_reason, str) and raw_reason else None
                    )
                    report.grant_dead_org_name = (
                        sanitize_org_name(row.data.get(GRANT_DEAD_ORG_NAME_KEY))
                        if report.grant_dead_reason
                        else None
                    )
                reports.append(report)
        return reports

    async def _fetch_provider_cached(
        self,
        client: httpx.AsyncClient,
        provider: str,
        force_refresh: bool,
    ) -> list[UsageReport]:
        """One provider's reports, cache-first.

        Fast path: a fresh cache entry returns with no network at all. The
        slow path delegates to :meth:`_refresh_provider_usage`, where the
        cross-process lease ensures only one session on the machine actually
        crosses the network for a stale row — every other session serves the
        stale value while that one refreshes. That lease is the coordination;
        no in-process future map is needed on top of it.
        """
        from local_operator.providers.usage import PASSIVE_USAGE_PROVIDERS

        if provider in PASSIVE_USAGE_PROVIDERS:
            return self._passive_usage_reports(provider)
        cache = self._usage_cache_store()
        key = ""
        if cache is not None:
            key = self._usage_cache_key(provider)
            if not force_refresh:
                fresh = cache.get(key)
                if fresh is not None:
                    return self._with_preflight_readings(provider, fresh, cache)
        return await self._refresh_provider_usage(client, provider, key, cache, force_refresh)

    async def _refresh_provider_usage(
        self,
        client: httpx.AsyncClient,
        provider: str,
        key: str,
        cache: UsageCacheStore | None,
        force_refresh: bool,
    ) -> list[UsageReport]:
        """Actually cross the network for ``provider``, then settle the cache.

        Cross-process coordination lives here: when the cached row is stale,
        ONE session wins a lease and refreshes while the others serve the stale
        row rather than joining a synchronized fan-out (Anthropic/OpenAI
        rate-limit the usage endpoint per source IP). On failure the last good
        value is served with a short cool-down, so a blip never blanks the
        report.

        **An empty result never overwrites non-empty last-good data.** The
        fetchers signal transport/HTTP failure by returning ``None`` —
        ``_get_json`` swallows ``httpx.HTTPError``, non-200s (including 429)
        and bad JSON — so by the time a result reaches this function, "the
        endpoint is down" and "the account has no quota to report" are the
        same empty list. The one disambiguating fact on hand is history: a
        provider that HAD data a moment ago and reports none now is far more
        likely rate-limited than suddenly quota-less, so the empty answer is
        treated as a failure (last-good kept servable under a short cool-down,
        retried on the next poll). A provider with no history of data — or
        whose last answer was also empty — negative-caches the empty list at
        the full TTL, which is what stops the warmer from re-hitting endpoints
        that legitimately report nothing.
        """
        stale: list[UsageReport] | None = None
        lease_held = False
        #: The empty answer was BELIEVED (no history, or history too old), so
        #: the stale row must not be served over it — see the acceptance branch.
        accepted_empty = False
        if cache is not None and key:
            stale = cache.get(key, include_expired=True)
            if stale is not None:
                # Last-good is each account's NEWEST reading, so a probe that
                # misses now falls back to the preflight's fresher one rather
                # than to this row's older numbers (and the merged payload
                # written below carries it forward under the card's identity).
                stale = self._with_preflight_readings(provider, stale, cache)
            # The lease only has something to protect when a stale value exists:
            # the loser serves it while the winner refreshes. With nothing on
            # hand every session must fetch anyway (the pre-cache behaviour).
            if not force_refresh and stale is not None:
                if not cache.try_lease(key):
                    # A peer session owns this refresh; its result lands in the
                    # same shared row. Serve what we have instead of doubling
                    # the fan-out.
                    return refresh_cached_estimates(stale)
                # Held ONLY when try_lease actually granted it: the force path
                # never takes the lease, and releasing one it does not hold
                # would free a concurrent warmer's lease (holder identity is
                # per-process, not per-coroutine).
                lease_held = True
        try:
            try:
                reports = await self._fetch_provider(
                    client, provider, previous=stale or [], force_refresh=force_refresh
                )
            except Exception:  # noqa: BLE001 — isolate a broken provider
                reports = []
            if cache is not None and key:
                if reports:
                    now_ms = int(time.time() * 1000)
                    # Throttled per-account quota burn sampling + backend ETA before
                    # caching so warm reads and relay/desktop reads carry estimates.
                    try:
                        reports = await asyncio.to_thread(
                            attach_quota_runout,
                            reports,
                            now_ms=now_ms,
                            record_samples=True,
                            previous_reports=stale,
                        )
                    except Exception:  # noqa: BLE001 — run-out hints must never fail a fetch
                        logger.debug("quota run-out attach failed", exc_info=True)
                    # The merged payload already carries last-good for
                    # accounts that failed this round. Writing only the live
                    # successes is the #277 leftover that shrank a 4-account
                    # snapshot to 3 the next time one token 429'd.
                    cache.set(
                        key,
                        provider,
                        reports,
                        expires_at_ms=self._payload_expires_at_ms(reports, now_ms),
                    )
                elif stale:
                    # Truthiness, not `is not None`: only a NON-EMPTY history
                    # marks this empty answer as a probable outage. Keep the
                    # last good value servable through a short cool-down —
                    # unless the data is old enough that the "outage" reading
                    # has expired (EMPTY_OVER_DATA_ACCEPT_MS), in which case
                    # the empty answer is accepted and negative-cached so a
                    # genuinely quota-less provider stops being re-fetched on
                    # every cool-down forever.
                    now_ms = int(time.time() * 1000)
                    newest = max((int(r.fetched_at or 0) for r in stale), default=0)
                    if newest and now_ms - newest > EMPTY_OVER_DATA_ACCEPT_MS:
                        cache.set(key, provider, [], expires_at_ms=now_ms + self._jittered_ttl_ms())
                        accepted_empty = True
                    else:
                        cache.write_failure(key, provider)
                else:
                    # No history of data (or an empty one): negative-cache so
                    # the warmer stops re-hitting an endpoint that reports
                    # nothing. `r` (force_refresh) still bypasses this row.
                    now_ms = int(time.time() * 1000)
                    cache.set(key, provider, [], expires_at_ms=now_ms + self._jittered_ttl_ms())
                    accepted_empty = True
        finally:
            if lease_held and cache is not None and key:
                cache.release_lease(key)
        if reports:
            return refresh_cached_estimates(reports)
        if stale is not None and not accepted_empty:
            # A forced refresh that failed still shows the last good numbers
            # (their age is stated in the panel) rather than an empty card. An
            # ACCEPTED empty answer is not papered over with old data, though —
            # the cache just recorded "this provider reports nothing" and the
            # caller should say the same.
            return refresh_cached_estimates(stale)
        return []

    async def _fetch_provider(
        self,
        client: httpx.AsyncClient,
        provider: str,
        *,
        previous: list[UsageReport] | None = None,
        force_refresh: bool = False,
    ) -> list[UsageReport]:
        """Every logged-in account's usage for one provider.

        Quota is per ACCOUNT, so a provider with two logins has two answers.
        Asking :meth:`AuthStore.get_oauth_access` produced one of them, chosen
        by a round-robin that also moved between refreshes: a user with two
        Anthropic accounts saw a single block and could not tell which login it
        described, or that a second one was missing entirely.

        The expected set is the *stored* OAuth rows (blocked included;
        refresh-failed included). A live 200 replaces that account's last-good;
        a 429 / ``None`` / exception keeps the previous numbers and increments
        that account's failure count. The written cache payload is the union,
        never "whoever answered this round" — that shrink is how one 429
        dropped a fourth Anthropic login from ``/usage``.

        The API-key route stays a single report, and is only reached when no
        OAuth identity is stored. An API key is not an identity — the
        cascade's env/config tiers resolve one secret per provider — so fanning
        out there would report the same numbers twice.
        """
        if not usage_supported(provider):
            return []
        now_ms = int(time.time() * 1000)
        expected = self._expected_oauth_identities(provider)
        previous_by_id = {
            report_identity_key(report): report
            for report in (previous or [])
            if report_identity_key(report)
        }
        if force_refresh:
            # ``r`` retries every expected account, including ones that had
            # already hit the unavailable ceiling. Reset first so the
            # backoff gate does not skip them.
            previous_by_id = {
                key: self._reset_account_for_force(report) for key, report in previous_by_id.items()
            }
        live: dict[str, UsageReport] = {}
        if expected:
            from local_operator.providers.auth_store import CredentialInvalidError

            # Bearer mint is still list_oauth_accesses (routing contract
            # unchanged). Identities with no bearer this cycle stay in
            # ``expected`` and fall through to last-good / unavailable.
            accesses_by_id: dict[str, Any] = {}
            # Per-row refs for the accounts this cycle can fetch. Built from the
            # STORED ROWS, because an access carries the row id but not the
            # dedupe key the ref prefers. Collected per LABEL as a LIST in
            # login order: a report is keyed by that label, so two stored logins
            # sharing one email collapse onto one key here, and a single
            # ref-per-label would stamp BOTH panel rows with the last access --
            # two chips spending on one login (Q1). The merge pairs each report
            # with its own entry of this list instead.
            refs_by_row: dict[int, str] = {}
            # How many STORED logins carry each label. A label shared by two
            # rows cannot be fetched for both: ``accesses_by_id`` below keeps
            # ONE bearer per label (last wins), so the per-identity loop asks
            # that same token twice and BOTH reports describe that one login.
            # The numbers on the other panel row would then not be that row's
            # numbers, and a chip beside them would spend a credit on a login
            # the reader is not looking at (R9). No ref is stamped for such a
            # label, so the panel offers no chip at all -- honest, where a
            # ref would be a promise the fetch cannot keep.
            labels_by_row: dict[str, int] = {}
            try:
                stored_rows = await asyncio.to_thread(
                    self.auth_store.list_credentials, self._storage_id(provider)
                )
                for row in stored_rows:
                    row_id = int(getattr(row, "id", 0) or 0)
                    if row_id:
                        refs_by_row[row_id] = self._credential_ref(row)
                    label = self._stored_row_label(row)
                    if label:
                        labels_by_row[label] = labels_by_row.get(label, 0) + 1
            except Exception:  # noqa: BLE001 — refs are labels; the fetch still runs
                refs_by_row = {}
                labels_by_row = {}
            ambiguous_labels = {label for label, count in labels_by_row.items() if count > 1}
            refs_by_id: dict[str, list[str]] = {}
            try:
                accesses = await self.auth_store.list_oauth_accesses(provider)
            except Exception:  # noqa: BLE001 — no bearer is a per-account miss
                accesses = []
            for access in accesses:
                label = (
                    getattr(access, "email", None)
                    or getattr(access, "account_id", None)
                    or (
                        f"cred:{getattr(access, 'credential_id', 0)}"
                        if getattr(access, "credential_id", 0)
                        else None
                    )
                )
                if label:
                    accesses_by_id[str(label)] = access
                    credential_id = int(getattr(access, "credential_id", 0) or 0)
                    refs_by_id.setdefault(str(label), []).append(
                        refs_by_row.get(credential_id, f"cred:{credential_id}")
                    )
            # The console ticket is ONE session for the whole account, not one
            # per login, so it is spent at most once per cycle however many
            # dead grants are expected. Attempting it per identity would send
            # a request each and land a report under each, and the panel
            # flattens limits with no dedup by id -- the same window would
            # render twice. Set on the ATTEMPT, not on success: a failure is a
            # property of the ticket, not of the identity that reached it.
            #
            # Pre-classify identities in ``expected`` order so single-attempt
            # console semantics, backoff skips, dead-grant verdicts, and final
            # merge ordering remain 100% deterministic while live per-account
            # network fetches run concurrently under a bounded semaphore.
            console_attempted = False
            slot_results: dict[int, tuple[str, UsageReport]] = {}
            sem = asyncio.Semaphore(_ACCOUNT_FETCH_CONCURRENCY)
            account_tasks: list[Any] = []

            async def _fetch_console_slot(idx: int, identity: str) -> None:
                async with sem:
                    console, console_note = await self._qwencloud_console_creds(provider)
                    if console is None:
                        if console_note:
                            # A state with a remedy keeps the provider block on
                            # screen with the reason, rather than letting it
                            # vanish into the generic empty string.
                            report = UsageReport(
                                provider=provider,
                                fetched_at=now_ms,
                                identity=identity,
                                notes=console_note,
                                # The remedy is a command the user runs in
                                # ANOTHER terminal, so the note has to clear
                                # itself once they have run it.
                                next_probe_at_ms=now_ms + USAGE_FAILURE_BACKOFF_MS,
                            )
                            slot_results[idx] = (report_identity_key(report) or identity, report)
                        return
                    try:
                        report = await self._fetch_one(
                            client, provider, access=None, extra_creds=console
                        )
                    except Exception:  # noqa: BLE001 — one bad account, not the provider
                        return
                    if report is None:
                        return
                    if not report.identity:
                        report.identity = identity
                    slot_results[idx] = (report_identity_key(report) or identity, report)

            async def _fetch_live_slot(
                idx: int,
                identity: str,
                prior: UsageReport | None,
                access: Any,
            ) -> None:
                async with sem:
                    try:
                        report = await self._fetch_one(client, provider, access=access)
                    except CredentialInvalidError:
                        # Only a terminal grant verdict, not the usage GET's 401,
                        # means the user needs to sign in again.
                        dead_reason = None
                        dead_org = None
                        if access.credential_id is not None:
                            reason_fn = getattr(self.auth_store, "grant_dead_reason", None)
                            org_fn = getattr(self.auth_store, "grant_dead_org_name", None)
                            if callable(reason_fn):
                                dead_reason = reason_fn(access.credential_id)
                            if callable(org_fn):
                                dead_org = org_fn(access.credential_id)
                        slot_results[idx] = (
                            identity,
                            self._mark_account_invalid(
                                prior,
                                provider=provider,
                                identity=identity,
                                now_ms=now_ms,
                                reason=dead_reason if isinstance(dead_reason, str) else None,
                                org_name=dead_org if isinstance(dead_org, str) else None,
                            ),
                        )
                        return
                    except Exception:  # noqa: BLE001 — one bad account, not the provider
                        return
                    if report is None:
                        return
                    if not report.identity:
                        report.identity = identity
                    slot_results[idx] = (report_identity_key(report) or identity, report)

            for idx, identity in enumerate(expected):
                prior = previous_by_id.get(identity)
                if self._account_in_backoff(prior, now_ms, force=force_refresh):
                    continue
                access = accesses_by_id.get(identity)
                if access is None:
                    # The stored grant minted no bearer this cycle (expired,
                    # no refresh token, or the store omitted it). Attempt the
                    # QwenCloud console cookie at most once per cycle.
                    if console_attempted:
                        continue
                    console_attempted = True
                    account_tasks.append(_fetch_console_slot(idx, identity))
                    continue
                if access.credential_invalid:
                    # The store minted no bearer and said why: the grant is
                    # dead. Record that verdict instead of probing with an
                    # empty token, which would fail as a generic 401 and land
                    # this account back in the transient-failure path.
                    from local_operator.providers.auth_store import (
                        GRANT_DEAD_ORG_NAME_KEY,
                        GRANT_DEAD_REASON_KEY,
                    )

                    raw_data = access.raw if isinstance(access.raw, dict) else {}
                    raw_reason = raw_data.get(GRANT_DEAD_REASON_KEY)
                    raw_org = raw_data.get(GRANT_DEAD_ORG_NAME_KEY)
                    slot_results[idx] = (
                        identity,
                        self._mark_account_invalid(
                            prior,
                            provider=provider,
                            identity=identity,
                            now_ms=now_ms,
                            reason=raw_reason if isinstance(raw_reason, str) else None,
                            org_name=raw_org if isinstance(raw_org, str) else None,
                        ),
                    )
                    continue
                account_tasks.append(_fetch_live_slot(idx, identity, prior, access))

            if account_tasks:
                await asyncio.gather(*account_tasks)
            for idx in sorted(slot_results):
                key, report = slot_results[idx]
                live[key] = report
            return self._merge_account_reports(
                provider=provider,
                expected=expected,
                live=live,
                previous=previous_by_id,
                now_ms=now_ms,
                force=force_refresh,
                refs=refs_by_id,
                ambiguous_labels=ambiguous_labels,
            )
        # The API-key route, reached when the provider has no stored OAuth
        # identity at all. The console ticket is threaded through HERE TOO, not
        # only at the dead-grant point above: spending it only inside
        # `if expected:` made the console window depend on a stored OAuth row
        # being present-but-dead. A user who runs `lop logout
        # alibaba-token-plan` drops that row while the api_key row remains, and
        # `/usage` then rendered NOTHING for a perfectly valid ticket -- the
        # silent-empty-table symptom this feature exists to fix, wearing the
        # costume of a plausible degraded state (controller.py:268-278).
        #
        # `_qwencloud_console_creds` is already guarded on the storage id and
        # returns None for every other provider, so this cannot widen any other
        # provider's fetch; verified by execution, not by reading.
        console, console_note = await self._qwencloud_console_creds(provider)
        try:
            report = await self._fetch_one(client, provider, access=None, extra_creds=console)
        except Exception:  # noqa: BLE001
            return []
        if report is None:
            if console_note:
                # Same short re-probe as the dead-grant route above: the remedy
                # runs in another terminal, so the note must clear itself
                # rather than outlive the fix on the full TTL.
                return [
                    UsageReport(
                        provider=provider,
                        fetched_at=now_ms,
                        notes=console_note,
                        next_probe_at_ms=now_ms + USAGE_FAILURE_BACKOFF_MS,
                    )
                ]
            return []
        report = self._mark_account_success(report, now_ms)
        if console_note and not report.notes:
            report.notes = console_note
            # AFTER `_mark_account_success`, which sets `next_probe_at_ms` to
            # None: attaching the note before it let the success path null the
            # schedule and re-armed the exact staleness defect the other two
            # note branches exist to avoid. Measured on the un-fixed order:
            # `next_probe_at_ms=None` and the payload expiring in 358890 ms --
            # the full jittered TTL, not 10 s -- so a user with a valid
            # `api_key` row plus a locked ticket read "run `lop secret unlock`",
            # ran it, and watched the note outlive the fix by ~6 minutes.
            # `_settle_live_report`'s guard does not cover this path.
            #
            # This report is a genuine 200 whose NOTE is stale-able, which is
            # why it needs the schedule despite being a success: the remedy
            # runs in another terminal and nothing else brings the panel back.
            report.next_probe_at_ms = now_ms + USAGE_FAILURE_BACKOFF_MS
        return [report]

    def _dedupe_targets(self, targets: list[str]) -> list[str]:
        """Keep one id per storage row so alias providers don't double-fetch."""
        seen: set[str] = set()
        ordered: list[str] = []
        for provider in targets:
            storage = credential_provider_id(provider)
            if storage in seen:
                continue
            seen.add(storage)
            ordered.append(provider)
        return ordered

    # -- catalogue ---------------------------------------------------------
    def static_catalogue(self) -> list[CatalogueEntry]:
        """Every model the SHIPPED registry knows, with each provider's auth state.

        Synchronous and I/O-free, which is the point: a picker has to paint on the
        keystroke that opened it. This is the first frame; :meth:`live_catalogue`
        replaces it when the network answers.
        """
        entries: list[CatalogueEntry] = []
        # ONE store read for the whole registry, and one that survives a store
        # that cannot be read: `is_usable` per provider would raise straight
        # through a picker that is about to paint. An unknowable state is
        # reported as connected — see :meth:`usable_providers` for why the
        # degradation runs that way and not toward an empty list.
        usable = self.usable_providers()
        for definition in _chat_providers():
            connected = usable is None or definition.id in usable
            for model_id, info in static_models(definition.id).items():
                entries.append(
                    CatalogueEntry(
                        provider=definition.id,
                        model_id=model_id,
                        label=model_label(definition.id, model_id, info.name or "").full,
                        listing_name=info.name or "",
                        context_window=max(0, info.context_window or 0),
                        default_context_window=info.default_context_window,
                        max_context_window=info.max_context_window,
                        input_price=_price(info.input_price, definition),
                        output_price=_price(info.output_price, definition),
                        connected=connected,
                        aggregated=definition.id in AGGREGATOR_PROVIDERS,
                        time_of_use=info.time_of_use,
                    )
                )
        return entries

    def initial_catalogue(self, *, cache_dir: Any = None) -> list[CatalogueEntry]:
        """First frame catalogue: every provider's rows, from its CACHED listing.

        Synchronous, non-blocking and NETWORK-FREE: the reader is
        :func:`cached_available_models`, which peeks at the document on disk and
        never takes a fetch lease, spawns a revalidation thread or issues a
        request. A picker has to paint on the keystroke that opened it.

        NOT I/O-FREE, and the distinction is measured rather than assumed: the
        frame reads config.yml ONCE (see ``values`` below) and, when a cached
        listing contributed a row the registry does not have, one keyless price
        document (:func:`_price_listing_only_rows`). Both are disk reads with no
        request behind them.

        WHY EVERY PROVIDER AND NOT JUST THE AGGREGATORS. This used to hand a
        direct provider the shipped static registry alone, so the first frame --
        and, for the desktop composer's inline ``/model `` argument list, the
        ONLY frame -- could not offer a model the provider lists and the registry
        does not carry. Aggregators were read through the cache because they ship
        no static rows at all; that was never a special rule, it was just the one
        provider class where the gap was fatal enough to be noticed.

        The policy lives where it already lived, in the reader: on a cold or
        unusable cache :func:`cached_available_models` falls back to the shipped
        rows, so the first frame is field-for-field the one this method always
        painted, and a local provider whose configured endpoint cannot be
        resolved contributes its shipped rows rather than raising (see that
        reader).

        WHAT THIS FRAME DOES NOT READ, stated because the earlier wording here
        claimed otherwise: the reader takes the PLAIN document name
        (``<credential>.listing``), never a credential-scoped one, so
        ``openai.oauth.<hash>.listing`` and ``kimi.oauth.listing`` do not reach
        frame one and the account-scoped prune inside ``_listing_replaces_static``
        is never entered from here. Deepseek is the only provider whose cached
        listing OWNS the set on this path. Sweeping the hashed documents instead
        would be wrong for a frame asked without an account: it could only offer
        whichever account's catalogue it happened to pick, and a first frame has
        no credential in hand to pick with.

        ORDER, which pickers rely on: within a provider the cached listing comes
        first (providers list newest-first) and the registry-only ids it did not
        mention follow; between providers it is the ``_chat_providers()``
        registry order. With nothing cached that is the registry's own dict order.
        """
        entries: list[CatalogueEntry] = []
        usable = self.usable_providers()
        if usable is None and self._strict_reads:
            raise RuntimeError("strict incident evidence could not read account inventory")
        # ONE config read for the whole frame, and only when a local provider is in
        # the registry at all: the endpoint resolution below reads config.yml per
        # provider when it is not handed one, and this method runs on the keystroke
        # that opens a picker -- and, on the desktop, on every keystroke typing a
        # `/model ` argument. Five reads turned the frame from 0.24 ms into 14.5 ms
        # (agent review round 2, R2-2).
        values: Mapping[str, Any] | None = None
        listed: list[tuple[ProviderDefinition, list[DiscoveredModel]]] = []
        for definition in _chat_providers():
            if (
                self._strict_reads
                and self._strict_provider is not None
                and credential_provider_id(definition.id) != self._strict_provider
            ):
                continue
            if definition.local_setup and values is None:
                from local_operator.providers.local import config_values

                values = config_values()
            account_scope = None
            if self._strict_reads:
                has_api_key_override = bool(self._override_keys_for_evidence(definition.id))
            else:
                override_keys = getattr(self.auth_store, "override_keys", None)
                has_api_key_override = bool(
                    override_keys is not None and override_keys(definition.id)
                )
            if definition.id in {"openai", "meta-muse"} and not has_api_key_override:
                # No-network reads must use the SAME account-scoped document as
                # the live pass. Use explicit metadata identity only when it is
                # unambiguous; never sweep another account's documents. Quota
                # exhaustion does not revoke catalogue authorization and must not
                # remove the row from this lookup.
                account_scope = self._catalogue_scopes.get(definition.id)
                if self._strict_reads:
                    credential_rows = self.credential_rows_for_evidence(definition.id)
                else:
                    try:
                        credential_rows = self.auth_store.list_credentials(definition.id)
                    except (sqlite3.Error, OSError):
                        credential_rows = []
                scopes = {
                    str(
                        row.data.get("account_id")
                        or row.data.get("org_id")
                        or (row.data.get("email") if definition.id == "meta-muse" else None)
                        or ""
                    )
                    for row in credential_rows
                    if row.credential_type == "oauth" and row.disabled_cause is None
                }
                scopes.discard("")
                if len(scopes) == 1:
                    account_scope = next(iter(scopes))
                elif account_scope not in scopes:
                    if self._strict_reads:
                        raise ValueError("ambiguous catalogue account scope")
                    account_scope = None
            elif has_api_key_override:
                # Live cascade tier 1/2 (CLI/config key) outranks OAuth. Never
                # let a remembered account scope select that other identity's
                # document on the no-network frame.
                self._catalogue_scopes.pop(definition.id, None)
            models, _status = cached_available_models(
                definition.id,
                cache_dir=cache_dir,
                values=values,
                config_dir=self.config_dir,
                allow_shared=not has_api_key_override,
                **({"account_id": account_scope} if account_scope is not None else {}),
            )
            if definition.id == "openai" and not has_api_key_override and account_scope is None:
                from local_operator.providers import shared_catalogue

                receipt = shared_catalogue.cached(self.config_dir)
                if receipt is not None:
                    models = shared_catalogue.rows(receipt)
                    if usable is not None:
                        usable = usable | {definition.id}
                elif shared_catalogue.approved(self.config_dir):
                    # An approved owner with no current receipt is pending, not
                    # a local login invitation or a public-API static catalogue.
                    models = []
            listed.append((definition, models))
        priced = _price_listing_only_rows(listed, cache_dir=cache_dir)
        for definition, models in listed:
            connected = usable is None or definition.id in usable
            # The native-detail channel reaches LISTING rows only. For an id the
            # shipped registry describes, frame one is the registry's answer:
            # byte-identical to ``static_catalogue()`` with nothing cached
            # (``test_the_first_frame_with_nothing_cached_is_the_shipped_rows``)
            # and still untouched when a cached listing mentions the id
            # (``test_a_listing_only_rows_prices_reach_the_first_frame``). The
            # live pass is what upgrades a shipped row; a listing-only id has no
            # registry answer to defer to, so it carries the full detail block.
            shipped = static_models(credential_provider_id(definition.id))
            for model in models:
                # The price chain's answer, where it has one, for a row the SHIPPED
                # registry does not describe (see `_price_listing_only_rows`).
                model = priced.get((definition.id, model.id), model)
                details: dict[str, Any] = {}
                if model.id not in shipped:
                    details = {
                        "max_output_tokens": model.max_tokens,
                        "supports_tools": model.supports_tools,
                        "supports_images": model.supports_images,
                        "supports_audio_input": model.supports_audio_input,
                        "reasoning": model.reasoning,
                        "reasoning_efforts": model.reasoning_efforts,
                        "reasoning_default_effort": model.reasoning_default_effort,
                        "family": model.family,
                        "release_date": model.release_date,
                        "modalities": model.modalities,
                        "variants": model.variants,
                    }
                entries.append(
                    CatalogueEntry(
                        provider=definition.id,
                        model_id=model.id,
                        label=model_label(definition.id, model.id, model.name or "").full,
                        listing_name=model.name or "",
                        context_window=max(0, model.context_window),
                        default_context_window=model.default_context_window,
                        max_context_window=model.max_context_window,
                        input_price=_price(model.input_price, definition, free=model.free),
                        output_price=_price(model.output_price, definition, free=model.free),
                        connected=connected,
                        aggregated=definition.id in AGGREGATOR_PROVIDERS,
                        routed=model.routed,
                        time_of_use=model.time_of_use,
                        **details,
                    )
                )
        return entries

    def entry_for(
        self,
        provider: str,
        model_id: str,
        *,
        spec: ModelSpec | None = None,
    ) -> CatalogueEntry | None:
        """One entry for ``provider``/``model_id``, or ``None`` if unknown here.

        Exists for the model a session is ALREADY RUNNING. A picker must offer
        it whatever the catalogue says, and after an authoritative listing it
        may not be in the catalogue at all: the account's live list is allowed
        to prune bundled ids, so a session started on one of those ids had its
        own model disappear from the list while the status band still named it,
        and typing the id answered "no matching models".

        ``spec`` is the session's already-resolved active model. It matters for
        aggregators: they deliberately have no ENUMERABLE static catalogue, so
        ``static_models("openrouter")`` is empty even for a model the session
        is running. Re-listing here would put synchronous network/cache work
        back on the TUI thread; the spec already carries the name and context
        that session startup resolved. Prices are unknown on ``ModelSpec`` and
        stay unknown rather than being invented.

        Built here rather than in the caller because the normalization is this
        module's job (see :class:`CatalogueEntry`): a caller reaching into the
        registry itself would have to know that a context window of ``-1`` and
        ``0`` both mean unknown, and would spell the price rules a second time.
        ``None`` means neither the registry nor the active spec describes this
        pair, which is a real answer for a model an operator configured by hand.
        """
        definition = get_provider_definition(provider)
        if definition is None:
            return None
        info = static_models(definition.id).get(model_id)
        if info is not None:
            name = info.name or ""
            context_window = max(0, info.context_window or 0)
            input_price = _price(info.input_price, definition)
            output_price = _price(info.output_price, definition)
        elif spec is not None and spec.provider == definition.id and spec.model_id == model_id:
            name = spec.display_name
            context_window = max(0, spec.context_window)
            input_price = -1.0
            output_price = -1.0
        else:
            return None
        default_window = info.default_context_window if info is not None else None
        maximum_window = info.max_context_window if info is not None else None
        if spec is not None and (spec.provider, spec.model_id) == (definition.id, model_id):
            # The serving route beats public registry limits even for a fully
            # described model; the registry still supplies its known prices.
            context_window = max(0, spec.context_window)
            default_window = spec.default_context_window
            maximum_window = spec.max_context_window
        usable = self.usable_providers()
        if usable is None and self._strict_reads:
            raise RuntimeError("strict incident evidence could not read account inventory")
        return CatalogueEntry(
            provider=definition.id,
            model_id=model_id,
            label=model_label(definition.id, model_id, name).full,
            listing_name=name,
            context_window=context_window,
            default_context_window=default_window,
            max_context_window=maximum_window,
            input_price=input_price,
            output_price=output_price,
            connected=usable is None or definition.id in usable,
            aggregated=definition.id in AGGREGATOR_PROVIDERS,
            # From the id alone, because this branch has no listing row to read
            # a price off: it is the fallback for when the listing could not be
            # had at all. That makes it the path a user running `radient/auto`
            # on a cold cache actually takes, so leaving it False here would
            # blank the label on exactly the surface that reported the bug.
            # Provider-scoped: `ollama/auto` reaches this same branch (R1).
            routed=is_meta_route_id(model_id, definition.id),
            # ``info`` is None on the spec-only branch above, and a ``ModelSpec``
            # carries no price table: a spec-derived row has no schedule to
            # state, which is why this reads the registry row rather than any
            # price the row ended up carrying.
            time_of_use=info.time_of_use if info is not None else None,
        )

    def _engaged_providers(self) -> set[str] | None:
        """Every provider id the user has ENGAGED — or ``None`` when unknowable.

        ONE fact with TWO readers, and they have to agree: :meth:`live_catalogue`
        decides from this whether a provider is fetched WITH its credential, and
        :meth:`catalogue_failures` decides from it whether a failure is the user's
        to see. Asking the credential question twice, two ways, is how the desktop
        came to fetch a store-set provider ANONYMOUSLY and then report it as
        failing — on every live read, indefinitely, with the working key
        resolvable on disk the whole time (R2-1).

        The union is load-bearing: ``usable_providers`` reads auth rows and the
        environment, ``persisted_providers`` adds the provider-class rows of the
        encrypted secret store — what ``PATCH /v1/credentials``, ``lop credential
        update`` and the desktop Settings / onboarding flows write — which the
        first cannot see at all.

        ``None`` means UNKNOWABLE, and only ONE STORE can suppress this answer:
        the AuthStore. ``usable_providers`` answers ``None`` when it cannot be
        read, and the guard below (``usable is None or persisted is None``) is live
        on BOTH names rather than one — ``persisted_providers`` reads that same
        AuthStore through its own call, so a transient failure between the two
        makes ``persisted`` the reader that answered ``None``. The SECRET-store
        reader can never suppress the union: a store it cannot read yields an
        EMPTY SET (it swallows the sqlite family and a malformed row; see
        ``registry.stored_provider_env_keys``), so an unreadable secret store
        contributes nothing rather than hiding the answer. Either way an unknown
        is not an unengaged: the caller narrows on nothing it cannot know.

        COST, and it is on the event-loop thread: exactly one ``open_store()`` per
        call — measured ~8.6-20.4 ms with a secret store on disk against ~0.018 ms
        for ``usable_providers()`` alone (~0.09 ms with no store), medians of 25
        calls on the fleet host in an isolated root — which is
        bounded and immaterial beside the live fetch fan-out this feeds (up to 2 s
        per provider of network budget), but it is real synchronous store I/O where
        the route otherwise documents what it runs there. On a host whose store
        exists with no broker listening, this can also START a secret-broker
        daemon as a side effect of a ``GET``.

        Deliberately NOT memoised on the instance: the answer depends on a store
        other processes can change between the two calls in a single request, and
        a stale engagement is precisely the bug this method exists to stop. Its
        callers match that: :meth:`live_catalogue` does not COMPUTE the view when
        it will not read it (R3-2) — a saving on that call, not on the request,
        which reaches the same store a line earlier through the caller's own
        ``persisted_providers()``.
        """
        usable = self.usable_providers()
        persisted = self.persisted_providers()
        if usable is None or persisted is None:
            return None
        return usable | persisted

    def catalogue_failures(
        self, entries: Collection[CatalogueEntry], statuses: Mapping[str, str]
    ) -> dict[str, str]:
        """Provider id -> :data:`CATALOGUE_FAILURE_REASON`, for the listings the
        user could act on.

        ``statuses`` comes from :meth:`live_catalogue` and answers "how did we get
        these rows" for EVERY provider considered, so most of its keys are not
        failures at all: ``cached`` is a deliberate cache serve and
        ``unauthenticated`` means the provider was never asked. Publishing every
        key as an error is how the desktop picker told the user that all 23
        providers had "not answered" (D1).

        The question is narrower than "is it local": **could the app have listed
        this provider on the user's behalf, and did not**. A provider is named
        only when ALL of these hold.

        1. It has a listing transport at all. ``NO_LISTING_PROVIDERS`` (the mock
           ``test`` host) is excluded by the registry's own statement about those
           ids — they "cannot be listed at all, exposed so a UI can say so
           without first attempting a request that is guaranteed to fail".
        2. The user ENGAGED it — the single view :meth:`_engaged_providers`
           answers: a ``local_setup`` provider counts only when the config carries
           ``providers.<id>.base_url`` (:func:`local.configured_local_providers`),
           because the preset port nobody chose is the app's own default with
           nobody home; every other provider counts when either credential reader
           knows it — ``usable_providers()`` (auth rows + the environment) or
           ``persisted_providers()`` (which adds the provider-class rows of the
           encrypted secret store, where ``PATCH /v1/credentials``, ``lop
           credential update`` and the desktop Settings / onboarding flows write
           a key). Consulting only the first made this rule go SILENT for a user
           whose key came in through Settings, on exactly the ids
           ``live_catalogue`` fetches ANONYMOUSLY — and consulting only the first
           in ``live_catalogue`` is what made the same provider's name PERMANENT
           once it was named here (R2-1); both read this one view now. **A store
           that could not be read at all does not narrow** — ``usable_providers``
           answers ``None`` for an unreadable auth store, and that alone makes the
           whole view ``None``. The secret-store reader cannot answer ``None``: it
           swallows its own failures and yields an empty set (Q2-1 fixed that
           reader's one remaining escape, a raising sqlite error), so an
           unreadable secret store contributes NOTHING to the union rather than
           suppressing it. The local-endpoint axis is read from config, so it
           applies in every case.
        3. The listing actually failed. The existing rule, unchanged: a status in
           ``FAILED_LISTING_STATUSES`` (``stale``/``empty``), or ``static`` with
           no rows contributed — ``static`` conflates "no listing endpoint, only
           bundled rows" with "the fetch died and nothing was cached", and only
           the second is a failure, which is why the row count is the second
           argument's job (R1-4/Q1).

        MEASURED, and the reason the engagement axis is not optional. On the
        operator's machine this named exactly SIX providers — ``ollama``,
        ``lmstudio``, ``llamacpp``, ``vllm``, ``openai-compatible`` (five preset
        local ports; ``config.yml`` has no ``providers:`` section at all, so none
        of them was ever configured) and ``test`` (the app's own mock host). With
        an ISOLATED config dir, which is what a fresh install looks like, the
        same three-fact rule named SEVEN: the same six plus ``radient``, a keyless
        aggregator whose public listing answers 401 and which has no credential,
        no cache and no bundled rows either. A new install must not open its
        picker with "Some providers did not answer (7)", and none of the seven was
        a report about a provider the user had.

        TWO SIBLING RULES ARE LEFT ALONE ON PURPOSE, and neither is drift. The
        mobile daemon's ``unavailable`` list and the TUI's ``_catalogue_status``
        both describe a listing the user asked their OWN server for: the TUI's
        ``stale list: vllm`` is TRUE — those rows really are stale — whereas the
        desktop banner's claim ("did not answer") is the false one this narrows.
        Read the three together before changing any one of them.
        """
        from local_operator.providers.local import configured_local_providers

        contributed = {entry.provider for entry in entries}
        configured_local = configured_local_providers()
        # THE SAME VIEW live_catalogue FETCHES BY — see _engaged_providers, which
        # owns the why (both credential stores, and unknown narrowing nothing) and
        # the cost. One fact, two readers, so the listing layer and this rule
        # cannot disagree about who is engaged.
        engaged = self._engaged_providers()
        failures: dict[str, str] = {}
        for provider, status in statuses.items():
            if provider == "openai" and status in {"owner_unavailable", "unsupported"}:
                # Existing generic failure copy: a remote outage is not advice
                # to sign in locally, and need not introduce a new UI label.
                failures[provider] = CATALOGUE_FAILURE_REASON
                continue
            if provider in NO_LISTING_PROVIDERS:
                continue
            definition = get_provider_definition(provider)
            if definition is not None and definition.local_setup:
                if provider not in configured_local:
                    continue
            elif engaged is not None and provider not in engaged:
                continue
            if status in FAILED_LISTING_STATUSES or (
                status == "static" and provider not in contributed
            ):
                failures[provider] = CATALOGUE_FAILURE_REASON
        return failures

    async def live_catalogue(
        self,
        *,
        ttl_s: float | None = None,
        providers: Collection[str] | None = None,
    ) -> tuple[list[CatalogueEntry], dict[str, str]]:
        """The catalogue with each provider's LIVE listing layered over the registry.

        Returns ``(entries, statuses)`` where ``statuses`` maps provider id to one
        of discovery's status strings, so a UI can say "stale" or "login
        required" instead of implying the catalogue is complete.

        ``ttl_s`` is the hard TTL passed to discovery; the picker passes
        :data:`PICKER_TTL_S`, and ``None`` keeps discovery's default.

        Only providers with a credential are fetched, and "a credential" is the
        same engagement view :meth:`catalogue_failures` reads
        (:meth:`_engaged_providers` — auth rows, the environment, and the
        provider-class rows of the encrypted secret store), so a key saved through
        Settings is used for the fetch rather than leaving the provider to be
        listed anonymously and then reported as failing. An unconnected provider
        still contributes its STATIC models — the question "what would I get if I
        logged in here" is precisely what a user cannot otherwise answer, and it
        was the reason a newly released model was undiscoverable.

        Each provider is isolated: discovery never raises by contract, but a
        credential resolution can (an OAuth refresh against a dead network), and
        one broken provider must not empty the whole list. Provider listings are
        fetched concurrently via :func:`asyncio.gather` so overall latency bounds
        to the single slowest provider rather than the sum of all provider round
        trips.

        ``providers`` narrows the registry to those ids and is how a caller that
        has already decided which accounts it may speak for expresses that. The
        mobile daemon is that caller: it admits only providers with a PERSISTED
        credential, and a listing for anything else would be a network call on
        behalf of an account its user never granted. ``None`` — the default and
        every existing caller — keeps the whole-registry behaviour unchanged,
        including the static rows an unconnected provider contributes so that
        "what would I get if I logged in here" stays answerable in the TUI. An
        empty collection is honoured literally: no provider is fetched and no
        status is reported, which is the correct answer for an owner who has not
        logged in to anything, not a reason to fall back to everything.
        """
        entries: list[CatalogueEntry] = []
        statuses: dict[str, str] = {}
        # THE ENGAGEMENT VIEW, not ``usable_providers`` alone: a store-set key
        # (Settings, `lop credential update`) has to reach the fetch as a
        # credential, or the provider is listed ANONYMOUSLY, fails, and is then
        # named as failing by `catalogue_failures` on every read — with its key on
        # disk. See `_engaged_providers`. Computed HERE, and only when it is read:
        # with an explicit ``providers`` set (the mobile daemon's admission path,
        # itself a GET) the value below is never consulted, so this CALL does not
        # buy an ``open_store()`` and a possible broker spawn for a discarded
        # answer (R3-2). The saving is the CALL's, not the request's — that request
        # opens the same store a line earlier through its own
        # ``persisted_providers()``.
        engaged = self._engaged_providers() if providers is None else None
        # ``_chat_providers()`` filters FIRST, so an explicit ``providers`` set
        # naming a decision-only provider is honoured as "this catalogue request
        # mentions it" and still contributes no rows: the caller is asking for a
        # CHAT catalogue, which is the one thing such a provider can never feed.
        # An empty collection stays literally empty.
        registry = [
            definition
            for definition in _chat_providers()
            if providers is None or definition.id in providers
        ]
        oauth_context: dict[str, dict[str, int]] = {}

        async def _fetch_provider(
            definition: ProviderDefinition,
        ) -> tuple[ProviderDefinition, bool, list[DiscoveredModel], str]:
            # An explicit ``providers`` set is the CALLER's own credential
            # determination and outranks the engaged view for the ids in it.
            # It has to: the view has no legacy ``credentials.env`` rung, so a
            # provider configured with ``lop credential update`` came
            # back unconnected here, listed ANONYMOUSLY, and the phone's picker
            # then showed it empty — with a credential on disk the whole time.
            # Narrowing without this makes the narrowing itself lose rows.
            connected = (
                definition.id in providers
                if providers is not None
                else (engaged is None or definition.id in engaged)
            )
            if providers is None and definition.id == "openai":
                # Reuse the native view already read for this frame; a wrapped
                # store must instead inspect its actual local side, not virtual rows.
                shared = await self.shared_catalogue(
                    definition.id,
                    _local_connected=(
                        connected
                        if getattr(self.auth_store, "local", self.auth_store) is self.auth_store
                        else None
                    ),
                )
                if shared is not None:
                    models, status = shared
                    if status == "ok":
                        oauth_context[definition.id] = {
                            row.id: row.context_window for row in models
                        }
                    return definition, status == "ok", models, status
            api_key: str | None = None
            is_oauth = False
            account_id: str | None = None
            endpoint: str | None = None
            if definition.local_setup:
                from local_operator.providers.local import resolve_base_url

                try:
                    endpoint = resolve_base_url(definition.id)
                except ValueError:
                    return definition, False, [], "static"
                if not endpoint:
                    return definition, False, [], "static"
                active = self.auth_store.active_local_credential(definition.id, endpoint)
                api_key = str(active.data.get("key") or "") if active else None
            elif connected:
                try:
                    api_key, is_oauth, account_id = await self._listing_credential(definition.id)
                except Exception:  # noqa: BLE001 — one provider's auth is not fatal
                    api_key, is_oauth, account_id = None, False, None
            kwargs: dict[str, Any] = {
                "api_key": api_key,
                "is_oauth": is_oauth,
                "account_id": account_id,
            }
            # The metadata seam above already chose (or declined) the shared
            # source using this controller's real native context. Do not let a
            # lower, ambient cache read undo native overrides or phone admission.
            kwargs["allow_shared"] = False
            if ttl_s is not None:
                # The caller's TTL reaches EVERY provider untouched, so
                # ``PICKER_TTL_S`` stays the single statement of picker freshness
                # (``test_the_picker_ttl_is_the_only_ttl_override``). Muse's
                # fresh-on-open is the READER's rule: a shortened TTL makes
                # discovery refetch its authenticated listing instead of reusing
                # a young document (``discovery._available_models``), with the
                # fetch lease, failure backoff and stale-cache fallback
                # unchanged.
                kwargs["ttl_s"] = ttl_s
            if endpoint is not None:
                kwargs["base_url"] = endpoint
            # Off the event loop: discovery is synchronous httpx by design (it is
            # also called from the CLI and the server), and fetching on the loop
            # would freeze a TUI's repaint. Providers run concurrently.
            models, status = await asyncio.to_thread(available_models, definition.id, **kwargs)
            if (
                status == "unauthenticated"
                and connected
                and not definition.local_setup
                and self._stored_grant_dead(definition.id)
            ):
                # The provider HAS a stored sign-in, yet no listing token came
                # out of it because the IdP refused the refresh for good. The
                # rows discovery fell back to are the bundled registry, not
                # this account's catalogue, and a turn on them would fail: they
                # must not be published as connected, and the status must say
                # what fixes it (see REAUTH_REQUIRED_STATUS). Keyed on the
                # persisted tombstone, never on ``unauthenticated`` alone: a
                # transient refresh failure also yields no token, and telling
                # the user to sign in again for a network blip would be wrong.
                connected = False
                status = REAUTH_REQUIRED_STATUS
            if definition.id in {"openai", "meta-muse"}:
                if definition.id == "meta-muse" and is_oauth and api_key and not account_id:
                    import hashlib

                    account_id = "credential:" + hashlib.sha256(api_key.encode()).hexdigest()
                if account_id:
                    self._catalogue_scopes[definition.id] = account_id
                else:
                    self._catalogue_scopes.pop(definition.id, None)
            if definition.id == "openai" and is_oauth:
                # Price enrichment may know the API model, but not this route's
                # limits. Preserve even an unknown OAuth window through it.
                oauth_context[definition.id] = {row.id: row.context_window for row in models}
            if definition.local_setup:
                # Keyless readiness is not evidence a server is running. A
                # stale fallback remains selectable but must not claim a live
                # connection that the refresh just failed to establish.
                connected = status in {"ok", "cached"}
            return definition, connected, models, status

        results = await asyncio.gather(*[_fetch_provider(defn) for defn in registry])
        listed: list[tuple[ProviderDefinition, bool, list[DiscoveredModel]]] = []
        for definition, connected, models, status in results:
            statuses[definition.id] = status
            listed.append((definition, connected, models))

        provider_rows = [(definition, models) for definition, _connected, models in listed]
        refresh_rows = [
            (definition, models)
            for definition, _connected, models, status in results
            if status in PRICE_REFRESH_LISTING_STATUSES
        ]
        refreshed_prices = (
            await asyncio.to_thread(_refresh_price_catalogue_for_rows, refresh_rows)
            if refresh_rows
            else False
        )
        # A successful provider or models.dev refresh can change limits, display
        # names, prices and effort ladders as well as picker membership. Drop
        # derived model-info/ladder memos before publishing the new rows so a
        # long-lived process does not keep quoting yesterday's metadata.
        # Failures leave the previous answer intact.
        if any(result[3] == "ok" for result in results) or refreshed_prices:
            from local_operator.model.configure import invalidate_model_info_cache

            invalidate_model_info_cache()

        # Prices and metadata for rows whose provider listing left holes, from
        # the same keyless chain the status band resolves through (see
        # :func:`_enrich_prices`). After the listings rather than per provider
        # so the two documents are read ONCE for the whole catalogue, and
        # off-loop for the same reason the listings are: the OpenRouter document
        # is ~120 KB of JSON.
        rows_by_provider = await asyncio.to_thread(_enrich_prices, provider_rows)
        for definition, connected, _models in listed:
            for model in rows_by_provider[definition.id]:
                if definition.id in oauth_context:
                    model = dataclasses.replace(
                        model, context_window=oauth_context[definition.id].get(model.id, 0)
                    )
                entries.append(
                    CatalogueEntry(
                        provider=definition.id,
                        model_id=model.id,
                        label=model_label(definition.id, model.id, model.name or "").full,
                        listing_name=model.name or "",
                        context_window=max(0, model.context_window),
                        default_context_window=model.default_context_window,
                        max_context_window=model.max_context_window,
                        max_output_tokens=model.max_tokens,
                        supports_tools=model.supports_tools,
                        supports_images=model.supports_images,
                        supports_audio_input=model.supports_audio_input,
                        reasoning=model.reasoning,
                        reasoning_efforts=model.reasoning_efforts,
                        reasoning_default_effort=model.reasoning_default_effort,
                        family=model.family,
                        release_date=model.release_date,
                        modalities=model.modalities,
                        variants=model.variants,
                        # ``free`` is consumed HERE and goes no further: a
                        # stated zero survives ``_price`` as ``0.0``, which is
                        # already the entry's way of saying free (an unknown is
                        # ``-1.0``). Carrying the flag onto the entry as well
                        # would be a second spelling of one fact, free to drift.
                        input_price=_price(model.input_price, definition, free=model.free),
                        output_price=_price(model.output_price, definition, free=model.free),
                        connected=connected,
                        aggregated=definition.id in AGGREGATOR_PROVIDERS,
                        routed=model.routed,
                        time_of_use=model.time_of_use,
                    )
                )
        return entries, statuses

    def _stored_grant_dead(self, provider: str) -> bool:
        """Whether ``provider``'s stored OAuth sign-in carries a dead-grant tombstone.

        Read through the store's own :meth:`AuthStore.grant_is_dead` so the
        verdict is the persisted one (no refresh attempt, no IdP request), and
        asked DEFENSIVELY: this controller serves stand-in and wrapped stores
        (the mobile daemon's unreadable-store fallback, mesh views) that predate
        the capability, and for them "cannot tell" must mean "not dead" -- the
        pre-existing behaviour -- rather than an exception that empties the
        provider. A logged-out row is already excluded by ``list_credentials``.
        """
        grant_is_dead = getattr(self.auth_store, "grant_is_dead", None)
        if not callable(grant_is_dead):
            return False
        try:
            rows = self.auth_store.list_credentials(credential_provider_id(provider))
            return any(row.credential_type == "oauth" and grant_is_dead(row.id) for row in rows)
        except Exception:  # noqa: BLE001 — an unreadable verdict keeps the old status
            logger.debug("dead-grant check failed for %s", provider, exc_info=True)
            return False

    @staticmethod
    def provider_notices(statuses: Mapping[str, str]) -> dict[str, dict[str, str]]:
        """Provider id -> ``{"status", "name"}`` for the listing states to act on.

        THE ONE machine-readable spelling every surface shares (desktop
        ``/v1/desktop/models``, the phone relay's ``/api/models``, the TUI
        picker footer), built from :meth:`live_catalogue`'s own ``statuses``
        rather than a second plumbing. Only :data:`NOTICE_STATUSES` are
        published, and only the provider id, its display name and the status:
        this map crosses a tunnel to the phone, so nothing about the credential
        (account, email, token, error text) may ride on it.
        """
        notices: dict[str, dict[str, str]] = {}
        for provider, status in sorted(statuses.items()):
            if status not in NOTICE_STATUSES:
                continue
            definition = get_provider_definition(provider)
            name = definition.name if definition is not None else provider
            notices[provider] = {"status": status, "name": name}
        return notices

    async def _listing_credential(self, provider: str) -> tuple[str | None, bool, str | None]:
        # Existing embedded hosts implement the original one-argument store
        # protocol. Keep their calling convention while sharing the identity
        # decision with the authoring HTTP catalogue below.
        return await self.listing_credential(provider)

    def shared_catalogue_provider(self) -> str | None:
        """The provider whose CURRENT approved machine share supplies rows.

        The same receipt question :meth:`initial_catalogue` asks for its row
        source, without that frame's override/account-scope branches — those
        decide WHICH rows it paints, not whether an owner share exists. A
        validated receipt for this config root is the answer, so the desktop
        ``scope=usable`` filter and the authoring catalogue cannot disagree about
        an owner-approved model. Local credentials are deliberately not
        consulted: their ids are already in :meth:`usable_providers`, and a
        local login always outranks the share.
        """
        from local_operator.providers import shared_catalogue

        return "openai" if shared_catalogue.cached(self.config_dir) is not None else None

    async def shared_catalogue(
        self, provider: str, *, fresh: bool = False, _local_connected: bool | None = None
    ) -> tuple[list[DiscoveredModel], str] | None:
        """Metadata-only alternative, distinct from the bearer-shaped seam.

        No factory/write store is replaced. Explicit phone allowlists do not call
        this fallback; ordinary desktop/TUI reads use it only with no native auth.
        """
        if provider != "openai":
            return None
        from local_operator.network.types import MeshRefusal
        from local_operator.providers import shared_catalogue

        if _local_connected is True:
            return None
        local = getattr(self.auth_store, "local", self.auth_store)
        overrides = getattr(local, "override_keys", None)
        # Explicit in-memory CLI/config keys are not persisted inventory rows.
        # Their precedence cannot be inferred from a machine share or DB alone.
        if callable(overrides) and overrides(provider):
            return None
        if _local_connected is None:
            # Mesh-aware stores expose their actual local side explicitly. A
            # synthetic borrower row is not a local native catalogue credential.
            local = getattr(self.auth_store, "local", self.auth_store)
            local_controller = (
                self if local is self.auth_store else ProviderController(local, self.config_dir)
            )
            try:
                engaged = local_controller._engaged_providers()
            except Exception:  # noqa: BLE001 - cannot prove "not local"
                # This is a PRECEDENCE pre-check, not the authority itself: it
                # asks whether a local credential already owns the provider so
                # a machine share never outranks it. A store that cannot
                # enumerate (a stand-in controller, a damaged store) leaves the
                # answer unknown, and unknown must read exactly like "locally
                # engaged": leave the share unconsulted rather than raise out
                # of a listing route. `usable_providers` keeps its narrow
                # contract of raising on genuine programming errors.
                return None
            if engaged is None or provider in engaged:
                return None
        try:
            if shared_catalogue.source(self.config_dir, strict=True) is None:
                return None
            document = await asyncio.to_thread(
                shared_catalogue.refresh, self.config_dir, fresh=fresh
            )
        except MeshRefusal as error:
            return [], (
                "unsupported" if error.code == "catalogue_unsupported" else "owner_unavailable"
            )
        except (OSError, ValueError, RuntimeError):
            return [], "owner_unavailable"
        if document is None:
            return [], "owner_unavailable"
        return shared_catalogue.rows(document), "ok"

    async def listing_credential(
        self, provider: str, *, read_only: bool = False
    ) -> tuple[str | None, bool, str | None]:
        """``(secret, is_oauth, account_id)`` for a model listing call.

        Authoring catalogues pass ``read_only=True``: inspecting available
        models must not move session stickiness or block a credential beside
        a running turn. It still uses the serving cascade and native account
        identity, never an API key guessed from an OAuth bearer. The default
        preserves existing embedded store implementations and picker calls.

        The account id is part of OpenAI's ChatGPT authorization boundary; the
        current Codex catalogue rejects a subscription token without it. Other
        providers ignore the value, while ``is_oauth`` still selects Anthropic's
        bearer header instead of its API-key header.

        The lookup follows ``store_credentials_as``, because the credential a
        login flavour needs is not stored under its own id. ``openai-device``
        and ``xai-oauth`` are login flavours of ``openai`` and ``xai`` -- the
        registry says so, and ``discovery._static_rows`` already follows it for
        the bundled rows -- and the login writes ONE row, under the aliased
        name. Asking ``AuthStore`` for the literal id (its ``WHERE provider = ?``
        is exact) therefore found nothing, so the flavour listed anonymously:
        for ``openai-device`` that meant no OAuth, no account scope, no
        account-scoped catalogue, and the picker offering that logged-in
        ChatGPT account the bundled ``gpt-4o``/``o3`` rows under a second
        prefix -- the very ids this listing exists to stop presenting as
        current.
        """
        credential_id = credential_provider_id(provider)
        if credential_id == "google-ai-ultra":
            # The five-model plan catalogue is public/static; this read must
            # not apply, renew or even disclose a selected account's grant.
            return None, False, None
        # Do not introduce a new keyword on old hosts unless the caller needs
        # the read-only contract; the real AuthStore supports both shapes.
        kwargs = {"read_only": True} if read_only else {}
        # Inference account selection excludes exhausted/blocked credentials;
        # listing their catalogue is a different authorization question. Keep a
        # compatibility fallback for embedded stores that predate this seam.
        catalogue_access = getattr(self.auth_store, "get_catalogue_access", None)
        access = (
            await catalogue_access(credential_id)
            if catalogue_access is not None
            else await self.auth_store.get_oauth_access(credential_id, **kwargs)
        )
        if access is not None and access.kind == "oauth" and access.access_token:
            if credential_id == "google-vertex":
                # Vertex AI's publisher listing requires a GCP quota project in
                # ``x-goog-user-project``; ``access.account_id`` holds the user's
                # email, not the project id, so resolve ``project_id`` into the
                # 3rd slot (not used for OpenAI/Muse account scoping on Vertex).
                raw_project = (
                    access.raw.get("project_id") if isinstance(access.raw, Mapping) else None
                )
                project_id = (
                    (str(raw_project).strip() if raw_project else "")
                    or (access.org_id or "").strip()
                    or (os.environ.get("GOOGLE_CLOUD_PROJECT") or "").strip()
                    or (os.environ.get("VERTEX_PROJECT") or "").strip()
                    or None
                )
                return access.access_token, True, project_id
            return (
                access.access_token,
                True,
                access.account_id
                or access.org_id
                or (access.email if credential_id == "meta-muse" else None),
            )
        if access is not None and access.access_token:
            return access.access_token, False, None
        try:
            stored = await self.auth_store.get_api_key(credential_id, **kwargs)
        except Exception:  # noqa: BLE001 — a refresh failure just means no listing
            stored = None
        # The environment is the last tier of the same cascade the stream uses, so
        # a key set there has to reach the listing too: otherwise the provider a
        # session is ACTUALLY RUNNING ON is the one whose catalogue stays empty.
        return stored or resolve_env_key(credential_id), False, None

    async def _fetch_one(
        self,
        client: httpx.AsyncClient,
        provider: str,
        *,
        access: OAuthAccess | None,
        extra_creds: dict[str, Any] | None = None,
    ) -> UsageReport | None:
        """One report for one account.

        ``access`` is supplied by the caller rather than resolved here: which
        account this report is FOR is the caller's decision now that there can
        be several (see :meth:`_fetch_provider`). ``None`` means "no OAuth
        account" and selects the API-key route.
        """
        if not usage_supported(provider):
            return None
        access_token: str | None = None
        api_key: str | None = None
        account_id: str | None = None
        if access is not None and access.kind == "oauth":
            access_token = access.access_token
            account_id = access.account_id
        elif access is not None and access.access_token:
            api_key = access.access_token
        if access_token is None and api_key is None:
            # Only when no OAuth account was handed in: with one, falling back
            # to the cascade's key would silently report a DIFFERENT account's
            # numbers under this account's identity.
            try:
                # Persisted-only mode: stored API-key rows only, because
                # get_api_key walks the full cascade including the process
                # environment. The factory always builds a concrete AuthStore;
                # the facade's structural store protocol lacks this accessor.
                api_key = (
                    await cast("AuthStore", self.auth_store).get_persisted_api_key(
                        provider, kinds={"api_key"}
                    )
                    if self._persisted_usage_only
                    else await self.auth_store.get_api_key(provider)
                )
            except Exception:  # noqa: BLE001 — a refresh failure is not fatal here
                api_key = None
        if not access_token and not api_key and not extra_creds:
            # A console credential is neither an access token nor an API key,
            # and is the only thing that can answer for an account whose OAuth
            # grant is dead.
            return None
        # BOTH are handed over, and the dispatcher picks the route each can reach.
        # Passing only one was how the API-key half of a dual-route provider became
        # unreachable: an OAuth token for Kimi went to the coding-plan endpoint, but
        # an API key went nowhere at all because this function had already decided
        # the request was an OAuth one.
        # Only a store that can renew the exact rejected row may opt in. A
        # generic provider refresh could silently switch to another account.
        recovery: dict[str, Any] = {}
        if access_token and access is not None and self._storage_id(provider) == "openai":
            renew = getattr(self.auth_store, "renew_rejected_openai_access", None)
            if callable(renew):
                recovery["renew_openai"] = lambda: renew(access)
        # Pass the served row's opaque ledger ref for stored keys and
        # metered-only OAuth (e.g. Vertex). A subscription OAuth ref must
        # never be used to augment its report with API-key spend. Forward
        # ONLY a non-empty ref: an unconditional ``account_ref=None`` kwarg
        # breaks callers pinning the pre-PR ``fetch_usage`` keyword contract
        # (here surfacing as a swallowed TypeError and an empty report), while
        # ``fetch_usage``'s default plus its secret/account_id scope lookup
        # already resolve the per-key ref on the None-ref route.
        resolved_ref = (
            getattr(access, "account_ref", None)
            if access is not None and (
                getattr(access, "kind", None) != "oauth" or metered_only_usage(provider)
            )
            else None
        )
        if isinstance(resolved_ref, str) and resolved_ref:
            recovery["account_ref"] = resolved_ref
        report = await fetch_usage(
            client,
            provider,
            api_key=api_key,
            access_token=access_token,
            account_id=account_id,
            # The raw row lets split-token providers (QwenCloud Token Plan:
            # sk-sp inference key vs. OAuth usage token) spend the right one,
            # where access_token is already the wire-mapped key.
            oauth_creds=access.raw if access is not None and access.kind == "oauth" else None,
            # A credential from outside the provider registry -- the QwenCloud
            # console session cookie. Kept out of `oauth_creds` because that is
            # the raw OAuth row, already read for its `access` field.
            extra_creds=extra_creds,
            **recovery,
        )
        if report is not None and not report.identity and access is not None:
            # Whose account this is. The field existed and no fetcher ever set it, so
            # the TUI's annotation for it was unreachable — and it matters most
            # exactly where usage does: an operator with two accounts on one provider
            # needs to know which one the numbers describe.
            report.identity = getattr(access, "email", None) or access.account_id
        return report


def _invalidate_cached_listing(storage_id: str) -> None:
    """Best-effort listing drop after a credential change; never raises.

    An exception here would fail a login that actually succeeded, which is far
    worse than a stale list that the picker's TTL clears within the quarter
    hour anyway. The in-process resolver memo is dropped too: a status-band
    resolution that degraded BEFORE the credential arrived (no key →
    registry-only limits/price) is memoised per TTL bucket and would otherwise
    stay pinned for the rest of the bucket in a long-lived TUI. Same pairing
    the server's credential route performs for exactly this event.
    """
    try:
        invalidate_listing(storage_id)
    except Exception:  # noqa: BLE001 - never fail a successful login over a cache
        logger.debug("listing invalidation failed for %s", storage_id, exc_info=True)
    try:
        from local_operator.model.configure import invalidate_model_info_cache

        invalidate_model_info_cache()
    except Exception:  # noqa: BLE001 - same rule as the listing drop above
        logger.debug("model-info invalidation failed for %s", storage_id, exc_info=True)


def _has_human_name(row: DiscoveredModel) -> bool:
    """Whether ``row.name`` is a real human display name rather than blank,
    ``"unknown"``, or a raw echo of ``row.id``."""
    return not is_missing_or_echo_name(row.name, row.id)


def _refresh_price_catalogue_for_rows(
    listed: list[tuple[ProviderDefinition, list[DiscoveredModel]]],
    *,
    cache_dir: Any = None,
    ttl_s: float = DEFAULT_TTL_S,
) -> bool:
    """Refresh ``models-dev.listing.json`` when live rows lack metadata it carries.

    Returns ``True`` when a fresh fetch landed so callers can invalidate
    derived in-process memos (``_paint_memo``, ``_catalogue_effort_memo``).
    """
    from local_operator.model import prices

    missing: list[tuple[str, str]] = []
    for definition, rows in listed:
        if definition.local_setup or definition.id in AGGREGATOR_PROVIDERS:
            continue
        canonical = credential_provider_id(definition.id)
        if canonical not in prices._PRICE_CATALOGUE_KEYS:
            continue
        for row in rows:
            needs_price = not (row.input_price > 0 or row.output_price > 0 or row.free)
            needs_window = not row.context_window
            needs_name = not _has_human_name(row)
            needs_effort = (
                canonical in prices.CATALOGUE_EFFORT_PROVIDERS and row.reasoning_efforts is None
            )
            if needs_price or needs_window or needs_name or needs_effort:
                missing.append((canonical, row.id))
    if not missing:
        return False
    _providers, fetched = prices.refresh_models_dev_providers(
        missing, ttl_s=ttl_s, cache_dir=cache_dir
    )
    return fetched


def _enrich_prices(
    listed: list[tuple[ProviderDefinition, list[DiscoveredModel]]],
    *,
    cache_dir: Any = None,
) -> dict[str, list[DiscoveredModel]]:
    """Each provider's rows with price/limit/name/effort HOLES filled from disk.

    WHY: the picker used to price a row from ``merge_models(registry, listing)``
    alone, while the status band priced the same model through the resolver's
    models.dev/OpenRouter leg. A direct-provider model the shipped registry did
    not carry therefore showed a blank price in the picker (``_price``'s unknown
    sentinel) and ``$10/50`` in the band the moment it was selected — the
    operator's ``claude-fable-5-1`` screenshot. Both surfaces now go through
    ``prices.price_row`` so they cannot drift again.

    CONSTRAINTS. (1) Disk only, one read per document: the models.dev projection
    is ~141 KB and the OpenRouter document ~120 KB; parsing either per row would
    turn 400 OpenRouter rows into seconds, and ``resolve_model_info`` per row is
    a three-leg memoised resolution that may fetch. The OpenRouter rows come
    straight from the ``openrouter`` provider's own listing when present in
    ``listed``, or from disk-cached ``cached_available_models("openrouter")``
    when OpenRouter was not in ``listed`` (zero HTTP). (2) A price the
    provider's own listing stated (including ``free=True``) is authoritative and
    never overridden, while still filling missing limits, human display names,
    audio modality, and (for ``CATALOGUE_EFFORT_PROVIDERS`` from models.dev
    only) effort ladders. (3) Aggregator rows are never enriched — their listing
    IS the priced source — and a provider the chain does not map (``ollama``,
    ``radient``) is left as is, so a keyless provider's genuine ``free`` stays
    free (``_price``).
    """
    from local_operator.model.prices import (
        CATALOGUE_EFFORT_PROVIDERS,
        catalogue_effort_ladder,
        models_dev_providers,
        price_row,
    )

    models_dev = models_dev_providers(cache_dir=cache_dir)
    openrouter_in_listed = any(definition.id == "openrouter" for definition, _rows in listed)
    openrouter: list[DiscoveredModel] = next(
        (rows for definition, rows in listed if definition.id == "openrouter"), []
    )
    if not openrouter and not openrouter_in_listed:
        or_rows, or_status = cached_available_models(
            "openrouter", cache_dir=cache_dir, allow_shared=False
        )
        if or_status == "cached" and or_rows:
            openrouter = or_rows
    result: dict[str, list[DiscoveredModel]] = {}
    for definition, rows in listed:
        if (
            definition.local_setup
            or definition.id in AGGREGATOR_PROVIDERS
            or (models_dev is None and not openrouter)
        ):
            result[definition.id] = rows
            continue
        # The chain is keyed on the canonical provider, the same translation the
        # resolver applies: ``openai-device`` prices as ``openai``.
        canonical = credential_provider_id(definition.id)
        enriched: list[DiscoveredModel] = []
        for row in rows:
            already_priced = row.input_price > 0 or row.output_price > 0 or row.free
            needs_name = not _has_human_name(row)
            needs_window = not row.context_window
            needs_max_tokens = not row.max_tokens
            needs_audio = row.supports_audio_input is None
            needs_effort = canonical in CATALOGUE_EFFORT_PROVIDERS and row.reasoning_efforts is None
            if already_priced and not (
                needs_name or needs_window or needs_max_tokens or needs_audio or needs_effort
            ):
                enriched.append(row)
                continue
            found = price_row(canonical, row.id, models_dev=models_dev, openrouter=openrouter)
            # Effort ladders come strictly from models.dev for
            # CATALOGUE_EFFORT_PROVIDERS — never borrowed from OpenRouter rows.
            effort_ladder = (
                catalogue_effort_ladder(canonical, row.id, models_dev=models_dev)
                if needs_effort
                else None
            )
            if found is None and not effort_ladder:
                enriched.append(row)
                continue
            updates: dict[str, Any] = {}
            if found is not None:
                if not already_priced:
                    if found.free:
                        # A stated zero fills the money hole without inventing
                        # positive prices, while still letting metadata below
                        # (name, limits, audio, effort) merge cleanly.
                        updates["free"] = True
                    elif found.input_price > 0 or found.output_price > 0:
                        updates["input_price"] = found.input_price
                        updates["output_price"] = found.output_price
                        updates["cache_read_price"] = row.cache_read_price or found.cache_read_price
                        updates["cache_write_price"] = (
                            row.cache_write_price or found.cache_write_price
                        )
                        updates["long_context_threshold"] = (
                            row.long_context_threshold or found.long_context_threshold
                        )
                        updates["long_context_input_price"] = (
                            row.long_context_input_price or found.long_context_input_price
                        )
                        updates["long_context_output_price"] = (
                            row.long_context_output_price or found.long_context_output_price
                        )
                        updates["long_context_cache_read_price"] = (
                            row.long_context_cache_read_price or found.long_context_cache_read_price
                        )
                        updates["long_context_cache_write_price"] = (
                            row.long_context_cache_write_price
                            or found.long_context_cache_write_price
                        )
                        updates["supports_prompt_cache"] = (
                            row.supports_prompt_cache or found.supports_prompt_cache
                        )
                # Fill display name when the provider's listing left it blank,
                # "Unknown", or echoing the bare model id (e.g. Vertex AI's
                # ``publisherModels``).
                if needs_name and found.name:
                    updates["name"] = found.name
                # Limits only where the listing gave none: the provider's own
                # window is the right number for its endpoint.
                if needs_window and found.context_window > 0:
                    updates["context_window"] = found.context_window
                if needs_max_tokens and found.max_tokens > 0:
                    updates["max_tokens"] = found.max_tokens
                if needs_audio and found.supports_audio_input is not None:
                    updates["supports_audio_input"] = found.supports_audio_input
            if effort_ladder:
                updates["reasoning_efforts"] = effort_ladder
            enriched.append(dataclasses.replace(row, **updates) if updates else row)
        result[definition.id] = enriched
    return result


def _price_listing_only_rows(
    listed: list[tuple[ProviderDefinition, list[DiscoveredModel]]],
    *,
    cache_dir: Any = None,
) -> dict[tuple[str, str], DiscoveredModel]:
    """The keyless price chain, applied ONLY to rows a cached listing contributed.

    WHY ONLY THOSE. A first frame painted from the cache carries whatever money
    the provider's own listing stated, and for a model the shipped registry has
    never heard of that is nothing -- so the row paints ``-1.0/-1.0``, the
    picker's blank cell, where the live path paints the real rate. On the
    composer's inline ``/model `` list that blank is PERMANENT, because that
    surface never goes live, so nothing would ever fill it (agent review round 2,
    R2-3). The chain that fills it is the one ``live_catalogue`` already runs
    (:func:`_enrich_prices`): disk only, no request, one document read for the
    whole frame -- 0.9-1.0 ms here for the whole helper against a 138 KiB
    models.dev projection, 0.9-2.1 ms for the document read inside it (measured
    2026-09-24 on the fleet host: isolated cache, 25-call median after a
    warm-up; the range is three runs and the magnitude is rig-dependent). It is
    not entered at all when nothing needs it, so a cold cache costs this frame
    exactly what it cost before.

    WHY NOT EVERY ROW, which would be the smaller change: the SHIPPED rows are
    the frame's contract with the registry. With nothing cached, frame one is
    ``static_catalogue()`` field for field, and the live pass is what upgrades
    it; pricing rows the registry already describes here would silently break
    that equality -- including for shipped rows whose price the registry does not
    know, which today paint blank on frame one and on the live frame alike.
    Returns a ``(provider id, model id)`` keyed map, so the caller splices by
    identity and needs to know nothing about the chain's own ranking.
    """
    wanted: list[tuple[ProviderDefinition, list[DiscoveredModel]]] = []
    for definition, models in listed:
        shipped = static_models(credential_provider_id(definition.id))
        only = [row for row in models if row.id not in shipped]
        if only:
            wanted.append((definition, only))
    if not wanted:
        return {}
    return {
        (provider_id, row.id): row
        for provider_id, rows in _enrich_prices(wanted, cache_dir=cache_dir).items()
        for row in rows
    }


def _price(value: float | None, definition: ProviderDefinition, *, free: bool = False) -> float:
    """A per-million price, with UNKNOWN kept distinct from FREE.

    Discovery and the static registry both use ``0`` for "no price known", and the
    picker renders a genuine pair of zeroes as ``free`` — so passing an unknown
    through as zero advertises a paid model as costing nothing. Anthropic makes
    this immediate rather than theoretical: its listing carries no pricing at all,
    so every model it discovers that we did not already ship would read ``free``.

    ``-1`` is the unknown sentinel the picker blanks. Zero — and therefore the
    word ``free`` — survives in exactly two cases:

    * ``allows_missing_api_key``: a local Ollama really is free per token, and
      blanking that would hide the one thing that makes it interesting.
    * ``free``: a SOURCE stated the zero. That is a quoted price, not a silence,
      and repeating a quoted zero fabricates nothing. This is what makes the
      picker's ``free`` label reachable for the 18 ``:free`` OpenRouter routes,
      every one of which the listing prices at an explicit ``0``; before it, a
      stated zero collapsed into the unknown sentinel here and rendered as the
      same blank cell as a model nobody had priced.

    ``free`` is never derived from ``value`` — it arrives from the parser that
    read the wire (:attr:`DiscoveredModel.free`) — which is what keeps two rows
    that both reach here as ``0.0`` apart: a plan-billed row whose real cost is
    unknowable stays blank, because the plan catalogues do not set it (see
    ``prices._PLAN_BILLED_KEYS``), and so does a row nobody quoted at all.

    NOT the same ``-1.0`` as ``model.prices._STATED_ZERO``, which means the
    opposite — "models.dev stated this price and it is zero". That marker is
    module-private to ``prices`` and stripped back to ``0.0`` before any row
    reaches here, so the two never meet; they would collide silently if either
    one's reach were widened, hence the note on both.
    """
    if value is not None and value > 0:
        return float(value)
    return (
        0.0 if (free or (definition.local_setup and definition.id != "openai-compatible")) else -1.0
    )
