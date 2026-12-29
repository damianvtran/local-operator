"""Protected desktop reads from runtime, provider and analytics authorities."""

from __future__ import annotations

import asyncio
import contextlib
import dataclasses
import hashlib
import json
import os
import pathlib
import sqlite3
import threading
import time
from collections import OrderedDict
from collections.abc import Mapping
from typing import TYPE_CHECKING, Annotated, Any, Literal

from fastapi import APIRouter, Depends, HTTPException, Path, Query, Request
from pydantic import BaseModel, ConfigDict, Field, StrictBool, model_validator

from local_operator.i18n.keys import wire_errors_desktop as _wd
from local_operator.providers.usage import (
    PASSIVE_USAGE_PROVIDERS,
    RESET_CONSUME_OUTCOMES,
    passive_usage_note,
    usage_report_state,
)
from local_operator.server.desktop import require_desktop
from local_operator.server.models.schemas import CRUDResponse
from local_operator.server.routes.auth import get_desktop_auth
from local_operator.server.routes.desktop_sessions import (
    Input,
    RequestID,
    _refuse_remote_write,
    errors,
    host,
    receipts,
    reply,
)
from local_operator.server.utils.desktop_auth import DesktopAuth
from local_operator.server.utils.desktop_commands import command_catalogue
from local_operator.server.utils.desktop_sessions import facade_of
from local_operator.server.utils.executors import get_executors, run_interactive
from local_operator.server.utils.lazy_import import import_off_loop
from local_operator.slash_commands import slash_command_for
from local_operator.stat_cache import StatFileCache, StatSig, clone_json, stat_sig

if TYPE_CHECKING:
    from local_operator.providers.controller import CatalogueEntry

router = APIRouter(tags=["Desktop catalogues"], dependencies=[Depends(require_desktop)])

# Stat-validated caches for read-only catalogue disk inputs (config.yml,
# provider discovery caches, and models.dev pricing). Never create files on
# read, and always validate ``(st_dev, st_ino, st_size, st_mtime_ns)`` before
# reusing parsed data.
_CONFIG_VALUES_CACHE: StatFileCache[dict[str, Any]] = StatFileCache(maxsize=16)
_CATALOGUE_SNAPSHOT_LOCK = threading.RLock()
_CATALOGUE_SNAPSHOT_MAX = 16
_CATALOGUE_SNAPSHOTS: OrderedDict[Any, tuple[tuple[Any, ...], bool]] = OrderedDict()
# Single-flight guard for background ``metered_spend_hourly`` rollup warmup
# triggered by ``GET /v1/desktop/usage?live=true``, keyed by resolved DB path.
_ANALYTICS_SWEEP_LOCK = threading.Lock()
_ANALYTICS_SWEEP_IN_FLIGHT: set[str] = set()


@dataclasses.dataclass(frozen=True)
class _AuthCatalogueState:
    """Event-loop snapshot of AuthStore state needed to build a catalogue off-loop.

    D18 invariant: ``AuthStore`` holds a SQLite connection owned by the
    event-loop thread. Reading ``usable_providers()`` and OAuth account scopes
    here (~0.02 ms) keeps all AuthStore SQLite access strictly on the event loop
    while letting the heavy disk/JSON/pricing catalogue assembly execute safely
    on ``executors.interactive``.
    """

    usable: set[str] | None
    standard: bool
    config_dir: pathlib.Path | None
    account_scopes: dict[str, str | None] = dataclasses.field(default_factory=dict)
    api_key_overrides: frozenset[str] = frozenset()


def _load_config_values_yaml(path: pathlib.Path) -> dict[str, Any] | None:
    """Parse ``config.yml``'s ``values`` mapping without creating files."""
    import yaml

    try:
        raw = path.read_text(encoding="utf-8")
        data = yaml.safe_load(raw)
    except (OSError, yaml.YAMLError):
        return None
    if not isinstance(data, dict):
        return {}
    values = data.get("values")
    return values if isinstance(values, dict) else {}


def _read_cached_config_values(cfg_dir: pathlib.Path) -> dict[str, Any]:
    """Stat-cached read of ``<cfg_dir>/config.yml`` values (creates nothing)."""
    cached = _CONFIG_VALUES_CACHE.get_or_load(
        cfg_dir / "config.yml",
        _load_config_values_yaml,
        copy_fn=clone_json,
    )
    return cached if cached is not None else {}


def _file_stat_sig(path: pathlib.Path) -> StatSig | None:
    try:
        return stat_sig(os.stat(path))
    except OSError:
        return None


def _listing_cache_fingerprint(cache_dir: pathlib.Path) -> tuple[tuple[str, StatSig], ...]:
    """Stat signature of every ``*.listing.json`` (incl. ``models-dev.listing.json``)."""
    entries: list[tuple[str, StatSig]] = []
    try:
        with os.scandir(cache_dir) as it:
            for entry in it:
                name = entry.name
                if not name.endswith(".listing.json"):
                    continue
                try:
                    entries.append((name, stat_sig(entry.stat(follow_symlinks=True))))
                except OSError:
                    continue
    except OSError:
        return ()
    entries.sort(key=lambda item: item[0])
    return tuple(entries)


def _read_auth_catalogue_state(controller: Any) -> _AuthCatalogueState:
    """Read AuthStore facts on the event loop before offloading catalogue I/O."""
    from local_operator.providers.controller import ProviderController, _chat_providers

    usable = controller.usable_providers()
    is_standard = (
        isinstance(controller, ProviderController)
        and type(controller).initial_catalogue is ProviderController.initial_catalogue
    )
    if not is_standard:
        return _AuthCatalogueState(
            usable=usable,
            standard=False,
            config_dir=getattr(controller, "config_dir", None),
        )

    override_keys = getattr(controller.auth_store, "override_keys", None)
    api_key_overrides: set[str] = set()
    account_scopes: dict[str, str | None] = {}
    for definition in _chat_providers():
        has_override = bool(override_keys is not None and override_keys(definition.id))
        if has_override:
            api_key_overrides.add(definition.id)
            controller._catalogue_scopes.pop(definition.id, None)
            continue
        if definition.id in {"openai", "meta-muse"}:
            account_scope = controller._catalogue_scopes.get(definition.id)
            try:
                credential_rows = controller.auth_store.list_credentials(definition.id)
            except sqlite3.ProgrammingError:
                raise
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
                account_scope = None
            account_scopes[definition.id] = account_scope

    return _AuthCatalogueState(
        usable=usable,
        standard=True,
        config_dir=controller.config_dir,
        account_scopes=account_scopes,
        api_key_overrides=frozenset(api_key_overrides),
    )


def _rank_catalogue_entries(entries: list[Any]) -> list[Any]:
    """Catalogue entries in the picker's empty-query order, membership unchanged.

    ``GET /v1/desktop/models`` used to emit provider-grouped registry order
    (``_chat_providers`` lists OpenRouter before Radient), so a desktop client
    filtering this list saw ``openrouter/openrouter/auto`` ahead of
    ``radient/auto`` — two very different routers, one keystroke apart. The
    TUI/phone pickers already lead with Radient Auto via
    :func:`local_operator.model.ranking.rank_rows`; this route now emits that
    same empty-query order (connected tier, direct over aggregated,
    preferred-router rung, provider, version) so ANY client filtering the
    list inherits it.

    REUSE, NOT REIMPLEMENT — but only the ORDER comes from ``rank_rows``.
    ``providers.catalogue.picker_rows`` is deliberately NOT called: it also
    applies the access filter and rewrites OpenAI context windows, either of
    which would change this route's ``scope=all`` membership/numbers. Entries
    are converted to ``ModelRow`` carrying only the ranking-relevant fields
    (``connected``/``aggregated``/provider/id/label/listing_name — the rest
    default, mirroring ``_version_key``'s inputs), ``rank_rows(rows, "")``
    supplies the order, and entries are mapped back by ``(provider, model_id)``
    with a per-selector queue so a duplicated selector keeps every copy.

    MEMBERSHIP INVARIANT: the result holds exactly the input entries.
    Ranking runs after the ``split_by_access`` filter on the live path and
    before it on the initial path (inside ``_assemble_initial_catalogue_offloop``).
    The two agree because ``rank_rows("")`` sort keys are per-row: filtering a
    ranked list preserves relative order, so ``scope=all`` and
    ``scope=usable`` can never disagree on relative order.
    ``rank_rows`` drops decision/speech/media-only providers, but every
    builder feeding this route already excludes them
    (``_chat_providers``); if a future row somehow mapped to a dropped
    provider it is re-appended in input order below rather than silently
    lost — the route's membership is this function's contract, not the
    ranker's.
    """
    if len(entries) < 2:
        return list(entries)
    from collections import deque

    from local_operator.model.ranking import ModelRow, rank_rows

    ranked = rank_rows(
        [
            ModelRow(
                provider=entry.provider,
                model_id=entry.model_id,
                label=entry.label,
                listing_name=entry.listing_name,
                connected=entry.connected,
                aggregated=entry.aggregated,
            )
            for entry in entries
        ],
        "",
    )
    queues: dict[tuple[str, str], Any] = {}
    for entry in entries:
        queues.setdefault((entry.provider, entry.model_id), deque()).append(entry)
    ordered: list[Any] = []
    for row in ranked:
        key = (row.provider, row.model_id)
        queue = queues.get(key)
        if queue:
            ordered.append(queue.popleft())
        # A ranked row with no queued entry cannot happen (the map is built
        # from ``entries`` itself); guard anyway so a future ranker change
        # degrades to input order instead of raising on the picker path.
    if len(ordered) != len(entries):
        # ``rank_rows`` dropped a row this route serves (a provider the
        # builders let through but the ranker refuses). Preserve membership:
        # append whatever remains queued, in input order, after the ranked
        # prefix. This branch is the fail-safe the docstring promises.
        remaining = {id(entry) for queue in queues.values() for entry in queue}
        ordered.extend(entry for entry in entries if id(entry) in remaining)
    return ordered


def _assemble_initial_catalogue_offloop(
    auth_state: _AuthCatalogueState,
) -> tuple[list[Any], set[str] | None]:
    """Assemble first-frame ``CatalogueEntry`` rows off the event loop.

    Uses stat-validated caching over ``config.yml`` and ``cache/*.listing.json``
    (including ``models-dev.listing.json``) so repeated picker opens skip
    re-parsing unchanged JSON documents while still applying the fresh
    event-loop ``usable`` flags on every call.
    """
    from local_operator.model.catalogue import default_cache_dir
    from local_operator.model.discovery import DiscoveredModel, cached_available_models
    from local_operator.model.naming import model_label
    from local_operator.model.registry import static_models
    from local_operator.paths import config_dir as default_config_dir
    from local_operator.providers.controller import (
        AGGREGATOR_PROVIDERS,
        CatalogueEntry,
        _chat_providers,
        _price,
        _price_listing_only_rows,
    )
    from local_operator.providers.registry import (
        ProviderDefinition,
        credential_provider_id,
    )

    cache_dir = default_cache_dir()
    cfg_dir = auth_state.config_dir if auth_state.config_dir is not None else default_config_dir()
    has_network = (cfg_dir / "network").exists()
    config_sig = _file_stat_sig(cfg_dir / "config.yml")
    listing_sigs = _listing_cache_fingerprint(cache_dir)
    snap_key = (
        os.fspath(cache_dir),
        os.fspath(cfg_dir),
        config_sig,
        listing_sigs,
        tuple(sorted(auth_state.account_scopes.items())),
        tuple(sorted(auth_state.api_key_overrides)),
    )

    base_entries: tuple[CatalogueEntry, ...] | None = None
    shared_openai = False
    if not has_network:
        with _CATALOGUE_SNAPSHOT_LOCK:
            cached = _CATALOGUE_SNAPSHOTS.get(snap_key)
            if cached is not None:
                _CATALOGUE_SNAPSHOTS.move_to_end(snap_key)
                base_entries, shared_openai = cached

    if base_entries is None:
        shared_receipt: dict[str, Any] | None = None
        if has_network:
            from local_operator.providers import shared_catalogue

            shared_receipt = shared_catalogue.cached(auth_state.config_dir)
            shared_openai = shared_receipt is not None

        values: Mapping[str, Any] | None = None
        listed: list[tuple[ProviderDefinition, list[DiscoveredModel]]] = []
        for definition in _chat_providers():
            if definition.local_setup and values is None:
                values = _read_cached_config_values(cfg_dir)
            has_api_key_override = definition.id in auth_state.api_key_overrides
            account_scope = auth_state.account_scopes.get(definition.id)
            models_list, _status = cached_available_models(
                definition.id,
                cache_dir=cache_dir,
                values=values,
                config_dir=auth_state.config_dir,
                allow_shared=not has_api_key_override,
                **({"account_id": account_scope} if account_scope is not None else {}),
            )
            if (
                definition.id == "openai"
                and not has_api_key_override
                and account_scope is None
                and has_network
            ):
                from local_operator.providers import shared_catalogue

                if shared_receipt is not None:
                    models_list = shared_catalogue.rows(shared_receipt)
                elif shared_catalogue.approved(auth_state.config_dir):
                    models_list = []
            listed.append((definition, models_list))

        priced = _price_listing_only_rows(listed, cache_dir=cache_dir)
        built: list[CatalogueEntry] = []
        for definition, models_list in listed:
            shipped = static_models(credential_provider_id(definition.id))
            for model in models_list:
                priced_model = priced.get((definition.id, model.id))
                if priced_model is not None:
                    model = priced_model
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
                built.append(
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
                        connected=False,
                        aggregated=definition.id in AGGREGATOR_PROVIDERS,
                        routed=model.routed,
                        time_of_use=model.time_of_use,
                        **details,
                    )
                )
        base_entries = tuple(built)
        if not has_network:
            with _CATALOGUE_SNAPSHOT_LOCK:
                _CATALOGUE_SNAPSHOTS[snap_key] = (base_entries, shared_openai)
                _CATALOGUE_SNAPSHOTS.move_to_end(snap_key)
                while len(_CATALOGUE_SNAPSHOTS) > _CATALOGUE_SNAPSHOT_MAX:
                    _CATALOGUE_SNAPSHOTS.popitem(last=False)

    effective_usable = (
        (auth_state.usable | {"openai"})
        if (shared_openai and auth_state.usable is not None)
        else auth_state.usable
    )
    entries = [
        dataclasses.replace(
            row, connected=(effective_usable is None or row.provider in effective_usable)
        )
        for row in base_entries
    ]
    # Rank AFTER the effective-connected flags above are stamped: the
    # connected tier is the first rung, so ranking the cached `connected=False`
    # base rows would misorder every provider the user can actually run.
    # Callers that then apply ``split_by_access`` (scope=usable) filter this
    # order without reshuffling it. The command-entities caller shares this
    # "catalogue entries" contract, so it inherits the same order.
    return _rank_catalogue_entries(entries), effective_usable


def _read_live_auth_snapshot(
    controller: Any,
) -> tuple[set[str] | None, set[str] | None, set[str] | None]:
    """Read AuthStore facts on the event loop for ``live=True`` failure analysis."""
    usable = controller.usable_providers()
    try:
        stored_rows = controller.auth_store.list_credentials(provider=None)
        stored = {row.provider for row in stored_rows}
        if "meta-muse" in stored and not controller.has_any_credential("meta-muse"):
            stored.discard("meta-muse")
        oauth_providers = {row.provider for row in stored_rows if row.credential_type == "oauth"}
    except sqlite3.ProgrammingError:
        raise
    except (sqlite3.Error, OSError):
        return usable, None, None
    return usable, stored, oauth_providers


def _finish_live_catalogue_offloop(
    *,
    entries: list[Any],
    statuses: Mapping[str, str],
    config_dir: pathlib.Path | None,
    usable: set[str] | None,
    stored: set[str] | None,
    oauth_providers: set[str] | None,
    scope: Literal["usable", "all"],
    current: str | None,
) -> tuple[list[dict[str, Any]], dict[str, str], bool, int]:
    """Compute live failure map, access filter, and wire projection off-loop.

    Moves the encrypted secret-store scan (``stored_provider_env_keys``),
    ``config.yml`` read, shared-catalogue receipt check, and dict projection
    off the event loop without touching ``AuthStore`` from a worker thread.
    """
    from local_operator.paths import config_dir as default_config_dir
    from local_operator.providers import shared_catalogue
    from local_operator.providers.catalogue import split_by_access
    from local_operator.providers.controller import (
        CATALOGUE_FAILURE_REASON,
        FAILED_LISTING_STATUSES,
        NO_LISTING_PROVIDERS,
    )
    from local_operator.providers.local import configured_local_providers
    from local_operator.providers.registry import (
        PROVIDER_REGISTRY,
        credential_provider_id,
        get_provider_definition,
        stored_env_key_configures,
        stored_provider_env_keys,
    )

    cfg_dir = config_dir if config_dir is not None else default_config_dir()
    config_values = _read_cached_config_values(cfg_dir)
    configured_local = configured_local_providers(config_values)

    engaged: set[str] | None
    if usable is None:
        engaged = None
    else:
        engaged = set(usable)
        if stored is not None and oauth_providers is not None:
            legacy = set(stored_provider_env_keys(config_dir))
            for definition in PROVIDER_REGISTRY:
                storage = credential_provider_id(definition.id)
                if definition.store_credentials_as and storage in oauth_providers:
                    continue
                # The same gated name rung as ``persisted_providers``: a
                # foreign key under ``meta``'s generic ``MODEL_API_KEY`` must
                # not engage Meta (#5036 m-4).
                if storage in stored or stored_env_key_configures(
                    definition.id, legacy, base=config_dir
                ):
                    engaged.add(definition.id)

    contributed = {entry.provider for entry in entries}
    failures: dict[str, str] = {}
    for provider, status in statuses.items():
        if provider == "openai" and status in {"owner_unavailable", "unsupported"}:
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

    effective_usable = usable
    if effective_usable is not None and (cfg_dir / "network").exists():
        if shared_catalogue.cached(config_dir) is not None:
            effective_usable = effective_usable | {"openai"}

    credentials_known = effective_usable is not None
    hidden = 0
    filtered = entries
    if scope == "usable":
        filtered, hidden = split_by_access(entries, usable=effective_usable, current=current)
    # Rank the FILTERED rows (see ``_rank_catalogue_entries``): their
    # ``connected`` flags are the live builder's, and filtering first keeps
    # both scopes in the same relative order.
    filtered = _rank_catalogue_entries(list(filtered))
    projected = [_desktop_model_row(row) for row in filtered]
    return projected, failures, credentials_known, hidden


class CommandMetadata(BaseModel):
    name: str
    description: str
    aliases: list[str]
    arguments: Literal["none", "optional", "required"]
    echo: bool
    consumes_prompt: bool
    #: Whether text after this command's word is an ARGUMENT the command owns on
    #: the DESKTOP (see ``SlashCommand.prefixes_text``). ADDITIVE with a default,
    #: so a response produced before this field existed still validates — the
    #: renderer ignores the key or falls back to its own derivation.
    prefixes_text: bool = False
    #: The SHAPE the trailing text must have for the desktop to OWN it as this
    #: command's argument — ``none`` (no source at all: the booleans below are
    #: false and no shape applies), ``word`` (one selector token), ``provider``
    #: (one token naming a provider), ``subcommand`` (``<sub> [name]``, the MCP
    #: shape, or a family's own vocabulary), ``remote_peer`` (``remote <peer>``,
    #: with the legacy single token still accepted) or ``any`` (the command owns
    #: its text, whatever it says
    #: — a handler or form field takes it, or the route REFUSES it because another
    #: surface owns it, as ``/credential``'s masked-form sentence does). See
    #: ``ArgumentShape``.
    #:
    #: PRECEDENCE, published so a consumer may read this field alone OR OR it with
    #: the two booleans and be right either way: ``consumes_prompt`` and
    #: ``prefixes_text`` decide FIRST, and a row they carry publishes ``any`` here
    #: rather than ``none`` — so ``none`` always means "no source at all", never
    #: "ask the booleans". Additive with a default like ``prefixes_text``.
    argument_shape: Literal["none", "word", "provider", "subcommand", "remote_peer", "any"] = "none"
    #: The vocabulary ``argument_shape``'s first token must come from; empty
    #: means any word. Carried so a renderer reproduces the endpoint's answer
    #: (``/login openai`` is a command, ``/login zzz`` is a message) without a
    #: second copy of the provider, subcommand or peer list.
    #:
    #: A ``remote_peer`` row publishes its DEVICE NAMES here — resolved on the
    #: serving host, from the member lists it holds, with no dial (see
    #: ``network/peers.py``: a vocabulary that needed the relay would be empty
    #: exactly when ``/new remote`` is the only way through). Empty on a host with
    #: no networks, which is a true statement rather than a failure.
    argument_words: list[str] = Field(default_factory=list)
    destination: str
    execution: Literal["owner", "native"]


class Commands(BaseModel):
    commands: list[CommandMetadata]


class Catalogue(BaseModel):
    models: list[dict[str, Any]]
    source: Literal["initial", "live"]
    errors: dict[str, str] = Field(default_factory=dict)
    #: Whether the credential store could be read. When False, every row's
    #: `connected` is a listing default rather than a statement about auth, and
    #: a caller must not group or badge on it.
    #:
    #: It answers for the AUTH store only (``ProviderController.usable_providers``),
    #: and the asymmetry is deliberate rather than an oversight: those are the rows
    #: the picker groups on, and the secret store's provider rows are a second
    #: source that this flag does not speak for. In the state a round-2 fix made
    #: answerable — a secret store that cannot be read — this field is therefore
    #: still True while no store credential was visible, and the honest reading is
    #: "auth is known; nothing here claims the secret store was". Naming the secret
    #: half in this flag was considered and rejected: with no store credential
    #: visible the rows of a provider whose key lives there read `connected: false`,
    #: and a flag that also said "credentials unknown" would invite a caller to
    #: badge rows that are not in doubt (Q3-2).
    credentials_known: bool = True
    #: Which view this response is: ``usable`` withheld the rows the user has no
    #: credential for, ``all`` is the whole catalogue. Echoes the REQUEST, so a
    #: client that asked for ``usable`` and got ``credentials_known: false`` can
    #: tell "the filter had nothing to go on" from "the user owns everything".
    #: Absent from an older backend, which a client must read as ``all``.
    scope: Literal["usable", "all"] = "all"
    #: How many rows ``scope=usable`` withheld (the current-model exemption is
    #: not counted). Always 0 for ``all``, and 0 when the credential store could
    #: not be read -- nothing was withheld in either case. It is what a picker's
    #: "Show all (N need sign-in)" toggle prints without a second request.
    hidden: int = 0
    #: Provider id -> ``{"status", "name"}`` for a listing state the user must
    #: act on, from ``ProviderController.provider_notices`` -- the SAME map the
    #: phone relay's ``/api/models`` publishes. Today only ``reauth_required``:
    #: a stored sign-in whose grant the provider refused for good, whose rows
    #: are therefore published with ``connected: false``. Only a live read can
    #: know it, so the ``initial`` frame always carries ``{}``.
    provider_status: dict[str, dict[str, str]] = Field(default_factory=dict)


class UsageReports(BaseModel):
    reports: list[dict[str, Any]]
    source: Literal["cached", "live"]
    fetched_at: int
    # For an unscoped census that includes Ultra, whether any other login can
    # query a quota API. A cache miss for that login does not mean it is absent.
    probe_available: bool | None = None


class Report(BaseModel):
    data: dict[str, Any]


class Entities(BaseModel):
    command: str
    entities: list[dict[str, Any]]
    current: Any = None


#: A session id in a PATH segment. Declared rather than validated inside the
#: handler for the reason ``AttachmentDigest`` is: the ledger query takes the id
#: as a bound parameter, and pinning the shape at the route means no later edit
#: inside a handler can route around it. 12 hex characters is the canonical
#: session id (the same pattern ``/analytics`` and ``/skills`` use for the query
#: form of this identifier).
#:
#: ``Path`` here is FastAPI's route-parameter marker, as it is in the sibling
#: ``desktop_sessions.py``: this module also builds filesystem paths
#: (``pathlib.Path(cwd)`` for skill discovery), so the filesystem class is
#: imported by module name rather than by name — flake8's F811 is the guard that
#: noticed when they collided.
SessionID = Annotated[str, Path(pattern=r"^[a-f0-9]{12}$")]


@router.get("/v1/desktop/commands", response_model=CRUDResponse[Commands])
async def commands():
    return reply({"commands": command_catalogue()})


def _desktop_model_row(row: CatalogueEntry) -> dict[str, Any]:
    """Keep warm picker rungs consistent with the owner's resolved ladder."""
    projected = dataclasses.asdict(row) | {"selector": row.selector}
    if row.reasoning_efforts:
        from local_operator.model.configure import with_router_sentinels

        # Discovery lists the routed model's depths, not the server-managed
        # sentinel. The desktop prefers this cached row even over live entities.
        projected["reasoning_efforts"] = with_router_sentinels(
            row.provider, row.model_id, row.reasoning_efforts
        )
    return projected


@router.get("/v1/desktop/models", response_model=CRUDResponse[Catalogue])
async def models(
    request: Request,
    live: bool = False,
    # ``all`` stays the default so every shipped client sees byte-identical rows
    # (the new fields below are additive). The access-aware picker opts in with
    # ``usable``; the legacy authoring catalogue ``/v1/models`` is untouched on
    # purpose, because Settings comboboxes WANT to list providers the user has
    # not signed in to.
    scope: Literal["usable", "all"] = "all",
    # The session's current ``provider/model``. The route is not session-scoped,
    # so the caller names the row to keep: dropping it would make a session
    # running an unreachable model look configured (the same exemption the TUI
    # applies, `providers.catalogue.split_by_access`).
    current: str | None = Query(default=None, max_length=256),
    auth: DesktopAuth = Depends(get_desktop_auth),
):
    controller = auth.controller()
    try:
        failures: dict[str, str] = {}
        provider_status: dict[str, dict[str, str]] = {}
        if live:
            # THE PICKER'S OWN CADENCE, never discovery's 24 h default. This read
            # is the user pressing "Refresh from providers": they are asking NOW,
            # and a document inside the hard TTL is otherwise served from disk
            # without a request -- which is how a model the provider published
            # since the last fetch fails to appear on the very click meant to find
            # it. `PICKER_TTL_S` is the same constant the TUI's
            # `_refresh_catalogue` and the mobile daemon pass, for the same
            # reason; a document YOUNGER than the cadence is still served as-is,
            # because the cadence bounds the refetch rather than removing it.
            from local_operator.providers.controller import (
                PICKER_TTL_S,
                ProviderController,
            )

            entries, statuses = await controller.live_catalogue(ttl_s=PICKER_TTL_S)
            # Called on the CLASS, as the mobile daemon does: it is a pure
            # function of ``statuses``, and the route's stand-in controllers
            # (tests, older embedders) predate the method (code review R1-1).
            provider_status = ProviderController.provider_notices(statuses)
            standard_live = (
                isinstance(controller, ProviderController)
                and type(controller).catalogue_failures is ProviderController.catalogue_failures
            )
            if standard_live:
                # D18-safe split: read AuthStore rows on the event loop (~0.02 ms),
                # then offload the secret-store scan (`stored_provider_env_keys`),
                # config.yml read, shared-catalogue receipt check, access split,
                # and dict serialization onto `executors.interactive`.
                usable, stored, oauth_providers = _read_live_auth_snapshot(controller)
                (
                    projected,
                    failures,
                    credentials_known,
                    hidden,
                ) = await run_interactive(
                    request.app,
                    _finish_live_catalogue_offloop,
                    entries=entries,
                    statuses=statuses,
                    config_dir=controller.config_dir,
                    usable=usable,
                    stored=stored,
                    oauth_providers=oauth_providers,
                    scope=scope,
                    current=current,
                )
            else:
                failures = controller.catalogue_failures(entries, statuses)
                usable = controller.usable_providers()
                if usable is not None:
                    shared_provider = getattr(controller, "shared_catalogue_provider", None)
                    shared = shared_provider() if callable(shared_provider) else None
                    if isinstance(shared, str) and shared:
                        usable = usable | {shared}
                credentials_known = usable is not None

                def _project_stub_live() -> tuple[list[dict[str, Any]], int]:
                    hidden_count = 0
                    filtered = entries
                    if scope == "usable":
                        from local_operator.providers.catalogue import split_by_access

                        filtered, hidden_count = split_by_access(
                            entries, usable=usable, current=current
                        )
                    # Same empty-query order as the standard live path
                    # (``_rank_catalogue_entries``) so a stub controller's
                    # rows cannot diverge from a real controller's.
                    filtered = _rank_catalogue_entries(list(filtered))
                    return (
                        [_desktop_model_row(row) for row in filtered],
                        hidden_count,
                    )

                projected, hidden = await run_interactive(request.app, _project_stub_live)
        else:
            # D18-safe off-loop split: read AuthStore SQLite state
            # (`usable_providers()` and OAuth account scopes) on the event loop
            # (~0.02 ms) so a worker thread NEVER touches the event-loop-owned
            # SQLite connection, then offload the heavy disk/JSON/pricing
            # catalogue assembly onto `executors.interactive`.
            auth_state = _read_auth_catalogue_state(controller)
            if auth_state.standard:

                def _build_initial_payload() -> tuple[list[dict[str, Any]], bool, int]:
                    built_entries, effective_usable = _assemble_initial_catalogue_offloop(
                        auth_state
                    )
                    known = effective_usable is not None
                    hidden_count = 0
                    if scope == "usable":
                        from local_operator.providers.catalogue import split_by_access

                        built_entries, hidden_count = split_by_access(
                            built_entries, usable=effective_usable, current=current
                        )
                    # Already ranked by ``_assemble_initial_catalogue_offloop``
                    # (after effective-connected stamping); ``split_by_access``
                    # above only filters, preserving that order.
                    rows = [_desktop_model_row(row) for row in built_entries]
                    return rows, known, hidden_count

                projected, credentials_known, hidden = await run_interactive(
                    request.app, _build_initial_payload
                )
            else:
                entries = controller.initial_catalogue()
                usable = auth_state.usable
                if usable is not None:
                    shared_provider = getattr(controller, "shared_catalogue_provider", None)
                    shared = shared_provider() if callable(shared_provider) else None
                    if isinstance(shared, str) and shared:
                        usable = usable | {shared}
                credentials_known = usable is not None

                def _project_stub_initial() -> tuple[list[dict[str, Any]], int]:
                    hidden_count = 0
                    filtered = entries
                    if scope == "usable":
                        from local_operator.providers.catalogue import split_by_access

                        filtered, hidden_count = split_by_access(
                            entries, usable=usable, current=current
                        )
                    filtered = _rank_catalogue_entries(list(filtered))
                    return (
                        [_desktop_model_row(row) for row in filtered],
                        hidden_count,
                    )

                projected, hidden = await run_interactive(request.app, _project_stub_initial)
        return reply(
            {
                "models": projected,
                "source": "live" if live else "initial",
                "errors": failures,
                "credentials_known": credentials_known,
                "scope": scope,
                "hidden": hidden,
                "provider_status": provider_status,
            }
        )
    finally:
        controller.close()


def _usage_result(reports: list[Any], *, live: bool) -> dict[str, Any]:
    """The desktop's usage payload, built ONCE for every route that answers it.

    ``GET /v1/desktop/usage`` and ``POST /v1/desktop/usage/reset`` must answer
    IDENTICAL rows: the reset response is what the desktop paints immediately
    after a spend, so a second projection is how a field added to one of them
    goes missing from the other and the card contradicts itself. Everything
    here is the established row (``dataclasses.asdict`` of a ``UsageReport``)
    plus the three derived keys.
    """
    now = int(time.time() * 1000)
    rows = []
    for report in reports:
        row = dataclasses.asdict(report)
        # Only known local copy can distinguish a passive reading from a
        # usable balance without disclosing an upstream error or identity.
        row["notes"] = passive_usage_note(report)
        row["age_ms"] = max(0, now - report.fetched_at) if report.fetched_at > 0 else None
        row["state"] = usage_report_state(report)
        rows.append(row)
    return {"reports": rows, "source": "live" if live else "cached", "fetched_at": now}


def _resolve_analytics_db_path(auth: DesktopAuth) -> pathlib.Path:
    cfg = getattr(auth, "config_dir", None)
    if cfg:
        return pathlib.Path(cfg) / "analytics.db"
    from local_operator.paths import config_dir as default_config_dir

    return default_config_dir() / "analytics.db"


def _analytics_watermark_behind(db_path: pathlib.Path) -> bool:
    """Cheap read-only check whether ``metered_spend_hourly`` lags ``calls``."""
    conn: sqlite3.Connection | None = None
    try:
        uri = f"{db_path.resolve().as_uri()}?mode=ro"
        conn = sqlite3.connect(uri, uri=True, timeout=0.25)
        conn.execute("PRAGMA query_only = ON")
        conn.execute("PRAGMA busy_timeout = 250")
        max_row = conn.execute("SELECT MAX(id) FROM calls").fetchone()
        if max_row is None or max_row[0] is None:
            return False
        max_id = int(max_row[0])
        try:
            meta_rows = conn.execute(
                "SELECT key, value FROM metered_spend_meta "
                "WHERE key IN ('watermark_id', 'schema_v')"
            ).fetchall()
        except sqlite3.OperationalError:
            # Legacy database without ``metered_spend_meta``: needs migration + sweep.
            return True
        meta = {str(k): str(v) for k, v in meta_rows}
        schema_v = meta.get("schema_v")
        if schema_v is not None and schema_v != "1":
            return False
        watermark = int(meta.get("watermark_id", "0") or 0)
        return max_id > watermark
    except Exception:  # noqa: BLE001 — unreadable DB skips background warmup
        return False
    finally:
        if conn is not None:
            conn.close()


def _schedule_metered_spend_sweep(request: Request, db_path: pathlib.Path) -> bool:
    """Schedule a non-blocking single-flight ``metered_spend_hourly`` sweep on
    ``executors.background`` so large ledgers catch up automatically without
    ever blocking ``GET /v1/desktop/usage`` responses.
    """
    try:
        key = str(db_path.resolve())
    except OSError:
        key = str(db_path)
    with _ANALYTICS_SWEEP_LOCK:
        if key in _ANALYTICS_SWEEP_IN_FLIGHT:
            return False
        _ANALYTICS_SWEEP_IN_FLIGHT.add(key)

    def _run_sweep() -> None:
        try:
            if not db_path.is_file() or not _analytics_watermark_behind(db_path):
                return
            from local_operator.analytics.store import AnalyticsStore

            store = AnalyticsStore(db_path)
            try:
                store.sweep_metered_spend_hourly(batch_rows=50_000, max_batches=10)
            finally:
                store.close()
        except Exception:  # noqa: BLE001 — best-effort background warmup
            pass
        finally:
            with _ANALYTICS_SWEEP_LOCK:
                _ANALYTICS_SWEEP_IN_FLIGHT.discard(key)

    executors = get_executors(request.app)
    if executors is not None and not executors.closed:
        try:
            executors.background.submit(_run_sweep)
            return True
        except RuntimeError:
            with _ANALYTICS_SWEEP_LOCK:
                _ANALYTICS_SWEEP_IN_FLIGHT.discard(key)
            return False
    try:
        loop = asyncio.get_running_loop()
        loop.run_in_executor(None, _run_sweep)
        return True
    except RuntimeError:
        with _ANALYTICS_SWEEP_LOCK:
            _ANALYTICS_SWEEP_IN_FLIGHT.discard(key)
        return False


@router.get("/v1/desktop/usage", response_model=CRUDResponse[UsageReports])
async def usage(
    request: Request,
    provider: str | None = Query(default=None, max_length=64),
    live: bool = False,
    refresh: bool = False,
    auth: DesktopAuth = Depends(get_desktop_auth),
):
    if not live:

        def _read_cached() -> dict[str, Any]:
            controller = auth.controller()
            try:
                if provider and controller.provider(provider) is None:
                    raise HTTPException(422, _wd.unknown_provider().envelope())
                if refresh:
                    raise HTTPException(422, _wd.refresh_requires_live().envelope())
                reports = controller.cached_usage_reports(provider)
                result = _usage_result(reports, live=False)
                if provider is None and any(row.provider == "google-ai-ultra" for row in reports):
                    result["probe_available"] = any(
                        target not in PASSIVE_USAGE_PROVIDERS
                        for target in controller.usage_reportable_providers()
                    )
                return result
            finally:
                controller.close()

        return reply(await run_interactive(request.app, _read_cached))

    def _prepare_live() -> tuple[Any, list[str] | None, list[str] | None, pathlib.Path | None]:
        controller = auth.controller()
        try:
            if provider and controller.provider(provider) is None:
                raise HTTPException(422, _wd.unknown_provider().envelope())
            reportable: list[str] | None = None
            targets: list[str] | None
            if provider:
                targets = [provider]
            else:
                reportable_fn = getattr(controller, "usage_reportable_providers", None)
                if callable(reportable_fn) and not getattr(
                    controller, "_persisted_usage_only", False
                ):
                    raw_reportable: Any = reportable_fn()
                    reportable = list(raw_reportable)
                    dedupe_fn = getattr(controller, "_dedupe_targets", None)
                    raw_targets: Any = dedupe_fn(reportable) if callable(dedupe_fn) else reportable
                    targets = list(raw_targets)
                else:
                    resolve_fn = getattr(controller, "resolve_usage_targets", None)
                    if callable(resolve_fn):
                        raw_resolved: Any = resolve_fn(None)
                        targets = list(raw_resolved)
                    else:
                        targets = None
            analytics_db = _resolve_analytics_db_path(auth)
            sweep_target = analytics_db if analytics_db.is_file() else None
            return controller, targets, reportable, sweep_target
        except BaseException:
            controller.close()
            raise

    controller, targets, reportable, sweep_target = await run_interactive(
        request.app, _prepare_live
    )
    try:
        if sweep_target is not None:
            _schedule_metered_spend_sweep(request, sweep_target)
        if targets is not None and len(targets) == 0:
            reports = []
        else:
            reports = await controller.fetch_usage(targets, force_refresh=refresh)
        result = _usage_result(reports, live=True)
        if provider is None and any(row.provider == "google-ai-ultra" for row in reports):
            if reportable is None:
                reportable = await run_interactive(
                    request.app, controller.usage_reportable_providers
                )
            result["probe_available"] = any(
                target not in PASSIVE_USAGE_PROVIDERS for target in reportable
            )
        return reply(result)
    finally:
        controller.close()


class UsageResetRequest(BaseModel):
    """Body of ``POST /v1/desktop/usage/reset`` -- exactly one credit.

    ``extra="forbid"`` because these four fields ARE the contract: a caller that
    misspells ``credential_ref`` must be told, not handed a reset spent on
    something it did not name.
    """

    model_config = ConfigDict(extra="forbid")

    #: Registry provider id. ``openai`` is the only provider with a reset-credit
    #: product today; an id the registry does not know is the sibling routes'
    #: ``unknown_provider`` 422, not this model.
    provider: str = Field(min_length=1, max_length=64)
    #: The ``credential_ref`` a usage report carried. Names exactly ONE stored
    #: login, which is what makes it unambiguous where a label is not.
    credential_ref: str | None = Field(default=None, min_length=1, max_length=128)
    #: The label the reports carry (``credential_identity``: email, account id,
    #: then org name). Accepted alone (see ``ProviderController``) or beside a
    #: ref, where it narrows the candidates first.
    identity: str | None = Field(default=None, min_length=1, max_length=256)
    #: Client-minted UUID, the vendor's idempotency key: the SAME value on a
    #: retry of an attempt whose fate is unknown, a fresh one for a new attempt.
    #: ``RequestID`` is the desktop plane's UUID shape, which subsumes the
    #: 128-character bound the contract states.
    redeem_request_id: RequestID

    @model_validator(mode="after")
    def _names_an_account(self) -> "UsageResetRequest":
        """Refuse a body that names no account AT THE BODY LAYER.

        A reset spends something that cannot be refunded, so a request carrying
        neither identifier must never reach the controller -- there it would be
        a ``refused`` verdict for a body-shaped mistake, and the desktop would
        paint the failed band for a request that should not have been sent.
        FastAPI answers this 422 with the validation detail, which is the shape
        every other body-shaped refusal on this plane already has; no catalogue
        copy is added by this PR.
        """
        if not self.credential_ref and not self.identity:
            raise ValueError("credential_ref or identity is required")
        return self


class UsageReset(BaseModel):
    """The result of ``POST /v1/desktop/usage/reset``.

    ``usage`` is ``None`` after ``failed``/``refused``: no refresh is performed
    there, so the desktop keeps the rows it already holds rather than being
    handed a second, differently-aged copy of them.
    """

    reset: dict[str, Any]
    usage: UsageReports | None = None


@router.post("/v1/desktop/usage/reset", response_model=CRUDResponse[UsageReset])
async def reset_usage(body: UsageResetRequest, auth: DesktopAuth = Depends(get_desktop_auth)):
    """``usage.reset`` -- spend ONE vendor usage-reset credit on ONE account.

    CONTRACT (the other half is ``src/shared/desktop-contract.ts`` in
    ``local-operator-ui``; these shapes are stated here so the two cannot
    drift):

    * op ``usage.reset``, method POST, path ``/v1/desktop/usage/reset``,
      desktop auth required (the sibling routes' bearer/Origin rules).
    * request body, ``extra="forbid"``:

      ``provider``           registry provider id (``openai`` is the only one
                             with a reset-credit product; anything else is a
                             ``failed``/``refused`` verdict from the
                             controller, and an id the registry does not know
                             is the sibling ``unknown_provider`` 422).
      ``credential_ref``     the ref a usage report carried; names exactly one
                             stored login. Optional.
      ``identity``           the label the reports carry (email, account id,
                             then org name). Optional.
      ``redeem_request_id``  client-minted UUID, the vendor's idempotency key:
                             reuse it when retrying an attempt whose outcome is
                             unknown, mint a new one for a new attempt.

      At least one of ``credential_ref``/``identity`` is REQUIRED: a body with
      neither is a 422 at the body layer and never reaches the controller.
    * response, ``CRUDResponse.result``:

      ``{"reset": {"outcome": str, "windows_reset": int, "detail": str,
      "refused": bool}, "usage": {...} | null}``

      ``usage`` is EXACTLY the ``GET /v1/desktop/usage`` result (same row
      builder, `live` source) and is present only for a definitive outcome; it
      is ``null`` after ``failed``/``refused``, where no refresh runs.
    * outcome vocabulary:

      ``reset``             a credit was spent; ``windows_reset`` counts the
                            windows it cleared.
      ``already_redeemed``  this redeem id was already spent (a retry, or a
                            joiner of an in-flight attempt).
      ``no_credit``         the account has nothing left to spend.
      ``nothing_to_reset``  no window was over its limit, so none needed
                            clearing.
      ``failed``            the outcome is NOT established (transport, HTTP,
                            unparseable answer); retry with the SAME redeem id.

      ``refused`` is true only when nothing reached the vendor, so a caller can
      say "nothing was spent" instead of "the credit's fate is unknown".

    The access token is never logged nor returned, and the response never
    echoes ``credential_ref`` or ``identity``: the outcome is the answer, and
    the rows it carries already name their own account.

    A definitive outcome forces ONE ``force_refresh`` fetch of the provider, so
    the numbers the desktop paints next are the post-spend ones; two concurrent
    requests for the same attempt share one vendor call (see
    ``ProviderController.consume_usage_reset``).
    """
    controller = auth.controller()
    try:
        if controller.provider(body.provider) is None:
            raise HTTPException(422, _wd.unknown_provider().envelope())
        result = await controller.consume_usage_reset(
            body.provider,
            body.identity,
            body.redeem_request_id,
            credential_ref=body.credential_ref,
        )
        payload = UsageReset(reset=dataclasses.asdict(result))
        if result.outcome in RESET_CONSUME_OUTCOMES:
            reports = await controller.fetch_usage([body.provider], force_refresh=True)
            # Validated into the SAME model the GET declares, so this route's
            # row shape is the response model's shape rather than a bare dict
            # that merely agrees with it today.
            payload.usage = UsageReports(**_usage_result(reports, live=True))
        return reply(payload)
    finally:
        controller.close()


@router.get("/v1/desktop/analytics", response_model=CRUDResponse[Report])
async def analytics(
    request: Request,
    since_ms: int | None = Query(default=None, ge=0),
    until_ms: int | None = Query(default=None, ge=0),
    session_id: str | None = Query(default=None, pattern=r"^[a-f0-9]{12}$"),
    days: int = Query(default=30, ge=1, le=366),
    months: int = Query(default=12, ge=1, le=120),
):
    from local_operator.analytics.store import AnalyticsStore

    if since_ms is not None and until_ms is not None and since_ms > until_ms:
        raise HTTPException(422, _wd.start_after_end().envelope())

    def read_report():
        store = AnalyticsStore(request.app.state.config_manager.config_dir / "analytics.db")
        try:
            aggregate = store.aggregate(since_ms=since_ms, until_ms=until_ms, session_id=session_id)
            # ``session_names``/``session_parents`` are SIDE ATTRIBUTES on the
            # aggregate (``store.py`` attaches them with ``setattr``), so
            # ``asdict`` drops them: it walks declared fields only. They are
            # read here rather than folded into the per-session rows because the
            # TUI's tree rollup is a PRESENTATION choice — the payload stays a
            # raw per-session feed whose column sums to the headline total, and a
            # client that wants the tree is handed the edges to re-partition
            # itself. Absent (an older ledger without ``parent_session_id``, or a
            # store that predates the attributes) is ``{}``, which is a true
            # "no edges known" rather than a failure.
            #
            # ``session_names`` is filtered to NAMED sessions. The store's map is
            # COMPLETE over ``by_session`` with ``""`` wherever no name is
            # recorded, and an empty string is not the same fact as an unknown
            # one — it defeats the documented fallback rather than triggering it.
            # A client reads this as ``names?.[id] ?? id``, and ``"" ?? id`` is
            # ``""``, so a session with no title would paint a blank cell while
            # being styled as though it were showing an id. Absence is what
            # makes ``?? id`` fire, so absence is what we emit.
            return {
                "aggregate": dataclasses.asdict(aggregate),
                "daily": [dataclasses.asdict(row) for row in store.daily_series(days)],
                "daily_scope": "all_sessions",
                # PR-2's channels section, ADDITIVE on this payload: a client
                # that does not know the key ignores it, and an old server
                # simply never sends it. The shape follows the envelope's own
                # conventions rather than inventing new ones:
                #
                #  * ``rows`` are the windowed breakdown from the RAW channel
                #    ledger (``channel_breakdown``), so they honour the caller's
                #    ``since_ms``/``until_ms``/``session_id`` exactly and read
                #    ``amount_micro``+``known_calls`` as the known/unknown pair
                #    (a zeroed row with ``known_calls=0`` is "could not be
                #    sized", never "free").
                #  * ``daily``/``monthly`` are the ROLLUP series
                #    (``channel_daily``/``channel_monthly``), which survive the
                #    raw ledger's 90-day prune but are calendar-bucketed and
                #    carry no session dimension — hence ``series_scope:
                #    "all_sessions"`` beside the row scope, the same
                #    "say which source" convention ``daily_scope`` and
                #    ``analytics/models``'s ``scope`` use. The two sources are
                #    named because they can legitimately disagree about a
                #    pruned window; the payload says which is which instead of
                #    hiding the seam.
                "channels": {
                    "scope": "ledger",
                    "series_scope": "all_sessions",
                    "rows": [
                        dataclasses.asdict(row)
                        for row in store.channel_breakdown(
                            since_ms=since_ms, until_ms=until_ms, session_id=session_id
                        )
                    ],
                    "daily": [dataclasses.asdict(row) for row in store.channel_daily_series(days)],
                    "monthly": [
                        dataclasses.asdict(row) for row in store.channel_monthly_series(months)
                    ],
                },
                "session_names": {
                    sid: name
                    for sid, name in (getattr(aggregate, "session_names", None) or {}).items()
                    if name
                },
                "session_parents": dict(getattr(aggregate, "session_parents", None) or {}),
            }
        finally:
            store.close()

    return reply({"data": await run_interactive(request.app, read_report)})


@router.get("/v1/desktop/analytics/models", response_model=CRUDResponse[Report])
async def analytics_models(
    request: Request,
    since_ms: int | None = Query(default=None, ge=0),
    until_ms: int | None = Query(default=None, ge=0),
    session_id: str | None = Query(default=None, pattern=r"^[a-f0-9]{12}$"),
    days: int | None = Query(default=None, ge=1, le=366),
    limit: int = Query(default=200, ge=1, le=1000),
):
    """Per-model throughput, on its OWN op rather than on ``analytics.get``.

    The rows come from one grouped scan of the raw ledger, which is what makes
    them cover the operator's whole retained window (the ``usage_daily`` rollup
    is forward-fill, and ``session_daily`` has no model dimension at all). That
    scan costs SECONDS on a multi-million-row ledger, so it is deliberately not
    folded into ``analytics.get``: the panel's other sections would pay it on
    every load, including the ones that never open this table. Its own op keeps
    that cost isolated and separately measurable, and lets a client show a
    loading state for this one section.

    ``days`` is declared for wire symmetry with ``analytics.get``, which a client
    building both requests from one window object sends. It is used ONLY as a
    fallback when neither bound arrives — as ``now - days``, a rolling window
    rather than a local-midnight one, because this route has no business
    re-deriving the client's own day arithmetic. An earlier revision declared
    neither the parameter nor the fallback while the docstring said it was
    accepted, so a ``days``-only caller silently received an unbounded scan
    (review round 1, minor 1); an unhandled argument that changes the result is
    worse than a rejected one.
    """
    from local_operator.analytics.store import AnalyticsStore

    if since_ms is not None and until_ms is not None and since_ms > until_ms:
        raise HTTPException(422, _wd.start_after_end().envelope())
    if since_ms is None and until_ms is None and days is not None:
        since_ms = int(time.time() * 1000) - days * 86_400_000

    def read_rates():
        store = AnalyticsStore(request.app.state.config_manager.config_dir / "analytics.db")
        try:
            rows = store.model_rates(
                since_ms=since_ms, until_ms=until_ms, session_id=session_id, limit=limit
            )
            # ``scope`` names the SOURCE, not the window: the client prints it on
            # the section's meta line so a reader knows these rows were grouped
            # from the ledger rather than from the rollup the headline came from.
            # A server-side literal so a client cannot infer it and cannot
            # disagree with the server about it.
            return {
                "rows": [dataclasses.asdict(row) for row in rows],
                "scope": "ledger",
                "since_ms": since_ms,
                "until_ms": until_ms,
            }
        finally:
            store.close()

    return reply({"data": await run_interactive(request.app, read_rates)})


#: The `info.get` fields `LiveState()` leaves at a dataclass DEFAULT and this
#: read therefore never measured — the session-attached half of the snapshot.
#: Each is a `0`/`False`/`[]` that is indistinguishable from a reading, and the
#: contract this route implements names that indistinguishability as its
#: riskiest assumption: a host whose backend never attached a session would
#: otherwise paint "MCP 0 connected" and "no subagents" as facts about the
#: machine, on the one screen whose job is to be believed.
#:
#: Nulled HERE rather than in `collect_snapshot` because it is a statement about
#: this SURFACE: the desktop's host view has no session by construction, while
#: the TUI's `/info` renders these same fields from the live session it is
#: attached to, where `0` is a real reading. `collect_snapshot`'s shared output
#: is deliberately left alone.
#:
#: The host half is NOT touched: `agents.profiles`/`teams`, the session-registry
#: tallies, `env.guides`/`credential_keys` and the terminal/browser/mobile probes
#: are all real readings of this machine. "Terminal probe" there means
#: `env.term`/`colorterm`/`multiplexer`/`is_tty` — `os.environ` and `isatty`
#: reads this very call performs.
#:
#: `env.theme` is the one field that is neither nulled nor a reading, and it is
#: named here so the two spellings cannot drift apart again. The theme is an APP
#: fact: `collect_live` takes it as a parameter and the TUI passes
#: `theme.current_theme()` (`tui/app.py`), and it is the TERMINAL's `tui.theme`
#: scope, which `docs/DESKTOP_API.md` keeps distinct from the desktop's own
#: theme. This route has no such app, so it ships the dataclass default `""`,
#: which is `env.theme`'s documented UNKNOWN spelling (`EnvInfo.theme`): the name
#: of a registered theme is never empty — `set_theme` raises on an unknown one —
#: and the client's `omitEmpty` drops empty rows (verified in review round 2),
#: so nothing blank is painted. Nulling it
#: instead would need `theme` nullable in §5.1's `theme: string` plus a client
#: change, to say what that row already says.
_UNMEASURED_ON_THE_HOST_VIEW: dict[str, tuple[str, ...]] = {
    "agents": (
        "tree",
        "running",
        "queued",
        "settled",
        "max_running",
        "at_capacity",
        "max_depth",
        "deeper",
        "roster_unread",
        "cross_session_known",
    ),
    "env": (
        "mcp_configured",
        "mcp_connected",
        "mcp_failed",
        "mcp_settling",
        "mcp_failures",
        "approval_mode",
        "skills",
    ),
}


def _unmeasure_live_half(snapshot: dict[str, Any]) -> dict[str, Any]:
    """``None`` — the unknown spelling — for every field no session measured."""
    for block, fields in _UNMEASURED_ON_THE_HOST_VIEW.items():
        for field in fields:
            snapshot[block][field] = None
    return snapshot


@router.get("/v1/desktop/info", response_model=CRUDResponse[Report])
async def info(request: Request):
    """The host read behind the desktop ``/info`` panel.

    No parameters, because ``/info`` has exactly one answer per host — the same
    reason the slash command takes no argument at all.

    ``collect_snapshot`` BLOCKS — a first call in a cold process pays the
    ``/info`` import graph and the metadata scans (module imports plus the agent
    and config reads; the macOS session probe's whole-system ``top -l1`` dump is
    no longer among them) — so it runs on a worker thread through
    ``asyncio.to_thread`` exactly as ``/analytics`` does; on the loop it would
    stall every other request for the duration. Measured over a real daemon on a
    loopback socket: first request after boot 907 ms, median 171 ms, in
    ``bench/info-snapshot-after.json`` — captured at 35x this 14-CPU box's CPU
    count, the worst regime any figure in this file was taken in. An independent
    QA pass on the same head, at load ~220, measured 149 ms first and 42 ms
    median.

    ``LiveState()`` is deliberately EMPTY — no session is attached and the
    session bridge is not touched. The live half of the snapshot (the subagent
    tree, job counts, MCP probes, approval mode) is a fact about a SESSION, and
    the desktop already holds those live in ``canonical.frontend`` for the
    conversation on screen; filling them here would give one live fact two
    sources of truth. The host half (install, process, session registry, env)
    is what this panel renders, and `_unmeasure_live_half` nulls the fields that
    belong to the other half so they cannot read as measurements nobody took.
    """
    from local_operator.info.collect import LiveState, collect_snapshot

    snapshot = await run_interactive(request.app, collect_snapshot, LiveState())
    return reply({"data": _unmeasure_live_half(dataclasses.asdict(snapshot))})


@router.get("/v1/desktop/sessions/{session_id}/report", response_model=CRUDResponse[Report])
async def session_report(
    session_id: SessionID,
    request: Request,
    recent_limit: int = Query(default=12),
):
    """One exact session's ledger report, from one WAL snapshot.

    ``AnalyticsStore.session_report`` opens a single explicit read transaction,
    so every figure on the panel comes from the same committed state even while
    the recorder writes behind it. It uses arithmetic and bounds the caller does
    not restate here — in particular the 0..50 bound on ``recent_limit`` is the
    store's own clamp (``store.py``), applied there so the HTTP surface and the
    terminal report cannot disagree about how many rows "the last 50" means.

    ``recent_limit`` is therefore deliberately UNBOUNDED at this declaration: a
    caller asking for 500 gets the store's 50, which is the documented "hard cap
    in the API" rather than a 422 whose error text would have to repeat the
    number the store owns.

    JSON encoding is part of the contract, not an implementation detail.
    ``by_model`` is keyed by a ``(provider, model_id)`` TUPLE and
    ``by_purpose_outcome`` by a ``(purpose, outcome)`` tuple; a JSON object
    cannot carry tuple keys, so ``asdict`` of either is not serialisable and both
    are rebuilt as ARRAYS of objects here.

    ``by_purpose`` is keyed by a plain string and would therefore serialise as an
    object, and that validity is exactly why it is converted anyway: one response
    carrying three sibling group-bys in two different encodings makes the client
    keep one shape per breakdown and makes a reader remember which is which. The
    key type is an accident of the data, not a decision about the wire, so all
    three are ``[{...key fields, "aggregate": {...}}]``.
    """
    from local_operator.analytics.store import AnalyticsStore

    def read_report() -> dict[str, Any]:
        store = AnalyticsStore(request.app.state.config_manager.config_dir / "analytics.db")
        try:
            # ``channels=True``: the channel rows ride the report's OWN WAL
            # snapshot (see ``AnalyticsStore.session_report``), so the PR-2
            # ``channels`` section and the inference figures above it cannot
            # describe two different committed states. The route does not
            # rebuild the rows: ``dataclasses.asdict`` already recurses into the
            # tuple, and the key set is additive for the same reason the other
            # additive fields on this payload are — an old client ignores a key
            # it never read.
            report = store.session_report(session_id, recent_limit=recent_limit, channels=True)
        finally:
            store.close()
        # ALL THREE group-bys are blanked BEFORE the dump rather than
        # overwritten after it: ``asdict`` would otherwise build every one of
        # them only for the rebuild below to discard it. ``by_model`` and
        # ``by_purpose_outcome`` are keyed by tuples and could not be serialised
        # at all; ``by_purpose`` is keyed by a string and WOULD serialise — it
        # is blanked because one response must not ship two encodings for one
        # idea (the docstring above states the whole rule).
        payload = dataclasses.asdict(
            dataclasses.replace(
                report,
                by_model={},
                by_model_basis={},
                descendants_by_basis={},
                by_purpose={},
                by_purpose_outcome={},
            )
        )
        payload["by_model"] = [
            {
                "provider": provider,
                "model_id": model_id,
                "aggregate": dataclasses.asdict(aggregate),
            }
            for (provider, model_id), aggregate in report.by_model.items()
        ]
        payload["by_model_basis"] = [
            {
                "provider": provider,
                "model_id": model_id,
                "billing_basis": basis,
                "aggregate": dataclasses.asdict(aggregate),
            }
            for (provider, model_id, basis), aggregate in report.by_model_basis.items()
        ]
        payload["descendants_by_basis"] = [
            {"billing_basis": basis, "aggregate": dataclasses.asdict(aggregate)}
            for basis, aggregate in report.descendants_by_basis.items()
        ]
        payload["by_purpose"] = [
            {"purpose": purpose, "aggregate": dataclasses.asdict(aggregate)}
            for purpose, aggregate in report.by_purpose.items()
        ]
        payload["by_purpose_outcome"] = [
            {"purpose": purpose, "outcome": outcome, "calls": calls}
            for (purpose, outcome), calls in report.by_purpose_outcome.items()
        ]
        return payload

    return reply({"data": await run_interactive(request.app, read_report)})


_SKILLS_CACHE_MAX = 16
#: Bounded cache of projected skill catalogues keyed by
#: ``(roots_key, cfg_key, ecosystem_key, fingerprint, links_sig)``.
#: Stores ``(discovered, warnings, version, rows, links, tree_sigs)`` where
#: ``tree_sigs`` validates every file inside each skill directory so edits to
#: reference files (not just ``SKILL.md``) invalidate immediately.
_SKILLS_CATALOGUE_CACHE: "OrderedDict[tuple[Any, ...], tuple[Any, ...]]" = OrderedDict()
#: Bounded cache of ``(discovered, warnings, version)`` keyed by
#: ``(roots_key, cfg_key, fingerprint)`` so link or reference-file edits skip
#: re-parsing unchanged ``SKILL.md`` frontmatter.
_SKILLS_DISCOVERY_CACHE: "OrderedDict[tuple[Any, ...], tuple[list[Any], list[str], str]]" = (
    OrderedDict()
)
_SKILLS_CACHE_LOCK = threading.Lock()
_SKILLS_IN_FLIGHT: dict[
    tuple[Any, ...], tuple[asyncio.AbstractEventLoop, asyncio.Task[tuple[Any, ...]]]
] = {}


def _skill_links_sig(
    config_dir: pathlib.Path | None,
) -> tuple[tuple[int, int, int], tuple[tuple[str, int, int, int], ...]] | None:
    if config_dir is None:
        return None
    from local_operator.hub_sync.provenance import baselines_dir

    directory = baselines_dir(config_dir)
    try:
        dir_st = os.stat(directory)
    except OSError:
        return None
    items: list[tuple[str, int, int, int]] = []
    try:
        with os.scandir(directory) as it:
            for entry in it:
                name = entry.name
                if not (name.startswith("skill-") and name.endswith(".json")):
                    continue
                try:
                    st = entry.stat()
                except OSError:
                    continue
                items.append((name, st.st_ino, st.st_size, st.st_mtime_ns))
    except OSError:
        return None
    items.sort(key=lambda row: row[0])
    return (dir_st.st_ino, dir_st.st_size, dir_st.st_mtime_ns), tuple(items)


def _skill_trees_sig(discovered: list[Any], desktop_skills: Any) -> tuple[Any, ...] | None:
    sigs: list[Any] = []
    for item in discovered:
        resolved = desktop_skills._real(item.base_dir)
        sig = desktop_skills._skill_tree_sig(pathlib.Path(resolved))
        if sig is None:
            return None
        sigs.append((resolved, sig))
    return tuple(sigs)


async def _read_skills(
    roots: list[pathlib.Path],
    name: str | None,
    *,
    skills_mod: Any = None,
    config_dir: pathlib.Path | None = None,
    target: Any = None,
) -> dict[str, Any]:
    """One root set's catalogue: rows, warnings, ``version``, optional detail.

    Combines ``roots_fingerprint`` and ``discover_skills`` inside one re-entrant
    ``managed_skill_read`` scope, caches discovery/rows against exact stat
    fingerprints (including per-skill tree stats so reference edits invalidate
    immediately), and single-flights concurrent reads for the same root set.

    ``name`` resolves through the runtime's closed ``skill://`` resolver, never
    through a caller-supplied path.
    """
    # ``skills_mod`` is resolved once by the route caller (``import_off_loop``);
    # a direct caller that does not pass it resolves the package here. The
    # package ``__init__`` already imports ``skills.api``, so one cold import
    # covers both names and a resident request pays no thread hop at all.
    if skills_mod is None:
        skills_mod = await import_off_loop("local_operator.skills", target)
    skills_api = skills_mod.api
    discover_skills = skills_mod.discover_skills
    resolve_skill_url = skills_api.resolve_skill_url
    roots_fingerprint = skills_api.roots_fingerprint

    roots_key = tuple(os.fspath(r) for r in roots)
    cfg_key = os.fspath(config_dir) if config_dir is not None else None
    flight_key = (roots_key, cfg_key)

    def read_and_project() -> (
        tuple[list[Any], list[str], str, list[dict[str, Any]], dict[str, Any]]
    ):
        if config_dir is not None:
            from local_operator.hub_sync.skill_storage import managed_skill_read

            guard: Any = managed_skill_read(config_dir)
        else:
            guard = contextlib.nullcontext()
        with guard:
            fingerprint = (
                roots_fingerprint(roots)
                if config_dir is None
                else roots_fingerprint(roots, config_dir=config_dir)
            )
            links_sig = _skill_links_sig(config_dir)
            eco_roots: tuple[pathlib.Path, ...] = ()
            eco_key: tuple[str, ...] = ()
            desktop_skills_mod: Any = None
            if config_dir is not None:
                from local_operator.server.utils import desktop_skills as _ds

                desktop_skills_mod = _ds
                eco_roots = tuple(skills_api.ecosystem_skill_roots())
                eco_key = tuple(os.fspath(r) for r in eco_roots)
            home_key = os.fspath(pathlib.Path.home())
            full_key = (roots_key, cfg_key, home_key, eco_key, fingerprint, links_sig)
            with _SKILLS_CACHE_LOCK:
                cached_full = _SKILLS_CATALOGUE_CACHE.get(full_key)
                if cached_full is not None:
                    _SKILLS_CATALOGUE_CACHE.move_to_end(full_key)
            if cached_full is not None:
                c_disc, c_warn, c_ver, c_rows, c_links, c_trees = cached_full
                if desktop_skills_mod is None or (
                    c_trees is not None and _skill_trees_sig(c_disc, desktop_skills_mod) == c_trees
                ):
                    return c_disc, c_warn, c_ver, [dict(r) for r in c_rows], c_links

            disc_key = (roots_key, cfg_key, fingerprint)
            with _SKILLS_CACHE_LOCK:
                cached_disc = _SKILLS_DISCOVERY_CACHE.get(disc_key)
                if cached_disc is not None:
                    _SKILLS_DISCOVERY_CACHE.move_to_end(disc_key)
            if cached_disc is not None:
                discovered, warnings, version = cached_disc
            else:
                if config_dir is None:
                    discovered, warnings = discover_skills(roots)
                else:
                    discovered, warnings = discover_skills(roots, config_dir=config_dir)
                digest = hashlib.sha256(
                    json.dumps(list(fingerprint), separators=(",", ":")).encode("utf-8")
                )
                version = digest.hexdigest()[:16]
                with _SKILLS_CACHE_LOCK:
                    _SKILLS_DISCOVERY_CACHE[disc_key] = (discovered, warnings, version)
                    _SKILLS_DISCOVERY_CACHE.move_to_end(disc_key)
                    while len(_SKILLS_DISCOVERY_CACHE) > _SKILLS_CACHE_MAX:
                        _SKILLS_DISCOVERY_CACHE.popitem(last=False)

        if config_dir is None or desktop_skills_mod is None:
            rows = [{"name": item.name, "description": item.description} for item in discovered]
            links: dict[str, Any] = {}
            tree_sigs: tuple[Any, ...] | None = ()
            cacheable = True
        else:
            # Capture tree and link signatures both before AND after building
            # rows (outside ``managed_skill_read``) so a concurrent edit cannot
            # pin pre-edit rows under post-edit stats.
            before_trees = _skill_trees_sig(discovered, desktop_skills_mod)
            before_links = _skill_links_sig(config_dir)
            links = desktop_skills_mod.link_index(config_dir)
            classifier = desktop_skills_mod.SourceClassifier(config_dir, list(eco_roots), links)
            rows = desktop_skills_mod.build_rows(discovered, classifier, links)
            after_trees = _skill_trees_sig(discovered, desktop_skills_mod)
            after_links = _skill_links_sig(config_dir)
            tree_sigs = after_trees
            cacheable = (
                before_trees is not None
                and after_trees == before_trees
                and before_links == links_sig
                and after_links == before_links
            )
        if cacheable and tree_sigs is not None:
            frozen_rows = tuple(dict(r) for r in rows)
            with _SKILLS_CACHE_LOCK:
                _SKILLS_CATALOGUE_CACHE[full_key] = (
                    discovered,
                    warnings,
                    version,
                    frozen_rows,
                    links,
                    tree_sigs,
                )
                _SKILLS_CATALOGUE_CACHE.move_to_end(full_key)
                while len(_SKILLS_CATALOGUE_CACHE) > _SKILLS_CACHE_MAX:
                    _SKILLS_CATALOGUE_CACHE.popitem(last=False)
        return discovered, warnings, version, rows, links

    loop = asyncio.get_running_loop()
    in_flight = _SKILLS_IN_FLIGHT.get(flight_key)
    if in_flight is not None and in_flight[0] is loop and not in_flight[1].done():
        discovered, warnings, version, shared_rows, links = await asyncio.shield(in_flight[1])
        rows = [dict(r) for r in shared_rows]
    else:
        task = loop.create_task(run_interactive(target, read_and_project))
        _SKILLS_IN_FLIGHT[flight_key] = (loop, task)
        try:
            discovered, warnings, version, shared_rows, links = await asyncio.shield(task)
            rows = [dict(r) for r in shared_rows]
        finally:
            current = _SKILLS_IN_FLIGHT.get(flight_key)
            if current is not None and current[1] is task:
                _SKILLS_IN_FLIGHT.pop(flight_key, None)

    by_name = {item.name: item for item in discovered}
    detail = None
    skill_detail = None
    if name is not None:
        row = next((item for item in rows if item["name"] == name), None)
        if row is None:
            raise HTTPException(404, _wd.skill_not_found().envelope())
        if name in by_name:
            detail = await run_interactive(target, resolve_skill_url, "skill://" + name, by_name)
        if config_dir is not None:
            from local_operator.server.utils import desktop_skills

            skill_detail = await run_interactive(
                target,
                desktop_skills.build_detail,
                row,
                by_name.get(name),
                links.get(name),
                detail,
            )
    return {
        "skills": rows,
        "scope": "discoverable",
        "detail": detail,
        "skill_detail": skill_detail,
        "warning_count": len(warnings),
        "version": version,
    }


@router.get("/v1/desktop/skills", response_model=CRUDResponse[Report])
async def skills(
    request: Request,
    session_id: str | None = Query(default=None, pattern=r"^[a-f0-9]{12}$"),
    cwd: str | None = Query(default=None, max_length=4096),
    name: str | None = Query(default=None, pattern=r"^[A-Za-z0-9_.-]{1,128}$"),
):
    """The discoverable skills for a folder, with or without a session.

    THREE ARMS, one body. ``cwd`` answers for an explicit folder with no
    session at all (a new-chat draft has no session record to name, and the
    composer needs the vocabulary before one exists). ``session_id`` answers
    for the session's own cwd — the form released clients and the ``/skills``
    panel send, unchanged. Neither answers for home, the desktop's default
    conversation folder. ``cwd`` WINS when both are sent: the explicit folder
    beats the one implied by a conversation.
    """
    # Deferred import, resolved off the event loop: the composer asks for this
    # vocabulary before a session exists, and the first import is ~2 s under load.
    skills_mod = await import_off_loop("local_operator.skills", request)

    # READ: every row here comes from a folder on DISK (the roots are discovered
    # locally and resolved by the in-process resolver), so a silent owner must
    # not 503 a GET whose answer does not depend on one. The session arm's cwd
    # comes from the facade, which serves it from the durable checkpoint when
    # cold; the sessionless arms take no bridge at all.
    if cwd is not None or session_id is None:
        from local_operator.server.mcp_host import resolve_cwd

        # The sessionless MCP host's own resolver, reused verbatim so the two
        # sessionless surfaces agree on what a folder is: the literal "~" the
        # desktop stores expands, an absolute existing directory is required
        # (else the 422 the client keys on), and None (or "") answers home.
        try:
            folder = resolve_cwd(cwd)
        except ValueError as error:
            raise HTTPException(422, {"code": "invalid_cwd", "message": str(error)}) from None
        # EXPLICITLY a concrete folder: the None form walks up from the DAEMON
        # process's cwd, so a sessionless read would silently discover whatever
        # tree the server happened to be started in. This request's folder — home
        # when it named none — is the only correct start (skills/api.py).
        # Upstream's revert dropped the injection parameter from
        # ``default_skill_roots``, so the call matches its current signature;
        # the owned-reader lock (``config_dir``) stays on the SCAN path, which
        # is ours.
        roots = skills_mod.default_skill_roots(pathlib.Path(folder))
        return reply(
            {
                "data": await _read_skills(
                    roots,
                    name,
                    skills_mod=skills_mod,
                    config_dir=request.app.state.config_manager.config_dir,
                    target=request.app,
                )
            }
        )

    async with errors(request), host(request).session(session_id, read=True) as bridge:
        facade_of(bridge)
        assert bridge.remote is not None
        cwd = bridge.remote.frontend_state.cwd
        roots = skills_mod.default_skill_roots(pathlib.Path(cwd))
        return reply(
            {
                "data": await _read_skills(
                    roots,
                    name,
                    skills_mod=skills_mod,
                    config_dir=request.app.state.config_manager.config_dir,
                    target=request.app,
                )
            }
        )


# -- skill library writes (``skill_library:1``) ------------------------------------------
#
# Create/update/remove of a skill in the managed root, ``<config_dir>/skills`` and
# nowhere else. The rules (one destination, read-only builtin/external/project,
# baseline untouched by a local edit, kept backup on remove) live in
# ``server/utils/desktop_skill_writes`` and ``ManagedSkillStorage.author``; these
# handlers translate HTTP and refusals. Each mutation is receipted by
# ``request_id`` exactly like the ``hub/skills/*`` writes, so a lost response is
# replayed rather than applied twice.


class SkillFileIn(Input):
    path: str = Field(min_length=1, max_length=240)
    #: Bounded BEFORE the storage layer measures bytes, so an absurd body is
    #: refused at parse time instead of being fully decoded first. The real limit
    #: (200 KiB per file, 1 MiB per skill, in BYTES) is enforced by SkillDocument.
    content: str = Field(max_length=1024 * 1024)


class SkillCreate(Input):
    request_id: RequestID
    name: str = Field(min_length=1, max_length=128)
    #: The full file set (``SKILL.md`` required). Exactly one of ``files`` or
    #: ``copy_from`` -- "Copy to my skills" of a read-only skill is a create whose
    #: bytes come from the named skill.
    files: list[SkillFileIn] | None = Field(default=None, max_length=64)
    copy_from: str | None = Field(default=None, min_length=1, max_length=128)


class SkillUpdate(Input):
    request_id: RequestID
    #: The fingerprint of the folder this edit was made against (``fingerprint`` on
    #: the row / detail). A different current fingerprint is a 409 and the disk is
    #: untouched -- the editor reloads rather than overwrites.
    expected_fingerprint: str = Field(pattern=r"^[a-f0-9]{64}$")
    files: list[SkillFileIn] = Field(min_length=1, max_length=64)


class SkillRemove(Input):
    request_id: RequestID
    #: A hub-linked skill's removal deletes its only copy of unpublished edits;
    #: refused (409) unless the caller says so. STRICT: a lenient bool coerced
    #: "yes", "true", "1" and 1 into a discard, so a client typo destroyed work.
    discard_local_changes: StrictBool = False


def _skill_write_refusal(error: Exception) -> HTTPException:
    """The typed refusal for a skill-write failure; the code is the client's contract."""
    code = getattr(error, "code", "") or ""
    # (status, message, WIRE code). The wire code is the renderer's contract and is
    # not always the storage code spelled with underscores: a stale fingerprint
    # reaches storage as ``local-concurrent-edit`` but the client keys on
    # ``skill_stale``, a name that says what happened to the SKILL.
    typed: dict[str, tuple[int, Any, str]] = {
        "skill-not-editable": (409, _wd.skill_not_editable, "skill_not_editable"),
        "alias-occupied": (409, _wd.skill_alias_occupied, "skill_alias_occupied"),
        "skill-local-changes-unpublished": (
            409,
            _wd.skill_local_changes_unpublished,
            "skill_local_changes_unpublished",
        ),
        # Stale CAS, or another writer holds the skill right now: both mean "what
        # you edited is not what is on disk", and the remedy is the same -- reload.
        "local-concurrent-edit": (409, _wd.skill_stale, "skill_stale"),
    }
    if code in typed:
        status, message, wire = typed[code]
        return HTTPException(status, message().envelope(code=wire))
    if code == "skill-not-found":
        return HTTPException(404, _wd.skill_not_found().envelope(code="skill_not_found"))
    # Validation failures carry the hub vocabulary's own sentence (they name the
    # constraint, never file bytes); anything else the storage names is a state
    # refusal of a well-formed request.
    status = 422 if code in ("skill-validation", "skill-too-large") else 409
    return HTTPException(
        status, _wd.desktop_refusal(error=str(error)).envelope(code=code.replace("-", "_") or None)
    )


async def _skill_write(request: Request, key: str, body: Input, work: Any) -> CRUDResponse[Any]:
    """Run ``work(config_dir)`` off the loop, receipted, with refusals typed."""
    from local_operator.hub_sync.identity import LinkError
    from local_operator.hub_sync.skill_document import SkillValidationError
    from local_operator.hub_sync.transactions import TransactionError

    config_dir = pathlib.Path(request.app.state.config_manager.config_dir)

    async def mutate() -> dict[str, Any]:
        def run() -> dict[str, Any]:
            try:
                return work(config_dir)
            except (LinkError, SkillValidationError, TransactionError) as error:
                raise _skill_write_refusal(error) from None

        return await run_interactive(request.app, run)

    async with errors(request):
        return reply(
            await receipts(request).run(
                key + body.request_id,  # type: ignore[attr-defined]
                body.model_dump(),
                mutate,
                retry_safe=True,
            )
        )


@router.post("/v1/desktop/skills", response_model=CRUDResponse)
async def skill_create(body: SkillCreate, request: Request):
    """``skills.create``: a new skill in ``<config_dir>/skills`` (or a copy of a read-only one).

    409 ``skill_alias_occupied`` when the name is taken (by a folder or by a hub
    link that owns it); 404 when ``copy_from`` names nothing; 422 for any
    invalid name, path, size or SKILL.md.
    """
    from local_operator.server.utils import desktop_skill_writes as writes

    if (body.files is None) == (body.copy_from is None):
        raise HTTPException(
            422,
            _wd.desktop_refusal(error="send exactly one of files or copy_from").envelope(
                code="skill_invalid"
            ),
        )

    def work(config_dir: pathlib.Path) -> dict[str, Any]:
        return writes.create(
            config_dir,
            body.name,
            files=[item.model_dump() for item in body.files or ()],
            copy_from=body.copy_from,
        )

    return await _skill_write(request, "skill-create:", body, work)


@router.put("/v1/desktop/skills/{name}", response_model=CRUDResponse)
async def skill_update(name: str, body: SkillUpdate, request: Request):
    """``skills.update``: replace a managed skill's file set, guarded by its fingerprint.

    A linked skill's baseline and policy are NOT touched (the edit is a local
    change the hub link then reports and merges); the answer carries the
    unchanged ``baseline_fingerprint`` and, for a linked skill, ``publish_budget``.
    409 ``skill_stale`` on a stale fingerprint; 409 ``skill_not_editable`` for a
    builtin / external / project skill.
    """
    from local_operator.server.utils import desktop_skill_writes as writes

    def work(config_dir: pathlib.Path) -> dict[str, Any]:
        return writes.update(
            config_dir, name, [item.model_dump() for item in body.files], body.expected_fingerprint
        )

    return await _skill_write(request, f"skill-update:{name}:", body, work)


@router.delete("/v1/desktop/skills/{name}", response_model=CRUDResponse)
async def skill_remove(name: str, body: SkillRemove, request: Request):
    """``skills.remove``: take a managed skill out of use WITHOUT destroying its bytes.

    An unlinked skill is MOVED to ``hub/backups/skill-local-<name>-<op>``. A
    hub-linked skill is unpulled (the link stays, so it can be pulled again); its
    folder is refused with 409 ``skill_local_changes_unpublished`` when it differs
    from the baseline, unless ``discard_local_changes`` is true.
    """
    from local_operator.hub_sync import provenance as prov
    from local_operator.hub_sync.identity import LinkError
    from local_operator.server.utils import desktop_skill_writes as writes

    def work(config_dir: pathlib.Path) -> dict[str, Any]:
        from local_operator.hub_sync import service as svc
        from local_operator.hub_sync.skill_document import validate_name

        validate_name(name)
        owner = prov.alias_owner(config_dir, "skill", name)
        if owner is None:
            return writes.remove_local(config_dir, name)
        record = prov.read_baseline(config_dir, "skill", owner)
        if record is None or record.identity is None:
            raise LinkError("baseline-unknown", "the skill's link baseline is unreadable")
        ctx = svc.HubSyncContext(
            config_dir=config_dir,
            config_manager=request.app.state.config_manager,
            client_for_tenant=lambda _tenant: None,
        )
        try:
            return writes.remove_linked(
                ctx, record, discard_local_changes=body.discard_local_changes
            )
        except svc.HubBusy as busy:
            raise LinkError("hub-busy", str(busy)) from None

    return await _skill_write(request, f"skill-remove:{name}:", body, work)


@router.get("/v1/desktop/sessions/{session_id}/failovers", response_model=CRUDResponse[Report])
async def failovers(session_id: str, request: Request):
    # READ: the selected/effective pair is a canonical FACADE field, and a cold
    # facade holds it from the durable checkpoint; the chains are read from the
    # local config store. Nothing here needs an owner to answer, so a silent one
    # must not refuse the failover chips.
    async with errors(request), host(request).session(session_id, read=True) as bridge:
        facade_of(bridge)
        assert bridge.remote is not None
        state = bridge.remote.frontend_state
        from local_operator.settings_io import read_chains

        chains = await run_interactive(request.app, read_chains, request.app.state.config_manager)
        return reply(
            {
                "data": {
                    "selected": state.selected_model,
                    "effective": state.effective_model,
                    "chains": chains,
                    "scope": "configured_defaults",
                    "live_model_source": "owner",
                }
            }
        )


@router.get(
    "/v1/desktop/sessions/{session_id}/command-entities", response_model=CRUDResponse[Entities]
)
async def entities(
    session_id: str,
    command: str,
    request: Request,
    auth: DesktopAuth = Depends(get_desktop_auth),
    name: str | None = Query(default=None, max_length=128),
):
    spec = slash_command_for("/" + command.removeprefix("/"))
    if spec is None:
        raise HTTPException(422, _wd.unknown_command().envelope())
    # READ: the rows are the local registries and catalogs, the current value is a
    # canonical facade field, and the profile registries are resolved from config
    # (with their own 503 when even those are unavailable — a durable verdict, not
    # an owner-shaped one). A silent owner must not refuse the pickers.
    async with errors(request), host(request).session(session_id, read=True) as bridge:
        facade_of(bridge)
        remote = bridge.remote
        assert remote is not None
        assert bridge.remote is not None
        state = bridge.remote.frontend_state
        rows: list[dict[str, Any]] = []
        current: Any = None
        if spec.name == "model":
            controller = auth.controller()
            try:
                # D18-safe off-loop split: read AuthStore state on the event
                # loop (~0.02 ms) so a worker thread never touches the
                # loop-bound SQLite connection, then offload the disk/JSON
                # catalogue assembly onto ``executors.interactive``.
                auth_state = _read_auth_catalogue_state(controller)
                if auth_state.standard:

                    def _build_model_entities() -> list[dict[str, Any]]:
                        built_entries, _usable = _assemble_initial_catalogue_offloop(auth_state)
                        return [
                            dataclasses.asdict(row) | {"value": row.selector}
                            for row in built_entries
                        ]

                    rows = await run_interactive(request.app, _build_model_entities)
                else:
                    entries = controller.initial_catalogue()
                    # Ranked like the standard branch above (which inherits
                    # the order from ``_assemble_initial_catalogue_offloop``)
                    # so the composer's inline list cannot diverge.
                    rows = await run_interactive(
                        request.app,
                        lambda: [
                            dataclasses.asdict(row) | {"value": row.selector}
                            for row in _rank_catalogue_entries(list(entries))
                        ],
                    )
                current = state.selected_model
            finally:
                controller.close()
        elif spec.name == "effort":
            # Runtime-resolved capabilities can differ from the static model-id
            # registry (aggregator listings and explicit model overrides).
            rows = [{"value": value} for value in remote.model.reasoning_efforts]
            current = remote.model.reasoning_effort
        elif spec.name == "approvals":
            rows = [{"value": value} for value in ("auto", "ask")]
            # The owner's LIVE gate, mirrored canonically (``approval_mode``);
            # null only when no runtime gate has stated one (PR #4558 X1).
            current = getattr(state, "approval_mode", "") or None
        elif spec.name in {"team", "agent"}:
            registry = remote.team_registry if spec.name == "team" else remote.agent_registry
            if registry is None:
                raise HTTPException(503, _wd.profile_registry_unavailable().envelope())
            if spec.name == "team":
                from local_operator.org_chart import resolve_org
                from local_operator.profile_scope import row_scope

                def _build_team_entities() -> tuple[list[dict[str, Any]], Any]:
                    # The team rows bypass ``team_catalogue`` here, so the additive
                    # scope fact has to be added in this assembly too (LOH-9 S2).
                    # AND they dedupe like the agent path (QA round 2): a session
                    # team racing an account team of the same name is ONE row, and
                    # the composite lists the session one first — the row in force.
                    seen_teams: set[str] = set()
                    team_rows: list[dict[str, Any]] = []
                    for item in registry.list_teams():
                        key = str(getattr(item, "name", "") or "").strip().casefold()
                        if key in seen_teams:
                            continue
                        seen_teams.add(key)
                        team_rows.append(
                            item.model_dump(mode="json")
                            | {"value": item.name, "scope": row_scope(registry, item)}
                        )
                    team_current: Any = None
                    if name:
                        team_current = dataclasses.asdict(
                            resolve_org(name, teams=registry, agents=remote.agent_registry)
                        )
                    return team_rows, team_current

                rows, current = await run_interactive(request.app, _build_team_entities)
            else:
                from local_operator.server.utils.desktop_profiles import (
                    profile_catalogue,
                    profile_detail,
                )

                def _build_agent_entities() -> tuple[list[dict[str, Any]], Any]:
                    agent_rows = [
                        dict(item, value=item["name"]) for item in profile_catalogue(registry)
                    ]
                    agent_current = profile_detail(registry, name) if name else None
                    return agent_rows, agent_current

                rows, current = await run_interactive(request.app, _build_agent_entities)
        return reply({"command": spec.name, "entities": rows, "current": current})


class SessionPromote(Input):
    """One promotion: copy a CONVERSATION definition into the account (S4).

    ``as_name`` rather than the design's ``as`` because ``as`` is a Python
    keyword — one spelling on the wire, the tool schema and the composite, so no
    layer translates it.

    ``confirm_replace`` is the user's answer, not a preference: it is the only
    way this body can authorise overwriting a definition they already own, and
    the composite refuses a collision without it.
    """

    request_id: RequestID
    kind: Literal["agent", "team"]
    name: str = Field(min_length=1, max_length=128)
    as_name: str | None = Field(default=None, min_length=1, max_length=128)
    confirm_replace: bool = False
    #: A REHEARSAL: run the whole preflight and answer the plan, writing nothing.
    #: Exists so a client can name every row a ``confirm_replace`` would overwrite
    #: — a team ``replace`` cascades to colliding members and nested teams, which
    #: the client cannot see from its own screen (agent review round 1, MINOR-3).
    dry_run: bool = False


@router.post("/v1/desktop/sessions/{session_id}/promote", response_model=CRUDResponse)
async def promote_session_definition(body: SessionPromote, session_id: str, request: Request):
    """Copy this conversation's role or team into the account ("use everywhere").

    WHY THIS ROUTE IS ADDRESSED BY SESSION and lives beside the catalogues rather
    than in ``desktop_profiles``: a promotion's SOURCE is a conversation-scoped
    row, and that scope is reachable only through the session bridge (the same
    seam ``/command-entities`` uses). The account-only profile routes are handed
    a plain registry and could not see the row at all; giving them a session
    parameter would make every one of them session-capable, which is a different
    contract.

    The write is the composite's: it preflights everything, copies the row and
    its instructions verbatim, expands a team's conversation-scoped members, and
    rolls back exactly what it created on failure. This handler translates the
    HTTP shape and the surface's authorization origin, nothing else.

    RESPONSE: the new ACCOUNT detail row (the same projection ``GET
    /v1/desktop/profiles/{name}`` and ``/teams/{name}`` return), plus an additive
    ``promoted`` object carrying what the operation created, expanded and
    replaced. The client's confirmation named those rows; this is the receipt
    that says what actually happened.

    STATUS: 404 for an unknown session or name, 409 for a collision (or any
    composite refusal — the body was well-formed, the conversation's state said
    no), 422 for a malformed body. A session that lives on a PEER answers 409
    ``session_is_remote``: the conversation's roles are on that device, and this
    build cannot write them there, so the family's 404 would be a lie about a row
    the user can see (agent review round 1, MINOR-4).

    ``request_id`` makes a failed-and-retried request idempotent: the second call
    replays the first answer. A ``dry_run`` does not enter that journal at all —
    nothing was written, so there is nothing to replay, and a journal entry would
    claim a promotion that did not happen.
    """

    async with errors(request):
        await _refuse_remote_write(request, session_id, noun="promotion")
        async with host(request).session(session_id) as bridge:
            remote = bridge.remote
            assert remote is not None

            def mutate() -> dict[str, Any]:
                agents = remote.agent_registry
                teams = remote.team_registry
                if agents is None or teams is None:
                    raise HTTPException(503, _wd.profile_registry_unavailable().envelope())
                if body.kind == "agent":
                    result = agents.promote(
                        body.name,
                        as_name=body.as_name,
                        replace=body.confirm_replace,
                        authorized_by="surface:desktop",
                        dry_run=body.dry_run,
                    )
                else:
                    result = teams.promote(
                        body.name,
                        as_name=body.as_name,
                        replace=body.confirm_replace,
                        authorized_by="surface:desktop",
                        agents=agents,
                        dry_run=body.dry_run,
                    )
                promoted = {
                    "kind": body.kind,
                    "created": result.created,
                    "expanded": result.expanded,
                    "replaced": result.replaced,
                    "provenance_ids": result.provenance_ids,
                    "authorized_by": "surface:desktop",
                }
                if body.dry_run:
                    # No row was written, so there is no account detail to read
                    # — and no receipt to journal. The plan names every row the
                    # confirmed call would write or overwrite, which is exactly
                    # what the client's confirmation needs to say.
                    return {"dry_run": True, "promoted": promoted}
                # The DETAIL row is read from the ACCOUNT store, not the composite:
                # the conversation still holds its own copy, and session-first
                # resolution would hand back the row this call did not write.
                target = body.as_name or body.name
                if body.kind == "agent":
                    from local_operator.server.utils.desktop_profiles import (
                        profile_detail,
                    )

                    account_agents = getattr(agents, "global_registry", agents)
                    detail = profile_detail(account_agents, target)
                else:
                    from local_operator.hub_sync.definition import definition_revision

                    account_teams = getattr(teams, "global_registry", teams)
                    row = account_teams.get_team_by_name(target)
                    if row is None:
                        raise KeyError(target)
                    detail = row.model_dump(mode="json") | {"scope": "global"}
                    detail["definition_revision"] = definition_revision(
                        "team", str(row.id), row.model_dump(mode="json")
                    )
                return detail | {"promoted": promoted}

            if body.dry_run:
                return reply(await run_interactive(request.app, mutate))
            return reply(
                await receipts(request).run(
                    "profile-promote:" + body.request_id,
                    body.model_dump(),
                    lambda: run_interactive(request.app, mutate),
                    retry_safe=True,
                )
            )
