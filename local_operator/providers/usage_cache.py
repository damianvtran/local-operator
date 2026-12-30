"""Shared on-disk cache for provider usage reports.

``/usage`` used to cross the network once per logged-in provider, every time,
sequentially — four logged-in providers meant four serial round trips before
the panel had anything to show. The quota data itself moves slowly (rolling
windows that reset hours apart), so the answer is a cache with a TTL measured
in minutes, not seconds.

The cache lives in ``~/.local-operator/usage_cache.db`` (0600, WAL, busy
timeout — the same discipline as ``auth.db``) rather than in process memory
because a user typically runs SEVERAL lop sessions at once (one per cmux
workspace). An in-process cache would make every session pay the full fetch
cost; a shared one means the first session to refresh populates the answer for
all of them, and a lease table ensures that when several sessions notice an
expired entry at the same moment, only ONE of them actually hits the provider.
The others serve the last good value, which is exactly as fresh — it is the
same row.

Semantics (modelled on omp's ``AuthStorage`` usage cache, which solved the
same problem for the same providers):

- **Fresh entry** (``expires_at`` in the future): served as-is, no network.
- **Expired entry**: one process wins the lease and fetches; everyone else
  serves the stale row rather than joining a synchronized fan-out. Anthropic
  and OpenAI rate-limit their usage endpoints per source IP regardless of
  account, so N sessions refreshing in lockstep is how a quota screen earns a
  429 of its own.
- **Fetch failure**: the winner writes the last good value back with a short
  cool-down instead of dropping the provider from the report. A transient
  network blip must not make an account's quota unreadable. For OAuth
  providers the merge is per *account*: a 429 for one login keeps that
  login's previous numbers and does not shrink the sibling set. After
  :data:`USAGE_ACCOUNT_MAX_FAILURES` consecutive misses the account is marked
  usage-unavailable and re-probes on a jittered
  :data:`USAGE_UNAVAILABLE_RETRY_MS` cadence, so a provider that recovers is
  discovered without the user pressing ``r``.
- **TTL jitter**: each entry's lifetime is spread ±25% around the base TTL so
  several accounts on one provider do not all expire into the same refresh
  window (the same per-IP burst, one cycle later).

Cache keys are ``provider:<account fingerprint>``: the fingerprint summarises
WHICH accounts the provider was fetched for (the identity keys of the stored
credential rows, plus any env key), and is computed synchronously from the
credential store — no OAuth refresh, no network. Folding the account set into
the key makes login/logout self-invalidating, and keying on the account rather
than the access token matters because OAuth tokens rotate on every refresh:
a key that named the token would expire exactly as often as the token rotates,
which is to say, constantly. Usage is per account, not per token.

Everything here degrades silently: a cache that cannot be read or written
falls back to the uncached behaviour (fetch live, show live). The cache is an
accelerator, never a dependency.

The one fault that does NOT stay silent is a corrupt file (``SQLITE_CORRUPT`` /
``SQLITE_NOTADB``). That is not transient: left alone every later read and write
fails the same way forever, and the numbers stop moving with no sign why. A
writable store therefore moves the bad file (and its ``-wal``/``-shm``) aside as
``usage_cache.db.corrupt-<timestamp>`` — kept, never deleted — rebuilds an empty
cache on the next open, and logs ONE warning naming the quarantine path. Locked,
busy, full-disk and I/O errors are never treated as corruption. Read-only stores
never write, so they only report unavailable.
"""

from __future__ import annotations

import asyncio
import functools
import hashlib
import json
import logging
import math
import os
import shutil
import sqlite3
import threading
import time
import uuid
from collections.abc import Awaitable, Callable
from dataclasses import asdict
from pathlib import Path
from typing import Any, Concatenate, ParamSpec, TypeVar

from local_operator.paths import config_dir
from local_operator.providers.quota_runout import (
    attach_quota_runout,
    refresh_cached_estimates,
    valid_quota_runout,
)
from local_operator.providers.spend_run_rate import SpendRunRate
from local_operator.providers.usage import UsageAmount, UsageLimit, UsageReport

logger = logging.getLogger("local_operator.providers.usage_cache")

#: Whether a connection opened here may be used and closed from another thread.
#:
#: ``AuthStore`` ranks accounts on a worker lane (``auth_store._rows_in_selection_order``)
#: and may then close the handle from the loop; a thread-bound connection made
#: that a ``ProgrammingError``, which ``get`` reported as a cache miss, i.e. a
#: silent loss of the ranking evidence. sqlite3's serialized build
#: (``threadsafety`` 3) allows one connection to be shared between threads; a
#: build without it keeps the guard.
#:
#: ``check_same_thread=False`` only lifts sqlite3's THREAD AFFINITY CHECK -- it
#: does not make a connection safe to use from several threads at once. Every
#: use of the handle is serialized by :data:`_serialized` (see the decorator),
#: which is what makes this flag sound.
_SHARE_ACROSS_THREADS = sqlite3.threadsafety >= 3

_P = ParamSpec("_P")
_R = TypeVar("_R")


def _serialized(
    method: Callable[Concatenate["UsageCacheStore", _P], _R],
) -> Callable[Concatenate["UsageCacheStore", _P], _R]:
    """Run a ``UsageCacheStore`` method holding the store's connection mutex.

    WHY. One ``UsageCacheStore`` is shared between threads: the shared
    ``AuthStore`` hands its ranking reader to the ``lop-auth-read`` lane worker,
    which opens, reads and ``close()``s the handle in ``_usage_ranked_order`` /
    ``_reset_candidates``, while request paths (``quota_eligibility``,
    ``_cached_quota_health``) read the SAME instance from the event loop or an
    io lane. The lane offload (#6000) split what had been one thread's use
    across two without adding any mutual exclusion.

    WHAT IT COST. ``check_same_thread=False`` let both threads in.
    ``close()`` on thread B ran ``sqlite3_close``
    + ``db = NULL`` while thread A's statement was in flight (the GIL is
    released inside ``sqlite3_step`` / ``sqlite3_prepare``); thread A then
    reached ``sqlite3_last_insert_rowid(NULL)``, or called the connection's
    ``lru_cache`` statement cache after ``Connection.close`` had cleared (and
    freed) it. The ``serve`` daemon segfaulted 22 times on 2026-12-27 with
    ``_pysqlite_query_execute`` at the top of the faulting stack -- before the
    flag was lifted, the thread-affinity check turned the same call into a
    loud ``ProgrammingError`` (which ``get`` folds into a cache miss).

    The lock is re-entrant: ``get`` -> ``_heal_if_corrupt`` -> ``_drop_connection``
    and ``write_failure`` -> ``get`` + ``set`` nest on one thread. Every method
    that reads or writes ``self._conn`` carries this decorator (``_connect``,
    ``close``, the drop/abandon helpers and the quarantine path included), so a
    handle can never be closed or replaced under a statement another thread is
    still stepping.
    """

    @functools.wraps(method)
    def wrapper(self: "UsageCacheStore", *args: _P.args, **kwargs: _P.kwargs) -> _R:
        with self._lock:
            return method(self, *args, **kwargs)

    return wrapper


#: Base time-to-live for a successful report. Five minutes matches omp: long
#: enough that back-to-back ``/usage`` calls and every concurrent session read
#: the same row, short enough that a rolling window's approach to its cap is
#: still visible while it matters. Jittered ±25% per entry (see module doc).
USAGE_REPORT_TTL_MS = 5 * 60_000

#: Cool-down written after a *provider-level* fetch failure (the API-key
#: route, where there is no per-account set to merge). The failure is
#: remembered briefly so a dead endpoint is not re-probed on every keystroke,
#: while the numbers themselves stay readable. OAuth accounts use
#: :func:`account_backoff_ms` instead — a flat 10 s for the whole provider is
#: what let one 429 erase a sibling's last-good on the next refresh.
USAGE_FAILURE_BACKOFF_MS = 10_000

#: First-failure cool-down for one OAuth account. Doubles each consecutive
#: miss (10 s, 20 s, 40 s, 80 s, 160 s) up to
#: :data:`USAGE_ACCOUNT_BACKOFF_CAP_MS`. While this window is open the
#: account is served from last-good and its usage endpoint is not touched.
USAGE_ACCOUNT_BACKOFF_BASE_MS = 10_000

#: Ceiling on the per-account backoff (~5 min). This bounds the exponential
#: ladder BELOW the unavailable ceiling; once
#: :data:`USAGE_ACCOUNT_MAX_FAILURES` is reached the account switches to the
#: :data:`USAGE_UNAVAILABLE_RETRY_MS` cadence instead.
USAGE_ACCOUNT_BACKOFF_CAP_MS = 5 * 60_000

#: After this many consecutive failures the account is marked usage
#: unavailable. Five keeps a transient 429 storm from flipping the row to
#: unavailable, while still bounding how long we keep hitting an endpoint on
#: the short ladder. Past the ceiling the account is NOT latched: it re-probes
#: on the :data:`USAGE_UNAVAILABLE_RETRY_MS` cadence so recovery is
#: discoverable without ``r``.
USAGE_ACCOUNT_MAX_FAILURES = 5

#: Retry cadence for an account that has reached
#: :data:`USAGE_ACCOUNT_MAX_FAILURES`. The short exponential ladder (10 s …
#: 160 s) is for transient blips; once the ceiling trips, the endpoint has
#: failed five times in a row and hammering it every few minutes is both
#: futile and a per-IP 429 magnet. Ten minutes is long enough to back off a
#: sustained outage, short enough that a provider which recovers — quota
#: reset, incident closed — is discovered on its own rather than sitting dark
#: until the user happens to press ``r``. Jittered ±25% per account (the same
#: spread :func:`_jittered_ttl_ms` applies to the TTL) so N unavailable
#: accounts do not re-probe in lockstep.
USAGE_UNAVAILABLE_RETRY_MS = 10 * 60_000

#: How long a last-good row survives past its expiry, for stale serving and
#: failure fallback. One day: longer than any rolling window the fetchers
#: report, so a row old enough to be interesting is also old enough to be
#: wrong, and the disk stays bounded.
USAGE_LAST_GOOD_RETENTION_MS = 24 * 60 * 60_000

#: Cross-process fetch lease lifetime. A refresh for these endpoints takes at
#: most ~10 s (the fetchers' own timeout); a lease comfortably longer than
#: that covers a slow response without stranding the row when a process dies
#: mid-fetch (it expires, and the next session fetches).
USAGE_FETCH_LEASE_MS = 30_000

_SCHEMA = """
CREATE TABLE IF NOT EXISTS usage_reports (
  key TEXT PRIMARY KEY,
  provider TEXT NOT NULL,
  payload TEXT NOT NULL,
  fetched_at_ms INTEGER NOT NULL,
  expires_at_ms INTEGER NOT NULL,
  updated_at_ms INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_usage_reports_provider ON usage_reports(provider);

CREATE TABLE IF NOT EXISTS usage_fetch_leases (
  key TEXT PRIMARY KEY,
  holder TEXT NOT NULL,
  expires_at_ms INTEGER NOT NULL
);
"""


#: Ceiling on quarantine-and-rebuild cycles one store performs. A disk that
#: re-corrupts a fresh file every time would otherwise fill the config dir with
#: ``.corrupt-*`` copies; past this the store goes back to plain "unavailable".
USAGE_CACHE_MAX_HEALS = 3

#: Longest a heal waits for a peer that is mid-quarantine before giving up
#: (the next failing call retries).
USAGE_CACHE_HEAL_LOCK_WAIT_S = 2.0

#: SQLite primary result codes that mean the FILE is damaged (not busy, locked,
#: full or an I/O hiccup — those are transient and never trigger a quarantine).
_SQLITE_CORRUPT = 11
_SQLITE_NOTADB = 26


def is_corruption_error(exc: BaseException) -> bool:
    """True when ``exc`` says the database FILE is damaged.

    Judged by SQLite's primary result code (``sqlite_errorcode`` masks extended
    codes down to ``& 0xFF``), with a message fallback for builds that do not
    populate it. ``sqlite3.OperationalError('database is locked')`` is a
    ``DatabaseError`` too, so the class alone is not enough.
    """
    if not isinstance(exc, sqlite3.DatabaseError):
        return False
    code = getattr(exc, "sqlite_errorcode", None)
    if isinstance(code, int):
        return (code & 0xFF) in (_SQLITE_CORRUPT, _SQLITE_NOTADB)
    text = str(exc).lower()
    return "malformed" in text or "not a database" in text


def default_cache_path() -> Path:
    return config_dir() / "usage_cache.db"


# ---------------------------------------------------------------------------
# Wire format: UsageReport <-> JSON-safe dict
# ---------------------------------------------------------------------------


def report_to_dict(report: UsageReport) -> dict[str, Any]:
    """Serialize a report to a JSON-safe dict.

    The report shape is plain dataclasses of scalars, so ``asdict`` is the
    whole job; the explicit function exists so the cache's wire format has ONE
    named definition to version if the shape ever grows.
    """
    return asdict(report)


def _resets_available(raw: Any) -> int | None:
    """The cached reset-credit count, or None when it is not trustworthy.

    The same rule the fetcher applies (``providers/usage.py``,
    ``fetch_openai_oauth``): ``type(...) is int`` rather than ``isinstance``
    because ``True``/``False`` are ints in Python, so a boolean could otherwise
    decode as one spendable credit. ``0`` must survive decode -- it means "the
    product exists, none left" -- which is why this cannot be ``raw or None``.

    A row written before this field existed has no key at all and decodes to
    None, which is the same "not reported" a provider without the product
    reports: the badge simply stays off.
    """
    return raw if type(raw) is int and raw >= 0 else None


def report_from_dict(data: Any) -> UsageReport | None:
    """Rebuild a report from a cached dict, or None when it no longer parses.

    Defensive on purpose: the cache outlives the process that wrote it, and a
    schema change between versions must read as a cache MISS — never an
    exception on the ``/usage`` path.
    """
    if not isinstance(data, dict):
        return None
    try:
        limits = [
            UsageLimit(
                id=str(limit["id"]),
                label=str(limit["label"]),
                amount=UsageAmount(**limit["amount"]),
                window=str(limit.get("window", "")),
                status=limit.get("status"),
                resets_at=limit.get("resets_at"),
                resets_at_ms=limit.get("resets_at_ms"),
                # ``or ""`` rather than a bare default, because a JSON ``null``
                # is PRESENT: ``str(None)`` would decode to the four character
                # string ``None`` and paint it as a tier — and, for ``detail``,
                # as a bogus annotation under a meter. Our own writer cannot emit
                # null (``asdict`` over a ``str`` field), so this only fires on a
                # hand-edited or foreign-written cache, which is exactly the row
                # a decoder must not trust.
                tier=str(limit.get("tier") or ""),
                shared=bool(limit.get("shared", False)),
                # Decoded explicitly like every other field: this rebuild is
                # field-by-field rather than ``UsageLimit(**limit)``, so a new
                # field omitted here is silently dropped on the CACHED path
                # while the live fetch still carries it — the annotation would
                # appear on a cold `/usage` and vanish on every warm one.
                detail=str(limit.get("detail") or ""),
                detail_hint=str(limit.get("detail_hint") or ""),
                # Old cache rows lack the additive fields: default to no paid
                # evidence, never turn a foreign truthy string into eligibility.
                paid_fallback=limit.get("paid_fallback") is True,
                available=(
                    limit.get("available") if isinstance(limit.get("available"), bool) else None
                ),
                supersedes_tiers=limit.get("supersedes_tiers") is True,
                unlimited=limit.get("unlimited") is True,
                quota_runout=valid_quota_runout(limit.get("quota_runout")),
            )
            for limit in data.get("limits", [])
        ]
        # Before paid metadata existed, this exact Anthropic row was emitted
        # ONLY by the enabled extra-usage parser. Migrate that known wire shape
        # here, not a generic suffix heuristic in routing. Disabled/malformed
        # rows remain non-payable alternatives, never conjunctive plan gates.
        if data.get("provider") == "anthropic":
            for raw, limit in zip(data.get("limits", []), limits):
                if limit.id != "anthropic:extra" or "paid_fallback" in raw:
                    continue
                if (
                    limit.amount.used_fraction is None
                    and (limit.amount.used is not None or limit.amount.limit is not None)
                    and limit.status != "disabled"
                ):
                    # Historical extra_usage scaled only the cap; spend scaled
                    # both. The wire carries neither producer nor precision, so
                    # even plausible values cannot prove which units were used.
                    # Invalidate the whole report: keeping the exhausted plan
                    # alone would still strand payable headroom. Cache miss
                    # refreshes where possible; unavailable refresh fails open.
                    return None
                limit.paid_fallback = True
                limit.supersedes_tiers = True
                fraction = limit.amount.fraction()
                limit.available = (
                    limit.amount.unit == "usd"
                    and limit.status in (None, "ok", "warning", "exhausted")
                    and fraction is not None
                    and math.isfinite(fraction)
                    and 0 <= fraction <= 1
                )
        raw_next = data.get("next_probe_at_ms")
        try:
            next_probe_at_ms = int(raw_next) if raw_next is not None else None
        except (TypeError, ValueError):
            next_probe_at_ms = None
        try:
            consecutive_failures = int(data.get("consecutive_failures") or 0)
        except (TypeError, ValueError):
            consecutive_failures = 0
        # Defensive on purpose: rows written before this field existed decode to
        # ``None``, and a hand-edited/hand-migrated payload must not make the
        # whole report unparseable -- an absent ref only loses the exact-ref
        # resolution, never the numbers.
        raw_ref = data.get("credential_ref")
        credential_ref = raw_ref.strip() if isinstance(raw_ref, str) and raw_ref.strip() else None
        raw_dead_reason = data.get("grant_dead_reason")
        grant_dead_reason = (
            raw_dead_reason.strip()
            if isinstance(raw_dead_reason, str) and raw_dead_reason.strip()
            else None
        )
        raw_dead_org = data.get("grant_dead_org_name")
        if isinstance(raw_dead_org, str) and raw_dead_org.strip():
            from local_operator.providers.oauth.callback_server import sanitize_org_name

            grant_dead_org_name = sanitize_org_name(raw_dead_org)
        else:
            grant_dead_org_name = None
        credential_invalid = bool(data.get("credential_invalid", False))
        return UsageReport(
            provider=str(data["provider"]),
            fetched_at=int(data.get("fetched_at", 0)),
            limits=limits,
            notes=data.get("notes"),
            identity=data.get("identity"),
            consecutive_failures=max(0, consecutive_failures),
            usage_unavailable=bool(data.get("usage_unavailable", False)),
            next_probe_at_ms=next_probe_at_ms,
            credential_invalid=credential_invalid,
            resets_available=_resets_available(data.get("resets_available")),
            credential_ref=credential_ref,
            grant_dead_reason=grant_dead_reason if credential_invalid else None,
            grant_dead_org_name=grant_dead_org_name if credential_invalid else None,
            spend_run_rate=SpendRunRate.from_dict(data.get("spend_run_rate")),
        )
    except Exception:  # noqa: BLE001 — a bad row is a miss, not a failure
        logger.debug("usage cache: unparseable report row dropped", exc_info=True)
        return None


def provider_cache_key(provider: str, account_fingerprint: str) -> str:
    """The cache key for one provider's full usage report set.

    ``account_fingerprint`` summarises WHICH accounts the row was fetched for
    (the sorted identity keys of the stored credentials, or a hash of the API
    key on the key route). Folding the account set into the key is what makes
    login/logout self-invalidating: the moment the set of logged-in accounts
    changes, the fingerprint changes, the old row stops matching, and the next
    read fetches fresh instead of rendering an account the user no longer owns
    (or hiding one they just added).
    """
    return f"{provider}:{account_fingerprint}"


def fingerprint_accounts(identities: list[str]) -> str:
    """A stable fingerprint for a set of account identities.

    Sorted so enumeration order (row id, round-robin) never changes the key —
    the same accounts must hit the same row no matter which session asks.
    """
    if not identities:
        return "none"
    joined = "\n".join(sorted(identities))
    return hashlib.sha256(joined.encode("utf-8", "replace")).hexdigest()[:16]


def account_backoff_ms(consecutive_failures: int) -> int:
    """Per-account cool-down after ``consecutive_failures`` misses.

    10 s, 20 s, 40 s, 80 s, 160 s, then the 5-minute cap. Indexed from the
    *new* failure count (1 after the first miss) so a single 429 does not
    immediately re-hit the same endpoint on the next warmer tick.
    """
    if consecutive_failures <= 0:
        return 0
    shift = min(consecutive_failures - 1, 16)
    return min(USAGE_ACCOUNT_BACKOFF_BASE_MS << shift, USAGE_ACCOUNT_BACKOFF_CAP_MS)


def credential_ref_for_row(row: Any) -> str:
    """The stable ref naming ONE stored credential row (see
    ``ProviderController._credential_ref``, which delegates here).

    Lives in this leaf module because two writers stamp it on cached reports --
    the panel's fetch and the routing preflight -- and the preflight's module
    (``model.configure``) is imported BY the controller, so it cannot import the
    controller back. One spelling, or a card's reset chip and the preflight's
    numbers beside it would name different logins.
    """
    identity_key = getattr(row, "identity_key", None)
    if isinstance(identity_key, str) and identity_key.strip():
        return identity_key.strip()
    return f"cred:{int(getattr(row, 'id', 0) or 0)}"


def report_identity_key(report: UsageReport) -> str:
    """Stable key for merging one account's last-good into the next payload.

    Identity is what the panel groups on and what the stored OAuth row
    already names; falling back to the provider keeps a lone API-key report
    mergeable when it has no email.
    """
    return (report.identity or report.provider or "").strip() or report.provider


def fingerprint_secret(secret: str) -> str:
    """Fingerprint for the API-key route: a hash of the key, never the key.

    The key bytes must not sit in the row's primary key (or the WAL) any
    longer than they must; a digest identifies the account just as well for
    cache-hit purposes.
    """
    return "key:" + hashlib.sha256(secret.encode("utf-8", "replace")).hexdigest()[:16]


#: The key segment that marks a per-account preflight row. Named so the reader
#: that walks a storage id's rows can exclude preflight rows by the same token
#: the writer used, rather than by a second spelling of ``":pf:"``.
PREFLIGHT_KEY_SEGMENT = ":pf:"


def account_preflight_key(storage_id: str, account_identity: str) -> str:
    """Cache key for ONE account's preflight usage probe.

    A namespace disjoint from the warmer's per-provider-set keys: the ``:pf:``
    segment appears in no ``provider_cache_key`` output, so a preflight row can
    never collide with a warmer row even when a provider has exactly one account
    (where ``fingerprint_accounts([id])`` would otherwise match). Kept separate on
    purpose — see the module note in the spec: the two subsystems cache different
    shapes (one account vs the full set) with different freshness policies, and the
    raw preflight fetch does not backfill ``UsageReport.identity``; the
    preflight stamps it (and ``credential_ref``) on the way into the row via
    :func:`leased_account_usage`, but a row written before that is attributable
    only through its key. (The warmer's set-row DOES carry
    ``identity`` per report; :meth:`UsageCacheStore.latest_account_report` is the
    read that slices it per account, and :data:`PREFLIGHT_KEY_SEGMENT` is how it
    tells the two namespaces apart.)

    ``account_identity`` is a NON-SECRET stable identifier (email, account id, or a
    ``fingerprint_secret`` digest for the API-key route — never a raw key or a
    rotating OAuth token). It is hashed again here so no identity string sits in
    the row's primary key, matching the warmer's discipline.
    """
    return f"{storage_id}{PREFLIGHT_KEY_SEGMENT}{fingerprint_accounts([account_identity])}"


class UsageCacheStore:
    """SQLite-backed shared usage cache; every method is exception-safe."""

    def __init__(
        self, db_path: str | Path | None = None, *, read_only: bool = False, wal_aware: bool = False
    ) -> None:
        if wal_aware and not read_only:
            raise ValueError("wal_aware requires read_only=True")
        self._db_path = Path(db_path) if db_path is not None else default_cache_path()
        # Cache the escaped SQLite read-only URI once (keyed on ``self._db_path``)
        # so ``_connect_routing_reader`` skips ``Path.absolute().as_uri()`` /
        # ``urllib.parse.quote`` on every connect.
        self._ro_uri_path: Path = self._db_path
        self._ro_uri: str = self._db_path.absolute().as_uri() + "?mode=ro"
        #: Identity of this process in lease rows, so a release only frees a
        #: lease THIS process took.
        self._holder = f"{os.getpid()}:{uuid.uuid4().hex[:8]}"
        #: Serializes every use of ``self._conn`` (and ``close()`` of it) between
        #: this store's threads; see :func:`_serialized`. Re-entrant because the
        #: heal path and ``write_failure`` nest.
        self._lock = threading.RLock()
        self._conn: sqlite3.Connection | None = None
        #: SQL-read-only: construction touches nothing and no database/schema
        #: is created. The default paired-phone display branch additionally uses
        #: immutable to avoid sidecars; wal_aware routing does NOT promise that
        #: stronger filesystem-write-free property (coordination may be needed).
        self._read_only = read_only
        # Display readers keep their immutable/no-sidecar contract. Routing
        # explicitly opts into SQL-read-only, committed-WAL visibility instead:
        # SQLite MAY create coordination sidecars, but never DB contents here.
        self._wal_aware = wal_aware
        self._routing_read_unavailable = False
        #: Quarantine-and-rebuild cycles done by THIS store (bounded, see
        #: :data:`USAGE_CACHE_MAX_HEALS`).
        self._heals = 0
        #: ``(st_dev, st_ino)`` of the file the writable connection opened, so a
        #: peer's quarantine-and-rebuild (a NEW inode at the same path) is noticed
        #: instead of this process quietly working in the moved-aside file.
        self._conn_identity: tuple[int, int] | None = None

    # -- connection ----------------------------------------------------------
    @_serialized
    def _connect(self) -> sqlite3.Connection | None:
        """Open (once) and return the connection, or None when unavailable.

        A cache that cannot open is a miss, not an application failure. Display
        consumers may refresh elsewhere; routing treats missing evidence as
        unknown and never starts a quota/network probe from this seam.
        """
        if self._wal_aware:
            if self._routing_read_unavailable:
                return None
            if self._conn is None:
                return self._connect_routing_reader()
        if self._conn is not None:
            if self._read_only or not self._file_replaced():
                return self._conn
            # A peer healed the file; drop our handle on the old inode and reopen.
            self._drop_connection()
        if self._read_only:
            # Read-only open: no mkdir, no O_CREAT, no WAL PRAGMA, no schema
            # DDL, no commit, no chmod — a phone GET must not write. An absent
            # database is an empty cache, not a file this path creates.
            #
            # ``immutable=1`` is load-bearing here, not merely tidy: a plain
            # ``mode=ro`` open still creates ``-wal``/``-shm`` sidecars beside
            # the database (measured: ``mode=ro`` added both; ``mode=ro&immutable=1``
            # added neither and still read every row). The sidecars are writes
            # the no-writes promise forbids, so this path opens immutable. The
            # tradeoff it accepts: immutable assumes the file will not change,
            # so it SKIPS an uncheckpointed WAL — a live writer's newest commits
            # can be invisible. For best-effort display that reads as a slightly
            # older cached value (never a wrong one), which is the right failure
            # direction for a phone route. This immutable branch must NEVER
            # supply routing evidence; that explicit opt-in returned above.
            if not self._db_path.exists():
                return None
            conn = None
            try:
                uri = f"file:{self._db_path}?mode=ro&immutable=1"
                conn = sqlite3.connect(
                    uri, timeout=5.0, uri=True, check_same_thread=not _SHARE_ACROSS_THREADS
                )
                # sqlite3.connect in ro mode still opens lazily; force a read
                # so a corrupt/foreign file fails HERE (=> unavailable) rather
                # than at the first query.
                conn.execute("SELECT 1 FROM sqlite_master LIMIT 1").fetchone()
                self._conn = conn
                return conn
            except Exception:  # noqa: BLE001 — read-only miss, never fatal
                logger.debug("usage cache: read-only open failed %s", self._db_path, exc_info=True)
                if conn is not None:
                    conn.close()
                return None
        try:
            conn = self._open_writable()
        except Exception as exc:  # noqa: BLE001 — cache unavailable = cache miss
            if not self._heal_if_corrupt(exc):
                logger.debug("usage cache: cannot open %s", self._db_path, exc_info=True)
                return None
            # The bad file is aside; one fresh attempt builds an empty cache.
            try:
                conn = self._open_writable()
            except Exception:  # noqa: BLE001 — still unavailable = cache miss
                logger.debug("usage cache: cannot open %s", self._db_path, exc_info=True)
                return None
        self._conn = conn
        self._conn_identity = self._file_identity()
        return conn

    def _file_identity(self) -> tuple[int, int] | None:
        try:
            st = os.stat(self._db_path)
        except OSError:
            return None
        return (st.st_dev, st.st_ino)

    def _file_replaced(self) -> bool:
        """True when the path no longer names the file this connection opened."""
        return self._conn_identity is not None and self._file_identity() != self._conn_identity

    @_serialized
    def _drop_connection(self) -> None:
        conn, self._conn = self._conn, None
        self._conn_identity = None
        if conn is not None:
            try:
                conn.close()
            except sqlite3.Error:
                logger.debug("usage cache: close failed", exc_info=True)

    def _open_writable(self) -> sqlite3.Connection:
        """Create/open the writable database (0600, WAL, schema); raises on failure."""
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        # Create the file 0600 BEFORE sqlite opens it (same rule as
        # auth.db): quota rows carry account identity, and the
        # connect-then-chmod pattern leaves a readable window.
        if not self._db_path.exists():
            fd = os.open(self._db_path, os.O_CREAT | os.O_WRONLY, 0o600)
            os.close(fd)
        conn = sqlite3.connect(
            str(self._db_path), timeout=5.0, check_same_thread=not _SHARE_ACROSS_THREADS
        )
        try:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA synchronous=NORMAL")
            conn.execute("PRAGMA busy_timeout=5000")
            conn.executescript(_SCHEMA)
            conn.commit()
        except BaseException:
            conn.close()
            raise
        for path in (
            self._db_path,
            self._db_path.with_suffix(self._db_path.suffix + "-wal"),
            self._db_path.with_suffix(self._db_path.suffix + "-shm"),
        ):
            try:
                os.chmod(path, 0o600)
            except OSError:
                pass
        return conn

    # -- corruption self-heal --------------------------------------------------
    @_serialized
    def _heal_if_corrupt(self, exc: BaseException) -> bool:
        """Quarantine the database when ``exc`` proves the FILE is corrupt.

        True means the bad file is now aside and the next :meth:`_connect`
        starts from an empty cache; the caller may retry once. Never raises.
        Read-only and WAL-aware stores promise to write nothing, so they only
        report unavailable.
        """
        if self._read_only or self._wal_aware or not is_corruption_error(exc):
            return False
        if self._heals >= USAGE_CACHE_MAX_HEALS:
            return False
        try:
            return self._quarantine_corrupt_db(exc)
        except Exception:  # noqa: BLE001 — healing is best-effort, never a new failure
            logger.debug("usage cache: quarantine failed", exc_info=True)
            return False

    def _db_is_corrupt(self) -> bool:
        """Fresh-connection verdict on the on-disk file: ``quick_check`` says damaged.

        A transient failure (locked/busy/I-O) is NOT corruption, so it answers
        False and nothing is moved.
        """
        if not self._db_path.exists():
            return False
        conn: sqlite3.Connection | None = None
        try:
            conn = sqlite3.connect(
                str(self._db_path), timeout=5.0, check_same_thread=not _SHARE_ACROSS_THREADS
            )
            rows = conn.execute("PRAGMA quick_check").fetchall()
        except Exception as exc:  # noqa: BLE001
            return is_corruption_error(exc)
        finally:
            if conn is not None:
                conn.close()
        return not (len(rows) == 1 and str(rows[0][0]).lower() == "ok")

    def _quarantine_corrupt_db(self, exc: BaseException) -> bool:
        """Keep the damaged files as ``.corrupt-<ts>``, clear the path, warn once.

        Serialised across processes by a ``flock`` on a sidecar lock file, and
        re-verified under the lock, so two sessions that notice the same damage
        at once cannot move a healthy file the first one just rebuilt.

        The evidence is COPIED before any connection is closed: closing the last
        WAL-mode connection checkpoints into the main file and deletes
        ``-wal``/``-shm``, which would alter exactly the bytes worth keeping.
        """
        lock_fd = self._acquire_heal_lock()
        if lock_fd is None:
            return False  # a peer is mid-heal and not finishing; try again later
        copies: list[Path] = []
        try:
            if not self._db_path.is_file():
                self._drop_connection()
                return False  # only ever a regular FILE is touched, never a directory
            quarantine = self._quarantine_path()
            for suffix in ("", "-wal", "-shm"):
                source = self._db_path.with_name(self._db_path.name + suffix)
                if source.is_file():
                    target = quarantine.with_name(quarantine.name + suffix)
                    shutil.copy2(source, target)
                    copies.append(target)
            self._drop_connection()
            if not self._db_is_corrupt():
                # A peer already healed it (or it was transient): keep nothing,
                # reconnect to whatever is on disk now.
                for copy in copies:
                    copy.unlink(missing_ok=True)
                return True
            for suffix in ("", "-wal", "-shm"):
                self._db_path.with_name(self._db_path.name + suffix).unlink(missing_ok=True)
            self._heals += 1
            logger.warning(
                "usage cache: %s was corrupt (%s); kept it as %s and rebuilt an empty "
                "cache. Cached quota numbers refill on the next refresh.",
                self._db_path,
                exc,
                quarantine,
            )
            return True
        finally:
            self._release_heal_lock(lock_fd)

    def _quarantine_path(self) -> Path:
        """A ``.corrupt-<ts>`` name no earlier quarantine already holds."""
        stamp = time.strftime("%Y%m%d-%H%M%S") + f"-{int(time.time() * 1000) % 1000:03d}"
        base = self._db_path.name + ".corrupt-" + stamp
        candidate = self._db_path.with_name(base)
        n = 1
        while any(
            candidate.with_name(candidate.name + suffix).exists() for suffix in ("", "-wal", "-shm")
        ):
            n += 1
            candidate = self._db_path.with_name(f"{base}-{n}")
        return candidate

    def _acquire_heal_lock(self) -> int | None:
        """Exclusive ``flock`` on ``<db>.heal.lock``, bounded wait.

        Returns the held fd; ``-1`` when no lock mechanism exists here (the
        ``quick_check`` re-verify still guards a healthy file); ``None`` when a
        peer held it past the wait, so the caller does not heal this time.
        """
        try:
            import fcntl
        except ImportError:  # pragma: no cover — Windows has no fcntl
            return -1
        try:
            fd = os.open(
                self._db_path.with_name(self._db_path.name + ".heal.lock"),
                os.O_CREAT | os.O_RDWR,
                0o600,
            )
        except OSError:
            return -1
        deadline = time.monotonic() + USAGE_CACHE_HEAL_LOCK_WAIT_S
        while True:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                return fd
            except BlockingIOError:
                if time.monotonic() >= deadline:
                    os.close(fd)
                    return None
                time.sleep(0.05)
            except OSError:
                os.close(fd)
                return -1

    @staticmethod
    def _release_heal_lock(fd: int | None) -> None:
        if fd is not None and fd >= 0:
            try:
                os.close(fd)  # closing drops the flock
            except OSError:
                pass

    def _connect_routing_reader(self) -> sqlite3.Connection | None:
        """Read committed quota evidence without borrowing display immutability.

        mode=ro prevents database creation/content writes, NOT all filesystem
        writes: SQLite may need WAL/SHM coordination files. No mkdir, schema,
        chmod, checkpoint, journal-mode change, immutable or nolock fallback is
        allowed. An unavailable cache means UNKNOWN, never an older main-file
        verdict; abandon failed reads until the ranking owner calls close().
        """
        conn: sqlite3.Connection | None = None
        try:
            if not self._db_path.is_file():
                self._routing_read_unavailable = True
                return None
            # Escape ?/#/spaces before appending URI flags. The routing path
            # must not reinterpret a legitimate explicit root as SQLite options.
            if self._ro_uri_path != self._db_path:
                self._ro_uri_path = self._db_path
                self._ro_uri = self._db_path.absolute().as_uri() + "?mode=ro"
            uri = self._ro_uri
            # This is synchronous optional ranking evidence, not a UI fetch:
            # never inherit the writer/display's multi-second busy allowance.
            # ``check_same_thread``: the AuthStore that owns this reader ranks
            # on a worker lane now (``_rows_in_selection_order``) and may close
            # it from the loop; see ``_SHARE_ACROSS_THREADS``.
            conn = sqlite3.connect(
                uri, timeout=0.05, uri=True, check_same_thread=not _SHARE_ACROSS_THREADS
            )
            conn.execute("PRAGMA query_only=ON")
            conn.execute("SELECT 1 FROM sqlite_master LIMIT 1").fetchone()
            self._conn = conn
            return conn
        except Exception:  # noqa: BLE001 — optional routing evidence stays unknown
            self._routing_read_unavailable = True
            if conn is not None:
                try:
                    conn.close()
                except sqlite3.Error:
                    logger.debug("usage cache: failed routing reader close", exc_info=True)
            logger.debug("usage cache: routing read-only open unavailable", exc_info=True)
            return None

    @_serialized
    def _abandon_routing_reader(self) -> None:
        """One failed query must not retry once for every account in a ranking."""
        if not self._wal_aware:
            return
        self._routing_read_unavailable = True
        conn, self._conn = self._conn, None
        if conn is not None:
            try:
                conn.close()
            except sqlite3.Error:
                logger.debug("usage cache: failed routing reader close", exc_info=True)

    @_serialized
    def close(self) -> None:
        # Drop the reference FIRST: on a sqlite build without serialized threads
        # the handle is bound to the thread that opened it (the auth lane's
        # worker), so a close from the loop raises ``ProgrammingError`` -- the
        # store must not be left holding a half-closed handle afterwards. The
        # deallocator closes the connection without that thread check.
        conn, self._conn = self._conn, None
        self._conn_identity = None
        # AuthStore closes its optional reader after each ranking. Retry a
        # temporary availability failure on the NEXT ranking, never per account.
        self._routing_read_unavailable = False
        if conn is not None:
            conn.close()

    @property
    def db_path(self) -> Path:
        """The database this store opens (read by the read-only seam)."""
        return self._db_path

    # -- read-only seam reads ------------------------------------------------
    @_serialized
    def read_only_available(self) -> bool:
        """True when a read-only handle opens AND the reports table has columns.

        The seam needs this because :meth:`get` collapses three different
        answers into ``None`` — key absent, table absent, payload unparseable —
        and the phone route must tell "nothing cached" (EMPTY) from "the cache
        could not be read" (UNAVAILABLE, which must never render as zero
        credits). A ``usage_reports`` table missing its key columns is the second
        case: the file opens but the SELECT would fail.
        """
        conn = self._connect()
        if conn is None:
            return False
        try:
            cols = {
                str(row[1]) for row in conn.execute("PRAGMA table_info(usage_reports)").fetchall()
            }
        except Exception:  # noqa: BLE001 — unreadable schema = unavailable
            return False
        return {"key", "payload", "expires_at_ms"}.issubset(cols)

    def read_only_sidecar_present(self) -> bool:
        """True when a ``-wal``/``-shm`` sidecar with unfrozen frames exists.

        The seam opens ``immutable=1`` to guarantee the no-write property, which
        means it CANNOT see an uncheckpointed WAL. A NON-EMPTY ``-wal`` is
        therefore the exact on-disk signal that the database it read may be
        behind: committed inserts/updates the reader will not see, and deletes it
        will still see. A zero-length ``-wal`` (the common idle state — measured
        on a live writer that had checkpointed) holds no frames and is NOT
        staleness.
        """
        if self._wal_aware:
            return False  # Not the immutable display snapshot's staleness signal.
        try:
            wal = self._db_path.with_suffix(self._db_path.suffix + "-wal")
            return wal.exists() and wal.stat().st_size > 0
        except OSError:
            return False

    def read_only_cached_at(self) -> int | None:
        """Epoch ms the on-disk database was last written, or ``None``.

        A freshness marker the phone can render. ``immutable`` reads the main
        file as of its mtime, so that timestamp is the honest "as of" for the
        payload this seam returns.
        """
        if self._wal_aware:
            return None  # Main-file mtime is not a WAL-aware snapshot timestamp.
        try:
            return int(self._db_path.stat().st_mtime * 1000)
        except OSError:
            return None

    @_serialized
    def read_reports_read_only(
        self, key: str, *, include_expired: bool = False, strict: bool = False
    ) -> tuple[bool, list[UsageReport]]:
        """``(readable, reports)`` for ``key`` on the read-only seam path.

        Unlike :meth:`get`, a read failure is NOT folded into an empty result:
        ``readable=False`` means the query failed or a stored payload would not
        decode, which the seam reports as UNAVAILABLE rather than as an absence
        of data. ``(True, [])`` is a genuinely absent key. ``strict=True`` also
        rejects a payload when ANY account row is undecodable; the default keeps
        the display seam's skip-bad-rows behavior for existing callers.
        """
        conn = self._connect()
        if conn is None:
            return False, []
        try:
            row = conn.execute(
                "SELECT payload, expires_at_ms FROM usage_reports WHERE key = ?", (key,)
            ).fetchone()
        except Exception:  # noqa: BLE001 — table/query failure = unavailable
            logger.debug("usage cache: read-only query failed", exc_info=True)
            return False, []
        if row is None:
            return True, []
        payload, expires_at_ms = row
        if not include_expired and int(expires_at_ms) <= self._now_ms():
            return True, []
        try:
            data = json.loads(payload)
        except Exception:  # noqa: BLE001 — unparseable row = unavailable
            return False, []
        if not isinstance(data, list):
            return False, []
        decoded = [report_from_dict(item) for item in data]
        if strict and any(report is None for report in decoded):
            return False, []
        reports = [report for report in decoded if report is not None]
        return True, reports

    @staticmethod
    def _now_ms() -> int:
        return int(time.time() * 1000)

    # -- reads ---------------------------------------------------------------
    @_serialized
    def get(self, key: str, *, include_expired: bool = False) -> list[UsageReport] | None:
        """The cached report list for ``key``, or None when absent/expired/bad.

        With ``include_expired`` this is the stale-serving half of the design:
        a row past its TTL is still the freshest answer on hand while a refresh
        is in flight elsewhere or has failed.
        """
        conn = self._connect()
        if conn is None:
            return None
        try:
            row = conn.execute(
                "SELECT payload, expires_at_ms FROM usage_reports WHERE key = ?", (key,)
            ).fetchone()
        except Exception as exc:  # noqa: BLE001
            logger.debug("usage cache: read failed", exc_info=True)
            self._abandon_routing_reader()
            self._heal_if_corrupt(exc)
            return None
        if row is None:
            return None
        payload, expires_at_ms = row
        if not include_expired and int(expires_at_ms) <= self._now_ms():
            return None
        try:
            data = json.loads(payload)
        except Exception:  # noqa: BLE001
            return None
        if not isinstance(data, list):
            return None
        reports = [report_from_dict(item) for item in data]
        reports = [report for report in reports if report is not None]
        return reports

    @_serialized
    def latest_account_report(self, storage_id: str, identities: set[str]) -> UsageReport | None:
        """The newest warmer-row report naming one of ``identities``, or None.

        Written for the first-resolve account pick
        (``AuthStore._cached_remaining_fraction``). The pick needs ONE
        account's numbers, and the preflight's per-account ``:pf:`` row only
        exists while ``retry.usageAwareFallback`` is on -- on the stock
        default the only rows in this cache are the warmer's per-provider-set
        payloads (``/usage`` and the TUI's background warm), each report of
        which carries ``identity``. Those rows are keyed by a fingerprint of
        the WHOLE account set plus any override/env key, which the store
        cannot rebuild without duplicating ``ProviderController
        ._account_fingerprint`` (and hashing API-key secrets on a read path).
        So instead of reconstructing the key, this scans every non-preflight
        row under ``storage_id`` -- the current fingerprint and any older one
        still inside :data:`USAGE_LAST_GOOD_RETENTION_MS` -- and returns the
        report with the newest ``fetched_at`` whose ``identity`` matches.
        Expiry is ignored on purpose: the pick applies its own age and
        window-reset policy, and a stale-but-recent answer beats none.

        ``identities`` is a SET because the label a report carries depends on
        which enumerator named the account (email, account id, identity
        key, or ``cred:<id>``); the caller passes every spelling it has.
        Exception-safe like every read here: any failure is a miss.
        """
        if not identities:
            return None
        conn = self._connect()
        if conn is None:
            return None
        prefix = f"{storage_id}:"
        try:
            # ``substr`` rather than ``LIKE``: a provider id is never going to
            # contain ``%``/``_``, but an exact prefix test needs no escaping
            # rule to stay correct if one ever does.
            rows = conn.execute(
                "SELECT key, payload FROM usage_reports WHERE substr(key, 1, ?) = ?",
                (len(prefix), prefix),
            ).fetchall()
        except Exception as exc:  # noqa: BLE001
            logger.debug("usage cache: account scan failed", exc_info=True)
            self._abandon_routing_reader()
            self._heal_if_corrupt(exc)
            return None
        newest: UsageReport | None = None
        for key, payload in rows:
            if PREFLIGHT_KEY_SEGMENT in str(key):
                continue
            try:
                data = json.loads(payload)
            except Exception:  # noqa: BLE001
                continue
            if not isinstance(data, list):
                continue
            for item in data:
                report = report_from_dict(item)
                if report is None or report.identity not in identities:
                    continue
                if newest is None or report.fetched_at > newest.fetched_at:
                    newest = report
        return newest

    @_serialized
    def expiry_ms(self, key: str) -> int | None:
        """When the cached row for ``key`` expires, or None when absent."""
        conn = self._connect()
        if conn is None:
            return None
        try:
            row = conn.execute(
                "SELECT expires_at_ms FROM usage_reports WHERE key = ?", (key,)
            ).fetchone()
        except Exception as exc:  # noqa: BLE001
            self._heal_if_corrupt(exc)
            return None
        return int(row[0]) if row is not None else None

    @_serialized
    def fetched_at_ms(self, key: str) -> int | None:
        """When the cached row for ``key`` was fetched, or None when absent.

        Unlike :meth:`get`, this answers for EMPTY rows too (a provider that
        legitimately reports no quota): the warmer asks "how old is the answer",
        and "no quota, checked a minute ago" IS an answer.
        """
        conn = self._connect()
        if conn is None:
            return None
        try:
            row = conn.execute(
                "SELECT fetched_at_ms FROM usage_reports WHERE key = ?", (key,)
            ).fetchone()
        except Exception as exc:  # noqa: BLE001
            self._heal_if_corrupt(exc)
            return None
        return int(row[0]) if row is not None else None

    # -- writes ----------------------------------------------------------------
    @_serialized
    def set(
        self,
        key: str,
        provider: str,
        reports: list[UsageReport],
        *,
        expires_at_ms: int,
    ) -> None:
        """Write one provider's report list, then opportunistically prune.

        A corrupt file is quarantined and the write retried ONCE against the
        rebuilt cache, so the report this call was handed is not lost with it.
        """
        for _attempt in range(2):
            conn = self._connect()
            if conn is None:
                return
            healed = self._write_row(conn, key, provider, reports, expires_at_ms)
            if not healed:
                return

    def _write_row(
        self,
        conn: sqlite3.Connection,
        key: str,
        provider: str,
        reports: list[UsageReport],
        expires_at_ms: int,
    ) -> bool:
        """One write attempt; True only when the file was corrupt and has been moved aside."""
        try:
            payload = json.dumps([report_to_dict(report) for report in reports])
            now = self._now_ms()
            fetched_at = max((report.fetched_at for report in reports), default=now)
            conn.execute(
                """
                INSERT INTO usage_reports (
                  key, provider, payload, fetched_at_ms, expires_at_ms, updated_at_ms
                )
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(key) DO UPDATE SET
                  provider = excluded.provider,
                  payload = excluded.payload,
                  fetched_at_ms = excluded.fetched_at_ms,
                  expires_at_ms = excluded.expires_at_ms,
                  updated_at_ms = excluded.updated_at_ms
                """,
                (key, provider, payload, fetched_at, expires_at_ms, now),
            )
            conn.commit()
            self._cleanup(conn, now)
        except Exception as exc:  # noqa: BLE001 — a failed write is a future miss
            logger.debug("usage cache: write failed", exc_info=True)
            return self._heal_if_corrupt(exc)
        return False

    @_serialized
    def write_failure(self, key: str, provider: str) -> list[UsageReport] | None:
        """Record a failed fetch; return the last good reports if any exist.

        The cool-down row keeps the failure warm briefly (no re-probe per
        keystroke) while the stale values stay servable — the caller renders
        the returned reports exactly as if they had been fetched.
        """
        last_good = self.get(key, include_expired=True)
        if last_good is not None:
            self.set(
                key,
                provider,
                last_good,
                expires_at_ms=self._now_ms() + USAGE_FAILURE_BACKOFF_MS,
            )
        return last_good

    @_serialized
    def invalidate(self, key: str) -> None:
        """Drop one provider's cached row so the next read re-fetches it.

        The account fingerprint in the key makes login/logout self-invalidating
        whenever the account SET changes, which covers a first login and a
        logout. It cannot cover re-authenticating an account that is already
        stored: providers whose identity key is a per-provider constant (kimi
        returns no account id, so the row is replaced in place) keep the same
        fingerprint, so the same key still matches and the row survives the one
        event that proves its contents wrong. That is how a ``sign-in expired``
        verdict outlived the ``/login`` it asked for.

        ``with conn:`` for the same reason ``_cleanup`` documents at length: a
        bare DELETE leaves sqlite's implicit transaction open and holds the WAL
        write lock against every other session until something commits.
        """
        conn = self._connect()
        if conn is None:
            return
        try:
            with conn:
                conn.execute("DELETE FROM usage_reports WHERE key = ?", (key,))
        except Exception as exc:  # noqa: BLE001 — a failed drop is a stale read, never fatal
            logger.debug("usage cache: invalidate failed", exc_info=True)
            self._heal_if_corrupt(exc)

    def _cleanup(self, conn: sqlite3.Connection, now_ms: int) -> None:
        """Drop rows whose retention has passed. Cheap: one indexed scan.

        ``with conn:`` is load-bearing, not style. Python's sqlite3 opens an
        implicit transaction on the first write and leaves it OPEN until
        something commits — so bare DELETEs here held the WAL write lock from
        one refresh to the next, and every OTHER session's cache call blocked
        for the full 5 s busy timeout and then failed: leases collapsed to
        "everyone fetches" and writes were silently lost, each stall freezing
        that session's whole TUI (these calls are synchronous inside async
        workers). The context manager commits on exit, releasing the lock the
        moment the pruning is done.
        """
        try:
            with conn:
                conn.execute(
                    "DELETE FROM usage_reports WHERE expires_at_ms < ?",
                    (now_ms - USAGE_LAST_GOOD_RETENTION_MS,),
                )
                conn.execute("DELETE FROM usage_fetch_leases WHERE expires_at_ms < ?", (now_ms,))
        except Exception as exc:  # noqa: BLE001
            self._heal_if_corrupt(exc)

    # -- leases ----------------------------------------------------------------
    @_serialized
    def try_lease(self, key: str, ttl_ms: int = USAGE_FETCH_LEASE_MS) -> bool:
        """Take the fetch lease for ``key`` if it is free (or expired).

        True means THIS process is the one that should fetch. False means a
        peer session already owns the refresh; the caller serves its stale row
        instead of joining the fan-out. The lease expires on its own, so a
        process that dies mid-fetch cannot strand the row forever.
        """
        conn = self._connect()
        if conn is None:
            # No shared coordination available: every process fetches. That is
            # the pre-cache behaviour, and correctness does not depend on the
            # lease — only efficiency does.
            return True
        now = self._now_ms()
        expires = now + ttl_ms
        try:
            # ONE atomic statement, judged by rowcount. A SELECT-then-INSERT
            # pair is not atomic here even inside `with conn:` — Python's
            # sqlite3 defers BEGIN until the first write, so two processes can
            # both read "no live lease" and both take it, precisely at the
            # synchronized-expiry moment the lease guards. The conditional
            # upsert moves the check into the same write: the UPDATE arm only
            # fires when the standing lease has expired, so exactly one
            # process's statement reports a changed row.
            with conn:
                cursor = conn.execute(
                    """
                    INSERT INTO usage_fetch_leases (key, holder, expires_at_ms)
                    VALUES (?, ?, ?)
                    ON CONFLICT(key) DO UPDATE SET
                      holder = excluded.holder,
                      expires_at_ms = excluded.expires_at_ms
                    WHERE usage_fetch_leases.expires_at_ms <= ?
                    """,
                    (key, self._holder, expires, now),
                )
            return cursor.rowcount > 0
        except Exception as exc:  # noqa: BLE001 — coordination failure = go fetch
            logger.debug("usage cache: lease failed", exc_info=True)
            self._heal_if_corrupt(exc)
            return True

    @_serialized
    def release_lease(self, key: str) -> None:
        """Free the lease if this process holds it (a fetch finished).

        Released rather than left to expire so the NEXT session to notice the
        stale row a moment later can refresh immediately instead of waiting out
        the lease TTL. Only the holder releases: freeing a peer's lease would
        re-open the very fan-out the lease prevents.
        """
        conn = self._connect()
        if conn is None:
            return
        try:
            with conn:
                conn.execute(
                    "DELETE FROM usage_fetch_leases WHERE key = ? AND holder = ?",
                    (key, self._holder),
                )
        except Exception as exc:  # noqa: BLE001
            logger.debug("usage cache: lease release failed", exc_info=True)
            self._heal_if_corrupt(exc)


async def leased_account_usage(
    store: "UsageCacheStore | None",
    key: str,
    provider: str,
    fetch: Callable[[], Awaitable["UsageReport | None"]],
    *,
    identity: str | None = None,
    credential_ref: str | None = None,
) -> "UsageReport | None":
    """One account's usage for a ROUTING decision: fetch live, but collapse a
    concurrent peer's duplicate fetch.

    Unlike the display read-through (:meth:`ProviderController._refresh_provider_usage`)
    this NEVER serves a fresh cached value on the fast path — a routing probe must be
    free to notice recovery/depletion on its own next boundary. The cache does exactly
    one job here: when a PEER process already holds the fetch lease for this account,
    this process serves the peer's last-good value instead of crossing the network for
    the identical answer (Anthropic/OpenAI rate-limit the usage endpoint per source IP,
    so a synchronized fan-out is how a routing check earns its own 429).

    Degrades to the pre-cache behaviour whenever coordination is unavailable: no store,
    or a lease it could not take with nothing on hand, means fetch live. ``fetch``
    returning ``None`` (transport/HTTP failure OR no quota) is passed through unchanged,
    so the caller's fail-open path is preserved exactly.

    ``identity``/``credential_ref`` name the account the row is keyed for and are
    stamped on a fetched report that lacks them, so the row is attributable by
    every reader that groups on them (the desktop panel's cards, reset chips),
    not only by one that can rebuild the hashed key.
    """
    if store is None:
        report = await fetch()
        if report is not None and not report.credential_ref and credential_ref:
            report.credential_ref = credential_ref
        if report is not None:
            try:
                attached = await asyncio.to_thread(
                    attach_quota_runout, [report], record_samples=True
                )
                report = attached[0] if attached else report
            except Exception:  # noqa: BLE001 — run-out hints must never fail routing
                logger.debug("quota run-out attach failed", exc_info=True)
        return report

    # The lease is contended only when a peer is mid-fetch. A free lease (the common
    # case, and ALWAYS the case in a single-process test) means: this process fetches.
    if not store.try_lease(key):
        # A peer owns the in-flight fetch; its result lands in this same row for the
        # next boundary. Serve what we have rather than doubling the network hit. With
        # nothing on hand (cold start) we cannot serve nothing — fetch live, matching
        # the controller's "the lease only protects a stale value" rule.
        #
        # The stale read lives HERE, not before the lease check, on purpose: the
        # free-lease fast path (the overwhelming majority of calls) never consumes
        # ``stale_report``, so reading it up front spent one SQLite query per probe
        # for nothing. Deferring it to the contended branch also reads a marginally
        # fresher row — any write the peer landed between here and the lease check.
        stale = store.get(key, include_expired=True)
        stale_report = stale[0] if stale else None
        if stale_report is not None:
            return refresh_cached_estimates([stale_report])[0]
        report = await fetch()
        if report is not None:
            if not report.credential_ref and credential_ref:
                report.credential_ref = credential_ref
            try:
                attached = await asyncio.to_thread(
                    attach_quota_runout, [report], record_samples=True
                )
                report = attached[0] if attached else report
            except Exception:  # noqa: BLE001 — run-out hints must never fail routing
                logger.debug("quota run-out attach failed", exc_info=True)
        return report

    try:
        report = await fetch()
        if report is not None:
            if identity and not report.identity:
                report.identity = identity
            if credential_ref and not report.credential_ref:
                report.credential_ref = credential_ref
            # Off-thread SQLite sample write (throttled per 45s per window) + O(ms)
            # pure estimate before caching so cached and live reads both carry it.
            # Read the prior cached row BEFORE store.set overwrites it so Schmitt
            # hysteresis sees the previous estimate on live polls. Fail-open locally:
            # preflight callers have no Try frame around this routing probe.
            prior_reports = store.get(key, include_expired=True)
            try:
                attached = await asyncio.to_thread(
                    attach_quota_runout,
                    [report],
                    record_samples=True,
                    previous_reports=prior_reports,
                )
                report = attached[0] if attached else report
            except Exception:  # noqa: BLE001 — run-out hints must never fail routing
                logger.debug("quota run-out attach failed", exc_info=True)
            store.set(
                key,
                provider,
                [report],
                expires_at_ms=store._now_ms() + USAGE_REPORT_TTL_MS,
            )
            return report
        # None = failure or genuinely-empty. Keep the last-good value servable to a
        # concurrent lease-loser under the short failure cool-down; return None so the
        # ROUTING caller fails open exactly as it does today.
        store.write_failure(key, provider)
        return None
    finally:
        store.release_lease(key)
