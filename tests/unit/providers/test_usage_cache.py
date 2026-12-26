"""The shared usage cache — TTL, stale serving, leases, and the wire format.

The cache is what makes `/usage` instant across every lop session on the
machine, so its contract is tested directly against a temp file: a fresh row
answers, an expired row does not (but stays servable), a lease serializes
refreshes, and a failure keeps the last good value readable.
"""

from __future__ import annotations

import time

import pytest

from local_operator.providers.usage import UsageAmount, UsageLimit, UsageReport
from local_operator.providers.usage_cache import (
    USAGE_ACCOUNT_BACKOFF_CAP_MS,
    USAGE_FAILURE_BACKOFF_MS,
    USAGE_LAST_GOOD_RETENTION_MS,
    UsageCacheStore,
    account_backoff_ms,
    account_preflight_key,
    fingerprint_accounts,
    fingerprint_secret,
    leased_account_usage,
    provider_cache_key,
    report_from_dict,
    report_to_dict,
)


def _report(provider: str = "anthropic", percent: float = 42.0) -> UsageReport:
    return UsageReport(
        provider=provider,
        fetched_at=int(time.time() * 1000),
        limits=[
            UsageLimit(
                id=f"{provider}:5h",
                label="5 hour",
                amount=UsageAmount(
                    used=percent, limit=100.0, used_fraction=percent / 100, unit="percent"
                ),
                window="5 hour",
                shared=True,
            )
        ],
        identity="me@example.com",
    )


@pytest.fixture
def cache(tmp_path):
    store = UsageCacheStore(tmp_path / "usage_cache.db")
    yield store
    store.close()


# -- wire format --------------------------------------------------------------
def test_report_round_trips_through_the_wire_format() -> None:
    report = _report()
    restored = report_from_dict(report_to_dict(report))
    assert restored is not None
    assert restored.provider == report.provider
    assert restored.fetched_at == report.fetched_at
    assert restored.identity == report.identity
    assert len(restored.limits) == 1
    limit = restored.limits[0]
    assert limit.id == "anthropic:5h"
    assert limit.amount.used_fraction == pytest.approx(0.42)
    assert limit.shared is True


def test_round_trip_keeps_a_limits_detail_line() -> None:
    """The decoder rebuilds a limit field by field rather than by splatting the
    dict, so a field it forgets is dropped on the CACHED path only: the credit
    split would show on a cold `/usage` and vanish on every warm one."""
    report = _report()
    report.limits[0].detail = "100.00 USD paid · 20.00 USD granted"
    report.limits[0].detail_hint = "Granted credit expires first; paid credit does not."
    restored = report_from_dict(report_to_dict(report))
    assert restored is not None
    assert restored.limits[0].detail == "100.00 USD paid · 20.00 USD granted"
    assert restored.limits[0].detail_hint == "Granted credit expires first; paid credit does not."


def test_usage_cache_store_round_trip_keeps_detail_hint_and_legacy_defaults(tmp_path) -> None:
    """The real SQLite cache (not just dict helpers) preserves ``detail_hint``
    on warm reads, and rows cached before the field existed decode as ``""``."""
    from local_operator.providers.usage_cache import UsageCacheStore

    store = UsageCacheStore(tmp_path / "usage_cache.db")
    key = account_preflight_key("anthropic", "account-detail-hint")
    report = _report()
    report.limits[0].detail = "~15,625–81,250 local messages"
    report.limits[0].detail_hint = "Rough estimate from OpenAI of message buying power."
    try:
        store.set(key, "anthropic", [report], expires_at_ms=store._now_ms() + 60_000)
        cached = store.get(key)
        assert cached is not None
        assert cached[0].limits[0].detail_hint == (
            "Rough estimate from OpenAI of message buying power."
        )

        # Simulate a pre-detail_hint cache row written by an older lop process.
        legacy = report_to_dict(report)
        for lim in legacy["limits"]:
            lim.pop("detail_hint")
        decoded = report_from_dict(legacy)
        assert decoded is not None
        assert decoded.limits[0].detail_hint == ""
    finally:
        store.close()


def test_a_null_decodes_as_absent_rather_than_as_the_word_none() -> None:
    """A JSON ``null`` is PRESENT, so ``limit.get(key, "")`` hands it to ``str()``
    and the four-character string ``None`` lands in the field — as a tier row, and
    as a bogus annotation line under a meter. Our own writer cannot emit null
    (``asdict`` over a ``str`` field), so this is the hand-edited or
    foreign-written row: exactly the row a decoder must not trust."""
    payload = report_to_dict(_report())
    payload["limits"][0]["detail"] = None
    payload["limits"][0]["detail_hint"] = None
    payload["limits"][0]["tier"] = None
    restored = report_from_dict(payload)
    assert restored is not None
    assert restored.limits[0].detail == ""
    assert restored.limits[0].detail_hint == ""
    assert restored.limits[0].tier == ""


def test_round_trip_keeps_the_reset_credit_count() -> None:
    """The decoder rebuilds the report field by field, so a field it forgets
    survives a COLD `/usage` and vanishes on every warm one -- the affordance
    would appear only until the cache answered. ``0`` is the sharp end: it means
    "the product exists, none left", and it must not collapse to the ``None``
    a provider without the product reports."""
    report = _report()
    report.resets_available = 2
    restored = report_from_dict(report_to_dict(report))
    assert restored is not None
    assert restored.resets_available == 2
    report.resets_available = 0
    restored = report_from_dict(report_to_dict(report))
    assert restored is not None
    assert restored.resets_available == 0


def test_round_trip_keeps_the_credential_ref() -> None:
    """Same field-by-field hazard as the credit count: a ref the decoder forgets
    would be present on a cold `/usage` and gone on every warm one, so a reset
    would resolve by a label two logins can share exactly when the cache answers.
    """
    report = _report()
    report.credential_ref = "acct-7"
    restored = report_from_dict(report_to_dict(report))
    assert restored is not None
    assert restored.credential_ref == "acct-7"


def test_a_row_written_before_the_ref_existed_decodes_to_none() -> None:
    """Rows already on disk predate the field, and a hand-migrated value must
    not make the report unparseable: an absent ref only loses exact-ref
    resolution (the panel then refuses an ambiguous label)."""
    payload = report_to_dict(_report())
    payload.pop("credential_ref")
    restored = report_from_dict(payload)
    assert restored is not None
    assert restored.credential_ref is None
    for junk in (42, "", "   ", {"x": 1}, None):
        payload["credential_ref"] = junk
        restored = report_from_dict(payload)
        assert restored is not None, junk
        assert restored.credential_ref is None, junk


def test_a_cached_row_written_before_the_field_existed_decodes_as_absent() -> None:
    payload = report_to_dict(_report())
    payload.pop("resets_available", None)
    restored = report_from_dict(payload)
    assert restored is not None
    assert restored.resets_available is None


@pytest.mark.parametrize("raw", ["2", 2.0, True, False, -1, {}, []])
def test_untrustworthy_cached_reset_counts_decode_as_absent(raw) -> None:
    """Same rule as the fetcher (``type(...) is int``): ``True`` is an int in
    Python, and an untrusted count reaches a control that SPENDS a credit."""
    payload = report_to_dict(_report())
    payload["resets_available"] = raw
    restored = report_from_dict(payload)
    assert restored is not None
    assert restored.resets_available is None


def test_report_from_dict_rejects_garbage_as_a_miss() -> None:
    # A schema change or a corrupt row must read as a cache MISS, never an
    # exception on the /usage path.
    assert report_from_dict(None) is None
    assert report_from_dict({"no": "provider"}) is None
    assert report_from_dict({"provider": "x", "limits": [{"id": "a"}]}) is None


# -- keys ---------------------------------------------------------------------
def test_cache_key_names_provider_and_account_set() -> None:
    fp = fingerprint_accounts(["a@x.com", "b@x.com"])
    assert provider_cache_key("anthropic", fp) == f"anthropic:{fp}"


def test_fingerprint_is_order_independent() -> None:
    # Enumeration order (row id, round-robin) must not change the key.
    assert fingerprint_accounts(["a", "b"]) == fingerprint_accounts(["b", "a"])
    assert fingerprint_accounts([]) == "none"


def test_account_backoff_doubles_then_caps() -> None:
    assert account_backoff_ms(0) == 0
    assert account_backoff_ms(1) == 10_000
    assert account_backoff_ms(2) == 20_000
    assert account_backoff_ms(3) == 40_000
    assert account_backoff_ms(4) == 80_000
    assert account_backoff_ms(5) == 160_000
    assert account_backoff_ms(8) == USAGE_ACCOUNT_BACKOFF_CAP_MS


def test_report_round_trip_keeps_per_account_failure_state() -> None:
    report = _report()
    report.consecutive_failures = 3
    report.usage_unavailable = True
    report.next_probe_at_ms = 1_700_000_000_000
    restored = report_from_dict(report_to_dict(report))
    assert restored is not None
    assert restored.consecutive_failures == 3
    assert restored.usage_unavailable is True
    assert restored.next_probe_at_ms == 1_700_000_000_000


def test_report_round_trip_keeps_the_dead_grant_verdict() -> None:
    """The panel reads cached rows, so a flag that did not survive the round
    trip would show the re-login note only in the session that first saw the
    refusal — and `usage unavailable` in every session after it."""
    report = _report()
    report.credential_invalid = True
    restored = report_from_dict(report_to_dict(report))
    assert restored is not None
    assert restored.credential_invalid is True


def test_a_row_written_before_the_flag_existed_reads_as_valid() -> None:
    """The cache outlives the version that wrote it: an older row must be a
    plain report, never a spurious "sign in again"."""
    data = report_to_dict(_report())
    data.pop("credential_invalid", None)
    restored = report_from_dict(data)
    assert restored is not None
    assert restored.credential_invalid is False


def test_invalidate_drops_the_row_so_the_next_read_refetches(tmp_path) -> None:
    """A re-login is the one event the account fingerprint cannot observe.

    Logging in again to an ALREADY-stored account leaves the account set (and
    so the cache key) identical, so without an explicit drop the row carrying
    a `credential_invalid` verdict outlives the login that disproved it.
    """
    store = UsageCacheStore(tmp_path / "usage.db")
    report = _report()
    report.credential_invalid = True
    store.set("kimi:fp", "kimi", [report], expires_at_ms=store._now_ms() + 300_000)
    assert store.get("kimi:fp") is not None

    store.invalidate("kimi:fp")
    assert store.get("kimi:fp", include_expired=True) is None
    # Idempotent: dropping an absent row is not an error.
    store.invalidate("kimi:fp")
    store.close()


def test_secret_fingerprint_never_contains_the_secret() -> None:
    fp = fingerprint_secret("sk-or-very-secret")
    assert "sk-or-very-secret" not in fp
    assert fingerprint_secret("sk-or-very-secret") == fp  # stable


# -- TTL and stale serving ----------------------------------------------------
def test_a_fresh_row_is_served_and_an_expired_one_is_not(cache) -> None:
    key = "anthropic:test"
    cache.set(key, "anthropic", [_report()], expires_at_ms=int(time.time() * 1000) + 60_000)
    assert cache.get(key) is not None

    cache.set(key, "anthropic", [_report()], expires_at_ms=int(time.time() * 1000) - 1)
    assert cache.get(key) is None
    # ...but stays servable as the stale fallback.
    assert cache.get(key, include_expired=True) is not None


def test_latest_account_report_slices_the_warmer_row_per_account(cache) -> None:
    """The first-resolve pick reads one account out of the per-provider-set
    payload: newest ``fetched_at`` among matching identities wins, rows of a
    different provider and ``:pf:`` preflight rows are ignored, and expiry
    does not matter (the caller applies its own age policy)."""
    now = int(time.time() * 1000)
    old_a = _report(percent=10.0)
    old_a.fetched_at = now - 60_000
    new_a = _report(percent=70.0)
    new_a.fetched_at = now - 1_000
    b = _report(percent=50.0)
    b.identity = "other@example.com"
    # Two fingerprints of the same provider (the account set changed once);
    # the older row is expired, which must not hide it.
    cache.set(
        provider_cache_key("anthropic", "fp-old"), "anthropic", [old_a, b], expires_at_ms=now - 1
    )
    cache.set(
        provider_cache_key("anthropic", "fp-new"), "anthropic", [new_a], expires_at_ms=now + 60_000
    )
    # Same identity under another provider must not bleed across.
    stray = _report(provider="openai", percent=99.0)
    stray.fetched_at = now
    cache.set(provider_cache_key("openai", "fp"), "openai", [stray], expires_at_ms=now + 60_000)
    # A preflight row under the anthropic prefix carrying the identity.
    pf = _report(percent=99.0)
    pf.fetched_at = now
    cache.set(
        account_preflight_key("anthropic", "me@example.com"),
        "anthropic",
        [pf],
        expires_at_ms=now + 60_000,
    )

    found = cache.latest_account_report("anthropic", {"me@example.com"})
    assert found is not None
    assert found.fetched_at == new_a.fetched_at
    assert found.limits[0].amount.used_fraction == 0.7
    other = cache.latest_account_report("anthropic", {"other@example.com", "cred:9"})
    assert other is not None and other.identity == "other@example.com"
    assert cache.latest_account_report("anthropic", {"nobody@example.com"}) is None
    assert cache.latest_account_report("anthropic", set()) is None


def test_expiry_ms_reports_the_rows_ttl(cache) -> None:
    key = "anthropic:test"
    assert cache.expiry_ms(key) is None
    expires = int(time.time() * 1000) + 60_000
    cache.set(key, "anthropic", [_report()], expires_at_ms=expires)
    assert cache.expiry_ms(key) == expires


def test_multiple_reports_round_trip_as_one_row(cache) -> None:
    # A provider with two accounts stores BOTH reports under one key.
    key = "anthropic:two"
    reports = [_report(percent=10.0), _report(percent=90.0)]
    cache.set(key, "anthropic", reports, expires_at_ms=int(time.time() * 1000) + 60_000)
    restored = cache.get(key)
    assert restored is not None
    assert len(restored) == 2
    assert restored[0].limits[0].amount.used == 10.0
    assert restored[1].limits[0].amount.used == 90.0


# -- failure fallback ----------------------------------------------------------
def test_write_failure_keeps_the_last_good_value_readable(cache) -> None:
    key = "anthropic:test"
    cache.set(key, "anthropic", [_report()], expires_at_ms=int(time.time() * 1000) + 60_000)
    # Expire it, then record a failure: the stale value must come back with a
    # short cool-down so a blip does not blank the report.
    cache.set(key, "anthropic", [_report()], expires_at_ms=int(time.time() * 1000) - 1)
    last_good = cache.write_failure(key, "anthropic")
    assert last_good is not None
    # Fresh again (within the backoff window).
    assert cache.get(key) is not None
    assert cache.expiry_ms(key) is not None
    assert cache.expiry_ms(key) <= int(time.time() * 1000) + USAGE_FAILURE_BACKOFF_MS + 5


def test_write_failure_with_no_history_returns_none(cache) -> None:
    assert cache.write_failure("anthropic:never", "anthropic") is None


# -- leases ---------------------------------------------------------------------
def test_the_fetch_lease_serializes_concurrent_refreshers(cache) -> None:
    key = "anthropic:test"
    assert cache.try_lease(key) is True
    # A second refresher in the same window loses the lease.
    other = UsageCacheStore(cache._db_path)
    try:
        assert other.try_lease(key) is False
    finally:
        other.close()
    # Releasing hands it back.
    cache.release_lease(key)
    assert other.try_lease(key) is True


def test_an_expired_lease_can_be_retaken(cache) -> None:
    key = "anthropic:test"
    assert cache.try_lease(key, ttl_ms=1) is True
    time.sleep(0.01)
    other = UsageCacheStore(cache._db_path)
    try:
        assert other.try_lease(key) is True
    finally:
        other.close()


def test_only_the_holder_releases_a_lease(cache, tmp_path) -> None:
    key = "anthropic:test"
    assert cache.try_lease(key) is True
    other = UsageCacheStore(cache._db_path)
    try:
        # The non-holder's release must not free the holder's lease.
        other.release_lease(key)
        assert other.try_lease(key) is False
    finally:
        other.close()


# -- degradation ----------------------------------------------------------------
def test_an_unopenable_cache_is_a_miss_not_an_error(tmp_path) -> None:
    # Point at a path that cannot be a database (a directory). Every operation
    # degrades to the uncached behaviour instead of raising.
    store = UsageCacheStore(tmp_path / "a_directory")
    (tmp_path / "a_directory").mkdir(exist_ok=True)
    assert store.get("k") is None
    store.set("k", "anthropic", [_report()], expires_at_ms=int(time.time() * 1000) + 1000)
    assert store.try_lease("k") is True  # no coordination, fetch anyway
    store.close()


def test_retention_prunes_only_rows_past_the_last_good_window(cache) -> None:
    key = "anthropic:old"
    # A row expired longer than the retention bound is dropped on the next write.
    ancient = int(time.time() * 1000) - USAGE_LAST_GOOD_RETENTION_MS - 60_000
    cache.set(key, "anthropic", [_report()], expires_at_ms=ancient)
    cache.set(
        "anthropic:other", "anthropic", [_report()], expires_at_ms=int(time.time() * 1000) + 60_000
    )
    assert cache.get(key, include_expired=True) is None
    assert cache.get("anthropic:other") is not None


def test_a_write_leaves_no_open_transaction_behind(cache) -> None:
    """`set()`'s pruning DELETEs must commit. sqlite3 opens an implicit
    transaction on the first write and leaves it OPEN until something commits;
    the bare cleanup DELETEs held the WAL write lock from one refresh to the
    next, so every other session's cache call blocked for the full 5s busy
    timeout and then failed — leases collapsed and writes were silently lost,
    each stall freezing that session's whole TUI."""
    cache.set("k", "p", [_report()], expires_at_ms=int(time.time() * 1000) + 60_000)
    assert cache._connect() is not None
    assert not cache._conn.in_transaction, "cleanup left the write lock held"

    # And the practical consequence: a SECOND connection's lease and write are
    # immediate, not a 5-second busy-timeout stall.
    other = UsageCacheStore(cache._db_path)
    try:
        start = time.perf_counter()
        assert other.try_lease("k2") is True
        other.set("k3", "p", [_report()], expires_at_ms=int(time.time() * 1000) + 60_000)
        elapsed = time.perf_counter() - start
        assert elapsed < 1.0, f"peer session blocked {elapsed:.1f}s on the cache"
        assert other.get("k3") is not None, "peer write was silently lost"
    finally:
        other.close()


# -- preflight read-through (leased_account_usage) ----------------------------
# The routing helper is deliberately NOT the display read-through: it fetches
# live on every fast path (so a boundary can notice recovery/depletion) and only
# uses the lease to divert a concurrent PEER process that would otherwise
# duplicate the same account's fetch and earn the endpoint a per-source-IP 429.
# These tests pin exactly that contract. See docs/specs/preflight-usage-cache.md.


@pytest.mark.asyncio
async def test_preflight_lease_loser_serves_stale_without_a_network_fetch(tmp_path) -> None:
    """Fan-out collapse (the headline proof): 2 processes, 2 preflights, 1 fetch.

    Process A holds the account's fetch lease (mid-fetch). Process B's preflight
    must serve A's last-good row instead of crossing the network for the identical
    answer — the whole point of the ``:pf:`` lease.
    """
    db = tmp_path / "usage_cache.db"
    store_a = UsageCacheStore(db)
    store_b = UsageCacheStore(db)
    key = account_preflight_key("anthropic", "account-a")
    report_a = _report(percent=10.0)
    report_b = _report(percent=90.0)
    calls: list[str] = []

    async def fetch():
        calls.append("net")
        return report_b

    try:
        # A stale row A already wrote, and A holding the lease (mid-fetch).
        store_a.set(key, "anthropic", [report_a], expires_at_ms=store_a._now_ms() - 1)
        assert store_a.try_lease(key) is True

        served = await leased_account_usage(store_b, key, "anthropic", fetch)

        assert served is not None
        assert served.limits[0].amount.used == report_a.limits[0].amount.used  # stale served
        assert calls == []  # network NOT crossed by the lease-loser
    finally:
        store_a.close()
        store_b.close()


@pytest.mark.asyncio
async def test_preflight_free_lease_fetches_writes_and_releases(tmp_path) -> None:
    """The common (single-process) case: a free lease always fetches live, caches
    the result, and releases the lease so the next boundary can re-probe."""
    store = UsageCacheStore(tmp_path / "usage_cache.db")
    key = account_preflight_key("anthropic", "account-a")
    report = _report(percent=42.0)
    calls: list[str] = []

    async def fetch():
        calls.append("net")
        return report

    try:
        served = await leased_account_usage(store, key, "anthropic", fetch)

        assert served is report
        assert calls == ["net"]
        cached = store.get(key)
        assert cached is not None and cached[0].limits[0].amount.used == 42.0
        # Lease was released, not left to expire — the next boundary can fetch.
        assert store.try_lease(key) is True
    finally:
        store.close()


@pytest.mark.asyncio
async def test_preflight_write_carries_the_accounts_identity_and_credential_ref(tmp_path) -> None:
    """A preflight row names the account it measured, in the report itself.

    The raw fetch backfills neither field, so a row written untagged could only
    be attributed through its hashed key -- and every reader that groups on
    ``identity`` (the desktop panel's cards, reset chips keyed on
    ``credential_ref``) saw a nameless report it could not place.
    """
    store = UsageCacheStore(tmp_path / "usage_cache.db")
    key = account_preflight_key("anthropic", "b@example.com")
    fetched = _report(percent=63.0)
    fetched.identity = None  # what ``fetch_usage`` hands back

    async def fetch():
        return fetched

    try:
        served = await leased_account_usage(
            store,
            key,
            "anthropic",
            fetch,
            identity="b@example.com",
            credential_ref="acct-b",
        )

        assert served is not None
        assert (served.identity, served.credential_ref) == ("b@example.com", "acct-b")
        cached = store.get(key)
        assert cached is not None
        assert (cached[0].identity, cached[0].credential_ref) == ("b@example.com", "acct-b")
    finally:
        store.close()


@pytest.mark.asyncio
async def test_preflight_keys_isolate_accounts_and_avoid_the_warmer_namespace(
    tmp_path,
) -> None:
    """Per-account isolation: two accounts get disjoint ``:pf:`` keys, each
    returning its OWN report — the namespace, not ``UsageReport.identity`` (which
    the raw preflight fetch never backfills), is what separates accounts. And the
    keys never collide with the warmer's per-provider-set rows."""
    db = tmp_path / "usage_cache.db"
    holder = UsageCacheStore(db)  # holds each account's lease → forces stale serving
    reader = UsageCacheStore(db)
    key_a = account_preflight_key("anthropic", "account-a")
    key_b = account_preflight_key("anthropic", "account-b")
    report_a = _report(percent=11.0)
    report_b = _report(percent=22.0)

    async def _fail():  # must never run: both are lease-losers with stale on hand
        raise AssertionError("lease-loser crossed the network")

    try:
        # Distinct namespace: contains ":pf:" and differs from the warmer's key.
        assert ":pf:" in key_a and ":pf:" in key_b
        assert key_a != key_b
        warmer_key = provider_cache_key("anthropic", fingerprint_accounts(["account-a"]))
        assert key_a != warmer_key

        reader.set(key_a, "anthropic", [report_a], expires_at_ms=reader._now_ms() - 1)
        reader.set(key_b, "anthropic", [report_b], expires_at_ms=reader._now_ms() - 1)
        assert holder.try_lease(key_a) is True
        assert holder.try_lease(key_b) is True

        served_a = await leased_account_usage(reader, key_a, "anthropic", _fail)
        served_b = await leased_account_usage(reader, key_b, "anthropic", _fail)

        assert served_a is not None and served_a.limits[0].amount.used == 11.0
        assert served_b is not None and served_b.limits[0].amount.used == 22.0
    finally:
        holder.close()
        reader.close()


@pytest.mark.asyncio
async def test_preflight_lease_loser_with_no_stale_fetches_live(tmp_path) -> None:
    """A cold start: the lease is held by a peer but no row exists. The loser
    cannot serve nothing, so it fetches live — matching the pre-cache behaviour."""
    db = tmp_path / "usage_cache.db"
    holder = UsageCacheStore(db)
    loser = UsageCacheStore(db)
    key = account_preflight_key("anthropic", "account-a")
    report = _report(percent=7.0)
    calls: list[str] = []

    async def fetch():
        calls.append("net")
        return report

    try:
        assert holder.try_lease(key) is True  # peer mid-fetch, nothing cached yet
        served = await leased_account_usage(loser, key, "anthropic", fetch)

        assert served is report
        assert calls == ["net"]
    finally:
        holder.close()
        loser.close()


@pytest.mark.asyncio
async def test_preflight_fails_open_when_the_cache_is_unavailable() -> None:
    """No store means the pre-cache behaviour: fetch live and pass the result
    through unchanged, including a ``None`` the routing caller fails open on."""
    calls: list[str] = []

    async def fetch_ok():
        calls.append("net")
        return _report(percent=3.0)

    async def fetch_none():
        calls.append("net")
        return None

    served = await leased_account_usage(None, "k", "anthropic", fetch_ok)
    assert served is not None and served.limits[0].amount.used == 3.0

    served_none = await leased_account_usage(None, "k", "anthropic", fetch_none)
    assert served_none is None
    assert calls == ["net", "net"]


@pytest.mark.asyncio
async def test_preflight_none_result_preserves_last_good_and_fails_open(tmp_path) -> None:
    """A ``None`` fetch (transport failure OR genuinely-empty) returns ``None`` so
    the routing caller fails open, while the last-good row stays servable to a
    concurrent lease-loser under the write_failure cool-down."""
    store = UsageCacheStore(tmp_path / "usage_cache.db")
    key = account_preflight_key("anthropic", "account-a")
    good = _report(percent=50.0)

    async def fetch_none():
        return None

    try:
        store.set(key, "anthropic", [good], expires_at_ms=store._now_ms() + 60_000)
        served = await leased_account_usage(store, key, "anthropic", fetch_none)

        assert served is None  # caller fails open
        # Last-good survives (write_failure re-wrote it under the short cool-down).
        retained = store.get(key, include_expired=True)
        assert retained is not None and retained[0].limits[0].amount.used == 50.0
    finally:
        store.close()


def test_paid_metadata_cache_roundtrip_and_legacy_defaults() -> None:
    from local_operator.providers.usage import (
        UsageAmount,
        UsageLimit,
        UsageReport,
        usage_health,
    )
    from local_operator.providers.usage_cache import report_from_dict, report_to_dict

    report = UsageReport(
        provider="openai",
        limits=[
            UsageLimit(
                "openai:credits",
                "Credits",
                UsageAmount(remaining=61899.95877, unit="credits"),
                paid_fallback=True,
                available=True,
                unlimited=False,
            ),
        ],
    )
    encoded = report_to_dict(report)
    decoded = report_from_dict(encoded)
    assert decoded is not None and decoded == report
    assert usage_health(decoded, "gpt-codex").state == "healthy"
    assert usage_health(decoded, "gpt-codex").remaining_fraction is None
    for field in ("paid_fallback", "available", "supersedes_tiers", "unlimited", "detail_hint"):
        encoded["limits"][0].pop(field)
    legacy = report_from_dict(encoded)
    assert legacy is not None
    assert legacy.limits[0].paid_fallback is False
    assert legacy.limits[0].detail_hint == ""
    assert usage_health(legacy, "gpt-codex").state == "unknown"


@pytest.mark.parametrize(
    "plan,paid,status,expected",
    [
        (1, 0.25, None, "healthy"),
        (0.25, 1, None, "healthy"),
        (1, 0.25, "disabled", "depleted"),
        (1, None, None, "depleted"),
    ],
)
def test_legacy_anthropic_paid_semantic_migration(plan, paid, status, expected) -> None:
    from local_operator.providers.usage import usage_health
    from local_operator.providers.usage_cache import report_from_dict

    report = report_from_dict(
        {
            "provider": "anthropic",
            "limits": [
                {
                    "id": "anthropic:7d",
                    "label": "Plan",
                    "amount": {"used_fraction": plan},
                    "shared": True,
                },
                {
                    "id": "anthropic:extra",
                    "label": "Extra",
                    "amount": {"used_fraction": paid, "unit": "usd"},
                    "status": status,
                },
            ],
        }
    )
    assert report is not None
    assert usage_health(report, "claude-opus").state == expected


@pytest.mark.parametrize("used,expected", [(12.5, "healthy"), (100, "depleted")])
def test_new_paid_wire_preserves_amount_health(used, expected) -> None:
    from local_operator.providers.usage import (
        UsageAmount,
        UsageLimit,
        UsageReport,
        usage_health,
    )
    from local_operator.providers.usage_cache import report_from_dict, report_to_dict

    report = UsageReport(
        provider="anthropic",
        limits=[
            UsageLimit("anthropic:7d", "Plan", UsageAmount(used_fraction=1), shared=True),
            UsageLimit(
                "anthropic:extra",
                "Extra",
                UsageAmount(used=used, limit=100),
                paid_fallback=True,
                available=True,
                supersedes_tiers=True,
            ),
        ],
    )
    decoded = report_from_dict(report_to_dict(report))
    assert decoded is not None
    assert usage_health(decoded, "claude-opus").state == expected


def test_openrouter_credits_cache_roundtrip_and_last_good_on_failure(
    cache: UsageCacheStore,
) -> None:
    now = int(time.time() * 1000)
    report = UsageReport(
        provider="openrouter",
        fetched_at=now,
        identity="user_123",
        limits=[
            UsageLimit(
                id="openrouter:balance",
                label="Credits balance",
                amount=UsageAmount(used=25.75, limit=100.5, remaining=74.75, unit="usd"),
                window="lifetime",
                detail="$74.75 available · $10.00 grant credit left",
            ),
            UsageLimit(
                id="openrouter:credits",
                label="Key limit",
                amount=UsageAmount(used=12.0, limit=50.0, remaining=38.0, unit="usd"),
                window="weekly",
                resets_at_ms=now + 3 * 86_400_000,
            ),
        ],
    )
    key = "openrouter-cache-roundtrip-test"
    cache.set(key, "openrouter", [report], expires_at_ms=now + 60_000)

    cached = cache.get(key)
    assert cached is not None and len(cached) == 1
    got = cached[0]
    assert got.identity == "user_123"
    assert [lim.id for lim in got.limits] == ["openrouter:balance", "openrouter:credits"]
    assert got.limits[0].amount.remaining == pytest.approx(74.75)
    assert got.limits[0].detail == report.limits[0].detail
    assert got.limits[1].window == "weekly"
    assert got.limits[1].resets_at_ms == report.limits[1].resets_at_ms

    # A transient /key outage (write_failure) keeps serving last-good numbers.
    cache.set(key, "openrouter", [report], expires_at_ms=now - 1)
    last_good = cache.write_failure(key, "openrouter")
    assert last_good is not None
    assert last_good[0].limits[0].amount.remaining == pytest.approx(74.75)
    assert cache.get(key) is not None
