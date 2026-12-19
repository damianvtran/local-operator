"""Cached quota inputs and additive provider-limit incident evidence.

The verdict policy stays in :mod:`local_operator.providers.quota_notice`. This
module owns the local-only gathering seams shared by the desktop route, TUI,
and incident writer. It never refreshes usage, probes Radient, or renders a
row. In particular, incident metadata is collected while journalling, never
while a historical transcript row is displayed.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import TYPE_CHECKING, Any

from local_operator.providers.quota_notice import evaluate_quota_notice
from local_operator.providers.registry import (
    credential_provider_id,
    get_provider_definition,
    provider_brand,
    resolve_env_key,
)

if TYPE_CHECKING:  # pragma: no cover - import weight guard, not a behaviour
    from local_operator.harness.types import ProviderFailure
    from local_operator.providers.controller import CatalogueEntry, ProviderController
    from local_operator.providers.radient_recovery import RecoveryFacts
    from local_operator.providers.usage import UsageReport


def quota_model_entry(
    controller: "ProviderController", provider: str, model_id: str
) -> "CatalogueEntry | None":
    """Return the pair's cached-listing row, then its registry fallback.

    Aggregators keep quoted free-model prices only in the cached listing, so
    ``entry_for`` alone would miss the verdict's free-model suppression. The
    listing read is synchronous and network-free; a broken frame falls back to
    the registry row just as it did on the desktop and TUI paths. Both branches
    preserve the pricing contract: a stated zero is exactly ``0.0`` and an
    unreported price remains the unknown ``-1``, never an invented free row.
    """
    strict = bool(getattr(controller, "_strict_reads", False))
    try:
        rows = controller.initial_catalogue()
    except Exception:  # noqa: BLE001 — a broken frame falls back to the registry row
        if strict:
            raise
        rows = []
    matches = [row for row in rows if row.provider == provider and row.model_id == model_id]
    if strict and len(matches) > 1:
        raise ValueError("ambiguous cached model-entry evidence")
    if matches:
        return matches[0]
    return controller.entry_for(provider, model_id)


def quota_api_key_present(controller: "ProviderController", provider: str) -> bool:
    """Whether a non-OAuth API key exists, conservatively answering unreadable.

    This is the mixed-credential input to ``evaluate_quota_notice``, not a
    credential resolution. In particular, ``get_api_key`` would mistake an
    OAuth access token for a second API-key route. An unreadable environment
    or store answers ``True`` because absence is the half a definite verdict
    needs; uncertainty must suppress a specific limit claim. Encrypted-secret
    store provider rows are deliberately not consulted because reading them
    can start a broker from this local evidence path.
    """
    strict = bool(getattr(controller, "_strict_reads", False))
    try:
        env_key = resolve_env_key(provider)
        if strict and env_key is not None and not isinstance(env_key, str):
            raise ValueError("ambiguous environment-key evidence")
        if env_key:
            return True
    except Exception:  # noqa: BLE001 — an unreadable env answer cannot prove absence
        if strict:
            raise
        return True
    try:
        if strict:
            rows = controller.credential_rows_for_evidence(credential_provider_id(provider))
        else:
            # Desktop/TUI facades predate the incident-only strict helper.
            rows = controller.auth_store.list_credentials(credential_provider_id(provider))
    except Exception:  # noqa: BLE001 — unreadable store cannot prove the absence
        if strict:
            raise
        return True
    return any(getattr(row, "credential_type", None) == "api_key" for row in rows)


def cached_radient_facts(provider: str, *, strict: bool = False) -> "RecoveryFacts | None":
    """Return only Radient facts a previous probe cached; never probe here.

    The verdict classifies from these facts, never from sentence text. ``None``
    means only a probe could answer, so the verdict's neutral Radient rendering
    stands rather than a guessed verification state.
    """
    try:
        if credential_provider_id(provider) != "radient":
            return None
        from local_operator.providers.radient_recovery import recovery_facts_cached

        return recovery_facts_cached()
    except Exception:  # noqa: BLE001 — an unreadable Radient read degrades to neutral
        if strict:
            raise
        return None


def _cached_report_providers_match(reports: list["UsageReport"], storage_provider: str) -> bool:
    """Whether every payload canonically names this non-passive incident provider."""
    from local_operator.providers.usage import PASSIVE_USAGE_PROVIDERS

    for report in reports:
        payload_provider = report.provider
        if not isinstance(payload_provider, str) or not payload_provider.strip():
            return False
        if get_provider_definition(payload_provider) is None:
            return False
        canonical = credential_provider_id(payload_provider)
        if canonical != storage_provider or canonical in PASSIVE_USAGE_PROVIDERS:
            return False
    return True


def _exact_account_identities(reports: list["UsageReport"], expected: list[str]) -> bool:
    """Whether stored OAuth accounts and reports map one-to-one, without blanks."""
    if not expected or len(reports) != len(expected):
        return False
    if any(not isinstance(identity, str) or not identity.strip() for identity in expected):
        return False
    report_ids: list[str] = []
    for report in reports:
        identity = report.identity
        if not isinstance(identity, str) or not identity.strip():
            return False
        report_ids.append(identity)
    return (
        len(set(expected)) == len(expected)
        and len(set(report_ids)) == len(report_ids)
        and set(report_ids) == set(expected)
    )


def build_provider_limit_metadata(
    *,
    raw: str,
    incident_category: str,
    provider: str,
    model_id: str,
    auth_store: Any | None,
    observed_at_ms: int,
    provider_failure: "ProviderFailure | None" = None,
) -> dict[str, Any] | None:
    """Build versioned evidence for one explicitly attributed incident.

    Direct typed billing evidence needs no account read and is the ONLY source
    of balance/Radient metadata. Cached evidence is intentionally limited to
    NON-PASSIVE STORED-OAUTH SUBSCRIPTION verdicts from the active session's
    committed cache. Passive providers return before any controller, cache,
    account, catalogue, or secret read. Every payload provider must be a
    nonblank valid definition canonicalizing to the SAME non-passive storage ID
    (canonical aliases are allowed). Expected identities must be nonempty and
    unique, with exactly one unique, nonblank report identity per expected
    account; API-key-only, environment-only, cached balance/Radient, healthy,
    unknown, stale, incomplete, mixed-credential, unreadable, and unattributed
    cases return ``None``. Cached subscription output requires
    ``limit_reached`` plus a finite reset strictly after the failure. Existing
    pairing checks remain in force, and every ambiguous case is omitted.

    ``auth_store`` belongs to the session and is deliberately NOT closed here.
    The controller and its new WAL-aware, SQL-read-only cache handle are opened
    and closed inside this function. ``mode=ro`` sees the latest committed WAL
    frames without creating or changing database contents; SQLite coordination
    sidecars remain possible, as on the existing account-routing read path.
    """
    if not provider or not model_id or observed_at_ms <= 0:
        return None
    definition = get_provider_definition(provider)
    if definition is None:
        return None
    brand = provider_brand(definition)
    storage_provider = credential_provider_id(provider)

    failure = provider_failure
    if failure is not None and (
        getattr(failure, "provider", "") != provider or getattr(failure, "model_id", "") != model_id
    ):
        # The end event's typed record describes its last dispatched attempt;
        # the incident can report a different attempt. Never lend that record's
        # classification to this row's explicitly attributed provider/model.
        failure = None

    if failure is not None:
        direct_billing = (
            getattr(failure, "kind", "") == "billing" or getattr(failure, "status", None) == 402
        )
        quota_incident = getattr(failure, "kind", "") == "quota" and not direct_billing
        if not direct_billing and not quota_incident:
            return None
    else:
        direct_billing = incident_category == "billing"
        quota_incident = incident_category == "rate-limit"

    if direct_billing:
        kind = "balance"
        if storage_provider == "radient":
            # Promo verification/request-policy refusals are not proof of an
            # empty balance. The existing Radient gate admits only its ordinary
            # out-of-credits 402 and preserves the server's special copy.
            from local_operator.providers.radient_recovery import (
                usage_limit_recovery_applies,
            )

            if not usage_limit_recovery_applies(raw, provider):
                return None
            kind = "radient"
        return _metadata(
            provider=provider,
            model_id=model_id,
            brand=brand,
            state="depleted",
            kind=kind,
            resets_at_ms=None,
            observed_at_ms=observed_at_ms,
            evidence_at_ms=observed_at_ms,
            source="incident",
        )

    if not quota_incident or auth_store is None:
        return None
    from local_operator.providers.usage import PASSIVE_USAGE_PROVIDERS

    if storage_provider in PASSIVE_USAGE_PROVIDERS:
        # Passive auth metadata is not unambiguous historical incident evidence.
        # Return BEFORE opening the cache/controller or touching account/secrets.
        return None
    if storage_provider == "radient":
        # Radient promo spend/concurrency responses already carry their own
        # authoritative remedy; cached balance evidence must not rewrite them.
        from local_operator.providers.failover import is_radient_promo_error

        if is_radient_promo_error(raw):
            return None

    from local_operator.providers.controller import ProviderController
    from local_operator.providers.usage_cache import UsageCacheStore

    root = Path(auth_store.db_path).parent
    cache = UsageCacheStore(root / "usage_cache.db", read_only=True, wal_aware=True)
    controller: ProviderController | None = None
    try:
        controller = ProviderController(
            auth_store,
            root,
            usage_cache=cache,
            strict_reads=True,
            strict_provider=provider,
        )
        reports = controller.cached_usage_reports(provider)
        if not _cached_report_providers_match(reports, storage_provider):
            return None
        expected = controller.expected_oauth_identities(provider)
        if not _exact_account_identities(reports, expected):
            return None
        verdict = evaluate_quota_notice(
            provider=provider,
            model=model_id,
            reports=reports,
            expected_identities=expected,
            api_key_present=bool(expected) and quota_api_key_present(controller, provider),
            entry=quota_model_entry(controller, provider, model_id),
            now_ms=observed_at_ms,
            radient_facts=cached_radient_facts(provider, strict=True),
            resend_available=False,
        )
    finally:
        if controller is not None:
            controller.close()
        else:
            cache.close()

    # Validate the PAIR, not two independent enums. In particular, an unspent
    # rolling row must not lend a reset-less spent lifetime cap a subscription.
    if verdict.kind == "subscription":
        if verdict.state != "limit_reached" or not _definite_future_reset(
            verdict.resets_at_ms, observed_at_ms
        ):
            return None
    elif verdict.kind == "balance":
        if verdict.state != "depleted":
            return None
    elif verdict.kind == "radient":
        if verdict.state != "depleted":
            return None
    else:
        return None
    # Direct typed billing above is the sole balance/Radient evidence path.
    # Cached output is deliberately subscription-only under the exact identity
    # contract above; all other verdicts keep the neutral UI fallback.
    if verdict.kind != "subscription":
        return None
    # Every account supports the verdict, so the OLDEST report is the honest
    # evidence timestamp for the set. Reports fetched AFTER the failure, or with
    # zero timestamps, are ambiguous and cannot explain this incident.
    if not reports or any(
        report.fetched_at <= 0 or report.fetched_at > observed_at_ms for report in reports
    ):
        return None
    evidence_at_ms = min(report.fetched_at for report in reports)
    return _metadata(
        provider=provider,
        model_id=model_id,
        brand=brand,
        state=verdict.state,
        kind=verdict.kind,
        resets_at_ms=verdict.resets_at_ms,
        observed_at_ms=observed_at_ms,
        evidence_at_ms=evidence_at_ms,
        source="cached",
    )


def _definite_future_reset(value: int | float | None, observed_at_ms: int) -> bool:
    """Whether a subscription reset is finite and strictly after the failure."""
    return (
        value is not None
        and not isinstance(value, bool)
        and math.isfinite(value)
        and value > observed_at_ms
    )


def _metadata(
    *,
    provider: str,
    model_id: str,
    brand: str,
    state: str,
    kind: str,
    resets_at_ms: int | None,
    observed_at_ms: int,
    evidence_at_ms: int,
    source: str,
) -> dict[str, Any]:
    """The version-1 wire shape; keys are data, not user-facing copy."""
    return {
        "version": 1,
        "provider": provider,
        "model_id": model_id,
        "brand": brand,
        "state": state,
        "kind": kind,
        "resets_at_ms": resets_at_ms,
        "observed_at_ms": observed_at_ms,
        "evidence_at_ms": evidence_at_ms,
        "source": source,
    }
