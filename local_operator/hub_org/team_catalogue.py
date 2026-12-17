"""Short-lived private summaries shared by daemon enrolment and team discovery.

Only the existing eligibility lock may refresh the list. No instructions,
rosters or content are cached here; local standing is classified at read time,
so an import/removal is visible even while the remote list is fresh.
"""

from __future__ import annotations

import random
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from local_operator.hub_org import eligibility as el
from local_operator.hub_org.catalogue import (
    CatalogueItem,
    Kind,
    _remote_rows,
    item_from_row,
    local_index,
)
from local_operator.hub_org.settings import TeamSubscription

POLL_SECONDS = 60.0
# Match the ordinary hub runner's 10% jitter and 15-minute check interval:
# clients are spread out in steady state and don't hammer an unhealthy hub.
JITTER = 0.10
MAX_BACKOFF_SECONDS = 15 * 60


@contextmanager
def desktop_login(store: Any | None, *, refresh: bool = True) -> Iterator[bool]:
    """Use the live login throughout delivery; report a completed Team refresh."""
    token = el._desktop_store.set(store)
    try:
        # A new /me can precede a preference edit (or need none). Do this
        # before either cadence reads the gate, even when the old list is empty.
        # A verified activation already owns the guarded memberships read.
        if store is not None and refresh and (read := el.refresh_displayed_login(store)):
            from local_operator.hub_org import enrol

            enrol.refresh_team_tools(store.db_path.parent, "desktop-login", read=read)
            yield True
        else:
            yield False
    finally:
        el._desktop_store.reset(token)


class CatalogueUnavailable(RuntimeError):
    """No current private list to return; never serve expired summaries."""


def current_subscription(
    config_dir: Path, tenant: str, account_id: str | None
) -> TeamSubscription | None:
    """Bind the cached gate to the PERSON who would actually make this call."""
    record = el.read_record(config_dir) or {}
    if not account_id or account_id != record.get("account_id"):
        return None
    base = el._configured_base_url(config_dir)
    if base != record.get("base_url") or not any(
        org.tenant_id == tenant for org in el.eligible_orgs(config_dir)
    ):
        return None
    return TeamSubscription(base, account_id, tenant)


def resolve_subscription(config_dir: Path, tenant: str) -> tuple[TeamSubscription, Any] | None:
    """Resolve the configured destination's live person, never a requested account."""
    base = el._configured_base_url(config_dir)
    resolved = el.person_client(config_dir, base)
    if resolved is not None:
        subscription = current_subscription(config_dir, tenant, resolved[1])
        if subscription is not None and subscription.base_url == base:
            return subscription, resolved[0]
    return None


def subscription_is_current(
    config_dir: Path, subscription: TeamSubscription, *, local_only: bool = False
) -> bool:
    # Try the cheap configured/cached gates first (e.g. sign-out or base move).
    tenant = subscription.tenant_id
    if current_subscription(config_dir, tenant, subscription.account_id) != subscription:
        return False
    if local_only:
        from local_operator.providers.auth_store import AuthStore
        from local_operator.providers.radient_credentials import (
            org_oauth_destination_allowed,
        )

        if not org_oauth_destination_allowed(subscription.base_url):
            return False
        # The locked writer may inspect committed local login state, but must
        # not enter the OAuth refresh or mesh broker lock/dial paths.
        desktop = el._desktop_store.get()
        if desktop is not None:
            return (
                desktop.db_path == (config_dir / "auth.db").resolve()
                and desktop.current_local_oauth_account("radient") == subscription.account_id
            )
        store = AuthStore.open_read_only(config_dir / "auth.db")
        try:
            return store.current_local_oauth_account("radient") == subscription.account_id
        finally:
            store.close()
    live = resolve_subscription(config_dir, tenant)
    return live is not None and live[0] == subscription


def _state(config_dir: Path, subscription: TeamSubscription, kind: Kind = "team") -> dict[str, Any]:
    record = el.read_record(config_dir) or {}
    if (record.get("base_url"), record.get("account_id")) != (
        subscription.base_url,
        subscription.account_id,
    ):
        return {}
    return (record.get(f"{kind}_catalogue") or {}).get(subscription.tenant_id) or {}


def next_check(state: dict[str, Any]) -> float:
    return float(state.get("next_check") or 0)


def retry_delay(failures: int) -> float:
    return min(
        MAX_BACKOFF_SECONDS,
        POLL_SECONDS * 2 ** min(failures, 4) * random.uniform(1 - JITTER, 1 + JITTER),
    )


def rows_locked(
    config_dir: Path, subscription: TeamSubscription, client: Any, kind: Kind = "team"
) -> dict[str, Any]:
    """Read/refresh one team's summary list while holding ``el.refresh_lock``."""
    tenant, account = subscription.tenant_id, subscription.account_id
    state = _state(config_dir, subscription, kind)
    epoch = subscription.activation(config_dir, kind)
    if next_check(state) > time.time() and (
        state.get("failures") or state.get("epoch", 0) == epoch
    ):
        return state
    if current_subscription(config_dir, tenant, account) != subscription:
        raise CatalogueUnavailable("The signed-in Team membership changed; retry after sign-in.")
    try:
        rows = _remote_rows(client, tenant, kind)
    except Exception as exc:  # noqa: BLE001 - callers get a bounded retry, not an expired list
        failures = int(state.get("failures") or 0) + 1
        state = {"next_check": time.time() + retry_delay(failures), "failures": failures}
        refused = (
            getattr(exc, "status_code", None) in (401, 403)
            or getattr(exc, "code", None) == "team_plan_required"
        )
    else:
        summaries = [
            {
                **{
                    key: str(row.get(key) or "")
                    for key in ("id", "name", "description", "revision")
                },
                # Preserve the carrier but never cache files or an archive: a
                # bundle conflict cannot take the document adoption path.
                **(
                    {"bundle": {"tree_hash": str(row["bundle"].get("tree_hash") or "")}}
                    if kind == "skill" and isinstance(row.get("bundle"), dict)
                    else {}
                ),
            }
            for row in rows
            if isinstance(row, dict) and row.get("id")
        ]
        state = {"rows": summaries, "epoch": epoch, "next_check": time.time() + retry_delay(0)}
        refused = False

    def write(record: dict[str, Any]) -> None:
        record.setdefault(f"{kind}_catalogue", {})[tenant] = state

    # Sign-out clears the record without waiting for a network worker. Never
    # re-create its cached summaries after that, or reuse them for another base.
    el.update_record(
        config_dir,
        write,
        guard=lambda: current_subscription(config_dir, tenant, account) == subscription,
    )
    if refused:
        el._refresh_locked(config_dir, boundary="team-catalogue-refused")
    return state


def summary_items(config_dir: Path, rows: list[dict[str, Any]], kind: Kind) -> list[CatalogueItem]:
    index = local_index(config_dir, kinds=(kind,))
    return [
        item
        for row in sorted(rows, key=lambda row: row["name"].casefold())
        if (item := item_from_row(index, kind, row)) is not None
    ]


def list_teams(config_dir: Path, tenant: str) -> tuple[TeamSubscription, Any, list[CatalogueItem]]:
    """Summaries with live local standing, gated by the current person's login."""
    selected = resolve_subscription(config_dir, tenant)
    if selected is None:
        raise CatalogueUnavailable(
            "A signed-in Radient Team member is required for this organization."
        )
    subscription, client = selected
    state = _state(config_dir, subscription)
    if next_check(state) <= time.time():
        with el.refresh_lock(config_dir) as held:
            # Double-check after the lock attempt: a contender may just have
            # published its result. A cache miss never bypasses single-flight.
            state = (
                rows_locked(config_dir, subscription, client)
                if held
                else _state(config_dir, subscription)
            )
    if not subscription_is_current(config_dir, subscription):
        raise CatalogueUnavailable("The signed-in Team membership changed; retry after sign-in.")
    rows = state.get("rows")
    if not isinstance(rows, list) or next_check(state) <= time.time():
        raise CatalogueUnavailable(
            "The organization team catalogue is temporarily unavailable; retry later."
        )
    return subscription, client, summary_items(config_dir, rows, "team") if rows else []
