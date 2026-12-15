"""Auto-enrol: pull an organization's new agents, skills and teams without being asked.

WHY. The operator wants agents to "pull the org's latest teams, agents and
skills and subscribe automatically to stay up to date". Updates to items this
machine already links are the existing hub runner's job (its subscription
policy, ``hub.auto_update.*``); what nothing did before is notice an item the
organization ADDED. This module is that one missing step, and nothing else —
there is deliberately no second linked-update path.

WHEN. :func:`on_boundary` runs at the boundaries the eligibility gate already
uses — sign-in, daemon start and the hub runner's tick — and only for a
Radient Team member (:mod:`.eligibility`). Agents/skills retain the hourly
per-org floor. The active daemon also checks only Team summaries at the shorter
:mod:`.team_catalogue` cadence. No linked content is checked here. A machine with zero
links still enrols: the runner calls this BEFORE its ``no-linked-items`` early
return.

SAFETY. Automatic runs use ``on_conflict="adopt-link"``, ``allow_llm=False``
and ``auto_push=False``. An unlinked local copy sharing a name with an org
item is backed up and LINKED (subscribed) with its content byte-unchanged:
identical content reads up-to-date, differing content is
``kept-local-linked`` (the hub revision is its baseline, so the drift shows as
local-only in ``sync --check``). An automatic run never merges, never calls a
model (no tokens spent unasked) and never writes authored bytes; merging is the
explicit ``lop hub org pull --on-conflict reconcile``, hub-wins the explicit
``--on-conflict adopt``. A local item that already follows a different hub
item (``linked-elsewhere``) is left alone. That closes the failure the operator
saw — skills on disk with no hub link drifting where no check could see them.
What was adopted is recorded under ``last_enrol`` in the gate record so
``lop hub org`` can show it. A brand-new organization — one
absent from ``seen`` — is a full first enrol. ``seen`` advances only for items
that did not fail, so a transient failure retries at the next floor.
Single-flight under the gate's lock: a loser skips. Every entry point is
never-raising and blocking work stays off any event loop.
"""

from __future__ import annotations

import logging
import threading
import time
from pathlib import Path
from typing import Any, Iterable

from local_operator.hub_org import eligibility as el
from local_operator.hub_org.catalogue import list_catalogue
from local_operator.hub_org.pull import pull_all
from local_operator.hub_org.settings import TeamSubscription, auto_enrol_enabled

logger = logging.getLogger(__name__)

#: The per-organization catalogue listing floor.
CATALOGUE_FLOOR_SECONDS = 60 * 60
#: The legacy hour-floor scan; Teams have their own summary cache and schedule.
KINDS: tuple[str, ...] = ("agent", "skill")
#: Outcomes that must NOT mark an item seen, so the next floor retries it.
_RETRY_OUTCOMES = frozenset({"failed"})


def _field(item: Any, name: str) -> Any:
    if isinstance(item, dict):
        return item.get(name)
    return getattr(item, name, None)


def _adopted_rows(report: Any) -> list[dict[str, Any]]:
    """The report's ``adopted`` entries as plain JSON rows (name, kind, hub_id, result, backup)."""

    rows: list[dict[str, Any]] = []
    for entry in getattr(report, "adopted", None) or []:
        rows.append(
            {
                key: (str(value) if value is not None else None)
                for key in ("name", "kind", "hub_id", "result", "backup")
                for value in (_field(entry, key),)
            }
        )
    return rows


def last_enrol(config_dir: Path) -> dict[str, Any]:
    """``tenant -> {at, pulled, adopted}`` from the last automatic runs (``lop hub org``)."""

    record = el.read_record(Path(config_dir)) or {}
    value = record.get("last_enrol")
    return value if isinstance(value, dict) else {}


class BoundaryThread(threading.Thread):
    """The background boundary, with an event set once the GATE refresh is done.

    WHY. A CLI-only ``lop login radient`` returns as soon as the credential is
    committed, and interpreter exit kills a daemon thread, so the gate used to
    open only at the next TUI/daemon start (agent review R3). The login caller
    waits on :attr:`gate_refreshed` for a short bound -- the memberships read
    only, never the catalogue pull that follows, which stays in the background.
    """

    def __init__(self, config_dir: Path, boundary: str, *, force: bool) -> None:
        super().__init__(name=f"hub-org-enrol-{boundary}", daemon=True)
        self.gate_refreshed = threading.Event()
        self._args = (Path(config_dir), boundary, force)

    def run(self) -> None:
        config_dir, boundary, force = self._args
        run_boundary(config_dir, boundary, force=force, refreshed=self.gate_refreshed)


def on_boundary(
    config_dir: Path, boundary: str, *, force: bool = False, background: bool = True
) -> BoundaryThread | None:
    """Refresh the gate, then enrol new items. Never raises.

    ``background`` (the default) runs the whole thing on a daemon thread and
    returns it, so a login route or daemon lifespan never waits on the network;
    ``False`` runs inline (the hub runner, which is already on a worker). A
    caller that needs the gate answer before it exits waits on the thread's
    ``gate_refreshed`` event (:class:`BoundaryThread`).
    """

    if not background:
        run_boundary(config_dir, boundary, force=force)
        return None
    try:
        thread = BoundaryThread(Path(config_dir), boundary, force=force)
        thread.start()
        return thread
    except Exception:  # noqa: BLE001 - a thread that cannot start costs only the enrol
        logger.debug("org hub enrol thread could not start (%s)", boundary, exc_info=True)
        return None


def run_boundary(
    config_dir: Path,
    boundary: str,
    *,
    force: bool = False,
    refreshed: threading.Event | None = None,
) -> None:
    """The boundary body: gate refresh, then :func:`sync_new_items`. Never raises.

    ``refreshed`` is set as soon as the gate refresh has finished (or failed),
    before the enrol starts.
    """

    try:
        try:
            orgs = el.refresh(Path(config_dir), boundary=boundary, force=force)
        finally:
            if refreshed is not None:
                refreshed.set()
        if orgs:
            # The Radient Vault agent gate rides the same boundaries (sign-in,
            # daemon start, the 6 h timer): it is meaningful only for a
            # team-plan account, and its own TTL keeps this a no-op most ticks.
            _refresh_vault_gate(Path(config_dir), boundary, force=force)
        # Radient Guard's admission point (Guard RFC v0.9 §5.2.1) rides the same
        # boundaries. Deliberately OUTSIDE ``if orgs`` (L2a QA Q4): a member who
        # lapsed after a failed revoke still needs that revoke retried, and
        # revoke has no membership precondition (§5.4). ``check_point`` re-gates
        # itself: with no Team org it touches nothing unless a consent store
        # already exists, so a never-Team install still makes zero calls.
        _guard_check_point(Path(config_dir), boundary)
        if orgs:
            sync_new_teams(Path(config_dir))
            if auto_enrol_enabled(Path(config_dir)):
                sync_new_items(Path(config_dir), orgs)
    except Exception:  # noqa: BLE001 - see module docstring
        logger.debug("org hub enrol failed (%s)", boundary, exc_info=True)


def _guard_check_point(config_dir: Path, boundary: str) -> None:
    """Queue any Guard consent prompt the org raised. Never raises, never prompts.

    ``guard.consent.check_point`` re-reads the same zero-network gate itself,
    so a caller that reaches it for a non-Team account still sends nothing.
    """

    try:
        from local_operator.guard import consent as guard_consent

        guard_consent.check_point(config_dir, boundary=boundary, typed_choices=True)
    except Exception:  # noqa: BLE001 - a Guard read never fails a boundary
        logger.debug("guard consent check point failed (%s)", boundary, exc_info=True)


def _refresh_vault_gate(config_dir: Path, boundary: str, *, force: bool) -> None:
    """Refresh ``vault_agent.eligibility`` at this boundary. Never raises."""

    try:
        from local_operator.vault_agent import eligibility as vault_gate

        vault_gate.refresh(config_dir, boundary=boundary, force=force)
    except Exception:  # noqa: BLE001 - a gate refresh never fails a boundary
        logger.debug("vault agent gate refresh failed (%s)", boundary, exc_info=True)


def sync_new_items(config_dir: Path, orgs: Iterable[el.OrgRef] | None = None) -> None:
    """Pull every catalogue item absent from ``seen``, per org past its floor."""

    config_dir = Path(config_dir)
    orgs = list(el.eligible_orgs(config_dir) if orgs is None else orgs)
    if not orgs:
        return
    with el.refresh_lock(config_dir) as held:
        if not held:
            return
        record = el.read_record(config_dir) or {}
        due = record.get("next_catalogue_at") or {}
        now = time.time()
        for org in orgs:
            stamp = due.get(org.tenant_id) if isinstance(due, dict) else None
            if isinstance(stamp, (int, float)) and stamp > now:
                continue
            try:
                _enrol_org(config_dir, org, record)
            except Exception as exc:  # noqa: BLE001 - one org never stops the next
                if getattr(exc, "code", None) == "team_plan_required" or (
                    getattr(exc, "status_code", None) == 403
                ):
                    # The server just said this account lost its team plan:
                    # close the gate now instead of after the 6 h TTL. Inline
                    # (not ``refresh``): this thread already holds the lock.
                    el._refresh_locked(config_dir, boundary="team-plan-required")
                    return
                logger.debug("org hub enrol failed for %s", org.tenant_id, exc_info=True)


def _enrol_org(
    config_dir: Path,
    org: el.OrgRef,
    record: dict[str, Any],
) -> None:
    resolved = el.person_client(config_dir)
    if resolved is None:
        return
    client, _account = resolved
    items = list(list_catalogue(client, org.tenant_id, KINDS, config_dir=config_dir))
    seen_all = record.get("seen")
    seen = seen_all.get(org.tenant_id) if isinstance(seen_all, dict) else None
    seen = seen if isinstance(seen, dict) else {}

    def _is_seen(item: Any) -> bool:
        ids = seen.get(_field(item, "kind"))
        return isinstance(ids, list) and _field(item, "hub_id") in ids

    # Linked items belong to the runner (its subscription keeps them current),
    # so only ABSENT items and unlinked same-name CONFLICTS are handed to the
    # pull, the latter to be adopt-linked (see the module docstring). A
    # ``linked-elsewhere`` row follows another hub item and is never handed over.
    wanted = [i for i in items if not _is_seen(i) and _field(i, "local") in ("absent", "conflict")]
    retry: set[tuple[Any, Any]] = set()
    adopted: list[dict[str, Any]] = []
    if wanted:
        from local_operator.config import ConfigManager  # lazy: YAML stack

        report = pull_all(
            ConfigManager(config_dir),
            org.tenant_id,
            kinds=KINDS,
            names=[_field(i, "hub_id") for i in wanted],
            subscribe=True,
            auto_push=False,
            on_conflict="adopt-link",
            # Unattended: no model call, no tokens spent without consent (R4).
            allow_llm=False,
            client=client,
        )
        for outcome in getattr(report, "items", None) or []:
            if _field(outcome, "outcome") in _RETRY_OUTCOMES:
                retry.add((_field(outcome, "kind"), _field(outcome, "hub_id")))
        adopted = _adopted_rows(report)

    next_seen: dict[str, list[str]] = {k: list(v) for k, v in seen.items() if isinstance(v, list)}
    for item in items:
        key = (_field(item, "kind"), _field(item, "hub_id"))
        if key in retry or not isinstance(key[0], str) or not isinstance(key[1], str):
            continue
        bucket = next_seen.setdefault(key[0], [])
        if key[1] not in bucket:
            bucket.append(key[1])
    floor = time.time() + CATALOGUE_FLOOR_SECONDS

    def _write(data: dict[str, Any]) -> None:
        data.setdefault("seen", {})[org.tenant_id] = next_seen
        data.setdefault("next_catalogue_at", {})[org.tenant_id] = floor
        if wanted:
            # The last automatic run's adoptions, per org, for ``lop hub org``.
            # Replaced (not appended) each run so the record stays bounded.
            data.setdefault("last_enrol", {})[org.tenant_id] = {
                "at": time.time(),
                "pulled": len(wanted) - len(retry) - len(adopted),
                "adopted": adopted,
            }

    written = el.update_record(config_dir, _write)
    record.update(seen=written.get("seen"), next_catalogue_at=written.get("next_catalogue_at"))
    if wanted:
        logger.info(
            "org hub: enrolled %d new item(s) from %s", len(wanted) - len(retry), org.tenant_name
        )


def sync_new_teams(config_dir: Path) -> float:
    """One fast pass; return seconds until the next local check. Never raises."""
    from local_operator.hub_org import team_catalogue as cat

    delay = cat.POLL_SECONDS
    try:
        orgs = el.eligible_orgs(config_dir)
        if not orgs:
            return delay
        record = el.read_record(config_dir) or {}
        base, account = record.get("base_url"), record.get("account_id")
        if not isinstance(base, str) or not base or not isinstance(account, str) or not account:
            return delay
        enabled = [
            ref
            for org in orgs
            if (ref := TeamSubscription(base, account, org.tenant_id)).enabled(config_dir)
        ]
        if not enabled:
            return delay  # even a token refresh is unnecessary for an opted-out member
        with el.refresh_lock(config_dir) as held:
            if not held:
                return delay
            for ref in enabled:
                try:
                    selected = cat.resolve_subscription(config_dir, ref.tenant_id)
                    if selected is None or selected[0] != ref:
                        continue
                    next_at = _enrol_teams(config_dir, ref, selected[1])
                    if next_at:
                        delay = min(delay, max(0.0, next_at - time.time()))
                except Exception:  # noqa: BLE001 - a failed tenant never stops the others
                    logger.debug("org team enrol failed for %s", ref.tenant_id, exc_info=True)
    except Exception:  # noqa: BLE001 - fast checks must never fail a boundary or daemon
        logger.debug("org team enrol skipped", exc_info=True)
    return delay


def _enrol_teams(config_dir: Path, ref: TeamSubscription, client: Any) -> float:
    from local_operator.config import ConfigManager
    from local_operator.hub_org import team_catalogue as cat
    from local_operator.hub_org.team_dependencies import prepare_teams

    tenant = ref.tenant_id
    stopped = False

    def admitted(*, local_only: bool = False) -> bool:
        nonlocal stopped
        if not stopped:
            stopped = not (
                cat.subscription_is_current(config_dir, ref, local_only=local_only)
                and ref.enabled(config_dir)
            )
        return not stopped

    if not admitted():
        return 0.0
    state = cat.rows_locked(config_dir, ref, client)
    next_at = cat.next_check(state)
    rows = state.get("rows") or []
    record = el.read_record(config_dir) or {}
    seen_all = (record.get("seen") or {}).get(tenant) or {}
    seen: set[str] = set(seen_all.get("team") or ())
    retries = (record.get("team_pull_retries") or {}).get(tenant) or {}
    now = time.time()
    due_ids = {
        row["id"]
        for row in rows
        if row["id"] not in seen and now >= (retries.get(row["id"]) or {}).get("after", 0)
    }
    if not due_ids or not admitted():
        return next_at

    catalogue = cat.team_items(config_dir, rows)
    due = [item for item in catalogue if item.hub_id in due_ids]
    wanted = [item for item in due if item.local in ("absent", "conflict")]
    # Linked revisions have their own runner. A previously opted-out link or
    # a link to a different hub never becomes a candidate to (re)subscribe here.
    outcomes = {item.hub_id: item.local for item in due if item not in wanted}
    adopted: list[dict[str, Any]] = []
    if wanted:
        prepared = prepare_teams(config_dir, tenant, client, wanted, catalogue, admit=admitted)
        report = pull_all(
            ConfigManager(config_dir),
            tenant,
            client=client,
            allow_llm=False,
            on_conflict="adopt-link",
            subscribe=True,
            auto_push=False,
            prepared_teams=prepared,
            admit=admitted,
            policy_commit_admit=lambda: admitted(local_only=True),
        )
        outcomes.update({hub_id: "failed" for hub_id in prepared.errors})
        outcomes.update((item.hub_id, item.outcome) for item in report.items if item.kind == "team")
        adopted = _adopted_rows(report)
    for hub_id, outcome in outcomes.items():
        if outcome == "failed":
            failures = (retries.get(hub_id) or {}).get("failures", 0) + 1
            retries[hub_id] = {
                "after": time.time() + cat.retry_delay(failures),
                "failures": failures,
            }
        else:
            seen.add(hub_id)
            retries.pop(hub_id, None)

    def write(data: dict[str, Any]) -> None:
        data.setdefault("seen", {}).setdefault(tenant, {})["team"] = sorted(seen)
        listed = {row["id"] for row in rows}
        data.setdefault("team_pull_retries", {})[tenant] = {
            k: v for k, v in retries.items() if k in listed
        }
        if wanted and outcomes:
            data.setdefault("last_enrol", {})[tenant] = {
                "at": time.time(),
                "pulled": sum(v == "pulled" for v in outcomes.values()),
                "adopted": adopted,
            }

    el.update_record(config_dir, write, guard=admitted)
    return next_at


def refresh_team_gate(config_dir: Path, ref: TeamSubscription) -> bool:
    """A freshly verified desktop enable may precede the next eligibility refresh.

    True means no further prompt refresh is needed. Keep the prompt pending
    on lock contention or a transient membership error, never for a different
    login, changed destination, Off, or a definitive membership verdict.
    """
    from local_operator.hub_org.team_catalogue import current_subscription

    def selected() -> tuple[Any, str | None] | None:
        base = el._configured_base_url(config_dir)
        if base != ref.base_url or not ref.enabled(config_dir):
            return None
        person = el.person_client(config_dir, base)
        if (
            person is not None
            and person[1] == ref.account_id
            and el._configured_base_url(config_dir) == base
        ):
            return person
        return None

    if not ref.enabled(config_dir) or el._configured_base_url(config_dir) != ref.base_url:
        return True
    with el.refresh_lock(config_dir) as held:
        if not held:
            return False
        person = selected()
        if person is None or current_subscription(config_dir, ref.tenant_id, ref.account_id) == ref:
            return True
        try:
            return el.refresh_memberships_locked(
                config_dir,
                boundary="team-subscription",
                selected=person,
                admit=lambda: selected() is not None,
            )
        except PermissionError:
            # The login or choice moved while the membership response was in flight.
            return True


def prompt_team_sync(config_dir: Path, refresh: TeamSubscription | None = None) -> None:
    """An agent runtime may be separate from the daemon; queue the same locked pass."""

    def run() -> None:
        try:
            if refresh is not None:
                refresh_team_gate(config_dir, refresh)
            sync_new_teams(config_dir)
        except Exception:  # noqa: BLE001 - priming must not fail the subscription
            logger.debug("could not prime the team enrol gate", exc_info=True)

    threading.Thread(target=run, name="hub-org-team-enabled", daemon=True).start()
