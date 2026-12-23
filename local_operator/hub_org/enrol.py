"""Auto-enrol: pull an organization's new agents, skills and teams without being asked.

WHY. Downloading an addition does not opt the user into later revisions.
This module discovers new items only. The existing Hub runner handles
linked updates according to each link's subscription and ``hub.auto_update.*``;
there is deliberately no second linked-update path.

WHEN. :func:`on_boundary` runs at the boundaries the eligibility gate already
uses — sign-in, daemon start and the hub runner's tick — and only for a
Radient Team member (:mod:`.eligibility`). These boundaries and the daemon's
minute timer share the same per-kind summary caches and retry deadlines.
No linked content is checked here. A machine with zero
links still enrols: the runner calls this BEFORE its ``no-linked-items`` early
return.

SAFETY. Automatic runs use ``on_conflict="adopt-link"``, ``allow_llm=False``
and ``auto_push=False``. An unlinked local copy sharing a name with an org
item is backed up and LINKED with its content byte-unchanged:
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
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from uuid import uuid4

from local_operator.hub_org import eligibility as el
from local_operator.hub_org.catalogue import KINDS, CatalogueItem, Kind
from local_operator.hub_org.pull import pull_all
from local_operator.hub_org.settings import TeamSubscription, auto_enrol_enabled

logger = logging.getLogger(__name__)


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
    """The boundary body: gate refresh, then :func:`sync_new_teams`. Never raises.

    ``refreshed`` is set as soon as the gate refresh has finished (or failed),
    before the enrol starts.
    """

    try:
        try:
            store = el._desktop_store.get()
            login = (
                el.DesktopLogin.capture(store, el._configured_base_url(config_dir))
                if store is not None
                else None
            )
            orgs = el.refresh(Path(config_dir), boundary=boundary, force=force)
        finally:
            if refreshed is not None:
                refreshed.set()
        if orgs:
            refresh_team_tools(
                Path(config_dir), boundary, force=force, read=el.TeamRead.capture(login)
            )
            sync_new_teams(Path(config_dir))
        else:
            # Even a lapsed member may have a pending revoke (§5.4). With no
            # consent store and no Team org this still makes zero calls.
            _guard_check_point(Path(config_dir), boundary)
    except Exception:  # noqa: BLE001 - see module docstring
        logger.debug("org hub enrol failed (%s)", boundary, exc_info=True)


# Process-local like the Bridge status cache. A renderer needs one new read
# after the worker, not a user/tenant identifier or a fresh token on every poll.
_setup_lock = threading.Lock()
_completed_setup: dict[Path, tuple[el.TeamIdentity, str]] = {}


def team_setup_revision(config_dir: Path) -> str | None:
    """An opaque completion edge for this login's exact active memberships."""
    with _setup_lock:
        completed = _completed_setup.get(config_dir.resolve())
    if completed is not None and completed[0] == el.team_identity(config_dir):
        return completed[1]
    return None


def refresh_team_tools(
    config_dir: Path,
    boundary: str,
    *,
    force: bool = True,
    read: el.TeamRead | None = None,
) -> None:
    """Recheck even a fresh negative gate. This is not enrollment or consent.

    Do not hold the membership lock across either network call. Carry the
    original login through both reads, not whichever person is selected later.
    """
    if read is None and el._desktop_store.get() is not None:
        return  # Never fall back to anonymous rotation on a desktop pass.
    if read is not None and not read.current():
        return
    identity = el.team_identity(config_dir)
    _refresh_vault_gate(config_dir, boundary, force=force, read=read)
    if read is None or read.current():
        _guard_check_point(config_dir, boundary, read=read)
        # Only a completed pass for a verified membership, even if Guard is
        # off, may wake the renderer. A failed GET can retain an older record.
        if (
            identity is not None
            and (read is None or read.current())
            and not (el.read_record(config_dir) or {}).get("last_error_at")
            and identity == el.team_identity(config_dir)
        ):
            root = config_dir.resolve()
            with _setup_lock:
                previous = _completed_setup.get(root)
                if previous is None or previous[0] != identity:
                    _completed_setup[root] = (identity, uuid4().hex)


def _guard_check_point(config_dir: Path, boundary: str, *, read: el.TeamRead | None = None) -> None:
    """Queue any Guard consent prompt the org raised. Never raises, never prompts.

    ``guard.consent.check_point`` re-reads the same zero-network gate itself,
    so a caller that reaches it for a non-Team account still sends nothing.
    """

    try:
        from local_operator.guard import consent as guard_consent

        if read is None:
            guard_consent.check_point(config_dir, boundary=boundary, typed_choices=True)
        else:
            guard_consent.check_point(
                config_dir,
                boundary=boundary,
                transport_factory=read.client,
                admit=read.current,
                typed_choices=True,
            )
    except Exception:  # noqa: BLE001 - a Guard read never fails a boundary
        logger.debug("guard consent check point failed (%s)", boundary, exc_info=True)


def set_up_vault_soon(config_dir: Path) -> threading.Thread | None:
    """Team Bridge was just turned on: set Vault up now, not at the next timer.

    On its own thread, so turning Team Bridge on never waits for it or fails with it.
    """

    if not el.eligible_orgs(config_dir):
        return None
    thread = threading.Thread(
        target=_refresh_vault_gate,
        args=(config_dir, "bridge-on"),
        kwargs={"force": True},
        name="vault-setup",
        daemon=True,
    )
    try:
        thread.start()
    except RuntimeError:
        return None
    return thread


def _refresh_vault_gate(
    config_dir: Path, boundary: str, *, force: bool, read: el.TeamRead | None = None
) -> None:
    """Refresh ``vault_agent.eligibility`` at this boundary. Never raises.

    Then set this device up for Vault if it never was. That prompts for nothing and, like
    the refresh, runs on this boundary's own thread, so no sign-in or start waits for it.
    """

    try:
        from local_operator.vault_agent import auto
        from local_operator.vault_agent import eligibility as vault_gate

        def refresh(force: bool) -> None:
            if read is None:
                vault_gate.refresh(config_dir, boundary=boundary, force=force)
            else:
                vault_gate.refresh(config_dir, boundary=boundary, force=force, read=read)

        refresh(force)
        if auto.ensure_device(config_dir, force=force, read=read):
            refresh(True)
    except Exception:  # noqa: BLE001 - a gate refresh never fails a boundary
        logger.debug("vault agent gate refresh failed (%s)", boundary, exc_info=True)


def sync_new_teams(config_dir: Path) -> float:
    """One fast pass for all private Team memberships, never a linked update."""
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
        default = auto_enrol_enabled(config_dir)
        with el.refresh_lock(config_dir) as held:
            if not held:
                return delay
            for org in orgs:
                ref = TeamSubscription(base, account, org.tenant_id)
                choices = ref.selection(config_dir, default=default)
                if not any(choices[kind] for kind in KINDS):
                    continue  # no token refresh for an opted-out member
                try:
                    selected = cat.resolve_subscription(config_dir, ref.tenant_id)
                except Exception:  # noqa: BLE001 - a tenant failure must not starve its neighbours
                    logger.debug("org enrol unavailable for %s", ref.tenant_id, exc_info=True)
                    continue
                if selected is None or selected[0] != ref:
                    continue
                summary: dict[str, Any] = {"at": time.time(), "pulled": 0, "adopted": []}
                for kind in KINDS:
                    if not choices[kind]:
                        continue
                    try:
                        next_at = _enrol_kind(config_dir, ref, selected[1], kind, summary, choices)
                        if next_at:
                            delay = min(delay, max(0.0, next_at - time.time()))
                    except Exception:  # noqa: BLE001 - isolate each catalogue and tenant
                        logger.debug(
                            "org %s enrol failed for %s", kind, ref.tenant_id, exc_info=True
                        )
    except Exception:  # noqa: BLE001 - fast checks must never fail a boundary or daemon
        logger.debug("org team enrol skipped", exc_info=True)
    return delay


def _enrol_kind(
    config_dir: Path,
    ref: TeamSubscription,
    client: Any,
    kind: Kind,
    summary: dict[str, Any],
    choices: dict[str, bool],
) -> float:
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
                # The category and the choice to follow revisions travel
                # together, including every dependency of an enabled team.
                and ref.selection(config_dir) == choices
            )
        return not stopped

    if not admitted():
        return 0.0
    state = cat.rows_locked(config_dir, ref, client, kind)
    next_at = cat.next_check(state)
    rows = state.get("rows") or []
    record = el.read_record(config_dir) or {}
    seen_all = (record.get("seen") or {}).get(tenant) or {}
    seen: set[str] = set(seen_all.get(kind) or ())
    retry_key = f"{kind}_pull_retries"
    retries = (record.get(retry_key) or {}).get(tenant) or {}
    now = time.time()
    due_ids = {
        row["id"]
        for row in rows
        if row["id"] not in seen and now >= (retries.get(row["id"]) or {}).get("after", 0)
    }
    # A team's required agent may have become locally present just before
    # its registration stopped, so the next roster plan won't request it.
    unfinished: set[str] = set()
    if kind == "agent" or (kind == "team" and not choices["agent"]):
        from local_operator.hub_org.pull import recover_agent_stamps

        agent_retries = (record.get("agent_pull_retries") or {}).get(tenant) or {}
        unfinished = recover_agent_stamps(
            config_dir,
            ref,
            admit=lambda: admitted(local_only=True),
            deferred={key for key, value in agent_retries.items() if now < value.get("after", 0)},
        )
    if not due_ids or not admitted():
        return next_at

    catalogue = cat.summary_items(config_dir, rows, kind)
    due = [item for item in catalogue if item.hub_id in due_ids]
    wanted = [item for item in due if item.local in ("absent", "conflict")]
    # Linked revisions have their own runner. A previously opted-out link or
    # a link to a different hub never becomes a candidate to (re)subscribe here.
    # A missing result (interruption or an individual read error) is NOT
    # evidence of delivery. Only confirmed outcomes can advance `seen`.
    outcomes: dict[str, str] = {item.hub_id: item.local for item in due}
    outcomes.update({item.hub_id: "failed" for item in wanted})
    if kind == "agent":
        outcomes.update({hub_id: "failed" for hub_id in unfinished & due_ids})
    dependencies: set[str] = set()
    if wanted:
        prepared = None
        if kind == "team":

            def agent_catalogue() -> list[CatalogueItem]:
                # Teams-only still needs exact missing roles. Reuse the agent
                # list (including its backoff), not a second broad pull.
                state = cat.rows_locked(config_dir, ref, client, "agent")
                return cat.summary_items(config_dir, state.get("rows") or [], "agent")

            def dependency_allowed(item: CatalogueItem) -> bool:
                if item.kind == "team":
                    return item.hub_id in due_ids
                retry = (record.get("agent_pull_retries") or {}).get(tenant) or {}
                return item.hub_id not in (seen_all.get("agent") or ()) and now >= (
                    retry.get(item.hub_id) or {}
                ).get("after", 0)

            prepared = prepare_teams(
                config_dir,
                tenant,
                client,
                wanted,
                catalogue,
                admit=admitted,
                agent_catalogue=agent_catalogue,
                dependency_allowed=dependency_allowed,
            )
        report = pull_all(
            ConfigManager(config_dir),
            tenant,
            kinds=(kind,),
            client=client,
            allow_llm=False,
            on_conflict="adopt-link",
            automatic=ref,
            subscribe=choices["subscribe"],
            auto_push=False,
            prepared_teams=prepared,
            discovered_items=wanted if prepared is None else None,
            admit=admitted,
            policy_commit_admit=lambda: admitted(local_only=True),
        )
        for item in report.items:
            if item.kind == kind:
                outcomes[item.hub_id] = item.outcome
            elif item.kind == "agent" and item.outcome != "failed":
                dependencies.add(item.hub_id)
        summary["adopted"].extend(_adopted_rows(report))
        summary["pulled"] += sum(v == "pulled" for v in outcomes.values())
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
        stored = data.setdefault("seen", {}).setdefault(tenant, {})
        stored[kind] = sorted(seen)
        if dependencies:
            stored["agent"] = sorted(dependencies.union(stored.get("agent") or ()))
        listed = {row["id"] for row in rows}
        data.setdefault(retry_key, {})[tenant] = {k: v for k, v in retries.items() if k in listed}
        if wanted:
            data.setdefault("last_enrol", {})[tenant] = summary

    el.update_record(config_dir, write, guard=admitted)
    return next_at


def refresh_team_gate(config_dir: Path, ref: TeamSubscription) -> bool:
    """A freshly verified desktop enable may precede the next eligibility refresh.

    True means no further prompt refresh is needed. Keep the prompt pending
    on lock contention or a transient membership error, never for a different
    login, changed destination, Off, or a definitive membership verdict.
    """
    from local_operator.hub_org.team_catalogue import current_subscription

    store = el._desktop_store.get()
    login = el.DesktopLogin.capture(store, ref.base_url) if store is not None else None

    def selected() -> tuple[Any, str | None] | None:
        if store is not None and (login is None or not login.current()):
            return None
        base = el._configured_base_url(config_dir)
        choices = ref.selection(config_dir)
        if base != ref.base_url or not any(choices[kind] for kind in KINDS):
            return None
        person = el.person_client(config_dir, base)
        if (
            person is not None
            and person[1] == ref.account_id
            and el._configured_base_url(config_dir) == base
        ):
            return person
        return None

    if (
        not any(ref.selection(config_dir).values())
        or el._configured_base_url(config_dir) != ref.base_url
    ):
        return True
    with el.refresh_lock(config_dir) as held:
        if not held:
            return False
        person = selected()
        if person is None or current_subscription(config_dir, ref.tenant_id, ref.account_id) == ref:
            return True
        try:
            complete = el.refresh_memberships_locked(
                config_dir,
                boundary="team-subscription",
                selected=person,
                admit=lambda: selected() is not None,
            )
            read = el.TeamRead.capture(login)
        except PermissionError:
            # The login or choice moved while the membership response was in flight.
            return True
    if complete and current_subscription(config_dir, ref.tenant_id, ref.account_id) == ref:
        if selected() is not None:
            refresh_team_tools(config_dir, "team-subscription", read=read)
    return complete


@dataclass
class _PendingActivation:
    boundary: str
    tenants: set[str]


# One waiter per login across all origins. Once the worker takes the lock,
# a new signal may postdate its GET, so it must be able to queue a successor.
# Never hold this mutex over file locking, login checks or I/O.
_activation_waiters: dict[el.DesktopLogin, _PendingActivation] = {}
_activation_mutex = threading.Lock()


def on_desktop_team_change(
    config_dir: Path,
    store: Any,
    *,
    base: str,
    boundary: str,
    tenants: set[str],
    account_id: str | None = None,
    bearer: str | None = None,
) -> threading.Thread | None:
    """Treat a successful desktop read as a hint, never as a membership grant.

    A trial is a mutation. For external purchases and accepted invitations,
    only a newly observed Team justifies bypassing the normal six-hour TTL.
    A rotating proxy bearer must not wake a different displayed person's tools.
    """
    from local_operator.hub_org import team_catalogue

    if (
        not tenants
        or not (account_id or bearer)
        or store.db_path != (config_dir / "auth.db").resolve()
    ):
        return
    login = el.DesktopLogin.capture(store, base, bearer=bearer)
    if login is None or (account_id is not None and account_id != login.account):
        return None
    account = login.account
    current = login.current
    pending = _PendingActivation(boundary, set(tenants))

    def stop_waiting() -> None:
        with _activation_mutex:
            if _activation_waiters.get(login) is pending:
                del _activation_waiters[login]

    def needed() -> bool:
        if pending.boundary == "team-trial":
            return True
        record = el.read_record(config_dir) or {}
        if (record.get("base_url"), record.get("account_id")) != (base, account):
            return True
        failed = record.get("last_error_at")
        if isinstance(failed, (int, float)) and time.time() - failed < el.ERROR_BACKOFF_SECONDS:
            return False
        return not pending.tenants.issubset(org.tenant_id for org in el.eligible_orgs(config_dir))

    def run() -> None:
        try:
            with team_catalogue.desktop_login(store, refresh=False):
                if not current():
                    return
                with el.refresh_lock(config_dir, wait=True) as held:
                    stop_waiting()
                    if not held or not current() or not needed():
                        return
                    selected = el.person_client(config_dir, base)
                    if selected is None or selected[1] != account or not current():
                        return
                    if not el.refresh_memberships_locked(
                        config_dir, boundary=pending.boundary, selected=selected, admit=current
                    ):
                        return
                    read = el.TeamRead.capture(login)
                if (
                    read is not None
                    and pending.tenants.intersection(
                        o.tenant_id for o in el.eligible_orgs(config_dir)
                    )
                    and read.current()
                ):
                    refresh_team_tools(config_dir, pending.boundary, read=read)
                    if current():
                        sync_new_teams(config_dir)
        except Exception:  # noqa: BLE001 - best effort, including a login change at replace
            logger.debug("desktop Team refresh skipped (%s)", pending.boundary, exc_info=True)
        finally:
            stop_waiting()

    if not needed():
        return None
    with _activation_mutex:
        if waiting := _activation_waiters.get(login):
            waiting.tenants.update(tenants)
            # A mutation must force verification even if an older read now
            # reports the same tenant as the invitation/purchase hint.
            if boundary == "team-trial":
                waiting.boundary = boundary
            return None
        _activation_waiters[login] = pending
    try:
        thread = threading.Thread(target=run, name="hub-org-team-change", daemon=True)
        thread.start()
    except RuntimeError:
        stop_waiting()
        raise
    return thread


def prompt_team_sync(
    config_dir: Path, refresh: TeamSubscription | None = None, *, desktop_store: Any | None = None
) -> None:
    """An agent runtime may be separate from the daemon; queue the same locked pass."""

    def run() -> None:
        try:
            from local_operator.hub_org import team_catalogue

            # A raw thread does not inherit the desktop task's login context.
            with team_catalogue.desktop_login(desktop_store):
                if refresh is not None:
                    refresh_team_gate(config_dir, refresh)
                sync_new_teams(config_dir)
        except Exception:  # noqa: BLE001 - priming must not fail the subscription
            logger.debug("could not prime the team enrol gate", exc_info=True)

    threading.Thread(target=run, name="hub-org-team-enabled", daemon=True).start()
