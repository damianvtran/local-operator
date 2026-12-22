"""The member-only work false-positive purpose, independent of other Guard grants.

One local receipt per base binding; no selectors, incident candidates, content,
evidence, or signatures on disk. A server status alone can never enroll a host.
The offered card is one-use, process local, and bound to the rendered disclosure.
"""

from __future__ import annotations

import json
import secrets
import threading
from collections.abc import Callable, Iterator
from contextlib import closing, contextmanager
from dataclasses import asdict, dataclass
from datetime import date, timedelta
from pathlib import Path
from typing import Any

from local_operator.atomic_files import is_link
from local_operator.guard import work_friction_wire as wire
from local_operator.guard._sqlite import open_store
from local_operator.guard.consent import GuardConsentHost, team_tenants
from local_operator.guard.work_friction_wire import require
from local_operator.guard.work_scope import (
    WorkScopeStore,
    account_id_for_config,
    handoff_lock,
)
from local_operator.hub_org import eligibility


@dataclass(frozen=True)
class Base:
    root: Path
    account: str
    tenant: str
    org: str
    install: str
    epoch: int
    revision: int
    revocation: int
    granted: float
    membership: str = ""

    def same_authority(self, card: dict[str, Any]) -> bool:
        return (
            card["tenant"] == self.tenant
            and card["install_id"] == self.install
            and card["namespace_epoch"] == self.epoch
            and card["collection_rev"] == self.revision
            and card["revocation_gen"] == self.revocation
        )

    def matches(self, card: dict[str, Any]) -> bool:
        return self.same_authority(card) and card["org_display_name"] == self.org

    def current(self) -> bool:
        return base(self.root, self.tenant) == self

    def status(self, handoff: wire.Handoff) -> dict[str, Any]:
        return wire.status(self.root, self.account, self.tenant, self.install, self.epoch, handoff)

    @property
    def identity(self) -> tuple[str, str, str]:
        return self.account, self.tenant, self.install

    @property
    def path(self) -> Path:
        return self.root / "guard" / "work_false_positive.sqlite3"


def base(root: Path, tenant: str) -> Base:
    account = account_id_for_config(root)
    orgs = [name for tid, name in team_tenants(root) if tid == tenant]
    require(account and len(orgs) == 1)
    path = eligibility.record_path(root)
    require(not is_link(path) and path.stat().st_nlink == 1)
    record = eligibility.read_record(root)
    if not record or record.get("account_id") != account:
        raise wire.Refused
    entries = [o for o in record["orgs"] if o["tenant_id"] == tenant]
    require(len(entries) == 1 and entries[0]["tenant_name"] == orgs[0])
    # The local incarnation survives ordinary catalogue refreshes. The signed
    # grant generation additionally binds the server membership at every send.
    generation = record.get("membership_generations", {}).get(tenant, "")
    require(isinstance(generation, str))
    membership = json.dumps([generation, entries[0].get("role")])
    host = GuardConsentHost(root, transport=None, mirror=False)
    live = [entry for entry in host.live_consents() if entry["tenant"] == tenant]
    install = host.enrolled_install_id()
    require(len(live) == 1 and install and not host.namespace_reset_pending())
    entry = live[0]
    require({"decisions", "reports"} <= set(entry["scopes"]) and entry["namespace_epoch"])
    return Base(
        root,
        account,
        tenant,
        orgs[0],
        str(install),
        entry["namespace_epoch"],
        entry["collection_rev"],
        entry["revocation_gen"],
        entry["granted_at"],
        membership,
    )


@contextmanager
def fence(bound: Base) -> Iterator[None]:
    """Order with privacy, team selection, membership publication, and base Stop.

    The base store commits its local stop *before* queue cleanup takes the
    handoff lock. Pin that independent writer, not just the cleanup barrier.
    """
    from local_operator.definition_transaction import definition_lock

    # The registry takes this same cross-process lock for team moves,
    # removals, recreation and recovery. A busy definition writer wins.
    with (
        handoff_lock(bound.root, require_process=True),
        definition_lock(bound.root, timeout=0),
        eligibility.refresh_lock(bound.root) as held,
    ):
        require(held)
        host = GuardConsentHost(bound.root, transport=None, mirror=False)
        with closing(host.store.connect()) as conn:
            conn.execute("BEGIN IMMEDIATE")
            require(bound.current())
            yield


_DDL = (
    "CREATE TABLE purpose (account TEXT, tenant TEXT, install TEXT, granted REAL NOT NULL, "
    "state TEXT NOT NULL, card TEXT NOT NULL, delivery TEXT, membership TEXT NOT NULL, "
    "PRIMARY KEY(account,tenant,install))",
)


def _store(path: Path) -> Any:
    require(not is_link(path))
    conn = open_store(path, version=1, ddl=_DDL)
    # Dropping an identifier from the returned view isn't erasure. Scrub the
    # old SQLite cell too, including on the local user's default SQLite build.
    conn.execute("PRAGMA secure_delete = ON")
    return conn


def purge(root: Path, tenant: str | None = None) -> None:
    """A base Stop or namespace reset retires the entire dependent choice."""
    path = root / "guard" / "work_false_positive.sqlite3"
    if path.is_file():
        with closing(_store(path)) as conn:
            conn.execute("DELETE FROM purpose WHERE ? IS NULL OR tenant=?", (tenant, tenant))
    with _offer_lock:
        for key in list(_offers):
            if key[0] == root and (tenant is None or key[1] == tenant):
                del _offers[key]


@dataclass(frozen=True)
class Choice:
    state: str
    card: dict[str, Any]
    delivery: dict[str, Any] | None = None


def _expire(conn: Any) -> None:
    cutoff = (date.fromisoformat(wire.day()) - timedelta(days=30)).isoformat()
    expired = "delivery IS NOT NULL AND json_extract(delivery, '$.day') <= ?"
    # Normal capture and settings reads should not contend for a write lock.
    if conn.execute(f"SELECT 1 FROM purpose WHERE {expired} LIMIT 1", (cutoff,)).fetchone():
        conn.execute(f"UPDATE purpose SET delivery=NULL WHERE {expired}", (cutoff,))


def expire_deliveries(root: Path) -> None:
    """Also cover a member who never opens settings again after opting out."""
    path = root / "guard" / "work_false_positive.sqlite3"
    if path.is_file():
        with closing(_store(path)) as conn:
            _expire(conn)


def read(bound: Base) -> Choice | None:
    if not bound.path.is_file():
        return None
    with closing(_store(bound.path)) as conn:
        _expire(conn)
        row = conn.execute(
            "SELECT * FROM purpose WHERE account=? AND tenant=? AND install=?", bound.identity
        ).fetchone()
    if row is None or row["granted"] != bound.granted:
        return None
    state = row["state"]
    require(state in ("active", "withdrawal_pending", "off", "granting"))
    stored = json.loads(row["card"])
    has_receipt = state != "granting" and (state != "withdrawal_pending" or "receipt_id" in stored)
    card = wire.validate_card(stored, receipt=has_receipt)
    if not bound.same_authority(card):
        return None
    if state in ("active", "granting") and (
        not bound.matches(card) or row["membership"] != bound.membership
    ):
        # An old disclosure is not current consent. Keep its original signed
        # binding for withdrawal, even if the destination is renamed back.
        with closing(_store(bound.path)) as conn:
            changed = conn.execute(
                "UPDATE purpose SET state='withdrawal_pending', delivery=NULL "
                "WHERE account=? AND tenant=? AND install=? AND granted=? "
                "AND state=? AND card=? AND membership=?",
                (*bound.identity, bound.granted, state, row["card"], row["membership"]),
            )
            require(changed.rowcount == 1)
        return Choice("withdrawal_pending", card)
    if has_receipt:
        require(card["action"] == ("withdraw" if state == "off" else "grant"))
    delivery = json.loads(row["delivery"]) if row["delivery"] else None
    return Choice(state, card, delivery)


def _save(bound: Base, choice: Choice) -> None:
    with closing(_store(bound.path)) as conn:
        conn.execute(
            "INSERT OR REPLACE INTO purpose VALUES (?,?,?,?,?,?,?,?)",
            (
                *bound.identity,
                bound.granted,
                choice.state,
                json.dumps(choice.card),
                json.dumps(choice.delivery) if choice.delivery else None,
                bound.membership,
            ),
        )


def granted(bound: Base) -> dict[str, Any]:
    choice = read(bound)
    if choice is None or choice.state != "active":
        raise wire.Refused
    return choice.card


# Live attempts are not receipts. Never persist a pending flag that could
# survive the only execution capable of completing it.
_pending: dict[tuple[Base, str], int] = {}
_pending_lock = threading.Lock()


@contextmanager
def sending(bound: Base, receipt: dict[str, Any]) -> Iterator[None]:
    key = (bound, receipt["receipt_id"])
    with _pending_lock:
        _pending[key] = _pending.get(key, 0) + 1
    try:
        yield
    finally:
        with _pending_lock:
            _pending[key] -= 1
            if not _pending[key]:
                del _pending[key]


def remember(bound: Base, receipt: dict[str, Any], delivery: wire.Delivery) -> None:
    # No incident retry state. A stale acknowledgement may never cross accounts,
    # replace a new choice or resurrect a purpose a member has switched off.
    with fence(bound):
        choice = read(bound)
        if (
            choice
            and choice.state == "active"
            and choice.card == receipt
            and date.fromisoformat(delivery.day) + timedelta(days=30)
            > date.fromisoformat(wire.day())
        ):
            _save(bound, Choice(choice.state, receipt, asdict(delivery)))


@dataclass(frozen=True)
class Offer:
    offer_id: str
    bound: Base
    card: dict[str, Any]
    previous: Choice | None
    policy_gen: int


_offers: dict[tuple[Path, str], Offer] = {}
_offer_lock = threading.Lock()


def _policy(bound: Base) -> int:
    store = WorkScopeStore(bound.root)
    policy = store.policy(bound.account, bound.tenant)
    require(
        not policy.paused
        and any(
            store.is_team_eligible(
                bound.account, bound.tenant, team, expected_policy_gen=policy.policy_gen
            )[0]
            for team in policy.selected_team_ids
        )
    )
    return policy.policy_gen


def _grant_offer(bound: Base) -> Offer | None:
    def handoff(send: Callable[[], None]) -> None:
        with fence(bound):
            require(_policy(bound) == generation)
            send()

    generation = _policy(bound)
    info = bound.status(handoff)
    with fence(bound):
        require(_policy(bound) == generation)
        previous = read(bound)
        if previous and previous.state == "granting":
            # Recover a lost response only for the exact local affirmative
            # gesture. Never infer one from a status receipt or an old grant.
            if info["active"] and all(info["receipt"][k] == v for k, v in previous.card.items()):
                _save(bound, Choice("active", info["receipt"]))
            # A fresh offer does not prove the prior request cannot still land.
            # Recovery is status-only; the member can instead withdraw locally.
            return None
        require(not previous or previous.state == "off")
        card = info.get("offer")
        if not card:
            return None
        require(bound.matches(card))
        offer = Offer(secrets.token_hex(16), bound, card, previous, generation)
        with _offer_lock:
            _offers[(bound.root, bound.tenant)] = offer
        return offer


def _accept(bound: Base, offer_id: str, terms_digest: str) -> None:
    key = (bound.root, bound.tenant)
    with _offer_lock:
        offer = _offers.get(key)
        if not offer or offer.offer_id != offer_id:
            raise wire.Refused
        del _offers[key]
    require(offer.bound == bound and offer.card["terms_digest"] == terms_digest)
    pending = Choice("granting", offer.card)

    def handoff(send: Callable[[], None]) -> None:
        with fence(bound):
            require(_policy(bound) == offer.policy_gen and read(bound) == offer.previous)
            _save(bound, pending)
            send()

    receipt = wire.choice(bound.root, bound.account, offer.card, "grant", handoff)
    with fence(bound):
        require(read(bound) == pending)
        _save(bound, Choice("active", receipt))


def _withdraw(bound: Base) -> None:
    # Commit the local cutoff first, even offline or when the server is dark.
    # Persist the bound *receipt*, not a parked signature. A retry signs afresh.
    with handoff_lock(bound.root, require_process=True):
        current = read(bound)
        if current is None or current.state not in ("active", "granting", "withdrawal_pending"):
            raise wire.Refused
        # Base Stop is an independent writer. Never reinsert an old choice
        # after that writer has erased it between our read and local cutoff.
        with closing(_store(bound.path)) as conn:
            changed = conn.execute(
                "UPDATE purpose SET state='withdrawal_pending' "
                "WHERE account=? AND tenant=? AND install=? AND granted=? AND card=?",
                (*bound.identity, bound.granted, json.dumps(current.card)),
            )
            require(changed.rowcount == 1)

    def handoff(send: Callable[[], None]) -> None:
        with fence(bound):
            check = read(bound)
            require(check and check.state == "withdrawal_pending" and check.card == current.card)
            send()

    card = current.card
    if "receipt_id" not in card:
        # Interrupted grant: the server may still be processing it. A negative
        # status is not proof it cannot arrive. Keep the cutoff pending until
        # the same bound receipt is available to withdraw or base Stop wins.
        remote = bound.status(handoff).get("receipt")
        if not remote or any(remote[k] != v for k, v in card.items()):
            raise wire.Refused
        card = remote
    receipt = (
        wire.choice(bound.root, bound.account, card, "withdraw", handoff)
        if card["action"] == "grant"
        else card
    )
    with fence(bound):
        check = read(bound)
        if check and check.state == "withdrawal_pending" and check.card == current.card:
            _save(bound, Choice("off", receipt, check.delivery))


def settings(
    root: Path,
    tenant: str,
    *,
    can_answer: bool,
    action: str = "get",
    offer_id: str = "",
    disclosure_digest: str = "",
    expected_viewer: object | None = None,
) -> dict[str, Any]:
    """Fail closed to a single unavailable settings view, never an exception echo."""
    from local_operator.guard.surface import served_host_can_answer
    from local_operator.harness.approval import admit_increasing

    can_answer = can_answer is True and served_host_can_answer()
    unavailable = dict(
        tenant_id=tenant,
        state="unavailable",
        paused=False,
        offer_id=None,
        disclosure_digest=None,
        disclosure=None,
        receipt_id=None,
        delivery=None,
    )
    try:
        require(can_answer and admit_increasing(capability=can_answer, signature=None))
        bound = base(root, tenant)
        # TUI worker dispatch can race a sign-out. The gesture belonged to
        # the rendered viewer, not whichever member now owns this tenant.
        require(expected_viewer is None or bound == expected_viewer)
        offer = None
        if action == "offer":
            offer = _grant_offer(bound)
        elif action == "accept":
            try:
                _accept(bound, offer_id, disclosure_digest)
            except Exception:
                if not (pending := read(bound)) or pending.state != "granting":
                    raise
        elif action == "withdraw":
            try:
                _withdraw(bound)
            except Exception:  # The durable cutoff may already be in force.
                if not (pending := read(bound)) or pending.state != "withdrawal_pending":
                    raise
        else:
            require(action == "get")
        choice = read(bound)
        policy = WorkScopeStore(root).policy(bound.account, tenant)
        require(bound.current())
        result = {**unavailable, "state": "off", "paused": policy.paused}
        if choice:
            result.update(
                state=choice.state,
                receipt_id=(
                    choice.card.get("receipt_id") if choice.state in ("active", "off") else None
                ),
                delivery=choice.delivery,
            )
            with _pending_lock:
                if (bound, choice.card.get("receipt_id")) in _pending:
                    result["delivery"] = asdict(wire.Delivery("pending", wire.day()))
        if offer:
            result.update(
                offer_id=offer.offer_id,
                disclosure_digest=offer.card["terms_digest"],
                disclosure=wire.disclosure(bound.org),
            )
        elif action == "offer" and result["state"] == "off":
            return unavailable
        return result
    except Exception:
        return unavailable
