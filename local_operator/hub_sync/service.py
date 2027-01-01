"""Check, merge and apply: the one orchestration every surface calls (design B5).

The runner, the desktop routes, the CLI and the ``agent`` tool all go through
:func:`check_items`, :func:`apply_items` and :func:`status_snapshot`; none of them
re-implements classification or wording. Everything here is SYNCHRONOUS and
blocking (registry files, ``requests`` clients, a model call in a worker loop),
so async callers reach it through ``asyncio.to_thread`` — the shape every desktop
route uses.

THE NEVER-BLINDLY-OVERWRITE ENFORCEMENT POINTS (B2.8), where they live here:
(1) the only write path takes a :class:`~local_operator.hub_sync.merge.MergeResult`
produced by ``merge_field``/``replace_field`` — there is no ``write(remote)``;
(2) proposals are validated inside ``merge_field``; (3) the apply re-verifies,
under the team registry's writer lock (agents: immediately before the write —
there is no agent registry lock, design Q4), that the row still equals the
snapshot the merge was computed from; (4) a backup of the local fields is written
BEFORE any change; (5) a large shrink forces ``needs-review`` under auto-update.

ONE WRITER AT A TIME, ACROSS PROCESSES. :func:`apply_items` takes the
:class:`~local_operator.hub_sync.store.RunnerLease` (heartbeat-renewed) for the
whole run unless it is a dry run, so the runner tick, the desktop routes, ``lop
agents|teams sync`` and the ``agent`` tool cannot compute and write the same item
concurrently (double model spend, double write). The daemon's routes additionally
serialise on the runner's ``asyncio.Lock`` (``HubSyncRunner.run_exclusive``) so a
button press queues behind a running tick instead of waiting out the lease. A
CHECK writes only ``status.json``, which has its own file lock; it does not take
the lease.

PARTIAL APPLY. Deliberately not done: an item is applied whole or not at all. The
design lets an agent's ``description`` apply while an ``instructions`` region is
unresolved; that needs per-field baselines and is listed as a follow-up rather
than half-built here. It is the conservative direction (nothing lands until a
human resolves the item).
"""

from __future__ import annotations

import contextlib
import hashlib
import hmac
import json
import logging
import os
import re
import secrets
import shutil
import tempfile
from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Iterator, Literal, Mapping, Sequence

from local_operator.agent_profiles import MAX_INSTRUCTIONS_CHARS
from local_operator.atomic_files import is_link
from local_operator.config_writer import config_write_lock
from local_operator.hub_sync import apply_origin
from local_operator.hub_sync import check as chk
from local_operator.hub_sync import provenance as prov
from local_operator.hub_sync import store as st
from local_operator.hub_sync.identity import (
    PUBLICATION_CONTRACT,
    Kind,
    LinkError,
    LinkIdentity,
    LinkOrigin,
    Visibility,
    link_origin,
    refusal_text_en,
)
from local_operator.hub_sync.merge import (
    FieldInput,
    MergeOptions,
    MergeResult,
    Resolver,
    merge_field,
    replace_field,
)
from local_operator.hub_sync.report import ApplyReport, ItemMergeReport, ItemOutcome
from local_operator.hub_sync.settings import HubSyncSettings

logger = logging.getLogger(__name__)

#: Cap on an agent's instruction body on the sync path. DERIVED, never restated:
#: it bounds the same field :data:`agent_profiles.MAX_INSTRUCTIONS_CHARS` bounds,
#: and a second literal here is how the merge came to refuse a hub update at 8,000
#: (V5 in ``merge.py``) while every other local surface admitted 10,000 — refused
#: for a cap nothing else enforced.
AGENT_INSTRUCTIONS_MAX = MAX_INSTRUCTIONS_CHARS
TEAM_BRIEF_MAX = 32_768
TEAM_DESCRIPTION_MAX = 2_000
TEAM_MANAGER_MAX = 128
TEAM_ROSTER_MAX = 64

Prefer = Literal["none", "local", "remote"]

#: The one batch/listing order: agents first, then teams, then skills. Sorted by
#: this rank instead of the kind string so a skill never lands between the two
#: kinds it was added after (the TUI's ``section_order()`` is the same list).
KIND_ORDER: dict[str, int] = {"agent": 0, "team": 1, "skill": 2}


#: How long an interactive caller waits for another process's update run before
#: refusing. Long enough to ride out a short tick, short enough that a click never
#: appears hung (the lease TTL is the bound for a CRASHED holder, not for this).
LEASE_WAIT_S = 30.0


class ConcurrentEdit(Exception):
    """The row changed between the snapshot and the write; nothing was written."""


class HubBusy(Exception):
    """Another process holds the update lease; nothing was checked or written."""


@contextlib.contextmanager
def exclusive(ctx: "HubSyncContext", wait_s: float | None = None) -> Iterator[None]:
    """Hold the cross-process update lease, or raise :class:`HubBusy` after ``wait_s``.

    Blocking (it polls); async callers reach it through ``asyncio.to_thread``.
    """

    lease = st.RunnerLease(ctx.config_dir)
    # Resolved at call time so a test (or an operator override) can shorten it.
    if not lease.acquire(LEASE_WAIT_S if wait_s is None else wait_s):
        # A live holder heartbeats, so the honest bound is the lease's own expiry:
        # it is only reached if that process died without releasing.
        left = lease.remaining_s()
        hint = (
            f"; if it is gone, its lease expires in about {int(left) + 1}s and this works again"
            if left is not None
            else "; try again shortly"
        )
        raise HubBusy(
            "another hub update is running (the update runner or a second `lop` process)" + hint
        )
    try:
        yield
    finally:
        lease.release()


@dataclass
class HubSyncContext:
    """Everything a check/apply needs, injectable for tests.

    ``client_for_tenant`` is resolved BEFORE the run (async credential
    resolution belongs to the caller); ``None`` for a tenant means "no client".
    Registries default to fresh instances per call: an apply must see the rows
    as they are on disk, not through a snapshot cache.
    """

    config_dir: Path
    config_manager: Any
    client_for_tenant: chk.ClientFor
    credential: Literal["ok", "none"] = "ok"
    resolver: Resolver | None = None
    agent_registry: Any = None
    team_registry: Any = None
    # Only private team plans supply this. Ordinary linked updates have their
    # own policy and never depend on the new-team subscription.
    admit: Callable[[], bool] | None = None
    # A policy commit holds the config writer lock: no OAuth refresh or broker
    # calls are allowed. Bound callers must supply a local-only check for it.
    policy_commit_admit: Callable[[], bool] | None = None

    def require_admission(self, *, policy_commit: bool = False) -> None:
        if self.admit is None:
            return
        check = self.policy_commit_admit if policy_commit else self.admit
        if check is None or not check():
            raise PermissionError("the signed-in Team account or subscription changed")

    def agents(self) -> Any:
        if self.agent_registry is not None:
            return self.agent_registry
        from local_operator.agents import AgentRegistry

        return AgentRegistry(self.config_dir)

    def teams(self) -> Any:
        if self.team_registry is not None:
            return self.team_registry
        from local_operator.teams import TeamRegistry

        return TeamRegistry(self.config_dir)

    def settings(self) -> HubSyncSettings:
        return HubSyncSettings.read_fresh(self.config_manager)

    def store(self) -> st.StatusStore:
        return st.StatusStore(self.config_dir)


# -- credentials -------------------------------------------------------------------------


def _clients(base_url: str, access: Any) -> tuple[chk.ClientFor, str]:
    from pydantic import SecretStr

    from local_operator.clients.radient import RadientClient

    public = RadientClient(api_key=None, base_url=base_url)
    org = (
        RadientClient(api_key=SecretStr(access.access_token), base_url=base_url) if access else None
    )

    def for_tenant(tenant_id: str | None) -> Any:
        # ``None`` = a public agent (anonymous download, design Q3). Any string,
        # even "", is an organization item and needs the signed-in person.
        return public if tenant_id is None else org

    return for_tenant, "ok" if access else "none"


async def build_clients(
    config_manager: Any, auth_store: Any | None = None
) -> tuple[chk.ClientFor, str]:
    """Async host: the per-item client picker and ``"ok"|"none"`` for the login."""

    from local_operator.providers.radient_credentials import (
        configured_radient_base_url,
        resolve_radient_oauth_access,
    )

    base_url = configured_radient_base_url(config_manager)
    access = await resolve_radient_oauth_access(
        config_manager.config_dir, base_url, store=auth_store
    )
    return _clients(base_url, access)


def build_clients_sync(config_manager: Any) -> tuple[chk.ClientFor, str]:
    """CLI host (no running loop)."""

    from local_operator.providers.radient_credentials import (
        configured_radient_base_url,
        resolve_radient_oauth_access_sync,
    )

    base_url = configured_radient_base_url(config_manager)
    access = resolve_radient_oauth_access_sync(config_manager.config_dir, base_url)
    return _clients(base_url, access)


# -- check -------------------------------------------------------------------------------


def _state_of(check: chk.ItemCheck) -> str | None:
    """The classification to persist, or None when the verdict leaves no fact to keep.

    ``local-only`` SURVIVES an ``up-to-date`` verdict, and that is the whole point
    of this gate: the verdict answers the PULL (there is nothing to fetch), while
    the classification is the PUBLISH-side fact (the hub has not seen these
    bytes). Dropping it here meant one check was enough to make a locally edited
    copy read clean-too, so no projection could say "Modified" / "local changes
    not published" until the hub moved by itself. Nothing downstream may read
    this as an incoming update: the row is stored ``up-to-date``, apply and
    apply-all select on ``verdict == "available"``, and ``auto_will_apply``
    requires the ``available``/``updating`` state.

    Every other up-to-date result keeps nothing: an equal pair is the absence of a
    fact, not a fact to report.
    """

    if check.classification is None:
        return None
    if check.verdict != "available" and check.classification.state != "local-only":
        return None
    return check.classification.state


def _differs_from_remote(c: chk.ItemCheck) -> bool:
    """Whether the local copy still differs from the hub's, by the CHECK's fingerprints.

    For the NO-WRITE arms only: nothing has changed since the check, so its two
    fingerprints still describe both sides. A missing side (an absent copy) is not a
    difference -- there are no local bytes to be unpublished.
    """

    return c.local_fp is not None and c.remote_fp is not None and c.local_fp != c.remote_fp


def _confirmed_gone_predicate(
    *,
    agents: Any,
    teams: Any,
    config_dir: Path,
    agents_complete: bool = True,
    baselines_complete: bool = True,
) -> Callable[[str, str], bool]:
    """Per-key "is this item really gone?", the second half of the prune gate.

    Every answer is EVIDENCE, never "this pass did not list it" (round-2 Q4):

    * agent -- deleted, or still on disk but NO LONGER LINKED: ``agents/<id>``
      absent from a directory that can be listed (a delete removes the directory
      and keeps the baseline), or the registry reads the definition and it
      carries no ``hub:`` marker. The Tags editor lets a person remove that
      marker, and an unlinked row is no longer a link -- it would otherwise keep
      its ``local-only`` row for ever, the very symptom this PR removes
      (round-3 M1);
    * team -- ``team_confirmed_gone``: absent AND no ``.<id>.*`` swap artifact, i.e.
      its registry's documented mid-save gap keeps the row;
    * skill -- NO baseline file (existence, not readability: an unreadable record is
      skipped by ``iter_baselines`` and looks exactly like a removed link).

    THE COMPLETENESS GATE IS PER KIND (round-3 m2): one unreadable, unrelated
    ``agent.yml`` is a reason to keep AGENT rows, not to freeze the team and
    skill rows whose own evidence is intact. A kind this predicate does not
    know is never confirmed gone.
    """

    def confirmed_gone(kind: str, local_id: str) -> bool:
        if kind == "agent":
            return (
                agents_complete
                and agents is not None
                and chk.agent_confirmed_gone(agents, local_id)
            )
        if kind == "team":
            return teams is not None and chk.team_confirmed_gone(teams, local_id)
        if kind == "skill":
            return baselines_complete and chk.skill_confirmed_gone(config_dir, local_id)
        return False

    return confirmed_gone


def record_checks(
    ctx: HubSyncContext,
    checks: Sequence[chk.ItemCheck],
    *,
    live: set[str] | None = None,
    confirmed_gone: Callable[[str, str], bool] | None = None,
) -> None:
    """Fold check results into the status store (one locked write)."""

    def fold(doc: dict[str, Any]) -> None:
        for c in checks:
            st.apply_check(
                doc,
                kind=c.kind,
                local_id=c.local_id,
                name=c.name,
                hub_id=c.hub_id,
                tenant_id=c.tenant_id,
                verdict=c.verdict,
                classification=_state_of(c),
                baseline=c.classification.baseline if c.classification else "known",
                local_fp=c.local_fp,
                remote_fp=c.remote_fp,
                reason=c.reason,
                detail=c.detail,
                reason_subclass=c.reason_subclass,
            )
            # A response that carried the server's sync_contract is an OBSERVATION
            # of the deployed source -- the only honest way the per-source
            # capability attestation becomes true (see record_server_capabilities).
            # It is credited to the base that ACTUALLY ANSWERED the check
            # (round-2 R14), never to the link's recorded source: a client pointed
            # elsewhere cannot launder its contract onto a source it never spoke
            # to (eligibility still requires served_by == identity.hub_source, so
            # a mismatch simply earns no credit).
            if c.sync_contract is not None and c.served_by:
                # FAMILY-AWARE (ENG-4410): the contract is folded under the kind
                # of the response that carried it. Agent/team responses omit the
                # skill-family fields by design (wire-freeze), so letting their
                # absence overwrite the source's skill attestation used to clear
                # ``skills``/``skill_bundles`` to 0 whenever an agent/team check
                # finished after a skill check.
                _fold_capability(doc, c.sync_contract, c.served_by, kind=c.kind)
        if live is not None:
            st.prune_items(doc, live, confirmed_gone)

    ctx.store().mutate(fold)


def _canonical_for_compare(kind: Kind, fields: Mapping[str, Any]) -> dict[str, Any]:
    """The shape two sides are compared in for AGREEMENT, normalization included.

    The merge engine normalizes text (trailing whitespace and blank edges) when
    it writes, so a fast-forwarded skill's on-disk content can differ from the
    server's canonical spelling by exactly that normalization -- and comparing
    the RAW fingerprints would then read a clean fast-forward as a real
    difference and never seed. Normalizing both sides the same way keeps the
    agreement criterion about CONTENT: a local edit that changes anything beyond
    trailing whitespace still differs and still refuses to seed.
    """

    from local_operator.hub_sync import segment as seg

    out = dict(fields)
    # Text normalizes the same way the engine writes it, for every kind.
    for key, value in list(out.items()):
        if isinstance(value, str):
            out[key] = seg.norm(value)
    if kind != "skill":
        return out
    files = out.get("files")
    if isinstance(files, list):
        out["files"] = [
            (
                {**dict(row), "content": seg.norm(str(row.get("content") or ""))}
                if isinstance(row, Mapping)
                else row
            )
            for row in files
        ]
    if "description" in out:
        out["description"] = seg.norm(str(out.get("description") or ""))
    return out


def _seed_receipt_if_agreed(
    ctx: HubSyncContext, c: chk.ItemCheck, local_fields: Mapping[str, Any] | None
) -> bool:
    """Seed the outbound receipt (A/P) at a KNOWN-AGREED point (L == R).

    THE FIRST PUBLICATION PROBLEM: an unattended push projects from an (A, P)
    receipt, and until one exists a link can never publish -- a permanently
    dormant auto-push. The honest seeding points are exactly where local and hub
    are KNOWN to agree (a pull/adopt integrates the remote content, or a manual
    publish is accepted), because there A = P's canonical text and no delta can
    be invented. Safety properties, in order:

    * the two sides must actually AGREE (fingerprint equality) -- nothing is
      seeded from a merely similar state, so a later projection never starts
      from a lie;
    * A is the LOCAL canonical text (the bytes on disk after the write), P the
      REMOTE canonical document, and the revision is the SERVER's opaque ETag --
      client-side facts only where they ARE the server's own;
    * the inbound integrated baseline ``B`` is NOT touched (seeding is not an
      integration);
    * a public origin is not special-cased here: when L == R for a public link
      the local text IS the published text, and the egress GRANT still gates the
      push itself.
    """

    if c.remote is None or not c.remote_revision or local_fields is None:
        return False
    try:
        local_fp = prov.fingerprint_snapshot(c.kind, _canonical_for_compare(c.kind, local_fields))
        remote_fp = prov.fingerprint_snapshot(c.kind, _canonical_for_compare(c.kind, c.remote))
    except Exception:  # noqa: BLE001 - an unfingerprintable state simply earns no seed
        return False
    if local_fp != remote_fp:
        return False
    record = prov.read_baseline(ctx.config_dir, c.kind, c.local_id)
    if record is None or record.identity is None:
        return False
    # LINEAGE GATE (round-3 QN9): a receipt is a durable claim that "this text
    # was accepted for this origin", so it must not be minted from content whose
    # provenance is unestablished or crosses origins. Mixed-lineage never seeds
    # (any scope); a PUBLIC origin seeds only from clean lineage, because a
    # receipt is what a later unattended push would project -- an unknown-lineage
    # public seed could be weaponised by a later flip. A non-public origin may
    # seed from unknown lineage: egress there never leaves the organization, and
    # the trusted-origin integration that produced the agreement is the same
    # evidence the lifecycle records.
    if record.lineage == "mixed-lineage":
        return False
    if record.identity.visibility == "public" and record.lineage != "clean":
        return False
    from dataclasses import replace as dc_replace

    from local_operator.hub_sync.push import receipt_for

    receipt = receipt_for(c.kind, c.remote, dict(local_fields), revision=c.remote_revision)
    try:
        prov.write_baseline(ctx.config_dir, dc_replace(record, outbound=receipt))
    except (prov.BaselineError, OSError):
        logger.debug("could not seed outbound receipt for %s %s", c.kind, c.local_id, exc_info=True)
        return False
    return True


def record_publish_origin(
    config_dir: Any,
    kind: Kind,
    local_id: str,
    *,
    hub_id: str,
    origin: LinkOrigin | None,
    accepted: Mapping[str, Any] | None = None,
) -> bool:
    """Attach the origin an ACCEPTED publication proved.

    A publication is the strongest proof of origin there is: the user named the
    destination and the hub accepted the row. The SCOPE comes from the TARGET
    the user chose, never from the accepted document -- a publicly published
    row carries its publisher's ``tenant_id`` (measured on the live hub on
    2026-10-19), so a scope read from the document would label a public
    publication as an organization link and skip the public egress grant in
    ``_eligibility``.

    A scope that conflicts with the record is REFUSED (``origin-conflict``),
    never silently relinked: the record's own tenant has to be the one the
    target names, and the record's hub id has to be the row that was
    published. An already matching identity returns True without rewriting it;
    False refuses all downstream receipt mutation. A first publication creates
    a baseline from the accepted canonical comparable fields, never local text.

    ``False`` does not undo the hub publication: it refuses local bookkeeping
    so the original link and its outbound ancestry remain untouched.
    """

    if origin is None or not hub_id:
        return False
    record = prov.read_baseline(config_dir, kind, local_id)
    if record is None:
        if not accepted:
            return False
        # The accepted canonical document, not the local authored copy, is the
        # inbound ancestor. Generalization may have changed it; using L as B
        # would allow a future pull to overwrite unintegrated local edits.
        fields = (
            prov.team_fields(
                description=str(accepted.get("description") or ""),
                manager=str(accepted.get("manager") or ""),
                members=accepted.get("members"),
                instructions=str(accepted.get("instructions") or ""),
                project=str(accepted.get("project") or ""),
            )
            if kind == "team"
            else {
                "instructions": prov.norm(accepted.get("instructions")),
                "description": prov.norm(accepted.get("description")),
            }
        )
        record = prov.make_record(kind, local_id, hub_id, origin.tenant_id, fields, "publish")
    if record.hub_id != hub_id or record.tenant_id != origin.tenant_id:
        logger.warning(
            "the published scope for %s %s does not match the linked row; leaving it untouched",
            kind,
            local_id,
        )
        return False
    identity = prov.link_identity(kind, local_id, hub_id, origin=origin)
    if identity is None:
        return False
    if record.identity is not None:
        if record.identity.link_id != identity.link_id:
            logger.warning(
                "the published scope for %s %s conflicts with its confirmed origin; "
                "leaving it untouched",
                kind,
                local_id,
            )
            return False
        # An already matching origin is compatible, not a refusal: republish
        # may advance its receipt. A different origin must never touch ancestry.
        return True
    try:
        prov.write_baseline(config_dir, replace(record, identity=identity))
    except (prov.BaselineError, OSError, ValueError):
        logger.warning(
            "could not record the published origin for %s %s; the link stays unresolved",
            kind,
            local_id,
            exc_info=True,
        )
        return False
    return True


def _retire_local_only(config_dir: Any, kind: Kind, local_id: str) -> None:
    """Clear one status row's publish-side ``local-only`` mark, if it has one.

    ONE definition for the paths that retire the mark WITHOUT a store mutate
    already in flight: an ACCEPTED manual publication (agent publish/republish,
    team publish -- the routes and the CLI both arrive at
    :func:`seed_receipt_after_publish` only after the hub's 2xx) and an unpull
    (no local bytes are left to be unpublished). The push folds that already write
    the row (``record_push_outcome``, ``_reconcile_landed_commit``) clear it inside
    their own mutate instead of taking the lock twice.

    BEST-EFFORT by construction: ``StatusStore.mutate`` skips on a busy lock and
    this never raises, because the caller's own operation already succeeded and
    the next check re-derives the row anyway.
    """

    key = st.item_key(kind, local_id)

    def fold(doc: dict[str, Any]) -> None:
        item = doc.get("items", {}).get(key)
        if item is not None:
            st.clear_local_only(item)

    try:
        st.StatusStore(config_dir).mutate(fold)
    except OSError:
        logger.debug("could not clear the local-only mark for %s %s", kind, local_id)


def published_hub_id(kind: Kind, result: Mapping[str, Any]) -> str | None:
    """The hub id an accepted publication created or updated.

    The hub's own answer: the publication result names the row it wrote
    (``agent_id`` for an agent, ``team.id`` for a team), and the accepted
    document repeats it. ``None`` when the result names neither -- the caller
    then records the row without an origin rather than guessing an id.
    """

    if not isinstance(result, Mapping):
        return None
    if kind == "team":
        team = result.get("team")
        if isinstance(team, Mapping):
            value = str(team.get("id") or "").strip()
            if value:
                return value
    else:
        value = str(result.get("agent_id") or "").strip()
        if value:
            return value
    accepted = result.get("accepted_document")
    if isinstance(accepted, Mapping):
        value = str(accepted.get("id") or "").strip()
        if value:
            return value
    return None


def seed_receipt_after_publish(
    config_dir: Any,
    kind: Kind,
    local_id: str,
    *,
    accepted: Mapping[str, Any],
    local_fields: Mapping[str, Any],
    revision: str | None,
    origin: LinkOrigin | None = None,
    hub_id: str | None = None,
) -> bool:
    """Seed A/P after an ACCEPTED manual publish/republish (parent ruling (A)b).

    The server returned the canonical document and its ETag; A is the local input
    that was published and P the accepted document. Nothing client-side is
    invented: without a revision (an older server) nothing is seeded and the link
    stays honestly ``no-receipt``. An existing inbound baseline B is untouched;
    a first publication creates B from the accepted canonical fields.

    The ORIGIN the acceptance proved is recorded as well -- the base and the
    scope the user chose -- so a published row is a CONFIRMED link instead of
    one the inventory reports as unresolved. It is recorded independently of the
    receipt: a server that answers no ETag still proved where the row went.

    THE UNPUBLISHED-CHANGES MARK IS RETIRED ON ACCEPTANCE, AFTER the origin fence and
    BEFORE the receipt guards. The fence comes first because an acceptance for a
    DIFFERENT hub row never saw this link's bytes: a publish that mints a new
    listing, or a republish/scope the fence refuses, must not clear the linked
    row's mark (round-2 m2). The revision guard comes after, because a server that
    answers no ETag still accepted the publication and the fact does not depend on
    what this machine manages to record (round-1 Q2).
    """

    if origin is not None:
        # Compatibility is a fence for BOTH mutations. A rejected destination's
        # accepted bytes/ETag must never become this link's outbound ancestry.
        if not hub_id or not record_publish_origin(
            config_dir, kind, local_id, hub_id=hub_id, origin=origin, accepted=accepted
        ):
            return False
    # ACCEPTED, and (when the caller named one) proven to be THIS row's origin.
    _retire_local_only(config_dir, kind, local_id)
    if not revision:
        return False
    from dataclasses import replace as dc_replace

    from local_operator.hub_sync.push import receipt_for

    record = prov.read_baseline(config_dir, kind, local_id)
    if record is None:
        return False
    receipt = receipt_for(kind, accepted, dict(local_fields), revision=revision)
    try:
        prov.write_baseline(config_dir, dc_replace(record, outbound=receipt))
    except (prov.BaselineError, OSError):
        return False
    return True


def _adopt_if_equal(ctx: HubSyncContext, c: chk.ItemCheck) -> None:
    """L == R with no baseline: the texts agree, so B := L (A2.3.2)."""

    if c.verdict != "up-to-date" or c.base is not None or c.local is None:
        return
    record = prov.make_record(c.kind, c.local_id, c.hub_id, c.tenant_id, c.local, "adopt")
    identity = _carried_identity(ctx, c)
    if identity is not None:
        record = replace(record, identity=identity)
    try:
        prov.write_baseline(ctx.config_dir, record)
    except (prov.BaselineError, OSError):
        logger.debug("could not adopt baseline for %s %s", c.kind, c.local_id, exc_info=True)
        return
    # The adopted baseline IS an agreed point (L == R by construction here), so
    # this is where a freshly discovered/never-pulled link first becomes able to
    # auto-push. Seeding never gates the adopt itself.
    _seed_receipt_if_agreed(ctx, c, c.local)


def resolve_source(
    ctx: HubSyncContext,
    *,
    kind: Kind,
    name: str,
    hub_source: str,
    visibility: Visibility,
    tenant_id: str | None,
) -> prov.BaselineRecord:
    """Confirm SOURCE+SCOPE for an unknown-origin (legacy) linked item.

    The adopt paths elsewhere materialize a baseline only when the texts agree;
    a legacy row that carries a hub id but no recorded source/scope is otherwise
    stuck at "unknown baseline" forever. This arm is the explicit act that
    resolves it: it names the destination source+scope, validates it against the
    configured credential-free bases the caller already vouches for (the route
    only supplies a registered source), and materializes the immutable identity
    plus a guarded baseline.

    Refusals are the point: a known scope that differs (Public vs another Org),
    or a differing hub id, is refused with ``origin-conflict`` and the prior
    bytes are left untouched -- this route can never silently relink an artifact
    or invent a ``link_id``. The real ``link_id`` comes only from the canonical
    identity tuple (``LinkIdentity.link_id``).

    A record a real pull/merge already wrote is preserved byte-for-byte apart
    from identity/scope: ownership, lineage, the remote revision, the outbound
    receipt AND the merge-base payload/fingerprint all survive -- rebuilding
    the payload from current local content would launder unintegrated edits
    into the base (review R2). The unknown marker itself stays unknown,
    because a resolve is not an integration.
    """
    from local_operator.agents import hub_origin

    # Typed refusal for a kind this surface does not resolve: resolving a NAME to
    # a source+scope is implemented for agent/team rows only; a silent
    # fallthrough routed skills through the teams registry.
    if kind not in ("agent", "team"):
        raise LinkError("unsupported-kind", f"{kind} links cannot be resolved by name")

    registry = ctx.agents() if kind == "agent" else ctx.teams()
    row = registry.get_agent_by_name(name) if kind == "agent" else registry.get_team_by_name(name)
    if row is None:
        # BEFORE any field read: a missing row must be a 404-able LookupError,
        # never an AttributeError from reading fields off None.
        raise LookupError(f"no linked {kind} named {name!r}")
    local_id = str(row.id)
    if kind == "agent":
        hub_id = hub_origin(row)
    else:
        # A team's remote id lives in its baseline record (a linked team HAS one),
        # never on the row itself.
        linked = prov.read_baseline(ctx.config_dir, kind, local_id)
        hub_id = linked.hub_id if linked is not None else None
    if hub_id is None:
        raise LookupError(f"no linked {kind} named {name!r}")
    fields = _local_fields_for(ctx, kind, row)

    identity = LinkIdentity(kind, local_id, hub_source, visibility, tenant_id, hub_id)
    existing = prov.read_baseline(ctx.config_dir, kind, local_id)
    if existing is not None and existing.identity is not None:
        # One writable origin per artifact: a differing source/scope/remote id
        # refuses here rather than relinking, and the old record is untouched.
        existing.identity.require_same_origin(identity)
    if (
        existing is not None
        and existing.recorded_by != prov.UNKNOWN_BASELINE
        and existing.hub_id == hub_id
    ):
        # A known baseline: REPLACE identity/scope on the ORIGINAL record.
        # Rebuilding the payload from current local content would make the
        # user's unintegrated edit the merge base -- the next unchanged-remote
        # apply then classifies as remote-only and erases it (review R2,
        # reproduced against the identical-code no-resolve control).
        record = replace(existing, identity=identity, scope_known=True, tenant_id=tenant_id or None)
    else:
        record = prov.make_record(kind, local_id, hub_id, tenant_id, fields, "adopt-unknown")
        record = replace(record, identity=identity, scope_known=True, lineage="unknown")
    prov.write_baseline(ctx.config_dir, record)
    return record


def _local_fields_for(ctx: HubSyncContext, kind: str, row: Any) -> Mapping[str, Any]:
    """The LOCAL fields a baseline records, matching the check/merge field maps."""
    if kind == "agent":
        return {
            "instructions": ctx.agents().get_agent_system_prompt(row.id) or "",
            "description": str(row.description or ""),
        }
    return chk.team_fields_of(row)


def check_items(
    ctx: HubSyncContext,
    *,
    kinds: Sequence[str] = ("agent", "team", "skill"),
    names: Sequence[str] | None = None,
    only_ids: set[str] | None = None,
    record: bool = True,
) -> list[chk.ItemCheck]:
    """Network check of linked items; folds the outcome into the store."""

    out: list[chk.ItemCheck] = []
    # THE PRUNE NEEDS TWO THINGS, and "the enumeration did not mention it" is
    # neither of them (round-2 Q4). One: a listing that could be read COMPLETELY --
    # an unreadable ``agent.yml``, a vanished ``agents/`` directory or an
    # unlistable baselines directory makes the answer partial, not empty. Two: a
    # per-ITEM answer that the item is really gone (``_confirmed_gone_predicate``),
    # because a complete listing still omits a team mid-swap and a skill whose
    # baseline file is corrupt. Both doubts are cheap to honour and expensive to
    # get wrong: dropping a row also drops the retry schedule, the pull/push
    # cadence and the ``applied`` backup pointer it was carrying.
    # The registries are hoisted so the SAME instances the arms enumerated answer
    # the later questions; a fresh one would re-scan into a second opinion.
    # COMPLETENESS IS TRACKED PER KIND (round-3 m2): one bystander's broken
    # ``agent.yml`` used to freeze every kind's prune, including rows whose own
    # evidence was intact.
    agents_complete = True
    baselines_complete = True
    agents: Any = None
    teams: Any = None
    if "agent" in kinds:
        agents = ctx.agents()
        out.extend(
            chk.check_hub_agents(
                agents,
                client_for_tenant=ctx.client_for_tenant,
                names=names,
                only_ids=only_ids,
            )
        )
        agents_complete = chk.agent_inventory_complete(agents)
    if "team" in kinds:
        teams = ctx.teams()
        out.extend(
            chk.check_hub_teams(
                teams,
                client_for_tenant=ctx.client_for_tenant,
                names=names,
                only_ids=only_ids,
            )
        )
    if "skill" in kinds:
        out.extend(
            chk.check_hub_skills(
                config_dir=ctx.config_dir,
                client_for_tenant=ctx.client_for_tenant,
                names=names,
                only_ids=only_ids,
            )
        )
        baselines_complete = prov.baselines_dir_listable(ctx.config_dir)
    agent_cli = apply_origin.is_agent_cli()
    for c in out:
        if not (agent_cli and c.kind == "team"):
            _adopt_if_equal(ctx, c)
    # THE ORIGIN REPAIR: a baseline written before links carried an origin has
    # no identity, and the check that just fetched the row is the proof of where
    # it came from. It runs after the adopts (which can mint the record the
    # repair then confirms) and before the store fold, so the inventory the
    # caller reads already carries the confirmed link.
    source = prov.canonical_hub_source(ctx.config_manager)
    if source:
        for index, c in enumerate(out):
            if agent_cli and c.kind == "team":
                continue  # A check can observe a team, not establish its subscription.
            attach_served_origin(ctx, c, source=source)
            # THE PROVEN-PUBLIC REPAIR runs here, once per row per check, for the
            # same reason the origin repair does: the check pass is the one place
            # every linked row is visited, and the fold below should already see
            # the repaired link. It costs a request ONLY for an unidentified row
            # that still carries a tenant (pre-fix public pulls) -- an identified
            # row is refused before any I/O, so an ordinary check sends nothing
            # new.
            repaired = repair_proven_public_scope(ctx, c, source=source)
            if repaired is not None:
                out[index] = repaired
    if record:
        # PRUNE ONLY ON A FULL CHECK, AND ONLY WHAT IT COVERED. ``live`` is a
        # GLOBAL set: ``prune_items`` deletes every stored key it does not name,
        # so a partial check (one kind, a name scope, an id set) must pass None
        # and touch nothing it did not look at. A full default check -- every
        # kind, no name or id scope -- enumerates every link that still has an
        # item, so a stored row it did not see belongs to a deleted agent/team
        # or a removed link and is dropped. THIS IS THE ONLY PATH THAT REMOVES A
        # DEAD ROW: when the default kinds gained ``skill`` (#2398) the gate
        # still read ``{"agent", "team"}`` and no caller matched it, so orphaned
        # rows lived forever -- invisible until an up-to-date row carrying a
        # ``local-only`` mark became listable (round-1 Q1: deleted agents and
        # teams kept advertising unpublished changes). The kind set is derived
        # from KIND_ORDER so a new kind cannot reopen that gap -- AND ONLY WITH
        # BOTH DOUBTS ANSWERED, per kind: that kind's listing was complete
        # (``agents_complete``/``baselines_complete``, checked inside the
        # predicate) and the per-item answer confirms the item is gone. A row
        # missing from a listing that could not read it is kept, with all its
        # bookkeeping (round-2 Q4, round-3 m2).
        live: set[str] | None = None
        confirmed_gone: Any = None
        if names is None and only_ids is None and set(kinds) == set(KIND_ORDER):
            live = {st.item_key(c.kind, c.local_id) for c in out}
            confirmed_gone = _confirmed_gone_predicate(
                agents=agents,
                teams=teams,
                config_dir=ctx.config_dir,
                agents_complete=agents_complete,
                baselines_complete=baselines_complete,
            )
        record_checks(ctx, out, live=live, confirmed_gone=confirmed_gone)
    return out


# -- merge -------------------------------------------------------------------------------


def attach_served_origin(ctx: HubSyncContext, c: chk.ItemCheck, *, source: str | None) -> bool:
    """Attach the origin a hub-served row actually came from (the repair).

    A baseline written before links carried an origin has no identity, and an
    identity-less row is a dead end: the inventory lists it as "source
    unresolved" and the desktop draws a "?" badge for a row this machine
    pulled from a source the operator trusts. The HUB proves the serving base;
    only an anonymous fetch of a tenant-free known-scope record proves public
    visibility. An authenticated detail fetch does not prove org visibility.

    Guards -- every one of them a REFUSAL, never a relink:

    * only a record that has NO identity (one attachment per row);
    * only a row the hub ACTUALLY served (an unavailable check proves
      nothing, so a row the hub no longer serves stays unresolved);
    * only when the serving base is the CONFIGURED one (a row answered by
      some other destination says nothing about this hub);
    * only a tenant-free record fetched anonymously proves public scope;
      historical tenant metadata is ambiguous (public pulls stored publisher
      tenants) and must remain unresolved until explicitly confirmed.
    """

    if not source or c.verdict == "unavailable" or not c.served_by:
        return False
    if c.served_by != source:
        return False
    record = prov.read_baseline(ctx.config_dir, c.kind, c.local_id)
    if record is None or record.identity is not None:
        return False
    if record.hub_id != c.hub_id or not record.scope_known:
        return False
    # Pre-fix public pulls stored the publisher's tenant here. An optional-auth
    # fetch cannot distinguish that from an organization row, so certifying it
    # would bypass public consent. Preserve the immutable scope and require an
    # explicit operator confirmation; only an anonymous read proves public scope.
    if record.tenant_id:
        logger.info("leaving ambiguous legacy hub scope unresolved for %s %s", c.kind, c.local_id)
        return False
    origin = link_origin(source, "public", None)
    identity = prov.link_identity(c.kind, c.local_id, record.hub_id, origin=origin)
    if identity is None:
        return False
    try:
        prov.write_baseline(ctx.config_dir, replace(record, identity=identity))
    except (prov.BaselineError, OSError, ValueError):
        logger.warning(
            "could not attach the hub origin to %s %s; the link stays unresolved",
            c.kind,
            c.local_id,
            exc_info=True,
        )
        return False
    return True


#: How long a DEFINITIVE "not served publicly" answer (a 404 to the
#: credential-free probe) suppresses the next probe of the same hub row.
#: WHY A STORED DAY, NOT A PER-PROCESS MEMO (review round 1, R2): a genuine
#: legacy ORGANIZATION row (tenant, no identity) answers 404 every time, and
#: without a memory it paid one extra GET -- up to ``REQUEST_TIMEOUT_S``,
#: serially inside ``check_items`` -- on EVERY check, forever. A per-process
#: memo would not bound that: every ``lop teams check``/``lop agents check``
#: is a fresh process, and so is each desktop backend restart. A timestamp in
#: the status store bounds it to one probe per row per day across all of
#: them. A day, because the only thing that turns that 404 into a 200 is the
#: publisher making the row public -- a rare, human-paced change -- while the
#: default check runs every 15 minutes (``settings.DEFAULT_CHECK_INTERVAL_MIN``):
#: unremembered, one org row cost up to 96 probes a day (24 h / 15 min);
#: remembered, one. The verdict is keyed by the configured source too, so
#: pointing at another hub probes afresh, and it is a backoff, not a ruling: once it lapses
#: the next check probes again and a 200 repairs the row as usual.
#: Only a 404 is remembered. A timeout, 5xx, transport error, redirect or a
#: mismatched document is "unproven" and retried on the next check: those are
#: about the network or the hub's health, not the row, and remembering one
#: would delay the operator's repair by a day after a passing outage.
PUBLIC_PROBE_BACKOFF = timedelta(days=1)

#: Status-store key for the probe verdicts above:
#: ``{"<kind>:<hub_id>": {"source": <hub source>, "not_public_at": <iso>}}``.
PUBLIC_PROBE_STORE_KEY = "public_scope_probes"

PublicProbe = Literal["public", "not-public", "unproven"]


def _probe_public_scope(client: Any, kind: str, hub_id: str) -> PublicProbe:
    """Whether the hub serves ``hub_id`` to a request carrying NO credential.

    The hub's detail routes are optional-auth and scope-resolved from the ROW:
    a public row is answered to anyone, an organization row only to an entitled
    member and 404 to everyone else. So a 200 to a credential-less request is
    the route's own definition of public, and it is the only answer read as
    ``"public"``. A 404 is ``"not-public"`` (an org row, or gone) -- the one
    definitive "no", which :data:`PUBLIC_PROBE_BACKOFF` remembers. Everything
    else -- a 5xx, a timeout, a transport error, a redirect (some other URL
    answered) or a document naming a different id -- is ``"unproven"``. The
    caller changes nothing on either "no".

    ``with_credential=False`` is passed explicitly even though the caller hands
    in the public (key-less) client: the probe must never send a bearer, and
    that must not depend on which client a context happens to supply.
    ``credential_free=True`` closes the other door (review round 1, R1):
    ``requests`` would otherwise attach an ambient ``~/.netrc`` entry for the
    hub's host as Basic auth, and a 200 to a request that could have
    authenticated proves nothing about public visibility.
    """

    try:
        if kind == "team":
            document: Any = client.get_team(
                hub_id,
                with_credential=False,
                credential_free=True,
                timeout=chk.REQUEST_TIMEOUT_S,
            )
        elif kind == "agent":
            document = client.get_agent(
                hub_id,
                with_credential=False,
                credential_free=True,
                timeout=chk.REQUEST_TIMEOUT_S,
                refuse_redirects=True,
            )
        else:
            return "unproven"
    except Exception as exc:  # noqa: BLE001 - any failure proves nothing, so nothing changes
        logger.debug("public-scope probe failed for %s %s", kind, hub_id, exc_info=True)
        return "not-public" if getattr(exc, "status_code", None) == 404 else "unproven"
    if document is None:
        # ``get_agent`` reads a 404 as "not found" and returns None.
        return "not-public" if kind == "agent" else "unproven"
    if isinstance(document, Mapping) and isinstance(document.get("result"), Mapping):
        # The agent detail route answers in the API-wide envelope; the team
        # client unwraps it already.
        document = document["result"]
    if isinstance(document, Mapping) and str(document.get("id") or "") == hub_id:
        return "public"
    return "unproven"


def _probe_key(kind: str, hub_id: str) -> str:
    return f"{kind}:{hub_id}"


def _probe_backed_off(ctx: HubSyncContext, kind: str, hub_id: str, source: str) -> bool:
    """True while a remembered 404 for this row and source is younger than a day."""

    entry = (ctx.store().load().get(PUBLIC_PROBE_STORE_KEY) or {}).get(_probe_key(kind, hub_id))
    if not isinstance(entry, Mapping) or entry.get("source") != source:
        return False
    try:
        at = datetime.strptime(str(entry.get("not_public_at")), "%Y-%m-%dT%H:%M:%SZ")
    except ValueError:
        return False  # an unreadable stamp suppresses nothing
    age = datetime.now(timezone.utc) - at.replace(tzinfo=timezone.utc)
    # A stamp from the future (clock moved back) is read as stale, not as forever.
    return timedelta(0) <= age < PUBLIC_PROBE_BACKOFF


def _remember_probe(
    ctx: HubSyncContext, kind: str, hub_id: str, source: str, verdict: PublicProbe
) -> None:
    """Stamp a 404 verdict; clear the entry once the row is proven public."""

    if verdict == "unproven":
        return
    key = _probe_key(kind, hub_id)

    def fold(doc: dict[str, Any]) -> None:
        probes = doc.get(PUBLIC_PROBE_STORE_KEY)
        if not isinstance(probes, dict):
            probes = doc[PUBLIC_PROBE_STORE_KEY] = {}
        if verdict == "public":
            probes.pop(key, None)
            if not probes:
                doc.pop(PUBLIC_PROBE_STORE_KEY, None)
        else:
            probes[key] = {"source": source, "not_public_at": prov.now_iso()}

    ctx.store().mutate(fold)


def repair_proven_public_scope(
    ctx: HubSyncContext, c: chk.ItemCheck, *, source: str | None
) -> chk.ItemCheck | None:
    """Relink a legacy tenant-carrying row to PUBLIC once the hub proves it public.

    WHY. Before the public pull stopped recording the document's ``tenant_id``
    (the PUBLISHER's, which a public row carries), a public pull wrote that
    tenant into the baseline. Such a row has a tenant and no identity, and every
    other path refuses it on purpose: :func:`attach_served_origin` will not
    certify a tenant row from an optional-auth read, and :func:`resolve_source`
    refuses Public against a known org scope. Those refusals are right for a
    GUESS; this is not one. A 200 to a credential-free GET of the exact hub id is
    the public route's definition of public, so the stored tenant was never a
    scope and the row is repaired to the identity a fresh public pull mints.

    Fail-closed guards, each a no-op that leaves the record byte-identical:

    * agent/team only, and only the configured hub (``source``);
    * only a record with NO identity and a truthy tenant (an identified row is
      refused before any request, so an ordinary check sends nothing new);
    * only the public client the context supplies (``client_for_tenant(None)``),
      addressing the configured base, with no credential on the request;
    * only a 200 whose document names the same id -- see
      :func:`_probe_public_scope` for what counts as "not proven";
    * at most one probe per row per day after a 404 (:data:`PUBLIC_PROBE_BACKOFF`);
    * one direction only: unproven-org becomes proven-public, never the reverse.

    The repair is NOT an integration: merge-base fields, fingerprint, remote
    revision, lineage, outbound receipt and ``recorded_by`` are kept exactly.
    PRIVACY: the new identity has a new ``link_id`` with no stored policy and no
    public egress grant, so its policy is the creation default
    (``auto_push=False``) and :func:`_eligibility` answers
    ``unsafe-publication`` until the operator gives destination-specific
    consent (``policies.update_policy(confirm_public_egress=True)``). Nothing
    here can enable an outbound write.

    Returns the check re-read under the repaired scope (so the store fold
    records the public link), or ``None`` when nothing changed.
    """

    if c.kind not in ("agent", "team") or not source:
        return None
    record = prov.read_baseline(ctx.config_dir, c.kind, c.local_id)
    if record is None or record.identity is not None or not record.tenant_id:
        return None
    if record.hub_id != c.hub_id:
        return None
    client = ctx.client_for_tenant(None)
    if client is None or chk._served_by(client) != source:
        return None
    if _probe_backed_off(ctx, c.kind, record.hub_id, source):
        return None
    verdict = _probe_public_scope(client, c.kind, record.hub_id)
    if verdict != "public":
        _remember_probe(ctx, c.kind, record.hub_id, source, verdict)
        return None
    origin = link_origin(source, "public", None)
    identity = prov.link_identity(c.kind, c.local_id, record.hub_id, origin=origin)
    if identity is None:
        return None
    repaired = replace(record, tenant_id=None, scope_known=True, identity=identity)
    try:
        prov.write_baseline(ctx.config_dir, repaired, proven_public_rescope=True)
    except (prov.BaselineError, OSError, ValueError):
        logger.warning(
            "could not repair the legacy hub scope of %s %s; the link stays unresolved",
            c.kind,
            c.local_id,
            exc_info=True,
        )
        return None
    # A row once answered 404 and now public must not keep a stale stamp.
    _remember_probe(ctx, c.kind, record.hub_id, source, "public")
    # The tenant is deliberately absent from this line: it is the publisher's.
    logger.info(
        "repaired legacy hub scope to public for %s %s (hub %s)",
        c.kind,
        c.local_id,
        record.hub_id,
    )
    # Re-read this one row under its repaired (tenant-free) scope so the fold
    # records what the public client is now served, not the stale org-scoped
    # answer -- often ``no-credential`` when nobody is signed in. One more
    # GET (two for an agent whose detail read falls to the zip download), once
    # per repaired row, never on later checks. It is the ORDINARY public check:
    # its team/agent detail read (``check._detail_read_auth``) and the agent's
    # public zip fallback are both ``credential_free`` -- no credential, not
    # even an ambient ``~/.netrc`` entry ``requests`` would attach as Basic
    # auth, and no redirect -- otherwise this fold could record a signed-in
    # answer as what the public is served, and leak the netrc secret to the hub.
    try:
        if c.kind == "team":
            again = chk.check_hub_teams(
                ctx.teams(), client_for_tenant=ctx.client_for_tenant, only_ids={c.local_id}
            )
        else:
            again = chk.check_hub_agents(
                ctx.agents(), client_for_tenant=ctx.client_for_tenant, only_ids={c.local_id}
            )
    except Exception:  # noqa: BLE001 - the repair stands; the fold keeps the scope fix
        logger.debug("re-check after scope repair failed for %s", c.local_id, exc_info=True)
        again = []
    if again:
        return again[0]
    return replace(c, tenant_id=None, link_id=identity.link_id)


def _specs(kind: str) -> list[tuple[str, str, int | None, int | None]]:
    """``(field, merge kind, max_chars, max_items)`` per comparable field."""

    if kind == "team":
        return [
            ("description", "text", TEAM_DESCRIPTION_MAX, None),
            ("manager", "scalar", TEAM_MANAGER_MAX, None),
            ("members", "roster", None, TEAM_ROSTER_MAX),
            ("instructions", "markdown", TEAM_BRIEF_MAX, None),
            ("project", "markdown", TEAM_BRIEF_MAX, None),
        ]
    return [
        ("instructions", "markdown", AGENT_INSTRUCTIONS_MAX, None),
        ("description", "text", None, None),
    ]


def _resolver_for(ctx: HubSyncContext, allow_llm: bool) -> Resolver | None:
    if not allow_llm:
        return None
    if ctx.resolver is not None:
        return ctx.resolver
    from local_operator.hub_sync.resolver import LlmResolver

    return LlmResolver(ctx.config_manager)


def _empty_of(kind: str) -> Any:
    return [] if kind == "roster" else ""


def _field_inputs(c: chk.ItemCheck) -> list[tuple[FieldInput, int | None, int | None]]:
    out = []
    for name, kind, max_chars, max_items in _specs(c.kind):
        base = None
        if c.base is not None:
            base = c.base.get(name, _empty_of(kind))
        out.append(
            (
                FieldInput(
                    field=name,
                    kind=kind,  # type: ignore[arg-type]
                    base=base,
                    local=(c.local or {}).get(name, _empty_of(kind)),
                    remote=(c.remote or {}).get(name, _empty_of(kind)),
                ),
                max_chars,
                max_items,
            )
        )
    return out


def _summary(results: Sequence[MergeResult]) -> dict[str, int]:
    total: dict[str, int] = {}
    for r in results:
        for k, v in r.counts.items():
            total[k] = total.get(k, 0) + v
    return {k: v for k, v in total.items() if k != "unchanged"} | {
        "unresolved": total.get("unresolved", 0)
    }


def _failure_class(results: Sequence[MergeResult]) -> str | None:
    for r in results:
        if r.engine.failure_class:
            return r.engine.failure_class
    return None


def merge_item(
    ctx: HubSyncContext,
    c: chk.ItemCheck,
    *,
    prefer: Prefer = "none",
    acknowledge_unknown_baseline: bool = False,
    replace: Literal[None, "remote", "local"] = None,
    allow_llm: bool = True,
) -> ItemMergeReport:
    """Compute (never write) the merge of one checked item."""

    resolver = _resolver_for(ctx, allow_llm)
    results: list[MergeResult] = []
    for inp, max_chars, max_items in _field_inputs(c):
        if replace is not None:
            results.append(replace_field(inp, take=replace))
        else:
            results.append(
                merge_field(
                    inp,
                    MergeOptions(
                        prefer=prefer,
                        allow_llm=allow_llm,
                        acknowledge_unknown_baseline=acknowledge_unknown_baseline,
                        max_chars=max_chars,
                        max_items=max_items,
                        resolver=resolver,
                        follow_remote_order=c.kind == "team",
                    ),
                )
            )
    warnings = tuple(dict.fromkeys(w for r in results for w in r.warnings))
    outcomes = {r.outcome for r in results}
    replaced: dict[str, Any] = {}
    message = ""
    error_class: str | None = None
    if "refused" in outcomes:
        outcome = "refused"
        first = next(r for r in results if r.outcome == "refused")
        message = f"{first.field} {first.refusal}"
        error_class = "merge-refused"
    elif "needs-review" in outcomes:
        outcome = "needs-review"
        failure = _failure_class(results)
        if failure and failure not in ("invalid-output",):
            error_class = failure
        else:
            error_class = "merge-refused"
        if c.base is None and not acknowledge_unknown_baseline:
            message = (
                "the baseline is unknown (this copy was edited before hub tracking "
                "began), so a deliberate deletion cannot be told from a hub addition — "
                "not applied. Re-run with --accept-unknown-baseline to take hub additions "
                "(nothing of yours is deleted)."
            )
    elif "merged" in outcomes:
        outcome = "merged"
        if replace == "remote":
            replaced = {
                r.field: (c.local or {}).get(r.field) for r in results if r.outcome == "merged"
            }
    else:
        outcome = "unchanged"
    if outcome == "merged" and c.kind == "team":
        warnings += _missing_roles(ctx, results)
    return ItemMergeReport(
        kind=c.kind,
        local_id=c.local_id,
        name=c.name,
        hub_id=c.hub_id,
        outcome=outcome,
        fields=tuple(results),
        applied=False,
        error_class=error_class,
        message=message,
        warnings=warnings,
        replaced=replaced,
        classification=c.classification.state if c.classification else None,
    )


def _deletion_covered(report: ItemMergeReport) -> bool:
    """True when every field's shrink is explained by deterministic removals.

    The item-level mirror of :func:`merge.deletion_covered`: an item is covered
    only if EVERY merged field is (a single unexplained field keeps the refusal).
    """
    from local_operator.hub_sync.merge import deletion_covered

    merged = [r for r in report.fields if r.outcome == "merged"]
    return bool(merged) and all(deletion_covered(r) for r in merged)


def _missing_roles(ctx: HubSyncContext, results: Sequence[MergeResult]) -> tuple[str, ...]:
    """A roster naming a role nobody has installed is a warning, never a refusal (A7)."""

    roster = next((r for r in results if r.field == "members" and r.outcome == "merged"), None)
    if roster is None or not isinstance(roster.merged, list):
        return ()  # a roster is always a list; the other arms only narrow the type
    slots = roster.merged
    try:
        from local_operator.agent_profiles import list_seeds

        known = {a.name.casefold() for a in ctx.agents().list_agents()} | {
            s.casefold() for s in list_seeds()
        }
    except Exception:  # noqa: BLE001 - a warning must never block an apply
        return ()
    return tuple(
        f"missing-role:{slot['role']}"
        for slot in slots
        if slot["kind"] == "agent" and slot["role"].casefold() not in known
    )


# -- apply -------------------------------------------------------------------------------


def _merged_fields(c: chk.ItemCheck, report: ItemMergeReport) -> dict[str, Any]:
    fields = dict(c.local or {})
    for r in report.fields:
        if r.outcome == "merged":
            fields[r.field] = r.merged
    return fields


def _would_empty_a_text_field(c: chk.ItemCheck, report: ItemMergeReport) -> bool:
    """True when a merged TEXT field is empty although the baseline still has text.

    The complement of the survivor proof: removals the engine EXPLAINED are still
    removals, and auto-applying one that empties a field the hub published would
    discard text nobody signed off on. Roster/scalar fields are not text loss and
    keep their own rules.
    """

    if not isinstance(c.base, Mapping):
        return False
    merged = _merged_fields(c, report)
    for name, merge_kind, _max_chars, _max_items in _specs(c.kind):
        if merge_kind not in ("text", "markdown"):
            continue
        base_value = c.base.get(name)
        if not (isinstance(base_value, str) and base_value.strip()):
            continue
        if not str(merged.get(name) or "").strip():
            return True
    return False


def _write_agent(ctx: HubSyncContext, c: chk.ItemCheck, merged: Mapping[str, Any]) -> None:
    from local_operator.agents import _apply_hub_update

    registry = ctx.agents()
    agent = registry.get_agent(c.local_id)
    # Design Q4: agents have no persistence lock, so this fingerprint re-check is
    # a narrow-window guard, not an airtight one. Accepted for this PR.
    current = chk._agent_fields(
        registry.get_agent_system_prompt(c.local_id), str(agent.description or "")
    )
    if prov.fingerprint_agent(current["instructions"], current["description"]) != c.local_fp:
        raise ConcurrentEdit("the agent changed while the merge was being computed")
    remote = c.remote or {}
    ctx.require_admission()
    _apply_hub_update(
        registry,
        agent,
        c.hub_id,
        merged["instructions"],
        merged["description"],
        baseline=(remote.get("instructions", ""), remote.get("description", "")),
    )


def _carried_members(members: Any, current: Any) -> list[Any]:
    """``members`` with the stored row's overrides copied onto its surviving slots.

    The merged roster is the HUB's shape -- ``{role, kind, count}``
    (:func:`hub_sync.provenance.normalize_roster`) -- so rebuilding the members
    from it would silently WIPE every local ``tier``/``effort`` the operator had
    pinned: the merge touched the roster, the overrides never ride the wire, and
    nothing else would put them back. Copied by ``(kind, role)``, first match,
    the same lookup a launch resolves with.

    ``current`` is the row this happens against, and the caller re-runs this with
    the row RE-READ UNDER THE WRITER LOCK: the merge's own fingerprint describes
    the roster and ``normalize_roster`` drops overrides, so an override edited
    inside the merge window would otherwise be overwritten by the older value
    with nothing to notice. That second pass receives this function's own OUTPUT,
    so it accepts a slot either as the hub's mapping or as a built member -- the
    two passes must be idempotent.
    """
    from local_operator.teams import TeamMember, find_member

    rebuilt: list[Any] = []
    for slot in members or []:
        member = slot if isinstance(slot, TeamMember) else TeamMember(**slot)
        stored = find_member(getattr(current, "members", None), member.role, kind=member.kind)
        if stored is not None and not stored.is_default():
            member = member.model_copy(update={"tier": stored.tier, "effort": stored.effort})
        rebuilt.append(member)
    return rebuilt


def _write_team(ctx: HubSyncContext, c: chk.ItemCheck, report: ItemMergeReport) -> None:
    from local_operator.teams import TeamEditFields

    # The merged values verbatim: for ``members`` that is the HUB's shape
    # (``{role, kind, count}``), which ``TeamEditFields`` coerces into members
    # with no overrides. The carry-forward happens in ``precondition`` below,
    # where the row has been re-read under the writer lock.
    payload: dict[str, Any] = {r.field: r.merged for r in report.fields if r.outcome == "merged"}
    fields = TeamEditFields(**payload)

    def precondition(current: Any) -> None:
        ctx.require_admission()
        now_fp = prov.fingerprint_team(chk.team_fields_of(current))
        if now_fp != c.local_fp:
            raise ConcurrentEdit("the team changed while the merge was being computed")
        # ``precondition`` is the only hook that sees the row RE-READ UNDER THE
        # WRITER LOCK and still runs before anything is staged, so the roster
        # the overrides carry forward FROM is read here rather than outside: a
        # read taken while computing the merge leaves a window in which an
        # override edited since is silently replaced by the older value, and the
        # fingerprint above cannot catch it -- it describes the roster, and
        # ``normalize_roster`` drops overrides.
        if "members" in payload:
            fields.members = _carried_members(payload["members"], current)

    # Attribute this edit in the profile-transaction journal (``source`` plus
    # the AFTER image): the evidence ``network/move_team.py`` ("Hub roster
    # additions") needs to tell a hub-applied roster change from a local or
    # agent edit. What the subscription was AT APPLY TIME is recorded here,
    # because the reader re-checks it NOW as well (operator decision a-02ff:
    # "Any active subscription counts"). Never authority on its own.
    from local_operator.definition_transaction import (
        definition_lock,
        edit_source,
        team_image,
    )

    registry = ctx.teams()
    origin = apply_origin.current()
    with definition_lock(ctx.config_dir):
        link = apply_origin.team_subscription(ctx.config_dir, c.local_id)
        source: dict[str, Any] = {
            "kind": "hub",
            "team_id": c.local_id,
            "link_id": link["link_id"] if link else None,
            "hub_id": c.hub_id,
            "tenant_id": c.tenant_id,
            "hub_source": link["hub_source"] if link else None,
            "remote_revision": c.remote_revision or None,
            "policy_revision": link["policy_revision"] if link else None,
            "subscribed": bool(link and link["subscribed"]),
            "trigger": origin.trigger if origin else None,
            "authorized_by": origin.authorized_by if origin else None,
        }
        if "members" in payload or "manager" in payload:
            from local_operator.network.move_team import hub_added_role_digests

            before = team_image(registry, c.local_id)
            if before is not None:
                # Agent and team writers share this lock. Read the role content
                # at the write, not while planning the merge or using file times.
                source["added_role_digests"] = hub_added_role_digests(
                    ctx.config_dir, before, {**before, **payload}
                )
        with edit_source(source):
            registry.update_team(c.local_id, fields, precondition=precondition)


def _carried_identity(ctx: HubSyncContext, c: chk.ItemCheck) -> LinkIdentity | None:
    """The identity a baseline rewrite has to carry forward.

    A rewrite that dropped it would turn a CONFIRMED link back into an
    identity-less row: the links inventory would list it as "source
    unresolved" again and the "?" badge would come back for a row the
    operator already confirmed. The record on disk is the authority -- the
    same shape the skill merge carries forward.
    """

    try:
        current = prov.read_baseline(ctx.config_dir, c.kind, c.local_id)
    except (prov.BaselineError, OSError):
        return None
    return current.identity if current is not None else None


def _advance_baseline(ctx: HubSyncContext, c: chk.ItemCheck, recorded_by: str) -> None:
    """B := the remote text just integrated (see ``merge`` docstring).

    The record also carries the OPAQUE revision the remote was read at
    (``c.remote_revision``) when the check exposed one: it is the fallback
    expected token a later conditional write sends, and ``write_baseline``
    preserves the last known one when a caller cannot supply a fresh value.
    """

    if c.remote is None:
        return
    ctx.require_admission()
    record = prov.make_record(c.kind, c.local_id, c.hub_id, c.tenant_id, c.remote, recorded_by)
    if c.remote_revision:
        record = replace(record, remote_revision=c.remote_revision)
    identity = _carried_identity(ctx, c)
    if identity is not None:
        record = replace(record, identity=identity)
    prov.write_baseline(ctx.config_dir, record)
    _mark_integrated(ctx, c, integrated=True)


def _agreement_is_genuine(c: chk.ItemCheck) -> bool:
    """Whether the CHECK itself proves genuine canonical L == R (round-3 delta R21).

    The verdict alone is NOT that proof: the check maps classification
    ``local-only`` (L != R, R == B -- a locally edited row) to the SAME
    ``up-to-date`` verdict an equal pair gets, and an equality read that could
    not expose a revision (the zip fallback) gives a conditional write nothing
    to stand on. A genuine agreement is exactly: the classification says
    ``up-to-date``, the fingerprints are equal, and a live revision exists.
    """

    state = c.classification.state if c.classification is not None else None
    return bool(
        state == "up-to-date"
        and c.local_fp is not None
        and c.local_fp == c.remote_fp
        and c.remote_revision
    )


def _mark_integrated(
    ctx: HubSyncContext,
    c: chk.ItemCheck,
    *,
    integrated: bool = False,
    agreement: bool = False,
) -> None:
    """Record that remote content from the link's OWN origin integrated here.

    THE LINEAGE LIFECYCLE, in one place (round-3 QN7): ``resolve_source`` can
    only ever say ``unknown`` -- it proves who the origin is, not that content
    from it ever landed. A pull/apply (or a genuine L == R agreement with a live
    revision) that read through the link's OWN recorded base IS that landing, so
    the record advances to ``clean``. The CALLER must state which proof it has;
    no claim is refused, because an unqualified ``up-to-date`` verdict is not
    evidence (round-3 delta R21: ``local-only`` rides it too):

    * ``integrated=True`` -- this call WROTE remote-derived content (the
      baseline advance / the skill write). A real integration event.
    * ``agreement=True`` -- the caller proved genuine canonical L == R; the
      gate re-checks ``_agreement_is_genuine`` anyway (defense in depth), so a
      local-only verdict can never mark, lineage or revision, no matter which
      path arrives here.

    Guards, all refusals:

    * no identity, or no corroborated ``served_by`` -> no write;
    * a base that is not the recorded ``hub_source`` -> no write (an integration
      answered by another source says nothing about this origin);
    * ``mixed-lineage`` never advances (that is the state the guard exists for)
      and ``clean`` is left alone; only the unestablished states flip.

    This must NEVER launder: a local edit, a mixed-origin state, or an
    unlinked/local-only row has no path through here at all -- only the two
    trusted-origin events reach it, and both were read from the origin the
    identity names.
    """

    from dataclasses import replace as dc_replace

    if not integrated and not (agreement and _agreement_is_genuine(c)):
        return
    if not c.served_by:
        return
    record = prov.read_baseline(ctx.config_dir, c.kind, c.local_id)
    if record is None or record.identity is None:
        return
    if c.hub_id != record.hub_id or c.served_by != record.identity.hub_source:
        return
    updated = record
    if record.lineage not in ("clean", "mixed-lineage"):
        updated = dc_replace(updated, lineage="clean")
    if record.recorded_by == prov.UNKNOWN_BASELINE:
        # The resolve only LINKED the item to a source ("adopt-unknown" does not
        # vouch for its content); this agreement with the origin (content equal
        # to a live-revision read that came from the recorded base) IS the
        # verification A2.3 asks for, so the record advances to a vouching one.
        updated = dc_replace(updated, recorded_by="adopt")
    if c.remote_revision:
        # Even when the revision is unchanged, repair records written by older
        # runtimes with a mismatched (revision, fields) pair: the unconditional
        # read selected by ``_trusted_validator`` just supplied the real body.
        # The revision is the ancestry fact this agreement observed, and the
        # fallback expected token a later conditional write uses.
        updated = dc_replace(updated, remote_revision=c.remote_revision)
        if c.remote is not None:
            # THE REVISION AND THE FIELDS MOVE TOGETHER (stale-baseline incident,
            # 2026-11-04). ``remote_revision`` is the validator the next check
            # sends as If-None-Match, and a 304 answer makes the check use THESE
            # fields as the hub's document at that revision. Advancing only the
            # revision left a record claiming "revision X holds the old text":
            # after a push (which deliberately leaves B alone) and a later L == R
            # agreement, the next push merged onto the old text under a passing
            # CAS and republished it. A genuine agreement means the remote just
            # read IS what is integrated here, so it is the honest B.
            updated = dc_replace(
                updated,
                fields=dict(c.remote),
                fingerprint=prov.fingerprint_fields(c.kind, c.remote),
            )
    # The hub content just integrated here is the honest merge base for the
    # NEXT push too: without this, a link that pulled the head would still push
    # against the receipt's older revision and be refused ``stale-base`` once
    # before the refusal itself refreshed it.
    rebased = rebased_outbound_receipt(updated.outbound, c, integrated=True)
    if rebased is not None:
        updated = dc_replace(updated, outbound=rebased)
    if updated == record:
        return
    try:
        prov.write_baseline(ctx.config_dir, updated)
    except (prov.BaselineError, OSError, LinkError):
        logger.debug("could not record integration lineage for %s %s", c.kind, c.local_id)


def _local_fields_for_backup(c: chk.ItemCheck) -> dict[str, Any]:
    return dict(c.local or {})


def _apply_skill(
    ctx: HubSyncContext,
    c: chk.ItemCheck,
    *,
    prefer: Prefer = "none",
    replace: Literal[None, "remote", "local"] = None,
    dry_run: bool = False,
    auto: bool = False,
    allow_llm: bool = True,
) -> ItemMergeReport:
    """Merge and WRITE one skill through the journaled managed-skill storage.

    A skill's local copy is a managed alias directory, so the write path is the
    crash-safe staged swap (journal + backup + concurrent-edit re-verification +
    policy CAS) that ``ManagedSkillStorage`` owns -- NEVER a bare filesystem
    write and never a generic-field write. The baseline advances ONLY inside that
    same transaction (the storage finalizes it), which is what makes the old
    "baseline moved, bytes did not" failure impossible.

    Merge model (frozen): local == baseline fast-forwards to the remote document;
    both sides changed -> per-FILE three-way merge through the shared engine;
    any unresolved file -> a conflict report with NOTHING written and the
    baseline NOT advanced.
    """
    from local_operator.hub_sync.outbound import (
        merge_skill_document,
        skill_merge_refusal_message,
    )
    from local_operator.hub_sync.skill_document import (
        SkillDocument,
        SkillValidationError,
    )
    from local_operator.hub_sync.skill_storage import ManagedSkillStorage
    from local_operator.hub_sync.transactions import TransactionError

    # FORM DISPATCH, BEFORE any document parsing: a bundle link is never a
    # text merge. Its content identity is a tree hash and the only valid write
    # is the whole-directory fast-forward below, so a record OR a remote row
    # that says ``bundle`` routes there (and a flipped form is refused by name
    # rather than parsed as the other shape).
    record_probe = prov.read_baseline(ctx.config_dir, "skill", c.local_id)
    remote_is_bundle = isinstance(c.remote, Mapping) and "bundle" in c.remote
    local_is_bundle = record_probe is not None and "bundle" in (record_probe.fields or {})
    if remote_is_bundle or local_is_bundle:
        return _apply_skill_bundle(
            ctx,
            c,
            record=record_probe,
            replace=replace,
            dry_run=dry_run,
            auto=auto,
            remote_is_bundle=remote_is_bundle,
        )

    key = st.item_key(c.kind, c.local_id)

    def fold(fn: Callable[[dict[str, Any]], None]) -> None:
        def inner(doc: dict[str, Any]) -> None:
            item = doc.setdefault("items", {}).get(key)
            if item is not None:
                fn(item)

        ctx.store().mutate(inner)

    def fail(cls: str, message: str, outcome: ItemOutcome = "failed") -> ItemMergeReport:
        if not dry_run and cls == "merge-refused":
            from local_operator.hub_sync.push import PushOutcome

            # Refusing an inbound merge must not strand the next outbound push
            # on older ancestry either. B and every local file stay untouched;
            # only P/revision move to the head this check just read.
            rebase_outbound_after_refusal(ctx, c, PushOutcome("needs-review", reason=cls))
        fold(lambda item: st.record_failure(item, cls, message))
        return ItemMergeReport(
            c.kind,
            c.local_id,
            c.name,
            c.hub_id,
            outcome,
            error_class=cls,
            message=message,
        )

    record = prov.read_baseline(ctx.config_dir, "skill", c.local_id)
    if record is None or record.identity is None or record.local_alias is None:
        # A legacy/unknown-origin skill link has no writer identity or alias:
        # refusing here is exactly what keeps a baseline from advancing without
        # a write (the invariant the QA repro tripped over).
        return fail("baseline-unknown", "this skill link has no writer identity yet", "refused")
    alias = record.local_alias
    # ABSENT CONTENT IS NOT A DIFF. The recorded state (not a missing directory)
    # is the authority: an explicitly absent link has nothing to compare or
    # merge, so an apply installs the remote document WHOLESALE -- the same
    # shape ``install_skill`` writes for a fresh link -- and never reports
    # ``unchanged`` or computes a three-way merge against bytes that are not
    # there.
    #
    # The CHECK's fact is carried too: if a pull landed between the check and
    # this apply, the record is present but this row still has no local side.
    # Installing wholesale is safe there because the storage re-verifies under
    # its lock (``expected_fingerprint`` is None, so existing bytes refuse with
    # ``local-concurrent-edit``) -- never a bogus "invalid skill document".
    absent = c.content_state == "absent" or record.content_state == "absent"

    try:
        remote_doc = SkillDocument.from_json(dict(c.remote or {}))
        local_doc = None if absent else SkillDocument.from_json(dict(c.local or {}))
        base_doc = None if absent else (SkillDocument.from_json(dict(c.base)) if c.base else None)
    except SkillValidationError as exc:
        return fail("merge-refused", f"the skill document is invalid: {exc}", "refused")

    results: list[MergeResult] = []
    if absent:
        if replace == "local":
            # "Keep my side" has no side to keep: pretending otherwise would
            # install the hub's bytes under a request that asked for the
            # opposite. Refuse by name and write nothing.
            return fail(
                "merge-refused",
                "there is no local copy to keep: this link is subscribed without content",
                "refused",
            )
        merged: SkillDocument | None = remote_doc
    elif replace == "remote":
        merged = remote_doc
    elif replace == "local":
        merged = local_doc
    else:
        if local_doc is None:
            # Unreachable: an absent row took the wholesale branch above. The
            # guard keeps a three-way merge from ever running against nothing.
            return fail("merge-refused", "the local skill document is missing", "refused")
        merged_json, results = merge_skill_document(
            base_doc.to_json() if base_doc is not None else None,
            local_doc.to_json(),
            remote_doc.to_json(),
            opts=MergeOptions(
                prefer=prefer,
                allow_llm=allow_llm,
                resolver=_resolver_for(ctx, allow_llm),
            ),
        )
        merged = None
        if merged_json is not None:
            merged = SkillDocument.from_json(dict(merged_json))
    if merged is None:
        # The per-file results say WHICH files blocked and how; a blanket
        # "edit against a removal" misdescribed plain edit/edit conflicts.
        message = (
            skill_merge_refusal_message(
                base_doc.to_json() if base_doc is not None else None,
                local_doc.to_json() if local_doc is not None else {},
                remote_doc.to_json() if remote_doc is not None else {},
                results,
            )
            if results
            else "the merged skill document is not valid"
        )
        return fail("merge-refused", message, "needs-review")

    # Source-name space comparison: nothing to write when the merge reproduced the
    # local document exactly (the remote and local already agree on content).
    # ``local_doc`` is None exactly for an absent row, which has nothing to
    # reproduce.
    # An explicit ``prefer`` is a RESOLUTION, not an agreement: when it keeps the
    # local copy byte for byte there is still a decision to record, so it takes
    # the write path below (same bytes, baseline B := the hub head it settled
    # against) instead of this shortcut. Here ``_mark_integrated(agreement=True)``
    # rightly refuses a pair that is not genuinely equal, which left the link on
    # the old baseline: the next sync re-raised the same conflict and a push was
    # refused as hub-moved (QA round 1, Q1 on PR #3574).
    if (
        local_doc is not None
        and merged.to_json() == local_doc.to_json()
        and replace is None
        and (
            prefer == "none"
            # Nothing to settle when the hub has not moved off the baseline.
            or (base_doc is not None and base_doc.to_json() == remote_doc.to_json())
        )
    ):
        if not dry_run:
            # This site compared the FULL documents (stronger than the check's
            # fingerprints), but the mark still goes through the agreement gate:
            # a classification that is not a genuine equal pair refuses.
            _mark_integrated(ctx, c, agreement=True)
            _seed_receipt_if_agreed(ctx, c, merged.to_json())
        fold(lambda item: st.settle_unchanged(item, remote_differs=_differs_from_remote(c)))
        return ItemMergeReport(c.kind, c.local_id, c.name, c.hub_id, "unchanged")
    if dry_run:
        return ItemMergeReport(
            c.kind, c.local_id, c.name, c.hub_id, "would-merge", fields=tuple(results)
        )

    try:
        local_write = merged.with_name(alias)
        # The disk copy is alias-rendered; its fingerprint is what the storage
        # re-verifies under its lock (a local edit since this check refuses).
        # An absent link has no bytes, so the precondition is exactly None.
        before_fingerprint = None if local_doc is None else local_doc.with_name(alias).fingerprint
    except SkillValidationError as exc:
        return fail(
            "merge-refused", f"the merged skill cannot be rendered locally: {exc}", "refused"
        )

    baseline = prov.make_record(
        "skill", c.local_id, c.hub_id, c.tenant_id, dict(c.remote or {}), "merge-pull"
    )
    from dataclasses import replace as dc_replace

    baseline = dc_replace(
        baseline,
        identity=record.identity,
        local_alias=alias,
        remote_revision=c.remote_revision or record.remote_revision,
        # This write makes the copy exist: the state must say so atomically with
        # the content transaction's baseline finalize.
        content_state="present",
    )
    storage = ManagedSkillStorage(ctx.config_dir)
    try:
        ctx.require_admission()
        storage.apply(
            record.identity,
            alias,
            local_write,
            baseline,
            expected_fingerprint=before_fingerprint,
            automatic=auto,
            basis="merge-pull",
        )
    except (LinkError, TransactionError) as exc:
        code = getattr(exc, "code", "hub-error")
        # last_error is persisted (Windows) and shown by the model-read status,
        # so a catalogued LinkError sentence is re-rendered pinned to English.
        return fail(str(code), refusal_text_en(exc))
    except (ValueError, KeyError) as exc:
        return fail("merge-refused", f"the result was refused: {exc}", "refused")
    except Exception as exc:  # noqa: BLE001 - one item's failure never ends the run
        logger.warning("hub skill apply failed for %s", c.name, exc_info=True)
        return fail("hub-error", f"could not write the update: {exc}")

    # The merged document IS the remote's canonical text when the pull integrated
    # it (fingerprint equality decides); that is the skill's agreed point.
    _mark_integrated(ctx, c, integrated=True)
    _seed_receipt_if_agreed(ctx, c, merged.to_json())
    summary = _summary(results)
    # Did the write keep the LOCAL side? Then the hub still has not seen it and the
    # row keeps its unpublished-changes mark (round-1 m3). The comparison mirrors
    # the check's own: the alias is re-rendered on write, so the local document is
    # compared under the REMOTE's name, exactly as ``check_hub_skills`` does.
    compared = local_write
    remote_name = str((c.remote or {}).get("name") or "")
    if remote_name and compared.name != remote_name:
        compared = compared.with_name(remote_name)
    remote_differs = c.remote_fp is not None and (
        prov.fingerprint_snapshot("skill", compared.to_json()) != c.remote_fp
    )
    fold(lambda item: st.settle_applied(item, summary, None, remote_differs=remote_differs))
    return ItemMergeReport(
        c.kind,
        c.local_id,
        c.name,
        c.hub_id,
        "merged",
        applied=True,
        fields=tuple(results),
    )


def _apply_skill_bundle(
    ctx: HubSyncContext,
    c: chk.ItemCheck,
    *,
    record: prov.BaselineRecord | None,
    remote_is_bundle: bool,
    replace: Literal[None, "remote", "local"] = None,
    dry_run: bool = False,
    auto: bool = False,
) -> ItemMergeReport:
    """Fast-forward ONE bundle link, never a text merge (design §8.2).

    States: L==R (or L==B,R==B) is unchanged; L==B and R!=B installs the remote
    archive; L!=B with R!=B is ``bundle-conflict`` and writes NOTHING -- a bundle
    is a whole directory tree, so a per-file merge would have to invent an
    archive the publisher never uploaded. ``replace="remote"`` is the operator's
    explicit override; ``replace="local"`` has nothing to apply and is a no-op.

    The parse order is the same as an install: the remote manifest is validated,
    the archive is streamed into a private temp dir and hash-bound to
    ``bundle.hash`` BEFORE a zip parser sees it, and the storage re-verifies the
    destination's tree hash under its writer lock (so a local edit between the
    check and this apply refuses with ``local-concurrent-edit``).
    """

    from local_operator.hub_sync.skill_bundle import (
        SkillBundleManifest,
        SkillValidationError,
    )
    from local_operator.hub_sync.skill_bundle_storage import ManagedBundleStorage
    from local_operator.hub_sync.transactions import TransactionError

    key = st.item_key(c.kind, c.local_id)

    def fold(fn: Callable[[dict[str, Any]], None]) -> None:
        def inner(doc: dict[str, Any]) -> None:
            item = doc.setdefault("items", {}).get(key)
            if item is not None:
                fn(item)

        ctx.store().mutate(inner)

    def fail(cls: str, message: str, outcome: ItemOutcome = "failed") -> ItemMergeReport:
        fold(lambda item: st.record_failure(item, cls, message))
        return ItemMergeReport(
            c.kind,
            c.local_id,
            c.name,
            c.hub_id,
            outcome,
            error_class=cls,
            message=message,
        )

    def unchanged() -> ItemMergeReport:
        fold(lambda item: st.settle_unchanged(item, remote_differs=_differs_from_remote(c)))
        return ItemMergeReport(c.kind, c.local_id, c.name, c.hub_id, "unchanged")

    if record is None or record.identity is None or record.local_alias is None:
        return fail("baseline-unknown", "this skill link has no writer identity yet", "refused")
    if not remote_is_bundle:
        # A bundle record whose remote row no longer carries a bundle: the form
        # changed under the link. The server refuses that too (409); refusing
        # here keeps a hand-edited or rolled-back row from being parsed as text.
        return fail(
            "bundle-form-changed",
            "the remote skill is no longer a bundle; unpull the link and pull it again",
            "needs-review",
        )
    if record.fields and "bundle" not in record.fields:
        # The converse: a DOCUMENT link whose hub row now carries a bundle. This
        # is a form change, not a concurrent local edit -- saying
        # ``local-concurrent-edit`` would send the operator hunting for a file
        # change that does not exist.
        return fail(
            "bundle-form-changed",
            "this link's baseline is a document but the hub row is a bundle; "
            "unpull the link and pull it again",
            "needs-review",
        )
    alias = record.local_alias
    try:
        manifest = SkillBundleManifest.from_remote(dict(c.remote or {}))
    except SkillValidationError as exc:
        return fail(
            "invalid-remote-manifest",
            f"the remote bundle manifest is invalid: {exc}",
            "refused",
        )
    pinned = (record.bundle_confirmation or {}).get("publisher_id")
    if pinned:
        # THE PUBLISHER PIN (design §6.2). A link's update consent was given to
        # ONE publisher; if the hub now names another, this is not an update of
        # that skill and must not be applied silently.
        remote_publisher = c.publisher or {}
        remote_id = str(remote_publisher.get("id") or "")
        if remote_id and remote_id != pinned:
            return fail(
                "bundle-publisher-changed",
                "the hub row now names a different publisher than the one this link was "
                "installed from; run `lop skills pull <id> --reinstall` to accept it",
                "needs-review",
            )

    if replace == "local":
        # "Keep my side" is already true: nothing to fetch and nothing to write.
        return unchanged()

    absent = c.content_state == "absent" or record.content_state == "absent"
    state = c.classification.state if c.classification is not None else None
    if not absent and replace != "remote":
        if state in ("up-to-date", "local-only"):
            # L==R (nothing to do) or L!=B with R==B (the push side owns it).
            return unchanged()
        if state == "both-changed":
            return fail(
                "bundle-conflict",
                "the local bundle and the hub both changed; nothing was written "
                "(keep a copy, then pull again with replace=remote, or reconcile and push)",
                "needs-review",
            )
        if state == "baseline-unknown":
            return fail(
                "baseline-unknown",
                "this bundle link has no known baseline, so an update cannot be proven safe",
                "refused",
            )

    if dry_run:
        return ItemMergeReport(c.kind, c.local_id, c.name, c.hub_id, "would-merge")

    client = ctx.client_for_tenant(c.tenant_id)
    if client is None:
        return fail("no-credential", "skills need `lop login radient` (organization sign-in)")

    baseline = prov.make_record(
        "skill", c.local_id, c.hub_id, c.tenant_id, manifest.to_json(), "merge-pull"
    )
    from dataclasses import replace as dc_replace

    # CARRY THE PIN FORWARD (round-2 M3): the advanced baseline used to be
    # rebuilt without ``bundle_confirmation``, so the first legitimate update
    # erased the consent binding and the NEXT changed-publisher update applied
    # silently. ``publisher_id``/``publisher_name`` are the binding and never
    # move here; ``archive_hash`` records the bytes now installed under it.
    advanced_pin = record.bundle_confirmation
    if advanced_pin:
        advanced_pin = dict(advanced_pin)
        advanced_pin["archive_hash"] = manifest.bundle.hash
    baseline = dc_replace(
        baseline,
        identity=record.identity,
        local_alias=alias,
        remote_revision=c.remote_revision or record.remote_revision,
        content_state="present",
        bundle_confirmation=advanced_pin,
    )
    storage = ManagedBundleStorage(ctx.config_dir)
    archive: Path | None = None
    try:
        # The before-fingerprint is the CHECK's reading of this link's tree; the
        # storage re-reads it under its writer lock, so a change since the check
        # refuses instead of being overwritten. An absent link has no bytes, and
        # its "before" is exactly None.
        before = None if absent else c.local_fp
        archive = _download_bundle_archive(
            ctx,
            client,
            c.hub_id,
            manifest,
            bearer=record.identity.visibility == "org",
        )
        ctx.require_admission()
        storage.apply(
            record.identity,
            alias,
            archive,
            manifest,
            baseline,
            expected_fingerprint=before,
            automatic=auto,
            basis="bundle-fast-forward",
        )
    except (LinkError, TransactionError) as exc:
        code = getattr(exc, "code", "hub-error")
        # last_error is persisted (Windows) and shown by the model-read status,
        # so a catalogued LinkError sentence is re-rendered pinned to English.
        return fail(str(code), refusal_text_en(exc))
    except (ValueError, KeyError) as exc:
        return fail("merge-refused", f"the result was refused: {exc}", "refused")
    except Exception as exc:  # noqa: BLE001 - one item's failure never ends the run
        logger.warning("hub bundle apply failed for %s", c.name, exc_info=True)
        return fail("hub-error", f"could not write the update: {exc}")
    finally:
        if archive is not None:
            _discard_bundle_download(archive)

    _mark_integrated(ctx, c, integrated=True)
    _seed_receipt_if_agreed(ctx, c, manifest.to_json())
    summary = {"files": manifest.bundle.file_count}
    fold(lambda item: st.settle_applied(item, summary, None))
    return ItemMergeReport(
        c.kind,
        c.local_id,
        c.name,
        c.hub_id,
        "merged",
        applied=True,
    )


def apply_one(
    ctx: HubSyncContext,
    c: chk.ItemCheck,
    *,
    prefer: Prefer = "none",
    acknowledge_unknown_baseline: bool = False,
    replace: Literal[None, "remote", "local"] = None,
    dry_run: bool = False,
    auto: bool = False,
    allow_llm: bool = True,
) -> ItemMergeReport:
    """Merge one available item and, when allowed, write it. Folds the result into the store."""

    if c.kind == "team" and apply_origin.is_agent_cli() and _carried_identity(ctx, c) is None:
        return ItemMergeReport(
            c.kind,
            c.local_id,
            c.name,
            c.hub_id,
            "refused",
            error_class="agent-shell",
            message=apply_origin.AGENT_SUBSCRIPTION_REFUSAL,
        )
    if c.verdict == "unavailable":
        return ItemMergeReport(
            c.kind,
            c.local_id,
            c.name,
            c.hub_id,
            "unavailable",
            error_class=c.reason,
            message=c.detail,
        )
    if c.kind == "skill" and c.content_state == "absent" and auto:
        # UNATTENDED NEVER INSTALLS. ``auto`` is the runner tick and the retry
        # composition; installing a subscribed-only skill is an explicit pull
        # (or a per-item apply), never a side effect of those paths. Writing a
        # copy the operator never asked for is the same class of surprise as
        # clobbering local edits.
        return ItemMergeReport(
            c.kind,
            c.local_id,
            c.name,
            c.hub_id,
            "skipped",
            skipped_reason="install-requires-pull",
        )
    # An EXPLICIT replace acts on a copy that differs from the hub even when the hub
    # has not moved (classification ``local-only``, which a plain pull reads as
    # up-to-date): "discard my edits, take the hub's" is the main reason anyone
    # asks for it, and the old ``--force`` did exactly that. Truly equal texts
    # (L == R) still have nothing to replace.
    replace_differs = (
        replace is not None
        and c.remote is not None
        and c.local is not None
        and c.local_fp != c.remote_fp
    )
    if c.verdict == "up-to-date" and not replace_differs:
        if not dry_run and _agreement_is_genuine(c):
            # GENUINE L == R with a live revision: the agreed point (round-3
            # QN7). A pull that finds nothing to change still IS the integration
            # event that establishes the origin's lineage and the (A, P) receipt
            # the first unattended push derives from. A ``local-only``
            # classification lands on the same verdict and is NOT this: it has
            # its own explicit-replace semantics and must never mark or seed
            # (round-3 delta R21).
            _mark_integrated(ctx, c, agreement=True)
            _seed_receipt_if_agreed(ctx, c, c.local)
        return ItemMergeReport(c.kind, c.local_id, c.name, c.hub_id, "up-to-date")

    if c.kind == "skill":
        # Skills write through the managed-skill transaction, not through the
        # generic-field path: see _apply_skill for the frozen merge model and the
        # baseline-advances-only-with-a-write invariant.
        return _apply_skill(
            ctx,
            c,
            prefer=prefer,
            replace=replace,
            dry_run=dry_run,
            auto=auto,
            allow_llm=allow_llm,
        )

    report = merge_item(
        ctx,
        c,
        prefer=prefer,
        acknowledge_unknown_baseline=acknowledge_unknown_baseline,
        replace=replace,
        allow_llm=allow_llm,
    )
    summary = _summary(report.fields)
    key = st.item_key(c.kind, c.local_id)

    def fold(fn: Callable[[dict[str, Any]], None]) -> None:
        def inner(doc: dict[str, Any]) -> None:
            item = doc.setdefault("items", {}).get(key)
            if item is not None:
                fn(item)

        ctx.store().mutate(inner)

    def fail(cls: str, message: str, outcome: ItemOutcome = "failed") -> ItemMergeReport:
        # Bind the input/config fingerprint on a prompt-too-long failure so the
        # cheap scheduled eligibility retry can refuse to re-send an unchanged
        # (still-too-long) request and only re-arm when it actually changed.
        fp = prov.fingerprint_snapshot(c.kind, c.local or {})

        def record(item: dict[str, Any]) -> None:
            st.record_failure(item, cls, message, summary=summary)
            if cls == "prompt-too-long":
                item["prompt_fingerprint"] = fp

        fold(record)
        return _with(report, outcome=outcome, error_class=cls, message=message)

    if report.outcome in ("needs-review", "refused"):
        return fail(
            report.error_class or "merge-refused",
            report.message or "the hub and your copy both changed the same text",
            outcome=report.outcome,
        )
    if auto and report.outcome == "merged":
        # Auto-update only ever applies a clean merge (B3.1): an UNEXPLAINED large
        # shrink or an unknown baseline waits for a human. A shrink fully explained
        # by deterministic ancestry removals is NOT unexplained loss and applies.
        if "large-shrink" in report.warnings and not _deletion_covered(report):
            return fail(
                "merge-refused", "the merged text is much shorter than both sides", "needs-review"
            )
        if _would_empty_a_text_field(c, report):
            # A two-sided complementary removal can legitimately reach '' while the
            # hub still holds text (each side removed what the other kept). That is
            # not the ratio-guard's "unexplained" loss, but auto-applying it would
            # silently discard hub-held text, so it is HELD for review; a manual
            # apply (auto=False) stays available.
            return fail(
                "merge-refused",
                "the merge would empty text the hub still has; held for review",
                "needs-review",
            )
        if c.base is None:
            return fail(
                "merge-refused", "baseline unknown; not applied automatically", "needs-review"
            )
    if report.outcome == "unchanged":
        if not dry_run:
            try:
                _advance_baseline(ctx, c, "merge-pull")
            except (prov.BaselineError, OSError):
                logger.debug("could not advance baseline", exc_info=True)
            _seed_receipt_if_agreed(ctx, c, c.local)
            fold(lambda item: st.settle_unchanged(item, remote_differs=_differs_from_remote(c)))
        return report
    if dry_run:
        return _with(report, outcome="would-merge")

    fold(st.mark_updating)
    try:
        backup = prov.write_backup(
            ctx.config_dir,
            c.kind,
            c.local_id,
            _local_fields_for_backup(c),
            reason="replace" if replace else "merge-pull",
        )
        if c.kind == "agent":
            _write_agent(ctx, c, _merged_fields(c, report))
        else:
            _write_team(ctx, c, report)
        _advance_baseline(ctx, c, "merge-pull")
        written = dict(c.local or {})
        for field_result in report.fields:
            if field_result.outcome == "merged" and field_result.merged is not None:
                written[field_result.field] = field_result.merged
        _seed_receipt_if_agreed(ctx, c, written)
    except ConcurrentEdit as exc:
        return fail("concurrent-edit", str(exc))
    except (ValueError, KeyError) as exc:
        return fail("merge-refused", f"the result was refused: {exc}", "refused")
    except Exception as exc:  # noqa: BLE001 - one item's failure never ends the run
        logger.warning("hub apply failed for %s %s", c.kind, c.name, exc_info=True)
        return fail("hub-error", f"could not write the update: {exc}")
    # The WRITTEN copy vs the hub's bytes: a merge that kept the local side is
    # still unpublished, and the row must say so until a push lands (round-1 m3).
    remote_differs = c.remote_fp is not None and (
        prov.fingerprint_fields(c.kind, written) != c.remote_fp
    )
    fold(lambda item: st.settle_applied(item, summary, backup, remote_differs=remote_differs))
    return _with(report, outcome="merged", applied=True, backup=backup)


def _with(report: ItemMergeReport, **changes: Any) -> ItemMergeReport:
    from dataclasses import replace as dc_replace

    return dc_replace(report, **changes)


def apply_items(
    ctx: HubSyncContext,
    *,
    kind: str | None = None,
    names: Sequence[str] | None = None,
    all_available: bool = False,
    prefer: Prefer = "none",
    acknowledge_unknown_baseline: bool = False,
    replace: Literal[None, "remote", "local"] = None,
    dry_run: bool = False,
    auto: bool = False,
    checks: Sequence[chk.ItemCheck] | None = None,
    allow_llm: bool = True,
) -> ApplyReport:
    """Check (unless ``checks`` is given) and apply, in B4.4 order.

    Agents first, then teams, each alphabetical. A per-item failure never stops
    the run EXCEPT a systemic class, after which the rest are ``skipped``. Update-all
    (``all_available``) cannot carry a conflict decision: ``prefer`` and ``replace``
    are ignored there so a batch can never discard anyone's work.
    """

    kwargs: dict[str, Any] = dict(
        kind=kind,
        names=names,
        all_available=all_available,
        prefer=prefer,
        acknowledge_unknown_baseline=acknowledge_unknown_baseline,
        replace=replace,
        dry_run=dry_run,
        auto=auto,
        checks=checks,
        allow_llm=allow_llm,
    )
    if dry_run:
        return _apply_items_locked(ctx, **kwargs)  # writes nothing, so no lease
    with exclusive(ctx):
        return _apply_items_locked(ctx, **kwargs)


def _apply_items_locked(
    ctx: HubSyncContext,
    *,
    kind: str | None,
    names: Sequence[str] | None,
    all_available: bool,
    prefer: Prefer,
    acknowledge_unknown_baseline: bool,
    replace: Literal[None, "remote", "local"],
    dry_run: bool,
    auto: bool,
    checks: Sequence[chk.ItemCheck] | None,
    allow_llm: bool,
) -> ApplyReport:
    if all_available:
        prefer, replace = "none", None
    kinds = (kind,) if kind else ("agent", "team", "skill")
    todo = list(checks) if checks is not None else check_items(ctx, kinds=kinds, names=names)
    # Agents first, then teams, then skills: the frozen batch order, extended by
    # one rank rather than replaced, so a client's existing expectations hold.
    todo.sort(key=lambda c: (KIND_ORDER.get(c.kind, len(KIND_ORDER)), c.name.casefold()))
    reports: list[ItemMergeReport] = []
    stopped: str | None = None
    for c in todo:
        if ctx.admit is not None and not ctx.admit():
            break
        if kind and c.kind != kind:
            continue
        if all_available and c.verdict != "available":
            continue
        if all_available and c.kind == "skill" and c.content_state == "absent":
            # UPDATE-ALL NEVER INSTALLS A SUBSCRIBED-ONLY SKILL. The row is
            # visible here because it is subscribed and the remote is readable,
            # but the batch action must not write a copy the operator never
            # asked for; installing one is an explicit per-item pull.
            reports.append(
                ItemMergeReport(
                    c.kind,
                    c.local_id,
                    c.name,
                    c.hub_id,
                    "skipped",
                    skipped_reason="content-absent",
                )
            )
            continue
        if stopped is not None and c.verdict == "available":
            reports.append(
                ItemMergeReport(
                    c.kind, c.local_id, c.name, c.hub_id, "skipped", skipped_reason=stopped
                )
            )
            continue
        report = apply_one(
            ctx,
            c,
            prefer=prefer,
            acknowledge_unknown_baseline=acknowledge_unknown_baseline,
            replace=replace,
            dry_run=dry_run,
            auto=auto,
            allow_llm=allow_llm,
        )
        reports.append(report)
        cls = report.error_class
        if cls and cls != "merge-refused":
            # ``error_class`` already carries the subclass ("provider-error/quota",
            # from ``failure_class``): appending it again produced
            # "provider-error/quota/quota", which is in no set, so a quota error
            # never stopped the run.
            if cls in st.SYSTEMIC:
                stopped = cls
    return ApplyReport(tuple(reports))


# -- status snapshot (store read, no network) --------------------------------------------


def status_snapshot(ctx: HubSyncContext) -> dict[str, Any]:
    """The ``GET /v1/desktop/hub/updates`` payload (B5.1): O(items), no network."""

    doc = ctx.store().load()
    settings = ctx.settings()
    now = datetime.now(timezone.utc)
    counts = {"available": 0, "failed": 0, "updating": 0, "up-to-date": 0, "applied": 0}
    items: list[dict[str, Any]] = []
    # The SAME stale-sign-in rule ``links_snapshot`` applies (review m1): a
    # ``no-credential`` recorded before a usable login is withdrawn here too, so
    # ``/hub/status`` and ``/hub/links`` never disagree about one item while the
    # woken check is on its way. ``credential`` below stays the last tick's
    # record -- it reports what that tick ran with, not the login now.
    login_since = _radient_login_since(ctx, doc.get("items", {}).values())
    for stored in doc.get("items", {}).values():
        item = stored
        if _no_credential_is_stale(stored, login_since):
            item = {**stored, "error_class": None, "error_subclass": None, "last_error": None}
        kind = item.get("kind", "agent")
        if kind not in ("agent", "team", "skill"):
            # Skill failures are part of the updates surface now (the operator's
            # brief: a skill that cannot update must be visible and retryable
            # through the SAME channel as agents and teams), so this legacy
            # projection lists them beside the other two kinds. Unknown kinds
            # still never reach a typed consumer.
            continue
        state = st.effective_state(item, now)
        # A ROW THAT CARRIES AN ERROR IS FAILED IN THIS PROJECTION. The store
        # deliberately keeps a retryable row ``available`` so the timer can still
        # act on it, and the desktop sidebar compensates by also reading
        # ``error_class`` -- but every other consumer of this projection sees
        # only ``state`` and ``counts``. Deriving the failure HERE, for every
        # kind, means one rule rather than per-kind compensation: a carried
        # error is counted in ``counts.failed`` and a consumer can act on
        # ``state`` alone.
        #
        # ``no-credential`` is NOT a failure -- it is the sign-in fact an
        # up-to-date row is listed FOR (UX round 2, U11) -- and a row a writer
        # still holds in ``updating`` has not failed yet.
        error_class = item.get("error_class")
        if error_class and error_class != "no-credential" and state != "updating":
            state = "failed"
        counts[state] = counts.get(state, 0) + 1
        # An up-to-date item is listed only when it carries a fact the client
        # cannot learn anywhere else. Two such facts exist (UX round 2, U11):
        # no sign-in (``no-credential`` -- this list is the only place the UI can
        # learn that a linked item is unreachable without it), and unpublished
        # local edits (``local-only`` -- up to date to PULL, but the hub has not
        # seen the person's bytes, and this row is how the sidebar can say so
        # after a check). The second rides the row's OWN state and classification:
        # it is never counted or worded as an available update, and the apply
        # eligibility above/below stays false for it because the state is not
        # ``available``.
        listed_up_to_date = (
            item.get("error_class") == "no-credential" or item.get("classification") == "local-only"
        )
        if state == "up-to-date" and not listed_up_to_date:
            continue
        auto = settings.auto_for(kind)
        items.append(
            {
                "kind": kind,
                "name": item.get("name"),
                "local_id": item.get("local_id"),
                "hub_id": item.get("hub_id"),
                "tenant_id": item.get("tenant_id"),
                "state": state,
                "classification": item.get("classification"),
                "auto_will_apply": bool(
                    auto
                    and state == "available"
                    and item.get("classification") == "remote-only"
                    and item.get("baseline") == "known"
                ),
                "remote_fingerprint": item.get("remote_fingerprint"),
                "first_seen_available_at": item.get("first_seen_available_at"),
                "last_checked_at": item.get("last_checked_at"),
                "last_applied_at": item.get("last_applied_at"),
                "error_class": item.get("error_class"),
                "error_subclass": item.get("error_subclass"),
                "last_error": item.get("last_error"),
                "next_retry_at": item.get("next_retry_at"),
                "summary": item.get("summary") or {},
            }
        )
    items.sort(
        key=lambda i: (KIND_ORDER.get(i["kind"], len(KIND_ORDER)), str(i["name"]).casefold())
    )
    last = doc.get("last_tick") or {}
    return {
        "generated_at": prov.now_iso(),
        "credential": last.get("credential", ctx.credential),
        "settings": {
            "auto_agents": settings.auto_agents,
            "auto_teams": settings.auto_teams,
            "interval_min": settings.interval_min,
        },
        "counts": counts,
        "items": items,
    }


def find_check(checks: Sequence[chk.ItemCheck], kind: str, name: str) -> chk.ItemCheck | None:
    for c in checks:
        if c.kind == kind and c.name.casefold() == name.strip().casefold():
            return c
    return None


@dataclass
class TickOutcome:
    checked: int = 0
    available: int = 0
    applied: int = 0
    failed: int = 0
    reports: list[ItemMergeReport] = field(default_factory=list)


def check_report(c: chk.ItemCheck) -> ItemMergeReport:
    """A check-only view of one item (no merge computed)."""

    if c.verdict == "unavailable":
        return ItemMergeReport(
            c.kind,
            c.local_id,
            c.name,
            c.hub_id,
            "unavailable",
            error_class=c.reason,
            message=c.detail,
        )
    if c.verdict == "up-to-date":
        return ItemMergeReport(
            c.kind,
            c.local_id,
            c.name,
            c.hub_id,
            "up-to-date",
            classification=c.classification.state if c.classification else None,
            message=c.detail,
        )
    message = c.detail
    if c.classification and c.classification.state == "baseline-unknown":
        message = message or (
            "baseline unknown (edited before hub tracking began); apply with "
            "--accept-unknown-baseline to take hub additions without deleting anything of yours"
        )
    return ItemMergeReport(
        c.kind,
        c.local_id,
        c.name,
        c.hub_id,
        "available",
        classification=c.classification.state if c.classification else None,
        message=message,
    )


def _store_items_for(
    doc: dict[str, Any], kind: str, name: str | None, local_id: str | None
) -> list[dict[str, Any]]:
    """The status-store rows one retry addresses: by ``local_id`` exactly, else by name.

    Display names are NOT unique (two agents ``Coder`` and ``coder`` are both
    legal), so the name arm can match several rows and the desktop's per-row
    actions address by ``local_id`` instead. The id arm reads the store key
    directly (``kind:local_id``), so it can never select a row of another kind
    or a second row that happens to share the name.
    """

    items = doc.get("items", {})
    if local_id is not None:
        item = items.get(st.item_key(kind, local_id))
        return [item] if item is not None else []
    wanted = (name or "").strip().casefold()
    return [
        item
        for item in items.values()
        if item.get("kind") == kind and str(item.get("name", "")).casefold() == wanted
    ]


def clear_failure(
    ctx: HubSyncContext, kind: str, name: str | None, *, local_id: str | None = None
) -> None:
    """Retire an item's stale failure after a manual retry proved it computes (U10)."""

    def fold(doc: dict[str, Any]) -> None:
        for item in _store_items_for(doc, kind, name, local_id):
            st.clear_failure(item)

    ctx.store().mutate(fold)


def clear_retry(
    ctx: HubSyncContext, kind: str, name: str | None, *, local_id: str | None = None
) -> None:
    """Manual Retry: user intent outranks the schedule (B4.3). Clears attempts and the timer."""

    def fold(doc: dict[str, Any]) -> None:
        for item in _store_items_for(doc, kind, name, local_id):
            st.clear_retry(item)

    ctx.store().mutate(fold)


def sync_context(config_manager: Any, *, resolver: Resolver | None = None) -> HubSyncContext:
    """A context for a SYNC host (the CLI): credentials resolved with the blocking bridge."""

    for_tenant, credential = build_clients_sync(config_manager)
    return HubSyncContext(
        config_dir=config_manager.config_dir,
        config_manager=config_manager,
        client_for_tenant=for_tenant,
        credential=credential,  # type: ignore[arg-type]
        resolver=resolver,
    )


def render_status(snapshot: Mapping[str, Any]) -> str:
    """Prose for ``lop hub status``: the same payload the sidebar polls, as lines."""

    counts = snapshot.get("counts", {})
    settings = snapshot.get("settings", {})
    head = (
        f"Agent Hub updates: {counts.get('available', 0)} available, "
        f"{counts.get('failed', 0)} failed, {counts.get('updating', 0)} updating "
        f"(auto: agents {'on' if settings.get('auto_agents') else 'off'}, "
        f"teams {'on' if settings.get('auto_teams') else 'off'}; "
        f"checked every {settings.get('interval_min')} min; login {snapshot.get('credential')})"
    )
    lines = [head]
    for item in snapshot.get("items", []):
        line = f"  {item['kind']} {item['name']}: {item['state']}"
        if item.get("classification"):
            line += f" ({item['classification']})"
        if item.get("auto_will_apply"):
            line += " — will update automatically"
        if item.get("last_error"):
            line += f" — {item['last_error']}"
        lines.append(line)
    if len(lines) == 1:
        lines.append("  nothing pending")
    return "\n".join(lines)


# -- links inventory (B5, new capability) ------------------------------------------------


def _refresh_config(ctx: HubSyncContext) -> None:
    """Re-read config.yml into ``ctx.config_manager``: best-effort, lock-ordered.

    WHY IT IS NEEDED. ``ManagedSkillStorage._finalize`` materializes a link's
    initial policy through a SHORT-LIVED ``ConfigManager`` it builds for itself,
    so the manager this context carries -- the ONE ``app.state`` hands to every
    route, including the inventory and the policy CAS -- keeps its pre-write
    snapshot. Projecting a row from that answered a Download pull
    (``subscribe: false``) with ``subscribe: true``, and served a policy revision
    computed over the stale value, which no writer could ever match: the
    operator's first edit 409'd ``policy-revision-changed`` on a link nothing had
    touched. The install path and the published-skill path both commit a policy
    this way, and both refresh through here.

    BEST-EFFORT (review round 1, B1). This runs AFTER a transaction committed.
    ``reload`` parses config.yml, so an OSError or a decode error can raise, and
    letting that escape turns an install whose content and baseline are already
    on disk into a 500 the client cannot read as "done". A failed refresh logs
    and keeps the previous snapshot: the disk stays the authority, and the next
    successful refresh (the replay arm calls this too, so a retry converges)
    repairs the process view. This must never raise.

    LOCK-ORDERED (review round 1, B2). ``set_config_value`` holds
    ``config_write_lock`` across its read-merge-write AND its ``self.config =
    candidate``. A refresh that read the file outside that lock and assigned
    inside it could publish the older snapshot AFTER a concurrent writer
    published the newer one, leaving memory behind disk for any config key --
    the same class of bug this helper exists to remove. Taking the same lock
    around read-and-assign orders them; the lock is re-entrant per thread, so a
    caller that already holds it cannot deadlock.

    NOT INSIDE ``links_snapshot``: that function is a pure projection of the
    manager it is given and runs on every inventory read, so a reload there
    would re-read the file for every caller to cover the two writers above.
    """
    try:
        with config_write_lock(ctx.config_dir):
            ctx.config_manager.reload()
    except Exception:  # noqa: BLE001 - a refresh must never fail an answered write
        logger.warning("could not refresh the process config view", exc_info=True)


def _unresolved_detail(record: Any) -> str:
    """The reason code for an identity-less link (see ``attach_served_origin``).

    * ``legacy-scope-ambiguous`` -- a known-scope record with a tenant id: the
      hub serves it, but an authenticated read cannot tell a public pull (which
      stored the PUBLISHER's tenant) from an organization one, so it stays
      unresolved until the scope is confirmed rather than guessed;
    * ``scope-unknown`` -- the record never knew its scope;
    * ``no-origin`` -- a tenant-free record no anonymous check has served yet
      (the next successful check attaches the public origin).
    """

    if not getattr(record, "scope_known", True):
        return "scope-unknown"
    if getattr(record, "tenant_id", None):
        return "legacy-scope-ambiguous"
    return "no-origin"


def links_snapshot(ctx: HubSyncContext, *, kinds: Sequence[str] | None = None) -> dict[str, Any]:
    """The ``GET /v1/desktop/hub/links`` payload: EVERY link, healthy or not.

    The FULL frozen row shape (architecture "full link row"): identity
    (link_id/kind/local_id/name/hub_id/hub_source/visibility/tenant_id),
    policy{subscribe,auto_push,revision}, service-computed
    eligibility{can_auto_push,reason}, `auto_will_apply`/`auto_will_push`,
    baseline_state, remote_revision, `content_state` with `local_path` when the
    copy exists, and INDEPENDENT `pull`/`push` DirectionStatus objects. Distinct
    from ``status_snapshot`` (attention-only): this lists a healthy idle link too,
    so the sidebar can show its quiet mark and offer a source-scoped toggle with
    zero pending changes. Local reads only.

    ``kinds`` filters the enumeration (the route's ``?kind=``); skill rows are
    capability-gated by the route so old typed consumers never see them.
    Identity-less (legacy) links are returned separately under ``unresolved``
    with a named reason, never a synthetic link_id or policy.
    """
    from local_operator.hub_sync import policies as pol
    from local_operator.hub_sync import provenance as prov

    try:
        values = ctx.config_manager.get_config().values
    except Exception:  # noqa: BLE001 - no readable config means creation defaults
        values = {}
    doc = ctx.store().load()
    items = doc.get("items", {})
    now = datetime.now(timezone.utc)
    links: list[dict[str, Any]] = []
    unresolved: list[dict[str, Any]] = []
    # One login probe per snapshot; each item is then ordered against it
    # (``_no_credential_is_stale``, see ``_direction_status``).
    login_since = _radient_login_since(ctx, items.values())
    for record in prov.iter_baselines(ctx.config_dir):
        if kinds is not None and record.kind not in kinds:
            continue
        item = items.get(st.item_key(record.kind, record.local_id), {})
        identity = record.identity
        name = record.local_alias or record.local_id
        if identity is None:
            # A legacy link with a hub id but no confirmed origin identity: it
            # cannot carry a policy or a source. Listed separately so a client
            # offers the resolve action instead of acting on a guessed origin.
            unresolved.append(
                {
                    "kind": record.kind,
                    "local_id": record.local_id,
                    "name": name,
                    "hub_id": record.hub_id,
                    "reason": "source-unresolved",
                    # WHY it is unresolved, as a machine code a client words in
                    # its own catalogue (operator report, 2026-11-11: two teams
                    # sat behind a bare "?" with nothing saying the dead end is
                    # deliberate). ``legacy-scope-ambiguous`` is the case
                    # ``attach_served_origin`` refuses on purpose: the record
                    # carries a tenant id, and pre-origin PUBLIC pulls stored
                    # the publisher's tenant, so certifying it as an org link
                    # would bypass public-egress consent. Additive: the
                    # ``reason`` every client already reads is unchanged.
                    "detail": _unresolved_detail(record),
                }
            )
            continue
        # F1: serve the GRANT-AWARE revision — the same digest ``update_policy``
        # recomputes. ``policy.revision(identity)`` omitted the egress grant from
        # the digest (grant-unaware), so once a public link held a grant every
        # later write that used the served revision 409'd ("link policy changed")
        # on CLI, desktop and TUI alike. ``read_policy`` is that same grant-aware
        # path, so the served CAS token and the recomputed token cannot drift.
        snapshot = pol.read_policy(values, identity)
        policy = snapshot.policy
        eligibility = _eligibility(ctx, identity, policy, values, record, doc)
        capability = _capability_auto_push(doc, identity)
        history_capability = _capability_history(doc, identity)
        archive_capability = _capability_archive(doc, identity)
        content_present = record.content_state != "absent"
        links.append(
            {
                "bundle_confirmation": (
                    dict(record.bundle_confirmation) if record.bundle_confirmation else None
                ),
                "link_id": identity.link_id,
                "kind": identity.kind,
                "local_id": record.local_id,
                "name": name,
                "hub_id": record.hub_id,
                "hub_source": identity.hub_source,
                "visibility": identity.visibility,
                "tenant_id": identity.tenant_id,
                "tenant_name": _tenant_name(values, identity),
                "policy": snapshot.to_json(),
                "eligibility": eligibility,
                # The source's observed history/archive contracts (additive,
                # read from the same sync_contract attestation as the policy
                # capabilities above; an unattested source reads False).
                "hub_history": history_capability,
                "hub_archive": archive_capability,
                # Where the managed copy lives, when it exists. A client needs this
                # to tell the operator where the bytes are without re-deriving the
                # managed root; an absent link has no local copy at all.
                "local_path": (
                    _managed_skill_path(ctx, name)
                    if identity.kind == "skill" and content_present
                    else None
                ),
                "content_state": record.content_state,
                # The CARRIER: additive and skill-only. A bundle link's content
                # identity is its tree hash and its updates are whole-directory
                # fast-forwards, so a client that shows or drives the link needs
                # to know which form it is without re-reading the baseline.
                "form": (
                    "bundle"
                    if identity.kind == "skill" and "bundle" in (record.fields or {})
                    else ("document" if identity.kind == "skill" else None)
                ),
                "auto_will_apply": _auto_will_apply(
                    item, policy, ctx, now, content_present=content_present
                ),
                "auto_will_push": _auto_will_push(item, policy, ctx, now, eligibility),
                "baseline_state": record.recorded_by,
                "remote_revision": record.remote_revision,
                "pull": _direction_status(
                    item,
                    "pull",
                    policy,
                    now,
                    capability,
                    signed_in=_no_credential_is_stale(item, login_since),
                ),
                "push": _direction_status(
                    item,
                    "push",
                    policy,
                    now,
                    capability,
                    signed_in=_no_credential_is_stale(item, login_since),
                ),
            }
        )
    links.sort(
        key=lambda link: (
            KIND_ORDER.get(link["kind"], len(KIND_ORDER)),
            str(link["name"]).casefold(),
        )
    )
    unresolved.sort(
        key=lambda row: (KIND_ORDER.get(row["kind"], len(KIND_ORDER)), str(row["name"]).casefold())
    )
    return {
        "generated_at": prov.now_iso(),
        "capability": "hub_links:1",
        "links": links,
        "unresolved": unresolved,
    }


def _managed_skill_path(ctx: HubSyncContext, alias: str) -> str | None:
    """The managed directory for one skill alias, or None when it is not addressable.

    Read-only: ``ManagedSkillStorage.path`` only validates the alias and refuses a
    symlinked root/alias, so an inventory read can never aim a client at a path the
    writer would reject.
    """

    from local_operator.hub_sync.skill_storage import ManagedSkillStorage

    try:
        return str(ManagedSkillStorage(ctx.config_dir).path(alias))
    except Exception:  # noqa: BLE001 - an unaddressable alias simply has no path to show
        return None


def _tenant_name(values: Mapping[str, Any], identity: LinkIdentity) -> str | None:
    """Persisted display metadata for the org, or None; never a network lookup."""

    if identity.visibility != "org" or identity.tenant_id is None:
        return None
    hub = values.get("hub", {}) if isinstance(values, Mapping) else {}
    names = hub.get("tenant_names", {}) if isinstance(hub, Mapping) else {}
    if isinstance(names, Mapping):
        value = names.get(identity.tenant_id)
        if isinstance(value, str) and value:
            return value
    return None


def _attested(value: Any) -> int:
    """Normalize an attestation value to 0/1 (ints from the wire, or a legacy bool)."""

    if value is True:
        return 1
    if isinstance(value, int) and not isinstance(value, bool) and value >= 1:
        return 1
    return 0


def _capability_bundle(doc: Mapping[str, Any], identity: LinkIdentity) -> bool:
    """Whether THIS source advertised the ``skill_bundles:1`` carrier.

    A probe-only fact, exactly like :func:`_capability_auto_push`: a response
    from the deployed server carried ``sync_contract.skill_bundles`` and
    :func:`record_server_capabilities` persisted it per SOURCE. Absent the
    attestation the answer is honestly False, and the caller refuses
    ``bundle-unsupported-server`` BEFORE any archive is uploaded.
    """

    server = doc.get("server", {}) if isinstance(doc, Mapping) else {}
    sources = server.get("sources", {}) if isinstance(server, Mapping) else {}
    attest = sources.get(identity.hub_source) if isinstance(sources, Mapping) else None
    if not isinstance(attest, Mapping):
        return False
    return bool(_attested(attest.get("skill_bundles")))


def _capability_auto_push(doc: Mapping[str, Any], identity: LinkIdentity) -> bool:
    """Whether THIS source's atomic revision-CAS is POSITIVELY attested.

    A positive attestation, not a constant: an actual response from the deployed
    server carried a ``sync_contract`` (recorded per SOURCE by
    :func:`record_server_capabilities`), and this reads that persisted fact
    locally -- the inventory is a local read and must never probe the network.

    PER-SOURCE, not a global flag: a link re-pointed at another origin cannot
    inherit an attestation observed elsewhere, and a SKILL link additionally
    requires the skill family (``skills >= 1``) on ITS source, because a server
    that speaks revision CAS for agents/teams but not the skill routes cannot
    safely accept an unattended skill publication. Absent the attestation the
    answer is honestly False; it never fakes the capability.
    """

    server = doc.get("server", {}) if isinstance(doc, Mapping) else {}
    sources = server.get("sources", {}) if isinstance(server, Mapping) else {}
    attest = sources.get(identity.hub_source) if isinstance(sources, Mapping) else None
    if not isinstance(attest, Mapping):
        return False
    if not _attested(attest.get("revision_cas")):
        return False
    if identity.kind == "skill" and not _attested(attest.get("skills")):
        return False
    return True


def _capability_history(doc: Mapping[str, Any], identity: LinkIdentity) -> bool:
    """Whether THIS source advertised the additive ``history:1`` contract.

    A probe-observed fact per SOURCE (``sync_contract.history`` carried by
    history-aware responses such as a revisions list or rollback result), never
    inferred: an absent attestation is honestly False, and a link re-pointed at
    another origin cannot inherit one observed elsewhere.
    """

    server = doc.get("server", {}) if isinstance(doc, Mapping) else {}
    sources = server.get("sources", {}) if isinstance(server, Mapping) else {}
    attest = sources.get(identity.hub_source) if isinstance(sources, Mapping) else None
    if not isinstance(attest, Mapping):
        return False
    return bool(_attested(attest.get("history")))


def _capability_archive(doc: Mapping[str, Any], identity: LinkIdentity) -> bool:
    """Whether THIS source advertised the additive ``archive:1`` lifecycle contract."""

    server = doc.get("server", {}) if isinstance(doc, Mapping) else {}
    sources = server.get("sources", {}) if isinstance(server, Mapping) else {}
    attest = sources.get(identity.hub_source) if isinstance(sources, Mapping) else None
    if not isinstance(attest, Mapping):
        return False
    return bool(_attested(attest.get("archive")))


def _fold_capability(
    doc: dict[str, Any],
    capabilities: Mapping[str, Any],
    source: str,
    *,
    kind: str | None = None,
) -> None:
    """Merge one observed ``sync_contract`` into the per-source attestation store.

    LAST OBSERVATION WINS per source, per field, SCOPED TO THE FAMILY THAT
    ANSWERED (ENG-4410). ``revision_cas`` is carried by every family, so every
    observation folds it -- a deployment that no longer advertises revision-CAS
    must still be able to CLEAR it there (a monotone max() could only ever
    ratchet up and made a downgraded source permanently "proven").

    ``skills`` and ``skill_bundles`` are SKILL-family facts: the server omits
    them from agent/team responses by design (wire-freeze, ``omitempty``), so
    their absence there is not a downgrade -- an agent or team check must never
    clear the skill attestation a real skill response (or the probe, ``kind is
    None``) established. A SKILL-family observation still overwrites both
    fields non-monotonically, so a genuine skill-family downgrade clears them.

    The legacy flat mirror is kept for any older reader of ``server.revision_cas``.
    """

    revision_cas = _attested(capabilities.get("revision_cas"))
    skills = _attested(capabilities.get("skills"))
    # Additive carrier attestation: a server that predates the bundle routes
    # simply omits the key, which records 0 and refuses bundle uploads/pushes by
    # name instead of failing mid-publish (design §9.3).
    skill_bundles = _attested(capabilities.get("skill_bundles"))
    # History/archive carriers (hub-history-archive §7): additive keys the
    # server sets ONLY on history-aware responses (revisions, rollback,
    # archived lists, archive/restore). An ordinary detail/check response omits
    # them by design, so its absence is NOT a downgrade -- these two fields are
    # folded only from an observation that actually carried them, and seeded 0
    # for a NEW source entry (exactly the family scoping the skill attestation
    # got in ENG-4410).
    history = _attested(capabilities.get("history"))
    archive = _attested(capabilities.get("archive"))
    carries_history = "history" in capabilities or "archive" in capabilities
    server = doc.setdefault("server", {})
    server["revision_cas"] = bool(revision_cas)
    server["attested_at"] = prov.now_iso()
    entries = server.setdefault("sources", {})
    entry = entries.setdefault(str(source), {})
    entry["revision_cas"] = revision_cas
    if carries_history:
        entry["history"] = history
        entry["archive"] = archive
    else:
        entry.setdefault("history", 0)
        entry.setdefault("archive", 0)
    if kind is None or kind == "skill":
        entry["skills"] = skills
        entry["skill_bundles"] = skill_bundles
    else:
        # Another family answered: its response cannot speak for the skill
        # routes. Seed the defaults for a NEW entry only; never touch an
        # existing skill attestation.
        entry.setdefault("skills", 0)
        entry.setdefault("skill_bundles", 0)
    entry["attested_at"] = prov.now_iso()


def record_server_capabilities(
    ctx: HubSyncContext, capabilities: Mapping[str, Any], *, source: str | None = None
) -> None:
    """Persist a VERIFIED server capability attestation. PROBE-ONLY.

    Called by callers that have actually spoken to the deployed server and seen
    its ``sync_contract`` in a response: the outbound probe, and
    :func:`record_checks` (which folds the contract carried by every real check
    response, per link SOURCE).

    SECURITY INVARIANT: this must NEVER be reachable from a route, a UI action,
    a config key or a command. Attestation is a fact about the DEPLOYED server,
    so a local write is only honest when a request produced it; letting a client
    set ``revision_cas`` would let it SELF-GRANT publication eligibility, which
    is the exact thing ``_eligibility`` exists to refuse. The persisted facts are
    therefore read by the inventory and written solely by observation paths --
    there is no request field for them anywhere.

    ``source`` keys the attestation PER SOURCE (the normalized credential-free
    API base the response came from), so a link re-pointed at another origin
    cannot inherit it. An omitted ``source`` still records the legacy flat flag
    for older readers; new eligibility reads only the per-source entry.
    """

    def fold(doc: dict[str, Any]) -> None:
        _fold_capability(doc, capabilities, source or "")

    ctx.store().mutate(fold)


def observe_skill_capabilities(
    ctx: HubSyncContext, *, tenant_id: str | None, source: str
) -> Mapping[str, Any]:
    """Observe the deployed hub's skill contract ONCE, from a real response.

    WHY THIS EXISTS. ``skill_bundles`` is attested from response contracts, and
    the preview is deliberately network-free -- so a fresh machine that has never
    run a check could never publish its first bundle (observed on a real E2E: the
    preview refused ``bundle-unsupported-server`` while the server DID advertise
    the carrier). This is the one-shot observation that breaks that cycle.

    The observation is honest in the same way the check's is: the client is the
    one the publication itself would spend, its answered base is verified against
    the link's source BEFORE the contract is credited, and only a response that
    actually carried a contract is persisted. A failed probe writes NOTHING and
    returns ``{}`` -- the caller's existing refusal then stands. No request field
    can name a capability: the value comes only from the server's answer.
    """

    from local_operator.hub_sync.check import REQUEST_TIMEOUT_S, _served_by

    try:
        client = ctx.client_for_tenant(tenant_id if tenant_id else "")
    except Exception:  # noqa: BLE001 - an unselectable client is simply no observation
        return {}
    if client is None:
        return {}
    if _served_by(client) != source:
        # Only the base that actually answered may be credited.
        return {}
    probe = getattr(client, "probe_skill_capabilities", None)
    if not callable(probe):
        return {}
    try:
        contract = probe(params={"per_page": 1}, timeout=REQUEST_TIMEOUT_S)
    except Exception:  # noqa: BLE001 - a probe failure leaves the store untouched
        logger.debug("hub skill capability probe failed", exc_info=True)
        return {}
    if not isinstance(contract, Mapping) or not contract:
        return {}
    record_server_capabilities(ctx, contract, source=source)
    return dict(contract)


def ensure_skill_bundle_attestation(ctx: HubSyncContext, identity: LinkIdentity) -> bool:
    """Whether THIS source is attested for bundles, observing ONCE if it is not.

    SELF-HEAL for stores already clobbered by the old fold (ENG-4410): agent/team
    checks used to overwrite a source's skill attestation with zeros, and the
    next skill check can answer HTTP 304 (no body, so no contract) -- the stale
    zero would never heal. When the store lacks the attestation, this performs
    the same single honest observation as ``preview_skill_publication`` (the real
    probe client, credited only to the base that answered) and re-reads the
    store. An already-attested source returns True without sending anything.
    """

    if _capability_bundle(ctx.store().load(), identity):
        return True
    observe_skill_capabilities(ctx, tenant_id=identity.tenant_id, source=identity.hub_source)
    return _capability_bundle(ctx.store().load(), identity)


def _eligibility(
    ctx: HubSyncContext,
    identity: LinkIdentity,
    policy: Any,
    values: Mapping[str, Any],
    record: Any,
    doc: Mapping[str, Any],
) -> dict[str, Any]:
    """Service-computed publication eligibility: ``can_auto_push`` plus a reason.

    Computed ONLY from verified facts, never a UI guess or a request field:
    a POSITIVELY attested atomic revision-CAS on the deployed server (persisted
    by a probe), a KNOWN baseline (an unknown-lineage origin cannot be published
    unattended), clean lineage, and -- for public scope -- the persisted egress
    grant bound to THIS link at the current publication-contract version. A
    reason is always present when the answer is no.
    """
    # AN ABSENT COPY HAS NOTHING TO PUBLISH. A subscribed-without-pull link may be
    # checked and reported, but an unattended push would have to invent the
    # local side; the content state is a fact, not a momentary gap. It comes
    # FIRST because it is the actionable fact: no capability attestation would
    # make a link with no bytes publishable.
    if getattr(record, "content_state", "present") == "absent":
        return {"can_auto_push": False, "reason": "content-absent"}
    # AN ARCHIVED HUB ROW IS FROZEN: the server refuses every definition write
    # with 409 ``item_archived`` until it is restored, so a push would only fail
    # mid-flight. The last check records the archived class on the item; the
    # refusal names it as its own reason.
    items = doc.get("items") if isinstance(doc, Mapping) else None
    item = (
        items.get(st.item_key(record.kind, record.local_id)) if isinstance(items, Mapping) else None
    )
    if isinstance(item, Mapping) and item.get("error_class") == "archived":
        return {"can_auto_push": False, "reason": "item-archived"}
    if not _capability_auto_push(doc, identity):
        return {"can_auto_push": False, "reason": "unsupported-precondition"}
    if "bundle" in (getattr(record, "fields", None) or {}) and not _capability_bundle(
        doc, identity
    ):
        # A bundle cannot be published through a server that has no bundle
        # carrier: the manifest would arrive with no blob behind it.
        return {"can_auto_push": False, "reason": "bundle-unsupported-server"}
    # SOURCE-SCOPED CAS ATTESTATION: eligibility is bound to this origin's
    # recorded revision, so a link re-pointed at another origin cannot inherit a
    # stale attestation. The recorded revision IS the source-scoped fact.
    if not record.remote_revision:
        return {"can_auto_push": False, "reason": "unsupported-precondition"}
    if not record.scope_known or record.recorded_by == "adopt-unknown":
        return {"can_auto_push": False, "reason": "baseline-unknown"}
    if record.lineage not in (None, "clean"):
        return {"can_auto_push": False, "reason": "mixed-lineage"}
    if identity.visibility == "public":
        # Public enable still requires a DELIBERATE egress consent bound into the
        # policy/preview digest (the grant); a scope change cannot reuse it.
        hub = values.get("hub", {}) if isinstance(values, Mapping) else {}
        grants = hub.get("public_egress_grants", {}) if isinstance(hub, Mapping) else {}
        grant = grants.get(identity.link_id) if isinstance(grants, Mapping) else None
        if (
            not isinstance(grant, Mapping)
            or grant.get("publication_contract") != PUBLICATION_CONTRACT
        ):
            return {"can_auto_push": False, "reason": "unsafe-publication"}
    if record.outbound is None:
        # NO AGREED POINT YET: an unattended push projects from an (A, P) receipt,
        # and nothing has ever recorded one -- first publication is a deliberate
        # action (manual push) or a pull that integrates the remote content
        # (both paths SEED the receipt at that point). Until then the honest
        # answer is a named ineligible, never a zero-delta guess. LAST on
        # purpose: a public link's missing EGRESS CONSENT is the actionable
        # refusal its confirm flow mints against, so that reason wins when both
        # are absent.
        return {"can_auto_push": False, "reason": "no-receipt"}
    return {"can_auto_push": True, "reason": "eligible"}


def _auto_will_apply(
    item: Mapping[str, Any],
    policy: Any,
    ctx: HubSyncContext,
    now: Any,
    *,
    content_present: bool = True,
) -> bool:
    """Whether the next run would apply an incoming change: policy+backoff+grace.

    ``content_present`` is False for an explicitly absent skill link: the runner
    never auto-INSTALLS one, so the row must not promise an automatic update it
    will not perform.
    """

    if not content_present:
        return False
    if not policy.subscribe:
        return False
    if st.effective_state(item, now) not in ("available", "updating"):
        return False
    return st.auto_apply_due(item)


def _auto_will_push(
    item: Mapping[str, Any],
    policy: Any,
    ctx: HubSyncContext,
    now: Any,
    eligibility: Mapping[str, Any],
) -> bool:
    """Whether the next run would PUSH, from actual service eligibility (not a UI guess)."""

    if not policy.auto_push or not eligibility.get("can_auto_push"):
        return False
    return st.push_due(item, ctx.settings().interval_min, now) and st.auto_apply_due(item)


def push_eligibility(ctx: HubSyncContext, record: prov.BaselineRecord | None) -> dict[str, Any]:
    """The SHARED eligibility verdict for one link, from current local facts.

    The runner recomputes this at PUBLISH time (never trusting a stale check or
    the policy bit alone), through the SAME ``_eligibility`` the inventory and
    the policy PATCH use, so a hand-edited ``auto_push: true``, a revoked
    attestation, a deleted egress grant or a bumped publication contract can
    never reach the wire: the refusal is a named, persisted status instead.
    """

    if record is None or record.identity is None:
        return {"can_auto_push": False, "reason": "baseline-unknown"}
    try:
        values = ctx.config_manager.get_config().values
    except Exception:  # noqa: BLE001 - an unreadable config is not an eligible link
        values = {}
    doc = ctx.store().load()
    return _eligibility(ctx, record.identity, None, values, record, doc)


def push_transport(
    ctx: HubSyncContext, record: prov.BaselineRecord | None
) -> tuple[Any | None, str | None]:
    """A per-LINK push transport, or ``(None, named reason)`` when unavailable.

    The destination is the link's own identity, not a global default: the client
    comes from the SAME per-tenant selector the check/pull path uses (publishing
    is a person's act, so even a public link needs the signed-in client), the
    base is that client's configured base, and the base is POSITIVELY verified
    against the link's recorded ``hub_source`` before any credential could leave
    -- a mismatch is refused, never followed.

    ONE implementation for the runner's automatic tick and ``lop skills push``:
    a second transport builder would be a second place where the origin proof
    could be skipped.
    """

    from local_operator.hub_sync.identity import LinkError, normalize_source

    if record is None or record.identity is None:
        return None, "baseline-unknown"
    identity = record.identity
    try:
        # A non-None tenant selects the signed-in client from the shared
        # selector (its docstring blesses any string, even ""); a public link
        # publishes unauthored only if there is no login at all, in which
        # case the selector answers None and the push is skipped.
        client = ctx.client_for_tenant(identity.tenant_id if identity.tenant_id else "")
    except Exception:  # noqa: BLE001 - a selector failure is simply no transport
        return None, "no-credential"
    if client is None:
        return None, "no-credential"
    try:
        base = str(client.base_url).rstrip("/")
        headers = dict(client.bearer_headers())
    except Exception:  # noqa: BLE001 - an unauthorized client cannot publish
        return None, "no-credential"
    try:
        if normalize_source(base) != identity.hub_source:
            return None, "origin-conflict"
    except LinkError:
        return None, "origin-conflict"
    from local_operator.hub_sync.outbox import AsyncDispatcher
    from local_operator.hub_sync.push import HttpPushTransport

    return (
        HttpPushTransport(
            AsyncDispatcher(),
            kind=identity.kind,
            hub_id=record.hub_id,
            base_url=base,
            headers=headers,
            visibility=identity.visibility,
            tenant_id=identity.tenant_id,
        ),
        None,
    )


def bundle_upload_hook(
    ctx: HubSyncContext, identity: LinkIdentity, record: prov.BaselineRecord | None
) -> Callable[[Mapping[str, Any]], Mapping[str, Any]]:
    """The pre-commit upload a BUNDLE push must run, bound to THIS link's scope.

    A republish sends a manifest whose ``bundle.hash`` the server has never seen;
    ``RepublishSkill`` opens the blob for that hash before touching the row, so
    without this upload every bundle push would answer ``skill_bundle_not_uploaded``.
    The archive is REBUILT from the linked managed directory (the only bytes this
    machine may publish) and the rebuilt manifest must equal the projected
    document field for field -- a local edit between the check and the commit is
    ``bundle-local-changes`` with nothing sent, never a blob for an older tree.

    The upload is idempotent by hash on the server (``Put`` is keyed by it), so a
    retry after a failed commit may send the same bytes again; what the ordering
    in ``push_item`` guarantees is that no COMMIT leaves before its blob is stored.
    """

    from local_operator.clients._http import APIError
    from local_operator.hub_sync.skill_bundle import build_bundle
    from local_operator.hub_sync.skill_bundle_storage import ManagedBundleStorage

    def upload(document: Mapping[str, Any]) -> Mapping[str, Any]:
        alias = record.local_alias if record is not None else None
        if not alias:
            raise LinkError("baseline-unknown", "this bundle link has no recorded local alias")
        built = build_bundle(ManagedBundleStorage(ctx.config_dir).path(alias))
        declared = document.get("bundle")
        if not isinstance(declared, Mapping):
            raise LinkError("bundle-invalid", "the projected document carries no bundle reference")
        rebuilt = built.manifest.bundle.to_json()
        for key in ("hash", "tree_hash", "size", "file_count"):
            if declared.get(key) != rebuilt[key]:
                raise LinkError(
                    "bundle-local-changes",
                    f"the managed bundle changed since the check ({key} differs); "
                    "recheck and push again",
                )
        client = ctx.client_for_tenant(identity.tenant_id if identity.tenant_id else "")
        if client is None:
            raise LinkError("no-credential", "publishing a bundle needs a signed-in client")
        try:
            result = client.upload_skill_bundle(
                built.data, visibility=identity.visibility, tenant_id=identity.tenant_id
            )
        except APIError as error:
            status = getattr(error, "status_code", None)
            if isinstance(status, int) and 400 <= status < 500:
                # A refused body is an ANSWER: retrying the same bytes is spent
                # work, so it settles deterministically under the server's own
                # code when it named one.
                raise LinkError(
                    getattr(error, "code", None) or "invalid_skill_bundle", str(error)
                ) from None
            raise
        if not isinstance(result, Mapping):
            raise LinkError("hub-upstream", "the hub's bundle upload answer was unreadable")
        if str(result.get("hash") or "") != rebuilt["hash"]:
            # The server's inventory must describe OUR bytes.
            raise LinkError("hub-upstream", "the hub's bundle inventory does not match the archive")
        return dict(result)

    return upload


#: Push refusals after which the outbound receipt is REBASED onto the hub head
#: the push just read (``rebased_outbound_receipt``): the named stale-base guard,
#: and a projection the merge engine refused. Deliberately not ``conflict`` (the
#: head moved DURING the push, so the read is not the head either) nor refusals
#: unrelated to the merge base (an unacknowledged generalization, a missing
#: capability), which a refreshed base would not change.
_REBASE_AFTER_REFUSAL = frozenset({"stale-base", "merge-refused", "bundle-conflict"})


def rebased_outbound_receipt(existing: Any, c: Any, *, integrated: bool = False) -> Any:
    """The outbound receipt moved onto the hub head ``c`` read, or None to keep it.

    THE OPERATOR'S REQUIREMENT (stale-baseline incident, 2026-11-04): after a
    refused merge or an integration of the hub head, the push's baseline must be
    the hub's CURRENT revision, never an older accepted document a later merge
    could resurrect. So P := the remote just read and the revision := its ETag.

    A (the captured local input) is KEPT on purpose, which is what makes this
    lossless: stage one of the projection re-applies every local edit since A
    onto the new P, so an unpublished local edit survives, and content only the
    hub has is never reverted because the local side never touched it. (Setting
    A := P would make the next push publish the local copy VERBATIM, silently
    reverting any hub change the local copy lacks.)

    A BUNDLE has no per-file merge: its projection publishes the local tree only
    when the hub still holds P. Moving P onto a different hub tree after a mere
    refusal would turn that refusal into an overwrite, so a refused bundle is
    rebased only when the head holds the SAME tree (a revision-only move).
    ``integrated`` lifts that: the caller just wrote the head's tree locally, so
    the head IS the local tree's ancestor.
    """

    if existing is None or c is None:
        return None
    remote = getattr(c, "remote", None)
    revision = getattr(c, "remote_revision", None)
    if remote is None or not revision:
        return None
    if existing.remote_revision == revision:
        try:
            same = prov.fingerprint_snapshot(
                c.kind, dict(existing.accepted_fields)
            ) == prov.fingerprint_snapshot(c.kind, dict(remote))
        except Exception:  # noqa: BLE001 - an unreadable P is rebased onto the read
            same = False
        if same:
            return None
    if not integrated and ("bundle" in remote or "bundle" in (existing.accepted_fields or {})):
        try:
            same_tree = prov.fingerprint_snapshot(
                c.kind, dict(existing.accepted_fields)
            ) == prov.fingerprint_snapshot(c.kind, dict(remote))
        except Exception:  # noqa: BLE001 - an unprovable tree never rebases
            return None
        if not same_tree:
            return None
    from local_operator.hub_sync.provenance import OutboundReceipt

    return OutboundReceipt(
        local_fields=existing.local_fields,
        accepted_fields=dict(remote),
        input_fingerprint=existing.input_fingerprint,
        remote_revision=str(revision),
        operation_id=existing.operation_id,
    )


def rebase_outbound_after_refusal(ctx: HubSyncContext, c: Any, outcome: Any) -> bool:
    """Persist ``rebased_outbound_receipt`` after a merge-base refusal; True if moved."""

    if str(getattr(outcome, "reason", "") or "") not in _REBASE_AFTER_REFUSAL:
        return False
    try:
        record = prov.read_baseline(ctx.config_dir, c.kind, c.local_id)
    except (prov.BaselineError, OSError):
        return False
    if record is None:
        return False
    rebased = rebased_outbound_receipt(record.outbound, c)
    if rebased is None:
        return False
    try:
        prov.write_baseline(ctx.config_dir, replace(record, outbound=rebased))
    except (prov.BaselineError, OSError, LinkError):
        logger.debug("could not rebase outbound receipt for %s %s", c.kind, c.local_id)
        return False
    return True


@dataclass(frozen=True)
class PushVerification:
    """What a post-push re-read of the hub head proved.

    ``verified`` is True when the head serves the document the push committed,
    False when it serves something else, and None when the head could not be
    read (an outage proves nothing either way; the caller says so).
    """

    verified: bool | None
    head_revision: str | None = None
    reason: str = ""


def _without_hub_name_line(content: str) -> str:
    """SKILL.md minus the one line the hub rewrites: its top-level ``name:`` line.

    A port of agent-server ``requests.SplitSkillName``'s byte surgery
    (``internal/requests/skill_name_split.go`` @ 88e91053): the frontmatter block
    runs from the line after an opening ``---`` (optionally BOM-prefixed,
    trailing whitespace allowed) to the next ``\\n---``; the first block line
    that starts ``name:`` at column 1 is removed with its ``\\n``. The hub then
    re-inserts ``name: <scalar>\\n`` straight after the opening line, so the
    same removal applied to the head and to what was sent leaves exactly the
    bytes the hub kept verbatim. Content without that shape is returned as is,
    and is then compared whole.
    """

    text = content[1:] if content.startswith("\ufeff") else content
    if not text.startswith("---"):
        return content
    rest = text[3:]
    newline = rest.find("\n")
    if newline < 0 or rest[:newline].strip() != "":
        return content
    start = len(content) - len(text) + 3 + newline + 1
    tail = content[start:]
    end = tail.find("\n---")
    if end < 0:
        return content
    offset = 0
    # ``\n`` only, as Go's ``strings.SplitAfter``: ``splitlines`` would also split
    # on ``\r`` and the other separators and shift the offset on a CRLF file.
    for line in tail[:end].split("\n"):
        line += "\n"
        if line.startswith("name:"):
            line_end = tail.find("\n", offset)
            cut = len(tail) if line_end < 0 else line_end + 1
            return content[:start] + tail[:offset] + tail[cut:]
        offset += len(line)
    return content


def _same_bytes_as_hub_stores(head: Mapping[str, Any], intended: Mapping[str, Any]) -> bool:
    """Byte equality of a pushed skill and the hub head, modulo the hub's name line.

    A bundle compares by its exact tree hash. A document compares its name and
    description fields and every file's exact bytes, with SKILL.md taken through
    ``_without_hub_name_line`` on BOTH sides (the name itself is still compared,
    as the document's ``name``). Anything unreadable proves no equality.
    """

    try:
        if "bundle" in head or "bundle" in intended:
            return prov.fingerprint_snapshot("skill", dict(head)) == prov.fingerprint_snapshot(
                "skill", dict(intended)
            )

        def key(doc: Mapping[str, Any]) -> tuple[Any, ...]:
            files = sorted(
                (
                    str(row["path"]),
                    (
                        _without_hub_name_line(str(row["content"]))
                        if str(row["path"]) == "SKILL.md"
                        else str(row["content"])
                    ),
                )
                for row in doc.get("files") or []
            )
            return (str(doc.get("name") or ""), str(doc.get("description") or ""), files)

        return key(head) == key(intended)
    except Exception:  # noqa: BLE001 - an unreadable side proves no equality
        return False


def verify_skill_push(ctx: HubSyncContext, check: Any, outcome: Any) -> PushVerification:
    """Re-read the hub head after a ``pushed`` outcome and compare it with the intent.

    WHY (stale-baseline incident, 2026-11-04): the CLI reported ``pushed`` while
    the hub had accepted an OLDER document as its new head; only reading the raw
    hub document back revealed it. So the push now verifies on its own:
    unconditionally (no If-None-Match -- a 304 would answer from the local
    baseline, which is exactly the copy that was wrong), through the same
    per-tenant client the check uses.

    The comparison is BYTE-EXACT (``_same_bytes_as_hub_stores``), because the CLI
    then tells the operator the head "holds exactly the document this push
    sent". It used the tolerant ``_same_content`` comparator until 2026-11-07,
    which certified a hub copy that had lost its trailing newline (the
    projection, not the hub, had normalized it away) as exact. The hub stores
    every file's bytes verbatim EXCEPT one line: it lifts SKILL.md's top-level
    ``name:`` line out and re-inserts a re-rendered one right after the opening
    ``---`` (agent-server ``SplitSkillName``/``JoinSkillName``). That line is
    compared through the document's ``name`` field instead; every other byte of
    every file must match, so a difference here is real.

    The comparison target is ``outcome.document`` -- the body the commit SENT --
    never the server's ``accepted_document``: an idempotent replay answers with
    the pin's original snapshot, which may be older than the head.
    """

    intended = getattr(outcome, "document", None)
    if not isinstance(intended, Mapping):
        return PushVerification(None, reason="no-intended-document")
    try:
        client = ctx.client_for_tenant(check.tenant_id if check.tenant_id else "")
    except Exception:  # noqa: BLE001 - no client is an unverifiable read, not a failure
        client = None
    if client is None:
        return PushVerification(None, reason="no-credential")
    try:
        document = chk._fetch_skill(
            client, check.hub_id, timeout=chk.REQUEST_TIMEOUT_S, if_none_match=None
        )
        from local_operator.hub_sync.adapters import SkillAdapter

        head = SkillAdapter().canonical_fields(document)
    except Exception as error:  # noqa: BLE001 - the read failed; nothing was proved
        logger.debug("post-push verification read failed for %s", check.name, exc_info=True)
        return PushVerification(None, reason=type(error).__name__)
    head_revision = str(document.get("revision") or "") or None
    if _same_bytes_as_hub_stores(head, intended):
        return PushVerification(True, head_revision=head_revision)
    return PushVerification(False, head_revision=head_revision, reason="head-differs")


def record_push_outcome(ctx: HubSyncContext, c: Any, outcome: Any) -> None:
    """Persist one push outcome: advance the receipt on success, name a skip.

    On success the outbound RECEIPT is advanced (A = the local input that was
    sent, P = the server-returned canonical document, revision = the accepted
    opaque ETag): without that, every later attempt derives from a stale pair.
    Shared by the runner's tick and the manual ``lop skills push``.
    """

    key = st.item_key(c.kind, c.local_id)
    if outcome.state == "pushed":
        result = outcome.accepted
        accepted_doc = result.get("accepted_document") if isinstance(result, Mapping) else None
        if isinstance(accepted_doc, Mapping):
            record_outbound_receipt(
                ctx,
                c.kind,
                c.local_id,
                accepted=accepted_doc,
                current_local=c.local or {},
                revision=outcome.revision,
                operation_id=str(result.get("operation_id") or "") or None,
            )

        def fold(doc: dict[str, Any]) -> None:
            item = doc.get("items", {}).get(key)
            if item is not None:
                item["last_pushed_at"] = st.now_iso()
                st.clear_push_skipped(item)
                st.clear_local_only(item)

        ctx.store().mutate(fold)
        return
    rebase_outbound_after_refusal(ctx, c, outcome)
    if outcome.reason:
        reason = str(outcome.reason)

        def skip(doc: dict[str, Any]) -> None:
            item = doc.get("items", {}).get(key)
            if item is not None:
                st.mark_push_skipped(item, reason)

        ctx.store().mutate(skip)


def record_outbound_receipt(
    ctx: HubSyncContext,
    kind: Kind,
    local_id: str,
    *,
    accepted: Mapping[str, Any],
    current_local: Mapping[str, Any],
    revision: str | None,
    operation_id: str | None,
) -> None:
    """Advance the outbound receipt (A/P) after an ACCEPTED publication.

    P is the ACTUAL server-returned canonical document and ``revision`` the
    OPAQUE accepted ETag (``result['revision']``) -- the value the NEXT
    conditional write sends as If-Match. The integrated inbound baseline B is
    deliberately untouched: a push whose returned remote was never integrated
    locally must not look integrated (subscribe-off links rely on this).
    """

    from local_operator.hub_sync import push as push_mod

    record = prov.read_baseline(ctx.config_dir, kind, local_id)
    if record is None:
        return
    receipt = push_mod.receipt_for(
        kind, accepted, current_local, revision=revision, operation_id=operation_id
    )
    prov.write_baseline(ctx.config_dir, replace(record, outbound=receipt))


def _radient_login_since(ctx: HubSyncContext, items: Any) -> int | None:
    """When the newest Radient login the hub could use was stored (epoch ms), or
    ``None``. Local, no network; probed only when some item carries a stored
    ``no-credential`` (the one error a sign-in can make stale), so a snapshot with
    none never opens the auth store.

    The projections are local reads, so this cannot run the hub's own resolver
    (``resolve_radient_oauth_access`` may refresh a token over the network). It
    asks ``radient_oauth_login_usable_since``, which applies that resolver's LOCAL
    refusals -- destination guard, OAuth-only, dead grant, moved family,
    delegation -- so a login the hub would refuse never counts as a sign-in
    (PR #3536 review M1 / QA Q1). Never raises: doubt reads as signed out, which
    only keeps the stored ``no-credential`` as it was.
    """

    try:
        if ctx.config_manager is None or not any(
            isinstance(item, Mapping) and item.get("error_class") == "no-credential"
            for item in items
        ):
            return None
        from local_operator.providers.radient_credentials import (
            configured_radient_base_url,
            radient_oauth_login_usable_since,
        )

        return radient_oauth_login_usable_since(
            Path(ctx.config_dir), configured_radient_base_url(ctx.config_manager)
        )
    except Exception:  # noqa: BLE001 - a status read must never fail on a probe
        return None


def _no_credential_is_stale(item: Mapping[str, Any], login_since: int | None) -> bool:
    """Whether this item's stored ``no-credential`` predates a usable login.

    Only a refusal recorded BEFORE the login is stale: the remedy it names was
    done afterwards. A refusal recorded after the login is a current fact (a
    refresh that failed, a block, anything only the network decides), so it is
    reported as is.

    The refusal's own time (``st.NO_CREDENTIAL_AT``) decides; a row written
    before that stamp existed falls back to ``last_checked_at``, the time of the
    check that wrote it. Every doubt keeps the refusal VISIBLE, because hiding a
    real one hides the only remedy while showing a stale one only lasts until the
    check the sign-in wakes replaces it:

    * no readable time -- it cannot be ordered against the login (review r2 m3);
    * the SAME SECOND -- the stamps are whole seconds and the woken check fires
      ~0.1-0.25 s after the sign-in, so a tie may well be a refusal AFTER it.
      Comparing the login's milliseconds against a truncated stamp read every
      such tie as older and masked it (QA r2 Q3, review r2 m2).
    """

    if login_since is None or item.get("error_class") != "no-credential":
        return False
    recorded = item.get(st.NO_CREDENTIAL_AT) or item.get("last_checked_at")
    parsed = _parse_iso(recorded) if isinstance(recorded, str) else None
    if parsed is None:
        return False
    return login_since // 1000 > int(parsed.timestamp())


def _direction_status(
    item: Mapping[str, Any],
    direction: Literal["pull", "push"],
    policy: Any,
    now: Any,
    capability: bool,
    *,
    signed_in: bool = False,
) -> dict[str, Any]:
    """One direction's full status: pull and push are independent, never merged.

    A failure in one direction cannot overwrite the other's receipt or error;
    whole-row health is a derived view, not the source of truth.

    ``signed_in`` says this item's stored ``no-credential`` is STALE: a login
    the hub could use was stored after the check that recorded it
    (``_no_credential_is_stale``). That refusal persists until the next
    successful check; reporting it as ``failed`` after the operator signed in told them to
    sign in again for up to a whole interval. With a login present now, that
    remedy is already done, so the error is withdrawn and the direction falls
    through to its ordinary state (normally ``idle``) until the check the sign-in
    hook woke replaces the row. Not ``checking``: the desktop treats that as busy
    and disables the row's controls, which would stick if no check ever ran (no
    runner in this process). Any other error, or ``no-credential`` while still
    signed out, is reported unchanged.
    """

    pulled = direction == "pull"
    enabled = policy.subscribe if pulled else bool(policy.auto_push)
    last = item.get("last_pulled_at") if pulled else item.get("last_pushed_at")
    error = item.get("error_class") if pulled or not pulled else None
    stale_sign_in = error == "no-credential" and signed_in
    if stale_sign_in:
        error = None
    state = st.effective_state(item, now)
    if pulled:
        if error:
            direction_state = "failed"
        elif state == "updating":
            direction_state = "merging"
        elif state == "available":
            direction_state = "available"
        elif last:
            direction_state = "idle"
        else:
            direction_state = "idle"
    else:
        # The push side has no separate store row yet; report the pushed timestamp
        # and the (currently unsupported) capability honestly.
        direction_state = "idle" if last else "idle"
        if not capability:
            direction_state = "idle"
    return {
        "state": direction_state,
        "classification": item.get("classification"),
        "enabled": enabled,
        "last_checked_at": item.get("last_checked_at"),
        "last_success_at": last,
        "attempts": int(item.get("attempts") or 0),
        "next_retry_at": item.get("next_retry_at"),
        "error_class": error if pulled else None,
        "error_subclass": (item.get("error_subclass") if pulled and not stale_sign_in else None),
        "safe_message": item.get("last_error") if pulled and not stale_sign_in else None,
        "operation_id": None,
        "model_used": (
            item.get("summary", {}).get("model")
            if isinstance(item.get("summary"), Mapping)
            else None
        ),
        "summary": item.get("summary") or {},
        "backup_receipt": item.get("applied_backup"),
    }


# -- initial skill install (M1: authenticated read/install adapter) ----------------------


def skill_link_local_id(
    *, source: str, visibility: Visibility, tenant_id: str | None, hub_id: str
) -> str:
    """The deterministic local id a remote skill identity mints.

    Deterministic on purpose: a retry after a crash resumes the SAME link (its
    journal entry, its alias ownership, its policy CAS) instead of minting a
    second local id beside its own crashed transaction. Opaque and persisted --
    it is never a path and never a remote name (the architecture rule), and
    the alias remains display-only.
    """

    import json
    from hashlib import sha256

    digest = sha256(
        json.dumps(["skill", source, visibility, tenant_id, hub_id], separators=(",", ":")).encode(
            "utf-8"
        )
    ).hexdigest()
    return f"skl-{digest[:32]}"


@dataclass(frozen=True)
class _ResolvedRemoteSkill:
    """One answered skill detail that passed every identity proof.

    The RAW document travels beside the canonical manifest because the bundle
    form needs facts the manifest does not carry: the publisher named by
    ``published_by`` for the install confirmation, and the archive route's
    credentials. The CLIENT travels too, so a download addresses the exact base
    whose answer was verified -- never a second selection that could differ.
    """

    source: str
    alias: str
    identity: LinkIdentity
    canonical: dict[str, Any]
    revision: str
    document: Mapping[str, Any]
    client: Any

    @property
    def bundle(self) -> "Any | None":
        """The parsed bundle manifest when this row is a bundle, else None."""

        return _bundle_of(self.canonical)


def _bundle_of(canonical: Mapping[str, Any]) -> Any | None:
    """Parse the canonical manifest as a BUNDLE when its form says so.

    ``skill_manifest_from_remote`` already dispatches on the ``bundle`` key, so
    the form is a documented union rather than a guess: a document manifest can
    never carry ``bundle`` (its key set is closed), which is what makes this
    discriminator safe.
    """

    from local_operator.hub_sync.skill_bundle import SkillBundleManifest

    if not isinstance(canonical, Mapping) or "bundle" not in canonical:
        return None
    return SkillBundleManifest.from_json(dict(canonical))


def _refreshed_receipt(existing: Any, canonical: Mapping[str, Any], revision: str) -> Any:
    """The receipt a reinstall leaves: the bytes now installed, as ancestry."""

    if existing is None:
        return None
    from local_operator.hub_sync.push import receipt_for

    return receipt_for(
        "skill", dict(canonical), dict(canonical), revision=revision, operation_id=None
    )


def _bundle_summary(manifest: Any) -> dict[str, Any]:
    """The wire-shaped bundle facts a preview/install answer reports."""

    return {
        "name": manifest.name,
        "description": manifest.description,
        "bundle": manifest.bundle.to_json(),
    }


def _bundle_file_list(root: Path) -> list[dict[str, Any]]:
    """The archive's path inventory (names + sizes, never bytes) for a preview.

    Walks through the BUILDER's own source iterator so the reviewed list cannot
    diverge from what ``build_bundle`` would publish -- including its refusal of
    symlinks, hardlinks, executables and hidden segments.
    """

    from local_operator.hub_sync.skill_bundle import _iter_source_files

    rows = [(name, int(info.st_size)) for name, _path, info in _iter_source_files(Path(root))]
    rows.sort(key=lambda row: row[0].encode("utf-8"))
    return [{"path": name, "size": size} for name, size in rows]


def _skipped_hidden_entries(root: Path, *, limit: int = 50) -> list[str]:
    """The dot-prefixed entries the builder omits, named for the preview.

    ``build_bundle`` SKIPS hidden names by design (``.git`` and ``.env`` are
    never published), which is safe but silent: a preview reporting "2 files"
    without naming the omitted 40 reads as though they were included. Bounded,
    link-free walk over the same source; the count is exact up to ``limit``.
    """

    found: list[str] = []
    budget = 5000
    root = Path(root)
    for directory, dirnames, filenames in os.walk(root, followlinks=False):
        budget -= len(dirnames) + len(filenames) + 1
        if budget < 0:
            break
        base = Path(directory)
        kept: list[str] = []
        for name in sorted(dirnames):
            if name.startswith("."):
                found.append((base / name).relative_to(root).as_posix() + "/")
            else:
                kept.append(name)
        dirnames[:] = kept
        for name in sorted(filenames):
            if name.startswith("."):
                found.append((base / name).relative_to(root).as_posix())
        if len(found) >= limit:
            break
    return found[:limit]


def _bundle_publisher(document: Mapping[str, Any]) -> dict[str, str] | None:
    """The publisher a bundle read response NAMES (one parser with the check's)."""

    return chk._document_publisher(document)


def _confirm_bundle_publisher(
    document: Mapping[str, Any],
    manifest: Any,
    *,
    confirm: bool,
    confirm_publisher_id: str | None,
    confirm_bundle_hash: str | None,
) -> dict[str, str]:
    """Enforce the explicit, byte-bound publisher confirmation a public bundle install needs.

    The confirmation names ``published_by.account_id`` AND the archive hash, so a
    swapped publisher or a substituted archive between the prompt and the install
    is refused (``bundle-confirmation-mismatch``) instead of installed. ``confirm``
    (``--yes``) records the same named facts after they were shown, and is the
    only way to confirm without spelling them; it never weakens what is recorded.
    """

    publisher = _bundle_publisher(document)
    if publisher is None:
        # BEFORE the prompt, never shown as "(unnamed)": there is nothing to
        # name, so the confirmation could not bind to anyone. The action is on
        # the publisher's side.
        raise LinkError(
            "bundle-publisher-unnamed",
            "the hub's response names no publisher account for this bundle; ask the "
            "publisher to republish it so the revision names an account, then pull again",
        )
    facts = (
        f"publisher {publisher['id']}"
        + (f" ({publisher['name']})" if publisher.get("name") else "")
        + f", archive sha256 {manifest.bundle.hash}, {manifest.bundle.file_count} files, "
        f"{manifest.bundle.size} bytes packed"
    )
    if confirm:
        return publisher
    if not confirm_publisher_id or not confirm_bundle_hash:
        raise LinkError(
            "bundle-confirmation-required",
            f"confirm the bundle publisher before installing ({facts}); pass "
            "confirm_publisher_id and confirm_bundle_hash, or confirm",
        )
    if str(confirm_publisher_id).strip() != publisher["id"] or not hmac.compare_digest(
        str(confirm_bundle_hash), manifest.bundle.hash
    ):
        raise LinkError(
            "bundle-confirmation-mismatch",
            f"the confirmed publisher or archive hash does not match the hub's row ({facts})",
        )
    return publisher


def _bundle_download_root(config_dir: Path) -> Path:
    return prov.hub_root(config_dir) / "downloads"


def _download_bundle_archive(
    ctx: HubSyncContext, client: Any, hub_id: str, manifest: Any, *, bearer: bool
) -> Path:
    """Stream one bundle archive into a PRIVATE temp dir and bind it to the manifest.

    The bytes are counted against the manifest's own declared size while they
    stream (the client refuses past its ceiling), then hashed and compared with
    ``bundle.hash`` BEFORE any parser sees them -- the core's extractor repeats
    that check on the same file, which is what catches a local writer touching it
    in between. The caller removes the whole directory on every exit.

    ``bearer`` is EXPLICIT, never a client default: a public row is readable
    anonymously, and the anonymous client raises the moment a call demands a key
    -- the exact failure a public bundle pull hit on a real E2E. The caller
    threads the link's scope (public -> False, org -> True).
    """

    root = _bundle_download_root(ctx.config_dir)
    if is_link(root):
        raise LinkError("skill-validation", "the hub download directory is unsafe")
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    directory = root / secrets.token_hex(16)
    try:
        os.mkdir(directory, 0o700)
    except OSError as error:
        raise LinkError("local-concurrent-edit", f"could not stage the download: {error}")
    archive = directory / "bundle.zip"
    try:
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
        # A private catalogue worker holds the enrolment lease. Bound the
        # actual stream as well as the metadata calls; an unbounded fallback
        # here could starve every later kind and account.
        extra: dict[str, Any] = {}
        if bearer and ctx.admit is not None:
            from local_operator.hub_org.team_dependencies import REQUEST_TIMEOUT

            extra["timeout"] = REQUEST_TIMEOUT
        fd = os.open(archive, flags, 0o600)
        try:
            with os.fdopen(fd, "wb") as handle:
                result = client.download_skill_bundle(
                    hub_id,
                    dest=handle,
                    max_bytes=manifest.bundle.size,
                    bearer=bearer,
                    **extra,
                )
        except TypeError:
            if extra:
                raise
            # A client predating the ``bearer`` keyword takes no decision, so it
            # is called bare and its own default applies -- which for
            # ``RadianClient`` is ``bearer=True``, i.e. a required key. So this
            # branch is a COMPATIBILITY path for fakes/older clients only: a
            # real client always accepts the keyword, and if this ever fires on
            # one it fails CLOSED (a named no-credential refusal), never by
            # sending no bearer for an org row. Passing the keyword again would
            # just raise the same TypeError.
            result = client.download_skill_bundle(hub_id)
            if getattr(result, "data", None) is not None:
                archive.write_bytes(result.data)
        if getattr(result, "not_modified", False):
            raise LinkError("hub-upstream", "the hub answered the bundle download with 304")
        data = archive.read_bytes()
        if not data:
            raise LinkError("bundle-invalid", "the hub served an empty bundle archive")
        if len(data) != manifest.bundle.size:
            raise LinkError(
                "bundle-invalid",
                "the hub served an archive whose size differs from its manifest",
            )
        digest = hashlib.sha256(data).hexdigest()
        if not hmac.compare_digest(digest, manifest.bundle.hash):
            # Nothing is parsed and nothing reaches the skills root.
            raise LinkError(
                "bundle-hash-mismatch", "the downloaded archive does not match its manifest hash"
            )
        return archive
    except LinkError:
        shutil.rmtree(directory, ignore_errors=True)
        raise
    except Exception as error:  # noqa: BLE001 - one refusal class for the download
        shutil.rmtree(directory, ignore_errors=True)
        status = getattr(error, "status_code", None)
        code = "skill-not-found" if status == 404 else "hub-upstream"
        raise LinkError(code, "the hub could not serve this skill bundle") from error


def _discard_bundle_download(archive: Path) -> None:
    shutil.rmtree(Path(archive).parent, ignore_errors=True)


def _resolve_remote_skill(
    ctx: HubSyncContext,
    *,
    hub_source: str,
    hub_id: str,
    visibility: Visibility,
    tenant_id: str | None,
    alias: str | None,
) -> _ResolvedRemoteSkill:
    """The ONE remote-identity path a skill PULL or SUBSCRIBE runs before local state.

    Source approval, scope pairing, alias validation, the credentialed fetch and
    the answered-row proof live here so the two writers cannot diverge about
    which row they are allowed to trust: a subscribe records the same identity a
    pull does, and a row a pull would refuse is refused identically before any
    link exists. Returns the verified read and writes nothing.

    Every refusal keeps the pull route's vocabulary: ``skill-not-found`` for a
    missing OR foreign row (one flat 404, never distinguishable), ``no-credential``
    for a missing sign-in, ``origin-conflict`` for a mismatched source/scope, and
    ``hub-upstream`` for an unreachable hub.
    """

    from local_operator.hub_sync.adapters import SkillAdapter
    from local_operator.hub_sync.check import (
        REQUEST_TIMEOUT_S,
        _failure_reason,
        _fetch_skill,
        _remote_meta,
        _served_by,
    )
    from local_operator.hub_sync.identity import approve_source
    from local_operator.hub_sync.skill_document import (
        SkillValidationError,
        validate_name,
    )
    from local_operator.providers.radient_credentials import (
        ORG_LOGIN_REMEDY,
        configured_radient_base_url,
    )

    # 1. Source approval BEFORE anything could carry a credential: the ONE
    #    configured credential-free base, never a caller-supplied URL.
    approved = (configured_radient_base_url(ctx.config_manager),)
    source = approve_source(hub_source, approved)

    # 2. Scope pairing, server-side: the same rule the renderer asserts.
    if visibility == "public" and tenant_id is not None:
        raise LinkError("origin-conflict", "a public skill link cannot name an organization")
    if visibility == "org" and not tenant_id:
        raise LinkError("origin-conflict", "an organization skill link requires a tenant")

    # 3. The alias must be a valid skill name BEFORE any comparison or write.
    #    ``None`` means "use the published name" -- resolved only after the row
    #    answers, which is what lets a caller pull a bundle without knowing its
    #    name in advance (a bundle is installed under exactly that name).
    if alias is not None:
        try:
            alias = validate_name(alias)
        except SkillValidationError as error:
            raise LinkError("skill-validation", str(error)) from None

    # 4. The credentialed client for this scope, and positive proof of which
    #    base answered: a client whose base is not the requested source is
    #    refused, never credited (R14's per-source attestation rule).
    client = ctx.client_for_tenant(tenant_id)
    if client is None:
        raise LinkError("no-credential", ORG_LOGIN_REMEDY)
    if _served_by(client) != source:
        raise LinkError(
            "origin-conflict", "the answering client's base is not the requested source"
        )

    try:
        document = _fetch_skill(client, hub_id, timeout=REQUEST_TIMEOUT_S)
    except Exception as error:  # noqa: BLE001 - one refusal class for the fetch
        reason, _detail = _failure_reason(error)
        if reason == "hub-item-missing":
            # ONE plain refusal for missing AND foreign rows: the hub answers
            # 404 to anyone who cannot see the item, and this side must not
            # re-derive which it was.
            raise LinkError("skill-not-found", "no such skill") from None
        raise LinkError("hub-upstream", "the hub could not serve this skill") from error

    # 5. The answered row must BE the requested row (R1/Q2). ``/skills/{id}``
    #    resolves access from the ROW itself, and the signed-in client can read
    #    public and org rows alike -- so the envelope, never the request, is the
    #    only evidence of which row actually answered. Accepting a relabeled row
    #    would attach an identity (and, on a pull, clean ancestry) to another
    #    scope's content. Refusals are the SAME flat 404 as a missing or foreign
    #    row: a probe must not be able to tell the checks apart.
    if not isinstance(document, dict):
        raise LinkError("skill-not-found", "no such skill")
    remote_id = document.get("id")
    remote_visibility = document.get("visibility")
    remote_tenant = document.get("tenant_id")
    if not (isinstance(remote_id, str) and remote_id == hub_id):
        raise LinkError("skill-not-found", "no such skill")
    if remote_visibility != visibility:
        raise LinkError("skill-not-found", "no such skill")
    if visibility == "org":
        if not (isinstance(remote_tenant, str) and remote_tenant == tenant_id):
            raise LinkError("skill-not-found", "no such skill")
    elif remote_tenant not in (None, ""):
        raise LinkError("skill-not-found", "no such skill")

    adapter = SkillAdapter()
    try:
        canonical = dict(adapter.canonical_fields(document))
    except SkillValidationError as error:
        raise LinkError(
            "invalid-remote-manifest", f"the remote skill manifest is invalid: {error}"
        ) from None
    if alias is None:
        try:
            alias = validate_name(str(canonical.get("name") or ""))
        except SkillValidationError as error:
            raise LinkError("invalid-remote-manifest", str(error)) from None
    revision, _contract = _remote_meta(document)
    if not revision:
        # A link records the ancestry fact; without a revision it could never
        # prove what it names. Refuse now, write nothing.
        raise LinkError("unsupported-precondition", "the remote skill carries no revision")

    # 6. Deterministic identity: a retry after a crash resumes the SAME link.
    local_id = skill_link_local_id(
        source=source, visibility=visibility, tenant_id=tenant_id, hub_id=hub_id
    )
    identity = LinkIdentity("skill", local_id, source, visibility, tenant_id, hub_id)
    return _ResolvedRemoteSkill(source, alias, identity, canonical, revision, document, client)


#: The dot-prefixed sibling a bundle adoption moves the operator's folder to
#: while the hub tree is installed (``install_skill``): ``.adopt-<alias>-<hex>``.
_ADOPT_ASIDE_PREFIX = ".adopt-"


def recover_bundle_adoption_asides(config_dir: Path) -> list[str]:
    """Settle bundle adoptions a crash interrupted mid-move; returns the aliases touched.

    WHY. A bundle adoption moves the live folder to ``.adopt-<alias>-<hex>``
    (skill discovery skips dot entries), installs the hub tree, then deletes
    the aside. The org auto-enrol runs that on a daemon thread, which
    interpreter exit can stop between the move and either the restore or the
    delete (agent review R3), leaving the operator's skill invisible. Two
    states are possible and each has one safe answer:

    - ``<alias>`` is ABSENT: the install never committed, so the aside IS the
      operator's folder. Move it back.
    - ``<alias>`` is PRESENT and owned by a hub link: the install committed and
      the durable ``hub/backups/skill-adopt-*`` snapshot taken BEFORE the move
      is the restore point, exactly as on the success path. Drop the aside.

    Anything else (an unowned folder reappeared beside an aside) is left
    untouched for a person. CALLER HOLDS the hub update lease (``exclusive``),
    the same lease the move runs under, so a live adoption is never mistaken
    for a crashed one. Never raises.
    """

    root = Path(config_dir) / "skills"
    touched: list[str] = []
    try:
        entries = sorted(root.iterdir()) if root.is_dir() else []
    except OSError:
        return touched
    for aside in entries:
        name = aside.name
        if not name.startswith(_ADOPT_ASIDE_PREFIX) or not aside.is_dir() or is_link(aside):
            continue
        alias, sep, suffix = name[len(_ADOPT_ASIDE_PREFIX) :].rpartition("-")
        if not sep or not alias or len(suffix) != 12:
            continue
        live = root / alias
        try:
            if not live.exists():
                os.replace(aside, live)
                touched.append(alias)
                logger.warning("restored skill %r from an interrupted hub adoption", alias)
            elif prov.alias_owner(config_dir, "skill", alias) is not None:
                shutil.rmtree(aside, ignore_errors=True)
                touched.append(alias)
        except OSError:
            logger.warning("could not settle interrupted adoption %s", aside, exc_info=True)
    return touched


def install_skill(
    ctx: HubSyncContext,
    *,
    hub_source: str,
    hub_id: str,
    visibility: Visibility,
    tenant_id: str | None,
    alias: str | None,
    subscribe: bool | None = None,
    auto_push: bool | None = None,
    confirm_public_egress: bool = False,
    confirm_publisher_id: str | None = None,
    confirm_bundle_hash: str | None = None,
    confirm: bool = False,
    dry_run: bool = False,
    form: str | None = None,
    reinstall: bool = False,
    adoption_receipt: str | None = None,
    adoption_strategy: Literal["merge", "keep-local", "take-hub"] = "merge",
    allow_llm: bool = True,
    expected_remote_revision: str | None = None,
    expected_adoption_tree: str | None = None,
) -> dict[str, Any]:
    """Install ONE remote skill as a new local link (UI ``hub.skillPull``).

    This is the desktop plane's entry into the SAME engine the linked checks and
    applies use: the fetch goes through the check lane's own seam, the write
    through ``ManagedSkillStorage``'s journaled transaction, and the row the
    response carries is the ordinary ``links_snapshot`` inventory row.

    Identities are MINTED DETERMINISTICALLY from the remote identity tuple
    (kind, normalized source, visibility, tenant, hub id): the local id -- and
    so the link id -- is stable across retries, which is what makes a crashed
    install resume as the SAME link instead of minting a second one beside its
    own journal. The alias stays display-only (the architecture rule); one
    remote skill is one local link in this milestone, so a second alias for a
    linked skill is refused rather than silently duplicated.

    The answered row is validated against the REQUESTED identity before its
    manifest is trusted (R1): a row from another scope or identity refuses
    with the same nondisclosing 404 as a missing one. The initial policy is
    committed WITH the content transaction: an explicit ``subscribe`` rides
    the baseline's materialization hint, and only an ``auto_push: true``
    request -- eligible exactly like the link-policy PATCH, through the ONE
    ``policies`` writer with SERVICE-computed attestations -- is staged
    beforehand and reverted on a failed install while its revision is still
    ours. Every local-state step runs under the cross-process update lease
    (Q3), and a crashed attempt is recovered before fresh-vs-completed is
    decided, so its retry resumes the SAME link (Q4).

    A BUNDLE row takes the same identity path and the same lease, but its
    content is an archive: ``bundle.hash`` is verified before parsing and the
    whole tree is committed by ``ManagedBundleStorage``. A public first install
    additionally needs the explicit, byte-bound publisher confirmation design
    §6.2 requires (``confirm_publisher_id`` + ``confirm_bundle_hash``, or
    ``confirm`` after the facts were shown); a link that already exists keeps
    its consent. ``dry_run`` returns the bundle summary and the named publisher
    without downloading or writing anything.
    """

    from local_operator.config import read_config_values
    from local_operator.hub_sync import policies as pol
    from local_operator.hub_sync.skill_document import (
        SkillDocument,
        SkillValidationError,
    )
    from local_operator.hub_sync.skill_storage import ManagedSkillStorage
    from local_operator.hub_sync.transactions import TransactionError

    resolved = _resolve_remote_skill(
        ctx,
        hub_source=hub_source,
        hub_id=hub_id,
        visibility=visibility,
        tenant_id=tenant_id,
        alias=alias,
    )
    alias = resolved.alias
    identity = resolved.identity
    canonical = resolved.canonical
    revision = resolved.revision
    if expected_remote_revision is not None and expected_remote_revision != revision:
        raise ValueError("skill revision changed after planning; retry with a fresh plan")
    local_id = identity.local_id
    bundle = resolved.bundle
    if expected_adoption_tree is not None and (
        visibility != "org"
        or adoption_strategy != "keep-local"
        or not expected_remote_revision
        or bundle is None
        or bundle.fingerprint != expected_adoption_tree
    ):
        raise ValueError("bundle identity changed after listing; retry with a fresh plan")
    if form is not None:
        # A caller that NAMES the carrier is asserting what it is installing; a
        # mismatch is refused rather than silently installing the other form.
        remote_form = "bundle" if bundle is not None else "document"
        if form != remote_form:
            raise LinkError(
                "bundle-form-changed",
                f"the hub row is a {remote_form}, not a {form}",
            )

    storage = ManagedSkillStorage(ctx.config_dir)
    # 7. Every local-state step -- recovery, the linked scan, policy staging and
    #    the content transaction -- runs under the SAME cross-process update
    #    lease the apply path takes (Q3): a runner tick or another process
    #    mid-update must not interleave with an install. The wait is ZERO: this
    #    is an interactive surface, the refusal is the 409 whose hint names the
    #    wait, and a 30-second poll here would just hold the desktop request.
    with exclusive(ctx, wait_s=0.0):
        ctx.require_admission()  # The remote detail was resolved before the lease.
        # 7a. Settle a crashed earlier attempt BEFORE deciding fresh-vs-completed
        #     (Q4): recovery finalizes its journal, so a content-committed crash
        #     becomes a visible completed baseline and the retry below returns
        #     its idempotent result instead of colliding with its own content
        #     (the unconditional expected_fingerprint=None used to compare
        #     against the just-recovered bytes and refuse local-concurrent-edit).
        try:
            storage.recover(local_id=local_id)
        except TransactionError as error:
            raise LinkError(
                getattr(error, "code", "") or "local-concurrent-edit", str(error)
            ) from None
        # A bundle adoption a crash stopped mid-move is settled under this same
        # lease before the alias is inspected (see the helper).
        recover_bundle_adoption_asides(ctx.config_dir)

        # 7b. Already-linked / replay arm BEFORE any write: a deterministic id
        #     that already exists is THIS install's own earlier attempt (or a
        #     completed one -- including one just finalized by the recovery
        #     above), never a second copy. EXCEPTION: a link whose content is
        #     explicitly ABSENT (subscribe-without-pull, or an unpulled copy) is
        #     not a completed install -- an explicit pull IS the install it was
        #     waiting for, so it falls through to the content transaction below
        #     and carries the existing identity, scope and policy into it.
        #
        #     Refreshed FIRST: 7a's recovery (and any earlier attempt that
        #     committed content before dying) materializes its policy through the
        #     storage's own manager, so a replay that projected from the stale
        #     one would answer the creation default and an unreproducible
        #     revision -- the reported defect reached through the replay path
        #     (review round 1, B1/M1). A retry therefore converges to the policy
        #     the crashed attempt persisted.
        _refresh_config(ctx)
        resuming_absent: prov.BaselineRecord | None = None
        for record in prov.iter_baselines(ctx.config_dir):
            if record.kind != "skill" or record.local_id != local_id:
                continue
            if record.identity is None or record.identity != identity:
                raise LinkError("origin-conflict", "a local skill already owns this identity")
            if (record.local_alias or record.local_id) != alias:
                raise LinkError(
                    "origin-conflict",
                    f"this skill is already linked as {record.local_alias!r}; one remote skill is "
                    "one local link here -- remove that link first",
                )
            if record.content_state == "absent" or reinstall:
                # ``reinstall`` is the ONE explicit accepting action for a
                # changed publisher: it skips the unchanged replay, re-fetches,
                # re-confirms (public) and re-pins. Every other request keeps
                # the replay's idempotent answer.
                resuming_absent = record
                break
            snapshot = links_snapshot(ctx)
            row = next(
                (link for link in snapshot["links"] if link["link_id"] == identity.link_id), None
            )
            if row is None:
                raise LinkError("origin-conflict", "the linked snapshot has no row for this skill")
            report = ItemMergeReport("skill", local_id, alias, hub_id, "unchanged")
            payload = report.to_json()
            payload.update(
                {
                    "link_id": identity.link_id,
                    "direction": "pull",
                    "operation_id": None,
                    "remote_revision": record.remote_revision,
                    "model_used": None,
                }
            )
            return {"reports": [payload], "link": row, "links": snapshot}

        # Adoption is an explicit initial-link transition, not an exception in
        # the ordinary storage ownership gate. BOTH preview and apply validate
        # durable ownership before reading text or claiming that installation is
        # possible; the old early dry-run returned a misleading would-install.
        owner = prov.alias_owner(ctx.config_dir, "skill", alias)
        if owner is not None and owner != local_id:
            raise LinkError(
                "origin-conflict", "managed alias belongs to another local skill origin"
            )
        destination = storage.path(alias)
        # A bundle is a hash-bound archive; there is no per-file merge.
        # Snapshot an unowned folder as for document adoption. A matching
        # private tree can be linked in place after verification, but only an
        # explicit take-hub can move it aside and install different bytes.
        # An owned alias is a reinstall/resume and keeps its own path.
        bundle_adoption: dict[str, Any] | None = None
        if bundle is not None and owner is None and destination.exists():
            if dry_run:
                return {
                    "reports": [
                        {
                            "kind": "skill",
                            "local_id": local_id,
                            "name": alias,
                            "hub_id": hub_id,
                            "outcome": "needs-review",
                            "applied": False,
                        }
                    ],
                    "bundle": _bundle_summary(bundle),
                    "publisher": _bundle_publisher(resolved.document),
                    "bundle_adoption": {"strategies": ["take-hub"]},
                    "confirmation_required": True,
                    "form": "bundle",
                    "link": None,
                    "links": links_snapshot(ctx),
                    "dry_run": True,
                }
            if (adoption_strategy != "take-hub" and expected_adoption_tree is None) or not confirm:
                raise LinkError(
                    "alias-occupied",
                    f"a skill named {alias!r} already exists on this machine outside the hub; "
                    "a bundle skill can only be adopted hub-wins (take-hub, with confirmation), "
                    "which backs your copy up first",
                )
            from local_operator.hub_sync.skill_adoption import (
                AdoptionError,
                durable_snapshot,
                read_tree,
            )

            try:
                occupying = Path(ctx.config_dir).resolve() / "skills" / alias
                snapshot = durable_snapshot(ctx.config_dir, alias, read_tree(occupying))
            except AdoptionError as error:
                raise LinkError(error.code, str(error)) from None
            bundle_adoption = {"snapshot": snapshot, "occupying": occupying}
        if bundle is None and destination.exists():
            from local_operator.hub_sync.skill_adoption_service import adopt_skill

            return adopt_skill(
                ctx,
                resolved,
                dry_run=dry_run,
                confirm=confirm,
                receipt=adoption_receipt,
                strategy=adoption_strategy,
                allow_llm=allow_llm,
                subscribe=subscribe,
                auto_push=auto_push,
            )

        # 7b-bundle. The bundle preflight runs BEFORE any policy staging or
        #     download: a public first install must name the publisher and the
        #     archive hash (the prompt already showed them), and the alias is
        #     the published name because a rename would rewrite SKILL.md and
        #     break tree-hash equality (§6.2). A dry run answers the facts and
        #     stops here -- nothing is fetched, staged or written.
        if dry_run and bundle is None:
            # The document form has no bundle facts to report; a dry run is
            # still a write-free preview of the link this pull would create.
            return {
                "reports": [
                    {
                        "kind": "skill",
                        "local_id": local_id,
                        "name": alias,
                        "hub_id": hub_id,
                        "outcome": "would-install",
                        "applied": False,
                    }
                ],
                "form": "document",
                "link": None,
                "links": links_snapshot(ctx),
                "dry_run": True,
            }
        if reinstall and bundle is None:
            raise LinkError(
                "reinstall-unsupported",
                "--reinstall applies to bundle links: a document has no archive to "
                "reinstall from",
            )
        publisher: dict[str, str] | None = None
        pinned: dict[str, str] | None = None
        if bundle is not None:
            if alias != bundle.name:
                raise LinkError(
                    "bundle-alias-rename-unsupported",
                    "a bundle is installed under its published name; "
                    f"the hub row is {bundle.name!r}",
                )
            if dry_run:
                # A dry run IS the prompt: it reports the facts the confirmation
                # would name, and requires no confirmation of its own.
                return {
                    "reports": [
                        {
                            "kind": "skill",
                            "local_id": local_id,
                            "name": alias,
                            "hub_id": hub_id,
                            "outcome": "would-install",
                            "applied": False,
                        }
                    ],
                    "bundle": _bundle_summary(bundle),
                    "publisher": _bundle_publisher(resolved.document),
                    "link": None,
                    "links": links_snapshot(ctx),
                    "dry_run": True,
                }
            if visibility == "public":
                # EVERY public install that writes content confirms, including a
                # link minted by subscribe/unpull: that link's consent covers
                # UPDATES of an installed copy, never the first installation of
                # bytes. Only the completed-replay arm above may skip.
                publisher = _confirm_bundle_publisher(
                    resolved.document,
                    bundle,
                    confirm=confirm,
                    confirm_publisher_id=confirm_publisher_id,
                    confirm_bundle_hash=confirm_bundle_hash,
                )
                # The confirmed fact becomes DURABLE here: a later update compares
                # the hub's publisher against this pin (design §6.2).
                pinned = {
                    "publisher_id": publisher["id"],
                    "publisher_name": publisher.get("name", ""),
                    "archive_hash": bundle.bundle.hash,
                }
            else:
                publisher = _bundle_publisher(resolved.document)

        # 7c. The initial policy, committed WITH the content transaction
        #     (R2/Q1). A fresh link's creation default already is subscribe=true/
        #     auto_push=false, and an explicit ``subscribe`` rides the baseline's
        #     materialization hint so the transaction writes it atomically -- a
        #     refused install therefore leaves NO policy behind, and a retry at
        #     a free alias gets the default, never the dead request's value.
        #     Only ``auto_push: true`` is staged BEFORE the transaction: the
        #     public-consent carve-out is the one writer that can mint a first
        #     public grant, and the storage CASes the staged revision through
        #     its commit; if the transaction then refuses, the staged entry is
        #     reverted below -- but only while its revision is still ours (a
        #     newer writer's value is never rolled back).
        #
        #     THE FULL LOCAL PROPOSAL IS VALIDATED FIRST (R2/Q1b): rendering the
        #     alias can itself refuse -- e.g. the rename pushes SKILL.md past the
        #     200 KiB bound -- and nothing may be staged until every local
        #     refusal has had its chance. Everything that can fail locally runs
        #     before the staging below; the only operations after it are the
        #     content transaction (whose refusal paths revert the staged entry)
        #     and the success response.
        local_write: SkillDocument | None = None
        if bundle is None:
            try:
                local_write = SkillDocument.from_json(canonical).with_name(alias)
            except SkillValidationError as error:
                raise LinkError("skill-validation", str(error)) from None
        if bundle is not None:
            local_fingerprint = bundle.fingerprint
        else:
            assert local_write is not None
            local_fingerprint = local_write.fingerprint
        baseline = prov.make_record("skill", local_id, hub_id, tenant_id, canonical, "pull")
        if resuming_absent is not None:
            # The prior link's identity/scope/policy/alias must survive an
            # install that was explicitly requested on top of it; only the
            # content facts this pull actually establishes move. The migration
            # hint is left untouched because that link's policy already exists.
            baseline = replace(
                resuming_absent,
                fields=dict(canonical),
                fingerprint=prov.fingerprint_fields("skill", canonical),
                recorded_by="pull",
                content_state="present",
                remote_revision=revision,
                lineage="clean",
                bundle_confirmation=pinned,
                # The prior receipt's accepted fields describe the PREVIOUS
                # ancestry; keeping it makes the next push refuse
                # ``bundle-conflict`` against a baseline it no longer matches
                # (round-3 r3-m5). ``write_baseline`` deliberately preserves a
                # current receipt, so it is REFRESHED instead: after a
                # reinstall the hub row and the installed tree are the same
                # bytes, which is exactly the agreement a receipt records.
                outbound=(
                    _refreshed_receipt(resuming_absent.outbound, canonical, revision)
                    if reinstall
                    else resuming_absent.outbound
                ),
            )
        else:
            baseline = replace(baseline, legacy_subscribe_hint=subscribe)
        baseline = replace(
            baseline,
            identity=identity,
            local_alias=alias,
            remote_revision=revision,
            lineage="clean",
            content_state="present",
            bundle_confirmation=pinned,
        )

        ctx.require_admission()
        values = read_config_values(ctx.config_dir)
        if values is None and (ctx.config_dir / "config.yml").exists():
            raise LinkError("invalid-link-policy", "configuration is unreadable")
        current = pol.read_policy(values or {}, identity)
        staged_revision: str | None = None
        if auto_push:
            # THE ATTESTATION DESCRIBES THE ROW THIS INSTALL WILL WRITE: the
            # very facts the storage transaction commits (identity, alias,
            # remote revision, clean pull lineage). Any earlier gate in
            # ``_eligibility`` -- capability, revision, known baseline, lineage,
            # egress grant, receipt -- still refuses with its own named code;
            # nothing here can fabricate a grant or a receipt to make auto-push
            # pass.
            intended = prov.make_record("skill", local_id, hub_id, tenant_id, canonical, "pull")
            intended = replace(
                intended,
                identity=identity,
                local_alias=alias,
                remote_revision=revision,
                lineage="clean",
            )
            eligibility = _eligibility(
                ctx, identity, current.policy, values or {}, intended, ctx.store().load()
            )
            current = pol.update_policy(
                ctx.config_manager,
                identity,
                expected_revision=current.revision,
                subscribe=subscribe,
                auto_push=True,
                confirm_public_egress=confirm_public_egress,
                can_enable_auto_push=bool(eligibility["can_auto_push"]),
                ineligible_reason=str(eligibility["reason"]),
            )
            staged_revision = current.revision
        elif resuming_absent is None and (
            pol.stored_link_policy(values or {}, identity.link_id) is not None
        ):
            # No baseline exists (the scan above would have returned), yet an
            # EXPLICIT entry does: a failed or crashed earlier attempt staged
            # it. This request's values are authoritative for the uninstalled
            # link, so the orphan is cleared through the same CAS-guarded
            # removal -- and the transaction's materialization then writes the
            # request's subscribe (or the creation default) fresh.
            pol.revert_policy_if_unchanged(
                ctx.config_manager, identity, expected_revision=current.revision
            )
            values = read_config_values(ctx.config_dir)
            current = pol.read_policy(values or {}, identity)

        # 7e. The content transaction: the alias-rendered bytes and the
        #     canonical remote baseline (carrying the subscribe hint) validated
        #     above, with the policy revision CASed through commit. The storage
        #     finalizes baseline + materialized policy in the SAME transaction,
        #     so "baseline moved, bytes did not" stays impossible.

        def _settle_staged_after_failure() -> None:
            # ONE uniform cleanup for EVERY non-success exit between staging and
            # the committed transaction (Q1c) -- a storage refusal, an
            # OSError(ENOSPC) from the staging writes, an unexpected crash, an
            # operator interrupt -- so no exception TYPE has to be enumerated
            # for the staged policy/grant to be cleaned up. Best-effort by
            # design: the original failure is the response, and the removal
            # refuses to touch a NEWER revision (CAS); a cleanup that cannot
            # run leaves an orphan the next attempt's orphan handling clears.
            #
            # LANDED-NESS NEEDS POSITIVE OWNERSHIP (Q1d). Content equality
            # alone misreads a pre-existing unknown authored folder that
            # happens to be byte-identical to the attempted manifest as "our
            # transaction landed" (that refusal leaves no journal at all), so
            # only an unfinished journal record OF THIS ATTEMPT -- tied by
            # local id, alias, the staged policy revision and the rendered
            # document fingerprint -- may keep the staged grant:
            #
            #   no own journal      -> nothing of ours ran; revert (the CAS
            #                          guard leaves newer writers alone).
            #   own journal, destination != rendered
            #                       -> the rename boundary was never crossed
            #                          (staging fault); recovery restores or
            #                          aborts; revert.
            #   own journal, destination == rendered
            #                       -> OUR rename put it there (the journal
            #                          stays 'prepared' through the rename
            #                          sequence, so the phase is deliberately
            #                          NOT the test); recovery finalizes and
            #                          the grant MUST survive, else the
            #                          recovered install would silently lose
            #                          it.
            #   baseline already present -> the install committed; keep.
            #
            # blocked/aborted records are attempts the storage already
            # declared dead and never count as ownership. The full state
            # table lives with the PR remediation receipt.
            if staged_revision is None:
                return
            if prov.read_baseline(ctx.config_dir, "skill", local_id) is not None:
                return
            owned = False
            for record in storage.journal.pending(kind="skill", local_id=local_id):
                if record.phase in ("blocked", "aborted"):
                    continue
                payload = record.payload
                if (
                    payload.get("local_alias") == alias
                    and payload.get("policy_revision") == staged_revision
                    and record.after_fingerprint == local_fingerprint
                ):
                    owned = True
                    break
            if owned:
                try:
                    landed = storage._fingerprint_path(storage.path(alias)) == local_fingerprint
                except Exception:  # noqa: BLE001 - an unreadable destination is not a landing
                    landed = False
                if landed:
                    return
            try:
                pol.revert_policy_if_unchanged(
                    ctx.config_manager, identity, expected_revision=staged_revision
                )
            except Exception:  # noqa: BLE001 - never mask the original failure
                pass

        installed = False
        try:
            if bundle is not None:
                # The archive is downloaded and hash-bound HERE, after every
                # local refusal had its chance; the storage re-hashes it under
                # its own lock and stages the decoded tree.
                from local_operator.hub_sync.skill_bundle import tree_hash_of
                from local_operator.hub_sync.skill_bundle_storage import (
                    ManagedBundleStorage,
                )

                # A reinstall replaces content the operator explicitly asked to
                # replace; its precondition is the tree on disk NOW (read under
                # the storage's own lock a moment later), never None -- which
                # only a genuinely absent destination can satisfy.
                #
                # THE LOCAL TREE IS VALIDATED BEFORE THE DOWNLOAD (round-3
                # r3-m1): an unsafe local copy (exec bit, symlink, empty file) is
                # the operator's to fix, so it must not fetch 25 MB first and
                # must not be described as a bad ARCHIVE.
                install_before = expected_adoption_tree
                if reinstall:
                    destination = ManagedBundleStorage(ctx.config_dir).path(alias)
                    if destination.is_dir():
                        from local_operator.hub_sync.skill_document import (
                            SkillValidationError,
                        )

                        try:
                            install_before = tree_hash_of(destination)
                        except SkillValidationError as error:
                            raise LinkError(
                                "reinstall-local-invalid",
                                "the local copy cannot be re-read safely "
                                f"({error}); fix or remove {destination}, or unpull the "
                                "link, then reinstall",
                            ) from None
                archive = _download_bundle_archive(
                    ctx,
                    resolved.client,
                    hub_id,
                    bundle,
                    bearer=resolved.identity.visibility == "org",
                )
                # Explicit take-hub: the snapshot above is the durable backup;
                # the live folder is moved to a dot-prefixed sibling (skill
                # discovery skips dot entries) so the install sees a free alias,
                # and moved BACK if the transaction refuses -- a failed adopt
                # must leave the operator's folder exactly where it was.
                aside: Path | None = None
                occupying_path: Path | None = None
                try:
                    ctx.require_admission()
                    if bundle_adoption is not None and expected_adoption_tree is None:
                        occupying_path = Path(bundle_adoption["occupying"])
                        aside = occupying_path.with_name(
                            f"{_ADOPT_ASIDE_PREFIX}{alias}-{secrets.token_hex(6)}"
                        )
                        os.replace(occupying_path, aside)
                    transaction = ManagedBundleStorage(ctx.config_dir).apply(
                        identity,
                        alias,
                        archive,
                        bundle,
                        baseline,
                        expected_fingerprint=install_before,
                        expected_policy_revision=current.revision,
                        automatic=False,
                        basis=(
                            "adopt-identical"
                            if expected_adoption_tree is not None
                            else "reinstall" if reinstall else "initial-install"
                        ),
                        commit_admit=ctx.policy_commit_admit,
                    )
                except BaseException:
                    if (
                        aside is not None
                        and occupying_path is not None
                        and not occupying_path.exists()
                    ):
                        os.replace(aside, occupying_path)
                        aside = None
                    raise
                finally:
                    _discard_bundle_download(archive)
                if aside is not None:
                    # The backup lives in hub/backups; the moved-aside live
                    # copy is redundant once the hub's tree is committed.
                    shutil.rmtree(aside, ignore_errors=True)
            else:
                assert local_write is not None
                ctx.require_admission()
                transaction = storage.apply(
                    identity,
                    alias,
                    local_write,
                    baseline,
                    expected_fingerprint=None,
                    expected_policy_revision=current.revision,
                    automatic=False,
                    basis="initial-install",
                    commit_admit=ctx.policy_commit_admit,
                )
            installed = True
        except LinkError:
            # The refusal itself is the response; the guard below decides
            # whether the staged entry survives (committed content) or is
            # cleared.
            raise
        except (TransactionError, SkillValidationError) as error:
            # The storage's own validation refusals (an occupied alias, a name
            # that does not match its recorded alias) carry their code;
            # normalize them to the ONE refusal type the route maps.
            raise LinkError(
                getattr(error, "code", "") or "local-concurrent-edit", str(error)
            ) from None
        finally:
            # THE POST-STAGE FAILURE GUARD (Q1c): every exit that did not
            # return a committed transaction passes through one cleanup -- no
            # per-type catch can miss a future storage fault.
            if not installed:
                _settle_staged_after_failure()

        # 7f. REFRESH THE PROCESS'S CONFIG VIEW BEFORE PROJECTING THE ROW (the
        #     stale-policy defect). The committed transaction materializes the
        #     initial policy in ``ManagedSkillStorage._finalize`` through a
        #     SHORT-LIVED ``ConfigManager`` it builds for itself, so the manager
        #     this request holds -- the ONE ``app.state`` hands to every route,
        #     and therefore the one ``GET /hub/links`` and the next policy PATCH
        #     read -- still holds the pre-write snapshot. Without this reload a
        #     pull that chose Download (``subscribe: false``) answered
        #     ``subscribe: true`` in its OWN row and in the inventory until the
        #     process restarted, while config.yml already said false (the
        #     creation default is also true, so only an OFF pull could expose
        #     it). A policy revision is a CONTENT digest, so the same staleness
        #     also served a revision over subscribe=true that no writer could
        #     ever match: the operator's first edit 409'd
        #     ``policy-revision-changed`` on a link nothing had touched.
        #
        #     Reloaded HERE, at the one install path that commits a policy this
        #     way, rather than inside ``links_snapshot``: the inventory is a pure
        #     read of whatever manager it is given and other callers
        #     (``subscribe_skill``, the policy PATCH) write through that SAME
        #     manager, so a reload in the reader would re-read the file on every
        #     inventory call to cover one writer. ``installed`` is only true on a
        #     committed transaction, so a refused install leaves the manager
        #     alone (its staged grant was already reverted through it above),
        #     and a failed refresh can never fail the answered pull.
        _refresh_config(ctx)

        # 8. The response the desktop contract expects: the directional report
        #    the UI reads (applied + link_id + direction) and the ordinary
        #    inventory rows -- the same builders every other surface consumes.
        snapshot = links_snapshot(ctx)
        row = next(
            (link for link in snapshot["links"] if link["link_id"] == identity.link_id), None
        )
        if row is None:
            raise LinkError("origin-conflict", "the install did not materialize a link row")
        report = ItemMergeReport("skill", local_id, alias, hub_id, "merged", applied=True)
        payload = report.to_json()
        payload.update(
            {
                "link_id": identity.link_id,
                "direction": "pull",
                "operation_id": transaction.operation_id,
                "remote_revision": revision,
                "model_used": None,
            }
        )
        if bundle is not None:
            payload["bundle"] = _bundle_summary(bundle)["bundle"]
            payload["publisher"] = publisher
        response: dict[str, Any] = {"reports": [payload], "link": row, "links": snapshot}
        if bundle_adoption is not None:
            # The restore point, named in the answer like a document adoption's.
            response["snapshot"] = bundle_adoption["snapshot"]
        return response


def subscribe_skill(
    ctx: HubSyncContext,
    *,
    hub_source: str,
    hub_id: str,
    visibility: Visibility,
    tenant_id: str | None,
    alias: str,
) -> dict[str, Any]:
    """Link one remote skill WITHOUT installing a local copy (``hub.skillSubscribe``).

    The link and its content are independent facts. Subscribing records the
    origin, the alias reservation, the baseline and an explicit
    ``subscribe: true / auto_push: false`` policy with ``content_state: absent``,
    so the updates surface can report the remote and a later explicit pull can
    install it -- while nothing is written into the managed skills root. This is
    the same identity a pull would mint (the shared ``_resolve_remote_skill``
    chain, including its nondisclosing refusals), so a repeat request resolves
    to the SAME link and is replayed rather than duplicated.

    An existing link is left exactly as it is: a subscribe is not a policy edit,
    and it must never silently turn off an auto_push the operator enabled.
    """

    from local_operator.config import read_config_values
    from local_operator.hub_sync import policies as pol

    _resolved = _resolve_remote_skill(
        ctx,
        hub_source=hub_source,
        hub_id=hub_id,
        visibility=visibility,
        tenant_id=tenant_id,
        alias=alias,
    )
    identity = _resolved.identity
    canonical = _resolved.canonical
    revision = _resolved.revision
    alias = _resolved.alias
    local_id = identity.local_id

    # Same lease the install/apply paths take: creating the baseline is local
    # state a concurrent tick or install must not interleave with.
    with exclusive(ctx, wait_s=0.0):
        # Subscription reserves a durable alias too. Another origin remains a
        # conflict even when its directory is absent or between crash renames.
        owner = prov.alias_owner(ctx.config_dir, "skill", alias)
        if owner is not None and owner != local_id:
            raise LinkError(
                "origin-conflict", "managed alias belongs to another local skill origin"
            )
        existing: prov.BaselineRecord | None = None
        for record in prov.iter_baselines(ctx.config_dir):
            if record.kind != "skill" or record.local_id != local_id:
                continue
            if record.identity is None or record.identity != identity:
                raise LinkError("origin-conflict", "a local skill already owns this identity")
            if (record.local_alias or record.local_id) != alias:
                raise LinkError(
                    "origin-conflict",
                    f"this skill is already linked as {record.local_alias!r}; one remote skill is "
                    "one local link here -- remove that link first",
                )
            existing = record
            break

        if existing is None or existing.content_state == "absent":
            from local_operator.hub_sync.skill_adoption_service import _refusal
            from local_operator.hub_sync.skill_storage import ManagedSkillStorage

            if ManagedSkillStorage(ctx.config_dir).path(alias).exists():
                # An authored copy is not ABSENT. Minting an absent baseline
                # here falsely reports subscription success while every runner
                # pull later CAS-refuses that same folder. Offer the exact same
                # reviewed adoption as Download, retaining Subscribe intent;
                # refuse before any baseline, policy or content mutation.
                raise _refusal("alias-occupied", "review the occupying local skill first")

        if existing is None:
            record = replace(
                prov.make_record("skill", local_id, hub_id, tenant_id, canonical, "subscribe"),
                identity=identity,
                local_alias=alias,
                remote_revision=revision,
                # NOT "clean": nothing from this origin has landed locally. The
                # baseline names what the hub served at subscribe time; the
                # lineage becomes clean only when an install integrates it, and
                # the absent state keeps the link ineligible for pushes until
                # then (``_eligibility`` refuses on content-absent).
                lineage="unknown",
                content_state="absent",
            )
            prov.write_baseline(ctx.config_dir, record)

        # The explicit subscription policy. An entry that already exists means
        # this request's link does too, and a replay never rewrites it; a link
        # with no entry (a hand-written baseline, or one whose policy was
        # removed) gets exactly the state this route promises.
        values = read_config_values(ctx.config_dir)
        if values is None and (ctx.config_dir / "config.yml").exists():
            raise LinkError("invalid-link-policy", "configuration is unreadable")
        if pol.stored_link_policy(values or {}, identity.link_id) is None:
            current = pol.read_policy(values or {}, identity)
            pol.update_policy(
                ctx.config_manager,
                identity,
                expected_revision=current.revision,
                subscribe=True,
                auto_push=False,
                can_enable_auto_push=False,
                ineligible_reason="content-absent",
            )

        snapshot = links_snapshot(ctx)
        row = next(
            (link for link in snapshot["links"] if link["link_id"] == identity.link_id), None
        )
        if row is None:
            raise LinkError("origin-conflict", "the subscription did not materialize a link row")
        return {"link": row, "links": snapshot}


def unpull_skill(ctx: HubSyncContext, *, link_id: str) -> dict[str, Any]:
    """Remove one skill link's managed copy, keeping baseline/policy/alias.

    Membership is the LINK; the bytes are one direction of it. Unpull is an
    explicit local action, so it is not a policy change and never unlinks: the
    baseline keeps owning the alias (no other origin can claim it), the policy
    keeps its subscribe/auto_push values, and the check later reports the remote
    as ``available`` for an explicit pull to install. Repeating it on an
    already-absent link is a success, not a "not found": the request's intent is
    already true.

    The content removal itself (atomic rename, intent marker, state write) lives
    in ``ManagedSkillStorage.unpull`` so its crash window is recoverable from
    durable evidence rather than inferred from a missing directory.
    """

    from local_operator.hub_sync.skill_storage import ManagedSkillStorage
    from local_operator.hub_sync.transactions import TransactionError

    with exclusive(ctx, wait_s=0.0):
        record = None
        for candidate in prov.iter_baselines(ctx.config_dir):
            if (
                candidate.kind == "skill"
                and candidate.identity is not None
                and candidate.identity.link_id == link_id
            ):
                record = candidate
                break
        if record is None:
            raise LinkError("skill-not-found", "no such skill link")
        try:
            ManagedSkillStorage(ctx.config_dir).unpull(record.local_id)
        except TransactionError as error:
            raise LinkError(
                getattr(error, "code", "") or "local-concurrent-edit", str(error)
            ) from None
        # THE BYTES ARE GONE, SO THE MARK GOES WITH THEM (round-1 Q3). An unpull
        # leaves no local copy to be "unpublished"; the next check re-derives the
        # row from the link (an absent copy reads ``available``), but until then
        # the status row would advertise local changes that no longer exist.
        _retire_local_only(ctx.config_dir, record.kind, record.local_id)
        snapshot = links_snapshot(ctx)
        row = next((link for link in snapshot["links"] if link["link_id"] == link_id), None)
        if row is None:
            raise LinkError("origin-conflict", "the unpull left no link row")
        return {"link": row, "links": snapshot}


# -- initial skill publication (the complete adapter's push half) -------------------------
#
# `POST /v1/desktop/hub/skills/publish` is the desktop plane's initial-publication
# arm. It is deliberately NOT a republish path: the hub contract this adapter
# advertises creates a NEW remote row (`publication: "create"`), and a second
# publication of an already-linked skill is refused locally with the alias owner
# rather than answered by an upstream `name_taken`.
#
# TWO receipts are involved and they are different facts:
#   * the PREVIEW receipt is local and review-only. A dry run projects the exact
#     bytes a confirm would send, binds them to the draft tuple + policy, and
#     persists that under `hub/publication-previews`. Nothing is published, no
#     paid call is made, and no link/baseline/policy is written;
#   * the LOCAL LINK receipt is the answer to "did this machine finish turning
#     the accepted publication into a real `links_snapshot` row". It is
#     `complete` only after the managed baseline + policy exist, and
#     `pending-reconciliation` when the hub accepted the row but local
#     bookkeeping did not finish. The remote outcome is persisted before any
#     local write, so a retry resumes the SAME link instead of republishing.
#
#: How many archive paths a publication preview shows before it summarizes the
#: remainder (D3): enough to recognize the skill, short enough to read.
_BUNDLE_PREVIEW_FILES = 10

# RETENTION: a draft receipt is confirmable for PUBLICATION_PREVIEW_TTL_S and
# expires with the review. Once the hub ACCEPTS, the receipt is the only record
# of the remote row (no baseline and no link exist yet), so it is retained
# indefinitely while reconciliation is pending -- through restarts and past the
# draft TTL. That is why it keeps the reviewed proposal bytes as well as the raw
# accepted result: re-materializing the link after a restart must not depend on
# the authored folder, which may have been edited, moved or removed. When the
# local link completes the receipt is deleted; a failed deletion leaves a
# `completed` marker that the next expired-receipt sweep prunes.
#
# A REFUSED publication leaves every piece of skill state untouched: the hub call
# happens before the managed transaction, and the only bytes this path writes on
# a dry run are the preview receipt itself.

#: How long a publication preview stays confirmable. The hub's own preview pins
#: expire after 15 minutes and this receipt fronts the same reviewed-draft act, so
#: it uses the same bound: a longer window would let a reviewed payload drift from
#: the bytes a later confirm sends.
PUBLICATION_PREVIEW_TTL_S = 900

_PREVIEW_TOKEN_RE = re.compile(r"^[A-Za-z0-9_-]{16,128}$")


def _publication_preview_dir(config_dir: Path, subdir: str = "publication-previews") -> Path:
    # ``subdir`` lets the republish (push) receipts reuse this ONE hardened store
    # (token shape check, symlink refusal, atomic 0700 write, expiry prune) in a
    # directory of their own instead of growing a second receipt implementation.
    return prov.hub_root(config_dir) / subdir


def _publication_preview_path(
    config_dir: Path, token: str, subdir: str = "publication-previews"
) -> Path:
    if not isinstance(token, str) or not _PREVIEW_TOKEN_RE.fullmatch(token):
        # A token is an opaque local file name; anything path-shaped is refused
        # before it can name a file outside the preview directory.
        raise LinkError("preview_mismatch", "the publication preview receipt is not valid")
    return _publication_preview_dir(config_dir, subdir) / f"{token}.json"


def _read_publication_preview(
    config_dir: Path, token: str, subdir: str = "publication-previews"
) -> dict[str, Any] | None:
    path = _publication_preview_path(config_dir, token, subdir)
    if is_link(path) or is_link(path.parent):
        raise LinkError("preview_mismatch", "the publication preview receipt is unsafe")
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return raw if isinstance(raw, dict) else None


def _write_publication_preview(
    config_dir: Path, record: Mapping[str, Any], subdir: str = "publication-previews"
) -> None:
    token = str(record.get("preview_receipt") or "")
    path = _publication_preview_path(config_dir, token, subdir)
    directory = path.parent
    if is_link(directory):
        raise LinkError("preview_mismatch", "the publication preview store is unsafe")
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=directory, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(dict(record), handle, ensure_ascii=False, indent=1, sort_keys=True)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise
    _prune_publication_previews(directory, keep=path)


def _prune_publication_previews(directory: Path, *, keep: Path) -> None:
    """Drop expired receipts; a preview is single-review state, not a history.

    A receipt that carries an ACCEPTED remote outcome but has not completed local
    reconciliation is never pruned: its hub id exists nowhere else (no baseline,
    no link), so deleting it would orphan the publication. The 15-minute bound is
    the reviewed DRAFT's lifetime, not the accepted row's. A COMPLETED receipt is
    prunable like any other: its link is durable, so the record is only a leftover
    of a failed unlink.
    """

    cutoff = datetime.now(timezone.utc)
    try:
        candidates = list(directory.glob("*.json"))
    except OSError:
        return
    for candidate in candidates:
        if candidate == keep:
            continue
        raw: Any = None
        try:
            raw = json.loads(candidate.read_text(encoding="utf-8"))
            expires = _parse_iso(str(raw.get("expires_at") or ""))
        except (OSError, ValueError):
            expires = None
        if (
            expires is not None
            and expires < cutoff
            and not (isinstance(raw, Mapping) and _receipt_awaits_reconciliation(raw))
        ):
            try:
                candidate.unlink()
            except OSError:
                pass


def _receipt_awaits_reconciliation(record: Mapping[str, Any]) -> bool:
    """Does this receipt hold a hub row whose local link has not landed yet?"""

    accepted = isinstance(record.get("outcome"), Mapping) or isinstance(
        record.get("remote_result"), Mapping
    )
    return accepted and not record.get("completed")


def _delete_publication_preview(
    config_dir: Path, token: str, subdir: str = "publication-previews"
) -> None:
    """Remove a reconciled receipt; best-effort, because the link is durable."""

    try:
        path = _publication_preview_path(config_dir, token, subdir)
    except LinkError:
        return
    if is_link(path) or is_link(path.parent):
        return
    try:
        path.unlink()
    except OSError:
        pass


def _parse_iso(value: str) -> datetime | None:
    if not value:
        return None
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    return parsed if parsed.tzinfo is not None else parsed.replace(tzinfo=timezone.utc)


def _resolve_authored_skill(config_dir: Path, name: str) -> Any:
    """The locally discovered skill a publication names, or a named refusal.

    The UI's source picker reads the SAME sessionless catalogue this resolves
    against (``GET /v1/desktop/skills`` with no folder: home roots), so a name the
    picker offered always resolves here and a hand-crafted name cannot reach an
    arbitrary path. Name collisions follow the catalogue's own rule (the earliest
    root wins).
    """

    from local_operator.skills import default_skill_roots, discover_skills

    skills, _warnings = discover_skills(default_skill_roots(Path.home()), config_dir=config_dir)
    match = next((skill for skill in skills if skill.name == name), None)
    if match is None:
        raise LinkError("skill-not-found", "no locally authored skill has that name")
    # A source that already owns a hub link is NOT authored content any more:
    # discovering it through the managed root would let a pulled private-org
    # skill be re-published publicly under a new alias (the baseline is what
    # proves the origin, and the destination-alias check cannot see a rename).
    # This is also why re-publishing a linked skill is refused rather than
    # answered upstream with `name_taken`: the adapter advertises CREATE only.
    if prov.alias_owner(config_dir, "skill", match.name) is not None:
        raise LinkError(
            "origin-conflict",
            "that skill is already linked to the hub; a new publication needs authored content",
        )
    return match


def _project_publication(
    config_dir: Path, *, source_skill: str, local_alias: str, form: str = "document"
) -> tuple[Any, Any, Any]:
    """Read + validate the authored source and render the exact publication draft.

    Returns ``(skill, source_document, draft_document)``. The DOCUMENT form reads
    the source with :meth:`SkillDocument.from_directory` -- the SAME bounded,
    all-file validation the pull path applies to a remote manifest -- and the
    draft is its local-alias rendering (name/description are stored twice, so
    ``with_name`` rewrites the frontmatter scalar too).

    The BUNDLE form is EXPLICIT (``form="bundle"``) and never a fallback: the
    draft is the archive's ``SkillBundleManifest``, built by the deterministic
    builder, and the alias must equal the published name because a rename would
    rewrite ``SKILL.md`` and break tree-hash equality (§6.2). ``from_directory``
    is deliberately NOT called on a bundle source -- it refuses every non-text
    byte, which is exactly what a bundle exists to carry.
    """

    from local_operator.hub_sync.adapters import SkillAdapter
    from local_operator.hub_sync.skill_document import (
        SkillDocument,
        SkillValidationError,
        validate_name,
    )

    skill = _resolve_authored_skill(config_dir, source_skill)
    if form == "bundle":
        from local_operator.hub_sync.skill_bundle import build_bundle

        try:
            alias = validate_name(local_alias)
            built = build_bundle(Path(skill.base_dir))
        except SkillValidationError as error:
            raise LinkError(getattr(error, "code", "") or "skill-validation", str(error)) from None
        manifest = built.manifest
        if manifest.name != alias:
            raise LinkError(
                "bundle-alias-rename-unsupported",
                "a bundle is published under its own name; "
                f"the source is {manifest.name!r} and the alias {alias!r}",
            )
        return skill, manifest, manifest
    if form != "document":
        raise LinkError("skill-validation", f"unknown skill publication form {form!r}")
    try:
        source_document = SkillDocument.from_directory(skill.base_dir)
        alias = validate_name(local_alias)
        draft = source_document.with_name(alias)
        SkillAdapter().validate(draft.to_json())
    except SkillValidationError as error:
        # The form rule is explicit (design §6.3): a source the document carrier
        # cannot represent names the alternative rather than silently routing
        # around the generalizer. Auto-fallback is refused on purpose.
        message = str(error)
        code = getattr(error, "code", "") or "skill-validation"
        # ONLY a file/bound refusal has an alternative carrier. A missing
        # SKILL.md, a symlink or a bad path stays a layout error: suggesting
        # --bundle there would send the operator down a wrong path.
        if (
            code == "skill-too-large" or "non-UTF-8" in message or "binary" in message
        ) and "--bundle" not in message:
            message = (
                f"{message} (a directory that needs relative binary or asset files, or "
                "exceeds the document bounds, is published with --bundle)"
            )
        raise LinkError(code, message) from None
    return skill, source_document, draft


def _proposal_fingerprint(fields: Mapping[str, Any]) -> str:
    payload = json.dumps(
        {"kind": "skill", "fields": dict(fields)},
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _publication_blocker(
    ctx: HubSyncContext, skill: Any, source_document: Any, alias: str
) -> str | None:
    """A LOCAL reason this draft can never confirm, or None.

    Checked in the preview so Confirm is disabled with a named reason instead of
    failing after the hub already created a row. Confirm re-checks the same facts
    under the update lease; this is not the authority, only the honest preview.
    """

    from local_operator.hub_sync.skill_storage import ManagedSkillStorage

    try:
        destination = ManagedSkillStorage(ctx.config_dir).path(alias)
    except LinkError:
        return "skill-validation"
    owner = prov.alias_owner(ctx.config_dir, "skill", alias)
    if owner is not None:
        # A LINK owns this name. That really is an origin conflict, and the
        # renderer's lineage sentence is the right one for it.
        return "origin-conflict"
    if destination.exists():
        try:
            same = destination.resolve() == Path(skill.base_dir).resolve()
        except OSError:
            same = False
        if not same:
            # SOMEONE ELSE'S copy (a personal skill, or a plain file) holds the
            # alias. That is a NAME COLLISION, not an origin conflict: it earns
            # its own reason so the renderer can say a local skill already uses
            # this name instead of the merge-lineage sentence it maps
            # ``origin-conflict`` to. The preview is the only surface that
            # reports this before the user commits, so the code must be honest
            # here rather than at the deeper confirm-time refusal.
            return "alias-occupied"
        # An authored folder may be adopted only when it IS the published name:
        # adoption never rewrites bytes, so a differing alias would leave the
        # managed folder named differently from its link. Kept as an origin
        # conflict: this is the source's own folder, not a taken name.
        if alias != source_document.name:
            return "origin-conflict"
    return None


def _publication_preview_reason(
    ctx: HubSyncContext,
    *,
    hub_source: str,
    visibility: Visibility,
    tenant_id: str | None,
    auto_push: bool,
    confirm_public_egress: bool,
    blocker: str | None,
    form: str = "document",
) -> str | None:
    if blocker is not None:
        return blocker
    if ctx.client_for_tenant(tenant_id or "") is None:
        return "no-credential"
    probe = LinkIdentity("skill", "preview", hub_source, visibility, tenant_id, "preview")
    doc = ctx.store().load()
    if form == "bundle" and not _capability_bundle(doc, probe):
        # A server without the bundle carrier cannot store the archive, so the
        # manifest would be published against no blob. Refused BEFORE any upload.
        return "bundle-unsupported-server"
    if auto_push:
        # The same capability attestation the policy PATCH and install paths
        # demand. It is a persisted fact about the DEPLOYED server, never a
        # boolean this request can supply.
        if not _capability_auto_push(doc, probe):
            return "unsupported-precondition"
        if visibility == "public" and not confirm_public_egress:
            # The egress grant is minted by the confirmed policy write; the
            # preview may not claim confirmability without the explicit consent.
            return "unsafe-publication"
    return None


def preview_skill_publication(
    ctx: HubSyncContext,
    *,
    source_skill: str,
    local_alias: str,
    visibility: Visibility,
    tenant_id: str | None,
    subscribe: bool,
    auto_push: bool,
    confirm_public_egress: bool,
    form: str = "document",
) -> dict[str, Any]:
    """Project a local skill into the exact initial-publication preview.

    No network, with ONE deliberate exception: a bundle publication whose source
    has no ``skill_bundles`` attestation yet (a fresh machine) observes the
    server's contract once, because otherwise the first bundle could never be
    published. A document preview never probes, and a failed probe leaves the
    refusal in place.

    ``form`` selects the carrier explicitly: ``document`` is the existing
    single-file manifest; ``bundle`` builds the deterministic archive manifest
    and reports its summary, file list and byte sizes so the confirm step can
    require TREE-HASH equality with exactly what was reviewed (design §2.2).
    """

    from local_operator.hub_sync.identity import approve_source
    from local_operator.providers.radient_credentials import configured_radient_base_url

    # Scope pairing first: a half pair must never reach a credential selector.
    if visibility == "public" and tenant_id is not None:
        raise LinkError("origin-conflict", "a public skill publication cannot name an organization")
    if visibility == "org" and not tenant_id:
        raise LinkError("origin-conflict", "an organization skill publication requires a tenant")

    source = approve_source(
        configured_radient_base_url(ctx.config_manager),
        (configured_radient_base_url(ctx.config_manager),),
    )
    skill, source_document, draft = _project_publication(
        ctx.config_dir, source_skill=source_skill, local_alias=local_alias, form=form
    )
    alias = draft.name
    fields = draft.to_json()
    blocker = _publication_blocker(ctx, skill, source_document, alias)
    if form == "bundle":
        # A FRESH MACHINE has never checked, so no contract was ever observed.
        # The preview is network-free except for this one observation; when the
        # store already attests the carrier, nothing is sent.
        probe = LinkIdentity("skill", "preview", source, visibility, tenant_id, "preview")
        if not _capability_bundle(ctx.store().load(), probe):
            observe_skill_capabilities(ctx, tenant_id=tenant_id, source=source)
    reason = _publication_preview_reason(
        ctx,
        hub_source=source,
        visibility=visibility,
        tenant_id=tenant_id,
        auto_push=auto_push,
        confirm_public_egress=confirm_public_egress,
        blocker=blocker,
        form=form,
    )
    warnings: list[str] = []
    if form == "document" and alias != source_document.name:
        warnings.append(
            f"This publication renames the skill from {source_document.name!r} to {alias!r}."
        )
    token = secrets.token_urlsafe(32)
    expires = datetime.now(timezone.utc) + timedelta(seconds=PUBLICATION_PREVIEW_TTL_S)
    preview: dict[str, Any] = {
        "preview_receipt": token,
        "kind": "skill",
        "direction": "push",
        "publication": "create",
        "source_skill": source_skill,
        "local_alias": alias,
        "hub_source": source,
        "visibility": visibility,
        "tenant_id": tenant_id,
        "local_fingerprint": source_document.fingerprint,
        "draft_fingerprint": draft.fingerprint,
        "proposal_fingerprint": _proposal_fingerprint(fields),
        "expires_at": expires.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "policy": {
            "subscribe": bool(subscribe),
            "auto_push": bool(auto_push),
            "confirm_public_egress": bool(confirm_public_egress),
        },
        "proposal": {"kind": "skill", "fields": fields},
        "warnings": warnings,
        "can_confirm": reason is None,
        "reason": reason,
    }
    if form == "bundle":
        # The reviewed facts. ``files`` is a SUMMARY of the archive's path
        # inventory (names only, never bytes) with the remainder counted, so a
        # 141-file skill does not paint an unusable wall of text (design D3).
        # ``publisher`` is the signed-in caller, which only the server's answer
        # can name, so the preview carries None instead of inventing one.
        inventory = _bundle_file_list(Path(skill.base_dir))
        hidden = _skipped_hidden_entries(Path(skill.base_dir))
        preview["form"] = "bundle"
        preview["bundle"] = {
            **_bundle_summary(draft)["bundle"],
            "files": inventory[:_BUNDLE_PREVIEW_FILES],
            "files_more": max(0, len(inventory) - _BUNDLE_PREVIEW_FILES),
            "skipped_hidden": hidden,
        }
        preview["publisher"] = None
        preview["notes"] = [
            "Bundle publication skips the generalizer; every text file is still "
            "reviewed and binary files are summarized.",
            "Bundles may not contain executables (any execute bit is refused), and "
            "installing a bundle never runs code.",
        ]
        if hidden:
            preview["notes"].append(
                f"{len(hidden)} hidden entr{'y' if len(hidden) == 1 else 'ies'} will be "
                "skipped: " + ", ".join(hidden) + " (bundles never include dot-paths)."
            )
        if visibility == "public":
            preview["notes"].append(
                "For a public publication, names, paths and hostnames inside files are "
                "published as-is."
            )
    else:
        preview["form"] = "document"
    record = dict(preview)
    # Private fields: never part of the wire contract, only the local receipt.
    record["source_dir"] = str(Path(skill.base_dir).resolve())
    record["form"] = form
    _write_publication_preview(ctx.config_dir, record)
    return preview


def _publication_from_result(
    result: Mapping[str, Any], proposal: Mapping[str, Any], alias: str
) -> dict[str, Any]:
    """The `publication` half of the UI contract, from the hub's accepted answer.

    ``accepted_document`` is normalised through the adapter's tolerant-envelope /
    strict-manifest reader: the hub echoes metadata beside the manifest, and the
    managed baseline's own finalizer parses its fields as a bare skill document,
    so an envelope stored verbatim would be refused at commit time.
    """

    from local_operator.hub_sync.adapters import SkillAdapter
    from local_operator.hub_sync.skill_document import SkillValidationError

    accepted = result.get("accepted_document")
    raw_accepted_id = str(accepted.get("id") or "").strip() if isinstance(accepted, Mapping) else ""
    if isinstance(accepted, Mapping):
        try:
            accepted_fields = dict(SkillAdapter().canonical_fields(accepted))
        except SkillValidationError as error:
            raise LinkError(
                "hub-upstream", f"the hub's accepted skill document is invalid: {error}"
            ) from None
    else:
        accepted_fields = dict(proposal)
    row = result.get("skill")
    skill_id = ""
    skill_name = alias
    if isinstance(row, Mapping):
        skill_id = str(row.get("id") or "").strip()
        skill_name = str(row.get("name") or "").strip() or skill_name
    if not skill_id:
        skill_id = raw_accepted_id
    if not skill_id:
        raise LinkError("hub-upstream", "the hub accepted the publication but named no skill id")
    revision = result.get("revision")
    content_revision = result.get("content_revision")
    return {
        "skill": {"id": skill_id, "name": skill_name},
        "accepted_document": accepted_fields,
        "revision": str(revision) if isinstance(revision, str) and revision else "",
        "content_revision": (
            content_revision
            if isinstance(content_revision, int) and not isinstance(content_revision, bool)
            else 0
        ),
        "operation_id": str(result.get("operation_id") or ""),
        "sync_contract": (
            dict(result.get("sync_contract") or {})
            if isinstance(result.get("sync_contract"), Mapping)
            else {}
        ),
    }


def _published_baseline(
    identity: LinkIdentity,
    *,
    alias: str,
    accepted: Mapping[str, Any],
    local_fields: Mapping[str, Any],
    revision: str,
    operation_id: str,
    subscribe: bool,
) -> Any:
    """The durable published baseline: the hub's accepted canonical document, not L.

    A publication is the strongest origin proof there is, so the record is
    `recorded_by="publish"` with clean lineage, and the outbound (A, P) receipt is
    seeded in the SAME write: auto-push has no other honest starting point, and a
    first publication is exactly the known-agreed act that proves one.
    """

    from local_operator.hub_sync.push import receipt_for

    record = prov.make_record(
        "skill", identity.local_id, identity.hub_id, identity.tenant_id, accepted, "publish"
    )
    record = replace(
        record,
        identity=identity,
        local_alias=alias,
        remote_revision=revision or None,
        lineage="clean",
        legacy_subscribe_hint=subscribe,
        outbound=receipt_for(
            "skill",
            accepted,
            local_fields,
            revision=revision or None,
            operation_id=operation_id or None,
        ),
    )
    return record


def _materialize_published_skill(
    ctx: HubSyncContext,
    *,
    identity: LinkIdentity,
    alias: str,
    draft: Any,
    baseline: Any,
    source_dir: str,
    subscribe: bool,
    auto_push: bool,
    confirm_public_egress: bool,
    form: str = "document",
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Turn an ACCEPTED publication into a real local link.

    Mirrors :func:`install_skill`'s local half under the same cross-process
    update lease: the alias-ownership check, the journaled managed transaction
    (or, when the authored folder already IS the destination, an in-place adopt
    that writes no bytes), and the policy materialization. The answered row is
    the ORDINARY ``links_snapshot`` row, never a synthesized projection.
    """

    from local_operator.config import read_config_values
    from local_operator.hub_sync import policies as pol
    from local_operator.hub_sync.skill_document import (
        SkillDocument,
        SkillValidationError,
    )
    from local_operator.hub_sync.skill_storage import ManagedSkillStorage
    from local_operator.hub_sync.transactions import TransactionError

    storage = ManagedSkillStorage(ctx.config_dir)
    destination = storage.path(alias)

    def authored_fingerprint(path: Path) -> str:
        """This form's content identity for a directory (document text hash / tree hash)."""

        if form == "bundle":
            from local_operator.hub_sync.skill_bundle import tree_hash_of

            return tree_hash_of(path)
        return SkillDocument.from_directory(path).fingerprint

    with exclusive(ctx, wait_s=0.0):
        values = read_config_values(ctx.config_dir)
        if values is None and (ctx.config_dir / "config.yml").exists():
            raise LinkError("invalid-link-policy", "configuration is unreadable")
        existing = prov.read_baseline(ctx.config_dir, "skill", identity.local_id)
        if existing is not None:
            if existing.identity != identity or existing.local_alias != alias:
                raise LinkError("origin-conflict", "a local skill already owns this identity")
            # REPLAY ARM: the remote outcome was persisted, but a crash may have
            # landed the baseline without the policy write (or the caller may be
            # repeating a completed confirm). Materialize is idempotent; only a
            # requested auto-push that is not ON yet needs the eligibility gate.
            current = pol.read_policy(values or {}, identity)
            if auto_push and not current.policy.auto_push:
                eligibility = _eligibility(
                    ctx, identity, current.policy, values or {}, baseline, ctx.store().load()
                )
                pol.update_policy(
                    ctx.config_manager,
                    identity,
                    expected_revision=current.revision,
                    subscribe=subscribe,
                    auto_push=True,
                    confirm_public_egress=confirm_public_egress,
                    can_enable_auto_push=bool(eligibility["can_auto_push"]),
                    ineligible_reason=str(eligibility["reason"]),
                )
            else:
                pol.materialize_policy(
                    ctx.config_manager, identity, legacy_subscribe_hint=subscribe
                )
            operation_id = f"link-{identity.local_id}"
        else:
            owner = prov.alias_owner(ctx.config_dir, "skill", alias)
            if owner not in (None, identity.local_id):
                raise LinkError(
                    "origin-conflict", "managed alias belongs to another local skill origin"
                )
            current = pol.read_policy(values or {}, identity)
            adopt = destination.exists()
            if adopt:
                # The authored source and the managed destination are one folder;
                # adoption writes no bytes, so the alias must already be the name
                # the draft carries. Confirm re-reads it under the lease: an edit
                # since the preview is a concurrent-edit refusal, not a silent
                # baseline over changed content.
                try:
                    same = destination.resolve() == Path(source_dir).resolve()
                except OSError:
                    same = False
                if not same:
                    # Publish's OWN pre-check, reached before the storage
                    # chokepoint: an unowned occupant holds the alias and it is
                    # not the authored source. The CODE is the same one the
                    # preview and the storage collisions use (``alias-occupied``)
                    # so a client keys on the category, never on the words; the
                    # sentence follows the occupant's actual kind, because a
                    # plain file is not a skill (code review F1).
                    if destination.is_dir():
                        raise LinkError(
                            "alias-occupied",
                            f"a skill named {alias!r} already exists on this machine outside "
                            "the hub; publish under a different name, or move the existing one",
                        )
                    raise LinkError(
                        "alias-occupied",
                        f"a file named {alias!r} is already in the skills folder; "
                        "move it somewhere else, then try again",
                    )
                if authored_fingerprint(destination) != draft.fingerprint:
                    raise LinkError(
                        "local-concurrent-edit", "managed skill changed before publication"
                    )
            staged_revision: str | None = None
            if auto_push:
                eligibility = _eligibility(
                    ctx, identity, current.policy, values or {}, baseline, ctx.store().load()
                )
                current = pol.update_policy(
                    ctx.config_manager,
                    identity,
                    expected_revision=current.revision,
                    subscribe=subscribe,
                    auto_push=True,
                    confirm_public_egress=confirm_public_egress,
                    can_enable_auto_push=bool(eligibility["can_auto_push"]),
                    ineligible_reason=str(eligibility["reason"]),
                )
                staged_revision = current.revision
            try:
                if adopt:
                    prov.write_baseline(ctx.config_dir, baseline)
                    pol.materialize_policy(
                        ctx.config_manager, identity, legacy_subscribe_hint=subscribe
                    )
                    operation_id = f"link-{identity.local_id}"
                else:
                    if form == "bundle":
                        # Materialize the SAME archive the publication uploaded:
                        # it is rebuilt from the authored source under this lease
                        # and the storage re-verifies the tree hash it commits.
                        from local_operator.hub_sync.skill_bundle import build_bundle
                        from local_operator.hub_sync.skill_bundle_storage import (
                            ManagedBundleStorage,
                        )

                        built = build_bundle(Path(source_dir))
                        if built.manifest.fingerprint != draft.fingerprint:
                            raise LinkError(
                                "local-concurrent-edit",
                                "the authored bundle changed before publication",
                            )
                        archive_dir = _bundle_download_root(ctx.config_dir) / secrets.token_hex(16)
                        archive_dir.mkdir(mode=0o700, parents=True)
                        archive = archive_dir / "bundle.zip"
                        try:
                            archive.write_bytes(built.data)
                            os.chmod(archive, 0o600)
                            transaction = ManagedBundleStorage(ctx.config_dir).apply(
                                identity,
                                alias,
                                archive,
                                built.manifest,
                                baseline,
                                expected_fingerprint=None,
                                expected_policy_revision=current.revision,
                                automatic=False,
                                basis="initial-publish",
                            )
                        finally:
                            shutil.rmtree(archive_dir, ignore_errors=True)
                    else:
                        transaction = storage.apply(
                            identity,
                            alias,
                            draft,
                            baseline,
                            expected_fingerprint=None,
                            expected_policy_revision=current.revision,
                            automatic=False,
                            basis="initial-publish",
                        )
                    operation_id = transaction.operation_id
            except Exception as error:
                # A staged auto-push entry must not orphan a link that never
                # landed -- but a grant whose content/baseline DID land is the
                # recovered install's policy and must survive (the same split
                # install_skill's settlement makes). Only revert when neither
                # durable fact is present.
                if staged_revision is not None:
                    landed = (
                        prov.read_baseline(ctx.config_dir, "skill", identity.local_id) is not None
                    )
                    if not landed and not adopt:
                        try:
                            landed = destination.exists() and (
                                authored_fingerprint(destination) == draft.fingerprint
                            )
                        except Exception:  # noqa: BLE001 - cannot prove it did not land
                            landed = True
                    if not landed:
                        try:
                            pol.revert_policy_if_unchanged(
                                ctx.config_manager, identity, expected_revision=staged_revision
                            )
                        except Exception:  # noqa: BLE001 - never mask the original failure
                            pass
                if isinstance(error, LinkError):
                    raise
                if isinstance(
                    error, (TransactionError, SkillValidationError, OSError, prov.BaselineError)
                ):
                    raise LinkError(getattr(error, "code", "") or "hub-error", str(error)) from None
                raise

    # The managed transaction writes policy through its OWN manager instance; the
    # request's manager still holds the pre-write snapshot, and reading the link
    # row from it would report a creation default instead of what was stored.
    # Refresh (best-effort, lock-ordered) before projecting the row so the answer
    # is the persisted policy.
    _refresh_config(ctx)
    snapshot = links_snapshot(ctx)
    row = next((link for link in snapshot["links"] if link["link_id"] == identity.link_id), None)
    if row is None:
        raise LinkError("origin-conflict", "the publication did not materialize a link row")
    receipt = {
        "state": "complete",
        "operation_id": operation_id,
        "link_id": identity.link_id,
        "safe_message": None,
    }
    return row, receipt


def _project_accepted_publication(
    result: Mapping[str, Any], proposal: Mapping[str, Any], alias: str
) -> dict[str, Any] | None:
    """Project an ACCEPTED hub result, or None when its shape cannot be read.

    A projection failure happens AFTER the hub created the row. It must reach the
    caller as `pending-reconciliation`, never as a 502: the row exists, and
    "nothing happened" would invite a duplicate publication.
    """

    try:
        return _publication_from_result(result, proposal, alias)
    except LinkError as error:
        logger.warning("could not project the hub's accepted skill publication: %s", error)
        return None


def _pending_publication(
    publication: Mapping[str, Any] | None, local_id: str | None, message: str
) -> dict[str, Any]:
    """The `pending-reconciliation` answer for an accepted row whose link is not done."""

    return {
        "preview": None,
        "link": None,
        "local_link_receipt": {
            "state": "pending-reconciliation",
            "operation_id": f"link-{local_id}" if local_id else "link-pending",
            "link_id": None,
            "safe_message": message,
        },
        "publication": dict(publication) if publication is not None else None,
    }


def _recorded_draft(record: Mapping[str, Any]) -> Any:
    """Rebuild the reviewed draft from a receipt, WITHOUT re-reading the source.

    Reconciliation depends on the bytes the hub accepted, not on whatever now
    sits in the authored folder: the source may have been edited or removed, and
    refusing the retry for that would orphan the remote row forever.
    """

    from local_operator.hub_sync.skill_document import (
        SkillValidationError,
        skill_manifest_from_json,
    )

    proposal = record.get("proposal")
    fields = proposal.get("fields") if isinstance(proposal, Mapping) else None
    if not isinstance(fields, Mapping):
        raise LinkError("preview_stale", "the publication receipt carries no reviewed draft")
    try:
        # FORM DISPATCH: a bundle receipt's proposal IS its manifest; parsing it
        # as a document would refuse the closed ``bundle`` key (and vice versa).
        return skill_manifest_from_json(dict(fields))
    except SkillValidationError as error:
        raise LinkError("preview_stale", f"the recorded publication draft is invalid: {error}")


def publish_skill(
    ctx: HubSyncContext,
    *,
    source_skill: str,
    local_alias: str,
    visibility: Visibility,
    tenant_id: str | None,
    subscribe: bool,
    auto_push: bool,
    confirm_public_egress: bool,
    dry_run: bool = False,
    preview_receipt: str | None = None,
    form: str = "document",
) -> dict[str, Any]:
    """Initial skill publication: preview (dry run) or confirm a reviewed draft.

    The confirm path is two-phase and crash-ordered:

    1. the preview receipt is re-read, expiry-checked and compared field-for-field
       with the request;
    2. the source is re-read from disk and ALL-file bytes are compared with the
       fingerprints the reviewed draft pinned (`local_fingerprint`,
       `draft_fingerprint`, `proposal_fingerprint`) -- an edit since the review is
       `preview_stale`, never a publication of unreviewed bytes;
    3. the hub call runs BEFORE any local write, and a refusal leaves every piece
       of local skill state untouched;
    4. the remote outcome is persisted into the receipt before the managed link
       transaction, so a retry with the same receipt resumes the SAME local link
       (the deterministic id is minted from the published hub id) instead of
       publishing twice;
    5. the local link is materialized exactly as ``install_skill`` does and the
       answer carries that real inventory row.

    A local failure AFTER an accepted publication is reported as
    ``pending-reconciliation`` -- the remote row exists and saying otherwise
    would invite a duplicate publication.
    """

    from local_operator.clients._http import APIError
    from local_operator.hub_sync.identity import approve_source
    from local_operator.providers.radient_credentials import (
        ORG_LOGIN_REMEDY,
        configured_radient_base_url,
    )

    if dry_run:
        return {
            "preview": preview_skill_publication(
                ctx,
                source_skill=source_skill,
                local_alias=local_alias,
                visibility=visibility,
                tenant_id=tenant_id,
                subscribe=subscribe,
                auto_push=auto_push,
                confirm_public_egress=confirm_public_egress,
                form=form,
            ),
            "link": None,
            "local_link_receipt": None,
            "publication": None,
        }

    if not preview_receipt:
        raise LinkError("preview_mismatch", "a publication confirm requires its preview receipt")
    record = _read_publication_preview(ctx.config_dir, preview_receipt)
    if record is None:
        raise LinkError("preview_expired", "the publication preview receipt is unknown or expired")
    durable = isinstance(record.get("outcome"), Mapping) or isinstance(
        record.get("remote_result"), Mapping
    )
    expires = _parse_iso(str(record.get("expires_at") or ""))
    if not durable and (expires is None or datetime.now(timezone.utc) > expires):
        raise LinkError("preview_expired", "the publication preview has expired; preview again")

    expected = {
        "source_skill": source_skill,
        "local_alias": local_alias,
        "visibility": visibility,
        "tenant_id": tenant_id,
        "policy": {
            "subscribe": bool(subscribe),
            "auto_push": bool(auto_push),
            "confirm_public_egress": bool(confirm_public_egress),
        },
        # The FORM is part of what was reviewed: a "document" receipt can never
        # be confirmed as a bundle, which is how a source that grew past document
        # bounds cannot slip onto the bundle carrier without a new preview.
        "form": form,
    }
    for key, value in expected.items():
        if record.get(key) != value:
            raise LinkError("preview_mismatch", "the publication draft changed after its preview")

    hub_source = str(record.get("hub_source") or "")

    recorded_outcome = record.get("outcome")
    publication: dict[str, Any] | None = (
        dict(recorded_outcome) if isinstance(recorded_outcome, Mapping) else None
    )
    if publication is not None:
        # RECONCILIATION ARM: the hub accepted this row. Local bookkeeping is the
        # only work left, and it must not depend on the authored source -- the
        # source may have moved, been edited or been deleted since the review.
        draft = _recorded_draft(record)
        fields = draft.to_json()
        source_dir = str(record.get("source_dir") or "")
    elif isinstance(record.get("remote_result"), Mapping):
        # The hub accepted but its response could not be projected (or the
        # projected outcome could not be persisted). Re-read the RAW accepted
        # result, which was made durable at acceptance, so the retry never asks
        # for a fresh review nor republishes.
        draft = _recorded_draft(record)
        fields = draft.to_json()
        source_dir = str(record.get("source_dir") or "")
        publication = _project_accepted_publication(
            dict(record["remote_result"]), fields, draft.name
        )
        if publication is None:
            return _pending_publication(
                None,
                None,
                "the hub accepted the publication but its response could not be read",
            )
        record["outcome"] = publication
        try:
            _write_publication_preview(ctx.config_dir, record)
        except Exception:  # noqa: BLE001 - the raw result is already durable
            logger.warning("could not promote the publication outcome", exc_info=True)
    else:
        skill, source_document, draft = _project_publication(
            ctx.config_dir, source_skill=source_skill, local_alias=local_alias, form=form
        )
        try:
            recorded_dir = Path(str(record.get("source_dir") or "")).resolve()
        except OSError:
            recorded_dir = None
        if recorded_dir is None or recorded_dir != Path(skill.base_dir).resolve():
            # A different folder now answers this name (a new higher-priority root):
            # the reviewed bytes are not this draft, even if a file happens to agree.
            raise LinkError("preview_stale", "the authored skill moved since its preview")
        fields = draft.to_json()
        if (
            record.get("local_fingerprint") != source_document.fingerprint
            or record.get("draft_fingerprint") != draft.fingerprint
            or record.get("proposal_fingerprint") != _proposal_fingerprint(fields)
        ):
            raise LinkError("preview_stale", "the authored skill changed since its preview")

        configured = approve_source(
            configured_radient_base_url(ctx.config_manager),
            (configured_radient_base_url(ctx.config_manager),),
        )
        if hub_source != configured:
            # The configured destination moved since the review. Re-targeting a
            # reviewed publication silently would send the bytes somewhere the user
            # did not review. (Reconciliation does not re-target: it never calls the
            # hub, so it keeps the recorded destination.)
            raise LinkError("preview_stale", "the hub destination changed since the preview")

        # A preview whose Confirm control was disabled must not be confirmable by
        # replaying its receipt directly: the same local/capability/consent gates
        # are re-evaluated HERE, before the hub can create a row.
        preflight = _publication_preview_reason(
            ctx,
            hub_source=hub_source,
            visibility=visibility,
            tenant_id=tenant_id,
            auto_push=auto_push,
            confirm_public_egress=confirm_public_egress,
            blocker=_publication_blocker(ctx, skill, source_document, draft.name),
            form=form,
        )
        if preflight is not None:
            raise LinkError(preflight, "the publication preview is not confirmable")
        client = ctx.client_for_tenant(tenant_id or "")
        if client is None:
            raise LinkError("no-credential", ORG_LOGIN_REMEDY)
        if str(getattr(client, "base_url", "")).rstrip("/") != hub_source:
            raise LinkError(
                "origin-conflict", "the answering client's base is not the requested source"
            )
        if form == "bundle":
            # UPLOAD FIRST, THEN PUBLISH, and persist the raw upload answer in
            # between: the blob is idempotent by hash on the server, so a retry
            # that already uploaded re-uses the durable record instead of sending
            # the archive again (a retry after ACCEPTANCE never reaches here at
            # all -- its outcome is durable).
            from local_operator.hub_sync.skill_bundle import (
                SkillValidationError as _BundleError,
            )
            from local_operator.hub_sync.skill_bundle import build_bundle

            try:
                built = build_bundle(Path(skill.base_dir))
            except _BundleError as error:
                raise LinkError(
                    getattr(error, "code", "") or "skill-validation", str(error)
                ) from None
            if built.manifest.fingerprint != draft.fingerprint:
                raise LinkError("preview_stale", "the authored bundle changed since its preview")
            recorded_upload = record.get("bundle_upload")
            if (
                isinstance(recorded_upload, Mapping)
                and recorded_upload.get("hash") == built.manifest.bundle.hash
            ):
                upload: dict[str, Any] = dict(recorded_upload)
            else:
                try:
                    raw_upload = client.upload_skill_bundle(
                        built.data, visibility=visibility, tenant_id=tenant_id
                    )
                except APIError as error:
                    raise LinkError(
                        getattr(error, "code", None) or "hub-error", str(error)
                    ) from None
                if not isinstance(raw_upload, Mapping):
                    raise LinkError("hub-upstream", "the hub's bundle upload answer was unreadable")
                upload = dict(raw_upload)
                if str(upload.get("hash") or "") != built.manifest.bundle.hash:
                    # The server's inventory must describe OUR bytes; a different
                    # hash means the uploaded artifact is not what was reviewed.
                    raise LinkError(
                        "hub-upstream", "the hub's bundle inventory does not match the archive"
                    )
                record["bundle_upload"] = upload
                try:
                    _write_publication_preview(ctx.config_dir, record)
                except Exception:  # noqa: BLE001 - no publish without a durable upload record
                    logger.warning("could not record the bundle upload", exc_info=True)
                    return _pending_publication(
                        None,
                        None,
                        "the archive was uploaded but its receipt could not be recorded",
                    )
        try:
            result = client.publish_skill_document(
                dict(fields), visibility=visibility, tenant_id=tenant_id
            )
        except APIError as error:
            raise LinkError(getattr(error, "code", None) or "hub-error", str(error)) from None

        # THE HUB HAS ACCEPTED. Persist the RAW result before any projection: a
        # 2xx whose shape cannot be read still names a row that exists, and a 502
        # would invite a duplicate publication. This file is the only record of
        # the hub id until a baseline lands.
        raw_result = dict(result) if isinstance(result, Mapping) else None
        if raw_result is None:
            return _pending_publication(
                None,
                None,
                "the hub accepted the publication but returned an unreadable result",
            )
        record["remote_result"] = raw_result
        try:
            _write_publication_preview(ctx.config_dir, record)
        except Exception:  # noqa: BLE001 - report pending, never 502, after acceptance
            logger.warning("could not record the accepted publication", exc_info=True)
            return _pending_publication(
                None,
                None,
                "the hub accepted the publication but its outcome could not be recorded",
            )
        publication = _project_accepted_publication(raw_result, fields, draft.name)
        if publication is None:
            return _pending_publication(
                None,
                None,
                "the hub accepted the publication but its response could not be read",
            )
        record["outcome"] = publication
        try:
            _write_publication_preview(ctx.config_dir, record)
        except Exception:  # noqa: BLE001 - raw_result is durable; the retry re-projects
            logger.warning("could not persist the projected publication", exc_info=True)
        source_dir = str(Path(skill.base_dir).resolve())

    # Every arm above either returned a pending answer or set both facts; the
    # assertion makes that a runtime invariant as well as a typing one.
    assert publication is not None
    hub_id = str(publication["skill"]["id"])
    local_id = skill_link_local_id(
        source=hub_source, visibility=visibility, tenant_id=tenant_id, hub_id=hub_id
    )
    identity = LinkIdentity("skill", local_id, hub_source, visibility, tenant_id, hub_id)
    accepted = publication.get("accepted_document")
    accepted_fields = dict(accepted) if isinstance(accepted, Mapping) else fields
    baseline = _published_baseline(
        identity,
        alias=draft.name,
        accepted=accepted_fields,
        local_fields=fields,
        revision=str(publication.get("revision") or ""),
        operation_id=str(publication.get("operation_id") or ""),
        subscribe=subscribe,
    )
    try:
        row, local_receipt = _materialize_published_skill(
            ctx,
            identity=identity,
            alias=draft.name,
            draft=draft,
            baseline=baseline,
            source_dir=source_dir,
            subscribe=subscribe,
            auto_push=auto_push,
            confirm_public_egress=confirm_public_egress,
            form=form,
        )
    except Exception as error:
        # The hub row EXISTS. Reporting the failure as an error would read as
        # "nothing happened" and invite a duplicate publication; the contract's
        # pending receipt is the honest state, and the persisted outcome lets a
        # retry reconcile this same link.
        logger.warning("could not materialize the published skill link", exc_info=True)
        return _pending_publication(
            publication,
            local_id,
            (
                # safe_message is persisted in the receipt and read by the model.
                refusal_text_en(error)
                if isinstance(error, LinkError)
                else "the local link could not be materialized"
            ),
        )
    record["completed"] = True
    try:
        # The marker is only load-bearing if the unlink below fails: a completed
        # record is prunable, whereas an accepted-unreconciled one is not.
        _write_publication_preview(ctx.config_dir, record)
    except Exception:  # noqa: BLE001 - the local link already landed
        logger.warning("could not mark the publication receipt complete", exc_info=True)
    _delete_publication_preview(ctx.config_dir, preview_receipt)
    return {
        "preview": None,
        "link": row,
        "local_link_receipt": local_receipt,
        "publication": publication,
    }


# -- republish (push) of a LINKED skill: reviewed preview, then confirm --------------------
#
# THE DESKTOP SURFACE FOR WHAT `lop skills push` DOES. Same engine, no second path:
# the outbound projection (``outbound.project_outbound``), the per-link transport
# (``push_transport``), the bundle-before-commit hook (``bundle_upload_hook``), the
# durable outbox (``push.push_item``) and the receipt advance (``record_push_outcome``).
# What this adds is the two-step SAFETY the desktop's ``hub.push`` arm promises: a
# request without a confirmed receipt produces a PREVIEW and sends nothing, and only a
# confirm that carries that preview's unexpired receipt -- re-validated against the
# CURRENT local bytes, policy revision, link scope and hub revision -- can publish.
#
# WHY THE PREVIEW IS LOCAL-ONLY. The renderer binds a preview to its link by comparing
# ``expected_remote_revision`` with the inventory's ``remote_revision`` (the link's
# recorded revision), so the preview is computed from the link's own records: what
# would be sent IF the hub still holds the revision this link last saw. Nothing leaves
# the machine and nothing but the receipt file is written. The hub is asked only at
# confirm, which is where "did it move" can actually be answered.
#
# RECEIPT STORE. The initial-publication receipt store (``publication-previews``) is
# reused through its ``subdir`` parameter -- the same token shape check, symlink
# refusal, 0700 atomic write and expiry prune -- in a directory of its own, so a push
# receipt can never be presented to (or satisfied by) the first-publication confirm.

#: Directory (under the hub root) holding republish receipts.
PUSH_PREVIEW_DIR = "push-previews"

#: Same bound as the first-publication receipt: the reviewed bytes must not drift
#: from the bytes a later confirm sends.
PUSH_PREVIEW_TTL_S = PUBLICATION_PREVIEW_TTL_S


def _push_link_record(ctx: HubSyncContext, link_id: str) -> prov.BaselineRecord:
    """The linked skill's baseline for ``link_id``, or a typed refusal.

    ``link_id`` is the canonical identity digest, so a receipt minted for one link
    can never be satisfied for another.
    """

    record = next(
        (
            candidate
            for candidate in prov.iter_baselines(ctx.config_dir)
            if candidate.identity is not None and candidate.identity.link_id == link_id
        ),
        None,
    )
    if record is None or record.identity is None:
        raise LinkError("link-not-found", "no link with that id is known locally")
    if record.kind != "skill":
        # The manual first-publication seeding and the bundle carrier are proven
        # for skills; agents and teams still publish through their own flows.
        raise LinkError("push-unsupported-kind", "only a linked skill can be published from here")
    return record


def _first_publication_receipt(record: prov.BaselineRecord) -> Any:
    """The (A, P) pair an EXPLICIT first push may declare, from the known baseline.

    An unattended push refuses to invent an ancestor; an explicit push IS that
    deliberate act. Seeded from the tree this link last pulled, and only for a
    clean-lineage, known baseline (the hub's agreement is verified separately,
    against a fresh read, at confirm).
    """

    from local_operator.hub_sync.push import receipt_for

    if record.lineage != "clean" or record.recorded_by == prov.UNKNOWN_BASELINE:
        raise LinkError(
            "lineage-not-clean",
            "this link's lineage is not clean; resolve or pull again first",
        )
    return receipt_for(
        "skill",
        dict(record.fields),
        dict(record.fields),
        revision=record.remote_revision,
        operation_id=None,
    )


def seed_manual_outbound_receipt(
    ctx: HubSyncContext, record: prov.BaselineRecord, check: chk.ItemCheck
) -> prov.BaselineRecord:
    """Seed (A, P) for a link's first MANUAL push, only while the hub still agrees.

    Shared by ``lop skills push`` and the desktop confirm so the two surfaces cannot
    disagree about when an explicit push may declare its own ancestor. The declared
    ancestor must be a fact: the hub must still hold exactly the tree this link last
    pulled, compared by fingerprint (the carrier dispatch keeps bundles on tree
    hashes). A record that already has a receipt is returned untouched.
    """

    if record.outbound is not None:
        return record
    receipt = _first_publication_receipt(record)
    try:
        agreed = prov.fingerprint_snapshot(
            "skill", dict(record.fields)
        ) == prov.fingerprint_snapshot("skill", dict(check.remote or {}))
    except Exception:  # noqa: BLE001 - an unreadable side proves no agreement
        agreed = False
    if not agreed:
        raise LinkError(
            "hub-moved",
            "the hub moved since this link's baseline; run `lop skills sync` first",
        )
    prov.write_baseline(ctx.config_dir, replace(record, outbound=receipt))
    seeded = prov.read_baseline(ctx.config_dir, "skill", check.local_id)
    if seeded is None:
        raise LinkError("baseline-unknown", "the link's baseline could not be re-read")
    return seeded


def _local_skill_fields(ctx: HubSyncContext, record: prov.BaselineRecord) -> dict[str, Any]:
    """The link's current LOCAL fields, read the way the check reads them (no network)."""

    from local_operator.hub_sync.adapters import SkillAdapter

    if record.content_state == "absent":
        raise LinkError("content-absent", "this link has no local copy to publish")
    adapter = SkillAdapter()
    try:
        snapshot = adapter.snapshot(ctx.config_dir, record.local_id)
    except Exception as error:  # noqa: BLE001 - an unreadable copy is a named refusal
        # The wrapped LinkError text lands in the persisted check detail / last_error,
        # so a catalogued storage refusal is pinned to English (see refusal_text_en).
        raise LinkError(
            "local-concurrent-edit", f"could not read the local skill: {refusal_text_en(error)}"
        )
    if "bundle" in (record.fields or {}):
        return dict(snapshot.fields)
    return dict(adapter.canonical_fields(snapshot.fields))


def _canonical_remote(fields: Mapping[str, Any]) -> Mapping[str, Any]:
    from local_operator.hub_sync.adapters import SkillAdapter

    try:
        return SkillAdapter().canonical_fields(dict(fields))
    except Exception:  # noqa: BLE001 - an unreadable side stays as recorded; projection refuses it
        return fields


def _same_content(a: Mapping[str, Any], b: Mapping[str, Any]) -> bool:
    """Whether two skill manifests carry the same CONTENT (not the same bytes).

    Comparison is by ``fingerprint_snapshot`` after ``_canonical_for_compare``, so
    for a document it is deliberately TOLERANT of exactly what the Hub's canonical
    form changes on write: every text field and file body goes through
    ``segment.norm`` -- CRLF/CR to LF, trailing spaces stripped per line, runs of
    blank lines collapsed to one, and leading/trailing newlines trimmed (which is
    how the Hub's single dropped terminal LF per file compares equal). A bundle
    manifest is NOT tolerant: it compares by its exact tree hash.

    Why that tolerance is safe for its callers (the manual-confirm reconciler and
    the push replay's read-before-replay): both use equality only to decide that
    "the Hub already serves what we sent", and both ALSO require that the Hub's
    revision moved past the one the commit was conditioned on. An exact comparison
    would call every clean landing "different" because the Hub rewrites the
    spelling it returns. The residual risk -- a different writer producing
    content that differs from ours ONLY by blank-line runs -- is the same
    normalization the Hub itself applies, so such content is not distinct to it.
    An unfingerprintable side proves no equality.
    """

    try:
        return prov.fingerprint_snapshot(
            "skill", _canonical_for_compare("skill", a)
        ) == prov.fingerprint_snapshot("skill", _canonical_for_compare("skill", b))
    except Exception:  # noqa: BLE001 - an unfingerprintable side proves no equality
        return False


def _push_expected_revision(record: prov.BaselineRecord) -> str:
    """The revision the link last saw: what the inventory serves as ``remote_revision``."""

    return str(record.remote_revision or "")


def preview_link_push(ctx: HubSyncContext, *, link_id: str) -> dict[str, Any]:
    """The reviewed proposal for republishing one linked skill.

    Sends nothing, with ONE deliberate exception: a bundle link whose source has
    no ``skill_bundles`` attestation yet (a fresh machine, or a store whose
    attestation an agent/team check clobbered -- ENG-4410) observes the server's
    contract once, because otherwise the bundle could never be pushed. A
    document link, or a bundle whose source is already attested, never probes;
    a failed probe leaves the refusal in place.

    Writes exactly one file: the preview receipt. ``can_confirm`` is False with a
    named ``reason`` when the push could not succeed (no credential, nothing
    changed, a conflicting merge, no recorded revision, ...), so the control is
    disabled with a cause instead of failing after the fact.
    """

    from local_operator.hub_sync import policies as pol
    from local_operator.hub_sync.outbound import project_outbound, refuses

    record = _push_link_record(ctx, link_id)
    identity = record.identity
    assert identity is not None  # _push_link_record guarantees it
    outbound = record.outbound or _first_publication_receipt(record)
    local = _local_skill_fields(ctx, record)

    reason: str | None = None
    warnings: list[str] = []
    try:
        projection = project_outbound(
            "skill",
            captured_local=outbound.local_fields,
            accepted=outbound.accepted_fields,
            current_local=local,
            # No hub read here: the hub is assumed to hold what this link last
            # accepted, in the CANONICAL spelling a check would read it back in
            # (a raw baseline differs by normalization alone, which would read an
            # untouched skill as a change). Confirm re-projects against the real
            # row and refuses the receipt if the proposal would differ.
            remote_latest=_canonical_remote(outbound.accepted_fields),
        )
    except (KeyError, LinkError) as error:
        raise LinkError(
            error.code if isinstance(error, LinkError) else "unsupported-kind",
            "this link cannot be projected for publication",
        ) from None
    fields = dict(projection.fields)
    warnings.extend(projection.warnings)
    expected_remote = _push_expected_revision(record)

    transport, refused = push_transport(ctx, record)
    is_bundle = "bundle" in (record.fields or {})
    if refuse := refuses(projection):
        reason = refuse
    elif projection.no_op or _same_content(fields, outbound.accepted_fields):
        # ``no_op`` compares the merge output with the raw remote, so a skill whose
        # files differ only by trailing-newline normalization reads as changed;
        # the agreement comparison below normalizes both sides the way the engine
        # writes them, which is what "nothing to publish" means to a person.
        reason = "no-changes"
    elif transport is None:
        reason = str(refused or "no-credential")
    elif is_bundle and not ensure_skill_bundle_attestation(ctx, identity):
        reason = "bundle-unsupported-server"
    elif not (expected_remote or outbound.remote_revision):
        reason = "no-remote-revision"

    try:
        values = ctx.config_manager.get_config().values
    except Exception:  # noqa: BLE001 - an unreadable config cannot vouch for a policy revision
        values = {}
    policy_revision = pol.read_policy(values, identity).revision

    token = secrets.token_urlsafe(32)
    expires = datetime.now(timezone.utc) + timedelta(seconds=PUSH_PREVIEW_TTL_S)
    preview: dict[str, Any] = {
        "preview_receipt": token,
        "link_id": identity.link_id,
        "direction": "push",
        "hub_source": identity.hub_source,
        "visibility": identity.visibility,
        "tenant_id": identity.tenant_id,
        "local_fingerprint": prov.fingerprint_snapshot("skill", local),
        "expected_policy_revision": policy_revision,
        "expected_remote_revision": expected_remote,
        "proposal_fingerprint": _proposal_fingerprint(fields),
        "expires_at": expires.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "proposal": {"kind": "skill", "fields": fields},
        "warnings": warnings,
        "can_confirm": reason is None,
        "reason": reason,
    }
    # The receipt keeps what the wire preview does not need to show: the link's own
    # outbound revision (a push this machine already made advances it past the
    # inventory's), which confirm accepts as "the hub did not move".
    _write_publication_preview(
        ctx.config_dir,
        {**preview, "outbound_revision": str(outbound.remote_revision or "")},
        PUSH_PREVIEW_DIR,
    )
    return preview


def confirm_link_push(ctx: HubSyncContext, *, link_id: str, preview_receipt: str) -> dict[str, Any]:
    """Publish ONE reviewed proposal -- the only code here that can leave the machine.

    Every refusal below happens BEFORE any request is made. The receipt must be
    present, unexpired, bound to THIS link's scope, confirmable, and the world must
    still match what was reviewed: policy revision, recorded revision, the local
    bytes, the hub's revision (a fresh read) and the projected bytes. The send then
    runs through ``push_item`` (outbox intent, CAS, bundle-before-commit), and the
    receipt is spent only once the hub accepted (or had nothing to change).
    """

    import asyncio

    from local_operator.hub_sync import policies as pol
    from local_operator.hub_sync.adapters import publish_document
    from local_operator.hub_sync.budget import OperationBudget
    from local_operator.hub_sync.outbound import project_outbound, refuses
    from local_operator.hub_sync.outbox import Outbox
    from local_operator.hub_sync.push import org_skill_operation_id, push_item

    def changed(message: str) -> LinkError:
        return LinkError("publication-preview-changed", message)

    try:
        receipt = _read_publication_preview(ctx.config_dir, preview_receipt, PUSH_PREVIEW_DIR)
    except LinkError:
        raise changed("the publication preview receipt is not valid") from None
    if receipt is None:
        # Unknown, already spent, or pruned: all the same answer, and never a resend.
        raise changed("the publication preview is unknown, already used, or expired")
    expires = _parse_iso(str(receipt.get("expires_at") or ""))
    if expires is None or datetime.now(timezone.utc) > expires:
        raise changed("the publication preview has expired; preview again")

    record = _push_link_record(ctx, link_id)
    identity = record.identity
    assert identity is not None
    if (
        receipt.get("link_id") != identity.link_id
        or receipt.get("hub_source") != identity.hub_source
        or receipt.get("visibility") != identity.visibility
        or receipt.get("tenant_id") != identity.tenant_id
    ):
        raise changed("the publication preview belongs to a different link or scope")
    if not receipt.get("can_confirm"):
        raise LinkError(
            str(receipt.get("reason") or "publication-not-confirmable"),
            "the publication preview is not confirmable",
        )
    try:
        values = ctx.config_manager.get_config().values
    except Exception:  # noqa: BLE001 - cannot prove the policy is unchanged
        values = {}
    if pol.read_policy(values, identity).revision != receipt.get("expected_policy_revision"):
        raise LinkError(
            "policy-revision-changed", "the link's policy changed since the preview was reviewed"
        )
    if _push_expected_revision(record) != receipt.get("expected_remote_revision"):
        raise changed("the link's recorded revision changed since the preview")

    # ORIGIN BEFORE ANY REQUEST. ``check_items`` below reads the hub with whatever
    # client the selector returns -- and the real client attaches its bearer to that
    # read for an org link (``check._fetch_skill`` -> ``RadientClient.get_skill`` ->
    # ``_get_headers``), so a selector pointed at another base would have sent the
    # credential there before ``push_transport``'s own proof (which only guards the
    # WRITE) ever ran. The same proof runs here first, for the client the READ will
    # use, and the reconcile that follows mutates state only on a read that
    # provably came from this link's recorded source.
    _require_link_origin(ctx, identity)

    with exclusive(ctx):
        checks = check_items(ctx, kinds=("skill",), only_ids={record.local_id})
        check = next((c for c in checks if c.local_id == record.local_id), None)
        if check is None:
            raise LinkError("link-not-found", "the link is no longer present")
        if check.verdict == "unavailable":
            raise LinkError(check.reason or "hub-error", check.detail or "the hub read failed")
        # The check may have repaired/adopted the baseline; act on the stored one.
        fresh = prov.read_baseline(ctx.config_dir, "skill", record.local_id)
        if fresh is None or fresh.identity is None or fresh.identity.link_id != link_id:
            raise changed("the link changed while it was being checked")
        record = fresh

        # LOCAL BYTES FIRST: everything below speaks about THIS receipt's reviewed
        # proposal, which is only meaningful while the local skill is still the one
        # that was reviewed.
        if check.local is None or (
            prov.fingerprint_snapshot("skill", dict(check.local))
            != receipt.get("local_fingerprint")
        ):
            raise changed("the local skill changed since the preview was reviewed")

        # RECONCILE A COMMIT THAT LANDED -- only ever "this exact reviewed proposal
        # is already on the hub". A commit that timed out leaves a
        # pending-reconciliation outbox record holding the VERBATIM intent. The
        # outbox record is per LINK, not per receipt, so the intent alone proves
        # nothing about THIS confirm: it must equal this receipt's proposal AND the
        # hub's current content. Anything else (a later edit, a different reviewed
        # proposal, a hub that moved elsewhere) falls through to the normal path,
        # which pushes once or refuses -- never reports a push that did not happen.
        operation_id = f"push-skill-{check.local_id}"
        reconcile_id = (
            org_skill_operation_id(operation_id) if identity.visibility == "org" else operation_id
        )
        reconciled, landed_revision = _reconcile_landed_commit(ctx, check, reconcile_id, receipt)
        if reconciled is not None:
            _delete_publication_preview(ctx.config_dir, preview_receipt, PUSH_PREVIEW_DIR)
            return _push_answer(identity, check, reconciled)
        if landed_revision:
            # An EARLIER commit of this link landed (and its outbound receipt was
            # just advanced to it), but it is not this receipt's proposal: the hub's
            # new revision is ours, so it is an allowed base for the push below.
            fresh = prov.read_baseline(ctx.config_dir, "skill", record.local_id)
            if fresh is None or fresh.identity is None or fresh.identity.link_id != link_id:
                raise changed("the link changed while it was being reconciled")
            record = fresh

        # THE HUB DID NOT MOVE: its revision is either the one the link last saw or
        # the one this machine's own last push produced. Anything else is somebody
        # else's edit, and the answer is to pull, never to resend over it.
        allowed = {
            value
            for value in (
                receipt.get("expected_remote_revision"),
                receipt.get("outbound_revision"),
                landed_revision,
            )
            if value
        }
        if not check.remote_revision or check.remote_revision not in allowed:
            from local_operator.hub_sync.push import PushOutcome

            # This refusal occurs before dispatch (the reviewed proposal's head
            # moved). Refresh the outbound base just as a refused CLI/runner
            # merge does, without modifying any local file or publishing it.
            rebase_outbound_after_refusal(ctx, check, PushOutcome("refused", reason="stale-base"))
            raise LinkError(
                "remote-revision-changed", "the hub changed since the preview was reviewed"
            )

        record = seed_manual_outbound_receipt(ctx, record, check)
        outbound = record.outbound
        assert outbound is not None
        projection = project_outbound(
            "skill",
            captured_local=outbound.local_fields,
            accepted=outbound.accepted_fields,
            current_local=check.local or {},
            remote_latest=check.remote or {},
        )
        if refuse := refuses(projection):
            from local_operator.hub_sync.push import PushOutcome

            rebase_outbound_after_refusal(ctx, check, PushOutcome("needs-review", reason=refuse))
            raise LinkError(refuse, "the merged result cannot be published")
        if _proposal_fingerprint(dict(projection.fields)) != receipt.get("proposal_fingerprint"):
            raise changed("the proposal differs from the one reviewed")

        is_bundle = "bundle" in (record.fields or {})
        bundle_attested = not is_bundle or ensure_skill_bundle_attestation(ctx, identity)
        if is_bundle and not bundle_attested:
            raise LinkError("bundle-unsupported-server", "the hub does not support bundles yet")
        transport, refused = push_transport(ctx, record)
        if transport is None:
            raise LinkError(str(refused or "no-credential"), "cannot publish this link")

        # Manual intent outranks the schedule: a backoff left by an earlier outage
        # must not turn an explicit, reviewed push into a silent skip.
        clear_retry(ctx, "skill", check.name)
        operation_id = f"push-skill-{check.local_id}"
        outcome = asyncio.run(
            push_item(
                kind="skill",
                local_id=check.local_id,
                captured_local=outbound.local_fields,
                accepted=outbound.accepted_fields,
                current_local=check.local or {},
                remote_latest=check.remote or {},
                expected_revision=check.remote_revision,
                transport=transport,
                outbox=Outbox(ctx.config_dir),
                operation_id=operation_id,
                budget=OperationBudget.start("manual", operation_id, 1),
                document_builder=lambda f: publish_document(
                    "skill", ctx.config_dir, check.local_id, f
                ),
                bundle_attested=bundle_attested,
                bundle_upload=(bundle_upload_hook(ctx, identity, record) if is_bundle else None),
                org_skill=identity.visibility == "org",
                base_revision=outbound.remote_revision or "",
            )
        )
        record_push_outcome(ctx, check, outcome)
        if outcome.state in ("pushed", "no-op"):
            # SPENT: a second confirm with this receipt (any request id) finds nothing.
            _delete_publication_preview(ctx.config_dir, preview_receipt, PUSH_PREVIEW_DIR)

    return _push_answer(identity, check, outcome)


def _require_link_origin(ctx: HubSyncContext, identity: LinkIdentity) -> None:
    """Refuse ``origin-conflict`` unless the READ client's base is this link's source.

    The same comparison ``push_transport`` makes for the write (normalized base
    against ``identity.hub_source``), applied to the client ``check_items`` will
    use, before any request leaves. A selector with no client is left to the check,
    which reports ``no-credential`` by name without sending anything.
    """

    from local_operator.hub_sync.identity import normalize_source

    try:
        client = ctx.client_for_tenant(identity.tenant_id)
    except Exception:  # noqa: BLE001 - a selector failure is simply no client
        return
    if client is None:
        return
    try:
        answering = normalize_source(str(client.base_url).rstrip("/"))
    except (LinkError, AttributeError):
        answering = None
    if answering != identity.hub_source:
        raise LinkError(
            "origin-conflict",
            "the hub client does not point at this link's recorded source; nothing was sent",
        )


def _reconcile_landed_commit(
    ctx: HubSyncContext, check: chk.ItemCheck, operation_id: str, receipt: Mapping[str, Any]
) -> tuple[Any, str | None]:
    """Settle an uncertain earlier commit; ``(outcome, None)`` only for THIS receipt.

    The outbox record is per LINK, not per receipt, so a stored intent says nothing
    about the proposal being confirmed now. Two facts are therefore kept apart:

    * did the stored commit LAND (the hub serves exactly its content)? If so the
      outbox is settled and the outbound receipt advanced -- a fact about the past;
    * is it THIS receipt's reviewed proposal? Only then is a ``pushed`` outcome
      returned, because only then is "already on the hub" a true answer to this
      confirm. Otherwise ``(None, <the landed revision>)`` lets the caller push
      the new proposal once on top of it.

    A stored intent that did NOT land and is not this proposal is retired (see the
    comment at the branch): ``push_item`` must never replay bytes this confirm did
    not review, and nothing about it needs the person's attention.
    """

    from local_operator.hub_sync.outbox import Outbox
    from local_operator.hub_sync.push import PushOutcome, reconcilable

    outbox = Outbox(ctx.config_dir)
    record = outbox.read(operation_id)
    if not reconcilable(record) or record is None or not isinstance(record.intent, Mapping):
        return None, None
    document = record.intent.get("document")
    if not isinstance(document, Mapping):
        return None, None
    proposal = receipt.get("proposal")
    reviewed = proposal.get("fields") if isinstance(proposal, Mapping) else None
    is_this_proposal = (
        isinstance(reviewed, Mapping)
        and _proposal_fingerprint(dict(reviewed)) == receipt.get("proposal_fingerprint")
        and _same_content(document, reviewed)
    )
    landed = (
        check.remote is not None
        and bool(check.remote_revision)
        and _same_content(document, check.remote)
    )
    if not landed:
        if is_this_proposal:
            return None, None  # push_item's verbatim replay IS this proposal
        # NOT LANDED AND NOT THIS PROPOSAL: the stored commit is stale. Retire it so
        # it cannot wedge the link (a manual-only link has no tick to clear it).
        # Safe in both cases: if the hub moved, the old conditional commit can only
        # 412; if it still serves the intent's ``expected_revision``, the old commit
        # never landed, and should it arrive late it carries that same ``If-Match``
        # while this confirm's push moves the revision first -- so it 412s and the
        # link refuses ``remote-revision-changed``; it can never overwrite. With no
        # readable revision there is nothing to condition on and the revision check
        # that follows refuses by name.
        outbox.settle(operation_id, generation=record.generation, error_class="superseded")
        return None, None
    assert check.remote_revision is not None and check.remote is not None
    outbox.settle(
        operation_id,
        generation=record.generation,
        result={"revision": check.remote_revision, "reconciled": True},
    )
    # A = the local input that was SENT (this receipt's local bytes when it is the
    # same proposal; otherwise the intent's document, never today's newer edits --
    # those must still read as an unsent delta), P = what the hub accepted.
    record_outbound_receipt(
        ctx,
        "skill",
        check.local_id,
        accepted=check.remote,
        current_local=(check.local or {}) if is_this_proposal else document,
        revision=check.remote_revision,
        operation_id=operation_id,
    )
    # A commit of this link DID land, whichever proposal it was: the status reads
    # the same either way.
    key = st.item_key("skill", check.local_id)

    def fold(doc: dict[str, Any]) -> None:
        item = doc.get("items", {}).get(key)
        if item is not None:
            item["last_pushed_at"] = st.now_iso()
            st.clear_push_skipped(item)
            st.clear_local_only(item)

    ctx.store().mutate(fold)
    if not is_this_proposal:
        return None, check.remote_revision
    outcome = PushOutcome(
        "pushed",
        operation_id=operation_id,
        accepted={"accepted_document": dict(check.remote), "operation_id": operation_id},
        revision=check.remote_revision,
    )
    return outcome, check.remote_revision


def _push_answer(identity: LinkIdentity, check: chk.ItemCheck, outcome: Any) -> dict[str, Any]:
    """The confirm answer: state, reason, outage class and the directional report."""

    return {
        "state": outcome.state,
        "outage": bool(getattr(outcome, "outage", False)),
        "reason": outcome.reason,
        "report": {
            "kind": "skill",
            "local_id": check.local_id,
            "name": check.name,
            "hub_id": check.hub_id,
            "outcome": outcome.state,
            "applied": outcome.state == "pushed",
            "backup": None,
            "error_class": outcome.reason or None,
            # The check's own classification, never a blank: a push is computed
            # AGAINST that check, and ``local-only`` is the fact that makes the
            # push meaningful in the first place (the hub has not seen these
            # bytes). Hardcoding None here is why core never reported local-only
            # on the publish side.
            "classification": check.classification.state if check.classification else None,
            "skipped_reason": outcome.reason if outcome.state == "skipped" else None,
            "fields": [],
            "link_id": identity.link_id,
            "direction": "push",
            "operation_id": outcome.operation_id,
            "remote_revision": outcome.revision,
            "model_used": None,
        },
    }
