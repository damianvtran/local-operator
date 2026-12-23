"""Moving a session TREE: the parent conversation plus its settled subagent children.

WHY THIS MODULE EXISTS. A subagent child is its own session directory, and the
parent's ``subagent-roster.v1.json`` names it by absolute ``session_dir``. A move
used to carry the parent alone (``sync.EXCLUDED_ENTRIES`` keeps the roster out of
the copy set because a copied one "would name subagents that do not exist
here"), so after a move the parent's ``hub list``/``hub peek``/``hub resume`` lost
every past coder and reviewer and the children stayed behind as orphans. This
module carries the whole tree as ONE transaction over the existing move
protocol (``docs/design/mesh-session-mobility.md`` §6.3), under the SAME ids.

ONE PLACE FOR THE INTERFACE. The source half, the destination half and the
two-relay rig are written in parallel; ``mobility.py`` only calls into here, so
the three branches meet at these names instead of colliding in a 10k-line file.

THE WIRE SHAPE (all additive; an older peer never sees it, see the capability):

* ``prepare`` answer, key :data:`MEMBERS_KEY` — the tree in BFS order, PARENT
  FIRST, one row per member that travels::

      "members": [
        {"session_id": "<parent>", "plan_id": "…"},
        {"session_id": "<child>",  "plan_id": "…", "team": {…} | None},
        …
      ]

  The parent row repeats the top-level ``manifest.plan_id``; each child row names
  the plan the source will serve that child under (the destination pulls each
  child through ``net_sync`` exactly like the parent). Beside it, key
  :data:`LEFT_KEY` names every child that does NOT travel and why
  (``[{"session_id", "reason"}]``, reasons from :data:`REASONS`), and key
  :data:`ROSTER_KEY` carries the parent's roster already filtered to the
  travelling children (the destination filters it again to what it staged and
  rewrites each ``session_dir`` to its own store).
* ``ready`` frame, key :data:`DIGESTS_KEY` — ``{member_id: content_digest}``,
  each value ``sync.copy_content_digest`` of the destination's OWN staged bytes
  for that member, parent included. A member the destination declined (id
  exists there) is absent from the map and listed under :data:`LEFT_KEY`.
* handoff journal (``pending-move.json``, source role), key
  :data:`JOURNAL_MEMBERS_KEY` — ``{member_id: {"plan_id": …}}`` for every child
  the prepare offered, so commit can re-derive and crash recovery (§6.5) can
  finish or roll back every member, not only the parent.

COMPATIBILITY. :data:`TREE_MOVE_CAPABILITY` (``wire.SESSION_MOVE_TREE_V1``) is
the link capability a destination advertises once it can stage a tree. A source
holding a session WITH children refuses a destination without it before
anything moves (:data:`REASON_DESTINATION_TOO_OLD`); a childless session never
looks at it and moves exactly as before.
"""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final, Mapping

if TYPE_CHECKING:  # pragma: no cover - typing only
    from local_operator.network.relay import RelayServer

logger = logging.getLogger(__name__)

#: Spelled once here; ``wire.SESSION_MOVE_TREE_V1`` is the same literal (pinned by a
#: test). Advertised in ``wire.LINK_CAPABILITIES`` only when both halves land.
TREE_MOVE_CAPABILITY: Final = "session-move-tree-v1"

#: Wire / journal keys (see the module docstring for the shapes).
MEMBERS_KEY: Final = "members"
LEFT_KEY: Final = "subagents_left"
ROSTER_KEY: Final = "subagent_roster"
DIGESTS_KEY: Final = "member_digests"
JOURNAL_MEMBERS_KEY: Final = "members"

#: Why one child cannot travel (it STAYS on the source, named in the receipt) ...
REASON_ID_EXISTS: Final = "id_exists"  # the destination already has that id
REASON_MISSING_TRANSCRIPT: Final = "missing_transcript"
REASON_TOO_LARGE: Final = "too_large"  # over SUBAGENT_MOVE_MAX_BYTES
REASON_NOT_OWNED: Final = (
    "not_owned"  # home_device elsewhere, tombstoned, or its own move in flight
)
#: ... and why the WHOLE move is refused for a session with children.
REASON_RUNNING: Final = "running"  # a subagent turn is in flight (busy / --queue waits)
REASON_DESTINATION_TOO_OLD: Final = "destination_too_old"  # no TREE_MOVE_CAPABILITY
REASON_KEEP_UNSUPPORTED: Final = "keep_unsupported"  # --keep (PR2)
REASON_RECALL_UNSUPPORTED: Final = "recall_unsupported"  # --to local (PR2)
REASON_REPLICA_UNSUPPORTED: Final = "replica_unsupported"  # --from-replica (PR2)

#: Child stays behind, move proceeds.
LEFT_REASONS: Final = frozenset(
    {REASON_ID_EXISTS, REASON_MISSING_TRANSCRIPT, REASON_TOO_LARGE, REASON_NOT_OWNED}
)
#: Whole move refused, nothing changed anywhere.
REFUSAL_REASONS: Final = frozenset(
    {
        REASON_RUNNING,
        REASON_DESTINATION_TOO_OLD,
        REASON_KEEP_UNSUPPORTED,
        REASON_RECALL_UNSUPPORTED,
        REASON_REPLICA_UNSUPPORTED,
    }
)
REASONS: Final = LEFT_REASONS | REFUSAL_REASONS

#: Per-child size cap. MEASURED, not guessed: real children ran 1-65 MB in the
#: brief's sample, and a read-only stat of one node's store (n=37 child dirs,
#: 2026-12-23) found median 1.6 MB, max 157.5 MB — almost all of it scratchpad.
#: 512 MiB is ~3x the observed max, so a real child is never refused for size,
#: while a runaway scratchpad cannot turn one move into an unbounded transfer.
SUBAGENT_MOVE_MAX_BYTES: Final = 512 * 1024 * 1024


# --------------------------------------------------------------------------- source


def enumerate_members(root: Path, session_id: str) -> list[str]:
    """The tree in BFS order, parent first: ``[session_id, child, grandchild, …]``.

    Union of ``workset.session_tree`` (read-only; lane/stop receipts) and every
    roster's ``records[].session_dir`` basename, walked recursively. The roster
    half is required: real lane/stop receipts live in the CHILD's directory and
    name the child itself, so the receipt walk alone returns ``[parent]`` on real
    data. Ids are validated with the move's own ``_validated_session_id`` rule;
    a roster entry naming an absent directory is still listed (it is reported as
    :data:`REASON_MISSING_TRANSCRIPT`, never dropped silently).
    """
    raise NotImplementedError


def check_members(
    server: "RelayServer", session_id: str, members: list[str]
) -> tuple[list[str], list[dict[str, str]]]:
    """Split children into ``(travelling, left)`` at prepare; no mutation.

    ``left`` rows are ``{"session_id", "reason"}`` with a reason in
    :data:`LEFT_REASONS`: not owned here (stamp home_device, tombstone, or its own
    pending-move entry), missing transcript, or over :data:`SUBAGENT_MOVE_MAX_BYTES`.
    A child whose runtime/lease is held is NOT left behind — it is a turn in
    flight and refuses the whole move (:data:`REASON_RUNNING`) through the
    parent's busy/``--queue`` path. The parent (``members[0]``) is never in
    either list.
    """
    raise NotImplementedError


def verify_digest_map(
    server: "RelayServer",
    entry: Mapping[str, Any],
    reported: Mapping[str, str],
) -> tuple[str, str] | None:
    """Commit-time check of every child before ANY source copy is removed.

    For each id in ``reported`` (the ready frame's :data:`DIGESTS_KEY`, parent
    excluded — the parent keeps its own check): the id must be one the journal
    offered, still owned here, no lease/runtime holder, unchanged ``plan_id``,
    complete (``sync.assert_complete``), and ``copy_content_digest`` equal to the
    reported value. Returns ``(code, sentence)`` for the first failure, else
    ``None``. Never mutates anything.
    """
    raise NotImplementedError


def commit_members(
    server: "RelayServer",
    session_id: str,
    entry: Mapping[str, Any],
    carried: list[str],
    *,
    to_device: str,
    network_id: str,
) -> None:
    """After the parent has been handed off: tombstone + remove every carried child.

    Children are removed only once the whole tree committed (the parent's
    hand-off is the commit point). Each child goes through the same hand-off
    and tombstone the parent does; a child whose directory cannot be removed is
    tombstoned and left with a handing-off journal entry so reconcile finishes it.
    Writes no stop receipt, cancels no job, never edits roster job state.
    """
    raise NotImplementedError


# ---------------------------------------------------------------------- destination


def _member_rows(prepared: Mapping[str, Any], session_id: str) -> list[Mapping[str, Any]]:
    """The CHILD rows of ``prepared[MEMBERS_KEY]``, every id validated; ``[]`` for none.

    A peer-supplied id becomes a path under ``network/staging`` and ``sessions/``, so
    each one goes through the parent's own validator (``_validated_session_id``) and
    nothing looser. A row that is not an object, a first row that is not the parent,
    a child that repeats the parent or another child: all are a malformed prepare,
    refused as ``bad_request`` before a byte is written (the caller rolls back the
    parent) — silently skipping them would let a hostile source shape what lands.
    """
    from local_operator.network import mobility

    rows = prepared.get(MEMBERS_KEY)
    if rows is None:
        return []
    if not isinstance(rows, list) or not rows:
        raise mobility._peer_error(
            "bad_request", "a tree move needs a list of members"
        )  # noqa: SLF001
    first = rows[0]
    if not isinstance(first, Mapping) or first.get("session_id") != session_id:
        raise mobility._peer_error(  # noqa: SLF001
            "bad_request", "a tree move must list the moving conversation first"
        )
    children: list[Mapping[str, Any]] = []
    seen = {session_id}
    for row in rows[1:]:
        if not isinstance(row, Mapping):
            raise mobility._peer_error(
                "bad_request", "a tree member must be an object"
            )  # noqa: SLF001
        child_id = mobility._validated_session_id(row.get("session_id"))  # noqa: SLF001
        if child_id in seen:
            raise mobility._peer_error(  # noqa: SLF001
                "bad_request", "a tree move lists the same conversation twice"
            )
        seen.add(child_id)
        children.append(row)
    return children


def _child_staging(server: "RelayServer", child_id: str) -> Path:
    """The child's staging dir, proven contained under ``network/staging``.

    The same containment ``_promote`` and ``_roll_back_destination`` enforce for the
    parent, checked BEFORE the copy writes into it: a symlinked ``staging`` component
    would otherwise turn the child's pull into a write outside the config root.
    """
    from local_operator.network import mobility
    from local_operator.network import sync as sync_mod

    staging = sync_mod.staging_dir(Path(server.root), child_id)
    checked = mobility._contained_handoff_path(  # noqa: SLF001
        Path(server.root),
        staging,
        parent_parts=("network", "staging"),
        leaf=child_id,
        create_parent=True,
    )
    if checked is None:
        raise mobility._peer_error(  # noqa: SLF001
            "unsafe_staging", mobility._UNSAFE_STAGING_REASON  # noqa: SLF001
        )
    return checked


def _id_exists(root: Path, child_id: str) -> bool:
    from local_operator.atomic_files import is_link

    target = Path(root) / "sessions" / child_id
    return is_link(target) or target.exists()


def stage_members(
    server: "RelayServer",
    session_id: str,
    prepared: Mapping[str, Any],
    **context: Any,
) -> tuple[dict[str, str], list[dict[str, str]]]:
    """Pull every child row of ``prepared[MEMBERS_KEY]`` into its own staging dir.

    Validates each id exactly as the parent's (``mobility._validated_session_id``)
    and keeps staging paths contained under ``network/staging``. A child whose id
    already exists here is declined (:data:`REASON_ID_EXISTS`). Applies the
    parent's arrival rules to each child (team check, stamp with the PARENT's
    ``unattended`` result as a ceiling). Returns ``({child_id: content_digest},
    left_rows)``; raises on any copy failure so the caller sweeps ALL staging.

    ``context`` (keyword-only, from ``_destination_move``): ``transport`` (its
    ``ask`` serves the child's ``net_sync`` plan/fetch exactly like the parent's),
    ``owner_device``, ``owner_name``, ``network_id``, ``lease_epoch``,
    ``unattended`` (the PARENT's stamped value — the ceiling) and ``parent_team``
    (the parent's ``move_team.check_arrival`` result).

    ON A RAISE, every child this call staged (including the one that failed) is
    already swept before the exception leaves: the caller only knows the map this
    function RETURNS, so a partial map dying with the frame would strand staging
    directories — and their handoff entries — nobody would ever name again.
    """
    from local_operator.network import mobility, move_team
    from local_operator.network import sync as sync_mod
    from local_operator.session.placement import (
        HANDOFF_PHASE_HANDING_OFF,
        MeshStamp,
        SessionPlacement,
        write_handoff_entry,
        write_stamp_into,
    )

    children = _member_rows(prepared, session_id)
    if not children:
        return {}, []
    root = Path(server.root)
    transport = context["transport"]
    owner_device = str(context.get("owner_device") or "")
    owner_name = str(context.get("owner_name") or "")
    network_id = str(context.get("network_id") or "")
    lease_epoch = str(context.get("lease_epoch") or "")
    # THE CEILING. A child's stamp never carries more unattended authority than the
    # parent's arrival got: the child is a delegate of the parent, so the parent's
    # verdict on this device bounds it. ``mesh.json`` is outside the copy set, so the
    # child has no carried value of its own to raise it with — only this one.
    ceiling = bool(context.get("unattended"))
    parent_team = context.get("parent_team")
    me = server.identity.device_id
    staged: dict[str, str] = {}
    left: list[dict[str, str]] = []
    attempted: list[str] = []
    try:
        for row in children:
            child_id = str(row["session_id"])
            if _id_exists(root, child_id):
                # Never a whole-move failure: the parent still moves, the child stays on
                # the source and is named in both receipts (the source keeps it intact).
                left.append({"session_id": child_id, "reason": REASON_ID_EXISTS})
                continue
            staging = _child_staging(server, child_id)
            attempted.append(child_id)
            sync_mod.sync_from(
                root,
                child_id,
                ask=transport.ask,
                owner_device=owner_device,
                into=staging,
                # The store root, as for the parent (see the M-1 note at that call).
                attachments_root=root,
                write_cursor=False,
                purpose="move",
            )
            binding = move_team.check_arrival(root, staging, row.get("team"))
            # Digest BEFORE the stamp and ready marker, like the parent: both names
            # are outside the digest, so the value is stable across both moments.
            digest = mobility._staging_content_digest(server, child_id, staging)  # noqa: SLF001
            write_stamp_into(
                staging,
                MeshStamp(
                    session_id=child_id,
                    network_id=network_id,
                    home_device=me,
                    placement=SessionPlacement(
                        mode="peer", network_id=network_id, home_device=me, stamp_revision=1
                    ),
                    origin={
                        "kind": "moved",
                        "source_device": owner_device,
                        "source_session_id": child_id,
                        "parent_session_id": session_id,
                        "moved_at": time.time(),
                        **({move_team.KEY: binding} if binding is not None else {}),
                    },
                    unattended=ceiling,
                ),
            )
            # The child's own rebind verdict, and the PARENT's as a ceiling: a parent
            # that arrives denied managed work cannot leave its delegates attached.
            move_team.mark_arrival_detached(staging, binding)
            move_team.mark_arrival_detached(staging, parent_team)
            # NO ``mark_session_origin`` here: the copied ``origin.json`` says
            # ``subagent``, and that is what keeps the child out of the user's picker
            # (``resume.is_user_origin``). Only the parent becomes ORIGIN_FORK.
            ready = {
                "version": 1,
                "lease_epoch": lease_epoch,
                "content_digest": digest,
                "plan_id": str(row.get("plan_id") or ""),
                "mode": "move",
                "owner_device": owner_device,
                "source_session_id": child_id,
                "parent_session_id": session_id,
                "archived": False,
                "promoted": False,
                "at": time.time(),
            }
            (staging / "ready.json").write_text(json.dumps(ready, sort_keys=True), "utf-8")
            # The child's id is in transit here too, with the parent's journal shape:
            # it fences an engage off the id until the promote, and it is what lets
            # the existing per-id recovery (``_reconcile_destination`` →
            # ``_finish_from_tombstone``, ``settle_promoted_handoff``, the staging GC
            # exemption) finish or roll back THIS member after a crash.
            write_handoff_entry(
                root,
                child_id,
                {
                    "role": "destination",
                    "phase": HANDOFF_PHASE_HANDING_OFF,
                    "from_device": owner_device,
                    "from_name": owner_name,
                    "to_device": me,
                    "lease_epoch": lease_epoch,
                    "mode": "move",
                    "parent_session_id": session_id,
                    "instance_id": str(server.instance_id),
                    "at": time.time(),
                },
            )
            staged[child_id] = digest
    except BaseException:
        roll_back_members(server, dict.fromkeys(attempted, ""))
        raise
    return staged, left


def verify_members(server: "RelayServer", staged: Mapping[str, str]) -> tuple[str, str] | None:
    """Re-derive every staged child's digest before promotion (``_verify_staging``).

    The parent's own last check, per child, plus the two facts the map adds: the
    ``ready.json`` digest must still be the one the ready frame reported (a marker
    rewritten in between would otherwise vouch for different bytes), and a
    transcript must be there in some physical form. Returns ``(code, sentence)``
    for the first failure, else ``None``; never mutates.
    """
    from local_operator.network import mobility
    from local_operator.network import sync as sync_mod
    from local_operator.session import compression

    root = Path(server.root)
    for child_id, reported in staged.items():
        staging = sync_mod.staging_dir(root, child_id)
        try:
            ready = json.loads((staging / "ready.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            ready = {}
        if not isinstance(ready, dict) or (reported and ready.get("content_digest") != reported):
            return (
                "digest_mismatch",
                f"the staged copy of subagent {child_id} lost the record of what was verified",
            )
        refusal = mobility._verify_staging(server, child_id, staging, ready)  # noqa: SLF001
        if refusal is not None:
            code, sentence = refusal
            return code, f"subagent {child_id}: {sentence}"
        if not compression.has_transcript(staging):
            return "digest_mismatch", f"the staged copy of subagent {child_id} has no transcript"
    return None


def promote_children(server: "RelayServer", staged: Mapping[str, str]) -> list[str]:
    """Promote children BEFORE the parent, so the parent never lists missing children.

    Returns the ids that landed in ``sessions/``.

    Each child goes through the parent's own ``_promote`` — one contained
    ``os.replace`` plus the same arrival rules (team re-check, origin-stamp
    downgrade, cwd record validation, ``carry.rewrite_host_cwd``,
    ``carry.attachment_resolution``, store marker, tombstone forget) — so a child
    can never be adopted under rules looser than its parent's. Idempotent: a child
    whose staging is gone and whose transcript is already in ``sessions/`` (an
    earlier attempt or a recovery landed it) counts as landed. A child that cannot
    land keeps its staging; its entry follows the parent's rule (kept only for a
    team refusal, which must keep runtime creation fenced off).
    """
    from local_operator.network import mobility
    from local_operator.network import sync as sync_mod
    from local_operator.session import compression
    from local_operator.session.placement import clear_handoff_entry

    root = Path(server.root)
    landed: list[str] = []
    for child_id in staged:
        staging = sync_mod.staging_dir(root, child_id)
        target = root / "sessions" / child_id
        if not staging.exists() and compression.has_transcript(target):
            mobility.settle_promoted_handoff(root, child_id)
            landed.append(child_id)
            continue
        try:
            outcome = mobility._promote(server, staging, child_id)  # noqa: SLF001
        finally:
            mobility.settle_promoted_handoff(root, child_id)
        if outcome.ok:
            clear_handoff_entry(root, child_id)
            landed.append(child_id)
            continue
        if not outcome.team_refusal:
            clear_handoff_entry(root, child_id)
        logger.warning(
            "tree_move: subagent %s could not be adopted; its copy stays staged", child_id
        )
    return landed


def filter_roster(
    roster: Mapping[str, Any] | None, carried: list[str], sessions_root: Path
) -> dict[str, Any] | None:
    """The parent's roster limited to ``carried`` children, ``session_dir`` rewritten.

    Records whose ``session_dir`` basename is not a carried (validated) id are
    dropped together with their ``jobs`` rows; each kept ``session_dir`` becomes
    ``sessions_root / <child_id>`` because comms resumes a child from that path.

    ``None`` when nothing is left to carry (or the input is not a roster): writing an
    empty roster would claim a history the parent never had here. Idempotent — a
    rewritten ``session_dir`` keeps its basename — so the recovery path can filter
    the staged copy again to what actually landed. ``accounting`` travels whole: it
    is the parent's spend, which happened whether or not a child travelled.
    """
    from local_operator.network.store import safe_component
    from local_operator.network.types import MeshRefusal

    if not isinstance(roster, Mapping):
        return None
    records = roster.get("records")
    jobs = roster.get("jobs")
    if not isinstance(records, list) or not isinstance(jobs, list):
        return None
    wanted = set(carried)
    kept_records: list[dict[str, Any]] = []
    job_ids: set[str] = set()
    for record in records:
        if not isinstance(record, Mapping) or not record.get("session_dir"):
            continue
        # PurePath's basename for BOTH separators: the source may be Windows.
        raw = str(record["session_dir"]).replace("\\", "/").rstrip("/")
        try:
            child_id = safe_component(raw.rsplit("/", 1)[-1])
        except MeshRefusal:
            continue
        if child_id not in wanted:
            continue
        kept = dict(record)
        kept["session_dir"] = str(Path(sessions_root) / child_id)
        kept_records.append(kept)
        job_ids.add(str(record.get("job_id") or ""))
        job_ids.update(str(alias) for alias in record.get("attempt_aliases") or () if alias)
    job_ids.discard("")
    if not kept_records:
        return None
    out = dict(roster)
    out["records"] = kept_records
    out["jobs"] = [
        job for job in jobs if isinstance(job, Mapping) and str(job.get("id")) in job_ids
    ]
    return out


def write_roster(staging: Path, roster: Mapping[str, Any] | None) -> None:
    """Write (or remove) the filtered roster in the parent's STAGING directory.

    Into staging, before the parent's single ``os.replace``, so the parent never
    appears with a roster naming children that are not here. The roster is outside
    every content digest (it is in ``sync.EXCLUDED_ENTRIES``, and the copy set
    still excludes it for every other copy), so writing it never disturbs the
    digest the source committed on or the re-hash ``_verify_staging`` runs.
    """
    from local_operator.atomic_files import atomic_write_text
    from local_operator.session.roster_sidecar import SUBAGENT_ROSTER_SIDECAR

    path = Path(staging) / SUBAGENT_ROSTER_SIDECAR
    if roster is None:
        path.unlink(missing_ok=True)
        return
    atomic_write_text(path, json.dumps(roster, sort_keys=True))


def adopt_members(
    server: "RelayServer", parent_staging: Path, members: Mapping[str, str]
) -> tuple[list[str], tuple[str, str] | None]:
    """Verify, then promote, every staged child; then trim the parent's roster to them.

    The ONE sequence both the live path and crash recovery (``_finish_from_tombstone``)
    run before the parent's promote, so the two cannot drift. A child already in
    ``sessions/`` with no staging left counts as landed (recovery re-entry). A failed
    verification refuses before ANY child is promoted, keeping every staging dir: the
    source may already have committed, so those bytes may be the only copy.
    """
    from local_operator.network import sync as sync_mod
    from local_operator.session import compression
    from local_operator.session.roster_sidecar import SUBAGENT_ROSTER_SIDECAR

    root = Path(server.root)
    pending: dict[str, str] = {}
    for child_id in members:
        if sync_mod.staging_dir(root, child_id).exists() or not compression.has_transcript(
            root / "sessions" / child_id
        ):
            pending[child_id] = members[child_id]
    refusal = verify_members(server, pending)
    if refusal is not None:
        return [], refusal
    landed = [child for child in members if child not in pending]
    landed += promote_children(server, pending)
    if set(landed) != set(members):
        # A child that could not land must not be named by the parent's roster: hub
        # resume would point at a directory that is not this child's conversation.
        try:
            current = json.loads(
                (Path(parent_staging) / SUBAGENT_ROSTER_SIDECAR).read_text(encoding="utf-8")
            )
        except (OSError, ValueError):
            current = None
        write_roster(parent_staging, filter_roster(current, landed, root / "sessions"))
    return landed, None


def roll_back_members(server: "RelayServer", staged: Mapping[str, Any]) -> None:
    """Sweep every child staging dir (contained paths only); used on any failure.

    Through ``_roll_back_destination`` per child: the same containment check, the
    same handoff-entry clear, the same audit row as the parent's sweep. Unsafe ids
    are skipped there (logged), never resolved into a path.
    """
    from local_operator.network import mobility
    from local_operator.network import sync as sync_mod
    from local_operator.network.types import MeshRefusal

    for child_id in staged:
        try:
            staging = sync_mod.staging_dir(Path(server.root), child_id)
        except (MeshRefusal, sync_mod.SyncRefused, ValueError):
            logger.error("tree_move: refusing to sweep an unsafe member id")
            continue
        if not staging.exists():
            continue
        mobility._roll_back_destination(server, child_id, staging)  # noqa: SLF001
