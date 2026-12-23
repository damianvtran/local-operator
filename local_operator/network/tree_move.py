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
import os
import re
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final, Mapping, Sequence

logger = logging.getLogger(__name__)

if TYPE_CHECKING:  # pragma: no cover - typing only
    from local_operator.network.relay import RelayServer

#: Spelled once here; ``wire.SESSION_MOVE_TREE_V1`` is the same literal (pinned by a
#: test). Advertised in ``wire.LINK_CAPABILITIES`` only when both halves land.
TREE_MOVE_CAPABILITY: Final = "session-move-tree-v1"

#: Wire / journal keys (see the module docstring for the shapes).
MEMBERS_KEY: Final = "members"
LEFT_KEY: Final = "subagents_left"
ROSTER_KEY: Final = "subagent_roster"
DIGESTS_KEY: Final = "member_digests"
JOURNAL_MEMBERS_KEY: Final = "members"
#: Journal key, set when the parent advances to handing-off: the children the
#: destination staged (the ready map's keys minus the parent) — the ones commit removes.
CARRIED_KEY: Final = "carried"
#: Per-child journal entry key naming the parent whose fate decides the child's.
TREE_ROOT_KEY: Final = "tree_root"
#: Prepare-frame key a new destination sets on a RECALL (``--to local``), so a
#: source holding children can refuse it (PR2 carries the tree that way too).
RECALL_KEY: Final = "tree_recall"
#: Dry-run answer key (``preview_block``) and receipt carry key (``notice_lines``).
PREVIEW_KEY: Final = "subagents"
#: Its value is ``"\n".join(notice_lines(...))`` (the CLI's ``_carry_lines`` prints strings).
NOTICE_CARRY_KEY: Final = "subagents_notice"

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

#: Bound on one walk (``workset._MAX_TREE_SESSIONS`` is the same order): the most
#: children seen on a real parent is 46; a corrupt roster must not make a prepare
#: walk the whole store.
MAX_TREE_MEMBERS: Final = 256

_ROSTER_NAME: Final = "subagent-roster.v1.json"  # == roster_sidecar.SUBAGENT_ROSTER_SIDECAR
#: The move's id rule for children read from LOCAL rosters (the wire side reuses
#: ``mobility._validated_session_id``); same shape ``workset.session_tree`` accepts.
_CHILD_ID: Final = re.compile(r"[A-Za-z0-9_-]{1,128}")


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
    from local_operator.network import workset

    sessions = Path(root) / "sessions"
    members: list[str] = [session_id]
    queue = [session_id]
    while queue and len(members) < MAX_TREE_MEMBERS:
        current = queue.pop(0)
        found: list[str] = []
        try:
            # Read-only; returns [current, …receipt-named descendants present here].
            found.extend(workset.session_tree(Path(root), current)[1:])
        except Exception:  # noqa: BLE001 — the roster half still answers
            logger.debug("tree move: receipt walk failed for %s", current, exc_info=True)
        found.extend(_roster_child_ids(sessions / current))
        for child in found:
            if child not in members and len(members) < MAX_TREE_MEMBERS:
                members.append(child)
                queue.append(child)
    return members


def _read_roster(directory: Path) -> dict[str, Any] | None:
    try:
        raw = json.loads((directory / _ROSTER_NAME).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return raw if isinstance(raw, dict) else None


def _roster_child_ids(directory: Path) -> list[str]:
    """Children named by ``directory``'s roster records (basename of ``session_dir``)."""
    roster = _read_roster(directory)
    records = roster.get("records") if roster else None
    out: list[str] = []
    for record in records if isinstance(records, list) else []:
        raw = record.get("session_dir") if isinstance(record, dict) else None
        if not isinstance(raw, str) or not raw:
            continue
        child = os.path.basename(raw.rstrip("/\\"))
        if _CHILD_ID.fullmatch(child) and child != directory.name and child not in out:
            out.append(child)
    return out


def _dir_bytes(directory: Path, cap: int) -> int:
    """Bytes under ``directory`` (lstat, symlinks never followed), stopping past ``cap``."""
    total = 0
    for top, dirs, files in os.walk(directory, followlinks=False):
        for name in files:
            try:
                total += os.lstat(os.path.join(top, name)).st_size
            except OSError:
                continue
            if total > cap:
                return total
        dirs[:] = [d for d in dirs if not os.path.islink(os.path.join(top, d))]
    return total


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
    from local_operator.network import mobility
    from local_operator.session import compression
    from local_operator.session.placement import handoff_in_flight

    root = Path(server.root)
    travelling: list[str] = []
    left: list[dict[str, str]] = []
    for child in members[1:]:
        directory = root / "sessions" / child
        try:
            pending = handoff_in_flight(root, child)
        except Exception:  # noqa: BLE001 — unreadable journal: not ours to hand away
            pending = {"phase": "unknown"}
        if directory.is_dir() and (
            pending
            or mobility._tombstone(root, child)
            or not mobility._owned_here(server, child)  # noqa: SLF001
        ):
            left.append({"session_id": child, "reason": REASON_NOT_OWNED})
        elif not directory.is_dir() or not compression.has_transcript(directory):
            left.append({"session_id": child, "reason": REASON_MISSING_TRANSCRIPT})
        elif _dir_bytes(directory, SUBAGENT_MOVE_MAX_BYTES) > SUBAGENT_MOVE_MAX_BYTES:
            left.append({"session_id": child, "reason": REASON_TOO_LARGE})
        else:
            travelling.append(child)
    return travelling, left


def running_member(root: Path, children: list[str]) -> tuple[str, dict[str, Any]] | None:
    """The first travelling child that is a turn in flight, with its quiesce outcome.

    Uses the PARENT's own quiesce primitive (``mobility._retire_local_runtime``): no
    record and no lease is ``cold``; an idle standalone runtime retires exactly as
    the parent's does; anything else (``busy``/``viewed``/``too_old``) is a turn in
    flight. In-process children never get here as running — they make the parent's
    ``is_busy()`` true, so the parent's own retire already refused. Nothing here
    writes a stop receipt, cancels a job or edits the roster.
    """
    from local_operator.network import mobility

    for child in children:
        outcome = mobility._retire_local_runtime(Path(root), child)  # noqa: SLF001
        if outcome["result"] not in ("retired", "cold"):
            return child, dict(outcome)
    return None


def writer_present(root: Path, session_id: str) -> bool:
    """Whether any child of ``session_id``'s tree has a runtime record or a held lease.

    The ``--queue`` driver waits on this exactly as it waits on the parent's lease
    (``move_queue.drive``): a running child is a turn in flight, never a reason to
    fail the queued move. Fails closed (an unreadable lease reads as held).
    """
    from local_operator.mobile.attach_client import find_runtime_record
    from local_operator.network import mobility

    for child in enumerate_members(Path(root), session_id)[1:]:
        if not (Path(root) / "sessions" / child).is_dir():
            continue
        try:
            record, pid = find_runtime_record(Path(root), child)
            if record is not None or mobility._lease_refusal(
                Path(root), child, pid
            ):  # noqa: SLF001
                return True
        except Exception:  # noqa: BLE001 — fail closed
            return True
    return False


def prepare_children(
    root: Path, children: list[str], left: list[dict[str, str]]
) -> dict[str, dict[str, str]]:
    """Restore each child's transcript to plain form and record its plan id.

    The same restore the parent gets before anything is digested or served
    (``sync.restore_transcript``), so ``net_sync`` serves the child's plain bytes.
    Returns the journal's :data:`JOURNAL_MEMBERS_KEY` value. A child whose archive
    cannot be decoded stays behind as :data:`REASON_MISSING_TRANSCRIPT` (appended
    to ``left``): its readable transcript is missing, and it is named, not dropped.
    """
    from local_operator.network import sync as sync_mod

    out: dict[str, dict[str, str]] = {}
    for child in children:
        directory = Path(root) / "sessions" / child
        if not sync_mod.restore_transcript(directory):
            left.append({"session_id": child, "reason": REASON_MISSING_TRANSCRIPT})
            continue
        out[child] = {"plan_id": _plan_id(Path(root), child)}
    return out


def _plan_id(root: Path, session_id: str) -> str:
    from local_operator.network import sync as sync_mod

    return sync_mod.plan_id(
        root,
        session_id,
        attachments_dir=root / "attachments",
        whole_transcript=sync_mod.whole_transcript_for(sync_mod.COPY_PURPOSE_MOVE),
    )


def source_rows(
    root: Path,
    session_id: str,
    parent_plan_id: str,
    journal_members: Mapping[str, Mapping[str, str]],
    left: list[dict[str, str]],
) -> dict[str, Any]:
    """The prepare answer's tree keys (see the module docstring)."""
    from local_operator.network import move_team

    rows: list[dict[str, Any]] = [{"session_id": session_id, "plan_id": parent_plan_id}]
    for child, facts in journal_members.items():
        try:
            team = move_team.source_offer(root, root / "sessions" / child, supported=True)
        except move_team.TeamIdentityRefused:
            team = None
        rows.append({"session_id": child, "plan_id": str(facts.get("plan_id") or ""), "team": team})
    return {
        MEMBERS_KEY: rows,
        LEFT_KEY: list(left),
        ROSTER_KEY: source_roster(root / "sessions" / session_id, list(journal_members)),
    }


def source_roster(parent_dir: Path, travelling: list[str]) -> dict[str, Any] | None:
    """The parent's roster pre-filtered to ``travelling`` (``session_dir`` untouched;
    the destination rewrites it). ``None`` when the parent has no roster."""
    roster = _read_roster(parent_dir)
    if roster is None:
        return None
    keep = set(travelling)
    records = [
        r
        for r in roster.get("records") or []
        if isinstance(r, dict)
        and isinstance(r.get("session_dir"), str)
        and os.path.basename(str(r["session_dir"]).rstrip("/\\")) in keep
    ]
    job_ids: set[str] = set()
    for record in records:
        job_ids.add(str(record.get("job_id") or ""))
        job_ids.update(str(a) for a in record.get("attempt_aliases") or [])
    jobs = [
        j
        for j in roster.get("jobs") or []
        if isinstance(j, dict)
        and (str(j.get("id") or "") in job_ids or str(j.get("logical_id") or "") in keep)
    ]
    return {**roster, "records": records, "jobs": jobs}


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
    from local_operator.mobile.attach_client import find_runtime_record
    from local_operator.network import mobility
    from local_operator.network import sync as sync_mod

    root = Path(server.root)
    offered = entry.get(JOURNAL_MEMBERS_KEY) or {}
    if not isinstance(offered, Mapping):
        offered = {}
    for child, digest in reported.items():
        facts = offered.get(child)
        if not isinstance(facts, Mapping):
            return "digest_mismatch", _t_refusal("unknown_member", child)
        directory = root / "sessions" / child
        if (
            not directory.is_dir()
            or mobility._tombstone(root, child)
            or not mobility._owned_here(server, child)
        ):  # noqa: SLF001
            return "not_owner", _t_refusal("member_changed", child)
        record, pid = find_runtime_record(root, child)
        busy = mobility._lease_refusal(root, child, pid)  # noqa: SLF001
        if record is not None or busy:
            return "busy", _t_refusal("member_busy", child)
        if _plan_id(root, child) != str(facts.get("plan_id") or ""):
            return "digest_mismatch", _t_refusal("member_changed", child)
        try:
            sync_mod.assert_complete(directory)
        except sync_mod.SyncRefused as incomplete:
            return incomplete.code, incomplete.message
        expected = sync_mod.copy_content_digest(directory, child, root / "attachments")
        if not digest or str(digest) != expected:
            return "digest_mismatch", _t_refusal("member_digest", child)
    return None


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
    from local_operator.network import mobility
    from local_operator.session.placement import (
        HANDOFF_PHASE_HANDING_OFF,
        write_handoff_entry,
    )

    root = Path(server.root)
    device_name = server._member_name(to_device)  # noqa: SLF001
    for child in carried:
        child_entry = {
            "role": "source",
            "phase": HANDOFF_PHASE_HANDING_OFF,
            "to_device": to_device,
            "to_name": device_name,
            "network_id": network_id,
            "lease_epoch": str(entry.get("lease_epoch") or ""),
            "mode": "move",
            TREE_ROOT_KEY: session_id,
            "instance_id": str(entry.get("instance_id") or ""),
            "at": time.time(),
        }
        result = mobility._complete_handoff(root, child, child_entry)  # noqa: SLF001
        if result.get("action") == "rolled_back":
            # Past the tree's commit point a child can never roll back: the
            # destination already holds it. Tombstone it so the id is governed,
            # and leave a handing-off entry so reconcile's tombstone+directory
            # branch removes the directory later (§6.5).
            mobility._settle_source_commit(  # noqa: SLF001
                root, child, device_id=to_device, device_name=device_name, network_id=network_id
            )
            write_handoff_entry(root, child, child_entry)
            logger.warning("tree move: %s stayed on disk after commit; reconcile removes it", child)


def write_member_entries(root: Path, session_id: str, entry: Mapping[str, Any]) -> None:
    """Journal every carried child as handing-off under the parent (crash recovery).

    Written right after the parent's own entry advances to handing-off, so a crash
    anywhere later leaves every member named on disk. :func:`resolve_member_entry`
    decides each one from the PARENT's fate.
    """
    from local_operator.session.placement import (
        HANDOFF_PHASE_HANDING_OFF,
        write_handoff_entry,
    )

    for child in entry.get(CARRIED_KEY) or []:
        write_handoff_entry(
            root,
            str(child),
            {
                "role": "source",
                "phase": HANDOFF_PHASE_HANDING_OFF,
                "to_device": str(entry.get("to_device") or ""),
                "to_name": str(entry.get("to_name") or ""),
                "network_id": str(entry.get("network_id") or ""),
                "lease_epoch": str(entry.get("lease_epoch") or ""),
                "mode": "move",
                TREE_ROOT_KEY: session_id,
                "instance_id": str(entry.get("instance_id") or ""),
                "at": time.time(),
            },
        )


def clear_member_entries(root: Path, entry: Mapping[str, Any]) -> None:
    """Roll back: drop every child's handing-off entry (nothing was removed)."""
    from local_operator.session.placement import clear_handoff_entry

    for child in entry.get(CARRIED_KEY) or []:
        clear_handoff_entry(root, str(child))


def resolve_member_entry(root: Path, child: str, entry: Mapping[str, Any]) -> dict[str, Any] | None:
    """Reconcile one child entry from its PARENT's fate; ``None`` = not a tree member.

    Parent entry still journaled → wait (the parent's reconcile runs first). Parent
    tombstoned (committed) → finish the child's hand-off. Parent neither (rolled
    back, directory still here) → clear the child's entry; nothing was removed.
    """
    from local_operator.network import mobility
    from local_operator.session.placement import clear_handoff_entry, handoff_in_flight

    parent = str(entry.get(TREE_ROOT_KEY) or "")
    if not parent:
        return None
    try:
        if handoff_in_flight(root, parent):
            return {"session_id": child, "action": "waiting_on_parent", "phase": entry.get("phase")}
    except Exception:  # noqa: BLE001 — unreadable: wait, never guess
        return {"session_id": child, "action": "waiting_on_parent", "phase": entry.get("phase")}
    if mobility._tombstone(root, parent):  # noqa: SLF001
        if mobility._tombstone(root, child):  # noqa: SLF001
            return mobility._reconcile_source_one(
                root, child, dict(entry), server=None
            )  # noqa: SLF001
        result = mobility._complete_handoff(root, child, dict(entry))  # noqa: SLF001
        if result.get("action") == "rolled_back":
            mobility._settle_source_commit(  # noqa: SLF001
                root,
                child,
                device_id=str(entry.get("to_device") or ""),
                device_name=str(entry.get("to_name") or ""),
                network_id=str(entry.get("network_id") or ""),
            )
        return result
    clear_handoff_entry(root, child)
    return {"session_id": child, "action": "rolled_back", "phase": "prepared"}


def resolve_carried(root: Path, entry: Mapping[str, Any]) -> list[dict[str, Any]]:
    """After the parent's reconcile: decide every carried child's journal entry."""
    from local_operator.session.placement import handoff_in_flight

    out: list[dict[str, Any]] = []
    for child in entry.get(CARRIED_KEY) or []:
        try:
            child_entry = handoff_in_flight(root, str(child))
        except Exception:  # noqa: BLE001 — the next reconcile retries
            continue
        if child_entry and child_entry.get(TREE_ROOT_KEY):
            result = resolve_member_entry(root, str(child), child_entry)
            if result is not None:
                out.append(result)
    return out


# ---------------------------------------------------------------------- copy


def missing_map_sentence() -> str:
    from local_operator.i18n.keys import network_move_tree as keys
    from local_operator.i18n.text import tr

    return tr("network.move_tree")(keys.missing_map())


def _t_refusal(key: str, child: str = "", **extra: Any) -> str:
    from local_operator.i18n.keys import network_move_tree as keys
    from local_operator.i18n.text import tr

    return tr("network.move_tree")(getattr(keys, key)(session=child, **extra))


def refusal_sentence(reason: str, *, count: int, device: str) -> str:
    """The whole-move refusal for a session WITH subagents (reason in REFUSAL_REASONS)."""
    from local_operator.i18n.keys import network_move_tree as keys
    from local_operator.i18n.text import tr

    return tr("network.move_tree")(getattr(keys, f"refused_{reason}")(count=count, device=device))


def running_sentence(child: str, cause: str) -> str:
    return _t_refusal("member_running", child, cause=cause)


def left_lines(rows: Sequence[Mapping[str, Any]], *, device: str) -> list[str]:
    """One sentence per child that stays on ``device``, naming it and why."""
    from local_operator.i18n.keys import network_move_tree as keys
    from local_operator.i18n.text import tr

    out: list[str] = []
    for row in rows:
        reason = str(row.get("reason") or "")
        if reason not in LEFT_REASONS:
            continue
        out.append(
            tr("network.move_tree")(
                getattr(keys, f"left_{reason}")(
                    session=str(row.get("session_id") or ""),
                    device=device,
                    **(
                        {"limit": f"{SUBAGENT_MOVE_MAX_BYTES // (1024 * 1024)} MiB"}
                        if reason == REASON_TOO_LARGE
                        else {}
                    ),
                )
            )
        )
    return out


def notice_lines(
    travelled: int, left: Sequence[Mapping[str, Any]], *, to: str, source: str
) -> list[str]:
    """The preview/receipt lines: how many subagents travel to ``to``, then one line
    per child that stays on ``source`` and why. Empty for a childless session."""
    lines = [travelled_line(travelled, device=to)] if travelled else []
    return lines + left_lines(left, device=source)


def preview_block(server: "RelayServer", session_id: str, *, to: str) -> dict[str, Any] | None:
    """The ``--dry-run`` answer's :data:`PREVIEW_KEY` block (offload; source is local).

    Read-only: the same enumeration and classification the prepare runs, without
    the quiesce. A child whose id already exists on the destination can only be
    named by the destination, so the receipt (not the preview) reports that case.
    """
    members = enumerate_members(Path(server.root), session_id)
    if len(members) < 2:
        return None
    travelling, left = check_members(server, session_id, members)
    source = str(server._own_label())  # noqa: SLF001
    return {
        "travelling": travelling,
        "left": left,
        "lines": notice_lines(len(travelling), left, to=to, source=source),
    }


def travelled_line(count: int, *, device: str) -> str:
    from local_operator.i18n.keys import network_move_tree as keys
    from local_operator.i18n.text import tr

    return tr("network.move_tree")(keys.travelled(count=count, device=device))


# ---------------------------------------------------------------------- destination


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
    """
    raise NotImplementedError


def verify_members(server: "RelayServer", staged: Mapping[str, str]) -> tuple[str, str] | None:
    """Re-derive every staged child's digest before promotion (``_verify_staging``)."""
    raise NotImplementedError


def promote_children(server: "RelayServer", staged: Mapping[str, str]) -> list[str]:
    """Promote children BEFORE the parent, so the parent never lists missing children.

    Returns the ids that landed in ``sessions/``.
    """
    raise NotImplementedError


def filter_roster(
    roster: Mapping[str, Any] | None, carried: list[str], sessions_root: Path
) -> dict[str, Any] | None:
    """The parent's roster limited to ``carried`` children, ``session_dir`` rewritten.

    Records whose ``session_dir`` basename is not a carried (validated) id are
    dropped together with their ``jobs`` rows; each kept ``session_dir`` becomes
    ``sessions_root / <child_id>`` because comms resumes a child from that path.
    """
    raise NotImplementedError


def roll_back_members(server: "RelayServer", staged: Mapping[str, Any]) -> None:
    """Sweep every child staging dir (contained paths only); used on any failure."""
    raise NotImplementedError
