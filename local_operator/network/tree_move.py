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

from pathlib import Path
from typing import TYPE_CHECKING, Any, Final, Mapping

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

#: Why one child cannot travel (it STAYS on the source, named in the receipt) ...
REASON_ID_EXISTS: Final = "id_exists"  # the destination already has that id
REASON_MISSING_TRANSCRIPT: Final = "missing_transcript"
REASON_TOO_LARGE: Final = "too_large"  # over SUBAGENT_MOVE_MAX_BYTES
REASON_NOT_OWNED: Final = "not_owned"  # home_device elsewhere, tombstoned, or its own move in flight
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


#: TEST-ONLY fault hook for the two-relay rig (``scripts/qa/tree_move_two_relays.py``).
#: WHY: "a copy fails half-way through the tree" is the one failure the transaction
#: exists for (A must stay byte-identical, B must keep no member and no staging
#: residue), and no real fault can be timed to land between two children from
#: outside. Inert unless this variable is set to a positive integer in the
#: DESTINATION relay's own environment; a ``lop`` parent never exports it.
TEST_FAULT_ENV: Final = "LOP_TEST_TREE_MOVE_FAIL_AFTER"


def maybe_inject_stage_fault(staged_count: int) -> None:
    """Raise once ``staged_count`` children are staged, if :data:`TEST_FAULT_ENV` asks.

    ``stage_members`` calls this after EACH child it stages, so the raise takes the
    same path a real copy failure does (the caller sweeps all staging).
    """
    import os

    raw = os.environ.get(TEST_FAULT_ENV, "")
    if raw.isdigit() and int(raw) > 0 and staged_count >= int(raw):
        raise OSError(f"{TEST_FAULT_ENV}={raw}: injected staging fault after {staged_count}")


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
