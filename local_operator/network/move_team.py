"""Bind a moved session's named attachment to a definition, not to a registry key.

A source supplies only an expectation. The destination never installs a team
from the move payload or uses it to configure the runtime: only its own loaded
team can satisfy the comparison, and the runtime attaches that same object.
"""

from __future__ import annotations

import json
import logging
import os
import re
import stat
from dataclasses import asdict, dataclass
from dataclasses import field as dataclass_field
from dataclasses import replace
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import TYPE_CHECKING, Any, Literal

from local_operator.atomic_files import stat_is_link
from local_operator.i18n.keys import wire_teams_effective as keys
from local_operator.i18n.messages import render_resolved

if TYPE_CHECKING:
    from local_operator.agent_profiles import AgentProfile
    from local_operator.network.team_follow_adoption import FollowOffer
    from local_operator.resume import SessionAttachment
    from local_operator.teams import Team, TeamRegistry

KEY = "team_identity"
# Earlier readers do not enforce the delegation ceiling. Never hand them an
# attachment, even when the top-level team and manager would match.
CAPABILITY = "authority-ceiling-v2"
CODE = "team_definition_unavailable"
LOCAL_BINDING_NAME = "local-team-binding.json"
_PROSE_OWNER_SESSION_ID = "prose_owner_session_id"
_REAUTHORIZE = {"reauthorize": True}
_UNREADABLE_STAMP = object()

logger = logging.getLogger(__name__)


#: Record ``kind`` of a roster member that names no registered profile,
#: specialist or packaged seed. See ``_role_authority``.
PLAIN_ROLE = "plain"
#: Record of a ``team:`` slot naming no team. Empty strings never equal a real
#: id or digest, so an absent record can never pass for a present one.
_ABSENT_TEAM: dict[str, str] = {"id": "", "digest": "", "structure": ""}


@dataclass(frozen=True)
class PendingLocalInstructions:
    """The exact local binding compared before compatible definitions were visible."""

    team: str
    binding: dict[str, Any]
    generation: tuple[int, ...] | None
    roster: bool = False


TeamRestoreReason = Literal[
    "team_definition_changed", "team_definition_missing", "team_authority_missing"
]


@dataclass(frozen=True)
class TeamRestoreRevision:
    """Local display evidence for a refusal caused by the root team's revision."""

    name: str
    team_id: str
    pinned_digest: str
    compared_digest: str


class TeamIdentityRefused(ValueError):
    code = CODE
    #: Typed restore cause. Declared here because later code assigns string
    #: literals to it; without the declaration the checker widens it to ``str``.
    restore_reason: TeamRestoreReason | None = None
    pending_local_instructions: PendingLocalInstructions | None = None
    restore_revision: TeamRestoreRevision | None = None
    #: True only for a local re-derivation refused because the current
    #: definition WIDENS the recorded one (move_team "Local re-derivation").
    #: Its text names what widened and the repair, and is built from local
    #: definition names only, so the session may carry it to the admission
    #: refusal every surface shows (``AttachmentUnavailable.detail``).
    widening: bool = False
    #: Set only for a binding enrolled in team follow (slice 1B): ``pending``
    #: waits for a verified update, ``refused`` means the chain or its pinned
    #: HEAD can no longer be verified. Kept apart from ``restore_reason`` so the
    #: #4939 legacy copy and the #4605 exact-move wait are untouched.
    follow_state: Literal["pending", "refused"] | None = None

    def __init__(
        self, name: str, authority: str = "", *, restore_reason: TeamRestoreReason | None = None
    ) -> None:
        self.restore_reason = restore_reason
        # Journal names are hints, not trusted display text or shell arguments.
        from local_operator.teams import validate_team_name

        self.display_name = ""
        try:
            # Bare /team clear and /team none detach; never suggest those
            # commands for a team whose valid name happens to be a verb.
            if name.lower() not in {"clear", "none"} and validate_team_name(name) == name:
                self.display_name = name
        except ValueError:
            pass
        # The expected definition was not found under this name. This is also
        # true of a conflict; the name alone is not a candidate for attachment.
        message = render_resolved(keys.team_missing(role=name))
        super().__init__(f"{name}: {authority}" if authority else message)


class _DefinitionNotLoaded(TeamIdentityRefused):
    def __init__(self, team: str, subject: str) -> None:
        super().__init__(team, f"{subject} is unavailable")
        self.team = team
        self.subject = subject
        # Supplied only by the bound restore that actually read this record.
        self.binding: dict[str, Any] | None = None


class TeamDefinitionsPending(TeamIdentityRefused):
    """Independent reconciliation can supply a missing destination definition."""

    code = "team_definitions_pending"

    def __init__(self, missing: _DefinitionNotLoaded) -> None:
        super().__init__(
            missing.team,
            # i18n: ignore technical diagnostic carried verbatim by the relay protocol
            f"{missing.subject} is not available yet; retry after definitions sync",
        )


class UnboundAttachmentUnreadable(TeamIdentityRefused):
    """History can open, but no attachment can be restored from this evidence."""


def _digest(team: Team, *, structure_only: bool = False) -> str:
    from local_operator.network.definitions import digest_of

    # Identity is compared separately so a later hop can refresh the revision.
    # Local display/address aliases are not part of that revision. Compare the
    # full hydrated briefs (not a transport-truncated projection) and include
    # the manager, roster and other definition fields.
    exclude = {"id", "created_date", "label", "aliases"}
    if structure_only:
        # After admission, the same locally identified team may edit its briefs
        # without reauthorizing its roster, manager or execution overrides.
        exclude.update({"instructions", "project", "description"})
    return digest_of(team.model_dump(mode="json", exclude=exclude))


def _resolve(registry: TeamRegistry, name: str) -> Team | None:
    try:
        team = registry.get_team_by_name(name, require_loaded=True)
    except Exception as error:  # noqa: BLE001 — an unreadable registry cannot authorize a team
        raise TeamIdentityRefused(name, "team definition is unavailable") from error
    if team is not None and team.name.casefold() != name.casefold():
        raise TeamIdentityRefused(name, "a team alias does not establish identity")
    return team


def _local_binding(directory: Path) -> Any:
    from local_operator.session.placement import MESH_STAMP_NAME, MeshStamp

    # A local fork can inherit the comparison without inheriting ownership.
    # Explicit local attach may also supersede an inherited binding. Neither
    # journal is admitted from a peer's copy set.
    try:
        record = json.loads((directory / LOCAL_BINDING_NAME).read_text("utf-8"))
    except FileNotFoundError:
        pass
    except (OSError, ValueError):
        return _UNREADABLE_STAMP
    else:
        if isinstance(record, dict) and set(record) == {KEY} and isinstance(record[KEY], dict):
            return record[KEY]
        return _UNREADABLE_STAMP

    # mesh.json is destination-authored, not in the network copy set. In
    # particular, an attachment sidecar supplied by a peer cannot set this key.
    try:
        raw = json.loads((directory / MESH_STAMP_NAME).read_text("utf-8"))
        if isinstance(raw, dict) and "origin" in raw and not isinstance(raw["origin"], dict):
            return _UNREADABLE_STAMP
        stamp = MeshStamp.from_json(raw)
    except FileNotFoundError:
        return None
    except (OSError, TypeError, ValueError):
        # A legible legacy record may be unbound. A broken record is not
        # evidence that a previously bound attachment was ever unbound.
        return _UNREADABLE_STAMP
    if stamp is None:
        return _UNREADABLE_STAMP
    if KEY not in stamp.origin:
        return None
    value = stamp.origin[KEY]
    return value if isinstance(value, dict) else _UNREADABLE_STAMP


def _write_local_binding(directory: Path, binding: Any) -> None:
    # Use an atomic local-only write so an interrupted explicit choice never
    # leaves a half-record that can be mistaken for authorization.
    #
    # FAILURE IS FAIL-CLOSED, SO IT PROPAGATES. Every caller treats an
    # exception here as "no authority recorded": a fork is discarded
    # (fork.py), a recovered replica is refused and quarantined (sync.py), an
    # attach raises before the team is exposed (session.py). ``Path.replace``
    # is atomic, so the previous binding (or its absence) survives intact and
    # restore keeps refusing anything it does not match.
    #
    # WINDOWS. ``Path.replace`` onto an existing binding raises PermissionError
    # while another process holds that file open without FILE_SHARE_DELETE
    # (CPython's own ``open`` does not grant it), e.g. a concurrent reader of
    # this session. That is the same fail-closed outcome, so it is NOT retried
    # or swallowed: there is no measured contention to size a retry against,
    # and a swallowed error would leave the caller believing authority was
    # recorded. A note names the consequence on the propagating error.
    #
    # The temp cleanup runs only on failure (after a successful replace the
    # temp no longer exists). On Windows its unlink can itself fail while a
    # scanner/indexer holds the file; raising THAT would replace the real
    # failure the caller must see, so it is logged by name and the original
    # error propagates. A leftover temp is inert: readers open only
    # ``LOCAL_BINDING_NAME``, and that journal is never admitted from a peer.
    path: Path | None = None
    try:
        with NamedTemporaryFile(mode="w", encoding="utf-8", dir=directory, delete=False) as temp:
            path = Path(temp.name)
            json.dump({KEY: binding}, temp)
        path.replace(directory / LOCAL_BINDING_NAME)
    except BaseException as error:
        if path is not None:
            try:
                path.unlink(missing_ok=True)
            except OSError as cleanup:
                logger.warning(
                    "left local team binding temp %s in %s after a failed write: %s",
                    path.name,
                    directory,
                    cleanup,
                )
        if isinstance(error, OSError):
            # i18n: ignore technical diagnostic attached to the propagating error
            error.add_note(
                f"{LOCAL_BINDING_NAME} was not written in {directory}; "
                "no team authority was recorded (fail-closed)"
            )
        raise


def inherit_fork_binding(parent: Path, child: Path) -> None:
    binding = _local_binding(parent)
    if binding is None and _grandfather_fork(parent, child):
        return
    if binding is None or binding is _UNREADABLE_STAMP:
        require_replica_reauthorization(child)
    else:
        # Copy the source ceiling and its role suggestions intact. A legacy
        # source without an owner still gives the new child no continuation.
        # A team-follow receipt is NEVER inherited (review R5): the grant named
        # the parent's session, so the child carries only the rebind marker and
        # is denied managed work until its own checked bind (slice 2).
        inherited = {key: value for key, value in binding.items() if key != _FOLLOW_KEY}
        if isinstance(binding, dict) and (_FOLLOW_KEY in binding or binding.get(_REBIND_KEY)):
            inherited[_REBIND_KEY] = True
        _write_local_binding(child, {_PROSE_OWNER_SESSION_ID: None, **inherited})


def _grandfather_fork(parent: Path, child: Path) -> bool:
    """Bind a fork of a legacy-local parent to the parent's team, explicitly.

    A fork of a session created here before bindings existed would otherwise be
    journalled ``reauthorize`` and refuse every send, the same regression
    :func:`is_legacy_local_attachment` exists to undo. The CHILD is bound (as an
    explicit local attach under the parent's resolvable team); the parent is not
    written, so forking never mutates the source conversation and the parent
    grandfathers on its own next load. Any failure falls back to the
    fail-closed reauthorize record.
    """
    from local_operator.resume import read_session_attachment_evidence

    if not is_legacy_local_attachment(parent):
        return False
    try:
        stored = read_session_attachment_evidence(parent)
        if stored is None or not stored.team:
            return False
        # Same guard as the warm grandfather: a registry that skipped a corrupt
        # installed definition would let the child journal a seed fallback.
        from local_operator.agents import AgentRegistry

        AgentRegistry(parent.parent.parent).require_complete_metadata()
        authorize_named_team(
            parent.parent.parent, child, stored.team, legacy_migration="fork"
        )  # parent = <root>/sessions/<id>
    except Exception as error:  # noqa: BLE001 — any failure keeps the fail-closed record
        logger.info("fork of legacy session %s not grandfathered: %s", parent.name, error)
        return False
    return True


# ---------------------------------------------------------------------------
# Legacy-local grandfathering (pre-binding sessions created on this device)
# ---------------------------------------------------------------------------
#
# WHY. GHSA-wmg2-rrrj-p599: a session that ARRIVED from another mesh device
# carried only a team NAME, and restore resolved it against this device's
# registry, so a peer could get a same-name local team attached. The fix made
# restore require ``LOCAL_BINDING_NAME`` (or a mesh stamp's team identity) —
# but every team session created BEFORE bindings existed has neither, so all
# of them refused every send ("The attached profile or team could not be
# restored"); on the operator's Mac that was 755 sessions.
#
# The threat needs an ARRIVAL. Every arrival path leaves a marker this
# predicate refuses on: move staging writes ``mesh.json``; replica recovery
# writes ``fork-boundary.json``, a mesh origin stamp and a ``reauthorize``
# binding; forks write ``fork-boundary.json`` and (since bindings) a binding;
# a held replica lives under ``network/replicas/<id>``. A session with none
# of them was, as far as this device can tell, created here, and binding it
# to the team of that exact name in the local registry is what its user did.
#
# LINEAGE. Forks made by builds de83a610ac47..v0.112.10 of a moved-in parent
# dropped ``mesh.json`` (``fork.EXCLUDED_SIDECARS``), wrote no binding, and
# lost their boundary on first open: ``origin.json`` naming the parent is the
# only evidence left. :func:`_arrival_lineage` therefore walks the fork chain
# and refuses when any ancestor carries an arrival marker. A parent that no
# longer exists locally is NOT evidence of arrival: forking and then deleting
# the original conversation is an ordinary local gesture, and refusing it
# would re-break exactly the sessions this exists to restore.
#
# RESIDUAL (not a full preservation of the boundary). An interrupted replica
# recovery, on ANY build, can leave an unmarked copy under a fresh id: a kill
# mid-copy lands before recovery writes the fork boundary (``network/sync.py``
# ~4105 today; 33a57153babe 954-1013 before 0.112.10), and the quarantine
# handler never runs on a kill. The transcript-head comparison against held
# replicas catches it while the source replica is still held. One whose
# source replica was later deleted cannot be told apart from a local session
# and IS grandfathered. Accepted per operator directive (2026-11-24): even
# then it binds only to a team the local user defined, by exact name, never
# an alias.

#: Bytes read from each transcript head to find its first non-empty line.
_HEAD_BYTES = 64 * 1024


def _first_line(directory: Path) -> bytes:
    from local_operator.session.compression import read_head

    for line in read_head(directory, _HEAD_BYTES).splitlines():
        if line.strip():
            return line
    return b""


def _matches_held_replica(root: Path, directory: Path) -> bool:
    """Whether ``directory``'s transcript starts with a held replica's first line.

    The first transcript row carries a random entry id and timestamp, so an
    equal first line means a copy, not a coincidence. An unreadable replica is
    non-matching (logged): it cannot be evidence either way, and refusing on it
    would let one damaged replica re-break every legacy session.
    """
    from local_operator.network.sync import NETWORK_DIRNAME, REPLICA_DIRNAME

    replicas = root / NETWORK_DIRNAME / REPLICA_DIRNAME
    try:
        held = [entry for entry in replicas.iterdir() if entry.is_dir()]
    except FileNotFoundError:
        return False
    # Nothing held, nothing to be a copy of: skip decoding entirely, so a zstd
    # transcript on a 3.12/3.13 runtime is not refused for want of a codec.
    # With replicas held, an undecodable head raises and the caller refuses.
    if not held:
        return False
    head = _first_line(directory)
    if not head:
        return False
    for replica in held:
        try:
            if _first_line(replica) == head:
                return True
        except Exception as error:  # noqa: BLE001 — an unreadable replica is not a match
            logger.warning("held replica %s unreadable for legacy check: %s", replica.name, error)
    return False


#: Fork-chain hops :func:`_arrival_lineage` follows before refusing. Real
#: chains are a handful deep; the bound only stops a crafted or looping chain
#: from costing unbounded reads, and exceeding it refuses (fail closed).
_MAX_LINEAGE_DEPTH = 64


def _origin_record(directory: Path) -> dict[str, Any] | None:
    """``origin.json``'s payload; ``None`` when absent. Raises when unreadable.

    Unlike the tolerant listing readers, a marker that exists but cannot be
    parsed is not "no lineage": it may be hiding a ``source_device`` or a
    parent, so the caller refuses on the exception.
    """
    from local_operator.resume import ORIGIN_NAME

    try:
        raw = (directory / ORIGIN_NAME).read_text(encoding="utf-8")
    except FileNotFoundError:
        return None
    payload = json.loads(raw)
    if not isinstance(payload, dict):
        raise ValueError("origin.json is not an object")
    return payload


def _arrival_lineage(root: Path, directory: Path) -> bool:
    """Whether ``directory``'s origin or fork ancestry shows a mesh arrival.

    See "LINEAGE" above. Refuses on a ``source_device`` anywhere in the chain,
    and on an existing ancestor holding ``mesh.json``, ``fork-boundary.json``,
    a ``reauthorize``/unreadable binding, or a held replica id. Stops (admits)
    at a non-fork origin or an ancestor missing locally. Cycles, unsafe
    parent ids and over-deep chains refuse.
    """
    from local_operator.fork import FORK_BOUNDARY_NAME
    from local_operator.network.store import safe_component
    from local_operator.network.sync import replica_dir
    from local_operator.resume import ORIGIN_FORK
    from local_operator.session.placement import MESH_STAMP_NAME

    current = directory
    seen = {directory.name}
    for _ in range(_MAX_LINEAGE_DEPTH):
        origin = _origin_record(current)
        if origin is None:
            return False
        if "source_device" in origin:
            return True
        if origin.get("origin") != ORIGIN_FORK or "parent" not in origin:
            return False
        parent_id = safe_component(origin["parent"])  # raises on path syntax
        if parent_id in seen:
            return True
        seen.add(parent_id)
        parent = directory.parent / parent_id
        if os.path.lexists(replica_dir(root, parent_id)):
            return True
        if not os.path.lexists(parent):
            return False
        for marker in (MESH_STAMP_NAME, FORK_BOUNDARY_NAME):
            if os.path.lexists(parent / marker):
                return True
        if os.path.lexists(parent / LOCAL_BINDING_NAME):
            binding = _local_binding(parent)
            if binding is _UNREADABLE_STAMP or (
                isinstance(binding, dict) and binding.get("reauthorize")
            ):
                return True
        current = parent
    return True


def is_legacy_local_attachment(directory: Path) -> bool:
    """Whether ``directory`` is an unmarked team session created on this device.

    True only when no binding file exists at all (an unreadable or
    ``reauthorize`` binding is a deliberate denial), no mesh stamp or fork
    boundary exists (readable or not), the id is not a held replica, the
    transcript does not start like a held replica, ``origin.json`` and its fork
    ancestry show no arrival (:func:`_arrival_lineage`), and the attachment
    evidence reads cleanly and names a team. Any error reading these is
    ``False``.
    """
    return _is_unbound_local_attachment(directory)


def is_local_standalone_attachment(directory: Path, agent: str) -> bool:
    """Verify the exact agent-only journal has no evidence of a mesh arrival."""
    return bool(agent) and _is_unbound_local_attachment(directory, agent=agent)


def _is_unbound_local_attachment(directory: Path, *, agent: str = "") -> bool:
    from local_operator.fork import FORK_BOUNDARY_NAME
    from local_operator.network.sync import replica_dir
    from local_operator.resume import read_session_attachment_evidence
    from local_operator.session.placement import MESH_STAMP_NAME

    directory = Path(directory)
    root = directory.parent.parent  # <root>/sessions/<id>
    try:
        for marker in (LOCAL_BINDING_NAME, MESH_STAMP_NAME, FORK_BOUNDARY_NAME):
            if os.path.lexists(directory / marker):
                return False
        if os.path.lexists(replica_dir(root, directory.name)):
            return False
        stored = read_session_attachment_evidence(directory)
        if stored is None:
            return False
        if agent:
            if stored.team or stored.agent != agent:
                return False
        elif not stored.team:
            return False
        if _arrival_lineage(root, directory):
            return False
        return not _matches_held_replica(root, directory)
    except Exception:  # noqa: BLE001 — unreadable evidence is no authority
        return False


def seal_unbound_arrival(directory: Path) -> bool:
    """Persist the fork boundary's "this arrived" fact before it is consumed.

    ``fork-boundary.json`` is one-shot: ``Session`` construction unlinks it
    before the attachment restore runs, so on its own it cannot keep
    :func:`is_legacy_local_attachment` refusing. Three writers leave one: a
    local fork, a replica recovery, and a mesh keep-copy. Forks and recovery
    record their authority in ``LOCAL_BINDING_NAME``; a keep-copy records it
    in the ``mesh.json`` stamp's team identity. So the test is "no authority
    in EITHER source" (:func:`_local_binding` is ``None``), never the binding
    file alone, or a valid keep-copy would be sealed into refusal. Only such
    an unbound arrival is sealed with the fail-closed ``reauthorize`` denial
    recovery would have written, so every later load refuses too.

    Returns False only when a seal was needed and its write failed; the
    caller must then KEEP the boundary, so a later load (after the transient
    ENOSPC/EACCES clears) still sees the marker instead of grandfathering.
    """
    from local_operator.fork import FORK_BOUNDARY_NAME

    directory = Path(directory)
    if not os.path.lexists(directory / FORK_BOUNDARY_NAME):
        return True
    if _local_binding(directory) is not None:
        return True
    try:
        require_replica_reauthorization(directory)
    except Exception as error:  # noqa: BLE001 — construction must not fail on a seal
        logger.warning("could not seal unbound arrival %s: %s", directory.name, error)
        return False
    return True


def legacy_local_team(directory: Path, name: str, registry: TeamRegistry | None) -> Team | None:
    """The exact local team a legacy session would be grandfathered to (read-only).

    Shared by the warm grandfather and the cold preview so the two cannot
    disagree. Writability is part of the answer: the warm path must write the
    binding to attach, so a directory it cannot write into previews no team.
    """
    if registry is None or not is_legacy_local_attachment(directory):
        return None
    if not os.access(directory, os.W_OK):
        return None
    try:
        return _resolve(registry, name)
    except TeamIdentityRefused:
        return None


def grandfather_legacy_local(
    directory: Path, name: str, registry: TeamRegistry | None, agents: Any
) -> bool:
    """Stamp a legacy-local session on first load as an explicit local attach.

    Returns True only once the binding is written; the caller then runs the
    normal bound restore against it. Any failure (team missing, alias, write
    OSError) writes nothing and returns False, so the existing refusal stands.
    """
    team = legacy_local_team(directory, name, registry)
    if team is None:
        return False
    try:
        bind_runtime_authority(
            directory, team, registry, agents, restoring=False, legacy_migration="restore"
        )
    except Exception as error:  # noqa: BLE001 — no binding written means no authority
        logger.warning("legacy session %s not grandfathered: %s", Path(directory).name, error)
        return False
    return True


def require_replica_reauthorization(directory: Path) -> None:
    # Replica bytes do not include the owner's trusted comparison. Record a
    # local denial before recovery releases its claim; only an explicit local
    # attach may clear it. Unreadable sidecars are held too; a definitively
    # absent or detached replica has no team authority to carry.
    from local_operator.resume import (
        SessionAttachmentUnreadable,
        read_session_attachment_evidence,
    )

    try:
        stored = read_session_attachment_evidence(directory)
    except SessionAttachmentUnreadable:
        _write_local_binding(directory, _REAUTHORIZE)
    else:
        if stored is not None and stored.team:
            _write_local_binding(directory, _REAUTHORIZE)


def needs_reauthorization(directory: Path) -> bool:
    binding = _local_binding(directory)
    # Presence of attachment.json is not a commit marker. A legacy copy or
    # hard interruption between copying it and publishing the local binding
    # provides no authority, even on a session that appears locally owned.
    return binding is None or (isinstance(binding, dict) and "delegation" not in binding)


def has_local_authority(directory: Path, name: str) -> bool:
    """Whether a completed local binding exists FOR ``name`` — the warm gates.

    The complement of :func:`needs_reauthorization` restricted to a readable
    record, plus the same case-insensitive name match :func:`_verify_name`
    applies on the warm restore: a cold reader (``AttachedSession``) must not
    show a team in force where the runtime would refuse it, whether as
    name-only (no binding) or as a different team than the one bound (a
    checkpoint naming ``admins`` beside a ``lopdev`` binding). An unreadable
    journal is not authority either.
    """
    binding = _local_binding(directory)
    if not isinstance(binding, dict) or needs_reauthorization(directory):
        return False
    bound = binding.get("name")
    return isinstance(bound, str) and bound.casefold() == name.casefold()


def was_authorized_locally(directory: Path) -> bool:
    binding = _local_binding(directory)
    return isinstance(binding, dict) and binding.get("explicit_local") is True


def _attachment(directory: Path, expected: Any) -> SessionAttachment | None:
    from local_operator.resume import (
        SessionAttachmentUnreadable,
        read_session_attachment_evidence,
    )

    name = str(expected.get("name") or "?") if isinstance(expected, dict) else "?"
    try:
        stored = read_session_attachment_evidence(directory)
    except SessionAttachmentUnreadable as error:
        if expected is None:
            raise UnboundAttachmentUnreadable(name, "attachment evidence is unreadable") from error
        raise TeamIdentityRefused(name, "attachment evidence is unreadable") from error
    if expected is _UNREADABLE_STAMP or (stored is None and expected is not None):
        raise TeamIdentityRefused(name, "attachment evidence is unavailable")
    return stored


def read_local_attachment(directory: Path) -> SessionAttachment | None:
    return _attachment(directory, _local_binding(directory))


def _record_digest_shape(value: Any) -> bool:
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def _role_record_shape(value: Any) -> bool:
    """A complete authority row, with no implicit value for any permission flag."""
    return (
        isinstance(value, dict)
        and isinstance(value.get("name"), str)
        and isinstance(value.get("id"), str)
        and (
            (value.get("kind") == PLAIN_ROLE and value.get("digest") == "")
            or (
                value.get("kind") in ("role", "seed", "specialist")
                and _record_digest_shape(value.get("digest"))
            )
        )
        and isinstance(value.get("pins"), list)
        and all(isinstance(pin, str) for pin in value["pins"])
        and all(
            type(value.get(key)) is bool
            for key in ("readonly_shell", "unrestricted_tools", "may_delegate")
        )
    )


def _restore_record_shape(expected: Any) -> bool:
    """Evidence for copy only: a malformed ceiling must not masquerade as an edit."""
    from local_operator.teams import MAX_ORG_DEPTH, validate_team_id

    if not isinstance(expected, dict) or not isinstance(expected.get("id"), str):
        return False
    try:
        validate_team_id(expected["id"])
    except ValueError:
        return False
    graph = expected.get("delegation")
    return (
        _record_digest_shape(expected.get("digest"))
        and _role_record_shape(expected.get("manager"))
        and isinstance(graph, dict)
        and type(graph.get("max_depth")) is int
        and 1 <= graph["max_depth"] <= MAX_ORG_DEPTH
        and isinstance(graph.get("roles"), dict)
        and all(_role_record_shape(record) for record in graph["roles"].values())
        and isinstance(graph.get("teams"), dict)
        and all(
            record == _ABSENT_TEAM
            or (
                isinstance(record, dict)
                and isinstance(record.get("id"), str)
                and bool(record["id"])
                and _record_digest_shape(record.get("digest"))
                and _record_digest_shape(record.get("structure"))
            )
            for record in graph["teams"].values()
        )
    )


def recorded_team_restore_id(directory: Path, name: str) -> str:
    """The compared team's ID for a notice, not a new attachment grant.

    Use only the destination's recorded binding. A name in a legacy sidecar
    (even if it resolves today) cannot identify which team was attached then.
    """
    expected = _local_binding(directory)
    if (
        isinstance(expected, dict)
        and expected.get("name") == name
        and _restore_record_shape(expected)
    ):
        return expected["id"]
    return ""


def _verify_name(name: str, expected: Any, team: Team | None) -> Team:
    if not isinstance(expected, dict) or "delegation" not in expected:
        raise TeamIdentityRefused(
            name,
            "recorded authority is unavailable; re-attach via /team",
            restore_reason="team_authority_missing",
        )
    expected_name = expected.get("name")
    if not isinstance(expected_name, str) or expected_name.casefold() != name.casefold():
        raise TeamIdentityRefused(name, restore_reason="team_authority_missing")
    if team is None:
        raise _DefinitionNotLoaded(name, "team definition")
    if team.name.casefold() != name.casefold():
        raise TeamIdentityRefused(name)
    return team


def _ceiling(name: str, allowed: Any, actual: dict[str, Any]) -> None:
    """Refuse any widening; an admitted result is already the intersection."""
    if (
        not isinstance(allowed, dict)
        or not isinstance(allowed.get("name"), str)
        or not isinstance(allowed.get("pins"), list)
        or not all(isinstance(pin, str) for pin in allowed["pins"])
        or type(allowed.get("readonly_shell")) is not bool
        or type(allowed.get("unrestricted_tools")) is not bool
        or type(allowed.get("may_delegate")) is not bool
    ):
        raise TeamIdentityRefused(name)
    if actual["kind"] == PLAIN_ROLE and allowed.get("kind") != PLAIN_ROLE:
        # The record attests a real definition that this device does not hold
        # (yet): a definitions-sync WAIT, not a widening to a full child. This
        # must run before the tool checks below, which would otherwise read the
        # missing row as "would grant unrestricted tools" and refuse for good.
        raise _DefinitionNotLoaded(name, f"delegated role definition {actual['name']!r}")
    if allowed["readonly_shell"] and not actual["readonly_shell"]:
        raise TeamIdentityRefused(name, "would grant an unrestricted shell")
    if allowed["name"] != actual["name"]:
        raise TeamIdentityRefused(name, f"would grant manager role {actual['name']!r}")
    if actual["unrestricted_tools"] and not allowed["unrestricted_tools"]:
        raise TeamIdentityRefused(name, f"would grant unrestricted tools to {actual['name']!r}")
    added = sorted(set(actual["pins"]) - set(allowed["pins"]))
    if added and not allowed["unrestricted_tools"]:
        raise TeamIdentityRefused(name, f"would grant tool pins: {', '.join(added)}")
    if actual["may_delegate"] and not allowed["may_delegate"]:
        raise TeamIdentityRefused(name, f"would grant delegation to {actual['name']!r}")
    if (allowed.get("kind"), allowed.get("digest")) != (
        actual["kind"],
        actual["digest"],
    ):
        # The definition IS here; it is just not the one the record attested
        # (including one appearing where the record attested none). Saying
        # "unavailable" sent readers looking for a missing file.
        raise TeamIdentityRefused(
            name,
            # i18n: ignore technical diagnostic carried verbatim by the relay protocol
            f"role definition {actual['name']!r} differs from the recorded one; "
            "re-attach via /team",
        )


def _role_digest(profile: AgentProfile | None, prompt: str) -> str:
    """The revision a role's record attests. ONE rule, shared by the snapshot
    (``_role_authority``) and the restore-time effort substitution
    (``_with_recorded_efforts``), so the two can never hash differently."""
    from local_operator.network.definitions import digest_of

    # A seed's identity is its packaged name; a specialist/role's identity
    # comes from the very lookup that produced its applied prompt or pins.
    # Hash the authored profile, not any machine-local delivery pointer.
    profile_data = asdict(profile) if profile is not None else {}
    profile_data.pop("label", None)
    profile_data.pop("agent_id", None)
    # Pins and delegation permissions are ordered, not identity fields: hashing
    # them into the revision would reject a provably narrower role after the
    # ceiling check had already accepted it.
    profile_data.pop("tools", None)
    profile_data.pop("may_delegate", None)
    # These preferences are authorized in the local binding only. A mesh
    # arrival compares portable role identity, never another node's choices.
    profile_data.pop("suggested_model", None)
    profile_data.pop("suggested_effort", None)
    return digest_of({"profile": profile_data, "prompt": prompt})


def _role_authority(
    team_name: str, role: str, registry: Any, *, delegated: bool = False
) -> tuple[dict[str, Any], AgentProfile | None, str]:
    from local_operator.agent_profiles import resolve_profile_or_specialist_identity
    from local_operator.harness.subagent import is_readonly_shell_role

    try:
        kind, profile, prompt, _, author = resolve_profile_or_specialist_identity(
            role, registry=registry, strict=True
        )
    except (OSError, ValueError, KeyError) as error:
        raise TeamIdentityRefused(team_name) from error
    if kind is None and delegated:
        # A roster may name a member that never had a profile: the teams guide
        # says such a team "still launches", hub sync reports it as a
        # ``missing-role`` warning, and ``_resolve_role`` launches it as a full
        # (unprofiled) child. Refusing it here refused real teams. Record it as
        # a PLAIN role instead, so the ceiling is exactly that full child, and
        # let ``_ceiling`` tell "the record attested a definition this device
        # lacks" (a wait) apart from "it never had one" (this record).
        return (
            {
                "name": role,
                "kind": PLAIN_ROLE,
                "id": "",
                "digest": "",
                "pins": [],
                "unrestricted_tools": True,
                # Without a profile the launch inherits delegation from the
                # parent's own tools (``may_delegate`` in run_subagent), so the
                # honest ceiling is "may".
                "may_delegate": True,
                "readonly_shell": is_readonly_shell_role(role, None),
            },
            None,
            "",
        )
    if kind is None:
        raise _DefinitionNotLoaded(team_name, f"manager definition {role!r}")
    return (
        {
            "name": role,
            "kind": kind,
            "id": author or "",
            "digest": _role_digest(profile, prompt),
            "pins": sorted(set(profile.tools or ())) if profile is not None else [],
            "unrestricted_tools": delegated and (profile is None or not profile.tools),
            "may_delegate": profile.may_delegate if profile is not None else kind == "specialist",
            "readonly_shell": is_readonly_shell_role(role, profile.name if profile else None),
        },
        profile,
        prompt,
    )


@dataclass(frozen=True)
class TeamAuthority:
    """Resolved local objects and the record that attests to those very objects."""

    team: Team
    teams: dict[str, Team]
    roles: dict[str, tuple[dict[str, Any], AgentProfile | None, str]]
    manager: tuple[dict[str, Any], AgentProfile | None, str]
    max_depth: int
    #: Casefolded ``team:`` slots that named no team when the roster was
    #: snapshotted. Recorded (not refused) because a roster may legitimately
    #: name a team that does not exist -- the org chart draws it as an
    #: unresolved ghost and a launch of it is a ``TeamLaunchError`` -- while a
    #: record that attested a REAL team keeps the definitions-sync wait.
    absent_teams: frozenset[str] = frozenset()
    #: Whether THIS device's operator chose the binding with a local ``/team``
    #: (directly, or by restoring a journal that one wrote). False for a mesh
    #: arrival/replica and for any snapshot not made by
    #: :func:`bind_runtime_authority`, so the default is the closed one: see
    #: :func:`live_member_roster` for what it gates.
    explicit_local: bool = False
    #: The provider/model defaults armed by a local attach. This never appears
    #: in ``record()`` (the record used to authorize moves).
    role_suggestions: dict[str, tuple[str, str | None]] = dataclass_field(default_factory=dict)
    #: Set only by a restore that RE-DERIVED a drifted local binding from the
    #: current definition (see "Local re-derivation" in this module): what
    #: changed, for the session-local journal and the one-time notice. Not
    #: authority and not compared: two snapshots of the same objects are equal
    #: whether or not one of them was announced.
    rederived: dict[str, Any] | None = dataclass_field(default=None, compare=False)
    #: The team-follow receipt this binding now carries (slice 1B), and whether
    #: this bind ADOPTED a newer accepted publication. Status only, not authority:
    #: ``record()`` and comparisons never read them.
    follow: dict[str, Any] | None = dataclass_field(default=None, compare=False)
    follow_advanced: bool = dataclass_field(default=False, compare=False)

    def record(self) -> dict[str, Any]:
        return {
            "name": self.team.name,
            "id": self.team.id,
            "digest": _digest(self.team),
            "manager": self.manager[0],
            "delegation": {
                "teams": {
                    name: {
                        "id": team.id,
                        "digest": _digest(team),
                        "structure": _digest(team, structure_only=True),
                    }
                    for name, team in self.teams.items()
                }
                | {name: dict(_ABSENT_TEAM) for name in self.absent_teams},
                "roles": {name: data[0] for name, data in self.roles.items()},
                "max_depth": self.max_depth,
            },
        }


def _snapshot(
    team: Team,
    teams: TeamRegistry | None,
    agents: Any,
    *,
    max_depth: int,
    readonly_shell: bool = False,
) -> TeamAuthority:
    from local_operator.teams import HUB_TEAM_MEMBERS_MAX_ITEMS, MAX_ORG_DEPTH

    # Store the transitive roster, not just names from the top team. A nested
    # manager gets a child role's allowlist (including the unrestricted case),
    # whereas the root manager's tools pin schemas in the existing session.
    manager = _role_authority(team.name, team.manager, agents)
    manager[0]["readonly_shell"] |= readonly_shell
    team = team.model_copy(deep=True)
    resolved = {team.name.casefold(): team}
    roles: dict[str, tuple[dict[str, Any], AgentProfile | None, str]] = {}
    absent: set[str] = set()
    heights: dict[str, int] = {}

    def check_size(size: int) -> None:
        # Reuse the hub's supported flat roster size as the budget for one
        # transported closure. Each row also bounds edges, including repeats.
        if size > HUB_TEAM_MEMBERS_MAX_ITEMS:
            raise TeamIdentityRefused(
                team.name,
                f"delegation exceeds the {HUB_TEAM_MEMBERS_MAX_ITEMS}-slot bound",
            )

    def record_role(role: str) -> None:
        if role not in roles:
            check_size(len(resolved) + len(roles) + len(absent))  # +new role, -root team
            roles[role] = _role_authority(team.name, role, agents, delegated=True)

    def visit(current: Team, ancestors: tuple[str, ...]) -> int:
        key = current.name.casefold()
        if key in ancestors:
            raise TeamIdentityRefused(
                team.name, f"delegation cycle: {' > '.join((*ancestors, key))}"
            )
        if len(ancestors) + heights.get(key, 1) > MAX_ORG_DEPTH:
            raise TeamIdentityRefused(
                team.name, f"delegated team {key!r} exceeds depth {MAX_ORG_DEPTH}"
            )
        if key in heights:
            return heights[key]
        check_size(len(current.members))
        if current is not team:
            if current.manager == "task":
                # The launch resolver reserves this name for an unprofiled
                # generic child, so a role row cannot certify a nested lead.
                raise TeamIdentityRefused(team.name, f"delegated manager of {key!r} is unavailable")
            record_role(current.manager)
        height = 1
        for slot in current.members:
            if slot.kind == "agent":
                if slot.role != "task":
                    record_role(slot.role)
                continue
            child_key = slot.role.casefold()
            if child_key in absent:
                continue
            if child_key not in resolved:
                check_size(len(resolved) + len(roles) + len(absent))  # +new team, -root
                nested = _resolve(teams, slot.role) if teams is not None else None
                if nested is None:
                    # Nothing to descend into: no roles or depth to grant.
                    absent.add(child_key)
                    continue
                resolved[child_key] = nested.model_copy(deep=True)
            height = max(height, 1 + visit(resolved[child_key], (*ancestors, key)))
        heights[key] = height
        return height

    visit(team, ())
    return TeamAuthority(team, resolved, roles, manager, max_depth, frozenset(absent))


def _root_revision_mismatch(
    expected: dict[str, Any], actual: dict[str, Any], revision: str
) -> TeamRestoreRevision | None:
    """Describe a root mismatch only from the very revisions the gate compared."""
    name, team_id = actual["name"], actual["id"]
    key = name.casefold()
    old = expected["delegation"]["teams"].get(key)
    new = actual["delegation"]["teams"][key]
    if (
        expected["name"] == name
        and isinstance(old, dict)
        and old.get("id") == new["id"] == expected["id"] == team_id
        and old["digest"] == expected["digest"]
        and old["digest"] != actual["digest"]
        and old[revision] != new[revision]
    ):
        return TeamRestoreRevision(name, team_id, old["digest"], actual["digest"])
    return None


def _compare(
    expected: Any,
    actual: dict[str, Any],
    *,
    local: bool,
    exact_revision: bool = False,
    live: TeamAuthority | None = None,
) -> None:
    name = actual["name"]
    if not isinstance(expected, dict) or not isinstance(expected.get("delegation"), dict):
        raise TeamIdentityRefused(
            name,
            "recorded authority is unavailable; re-attach via /team",
            restore_reason="team_authority_missing" if local else None,
        )

    def revision_reason() -> TeamRestoreReason | None:
        if not local:
            return None
        if _restore_record_shape(expected):
            return "team_definition_changed"
        return "team_authority_missing"

    def compare_role(
        allowed: Any,
        candidate: dict[str, Any],
        current: tuple[dict[str, Any], AgentProfile | None, str] | None,
        *,
        manager: bool = False,
    ) -> None:
        try:
            _ceiling(name, allowed, candidate)
        except TeamIdentityRefused as refusal:
            # Copy only: preserve the wait type and the order of identity and
            # authority checks. A different identity cannot prove an edit.
            if local and (manager or current is not None):
                same_team = expected.get("id") == actual["id"] and _restore_record_shape(expected)
                if not same_team:
                    refusal.restore_reason = "team_authority_missing"
                elif (
                    current is not None
                    and expected.get("name") == name
                    and not isinstance(refusal, _DefinitionNotLoaded)
                ):
                    if allowed["id"] == candidate["id"]:
                        issue = _role_effort_restore_issue(expected, allowed, candidate, current)
                        # For managers, only add the journal-specific copy;
                        # existing unrelated refusals keep their fallback.
                        if issue is not None or not manager:
                            refusal.restore_reason = _restore_reason_for_journal(issue)
            raise

    compare_role(
        expected.get("manager"), actual["manager"], live.manager if live else None, manager=True
    )
    if expected.get("name") != name or (local and expected.get("id") != actual["id"]):
        raise TeamIdentityRefused(name, restore_reason="team_authority_missing" if local else None)
    if local and expected["manager"].get("id") != actual["manager"]["id"]:
        raise TeamIdentityRefused(name, restore_reason="team_authority_missing")
    old, new = expected["delegation"], actual["delegation"]
    revision = "digest" if exact_revision else "structure"

    def revision_refusal(authority: str = "") -> TeamIdentityRefused:
        reason = revision_reason()
        refusal = TeamIdentityRefused(name, authority, restore_reason=reason)
        # A closure mismatch can include the root's own roster changing. A
        # changed role or nested row alone must not borrow the root's clock.
        if reason == "team_definition_changed":
            refusal.restore_revision = _root_revision_mismatch(expected, actual, revision)
        return refusal

    if exact_revision and expected.get("digest") != actual["digest"]:
        raise revision_refusal()
    for key in ("teams", "roles"):
        allowed = old.get(key)
        if not isinstance(allowed, dict) or set(allowed) != set(new[key]):
            raise revision_refusal("recorded delegation does not match; re-attach via /team")
        for slot, candidate in new[key].items():
            entry = allowed[slot]
            if (
                key == "teams"
                and candidate == _ABSENT_TEAM
                and isinstance(entry, dict)
                and entry != _ABSENT_TEAM
            ):
                # Same split as a plain role: the record attested a real team
                # this device does not hold yet, so wait for definitions sync.
                raise _DefinitionNotLoaded(name, f"delegated team {slot!r}")
            if not isinstance(entry, dict) or (local and entry.get("id") != candidate["id"]):
                raise TeamIdentityRefused(
                    name, restore_reason="team_authority_missing" if local else None
                )
            if key == "roles":
                compare_role(entry, candidate, live.roles.get(slot) if live else None)
            elif entry.get(revision) != candidate[revision]:
                reason = revision_reason()
                if reason == "team_definition_changed" and live is not None and slot in live.teams:
                    issue = _tier_restore_issue(expected, slot, entry, live.teams[slot])
                    reason = _restore_reason_for_journal(issue)
                authority = f"team definition {slot!r} does not match"
                if slot == name.casefold() and reason == "team_definition_changed":
                    raise revision_refusal(authority)
                raise TeamIdentityRefused(name, authority, restore_reason=reason)


def _own_mesh_origin(root: Path, directory: Path) -> dict[str, Any] | None:
    """``mesh.json``'s origin when the stamp places this very session HERE.

    ``None`` for anything else (no stamp, an unreadable one, another device's or
    another session's), so a caller can only ever read a stamp this device wrote
    for the directory in hand. ``mesh.json`` is destination-authored and never
    copied from a peer.
    """
    from local_operator.network.projection import self_device_id
    from local_operator.session.placement import read_stamp

    stamp = read_stamp(root, directory.name)
    owner = self_device_id(root)
    if stamp is None or not owner or stamp.home_device != owner:
        return None
    if stamp.session_id != directory.name or not isinstance(stamp.origin, dict):
        return None
    return stamp.origin


#: ``mesh.json`` origin kinds of a session CREATED on this device for a peer.
_CREATED_HERE_KINDS = frozenset({"user", "agent"})


def _local_instruction_continuation(root: Path, directory: Path, expected: Any) -> bool:
    """Only a device-local authorization can consume this device's decisions.

    HOW THE CONVERSATION GOT HERE IS NOT THE QUESTION; WHO CHOSE THIS BINDING IS.
    An ``explicit_local`` record naming this session as its owner is written only
    by a fresh bind in this directory (``/team`` here, or a create here), and the
    binding file is never copied from a peer. So it outranks an earlier arrival:
    refusing it on the mere presence of ``mesh.json`` locked every session that a
    peer had created here, or that had been re-attached here after a move, at the
    first edit to a role's text, and re-attaching again could not cure it.
    """
    from local_operator.fork import FORK_BOUNDARY_NAME
    from local_operator.resume import ORIGIN_FORK
    from local_operator.session.placement import MESH_STAMP_NAME

    if not isinstance(expected, dict) or expected.get("explicit_local") is not True:
        return False
    try:
        if directory.resolve() != root.resolve() / "sessions" / directory.name:
            return False
        if not stat.S_ISREG((directory / LOCAL_BINDING_NAME).lstat().st_mode):
            return False
        if os.path.lexists(directory / FORK_BOUNDARY_NAME):
            return False
        placed = os.path.lexists(directory / MESH_STAMP_NAME)
        origin = _own_mesh_origin(root, directory) if placed else None
        if placed and origin is None:
            return False  # Unreadable, or not this device's session to continue.
        if _PROSE_OWNER_SESSION_ID in expected:
            return expected[_PROSE_OWNER_SESSION_ID] == directory.name
        # A binding from before the owner field. A previously stored fork may
        # have copied explicit_local, so fall back to durable provenance: a
        # recorded fork refuses, and so does an arrival (its explicit_local
        # cannot be dated against the move). A create here is neither.
        recorded = _origin_record(directory)
        if recorded is not None and recorded.get("origin") == ORIGIN_FORK:
            return False
        if origin is not None:
            return origin.get("kind") in _CREATED_HERE_KINDS and KEY not in origin
        return not _arrival_lineage(root, directory)
    except (OSError, RuntimeError, ValueError, TypeError):
        return False  # Unreadable placement or local journal proves nothing.


def _verified_arrival(root: Path, directory: Path, expected: Any) -> bool:
    """Whether ``expected`` descends from an arrival THIS device compared and admitted.

    The evidence is the destination-authored stamp: :func:`check_arrival` writes
    its team identity only after the offered record matched this device's own
    definitions exactly, and the peer cannot supply either file. Such a binding
    carries no user gesture, so it earns only what needs none: following an edit
    that widens nothing (see "Local re-derivation"). It never consumes this
    device's approved roster changes and never becomes ``explicit_local``.
    """
    from local_operator.fork import FORK_BOUNDARY_NAME

    if (
        not _restore_record_shape(expected)
        or expected.get("explicit_local") is True
        # Only a fork's inherited record carries an owner without a local choice.
        or _PROSE_OWNER_SESSION_ID in expected
    ):
        return False
    try:
        if directory.resolve() != root.resolve() / "sessions" / directory.name:
            return False
        if os.path.lexists(directory / FORK_BOUNDARY_NAME):
            return False
        origin = _own_mesh_origin(root, directory)
    except (OSError, RuntimeError, ValueError, TypeError):
        return False
    admitted = origin.get(KEY) if origin is not None else None
    return (
        isinstance(admitted, dict)
        and admitted.get("id") == expected["id"]
        and admitted.get("name") == expected.get("name")
    )


def is_verified_arrival(directory: Path) -> bool:
    """:func:`_verified_arrival` for a session directory's current binding."""
    directory = Path(directory)
    root = directory.parent.parent  # <root>/sessions/<id>
    return _verified_arrival(root, directory, _local_binding(directory))


def may_follow_edits(directory: Path) -> bool:
    """Whether this device can prove who put this session's team in force here.

    The same two proofs the re-derivation accepts: a choice made in this session,
    or an arrival this device compared. A held session without either is not
    retried while it runs; a bare ``explicit_local`` flag beside a move's stamp
    says nothing about who set it.
    """
    directory = Path(directory)
    return is_verified_arrival(directory) or _local_instruction_continuation(
        directory.parent.parent, directory, _local_binding(directory)
    )


def placed_by_peer(directory: Path) -> bool:
    """Whether another device moved this session here or created it here."""
    directory = Path(directory)
    origin = _own_mesh_origin(directory.parent.parent, directory)
    return origin is not None and bool(origin.get("source_device"))


def arrived_with_team(directory: Path) -> bool:
    """Whether this session moved here with a team this device admitted."""
    directory = Path(directory)
    origin = _own_mesh_origin(directory.parent.parent, directory)
    return origin is not None and isinstance(origin.get(KEY), dict)


def _local_roster_subset(expected: dict[str, Any], current: Team) -> Team | None:
    """Authenticate a flat roster's historical slots, then take a subset.

    Old bindings have no roster preimage. In a flat roster the serialized role
    keys preserve first-appearance order, and the tier journal covers each slot.
    Try that single preimage with defaults for removed slots; only the original
    structure digest can prove it. Duplicates, nested teams, and unrecorded
    overrides are not accepted by inference alone.
    """
    from local_operator.teams import TeamMember

    graph = expected.get("delegation")
    key = current.name.casefold()
    if not isinstance(graph, dict):
        return None
    roles, teams = graph.get("roles"), graph.get("teams")
    if not isinstance(roles, dict) or not isinstance(teams, dict) or teams.keys() != {key}:
        return None
    prior = teams[key]
    if not isinstance(prior, dict) or prior.get("id") != current.id:
        return None
    current_slots = {slot.role: slot for slot in current.members}
    if (
        len(current_slots) != len(current.members)
        or not current_slots.keys() <= roles.keys()
        or (
            expected.get(_LOCAL_ROSTER_CONTINUED) is not True
            and current_slots.keys() == roles.keys()
        )
        or any(slot.kind != "agent" for slot in current.members)
    ):
        return None
    journal = expected.get(MEMBER_TIERS_KEY)
    pairs = journal.get(key) if isinstance(journal, dict) else None
    if not isinstance(pairs, list) or len(pairs) != len(roles):
        return None
    original = []
    for role, pair in zip(roles, pairs, strict=True):
        if (
            not isinstance(pair, list)
            or len(pair) != 2
            or any(value is not None and not isinstance(value, str) for value in pair)
        ):
            return None
        if not isinstance(role, str) or not role or role == "task":
            return None
        slot = current_slots.get(role) or TeamMember(role=role)
        original.append(slot.model_copy(update={"tier": pair[0], "effort": pair[1]}))
    old_image = current.model_copy(update={"members": original})
    if _digest(old_image, structure_only=True) != prior.get("structure"):
        return None
    retained = {slot.role: slot for slot in original}
    return current.model_copy(update={"members": [retained[slot.role] for slot in current.members]})


#: Local journal marker for a roster continuation whose effective pins differ
#: from the registry. It is never transported as move authority.
_LOCAL_ROSTER_CONTINUED = "local_roster_continued"


def _ceiling_role(
    team: str,
    old: Any,
    entry: tuple[dict[str, Any], AgentProfile | None, str],
) -> tuple[dict[str, Any], AgentProfile | None, str]:
    meta, profile, prompt = entry
    if not isinstance(old, dict) or old.get("id") != meta["id"]:
        raise TeamIdentityRefused(team)
    old_pins = old.get("pins")
    if (
        profile is not None
        and isinstance(old_pins, list)
        and all(isinstance(pin, str) for pin in old_pins)
        and old.get("unrestricted_tools") is False
        and not meta["unrestricted_tools"]
    ):
        pins = sorted(set(meta["pins"]).intersection(old_pins))
        if pins != meta["pins"]:
            if not pins:
                # A child with an empty profile tool list gets ALL tools, not none.
                raise TeamIdentityRefused(team)
            meta = {**meta, "pins": pins}
            profile = replace(profile, tools=tuple(pins))
    return meta, profile, prompt


def _local_roster_continuation(
    root: Path,
    directory: Path,
    expected: dict[str, Any],
    snapshot: TeamAuthority,
) -> TeamAuthority | None:
    """Follow local account revisions under a proved roster and old grants."""
    from local_operator.agents import AgentRegistry
    from local_operator.definition_transaction import (
        DefinitionTransactionConflict,
        definition_lock,
    )
    from local_operator.network.definitions import definition_lock as mirror_lock
    from local_operator.network.definitions import index_path
    from local_operator.profile_scope import scope_session_registries
    from local_operator.teams import TeamRegistry
    from local_operator.types import TeamRegistryLockTimeout, TeamRegistryRecoveryError

    name = snapshot.team.name
    if expected.get("name") != name or expected.get("id") != snapshot.team.id:
        return None
    contracted = _local_roster_subset(expected, snapshot.team)
    if contracted is None:
        return None

    # Account rows, unlike a shadow or a definitions mirror, are the local
    # operator's live definitions. Re-resolve the exact read at the authority
    # boundary; a caller's stale/incomplete/scoped objects cannot stand in for it.
    # Mesh apply acquires its lock before entering either registry writer.
    # Match its order, and catch an unavailable local writer lock as a refusal.
    try:
        with mirror_lock(root), definition_lock(root):
            agents, teams = scope_session_registries(
                AgentRegistry(root, initialize=False, migrate=False), TeamRegistry(root), directory
            )
            agents.require_complete_metadata()
            current = _resolve(teams, name)
            if current is None or teams.scope_of(current) != "global":
                return None
            old_root = _local_binding(directory)
            stored = _attachment(directory, old_root)
            if (
                old_root != expected
                or stored is None
                or stored.team != name
                or not _local_instruction_continuation(root, directory, expected)
            ):
                return None
            fresh = _snapshot(
                current,
                teams,
                agents,
                max_depth=snapshot.max_depth,
                readonly_shell=snapshot.manager[0]["readonly_shell"],
            )
            fresh = _with_recorded_efforts(_with_recorded_tiers(fresh, expected), expected)
            if fresh != snapshot:
                return None
            path = index_path(root)
            try:
                if not stat.S_ISREG(path.lstat().st_mode):
                    return None
                index = json.loads(path.read_text(encoding="utf-8"))
            except FileNotFoundError:
                index = {"teams": {}, "agents": {}}
            if not isinstance(index, dict):
                return None
            team_mirrors, role_mirrors = index.get("teams"), index.get("agents")
            if not isinstance(team_mirrors, dict) or not isinstance(role_mirrors, dict):
                return None
            if any(
                key.casefold() == name.casefold() or row.get("id") == current.id
                for key, row in team_mirrors.items()
            ):
                return None

            def role(
                old: Any, entry: tuple[dict[str, Any], AgentProfile | None, str]
            ) -> tuple[dict[str, Any], AgentProfile | None, str]:
                meta, profile, _ = entry
                if meta["id"]:
                    row = agents.get_agent(meta["id"])
                    if (
                        row.name.casefold() != meta["name"].casefold()
                        or agents.scope_of(row) != "global"
                        or any(
                            key.casefold() == row.name.casefold() or mirror.get("id") == row.id
                            for key, mirror in role_mirrors.items()
                        )
                    ):
                        raise TeamIdentityRefused(name)
                return _ceiling_role(name, old, entry)

            previous_roles = expected["delegation"]["roles"]
            roles = {key: role(previous_roles[key], entry) for key, entry in snapshot.roles.items()}
            manager = role(expected.get("manager"), snapshot.manager)
            effective = replace(
                snapshot,
                team=contracted,
                teams={name.casefold(): contracted},
                roles=roles,
                manager=manager,
            )
            actual = effective.record()
            # Roster structure proves only that the slot was already eligible.
            # It says nothing about who wrote its prompt. Authenticate each
            # changed digest independently before checking every surviving grant.
            comparison = _compare_with_approved_instructions(
                root, directory, expected, effective, actual
            )
            _ceiling(name, expected.get("manager"), comparison["manager"])
            for key, candidate in comparison["delegation"]["roles"].items():
                _ceiling(name, previous_roles[key], candidate)
            return effective
    except (
        OSError,
        ValueError,
        KeyError,
        AttributeError,
        TypeError,
        DefinitionTransactionConflict,
        TeamRegistryLockTimeout,
        TeamRegistryRecoveryError,
    ):
        return None  # A missing or unreadable witness cannot continue a binding.


def local_roster_generation(root: Path, binding: dict[str, Any]) -> tuple[int, ...]:
    """Cheap invalidation for a refused owner, not authorization to rebind.

    Both the YAML and the instructions can be individually replaced without a
    registry refresh signal. Key the watch to precisely the rows the old owner
    was authorized to run, not to activity in unrelated definitions.
    """
    from local_operator.network import store
    from local_operator.network.definitions import index_path
    from local_operator.network.types import MeshRefusal

    def file_generation(path: Path) -> tuple[int, int, int, int]:
        try:
            info = path.lstat()
        except OSError:
            return (0, 0, 0, 0)
        return (info.st_dev, info.st_ino, info.st_mtime_ns, info.st_ctime_ns)

    from local_operator.profile_proposals import proposals_dir

    # ``profile-transactions`` holds the hub-attributed edits as well, and a
    # hub edge also depends on the link's subscription NOW (``config.yml``) and
    # on the team's link record (its baseline): see "Hub roster additions".
    paths = [
        index_path(root),
        proposals_dir(root),
        root / "profile-transactions",
        root / "config.yml",
    ]
    try:
        team = root / "teams" / store.safe_component(binding["id"])
        paths.extend((team / "team.yml", team / "instructions.md", team / "project.md"))
        for entry in (binding, *binding["delegation"]["teams"].values()):
            try:
                component = store.safe_component(entry["id"])
            except (KeyError, TypeError, ValueError, MeshRefusal):
                continue  # Not a linkable team id: nothing to watch.
            paths.append(root / "hub" / "baselines" / f"team-{component}.json")
        roles = binding["delegation"]["roles"]
        ids = {entry["id"] for entry in (*roles.values(), binding["manager"]) if entry["id"]}
        for role_id in sorted(ids):
            agent = root / "agents" / store.safe_component(role_id)
            paths.extend((agent / "agent.yml", agent / "system_prompt.md"))
    except (KeyError, TypeError, ValueError, MeshRefusal):
        return ()
    return tuple(number for path in paths for number in file_generation(path))


def _compare_local_restore(
    root: Path | None,
    directory: Path,
    agents: Any,
    expected: Any,
    snapshot: TeamAuthority,
    actual: dict[str, Any],
    *,
    pending: PendingLocalInstructions | None = None,
    live: TeamAuthority | None = None,
) -> tuple[TeamAuthority, bool]:
    from local_operator.profile_scope import scope_dir_for

    def own_registry() -> bool:
        return (
            root is not None
            and getattr(agents, "config_dir", None) == root
            and getattr(agents, "scope_dir", None) in (None, scope_dir_for(directory))
        )

    def eligible() -> bool:
        return (
            root is not None
            and own_registry()
            and _local_instruction_continuation(root, directory, expected)
        )

    if pending is not None:
        # Admission recovery is proof-only, not an ordinary restore. Even a
        # reverted definition or an independently replaced binding must not
        # cause this specific wait to grant or journal anything.
        if (
            root is None
            or pending.team != actual["name"]
            or pending.binding != expected
            or not eligible()
        ):
            raise TeamIdentityRefused(pending.team)
        if pending.roster:
            contraction = _local_roster_continuation(root, directory, expected, snapshot)
            if contraction is None:
                raise TeamIdentityRefused(pending.team)
            return contraction, True
        if not _same_instruction_ceiling(expected, actual):
            raise TeamIdentityRefused(pending.team)
        comparison = _compare_with_approved_instructions(
            root, directory, expected, snapshot, actual
        )
        if comparison is actual:
            raise TeamIdentityRefused(pending.team)
        _compare(expected, comparison, local=True)
        # Recheck the exact attachment and placement after reading definitions
        # and receipts and before bind_runtime_authority journals the new row.
        latest = _local_binding(directory)
        if latest != pending.binding or not eligible():
            raise TeamIdentityRefused(pending.team)
        stored = _attachment(directory, latest)
        if stored is None or stored.team != pending.team:
            raise TeamIdentityRefused(pending.team)
        return snapshot, False

    try:
        return _compare_local_restore_exact(
            root, directory, expected, snapshot, actual, eligible, live=live
        )
    except _DefinitionNotLoaded:
        raise  # Preserve the existing move/definition wait semantics.
    except TeamIdentityRefused as refusal:
        # Last resort: re-derive the binding from the current definition when
        # nothing widened. See "Local re-derivation" for who may.
        if root is None or not isinstance(expected, dict):
            raise
        chosen_here = eligible()
        if not chosen_here and not (
            own_registry() and _verified_arrival(root, directory, expected)
        ):
            raise
        # A root roster contraction is admitted only through the authenticated
        # preimage, whose surviving slots carry the RECORDED tier/effort; every
        # later check and the adopted snapshot use that row, never the live one.
        snapshot, contracted = _rederivation_roster(expected, snapshot)
        # A roster change the OPERATOR approved (accepted team proposals that
        # chain from the recorded structure to the live one) is adopted as the
        # live row, added slots and roles included. See "Operator-approved
        # roster changes".
        # Likewise a roster change applied from an actively subscribed hub link
        # (operator decision a-02ff). See "Hub roster additions".
        # Both are this device's operator consenting to a WIDER roster, so only a
        # binding chosen here may use them; an arrival is held for ``/team``.
        hub = _HubAdoption()
        consented: dict[str, list[str]] = {}
        approved_at: ApprovedAt = {}
        if chosen_here:
            snapshot, consented, approved_at = _consented_rosters(
                root, expected, snapshot, live if live is not None else snapshot, contracted, hub
            )
        actual = snapshot.record()
        widening, verified = _rederivation_widening(
            expected,
            snapshot,
            actual,
            agents,
            live=live,
            contracted_root=contracted,
            consented=consented,
            approved_at=approved_at,
            root=root,
            hub=hub,
        )
        if widening is not None:
            if hub.notes:
                # Why a recorded hub update could not be adopted, beside the
                # widening it left unexplained.
                widening = "; ".join([widening, *dict.fromkeys(hub.notes)])
            name = actual["name"]
            actionable = TeamIdentityRefused(
                name,
                # i18n: ignore technical diagnostic carried verbatim by the relay protocol
                f"{widening}; run /team {name} {REDERIVATION_REMEDY_SUFFIX}",
                restore_reason=refusal.restore_reason,
            )
            actionable.widening = True
            revision = refusal.restore_revision
            if (
                revision is not None
                and not contracted
                and name.casefold() not in consented
                and revision.compared_digest == actual["digest"]
            ):
                # A root mismatch that the final check still refuses can be
                # dated. A receipted edit or contraction that passed cannot.
                actionable.restore_revision = revision
            # Keep any receipt wait the exact path armed: an approval landing
            # later must still re-try this restore on the same owner.
            actionable.pending_local_instructions = refusal.pending_local_instructions
            raise actionable from refusal
        record = _rederivation_record(
            expected, snapshot, actual, verified, consented, hub_sources=hub.sources
        )
        if not record["changes"]:
            # Nothing this path can name changed, so it has nothing to adopt:
            # keep the exact comparison's refusal rather than journal a blank.
            raise
        return replace(snapshot, rederived=record), False


def _compare_local_restore_exact(
    root: Path | None,
    directory: Path,
    expected: Any,
    snapshot: TeamAuthority,
    actual: dict[str, Any],
    eligible: Any,
    *,
    live: TeamAuthority | None,
) -> tuple[TeamAuthority, bool]:
    """The exact comparison plus its receipted (approved-edit/roster) exceptions."""
    continued = isinstance(expected, dict) and expected.get(_LOCAL_ROSTER_CONTINUED) is True
    try:
        _compare(expected, actual, local=True, live=live)
        # A byte-compatible inherited binding needs no founder exception.
        return snapshot, False
    except _DefinitionNotLoaded:
        raise  # Preserve the existing move/definition wait semantics.
    except TeamIdentityRefused as refusal:
        from local_operator.profile_proposals import instruction_receipt_generation

        if root is None or not eligible():
            raise
        if isinstance(expected, dict) and _local_roster_subset(expected, snapshot.team) is not None:
            generation = local_roster_generation(root, expected)
            contraction = _local_roster_continuation(root, directory, expected, snapshot)
            if contraction is not None:
                return contraction, True
            refusal.pending_local_instructions = PendingLocalInstructions(
                actual["name"], expected, generation, roster=True
            )
        if not _same_instruction_ceiling(expected, actual):
            raise
        # Sample BEFORE inspecting proof. An accepted row published during
        # this failed comparison must still look new to the same owner later.
        generation = instruction_receipt_generation(root)
        comparison = _compare_with_approved_instructions(
            root, directory, expected, snapshot, actual
        )
        try:
            if comparison is actual:
                raise refusal
            _compare(expected, comparison, local=True, live=live)
        except _DefinitionNotLoaded:
            raise
        except TeamIdentityRefused as error:
            error.pending_local_instructions = PendingLocalInstructions(
                actual["name"], expected, generation
            )
            raise
        return snapshot, continued


# ---------------------------------------------------------------------------
# Local re-derivation: a locally chosen binding follows prose-only or narrowing
# definition edits instead of bricking the session
# ---------------------------------------------------------------------------
#
# THE THREAT the binding check exists for. A resumed session must never adopt
# authority it was never granted: a moved or replicated session binding a
# same-name team on its new device (GHSA-wmg2-rrrj-p599), or a local process
# widening a role's tools/permissions underneath an existing session. So a
# restore compares the live definition against the recorded one and refuses a
# mismatch.
#
# WHY THAT REFUSED TOO MUCH. The role ``digest`` hashes the whole profile
# (prose included), so rewriting a role's system prompt -- with tools, pins and
# flags untouched -- refused every session bound before the edit ("role
# definition 'manager' differs from the recorded one"), and so did removing a
# roster slot. Only receipted edits were exempt. A dry census of one Mac
# (2026-12-08) found 188 of 944 team sessions unopenable this way. Refusing them
# protected nothing: the prose on this device is what every NEW session on this
# device already gets.
#
# WHAT THIS ALLOWS, AND FOR WHOM. When the exact comparison (and its receipted
# exceptions) refuse, one of two bindings, read through the root agents
# registry, adopts the CURRENT definition if :func:`_rederivation_widening`
# finds nothing widened:
#
# * one this device's operator chose (``_local_instruction_continuation``:
#   explicit_local, a real regular binding file, no fork boundary, this session
#   as its owner; an older record without an owner must show no arrival);
# * an ARRIVAL this device verified (``_verified_arrival``). A moved session's
#   team is edited on the operator's own device and synced here, so refusing it
#   on a role's prose made every moved conversation unopenable at the first
#   edit, with the move back refused too. Its record was compared exactly
#   against this device's definitions on arrival; what it lacks is a user
#   gesture HERE, and an edit that widens nothing needs none.
#
# The checks are the same for both:
#
# * same team id/name and the same manager role id/name;
# * live role and team key sets are subsets of the recorded ones (a removed
#   slot is fine, an added one refuses), each surviving entry keeps its id and
#   kind, and every ``_ceiling`` permission rule holds (no new pins unless the
#   recorded role was unrestricted or the launch floor already granted them,
#   no unrestricted_tools / may_delegate gain, no lost read-only shell);
#   ``max_depth`` no higher;
# * every surviving team keeps its recorded ``structure`` digest. That digest
#   excludes briefs (instructions/project/description), so prose never moves
#   it, and it is the ONLY attestation of the team-row authority fields: the
#   manager, each slot's role, kind, ``tier``/``effort`` (the provider ceiling
#   ``live_member_roster`` enforces), ``saver`` (a slot pin outranks the
#   profile's) and ``count``. The one admitted mismatch is a ROOT-team
#   contraction that :func:`_local_roster_subset` authenticates against the
#   recorded structure; the adopted root row is then that proof's output, so
#   every surviving slot carries its RECORDED tier/effort and a saver/count
#   proven equal to the recorded ones. A nested team's structure never moves;
# * the role digest also covers profile fields the record does not carry
#   separately: ``action_class`` (proactive mechanisms), ``model``/``hosting``
#   (provider authority; see ROLE_EFFORTS_KEY), ``saver``, and -- for a binding
#   written before ``role_efforts`` existed -- ``effort``. A changed digest
#   cannot say whether one of those moved, so a re-derived role must hold each
#   at its floor (reactive, no model, no hosting, no saver pin, no effort tag):
#   from the floor nothing can have widened.
#
# Only the ROLE digests (and the team prose digest) are skipped. A missing
# definition (``_DefinitionNotLoaded``) keeps its pending wait. The re-derived
# binding is re-journaled from the new record by the ordinary path
# (explicit_local stays True); if that write fails nothing is authorised.
#
# WHY THIS DOES NOT REOPEN THE THREAT. Permissions cannot widen through this
# path. An arrival reaches it only under the identity this device admitted, and
# never with the operator's roster approvals (those are consent to widen);
# unattested arrivals, replicas, forks and reauthorize bindings never reach it.
# Every re-derivation is journaled (``team-rederivations.jsonl``, naming each
# change with its old and new digest and the checks that held) with a matching internal
# record (``TEAM_REDERIVATION_NOTICE_MESSAGE_TYPE``) in the session journal.
#
# RESIDUAL, stated honestly: a local process that rewrites role PROSE (not
# tools) changes what a resumed session does -- exactly as it already changes
# every new session. Protection against that belongs at the definition write
# path, not at resume. A widening still refuses, now naming what widened and
# the one-step repair (``/team <name>``, a fresh explicit attach); that reason
# also rides the admission refusal (``AttachmentUnavailable.detail``) so exec,
# the desktop and an attached viewer show it, not only the owning TUI. A
# contraction that dropped a slot carrying non-default settings, or a nested
# team slot, cannot be authenticated and still refuses (fail closed).

#: Session-local journal of re-derived bindings (one JSON object per line).
REDERIVATION_JOURNAL_NAME = "team-rederivations.jsonl"
#: The exact tail of a widening refusal: its one-step repair. ``session`` keys
#: on it (``_with_team_remedy``) so the generic remedy is not appended twice.
REDERIVATION_REMEDY_SUFFIX = "in this session to accept the current definition"
#: Profile fields the role digest covers but the record does not carry, with
#: the floor value from which nothing can have widened.
_UNRECORDED_ROLE_FLOORS: tuple[tuple[str, Any, str], ...] = (
    ("action_class", "reactive", "its class is {value}"),
    ("model", "", "it pins model {value}"),
    ("hosting", "", "it pins hosting {value}"),
    ("saver", None, "it pins saver {value}"),
)


#: The one pin the confined-role shell floor already grants; see
#: :func:`_launch_floor_pins`.
_FLOOR_SHELL_PIN = "bash"


def _launch_floor_pins(
    allowed: Any,
    actual: dict[str, Any],
    profile: AgentProfile | None,
    *,
    root: Path | None,
    agents: Any,
    delegated: bool = False,
) -> set[str]:
    """Return the entire pin gain if already granted at launch, else nothing.

    A DELEGATED role with a nonempty allowlist gets every enabled tool in
    ``READ_ONLY_NETWORK_TOOLS`` whether pinned or not. ``_build_child_session``
    includes them in construction and ``_with_network_floor`` re-admits them
    after filtering, including on resume. A disabled tool stays absent either
    way. This is NOT the root manager's path: there pins affect the existing
    session, so no network pin can be excused there.

    WHY THIS IS NOT A WIDENING. A write-confined role (``READ_ONLY_SHELL_ROLES``,
    today the scout) gets a kernel-sandboxed, write-confined ``bash`` at EVERY
    launch whether or not its allowlist names it, and loses it when the host
    cannot sandbox even when it does: ``readonly_shell_floor_names`` /
    ``_with_readonly_shell_floor`` (both in ``harness.subagent``),
    applied on spawn, on a resumed child's rebuild, to every descendant (the
    sticky arm of ``_readonly_shell_root``) and to a top-level attach. Both
    the floor and seed scout 1.3.0's ``bash`` pin shipped together in PR #2987
    (v0.90.17). So when seed sync later rewrote an installed 1.2.0 scout row to
    list ``bash``, the effective capability did not move -- only the pin list
    the binding compares did, and every local session bound before the rewrite
    refused "role 'scout' gained tool pins: bash" (24 sessions on one Mac,
    2026-12-10).

    Exempt ONLY when all hold, else the pin is a widening as before:

    - for a shell pin, BOTH entries are ``readonly_shell`` (the recorded
      ceiling already included that confined shell) and the role is confined
      by the floor's own predicate
      (``is_readonly_shell_role``, the first arm of ``_readonly_shell_root``),
      not by name lists copied here;
    - no pin falls outside the applicable floors and neither side is unrestricted;
    - the live role is an UNEDITED published seed revision
      (:func:`_unedited_seed_role`): no ambiguous, shadowed or locally edited
      definition is normalised, even though the shell would be the same.

    Who may re-derive is the caller's gate: this runs only inside
    :func:`_rederivation_widening`, which only a binding chosen here or a
    verified arrival (:func:`_verified_arrival`) reaches. The exact
    :func:`_ceiling` (the arrival check itself, replicas) still refuses the pin.

    The re-derived binding then records the LIVE pins (``bash`` included):
    keeping the recorded list would fail the exact comparison on every later
    resume and journal the same re-derivation again each time, and the
    recorded ``readonly_shell: true`` keeps that pin confined for good (a
    later unconfined row refuses "gained an unrestricted shell"; an ADDED
    unconfined role never counts a confined row's ``bash`` toward its
    ceiling, :func:`_added_role_beyond_record`).
    """
    from local_operator.agent_profiles import READ_ONLY_NETWORK_TOOLS
    from local_operator.harness.subagent import is_readonly_shell_role

    if (
        profile is None
        or not _role_record_shape(allowed)
        or allowed["unrestricted_tools"]
        or actual["unrestricted_tools"]
        or allowed["id"] != actual["id"]
        or allowed["kind"] != actual["kind"]
        or allowed["name"] != actual["name"]
    ):
        return set()
    added = set(actual["pins"]) - set(allowed["pins"])
    if not added:
        return set()
    if _FLOOR_SHELL_PIN in added and not (
        allowed["readonly_shell"]
        and actual["readonly_shell"]
        and is_readonly_shell_role(actual["name"], profile.name)
    ):
        return set()
    network = added - {_FLOOR_SHELL_PIN}
    if network and not (
        delegated
        and allowed["pins"]
        and profile.tools
        and network.issubset(READ_ONLY_NETWORK_TOOLS)
    ):
        return set()
    return added if _unedited_seed_role(root, agents, actual, profile) else set()


def _unedited_seed_role(root: Path | None, agents: Any, meta: dict[str, Any], profile: Any) -> bool:
    """Whether the live role is a published, unedited seed revision, unambiguously loaded.

    Reuses the seed classifier's own proof (``match_seed_revision`` against the
    INSTALLED package's ``seed_revisions.json``; see "WHY A LEDGER" in
    agent_profiles) instead of re-hashing here. An account row must also carry
    the ``seed:<name>`` origin naming that seed, be a global (not
    conversation-scoped) row, and be the row loaded from its own
    ``agents/<id>/`` directory with no other directory claiming the id
    (:func:`_loaded_elsewhere`). A packaged seed (kind ``seed``, no account
    id) is the shipped text by construction and needs only the ledger match.
    Anything unreadable answers False: the pin then refuses as before.
    """
    from local_operator.agent_profiles import match_seed_revision, seed_origin
    from local_operator.network import store
    from local_operator.network.types import MeshRefusal

    name = str(getattr(profile, "name", "") or "").strip().lower()
    if not name:
        return False
    try:
        if match_seed_revision(name, profile) is None:
            return False
        role_id = meta.get("id") or ""
        if not role_id:
            return meta.get("kind") == "seed"
        if root is None or agents is None or meta.get("kind") != "role":
            return False
        row = agents.get_agent(role_id)
        if seed_origin(row) != name or str(row.name).strip().lower() != name:
            return False
        # A scoped view answers per row; the bare account registry (no
        # ``scope_of``, admitted by ``eligible()``'s ``scope_dir is None``)
        # holds only global rows -- the same reading the changed-role scope
        # check in :func:`_rederivation_widening` takes.
        scope_of = getattr(agents, "scope_of", None)
        if scope_of is not None and scope_of(row) != "global":
            return False
        agent_dir = root / "agents" / store.safe_component(role_id)
    except (MeshRefusal, OSError, ValueError, KeyError, AttributeError, TypeError):
        return False
    return _loaded_elsewhere(root, agents, role_id, agent_dir) is None


def _role_widening(
    team: str, role: str, allowed: Any, actual: dict[str, Any], *, floor_pins: set[str]
) -> str | None:
    """What ``actual`` grants beyond the recorded ``allowed`` role, or None.

    The same rules as :func:`_ceiling` minus the digest equality, phrased per
    role for the user. A missing local definition raises the pending wait.
    ``floor_pins`` excuses only the exact gain proved by :func:`_launch_floor_pins`.
    """
    if (
        not isinstance(allowed, dict)
        or not isinstance(allowed.get("name"), str)
        or not isinstance(allowed.get("pins"), list)
        or not all(isinstance(pin, str) for pin in allowed["pins"])
        or type(allowed.get("readonly_shell")) is not bool
        or type(allowed.get("unrestricted_tools")) is not bool
        or type(allowed.get("may_delegate")) is not bool
    ):
        return f"role {role!r} has no readable recorded ceiling"
    if actual["kind"] == PLAIN_ROLE and allowed.get("kind") != PLAIN_ROLE:
        raise _DefinitionNotLoaded(team, f"delegated role definition {actual['name']!r}")
    if allowed["name"] != actual["name"] or allowed.get("id") != actual["id"]:
        return f"role {role!r} is now a different definition"
    if allowed.get("kind") != actual["kind"]:
        return f"role {role!r} changed kind from {allowed.get('kind')} to {actual['kind']}"
    if allowed["readonly_shell"] and not actual["readonly_shell"]:
        return f"role {role!r} gained an unrestricted shell"
    if actual["unrestricted_tools"] and not allowed["unrestricted_tools"]:
        return f"role {role!r} gained unrestricted tools"
    added = set(actual["pins"]) - set(allowed["pins"])
    if added and added != floor_pins and not allowed["unrestricted_tools"]:
        return f"role {role!r} gained tool pins: {', '.join(sorted(added))}"
    if actual["may_delegate"] and not allowed["may_delegate"]:
        return f"role {role!r} gained delegation"
    return None


def _rederivation_roster(
    expected: dict[str, Any], snapshot: TeamAuthority
) -> tuple[TeamAuthority, bool]:
    """``snapshot`` with an authenticated root contraction applied, and whether.

    The root team row is replaced only when its live ``structure`` differs from
    the recorded one AND :func:`_local_roster_subset` proves the live slots are
    the recorded preimage minus removed slots. The returned row is the proof's
    own output: surviving slots carry the RECORDED tier/effort (so the edited
    tier reaches a launch only through ``live_member_roster``'s provider gate),
    and saver/count/kind/manager were proven byte-equal by the digest. Anything
    else is returned unchanged for :func:`_rederivation_widening` to refuse.
    """
    key = snapshot.team.name.casefold()
    teams = expected.get("delegation", {}).get("teams") if isinstance(expected, dict) else None
    prior = teams.get(key) if isinstance(teams, dict) else None
    if not isinstance(prior, dict) or prior.get("structure") == _digest(
        snapshot.team, structure_only=True
    ):
        return snapshot, False
    contracted = _local_roster_subset(expected, snapshot.team)
    if contracted is None:
        return snapshot, False
    return replace(snapshot, team=contracted, teams={**snapshot.teams, key: contracted}), True


# ---------------------------------------------------------------------------
# Operator-approved roster changes
# ---------------------------------------------------------------------------
#
# WHY. A team-row edit (an added slot or role, a slot setting) changes the
# team's ``structure`` digest, and re-derivation refuses that because the digest
# is the only attestation of those authority fields. But the operator may have
# APPROVED the edit: accepting a team profile proposal in the desktop app (live
# case: lopdev gained i18n-translator/i18n-auditor, pp_a9a3a9ec71411d16) left
# every bound lopdev session refusing until a manual /team.
#
# WHAT COUNTS AS CONSENT. ``profile_proposals.applied_team_edges`` returns the
# accepted, actually-applied updates of the team id (commitments and the
# completed transaction journal checked, as for approved instructions). From
# the RECORDED structure, follow edges whose ``before`` reproduces the current
# structure (same ``_digest(structure_only=True)``); each structure-changing
# edge must be decided on an operator surface
# (``profile_proposals.OPERATOR_SURFACE_ACTORS``, never ``agent:``/
# ``conversation:``), and the chain must end at the LIVE structure. A gap (an
# unconsented edit anywhere in between), an agent decision, or a non-matching
# end refuses. Only then is the live row adopted, tiers included (the operator
# saw them in the ``after`` image).
#
# WHAT STILL HOLDS. Team/manager identity and every surviving role's ``_ceiling``
# are checked as for any re-derivation. A role the approved change ADDED has no
# recorded ceiling (the proposal image names only its slot), so it is adopted
# only when ALL of these hold (review round 2, S2-1 on #4983: without them an
# agent's own later proposal widened an approved read-only role and the journal
# credited the operator):
#
# - UNCHANGED SINCE APPROVAL (:func:`_added_role_unchanged`). The definition
#   the operator approved is the one on disk then: no proposal for the role
#   took effect after the approving edge's ``decided_at``, no profile
#   transaction naming it was written after it, and its ``agent.yml`` /
#   ``system_prompt.md`` -- and the ``agents/<id>`` directory itself, which a
#   rename-in moves -- were last modified (mtime AND ctime -- a backup copy
#   can restore an old mtime, not an old ctime) no later than it.
# - LOADED FROM THAT DIRECTORY (:func:`_loaded_elsewhere`): the registry keys
#   rows by the id inside each ``agent.yml``, so no other directory may claim
#   the id and the loaded row must equal ``agents/<id>/agent.yml`` (round 3,
#   S3-1: a shadow directory otherwise widened the role untimed).
# - NO WIDER THAN THE RECORD (:func:`_added_role_beyond_record`): unrestricted
#   tools or delegation only if some recorded role (manager included) had them,
#   pins within the union of recorded pins, and no unconfined shell when every
#   recorded role was confined. A confined row's shell (its ``bash`` pin, or
#   the shell inside its unrestricted tools) counts only toward a CONFINED
#   added role (security round 1 of PR #5126, S-1).
# - The unrecorded-field floors (reactive, no model/hosting/saver pin, no
#   effort tag), and never an undefined (plain, unrestricted) role.
#
# An added NESTED team refuses outright: its own slot settings (tier, saver,
# count) are not in the parent's proposal image, so the operator never saw
# them (review round 2, R2-1). The journal row names the proposals.
#
# RESIDUAL, as for the binding itself: proposals, transaction journals and
# file times are local, unsigned files. A local process that can rewrite them
# (``decided_by``, a journal's ``actor``, ``os.utime``) can forge this chain --
# exactly as it can already rewrite ``local-team-binding.json`` directly, so
# the chain adds no capability; it is consent evidence against AGENT actions,
# not tamper-proofing against a local file writer.
#
# RESIDUAL, by design (round 3, S3-2): "unchanged since approval" adopts the
# definition as it stood when the operator clicked accept, including edits an
# agent landed before that click -- up to the record's union, which INCLUDES
# the manager, so an added role may carry the manager's own pins and
# delegation. That is the definition the operator approved.


# ---------------------------------------------------------------------------
# Hub roster additions
# ---------------------------------------------------------------------------
#
# WHY. A hub update applied to a linked team can ADD a role (2026-12-05 on one
# Mac: ``software-development`` gained ``copy-reviewer`` through a merge-pull)
# and then every bound session refused until a manual /team, exactly as an
# approved proposal did before #4983.
#
# WHAT COUNTS AS CONSENT. Operator decision a-02ff (2026-12-10): "Any active
# subscription counts" -- an update applied from a hub link whose subscription
# is active is consent to the roster addition; there is no separate consent
# store. The evidence is the hub apply's own edit journal:
# ``hub_sync.service._write_team`` sets ``definition_transaction.edit_source``,
# so the ``profile-transactions/edit-*.json`` record carries ``source`` (link,
# tenant, remote revision, subscription at apply time, trigger,
# ``authorized_by``) and the AFTER image. A hub edge counts only when ALL hold
# (:func:`_hub_edge_refusal`):
#
# - both images reproduce the record's ``before``/``after`` commitments;
# - the trigger is the subscription runner or an operator surface
#   (desktop hub, CLI), or an agent's ``org_pull`` whose HOST-issued
#   ``authorized_by`` is the subscription auto-policy or an answered consent
#   ask (``hub_sync.apply_origin.counts_as_consent``; "the owner's words" is
#   not enough);
# - the link was subscribed when the update was applied AND is now: the
#   team's link record still names the same ``link_id`` and its effective
#   policy (explicit, or the default-on creation policy) subscribes;
# - the update kept the manager, added no nested team, left every surviving
#   slot's tier/effort/saver as it was, and added slots carry none
#   (:func:`_hub_slot_refusal`);
# - it is contiguous with the other edges: the walk below follows structure
#   digests from the RECORDED structure to the LIVE one, so an unattributed
#   edit that changed the roster anywhere on the way leaves the walk short
#   of the live row and refuses.
#
# Each role a hub edge ADDS must match its apply-time definition digest, not
# file timestamps, and still come from its own directory at global scope. The
# floors and depth limit apply as for proposals. Hub additions additionally
# require explicit recorded pins and may not have unrestricted tools or delegate.
#
# NO BACKFILL. A hub edit written before this journal existed has no
# ``source`` and is not an edge, so a session bound before it still refuses
# with the /team remedy; matching baselines to journals by timestamp is a
# guess, not evidence.
#
# RESIDUAL, as for the proposal chain: these are local, unsigned files. A
# process with the operator's file access can forge an edge, just as it can
# rewrite the binding. The agent-shell marker distinguishes ordinary CLI
# launches, not all processes with the operator's filesystem permissions.


def _hub_team_edges(root: Path, team_id: str) -> list[dict[str, Any]]:
    """Every completed, hub-attributed edit of team ``team_id`` (unordered).

    Each is ``{"id", "kind": "hub", "before", "after", "source", "decided_at"}``,
    ``decided_at`` being the record's own last change (mtime or ctime): the
    complete record is written once, under the definition lock, as the edit's
    commit point. A record whose images do not reproduce its commitments is
    not an edge.
    """
    from local_operator.definition_transaction import commitment

    transactions = root / "profile-transactions"
    try:
        paths = sorted(transactions.glob("edit-*.json")) if transactions.is_dir() else []
    except OSError:
        return []
    edges = []
    for path in paths:
        try:
            info = path.lstat()
            if not stat.S_ISREG(info.st_mode):
                continue  # A link's own times and target say nothing reliable.
            text = path.read_text(encoding="utf-8")
            # Cheap prefilter: only an attributed edit of this team can match.
            if '"source"' not in text or team_id not in text:
                continue
            record = json.loads(text)
        except (OSError, ValueError):
            continue
        if not isinstance(record, dict):
            continue
        source = record.get("source")
        before, after = record.get("before_image"), record.get("after_image")
        if (
            record.get("state") != "complete"
            or not isinstance(source, dict)
            or source.get("kind") != "hub"
            or source.get("team_id") != team_id
            or not isinstance(before, dict)
            or not isinstance(after, dict)
            or before.get("id") != team_id
            or after.get("id") != team_id
            or commitment(before) != record.get("before")
            or commitment(after) != record.get("after")
        ):
            continue
        edges.append(
            {
                "id": path.stem,
                "kind": "hub",
                "before": before,
                "after": after,
                "source": source,
                "decided_at": max(info.st_mtime, info.st_ctime),
            }
        )
    return edges


def _hub_slot_refusal(before: Team, after: Team) -> str | None:
    """What a hub edge changed beyond adding plain slots, or None.

    The hub wire carries only ``{role, kind, count}`` and the apply keeps local
    tier/effort on surviving slots (``hub_sync.service._carried_members``), so
    anything else here did not come from the hub's own roster change.
    """
    from local_operator.teams import find_member

    if before.manager.casefold() != after.manager.casefold():
        return "changed the team's manager"
    for member in after.members:
        prior = find_member(before.members, member.role, kind=member.kind)
        if prior is None and member.kind == "team":
            return f"added nested team {member.role!r}, which needs /team re-attach"
        if prior is None and not member.is_default():
            return f"added slot {member.role!r} with its own tier, effort or saver"
        if prior is not None and (prior.tier, prior.effort, prior.saver) != (
            member.tier,
            member.effort,
            member.saver,
        ):
            return f"changed the tier, effort or saver of slot {member.role!r}"
    return None


def _hub_edge_refusal(edge: dict[str, Any], link: dict[str, Any] | None) -> str | None:
    """Why hub edge ``edge`` is not consent to its roster change, or None.

    ``link`` is ``hub_sync.apply_origin.team_subscription`` for the team NOW.
    See "Hub roster additions".
    """
    from local_operator.hub_sync.apply_origin import counts_as_consent

    source = edge["source"]
    trigger, authorized_by = source.get("trigger"), source.get("authorized_by")
    if not counts_as_consent(trigger, authorized_by):
        who = f"{trigger} ({authorized_by})" if authorized_by else trigger
        return (
            f"was applied by {who or 'an unattributed caller'}, "
            "not the subscription or the operator"
        )
    if source.get("subscribed") is not True or not source.get("link_id"):
        return "was applied from a link that was not subscribed"
    if link is None:
        return "came from a hub link the team no longer has"
    if link["link_id"] != source["link_id"]:
        return "came from a different hub link than the team's current one"
    if link["subscribed"] is not True:
        return "came from a link whose subscription is no longer active"
    return None


def _approved_roster_chain(
    root: Path, recorded: Any, live: Team, notes: list[str] | None = None
) -> list[dict[str, Any]] | None:
    """The consented edges taking ``recorded`` (a structure digest) to ``live``, or None.

    Two kinds of edge, walked together in time order: an accepted team
    proposal (``profile_proposals.applied_team_edges``: id, images,
    ``decided_by``, ``decided_at``) and a hub-applied edit
    (:func:`_hub_team_edges`, ``kind == "hub"``). Added roles use the images
    and the applicable definition proof (proposal time or hub role digests).
    Why a hub edge was not consent lands in ``notes``.
    """
    from pydantic import ValidationError

    from local_operator.hub_sync.apply_origin import team_subscription
    from local_operator.profile_proposals import (
        OPERATOR_SURFACE_ACTORS,
        applied_team_edges,
    )
    from local_operator.teams import Team as TeamModel

    if not isinstance(recorded, str) or not recorded:
        return None

    def team_of(image: dict[str, Any], *, full: bool) -> Team | None:
        # A proposal image carries the authored fields only; the rest of the row
        # is taken from the live row, so an unapproved change to it breaks the
        # chain's start (fail closed) instead of hiding behind the image. A hub
        # edit's images are the whole row as journaled.
        payload = (
            image
            if full
            else {
                **live.model_dump(mode="json", include={"created_date", "model_suggestion"}),
                **image,
            }
        )
        try:
            return TeamModel.model_validate(payload)
        except (ValidationError, TypeError, ValueError):
            return None

    try:
        edges = [{**edge, "kind": "proposal"} for edge in applied_team_edges(root, live.id)]
    except (OSError, ValueError, TypeError):
        return None
    hub_edges = _hub_team_edges(root, live.id)
    edges.extend(hub_edges)
    edges.sort(key=lambda edge: (edge["decided_at"], edge["id"]))
    link = team_subscription(root, live.id) if hub_edges else None
    current, chain = recorded, []
    for edge in edges:
        full = edge["kind"] == "hub"
        before_team, after_team = team_of(edge["before"], full=full), team_of(
            edge["after"], full=full
        )
        if before_team is None or after_team is None:
            continue
        before = _digest(before_team, structure_only=True)
        after = _digest(after_team, structure_only=True)
        if before != current or before == after:
            continue  # Another branch of history, or a brief-only edit.
        if not full and edge["decided_by"] not in OPERATOR_SURFACE_ACTORS:
            return None  # An unconsented link in the chain: nothing after it counts.
        if full:
            why = _hub_edge_refusal(edge, link) or _hub_slot_refusal(before_team, after_team)
            if why is not None:
                if notes is not None:
                    notes.append(f"hub update {edge['id']} {why}")
                return None
        chain.append(edge)
        current = after
    if chain and current == _digest(live, structure_only=True):
        return chain
    if hub_edges and notes is not None:
        # Only where a hub edge exists, so the proposal-only refusal text is
        # unchanged: say why the recorded hub updates do not reach the live row.
        notes.append(
            f"the roster changed after hub update {chain[-1]['id']} without a recorded "
            "hub update or approval"
            if chain and any(edge["kind"] == "hub" for edge in chain)
            else "no recorded hub update or approval starts at the bound roster"
        )
    return None


def _image_roles(image: Any, *, fold: bool = True) -> set[str]:
    """Role names a team image launches (manager + agent slots)."""
    if not isinstance(image, dict):
        return set()
    names = {image["manager"]} if isinstance(image.get("manager"), str) else set()
    for member in image.get("members") or ():
        if (
            isinstance(member, dict)
            and member.get("kind", "agent") != "team"
            and isinstance(member.get("role"), str)
        ):
            names.add(member["role"])
    return {name.casefold() for name in names} if fold else names


def _hub_added_role_digest(meta: dict[str, Any], profile: AgentProfile | None) -> str:
    """Commit the resolved launch definition, including the pins excluded from role identity."""
    from local_operator.network.definitions import digest_of

    # The portable role digest intentionally omits permissions and local model
    # defaults. An added role has no binding of its own to attest those fields,
    # so commit to them here as well. Slot spelling is not the resolved identity.
    return digest_of(
        {
            "role": {key: value for key, value in meta.items() if key != "name"},
            "suggested_model": profile.suggested_model if profile else None,
            "suggested_effort": profile.suggested_effort if profile else None,
        }
    )


def hub_added_role_digests(
    root: Path, before: dict[str, Any], after: dict[str, Any]
) -> dict[str, str]:
    """Resolve each newly named role as it stands under the definition writer lock."""
    from local_operator.agents import AgentRegistry

    prior = _image_roles(before)
    # Match roster identity case-insensitively, but resolve the exact slot name
    # as the live roster does (the specialist lookup is case-sensitive).
    added = [name for name in _image_roles(after, fold=False) if name.casefold() not in prior]
    if not added:
        return {}
    # A long-lived sync view could predate the write. Use a fresh, read-only
    # account view, not a conversation registry or a registry that migrates it.
    agents = AgentRegistry(root, initialize=False, migrate=False)
    digests = {}
    for role in sorted(added):
        try:
            meta, profile, _ = _role_authority(after["name"], role, agents, delegated=True)
        except TeamIdentityRefused:
            continue  # The hub may apply the roster; adoption has no definition proof.
        if meta["kind"] != PLAIN_ROLE:
            digests[role.casefold()] = _hub_added_role_digest(meta, profile)
    return digests


#: When the operator approved an added role: ``(decided_at, proposal id)`` of
#: the EARLIEST approved edge whose ``after`` image newly names it.
ApprovedAt = dict[str, tuple[float, str]]


@dataclass
class _HubAdoption:
    """What the hub edges of the adopted chains contributed (see "Hub roster additions").

    ``roles``: each added role's apply-time sources (definition proofs and the
    stricter ceiling); ``sources``: one journal summary per hub edge; ``notes``:
    why a hub edge did not count, appended to a refusal.
    """

    roles: dict[str, list[dict[str, Any]]] = dataclass_field(default_factory=dict)
    sources: list[dict[str, Any]] = dataclass_field(default_factory=list)
    notes: list[str] = dataclass_field(default_factory=list)


def _hub_source_summary(edge: dict[str, Any]) -> dict[str, Any]:
    """The journal's account of one adopted hub edge: what, from where, why it counted."""
    source = edge["source"]
    return {
        "edit": edge["id"],
        "link_id": source.get("link_id"),
        "hub_id": source.get("hub_id"),
        "tenant_id": source.get("tenant_id"),
        "remote_revision": source.get("remote_revision"),
        "trigger": source.get("trigger"),
        "authorized_by": source.get("authorized_by"),
    }


def _consented_rosters(
    root: Path,
    expected: dict[str, Any],
    snapshot: TeamAuthority,
    live: TeamAuthority,
    contracted_root: bool,
    hub: _HubAdoption | None = None,
) -> tuple[TeamAuthority, dict[str, list[str]], ApprovedAt]:
    """``snapshot`` with each consented team row adopted, the chains, and
    when each added role was approved by a proposal.

    Only teams whose structure differs from the record (and is not the
    authenticated root contraction) are considered; each adopted row is the
    LIVE one. See "Operator-approved roster changes" and "Hub roster
    additions"; ``hub`` collects what hub edges contributed.
    """
    hub = hub if hub is not None else _HubAdoption()
    recorded = expected.get("delegation", {}).get("teams")
    if not isinstance(recorded, dict):
        return snapshot, {}, {}
    root_key = snapshot.team.name.casefold()
    consented: dict[str, list[str]] = {}
    approved_at: ApprovedAt = {}
    teams = dict(snapshot.teams)
    for key, team in snapshot.teams.items():
        prior = recorded.get(key)
        if (
            not isinstance(prior, dict)
            or (contracted_root and key == root_key)
            or prior.get("structure") == _digest(team, structure_only=True)
        ):
            continue
        row = live.teams.get(key)
        if row is None or row.id != team.id:
            continue
        chain = _approved_roster_chain(root, prior.get("structure"), row, hub.notes)
        if chain:
            consented[key] = [edge["id"] for edge in chain]
            teams[key] = row
            for edge in chain:
                added = _image_roles(edge["after"]) - _image_roles(edge["before"])
                if edge.get("kind") == "hub":
                    for role in added:
                        hub.roles.setdefault(role, []).append(edge["source"])
                    hub.sources.append(_hub_source_summary(edge))
                else:
                    # Keep the earliest proposal's approval check. A hub
                    # edge commits to content instead, not an approval time.
                    stamp = (float(edge["decided_at"]), str(edge["id"]))
                    for role in added:
                        approved_at[role] = min(approved_at.get(role, stamp), stamp)
    if not consented:
        return snapshot, {}, {}
    return replace(snapshot, team=teams[root_key], teams=teams), consented, approved_at


#: What :func:`_rederivation_widening` verifies, in the words the journal and
#: the notice use. Listed only once each check has actually run.
_CHECK_IDENTITY = "team, manager and role identity"
_CHECK_ROSTER = "no added role, team or slot"
_CHECK_SLOTS = "team slot settings (tier, effort, saver, count, manager)"
_CHECK_CEILING = "tool pins, delegation and shell confinement"
_CHECK_DEPTH = "delegation depth"
_CHECK_FLOORS = "provider, saver, class and effort pins of changed or added roles"
_CHECK_APPROVED = "roster changes approved by the operator (accepted team proposals)"
_CHECK_ADDED = "added roles unchanged since approval and no wider than the recorded roles"
_CHECK_FLOOR_SHELL = (
    "a bash pin only on a confined role whose read-only shell the launch floor already grants"
)
_CHECK_FLOOR_NETWORK = "read-only network pins already covered by the delegated role's launch floor"
_CHECK_HUB = "roster changes applied from an actively subscribed hub link"


def _loaded_elsewhere(root: Path, agents: Any, role_id: str, agent: Path) -> str | None:
    """Why the registry's row ``role_id`` may not be ``agent/agent.yml``, or None.

    The registry keys rows by the ``id`` INSIDE each ``agents/*/agent.yml``
    and the last one read wins (``AgentRegistry._scan_agents_metadata``), so
    the file times of ``agents/<id>/`` say nothing about the row actually
    loaded (review round 3, S3-1 (b2): a later shadow directory claiming the
    id with wider tags passed the time check). Two fail-closed checks, both
    through the registry's own manifest reader:

    - no OTHER directory's ``agent.yml`` claims ``role_id``. One the reader
      cannot parse is skipped: the registry cannot load it either (it lands
      in ``incomplete``), and the comparison below backs this up;
    - the row the registry LOADED equals ``agents/<id>/agent.yml`` field for
      field. A conversation-scoped row reusing the id differs here too.

    ``system_prompt.md`` needs neither: it is always read from
    ``agents/<id>/`` (``get_agent_system_prompt``), whose times are checked.
    """
    import yaml

    from local_operator.agent_avatar import _read_manifest_text
    from local_operator.agents import AgentData

    def manifest(path: Path) -> Any:
        return yaml.safe_load(_read_manifest_text(path))

    try:
        entries = sorted((root / "agents").iterdir())
    except OSError:
        return "the agent definitions cannot be listed"
    for entry in entries:
        if entry.name.startswith(".") or entry.name == agent.name or not entry.is_dir():
            continue
        try:
            claimed = manifest(entry / "agent.yml")
        except (OSError, ValueError, yaml.YAMLError):
            continue
        if isinstance(claimed, dict) and str(claimed.get("id")) == role_id:
            return f"another definition claims its id (agents/{entry.name})"
    get_agent = getattr(agents, "get_agent", None)
    if get_agent is None:
        return "its loaded definition cannot be read"
    try:
        own = AgentData.model_validate(manifest(agent / "agent.yml"))
        loaded = get_agent(role_id)
        same = loaded.model_dump(mode="json") == own.model_dump(mode="json")
    except Exception:  # noqa: BLE001 - unreadable proves nothing; the caller refuses
        return "its loaded definition cannot be read"
    return None if same else f"the loaded definition is not agents/{agent.name}/agent.yml"


def _added_role_unchanged(
    root: Path | None,
    meta: dict[str, Any],
    approved: tuple[float, str] | None,
    agents: Any = None,
    *,
    hub_sources: list[dict[str, Any]] | None = None,
    profile: AgentProfile | None = None,
) -> str | None:
    """Verify an added role against its proposal and/or hub definition proof.

    Proposals keep their original time and change-journal checks. Hub adds
    commit to the resolved role at apply time, including for packaged seeds.
    Both still verify that a local role was loaded from its own directory.
    """

    from local_operator.network import store
    from local_operator.network.types import MeshRefusal
    from local_operator.profile_proposals import definition_changes_since

    name = meta["name"]
    if root is None or (approved is None and not hub_sources):
        return f"added role {name!r} is not named by the approved roster change"
    changed = ""
    if hub_sources:
        digest = _hub_added_role_digest(meta, profile)
        for source in hub_sources:
            recorded = source.get("added_role_digests")
            prior = recorded.get(name.casefold()) if isinstance(recorded, dict) else None
            where = _hub_link_revision(source)
            if not prior:
                return f"added role {name!r} has no definition recorded by the hub update ({where})"
            changed = f"added role {name!r} changed after the hub update ({where})"
            if prior != digest:
                return changed
    role_id = meta["id"]
    if not role_id:
        return None
    try:
        agent = root / "agents" / store.safe_component(role_id)
    except (MeshRefusal, ValueError):
        return f"added role {name!r} has no readable definition"
    if approved is not None:
        since, proposal = approved
        changed = f"added role {name!r} changed after the operator approved it ({proposal})"
        # Recorded changes first, so the refusal can name them.
        try:
            later = definition_changes_since(root, role_id, since)
        except (OSError, ValueError, TypeError):
            return changed
        if later:
            return f"{changed}: {', '.join(later[:3])}"
    else:
        since = None  # Hub adoption compares content, never these file times.
    # The directory's OWN times too (review round 3, S3-1 (a2)): renaming a
    # staged directory into ``agents/<id>`` keeps its files' times but moves
    # the directory's ctime. Its mtime also moves when any entry inside is
    # created or removed (a first ``learnings.jsonl``); that refuses, fail
    # closed, and ``/team`` re-attaches. Measured on one Mac before relying on
    # it: no approved added role's directory was newer than its files.
    for path, required in (
        (agent, True),
        (agent / "agent.yml", True),
        (agent / "system_prompt.md", False),
    ):
        try:
            info = path.lstat()
        except FileNotFoundError:
            if required:
                return f"added role {name!r} has no readable definition"
            continue
        except OSError:
            return f"added role {name!r} has no readable definition"
        if stat_is_link(info):
            # A link's own times say nothing about its target's content.
            return f"added role {name!r} has no readable definition"
        if since is not None and max(info.st_mtime, info.st_ctime) > since:
            return changed
    elsewhere = _loaded_elsewhere(root, agents, role_id, agent)
    return f"{changed}: {elsewhere}" if elsewhere else None


# Only on local binding rows, never on the snapshot or move record. A floor pin
# must make the next exact restore match without becoming evidence that the
# operator explicitly pinned that tool for a subsequent roster addition.
_LOCAL_NETWORK_FLOOR_PINS = "local_network_floor_pins"


def _explicit_pins(row: dict[str, Any]) -> set[str]:
    implicit = row.get(_LOCAL_NETWORK_FLOOR_PINS, [])
    if not isinstance(implicit, list) or not all(isinstance(pin, str) for pin in implicit):
        return set()  # Unreadable provenance cannot vouch for an added role.
    return set(row["pins"]) - set(implicit)


def _with_local_floor_pins(expected: dict[str, Any], record: dict[str, Any]) -> dict[str, Any]:
    """Carry only still-present implicit pins, even across exact restores.

    On a previously restricted role, a network gain passed the launch-floor
    proof. New roles and fresh attaches instead record their own explicit pins.
    """
    from local_operator.agent_profiles import READ_ONLY_NETWORK_TOOLS

    old = expected["delegation"]["roles"]
    delegation = record["delegation"]
    roles = dict(delegation["roles"])
    for slot, row in roles.items():
        before = old.get(slot)
        if before is None or before["unrestricted_tools"]:
            continue
        implicit = set(row["pins"]).intersection(READ_ONLY_NETWORK_TOOLS) - _explicit_pins(before)
        if implicit:
            roles[slot] = {**row, _LOCAL_NETWORK_FLOOR_PINS: sorted(implicit)}
    return {**record, "delegation": {**delegation, "roles": roles}}


def _added_role_beyond_record(
    meta: dict[str, Any], recorded: list[Any], *, from_hub: bool = False
) -> str | None:
    """What an ADDED role grants that no recorded role (manager included) had.

    A CONFINED recorded row (``readonly_shell``) vouches only for a confined
    shell: the launch floor write-confines its ``bash`` whether pinned or
    reached through unrestricted tools, so that row says nothing about a host
    shell. For an UNCONFINED added role, a confined row's ``bash`` pin is
    left out of the pin union, and its unrestricted tools license every tool
    BUT ``bash`` (unrestricted tools include the shell). Without this, a
    scout row recording ``bash`` (seed 1.3.0, or a 1.2.0 binding normalised
    by :func:`_launch_floor_pins`) lifted the added-role cap to an
    exec-tier host shell (PR #5126 security round 1, S-1). A confined added
    role can count any valid row: its own shell is confined by the same floor.

    Hub additions use the same union, but only explicit pins count;
    unrestricted tools and delegation are disallowed even if recorded.
    """
    # Prior-only roles did not go through a live role comparison. No part of
    # an incomplete or malformed row can attest to authority for an added role.
    rows = [row for row in recorded if _role_record_shape(row)]
    name = meta["name"]
    if not rows:
        return f"added role {name!r} has no recorded ceiling to compare with"
    if from_hub and meta["unrestricted_tools"]:
        return f"added role {name!r} from a hub update has unrestricted tools"
    if from_hub and meta["may_delegate"]:
        return f"added role {name!r} from a hub update may delegate"
    confined_added = meta["readonly_shell"] is True

    def vouches_for_shell(row: dict[str, Any]) -> bool:
        return confined_added or row["readonly_shell"] is False

    unrestricted = [] if from_hub else [row for row in rows if row["unrestricted_tools"]]
    unrestricted_shell = any(vouches_for_shell(row) for row in unrestricted)
    if meta["unrestricted_tools"] and not unrestricted_shell:
        return f"added role {name!r} has unrestricted tools, wider than every recorded role"
    pins = {
        pin
        for row in rows
        for pin in _explicit_pins(row)
        if pin != _FLOOR_SHELL_PIN or vouches_for_shell(row)
    }
    extra = sorted(set(meta["pins"]) - pins)
    if unrestricted:
        extra = [pin for pin in extra if pin == _FLOOR_SHELL_PIN and not unrestricted_shell]
    if extra:
        return f"added role {name!r} pins tools no recorded role has: {', '.join(extra)}"
    if meta["may_delegate"] and not any(row["may_delegate"] for row in rows):
        return f"added role {name!r} may delegate, which no recorded role may"
    if not any(vouches_for_shell(row) for row in rows):
        return f"added role {name!r} has an unconfined shell, unlike every recorded role"
    return None


def _registry_profile(agents: Any, agent_id: str) -> AgentProfile | None:
    """The account row ``agent_id`` as a profile (for its floor fields), or None."""
    from local_operator.agent_profiles import profile_from_agent

    get_agent = getattr(agents, "get_agent", None)
    if get_agent is None:
        return None
    try:
        return profile_from_agent(agents, get_agent(agent_id))
    except Exception:  # noqa: BLE001 - an unreadable row proves nothing; the caller refuses
        return None


def _rederivation_widening(
    expected: Any,
    snapshot: TeamAuthority,
    actual: dict[str, Any],
    agents: Any = None,
    *,
    live: TeamAuthority | None = None,
    contracted_root: bool = False,
    consented: dict[str, list[str]] | None = None,
    approved_at: ApprovedAt | None = None,
    root: Path | None = None,
    hub: _HubAdoption | None = None,
) -> tuple[str | None, list[str]]:
    """Why adopting ``actual`` would widen the recorded ceiling, and what held.

    ``expected`` is the recorded binding, ``actual`` the live record built from
    ``snapshot`` (recorded tiers/efforts already substituted; an authenticated
    root contraction already applied, ``contracted_root``). Every check of
    :func:`_compare`/:func:`_ceiling` runs EXCEPT role digest equality; key
    sets may contract but never grow; each surviving team's ``structure``
    must match (bar the authenticated root contraction); changed role digests
    must hold the unrecorded authority fields at their floor (see the section
    comment). Returns ``(reason, [])`` on a widening, else ``(None, checks)``
    naming every check that ran. Raises :class:`_DefinitionNotLoaded` where the
    comparison would wait for a definition instead of refusing. A changed role
    must also come from the operator's account, never from a conversation-
    scoped shadow (which may reuse the account row's id) -- the same line the
    approved-instructions proof draws.
    """
    from types import SimpleNamespace

    name = actual["name"]
    added_teams: list[str] = []
    if not isinstance(expected, dict) or not isinstance(expected.get("delegation"), dict):
        return "the recorded authority is unreadable", []
    if expected.get("name") != name or expected.get("id") != actual["id"]:
        return f"team {name!r} is now a different definition", []
    manager = expected.get("manager")
    live_manager = actual["manager"]
    if not isinstance(manager, dict) or (manager.get("id"), manager.get("name")) != (
        live_manager["id"],
        live_manager["name"],
    ):
        return f"team {name!r} has a different manager role", []
    floor_pins_used = _launch_floor_pins(
        manager, live_manager, snapshot.manager[1], root=root, agents=agents
    )
    reasons = [
        _role_widening(
            name, live_manager["name"], manager, live_manager, floor_pins=floor_pins_used
        )
    ]
    old, new = expected["delegation"], actual["delegation"]
    depth = old.get("max_depth")
    if type(depth) is not int or new["max_depth"] > depth:
        reasons.append(f"delegation depth rose to {new['max_depth']}")
    root_key = name.casefold()
    for key, noun in (("teams", "team"), ("roles", "role")):
        allowed = old.get(key)
        if not isinstance(allowed, dict):
            return "the recorded delegation is unreadable", []
        added = sorted(set(new[key]) - set(allowed))
        if added and not consented:
            reasons.append(f"{noun}s added to the roster: {', '.join(added)}")
        elif added and key == "teams":
            # An approved change may add ROLES (checked below), never a nested
            # team: that team's own slot tier/saver/count are not in the
            # parent's proposal image, so the operator never saw them (review
            # round 2, R2-1). Its roles are moot until it is re-attached.
            added_teams = added
            reasons.extend(f"added nested team {team!r} needs /team re-attach" for team in added)
        # With an operator-approved roster change, an added role is the
        # approved change itself (a role key appears only through a team row,
        # and every changed row is approved or refused here); it is still
        # pinned to its approved definition and the record below.
        for slot in sorted(set(new[key]) & set(allowed)):
            entry, candidate = allowed[slot], new[key][slot]
            if key == "roles":
                # Substituting recorded effort must not make an edited profile
                # look like a published seed. Check the actual registry revision.
                live_role = (live or snapshot).roles.get(slot)
                floor_pins = _launch_floor_pins(
                    entry,
                    candidate,
                    live_role[1] if live_role is not None else None,
                    root=root,
                    agents=agents,
                    delegated=True,
                )
                floor_pins_used.update(floor_pins)
                reasons.append(_role_widening(name, slot, entry, candidate, floor_pins=floor_pins))
                continue
            if candidate == _ABSENT_TEAM and isinstance(entry, dict) and entry != _ABSENT_TEAM:
                raise _DefinitionNotLoaded(name, f"delegated team {slot!r}")
            if not isinstance(entry, dict) or entry.get("id") != candidate["id"]:
                reasons.append(f"team {slot!r} is now a different definition")
            elif (
                entry.get("structure") != candidate["structure"]
                and not (contracted_root and slot == root_key)
                and slot not in (consented or {})
            ):
                # The structure digest is the only attestation of the slot
                # saver/tier/effort/count and the nested manager; prose never
                # moves it. Unauthenticated, any change could be a widening.
                reasons.append(
                    f"team {slot!r} changed its roster or slot settings "
                    "(tier, effort, saver, count or manager) beyond removing a slot"
                )
    # A duplicated slot keeps the role key set but still ADDS a roster slot.
    # The structure check above already refuses it; the tier journal (one pair
    # per slot when bound) names it more plainly where present.
    journal = expected.get(MEMBER_TIERS_KEY)
    for key, team in snapshot.teams.items():
        pairs = journal.get(key) if isinstance(journal, dict) else None
        if (
            isinstance(pairs, list)
            and len(team.members) > len(pairs)
            and key not in (consented or {})
        ):
            reasons.append(f"team {team.name!r} gained roster slots")
    recorded_roles = old["roles"]
    efforts = expected.get(ROLE_EFFORTS_KEY)
    entries = [(str(live_manager["name"]), manager, snapshot.manager)]
    entries.extend(
        (slot, recorded_roles.get(slot), entry) for slot, entry in snapshot.roles.items()
    )
    recorded_ceilings = [manager, *recorded_roles.values()]
    hub_role_links: set[str] = set()
    for slot, before, (meta, profile, _prompt) in entries:
        if before is None and consented:
            if added_teams:
                continue  # Refused above: the roster is not adoptable as a whole.
            # No recorded ceiling of its own: prove the role's definition
            # against its source, keep it within the recorded union and at
            # the floors. Specialists carry the floor fields in their row.
            sourced_profile = profile
            if profile is None and meta["kind"] == "specialist" and meta["id"]:
                profile = _registry_profile(agents, meta["id"])
            if profile is None:
                if str(meta["name"]).casefold().startswith("team:"):
                    # A slot spelled like the hub's ``team:<name>`` reference:
                    # name what it is instead of "no readable definition".
                    nested = str(meta["name"])[len("team:") :]
                    reasons.append(f"added nested team {nested!r} needs /team re-attach")
                else:
                    reasons.append(f"added role {meta['name']!r} has no readable definition")
                continue
            sources = hub.roles.get(slot.casefold()) if hub is not None else None
            reasons.append(
                _added_role_unchanged(
                    root,
                    meta,
                    (approved_at or {}).get(slot.casefold()),
                    agents,
                    hub_sources=sources,
                    profile=sourced_profile,
                )
            )
            reasons.append(
                _added_role_beyond_record(meta, recorded_ceilings, from_hub=bool(sources))
            )
            if sources:
                hub_role_links.update(_hub_link_label(source) for source in sources)
        elif (
            profile is None
            or not isinstance(before, dict)
            or before.get("digest") == meta["digest"]
        ):
            continue
        scope_of = getattr(agents, "scope_of", None)
        if meta["id"] and scope_of is not None:
            try:
                scope = scope_of(SimpleNamespace(id=meta["id"]))
            except (OSError, ValueError, KeyError, AttributeError):
                scope = "unknown"
            if scope != "global":
                reasons.append(f"role {meta['name']!r} changed in this conversation's own roles")
        floors = list(_UNRECORDED_ROLE_FLOORS)
        if not isinstance(efforts, dict) or slot not in efforts:
            # Older bindings carry no ``role_efforts``: nothing restored the
            # attested tag, so a changed digest may hide an ``effort:`` edit,
            # and the tag is a provider ceiling (``live_role_tier``). Floor it.
            floors.append(("effort", None, "it sets effort {value}"))
        for field, floor, phrase in floors:
            value = getattr(profile, field, None)
            if isinstance(value, str):
                value = value.strip().lower() if field == "action_class" else value.strip()
            # ``None`` and an empty string both mean "inherit": the floor.
            if (floor if value in (None, "") else value) != floor:
                reasons.append(
                    f"role {meta['name']!r} changed and "
                    + phrase.format(value=value)
                    + " (not provable from the record)"
                )
    found = [reason for reason in reasons if reason]
    if found:
        return "; ".join(dict.fromkeys(found)), []
    # Named only when the exemption actually excused a pin, so the notice never
    # claims a check that did not run.
    floor_checks = [_CHECK_FLOOR_SHELL] if _FLOOR_SHELL_PIN in floor_pins_used else []
    if floor_pins_used - {_FLOOR_SHELL_PIN}:
        floor_checks.append(_CHECK_FLOOR_NETWORK)
    if consented:
        # Name only the kinds of consent the chains actually used.
        hub_edits = {source["edit"] for source in hub.sources} if hub is not None else set()
        proposals = any(pid not in hub_edits for chain in consented.values() for pid in chain)
        return None, [
            _CHECK_IDENTITY,
            *([_CHECK_APPROVED, _CHECK_ADDED] if proposals else []),
            *([_CHECK_HUB] if hub_edits else []),
            *(
                f"added roles unchanged since hub apply ({link}) "
                "and no wider than the recorded roles"
                for link in sorted(hub_role_links)
            ),
            _CHECK_CEILING,
            *floor_checks,
            _CHECK_DEPTH,
            _CHECK_FLOORS,
        ]
    return None, [
        _CHECK_IDENTITY,
        _CHECK_ROSTER,
        _CHECK_SLOTS,
        _CHECK_CEILING,
        *floor_checks,
        _CHECK_DEPTH,
        _CHECK_FLOORS,
    ]


def _ceiling_fields(role: Any) -> tuple[Any, ...]:
    """The permission-bearing fields a role row records, for change reporting."""
    if not isinstance(role, dict):
        return ()
    return (
        sorted(role.get("pins") or ()),
        role.get("unrestricted_tools"),
        role.get("may_delegate"),
        role.get("readonly_shell"),
    )


#: Only :func:`_launch_floor_pins` can admit a gain on a previously restricted
#: role. Keep the exact names in the journal, including simultaneous floors.
CEILING_FLOOR_SHELL = "floor-shell"
CEILING_FLOOR_NETWORK = "floor-network"
CEILING_FLOOR_BOTH = "floor-shell-network"


def _role_change_class(change: Any) -> str | None:
    """``same``/``narrowed`` for a journal role row's definition clause, else None.

    A launch-floor clause covers only the added pins. A concurrent narrowing
    or prose edit must still be disclosed (pins are outside the digest).
    """
    if not isinstance(change, dict) or change.get("what") != "role":
        return None
    ceiling = change.get("ceiling")
    if ceiling in ("same", "narrowed"):
        return str(ceiling)
    if ceiling not in (CEILING_FLOOR_SHELL, CEILING_FLOOR_NETWORK, CEILING_FLOOR_BOTH):
        return None
    if change.get("pins_removed") or change.get("authority_narrowed"):
        return "narrowed"
    return "same" if change.get("old_digest") != change.get("new_digest") else None


def _rederivation_record(
    expected: dict[str, Any],
    snapshot: TeamAuthority,
    actual: dict[str, Any],
    verified: list[str],
    consented: dict[str, list[str]] | None = None,
    *,
    hub_sources: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """The journal row (and notice source) for one accepted re-derivation.

    With hub edges in the adopted chains (``hub_sources``) the row also says
    ``source: "hub"`` and lists each hub update's link and remote revision.

    ``changes`` lists every changed item with ITS OWN old and new digest, so a
    prose-only drift (whose team digests are equal) is never read as "nothing
    changed": a role row per changed role digest (``ceiling`` says whether its
    permissions are the same or narrower -- never wider, or this row would not
    exist), and one roster row per team whose structure changed or lost keys.
    The team-level digests are named ``team_*`` for the same reason.
    """
    from datetime import datetime, timezone

    old_roles = expected["delegation"]["roles"]
    old_teams = expected["delegation"]["teams"]
    new_roles = actual["delegation"]["roles"]
    new_teams = actual["delegation"]["teams"]
    changes: list[dict[str, Any]] = []
    consented = consented or {}
    approvals = list(dict.fromkeys(pid for chain in consented.values() for pid in chain))
    pairs = [(expected["manager"], actual["manager"])]
    pairs.extend((old_roles.get(slot), entry) for slot, entry in new_roles.items())
    seen: set[str] = set()
    for before, after in pairs:
        if before is None:
            # Added by an operator-approved roster change.
            seen.add(after["name"])
            changes.append(
                {
                    "what": "role",
                    "name": after["name"],
                    "id": after["id"],
                    "old_digest": None,
                    "new_digest": after["digest"],
                    "ceiling": "added",
                    "approved_by": approvals,
                }
            )
            continue
        # Only previously restricted rows needed a launch-floor proof. Moving
        # from unrestricted to an allowlist is an ordinary narrowing instead.
        added = set() if before["unrestricted_tools"] else set(after["pins"]) - set(before["pins"])
        if (before.get("digest") == after["digest"] and not added) or after["name"] in seen:
            # A pin is not part of the digest, so a floor pin alone is
            # still named: without its row the re-derivation would adopt it
            # silently (or, with nothing else changed, refuse for want of a row).
            continue
        seen.add(after["name"])
        floor_extra: dict[str, Any] = {}
        if added:
            if _FLOOR_SHELL_PIN not in added:
                ceiling = CEILING_FLOOR_NETWORK
            else:
                ceiling = CEILING_FLOOR_SHELL if len(added) == 1 else CEILING_FLOOR_BOTH
            floor_extra["pins_added"] = sorted(added)
            removed_pins = sorted(set(before["pins"]) - set(after["pins"]))
            if removed_pins:
                floor_extra["pins_removed"] = removed_pins
            if any(before[k] != after[k] for k in ("may_delegate", "readonly_shell")):
                floor_extra["authority_narrowed"] = True
        elif _ceiling_fields(before) == _ceiling_fields(after):
            ceiling = "same"
        else:
            ceiling = "narrowed"
        changes.append(
            {
                "what": "role",
                "name": after["name"],
                "id": after["id"],
                "old_digest": before.get("digest"),
                "new_digest": after["digest"],
                "ceiling": ceiling,
                **floor_extra,
            }
        )
    removed_roles = sorted(set(old_roles) - set(new_roles))
    removed_teams = sorted(set(old_teams) - set(new_teams))
    root_key = actual["name"].casefold()
    for key, entry in sorted(new_teams.items()):
        prior = old_teams.get(key)
        if not isinstance(prior, dict) or prior.get("structure") == entry["structure"]:
            continue
        changes.append(
            {
                "what": "roster",
                "name": key,
                "old_structure": prior.get("structure"),
                "new_structure": entry["structure"],
                "removed_roles": removed_roles if key == root_key else [],
                "removed_teams": removed_teams if key == root_key else [],
                **({"approved_by": consented[key]} if key in consented else {}),
            }
        )
    if (removed_roles or removed_teams) and not any(c["what"] == "roster" for c in changes):
        changes.append(
            {
                "what": "roster",
                "name": root_key,
                "old_structure": (old_teams.get(root_key) or {}).get("structure"),
                "new_structure": (new_teams.get(root_key) or {}).get("structure"),
                "removed_roles": removed_roles,
                "removed_teams": removed_teams,
            }
        )
    kinds = []
    if any(_role_change_class(c) == "same" for c in changes):
        kinds.append("role definitions, same permissions")
    ceilings = {c["ceiling"] for c in changes if c["what"] == "role"}
    if ceilings & {CEILING_FLOOR_SHELL, CEILING_FLOOR_BOTH}:
        kinds.append("bash pin matches an existing read-only shell, no new capability")
    if ceilings & {CEILING_FLOOR_NETWORK, CEILING_FLOOR_BOTH}:
        kinds.append("read-only network pins covered at launch, no new capability")
    if any(_role_change_class(c) == "narrowed" for c in changes):
        kinds.append("role permissions narrowed")
    hub_sources = list(hub_sources or ())
    hub_edits = {source["edit"] for source in hub_sources}
    proposals = [pid for pid in approvals if pid not in hub_edits]
    if proposals:
        kinds.append(f"operator-approved roster change {', '.join(proposals)}")
    if hub_sources:
        kinds.append(f"hub roster change {_hub_sources_text(hub_sources)}")
    if not approvals and any(c["what"] == "roster" for c in changes):
        kinds.append("roster contracted")
    record = {
        "at": datetime.now(timezone.utc).isoformat(),
        "team": actual["name"],
        "team_id": actual["id"],
        "team_old_digest": expected.get("digest"),
        "team_new_digest": actual["digest"],
        "changes": changes,
        "verified": list(verified),
        "reason": f"local definition changed ({'; '.join(kinds)})",
    }
    if hub_sources:
        record["source"] = "hub"
        record["hub"] = hub_sources
    return record


def _hub_link_label(source: dict[str, Any]) -> str:
    return f"link {str(source.get('link_id') or '?')[:12]}"


def _hub_link_revision(source: dict[str, Any]) -> str:
    return f"{_hub_link_label(source)}, revision {source.get('remote_revision') or 'unknown'}"


def _hub_sources_text(sources: Any) -> str:
    """``source=hub (link <id>, revision <rev>)`` per hub update, for journal and notice."""
    parts = []
    for source in sources if isinstance(sources, list) else ():
        if isinstance(source, dict):
            parts.append(f"source=hub ({_hub_link_revision(source)})")
    return ", ".join(dict.fromkeys(parts))


def _append_rederivation_journal(directory: Path, record: dict[str, Any]) -> None:
    """Append one row to the session-local re-derivation journal.

    Called only AFTER the new binding is written, so a row always describes a
    re-derivation that took effect. A failed append is logged, not raised: the
    authority is already recorded and the one-time notice still names it.
    """
    try:
        with open(directory / REDERIVATION_JOURNAL_NAME, "a", encoding="utf-8") as journal:
            journal.write(json.dumps(record, sort_keys=True) + "\n")
    except OSError as error:
        logger.warning("could not journal team re-derivation in %s: %s", directory, error)
    # The app log too, so a headless open (exec, desktop, relay) leaves a trace
    # outside the session directory as well.
    logger.info("team %r re-derived its local binding: %s", record.get("team"), record["reason"])


def latest_rederivation(directory: Path, team_id: str, digest: str) -> dict[str, Any] | None:
    """The newest journal row for ``team_id``, if it produced the binding in force.

    ``digest`` is the team digest of the authority now attached; a newer
    re-attach or re-derivation to another definition makes the row stale
    (None). Lets a Session re-arm a notice whose transcript row was never
    written (``Session._unannounced_team_rederivation``).
    """
    try:
        lines = (directory / REDERIVATION_JOURNAL_NAME).read_text(encoding="utf-8").splitlines()
    except OSError:
        return None
    for line in reversed(lines):
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if isinstance(row, dict) and row.get("team_id") == team_id:
            return row if row.get("team_new_digest") == digest else None
    return None


def rederivation_notice(record: dict[str, Any]) -> str:
    """The one-time, informational line for a re-derived binding.

    Every clause is read off the record: what changed (``changes``) and which
    checks held (``verified``), so the line never claims more than was checked.
    """
    changes = record.get("changes") or ()
    same = [c["name"] for c in changes if _role_change_class(c) == "same"]
    narrowed = [c["name"] for c in changes if _role_change_class(c) == "narrowed"]
    removed = [
        name
        for c in changes
        if c.get("what") == "roster"
        for name in (*c.get("removed_roles", ()), *c.get("removed_teams", ()))
    ]
    added = [c["name"] for c in changes if c.get("what") == "role" and c.get("ceiling") == "added"]
    floor_shell = [
        c["name"]
        for c in changes
        if c.get("what") == "role" and c.get("ceiling") in (CEILING_FLOOR_SHELL, CEILING_FLOOR_BOTH)
    ]
    hub_sources = record.get("hub") if record.get("source") == "hub" else None
    hub_edits = {source.get("edit") for source in hub_sources or () if isinstance(source, dict)}
    approved = list(
        dict.fromkeys(
            pid
            for c in changes
            for pid in c.get("approved_by") or ()
            if pid and pid not in hub_edits
        )
    )
    parts = []
    if added:
        parts.append(f"added {', '.join(added)}")
    if same:
        parts.append(f"definition changed for {', '.join(same)} (same permissions)")
    if narrowed:
        parts.append(f"permissions narrowed for {', '.join(narrowed)}")
    # Never "bash withheld": the confined shell was and stays granted by the
    # launch floor; only its pin is new.
    parts.extend(
        f"{name}'s bash pin matches its existing read-only shell; no new capability"
        for name in floor_shell
    )
    for change in changes:
        if change.get("ceiling") in (CEILING_FLOOR_NETWORK, CEILING_FLOOR_BOTH):
            pins = [p for p in change.get("pins_added", ()) if p != _FLOOR_SHELL_PIN]
            parts.append(
                f"{change['name']}: {', '.join(pins)} already covered at launch; no new capability"
            )
    if removed:
        parts.append(f"removed {', '.join(removed)}")
    detail = "; ".join(parts) or "definition changed"
    # An approved addition IS a widening -- one the operator consented to -- so
    # it is named as such and never listed under "not widened" (R2-5).
    widened = f" Roster widened with operator approval ({', '.join(approved)})." if approved else ""
    if hub_sources:
        # Also a widening -- one an active subscription consented to (a-02ff).
        widened += (
            " Roster widened by an update from an actively subscribed hub link "
            f"({_hub_sources_text(hub_sources)})."
        )
    verified = [
        check
        for check in record.get("verified") or ()
        if check not in (_CHECK_APPROVED, _CHECK_HUB)
    ]
    checked = f" Checked and not widened: {'; '.join(verified)}." if verified else ""
    # i18n: ignore technical diagnostic recorded in the transcript and journal verbatim
    return (
        f"Team {record.get('team')!r} now uses its current local definition — {detail}."
        f"{widened}{checked} Logged in {REDERIVATION_JOURNAL_NAME}."
    )


def _same_instruction_ceiling(expected: Any, actual: dict[str, Any]) -> bool:
    """The exceptional comparison can prove instructions, not permission edits."""
    if (
        not isinstance(expected, dict)
        or expected.get("id") != actual["id"]
        or expected.get("name") != actual["name"]
        or not isinstance(expected.get("delegation"), dict)
        or not isinstance(expected["delegation"].get("roles"), dict)
    ):
        return False

    # Ordinary restore may persist a lower live cap; an instruction receipt
    # authorizes only the digest. The effective cap is already clamped to the recorded cap.
    recorded_depth = expected["delegation"].get("max_depth")
    if type(recorded_depth) is not int or recorded_depth != actual["delegation"]["max_depth"]:
        return False

    def same_ceiling(old: Any, new: dict[str, Any]) -> bool:
        # The ordinary ceiling accepts narrowing, even for the other roster
        # roles; tool/delegation edits aren't part of a role digest.
        return isinstance(old, dict) and all(
            field in old and old[field] == new[field]
            for field in (
                "kind",
                "id",
                "name",
                "pins",
                "unrestricted_tools",
                "may_delegate",
                "readonly_shell",
            )
        )

    manager = expected.get("manager")
    old, new = expected["delegation"]["roles"], actual["delegation"]["roles"]
    if not isinstance(manager, dict) or old.keys() != new.keys():
        return False
    entries = [(manager, actual["manager"])]
    entries.extend((old[name], entry) for name, entry in new.items())
    return all(same_ceiling(before, after) for before, after in entries) and any(
        after["kind"] == "role" and before.get("digest") != after["digest"]
        for before, after in entries
    )


def _compare_with_approved_instructions(
    root: Path,
    directory: Path,
    expected: dict[str, Any],
    snapshot: TeamAuthority,
    actual: dict[str, Any],
) -> dict[str, Any]:
    """Substitute only independently proved old digests in a temporary record.

    The runtime still attaches the exact NEW snapshot. Every identity, tool,
    delegation, shell and roster check runs unchanged against it. A contiguous
    chain of local prose saves may include one human-approved instruction edge,
    never an unapproved gap.
    """
    from local_operator.agent_profiles import (
        MAX_INSTRUCTIONS_CHARS,
        resolve_profile_or_specialist_identity,
    )
    from local_operator.agents import AgentRegistry
    from local_operator.definition_transaction import (
        DefinitionTransactionConflict,
        agent_image,
        definition_lock,
    )
    from local_operator.profile_proposals import LocalRoleProseReceipts
    from local_operator.profile_scope import scope_agent_registry, scope_dir_for

    prior_roles = expected["delegation"]["roles"]
    registry = scoped = receipts = None
    preimages: dict[
        tuple[str, str], tuple[AgentProfile, str, tuple[tuple[str, str], ...]] | None
    ] = {}

    def compare_entry(
        old: Any, entry: tuple[dict[str, Any], AgentProfile | None, str]
    ) -> dict[str, Any]:
        nonlocal registry, scoped, receipts
        meta, profile, prompt = entry
        if (
            profile is None
            or meta["kind"] != "role"
            or not meta["id"]
            or old.get("digest") == meta["digest"]
        ):
            return meta
        role_id, name = meta["id"], meta["name"]
        key = (role_id, name)
        if key not in preimages:
            preimages[key] = None
            try:
                if registry is None:
                    fresh = AgentRegistry(root, initialize=False, migrate=False)
                    scoped = scope_agent_registry(fresh, directory)
                    scoped.require_complete_metadata()
                    registry = fresh
                if scoped is None:
                    return meta
                # An account proposal never approves a session-scoped shadow,
                # even if that shadow carries an identical name and UUID.
                kind, live, live_prompt, _, resolved_id = resolve_profile_or_specialist_identity(
                    name, registry=scoped, strict=True
                )
                scoped_row = scoped.get_agent(role_id)
                if (
                    kind == "role"
                    and live is not None
                    and resolved_id == role_id
                    and scoped_row is not None
                    and scoped.scope_of(scoped_row) == "global"
                ):
                    # Bind all receipt formats to ONE exact canonical image.
                    # A second registry read can lend another after-image's
                    # receipt to the prompt already resolved for this session.
                    current = agent_image(registry, live.name)
                    if (
                        current is not None
                        and current["row"]["id"] == role_id
                        and current["row"] == scoped_row.model_dump(mode="json")
                        and live.instructions == current["instructions"][:MAX_INSTRUCTIONS_CHARS]
                    ):
                        if receipts is None:
                            receipts = LocalRoleProseReceipts(root)
                        preimages[key] = (
                            live,
                            live_prompt,
                            tuple(receipts.preimages(current, include_proposals=True)),
                        )
            except (OSError, ValueError, KeyError):
                return meta  # Missing or unreadable proof leaves the original comparison.
        evidence = preimages[key]
        if evidence is not None:
            live, live_prompt, old_prose = evidence
            # Recorded effort is already on the resolved snapshot; hosting and
            # all other authority fields still come from the fresh live role.
            # Pins do not participate in the revision digest. A local roster
            # continuation can cap them before this proof, never re-arm them.
            if (
                live_prompt == prompt
                and replace(live, effort=profile.effort, tools=profile.tools) == profile
                and any(
                    _role_digest(
                        # A registered role projects its description into both
                        # fields. Match the historical pair from one image;
                        # using today's routing prose would not prove the digest.
                        replace(
                            profile,
                            description=description,
                            when_to_use=description,
                            instructions=text[:MAX_INSTRUCTIONS_CHARS],
                        ),
                        prompt,
                    )
                    == old.get("digest")
                    for text, description in old_prose
                )
            ):
                return {**meta, "digest": old["digest"]}
        return meta

    try:
        # Account writers use this boundary for the entire edit and receipt.
        # Take it before the session store, just as a composite save does, so a
        # session-scoped shadow cannot replace the row during the proof either.
        with definition_lock(root), definition_lock(scope_dir_for(directory)):
            manager = compare_entry(expected["manager"], snapshot.manager)
            roles = {
                name: compare_entry(prior_roles.get(name), entry)
                for name, entry in snapshot.roles.items()
            }
    except (OSError, DefinitionTransactionConflict):
        return actual  # Busy or unreadable definitions cannot prove continuation.
    if manager is actual["manager"] and roles == actual["delegation"]["roles"]:
        return actual
    return {**actual, "manager": manager, "delegation": {**actual["delegation"], "roles": roles}}


def _recorded_limits(expected: Any, root: Path | None, role: str) -> tuple[int, bool]:
    from local_operator.harness.subagent import read_max_team_depth
    from local_operator.teams import MAX_ORG_DEPTH

    depth = read_max_team_depth(root)
    if not isinstance(expected, dict):
        return depth, False  # _compare refuses the absent ceiling before any grant.
    graph, manager = expected.get("delegation"), expected.get("manager")
    prior = graph.get("max_depth") if isinstance(graph, dict) else None
    if type(prior) is not int or not 1 <= prior <= MAX_ORG_DEPTH:
        raise TeamIdentityRefused(
            str(expected.get("name") or "?"), "recorded delegation is unavailable"
        )
    # A sticky source shell restriction does not depend on the user's last
    # attached role; reinstall it at the next owner. A lower depth cap can
    # take effect, but a registry/config refresh cannot increase it.
    confined = (
        isinstance(manager, dict)
        and manager.get("name") == role
        and manager.get("readonly_shell") is True
    )
    return min(depth, prior), confined


def team_restore_applied_at(
    root: Path, directory: Path, revision: TeamRestoreRevision
) -> str | None:
    """Return an exact mirror revision's audited application time, not an edit time."""
    import time
    from datetime import datetime, timezone

    from local_operator.network.definitions import (
        _recorded,
        _team_row_from_bundle,
        _team_row_from_team,
        digest_of,
        read_index,
    )
    from local_operator.teams import read_team_snapshot

    try:
        path = directory / LOCAL_BINDING_NAME
        pin = path.lstat()
        if not stat.S_ISREG(pin.st_mode):
            return None  # A legacy or move-only record gives no local pin-time fence.
        expected = _local_binding(directory)
        if not isinstance(expected, dict) or (
            expected.get("name"),
            expected.get("id"),
            expected.get("digest"),
        ) != (revision.name, revision.team_id, revision.pinned_digest):
            return None
        row = _recorded(read_index(root), "teams", revision.name)
        if row is None or row.get("id") != revision.team_id or row.get("name") != revision.name:
            return None
        at = row.get("at")
        # Journal mtime can veto stale evidence (e.g. a local edit was pinned
        # and later reverted to the OLD mirror). It never dates an update.
        # ``bool`` is an ``int`` but never a timestamp, so exclude it explicitly.
        if (
            not isinstance(at, (int, float))
            or isinstance(at, bool)
            or not 0 < pin.st_mtime < at <= time.time()
        ):
            return None
        team = read_team_snapshot(root / "teams", revision.team_id)
        if team is None or team.name != revision.name or _digest(team) != revision.compared_digest:
            return None
        mirrored = _team_row_from_bundle(_team_row_from_team(team))
        if (
            row.get("digest") != digest_of(mirrored)
            or len(mirrored["members"]) != len(team.members)
            or mirrored["instructions"] != team.instructions
            or mirrored["project"] != team.project
            or team.model_suggestion is not None
            or any(
                slot.tier is not None or slot.effort is not None or slot.saver is not None
                for slot in team.members
            )
        ):
            # The mirror hash omits local-only fields and may truncate text.
            # It cannot date a mismatch in bytes it never attested.
            return None
        after = path.lstat()
        if (pin.st_dev, pin.st_ino, pin.st_mtime_ns) != (
            after.st_dev,
            after.st_ino,
            after.st_mtime_ns,
        ):
            return None
        return datetime.fromtimestamp(at, timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    except (OSError, ValueError, TypeError, OverflowError, RuntimeError):
        # Best-effort diagnostics only: unreadable/racing evidence stays undated.
        return None


def _mirrored_origin(root: Path, team: Team) -> str:
    from local_operator.network.definitions import (
        _recorded,
        _team_row_from_bundle,
        _team_row_from_team,
        digest_of,
        read_index,
    )

    # Carry an authenticated sync origin only for an unchanged mirror. The
    # attestation is supplemental; an independent identical row can still
    # pass the same revision and ceiling checks without it.
    row = _recorded(read_index(root), "teams", team.name)
    if (
        row is not None
        and row.get("id") == team.id
        and row.get("digest") == digest_of(_team_row_from_bundle(_team_row_from_team(team)))
    ):
        return str(row.get("origin") or "")
    return ""


def _snapshot_at_root(root: Path, team: Team, teams: TeamRegistry, expected: Any) -> TeamAuthority:
    from local_operator.agents import AgentRegistry

    depth, readonly_shell = _recorded_limits(expected, root, team.manager)
    return _snapshot(
        team, teams, AgentRegistry(root), max_depth=depth, readonly_shell=readonly_shell
    )


def source_offer(root: Path, directory: Path, *, supported: bool) -> dict[str, Any] | None:
    from local_operator.teams import TeamRegistry

    prior = _local_binding(directory)
    stored = _attachment(directory, prior)
    if stored is None or not stored.team:
        return None
    name = stored.team
    if not supported:
        raise TeamIdentityRefused(name)
    if prior is None:
        # Nothing on this device attests to the named team (a legacy sidecar, or
        # a team this device never held), so there is no authority to offer. The
        # name still travels in the sidecar and the destination reports it as
        # unresolved — refusing the MOVE here would let a missing or absent
        # definition block moving the conversation itself (R5-3).
        return None
    registry = TeamRegistry(root)
    followed = isinstance(prior, dict) and (_FOLLOW_KEY in prior or prior.get(_REBIND_KEY))
    if followed and _is_rebind_marker(prior, name):
        # An arrival that only ever held the marker (below) has no authority to
        # re-offer; it moves on carrying the same denial, never as nothing.
        return _rebind_marker(name)
    if isinstance(prior, dict) and _FOLLOW_KEY in prior:
        # An enrolled binding's team is the chain's accepted image, not the
        # (possibly behind) mirror row: offering the row after an adoption
        # refused the move as "No team named …" (review R6).
        try:
            team = _managed_team(root, directory, prior, name)
        except TeamIdentityRefused:
            # FAIL CLOSED (#5060 round 2 MINOR-1 / security MINOR-7). A chain
            # that can no longer be verified (denied, a wrong-predecessor
            # proof, the designation withdrawn) used to offer NOTHING, so the
            # destination got no marker and ran the team's conversation
            # unmanaged: more permissive than a healthy move, which carries
            # the marker. It now carries the marker alone (no record, so no
            # authority the source could not verify), and the destination is
            # denied managed work exactly as on the healthy path until its own
            # checked bind. Chosen over refusing the move: refusing would let a
            # withdrawn designation pin the conversation to this device (the
            # R5-3 rule that follow state must never block moving it), and the
            # marker is already every gate's deny input, so no gate changes.
            # Only an ENROLLED binding reaches here, which the team-follow
            # switch alone can create: switch-off moves are untouched.
            return _rebind_marker(name)
    else:
        team = _verify_name(name, prior, _resolve(registry, name))
    snapshot = _snapshot_at_root(root, team, registry, prior)
    record = snapshot.record()
    try:
        _compare(prior, record, local=True)
    except _DefinitionNotLoaded:
        raise
    except TeamIdentityRefused as refusal:
        if not followed and _opening_unblocks_move(root, directory, prior, snapshot):
            # A move offers exactly the recorded revision; only opening the
            # session adopts a later one. ``/team`` would work too, but it asks
            # for a consent this edit does not need.
            detail = str(refusal).removesuffix("; re-attach via /team")
            if not detail.startswith(f"{team.name}: "):
                detail = f"{team.name}: the team was edited"
            # i18n: ignore technical diagnostic carried verbatim by the relay protocol
            refusal.args = (f"{detail}; {OPEN_THEN_MOVE}",)
        raise
    # A local edit may change the revision offered on the next hop, but can
    # never replace the last owner’s authority with a wider current registry.
    offer = {**record, "origin": _mirrored_origin(root, team)}
    if followed:
        # Follow state never travels (no receipt, grant, baseline or proof):
        # only this marker, so the destination denies managed work until its
        # own checked bind instead of running the team unmanaged (review R6).
        offer[_REBIND_KEY] = True
    return offer


#: The step that unblocks a move after an edit that widened nothing.
OPEN_THEN_MOVE = "open this session once on the device it is on now, then move it"


def _opening_unblocks_move(
    root: Path, directory: Path, prior: Any, snapshot: TeamAuthority
) -> bool:
    """Whether opening the session would follow the edit AND leave it movable.

    Advice only: it runs the comparison opening runs and writes nothing. The
    second half matters because opening can keep recorded limits the current
    definition no longer matches (an effort, a dropped pin), and such a session
    still cannot be offered.
    """
    from local_operator.agents import AgentRegistry

    recorded = _with_recorded_efforts(_with_recorded_tiers(snapshot, prior), prior)
    try:
        followed, _ = _compare_local_restore(
            root,
            directory,
            AgentRegistry(root),
            prior,
            recorded,
            recorded.record(),
            live=snapshot,
        )
        _compare(followed.record(), snapshot.record(), local=True)
    except (OSError, TypeError, ValueError):
        return False
    return True


def _rebind_marker(name: str) -> dict[str, Any]:
    """The marker-only binding: "follow was active, a fresh checked bind is required".

    Carries the name and nothing else, so it can never be read as authority:
    :func:`needs_reauthorization` sees no ``delegation`` and every restore
    raises the follow refusal on :data:`_REBIND_KEY` first.
    """
    return {"name": name, _REBIND_KEY: True}


def _is_rebind_marker(expected: Any, name: str) -> bool:
    """Whether ``expected`` is exactly :func:`_rebind_marker` for ``name``.

    Exact keys, so a full record that also carries the marker (the healthy
    path) is never mistaken for one and keeps its whole comparison.
    """
    return (
        isinstance(expected, dict)
        and set(expected) == {"name", _REBIND_KEY}
        and expected[_REBIND_KEY] is True
        and isinstance(expected["name"], str)
        and expected["name"].casefold() == name.casefold()
    )


def mark_arrival_detached(directory: Path, binding: Any) -> None:
    """Journal a rebind-marked arrival as detached the moment it lands.

    #5060 round 2 MINOR-1: a moved follower is denied managed work until its
    own checked bind, but ``team-state.json`` never travels (the sync copy set
    excludes it) and only the runtime wrote it, so the arrival listed as
    ``team: <name>`` with NO claim, locally and over the relay, until something
    first opened it. The destination already knows the verdict here: a marker
    arrival can never attach before that bind. Applies to BOTH marker shapes,
    the healthy full record and the marker-only one, since both are refused.

    Only a marker writes: a plain verified arrival keeps main's no-claim until
    the runtime observes it, so switch-off moves are untouched. Best-effort,
    like the writer itself (change-only, mtime preserved, never unlinks).
    """
    from local_operator.resume import read_session_attachment, write_team_state

    if not (isinstance(binding, dict) and binding.get(_REBIND_KEY) is True):
        return
    stored = read_session_attachment(directory)
    if stored is not None and stored.team:
        write_team_state(directory, stored.team, attached=False)


def check_arrival(root: Path, directory: Path, expected: Any) -> dict[str, Any] | None:
    try:
        return _check_destination(root, directory, expected, promoting=False)
    except _DefinitionNotLoaded as missing:
        # Only arrival depends on the destination's background reconciliation.
        # Explicit read failures and rejected authority comparisons keep their
        # own refusal; waiting for another definitions tick is not their remedy.
        raise TeamDefinitionsPending(missing) from missing


def _check_destination(
    root: Path, directory: Path, expected: Any, *, promoting: bool
) -> dict[str, Any] | None:
    from local_operator.teams import TeamRegistry

    stored = _attachment(directory, expected)
    if stored is None or not stored.team:
        if expected is not None:
            name = str(expected.get("name") or "?") if isinstance(expected, dict) else "?"
            raise TeamIdentityRefused(name)
        return None
    if expected is None:
        # The source offered NO record (it could not attest the name). A name is
        # not authority: install nothing and record no team binding, so the
        # arrival carries the hint and the receipt says it is unresolved. Only an
        # attested record can be verified, and only that can ever attach.
        return None
    if _is_rebind_marker(expected, stored.team):
        # A marker-only offer (``source_offer`` could not verify the chain)
        # attests nothing to compare; it is admitted only as the denial itself,
        # under the destination's own sidecar spelling of the name.
        return _rebind_marker(stored.team)
    registry = TeamRegistry(root)
    team = _verify_name(stored.team, expected, _resolve(registry, stored.team))
    snapshot = _snapshot_at_root(root, team, registry, expected)
    record = snapshot.record()
    _compare(expected, record, local=promoting, exact_revision=True)
    # Save the destination's actual authority, not the source's (possibly
    # wider) offer. UUIDs may differ across devices, never within one owner.
    origin = _mirrored_origin(root, team)
    if promoting and expected.get("origin") != origin:
        raise TeamIdentityRefused(team.name)
    # The slot tiers and role efforts behind the digests just compared, as every
    # local binding records them. Without them an arrival nobody has opened yet
    # could not prove that a removed slot or a retagged effort widened nothing.
    record = {
        **record,
        "origin": origin,
        MEMBER_TIERS_KEY: _member_tiers(snapshot),
        ROLE_EFFORTS_KEY: _role_efforts(snapshot),
    }
    if expected.get(_REBIND_KEY) is True:
        return {**record, _REBIND_KEY: True}
    return record


def check_promotion(root: Path, directory: Path) -> None:
    _check_destination(root, directory, _local_binding(directory), promoting=True)


def _renamed_to(registry: TeamRegistry, expected: Any) -> str:
    """The current name of the bound team when it was renamed here, else ``""``."""
    if not _restore_record_shape(expected):
        return ""
    try:
        team = registry.get_team(expected["id"])
    except Exception:  # noqa: BLE001 — unreadable or absent: the ordinary miss stands
        return ""
    recorded = str(expected.get("name") or "")
    return team.name if team.name.casefold() != recorded.casefold() else ""


def restore_bound(
    directory: Path,
    name: str,
    registry: TeamRegistry | None,
    *,
    pending_move: PendingMovedTeam | None = None,
) -> Team:
    """Resolve the named object; attach still requires its recorded ceiling."""
    expected = _local_binding(directory)
    if isinstance(expected, dict) and expected.get(_REBIND_KEY) is True:
        # A moved or forked follower: never restored unmanaged (review R6/R5).
        raise _follow_refusal(name, "refused")
    if isinstance(expected, dict) and _FOLLOW_KEY in expected:
        # Enrolled in team follow: the object is the chain's accepted image,
        # never the (lossy, possibly ahead or behind) definitions mirror row.
        if pending_move is not None or registry is None:
            raise TeamIdentityRefused(name)
        return _managed_team(registry.config_dir, directory, expected, name)
    if pending_move is not None and (
        registry is None
        or expected != pending_move.binding
        or _pending_moved_team(registry.config_dir, directory, name, pending_move.binding)
        != pending_move
    ):
        raise TeamIdentityRefused(name)
    team = _resolve(registry, name) if registry is not None else None
    if team is None and registry is not None and (renamed := _renamed_to(registry, expected)):
        # Not a definition in flight: it is here under another name, so "wait
        # for definitions to sync" would wait forever. The name is what the
        # attachment stores, so following it needs the operator's one step.
        refusal = TeamIdentityRefused(
            name,
            # i18n: ignore technical diagnostic carried verbatim by the relay protocol
            f"the team is now named {renamed!r}; run /team {renamed} {REDERIVATION_REMEDY_SUFFIX}",
            restore_reason="team_definition_changed",
        )
        refusal.widening = True
        raise refusal
    try:
        return _verify_name(name, expected, team)
    except _DefinitionNotLoaded as missing:
        missing.binding = expected
        if not _restore_record_shape(expected):
            missing.restore_reason = "team_authority_missing"
        elif registry is not None:
            missing.restore_reason = "team_definition_missing"
        raise


@dataclass(frozen=True)
class PendingMovedTeam:
    """The exact failed comparison and its locally attested placement."""

    team: str
    agent: str
    binding: dict[str, Any]
    network: str
    owner: str
    source: str
    source_session: str
    mirror: str


def _pending_moved_team(
    root: Path, directory: Path, name: str, expected: dict[str, Any]
) -> PendingMovedTeam | None:
    from local_operator.network import store
    from local_operator.network.projection import self_device_id
    from local_operator.session.placement import read_stamp

    # A local override (even an unreadable one) supersedes the move record.
    # Accept only the record check_arrival writes; local-only fields such as
    # explicit_local must not travel through this path into a runtime ceiling.
    # A stamp from an earlier build lacks the slot and effort journals.
    if directory.parent != root / "sessions" or set(expected) - {
        MEMBER_TIERS_KEY,
        ROLE_EFFORTS_KEY,
    } != {"name", "id", "digest", "manager", "delegation", "origin"}:
        return None
    try:
        (directory / LOCAL_BINDING_NAME).lstat()
    except FileNotFoundError:
        pass
    else:
        return None
    stamp = read_stamp(root, directory.name)
    owner = self_device_id(root)
    mirror = expected.get("origin")
    digest = expected.get("digest")
    if (
        stamp is None
        or stamp.session_id != directory.name
        or not owner
        or stamp.home_device != owner
        or stamp.placement.home_device != owner
        or stamp.placement.network_id != stamp.network_id
        or stamp.origin.get("kind") != "moved"
        or not re.fullmatch(r"n_[0-9a-f]{24}", stamp.network_id)
        or not isinstance(mirror, str)
        or not mirror
        or not isinstance(digest, str)
        or not re.fullmatch(r"[0-9a-f]{64}", digest)
        or stamp.origin.get(KEY) != expected
        or _local_binding(directory) != expected
    ):
        return None
    source = stamp.origin.get("source_device")
    source_session = stamp.origin.get("source_session_id")
    if not isinstance(source, str) or not source:
        return None
    if not isinstance(source_session, str) or not source_session:
        return None
    stored = _attachment(directory, expected)
    if stored is None or stored.team != name:
        return None
    record = store.load(stamp.network_id, root=root)
    if (
        record.trust != "active"
        or record.stale
        or record.self_device_id != owner
        or record.network_id != stamp.network_id
        or not isinstance(record.removed_ids, list)
    ):
        return None
    for device in {owner, source, mirror}:
        member = record.member(device)
        if (
            member is None
            or member.device_id != device
            or device in record.removed_ids
            or not member.active
            or member.lifecycle != "active"
        ):
            return None
    return PendingMovedTeam(
        name, stored.agent, expected, stamp.network_id, owner, source, source_session, mirror
    )


def pending_moved_team(
    root: Path, directory: Path, name: str, error: BaseException
) -> PendingMovedTeam | None:
    """Hold only evidence of a previously compared, still-owned move."""
    if isinstance(error, _DefinitionNotLoaded) and isinstance(error.binding, dict):
        try:
            return _pending_moved_team(root, directory, name, error.binding)
        except (OSError, TypeError, ValueError):
            pass  # Unreadable evidence cannot arm admission recovery.
    return None


def is_pending_definition(error: BaseException) -> bool:
    """Whether a refusal ONLY says a definition has not reached this device yet.

    WHY (review r5 Q-R5-1): a definition sync is independent of a move, so its
    absence is a WAIT. The caller keeps the recorded team and retries on the next
    turn, instead of treating an in-flight row exactly like a rejected record —
    which lost the recorded team and, on the raise path, made the conversation
    unopenable. A RECORD that does not match stays a refusal and this returns
    False for it, so no authority follows from waiting.
    """
    return isinstance(error, _DefinitionNotLoaded)


def local_prompt_target(
    directory: Path, *, created: dict[str, str] | None = None, session: Any = None
) -> str | None:
    """Fingerprint a pristine desktop launch; never grant, repair or update authority.

    The desktop remembers the checked create, then repeats this comparison before
    queuing. A restore that needs migration, re-derivation or recovery belongs to
    ordinary runtime admission instead. The drain compares the actual restored
    objects, not just a name from a sidecar that could have changed since enqueue.
    """
    from hashlib import sha256

    from local_operator.agents import AgentRegistry
    from local_operator.fork import FORK_BOUNDARY_NAME
    from local_operator.resume import read_session_attachment_evidence
    from local_operator.session.placement import MESH_STAMP_NAME
    from local_operator.teams import TeamRegistry

    try:
        markers = (MESH_STAMP_NAME, FORK_BOUNDARY_NAME)
        if any(os.path.lexists(directory / marker) for marker in markers):
            return None
        stored = read_session_attachment_evidence(directory)
        if not stored or stored.goal or not (stored.team or stored.agent):
            return None
        if stored.team and stored.agent:
            # A live /team reattach journals its manager in the agent slot,
            # unlike create. Only the exact restored manager can account for
            # that second name; HTTP never infers this from two stored names.
            if (
                session is None
                or not session.active_team
                or stored.agent != session.active_team.manager
                or stored.agent != session.active_agent
            ):
                return None
        if created is not None and created != {"team": stored.team, "agent": stored.agent}:
            return None
        root = directory.parent.parent
        if stored.team:
            bound = _local_binding(directory)
            if (
                not isinstance(bound, dict)
                or bound.get("explicit_local") is not True
                or bound.get(_PROSE_OWNER_SESSION_ID) != directory.name
                or _FOLLOW_KEY in bound
                or _REBIND_KEY in bound
                or bound.get("name") != stored.team
                or not _restore_record_shape(bound)
            ):
                return None
            # The checked creator just published this snapshot. The sender
            # must independently resolve it, and the owner must have adopted it.
            if created is None:
                if session is None:
                    teams = TeamRegistry(root)
                    team = restore_bound(directory, stored.team, teams)
                    authority = _snapshot_at_root(root, team, teams, bound)
                else:
                    authority = getattr(session, "_team_authority", None)
                    if not authority or session.active_team is not authority.team:
                        return None
                if any(bound.get(k) != v for k, v in authority.record().items()):
                    return None
            identity = {"team": bound}
        else:
            if not is_local_standalone_attachment(directory, stored.agent):
                return None
            if session is not None and (
                session.active_team or session.active_agent != stored.agent
            ):
                return None
            agents = AgentRegistry(root) if session is None else session.agent_registry
            agents.require_complete_metadata()
            identity = {"agent": _role_authority("", stored.agent, agents)[0]}
        return sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    except Exception:  # noqa: BLE001 — incomplete evidence never enables asynchronous admission
        return None


def authorize_named_team(
    root: Path,
    directory: Path,
    name: str,
    *,
    legacy_migration: Literal["fork"] | None = None,
    follow_offer: tuple[FollowOffer, Team] | None = None,
) -> str:
    from local_operator.agents import AgentRegistry
    from local_operator.teams import TeamRegistry

    registry = TeamRegistry(root)
    team = _resolve(registry, name)
    if team is None:
        raise TeamIdentityRefused(name, "team definition is unavailable")
    if follow_offer is not None:
        from local_operator.network.team_follow_publisher import TeamFollowRefused

        # The HEAD's signed baseline is the exact image to bind; the mirror row
        # only proves this device knows the same stable team under that name.
        if legacy_migration is not None or follow_offer[1].id != team.id:
            raise TeamFollowRefused("team follow baseline names a different team")
        team = follow_offer[1]
    bind_runtime_authority(
        directory,
        team,
        registry,
        AgentRegistry(root),
        restoring=False,
        legacy_migration=legacy_migration,
        follow_offer=follow_offer[0] if follow_offer is not None else None,
    )
    return team.name


#: ``team_follow_adoption.FOLLOW_KEY``, spelled here so an unmanaged restore
#: never imports the follow module (flag-off parity; pinned by a test).
_FOLLOW_KEY = "team_follow"
#: "Follow was active here, a fresh checked bind is required" (review R6/R5).
#: Written on a moved arrival and on a fork; holds no proof, grant or baseline.
_REBIND_KEY = "team_follow_rebind"


def followed_receipt(directory: Path) -> dict[str, Any] | None:
    """This session's team-follow receipt, or ``None`` when its binding is unmanaged."""
    expected = _local_binding(directory)
    if isinstance(expected, dict) and isinstance(expected.get(_FOLLOW_KEY), dict):
        receipt: dict[str, Any] = expected[_FOLLOW_KEY]
        return receipt
    return None


def managed_binding(directory: Path) -> dict[str, Any] | None:
    """The ON-DISK binding when it is managed by team follow, else ``None``.

    Managed means a receipt (any shape: a malformed one is still managed, so it
    denies rather than runs), the rebind marker, or, with the switch on, a
    binding that cannot be read (returned as ``{}``). Read from disk on every
    call: the execution gates must not trust in-memory restore state, which a
    transient registry failure can leave empty (review R3 / SEC MAJOR-1).
    Never imports the follow module, so unmanaged sessions keep flag-off parity.
    """
    expected = _local_binding(directory)
    if expected is _UNREADABLE_STAMP:
        # An unreadable binding (EACCES, invalid JSON, wrong shape) cannot
        # prove the session is UNmanaged, so with the switch on it counts as
        # managed and every gate denies (review round 2, SEC MAJOR-5). The
        # switch is read without importing the follow module, so with it off
        # this stays ``None`` and behaviour is exactly main's.
        from local_operator import teams as teams_switch

        return {} if teams_switch._TEAM_FOLLOW_PUBLICATION_ENABLED else None
    if isinstance(expected, dict) and (
        _FOLLOW_KEY in expected or expected.get(_REBIND_KEY) is True
    ):
        return expected
    return None


def follow_inputs_generation(root: Path, directory: Path) -> tuple[int, ...]:
    """Every NON-chain input a team-follow refusal can depend on (review R7).

    The binding file itself plus the rows the binding names (team files, role
    rows, the definitions index), so a refusal caused by a role that had not
    landed yet is retried when it lands, not only when the chain file moves.
    A throttle for retries, never authorization.
    """
    try:
        info = (directory / LOCAL_BINDING_NAME).lstat()
        own: tuple[int, ...] = (info.st_dev, info.st_ino, info.st_mtime_ns, info.st_size)
    except OSError:
        own = (0, 0, 0, 0)
    binding = _local_binding(directory)
    roster = local_roster_generation(root, binding) if isinstance(binding, dict) else ()
    return own + roster


def followed_chain_id(directory: Path) -> str | None:
    """The chain a session's receipt names, read without importing the follow module."""
    receipt = followed_receipt(directory)
    value = receipt.get("chain_id") if receipt is not None else None
    return value if isinstance(value, str) and value else None


def _follow_refusal(name: str, state: Literal["pending", "refused"]) -> TeamIdentityRefused:
    refusal = TeamIdentityRefused(name, "team follow binding is not verified here")
    refusal.follow_state = state
    return refusal


def _managed_team(root: Path, directory: Path, expected: dict[str, Any], name: str) -> Team:
    from local_operator.network import team_follow_adoption as follow
    from local_operator.network.team_follow_publisher import TeamFollowRefused

    try:
        receipt = follow.receipt_of(expected)
        assert receipt is not None  # The caller checked the key.
        follow.require_own_session(receipt, directory)
        return follow.accepted_team(root, receipt, name)
    except TeamFollowRefused as error:
        raise _follow_refusal(name, "refused") from error


def _compare_follow(expected: dict[str, Any], actual: dict[str, Any]) -> None:
    """Admit exactly slice 1's edit classes between two checked records.

    The chain already verified the team image edit (briefs, description, whole
    slot removal). Here the destination's OWN resolved authority must agree:
    same team, manager and depth, and every remaining role byte-identical to
    its recorded ceiling (role revisions, tools, pins and delegation frozen).
    Only the root team's revision and the removed roles may differ.
    """
    name = actual["name"]
    old, new = expected.get("delegation"), actual["delegation"]
    if (
        not isinstance(old, dict)
        or expected.get("name") != name
        or expected.get("id") != actual["id"]
        or expected.get("manager") != actual["manager"]
        or old.get("max_depth") != new["max_depth"]
        or not isinstance(old.get("roles"), dict)
        or not isinstance(old.get("teams"), dict)
        or set(old["teams"]) != set(new["teams"])
        or not set(new["roles"]) <= set(old["roles"])
        or any(old["roles"][slot] != role for slot, role in new["roles"].items())
    ):
        raise _follow_refusal(name, "refused")
    for slot, entry in new["teams"].items():
        prior = old["teams"][slot]
        if slot == name.casefold():
            if not isinstance(prior, dict) or prior.get("id") != entry.get("id"):
                raise _follow_refusal(name, "refused")
        elif prior != entry:
            raise _follow_refusal(name, "refused")


def bind_runtime_authority(
    directory: Path | None,
    team: Team,
    teams: TeamRegistry | None,
    agents: Any,
    *,
    restoring: bool,
    readonly_shell: bool = False,
    legacy_migration: Literal["fork", "restore"] | None = None,
    pending_move: PendingMovedTeam | None = None,
    pending_local_instructions: PendingLocalInstructions | None = None,
    follow_offer: FollowOffer | None = None,
) -> TeamAuthority:
    from local_operator.harness.subagent import read_max_team_depth

    root = teams.config_dir if teams is not None else None
    if restoring:
        if directory is None:
            raise TeamIdentityRefused(team.name)
        expected = _local_binding(directory)
        if isinstance(expected, dict) and expected.get(_REBIND_KEY) is True:
            raise _follow_refusal(team.name, "refused")
        if isinstance(expected, dict) and _FOLLOW_KEY in expected:
            if root is None or pending_move is not None or pending_local_instructions is not None:
                raise TeamIdentityRefused(team.name)
            return _bind_followed_authority(
                root, directory, team, teams, agents, expected, readonly_shell=readonly_shell
            )
        try:
            depth, confined = _recorded_limits(expected, root, team.manager)
        except TeamIdentityRefused as refusal:
            refusal.restore_reason = "team_authority_missing"
            raise
    else:
        # A fresh local bind establishes the team definition. Legacy migration
        # also needs that bind to keep the old team usable; it does not arm new
        # role-suggestion providers (below).
        expected, depth, confined = None, read_max_team_depth(root), False
    if pending_move is not None and (not restoring or expected != pending_move.binding):
        raise TeamIdentityRefused(team.name)
    if pending_local_instructions is not None and (not restoring or pending_move is not None):
        raise TeamIdentityRefused(team.name)
    continued = False
    try:
        snapshot = _snapshot(
            team, teams, agents, max_depth=depth, readonly_shell=readonly_shell or confined
        )
        # The live rows, before the recorded tiers/efforts are put back: an
        # operator-approved roster change is adopted as the live row itself.
        live_snapshot = snapshot
        if restoring:
            snapshot = _with_recorded_efforts(_with_recorded_tiers(snapshot, expected), expected)
        record = snapshot.record()
        if restoring:
            # A pending move has not yet attached on this owner. It may only
            # recover the revision arrival attested, unlike an ordinary resume
            # of a locally established binding, which can follow brief edits.
            assert directory is not None  # A restore without a directory refused above.
            if pending_move is not None:
                _compare(expected, record, local=True, exact_revision=True)
            else:
                snapshot, continued = _compare_local_restore(
                    root,
                    directory,
                    agents,
                    expected,
                    snapshot,
                    record,
                    pending=pending_local_instructions,
                    live=live_snapshot,
                )
                record = snapshot.record()
    except _DefinitionNotLoaded as missing:
        missing.binding = expected
        if restoring:
            if (
                not isinstance(expected, dict)
                or not _restore_record_shape(expected)
                or expected.get("id") != team.id
            ):
                missing.restore_reason = "team_authority_missing"
            elif teams is not None:
                missing.restore_reason = "team_definition_missing"
        raise
    if pending_move is not None:
        # Recheck AFTER reading definitions and BEFORE journalling/exposing the
        # authority. A changed attachment/placement or revoked member cannot be
        # cured by a matching name or even an otherwise valid new binding.
        if (
            root is None
            or directory is None
            or _pending_moved_team(root, directory, team.name, pending_move.binding) != pending_move
            or _mirrored_origin(root, team) != pending_move.mirror
        ):
            raise TeamIdentityRefused(team.name)
    # ``isinstance``: a restore only reaches here after _compare accepted
    # ``expected`` as a record; anything else must never read as an explicit
    # local choice.
    follow_receipt: dict[str, Any] | None = None
    if follow_offer is not None:
        # Enrol INSIDE the checked new bind, immediately before its one atomic
        # binding write, so the receipt and the attachment land together or
        # not at all. Never on a restore, fork or legacy migration.
        if restoring or directory is None or root is None or legacy_migration is not None:
            raise TeamIdentityRefused(team.name)
        from local_operator.network import team_follow_adoption as follow

        follow_receipt = follow.enroll(root, follow_offer, team, session_id=directory.name)
    explicit_local = not restoring or (
        isinstance(expected, dict) and expected.get("explicit_local") is True
    )
    suggestions = {}
    if explicit_local and restoring:
        suggestions = _read_local_role_suggestions(expected)
    elif explicit_local and not legacy_migration:
        # Grandfather the original team, not provider choices read only now.
        # An empty ceiling survives the next restore/fork until local reattach.
        suggestions = _attached_role_suggestions(snapshot, agents)
    snapshot = replace(snapshot, explicit_local=explicit_local, role_suggestions=suggestions)
    if continued or snapshot.rederived is not None:
        # Recheck the exact binding and attachment after validating canonical rows
        # and before publishing their effective (not live) ceiling.
        assert root is not None and directory is not None
        latest = _local_binding(directory)
        stored = _attachment(directory, latest)
        if (
            latest != expected
            or stored is None
            or stored.team != snapshot.team.name
            or not (
                _local_instruction_continuation(root, directory, latest)
                or (not continued and _verified_arrival(root, directory, latest))
            )
        ):
            raise TeamIdentityRefused(team.name)
    if directory is not None:
        # A restore can refresh the ceiling but cannot become a fresh user
        # choice. Only an explicit attachment can supersede inherited ownership.
        provenance = {}
        if restoring and isinstance(expected, dict) and _PROSE_OWNER_SESSION_ID in expected:
            provenance[_PROSE_OWNER_SESSION_ID] = expected[_PROSE_OWNER_SESSION_ID]
        elif not restoring:
            if legacy_migration == "fork":
                # This path runs before the fork writes its origin marker.
                provenance[_PROSE_OWNER_SESSION_ID] = None
            elif legacy_migration is None:
                provenance[_PROSE_OWNER_SESSION_ID] = directory.name
        if (
            restoring
            and isinstance(expected, dict)
            and (explicit_local or snapshot.rederived is not None)
        ):
            record = _with_local_floor_pins(expected, record)
        # Tightening must survive reopen and the next hop. In particular, an
        # intermediate owner's reopened brief is not pinned to an old digest.
        _write_local_binding(
            directory,
            {
                **record,
                "explicit_local": explicit_local,
                **provenance,
                MEMBER_TIERS_KEY: _member_tiers(snapshot),
                ROLE_EFFORTS_KEY: _role_efforts(snapshot),
                **(
                    {_LOCAL_ROSTER_CONTINUED: True}
                    if continued
                    or (
                        restoring
                        and isinstance(expected, dict)
                        and expected.get(_LOCAL_ROSTER_CONTINUED) is True
                    )
                    else {}
                ),
                **({ROLE_SUGGESTIONS_KEY: suggestions} if suggestions else {}),
                **({_FOLLOW_KEY: follow_receipt} if follow_receipt is not None else {}),
            },
        )
        if snapshot.rederived is not None:
            # Only after the new binding is durable: the row (and the notice
            # the session raises from ``snapshot.rederived``) describes a
            # re-derivation that took effect. A failed write raised above.
            _append_rederivation_journal(directory, snapshot.rederived)
    if follow_receipt is not None:
        snapshot = replace(snapshot, follow=follow_receipt)
    return snapshot


def _bind_followed_authority(
    root: Path,
    directory: Path,
    team: Team,
    teams: TeamRegistry | None,
    agents: Any,
    expected: dict[str, Any],
    *,
    readonly_shell: bool,
) -> TeamAuthority:
    """Restore or adopt an enrolled binding through the existing owner transition.

    ``team`` must be the chain's exact accepted image (``restore_bound`` returns
    it, identically for warm and cold runs). The destination re-snapshots its
    own roles, checks the slice-1 envelope against the recorded ceiling, and
    CAS-replaces the binding. Ownership facts are carried over unchanged:
    ``explicit_local`` is the recorded value, never set by an adoption, and no
    role suggestion is armed. Local re-derivation, roster continuation and
    recorded-tier substitution do not apply: the signed image is exact.
    """
    from local_operator.network import team_follow_adoption as follow
    from local_operator.network.team_follow_publisher import TeamFollowRefused

    name = team.name
    try:
        receipt = follow.receipt_of(expected)
        assert receipt is not None  # The caller checked the key.
        follow.require_own_session(receipt, directory)
        advanced = follow.advanced_receipt(root, receipt, team)
    except TeamFollowRefused as error:
        raise _follow_refusal(name, "refused") from error
    depth, confined = _recorded_limits(expected, root, team.manager)
    try:
        snapshot = _snapshot(
            team, teams, agents, max_depth=depth, readonly_shell=readonly_shell or confined
        )
    except _DefinitionNotLoaded as missing:
        # A role this device has not loaded yet: still bound, waiting.
        raise _follow_refusal(name, "pending") from missing
    record = snapshot.record()
    if _recorded_role_not_loaded(expected, record):
        # A role the binding attested whose row has not landed here (yet) is a
        # WAIT, not a failed verification (review R7): pending, and retried
        # when the row lands (``follow_inputs_generation`` covers role rows).
        raise _follow_refusal(name, "pending")
    if advanced.generation == receipt.generation:
        try:
            _compare(expected, record, local=True, exact_revision=True)
        except _DefinitionNotLoaded as missing:
            # A recorded role whose row has not landed here (yet) is a WAIT,
            # not a failed verification (review R7): pending, retried when it lands.
            raise _follow_refusal(name, "pending") from missing
        except TeamIdentityRefused as error:
            raise _follow_refusal(name, "refused") from error
    else:
        _compare_follow(expected, record)
    explicit_local = expected.get("explicit_local") is True
    snapshot = replace(
        snapshot,
        explicit_local=explicit_local,
        role_suggestions=_read_local_role_suggestions(expected) if explicit_local else {},
        follow=_dump_receipt(advanced),
        follow_advanced=advanced.generation != receipt.generation,
    )
    if advanced.generation != receipt.generation:
        # CAS on the exact binding this adoption was checked against: a detach,
        # switch or other adoption that landed meanwhile wins.
        if _local_binding(directory) != expected:
            raise _follow_refusal(name, "refused")
        _write_local_binding(
            directory,
            {
                **{key: value for key, value in expected.items() if key not in record},
                **record,
                MEMBER_TIERS_KEY: _member_tiers(snapshot),
                ROLE_EFFORTS_KEY: _role_efforts(snapshot),
                _FOLLOW_KEY: _dump_receipt(advanced),
            },
        )
    return snapshot


def _recorded_role_not_loaded(expected: dict[str, Any], record: dict[str, Any]) -> bool:
    """Whether a role the binding recorded WITH a definition resolves plain here.

    ``_role_authority`` records a role with no loadable profile as a plain role;
    ``_ceiling`` then tells "attested but absent" (a wait) from a real change.
    The same distinction, made before the exact comparison so the follow state
    reads "pending" instead of "couldn't be verified".
    """
    recorded = expected.get("delegation", {}).get("roles")
    current = record.get("delegation", {}).get("roles")
    pairs = [(expected.get("manager"), record.get("manager"))]
    if isinstance(recorded, dict) and isinstance(current, dict):
        pairs.extend((recorded.get(role), current.get(role)) for role in recorded)
    return any(
        isinstance(old, dict)
        and isinstance(new, dict)
        and old.get("kind") != PLAIN_ROLE
        and new.get("kind") == PLAIN_ROLE
        for old, new in pairs
    )


def _dump_receipt(receipt: Any) -> dict[str, Any]:
    dumped: dict[str, Any] = receipt.model_dump(mode="json")
    return dumped


# ---------------------------------------------------------------------------
# Restore applies the same split: the RECORDED tiers are the snapshot's
# ---------------------------------------------------------------------------
#
# WHY. A warm bound session keeps its snapshot in memory, so a tier-only roster
# edit reaches its launches through ``live_member_roster`` (the split below).
# A STORED session has no snapshot in memory: ``restore_bound`` re-snapshots
# the live row, and the live row's edited ``tier``/``effort`` changed the
# ``structure`` digest the recorded authority is compared on, so the reopen
# refused ("team definition ... does not match") and the conversation could not
# send -- after an edit the warm path explicitly allows. Main had no snapshot
# to refuse against, so this refusal was a regression, not a stricter rule.
#
# HOW. The binding also journals each snapshotted row's member
# ``[tier, effort]`` pairs (``MEMBER_TIERS_KEY``). On restore those recorded
# values are put back onto the freshly read rows BEFORE the record is built,
# so:
#
# * the authority comparison (``_compare``) is untouched and still runs on the
#   full structure digest: a role, slot, kind, manager, saver or count edit
#   changes bytes that substitution never touches, so it still refuses with the
#   existing "re-attach via /team" text;
# * the recorded pairs are authenticated by that same digest -- a pair that is
#   not the one the binding attested cannot reproduce it, so a tampered or
#   stale journal refuses rather than granting a tier;
# * the restored snapshot carries the ATTESTED tiers, so the edited tier then
#   reaches a launch only through ``live_member_roster`` -- the provider
#   ceiling, the mesh-replica rule and the ``not applied`` receipt, exactly as
#   on a warm resume -- instead of silently becoming the new authority.
#
# A mesh arrival records the pairs of the destination's own snapshot it was
# compared with (``_check_destination``), so an unopened arrival has them too. A
# binding without the key (written before it existed) gets no substitution: the
# live row is compared as-is, i.e. the pre-existing behaviour.

#: Binding key for the per-row ``[tier, effort]`` pairs the snapshot attested.
#: This device's own journal: ``record()`` (what travels on a move) does not
#: carry it, and an arrival's pairs are read from this device's definitions.
MEMBER_TIERS_KEY = "member_tiers"


def _member_tiers(authority: TeamAuthority) -> dict[str, list[list[str | None]]]:
    return {
        key: [[member.tier, member.effort] for member in team.members]
        for key, team in authority.teams.items()
    }


def _with_recorded_tiers(authority: TeamAuthority, expected: Any) -> TeamAuthority:
    """``authority`` with each row's member tier/effort replaced by the recorded
    pairs. Only those two fields are ever written; a row whose recorded pairs are
    missing or malformed (wrong count, non-string values) is left as read, so
    the comparison decides it on the live bytes. See the section comment above.
    """
    recorded = expected.get(MEMBER_TIERS_KEY) if isinstance(expected, dict) else None
    if not isinstance(recorded, dict):
        return authority
    teams = {
        key: _with_recorded_member_tiers(team, recorded.get(key))
        for key, team in authority.teams.items()
    }
    root = teams[authority.team.name.casefold()]
    return replace(authority, team=root, teams=teams)


def _with_recorded_member_tiers(team: Team, pairs: Any) -> Team:
    if (
        not isinstance(pairs, list)
        or len(pairs) != len(team.members)
        or not all(
            isinstance(pair, list)
            and len(pair) == 2
            and all(value is None or isinstance(value, str) for value in pair)
            for pair in pairs
        )
    ):
        return team
    members = [
        member.model_copy(update={"tier": tier, "effort": effort})
        for member, (tier, effort) in zip(team.members, pairs, strict=True)
    ]
    return team.model_copy(update={"members": members})


# The SAME split for a role's own ``effort:`` tag (the third tier layer: launch
# tier -> roster slot -> role tag). The tag is part of the role's profile, so
# it is inside the role ``digest`` the record attests, and an edited tag made
# the reopen refuse ("role definition ... differs from the recorded one") just
# as an edited slot tier did. The fix mirrors ``member_tiers``: the binding
# journals each role's attested tag; restore puts it back on the live profile
# and re-derives that role's digest with ``_role_digest`` (the one rule
# ``_role_authority`` uses) before the unchanged ``_compare``/``_ceiling``.
#
# ONLY ``effort`` IS SUBSTITUTED, AND THAT IS THE BOUNDARY. ``effort`` is a
# live preference -- reasoning depth on an already-chosen model -- whose
# provider consequence ``live_role_tier`` then gates (same provider taken;
# crossing keeps the attested tag with a ``not applied`` receipt). A role's
# ``model:`` and ``hosting:`` ARE provider authority: an edit to either still
# changes the digest and still refuses. That refusal is correct behaviour, not
# a gap -- do not "complete" this by substituting them too. Pins, delegation
# and shell confinement are judged by ``_ceiling`` on the record, untouched.
#
# As with the slot pairs, a tag that is not the attested one cannot reproduce
# the attested digest, so a tampered or stale journal refuses; a binding
# without the key gets no substitution (the pre-existing behaviour).

#: Binding key for each role's attested ``effort:`` tag (roles and manager).
#: Local journal only, like :data:`MEMBER_TIERS_KEY`.
ROLE_EFFORTS_KEY = "role_efforts"


def _restore_reason_for_journal(issue: str | None) -> TeamRestoreReason:
    if issue is None:
        return "team_definition_changed"
    # Keep fixed diagnostic codes in the owner log, not in the refusal that
    # travels to desktop or mesh clients. No journal fields are logged.
    logger.debug("Team restore journal could not be verified: %s", issue)
    return "team_authority_missing"


def _tier_restore_issue(expected: Any, slot: str, allowed: Any, live: Team) -> str | None:
    journal = expected.get(MEMBER_TIERS_KEY)
    pairs = journal.get(slot) if isinstance(journal, dict) else None
    if not isinstance(pairs, list) or len(pairs) == len(live.members):
        return None
    # A count discrepancy alone is ambiguous. A retained prefix, with the
    # recorded pairs, proves an append only if it re-derives the entire old
    # structure. Never use the reconstructed row for admission.
    if len(pairs) < len(live.members):
        prefix = live.model_copy(update={"members": live.members[: len(pairs)]})
        image = _with_recorded_member_tiers(prefix, pairs)
        if image is not prefix and _digest(image, structure_only=True) == allowed["structure"]:
            return None
    elif expected["id"] == live.id and _local_roster_subset(expected, live) is not None:
        # The existing flat-roster proof can also attest a real contraction.
        return None
    return "member_tier_journal_wrong_slot_count"


def _role_effort_restore_issue(
    expected: Any,
    allowed: dict[str, Any],
    candidate: dict[str, Any],
    live: tuple[dict[str, Any], AgentProfile | None, str],
) -> str | None:
    meta, profile, _ = live
    if profile is None or allowed["digest"] == candidate["digest"]:
        return None  # The refusal can be proved without relying on an effort substitution.
    journal = expected.get(ROLE_EFFORTS_KEY)
    name = meta["name"]
    if ROLE_EFFORTS_KEY not in expected or (isinstance(journal, dict) and name not in journal):
        return "role_effort_journal_missing"
    if not isinstance(journal, dict) or (
        journal[name] is not None and not isinstance(journal[name], str)
    ):
        return "role_effort_journal_malformed"
    if journal[name] != profile.effort:
        # A substituted effort that does not reproduce the old digest cannot
        # distinguish an edited role from a forged or stale journal.
        return "role_effort_journal_unverified"
    return None


ROLE_SUGGESTIONS_KEY = "role_suggestions"


def _read_local_role_suggestions(binding: Any) -> dict[str, tuple[str, str | None]]:
    """Never rearm a local provider from live rows during a restore or move."""
    from local_operator.model.effort import TIER_EFFORTS
    from local_operator.model.suggestion import role_suggestion_selector

    recorded = binding.get(ROLE_SUGGESTIONS_KEY) if isinstance(binding, dict) else None
    if not isinstance(recorded, dict):
        return {}
    choices: dict[str, tuple[str, str | None]] = {}
    for name, pair in recorded.items():
        if not (
            isinstance(name, str)
            and isinstance(pair, list)
            and len(pair) == 2
            and isinstance(pair[0], str)
            and (pair[1] is None or pair[1] in TIER_EFFORTS)
        ):
            continue
        try:
            model = role_suggestion_selector(pair[0])
        except ValueError:
            continue
        choices[name.casefold()] = model, pair[1]
    return choices


def _attached_role_suggestions(
    authority: TeamAuthority, registry: Any
) -> dict[str, tuple[str, str | None]]:
    from local_operator.harness.subagent import _profile_suggestion

    entries = [*authority.roles.items(), (str(authority.manager[0]["name"]), authority.manager)]
    return _read_local_role_suggestions(
        {
            ROLE_SUGGESTIONS_KEY: {
                name: list(_profile_suggestion(name, data[1], registry))
                for name, data in entries
                if data[0]["kind"] != PLAIN_ROLE
            }
        }
    )


def bound_role_suggestion(
    authority: TeamAuthority, role: str, live: tuple[str | None, str | None]
) -> tuple[tuple[str | None, str | None], str]:
    """Only a local attach can arm a new provider on an already bound team.

    Restore keeps the original ceiling; a live edit on the SAME provider or
    a clear is safe. On a crossing keep the attested candidate, as for tiers.
    A replica never uses a local or remote role suggestion without reattachment.
    """
    if live[0] is None:
        return (None, None), ""
    if not authority.explicit_local:
        return (None, None), "local_attach_required"
    snapshot = authority.role_suggestions.get(role.casefold())
    if snapshot is not None:
        from local_operator.model.suggestion import role_suggestion_selector

        try:
            selector = role_suggestion_selector(live[0])
        except ValueError:
            return snapshot, "invalid_selector"
        if selector.partition("/")[0] == snapshot[0].partition("/")[0]:
            return (selector, live[1]), ""
        return snapshot, "provider_ceiling"
    return (None, None), "local_attach_required"


def _role_efforts(authority: TeamAuthority) -> dict[str, str | None]:
    entries = [
        *authority.roles.items(),
        (str(authority.manager[0].get("name", "")), authority.manager),
    ]
    return {name: data[1].effort for name, data in entries if data[1] is not None}


def _with_recorded_effort(
    entry: tuple[dict[str, Any], AgentProfile | None, str], recorded: dict[Any, Any], name: str
) -> tuple[dict[str, Any], AgentProfile | None, str]:
    meta, profile, prompt = entry
    if profile is None or name not in recorded:
        return entry
    effort = recorded[name]
    if effort is not None and not isinstance(effort, str):
        return entry  # malformed: compare the live bytes, which then refuse
    if effort == profile.effort:
        return entry
    attested = replace(profile, effort=effort)
    return {**meta, "digest": _role_digest(attested, prompt)}, attested, prompt


def _with_recorded_efforts(authority: TeamAuthority, expected: Any) -> TeamAuthority:
    """``authority`` with each role's (and the manager's) ``effort`` replaced by
    the recorded tag and its digest re-derived. See the section comment above."""
    recorded = expected.get(ROLE_EFFORTS_KEY) if isinstance(expected, dict) else None
    if not isinstance(recorded, dict):
        return authority
    roles = {
        name: _with_recorded_effort(entry, recorded, name)
        for name, entry in authority.roles.items()
    }
    manager = _with_recorded_effort(
        authority.manager, recorded, str(authority.manager[0].get("name", ""))
    )
    return replace(authority, roles=roles, manager=manager)


# ---------------------------------------------------------------------------
# The split: tool authority is snapshotted, the model tier is read live
# ---------------------------------------------------------------------------
#
# WHY. A bound session resolves every roster read against the snapshot taken at
# ``/team`` attach (``TeamAuthority.teams``), because that snapshot IS the
# authority: which slots exist, which roles they run as, and what tools those
# roles hold. Freezing the member ``tier``/``effort`` along with it broke the
# documented promise (teams guide; ``_reread_roster``) that "edit the override,
# then the next launch -- or resume -- uses it". So the two halves are split:
#
# * Tool authority (roster shape, manager, roles, pins, delegation, depth) stays
#   the snapshot. Nothing below can add, remove or re-role a slot.
# * ``tier``/``effort`` on an EXISTING slot are re-read from the registry.
#
# CONSTRAINTS that keep the live read from becoming a back door:
#
# 1. Whole-row gate. The live row is used only when it equals the snapshot in
#    EVERY field once member ``tier``/``effort`` are set aside (id, name,
#    manager, members and their order/kind/count/saver, briefs, labels...).
#    Any other difference means the row was edited in ways that need a fresh
#    ``/team``, so the snapshot is used whole -- a live read can never smuggle
#    in a different authority alongside a tier change.
# 2. Provider ceiling. A tier names a model, and a model names a PROVIDER (the
#    selector's ``provider`` token, which is also the account it routes
#    through), i.e. where the conversation's data goes. The binding authorized
#    the provider the snapshotted tier resolved to. A live tier is taken only
#    when it resolves to that same provider; otherwise the snapshotted tier (and
#    effort) are kept for that slot and the reason is returned. "Cannot tell"
#    (no tier on either side, the inherit sentinel, an unconfigured or malformed
#    tier, an unreadable config) is treated as crossing: fail closed. An
#    effort-only edit cannot change the provider and is always taken.
# 3. Mesh replicas. A binding that no local ``/team`` produced (a mesh arrival,
#    a synced replica: ``explicit_local`` False) keeps the snapshot's tiers
#    until the operator attaches locally: a synced tier edit is somebody else's
#    choice of provider, and therefore of where this device's data goes.
#
# Every gating decision is made against the snapshot; the live row only ever
# supplies the two fields, and only after those checks admit them.

#: The only member fields a live re-read may supply.
_LIVE_MEMBER_FIELDS = frozenset({"tier", "effort"})


def _authority_shape(team: Team) -> dict[str, Any]:
    """Everything in a team row except the fields a live read may supply."""
    data = team.model_dump(mode="json")
    for member in data.get("members") or ():
        for field in _LIVE_MEMBER_FIELDS:
            member.pop(field, None)
    return data


def _tier_provider(tier: str | None, targets: Any) -> str | None:
    """The provider token ``tier`` routes to, or ``None`` when it cannot be told."""
    from local_operator.harness.subagent import is_inherit_tier_sentinel

    if not tier:
        return None
    raw = targets.get(tier, (None, None))[0]
    if not isinstance(raw, str) or is_inherit_tier_sentinel(raw):
        return None
    provider, _, model_id = raw.strip().partition("/")
    return provider if provider and model_id else None


def live_member_roster(
    authority: TeamAuthority, snapshot: Team | None, live: Team | None
) -> tuple[Team | None, list[str]]:
    """The roster a bound launch reads member overrides from, plus why any
    live edit was held back. See the section comment above for the rules.

    Returns ``snapshot`` unchanged unless every rule admits a live field.
    """
    if snapshot is None or live is None:
        return snapshot, []
    if _authority_shape(live) != _authority_shape(snapshot):
        # Not a tier-only edit: the row now says something the binding never
        # authorized. Nothing is taken; the remedy is the usual re-attach.
        # Logged (not returned as a reason) when a tier/effort edit is among
        # what was held back, so an operator reading the log can tell "my tier
        # edit was ignored because the row changed in other ways too" from "no
        # edit was seen". Slots are paired by (role, kind), first match, only to
        # word the log line: the gate itself never pairs anything.
        before = {(m.role.casefold(), m.kind): (m.tier, m.effort) for m in snapshot.members[::-1]}
        held = sorted(
            m.role
            for m in live.members
            if (m.role.casefold(), m.kind) in before
            and before[(m.role.casefold(), m.kind)] != (m.tier, m.effort)
        )
        if held:
            logger.warning(
                # i18n: ignore technical diagnostic logged for the operator, English-only
                "team %r: tier/effort edit on slot(s) %s not applied; the registry row also "
                "changed beyond tier/effort since /team attached it, so the attached roster "
                "is used whole; re-attach via /team to take the edit",
                snapshot.name,
                ", ".join(repr(role) for role in held),
            )
        return snapshot, []
    edited = [
        (old, new)
        for old, new in zip(snapshot.members, live.members, strict=True)
        if (old.tier, old.effort) != (new.tier, new.effort)
    ]
    if not edited:
        return snapshot, []
    if not authority.explicit_local:
        return snapshot, [
            f"team {snapshot.name!r} slot {new.role!r}: kept the attached tier "
            f"{old.tier or 'none'!r}; a synced tier edit ({new.tier or 'none'!r}) on a "
            "mesh replica is a choice of provider and waits for a local /team"
            for old, new in edited
        ]
    from local_operator.harness.subagent import read_effort_tier_targets

    targets: Any = None
    reasons: list[str] = []
    accepted: dict[int, Any] = {}
    for index, (old, new) in enumerate(zip(snapshot.members, live.members, strict=True)):
        if (old.tier, old.effort) == (new.tier, new.effort):
            continue
        if old.tier == new.tier:
            accepted[index] = old.model_copy(update={"effort": new.effort})
            continue
        if targets is None:
            try:
                targets = read_effort_tier_targets()
            except Exception as error:  # noqa: BLE001 — unreadable config fails closed
                targets = {}
                logger.debug("tier map unreadable for a live tier check: %s", error)
        before = _tier_provider(old.tier, targets)
        after = _tier_provider(new.tier, targets)
        if before is not None and before == after:
            accepted[index] = old.model_copy(update={"tier": new.tier, "effort": new.effort})
            continue
        reasons.append(
            # i18n: ignore technical diagnostic logged for the operator, English-only
            f"team {snapshot.name!r} slot {new.role!r}: kept the attached tier "
            f"{old.tier or 'none'!r} (provider {before or 'unresolved'}); the edited tier "
            f"{new.tier or 'none'!r} routes to provider {after or 'unresolved'}, which "
            "this binding did not authorize; re-attach via /team to use it"
        )
    if not accepted:
        return snapshot, reasons
    members = [accepted.get(index, member) for index, member in enumerate(snapshot.members)]
    return snapshot.model_copy(update={"members": members}), reasons


def _snapshot_role_tier(authority: TeamAuthority, role: str) -> str | None:
    """The ``effort:`` tag ``role``'s profile carried when ``/team`` attached.

    ``None`` both for a role whose snapshotted profile pins no tier (or that had
    no profile: a plain role) and for a role outside the bound graph. The second
    is deliberately not told apart: a bound launch of a role outside the graph is
    refused before any model is resolved (``_require_roster_slot``), so only
    non-launch reads (naming, display) get here, and "no tier was attested" is
    the fail-closed answer for them too.
    """
    entries = [
        *authority.roles.items(),
        (str(authority.manager[0].get("name", "")), authority.manager),
    ]
    # Exact spelling first, then casefolded, the order the launch resolver uses.
    match = next((data for name, data in entries if name == role), None) or next(
        (data for name, data in entries if str(name).casefold() == role.casefold()), None
    )
    effort = getattr(match[1], "effort", None) if match is not None else None
    return str(effort) if effort else None


def live_role_tier(
    authority: TeamAuthority, role: str, live: str | None, targets: Any
) -> tuple[str | None, str]:
    """The role ``effort:`` tag a bound launch may use, plus why a live edit was
    held back (``""`` when nothing was).

    WHY. The role's own ``effort:`` tag is the third tier layer (launch tier ->
    roster slot -> role tag) and, like the slot ``tier``, it resolves to a model
    and the model to a PROVIDER. Reading it live from the agent registry let a
    role-pin edit move a bound child to a provider/account the binding never
    authorized, around the ceiling :func:`live_member_roster` enforces for the
    slot. So the snapshot's tag is the authority, and a live edit passes through
    the SAME three rules (section comment above):

    * mesh replica (``explicit_local`` False): the snapshotted tag stands;
    * provider ceiling: taken only when both tags resolve to the same provider
      in ``targets``; "cannot tell" -- no tag on either side, the inherit
      sentinel ("the launching session's model" is not a provider this check
      can compare), unconfigured or malformed -- counts as crossing;
    * the decision is made against the snapshot; ``live`` only supplies a value.

    ``targets`` is ``read_effort_tier_targets()``'s mapping; the caller reads it
    (and fails closed on an unreadable config by passing ``{}``).
    """
    snapshot = _snapshot_role_tier(authority, role)
    if (live or None) == snapshot:
        return snapshot, ""
    if not authority.explicit_local:
        return snapshot, (
            # i18n: ignore technical diagnostic surfaced on the launch receipt, English-only
            f"role {role!r}: kept the attached effort tag {snapshot or 'none'!r}; a synced "
            f"edit ({live or 'none'!r}) on a mesh replica is a choice of provider and waits "
            "for a local /team"
        )
    before = _tier_provider(snapshot, targets)
    after = _tier_provider(live, targets)
    if before is not None and before == after:
        return live, ""
    return snapshot, (
        # i18n: ignore technical diagnostic surfaced on the launch receipt, English-only
        f"role {role!r}: kept the attached effort tag {snapshot or 'none'!r} (provider "
        f"{before or 'unresolved'}); the edited tag {live or 'none'!r} routes to provider "
        f"{after or 'unresolved'}, which this binding did not authorize; re-attach via "
        "/team to use it"
    )
