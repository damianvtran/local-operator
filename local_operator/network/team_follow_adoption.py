"""Slice 1B: enrol a checked new bind, observe signed successors, adopt them.

Design: ``docs/design/remote-team-auto-follow.md`` §3 points 1, 3–5 and §5.
Everything here is behind 1A's code switch (``teams._TEAM_FOLLOW_PUBLICATION_ENABLED``,
hardcoded off). With it off no caller reaches this module, and a binding never
carries :data:`FOLLOW_KEY`, so legacy bytes and behaviour are unchanged.

Three separate facts, never inferred from one another:

* **Enrolment** happens only inside the checked NEW bind
  (``move_team.bind_runtime_authority`` with ``restoring=False``), from a grant
  the pinned HEAD key signed for exactly this reserved session, this home and
  the requesting link. Its receipt is written in the same atomic binding write
  as the checked attachment. ``explicit_local``, a frame's ``origin`` label or
  the transport link are not the receipt.
* **Observation** verifies each publication end to end against the HEAD key
  pinned by this device's own network record — never the link that carried it
  and never a relay-supplied publisher field — and records it durably before
  the reply acknowledges it. The chain cursor advances only ``n+1`` from the
  exact predecessor; gaps are buffered without effect; a sibling, a wrong
  predecessor or a frozen edit class is a durable denial. Unsigned or
  malformed input is refused without writing anything, so shaped garbage can
  neither install nor manufacture a denial.
* **Adoption** is the existing owner attachment transition: the session's
  restore re-snapshots the accepted image (the same stored, verified bytes for
  warm and cold runs) and CAS-replaces its binding. It never takes the
  ``/team`` path and never sets ``explicit_local``.

Managed EXECUTION is a fourth, separate fact. Design §5 requires a durable
lifecycle/ordering check at the actual work handoff (last irreversible provider
send / child start). No such primitive ships, so :func:`require_handoff_ordering`
denies every managed turn. A sync or attach success never stands in for it.
"""

from __future__ import annotations

import hashlib
import os
import uuid
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any, Literal, TypeVar

from pydantic import BaseModel, Field, ValidationError

from local_operator.network.team_follow_publisher import (
    OUTBOX_FILE,
    TeamFollowRefused,
    _allow_edit,
    _check_shape,
    _verify,
)
from local_operator.network.team_follow_records import (
    Digest,
    FollowBaseline,
    FollowImage,
    FollowScope,
    Publication,
    PublicationOutbox,
    SignedFollowGrant,
    SignedPublication,
    Token,
    _Record,
    canonical,
    commitment,
)

if TYPE_CHECKING:
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

    from local_operator.teams import Team

#: Binding key (``local-team-binding.json``) holding the enrolment receipt.
FOLLOW_KEY = "team_follow"
#: ``net_definitions`` phase carrying proofs; separate from row ``apply``.
PROOF_PHASE = "follow"
PROOF_VERSION = 1
STATE_DIR = "team-follow"
#: One publication carries a full hydrated image. Its largest parts are the two
#: briefs (``teams.MAX_TEAM_INSTRUCTIONS_CHARS`` = 32,768 chars each, at most 4
#: UTF-8 bytes per char = 256 KiB); the 64-slot roster and commitments are a few
#: KiB. 512 KiB is twice that bound.
MAX_PROOF_BYTES = 512 * 1024
#: 8 x 512 KiB = 4 MiB, half of one mesh record (``wire.MAX_RECORD_BYTES``, 8 MiB).
MAX_PROOFS_PER_FRAME = 8
#: Future (gap) observations retained per chain. A HEAD publishes one per
#: ordinary save; more than this many ahead of the cursor is refused, not
#: stored, so a carrier cannot grow durable state without bound.
MAX_BUFFERED = 64
#: Chains a home reports interest in per frame (one per enrolled team/HEAD).
MAX_CHAINS = 256

FollowOutcome = Literal["accepted", "buffered", "duplicate", "denied", "ignored"]
_M = TypeVar("_M", bound=BaseModel)


def enabled() -> bool:
    """1A's code switch, read at call time so a fixture toggles both slices."""
    from local_operator import teams

    return teams._TEAM_FOLLOW_PUBLICATION_ENABLED


class FollowOffer(_Record):
    """What a HEAD attaches to a session-create frame. Evidence, not authority."""

    version: Literal[1] = 1
    grant: SignedFollowGrant
    baseline: FollowBaseline
    seed_signature: Token


class FollowReceipt(_Record):
    """The durable enrolment receipt inside the checked binding."""

    version: Literal[1] = 1
    chain_id: Digest
    grant: SignedFollowGrant
    #: The session ID this home minted for the create (relay R8: the peer never
    #: names it). The grant names the requester's reserved ``create_key``.
    session_id: Token
    #: Accepted publications this binding has adopted; 0 is the baseline.
    generation: Annotated[int, Field(ge=0)]
    #: Publication ID at ``generation`` (the baseline ID at 0).
    publication_id: Digest
    image_commitment: Digest


class ChainState(_Record):
    version: Literal[1] = 1
    scope: FollowScope
    baseline: FollowBaseline
    seed_signature: Token
    #: Contiguous, verified, in-envelope publications from sequence 1.
    accepted: list[SignedPublication]
    #: Verified publications ahead of a gap, by sequence. No effect until closed.
    buffered: list[SignedPublication]
    #: Durable terminal reason. Never cleared by a later record or a rekey.
    denied: str | None = None
    #: Content digests of the grants enrolled on THIS incarnation of the chain.
    #: A receipt resolves only here, so a receipt from a retired incarnation
    #: never comes back to life when the same baseline is enrolled afresh.
    enrolled: list[Digest] = []


#: ``ChainState.denied`` for a chain whose last follower moved away. A tombstone
#: for adoption and observation, but not a block on a FRESH enrolment of the
#: same team (review round 2, REV MAJOR-B).
RETIRED = "retired"


class ManagedExecutionDenied(Exception):
    """Managed work reached a handoff without a verified ordering check."""


# ---------------------------------------------------------------------------
# Strict parsing (1A deferred C#3 to the first consumer: this is it)
# ---------------------------------------------------------------------------


def _strict(model: type[_M], raw: Any) -> _M:
    """Parse ``raw`` and require its canonical spelling to be exactly the model's.

    Pydantic accepts ``True`` or ``1.0`` for ``Literal[1]``. A signature covers the
    model's canonical bytes, so any other spelling is a different, ambiguous
    statement and is refused rather than normalized.
    """
    if not isinstance(raw, dict):
        raise TeamFollowRefused("team follow record has an unknown shape")
    try:
        encoded = canonical(raw)
        parsed = model.model_validate(raw)
    except (TypeError, ValueError, ValidationError) as exc:
        raise TeamFollowRefused("team follow record has an unknown shape") from exc
    if canonical(parsed.model_dump(mode="json")) != encoded:
        raise TeamFollowRefused("team follow record is not canonical")
    return parsed


def _dump(record: BaseModel) -> dict[str, Any]:
    return record.model_dump(mode="json")


# ---------------------------------------------------------------------------
# Pinned HEAD key: this device's own network record, never the carrying link
# ---------------------------------------------------------------------------


def _network(root: Path, scope: FollowScope) -> Any:
    from local_operator.network import store

    try:
        return store.load(store.safe_component(scope.network_id), root)
    except Exception as exc:  # noqa: BLE001 — any unreadable record is "unpinned"
        raise TeamFollowRefused("the team follow network is unavailable") from exc


class HeadUnavailable(TeamFollowRefused):
    """The pinned HEAD cannot be checked right now (trust/staleness/unreadable).

    Retryable: never a durable denial (review R2). A transient window such as a
    refused handshake (``stale``) or a panic (``trust != active``) clears on its
    own, and a carrier must not be able to turn it into a permanent block.
    """


class HeadRevoked(TeamFollowRefused):
    """The HEAD left the membership: removed, expired, burned or rekeyed."""


#: HEAD designation the home ALREADY trusts, never the grant's own scope fields
#: (review R4 / SEC MAJOR-2). Production has no designation source yet (no
#: operator-authority designation of a team's HEAD and no pinned HEAD from an
#: earlier checked bind), so it stays ``None`` and NO production path enrols:
#: absent designation is a denial. Fixtures install a stand-in.
HEAD_DESIGNATION: Callable[[Path, FollowScope], bool] | None = None


def _designated(root: Path, scope: FollowScope) -> None:
    check = HEAD_DESIGNATION
    if check is None or check(Path(root), scope) is not True:
        raise TeamFollowRefused("no trusted designation names this team's HEAD")


def pinned_key(root: Path, scope: FollowScope) -> Ed25519PublicKey:
    """The HEAD's key as THIS device's live membership record pins it.

    Same predicates as 1A's ``_require_active_head`` (exact lifecycle, key,
    trust, stale/burn), applied to a peer member instead of to self. Raises
    :class:`HeadUnavailable` for a transient state and :class:`HeadRevoked`
    when the member is gone or rekeyed.
    """
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

    from local_operator.network.identity import device_id_for
    from local_operator.network.wire import b64u, unb64u

    try:
        raw = unb64u(scope.head_public_key)
    except ValueError as exc:
        raise HeadRevoked("the team follow HEAD key is malformed") from exc
    if b64u(raw) != scope.head_public_key or device_id_for(raw) != scope.head_device_id:
        raise HeadRevoked("the team follow HEAD key does not name its device")
    try:
        record = _network(root, scope)
    except TeamFollowRefused as exc:
        raise HeadUnavailable("the team follow network is unavailable") from exc
    matching = [m for m in record.members if m.device_id == scope.head_device_id]
    if (
        record.network_id != scope.network_id
        or record.is_burned(scope.head_device_id)
        or len(matching) != 1
        or not matching[0].active
        or matching[0].public_key != scope.head_public_key
    ):
        raise HeadRevoked("the team follow HEAD is no longer a pinned member")
    if record.trust != "active" or record.stale or matching[0].lifecycle != "active":
        raise HeadUnavailable("the team follow HEAD cannot be checked right now")
    try:
        return Ed25519PublicKey.from_public_bytes(raw)
    except ValueError as exc:
        raise HeadRevoked("the team follow HEAD key is malformed") from exc


# ---------------------------------------------------------------------------
# Durable chain state
# ---------------------------------------------------------------------------


def chain_id(scope: FollowScope, baseline_id: str) -> str:
    return commitment({"scope": _dump(scope), "baseline_id": baseline_id})


def _state_dir(root: Path) -> Path:
    return Path(root) / STATE_DIR


def chain_path(root: Path, cid: str) -> Path:
    return _state_dir(root) / f"{cid}.json"


def _durable_bytes(path: Path, content: bytes) -> None:
    # Same temp + fsync + replace + directory fsync as definition_transaction.
    from local_operator.definition_transaction import _sync_directory

    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f".{path.name}.{uuid.uuid4().hex}")
    try:
        fd = os.open(temp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "wb") as stream:
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp, path)
        _sync_directory(path.parent)
    finally:
        temp.unlink(missing_ok=True)


def load_chain(root: Path, cid: str) -> ChainState | None:
    import json

    path = chain_path(root, cid)
    if path.is_symlink():
        raise TeamFollowRefused("team follow does not use symlinked state")
    try:
        content = path.read_bytes()
    except FileNotFoundError:
        return None
    try:
        raw = json.loads(content)
    except ValueError as exc:
        raise TeamFollowRefused("team follow state is unreadable") from exc
    state = _strict(ChainState, raw)
    if chain_id(state.scope, state.baseline.predecessor_id()) != cid:
        raise TeamFollowRefused("team follow state does not match its chain")
    return state


def _save_chain(root: Path, state: ChainState) -> None:
    cid = chain_id(state.scope, state.baseline.predecessor_id())
    content = canonical(_dump(state))
    _durable_bytes(chain_path(root, cid), content)
    # Exact readback before anything acknowledges this observation.
    if chain_path(root, cid).read_bytes() != content:
        raise TeamFollowRefused("team follow state did not read back")


def _tip(state: ChainState) -> tuple[int, str, FollowImage]:
    if not state.accepted:
        return 0, state.baseline.predecessor_id(), state.baseline.image
    last = state.accepted[-1]
    return last.publication.sequence, last.publication.publication_id(), last.after


# ---------------------------------------------------------------------------
# 1. Enrolment at the checked new bind
# ---------------------------------------------------------------------------


def envelope_commitment(image: FollowImage) -> str:
    """The frozen execution envelope a grant attests (design §"Immutable envelope").

    Manager, dependency closure and effective policy are frozen in slice 1; the
    grant signs their commitment so a destination cannot enrol a different one.
    """
    return commitment(
        {
            "manager": image.team.get("manager"),
            "dependencies": dict(image.dependencies),
            "policy": image.policy_commitment,
        }
    )


def check_offer(
    root: Path,
    raw: Any,
    *,
    create_key: str,
    requester_device_id: str,
    team_name: str,
) -> tuple[FollowOffer, Team]:
    """Verify a create frame's offer; return it and the exact baseline team to bind.

    Pure verification: nothing is written. The bind consumes it with
    :func:`enroll` inside the same binding write, or not at all.
    """
    from local_operator.teams import Team

    offer = _strict(FollowOffer, raw)
    grant, baseline = offer.grant.grant, offer.baseline
    scope = grant.scope
    if baseline.scope != scope or grant.baseline_id != baseline.predecessor_id():
        raise TeamFollowRefused("team follow grant does not match its baseline")
    # Designation comes from what this home already trusts; the grant's own
    # scope fields only NAME a candidate, they never designate it.
    _designated(root, scope)
    key = pinned_key(root, scope)
    _verify(key, offer.seed_signature, baseline.signing_bytes())
    _verify(key, offer.grant.signature, grant.signing_bytes())
    record = _network(root, scope)
    if (
        # The home mints the session ID, so the grant is bound to the one
        # create the requester reserved (``create_keys``: at most one session).
        not create_key
        or grant.session_id != create_key
        or grant.home_device_id != record.self_device_id
        # The requesting link is recorded separately from the authorizing HEAD;
        # they may coincide, but a grant names who may present it.
        or grant.requester_device_id != requester_device_id
        or grant.envelope_commitment != envelope_commitment(baseline.image)
    ):
        raise TeamFollowRefused("team follow grant does not authorize this bind")
    _check_shape(baseline.image)
    try:
        team = Team.model_validate(baseline.image.team)
    except ValidationError as exc:
        raise TeamFollowRefused("team follow baseline is not a team") from exc
    if (
        team.model_dump(mode="json") != baseline.image.team
        or team.id != scope.team_id
        or team.name.casefold() != team_name.casefold()
    ):
        raise TeamFollowRefused("team follow baseline does not name this team")
    return offer, team


def _grant_digest(grant: SignedFollowGrant) -> str:
    return hashlib.sha256(grant.grant.signing_bytes()).hexdigest()


def _archive_retired(root: Path, state: ChainState) -> None:
    """Keep a retired incarnation's record, out of the live chain directory.

    ``team-follow/retired/`` is not globbed by ``_chains``/``interest``; the
    record stays as evidence, and nothing ever loads it as a chain again.
    """
    content = canonical(_dump(state))
    cid = chain_id(state.scope, state.baseline.predecessor_id())
    target = _state_dir(root) / "retired" / f"{cid}.{hashlib.sha256(content).hexdigest()}.json"
    _durable_bytes(target, content)


def _spend_grant(root: Path, grant: SignedFollowGrant) -> None:
    """Durably mark a grant used, keyed on its signed CONTENT (review R11).

    Keyed on ``signing_bytes()``, not on the signature encoding, and fsynced with
    its directory: a power loss after the binding write must not resurrect a
    replayable grant once the create-key index prunes.
    """
    from local_operator.definition_transaction import _sync_directory

    used = _state_dir(root) / "bindings" / _grant_digest(grant)
    used.parent.mkdir(parents=True, exist_ok=True)
    try:
        fd = os.open(used, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    except FileExistsError as exc:
        raise TeamFollowRefused("team follow grant was already used") from exc
    try:
        os.fsync(fd)
    finally:
        os.close(fd)
    _sync_directory(used.parent)
    _sync_directory(used.parent.parent)


def enroll(root: Path, offer: FollowOffer, team: Team, *, session_id: str) -> dict[str, Any]:
    """Register the chain and consume the single-use grant; return the receipt.

    Called by the checked bind immediately before its one atomic binding write.
    The single-use marker is spent first: a crash after it fails closed (the
    session is not created and the grant cannot be replayed).
    """
    from local_operator.definition_transaction import definition_lock

    grant, baseline = offer.grant.grant, offer.baseline
    if team.model_dump(mode="json") != baseline.image.team:
        raise TeamFollowRefused("team follow bind does not use the baseline image")
    cid = chain_id(grant.scope, grant.baseline_id)
    with definition_lock(root):
        # Recheck under the lock, not just at parse.
        _designated(root, grant.scope)
        pinned_key(root, grant.scope)
        for other in _scope_chains(root, grant.scope):
            if other.denied == RETIRED:
                continue  # A tombstone, not a followed baseline (REV MAJOR-B).
            if chain_id(other.scope, other.baseline.predecessor_id()) != cid:
                # One HEAD/team on this home follows ONE baseline. A second
                # would let any later proof poison both (review R2).
                raise TeamFollowRefused("this team already follows another baseline here")
        state = load_chain(root, cid)
        if state is not None and state.denied is not None and state.denied != RETIRED:
            raise TeamFollowRefused("team follow chain is denied")
        _spend_grant(root, offer.grant)
        digest = _grant_digest(offer.grant)
        if state is not None and state.denied == RETIRED:
            # A fresh, designated, single-use grant for the same baseline starts
            # a NEW incarnation from the baseline. The tombstone is archived,
            # never revived: its accepted steps and receipts do not carry over.
            _archive_retired(root, state)
            state = None
        if state is None:
            state = ChainState(
                scope=grant.scope,
                baseline=baseline,
                seed_signature=offer.seed_signature,
                accepted=[],
                buffered=[],
                enrolled=[digest],
            )
        else:
            state = state.model_copy(update={"enrolled": [*state.enrolled, digest]})
        _save_chain(root, state)
    receipt = FollowReceipt(
        chain_id=cid,
        grant=offer.grant,
        session_id=session_id,
        generation=0,
        publication_id=grant.baseline_id,
        image_commitment=baseline.image.digest(),
    )
    return _dump(receipt)


# ---------------------------------------------------------------------------
# 2./3. Proof delivery and observation
# ---------------------------------------------------------------------------


def _deny(root: Path, state: ChainState, reason: str) -> FollowOutcome:
    if state.denied is None:
        _save_chain(root, state.model_copy(update={"denied": reason}))
    return "denied"


def _chains(root: Path) -> list[ChainState]:
    directory = _state_dir(root)
    if not directory.is_dir():
        return []
    found = []
    for path in sorted(directory.glob("*.json")):
        state = load_chain(root, path.stem)
        if state is not None:
            found.append(state)
    return found


def _matching_chains(root: Path, scope: FollowScope) -> list[ChainState]:
    return [state for state in _chains(root) if state.scope == scope]


def _scope_chains(root: Path, scope: FollowScope) -> list[ChainState]:
    """Chains for the same network, team and HEAD device, whatever the baseline."""
    return [
        state
        for state in _chains(root)
        if (state.scope.network_id, state.scope.team_id, state.scope.head_device_id)
        == (scope.network_id, scope.team_id, scope.head_device_id)
    ]


def observe(root: Path, raw: Any) -> FollowOutcome:
    """Verify one proof against the enrolled HEAD and record it before acknowledging.

    The signature is checked FIRST, against the key the proof's own signed scope
    names, and that scope must then equal an enrolled chain's scope exactly — so
    the key is the one this home pinned at its checked bind. Unsigned, malformed
    or unverifiable input raises :class:`TeamFollowRefused` having written
    NOTHING (no denial, no buffer; review R2). A transiently unavailable HEAD is
    retryable; only an authenticated proof can lead to a durable denial.
    """
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

    from local_operator.definition_transaction import definition_lock
    from local_operator.network.wire import unb64u

    if not isinstance(raw, dict) or len(canonical(raw)) > MAX_PROOF_BYTES:
        raise TeamFollowRefused("team follow proof is too large or malformed")
    proof = _strict(SignedPublication, raw)
    publication = proof.publication
    try:
        signer = Ed25519PublicKey.from_public_bytes(unb64u(publication.scope.head_public_key))
    except ValueError as exc:
        raise TeamFollowRefused("team follow proof names a malformed key") from exc
    _verify(signer, proof.signature, publication.signing_bytes())
    if proof.after.digest() != publication.after_commitment:
        raise TeamFollowRefused("team follow proof image does not match its signature")
    with definition_lock(root):
        everything = _matching_chains(root, publication.scope)
        if not everything:
            return "ignored"  # Not an interested home: nothing stored.
        retired = [state for state in everything if state.denied == RETIRED]
        if any(_on_lineage(state, publication) for state in retired):
            # Addressed to a tombstone: refused, and nothing is written to it or
            # to a live chain beside it (REV MAJOR-B).
            return "denied"
        chains = [state for state in everything if state.denied != RETIRED]
        if not chains:
            return "denied"
        if len(chains) != 1:
            # Two baselines for one HEAD/team scope cannot both be followed.
            for state in chains:
                _deny(root, state, "conflicting baselines")
            return "denied"
        state = chains[0]
        if state.denied is not None:
            return "denied"
        try:
            pinned_key(root, publication.scope)
            _designated(root, publication.scope)
        except HeadRevoked:
            # Revocation observed with an authenticated record in hand: queued
            # records from this epoch can never reactivate the chain.
            _deny(root, state, "head no longer pinned")
            raise
        sequence, tip_id, tip_image = _tip(state)
        pid = publication.publication_id()
        known = {r.publication.sequence: r for r in (*state.accepted, *state.buffered)}
        prior = known.get(publication.sequence)
        if prior is not None:
            if prior.publication.publication_id() == pid:
                return "duplicate"  # Proof-only retransmission: same receipt.
            return _deny(root, state, "sibling publication")
        if publication.sequence <= sequence:
            return _deny(root, state, "sibling publication")
        if publication.sequence > sequence + 1:
            if publication.sequence > sequence + MAX_BUFFERED:
                raise TeamFollowRefused("team follow gap is beyond the buffer bound")
            buffered = sorted(
                [*state.buffered, proof], key=lambda record: record.publication.sequence
            )
            _save_chain(root, state.model_copy(update={"buffered": buffered}))
            return "buffered"
        # Exactly n+1: accept it, then replay any now-contiguous buffered run,
        # each step checked against its exact predecessor.
        accepted, pending = list(state.accepted), [proof, *state.buffered]
        while pending and pending[0].publication.sequence == sequence + 1:
            step = pending.pop(0)
            reason = _step_refusal(step, tip_id, tip_image)
            if reason is not None:
                return _deny(
                    root, state.model_copy(update={"accepted": accepted, "buffered": []}), reason
                )
            accepted.append(step)
            sequence, tip_id, tip_image = _tip(state.model_copy(update={"accepted": accepted}))
        _save_chain(root, state.model_copy(update={"accepted": accepted, "buffered": pending}))
        return "accepted"


def _on_lineage(state: ChainState, publication: Publication) -> bool:
    """Whether a publication extends (or is) a step this chain already knows."""
    known = {state.baseline.predecessor_id()}
    known.update(r.publication.publication_id() for r in (*state.accepted, *state.buffered))
    return publication.predecessor_id in known or publication.publication_id() in known


def _is_team(image: Mapping[str, Any]) -> bool:
    from local_operator.teams import Team

    try:
        return Team.model_validate(image).model_dump(mode="json") == image
    except (ValidationError, ValueError, TypeError):
        return False


def _step_refusal(step: SignedPublication, tip_id: str, tip_image: FollowImage) -> str | None:
    publication = step.publication
    if publication.predecessor_id != tip_id or publication.before_commitment != tip_image.digest():
        return "wrong predecessor"
    if publication.before_commitment == publication.after_commitment:
        return "empty edit"
    if not _is_team(step.after.team):
        # A HEAD-signed image the registry cannot read would crash every open
        # (review R9): a typed, durable denial instead.
        return "invalid team image"
    try:
        # Slice 1 edit classes: briefs/description and whole-slot removal on a
        # flat unique ordinary roster. Everything else is frozen.
        _allow_edit(tip_image, step.after)
    except TeamFollowRefused:
        return "frozen edit class"
    return None


def retire(root: Path, cid: str) -> None:
    """Tombstone a chain no binding on this home uses any more (a moved-out session).

    A durable denial: ``interest()`` stops advertising it, proofs on its lineage
    are refused, and its receipts never resolve again. A later FRESH grant may
    enrol the team anew (``enroll`` archives the tombstone and starts a new
    incarnation); the retired record itself is never revived.
    """
    from local_operator.definition_transaction import definition_lock

    with definition_lock(root):
        state = load_chain(root, cid)
        if state is not None:
            _deny(root, state, RETIRED)


def interest(root: Path) -> dict[str, int]:
    """Chains this home follows (not denied) and their accepted cursors."""
    directory = _state_dir(root)
    result: dict[str, int] = {}
    if not directory.is_dir():
        return result
    for path in sorted(directory.glob("*.json"))[:MAX_CHAINS]:
        try:
            state = load_chain(root, path.stem)
        except TeamFollowRefused:
            continue
        if state is not None and state.denied is None:
            result[path.stem] = _tip(state)[0]
    return result


def outbound(root: Path, wanted: Mapping[str, int]) -> list[dict[str, Any]]:
    """This HEAD's own signed proofs after each cursor a home asked for.

    Sent whether or not the row content changed (proof-only retransmission):
    an equal row still needs its own receipt. Only chains whose baseline this
    device's outbox holds are answered, so a home learns nothing it did not
    already enrol in.
    """
    from local_operator.network.identity import load

    identity = load(root)
    teams_dir = Path(root) / "teams"
    if identity is None or not teams_dir.is_dir():
        return []
    proofs: list[dict[str, Any]] = []
    for path in sorted(teams_dir.glob(f"*/{OUTBOX_FILE}")):
        try:
            outbox = PublicationOutbox.model_validate_json(path.read_bytes())
        except (OSError, ValueError):
            continue
        if not outbox.publications:
            continue
        scope = outbox.publications[0].publication.scope
        cid = chain_id(scope, outbox.baseline_id)
        if cid not in wanted or scope.head_device_id != identity.device_id:
            continue
        for record in outbox.publications[max(0, wanted[cid]) :]:
            if len(proofs) >= MAX_PROOFS_PER_FRAME:
                return proofs
            proofs.append(_dump(record))
    return proofs


def handle_frame(root: Path, frame: Mapping[str, Any]) -> dict[str, Any]:
    """``net_definitions`` phase ``follow``: report interest, or observe proofs.

    The carrying link's identity is deliberately NOT an input: authentication
    of the link authorizes transport only; each proof is verified end to end.
    """
    if frame.get("version") != PROOF_VERSION or type(frame.get("version")) is not int:
        raise TeamFollowRefused("unsupported team follow proof version")
    proofs = frame.get("proofs")
    if proofs is None:
        return {"phase": PROOF_PHASE, "version": PROOF_VERSION, "chains": interest(root)}
    if not isinstance(proofs, list) or len(proofs) > MAX_PROOFS_PER_FRAME:
        raise TeamFollowRefused("team follow proofs are malformed or over the bound")
    outcomes: list[str] = []
    for raw in proofs:
        try:
            outcomes.append(observe(root, raw))
        except TeamFollowRefused:
            outcomes.append("refused")
    return {"phase": PROOF_PHASE, "version": PROOF_VERSION, "outcomes": outcomes}


def push(link: Any, request_id: Callable[[], Any], root: Path, timeout: float) -> None:
    """Ask a peer which chains it follows, then send this HEAD's proofs for them."""
    base = {"op": "net_definitions", "locality": "remote", "phase": PROOF_PHASE}
    reply = link.request({**base, "req": request_id(), "version": PROOF_VERSION}, timeout=timeout)
    detail = reply.get("detail") if isinstance(reply, dict) else None
    chains = detail.get("chains") if isinstance(detail, dict) else None
    if not isinstance(chains, dict):
        return
    wanted = {
        str(cid): seq
        for cid, seq in list(chains.items())[:MAX_CHAINS]
        if type(seq) is int and seq >= 0
    }
    proofs = outbound(root, wanted)
    if proofs:
        link.request(
            {**base, "req": request_id(), "version": PROOF_VERSION, "proofs": proofs},
            timeout=timeout,
        )


# ---------------------------------------------------------------------------
# 4. Adoption at the existing owner attachment seam
# ---------------------------------------------------------------------------


def receipt_of(binding: Any) -> FollowReceipt | None:
    """The binding's enrolment receipt, ``None`` when unmanaged; malformed refuses."""
    if not isinstance(binding, dict) or FOLLOW_KEY not in binding:
        return None
    return parse_receipt(binding[FOLLOW_KEY])


def parse_receipt(raw: Any) -> FollowReceipt:
    """A receipt carried in memory or read from a binding; malformed refuses."""
    return _strict(FollowReceipt, raw)


def require_own_session(receipt: FollowReceipt, directory: Path) -> None:
    """A receipt counts only in the session directory its grant enrolled (review R5).

    A copied binding (manual copy, a fork before the strip, a restore from
    backup into another id) is not enrolled there and must not run managed.
    """
    if receipt.session_id != Path(directory).name:
        raise TeamFollowRefused("team follow receipt belongs to another session")


def accepted_image(root: Path, receipt: FollowReceipt) -> tuple[int, str, FollowImage]:
    """The chain's accepted tip for this receipt, after rechecking pin and denial.

    Raises :class:`TeamFollowRefused` when the binding can no longer follow.
    Warm and cold restores both read this one stored, verified image.
    """
    if not enabled():
        # Disable keeps receipts and refuses: an enrolled binding never
        # silently degrades to unmanaged legacy behaviour.
        raise TeamFollowRefused("team follow is disabled on this device")
    state = load_chain(root, receipt.chain_id)
    grant = receipt.grant.grant
    if state is None or state.scope != grant.scope:
        raise TeamFollowRefused("team follow chain is unavailable")
    if state.denied is not None:
        raise TeamFollowRefused("team follow chain is denied")
    if _grant_digest(receipt.grant) not in state.enrolled:
        # A receipt from another (retired) incarnation of this chain.
        raise TeamFollowRefused("team follow receipt is not enrolled on this chain")
    pinned_key(root, state.scope)
    _designated(root, state.scope)
    sequence, pid, image = _tip(state)
    if sequence < receipt.generation:
        raise TeamFollowRefused("team follow chain is behind its binding")
    at = (
        state.baseline.predecessor_id()
        if receipt.generation == 0
        else state.accepted[receipt.generation - 1].publication.publication_id()
    )
    if at != receipt.publication_id:
        raise TeamFollowRefused("team follow binding is not on its chain")
    return sequence, pid, image


def accepted_team(root: Path, receipt: FollowReceipt, name: str) -> Team:
    from local_operator.teams import Team

    _, _, image = accepted_image(root, receipt)
    team = Team.model_validate(image.team)
    if (
        team.model_dump(mode="json") != image.team
        or team.id != receipt.grant.grant.scope.team_id
        or team.name != name
    ):
        raise TeamFollowRefused("team follow image does not name this team")
    return team


def advanced_receipt(root: Path, receipt: FollowReceipt, team: Team) -> FollowReceipt:
    """The receipt after adopting ``team`` — which must be the exact accepted tip."""
    sequence, pid, image = accepted_image(root, receipt)
    if team.model_dump(mode="json") != image.team:
        raise TeamFollowRefused("team follow restore does not use the accepted image")
    return receipt.model_copy(
        update={"generation": sequence, "publication_id": pid, "image_commitment": image.digest()}
    )


def chain_generation(root: Path, receipt: FollowReceipt) -> tuple[int, ...] | None:
    """Scan throttle for warm reconcile (a stat, never a grant)."""
    try:
        stat = chain_path(root, receipt.chain_id).stat()
    except OSError:
        return None
    return (stat.st_dev, stat.st_ino, stat.st_mtime_ns, stat.st_size)


# ---------------------------------------------------------------------------
# §5 execution ordering gate
# ---------------------------------------------------------------------------

#: The durable lifecycle/ordering check at the actual work handoff (design §5).
#: It belongs to the mesh grant-lifecycle lane and does not exist yet, so this
#: stays ``None`` in production and every managed handoff is denied. Tests set
#: it only to prove the gate is the sole remaining blocker.
HANDOFF_ORDERING: Callable[[FollowReceipt], bool] | None = None


def require_handoff_ordering(receipt: FollowReceipt) -> None:
    check = HANDOFF_ORDERING
    if check is None or check(receipt) is not True:
        raise ManagedExecutionDenied("managed team work needs a verified handoff ordering check")
