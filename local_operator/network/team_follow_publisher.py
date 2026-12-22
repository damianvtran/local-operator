"""Stage an owner's signed successor in the same directory swap as the team.

No enrolment, transport, or grant consumption lives here. Only the checked
owner path can supply evidence, and neither legacy import nor mirror apply
is an evidence provider. The switch is deliberately not an operator setting:
there is no production evidence provider or safe activation path in this slice.
Full history is retained and rechecked here; transport and bounded retention
need their own proof before enabling the switch.
"""

from __future__ import annotations

import json
import os
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from typing import TYPE_CHECKING, Any

from local_operator.atomic_files import is_link
from local_operator.network.team_follow_records import (
    FollowBaseline,
    FollowImage,
    FollowScope,
    Publication,
    PublicationOutbox,
    SignedPublication,
    canonical,
)

if TYPE_CHECKING:
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

    from local_operator.teams import Team

OUTBOX_FILE = ".follow-outbox.json"

_TEAM_FIELDS = {
    "id",
    "name",
    "created_date",
    "description",
    "manager",
    "members",
    "label",
    "aliases",
    "instructions",
    "project",
    "model_suggestion",
}
_MUTABLE = {"description", "instructions", "project", "members"}
_SLOT_FIELDS = {"role", "kind", "count", "tier", "effort", "saver"}


class TeamFollowRefused(ValueError):
    """A managed save cannot extend its authenticated predecessor."""


@dataclass(frozen=True)
class OwnerSaveEvidence:
    """Output of a checked owner seam, never accepted from a save body or mesh row.

    The provider must verify positive seed provenance, HEAD designation from
    the installed anchor, and the current trust and key epochs, and capture
    the resolved dependency/policy commitments under the writer boundary.
    A device signature is checked here as well; it cannot prove those facts.
    """

    scope: FollowScope
    baseline: FollowBaseline
    seed_signature: str
    dependencies: Mapping[str, str]
    policy_commitment: str


OwnerLookup = Callable[[str], OwnerSaveEvidence | None]


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise TeamFollowRefused("ambiguous team follow record")
        result[key] = value
    return result


def _read_json(path: Path) -> Any:
    if is_link(path):
        raise TeamFollowRefused("team follow does not use symlinked records")
    return json.loads(path.read_bytes(), object_pairs_hook=_unique_object)


def _refuse_mirror(root: Path, team: Team) -> None:
    from local_operator.network.definitions import BUNDLE_VERSION, index_path

    # The generic index reader deliberately treats corruption as an empty
    # index. That is fine for availability of ordinary sync, not for signing.
    try:
        index = _read_json(index_path(root))
    except FileNotFoundError:
        return  # not positive proof; the checked seed is still required
    if (
        not isinstance(index, dict)
        or type(index.get("version")) is not int
        or index["version"] != BUNDLE_VERSION
        or not isinstance(index.get("teams"), dict)
    ):
        raise TeamFollowRefused("unknown team mirror provenance")
    for name, row in index["teams"].items():
        if not isinstance(row, dict) or not isinstance(row.get("id"), str) or not row["id"]:
            raise TeamFollowRefused("unknown team mirror provenance")
        if name.casefold() == team.name.casefold() or row["id"] == team.id:
            # Deliberately also refuses edited mirrors and same-name conflicts.
            raise TeamFollowRefused("a mirrored team cannot publish owner revisions")


def _verify(key: Ed25519PublicKey, signature: str, message: bytes) -> None:
    from cryptography.exceptions import InvalidSignature

    from local_operator.network.wire import b64u, unb64u

    try:
        raw = unb64u(signature)
        if b64u(raw) != signature:
            raise ValueError("noncanonical signature")
        key.verify(raw, message)
    except (InvalidSignature, ValueError) as exc:
        raise TeamFollowRefused("invalid team follow device signature") from exc


def _check_shape(image: FollowImage) -> None:
    team = image.team
    manager, members = team.get("manager"), team.get("members")
    if set(team) != _TEAM_FIELDS or not isinstance(manager, str) or not manager:
        raise TeamFollowRefused("unknown team follow definition shape")
    model = team["model_suggestion"]
    if model is not None and (not isinstance(model, dict) or set(model) != {"hosting", "model"}):
        raise TeamFollowRefused("unknown team follow model shape")
    if not isinstance(members, list):
        raise TeamFollowRefused("unknown team follow roster shape")
    seen = {manager.casefold()}
    roles = {manager}
    for member in members:
        if (
            not isinstance(member, dict)
            or not set(member) <= _SLOT_FIELDS
            or member.get("kind") != "agent"
            or type(member.get("count")) is not int
            or member["count"] != 1
        ):
            raise TeamFollowRefused("only flat, unique ordinary team slots are supported")
        role = member.get("role")
        if not isinstance(role, str) or not role or role.casefold() in seen:
            raise TeamFollowRefused("ambiguous team follow role")
        seen.add(role.casefold())
        roles.add(role)
    if set(image.dependencies) != roles:
        raise TeamFollowRefused("incomplete team follow dependency closure")


def _allow_edit(before: FollowImage, after: FollowImage) -> None:
    _check_shape(before)
    _check_shape(after)
    if any(before.team[k] != after.team[k] for k in _TEAM_FIELDS - _MUTABLE):
        raise TeamFollowRefused("managed team saves cannot change frozen fields")
    if before.policy_commitment != after.policy_commitment or any(
        before.dependencies.get(role) != revision for role, revision in after.dependencies.items()
    ):
        raise TeamFollowRefused("managed team saves cannot change the frozen dependency closure")
    # Exact ordered subsequence: the only roster edit is deleting entire slots.
    prior, new = before.team["members"], after.team["members"]
    assert isinstance(prior, list) and isinstance(new, list)  # verified by _check_shape
    remaining = iter(prior)
    for member in new:
        if not any(canonical(previous) == canonical(member) for previous in remaining):
            raise TeamFollowRefused("managed roster saves may only remove whole slots")


def _tip(
    outbox: PublicationOutbox, baseline: FollowBaseline, key: Ed25519PublicKey
) -> tuple[str, FollowImage]:
    previous_id, before = baseline.predecessor_id(), baseline.image
    if outbox.baseline_id != previous_id or before.team.get("id") != baseline.scope.team_id:
        raise TeamFollowRefused("team follow baseline does not match the owner outbox")
    for sequence, record in enumerate(outbox.publications, start=1):
        publication = record.publication
        if (
            publication.scope != baseline.scope
            or publication.sequence != sequence
            or publication.predecessor_id != previous_id
            or publication.before_commitment != before.digest()
            or publication.after_commitment != record.after.digest()
        ):
            raise TeamFollowRefused("noncontiguous team follow outbox")
        _verify(key, record.signature, publication.signing_bytes())
        _allow_edit(before, record.after)
        if publication.before_commitment == publication.after_commitment:
            raise TeamFollowRefused("team follow outbox contains an empty edit")
        previous_id, before = publication.publication_id(), record.after
    return previous_id, before


def _row_matches(directory: Path, team: Team, metadata: str) -> bool:
    # Exact writer shape, not lossy YAML validation or portable mesh rows. In
    # particular, reject unknown keys, duplicate YAML, and normalized briefs.
    for name, text in (
        ("team.yml", metadata),
        ("instructions.md", team.instructions),
        ("project.md", team.project),
    ):
        path = directory / name
        # The legacy reader may use universal newlines. Don't sign a spelling
        # that changes across its POSIX/Windows readers.
        if "\r" in text or is_link(path):
            return False
        if path.read_bytes() != text.replace("\n", os.linesep).encode("utf-8"):
            return False
    return True


@dataclass(frozen=True)
class StagedOutbox:
    content: bytes

    def write(self, directory: Path, team: Team, metadata: str) -> None:
        if not _row_matches(directory, team, metadata):
            raise TeamFollowRefused("staged team row does not match the signed image")
        # The containing row swap owns directory durability and crash recovery.
        target = directory / OUTBOX_FILE
        with os.fdopen(os.open(target, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb") as file:
            file.write(self.content)
            file.flush()
            os.fsync(file.fileno())


def snapshot_outbox(directory: Path) -> StagedOutbox | None:
    """Capture the already committed proof for exception rollback, not for authority."""
    path = directory / OUTBOX_FILE
    if is_link(path):
        raise TeamFollowRefused("team follow does not use a symlinked outbox")
    try:
        return StagedOutbox(path.read_bytes())
    except FileNotFoundError:
        return None


def publication_file_digests(directory: Path) -> dict[str, str | None]:
    """Commit the exact installed row and proof without journaling another outbox copy."""
    files: dict[str, str | None] = {}
    for name in ("team.yml", "instructions.md", "project.md", OUTBOX_FILE):
        path = directory / name
        if is_link(path):
            raise TeamFollowRefused("team follow does not use symlinked row files")
        try:
            files[name] = sha256(path.read_bytes()).hexdigest()
        except FileNotFoundError:
            files[name] = None
    return files


def _require_active_head(root: Path, scope: FollowScope) -> None:
    from local_operator.network import store

    record = store.load(store.safe_component(scope.network_id), root)
    matching = [m for m in record.members if m.device_id == scope.head_device_id]
    if (
        record.network_id != scope.network_id
        or record.self_device_id != scope.head_device_id
        or record.trust != "active"
        or record.stale
        or record.is_burned(scope.head_device_id)
        or len(matching) != 1
        # `active` checks removal/expiry, not provisioning or draining.
        or matching[0].lifecycle != "active"
        or not matching[0].active
        or matching[0].public_key != scope.head_public_key
    ):
        raise TeamFollowRefused("the original authorizing device has no active local membership")


def stage_owner_save(
    root: Path,
    directory: Path,
    current: Team,
    candidate: Team,
    previous_metadata: str,
    lookup: OwnerLookup | None,
    *,
    staging: Path,
) -> StagedOutbox | None:
    """Under the ordinary edit's definition/team writer locks; no disk writes here."""
    outbox_path = directory / OUTBOX_FILE
    evidence = lookup(current.id) if lookup is not None else None
    if evidence is None:
        if outbox_path.exists() or is_link(outbox_path):
            raise TeamFollowRefused("managed team owner evidence is unavailable")
        return None  # Unmanaged ordinary save: no state or signature.
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

    from local_operator.network.identity import device_id_for, load
    from local_operator.network.wire import b64u
    from local_operator.teams import _read_row_snapshot

    scope, baseline = evidence.scope, evidence.baseline
    if (
        scope != baseline.scope
        or scope.team_id != current.id
        or directory != root / "teams" / current.id
    ):
        raise TeamFollowRefused("team follow owner scope does not match the saved team")
    _refuse_mirror(root, current)
    _require_active_head(root, scope)
    identity = load(root)  # Never mint, rotate, or request a signing key.
    if (
        identity is None
        or identity.device_id != scope.head_device_id
        or identity.public_key != scope.head_public_key
        or device_id_for(identity.public_key_bytes) != scope.head_device_id
    ):
        raise TeamFollowRefused("the original authorizing device is not this device")
    key = Ed25519PublicKey.from_public_bytes(identity.public_key_bytes)
    _verify(key, evidence.seed_signature, baseline.signing_bytes())
    saved = snapshot_outbox(directory)
    if saved is None:
        # Never reconstruct a seed or reset sequence after an untracked write.
        raise TeamFollowRefused("managed team outbox is unavailable")
    outbox = PublicationOutbox.model_validate_json(saved.content)
    if canonical(outbox.model_dump(mode="json")) != saved.content:
        # Never use a normalized spelling to hide an ambiguous durable record.
        raise TeamFollowRefused("team follow outbox is not canonical")
    previous_id, previous = _tip(outbox, baseline, key)
    before = FollowImage(
        team=current.model_dump(mode="json"),
        dependencies=dict(evidence.dependencies),
        policy_commitment=evidence.policy_commitment,
    )
    if (
        not _row_matches(directory, current, previous_metadata)
        or before.digest() != previous.digest()
    ):
        raise TeamFollowRefused("team follow predecessor does not match the saved row")
    # Authenticate the image a fresh registry will read, not just what the
    # writer encoded. In particular, the decoder strips a leading BOM and the
    # path reader normalizes CR/CRLF, so neither spelling round-trips portably.
    hydrated = _read_row_snapshot(staging, candidate.id)
    hydrated_image = hydrated.model_dump(mode="json") if hydrated is not None else None
    if hydrated_image is None or hydrated_image != candidate.model_dump(mode="json"):
        raise TeamFollowRefused("staged team row does not round-trip through the registry reader")
    after = FollowImage(
        team=hydrated_image,
        dependencies={
            role: revision
            for role, revision in before.dependencies.items()
            if role == candidate.manager or any(member.role == role for member in candidate.members)
        },
        policy_commitment=before.policy_commitment,
    )
    _allow_edit(before, after)
    if before.digest() == after.digest():
        # The ordinary registry can swap even a no-op row; carry the outbox
        # unchanged so a no-op never advances or erases its chain.
        return saved
    publication = Publication(
        scope=scope,
        sequence=len(outbox.publications) + 1,
        predecessor_id=previous_id,
        before_commitment=before.digest(),
        after_commitment=after.digest(),
    )
    signature = b64u(identity.sign(publication.signing_bytes()))
    _verify(key, signature, publication.signing_bytes())
    updated = PublicationOutbox(
        baseline_id=outbox.baseline_id,
        publications=[
            *outbox.publications,
            SignedPublication(publication=publication, signature=signature, after=after),
        ],
    )
    return StagedOutbox(canonical(updated.model_dump(mode="json")))
