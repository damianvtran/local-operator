"""Slice 1 records: device provenance, never an operator approval or dispatch grant."""

from __future__ import annotations

import hashlib
import json
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, JsonValue, StringConstraints

_BASELINE_DOMAIN = b"lop.mesh.team-follow.seed.v1\x00"
_GRANT_DOMAIN = b"lop.mesh.team-follow.bind-grant.v1\x00"
_PUBLICATION_DOMAIN = b"lop.mesh.team-follow.publication.v1\x00"

Token = Annotated[str, StringConstraints(min_length=1)]
Digest = Annotated[str, StringConstraints(pattern=r"^[a-f0-9]{64}$")]


def canonical(value: JsonValue) -> bytes:
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")


def commitment(value: JsonValue) -> str:
    return hashlib.sha256(canonical(value)).hexdigest()


class _Record(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)


class FollowScope(_Record):
    version: Literal[1] = 1
    network_id: Token
    trust_incarnation: Token
    team_id: Token
    head_device_id: Token
    head_public_key: Token
    head_key_epoch: Token


class FollowImage(_Record):
    # Full hydrated registry row, not the normalized portable definitions row.
    team: dict[str, JsonValue]
    # Commitments to the exact verified execution dependencies of each slot,
    # including the manager. Resolution and provenance are external inputs.
    dependencies: dict[Token, Digest]
    policy_commitment: Digest

    def digest(self) -> str:
        return commitment(self.model_dump(mode="json"))


class FollowBaseline(_Record):
    version: Literal[1] = 1
    scope: FollowScope
    seed_receipt: Digest
    image: FollowImage

    def signing_bytes(self) -> bytes:
        return _BASELINE_DOMAIN + canonical(self.model_dump(mode="json"))

    def predecessor_id(self) -> str:
        return hashlib.sha256(self.signing_bytes()).hexdigest()


class FollowGrant(_Record):
    """Schema only; construction/deserialization does not authorize a bind."""

    version: Literal[1] = 1
    scope: FollowScope
    baseline_id: Digest
    authorization_receipt: Digest
    requester_device_id: Token
    home_device_id: Token
    custody_epoch: Token
    session_id: Token
    binding_id: Token
    envelope_commitment: Digest

    def signing_bytes(self) -> bytes:
        return _GRANT_DOMAIN + canonical(self.model_dump(mode="json"))


class SignedFollowGrant(_Record):
    grant: FollowGrant
    signature: Token


class Publication(_Record):
    version: Literal[1] = 1
    scope: FollowScope
    operation: Literal["ordinary-edit"] = "ordinary-edit"
    sequence: Annotated[int, Field(ge=1)]
    predecessor_id: Digest
    before_commitment: Digest
    after_commitment: Digest

    def signing_bytes(self) -> bytes:
        return _PUBLICATION_DOMAIN + canonical(self.model_dump(mode="json"))

    def publication_id(self) -> str:
        return hashlib.sha256(self.signing_bytes()).hexdigest()


class SignedPublication(_Record):
    publication: Publication
    signature: Token
    after: FollowImage


class PublicationOutbox(_Record):
    version: Literal[1] = 1
    baseline_id: Digest
    publications: list[SignedPublication]
