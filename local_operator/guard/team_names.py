"""Team-name plumbing for Guard decisions -- DISABLED BY CONSTRUCTION (C4 step 3a).

WHY THIS MODULE EXISTS BUT CANNOT SEND A NAME.
The approved team-attribution amendment ships the local queue, signer and
dispatch machinery (step 3a) strictly BEFORE any consent UI or activation
(step 3b). Nothing in step 3a may look up, store, sign or send a team name on a
decision, and nothing may widen an existing consent, grant, digest or scope
intersection. This module is the single choke point every name-bearing path
must pass:

* :func:`names_enabled` is a hard-coded ``False``. It reads NO environment
  variable, config file, consent row or server answer, so there is no switch a
  member, an org or a server can flip to turn names on. Step 3b replaces the
  constant with a real, separately reviewed authority check; it is not a
  setting.
* Every sidecar write, sidecar read, proof and signer projection calls it
  first and answers "no name" when it is ``False``.
* The one way a test can exercise the enabled branch is monkeypatching the
  private ``_ENABLED`` below. A source-scan test pins that no shipped module
  assigns or references it, so the seam is unreachable from any shipped path.

The grammar is the producer half of the shared producer/server vectors: the
server (agent-server ``ValidAttributionTeamName``) strips any candidate outside
it, and the producer must never emit one so a stripped name can never cost a
decision.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Final

from . import decisions as _dec

# Never assigned by shipped code (pinned by a source-scan test). Not a setting.
_ENABLED: bool = False


def names_enabled() -> bool:
    """Whether this build may look up, store, sign or send a team name. Always ``False`` in 3a."""

    return _ENABLED is True


#: Server wire contract (agent-server ``teamGrantHandleRE``): the per-install
#: grant handle a named decision must carry beside its name. 3a only validates
#: and stores one; obtaining it from the server is step 3b.
_GRANT_HANDLE_RE: Final = re.compile(r"[a-z0-9]{1,16}\.[0-9a-f]{32}")
_MAX_NAME_LEN: Final = 64
# A sk-/ghp_-style prefix or a bare "bearer" word is credential-shaped even when
# the opaque-run heuristics of the shared grammar would let it through.
_TOKEN_PREFIX_RE: Final = re.compile(r"^(?:sk|pk|ghp|gho|xox[a-z]|eyJ|AKIA)[-_A-Za-z0-9]{8,}", re.I)


def normalize_team_name(raw: object) -> str | None:
    """Collapse internal whitespace the way ``sanitize_decision_metadata`` does, or ``None``."""

    if not isinstance(raw, str):
        return None
    return " ".join(raw.split())


def valid_team_name(raw: object) -> bool:
    """v1 grammar: safe printable ASCII, 1-64 chars, no slash/colon/bearer/token/opaque run.

    The shared check is ``ingest``'s ``team_label`` grammar, the producer twin of
    the server's ``ValidTeamLabel`` (``ValidAttributionTeamName`` adds only "not
    blank"), so a name valid here is one the server will not strip, and the
    opaque-run heuristics are exactly the server's rather than a second guess.
    """

    if not isinstance(raw, str) or not raw.strip() or len(raw) > _MAX_NAME_LEN:
        return False
    if not raw.isascii() or not all(32 <= ord(ch) < 127 for ch in raw):
        return False
    if any(word.lower() == "bearer" or _TOKEN_PREFIX_RE.match(word) for word in raw.split()):
        return False
    from . import ingest  # lazy: ingest imports this module

    return ingest.valid_team_label(raw)


def valid_grant_handle(raw: object) -> bool:
    return isinstance(raw, str) and _GRANT_HANDLE_RE.fullmatch(raw) is not None


def qualifies_as_security_event(outcome: object, rule_class: object) -> bool:
    """A guardrail warned, blocked, or hit an error (``guard_error`` classifies an error).

    A normal allow/pass is not a security event, so it is never eligible to look
    a name up. ``warn`` is an ask, not an extra producer enum.
    """

    if outcome not in _dec.OUTCOMES or rule_class not in _dec.RULE_CLASSES:
        return False
    return outcome in (_dec.OUTCOME_BLOCK, _dec.OUTCOME_WARN) or (
        rule_class == _dec.RULE_CLASS_GUARD_ERROR
    )


@dataclass(frozen=True)
class NameProof:
    """A bound, eligible team name plus the grant handle it was captured under."""

    name: str
    grant_handle: str


def prove_bound_name(
    captured: object, bound_name: object, grant_handle: object
) -> NameProof | None:
    """At signing, keep a name ONLY if captured/active text provably equals the bound name.

    The queued body (and the buffer's active context) carries free text the
    member's selected team happened to be called when the decision fired. That
    text is not evidence of anything today: the team may since have been
    renamed, detached, moved to another org or re-selected. The sidecar's bound
    name -- itself re-verified against the live eligibility row by the caller --
    is the only authority, and the captured text must match it exactly.
    Anything else (names off, bad grammar, mismatch, no handle) is "no name".
    """

    if not names_enabled():
        return None
    captured_norm = normalize_team_name(captured)
    bound_norm = normalize_team_name(bound_name)
    if captured_norm is None or bound_norm is None or captured_norm != bound_norm:
        return None
    if not valid_team_name(bound_norm) or not valid_grant_handle(grant_handle):
        return None
    assert isinstance(grant_handle, str)  # narrowed by valid_grant_handle
    return NameProof(name=bound_norm, grant_handle=grant_handle)


def team_name_wire_fields(proof: NameProof | None) -> dict[str, Any]:
    """The two wire keys a named decision adds; empty when there is nothing provable."""

    if proof is None or not names_enabled():
        return {}
    return {"team_label": proof.name, "team_grant": proof.grant_handle}


__all__ = [
    "NameProof",
    "names_enabled",
    "normalize_team_name",
    "prove_bound_name",
    "qualifies_as_security_event",
    "team_name_wire_fields",
    "valid_grant_handle",
    "valid_team_name",
]
