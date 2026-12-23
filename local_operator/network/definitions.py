"""Agent and team DEFINITIONS over the mesh: what makes a name resolvable on a peer.

WHY THIS EXISTS
===============

R8 lets one device create a session on another (``net_session_create``), and the
create could name a working directory, a model, a title and a first prompt —
nothing about WHO the session is. So a session started on a peer could not name
an agent profile or a team, and even if the frame had carried the name there was
nothing on that device to resolve it against: agent rows live in
``<config>/agents/<id>/`` and team rows in ``<config>/teams/<id>/``, and neither
has ever crossed the wire. The user-visible consequence is the one the operator
reported: agent and team context is dropped the moment work is placed on a peer.

There are two halves to closing that, and they are separate on purpose:

1. **The create frame carries the identity** (``relay._op_session_create``): the
   agent/profile name, an optional team name, and the reasoning effort. That half
   is worth nothing alone, which is why the peer REFUSES BY NAME when the name
   does not resolve instead of falling back to the default agent — a silent
   fallback runs the wrong thing under the right name, which is worse than a
   refusal because the user cannot see it.
2. **A versioned, non-credential payload carries the definitions**
   (this module). It is what makes a name resolve on a device that has never seen
   it — including a CLEAN install that was paired a minute ago and has no config,
   no agent rows and no team rows. That case is the point rather than a corner:
   the forward direction this design must not need a refactor for is a pod that
   boots a bare ``lop``, pairs, runs workloads and spins down
   (``docs/design/mesh-compute-pool.md``, R21), and a pod has nobody at its end to
   set definitions up by hand.

WHY A NEW OP RATHER THAN A RIDE ON ``net_sync``
==============================================

``net_sync`` is the mobility primitive for SESSION replicas (its own docstring
says so, and §7.2's copy set is a spec of what a session directory may hold).
Definitions are install-wide configuration, not session content: they have no
owner device, no transcript and no replica directory. Reusing the session op
would put configuration rows inside a payload whose every reader assumes
"session", and the copy-set completeness guard would then have to reason about
agent rows. So this is ``net_definitions``, one op with two phases, registered
through the slice mechanism ``relay.SLICE_MODULES`` already has.

WHAT TRAVELS, AND WHAT DELIBERATELY DOES NOT
============================================

A bundle is ``{"kind": "lop.mesh.definitions.v1", "version": 1, ...}`` carrying
rows for agents and teams. Agents carry an ALLOW-LIST of fields
(:data:`AGENT_DEFINITION_FIELDS`) plus ``system_prompt.md``; teams carry
``team.yml``'s metadata plus both brief files. Everything that is HISTORY or
MACHINE-LOCAL is excluded by construction rather than by a deny-list:
``last_message`` / ``last_message_datetime`` (a private chat log), conversation
and execution history (which live in files this module never reads),
``current_working_directory`` (a path on the source device — the same argument
``desktop_mesh.create_on_peer`` makes for not forwarding ``cwd``), sessions and
their transcripts, and every credential store. Definitions are configuration.

``security_prompt`` is excluded with a reason of its own. It is a prompt, not a
secret, but it is the field most likely to describe a particular fleet — the
hosts, tenants or accounts an agent's code is allowed to touch — and a mirrored
copy of it would then apply on a device that is not in that fleet. A mirror
therefore keeps the local default, which is the safe direction for a field whose
whole job is to narrow what executes.

THE CREDENTIAL ASSERTION, AND WHY IT IS STRUCTURAL
==================================================

The requirement is that this payload can never carry a credential, and the
honest form of that is not a promise in a docstring: the builder reads agent and
team files and NOTHING ELSE — it never opens a config value, an environment
variable or a secret store, so there is no channel for one to arrive down. On top
of that structural fact there is a check, because a user CAN paste a token into
a role's instructions (that has happened: the incident ``redaction_shapes``
opens with is a DSN captured from a remote host into a transcript). EVERY field
a row CARRIES is passed through the shape table
(``redaction_shapes.match_shape_names``), and a row that trips it is WITHHELD
from the bundle and reported by name — never sent, and never installed if an
older or hostile peer sends it. "Every field" is derived from the tuples that say
what a row carries (:func:`_row_texts`), so a field added to the payload is scanned
the moment it travels: the first version scanned the long prose only, and a DSN in
``tags`` and a ``ghp_…`` token in ``hosting`` both reached the receiver unchecked
(measured).
``tests/unit/network/test_definitions.py`` asserts both halves: that no value
from a session's credential store can appear in a built bundle, and that a row
carrying a credential-shaped value is withheld at the sender and refused at the
receiver.

THE CONFLICT POLICY
===================

Both devices may have a row by the same name, and the two may differ. The policy
is **the author owns the row, and a mirror follows its origin**:

* Every row this device installs from elsewhere is recorded in a provenance
  index (``<config>/network/definitions.json``) with the ORIGIN device, the row's
  id and the digest of what was installed.
* **Authored wins.** A row this device authored (no index entry) is NEVER
  overwritten. That is a conflict, and it is REPORTED by name to the sender, which
  refuses the create rather than running a definition the user did not choose.
* **A mirror that changed here is kept as a backup, then follows its origin
  again** — when the sender is this node's operator device
  (``mirror_authority.accepts_from``, the rule the tier and routing rows use) and
  is the origin recorded for the row. WHY IT IS NOT "THE EDIT WINS": a mirror is a
  copy, and its author edits it at home. Treating any difference as work to protect
  froze the row, silently, for every later update; and the usual cause was not a
  person at all but this device's hub subscription writing the same row. The
  version replaced is saved in the account-save backup format first, so
  ``team``/``agent`` ``op=revert`` puts it back; if it cannot be saved, nothing is
  overwritten and the conflict stands. A revert here lasts until the next sync; a
  lasting change is made on the origin. From any other sender a changed mirror is
  still a conflict.
* **One automatic writer per row.** While the origin is an active member of a
  network this device is in, the hub subscription runner leaves the mirrored row
  alone (:func:`rows_kept_by_an_active_origin`): the origin takes hub updates and
  the mirror carries them on. "Active member" is about membership, not
  reachability, so with the origin OFFLINE the node keeps the mirrored text and a
  hub update waits for the origin to come back and send it. Taking it here instead
  would only put a text on the node that the origin replaces on its return. So a hub
  item the origin itself does not take is not updated here automatically either; a
  pull somebody asks for on this device still works, until the origin's next change.
* **A stale record heals.** When the text here already equals the one the operator's
  device sends, only the record is corrected. From any other sender, or for a row made
  again here, equal text changes nothing: correcting the record would call this
  device's text the sender's, and the sender's next update would replace it unkept.
* **A mirror follows its own origin only.** A row installed from device A is
  updated by A and by nobody else; a row from device B for the same name is a
  conflict, because adopting it would silently transfer authorship of a name the
  user knows.
* **A row keeps its own id.** A mirror is installed under the origin's id only while
  no row here holds that id, in any letter case (the id is a directory name, and the
  usual macOS and Windows filesystems ignore case). Otherwise it gets a fresh id
  here, and the record remembers what the row then looks like on disk (``held``), so
  the different id is not mistaken for an edit. ``held`` is written only when every
  field a person writes landed exactly as sent.
* **A rename on the origin arrives as a new name.** The copy under the old name stays
  here, for agents and teams alike, because removing it would be a deletion (see
  below). It is no longer updated and can be deleted here.
* **Idempotent.** An incoming row whose digest equals the recorded digest takes
  the ``unchanged`` path and touches no file, so the same bundle applied twice is
  a no-op and the cadence cannot churn the disk.
* **Deletions are not propagated** in v1, and that is a decision rather than a
  gap: a delete is indistinguishable from "the sender's config root moved", and
  mirroring a delete would delete configuration on the strength of an absence.
  Stated here so the next reader does not read it as an oversight.

Last-writer-wins is deliberately NOT the policy. It converges, and it is exactly
wrong for a name: two devices editing ``reviewer`` would each silently clobber the
other, and the loser would have no way to see it happened. Only an operator's own
device replaces a changed copy, only one it sent itself, and never the reverse: a
node's copy is not installed on the device it came from, and is not offered to it.

THE OPERATOR CLAIM THAT ALLOWS A REPLACEMENT IS NOT SIGNED (``mirror_authority``
says why a signature per push is not workable). It is a key id every node under
that operator already knows, so it says which operator is meant and proves nothing.
What it can lead to is limited by everything around it: the bundle arrives on an
authenticated link and ``origin`` is THAT link's device, never a field of the bundle;
it must be the same device the row was mirrored from, so only the recorded origin
updates a row, and a row made here has no origin and is never replaced or renamed by
an incoming one; ``net_definitions`` already needs the ``admin`` capability; and a
version that changed here is kept before it is replaced. A device that cannot check
whether it holds the operator's key accepts no claim at all until it can.

WHAT A SENDER CHOOSES, AND WHAT THIS MODULE WILL NOT BELIEVE
============================================================

A bundle is written by ANOTHER DEVICE, so every field in it is untrusted input —
and the fields that matter are the ones that become a PATH or an IDENTITY rather
than text:

* **A row id is a directory name.** ``AgentRegistry.save_agent`` does
  ``agents_dir / id`` with ``mkdir(parents=True)``, and a mirror is deliberately
  installed under the ORIGIN's id so both devices agree on it. A sender-chosen
  ``"../../../../escaped-agent"`` therefore wrote a complete agent directory
  outside the config root (reproduced over a real link, with a sender-controlled
  ``system_prompt.md``, and the ack said it had installed an agent). The id is
  validated as exactly one safe path segment — at the model, so every construction
  site is covered, and again at this boundary — by ``agents.validate_agent_id``,
  the same rule ``teams.validate_team_id`` has always applied to team ids.
* **A name is matched exactly, and near-duplicates may coexist.** ``reviewer`` and
  ``Reviewer`` install side by side, because that is what the authoring device does:
  the product's own ``--agent`` resolves by exact name and nothing dedupes, so a
  case-folding rule here would be this module inventing a second name identity and
  refusing to install a legitimately different name. The consequence is reviewable
  (a list showing both spellings), which is what the local product already shows.
* **A create is pinned to the revision that was ASKED FOR**, not to whatever a push
  happened to reconcile (:func:`create_pins`), and a push that came back carrying
  rows the peer would not take ABORTS the create (:func:`create_refusal`) instead of
  leaving the peer free to resolve its own same-named row.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import shlex
import threading
import time
import unicodedata
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Iterable, Mapping

from local_operator.atomic_files import is_link
from local_operator.definition_transaction import (
    definition_lock as definition_writer_lock,
)
from local_operator.network import mirror_authority, routing_sync

if TYPE_CHECKING:  # pragma: no cover - typing only
    from local_operator.network.relay import RelayServer

logger = logging.getLogger(__name__)

#: The bundle's own name and version. ``kind`` is checked on arrival so a payload
#: from a future or foreign producer is refused by name rather than partially
#: applied: an unrecognised bundle is not a bundle this build can be sure it
#: understands, and half-applying one is how a device ends up with a roster that
#: resolves on one machine and not the other.
BUNDLE_KIND = "lop.mesh.definitions.v1"
BUNDLE_VERSION = 1

#: The provenance index, inside the network directory. It is what makes the
#: conflict policy decidable: without a record of what this device mirrored, "this
#: row was authored here" and "this row is a copy nobody edited" are the same
#: bytes on disk.
INDEX_NAME = "definitions.json"

#: The agent fields a bundle carries. An ALLOW-LIST, so a field added to
#: ``AgentData`` later is excluded by default and has to be argued for here —
#: the reverse (a deny-list) leaks every future field to every peer. What is
#: absent and why is in the module docstring; ``security_prompt`` in particular.
AGENT_DEFINITION_FIELDS: tuple[str, ...] = (
    "name",
    "description",
    "tags",
    "categories",
    "hosting",
    "model",
    "temperature",
    "top_p",
    "top_k",
    "max_tokens",
    "stop",
    "frequency_penalty",
    "presence_penalty",
    "seed",
)

#: Every field a row CARRIES, which is also what the credential-shape check runs
#: over (:func:`_row_texts`). DERIVED FROM THE BUILDER'S OWN TUPLE so "what is
#: scanned" cannot drift from "what is carried": adding a field to
#: :data:`AGENT_DEFINITION_FIELDS` makes it scanned in the same commit, where a
#: hand-written list of prose fields silently excluded ``hosting``/``model``/
#: ``name``/``tags`` (all measured carrying a credential shape to a peer).
AGENT_CARRIED_FIELDS: tuple[str, ...] = (
    *AGENT_DEFINITION_FIELDS,
    "origin_id",
    "created_date",
    "system_prompt",
)
TEAM_CARRIED_FIELDS: tuple[str, ...] = (
    "id",
    "name",
    "created_date",
    "description",
    "manager",
    "members",
    "instructions",
    "project",
)

#: THE OPERATOR'S CUSTOM INSTRUCTIONS (``<config>/system_prompt.md``) as one
#: singleton row. WHY IT TRAVELS: that file is where the operator's standing rules
#: live — the review gate, the release rules, who may be added as a reviewer — and
#: the prompt builder reads it PER DEVICE (``prompts_api`` tags it
#: ``<user_instructions>``). A session started on, or moved to, a mesh node ran
#: without any of it, so a team brief that says "the operator's standing rules bind
#: every member" pointed at rules the node had never seen. It is configuration of
#: exactly the kind this module already carries, so it rides the same bundle, the
#: same credential scan (:func:`_row_texts`) and the same author-owns-the-row
#: policy — with ONE difference stated where it is applied: a conflict on this row
#: never fails a push or a create (see :func:`_apply_operator_instructions_locked`).
#: No ``created_date`` and no id: the row is the file's text and nothing else, so
#: two devices holding the same bytes agree on its digest.
OPERATOR_INSTRUCTIONS_KIND = "operator_instructions"
OPERATOR_INSTRUCTIONS_CARRIED_FIELDS: tuple[str, ...] = ("name", "text")
#: The provenance index keys for the singleton: the mirror record (origin + the
#: digest that was installed — the same record an agent or team row gets), and
#: the LAST conflict this device refused, kept so ``lop network definitions state``
#: on the node can say "the head's copy was not installed, and why" without a peer
#: being up, and so the sender stops re-sending 64k a tick to a device that already
#: said no to that exact revision.
OPERATOR_INSTRUCTIONS_INDEX_KEY = "operator_instructions"
OPERATOR_INSTRUCTIONS_CONFLICT_KEY = "operator_instructions_conflict"

#: THE OPERATOR'S SUBAGENT MODEL TIERS (``values.subagents.models`` plus
#: ``values.subagents.model_choice``) as one singleton row. WHY IT TRAVELS: a role
#: or team slot pinned to ``effort: hi`` resolves that tier against the config of
#: the device the session RUNS on (``harness.subagent.resolve_member_model``), so a
#: session on a mesh node whose config had no ``subagents.models`` refused every
#: pinned launch — measured on lop-remote-node-2 as "effort tier 'hi' is
#: unavailable: no model configured at subagents.models.hi", which left designer
#: and ux-reviewer unlaunchable there. The roles travel in this bundle already; the
#: tier map they point at did not.
#:
#: WHAT TRAVELS IS THE TIER MAP AND NOTHING ELSE: tier name -> ``provider/model``
#: selector (or the ``{model, effort}`` mapping #2428 allows), and the
#: ``model_choice`` switch. Never a credential, never any other config key — the
#: row is BUILT from those two leaves (:func:`_subagent_tiers_row`), so a sibling
#: key cannot ride along, and the credential scan runs over it like every row.
#: Same author-owns-the-row policy as the operator instructions, and the same
#: exception: a conflict is recorded, never a failed push or create.
SUBAGENT_TIERS_KIND = "subagent_tiers"
SUBAGENT_TIERS_CARRIED_FIELDS: tuple[str, ...] = ("name", "models", "model_choice")
SUBAGENT_TIERS_INDEX_KEY = "subagent_tiers"
SUBAGENT_TIERS_CONFLICT_KEY = "subagent_tiers_conflict"
#: Receipt bounds. A real map is three ``provider/model`` ids (~150 bytes); 4 KiB
#: is generous headroom and still makes a hostile or corrupt row cheap to refuse.
#: 256 characters per selector is past every model id in the catalogue.
MAX_SUBAGENT_TIERS_BYTES = 4096
MAX_TIER_SELECTOR_CHARS = 256

#: The bundle key carrying the sender's operator claim for the agent and team rows:
#: the anchor ``key_id`` it signs for, exactly what the tier and routing rows carry
#: beside their own payloads. ONE claim per bundle, not one per row, so no row's
#: digest moves. Sent only to a peer that would believe it (``may_send_to``), so an
#: older receiver is sent the same bytes as before and an older sender's bundle
#: simply has none, which reads as "not this node's operator device".
AUTHORITY_KEY = "authority"

#: Provenance-index key on the SENDER: the rows each peer last refused, so a stuck
#: definition is said once here instead of on every retry (:func:`note_refusals`).
PEER_REFUSALS_KEY = "refused_by_peers"

#: Why a peer kept its own row. Machine words beside each conflict's ``reason``, so
#: the sender can say the same fact in its own voice with a remedy that exists
#: (:func:`row_conflict_notice`). An older receiver sends none.
CONFLICT_OWN = "own"
CONFLICT_OTHER_ORIGIN = "other_origin"
CONFLICT_EDITED = "edited"
CONFLICT_BACKUP_FAILED = "backup_failed"
#: The two REFUSED cases (nothing of the peer's own is in the way) with a stable word.
#: A failed write needs one most: the exception names a new temporary file every time,
#: so comparing its text made each retry look like a different refusal.
REFUSED_WRITE_FAILED = "write_failed"
REFUSED_SHAPE = "looks_like_a_secret"

#: The codes this build has words for. Any other is kept as "no code", so a peer's
#: choice of word is never a new refusal by itself.
KNOWN_CODES = frozenset(
    {
        CONFLICT_OWN,
        CONFLICT_OTHER_ORIGIN,
        CONFLICT_EDITED,
        CONFLICT_BACKUP_FAILED,
        REFUSED_WRITE_FAILED,
        REFUSED_SHAPE,
    }
)

#: Bounds on what a peer's answer may put into this device's record, log and inbox.
#: Only names that were offered are kept at all; these cap the rest.
MAX_ANSWERED_ROWS = 100
MAX_PEER_TEXT_CHARS = 300

#: When each peer last caused a NEW Notifications item here, and how long the next one
#: waits. Rows that get stuck meanwhile are recorded at once and told after it; an item
#: already there may still be updated.
REFUSALS_TOLD_KEY = "refusals_told_at"
NEW_ITEM_INTERVAL_S = 3600.0

#: Bounds, all of them the ones the product already applies locally where one
#: exists: a definition rides in front of a session's prompt on every turn, so an
#: unbounded body is an unbounded per-turn bill, and an unbounded ROW COUNT is an
#: unbounded payload. The brief caps are imported from the modules that own them
#: so a mirror can never store a body the local editor would refuse to write.
MAX_BUNDLE_BYTES = 2 * 1024 * 1024
MAX_DEFINITION_ROWS = 500

#: Owner-side deadline for ``net_definitions``. A bundle write is disk work over
#: up to :data:`MAX_DEFINITION_ROWS` rows, so the op runs OFF the link's reader
#: (``register_ops``'s ``slow``) with a budget that outlasts a slow disk — the
#: same reasoning ``net_sync`` gives for its own deadline.
DEFINITIONS_OP_DEADLINE_S = 60.0

#: How long one push may take from the requester's side. The create path waits on
#: it before sending its create frame, so it is bounded well under the create's
#: own 120 s budget: a definition push that hangs must not be what makes a create
#: look unreachable.
PUSH_TIMEOUT_S = 30.0


# ---------------------------------------------------------------------------
# Paths and the provenance index
# ---------------------------------------------------------------------------


def index_path(root: Path) -> Path:
    from local_operator.network import sync as sync_mod

    return sync_mod.network_dir(root) / INDEX_NAME


#: One lock per config root, held for the WHOLE of an ``apply_bundle``: the
#: provenance index is a read-modify-write (read it, decide per row, write it back)
#: and ``net_definitions`` is served off the link's reader on a multi-worker pool,
#: so two peers' bundles interleave two of those spans. Measured before this lock:
#: twenty rounds of two concurrent applies landed BOTH rows on disk while the index
#: recorded ONE — and from then on the losing row's true origin can never update it
#: again (the rule reads "that row was authored here"), a permanent silent state
#: with no verb anywhere that clears an entry. An ``RLock`` because the row writes
#: inside the span take it again.
#:
#: Keyed on the root as this process spells it, the same choice
#: ``store._write_lock`` makes and for the same reason: every caller here builds its
#: path from one relay's own root, so a ``realpath`` would only spend a syscall.
#: The lock is RE-ENTRANT and the re-entrancy is used, not decorative:
#: ``apply_bundle`` holds it for the whole apply and the row helpers
#: (``_apply_agent``/``_apply_team``) take it again, so "every write to this root's
#: definitions holds the lock" is enforced where the write happens rather than
#: remembered at one entry point. A plain ``Lock`` would deadlock that composition.
_DEFINITION_LOCKS: dict[str, threading.RLock] = {}
_DEFINITION_LOCKS_GUARD = threading.Lock()


def definition_lock(root: Path) -> threading.RLock:
    """The one lock every write to this root's definitions takes.

    Re-entrant, and never dropped while an entry is held: unlike the store's outbox
    (one file per frame, so its registry has to shrink), the keys here are CONFIG
    ROOTS — a handful per process — and dropping an entry would hand a waiting
    thread a second lock for the same root.
    """
    key = os.fspath(root)
    with _DEFINITION_LOCKS_GUARD:
        lock = _DEFINITION_LOCKS.get(key)
        if lock is None:
            lock = threading.RLock()
            _DEFINITION_LOCKS[key] = lock
    return lock


def read_index(root: Path) -> dict[str, Any]:
    """The provenance index, or an empty one when absent or unusable.

    Tolerant by contract, like every other sidecar reader in this package: an
    unreadable index costs a mirror the ability to be updated (the next row for
    that name is reported as a conflict), and it must never cost a device its
    ability to serve a peer at all.
    """
    try:
        payload = json.loads(index_path(root).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {"version": BUNDLE_VERSION, "agents": {}, "teams": {}}
    if not isinstance(payload, dict):
        return {"version": BUNDLE_VERSION, "agents": {}, "teams": {}}
    for key in ("agents", "teams"):
        if not isinstance(payload.get(key), dict):
            payload[key] = {}
    return payload


def write_index(root: Path, payload: Mapping[str, Any]) -> None:
    """Publish the index atomically at 0600.

    Its own writer rather than ``store``'s private one: this file is not a
    network record, and reaching an underscore helper in a sibling module is a
    dependency nobody declared. The staging discipline is the package's own —
    unique temp beside the target, then ``os.replace`` — because a reader must
    never see a half-written index (a truncated one reads as "nothing was ever
    mirrored", which turns every mirror into a conflict).
    """
    target = index_path(root)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(f".{target.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    try:
        with temporary.open("w", encoding="utf-8") as handle:
            json.dump(dict(payload), handle, ensure_ascii=False, sort_keys=True)
            handle.flush()
            os.fsync(handle.fileno())
        os.chmod(temporary, 0o600)
        os.replace(temporary, target)
    finally:
        if temporary.exists():
            temporary.unlink(missing_ok=True)


def _index_rows(index: Mapping[str, Any], kind: str) -> dict[str, Any]:
    rows = index.get(kind if kind == "agents" else "teams")
    return rows if isinstance(rows, dict) else {}


# ---------------------------------------------------------------------------
# Digests
# ---------------------------------------------------------------------------


def canonical(payload: Any) -> str:
    """One deterministic spelling of a payload, for hashing and for the wire.

    ``sort_keys`` and tight separators, so two devices that built the same row
    agree on its digest whatever order their dicts happened to be in. A digest
    that depended on insertion order would make every row look edited locally on
    one of the two devices, which is the conflict path — i.e. the whole feature
    would quietly become "always a conflict".
    """
    return json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def digest_of(row: Mapping[str, Any]) -> str:
    return hashlib.sha256(canonical(row).encode("utf-8")).hexdigest()


def _iso(value: Any) -> str:
    if isinstance(value, datetime):
        return value.astimezone(timezone.utc).isoformat()
    return str(value or "")


def _parse_iso(value: Any) -> datetime:
    """A row's creation date, or now.

    Never raises: a date this build cannot read is not a reason to refuse a
    definition, and ``created_date`` is record bookkeeping rather than behaviour.
    """
    try:
        parsed = datetime.fromisoformat(str(value))
    except (TypeError, ValueError):
        return datetime.now(timezone.utc)
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)


# ---------------------------------------------------------------------------
# The credential guard
# ---------------------------------------------------------------------------


def credential_shape(text: Any) -> str:
    """The credential shape ``text`` is spelled like, or ``""``.

    Through the harness's ONE shape table (``redaction_shapes``), never a second
    pattern of this module's own: the table is what every export, tool result and
    transcript is scanned with, so a definition guarded by a different copy of it
    would eventually disagree with the rest of the product about what a credential
    looks like.
    """
    value = str(text or "")
    if not value.strip():
        return ""
    try:
        from local_operator.redaction_shapes import match_shape_names
    except Exception:  # noqa: BLE001 — an unimportable guard must not block a sync
        logger.debug("definitions: credential shape table unavailable", exc_info=True)
        return ""
    labels = match_shape_names(value)
    return labels[0] if labels else ""


def _bounded_text(value: Any, limit: int) -> str:
    return str(value or "")[:limit]


# ---------------------------------------------------------------------------
# Building the bundle
# ---------------------------------------------------------------------------


def _agent_row_from_agent(agent: Any, system_prompt: str) -> dict[str, Any]:
    """One agent's DEFINITION: the allow-listed fields plus its instructions."""
    fields = {name: getattr(agent, name, None) for name in AGENT_DEFINITION_FIELDS}
    fields["name"] = str(fields.get("name") or "")
    return {
        "kind": "agent",
        "name": fields["name"],
        "origin_id": str(getattr(agent, "id", "") or ""),
        "created_date": _iso(getattr(agent, "created_date", "")),
        "fields": fields,
        "system_prompt": system_prompt,
    }


def _agent_row_from_bundle(payload: Mapping[str, Any]) -> dict[str, Any]:
    """The row a bundle will actually install/report, normalised.

    Rebuilt through this function on BOTH sides, so the digest the sender
    recorded and the digest the receiver computes are over the same shape even
    when one of them added or dropped an optional key. Without the single
    rebuild, the two ends disagree about the digest of an unchanged row and every
    push is a conflict.
    """
    fields_in = payload.get("fields")
    fields_in = fields_in if isinstance(fields_in, Mapping) else {}
    fields: dict[str, Any] = {}
    for name in AGENT_DEFINITION_FIELDS:
        value = fields_in.get(name)
        if name == "name":
            value = str(payload.get("name") or value or "")
        elif name == "description":
            value = str(value or "")
        elif name in ("tags", "categories"):
            value = [str(item) for item in (value or [])] if isinstance(value, list) else []
        fields[name] = value
    return {
        "kind": "agent",
        "name": str(fields["name"]),
        "origin_id": str(payload.get("origin_id") or ""),
        "created_date": _iso(payload.get("created_date") or ""),
        "fields": fields,
        "system_prompt": _bounded_text(payload.get("system_prompt"), _max_instructions()),
    }


def _max_instructions() -> int:
    from local_operator.agent_profiles import MAX_INSTRUCTIONS_CHARS

    return int(MAX_INSTRUCTIONS_CHARS)


def _max_team_instructions() -> int:
    from local_operator.teams import MAX_TEAM_INSTRUCTIONS_CHARS

    return int(MAX_TEAM_INSTRUCTIONS_CHARS)


def _team_row_from_team(team: Any) -> dict[str, Any]:
    members = [
        {
            "role": str(getattr(member, "role", "")),
            "count": int(getattr(member, "count", 1) or 1),
            "kind": str(getattr(member, "kind", "agent") or "agent"),
        }
        for member in (getattr(team, "members", None) or [])
    ]
    return {
        "kind": "team",
        "id": str(getattr(team, "id", "") or ""),
        "name": str(getattr(team, "name", "") or ""),
        "created_date": _iso(getattr(team, "created_date", "")),
        "description": str(getattr(team, "description", "") or ""),
        "manager": str(getattr(team, "manager", "") or "manager"),
        "members": members,
        "instructions": _bounded_text(getattr(team, "instructions", ""), _max_team_instructions()),
        "project": _bounded_text(getattr(team, "project", ""), _max_team_instructions()),
    }


def _team_row_from_bundle(payload: Mapping[str, Any]) -> dict[str, Any]:
    members_in = payload.get("members")
    members: list[dict[str, Any]] = []
    if isinstance(members_in, list):
        for raw in members_in[:64]:
            if not isinstance(raw, Mapping):
                continue
            members.append(
                {
                    "role": str(raw.get("role") or ""),
                    "count": int(raw.get("count") or 1),
                    "kind": "team" if str(raw.get("kind") or "agent") == "team" else "agent",
                }
            )
    limit = _max_team_instructions()
    return {
        "kind": "team",
        "id": str(payload.get("id") or ""),
        "name": str(payload.get("name") or ""),
        "created_date": _iso(payload.get("created_date") or ""),
        "description": str(payload.get("description") or ""),
        "manager": str(payload.get("manager") or "manager"),
        "members": members,
        "instructions": _bounded_text(payload.get("instructions"), limit),
        "project": _bounded_text(payload.get("project"), limit),
    }


def _flatten_text(value: Any) -> list[str]:
    """Every string inside ``value``, whatever its nesting.

    A LIST IS FLATTENED RATHER THAN SKIPPED because the carried fields include three
    of them (``tags``, ``categories``, a team's ``members``) and a token pasted into
    a tag is the same credential as one pasted into a description.
    """
    if isinstance(value, Mapping):
        out: list[str] = []
        for item in value.values():
            out.extend(_flatten_text(item))
        return out
    if isinstance(value, (list, tuple, set)):
        out = []
        for item in value:
            out.extend(_flatten_text(item))
        return out
    if value is None:
        return []
    return [str(value)]


def _row_texts(row: Mapping[str, Any]) -> list[str]:
    """Everything this row carries, as strings: the credential scan's whole input.

    Reads the CARRIED fields, so a row cannot travel with a field the check never
    looked at. An agent's definition fields live under ``fields`` (the row's own
    shape: ``name``/``system_prompt``/``origin_id`` sit beside it), a team's sit at
    the top level — see :func:`_agent_row_from_bundle`/:func:`_team_row_from_bundle`.
    """
    out: list[str] = []
    if str(row.get("kind") or "") == SUBAGENT_TIERS_KIND:
        for name in SUBAGENT_TIERS_CARRIED_FIELDS:
            out.extend(_flatten_text(row.get(name)))
        return out
    if str(row.get("kind") or "") == OPERATOR_INSTRUCTIONS_KIND:
        for name in OPERATOR_INSTRUCTIONS_CARRIED_FIELDS:
            out.extend(_flatten_text(row.get(name)))
        return out
    if str(row.get("kind") or "") == "team":
        for name in TEAM_CARRIED_FIELDS:
            out.extend(_flatten_text(row.get(name)))
        return out
    for name in ("origin_id", "system_prompt", "created_date"):
        out.extend(_flatten_text(row.get(name)))
    fields = row.get("fields")
    if isinstance(fields, Mapping):
        for name in AGENT_CARRIED_FIELDS:
            if name in ("origin_id", "system_prompt", "created_date"):
                continue
            out.extend(_flatten_text(fields.get(name)))
    return out


def _withheld(row: Mapping[str, Any]) -> str:
    """The shape label that keeps this row off the wire, or ``""``."""
    for text in _row_texts(row):
        label = credential_shape(text)
        if label:
            return label
    return ""


def authored_locally(root: Path, *, kind: str, name: str, row: Mapping[str, Any]) -> bool:
    """Is this row the OPERATOR's, rather than a mirror of somebody else's?

    The question the conflict policy turns on. Two ways to be authored here:
    nothing was ever mirrored under this name, or what was mirrored no longer
    matches what is on disk (the operator edited it — it is theirs now).
    """
    index = read_index(root)
    recorded = _index_rows(index, kind).get(name)
    if not isinstance(recorded, Mapping):
        return True
    return str(recorded.get("digest") or "") != digest_of(row)


def local_rows(
    root: Path, *, kinds: Iterable[str] = ("agents", "teams")
) -> dict[str, list[dict[str, Any]]]:
    """This device's own definitions, as bundle rows, by index key.

    Returns ``{"agents": [...], "teams": [...]}`` where each row is canonical
    (:func:`_agent_row_from_bundle`/:func:`_team_row_from_bundle`), so a row built
    here and the same row read back from a peer hash identically.
    """
    wanted = set(kinds)
    out: dict[str, list[dict[str, Any]]] = {"agents": [], "teams": []}
    if "agents" in wanted:
        out["agents"] = [r for r in _read_agents(root)]
    if "teams" in wanted:
        out["teams"] = [r for r in _read_teams(root)]
    return out


def _read_agents(root: Path) -> list[dict[str, Any]]:
    from local_operator.agents import AgentRegistry

    registry = AgentRegistry(root)
    rows: list[dict[str, Any]] = []
    for agent in sorted(registry.list_agents(), key=lambda item: str(item.name).casefold()):
        try:
            prompt = registry.get_agent_system_prompt(str(agent.id)) or ""
        except Exception:  # noqa: BLE001 — one unreadable prompt is not all of them
            logger.debug("definitions: could not read the prompt for %s", agent.id, exc_info=True)
            prompt = ""
        raw = _agent_row_from_agent(agent, prompt)
        rows.append(_agent_row_from_bundle(raw))
    return rows


def _read_teams(root: Path) -> list[dict[str, Any]]:
    from local_operator.teams import TeamRegistry

    registry = TeamRegistry(root)
    rows: list[dict[str, Any]] = []
    # ``list_teams`` is metadata-only BY CONTRACT (briefs are deliberately not
    # hydrated), so each row is re-read through ``get_team`` — hashing a row whose
    # briefs read as "" would make every team look locally edited.
    for summary in sorted(registry.list_teams(), key=lambda item: str(item.name).casefold()):
        try:
            team = registry.get_team(str(summary.id))
        except Exception:  # noqa: BLE001 — a bad row must not hide the others
            logger.debug("definitions: could not read team %s", summary.id, exc_info=True)
            continue
        rows.append(_team_row_from_bundle(_team_row_from_team(team)))
    return rows


def _max_operator_instructions() -> int:
    # The loader's own budget (``aida.profile.MAX_FILE_CHARS``, 64k): text past it
    # is truncated at read time anyway, so a mirror never needs to hold more than the
    # authoring device would actually put in front of a session.
    from local_operator.aida.profile import MAX_FILE_CHARS

    return int(MAX_FILE_CHARS)


def _operator_instructions_path(root: Path) -> Path:
    # The ONE spelling of the file's location, shared with the session loader and
    # the Settings endpoint, so the mirror lands where the node's prompt reads it.
    from local_operator.aida.profile import instruction_file

    return instruction_file(root)


def _operator_instructions_row(text: Any) -> dict[str, Any]:
    """The singleton row for ``text``, normalised the same way on both ends.

    THE ``aida:profile`` SECTION NEVER TRAVELS (review round 1, R1-1): it is the
    identity of whoever signed in on the sending device (``lop login`` writes it),
    so it is device- and account-specific. Stripping it HERE — the one normaliser
    both the sender's bundle and the receiver's apply go through — means a head
    never ships it and a receiver never installs one, whichever build sent it.
    Bounded before the final ``rstrip`` so a truncated text re-reads to the same
    digest on the node (no re-send loop on an oversize file).
    """
    from local_operator.aida.profile import split_profile_section

    outside, _ = split_profile_section(str(text or ""))
    return {
        "kind": OPERATOR_INSTRUCTIONS_KIND,
        "name": OPERATOR_INSTRUCTIONS_KIND,
        "text": _bounded_text(outside, _max_operator_instructions()).rstrip(),
    }


def _operator_instructions_on_disk(root: Path) -> tuple[dict[str, Any] | None, str, bool]:
    """``(row or None, this device's profile section, unreadable)`` for the file.

    THREE DIFFERENT FACTS, kept apart (QA round 1, Q-1): a file that is absent or
    BLANK OUTSIDE ITS PROFILE SECTION has no instructions of the operator's to
    protect, so the row is ``None`` and a mirror may be installed; a file that
    could not be READ (permissions, bad encoding) may hold anything, so it is
    ``unreadable`` and never written over. Blank used to share ``None`` with
    unreadable, so a ``"\\n"`` left by clearing the Settings field was refused as
    "could not be read" and re-sent every tick. A directory at the path is not
    "unreadable" here: the write fails on it and is reported as refused.

    The profile section is returned so an install can put the node's OWN sign-in
    identity back (R1-1).
    """
    from local_operator.aida.profile import split_profile_section

    path = _operator_instructions_path(root)
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return None, "", False
    except (OSError, UnicodeDecodeError):
        try:
            unreadable = path.is_file() and path.stat().st_size > 0
        except OSError:
            unreadable = True
        return None, "", unreadable
    outside, section = split_profile_section(text)
    if not outside:
        return None, section, False
    return _operator_instructions_row(outside), section, False


def _read_operator_instructions(root: Path) -> dict[str, Any] | None:
    """This device's custom instructions as a row, or ``None`` when it has none.

    A FILE BLANK OUTSIDE ITS PROFILE SECTION IS "NONE": it puts nothing of the
    operator's rules in front of a session, so there is nothing for a mirror to
    overwrite and nothing worth sending. An unreadable file is also ``None`` here,
    but the receiver never takes that as permission to write (see
    :func:`_operator_instructions_on_disk`).
    """
    return _operator_instructions_on_disk(root)[0]


def operator_instructions_state(root: Path) -> dict[str, Any]:
    """What this device holds for the singleton, for the peer's state reply and the CLI.

    ``status`` is one of ``absent`` (no file, or one blank outside its profile
    section), ``unreadable`` (present but could not be read — never written over),
    ``authored`` (the operator's own \u2014 never mirrored here), ``mirror`` (installed
    from ``origin`` and untouched since) or ``edited`` (a mirror the operator
    changed, which makes it theirs). Status and digest judge only the text OUTSIDE
    the ``aida:profile`` section (R1-1): a sign-in on this device neither makes the
    file "authored" nor turns an untouched mirror into "edited". ``conflict`` is the
    last revision this device REFUSED, if any.
    """
    index = read_index(root)
    row, _, unreadable = _operator_instructions_on_disk(root)
    recorded = index.get(OPERATOR_INSTRUCTIONS_INDEX_KEY)
    recorded = recorded if isinstance(recorded, Mapping) else None
    conflict = index.get(OPERATOR_INSTRUCTIONS_CONFLICT_KEY)
    digest = digest_of(row) if row is not None else ""
    if unreadable:
        # Not "absent": the sender's re-send exemption is for absent files only, so
        # a node that cannot read its own file is not offered the same row per tick.
        status = "unreadable"
    elif row is None:
        status = "absent"
    elif recorded is None:
        status = "authored"
    elif str(recorded.get("digest") or "") == digest:
        status = "mirror"
    else:
        status = "edited"
    return {
        "digest": digest,
        "status": status,
        "origin": str(recorded.get("origin") or "") if recorded is not None else "",
        "conflict": dict(conflict) if isinstance(conflict, Mapping) else None,
    }


# ---------------------------------------------------------------------------
# The subagent model tiers singleton
# ---------------------------------------------------------------------------


def _tier_names() -> tuple[str, ...]:
    # The closed set the launch path honours: a tier outside it is never read, so
    # carrying one would only be bytes (and an unvalidated key) on the node.
    from local_operator.model.effort import CANONICAL_EFFORT_TIERS

    return tuple(CANONICAL_EFFORT_TIERS)


def _model_choices() -> tuple[str, ...]:
    from local_operator.harness.subagent import (
        MODEL_CHOICE_MODEL,
        MODEL_CHOICE_OPERATOR,
    )

    return (MODEL_CHOICE_OPERATOR, MODEL_CHOICE_MODEL)


def _normalise_tier_selector(value: Any) -> Any:
    """A tier value in its canonical, comparable form, or ``None`` when unusable.

    One normaliser for both ends, so the digest the node records on install is the
    digest it re-reads from its own config (no re-send loop): a string is stripped;
    a mapping goes through the launch path's own parser (``parse_tier_mapping``) so
    a value accepted here is one the node's launch resolves.
    """
    from local_operator.model.effort import parse_tier_mapping

    if isinstance(value, str):
        text = value.strip()
        if not text or len(text) > MAX_TIER_SELECTOR_CHARS or text.startswith("{"):
            return None
        if any(ord(char) < 32 for char in text):
            return None
        return text
    if isinstance(value, Mapping):
        if not all(isinstance(item, str) for item in value.values()):
            return None
        parsed = parse_tier_mapping(dict(value))
        if parsed is None or len(parsed[0]) > MAX_TIER_SELECTOR_CHARS:
            return None
        # The stored effort word is kept as written (lowercased), ``auto`` included:
        # the node then holds exactly what the head holds, which is what the digest
        # compares.
        effort = value.get("effort")
        return {
            "model": parsed[0],
            **({"effort": str(effort).strip().lower()} if effort is not None else {}),
        }
    return None


def _subagent_tiers_row(models: Any, model_choice: Any) -> dict[str, Any] | None:
    """The singleton row for an incoming or local tier map, or ``None`` if empty.

    STRICT: every carried tier must be a known tier name with a usable value, and
    ``model_choice`` (when present) one of the two words the reader accepts.
    Raises ``ValueError`` naming the first problem, which is the receiver's refusal
    reason and the sender's reason for not sending.
    """
    if models is None:
        models = {}
    if not isinstance(models, Mapping):
        raise ValueError("subagents.models is not a mapping")
    known = _tier_names()
    out: dict[str, Any] = {}
    for tier, value in models.items():
        if not isinstance(tier, str) or tier not in known:
            raise ValueError(f"{tier!r} is not a model tier ({', '.join(known)})")
        selector = _normalise_tier_selector(value)
        if selector is None:
            raise ValueError(f"subagents.models.{tier} is not a usable model id")
        out[tier] = selector
    row: dict[str, Any] = {"kind": SUBAGENT_TIERS_KIND, "name": SUBAGENT_TIERS_KIND}
    if out:
        row["models"] = {tier: out[tier] for tier in known if tier in out}
    if model_choice is not None:
        choice = model_choice.strip().lower() if isinstance(model_choice, str) else None
        if choice not in _model_choices():
            raise ValueError("subagents.model_choice is not 'operator' or 'model'")
        row["model_choice"] = choice
    if "models" not in row and "model_choice" not in row:
        return None
    if len(canonical(row).encode("utf-8")) > MAX_SUBAGENT_TIERS_BYTES:
        raise ValueError(f"the tier map is over {MAX_SUBAGENT_TIERS_BYTES} bytes")
    return row


def _subagent_tiers_on_disk(root: Path) -> tuple[dict[str, Any] | None, bool]:
    """``(row or None, unreadable)`` for this device's own tier map.

    Reads ONLY the canonical tiers and ``model_choice`` out of ``subagents``: a
    leftover non-canonical key is never sent (the launch never reads it) and never
    makes the node "own" its tiers. A value the strict builder refuses is still the
    operator's choice on THIS device, so it is kept as its text — the row is then
    non-empty and distinct, the node reads as ``authored``/``edited``, and a mirror
    never overwrites a (broken) value somebody typed here.
    """
    from local_operator import settings_io
    from local_operator.config import CONFIG_FILE_NAME, ConfigManager

    # GUARD BEFORE CONSTRUCTING (review round 1, M1): ``ConfigManager`` never
    # raises on a malformed config.yml — it renames the file to
    # ``config.yml.bad.<stamp>`` and loads defaults. This read is reachable from a
    # PEER (definitions state, readiness, apply), so without the guard a peer's
    # read-only probe would move this node's config aside and the next apply would
    # install over defaults. This guard protects only THIS read: on a readiness
    # probe ``readiness.default_model_fact`` runs first and constructs its own
    # manager, so it carries the same guard (QA round 2, Q-2) — any new
    # ``ConfigManager(root)`` on a peer-reachable path needs one too. Here a file
    # the strict parser refuses is reported as ``unreadable`` and left as it is.
    try:
        settings_io.require_readable_config_path(root / CONFIG_FILE_NAME)
    except settings_io.ConfigUnreadableError:
        logger.debug("definitions: config is unreadable; tiers left alone", exc_info=True)
        return None, True
    try:
        raw = ConfigManager(root).get_config_value("subagents", None)
    except Exception:  # noqa: BLE001 — unreadable is a state, reported, never written over
        logger.debug("definitions: could not read subagents config", exc_info=True)
        return None, True
    raw_models = raw.get("models") if isinstance(raw, Mapping) else None
    raw_choice = raw.get("model_choice") if isinstance(raw, Mapping) else None
    models: dict[str, Any] = {}
    if isinstance(raw_models, Mapping):
        for tier in _tier_names():
            value = raw_models.get(tier)
            if value in (None, ""):
                # Empty and absent both REMOVE a tier (``read_effort_tier_selectors``).
                continue
            models[tier] = _normalise_tier_selector(value) or str(value)[:MAX_TIER_SELECTOR_CHARS]
    row: dict[str, Any] = {"kind": SUBAGENT_TIERS_KIND, "name": SUBAGENT_TIERS_KIND}
    if models:
        row["models"] = models
    if raw_choice is not None and raw_choice != "":
        choice = str(raw_choice).strip().lower()
        row["model_choice"] = choice if choice in _model_choices() else str(raw_choice)[:64]
    if "models" not in row and "model_choice" not in row:
        return None, False
    return row, False


def subagent_tiers_state(root: Path) -> dict[str, Any]:
    """What this device holds for the tier singleton: the peer state reply and the CLI.

    Same vocabulary as :func:`operator_instructions_state`: ``absent``,
    ``unreadable``, ``authored``, ``mirror``, ``edited``; ``conflict`` is the last
    revision this device refused. The ``models`` map is included for the local
    CLI, because the operator's first question on a node is "which model does hi
    run on here"; :func:`definition_state` drops it from the wire reply.
    """
    index = read_index(root)
    row, unreadable = _subagent_tiers_on_disk(root)
    recorded = index.get(SUBAGENT_TIERS_INDEX_KEY)
    recorded = recorded if isinstance(recorded, Mapping) else None
    conflict = index.get(SUBAGENT_TIERS_CONFLICT_KEY)
    digest = digest_of(row) if row is not None else ""
    if unreadable:
        status = "unreadable"
    elif row is None:
        status = "absent"
    elif recorded is None:
        status = "authored"
    elif str(recorded.get("digest") or "") == digest:
        status = "mirror"
    else:
        status = "edited"
    return {
        "digest": digest,
        "status": status,
        "origin": str(recorded.get("origin") or "") if recorded is not None else "",
        "models": dict(row.get("models") or {}) if row is not None else {},
        "conflict": dict(conflict) if isinstance(conflict, Mapping) else None,
    }


class _TiersChangedUnderLock(Exception):
    """The tier map on disk moved between the policy decision and the write.

    Raised from inside ``config_write_lock`` so the caller records a conflict
    instead of overwriting what a concurrent ``/settings`` save just stored.
    """


def _write_subagent_tiers(
    root: Path, row: Mapping[str, Any], origin: str, *, expected_digest: str
) -> None:
    """Install the tier map through the settings registry's own write path.

    WHY NOT A YAML EDIT: ``config.yml`` holds every other setting the node's
    operator chose. ``settings_io._store`` -> ``ConfigManager.set_config_value``
    is the writer every settings surface funnels through: it re-reads the file
    under the config write lock, keeps every key the payload does not model,
    and lands the result with a same-directory temp file + ``os.replace`` (atomic:
    a session booting never reads a torn config). The whole ``subagents`` section
    is written as ONE store, so the tiers and ``model_choice`` change together.

    Each value is first checked by the registry's own row validator
    (``settings_io.validate``) so a mirror can never store what the Settings page
    would refuse. ``notify`` is deliberately not fired: the in-process watcher's
    fan-out is the operator's ``source="local"`` attribution, which a write a PEER
    caused must not mint; the config watcher's poll still delivers the change.

    ``expected_digest`` is the digest of the tier map the apply policy decided on
    (``""`` for none). It is re-checked INSIDE the write lock (review round 1, m1):
    the policy read happened outside it, so a ``/settings`` save landing in
    between would otherwise be overwritten by a mirror the policy only allowed
    because the node had no tiers of its own a moment earlier.
    """
    from local_operator import settings_io
    from local_operator.config import CONFIG_FILE_NAME, ConfigManager
    from local_operator.config_writer import config_write_lock

    # Same guard as the read path (M1): constructing the manager on a malformed
    # file would rename it aside before ``_reload_before_write`` could refuse.
    settings_io.require_readable_config_path(root / CONFIG_FILE_NAME)
    manager = ConfigManager(root)
    rows = {setting.key: setting for setting in settings_io.SETTINGS}
    models = dict(row.get("models") or {})
    with config_write_lock(manager.config_dir):
        current, unreadable = _subagent_tiers_on_disk(root)
        if unreadable:
            raise settings_io.ConfigUnreadableError("config.yml became unreadable")
        if (digest_of(current) if current is not None else "") != expected_digest:
            raise _TiersChangedUnderLock()
        settings_io._reload_before_write(manager)  # noqa: SLF001 — the registry's writer
        values = manager.get_config().values
        for tier, value in models.items():
            setting = rows.get(f"subagents.models.{tier}")
            problem = settings_io.validate(setting, value, values) if setting else None
            if problem is not None:
                raise ValueError(f"subagents.models.{tier}: {problem}")
        existing = manager.get_config_value("subagents", None)
        section: dict[str, Any] = dict(existing) if isinstance(existing, Mapping) else {}
        old_models = section.get("models")
        new_models: dict[str, Any] = dict(old_models) if isinstance(old_models, Mapping) else {}
        drop: dict[tuple[str, ...], str] = {}
        reason = f"mirrored subagent tiers from {origin or 'a peer'}"
        for tier in _tier_names():
            if tier in models:
                new_models[tier] = models[tier]
            elif tier in new_models:
                # The author removed this tier: an untouched mirror follows it.
                del new_models[tier]
                drop[("subagents", "models", tier)] = reason
        section["models"] = new_models
        if "model_choice" in row:
            section["model_choice"] = row["model_choice"]
        elif "model_choice" in section:
            del section["model_choice"]
            drop[("subagents", "model_choice")] = reason
        settings_io._store(manager, ("subagents",), section, drop=drop)  # noqa: SLF001
    settings_io._invalidate_caches()  # noqa: SLF001 — same post-write step as write_setting


def _apply_subagent_tiers_locked(
    root: Path, row: dict[str, Any], origin: str, index: dict[str, Any]
) -> dict[str, Any]:
    """Install the author's tier map here unless this device's operator set their own.

    The operator-instructions policy (:func:`_apply_operator_instructions_locked`),
    row for row: install when the node has no tiers or holds an untouched mirror
    from the SAME origin; otherwise keep its tiers and record the conflict, which
    ``lop network definitions state`` and readiness read. A conflict never fails a
    push or a create: a node whose operator chose other models is a legitimate
    state, and the push's agent/team rows must still land. The caller has already
    checked the sender CLAIMS this node's operator anchor
    (``mirror_authority.accepts_from``). That claim is unsigned (see
    ``mirror_authority``), so the own/other-origin/edited guards below still apply.
    """
    incoming = digest_of(row)
    recorded_in = index.get(SUBAGENT_TIERS_INDEX_KEY)
    recorded = recorded_in if isinstance(recorded_in, Mapping) else None
    recorded_digest = str(recorded.get("digest") or "") if recorded is not None else ""

    def conflict(reason: str, code: str) -> dict[str, Any]:
        previous = index.get(SUBAGENT_TIERS_CONFLICT_KEY)
        record = {"origin": origin, "offered": incoming, "reason": reason, "code": code}
        changed = not (
            isinstance(previous, Mapping)
            and all(previous.get(key) == value for key, value in record.items())
        )
        if changed:
            index[SUBAGENT_TIERS_CONFLICT_KEY] = {**record, "at": time.time()}
        return {"outcome": "conflict", "reason": reason, "code": code, "index_dirty": changed}

    current, unreadable = _subagent_tiers_on_disk(root)
    if unreadable:
        return conflict(
            "the config here could not be read, so its subagent model tiers were not replaced",
            "unreadable",
        )
    if current is not None:
        current_digest = digest_of(current)
        if recorded is None:
            return conflict(
                "this device has its own subagent model tiers, so they were not overwritten",
                "own",
            )
        if str(recorded.get("origin") or "") != origin:
            return conflict(
                f"the subagent model tiers here are a copy of {recorded.get('origin')}'s, so "
                f"{origin or 'the sender'}'s were not installed",
                "other_origin",
            )
        if current_digest != recorded_digest:
            return conflict(
                "the subagent model tiers here were edited after being mirrored, so they "
                "were not overwritten",
                "edited",
            )
        if current_digest == incoming:
            return {"outcome": "unchanged"}
    from local_operator.settings_io import ConfigUnreadableError

    try:
        _write_subagent_tiers(
            root,
            row,
            origin,
            expected_digest=digest_of(current) if current is not None else "",
        )
    except ConfigUnreadableError:
        return conflict(
            "the config here could not be read, so its subagent model tiers were not replaced",
            "unreadable",
        )
    except _TiersChangedUnderLock:
        # Whatever just landed is this operator's edit; it reads as "edited".
        return conflict(
            "the subagent model tiers here changed while the copy was being installed, so "
            "they were not overwritten",
            "edited",
        )
    index[SUBAGENT_TIERS_INDEX_KEY] = {"origin": origin, "digest": incoming, "at": time.time()}
    index.pop(SUBAGENT_TIERS_CONFLICT_KEY, None)
    return {
        "outcome": "updated" if current is not None else "installed",
        "index_dirty": True,
    }


def _tiers_to_send(
    bundle: Mapping[str, Any], remote: Mapping[str, Any], *, root: Path
) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    """``(row to send or None, report)`` for the tier singleton.

    :func:`_instructions_to_send`'s rules: only to a peer whose state reply
    carries the key (an older build would drop it), only when the digest differs,
    and not again for a revision the peer already refused while it still holds
    its own tiers. On top, the failover routing's direction rule
    (``mirror_authority.may_send_to``): only the operator's signing device sends,
    and only to a node holding its anchor verify-only. The row then carries
    ``authority`` OUTSIDE the map the receiver validates and digests, so the
    peer's ``digest`` still equals ``digest_of(ours)`` and nothing is re-sent.
    """
    remote_in = remote.get(SUBAGENT_TIERS_KIND)
    if not isinstance(remote_in, Mapping):
        return None, {"outcome": "unsupported"}
    allowed, why = mirror_authority.may_send_to(root, remote_in.get("authority"))
    if not allowed:
        return None, {"outcome": "not_authority", "reason": why}
    withheld = str(bundle.get("subagent_tiers_withheld") or "")
    if withheld:
        return None, {"outcome": "withheld", "reason": withheld}
    ours = bundle.get(SUBAGENT_TIERS_KIND)
    if not isinstance(ours, Mapping):
        return None, {"outcome": "none"}
    digest = digest_of(ours)
    if str(remote_in.get("digest") or "") == digest:
        return None, {"outcome": "in_sync"}
    prior = remote_in.get("conflict")
    if (
        isinstance(prior, Mapping)
        and str(prior.get("offered") or "") == digest
        and str(remote_in.get("status") or "") != "absent"
    ):
        return None, {
            "outcome": "conflict",
            "reason": str(prior.get("reason") or ""),
            **({"code": str(prior["code"])} if prior.get("code") else {}),
        }
    return {**dict(ours), "authority": mirror_authority.claim(root)}, {"outcome": "sent"}


def tiers_conflict_notice(conflict: Mapping[str, Any], *, peer_label: str) -> str:
    """The sender-voiced sentence for a peer that kept its own tiers, with the remedy.

    Shared by the push CLI and the readiness row so the remedy cannot drift. The
    consequence is named because it is the one the operator meets: a role pinned to
    a tier runs on the PEER's model for it there (or refuses if the peer lacks it).
    """
    code = str(conflict.get("code") or "")
    remedy = (
        f"clear subagents.models on {peer_label} (lop config, or the Settings page) to "
        "receive this device's"
    )
    if code == "unreadable":
        return (
            f"{peer_label} could not read its own config, so the subagent model tiers "
            "were not installed"
        )
    what = {
        "own": "keeps its own subagent model tiers",
        "edited": "keeps its own edited copy of the subagent model tiers",
        "other_origin": "keeps a copy of another device's subagent model tiers",
    }.get(code, "kept its own subagent model tiers")
    return f"{peer_label} {what}, so roles pinned to a tier run on its models there; {remedy}"


def expand_named_teams(root: Path, names: Mapping[str, Iterable[str]]) -> tuple[set[str], set[str]]:
    """The names a create should reconcile: what it named, PLUS a team's roster.

    WHY THE MEMBERS COME TOO, and this is the difference between "the team row
    exists on the peer" and "the team works there". A team resolves without its
    members — the row carries names, not definitions — so a create could succeed
    and the session then FAIL at the manager's first ``task(agent=...)``, on a peer
    that holds the roster and none of the people in it. The operator's own ask is
    that a team work on a peer, so the roster travels with it.

    Nested teams are followed (``kind: "team"`` slots), breadth-first and bounded by
    ``teams.MAX_ORG_DEPTH`` — the same bound the resolver and the renderer use, so a
    cycle cannot make this fan out further than the org chart would.
    """
    from local_operator.teams import MAX_ORG_DEPTH, TeamRegistry

    agents = {
        str(item).strip().casefold() for item in (names.get("agents") or ()) if str(item).strip()
    }
    teams = {
        str(item).strip().casefold() for item in (names.get("teams") or ()) if str(item).strip()
    }
    if not teams:
        return agents, teams
    registry = TeamRegistry(root)
    pending = sorted(teams)
    seen: set[str] = set()
    for _depth in range(MAX_ORG_DEPTH):
        if not pending:
            break
        nxt: list[str] = []
        for name in pending:
            if name in seen:
                continue
            seen.add(name)
            try:
                team = registry.get_team_by_name(name)
            except Exception:  # noqa: BLE001 — an unreadable roster costs its members
                team = None
            if team is None:
                continue
            # THE MANAGER IS PART OF THE GRAPH TOO. ``attach_team`` resolves it to
            # layer its profile's preamble in front of the team brief, and the desktop
            # path validates it alongside every member (``desktop_profiles.
            # validate_target``) — so a roster whose members resolve but whose manager
            # does not is the same failure one line further in.
            manager = str(getattr(team, "manager", "") or "").strip()
            if manager:
                agents.add(manager.casefold())
            for member in team.members:
                role = str(member.role or "").strip()
                if not role:
                    continue
                if str(getattr(member, "kind", "agent") or "agent") == "team":
                    teams.add(role.casefold())
                    nxt.append(role.casefold())
                else:
                    agents.add(role.casefold())
        pending = nxt
    return agents, teams


def local_bundle(
    root: Path,
    *,
    names: Mapping[str, Iterable[str]] | None = None,
    include_mirrors: bool = False,
) -> dict[str, Any]:
    """This device's definitions as one versioned, non-credential payload.

    ``names`` narrows the bundle to ``{"agents": {...}, "teams": {...}}``; the
    create path passes the handful of names its frame mentions so a create does
    not ship an install's whole configuration on every keystroke.
    ``include_mirrors`` is off by default and that default is load-bearing: a
    device that re-sent rows it had itself mirrored would hand them to a third
    device as if it had authored them, which both loses the authorship the
    conflict policy rests on and lets two peers echo one row back and forth.
    """
    from local_operator.network import identity as identity_mod

    device_id = ""
    try:
        device_id = identity_mod.load_or_mint(root).device_id
    except Exception:  # noqa: BLE001 — an unnamed origin is still a usable bundle
        logger.debug("definitions: no identity for the bundle origin", exc_info=True)

    agents = _read_agents(root)
    teams = _read_teams(root)
    withheld: list[dict[str, str]] = []
    bundle: dict[str, Any] = {
        "kind": BUNDLE_KIND,
        "version": BUNDLE_VERSION,
        "origin_device": device_id,
        "agents": [],
        "teams": [],
        "withheld": withheld,
    }
    # A NAMED TEAM PULLS ITS ROSTER IN (``expand_named_teams``): a team that resolves
    # on the peer with none of its members is a session that fails at the first
    # delegation, which is not "the team works there".
    # STRICT WHEN ``names`` IS GIVEN, INCLUDING AN EMPTY LIST. "No team was named in
    # this create" has to mean "send no teams", not "send every team": the first
    # spelling shipped an install's whole roster on every agent-only create, because an
    # empty ``wanted_set`` read as "no filter". The narrowing is the create path's
    # bandwidth contract, so the absence of a name is a decision about that kind rather
    # than a gap in it.
    narrowed = names is not None
    wanted_agents, wanted_teams = expand_named_teams(root, names) if names else (set(), set())
    for kind, rows in (("agents", agents), ("teams", teams)):
        wanted_set = wanted_agents if kind == "agents" else wanted_teams
        for row in rows[:MAX_DEFINITION_ROWS]:
            if narrowed and str(row.get("name") or "").casefold() not in wanted_set:
                continue
            if not include_mirrors and not authored_locally(
                root, kind=kind, name=str(row.get("name") or ""), row=row
            ):
                # A mirror: it belongs to the device that authored it, and that
                # device syncs it directly. See the docstring.
                continue
            label = _withheld(row)
            if label:
                withheld.append(
                    {"kind": row["kind"], "name": str(row.get("name") or ""), "shape": label}
                )
                continue
            bundle["agents" if kind == "agents" else "teams"].append(row)
    # THE OPERATOR'S INSTRUCTIONS RIDE EVERY BUNDLE, NAMED OR NOT: a create that
    # names one agent still runs under the operator's standing rules, so narrowing
    # by ``names`` does not apply to the singleton. Bandwidth stays bounded because
    # ``push_to_peer`` sends it only when the peer's state digest differs. A mirror
    # is never re-sent (the ``include_mirrors`` rule), so a node that received the
    # head's copy cannot hand it to a third device as its own.
    instructions = _read_operator_instructions(root)
    if instructions is not None and (
        include_mirrors or operator_instructions_state(root)["status"] in ("authored", "edited")
    ):
        label = _withheld(instructions)
        if label:
            # Reported under its OWN key, not ``withheld``: ``create_refusal`` aborts
            # a create on any withheld row, and a credential pasted into the
            # operator's instructions must cost the peer those instructions, not
            # every create the operator makes.
            bundle["operator_instructions_withheld"] = label
        else:
            bundle[OPERATOR_INSTRUCTIONS_KIND] = instructions
    # THE SUBAGENT TIER MAP RIDES EVERY BUNDLE TOO, for the same reason: a create
    # naming one role pinned to ``effort: hi`` needs the map that tier resolves
    # against. Only an authored (or edited) map is sent — a mirror stays its
    # author's, as above — and only a map the strict builder accepts: a broken
    # local value is reported as withheld, never shipped for the node to refuse.
    tiers_state = subagent_tiers_state(root)
    if include_mirrors or tiers_state["status"] in ("authored", "edited"):
        own, _ = _subagent_tiers_on_disk(root)
        if own is not None:
            try:
                tiers = _subagent_tiers_row(own.get("models"), own.get("model_choice"))
            except ValueError as exc:
                bundle["subagent_tiers_withheld"] = f"{exc}, so they were not sent"
                tiers = None
            if tiers is not None:
                label = _withheld(tiers)
                if label:
                    bundle["subagent_tiers_withheld"] = (
                        f"they are shaped like a credential ({label}), so they were not sent"
                    )
                else:
                    bundle[SUBAGENT_TIERS_KIND] = tiers
    payload = canonical(bundle).encode("utf-8")
    if len(payload) > MAX_BUNDLE_BYTES:
        raise DefinitionsRefused(
            "bundle_too_large",
            f"this device's definitions are {len(payload)} bytes, over the "
            f"{MAX_BUNDLE_BYTES}-byte limit, so nothing was sent; sync a single "
            "definition by name instead",
        )
    bundle["digest"] = hashlib.sha256(
        canonical({k: v for k, v in bundle.items() if k != "digest"}).encode("utf-8")
    ).hexdigest()
    return bundle


def expect_from_push(result: Mapping[str, Any]) -> dict[str, Any]:
    """The ``expect`` block for a create frame, built from a push's own answer.

    Non-empty only when the push SUCCEEDED, and that is the interesting half: a
    peer whose definitions could not be reconciled must not be asked to prove a
    revision neither side agreed on. Such a create is better refused by the
    peer's own ``definition_missing`` sentence (which NAMES the missing name) than
    by a digest comparison against a row that is not there.
    """
    if not result.get("ok"):
        return {}
    out: dict[str, Any] = {}
    for key in ("agents", "teams"):
        rows = result.get(key)
        if isinstance(rows, Mapping) and rows:
            out[key] = {str(name): str(digest) for name, digest in rows.items()}
    return out


def create_pins(
    root: Path, *, agent_names: Iterable[str], team_names: Iterable[str]
) -> dict[str, Any]:
    """The create frame's ``expect``: OUR revision of every name it mentions.

    BUILT FROM THIS DEVICE'S OWN ROWS, NOT FROM THE PUSH'S ANSWER, which is the
    difference between a pin and a wish. ``expect_from_push`` could only pin what a
    push had already reconciled, so a push the peer half-accepted — or one that never
    reached it — left the create UNPINNED, and an unpinned create naming a name the
    peer holds a different revision of was created anyway, running the PEER's copy
    under the name the user chose (measured: the receipt's digest matched the peer's
    own row and the session's instructions were that device's text). The pin is
    therefore the revision that was ASKED FOR; the peer's ``check_expected`` is what
    refuses when it holds anything else.

    A name this device does not hold is left out rather than pinned to nothing: the
    peer answers that case itself with ``definition_missing``, which names the name.
    """
    out: dict[str, Any] = {}
    agents = {
        str(row["name"]): digest_of(row)
        for row in _read_agents(root)
        if str(row["name"]) in set(agent_names)
    }
    teams = {
        str(row["name"]): digest_of(row)
        for row in _read_teams(root)
        if str(row["name"]) in set(team_names)
    }
    if agents:
        out["agents"] = agents
    if teams:
        out["teams"] = teams
    return out


def create_refusal(pushed: Mapping[str, Any], *, peer_label: str) -> str:
    """Why a create must STOP because the push could not reconcile a row, or ``""``.

    THE PUSH'S FAILURE HAS TO REACH THE CREATE, and this is the half a digest pin
    cannot cover: a row the peer would not take is a row it will resolve from its OWN
    copy, so continuing means running a different definition under the name the user
    chose — the exact failure this slice exists to forbid, reached through the
    feature's nominal case (a definition edited here after it was mirrored there).
    The trigger is the push's own answer, which already NAMES the rows; the sentence
    carries that report plus the remedy.

    A push that never REACHED the peer is not this, and returns ``""``: there is no
    half-state to report, the peer's own sentence is the one the user should read, and
    the create's own ``expect`` pin still refuses a peer holding a foreign revision.
    """
    stubborn = [*list(pushed.get("conflicts") or []), *list(pushed.get("refused") or [])]
    withheld = list(pushed.get("withheld") or [])
    if withheld:
        return (
            f"{peer_label} cannot be given everything this create names, so the session "
            f"was not created: {_describe_rows(withheld)} is shaped like a credential, "
            "and a definition is never sent with one. Edit that row so it carries no "
            "literal secret, or name a different one."
        )
    if not stubborn:
        return ""
    # EACH ROW SAYS WHICH CASE IT IS AND THE ACTION THAT ENDS IT. "Settle it there"
    # named no action, and editing the copy there (what it suggested) could never
    # work: the edit is what the peer was refusing over.
    whys = ". ".join(row_conflict_notice(row, peer_label=peer_label) for row in stubborn)
    return (
        f"{peer_label} would not take every definition this create names, so the session "
        f"was not created. {whys}. Running that device's own copy under the same name "
        "would be a different definition than the one you chose."
    )


def row_conflict_notice(row: Mapping[str, Any], *, peer_label: str) -> str:
    """Why ``peer_label`` kept its own row, and what ends it, in the SENDER's voice.

    One spelling for the create refusal, the push output, the log line and
    ``lop network definitions state``, for :func:`instructions_conflict_notice`'s
    reason: the receiver writes "this device", which on the sender reads as the
    sender. Every remedy is a command that exists on that device, and deleting is
    enough because a name with no row there is installed by the next sync.
    """
    kind = "team" if str(row.get("kind") or "") == "team" else "agent"
    name = str(row.get("name") or "?")
    code = str(row.get("code") or "")
    delete = f"run `lop {kind}s delete --name {shlex.quote(name)}` on {peer_label}"
    if code == CONFLICT_OWN:
        return (
            f"{peer_label} has its own {kind} named {name!r}, made there, so this device's "
            f"was not installed; to use this device's, {delete} (that removes its version)"
        )
    if code == CONFLICT_OTHER_ORIGIN:
        return (
            f"{peer_label} already has {kind} {name!r} from another device, so this "
            f"device's was not installed; to use this device's, {delete}"
        )
    if code == CONFLICT_EDITED:
        return (
            f"{peer_label} has its own changed version of {kind} {name!r} and could not "
            "confirm this device as its operator's, so it kept that version; to use this "
            f"device's, {delete} (that removes the changed version)"
        )
    if code == CONFLICT_BACKUP_FAILED:
        return (
            f"{peer_label} has its own changed version of {kind} {name!r} and could not "
            "save a copy of it first, so it kept that version; check that its disk has "
            "free space, and the next sync tries again"
        )
    if code == REFUSED_WRITE_FAILED:
        return (
            f"{peer_label} did not install {_describe_rows([row])}; check that its disk has "
            "free space and that its files can be written, and the next sync tries again"
        )
    if row.get("local_id"):
        # An older peer: no code, but ``local_id`` says it kept a row of its own.
        return (
            f"{peer_label} did not install {_describe_rows([row])}; to use this device's, {delete}"
        )
    # REFUSED, not kept: nothing there stands in the way (its text looks like a
    # credential, a write failed), so deleting would be the wrong advice.
    return f"{peer_label} did not install {_describe_rows([row])}; the next sync tries again"


class DefinitionsRefused(Exception):
    """A refusal this module composed, carrying the code a surface branches on."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


# ---------------------------------------------------------------------------
# Applying a bundle
# ---------------------------------------------------------------------------


def bundle_rows(bundle: Mapping[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """``(agents, teams)`` from a bundle, each row canonicalised and re-checked.

    The RECEIVER's own gate. Everything here is re-derived from the payload
    rather than trusted: the sender's digest is not used (it is recomputed), and
    every row is rebuilt through the same normaliser the sender used so the two
    ends agree. A row this build cannot normalise is dropped with a reason rather
    than installed half-formed.
    """
    if str(bundle.get("kind") or "") != BUNDLE_KIND:
        raise DefinitionsRefused(
            "unknown_bundle",
            f"that payload is {bundle.get('kind')!r}, not {BUNDLE_KIND}, so nothing "
            "was installed",
        )
    version = int(bundle.get("version") or 0)
    if version != BUNDLE_VERSION:
        raise DefinitionsRefused(
            "unknown_bundle_version",
            f"that payload is version {version} of {BUNDLE_KIND} and this build "
            f"understands version {BUNDLE_VERSION}, so nothing was installed",
        )
    agents_in = bundle.get("agents")
    teams_in = bundle.get("teams")
    agents = [
        _agent_row_from_bundle(raw)
        for raw in (agents_in if isinstance(agents_in, list) else [])[:MAX_DEFINITION_ROWS]
        if isinstance(raw, Mapping)
    ]
    teams = [
        _team_row_from_bundle(raw)
        for raw in (teams_in if isinstance(teams_in, list) else [])[:MAX_DEFINITION_ROWS]
        if isinstance(raw, Mapping)
    ]
    return agents, teams


def apply_bundle(root: Path, bundle: Mapping[str, Any], *, origin_device: str) -> dict[str, Any]:
    """Install what this device does not have; report what it will not touch.

    The whole conflict policy is here, and it is stated as a table in the module
    docstring. Every outcome is a list of named rows, because the caller (a
    create, or ``lop network definitions push``) has to be able to tell the user
    WHICH name did not land.

    ONE APPLY HOLDS THIS ROOT'S DEFINITION LOCK FOR ITS WHOLE SPAN: the index read,
    every row write and the index write-back. See :func:`definition_lock` for the
    measured race (two concurrent applies, both rows on disk, one index entry) and
    for the half-written ``agent.yml`` a concurrent reader saw in the same window.
    """
    with definition_lock(root):
        return _apply_bundle_locked(root, bundle, origin_device=origin_device)


def _apply_bundle_locked(
    root: Path, bundle: Mapping[str, Any], *, origin_device: str
) -> dict[str, Any]:
    """``apply_bundle``'s body. The caller holds this root's definition lock."""
    agents, teams = bundle_rows(bundle)
    origin = str(origin_device or bundle.get("origin_device") or "")
    index = read_index(root)
    summary: dict[str, Any] = {
        "installed": [],
        "updated": [],
        "unchanged": [],
        "conflicts": [],
        "refused": [],
        # ADDITIVE: rows also listed under ``updated`` whose differing local version
        # was kept as a backup first, each with its ``backup_id``.
        "superseded": [],
        "digests": {"agents": {}, "teams": {}},
    }
    healed = False
    claim = bundle.get(AUTHORITY_KEY)
    for kind, rows in (("agents", agents), ("teams", teams)):
        for row in rows:
            name = str(row.get("name") or "")
            if not name:
                summary["refused"].append(
                    {"kind": row.get("kind", kind), "name": "", "reason": "unnamed"}
                )
                continue
            label = _withheld(row)
            if label:
                # The receiver's half of the credential assertion. A sender this
                # build talks to withholds these, so a row arriving with one is a
                # foreign or older producer — refused by name, never installed.
                summary["refused"].append(
                    {
                        "kind": row["kind"],
                        "name": name,
                        "reason": (
                            f"its text is shaped like a credential ({label}), which is never "
                            "installed"
                        ),
                        "code": REFUSED_SHAPE,
                    }
                )
                continue
            try:
                outcome = (
                    _apply_agent(root, row, origin, index, claim=claim)
                    if kind == "agents"
                    else _apply_team(root, row, origin, index, claim=claim)
                )
            except Exception as exc:  # noqa: BLE001 — one bad row must not stop the rest
                logger.debug("definitions: could not apply %s %s", kind, name, exc_info=True)
                summary["refused"].append(
                    {
                        "kind": row["kind"],
                        "name": name,
                        "reason": _write_failure(exc),
                        "code": REFUSED_WRITE_FAILED,
                    }
                )
                # A backup taken before the write failed is noted in the index; publish
                # it so the retry reuses that backup instead of taking another.
                healed = True
                continue
            bucket = summary[outcome["outcome"]]
            bucket.append({"kind": row["kind"], "name": name, **outcome.get("extra", {})})
            healed = healed or bool(outcome.get("index_dirty"))
            if outcome.get("backup_id"):
                summary["superseded"].append(
                    {"kind": row["kind"], "name": name, "backup_id": outcome["backup_id"]}
                )
            if outcome["outcome"] in ("installed", "updated", "unchanged"):
                summary["digests"][kind][name] = digest_of(row)
    index_dirty = healed or any(summary[key] for key in ("installed", "updated"))
    raw_instructions = bundle.get(OPERATOR_INSTRUCTIONS_KIND)
    if isinstance(raw_instructions, Mapping):
        # Its OWN summary key, never ``conflicts``/``refused``: those abort a create
        # (``create_refusal``), and a node whose operator wrote their own
        # instructions is a legitimate state to report, not a reason to refuse work.
        instructions = _operator_instructions_row(raw_instructions.get("text"))
        label = _withheld(instructions)
        if label:
            # The receiver's half of the credential assertion, as for every row.
            summary[OPERATOR_INSTRUCTIONS_KIND] = {
                "outcome": "refused",
                "reason": (
                    f"its text is shaped like a credential ({label}), which is never installed"
                ),
            }
        else:
            try:
                result = _apply_operator_instructions_locked(root, instructions, origin, index)
            except Exception as exc:  # noqa: BLE001 — the rows above already landed
                logger.debug("definitions: could not apply operator instructions", exc_info=True)
                result = {"outcome": "refused", "reason": _write_failure(exc)}
            index_dirty = index_dirty or bool(result.pop("index_dirty", False))
            summary[OPERATOR_INSTRUCTIONS_KIND] = result
    raw_routing = bundle.get(routing_sync.ROUTING_KIND)
    if raw_routing is not None:
        # Its own summary key for the same reason as the instructions: a node that
        # kept its own chain is a state to report, never a refused create.
        try:
            routing_result = routing_sync.apply_routing_locked(root, raw_routing, origin, index)
        except Exception as exc:  # noqa: BLE001 — the rows above already landed
            logger.debug("definitions: could not apply routing", exc_info=True)
            routing_result = {"outcome": "refused", "reason": _write_failure(exc)}
        index_dirty = index_dirty or bool(routing_result.pop("index_dirty", False))
        summary[routing_sync.ROUTING_KIND] = routing_result
    raw_tiers = bundle.get(SUBAGENT_TIERS_KIND)
    if isinstance(raw_tiers, Mapping):
        # Its own summary key, never ``conflicts``/``refused`` (which abort a create),
        # exactly as for the instructions above. VALIDATED ON RECEIPT whatever the
        # sender's build: known tier names, string ids, bounded size — the
        # strict builder is the one gate, and a row it refuses writes nothing.
        try:
            # The bound is on the map, not the sender's ``authority`` claim beside it.
            sized = {key: value for key, value in raw_tiers.items() if key != "authority"}
            if len(canonical(sized).encode("utf-8")) > MAX_SUBAGENT_TIERS_BYTES:
                raise ValueError(f"the tier map is over {MAX_SUBAGENT_TIERS_BYTES} bytes")
            tiers = _subagent_tiers_row(raw_tiers.get("models"), raw_tiers.get("model_choice"))
            if tiers is None:
                raise ValueError("the tier map is empty")
        except (ValueError, TypeError) as exc:
            summary[SUBAGENT_TIERS_KIND] = {"outcome": "refused", "reason": str(exc)}
        else:
            label = _withheld(tiers)
            # ONE-WAY, like the failover routing (``mirror_authority``, #3905 M1):
            # only this node's operator-authority device authors its tiers. Without
            # it a node's own map landed on an operator's device that had none, and
            # on a third device whichever peer pushed first won for good. Checked
            # before any disk read, so a refused row costs nothing and writes nothing.
            accepted, not_accepted = mirror_authority.accepts_from(root, raw_tiers.get("authority"))
            if label:
                summary[SUBAGENT_TIERS_KIND] = {
                    "outcome": "refused",
                    "reason": (
                        f"its text is shaped like a credential ({label}), which is never "
                        "installed"
                    ),
                }
            elif not accepted:
                summary[SUBAGENT_TIERS_KIND] = {"outcome": "refused", "reason": not_accepted}
            else:
                try:
                    tiers_result = _apply_subagent_tiers_locked(root, tiers, origin, index)
                except Exception as exc:  # noqa: BLE001 — the rows above already landed
                    logger.debug("definitions: could not apply subagent tiers", exc_info=True)
                    tiers_result = {"outcome": "refused", "reason": str(exc)}
                index_dirty = index_dirty or bool(tiers_result.pop("index_dirty", False))
                summary[SUBAGENT_TIERS_KIND] = tiers_result
    if index_dirty:
        write_index(root, index)
    return summary


def _write_instructions_file(path: Path, text: str) -> None:
    """Staged write + ``os.replace``, so a session booting never reads a torn file.

    The package's own staging discipline (:func:`write_index`), at the private mode
    ``mkstemp`` gives — the same mode the file's other writer (``aida.profile``)
    produces, so a mirrored file is no more readable than an authored one.
    """
    import tempfile

    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    except BaseException:
        Path(temporary).unlink(missing_ok=True)
        raise


def _apply_operator_instructions_locked(
    root: Path, row: Mapping[str, Any], origin: str, index: dict[str, Any]
) -> dict[str, Any]:
    """Install the sender's custom instructions here, unless they are the operator's own.

    The agent/team policy, applied to one file: install when the file is ABSENT
    (or blank) or is an untouched mirror from the SAME origin; otherwise keep the
    file and record the conflict. The caller holds the definition lock.

    WHY A CONFLICT IS RECORDED HERE AND NOT FAILED UPSTREAM: a node whose operator
    wrote their own ``system_prompt.md`` is a normal, durable state, and making it
    fail the push would make every create to that node fail and the cadence back
    off its agent/team sync too. The fact is kept in the index instead, where
    ``lop network definitions state`` on the node reads it.

    A SYMLINK IS NEVER WRITTEN THROUGH: a linked instructions file is something the
    operator wired up deliberately (an ecosystem file, a dotfiles repo), and
    ``os.replace`` would either clobber the link or write outside the config root.
    """
    path = _operator_instructions_path(root)
    incoming = digest_of(row)
    recorded_in = index.get(OPERATOR_INSTRUCTIONS_INDEX_KEY)
    recorded = recorded_in if isinstance(recorded_in, Mapping) else None
    recorded_digest = str(recorded.get("digest") or "") if recorded is not None else ""

    def conflict(reason: str, code: str) -> dict[str, Any]:
        # ``reason`` is this device's own sentence (``definitions state`` here prints
        # it); ``code`` lets the SENDER say the same fact in its own voice, naming
        # this device (QA round 1, Q-2) — see :func:`instructions_conflict_notice`.
        previous = index.get(OPERATOR_INSTRUCTIONS_CONFLICT_KEY)
        record = {"origin": origin, "offered": incoming, "reason": reason, "code": code}
        changed = not (
            isinstance(previous, Mapping)
            and all(previous.get(key) == value for key, value in record.items())
        )
        if changed:
            index[OPERATOR_INSTRUCTIONS_CONFLICT_KEY] = {**record, "at": time.time()}
        return {"outcome": "conflict", "reason": reason, "code": code, "index_dirty": changed}

    if is_link(path):
        return conflict(
            "the custom instructions here are a link to another file, so they were not "
            "overwritten",
            "symlink",
        )
    current, profile_section, unreadable = _operator_instructions_on_disk(root)
    if unreadable:
        # Non-blank but unreadable (permissions, bad encoding): not "absent". A file
        # that READS as blank ("\n") is not this, and is installed over (Q-1).
        return conflict(
            "the custom instructions here could not be read, so they were not replaced",
            "unreadable",
        )
    if current is not None:
        current_digest = digest_of(current)
        if recorded is None:
            return conflict(
                "this device has its own custom instructions, so they were not overwritten",
                "own",
            )
        if str(recorded.get("origin") or "") != origin:
            return conflict(
                f"the custom instructions here are a copy of {recorded.get('origin')}'s, so "
                f"{origin or 'the sender'}'s were not installed",
                "other_origin",
            )
        if current_digest != recorded_digest:
            return conflict(
                "the copy of the custom instructions here has local edits, so it was not "
                "overwritten",
                "edited",
            )
        if current_digest == incoming:
            return {"outcome": "unchanged"}
    # Absent/blank, a deleted mirror (re-installed: nothing of the operator's is
    # lost — the team rule), or an untouched mirror from this origin.
    #
    # THIS DEVICE'S OWN ``aida:profile`` SECTION IS PUT BACK (R1-1): it is who signed
    # in HERE, which the incoming row never carries (``_operator_instructions_row``
    # strips the sender's). Appended after the instructions, where ``lop login``
    # appends it on a file without one; status and digest ignore it either way.
    text = str(row.get("text") or "")
    if profile_section:
        text = f"{text}\n\n{profile_section}" if text else profile_section
    _write_instructions_file(path, text + "\n" if text else "")
    index[OPERATOR_INSTRUCTIONS_INDEX_KEY] = {
        "origin": origin,
        "digest": incoming,
        "at": time.time(),
    }
    index.pop(OPERATOR_INSTRUCTIONS_CONFLICT_KEY, None)
    return {
        "outcome": "updated" if current is not None else "installed",
        "index_dirty": True,
    }


def _recorded(index: Mapping[str, Any], kind: str, name: str) -> Mapping[str, Any] | None:
    rows = _index_rows(index, kind)
    entry = rows.get(name)
    return entry if isinstance(entry, Mapping) else None


def _conflict(
    kind: str, name: str, reason: str, extra: Mapping[str, Any] | None = None
) -> dict[str, Any]:
    return {"outcome": "conflicts", "extra": {"reason": reason, **(extra or {})}}


def _judge_local_row(
    root: Path,
    row: Mapping[str, Any],
    *,
    kind: str,
    local_id: str,
    current: Mapping[str, Any] | None,
    origin: str,
    index: dict[str, Any],
    claim: Any,
) -> tuple[dict[str, Any] | None, str]:
    """``(outcome, "")`` to stop, or ``(None, backup id or "")`` to write the row.

    THE CONFLICT POLICY OF THE MODULE DOCSTRING, once for both kinds. The caller
    holds the definition writer lock, so the row judged here is the row that gets
    backed up and the row that gets replaced.
    """
    if current is None:
        return None, ""
    name = str(row["name"])
    recorded = _recorded(index, f"{kind}s", name)
    incoming = digest_of(row)
    held = digest_of(current)
    agreed = str(recorded.get("digest") or "") if recorded is not None else ""
    untouched = recorded is not None and _is_mirrored_text(recorded, held)

    # THE IDEMPOTENCE SHORT-CIRCUIT, AND IT RE-HASHES THE ROW ON DISK. Comparing the
    # incoming digest with what this device RECORDED is not enough: if the row was
    # changed after it was installed, the recorded digest still equals the sender's
    # (nothing has pushed since) while the row here is something else, and returning
    # "unchanged" for that would report a sync that is not one. Measured in the
    # two-relay rig, where an edited mirror came back as ``unchanged``.
    if untouched and agreed == incoming:
        return {"outcome": "unchanged"}, ""
    if recorded is None:
        return (
            _conflict(
                kind,
                name,
                f"this device authored {'an agent' if kind == 'agent' else 'a team'} by that "
                "name, so it was not overwritten",
                {"local_id": local_id, "origin": origin, "code": CONFLICT_OWN},
            ),
            "",
        )
    if str(recorded.get("origin") or "") != origin:
        return (
            _conflict(
                kind,
                name,
                f"that name here is a copy of {recorded.get('origin')}'s, so "
                f"{origin or 'the sender'}'s row was not installed",
                {
                    "local_id": local_id,
                    "origin": str(recorded.get("origin") or ""),
                    "code": CONFLICT_OTHER_ORIGIN,
                },
            ),
            "",
        )
    same_row = str(recorded.get("id") or "") in ("", local_id)
    if untouched:
        if kind == "agent" and local_id and not same_row:
            return (
                _conflict(
                    kind,
                    name,
                    "the row recorded for that name is no longer the one on disk, so nothing "
                    "was overwritten",
                    {"local_id": local_id, "code": CONFLICT_OWN},
                ),
                "",
            )
        return None, ""
    if held == incoming:
        # HEAL: the text here already IS the origin's and only the record is stale
        # (somebody typed the same change in, or the hub delivered it to both). The
        # record is corrected so the next edit at home is an ordinary update. No
        # file is written and nothing is backed up, because nothing is replaced.
        #
        # ONLY UNDER THE TWO RULES A REPLACEMENT NEEDS (below), because this decides the
        # next one: a corrected record says "nobody changed this here", and the next
        # update then replaces the text without keeping it.
        if not (same_row and mirror_authority.accepts_from(root, claim)[0]):
            return {"outcome": "unchanged"}, ""
        entry = {**recorded, "id": local_id, "digest": incoming, "at": time.time()}
        entry.pop("held", None)
        _index_rows_mut(index, f"{kind}s")[name] = entry
        return {"outcome": "unchanged", "index_dirty": True}, ""

    def kept(code: str) -> tuple[dict[str, Any], str]:
        return (
            _conflict(
                kind,
                name,
                "the copy of that name here has local edits, so it was not overwritten",
                {"local_id": local_id, "code": code},
            ),
            "",
        )

    if not same_row:
        # Deleted and made again HERE under the mirrored name: the record describes a
        # row that is gone, so this one is authored here, not a changed mirror.
        return kept(CONFLICT_OWN)
    accepted, _why = mirror_authority.accepts_from(root, claim)
    if not accepted:
        return kept(CONFLICT_EDITED)
    try:
        backup_id = _keep_local_version(
            root, kind=kind, local_id=local_id, held=held, recorded=recorded, origin=origin
        )
    except Exception:  # noqa: BLE001 — no copy kept means nothing may be replaced
        logger.warning(
            "definitions: could not back up %s %r, so the update from %s was not installed",
            kind,
            name,
            origin,
            exc_info=True,
        )
        return kept(CONFLICT_BACKUP_FAILED)
    # Noted BEFORE the write: if the write then fails, the retry finds this backup
    # by its content and reuses it instead of leaving one behind per attempt.
    _index_rows_mut(index, f"{kind}s")[name] = {
        **recorded,
        "superseded": {"backup_id": backup_id, "at": time.time()},
    }
    return None, backup_id


def _write_failure(exc: BaseException) -> str:
    """Why a write failed, in words that are the same on every retry and name no path.

    The registries wrap the ``OSError`` and quote the temporary file it was about,
    which is a new name each time and means nothing on another device. The full text
    stays in this device's debug log.
    """
    cause: BaseException | None = exc
    while cause is not None:
        if isinstance(cause, OSError):
            why = os.strerror(cause.errno) if cause.errno else type(cause).__name__
            return f"it could not be saved there: {why}"
        cause = cause.__cause__ or cause.__context__
    text = " ".join(str(exc).split())
    if isinstance(exc, ValueError) and text and "/" not in text and "\\" not in text:
        return f"it could not be saved there: {text[:MAX_PEER_TEXT_CHARS]}"
    return f"it could not be saved there ({type(exc).__name__})"


def _is_mirrored_text(recorded: Mapping[str, Any], digest: str) -> bool:
    """Is the row on disk what the mirror last wrote here, unchanged since?

    ``held`` exists only when the row reads back differently from what was sent:
    this device had to keep another id (an id already taken here, or a name the
    origin deleted and made again). Without it such a row looks edited forever and
    would be backed up and rewritten on every tick.
    """
    return bool(digest) and digest in (
        str(recorded.get("digest") or ""),
        str(recorded.get("held") or ""),
    )


def _keep_local_version(
    root: Path, *, kind: str, local_id: str, held: str, recorded: Mapping[str, Any], origin: str
) -> str:
    """Save the row on disk in the account-save backup format; its id, or raise.

    THE SAME TEXT IS KEPT ONCE. When the last kept version of this row is what is
    on disk again (a revert here, a failed write retried, another writer putting its
    text back), that backup is reused, so a repeating cause cannot fill the disk.
    """
    from local_operator.profile_scope import (
        definition_backup_payload,
        load_profile_backup,
        mesh_backup_home,
        save_profile_backup,
    )

    payload = definition_backup_payload(root, kind, local_id, authorized_by=f"mesh-mirror:{origin}")
    # The revision covers the fields a person authors; the digest covers every field
    # the mirror carries. Both have to match for the kept copy to be this row.
    payload["mirrored_digest"] = held
    if kind == "agent":
        # An account save never touches the provider or the sampling settings, so its
        # revert does not either. The mirror replaces them, so the revert of THIS
        # backup has to put them back (``agent_tool._op_revert`` reads the list).
        payload["replaced_fields"] = list(AGENT_DEFINITION_FIELDS)
    home = mesh_backup_home(root)
    prior_id = _superseded_backup_id(recorded)
    prior = load_profile_backup(home, prior_id) if prior_id else None
    if prior is not None and all(
        prior.get(key) == payload[key] for key in ("id", "base_revision", "mirrored_digest")
    ):
        return prior_id
    backup_id = save_profile_backup(home, payload)
    if not backup_id or load_profile_backup(home, backup_id) is None:
        raise OSError("the backup could not be read back")
    return backup_id


def _superseded_backup_id(recorded: Mapping[str, Any] | None) -> str:
    note = recorded.get("superseded") if recorded is not None else None
    return str(note.get("backup_id") or "") if isinstance(note, Mapping) else ""


def _record_mirror(
    root: Path,
    row: Mapping[str, Any],
    *,
    kind: str,
    row_id: str,
    origin: str,
    index: dict[str, Any],
    replaced: bool,
    read_back: Callable[[], Mapping[str, Any] | None],
) -> None:
    """Record what was just written here, and keep the last backup revertable.

    ``held`` IS A STATEMENT ABOUT THE DISK, so it is written only when the row reads
    back as the sent one in everything but its id and creation date. Recording
    whatever was there would call other text "what the mirror wrote", and the next
    update would replace that text without keeping it.

    THE BACKUP'S ``saved_revision`` FOLLOWS THE MIRROR. A revert refuses a row that
    moved since the save it undoes, and every later update from the origin moves it,
    so without this the state command would name a backup nothing accepts.
    """
    name = str(row["name"])
    rows = _index_rows_mut(index, f"{kind}s")
    before = rows.get(name)
    entry: dict[str, Any] = {
        "origin": origin,
        "id": row_id,
        "digest": digest_of(row),
        "name": name,
        "at": time.time(),
    }
    backup_id = _superseded_backup_id(before) if replaced and isinstance(before, Mapping) else ""
    if backup_id and isinstance(before, Mapping):
        entry["superseded"] = before["superseded"]
        try:
            from local_operator.profile_scope import (
                definition_revision_on_disk,
                mesh_backup_home,
                update_profile_backup,
            )

            update_profile_backup(
                mesh_backup_home(root),
                backup_id,
                saved_revision=definition_revision_on_disk(root, kind, row_id),
            )
        except Exception:  # noqa: BLE001 — the row landed and its old text is kept
            logger.warning(
                "definitions: backup %s of %s %r is kept but cannot be reverted to",
                backup_id,
                kind,
                name,
                exc_info=True,
            )
    landed = read_back()
    if landed is not None and _same_but_identity(landed, row):
        held = digest_of(landed)
        if held != entry["digest"]:
            entry["held"] = held
    rows[name] = entry


def _same_but_identity(landed: Mapping[str, Any], sent: Mapping[str, Any]) -> bool:
    """Equal in every field except the ones that name the row rather than define it."""
    identity = ("id", "origin_id", "created_date")

    def text(row: Mapping[str, Any]) -> str:
        return canonical({key: value for key, value in row.items() if key not in identity})

    return text(landed) == text(sent)


def _apply_agent(
    root: Path, row: Mapping[str, Any], origin: str, index: dict[str, Any], *, claim: Any = None
) -> dict[str, Any]:
    """Install or update ONE mirrored agent, holding this root's definition lock.

    The cross-process WRITER lock is held too: judging a row, backing it up and
    replacing it must see one version of it, and a session's own agent/team save
    runs in another process, where :func:`definition_lock` does not reach.
    """
    with definition_lock(root), definition_writer_lock(root):
        return _apply_agent_locked(root, row, origin, index, claim=claim)


def _agent_row_here(registry: Any, name: str) -> tuple[Any, dict[str, Any] | None]:
    """``(registry row, bundle row)`` this device holds under ``name``."""
    local = registry.get_agent_by_name(name)
    if local is None:
        return None, None
    try:
        prompt = registry.get_agent_system_prompt(str(getattr(local, "id", "") or "")) or ""
    except Exception:  # noqa: BLE001 — an unreadable prompt reads as empty
        prompt = ""
    return local, _agent_row_from_bundle(_agent_row_from_agent(local, prompt))


def _apply_agent_locked(
    root: Path, row: Mapping[str, Any], origin: str, index: dict[str, Any], *, claim: Any = None
) -> dict[str, Any]:
    """``_apply_agent``'s body.

    THE CALLER HOLDS THIS ROOT'S DEFINITION LOCK. Both this row helper and
    ``_apply_team`` take it themselves rather than relying on ``apply_bundle`` to
    remember: the invariant is "every write to this root's definitions holds the
    lock", and a repair verb that calls a helper directly must inherit it. That
    nested take is exactly what the lock's re-entrancy is for.
    """
    from local_operator.agents import (
        AgentData,
        AgentEditFields,
        AgentRegistry,
        validate_agent_id,
    )

    name = str(row["name"])
    registry = AgentRegistry(root)
    local, current = _agent_row_here(registry, name)
    # The display label is LOCAL-ONLY and deliberately OFF the wire (see
    # AGENT_DEFINITION_FIELDS): a label is this device's display metadata, and
    # carrying it would re-shape every mirror's recorded digest so an unchanged
    # bundle reported a false local-edits conflict. The rebuild below must
    # therefore carry the EXISTING row's own label -- reading it from ``fields``
    # would always be "" (it is not sent) and re-deriving a fresh row would
    # silently discard the operator's retitle on every apply. A brand-new mirror
    # has none, so "" derives from the name, which is correct.
    local_label = str(getattr(local, "label", "") or "") if local is not None else ""
    local_id = str(getattr(local, "id", "") or "") if local is not None else ""
    outcome, backup_id = _judge_local_row(
        root,
        row,
        kind="agent",
        local_id=local_id,
        current=current,
        origin=origin,
        index=index,
        claim=claim,
    )
    if outcome is not None:
        return outcome

    # A DELETED MIRROR IS RE-INSTALLED, with no backup, and the asymmetry with a
    # changed one is deliberate. A CHANGED copy holds text that exists nowhere else, so
    # it is kept first or not replaced; a DELETION removed this device's copy of a definition whose
    # owner is the sending device, so there is nothing of the operator's to lose — and
    # the sync's whole job is that the name RESOLVES here, which is what the create
    # that triggered it asked for. A cleanup on the peer therefore does not leave a
    # name permanently unresolvable, which is the dead end a blanket refusal would
    # create (there is no verb that clears an index entry).
    fields = dict(row.get("fields") or {})
    agent_id = local_id or str(row.get("origin_id") or "")
    if agent_id and not local_id:
        # THE ID CAME OFF THE WIRE AND IT IS A DIRECTORY NAME. ``save_agent`` joins
        # it onto ``agents_dir`` with ``mkdir(parents=True)``, so an id the SENDER
        # chose is a write anywhere this user can write: reproduced over a real link,
        # ``"../../../../escaped-agent"`` landed a complete agent directory four
        # levels above ``agents/`` — with a sender-controlled ``system_prompt.md`` —
        # while the reply said it had installed an agent. Refused here, at the
        # boundary that read it, so the reason names the row and nothing is created.
        # ``AgentData`` validates the id too (``agents.validate_agent_id``); this is
        # the second application, because the field validator runs deep inside a
        # constructor this function would otherwise have to trust.
        try:
            validate_agent_id(agent_id)
        except ValueError as exc:
            return {
                "outcome": "refused",
                "extra": {"reason": f"its id is not usable as one: {exc}"},
            }
    if agent_id and registry_has_id(registry, agent_id) and not local_id:
        # The origin's id is taken here by another row: install under a fresh id
        # rather than overwrite a stranger. Name resolution is by name, so the
        # definition still resolves — only the id differs, and the index records
        # which one this device holds.
        agent_id = ""
    if agent_id:
        registry.save_agent(
            AgentData(
                id=agent_id,
                name=name,
                # The EXISTING row's label (see ``local_label`` above); a label
                # is never on the wire, and an empty one re-derives in
                # ``save_agent``.
                label=local_label,
                # The picture is local-only for ``label``'s reason (never on the
                # wire), so a mirror update keeps the row's OWN picture -- a peer
                # cannot set, replace or clear it. None for a fresh install.
                avatar=getattr(local, "avatar", None),
                # Like the label, the receiving operator's own routing choice
                # is not a wire field and must survive successive mirror writes.
                suggested_model=getattr(local, "suggested_model", ""),
                suggested_effort=getattr(local, "suggested_effort", ""),
                created_date=_parse_iso(row.get("created_date")),
                version=str(getattr(local, "version", "") or _local_version()),
                hosting=str(fields.get("hosting") or ""),
                model=str(fields.get("model") or ""),
                description=str(fields.get("description") or ""),
                tags=[str(item) for item in (fields.get("tags") or [])],
                categories=[str(item) for item in (fields.get("categories") or [])],
                temperature=fields.get("temperature"),
                top_p=fields.get("top_p"),
                top_k=fields.get("top_k"),
                max_tokens=fields.get("max_tokens"),
                stop=fields.get("stop"),
                frequency_penalty=fields.get("frequency_penalty"),
                presence_penalty=fields.get("presence_penalty"),
                seed=fields.get("seed"),
                current_working_directory=str(
                    getattr(local, "current_working_directory", "") or _portable_cwd()
                ),
                # SPELLED OUT, AND EMPTY ON PURPOSE. ``AgentData`` declares these as
                # stored fields whose values belong to a ROW's own history: a mirror
                # must not inherit the origin's last message or its security context
                # (that field names the hosts and tenants an agent's code may touch —
                # see the module docstring's exclusion list). A security prompt set
                # HERE stays: it narrows what runs on this device, and neither the
                # wire nor a revert could put it back.
                security_prompt=str(getattr(local, "security_prompt", "") or ""),
                last_message="",
                last_message_datetime=datetime.now(timezone.utc),
            )
        )
    else:
        created = registry.create_agent(
            AgentEditFields(
                name=name,
                # A create branch means no local row exists, so there is no
                # stored label to carry: "" reads as "derive" on the create path
                # (AgentEditFields.label's reset spelling).
                label="",
                hosting=str(fields.get("hosting") or ""),
                model=str(fields.get("model") or ""),
                description=str(fields.get("description") or ""),
                tags=[str(item) for item in (fields.get("tags") or [])],
                categories=[str(item) for item in (fields.get("categories") or [])],
                temperature=fields.get("temperature"),
                top_p=fields.get("top_p"),
                top_k=fields.get("top_k"),
                max_tokens=fields.get("max_tokens"),
                stop=fields.get("stop"),
                frequency_penalty=fields.get("frequency_penalty"),
                presence_penalty=fields.get("presence_penalty"),
                seed=fields.get("seed"),
                # Spelled out (as every other caller of this model does) rather than
                # left to the field defaults: a mirror's security context is its OWN,
                # and its row starts with no history.
                security_prompt=None,
                last_message=None,
                current_working_directory=None,
            )
        )
        agent_id = str(created.id)
    registry.set_agent_system_prompt(agent_id, str(row.get("system_prompt") or ""))
    _record_mirror(
        root,
        row,
        kind="agent",
        row_id=agent_id,
        origin=origin,
        index=index,
        replaced=current is not None,
        read_back=lambda: _agent_row_here(AgentRegistry(root), name)[1],
    )
    return {
        "outcome": "updated" if current is not None else "installed",
        "extra": {"id": agent_id},
        **({"backup_id": backup_id} if backup_id else {}),
    }


def registry_has_id(registry: Any, agent_id: str) -> bool:
    """Is this id already taken HERE, in any letter case?

    ``KeyError`` is the registry's own not-found.

    Narrowed from ``except (KeyError, Exception)`` — which is just ``except
    Exception`` — because a REGISTRY FAULT (an unreadable ``agents_dir``, a row that
    will not parse) used to read as "the id is free": a mirror was then installed
    over a row this device could not see. A fault propagates now and is reported as
    that row's refusal, which is the honest answer to "I could not tell whether this
    id is taken".
    """
    try:
        registry.get_agent(agent_id)
    except KeyError:
        folder = getattr(registry, "agents_dir", None)
        return folder is not None and _id_in_use(Path(folder), agent_id)
    return True


def _id_in_use(folder: Path, row_id: str) -> bool:
    """Does a row directory under ``folder`` already answer to ``row_id``?

    The id IS the directory name, and the usual macOS and Windows filesystems ignore
    case: writing ``AB`` beside ``ab`` lands in the same row. Read from the directory
    rather than the registry so a row this build cannot parse still counts.
    """
    wanted = row_id.casefold()
    try:
        return any(name.casefold() == wanted for name in os.listdir(folder))
    except FileNotFoundError:
        return False


def _index_rows_mut(index: dict[str, Any], kind: str) -> dict[str, Any]:
    rows = index.get(kind)
    if not isinstance(rows, dict):
        rows = {}
        index[kind] = rows
    return rows


def _local_version() -> str:
    try:
        from importlib.metadata import version

        return str(version("local-operator"))
    except Exception:  # noqa: BLE001 — a missing build stamp is not a refusal
        return ""


def _portable_cwd() -> str:
    from local_operator.paths import default_agent_cwd

    return default_agent_cwd()


def _apply_team(
    root: Path, row: Mapping[str, Any], origin: str, index: dict[str, Any], *, claim: Any = None
) -> dict[str, Any]:
    """Install or update ONE mirrored team. Both locks, for :func:`_apply_agent`'s reason."""
    with definition_lock(root), definition_writer_lock(root):
        return _apply_team_locked(root, row, origin, index, claim=claim)


def _team_row_here(registry: Any, name: str) -> tuple[Any, dict[str, Any] | None]:
    """``(registry row, bundle row)`` this device holds under ``name``."""
    local = registry.get_team_by_name(name)
    if local is None:
        return None, None
    return local, _team_row_from_bundle(_team_row_from_team(local))


def _apply_team_locked(
    root: Path, row: Mapping[str, Any], origin: str, index: dict[str, Any], *, claim: Any = None
) -> dict[str, Any]:
    """``_apply_team``'s body.

    The caller holds this root's definition lock; see ``_apply_agent_locked`` for why
    the helper takes it again rather than trusting the entry point to have done it.
    """
    from local_operator.teams import Team, TeamEditFields, TeamMember, TeamRegistry

    name = str(row["name"])
    registry = TeamRegistry(root)
    local, current = _team_row_here(registry, name)
    local_id = str(getattr(local, "id", "") or "") if local is not None else ""
    outcome, backup_id = _judge_local_row(
        root,
        row,
        kind="team",
        local_id=local_id,
        current=current,
        origin=origin,
        index=index,
        claim=claim,
    )
    if outcome is not None:
        return outcome

    # See the note at the same place in ``_apply_agent``: a deleted mirror is
    # re-installed on purpose (nothing of the operator's is lost), while a changed one
    # is backed up first or not replaced.
    members = [
        TeamMember(
            role=str(item.get("role") or ""),
            count=int(item.get("count") or 1),
            kind=str(item.get("kind") or "agent"),  # type: ignore[arg-type]
        )
        for item in (row.get("members") or [])
        if str(item.get("role") or "")
    ]
    fields = TeamEditFields(
        name=name,
        description=str(row.get("description") or ""),
        manager=str(row.get("manager") or "manager"),
        members=members,
        instructions=str(row.get("instructions") or ""),
        project=str(row.get("project") or ""),
    )
    if local_id:
        # THE UPDATE PATH IS ``update_team``, and that is not a preference: the
        # briefs of a transported copy read as "" and ``save_team`` hydrates an
        # unloaded row FROM DISK under the R2-1 rule, which would overwrite the
        # incoming briefs with the ones already here. ``update_team`` hydrates
        # first and then applies explicit values, which is exactly "set both
        # briefs to what the author wrote".
        team = registry.update_team(local_id, fields)
    else:
        created = registry.create_team(fields)
        team_id = str(row.get("id") or "")
        if team_id and team_id != created.id and not _id_in_use(registry.teams_dir, team_id):
            # Keep the AUTHOR's id so both devices address one row by the same id,
            # unless a row here already has it: saving under it would rename that row
            # and keep its text. This one then stays under the id minted above.
            # A create mints its own, so the row is re-saved under the origin's id
            # and the minted one removed — done through the registry's own verbs,
            # never by touching ``teams/`` here.
            registry.delete_team(created.id)
            team = registry.save_team(
                Team(
                    id=team_id,
                    name=name,
                    created_date=_parse_iso(row.get("created_date")),
                    description=str(row.get("description") or ""),
                    manager=str(row.get("manager") or "manager"),
                    members=members,
                    instructions=str(row.get("instructions") or ""),
                    project=str(row.get("project") or ""),
                )
            )
        else:
            team = created
    _record_mirror(
        root,
        row,
        kind="team",
        row_id=str(team.id),
        origin=origin,
        index=index,
        replaced=current is not None,
        read_back=lambda: _team_row_here(TeamRegistry(root), name)[1],
    )
    return {
        "outcome": "updated" if current is not None else "installed",
        "extra": {"id": str(team.id)},
        **({"backup_id": backup_id} if backup_id else {}),
    }


# ---------------------------------------------------------------------------
# The receiver's answer: what do you already hold?
# ---------------------------------------------------------------------------


def definition_state(
    root: Path,
    *,
    names: Mapping[str, Iterable[str]] | None = None,
    include_tier_models: bool = False,
) -> dict[str, Any]:
    """A digest manifest of the definitions THIS device holds.

    The sender's input: it is cheaper and far more honest than pushing a bundle
    and reading a summary, because it lets the sender see that the peer already
    holds an equal revision (idempotence without a write) and that it holds a
    DIFFERENT one (a conflict to report rather than a row to clobber).

    ``include_tier_models`` is for the LOCAL ``lop network definitions state``
    only. The default is the wire shape (the ``state`` phase answers every admin
    peer that asks, on every cadence tick): the tier values stay home. They are
    read off disk unvalidated, so a value the push itself withholds as
    credential-shaped would otherwise leave this device in the reply, and no
    sender reads them (``_tiers_to_send`` uses digest/status/conflict/authority).
    """
    agents = {str(row["name"]): digest_of(row) for row in _read_agents(root)}
    teams = {str(row["name"]): digest_of(row) for row in _read_teams(root)}
    if names is not None:
        # STRICT PER KIND, like ``local_bundle``: the sender always names both keys, and
        # "no teams" is one of the answers it can give.
        wanted_agents, wanted_teams = expand_named_teams(root, names)
        agents = {name: value for name, value in agents.items() if name.casefold() in wanted_agents}
        teams = {name: value for name, value in teams.items() if name.casefold() in wanted_teams}
    # Always present, whatever ``names`` says: its PRESENCE is also how a sender
    # knows this build understands the singleton (an older peer's reply lacks the
    # key, and the sender then never sends it \u2014 no 64k re-send every tick to a
    # device that would drop it unread).
    return {
        "agents": agents,
        "teams": teams,
        OPERATOR_INSTRUCTIONS_KIND: operator_instructions_state(root),
        # ADDITIVE: the failover routing mirror (``routing_sync``). Its presence is
        # how a sender knows this build can hold it; an older peer omits it.
        routing_sync.ROUTING_KIND: routing_sync.routing_state(root),
        # Same presence contract: an older peer's reply lacks it and is never sent it.
        # ``authority`` rides here, not in ``subagent_tiers_state``: readiness reads
        # that state too, and has no use for a signer probe.
        SUBAGENT_TIERS_KIND: {
            **{
                key: value
                for key, value in subagent_tiers_state(root).items()
                if include_tier_models or key != "models"
            },
            "authority": mirror_authority.state_fact(root),
        },
    }


# ---------------------------------------------------------------------------
# Pushing
# ---------------------------------------------------------------------------


def _push_follow_proofs(server: "RelayServer", link: Any) -> None:
    """Team follow slice 1B: deliver this HEAD's signed proofs, separately from rows.

    Runs on every reconcile (create, ``definitions_sync`` and the cadence), so an
    ordinary save reaches enrolled homes with no gesture. Best effort and
    isolated: an older peer refuses the unknown phase, and nothing here changes
    the row push's result. Code switch off: no request, no import.
    """
    from local_operator.teams import _TEAM_FOLLOW_PUBLICATION_ENABLED

    if not _TEAM_FOLLOW_PUBLICATION_ENABLED:
        return
    from local_operator.network import team_follow_adoption as follow

    try:
        follow.push(link, server._next_relay_req, server.root, PUSH_TIMEOUT_S)  # noqa: SLF001
    except Exception:  # noqa: BLE001 — proof delivery never fails the row push
        logger.debug("definitions: team follow proof push failed", exc_info=True)


def push_to_peer(
    server: "RelayServer", device_id: str, *, names: Mapping[str, Iterable[str]] | None = None
) -> dict[str, Any]:
    """Reconcile this device's definitions onto ``device_id``.

    Idempotent by construction: the peer's ``state`` decides what is actually
    sent, so a peer that already holds every row costs one round trip and writes
    nothing. Called from three places — the create path (before the create frame,
    so a name resolves), the local ``definitions_sync`` verb, and the cadence.
    """
    link = server._ensure_link(device_id)  # noqa: SLF001 — the one dial seam
    if link is not None:
        _push_follow_proofs(server, link)
    if link is None:
        label = server._member_name(device_id) or device_id  # noqa: SLF001 — the mesh's own name
        return {
            "ok": False,
            "code": "unreachable",
            "message": f"{label} is not answering right now, so its definitions were not synced",
            "device_id": device_id,
        }
    try:
        state = link.request(
            {
                "op": "net_definitions",
                "req": server._next_relay_req(),
                "locality": "remote",
                "phase": "state",
                **({"names": {k: sorted(v) for k, v in names.items()}} if names else {}),
            },  # noqa: SLF001
            timeout=PUSH_TIMEOUT_S,
        )
    except Exception as exc:  # noqa: BLE001 — a probe failure is reported, not raised
        return {"ok": False, "code": "state_failed", "message": str(exc), "device_id": device_id}
    if state is None:
        # A NO-ANSWER IS NOT A REFUSAL (review round 1, Q-1). ``link.request``
        # returning None is a timeout or a dead-link send — nobody answered —
        # and its old collapse into the ``refused`` default below filed it with
        # the ANSWERED refusals, which PARK the member for
        # REFUSED_MIN_INTERVAL_S (1800 s) with no retry and no log line: one
        # blip against a frozen member starved the whole cadence (live repro:
        # 240 s of zero contacts after one unanswered push; a clean re-drive
        # caught up in 1 s). ``no_answer`` is deliberately NOT a policy code,
        # so it retries on the next tick exactly like ``unreachable``; the
        # ``refused`` default below stays for the codeless ANSWERED case its
        # comment describes.
        return {
            "ok": False,
            "code": "no_answer",
            "message": "that device did not answer (a timeout or a closed link); "
            "its definitions will be retried",
            "device_id": device_id,
        }
    if not isinstance(state, dict) or state.get("op") == "error":
        detail = state if isinstance(state, dict) else {}
        return {
            "ok": False,
            # A PEER THAT ANSWERED IS NOT A PEER THAT DID NOT (Q-R1-3). The authoriser's
            # refusals are deliberately CODELESS on the wire (a remote peer is never told
            # which guard fired — see ``wire.refusal_frame``), so this used to report the
            # same ``state_failed`` for "this member refused the op" and for "nothing came
            # back", and the cadence could not tell a policy answer that can never change
            # from a transport failure that might clear in a second. It retried both on
            # the 15 s failure floor, forever: measured at 240 refused op rows an hour
            # against one paired ``drive`` member (QA round 1, Q-R1-3).
            "code": str(detail.get("code") or "refused"),
            "message": str(
                detail.get("message") or "that device did not answer with its definitions"
            ),
            "device_id": device_id,
        }
    detail_in = state.get("detail")
    remote: dict[str, Any] = detail_in if isinstance(detail_in, dict) else {}
    agents_in = remote.get("agents")
    remote_agents: dict[str, Any] = agents_in if isinstance(agents_in, dict) else {}
    teams_in = remote.get("teams")
    remote_teams: dict[str, Any] = teams_in if isinstance(teams_in, dict) else {}

    bundle = local_bundle(server.root, names=names)
    kept_back: list[str] = []
    if names is None:
        # NEVER OFFER A ROW BACK TO THE DEVICE IT CAME FROM. A mirror whose text moved
        # here reads as authored (``authored_locally``), so the cadence offered it to
        # its own author, who refused it and logged a conflict once a minute. A NAMED
        # push still offers it: a create relies on that answer to refuse running a
        # revision the user did not choose.
        kept_back = _drop_rows_mirrored_from(server.root, bundle, device_id)
    missing_agents = [
        row for row in bundle["agents"] if remote_agents.get(str(row["name"])) != digest_of(row)
    ]
    missing_teams = [
        row for row in bundle["teams"] if remote_teams.get(str(row["name"])) != digest_of(row)
    ]
    instructions_out, instructions_report = _instructions_to_send(bundle, remote)
    # Failover routing is read HERE, not in ``local_bundle``: it is not a named
    # definition a create pins, and keeping it out of the bundle digest leaves the
    # create path's ``expect`` contract untouched. The cadence calls this every
    # STATE_MIN_INTERVAL_S per reachable member, so an edited chain still reaches
    # a node within about a minute.
    routing_out, routing_report = routing_sync.to_send(
        routing_sync.local_row(server.root),
        remote,
        origin=str(bundle.get("origin_device") or ""),
        root=server.root,
    )
    tiers_out, tiers_report = _tiers_to_send(bundle, remote, root=server.root)
    peer_label = _peer_sentence(server, device_id)
    kept_back_note = (
        f" ({', '.join(kept_back)} came from that device and changed here; changes are "
        "made there, so they were not sent)"
        if kept_back
        else ""
    )
    if (
        not missing_agents
        and not missing_teams
        and instructions_out is None
        and routing_out is None
        and tiers_out is None
    ):
        _attach_instructions_notice(instructions_report, peer_label=peer_label)
        _attach_tiers_notice(tiers_report, peer_label=peer_label)
        if names is None:
            note_refusals(server.root, device_id, peer_label=peer_label, rows=())
        return {
            "ok": True,
            "code": "in_sync",
            "message": self_sentence(server) + " and this device hold the same "
            # A refused instructions or tiers revision is not "the same
            # definitions" (Q-2, and Q-1 for the tiers): the agent/team rows are,
            # and the notice says the rest.
            + (
                "agent and team definitions"
                if "conflict" in (instructions_report.get("outcome"), tiers_report.get("outcome"))
                else "definitions"
            )
            + kept_back_note,
            "device_id": device_id,
            "pushed": False,
            "agents": {str(row["name"]): digest_of(row) for row in bundle["agents"]},
            "teams": {str(row["name"]): digest_of(row) for row in bundle["teams"]},
            "withheld": bundle.get("withheld") or [],
            OPERATOR_INSTRUCTIONS_KIND: instructions_report,
            routing_sync.ROUTING_KIND: routing_report,
            SUBAGENT_TIERS_KIND: tiers_report,
        }
    outbound = {
        "kind": BUNDLE_KIND,
        "version": BUNDLE_VERSION,
        "origin_device": bundle.get("origin_device") or "",
        "agents": missing_agents,
        "teams": missing_teams,
    }
    remote_tiers = remote.get(SUBAGENT_TIERS_KIND)
    remote_authority = remote_tiers.get("authority") if isinstance(remote_tiers, Mapping) else None
    if mirror_authority.may_send_to(server.root, remote_authority)[0]:
        # THE TIER ROW'S OWN CLAIM, for the agent and team rows (:data:`AUTHORITY_KEY`):
        # what lets the peer replace a copy of ours that changed there.
        outbound[AUTHORITY_KEY] = mirror_authority.claim(server.root)
    if instructions_out is not None:
        outbound[OPERATOR_INSTRUCTIONS_KIND] = instructions_out
    if routing_out is not None:
        outbound[routing_sync.ROUTING_KIND] = routing_out
    if tiers_out is not None:
        outbound[SUBAGENT_TIERS_KIND] = tiers_out
    try:
        reply = link.request(
            {
                "op": "net_definitions",
                "req": server._next_relay_req(),
                "locality": "remote",
                "phase": "apply",
                "bundle": outbound,
            },  # noqa: SLF001
            timeout=PUSH_TIMEOUT_S,
        )
    except Exception as exc:  # noqa: BLE001 — see above
        return {"ok": False, "code": "apply_failed", "message": str(exc), "device_id": device_id}
    if not isinstance(reply, dict) or reply.get("op") == "error":
        detail = reply if isinstance(reply, dict) else {}
        return {
            "ok": False,
            "code": str(detail.get("code") or "apply_failed"),
            "message": str(detail.get("message") or "that device refused the definitions"),
            "device_id": device_id,
        }
    summary_in = reply.get("detail")
    summary: dict[str, Any] = summary_in if isinstance(summary_in, dict) else {}
    conflicts = _answered_rows(summary.get("conflicts"), outbound)
    refused = _answered_rows(summary.get("refused"), outbound)
    # The singleton's outcome never enters ``ok``: see
    # ``_apply_operator_instructions_locked`` for why a node's own instructions are
    # a state to report rather than a failed push.
    if instructions_out is not None:
        answered = summary.get(OPERATOR_INSTRUCTIONS_KIND)
        instructions_report = (
            {
                "outcome": str(answered.get("outcome") or ""),
                **({"reason": str(answered["reason"])} if answered.get("reason") else {}),
                **({"code": str(answered["code"])} if answered.get("code") else {}),
            }
            if isinstance(answered, Mapping)
            else {"outcome": "no_answer"}
        )
    _attach_instructions_notice(instructions_report, peer_label=peer_label)
    if routing_out is not None:
        answered_routing = summary.get(routing_sync.ROUTING_KIND)
        routing_report = (
            {
                key: answered_routing[key]
                for key in ("outcome", "reason", "installed", "updated", "removed", "kept")
                if answered_routing.get(key)
            }
            if isinstance(answered_routing, Mapping)
            else {"outcome": "no_answer"}
        )
    if tiers_out is not None:
        # Like the instructions: the outcome is reported, never folded into ``ok``.
        answered_tiers = summary.get(SUBAGENT_TIERS_KIND)
        tiers_report = (
            {
                "outcome": str(answered_tiers.get("outcome") or ""),
                **(
                    {"reason": str(answered_tiers["reason"])}
                    if answered_tiers.get("reason")
                    else {}
                ),
                **({"code": str(answered_tiers["code"])} if answered_tiers.get("code") else {}),
            }
            if isinstance(answered_tiers, Mapping)
            else {"outcome": "no_answer"}
        )
    _attach_tiers_notice(tiers_report, peer_label=peer_label)
    if names is None:
        note_refusals(server.root, device_id, peer_label=peer_label, rows=[*conflicts, *refused])
    ok = not conflicts and not refused
    # WHAT WAS SENT, named by what actually moved (QA round 1, Q-2): a push that
    # carried only the instructions used to read "sent 0 agents and 0 team
    # definitions", which says nothing happened on exactly the push that did.
    sent: list[str] = []
    if missing_agents or missing_teams:
        sent.append(
            f"{len(missing_agents)} {'agent' if len(missing_agents) == 1 else 'agents'}"
            f" and {len(missing_teams)} team "
            f"{'definition' if len(missing_teams) == 1 else 'definitions'}"
        )
    if instructions_out is not None:
        sent.append("the custom instructions")
    if routing_out is not None:
        sent.append("the failover routing")
    if tiers_out is not None:
        sent.append("the subagent model tiers")
    return {
        "ok": ok,
        "code": "applied" if ok else "conflict",
        "message": (
            "sent " + " and ".join(sent) + kept_back_note
            if ok
            else "that device would not take every definition: "
            + "; ".join(
                row_conflict_notice(row, peer_label=peer_label) for row in conflicts + refused
            )
        ),
        "device_id": device_id,
        "pushed": True,
        "installed": summary.get("installed") or [],
        "updated": summary.get("updated") or [],
        "unchanged": summary.get("unchanged") or [],
        "superseded": _answered_rows(summary.get("superseded"), outbound),
        "conflicts": conflicts,
        "refused": refused,
        "withheld": bundle.get("withheld") or [],
        # The digests of what the peer now HOLDS, which the create frame pins as
        # ``expect``: a row that moves between this push and the create (a third
        # device) then refuses the create instead of running a revision the
        # requester did not reconcile.
        "agents": {str(row["name"]): digest_of(row) for row in bundle["agents"]},
        "teams": {str(row["name"]): digest_of(row) for row in bundle["teams"]},
        OPERATOR_INSTRUCTIONS_KIND: instructions_report,
        routing_sync.ROUTING_KIND: routing_report,
        SUBAGENT_TIERS_KIND: tiers_report,
    }


def _drop_rows_mirrored_from(root: Path, bundle: dict[str, Any], device_id: str) -> list[str]:
    """Take the rows ``device_id`` authored out of ``bundle``; their names, sorted."""
    index = read_index(root)
    dropped: list[str] = []
    for kind in ("agents", "teams"):
        rows = _index_rows(index, kind)
        kept = []
        for row in bundle.get(kind) or []:
            entry = rows.get(str(row.get("name") or ""))
            if isinstance(entry, Mapping) and str(entry.get("origin") or "") == device_id:
                dropped.append(f"{kind[:-1]} {str(row['name'])!r}")
            else:
                kept.append(row)
        bundle[kind] = kept
    return sorted(dropped)


def note_refusals(
    root: Path, device_id: str, *, peer_label: str, rows: Iterable[Mapping[str, Any]]
) -> None:
    """Keep what ``device_id`` refuses from here, and SAY each stuck row once.

    WHY: a refused row was retried for weeks with nobody told. The record is what
    ``lop network definitions state`` lists; the log line and the Notifications item
    are written when a row is first refused, and again only after the row was accepted
    in between. A changed ``code`` is logged and updates the item already there. On
    disk, so a relay restart does not repeat them. The CODE decides, never the reason: a
    reason can be worded differently on every retry (an older peer quotes a temporary
    file name). One peer causes at most one new item per :data:`NEW_ITEM_INTERVAL_S`.

    ``rows`` is a FULL push's answer, so a row missing from it is no longer refused.
    """
    from local_operator.network import definitions_inbox

    now: dict[str, dict[str, Any]] = {}
    for row in rows:
        kind = "team" if str(row.get("kind") or "") == "team" else "agent"
        name = str(row.get("name") or "")
        now[f"{kind}:{name}"] = {
            "kind": kind,
            "name": name,
            "code": str(row.get("code") or ""),
            "local_id": str(row.get("local_id") or ""),
            "reason": str(row.get("reason") or ""),
            "peer": peer_label,
        }
    try:
        with definition_lock(root):
            index = read_index(root)
            peers_in = index.get(PEER_REFUSALS_KEY)
            peers = dict(peers_in) if isinstance(peers_in, Mapping) else {}
            before = peers.get(device_id)
            before = before if isinstance(before, Mapping) else {}
            told_in = index.get(REFUSALS_TOLD_KEY)
            told = dict(told_in) if isinstance(told_in, Mapping) else {}
            fresh = []
            reworded: set[str] = set()
            for key, entry in now.items():
                old = before.get(key)
                item = str(old.get("item") or "") if isinstance(old, Mapping) else ""
                if isinstance(old, Mapping) and old.get("code") == entry["code"]:
                    now[key] = {**entry, "at": old.get("at"), "item": item}
                else:
                    now[key] = {**entry, "at": time.time(), "item": item}
                    fresh.append(entry)
                    reworded.add(item)
            if now != before:
                if now:
                    peers[device_id] = now
                else:
                    peers.pop(device_id, None)
                index[PEER_REFUSALS_KEY] = peers
                write_index(root, index)
    except OSError:
        logger.debug("definitions: could not keep the refused rows", exc_info=True)
        return
    for entry in fresh:
        logger.warning("definitions: %s", row_conflict_notice(entry, peer_label=peer_label))
    standing = {str(entry.get("item") or "") for entry in now.values()}
    for item in {str(old.get("item") or "") for old in before.values() if isinstance(old, Mapping)}:
        if item and item not in standing:
            definitions_inbox.clear(root, item)
    for item in sorted(reworded - {""}):
        rows_of = {key: entry for key, entry in now.items() if entry["item"] == item}
        definitions_inbox.tell(root, device_id, peer_label=peer_label, rows=rows_of, item=item)
    # Not only ``fresh``: a row whose item could not be written yet is tried again.
    untold = {key: entry for key, entry in now.items() if not entry["item"]}
    last = told.get(device_id)
    waited = time.time() - last if isinstance(last, (int, float)) else NEW_ITEM_INTERVAL_S
    # A negative wait is a clock that moved back, which must not silence this for good.
    if not untold or 0 <= waited < NEW_ITEM_INTERVAL_S:
        return
    item = definitions_inbox.tell(root, device_id, peer_label=peer_label, rows=untold)
    if not item:
        return
    try:
        with definition_lock(root):
            index = read_index(root)
            rows_in = (index.get(PEER_REFUSALS_KEY) or {}).get(device_id) or {}
            for key, entry in untold.items():
                if rows_in.get(key, {}).get("at") == entry["at"]:
                    rows_in[key]["item"] = item
            index[REFUSALS_TOLD_KEY] = {**told, device_id: time.time()}
            write_index(root, index)
    except OSError:
        logger.debug("definitions: could not note the inbox item", exc_info=True)


def _answered_rows(rows: Any, sent: Mapping[str, Any]) -> list[dict[str, Any]]:
    """The rows of a peer's answer that are about something ``sent`` offered it.

    The answer is another device's text, and it ends up in this device's record, log,
    command output and inbox. So a name that was not offered is dropped, the count and
    each text are bounded, and control characters go.
    """
    offered = {
        (kind[:-1], str(row.get("name") or ""))
        for kind in ("agents", "teams")
        for row in sent.get(kind) or []
    }
    kept: dict[tuple[str, str], dict[str, Any]] = {}
    for row in rows if isinstance(rows, list) else []:
        if not isinstance(row, Mapping):
            continue
        kind = "team" if str(row.get("kind") or "") == "team" else "agent"
        name = str(row.get("name") or "")
        if (kind, name) in offered and (kind, name) not in kept:
            texts = {
                key: _peer_text(row[key])
                for key in ("reason", "code", "local_id", "origin", "backup_id")
                if row.get(key)
            }
            if texts.get("code") not in KNOWN_CODES:
                texts.pop("code", None)
            kept[(kind, name)] = {"kind": kind, "name": name, **texts}
    return [kept[key] for key in sorted(kept)][:MAX_ANSWERED_ROWS]


def _peer_text(value: Any) -> str:
    """One bounded line of another device's text, without control or format characters."""
    # Cut before the per-character walk, so a huge value costs nothing.
    raw = str(value or "")[: MAX_PEER_TEXT_CHARS * 4]
    shown = "".join(
        " " if char.isspace() else char
        for char in raw
        if char.isspace() or not unicodedata.category(char).startswith("C")
    )
    return " ".join(shown.split())[:MAX_PEER_TEXT_CHARS]


def refusal_lines(root: Path) -> list[str]:
    """One sentence per definition of ours that a current member still refuses."""
    peers = read_index(root).get(PEER_REFUSALS_KEY)
    if not isinstance(peers, Mapping) or not peers:
        return []
    active = active_peer_ids(root)
    return [
        row_conflict_notice(entry, peer_label=str(entry.get("peer") or device_id))
        for device_id, rows in sorted(peers.items())
        if device_id in active and isinstance(rows, Mapping)
        for _key, entry in sorted(rows.items())
        if isinstance(entry, Mapping)
    ]


def active_peer_ids(root: Path) -> frozenset[str]:
    """Every other device that is an ACTIVE member of a network this one is in."""
    from local_operator.network import store

    return frozenset(
        member.device_id
        for record in store.list_networks(root)
        for member in record.active_members()
        if member.device_id != record.self_device_id
    )


def rows_kept_by_an_active_origin(root: Path) -> dict[tuple[str, str], str]:
    """``(kind, local id) -> origin device`` for rows a current member keeps up to date.

    For any OTHER automatic writer on this device (the hub subscription runner): a
    row in here already has its one writer. By id, not name, so a row deleted and
    made again here is this device's own. An origin that left the network keeps
    nothing up to date, so its rows are not listed.
    """
    index = read_index(root)
    if not any(_index_rows(index, kind) for kind in ("agents", "teams")):
        return {}
    active = active_peer_ids(root)
    return {
        (kind[:-1], str(entry.get("id") or "")): str(entry.get("origin") or "")
        for kind in ("agents", "teams")
        for entry in _index_rows(index, kind).values()
        if isinstance(entry, Mapping)
        and str(entry.get("id") or "")
        and str(entry.get("origin") or "") in active
    }


def replaced_versions(root: Path) -> dict[str, dict[str, dict[str, Any]]]:
    """Per kind and name: the version from here that a mirror update replaced.

    ``{"agents": {name: {"backup_id", "at"}}, "teams": ...}``, and only where the
    backup can still be reverted to: its file is there and carries the revision the
    replacing write left behind.
    """
    from local_operator.profile_scope import load_profile_backup, mesh_backup_home

    index = read_index(root)
    out: dict[str, dict[str, dict[str, Any]]] = {"agents": {}, "teams": {}}
    for kind, found in out.items():
        for name, entry in _index_rows(index, kind).items():
            backup_id = _superseded_backup_id(entry) if isinstance(entry, Mapping) else ""
            if not backup_id:
                continue
            backup = load_profile_backup(mesh_backup_home(root), backup_id)
            if backup is not None and backup.get("saved_revision"):
                found[str(name)] = {"backup_id": backup_id, "at": entry["superseded"].get("at")}
    return out


def _instructions_to_send(
    bundle: Mapping[str, Any], remote: Mapping[str, Any]
) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    """``(row to send or None, report)`` for the operator-instructions singleton.

    Sent only when it would change something: the peer understands the row (its
    state reply carries the key — an older build's does not, and gets nothing), its
    digest differs from ours, and it has not already refused THIS revision while it
    still holds its own copy. That last rule is what keeps the cadence from shipping
    up to 64k every tick to a node whose operator wrote their own instructions.
    """
    remote_in = remote.get(OPERATOR_INSTRUCTIONS_KIND)
    if not isinstance(remote_in, Mapping):
        return None, {"outcome": "unsupported"}
    withheld = str(bundle.get("operator_instructions_withheld") or "")
    if withheld:
        return None, {
            "outcome": "withheld",
            "reason": f"they are shaped like a credential ({withheld}), so they were not sent",
        }
    ours = bundle.get(OPERATOR_INSTRUCTIONS_KIND)
    if not isinstance(ours, Mapping):
        return None, {"outcome": "none"}
    digest = digest_of(ours)
    if str(remote_in.get("digest") or "") == digest:
        return None, {"outcome": "in_sync"}
    prior = remote_in.get("conflict")
    if (
        isinstance(prior, Mapping)
        and str(prior.get("offered") or "") == digest
        # A node whose file is now ABSENT gets it again: the refusal it recorded
        # was about a file that no longer exists.
        and str(remote_in.get("status") or "") != "absent"
    ):
        return None, {
            "outcome": "conflict",
            "reason": str(prior.get("reason") or ""),
            **({"code": str(prior["code"])} if prior.get("code") else {}),
        }
    return dict(ours), {"outcome": "sent"}


#: The instructions outcomes that mean the peer now holds (or deliberately needs)
#: nothing further from this push. ``unsupported`` is an older peer that cannot
#: hold them at all: not "an older copy", so a move notice must not claim one.
INSTRUCTIONS_SETTLED_OUTCOMES = frozenset(
    {"installed", "updated", "unchanged", "in_sync", "none", "unsupported"}
)


def instructions_conflict_notice(
    conflict: Mapping[str, Any], *, peer_label: str, sender_label: str = ""
) -> str:
    """The sentence, in the SENDER's voice, for a peer that kept its own instructions.

    WHY IT EXISTS (review round 1, R1-2; QA round 1, Q-2): the receiver's reason is
    written for the receiver ("this device has its own…"), so printed on the head
    it read as if the head were the one refusing, and it only ever showed in
    ``definitions state`` on the node. The operator acts on two facts: WHICH device
    kept its own copy, and how to get the head's rules there. One spelling, shared
    by the push CLI, the create and move receipts and the readiness row, so the
    remedy cannot drift between them. Informational everywhere it appears: a node's
    own instructions never fail a create, a move or readiness.

    ``conflict`` is a push report or a node's recorded conflict (``code`` +
    ``reason``); an older node's report carries no ``code`` and reads through its
    own reason.
    """
    code = str(conflict.get("code") or "")
    theirs = f"{sender_label}'s" if sender_label else "this device's"
    remedy = (
        f"delete or blank the custom instructions on {peer_label} (system_prompt.md in "
        f"its config directory) to receive {theirs}"
    )
    if code == "own":
        return (
            f"{peer_label} keeps its own custom instructions, so {theirs} were not "
            f"installed; {remedy}"
        )
    if code == "edited":
        return (
            f"{peer_label} keeps its own edited copy of the custom instructions, so {theirs} "
            f"update was not installed; {remedy}"
        )
    if code == "other_origin":
        return (
            f"{peer_label} keeps a copy of another device's custom instructions, so {theirs} "
            f"were not installed; {remedy}"
        )
    if code == "unreadable":
        return (
            f"{peer_label} could not read its own custom instructions file, so {theirs} "
            f"were not installed over it; {remedy}"
        )
    if code == "symlink":
        return (
            f"{peer_label}'s custom instructions are a link to another file, so {theirs} "
            "were not installed; replace the link with a file, or edit its target there"
        )
    reason = str(conflict.get("reason") or "it kept its own copy")
    return f"{peer_label} did not install {theirs} custom instructions ({reason})"


def _attach_instructions_notice(report: dict[str, Any], *, peer_label: str) -> None:
    """Stamp a push report's ``notice`` when the peer kept its own instructions."""
    if report.get("outcome") == "conflict":
        report["notice"] = instructions_conflict_notice(report, peer_label=peer_label)


def _attach_tiers_notice(report: dict[str, Any], *, peer_label: str) -> None:
    """Stamp a push report's ``notice`` when the peer kept its own tier map."""
    if report.get("outcome") == "conflict":
        report["notice"] = tiers_conflict_notice(report, peer_label=peer_label)


def _peer_sentence(server: "RelayServer", device_id: str) -> str:
    """The peer's member name for a sentence, falling back to its device id."""
    try:
        return server._member_name(device_id) or device_id  # noqa: SLF001 — the mesh's own name
    except Exception:  # noqa: BLE001 — a sentence must not raise
        return device_id


def self_sentence(server: "RelayServer") -> str:
    """The sender's own name, for a sentence a person reads."""
    try:
        return server._own_label()  # noqa: SLF001 — the mesh's own label
    except Exception:  # noqa: BLE001 — a sentence must not raise
        return "this device"


def _describe_rows(rows: Iterable[Mapping[str, Any]]) -> str:
    parts = []
    for row in rows:
        name = str(row.get("name") or "?")
        # ``shape`` is what a WITHHELD row carries instead of ``reason`` (the label the
        # credential table matched). Reading only ``reason`` printed "refused" beside a
        # name and hid the one fact the author needs to fix the row. The read stays IN
        # the rendered expression on purpose: ``test_reason_surfaces`` finds a raw
        # reason read by walking the nodes that build a line, so routing it through a
        # local would slip a peer's sentence past that guard.
        parts.append(
            f"{row.get('kind') or 'row'} {name!r} "
            f"({row.get('reason') or row.get('shape') or 'refused'})"
        )
    return "; ".join(parts) or "no reason given"


# ---------------------------------------------------------------------------
# The create path's half
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class BirthModel:
    """What the peer's runtime should be CONSTRUCTED on.

    A duck-typed stand-in for the desktop's birth sample: ``launch._spawn_runtime``
    reads exactly ``provider``, ``model_id`` and an optional ``reasoning_effort``
    and puts them in the child's environment, which is the only channel that
    reaches a runtime BEFORE its first provider call — and therefore the only one
    that can make the session's first turn run on the profile's model rather than
    switching to it after construction.
    """

    provider: str
    model_id: str
    reasoning_effort: str | None = None


@dataclass(frozen=True, slots=True)
class CreateIdentity:
    """The identity a create frame names, resolved on the device that will own it."""

    agent_name: str = ""
    agent_kind: str = ""
    agent_id: str = ""
    agent_digest: str = ""
    instructions_attachable: bool = False
    team_name: str = ""
    team_id: str = ""
    team_digest: str = ""
    birth: BirthModel | None = None
    #: The NAME of the definition the birth sample came from (the profile's display
    #: name, or a named row's name); ``""`` when nothing pinned a model at all.
    #: Carried because the receipt's "why was my --model dropped" sentence must
    #: name the real pinner: with both halves named the sample is the ROW's, and
    #: naming the profile there is the false attribution design round 1 (D1)
    #: refused. Deliberately NOT part of ``as_json`` — the reply payload's contract
    #: does not grow for an internal attribution fact.
    birth_owner: str = ""

    def as_json(self) -> dict[str, Any]:
        return {
            "agent": (
                {
                    "name": self.agent_name,
                    "kind": self.agent_kind,
                    "id": self.agent_id,
                    "digest": self.agent_digest,
                    # NAMED RATHER THAN IMPLIED. A legacy agent row that is neither
                    # a role nor a specialist cannot be attached to a running
                    # session, so its instructions do not reach the runtime while
                    # its routing (hosting/model) does. That half-application is
                    # reported rather than hidden: the alternative is a session
                    # that silently runs the default persona under the agent's name.
                    "instructions_attached": self.instructions_attachable,
                }
                if self.agent_name
                else None
            ),
            "team": (
                {"name": self.team_name, "id": self.team_id, "digest": self.team_digest}
                if self.team_name
                else None
            ),
        }


def resolve_create_identity(
    root: Path,
    *,
    profile: str = "",
    agent_name: str = "",
    agent_id: str = "",
    team_name: str = "",
    effort: str = "",
) -> tuple[CreateIdentity | None, str]:
    """Resolve a create's identity against THIS device's registries.

    Returns ``(identity, "")`` or ``(None, sentence)``. The sentence NAMES what is
    missing — which is the whole point of the function. A create that named an
    agent this device cannot resolve used to be indistinguishable from one that
    named nothing, and the difference the user cares about is exactly that: a
    session that runs the default agent under a profile's name is the wrong thing
    running under the right name.

    ``profile`` and ``agent_name``/``agent_id`` are the two halves of "who the
    session is" the local product has: an attachable persona (a role, a
    specialist or a packaged seed — ``/agent``'s vocabulary) and a legacy named
    agent row (``--agent NAME``'s vocabulary), which supplies the ROUTING (its
    model and hosting). Both are resolved here because both are carried on the
    frame — and they COMBINE when a create names both, exactly as the create's
    own comment promises ("the profile's instructions and the agent's
    routing"): the profile owns the instructions slot (one persona per session),
    the row contributes the birth sample, and a name the frame mentions must
    RESOLVE either way — a row this device cannot resolve is a refusal, never a
    silent drop. The sample's OWNER travels with it (``birth_owner``): the
    receipt's dropped-``--model`` sentence must name the definition that actually
    pinned the model, and with both halves named that is the row (D1).
    """
    from local_operator.agent_profiles import resolve_profile_or_specialist

    agent_kind = ""
    resolved_name = ""
    resolved_id = ""
    attachable = False
    digest = ""
    birth: BirthModel | None = None
    birth_owner = ""

    if profile:
        from local_operator.agents import AgentRegistry

        registry = AgentRegistry(root)
        complete = getattr(registry, "require_complete_metadata", None)
        if complete is not None:
            complete()
        kind, row, specialist_prompt, display = resolve_profile_or_specialist(
            profile, registry=registry
        )
        if kind is None:
            return None, (
                f"no role, specialist or packaged seed named {profile!r} on this device, so the "
                "session was not created; nothing was run under that name. Send its definition "
                f"first (from the device that has it: `lop network definitions push`), or name an "
                "agent this device holds."
            )
        agent_kind = kind
        resolved_name = display
        attachable = True
        if row is not None:
            resolved_id = str(getattr(row, "agent_id", "") or "")
            hosting = str(getattr(row, "hosting", "") or "")
            model = str(getattr(row, "model", "") or "")
            if hosting or model:
                birth = BirthModel(
                    provider=hosting, model_id=model, reasoning_effort=effort or None
                )
                birth_owner = resolved_name
            if resolved_id:
                digest = _agent_digest(root, resolved_name)
        elif kind == "specialist" and specialist_prompt is not None:
            digest = _agent_digest(root, resolved_name)
    # THE ROUTING HALF, RESOLVED EVEN BESIDE A PROFILE — this was an ``elif``,
    # and that dropped the row ENTIRELY whenever a profile was also named: the
    # row's routing (its whole documented contribution) never applied, a row
    # this device does not hold never refused, and the requesting half had
    # already PUSHED and PINNED the name — so the receipt listed it while
    # nothing of it ran. The frame's two halves are not alternatives; they are
    # the persona and the routing of one identity.
    if agent_name or agent_id:
        from local_operator.agents import AgentRegistry

        registry = AgentRegistry(root)
        row = None
        if agent_id:
            try:
                row = registry.get_agent(agent_id)
            except KeyError:
                row = None
        if row is None and agent_name:
            row = registry.get_agent_by_name(agent_name)
        if row is None:
            wanted = agent_id or agent_name
            return None, (
                f"no agent named {wanted!r} on this device, so the session was not created; "
                "nothing "
                "was run under that name. Send its definition first (from the device that has it: "
                "`lop network definitions push`)."
            )
        hosting = str(getattr(row, "hosting", "") or "")
        model = str(getattr(row, "model", "") or "")
        if not profile:
            # AGENT-ALONE: the row IS the identity — its name is what the session
            # runs under, and whether its instructions travel is the probe below.
            # Beside a profile neither of those applies: the profile owns the
            # instructions slot (one persona per session), so the row is its
            # routing and nothing else — the division of labour the create's own
            # comment states: "the profile's instructions and the agent's
            # routing".
            resolved_name = str(row.name)
            resolved_id = str(row.id)
            agent_kind = "agent"
            digest = _agent_digest(root, resolved_name)
            # Whether the row can carry its own instructions into a running session is
            # the product's question, not this module's: ``attach_agent_profile``
            # resolves roles and specialists only, and a legacy conversational row is
            # deliberately not attachable (an agent's private chat prompt must not be
            # pulled in by a coincidental name). Asking the ONE resolver rather than
            # re-deriving the rule here is what keeps the two answers equal.
            try:
                attach_kind, _row, prompt, _display = resolve_profile_or_specialist(
                    agent_name or resolved_name, registry=registry
                )
                attachable = attach_kind is not None and (
                    attach_kind == "specialist" or prompt is not None
                )
            except Exception:  # noqa: BLE001 — "cannot attach" is the safe answer
                attachable = False
        # THE ROW'S ROUTING WINS over a profile's own row model when both are
        # named: ``--agent`` is the explicit routing selector ("whose model and
        # hosting that device will use" — the network guide), while a profile's
        # row carrying a model is a convenience of its definition. But a HALF pair
        # (one field) must not replace a profile's pin — complete OR half (F6 /
        # QA row 9; F10): the missing half would fall to the device config and
        # silently swap the pin's other side, and completing it from the profile
        # would pair a provider with a model id present in NEITHER definition. So
        # the row takes the pin only as a complete pair, or as a half when the
        # profile pins nothing (no pin to keep, standing exactly as it does for
        # the row alone).
        if (hosting and model) or (birth is None and (hosting or model)):
            birth = BirthModel(provider=hosting, model_id=model, reasoning_effort=effort or None)
            birth_owner = str(row.name)

    team_id = ""
    team_digest = ""
    resolved_team = ""
    if team_name:
        from local_operator.teams import TeamRegistry

        try:
            team = TeamRegistry(root).get_team_by_name(team_name)
        except Exception:  # noqa: BLE001 — a damaged registry is "cannot resolve"
            team = None
        if team is None:
            return None, (
                f"no team named {team_name!r} on this device, so the session was not created; "
                "nothing was run under that name. Send its definition first (from the device that "
                "has it: `lop network definitions push`)."
            )
        resolved_team = str(team.name)
        team_id = str(team.id)
        team_digest = digest_of(_team_row_from_bundle(_team_row_from_team(team)))

    if not (profile or agent_name or agent_id or team_name):
        return (
            CreateIdentity(
                birth=BirthModel(provider="", model_id="", reasoning_effort=effort or None)
            ),
            "",
        )
    if effort and birth is not None:
        birth = BirthModel(
            provider=birth.provider, model_id=birth.model_id, reasoning_effort=effort
        )
    return (
        CreateIdentity(
            agent_name=resolved_name,
            agent_kind=agent_kind,
            agent_id=resolved_id,
            agent_digest=digest,
            instructions_attachable=attachable,
            team_name=resolved_team,
            team_id=team_id,
            team_digest=team_digest,
            birth=birth,
            birth_owner=birth_owner,
        ),
        "",
    )


def _agent_digest(root: Path, name: str) -> str:
    """The digest of the agent row this device currently holds, or ``""``."""
    for row in _read_agents(root):
        if str(row.get("name") or "") == name:
            return digest_of(row)
    return ""


def name_for_agent_id(root: Path, agent_id: str) -> str:
    """The NAME of the row ``agent_id`` names on THIS device, or ``""``.

    A create may name an agent by id alone, and the bundle selects by NAME (ids are
    per-device: ``_apply_agent`` installs a mirror under the ORIGIN's id only when it
    is free, so one definition can legitimately hold different ids on two devices). An
    id-only create therefore reconciled NOTHING and pinned NOTHING — the same hole as a
    failed push, with no report at all — so the id is resolved here, on the device that
    typed it, and its name joins the push's selector. An id this device does not hold
    resolves to ``""``: the caller refuses by name rather than sending a frame whose
    definition could resolve to that device's own copy.
    """
    for row in _read_agents(root):
        if str(row.get("origin_id") or "") == agent_id:
            return str(row.get("name") or "")
    return ""


def check_expected(
    root: Path, expect: Any, *, requester: str = "", here: str = "this device"
) -> str:
    """Compare a create frame's ``expect`` with what this device holds.

    ``expect`` is ``{"agents": {name: digest}, "teams": {...}}``: the revision the
    requester reconciled a moment ago. A mismatch is refused rather than run,
    because the whole point of carrying a definition is that the user chose it —
    a third device pushing a newer row in between must not silently change what
    their session runs.

    A ROW THAT HAD TO KEEP ANOTHER ID STILL AGREES. Made again on the requester, or
    renamed there while its old id is in use here, a row can never hash to the pin;
    the record says it IS that revision (``digest``) and what it looks like on this
    disk (``held``), and both have to match.

    Returns ``""`` when it agrees, or the sentence naming the disagreement and what
    ends it. ``here`` is this device's own name: the sentence is read on the
    requester, where "this device" would be the wrong machine to act on.
    """
    if not isinstance(expect, Mapping):
        return ""
    index = read_index(root)
    held_agents = {str(row["name"]): digest_of(row) for row in _read_agents(root)}
    held_teams = {str(row["name"]): digest_of(row) for row in _read_teams(root)}
    for key, held in (("agents", held_agents), ("teams", held_teams)):
        wanted = expect.get(key)
        if not isinstance(wanted, Mapping):
            continue
        for name, digest in wanted.items():
            mine = held.get(str(name))
            if mine is None:
                return (
                    f"{here} holds no {key[:-1]} named {name!r} anymore, so the session was "
                    "not created. The next sync installs it, usually within a minute; try "
                    "again then"
                )
            if str(digest) == mine:
                continue
            entry = _recorded(index, key, str(name))
            if (
                entry is not None
                and str(entry.get("digest") or "") == str(digest)
                and str(entry.get("held") or "") == mine
            ):
                continue
            return (
                f"{here}'s {key[:-1]} {name!r} is a different revision from the one that "
                "was sent, so the session was not created: creating it would have run a "
                "definition you did not choose. "
                + _what_ends_the_difference(
                    entry, mine, kind=key[:-1], name=str(name), requester=requester, here=here
                )
            )
    return ""


def _what_ends_the_difference(
    entry: Mapping[str, Any] | None,
    mine: str,
    *,
    kind: str,
    name: str,
    requester: str,
    here: str,
) -> str:
    """Why the row here is not the requested revision, and the action that settles it."""
    delete = f"run `lop {kind}s delete --name {shlex.quote(name)}` on {here}"
    if entry is None:
        return f"It was made on {here}; to use yours, {delete} (that removes its version)"
    if requester and str(entry.get("origin") or "") != requester:
        return f"It came to {here} from another device; to use yours, {delete}"
    if not _is_mirrored_text(entry, mine):
        return (
            f"It changed on {here} after the last sync. The next sync replaces it and keeps a "
            f"copy of the change; if it does not, {delete}"
        )
    return f"{here} does not have your latest version yet; the next sync sends it, then try again"


def changed_mirrors(root: Path, state: Mapping[str, Any]) -> dict[str, list[str]]:
    """Mirrored rows whose text here is not what the last sync wrote, by kind.

    ``state`` is :func:`definition_state`'s answer, so the rows are read once.
    """
    index = read_index(root)
    return {
        kind: sorted(
            name
            for name, digest in (state.get(kind) or {}).items()
            if (entry := _recorded(index, kind, name)) is not None
            and not _is_mirrored_text(entry, str(digest))
        )
        for kind in ("agents", "teams")
    }


# ---------------------------------------------------------------------------
# The op
# ---------------------------------------------------------------------------


def make_handler(server: "RelayServer") -> Callable[[Any, dict[str, Any]], dict[str, Any]]:
    """The ``net_definitions`` handler for one relay.

    It never issues a request over the link it is serving (``PeerLink.request``
    refuses that, build plan §0 finding 4): both phases read and write THIS
    device's own registries and the index, and answer. The outbound direction
    lives in :func:`push_to_peer`, which runs on the requester's own threads.
    """

    #: ``device -> the last apply audited for it`` (see the audit note below).
    audited: dict[str, str] = {}

    def _handle(link: Any, frame: dict[str, Any]) -> dict[str, Any]:
        phase = str(frame.get("phase") or "")
        names = frame.get("names") if isinstance(frame.get("names"), Mapping) else None
        if phase == "state":
            return {"phase": "state", **definition_state(server.root, names=names)}
        if phase == "apply":
            bundle = frame.get("bundle")
            if not isinstance(bundle, Mapping):
                raise DefinitionsRefused("bad_request", "an apply needs the bundle it applies")
            from local_operator.network.audit import AuditEvent

            summary = apply_bundle(server.root, bundle, origin_device=link.device_id)
            # AUDITED BY NAME, and never by content: an install that wrote rows on
            # this device is exactly the event an incident review asks about, and
            # the detail carries names and outcomes only.
            #
            # A RETRY THAT CHANGED NOTHING AND SAYS THE SAME IS NOT A SECOND EVENT: a
            # refused row is offered again every tick, which wrote one identical
            # record a minute for weeks. The first and every change are recorded; an
            # apply that wrote anything always is. A row is compared by its CODE where
            # it has one, for ``note_refusals``'s reason.
            said = canonical(
                {
                    key: (
                        [
                            [row.get("kind"), row.get("name"), row.get("code") or row.get("reason")]
                            for row in value
                        ]
                        if key in ("conflicts", "refused")
                        else value
                    )
                    for key, value in summary.items()
                    if key not in ("digests", "unchanged")
                }
            )
            wrote = any(summary.get(key) for key in ("installed", "updated", "superseded")) or any(
                (summary.get(key) or {}).get("outcome") in ("installed", "updated")
                for key in (
                    OPERATOR_INSTRUCTIONS_KIND,
                    routing_sync.ROUTING_KIND,
                    SUBAGENT_TIERS_KIND,
                )
            )
            repeated = not wrote and audited.get(link.device_id) == said
            audited[link.device_id] = said
            if repeated:
                return {"phase": "apply", **summary}
            try:
                server.audit.record(
                    AuditEvent(
                        event="definitions_applied",
                        actor=link.device_id,
                        subject=str(bundle.get("origin_device") or link.device_id),
                        network_id=link.network_id,
                        epoch=link.epoch,
                        detail={
                            "installed": [
                                str(row.get("name") or "") for row in summary.get("installed") or []
                            ],
                            "updated": [
                                str(row.get("name") or "") for row in summary.get("updated") or []
                            ],
                            "superseded": [
                                str(row.get("name") or "")
                                for row in summary.get("superseded") or []
                            ],
                            "conflicts": [
                                str(row.get("name") or "") for row in summary.get("conflicts") or []
                            ],
                            "refused": [
                                str(row.get("name") or "") for row in summary.get("refused") or []
                            ],
                            # The singleton's OUTCOME only, never its text.
                            OPERATOR_INSTRUCTIONS_KIND: str(
                                (summary.get(OPERATOR_INSTRUCTIONS_KIND) or {}).get("outcome") or ""
                            ),
                            # Unit NAMES and the outcome, never a chain's hops.
                            routing_sync.ROUTING_KIND: {
                                key: list(
                                    (summary.get(routing_sync.ROUTING_KIND) or {}).get(key) or []
                                )
                                for key in ("installed", "updated", "removed")
                            },
                            SUBAGENT_TIERS_KIND: str(
                                (summary.get(SUBAGENT_TIERS_KIND) or {}).get("outcome") or ""
                            ),
                        },
                    )
                )
            except Exception:  # noqa: BLE001 — a record is not a gate
                logger.debug("definitions: could not record the apply", exc_info=True)
            return {"phase": "apply", **summary}
        from local_operator import teams as teams_switch

        if phase == "follow" and teams_switch._TEAM_FOLLOW_PUBLICATION_ENABLED:
            # Team follow proofs (slice 1B) ride their own phase, never row
            # sync: equal rows still get proof-only retransmission, and the
            # carrying link is NOT an input — every proof is verified against
            # the HEAD key this device pins. With the code switch off this is
            # the unknown-phase refusal below, byte for byte, and the follow
            # module is never imported (review R10).
            from local_operator.network import team_follow_adoption as follow

            try:
                return follow.handle_frame(server.root, frame)
            except follow.TeamFollowRefused as exc:
                raise DefinitionsRefused("bad_request", str(exc)) from exc
        raise DefinitionsRefused("bad_request", f"unknown definitions phase {phase!r}")

    return _handle


def local_sync_handler(server: "RelayServer") -> Any:
    """The ``definitions_sync`` local verb: push this device's definitions out.

    One peer or every paired member, which is what
    ``lop network definitions push [--peer NAME] [--all]`` calls.
    """

    def _handle(frame: dict[str, Any]) -> dict[str, Any]:
        from local_operator.network import store

        peer = str(frame.get("peer") or "")
        results: list[dict[str, Any]] = []
        targets: list[str] = []
        if peer:
            targets = [server._resolve_peer(peer)]  # noqa: SLF001 — the one name resolver
        else:
            for record in store.list_networks(server.root):
                for member in record.active_members():
                    if member.device_id != server.identity.device_id:
                        targets.append(member.device_id)
        for device_id in targets:
            results.append(push_to_peer(server, device_id))
        ok = all(bool(item.get("ok")) for item in results) if results else True
        return {
            "ok": ok,
            "peers": results,
            # AN AGGREGATE, NOT THE PER-DEVICE SENTENCES JOINED (QA round 1, Q2). The
            # message used to be ``"; ".join(f"{device_id}: {item['message']}")`` and
            # every caller that also renders the per-device rows printed the identical
            # sentence twice for a one-peer mesh. The DETAIL is still the per-device
            # rows (``peers``), which is where a person reads which row was installed
            # and a consumer reads the reasons; this line answers "how did it go" once.
            "message": (
                "nothing to push to: this device is in no network with another member"
                if not results
                else (
                    f"{sum(1 for item in results if item.get('ok'))} of {len(results)} "
                    f"{'device holds' if len(results) == 1 else 'devices hold'} "
                    "this device's definitions"
                )
            ),
        }

    return _handle


# ---------------------------------------------------------------------------
# The cadence
# ---------------------------------------------------------------------------

#: One syncer per relay process, keyed like the sync slice's watcher and for the
#: same reason: ``install`` runs at relay CONSTRUCTION and the suite builds
#: hundreds of relays it never starts.
_syncer_lock = threading.Lock()
_syncers: dict[int, "DefinitionsSyncer"] = {}
#: Warning latch for survivor ``stop_syncer`` calls, keyed like ``_syncers``: the
#: value is the thread already reported, so re-entry does not repeat the warning
#: but a replacement thread is reported in its own right (R1-1).
_syncer_survivor_warned: dict[int, "DefinitionsSyncer"] = {}

#: Per-member steps a SIBLING slice contributes to this syncer's tick, run
#: INSIDE the ``mesh-definitions`` thread right after this device's own push for
#: that member (see :meth:`DefinitionsSyncer.tick`). The seam exists because a
#: second cadence over the same members would mean a second thread, a second set
#: of floors and a second retry policy for one shared question — the MCP
#: definition sync (``mcpdefs.py``) rides this thread through it. A step returns
#: an outcome code (``str``) or ``None``; a code in :data:`POLICY_REFUSAL_CODES`
#: parks the member on the refused floor exactly as this syncer's own refusal
#: does — so a policy answer cannot become a retry storm from either layer —
#: and any other code is logged at debug. Step codes are deliberately NOT
#: appended to :meth:`tick`'s rows: those are this syncer's own pushes, a
#: contract existing tests and surfaces read, and a step's outcome belongs to
#: the step's own verbs (``lop network mcp push|state``).
_TICK_STEPS: list[Callable[["RelayServer", str], Any]] = []
_TICK_STEPS_GUARD = threading.Lock()


def add_tick_step(step: Callable[["RelayServer", str], Any]) -> None:
    """Register one post-push step for every member this syncer visits.

    Idempotent by identity: ``install`` runs at relay construction, and the
    suite builds hundreds of relays that never tick, so registering twice must
    be free and must not duplicate the step. Steps are process-global because
    they take the server as an argument (the module-level seam the definitions
    syncer already is); keying them per relay would need a second registry with
    no consumer.
    """
    with _TICK_STEPS_GUARD:
        if step not in _TICK_STEPS:
            _TICK_STEPS.append(step)


def _tick_steps() -> tuple[Callable[["RelayServer", str], Any], ...]:
    with _TICK_STEPS_GUARD:
        return tuple(_TICK_STEPS)


class DefinitionsSyncer(threading.Thread):
    """The cadence half: keep every paired member's definitions current.

    WHY A TICK AND NOT A HOOK ON THE CREATE. The create path pushes on demand, so
    a NAMED create works against a bare peer. What the tick adds is everything a
    create does not cover: a definition edited on this device reaching a peer
    before anybody creates a session there (so a peer's own ``/agent`` or list
    shows it), a peer that was unreachable at the create's own moment, and a
    device that was announced after this one had already computed its set. None
    of those has a create to hang a push on, and a design whose sync only happens
    when the user types a command is one that does not support "pair a bare node
    and run workloads" — the operator's stated direction.

    CADENCE: the session-sync slice's own ``network.sync.tick_s``, read through
    the package's one config reader. THE NUMBERS, because a doc that promises one
    cadence and delivers another is the class of claim this feature keeps being
    caught on (review round 2): the shipped ``sync.SYNC_TICK_S`` is **15 s**, and
    ``STATE_MIN_INTERVAL_S`` (**60 s**) is the floor between two pushes to one
    REACHABLE member — so a change reaches a reachable peer within about a minute
    plus a tick, not on every tick. A failure is retried on the next tick instead
    (see :meth:`tick`). The work per tick is a bundle build plus a ``state`` round
    trip per member; the bundle is memoised on a digest, so an unchanged install
    costs the local build once and nothing over the wire when every peer reports it
    in sync. The member records are the target list, not the links that happen to
    exist: see :meth:`tick` for the measurement that made that the rule.
    """

    def __init__(self, server: "RelayServer") -> None:
        super().__init__(name="mesh-definitions", daemon=True)
        self._server = server
        #: The stop/reap signal — renamed from ``_stop`` when the stop path was
        #: adopted from S3a (the #2204 record asked for the rename BEFORE any
        #: join existed). NOT ``_stop``: ``Thread`` owns that attribute
        #: internally and on 3.12 ``_wait_for_tstate_lock`` CALLS it whenever a
        #: join's wait completes, so the shadow made the new ``stop_syncer``
        #: join raise "'Event' object is not callable" (measured 2026-10-11:
        #: raises on 3.12.13 — the CI interpreter — while 3.14.7 dropped the
        #: call, which is why the shadow stayed latent until this join).
        self._stop_event = threading.Event()
        self._lock = threading.Lock()
        #: When this member's last attempt was ATTEMPTED, and whether it succeeded.
        #: Two dicts rather than one because the two outcomes get different floors:
        #: see :meth:`tick` for why a failed dial must not park a member for a minute.
        self._last_attempt_at: dict[str, float] = {}
        self._last_ok: dict[str, bool] = {}
        self._last_pushed: dict[str, str] = {}
        #: ``device_id -> the moment this member may be asked again`` for a member
        #: whose attempt came back REFUSED. Refused is not failed: see
        #: REFUSED_MIN_INTERVAL_S.
        self._refused_at: dict[str, float] = {}
        self._tick_s = _tick_seconds(server.root)
        #: First-contact nudges (:meth:`nudge`): members whose link just came up and
        #: that the thread has not served yet, plus the monotonic moment each was
        #: last ACCEPTED, which is the debounce. Guarded by ``_lock``.
        self._nudged: set[str] = set()
        self._nudged_at: dict[str, float] = {}
        self._wake = threading.Event()

    def stop(self) -> None:
        self._stop_event.set()
        # The loop may be parked on the nudge event rather than the stop event.
        self._wake.set()

    def nudge(self, device_id: str, *, now: float | None = None) -> bool:
        """Serve ``device_id`` on this thread NOW instead of on the next timed tick.

        WHY (mesh perf matrix, "pairing → first definitions/MCP sync"): pairing
        completes in ~0.36 s, but nothing told this cadence a member had appeared,
        so a freshly paired device waited for the next 15 s tick plus a dial —
        10.8 s median, 13.7 s p90 — before its agents, teams, MCP servers and
        placement document arrived. The relay calls this from its link-up hook
        (:func:`_on_link_up`); the thread then runs ONE ordinary :meth:`tick`
        narrowed to the nudged members, so a first contact costs one round trip.

        NO NEW CADENCE AND NO NEW POLICY: the narrowed tick passes the same
        capability skip, refusal park and push floors as a timed one, and the timed
        ticks keep their own schedule. Called on the relay's handshake/accept
        thread, so it only records and signals — it never dials.

        FIRST CONTACT ONLY, AND DEBOUNCED PER MEMBER (``NUDGE_MIN_INTERVAL_S``): a
        member whose last push succeeded is not nudged at all, and a member whose
        first attempt failed is nudged again at most once per interval, so a flapping
        link cannot wake the thread many times a minute (the push floor already stops
        repeat pushes, but the independent steps such as the credential placement
        pull only have the tick's own floor). Returns whether the nudge was taken.
        """
        if not device_id:
            return False
        moment = time.monotonic() if now is None else now
        with self._lock:
            if self._last_ok.get(device_id):
                # FIRST CONTACT ONLY. A member this syncer has already brought in
                # sync is the timed cadence's to keep current; re-serving it on every
                # re-link would move work the tick does anyway onto a moment nobody
                # chose, for no gain the 60 s push floor would not cancel.
                return False
            last = self._nudged_at.get(device_id)
            if last is not None and moment - last < NUDGE_MIN_INTERVAL_S:
                return False
            self._nudged_at[device_id] = moment
            self._nudged.add(device_id)
        self._wake.set()
        return True

    def _take_nudged(self) -> frozenset[str]:
        with self._lock:
            taken = frozenset(self._nudged)
            self._nudged.clear()
        return taken

    def run(self) -> None:
        # The timed schedule is a DEADLINE, not a fresh ``wait(tick_s)`` per wake:
        # a nudge served mid-interval must not push the next timed tick back, or a
        # steady trickle of link-ups could starve every other member's cadence.
        deadline = time.monotonic() + self._tick_s
        while not self._stop_event.is_set():
            self._wake.wait(max(0.0, deadline - time.monotonic()))
            if self._stop_event.is_set():
                return
            self._wake.clear()
            nudged = self._take_nudged()
            due = time.monotonic() >= deadline
            try:
                if due:
                    # The full walk covers the nudged members too.
                    self.tick()
                elif nudged:
                    self.tick(only=nudged)
            except Exception:  # noqa: BLE001 — a syncer must never kill the relay
                logger.debug("definitions: sync tick failed", exc_info=True)
            if due:
                deadline = time.monotonic() + self._tick_s

    def tick(
        self, *, now: float | None = None, only: "frozenset[str] | None" = None
    ) -> list[tuple[str, str]]:
        """One pass over the network's MEMBERS. Returns ``(device, outcome)``.

        IT DIALS, and that is what makes this a cadence rather than a decoration. The
        first version walked ``server.links`` — the links that happen to exist because
        some op dialled one — so on the quiet mesh this class was written for it fired
        NEVER: measured after a completed pairing, the inviter held ZERO links, a manual
        tick returned ``[]``, and 150 s later the peer had still received nothing. Two of
        the three benefits the class docstring claims were therefore inert unless a
        create happened to run. The member RECORDS are the durable list of who to keep
        current (``store.list_networks``), so the tick walks those and lets
        ``push_to_peer``'s dial seam open the link.

        TWO FLOORS, NOT ONE (review round 2): a REACHABLE member is pushed at most once
        per ``STATE_MIN_INTERVAL_S`` (60 s), and a member whose attempt FAILED is retried
        on the next tick. One floor for both meant a single failed dial parked that
        member for a full minute — the peer that came back a second later waited 59 more
        for nothing. The failure floor is this syncer's own ``tick_s`` (15 s shipped),
        which is the bound the tick already is: a peer that is down costs at most one
        dial per tick, on this thread, exactly as a peer that is up costs one probe per
        minute.

        THE SHIPPED INTERVAL IS 15 s, not the 2 s this feature's own earlier evidence
        quoted: that 2 s was a rig's ``network.sync.tick_s`` override, and the constant
        is the session-sync slice's (changing it would move a shared cadence, so the
        number is corrected here rather than the constant).

        Driven with an injected clock rather than only by the thread, for the same
        reason ``sync.SyncWatcher.tick`` is: a test that had to wait 15 real
        seconds to observe a tick is a test nobody runs.
        """
        moment = time.time() if now is None else now
        outcomes: list[tuple[str, str]] = []
        targets = self._targets()
        independent = getattr(self, "_independent_attempts", {})
        independent = {
            ident: moment for ident, moment in independent.items() if ident[1] in targets
        }
        self._independent_attempts = independent
        # ``only`` NARROWS THE WALK, NEVER THE FLOORS (first-contact nudge, see
        # :meth:`nudge`): the pruning above still sees every member, and each member
        # below still passes the same refusal park and push floors as a timed tick.
        for device_id in targets if only is None else [t for t in targets if t in only]:
            # Independent protocols must not inherit definitions' admin gate or
            # its refusal parking. Legacy siblings retain their existing floors.
            independent = getattr(self, "_independent_attempts", {})
            for step in _tick_steps():
                if not getattr(step, "independent_cadence", False):
                    continue
                ident = (step, device_id)
                if moment - independent.get(ident, float("-inf")) < self._tick_s:
                    continue
                # A NUDGED (``only``) PASS READS THE FLOOR BUT NEVER WRITES IT (QA
                # round 1, Q1). The timed ticks keep their own deadline, so the first
                # one after a nudge always lands < ``tick_s`` later; a recorded nudge
                # attempt made it skip this member's share retry, credential and
                # lifecycle steps once — a missed share restored near pairing then
                # arrived at ~22 s against ~10 s on main. The nudge's own extra run is
                # bounded by ``NUDGE_MIN_INTERVAL_S``, not by this floor.
                if only is None:
                    independent[ident] = moment
                try:
                    step(self._server, device_id)
                except Exception:  # noqa: BLE001 — one protocol cannot stop siblings
                    logger.debug("definitions: independent step failed", exc_info=True)
            self._independent_attempts = independent
            blocked = unholdable_capability(self._server, device_id, "net_definitions")
            if blocked:
                # A MEMBER THAT CANNOT HOLD THE OP IS NOT ASKED ON A TIMER (Q-R1-3).
                # The requirement is read from the ONE table that decides it
                # (``types.OP_CAPABILITY``) rather than re-stated here, and it is
                # checked against THIS device's own row, so the cadence stops
                # generating wire traffic AND a refusal row on the peer for a
                # question whose answer the shared table already gave. Measured, by
                # the QA that found it: 300 s of idle network wrote 21 rows, 20 of
                # them this device's refusals on the peer, every 15 s, forever.
                #
                # WHY A SKIP AND NOT A SLOWER RETRY: nothing can change the answer
                # between ticks — the peer's table and ours both say the same thing
                # until somebody grants a capability — and asking anyway costs, per
                # attempt, a dial, two envelopes and an audited refusal on the far
                # device. The on-demand paths (``definitions_sync``, the create
                # path's push) deliberately still ASK, so an operator chasing "why
                # are my definitions not reaching that box" gets the peer's own
                # sentence, and a grant made on the peer's side is discovered there
                # rather than never.
                outcomes.append((device_id, f"skipped:no_{blocked}"))
                continue
            with self._lock:
                if self._refused_at.get(device_id, 0.0) > moment:
                    # A REFUSAL IS A POLICY ANSWER, NOT A FLAP: see
                    # REFUSED_MIN_INTERVAL_S for the measurement and the reasoning.
                    continue
                last = self._last_attempt_at.get(device_id, 0.0)
                floor = STATE_MIN_INTERVAL_S if self._last_ok.get(device_id) else self._tick_s
                if moment - last < floor:
                    continue
                self._last_attempt_at[device_id] = moment
            result = push_to_peer(self._server, device_id)
            ok = bool(result.get("ok"))
            outcomes.append((device_id, str(result.get("code") or "")))
            with self._lock:
                self._last_ok[device_id] = ok
                if ok:
                    self._last_pushed[device_id] = str(result.get("message") or "")
                    self._refused_at.pop(device_id, None)
                elif str(result.get("code") or "") in POLICY_REFUSAL_CODES:
                    self._refused_at[device_id] = moment + REFUSED_MIN_INTERVAL_S
            # SIBLING CADENCES RIDE THIS TICK (see ``add_tick_step``): the steps
            # run after this member's own push, inside this thread and these
            # floors, so a shared cadence costs no extra thread and no second
            # retry policy. A step's policy-refusal code parks the member like
            # this syncer's own refusal — the answer will not change between
            # ticks, whoever asked the question. The step's code is NOT appended
            # to the rows below: those are THIS syncer's own pushes, a contract
            # tests and surfaces already read, and a step's outcome is evidence
            # for the step's own on-demand verb — the tick only parks and logs.
            for step in _tick_steps():
                if getattr(step, "independent_cadence", False):
                    continue
                try:
                    code = step(self._server, device_id)
                except Exception:  # noqa: BLE001 — one step must not kill the cadence
                    logger.debug("definitions: tick step failed", exc_info=True)
                    continue
                if not code:
                    continue
                logger.debug("definitions: tick step for %s answered %s", device_id, code)
                if str(code) in POLICY_REFUSAL_CODES:
                    with self._lock:
                        self._refused_at[device_id] = moment + REFUSED_MIN_INTERVAL_S
        return outcomes

    def _targets(self) -> list[str]:
        """Every other ACTIVE member of every network this device is in.

        The records rather than the links (see :meth:`tick`), de-duplicated by device
        because two networks can share a peer. A member that is not ``active`` is
        skipped: the operator removed it, or it left, and a cadence that kept pushing
        to it would be this device quietly re-announcing a peer the user retired.
        """
        from local_operator.network import store

        targets: list[str] = []
        for record in store.list_networks(self._server.root):
            for member in record.active_members():
                if member.device_id == record.self_device_id:
                    continue
                if member.device_id not in targets:
                    targets.append(member.device_id)
        return targets


#: The floor between two pushes to one REACHABLE member. The tick itself is the
#: session-sync cadence (``sync.SYNC_TICK_S``, shipped at 15 s), so together with this
#: floor the traffic a relay generates per peer is: at most one two-envelope exchange
#: per minute per reachable member, and the bundle is only SENT when the peer's
#: manifest says it is behind. A member whose last attempt FAILED is retried on the
#: next tick instead of being parked for this whole interval — see
#: ``DefinitionsSyncer.tick`` for why one floor for both outcomes was wrong.
STATE_MIN_INTERVAL_S = 60.0

#: The per-member debounce on first-contact nudges (``DefinitionsSyncer.nudge``).
#: The push floor's own number, deliberately: within it a second push to a member
#: that just answered would be refused by that floor anyway, so a shorter debounce
#: buys nothing, and a longer one would delay the re-sync after a genuine re-link.
NUDGE_MIN_INTERVAL_S = STATE_MIN_INTERVAL_S

#: The floor for a member whose attempt was REFUSED BY THE PEER, as opposed to one
#: that failed on the wire. The two are different facts: a failed dial is transient
#: and is retried on the next tick, while a refusal is a POLICY answer — the peer's
#: own authorisation table said no — and that answer does not change between ticks.
#: Retrying it on the 15 s failure floor is what wrote 240 refusal rows an hour
#: against one ``drive`` member, on both sides, for as long as the membership
#: existed (QA round 1, Q-R1-3). Half an hour is deliberately a RE-ATTEMPT and not a
#: permanent skip: a capability the operator later grants on the peer's side is
#: discovered within one interval, where an indefinite skip would hide it.
REFUSED_MIN_INTERVAL_S = 1800.0

#: The result codes that mean "the peer ANSWERED and said no" — a policy answer
#: rather than a transport failure. ``refused`` is the codeless case
#: (``push_to_peer`` names it), and the rest are a peer handler's own refusals, whose
#: code does cross the wire (``wire.error_from``). Everything not in here is treated
#: as transient and keeps the fast retry.
POLICY_REFUSAL_CODES: frozenset[str] = frozenset(
    {
        "refused",
        "not_authorised",
        "capability_denied",
        "phase_forbidden",
        "not_a_member",
        "policy",
        "no_network_secret",
        # A peer's memory handler refused the batch itself (a move whose source
        # tombstone would erase an unseen local revision, or an invalid payload).
        # It answers the same way until the named conflict is resolved, so the
        # 15 s floor would only flood both audit logs; 30 min still re-attempts.
        "bad_memory",
    }
)


def _tick_seconds(root: Path) -> float:
    from local_operator.network.sync import SYNC_TICK_S, SyncSettings

    try:
        return max(1.0, float(SyncSettings.from_config(root).tick_s))
    except Exception:  # noqa: BLE001 — an unreadable setting falls back to the shipped one
        return SYNC_TICK_S


def unholdable_capability(server: "RelayServer", device_id: str, op: str) -> str:
    """The capability that blocks ``op`` to ``device_id``, or ``""`` when it does not.

    Public because a SIBLING slice's cadence step asks the same question about
    its own op (``mcpdefs.mesh_tick_step`` for ``net_mcp_defs``) and must get
    the answer from ``types.OP_CAPABILITY`` — the same table the receiving
    authoriser reads — rather than restating the rule.

    THE ANSWER IS OURS ONLY WHEN IT CANNOT DIFFER. The peer authorises an inbound
    frame against ITS OWN row for this device, so the local row is evidence and not
    authority — which is why this may only skip when EVERY network shared with
    ``device_id`` lacks the capability: in no such case can the dial the cadence
    would have made land on a table that would have said yes. If this device holds
    it in at least one shared network, the answer depends on which network's link
    the dial opens, and the cadence asks exactly as it did before.

    The requirement comes from ``types.OP_CAPABILITY``, the same table the receiving
    authoriser reads, so this is not a second copy of the rule and cannot drift from
    it. It is read per tick rather than cached: ``lop network member grant`` on this
    device takes effect on the next tick, and a cached answer would outlive it.
    """
    from local_operator.network import store
    from local_operator.network.types import OP_CAPABILITY

    required = OP_CAPABILITY.get(op)
    if not required:
        return ""
    shared = False
    for record in store.list_networks(server.root):
        if not any(member.device_id == device_id for member in record.active_members()):
            continue
        shared = True
        if required in record.self_capabilities:
            return ""
    return required if shared else ""


def ensure_syncer(server: "RelayServer") -> "DefinitionsSyncer | None":
    """Start this relay's definitions syncer if it is not already running.

    Returns ``None`` when the relay is already stopping or stopped — the guard
    the S3a driver carries (round 6, R6-1), adopted here together with this
    slice's stop hook: the start hooks are fire-and-forget daemon threads
    (relay.py's ``_run_start_hooks``), so a hook can legally land AFTER
    ``stop()`` ran the slice stop hooks — and a syncer started then is the one
    thread no reaper will ever visit. The guard is the relay's own ``_stop``
    event, read under the registry lock so the two seams cannot interleave.
    """
    with _syncer_lock:
        stop = getattr(server, "_stop", None)
        if stop is not None and stop.is_set():
            return None
        existing = _syncers.get(id(server))
        if existing is not None and existing.is_alive():
            return existing
        syncer = DefinitionsSyncer(server)
        _syncers[id(server)] = syncer
        # A replacement is a fresh survivor: do not inherit the old thread's
        # warning latch (R1-1).
        _syncer_survivor_warned.pop(id(server), None)
        syncer.start()
        return syncer


#: Bounded join for ``stop_syncer`` (the S3a ``stop_driver`` shape). The driver's
#: own constant explains it: a tick may be mid-dial (``push_to_peer`` has its own
#: deadline), and ``RelayServer.stop()`` must not inherit a peer's latency; the
#: thread is a daemon, so this is a promptness bound, not a leak nobody can reach.
SYNCER_STOP_JOIN_S = 5.0


def stop_syncer(server: "RelayServer", *, timeout: float = SYNCER_STOP_JOIN_S) -> None:
    """Stop and reap this relay's syncer, if it has one (S3a's stop shape).

    Wired into ``RelayServer.stop()`` via the slice's ``on_stop`` hook, so the
    syncer cannot outlive the relay. The recorded follow-up was exactly this
    gap: ``stop()`` had no production caller, so a started syncer never stopped
    and kept pushing definitions to members the caller believed closed. The
    join is BOUNDED for the driver's reason: a tick may be mid-dial, and a stop
    that waited on a peer would make every caller's stop cost depend on another
    machine. The thread is a daemon, so the bound is a promptness claim, not an
    unreachable leak.

    THE REGISTRY ENTRY IS WHAT MAKES THE SURVIVOR FINDABLE, so it is removed only
    once the thread is known stopped: ``Thread.join(timeout)`` returns nothing
    either way, and popping before the join left a still-running syncer with no
    handle any caller could reach (``ensure_syncer`` could start a second one
    beside it, and nothing named the first). A syncer still alive at the deadline
    is reported in a warning and its entry is KEPT.

    THE WARNING IS LATCHED PER SURVIVOR EPISODE (R1-1): repeated stops still
    join and re-check — that re-check is the only path that clears the entry once
    the survivor dies — but only the first one names it. The latch goes with the
    entry, and a replacement syncer starts unwarned.

    RETENTION IS NOT REAPED BY THIS FUNCTION ALONE (R1-2): after a survivor
    finally dies, the entry stays until the next ``stop_syncer`` or
    ``ensure_syncer`` for that server (the latter replaces a dead entry); with
    neither, the entry — and through the syncer's own ``_server`` reference the
    whole relay — lives for the process lifetime. Nothing timer-based bounds it;
    that is accepted because a later stop reclaims it and a daemon stops once and
    exits, while an in-process host that builds and stops many relays should call
    one of the two.

    A thread that ignores its stop cannot be killed from here; this makes the
    condition visible instead of impossible.
    """
    with _syncer_lock:
        syncer = _syncers.get(id(server))
    if syncer is None:
        return
    syncer.stop()
    syncer.join(timeout=timeout)
    if syncer.is_alive():
        with _syncer_lock:
            already_warned = _syncer_survivor_warned.get(id(server)) is syncer
            if not already_warned:
                _syncer_survivor_warned[id(server)] = syncer
        if not already_warned:
            logger.warning(
                "mesh definitions: syncer for %s did not stop within the %.1fs "
                "timeout and is still running — it was not killed; its registry "
                "entry is kept so a later stop can retry it",
                getattr(server, "root", "<unknown>"),
                timeout,
            )
        return
    with _syncer_lock:
        # Identity-checked: a concurrent ensure_syncer may have replaced a thread
        # that looked dead, and this must not unregister its replacement.
        if _syncers.get(id(server)) is syncer:
            del _syncers[id(server)]
            _syncer_survivor_warned.pop(id(server), None)


def install(server: "RelayServer") -> None:
    """Register this slice's ops on ``server``.

    The cadence is registered as an ``on_start`` HOOK rather than started here:
    ``install`` runs at construction, and a thread per relay in a suite that
    builds hundreds of relays it never starts would be paid for by tests that
    never asked about definitions (the rule ``register_ops`` states). Its
    ``on_stop`` pair (S3a's driver shape, the #2204 follow-up) reaps the thread
    inline before ``RelayServer.stop()`` returns.
    """
    server.register_ops(
        {"net_definitions": make_handler(server)},
        local_handlers={"definitions_sync": local_sync_handler(server)},
        slow={"net_definitions": DEFINITIONS_OP_DEADLINE_S},
        on_start={"mesh-definitions": lambda: ensure_syncer(server)},
        on_stop={"mesh-definitions": lambda: stop_syncer(server)},
        on_link_up={"mesh-definitions": lambda link: _on_link_up(server, link)},
    )


def _on_link_up(server: "RelayServer", link: Any) -> None:
    """Relay link-up hook: nudge this relay's syncer toward the member just linked.

    Fires on the first link between this relay and a member's RELAY, in either
    direction — for a fresh pairing, the joiner's relay linking to the inviter right
    after it starts. NOT on the pairing ceremony's own link: that is the joiner CLI's
    socket, admitted with ``PeerLink.link_up_hooks = False`` because it closes the
    moment the ceremony ends (``relay._run_pair_listener``). READS the registry rather than
    calling :func:`ensure_syncer`: a hook must never start a thread on a relay whose
    start hooks have not run (or that is stopping) — no syncer means no cadence to
    nudge, and the start hook's first tick serves the member anyway.
    """
    with _syncer_lock:
        syncer = _syncers.get(id(server))
    if syncer is not None and syncer.is_alive():
        syncer.nudge(str(getattr(link, "device_id", "") or ""))
