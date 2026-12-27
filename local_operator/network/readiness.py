"""Peer readiness: can this peer COMPLETE work this device offloads to it?

Slice 1 of the mesh remote-offload workstream. The question this answers is NOT
doctor's: ``lop network doctor`` answers "is the link healthy", and it answered
``ok: true`` on 2026-09-28 while every offloaded write/exec PARKED on the far
side — a peer with no operator authority, no git identity, no user-scope MCP
servers, a stale build and no local model credential. Readiness asks that
second question, per peer, and every finding carries the command that fixes it.

WIRE. A viewer's relay runs the LOCAL op ``peer_readiness`` (the ``peer_*``
boundary rule, ``types.LOCAL_OPS``): it probes the peer's endpoints, builds a
link, and — only when the peer advertises :data:`wire.PEER_READINESS_V1` —
asks the peer-scope op ``net_readiness`` (capability ``list``) for the peer's
own facts. The viewer composes rows from both halves and derives each row's
verdict. An old peer degrades to ``peer_too_old`` rows; a peer that does not
answer degrades to ``not_asked`` rows. An absent answer is never a pass.

READ-ONLY, AND PROVEN SO. Nothing in this module writes. The peer handler only
reads files (config.yml, mcp.json, the git config, the operator anchor, the
credential tables), and the one store that would CREATE a database in its
constructor (``AuthStore``) is only reached after its file is confirmed to
exist — see :func:`_open_store`. The unit suite pins that a report over a
fresh root leaves the tree byte-identical (the ``test_reads_create_nothing``
discipline, applied to this verb).

NAMES ONLY, NO MATERIAL. The peer's payload carries credential NAMES and
placement facts, never values: ``has_local``/``has_row`` are booleans, the
placement entry is owner/holders (the placement document has no material by
its own writer's guard), and any text that merely LOOKS like a credential is
withheld and named rather than sent (the definitions rule, through the one
shape table in ``redaction_shapes``).
"""

from __future__ import annotations

import configparser
import json
import math
import os
import re
import shlex
import shutil
import socket
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import (
    TYPE_CHECKING,
    Any,
    Callable,
    Iterable,
    Mapping,
    NamedTuple,
    Protocol,
    Sequence,
)

from local_operator.i18n.keys import cli_serve_readiness, network_readiness
from local_operator.i18n.keys import wire_github as _github_strings
from local_operator.i18n.text import tr
from local_operator.i18n.text import tr as _github_tr
from local_operator.network import wire

_github_text = _github_tr("wire.github")

if TYPE_CHECKING:  # pragma: no cover - typing only
    from local_operator.network.relay import PeerLink, RelayServer

#: The peer payload's integer schema, matching the transport's whole-file
#: convention. Purely informational today (the op is additive and per-field
#: absence is handled), but a future breaking change reads it.
READINESS_SCHEMA = 1

#: How long a viewer waits for the peer's answer. The peer handler is local
#: reads only (no dials, no network), so 5 s is generous; a timeout renders
#: unknown rows rather than hanging the report (design §8.8).
READINESS_OP_TIMEOUT_S = 5.0

#: The capability ids a readiness row can carry — the design's checks (a)-(f),
#: plus (g) tooling: the lane's tool inventory, added by the 2026-10-06 request
#: (a lane on cloud-node-1 found node/npm/make/docker absent mid-task and the
#: report had no rows for any of it).
CAPABILITY_OPERATOR_AUTHORITY = "operator_authority"
CAPABILITY_BUILD = "build"
CAPABILITY_GIT = "git_identity"
CAPABILITY_REPOSITORY = "repository"
CAPABILITY_MCP_SERVERS = "mcp_servers"
CAPABILITY_MODEL_CREDENTIAL = "model_credential"
CAPABILITY_MCP_CREDENTIAL = "mcp_credential"
CAPABILITY_TOOLING = "tooling"
#: Local recovery authority: whether this device may ask the peer to restart
#: its relay. This predicts the net_restart grant check; it never widens it.
CAPABILITY_PEER_RESTART = "peer_restart"
#: (h) memory resilience: whether the peer has the RAM/swap headroom to host
#: offloaded sessions without the kernel OOM killer reaching its mesh relay
#: (2026-10-21: a 2 GB, swapless cloud-node-1 OOM-killed its own relay).
CAPABILITY_RESILIENCE = "resilience"
#: (i) the serve daemon: is the ``lop serve`` process that hosts remote sessions
#: on the build the install names, and does a service unit supervise it? Added
#: 2026-10-28: on lop-remote-node-2 a ``lop serve`` daemon served 0.90.1 while
#: the install was 0.90.18, from inside an SSH login's ``session-*.scope``, and
#: this report named only the RELAY's build — the relay is not the process that
#: runs the sessions. ``lop services status`` knew; ``ready`` did not.
CAPABILITY_SERVE_DAEMON = "serve_daemon"
#: (j) model switching on a borrow-only peer. A session-scoped share runs turns,
#: but the model catalogue a ``/model`` switch reads is only shared with a
#: DEVICE-scoped holder (``docs/design/mesh-catalogue-metadata.md``, "Normal
#: consumers"), so the switch is refused there. Added 2026-11-06 after an
#: operator met that refusal on lop-remote-node-2 with ``ready`` reporting the
#: peer fine: the report names the owner's decision before anyone hits it.
CAPABILITY_MODEL_SWITCH = "model_switch"
#: (k) what THIS device lends or borrows for GitHub: the kind of credential and
#: when it expires. A warn when the lend is refused or its token is about to end;
#: never a gate, because the rest of the peer works without it.
CAPABILITY_GITHUB_LEND = "github_lend"
#: (k) the operator's custom instructions: did this peer keep its own copy over
#: another device's (``definitions._apply_operator_instructions_locked``)? Added
#: 2026-11-11 (PR #3829 review round 1, R1-2): that refusal used to show only in
#: ``lop network definitions state`` ON the node, while the operator reads this
#: report — so a node silently ran without the head's review and release rules.
#: Emitted only when there is a refusal to name; never in ``PEER_SIDE_CHECKS``.
CAPABILITY_CUSTOM_INSTRUCTIONS = "custom_instructions"
#: (l) user skills: does the peer hold this device's own skills at the revision
#: this device has (``skillsync.py``)? Added 2026-11-11 with the mesh skill sync:
#: a brief naming ``skill://x`` resolves on the head and, before that sync, on no
#: peer. Informational (non-gating): the cadence repairs it within a minute, and
#: the create path pushes first.
CAPABILITY_SKILLS = "skills"
#: (m) the node-managed browser: would a session offloaded to this peer get a
#: ``browser`` tool? Added 2026-11-13: sessions on headless nodes had none and
#: nothing said so until a visual/E2E lane failed there. ``n/a`` where a user's
#: desktop app or extension serves the device (the node-managed browser is for
#: headless nodes only — guide://browser "Headless nodes").
CAPABILITY_BROWSER = "browser"
#: (n) the operator's subagent model tiers (``subagents.models``): did this peer
#: keep its own map over another device's
#: (``definitions._apply_subagent_tiers_locked``)? The (k) row's twin, for the
#: same reason: a pinned role resolving against a different (or missing) tier on
#: the node is the consequence, and the operator reads this report. Non-gating.
CAPABILITY_SUBAGENT_TIERS = "subagent_tiers"
#: (o) whether the model a session SELECTED (not the device default) has a
#: usable credential on this peer. A named constant like every other row, so
#: ``enrollment``'s capability allowlist — derived from these constants — can
#: never miss it (it used to be the only row spelled as a literal).
CAPABILITY_SELECTED_MODEL_CREDENTIAL = "selected_model_credential"
#: (p) subagent tier pins: can this peer resolve every effort tier a role on it
#: pins (``effort: lo|med|hi`` on the role row)? Added 2026-11-14: a node whose
#: ``config.yml`` kept ``subagents: {}`` refused every designer/ux-reviewer/
#: architect launch with "effort tier 'hi' is unavailable", and its sessions then
#: fell back to ``model=inherit`` or to whole separate sessions for review — while
#: this report said the peer was fine. Deliberately its OWN row id, apart from
#: PR #3869's ``subagent_tiers`` mirror-conflict row: this one is computed from
#: the peer's RESOLVED tier map and its roles' pins, so it is right whether that
#: map came from the mirror or the node's own config. Emitted only when a pinned
#: tier does not resolve; never in ``PEER_SIDE_CHECKS``.
CAPABILITY_SUBAGENT_TIER_PINS = "subagent_tier_pins"

#: The class a readiness row carries (F8 ruling, 2026-10-04). "The device is
#: onboarded" and "the equipment on it is set up" are DIFFERENT questions:
#: ADMISSION rows are the mesh facts (identity, network/membership,
#: reachability, build) and they hold the onboarding verdict
#: (:func:`onboarding_failures`); EQUIPMENT rows describe what offloaded work
#: would find there (operator authority, git identity, MCP surfaces, a served
#: model), and a failed one belongs at its POINT OF USE — where the work that
#: needs it actually runs.
CLASS_ADMISSION = "admission"
CLASS_EQUIPMENT = "equipment"

#: The equipment rows that do NOT hold the onboarding verdict (F8 ruling):
#: "every declared MCP server is signed in" is not "the device is onboarded".
#: The sites that genuinely need an MCP login refuse at their own point of use
#: (the share verb's ``no_local_credential`` refusal, the placement/borrow
#: path, the interactive sign-in gate). TOOLING joined this set with the same
#: shape of reason (2026-10-06): a device missing docker/node is not LESS
#: onboarded — which tools a lane will find is a finer-grained fit question it
#: reads before it starts, and a missing tool is repaired at its own point of
#: use (the lane acquires tooling through the product's console flow, which
#: asks before installing). The rest of the equipment set keeps gating by
#: default until the operator decides — this set is a policy, never a
#: per-call carve-out.
NON_GATING_EQUIPMENT: frozenset[str] = frozenset(
    {
        CAPABILITY_MCP_CREDENTIAL,
        CAPABILITY_MCP_SERVERS,
        # Read/answer lanes need no checkout, so a missing one is equipment the
        # report names, not an onboarding failure; repo-editing lanes need it.
        CAPABILITY_REPOSITORY,
        CAPABILITY_TOOLING,
        # A small node IS onboarded; it is a resilience risk, said with its
        # remedy, and the admission gate (``memory_guard.admission_check``) is
        # its point of use.
        CAPABILITY_RESILIENCE,
        # Restart authority is deliberately least-privilege. Its absence is a
        # recovery limitation to name, not a peer-offload readiness failure.
        CAPABILITY_PEER_RESTART,
        # A stale or unsupervised serve daemon is a device that IS onboarded and
        # will run work — on the wrong build, or until the next reboot. Warn with
        # the remedy; the update/restart path is its point of use.
        CAPABILITY_SERVE_DAEMON,
        # A gh-served GitHub lend is the operator's deliberate choice; the row
        # names the broad token, it never fails onboarding.
        CAPABILITY_GITHUB_LEND,
        # Turns on the borrowed model still run; only switching is refused, and
        # widening the share is the owner's access decision, never a gate here.
        CAPABILITY_MODEL_SWITCH,
        # A node that keeps its own custom instructions is a deliberate state (the
        # operator wrote them there); the row names it with the remedy and never
        # holds the verdict, as the create and the move never refuse on it.
        CAPABILITY_CUSTOM_INSTRUCTIONS,
        # A missing skill is a sync in flight or a skill that cannot travel; the
        # row names which, and nothing about onboarding depends on it.
        CAPABILITY_SKILLS,
        # A node without a browser IS onboarded; visual/E2E work is the point of
        # use, and installing one needs the operator's authorisation, so the row
        # names the gap and the authorised remedy rather than gating.
        CAPABILITY_BROWSER,
        # A node keeping its own tier map is the node operator's choice, never a gate.
        CAPABILITY_SUBAGENT_TIERS,
        # Sessions there still run; only the roles pinned to the missing tier
        # refuse to launch. A warning with the remedy, never the onboarding
        # verdict (the launch refusal is its point of use).
        CAPABILITY_SUBAGENT_TIER_PINS,
    }
)

#: The fixed set of peer-side checks that exist even when no answer arrived —
#: the rows a ``peer_too_old`` / ``not_asked`` peer still gets, one per check,
#: so a consumer's checklist does not lose its shape when a peer goes dark.
#: The bare ``build`` row is NOT in this set: the build stamp rides the
#: handshake, so it is composed per link (and only joins this set when there is
#: no link at all).
PEER_SIDE_CHECKS: tuple[str, ...] = (
    CAPABILITY_OPERATOR_AUTHORITY,
    CAPABILITY_GIT,
    CAPABILITY_REPOSITORY,
    CAPABILITY_MCP_SERVERS,
    CAPABILITY_MODEL_CREDENTIAL,
    CAPABILITY_TOOLING,
    CAPABILITY_RESILIENCE,
    CAPABILITY_SERVE_DAEMON,
    CAPABILITY_BROWSER,
)

#: Failure codes. OK rows carry no code; a code is a machine token for a
#: failure a consumer can branch on without reading the sentence.
CODE_NOT_INSTALLED = "not_installed"
CODE_ANCHOR_UNPINNED = "anchor_unpinned"
#: Operator authority (2026-12-26): the peer pins an operator anchor for a
#: DIFFERENT key than this device's own anchor, so the runtime there refuses every
#: approval this device signs (``operator.verify.signature_verdict`` compares the
#: signer's ``operator_key_id`` with ``key_id_for(operator_spki)``). Named rather
#: than inlined for the reason ``CODE_SKILLS_NOT_SYNCED`` is: enrollment's
#: ``public_report`` admits only ``CODE_*`` values.
CODE_ANCHOR_KEY_MISMATCH = "anchor_key_mismatch"
CODE_UNUSABLE = "unusable"
CODE_NO_GIT_IDENTITY = "no_git_identity"
CODE_NO_REPOSITORY = "no_repository"
CODE_NOT_GIT_CHECKOUT = "not_git_checkout"
CODE_NO_MCP_SERVERS = "no_mcp_servers"
CODE_NOT_CONFIGURED = "not_configured"
CODE_NOT_ASKED = "not_asked"
CODE_PEER_TOO_OLD = "peer_too_old"
CODE_UNKNOWN = "unknown"
CODE_BEHIND = "behind"
CODE_AHEAD = "ahead"
CODE_NO_CREDENTIAL = "no_credential"
CODE_NOT_SHARED = "not_shared"
CODE_OBSERVED_FAILURE = "observed_failure"
#: Tooling (2026-10-06): the distinct remedy-bearing states get distinct
#: machine tokens — an install, a one-line PATH fix and a sign-in are
#: different acts, and a consumer branches on which one it must arrange.
CODE_NOT_ON_PATH = "not_on_path"
CODE_NOT_AUTHENTICATED = "not_authenticated"
#: Resilience (2026-10-21): under :data:`RESILIENCE_MIN_RAM_MB` of RAM and no swap.
CODE_LOW_MEMORY = "low_memory"
#: The peer's relay unit lets systemd stop the relay when the kernel OOM-kills
#: any session process in its cgroup (``relay.RELAY_OOM_POLICY``).
CODE_RELAY_OOM_POLICY = "relay_oom_policy"
#: The peer has not granted this device the lifecycle capability net_restart
#: requires. The remedy is a grant ON THE PEER, never a local gate bypass.
CODE_UPDATE_GRANT_MISSING = "update_grant_missing"
#: The peer lacks some of this device's skills at this device's revision. A
#: named constant (not a literal at the emit site) because enrollment's
#: ``public_report`` admits only ``CODE_*`` values: a bare literal made a failed
#: ``skills`` row refuse the whole terminal receipt (PR #3839).
CODE_SKILLS_NOT_SYNCED = "skills_not_synced"
#: Serve daemon (2026-10-28): its build differs from the install's, or nothing
#: but a login session holds it (Linux: a ``session-*.scope``, not a unit).
CODE_SERVE_STALE = "serve_stale"
CODE_UNSUPERVISED = "unsupervised"
#: Rows (k)/(n): the node kept its own custom instructions / tier map over a
#: mirror. Named, like (j)'s and the MCP grant's below, because enrollment's
#: receipt (``enrollment.public_report``) admits only ``CODE_*`` values — a
#: literal code there made a mesh with such a peer fail enrollment verify.
CODE_KEPT_OWN = "kept_own"
#: Row (j): the peer borrows openai per session, so ``/model`` is refused there.
CODE_SESSION_SCOPED_SHARE = "session_scoped_share"
#: MCP credential: the stored grant is expired/tombstoned on this device.
CODE_LOCAL_GRANT_UNAVAILABLE = "local_grant_unavailable"
#: Subagent tier pins (2026-11-14): a role pins a tier the peer cannot resolve.
CODE_TIER_UNAVAILABLE = "tier_unavailable"
#: MCP credential (#3947, the offline hold for GitHub and MCP): the peer is using a
#: sign-in its owner lent before going offline, until the hold ends. Named for the
#: reason ``CODE_KEPT_OWN`` is: enrollment's receipt admits only ``CODE_*`` values,
#: so a literal here made a mesh whose peer rode a held MCP login fail verify. The
#: same word as the model row's effective state, on purpose — one name, one fact.
CODE_HELD_OFFLINE = "held_offline"

#: Rows read from the peer's own state carry ``source: "peer"``; rows about a
#: fact that could not be established carry ``"unknown"``. ``"local"`` is kept
#: for this side's own facts (the build comparison is composed here).
SOURCE_PEER = "peer"
SOURCE_LOCAL = "local"
SOURCE_UNKNOWN = "unknown"


# ---------------------------------------------------------------------------
# Small shared helpers
# ---------------------------------------------------------------------------


def _bounded(value: Any, limit: int) -> str:
    return str(value or "")[:limit]


def _credential_shape(text: Any) -> str:
    """The credential shape ``text`` is spelled like, through the ONE table.

    Reuses the definitions module's guard rather than a second pattern: the
    shape table in ``redaction_shapes`` is what every export, tool result and
    transcript is scanned with, and a payload guarded by a different copy of it
    would eventually disagree with the rest of the product about what a
    credential looks like.
    """
    from local_operator.network.definitions import credential_shape

    return credential_shape(text)


def _safe_text(value: Any, *, limit: int = 300) -> str:
    """A bounded string — or ``""`` when it LOOKS like a credential."""
    text = _bounded(value, limit)
    if text and _credential_shape(text):
        return ""
    return text


# ---------------------------------------------------------------------------
# This device's own facts (the peer handler's half)
# ---------------------------------------------------------------------------


def _open_store(root: Path, *, read_only: bool = False) -> Any | None:
    """An ``AuthStore`` for ``root``, or ``None`` when no database exists yet.

    ``read_only=True`` is the readiness path's no-write mode. Offer/share reads
    keep the default: they need the live WAL answer even though the historical
    constructor has side effects, which are outside this readiness fix.

    THE GUARD IS THE READ-ONLY PROMISE: ``AuthStore.__init__`` CREATES its
    database (mkdir, a 0600 file, then the schema), so constructing one on a
    device that has never signed in would make this report a WRITER — exactly
    the class ``test_reads_create_nothing`` exists to prevent. The database's
    absence is also the definite answer ("no store at all is a definite
    False", ``has_stored_row``), so nothing is lost by checking first.

    ``db_path`` is passed explicitly: the store derives its default database
    from ``config_dir()`` (ambient), and a report about ROOT A must read A's
    database even when the process's ambient root is B's.
    """
    database = root / "auth.db"
    if not database.exists():
        return None
    from local_operator.providers.auth_store import AuthStore

    if read_only:
        return AuthStore.open_read_only(database)
    return AuthStore(db_path=database, config_dir=root)


def _read_only_store_unavailable(store: Any) -> bool:
    """Whether a read-only store cannot prove its CURRENT credential contents.

    Corrupt/foreign schemas and a WAL the store could not read (an immutable
    snapshot beside a non-empty ``-wal``) must both read as UNKNOWN. Returning
    rows (or ``[]``) in either case would fabricate readiness. A live writer's
    WAL is NOT this case: the store reads it (``AuthStore._connect_read_only``),
    so a busy owner answers definitely instead of "could not be read".
    """
    if store is None:
        return False
    for name in ("read_only_unavailable", "read_only_sidecar_present"):
        probe = getattr(store, name, None)
        if not callable(probe):
            continue
        try:
            if probe():
                return True
        except Exception:  # noqa: BLE001 — an unreadable probe cannot prove contents
            return True
    return False


def local_anchor_identity() -> dict[str, str]:
    """This device's operator anchor identity — public data only; never raises.

    ``{"key_id"}`` from
    :func:`local_operator.network.approvals.local_anchor_trio` — THE reader the
    onboarding request files its anchor trio with, over
    ``operator.trust.load_local_anchor`` (the installed, usable anchor first; the
    staged statement after it). A peer is compared against the key a NEW
    approval would PLANT there; a second reader here would name a key the
    approval does not install.

    The key id is public anchor data — the value ``lop operator anchor export``
    prints to compare, the same convention ``mirror_authority.state_fact``
    follows — never key material. The short grouped fingerprint a person reads is
    DERIVED from it here (:func:`_short_anchor_fp`), so the value PRINTED is the
    digest that was COMPARED, never a separate claimed one (review round 1,
    MINOR-2). ``""`` means "not knowable here": an anchor that cannot be read is
    never a mismatch.
    """
    try:
        from local_operator.network.approvals import local_anchor_trio

        trio = local_anchor_trio()
    except Exception:  # noqa: BLE001 — an unreadable anchor is not knowable, not a crash
        return {"key_id": ""}
    if not isinstance(trio, Mapping):
        return {"key_id": ""}
    return {"key_id": _bounded(trio.get("key_id") or "", 80)}


def _short_anchor_fp(key_id: str) -> str:
    """``spki_fp``'s grouped display derived from a ``key_id`` alone.

    The two are truncations of ONE digest: ``key_id_for`` is the first 32 hex of
    ``sha256(spki)`` and ``spki_fp`` its first 16, uppercased and grouped
    (``operator/verify.py``). So a peer that sent only a key id can still be
    shown the value a human compares two screens by. Cosmetic, never authority.
    """
    text = key_id.upper()[:16]
    return "-".join(text[start : start + 4] for start in range(0, len(text), 4))


def operator_fact() -> dict[str, Any]:
    """The operator-authority level and what it rests on. Never raises.

    ``verify_only`` (remote-onboarding §2.5, OQ6): an anchor this host can
    VERIFY with but cannot SIGN with — the node-side case, where authority was
    installed as public data and the private half lives on the operator's own
    devices. The level is what the anchor CLAIMS; ``verify_only`` is the extra
    fact that stops the claim from being read as "signs here": a host can be
    ``operator-presence`` and still hold no key, because the anchor says which
    backend the OPERATOR's machine uses, not what this machine has.

    ``anchor_key_id`` (ADDITIVE ON THE WIRE, 2026-12-26): the public key id of
    THIS device's operator anchor, from the same reader an onboarding request
    names its anchor with (:func:`local_anchor_identity`). A signed approval is
    verified against the anchor INSTALLED THERE, so a peer pinning another key
    refuses every signature this device makes; a viewer needs both key ids to see
    that (:func:`operator_row`'s mismatch row) and derives the fingerprints it
    prints from those same ids. Absent from an older peer's answer and ``""``
    when no anchor is readable: a reader takes either as "not knowable", never as
    a mismatch. Nothing else travels: a fingerprint beside the id would be a
    second source for one digest, free to disagree with the key compared.
    """
    identity = local_anchor_identity()
    try:
        from local_operator.operator import operator_authority_report

        report = operator_authority_report()
    except Exception:  # noqa: BLE001 — an unreadable anchor is a fact, not a crash
        return {
            "level": "unreported",
            "reason": "the authority report could not be built",
            "anchor_installed": False,
            "anchor_root_owned": False,
            "presence": False,
            "verify_only": False,
            "anchor_key_id": identity["key_id"],
        }
    level = _bounded(report.get("level") or "unreported", 60)
    installed_levels = ("operator-presence", "operator-file-only")
    verify_only = level in installed_levels and not _can_sign_here()
    return {
        "level": level,
        # EVERY carried string goes through the shape guard, reasons included:
        # the module's rule is "any text that merely LOOKS like a credential is
        # withheld rather than sent", and a reason is text this device did not
        # write (round 1, MINOR-2 — the sweep was narrower than the claim).
        "reason": _safe_text(report.get("reason") or "", limit=200),
        "anchor_installed": bool(report.get("anchor_installed")),
        "anchor_root_owned": bool(report.get("anchor_root_owned")),
        "presence": bool(report.get("presence")),
        "verify_only": verify_only,
        "anchor_key_id": identity["key_id"],
    }


def probe_signer(expected_key_id: str | None = None, *, config_root: Path | None = None) -> bool:
    """:func:`_can_sign_here`'s answer, RAISING when the question could not be answered.

    "No" and "could not look" are the same to a caller about to sign, and opposite to one
    deciding whether this host is the operator's or a node (``mirror_authority``): a
    locked keychain or a missing key agent must not turn the operator's own device into a
    node. ``False`` here means the backend itself said this host has no such key.
    """
    from local_operator.operator.keychain import SECURE_ENCLAVE, choose_backend
    from local_operator.operator.trust import load_anchor
    from local_operator.paths import config_dir

    loaded = load_anchor()
    anchor = loaded.anchor if loaded.usable else None
    backend_name = anchor.backend if anchor else "auto"
    if expected_key_id is None and anchor is not None:
        expected_key_id = str(anchor.key_id or "")
    if backend_name == SECURE_ENCLAVE and sys.platform != "darwin":
        # A key in a Mac's Secure Enclave cannot be on this host, and asking for it here
        # fails like a broken install. That is an answer, not an unknown: without this
        # every Linux node under a Mac's anchor would stop following it.
        return False
    backend: Any = choose_backend(backend_name, config_root=config_root or config_dir())
    signer: Any = backend.load()
    if signer is None:
        key_file = getattr(backend, "path", None)
        if key_file is not None and os.path.lexists(key_file):
            # The file backend also answers ``None`` for a key it may not read.
            raise PermissionError("the operator key file is there but could not be read")
        return False
    try:
        held = str(getattr(getattr(signer, "handle", None), "key_id", "") or "")
    finally:
        try:
            signer.close()
        except Exception:  # noqa: BLE001 — closing a probe is best-effort
            pass
    if expected_key_id is None:
        return True
    # An empty expectation (an anchor without a key id) matches nothing: fail
    # closed rather than let any key stand in for an unnamed one.
    return bool(expected_key_id) and held == expected_key_id


def _can_sign_here(expected_key_id: str | None = None, *, config_root: Path | None = None) -> bool:
    """Whether THIS host holds the ANCHOR's private half, probed without prompting.

    The probe is the operator module's own signer lookup (the anchor names the
    backend), and it is the ONLY sound question to ask: a keychain query from
    an unsigned process cannot see a ``secure-enclave`` item (the -25300 trap),
    so anything cheaper than the real loader would answer "no key" for a host
    that has one. ``False`` on every failure — a broken agent is "cannot sign
    NOW", which is the fact this answer is for — and the signer is closed
    immediately, because a probe must leave nothing running.

    "A signer loads" is NOT the question (PR #3905 review r2, M3): a second Mac
    that ran ``lop operator init`` holds ITS OWN operator key, and counting that
    as authority made it author routing for the fleet and refuse the head's.
    The loaded key must be the one the anchor pins: ``expected_key_id`` when the
    caller already holds the anchor, else the installed anchor's own key id. With
    no usable anchor and no expectation there is nothing to compare against, so
    any loadable key answers (the pre-anchor "has a key at all" reading).
    """
    try:
        return probe_signer(expected_key_id, config_root=config_root)
    except Exception:  # noqa: BLE001 — see above: "cannot sign", not a crash
        return False


def git_identity_fact(home: Path | None = None) -> dict[str, Any]:
    """``user.name``/``user.email`` from the GLOBAL git config files.

    Read as FILES (configparser), never a ``git config`` subprocess: this runs
    inside a peer's relay on a request path, where a process spawn per check
    would be paid on every report, and the question v1 asks — are the values
    SET at global scope — needs no include/env resolution (design §8.5 defers
    those, with the credential-helper and ssh posture).

    Precedence matches git's own: ``~/.config/git/config`` is read first and
    ``~/.gitconfig`` overrides it (git's documented order — a single-valued
    variable in the XDG file is overwritten by whatever is in ``~/.gitconfig``).

    A missing file is the ordinary state; an unparsable one is skipped rather
    than fatal — this is a report, and the next file may still carry the
    answer.
    """
    root = home if home is not None else Path.home()
    parser = configparser.ConfigParser(interpolation=None)
    # ``interpolation=None`` is load-bearing: git config values are literal
    # text, and the default BasicInterpolation raises on a bare '%'.
    for path in (root / ".config" / "git" / "config", root / ".gitconfig"):
        try:
            with open(path, "r", encoding="utf-8") as handle:
                parser.read_file(handle)
        except (OSError, UnicodeDecodeError, configparser.Error):
            continue
    # Section names are case-sensitive in configparser and case-INsensitive in
    # git, so the section is found case-insensitively ('[User]' counts).
    section = next((name for name in parser.sections() if name.strip().lower() == "user"), "")

    def value(option: str) -> str:
        if not section:
            return ""
        try:
            return _safe_text(parser.get(section, option, raw=True).strip(), limit=200)
        except (configparser.Error, ValueError):
            return ""

    return {"user_name": value("name"), "user_email": value("email")}


def _checkout_git_dir(path: Path) -> Path | None:
    """The git directory at ``path``, including a linked worktree's indirection."""
    marker = path / ".git"
    try:
        if marker.is_dir():
            return marker
        if not marker.is_file():
            return None
        with open(marker, encoding="utf-8") as handle:
            declaration = handle.read(4096).splitlines()[0]
        prefix = "gitdir:"
        if not declaration.startswith(prefix):
            return None
        git_dir = Path(declaration[len(prefix) :].strip())
        return git_dir if git_dir.is_absolute() else path / git_dir
    except (IndexError, OSError, UnicodeError):
        return None


def _is_git_checkout(path: Path) -> bool:
    """Whether ``path`` is a worktree root, not merely a directory named like one.

    Read git's own small metadata files rather than spawning a process on every
    readiness report (the same relay-path constraint as ``git_identity_fact``).
    A normal checkout has objects/refs below `.git`; a linked worktree reaches
    them through `commondir`. No clone, fetch, config write or index refresh is
    possible here.
    """
    git_dir = _checkout_git_dir(path)
    if git_dir is None:
        return False
    try:
        if not (git_dir / "HEAD").is_file():
            return False
        common_dir = git_dir
        common_marker = git_dir / "commondir"
        if common_marker.is_file():
            with open(common_marker, encoding="utf-8") as handle:
                relative = handle.read(4096).strip()
            if not relative:
                return False
            common_dir = Path(relative)
            if not common_dir.is_absolute():
                common_dir = git_dir / common_dir
        return (common_dir / "objects").is_dir() and (common_dir / "refs").is_dir()
    except (OSError, UnicodeError):
        return False


def repository_fact(
    home: Path | None = None, *, repository: Mapping[str, Any] | None = None
) -> dict[str, Any]:
    """The requested working copy's path, clone URL and filesystem state.

    ``repository.path`` is a path ON THE PEER (absolute, ``~/...`` or relative
    to its home), never the viewer's checkout path. ``repository.url`` alone is
    also a sufficient identity: its final path component names the peer-side
    destination.

    NO REQUEST NAMES NO REPOSITORY (2026-11-05). This used to fall back to the
    installed distribution's own name and project URL, so a readiness answer
    about ANY repository was written in the context of ``~/local-operator``: a
    peer reported ``ok`` for a checkout the caller never asked about, and the
    caller read that ``ok`` as an answer about the repository it DID mean. The
    cwd is not a fallback either — a supervised relay commonly starts in HOME
    or ``/``, so probing there would answer about a directory no session was
    going to use. With nothing named this fact says so (``state:
    unrequested``) and claims nothing about the filesystem. The fact is names
    and state only.
    """
    root = home if home is not None else Path.home()
    request = repository if isinstance(repository, Mapping) else {}
    raw_path = str(request.get("path") or "").strip()
    url = str(request.get("url") or "").strip()
    if not raw_path and not url:
        return {"path": "", "url": "", "state": "unrequested"}
    if raw_path == "~":
        path_text = str(root)
    elif raw_path.startswith("~/"):
        path_text = str(root / raw_path[2:])
    elif raw_path:
        candidate = Path(raw_path).expanduser()
        path_text = str(candidate if candidate.is_absolute() else root / candidate)
    else:
        # A URL is a repository identity too. Derive its natural destination
        # instead of pairing it with a package name nobody asked about.
        name = url.rstrip("/").rsplit("/", 1)[-1].removesuffix(".git")
        path_text = str(root / name) if name else ""
    path = Path(path_text) if path_text else None
    if path is None:
        state = "unidentified"
    elif not path.exists():
        state = "missing"
    elif not path.is_dir() or not _is_git_checkout(path):
        state = "not_git_checkout"
    else:
        state = "checkout"
    return {"path": path_text, "url": url, "state": state}


#: The command-line tools a lane is expected to find on a device it runs on.
#: Ordered, and one fixed set: the row reads it in this order, so a consumer's
#: checklist cannot drift from the run-time probe. The 2026-10-06 request: a
#: lane on cloud-node-1 discovered node/npm/make/docker were absent — and gh
#: was present but not on PATH and not signed in — only mid-task; this
#: inventory lets a planner read all of it BEFORE it starts.
TOOLING_TOOLS: tuple[str, ...] = ("gh", "glab", "node", "npm", "make", "docker")

#: The package managers a remedy may name a command for. A
#: remedy has to be a command the reader can PASTE ON THAT DEVICE (2026-11-05),
#: and which command that is depends on the device: a Homebrew Mac and a Debian
#: node take different lines for the same tool. The probe asks the same
#: ``_resolve_program`` seam the tools themselves use, so it is read-only and a
#: test can pin it the same way. The order here is the macOS-and-unknown-host
#: order; :func:`_package_manager_order` reorders it per platform.
TOOLING_PACKAGE_MANAGERS: tuple[str, ...] = ("brew", "apt-get", "dnf", "pacman", "winget")

#: The managers that SHIP WITH the operating system, asked before any user-space
#: one on the same host. A Debian box with Linuxbrew installed answers ``brew`` if
#: the order above is read literally — and this build has no ``("linux", "brew")``
#: recipe, so the reader got the description instead of the ``sudo apt-get
#: install`` line that works there. macOS is untouched by the reorder: it has no
#: distribution manager to find, so ``brew`` still resolves first there.
_DISTRIBUTION_PACKAGE_MANAGERS: tuple[str, ...] = ("apt-get", "dnf", "pacman")

#: The install RECIPE per (platform, manager): the command template, the package
#: each tool comes from, and any tool the manager does not carry. ONLY the two
#: rows this fleet actually runs are stated: ``brew`` on macOS and ``apt-get`` on
#: Debian/Ubuntu. Formula and package names were checked against the live
#: indexes (``brew info`` on this machine; Debian 'trixie' and Ubuntu 'noble'
#: carry ``gh`` and ``glab``) rather than guessed — a remedy naming a package
#: that does not exist is worse than the vague sentence it replaces, so every
#: other manager falls back to naming the tools and the device instead of
#: inventing a command for a distribution this module cannot see.
#:
#: ``npm`` rides the ``node`` package (``brew install npm`` resolves to the node
#: formula, and node ships npm), so one package installs both and the row says
#: so. macOS's ``make`` comes from the developer tools, not from Homebrew — the
#: ``make`` formula installs GNU make as ``gmake``, which the probe would still
#: read as absent, so it gets its own command.
TOOLING_INSTALL_RECIPES: Mapping[tuple[str, str], Mapping[str, Any]] = {
    ("darwin", "brew"): {
        "template": "brew install {packages}",
        "packages": {
            "gh": "gh",
            "glab": "glab",
            "node": "node",
            "npm": "node",
            "docker": "docker",
        },
        "separate": {"make": "xcode-select --install"},
        "covers": {"npm": "node"},
    },
    ("linux", "apt-get"): {
        "template": "sudo apt-get install -y {packages}",
        "packages": {
            "gh": "gh",
            "glab": "glab",
            "node": "nodejs",
            "npm": "npm",
            "make": "make",
            "docker": "docker.io",
        },
        "separate": {},
        "covers": {},
    },
}

#: How much of ``hosts.yml`` the structural scan may read. gh's file is a few
#: hundred bytes; the bound exists so a pathological file cannot make a report
#: read it wholesale — the scan needs only the top-level keys.
_GH_HOSTS_SCAN_LIMIT = 64 * 1024

#: A TOP-LEVEL YAML key line in ``hosts.yml`` — ``github.com:`` — with no
#: leading space and no inline value. The scan tests SHAPES ONLY: an indented
#: value line (where the token sits, when the token is in this file at all)
#: can never match, so no value is captured, and the match is folded to a
#: boolean before anything can leave this module.
_GH_HOSTS_ENTRY_RE = re.compile(rb"^[A-Za-z0-9][\w.:-]*:[ \t]*$", re.MULTILINE)


def _probe_reason(exc: BaseException) -> str:
    """The NAME of what went wrong, bounded — never the message it carries."""
    return _safe_text(type(exc).__name__, limit=80)


def _resolve_program(name: str, *, path: str | None = None) -> str | None:
    """``shutil.which`` behind ONE name, so the probe has one seam.

    Answers with the ABSOLUTE path (which is what the remedy's fact needs); the
    wrapper exists so a test can pin the failure path without patching
    ``shutil`` for the whole process, and so the PATH question is asked in
    exactly one place.
    """
    return shutil.which(name, path=path)


def _tool_location(name: str, local_bin: Path) -> dict[str, Any]:
    """Where ``name`` resolves for this device, as a four-state cell.

    ``on_path`` — ``shutil.which`` found it on THIS process's PATH, the same
    environment an offloaded request executes in. ``off_path`` — the PATH probe
    missed but the user-local bin directory has it. ``absent`` — neither probe
    found it. ``unknown`` — a probe RAISED, so neither "present" nor "absent"
    may be claimed (the never-a-false-ok discipline; the reason rides the cell).
    """
    try:
        found = _resolve_program(name)
    except Exception as exc:  # noqa: BLE001 — a broken probe is a fact, not a crash
        return {"state": "unknown", "path": "", "reason": _probe_reason(exc)}
    if found:
        return {"state": "on_path", "path": _safe_text(found, limit=300)}
    try:
        local = _resolve_program(name, path=str(local_bin))
    except Exception as exc:  # noqa: BLE001 — see above
        return {"state": "unknown", "path": "", "reason": _probe_reason(exc)}
    if local:
        return {"state": "off_path", "path": _safe_text(local, limit=300)}
    return {"state": "absent", "path": ""}


def _gh_auth_fact(home: Path) -> dict[str, Any]:
    """Whether a GitHub CLI login is STORED here — structure, never material.

    The honest signals the 2026-10-06 request names: ``~/.config/gh/hosts.yml``
    existence AND whether an entry exists — existence alone is not the second
    (a file left behind by ``gh auth logout`` carries no entry), so the file is
    opened READ-ONLY and scanned STRUCTURALLY: the scan tests top-level key
    shapes and keeps ONE boolean. No value is parsed, retained, or carried, so
    the token the file may hold cannot travel (the module's names-only rule);
    that it is opened at all is deliberate, documented, and the reason the
    signal can be called honest. An unreadable file answers ``None`` with the
    reason — never ``False``, which would be a false "not signed in".

    Deferred, like git's include/env resolution (§8.5): the DEFAULT path only,
    so a ``GH_CONFIG_DIR``/``XDG_CONFIG_HOME`` relocation is not chased in v1.
    That the token itself may live in the OS keychain (gh's secure-storage
    default) does not move this signal: the host entry is what ``gh auth
    login`` writes on every platform, and the keychain is not a fact this
    report may read.
    """
    path = home / ".config" / "gh" / "hosts.yml"
    fact: dict[str, Any] = {
        "hosts_file": False,
        "has_entry": False,
        "config_path": _safe_text(str(path), limit=300),
    }
    try:
        with open(path, "rb") as handle:
            raw = handle.read(_GH_HOSTS_SCAN_LIMIT)
    except FileNotFoundError:
        return fact
    except OSError as exc:  # the file is there but cannot be read: say why, never guess
        fact["hosts_file"] = True
        fact["has_entry"] = None
        fact["reason"] = _probe_reason(exc)
        return fact
    fact["hosts_file"] = True
    fact["has_entry"] = bool(_GH_HOSTS_ENTRY_RE.search(raw))
    return fact


def _package_manager_order(platform: str) -> tuple[str, ...]:
    """The probe order for ``platform``: its own managers first, the rest after.

    ``platform`` is ``sys.platform`` at the call site and a parameter here so a
    test can read both a Linux host and a macOS host without rewriting the
    process's platform.
    """
    if not platform.startswith("linux"):
        return TOOLING_PACKAGE_MANAGERS
    return _DISTRIBUTION_PACKAGE_MANAGERS + tuple(
        name for name in TOOLING_PACKAGE_MANAGERS if name not in _DISTRIBUTION_PACKAGE_MANAGERS
    )


def _package_manager_fact(platform: str | None = None) -> dict[str, Any]:
    """Which package manager THIS device would install a tool with, or empty.

    The remedy must name a command that device can actually run, and the same
    tool installs differently on each platform: ``brew install gh`` here,
    ``apt-get install gh`` there. Only the NAME and path are reported — the fact
    is what the viewer needs to pick a command, nothing about the machine's
    package state. An unprobeable name is ``""``, never a guess, and the row's
    fallback sentence then names the tools without inventing a manager.

    The probe order follows the platform (:func:`_package_manager_order`), not
    the fixed tuple: a tool's presence says nothing about which manager OWNS the
    system, and on Linux that is the distribution's — Linuxbrew sits beside apt
    on hosts where only apt has a recipe here.
    """
    host = sys.platform if platform is None else platform
    for name in _package_manager_order(host):
        try:
            found = _resolve_program(name)
        except Exception as exc:  # noqa: BLE001 — a broken probe is a fact, not a crash
            return {"name": "", "path": "", "reason": _probe_reason(exc)}
        if found:
            return {"name": name, "path": _safe_text(found, limit=300)}
    return {"name": "", "path": ""}


def tooling_fact(home: Path | None = None) -> dict[str, Any]:
    """What command-line tooling a lane would find here, as facts. Names only.

    The probe reads THIS process's environment — its PATH and the home it is
    given — because that is what the relay answering the ask can honestly
    attest to; a tool present only in some other shell's PATH is not claimed
    here (the system-tools guide's "a shell that answered command not found is
    only evidence about THAT shell", applied to the reporter). Read-only: the
    module's ``test_reads_create_nothing`` discipline applies to every fact
    collected on a peer's request path, this one included.
    """
    root = Path.home() if home is None else home
    local_bin = root / ".local" / "bin"
    return {
        "tools": {name: _tool_location(name, local_bin) for name in TOOLING_TOOLS},
        "gh_auth": _gh_auth_fact(root),
        "local_bin_dir": _safe_text(str(local_bin), limit=300),
        # ADDITIVE ON THE WIRE: a viewer built before these keys ignores them,
        # and this build reads their absence as "manager unknown" — the remedy
        # then names the tools rather than a command it cannot stand behind.
        "platform": _safe_text(sys.platform, limit=40),
        "package_manager": _package_manager_fact(),
    }


def _secret_mesh_origin(root: Path | None, name: str) -> dict[str, Any] | None:
    """The mesh-copy origin a stored secret carries, or ``None`` for "its own".

    THE ONLY SOURCE THAT CAN ANSWER THIS (review NIT, R1-4). A credential's
    provenance is written by the copy path into the RECEIVING store
    (``sync.MESH_ORIGIN_KEY`` / the secret record's ``origin``); reading the
    SHARER's placement documents answered a question about that device's books,
    not about the store the credential actually sits in, and two devices can hold
    different views of the same share.

    ``None`` is "this store holds no origin marker", which is what a secret this
    device created itself looks like. An unreadable store is also ``None`` here
    because the caller cannot distinguish it — the ladder already refuses to
    resolve an unreadable store into an arm, so this branch is never reached with
    one that matters.
    """
    if root is None:
        return None
    record = None
    try:
        from local_operator.secrets import access
        from local_operator.secrets.keys import store_path

        if not store_path(root).exists():
            return None
        store = access.open_store(root)
    except Exception:  # noqa: BLE001 — no store is no marker
        return None
    try:
        record = store.describe(name)
    except Exception:  # noqa: BLE001 — absent or unreadable: no marker either way
        return None
    origin = getattr(record, "origin", None)
    if not isinstance(origin, Mapping) or not origin:
        return None
    return {
        "owner_device": _safe_text(str(origin.get("owner_device") or ""), limit=80),
        # No name rides the marker; the viewer names the device it knows.
        "key": _safe_text(str(origin.get("key") or ""), limit=200),
    }


def github_fact(root: Path, home: Path | None = None) -> dict[str, Any]:
    """Which arm of THIS device's GitHub ladder serves, what it covers, where it came from.

    The peer half of the row that has to tell a COPY from a BROKERED GRANT
    (2026-11-06). ``credentials.github.resolve_source`` is the ladder's own
    resolver — the same one the lender serves with and the share verb checks — so
    a peer answering from it cannot disagree with what would actually serve there.

    ``source`` is ``app`` / ``token`` / ``gh`` / ``""`` (no arm) / ``unreadable``,
    spelled by the module that owns the vocabulary rather than re-spelled here.
    ``permissions`` and ``repositories`` are sent for the APP arm only: it is the
    one arm whose coverage is knowable without a network call (the mint's
    permissions are fixed and narrowed to the designated repositories), and
    ``repositories: null`` states that the designated list could NOT be read — a
    different answer from an empty list, which is "none designated" (review R1-3).
    A token or a gh login carries its scopes in the credential, which this report
    never reads, so the viewer is told nothing rather than something flattering.

    ``origin`` is the mesh-copy marker from THIS device's own store, or ``null``
    for a credential it created itself; the KEY is always present when an arm
    resolves, so a viewer can tell "no marker" from "that peer did not say"
    (review NIT: provenance read from the sharer's books was the wrong source).

    NAMES AND SHAPES ONLY, like every other fact in this payload: no token, no key,
    no path into either. Read-only — ``resolve_source`` reads the encrypted store's
    METADATA and gh's hosts file; it never constructs a store that does not exist.
    """
    from local_operator.network.credentials import github as github_mod

    try:
        source = github_mod.resolve_source(root, home=home)
    except Exception:  # noqa: BLE001 — a broken ladder read is "not known"
        return {"source": SOURCE_UNKNOWN}
    fact: dict[str, Any] = {
        "source": _safe_text(source, limit=40),
        # A flag the viewer can branch on without re-deriving the vocabulary:
        # this device holds an arm that would serve a push by ITSELF.
        "has_local": source
        in (github_mod.SOURCE_APP, github_mod.SOURCE_TOKEN, github_mod.SOURCE_GH),
    }
    if source in github_mod.LENDABLE_SOURCES:
        _designation_fact(fact, root, source)
    if source == github_mod.SOURCE_APP:
        fact["permissions"] = dict(github_mod.GITHUB_PERMISSIONS)
        fact["origin"] = _secret_mesh_origin(root, github_mod.APP_SECRET_NAME)
    elif source == github_mod.SOURCE_TOKEN:
        fact["origin"] = _secret_mesh_origin(root, github_mod.TOKEN_SECRET_NAME)
        # When it expires, as GitHub said at the last check: a date, not a secret.
        expires = github_mod.token_check(root).get("expires", "")
        if expires:
            fact["expires"] = expires
    held = _github_held_fact(root)
    if held:
        fact["held"] = held
    return fact


def _github_held_fact(root: Path) -> dict[str, Any] | None:
    """``{"until", "owner_device", "owner_name"}`` while this device holds a lent GitHub grant.

    THE OFFLINE HOLD FOR GITHUB (2026-11-14, "Yes, GitHub and MCP"): the grant lives
    in the memory of whichever session process borrowed it, so the durable ``held``
    evidence row it wrote (``client._held_or`` → ``mcp_state``) is how this report —
    another process — knows a push here is riding a hold, and until when. ``None``
    when no row says so or its end has passed: a lapsed hold must not read as usable.
    Names and a time only; the token never reaches the evidence file.
    """
    try:
        from local_operator.network.credentials import github as github_mod
        from local_operator.network.credentials import mcp_state
        from local_operator.network.credentials.placement import placement_entries_for

        placed = placement_entries_for(provider=github_mod.GITHUB_KEY, root=root)
        if placed is None:
            return None
        network_id, _entry = placed
        row = mcp_state.load(network_id, root).get(github_mod.GITHUB_KEY) or {}
        if row.get("state") != "held" or not mcp_state.held_until_clause(row.get("until")):
            return None
        return {
            "until": float(row["until"]),
            "owner_device": _safe_text(str(row.get("owner_device") or ""), limit=128),
            "owner_name": _safe_text(str(row.get("owner_name") or ""), limit=120),
        }
    except Exception:  # noqa: BLE001 — an unreadable hold reads as "no hold stated"
        return None


#: How many designated names a readiness fact carries. The COUNT is always
#: exact (``repositories_count``); the names are a sample so an enumerated list
#: of hundreds does not bloat every readiness reply. ``lop network credential
#: github repos`` on the owner prints the whole list.
READINESS_REPOSITORY_SAMPLE = 50


def _designation_fact(fact: dict[str, Any], root: Path, source: str) -> None:
    """The effective GitHub designation, from the owner's CACHE only.

    ``allow_fetch=False``: readiness never calls GitHub. ``repositories_origin``
    is ``explicit`` / ``enumerated`` / ``last_good`` / ``unavailable`` (the
    vocabulary ``credentials.github`` owns) and ``repositories_age_s`` the age of
    an enumerated list, so a viewer can say "the last good list, 9 h old" rather
    than presenting a stale list as current. ``repositories: null`` keeps its
    meaning — the designation could not be read at all.
    """
    from local_operator.network.credentials import github as github_mod

    try:
        designated = github_mod.designation(root, source=source, allow_fetch=False)
    except Exception:  # noqa: BLE001 — an unreadable list is "not stated"
        fact["repositories"] = None
        return
    names = list(designated.repositories)
    fact["repositories"] = [
        _safe_text(name, limit=200) for name in names[:READINESS_REPOSITORY_SAMPLE]
    ]
    fact["repositories_count"] = len(names)
    fact["repositories_origin"] = _safe_text(designated.origin, limit=40)
    fact["repositories_age_s"] = int(designated.age_s()) if designated.fetched_at else None
    fact["excluded_count"] = int(designated.excluded_count)
    if designated.error:
        fact["repositories_error"] = _safe_text(designated.error, limit=200)


def _transport_of(raw: Mapping[str, Any]) -> str:
    """The transport the entry spells, with mcp/config.py's own inference.

    Mirrors ``_coerce_server_config``: an explicit ``type`` wins; otherwise a
    ``command`` implies stdio and a ``url`` implies http. Kept as a mirror
    rather than an import because that helper is private to the config module
    and this is a read of ONE file, not the merged discovery list.
    """
    declared = raw.get("type")
    if declared in ("stdio", "http", "sse"):
        return str(declared)
    if raw.get("command"):
        return "stdio"
    if raw.get("url"):
        return "http"
    return "stdio"


def _mcp_row_exists(store: Any | None, url: str) -> bool | None:
    """Whether this store holds an issued login for ``url``; ``None`` = unreadable.

    A registration-only row is not a login (F-READY-1 round 1, M1): it answers
    ``False`` here, as in the share verb and the admission re-check, so readiness
    never tells this device to share a login nobody signed into. The rule is
    ``McpTokenStorage.holds_grant`` (which says why a tombstoned grant still
    counts on this owner side). The name is kept: the ledger's guard cites it.

    ``store is None`` — this root has no database (``_open_store`` refuses to
    create one) — is answered HERE as a definite ``False``, never handed to
    ``McpTokenStorage``: its ``store=None`` means the OPPOSITE thing ("build the
    ambient store"), so the construction resolved to ``AuthStore()`` for the
    process's ambient root — which CREATES the database. A read-only report would
    write on the device it is describing as having no store, and would read the
    wrong root's rows whenever the two roots differ (found by the shareability
    ledger's creates-nothing cell, design §2; the rule is the one
    ``ViewerFacts.holds_mcp_login`` / ``has_local_provider_credential`` already
    apply at their own call sites).
    """
    if store is None:
        return False
    try:
        from local_operator.mcp.auth import McpTokenStorage

        return McpTokenStorage(url, store=store).holds_grant()
    except Exception:  # noqa: BLE001 — an unreadable store is "not known"
        return None


def mcp_server_login_here(server: Mapping[str, Any]) -> bool | None:
    """Whether a peer's MCP fact row holds a login its runtime would USE.

    ``has_row`` is any credential row, and the MCP SDK writes one (``client_info``
    only) the moment it DISCOVERS a server — long before anyone signs in. The
    runtime does not count that row, or a tombstoned one, as a local grant
    (``mcp.auth.server_has_stored_grant``): a session there borrows the share.
    Readiness, the shareability ledger and the offer builder must answer the SAME
    question, or a non-technical operator is told to "sign in again on <node>" — a
    headless node — for a server that already works there (F-READY-1).

    Three-valued like ``has_row``: ``None`` = the store could not be read. A node
    new enough to export ``usable_grant`` is taken at its word. An older node
    (``v0.90.14`` already exports both fields read here) never sent it, so a row
    with NEITHER an access token NOR a refresh token is read as no login: that is
    exactly the registration-only shape, and every real login carries one of them.
    """
    has_row = server.get("has_row")
    if has_row is not True:
        # ``0 in (False, None)`` is True, so a membership test would pass a
        # non-boolean through; only a definite ``False`` is a definite no.
        return False if has_row is False else None
    diagnostics = server.get("auth_diagnostics")
    if not isinstance(diagnostics, Mapping):
        return True
    usable = diagnostics.get("usable_grant")
    if isinstance(usable, bool):
        return usable
    return not (
        diagnostics.get("access_state") == "absent"
        and diagnostics.get("refresh_presence") == "absent"
    )


def mcp_header_ref_server(server: Mapping[str, Any], *, shared: bool) -> bool:
    """Whether an HTTP/SSE server's credential question is its ``${REF}`` headers.

    Slack's shape: an Authorization header naming ``${SLACK_TOKEN}``, no auth
    block, no login. Its question is "does the device resolve that name", and
    the login path answers a different one — on readiness it read the viewer's
    (often WAL-locked, read-only) auth.db and said "unknown"; on the ledger it
    said "sign in here first" while the secret was set (QA round 1, Q2).

    NARROW ON PURPOSE (review round 1, M2). A ``${REF}`` header is not proof that
    a server needs no login: an OAuth server discovered by challenge has no auth
    block either, and a holder that BORROWS it has no local login by definition.
    So any evidence of a login share — ``shared``: a placement entry on either
    side, or recorded owner evidence — keeps the server on the login path, where
    the pull gap and an observed owner refusal are reported instead of hidden
    behind a green "resolves every referenced credential" row.

    ANY LOCAL ROW IS OAUTH EVIDENCE (review round 2, M1-r2), so ``has_row`` is
    read raw here, not through :func:`mcp_server_login_here`. The SDK writes a
    registration row only after a challenge plus discovery, and a tombstoned row
    means a real login existed; the runtime does not authenticate either one, so
    sending them down the ref path printed "resolves every referenced credential"
    over a session that fails, and dropped the one login needing repair from the
    ledger. Slack's shape has no row at all and keeps the ref path.
    """
    if str(server.get("transport") or "") not in ("http", "sse"):
        return False
    return (
        bool(server.get("refs"))
        and not server.get("auth_declared")
        and server.get("has_row") is not True
        and not shared
    )


def mcp_login_dead(server: Mapping[str, Any]) -> bool:
    """Whether a server's local login row is a TOMBSTONED grant (value-free facts).

    The one shape the owner side answers differently from the runtime: the
    runtime will not use it, yet sharing it is deliberate — the holder's borrow
    then says "sign in again on <owner>" (``McpTokenStorage.holds_grant``). The
    ledger, the readiness viewer row and the share receipt all name it with
    :data:`MCP_DEAD_LOGIN_REMEDY`, so the three agree (review round 2, m1; QA Q3).
    """
    diagnostics = server.get("auth_diagnostics")
    return (
        server.get("has_row") is True
        and isinstance(diagnostics, Mapping)
        and diagnostics.get("access_state") == "dead"
    )


#: The ONE sentence for a tombstoned local login, on every owner-side surface.
#: Each surface says "no longer valid" in its own frame; this is the action.
MCP_DEAD_LOGIN_REMEDY = (
    "sign in again here; until then a share of it tells its holders to sign in "
    "again on this device"
)


def mcp_server_name_for_url(root: Path, url: str) -> str:
    """The configured NAME of the user-scope server at ``url``, or ``""``.

    ``/mcp login`` resolves a server NAME — ``tui/app.py`` hands the argument to
    ``mcp.grants.resolve_server``, whose ``manager.get_server_config(name)`` is a
    ``self._configs.get(name)`` lookup — so a remedy that pasted a URL there told
    the operator to run a command that answers "MCP server '<url>' is not
    configured" (agent review R1-1, reproduced against the real resolver).

    The name is the KEY of ``<root>/mcp.json``, so it is read from the file the
    writers target, the same one ``mcp_servers_fact`` reads. ``""`` is an honest
    answer — a server configured only at project scope, or one whose entry moved
    between the fact and this read — and every caller then words the action
    without pretending to be a runnable command.
    """
    try:
        document = json.loads((root / "mcp.json").read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, ValueError):
        return ""
    entries = document.get("mcpServers") if isinstance(document, dict) else None
    if not isinstance(entries, Mapping):
        return ""
    for name, raw in sorted(entries.items(), key=lambda pair: str(pair[0])):
        if isinstance(raw, Mapping) and str(raw.get("url") or "") == url:
            return _safe_text(str(name), limit=120)
    return ""


def mcp_login_remedy(url: str, *, name: str = "") -> str:
    """The ONE spelling of the "sign in here first" clause for an MCP server.

    Three surfaces compose it — the share verb's refusal (``cli``'s
    ``_require_local_credential``), the readiness row's detail (this module), and
    the shareability ledger's ``no login here yet`` row — and a second copy is
    exactly how one of them starts sending the operator to sign in somewhere other
    than "here".

    THE COMMAND MUST BE RUNNABLE (agent review R1-1, 2026-11-06). The clause
    names ``/mcp login <name>``: a SESSION command (the product action, typed in
    the composer — not a terminal instruction, so §2.9's rule still holds) whose
    argument is the server NAME, which is what ``mcp.grants.resolve_server``
    looks up. An earlier revision pasted the URL there and produced a command
    that always failed; the toasts have always spelled it as
    ``"<owner>: /mcp login <name>"``.

    WITHOUT A NAME THE CLAUSE NAMES NO COMMAND. ``name`` is empty when this
    device has no user-scope entry for ``url`` (a project-scope server, a share
    for a server another device hosts). Inventing a name would be the same class
    of lie in the other direction, so the sentence teaches the form —
    ``/mcp login <name>`` with the placeholder — instead of pretending to be a
    command the reader can paste.
    """
    if name:
        return f"run `/mcp login {name}` here first"
    return (
        "sign in here first: `/mcp` lists this device's servers by name, and "
        "`/mcp login <name>` signs one in"
    )


def mcp_dead_login_remedy(*, name: str = "") -> str:
    """The action for a TOMBSTONED local login, with its command when it is known.

    Same rule as :func:`mcp_login_remedy` (review R1-1): the sentence names an
    action a reader can carry out. A tombstoned grant is the one case where the
    command is ``/mcp reauth <name>`` — logout plus login as one grant — because a
    plain login reuses the dead registration (``tui/app.py``'s reauth arm).
    """
    if name:
        return f"{MCP_DEAD_LOGIN_REMEDY} (`/mcp reauth {name}` here)"
    return MCP_DEAD_LOGIN_REMEDY


def mcp_share_command(url: str, peer_label: str) -> str:
    """The command the login's OWNER runs to lend it to ``peer_label``.

    ONE spelling for every readiness row that means "share this login": the key
    is the ``mcp:<url>`` form the share verb accepts (``lop network credential
    share <provider|mcp:<url>> --with <device>``, ``cli``'s own usage line), and
    the target is the peer this report is about. The row adds WHICH DEVICE runs
    it — the one holding the login, by name — because the command is refused on
    any other (2026-11-05: the sentence named the command but not the machine,
    and an operator read it as a step to run on the peer).
    """
    return f"lop network credential share mcp:{url} --with {peer_label}"


def _self_label(server: Any) -> str:
    """This device's own name, for a remedy that must be run HERE."""
    identity = getattr(server, "identity", None)
    label = _safe_text(getattr(identity, "name", "") or "", limit=120)
    if label:
        return label
    device_id = _safe_text(getattr(identity, "device_id", "") or "", limit=80)
    return f"this device ({device_id})" if device_id else "this device"


#: The value-free fields of an ``mcp_state`` row a ref may carry to the viewer.
#: A closed list rather than ``dict(row)``: the fact travels over the mesh, and a
#: field added to the evidence document later must be a deliberate decision here.
#: ENFORCED on the published ``refs[].evidence`` (``_server_refs``). The reading's
#: ``network_id`` is deliberately NOT in it (review round 2, R2-m1): the fact is
#: device-wide and answers every viewer in every network, so carrying it would
#: disclose one network's id to peers of another. It stays local, for the member
#: ``--repair`` that must pull through the refusal's own network.
#:
#: ``retry_here`` (review round 3, R3-M1/D7) is the value-free answer the viewer
#: needs INSTEAD of that id: a bool, set only on a refusal reading, saying whether
#: the refusal was recorded in the network this device's pulls act in. The wire
#: (``credential_sync_pull``) carries only the key and the relay resolves ONE
#: placement document, so a refusal recorded anywhere else cannot be retried by
#: the member ``--repair`` (it fails closed with ``other_network``) nor cleared by
#: an owner re-share (the member pulls that through the same document). Without
#: the flag readiness prescribed exactly those dead ends. Absent (an older peer,
#: or an unresolvable placement) it means "unknown" and the old remedy stands.
_REF_EVIDENCE_FIELDS = ("state", "code", "owner_device", "owner_name", "at", "retry_here")
_REF_EVIDENCE_TEXT_FIELDS = ("state", "code", "owner_device", "owner_name")

#: Evidence states that record the OWNER refusing this ref's sync. ``unavailable``
#: joins them only with a code that is a refusal rather than an absence (below).
_REF_REFUSAL_STATES = frozenset({"expired", "revoked", "unauthorized"})

#: ``unavailable`` codes that mean the owner was NOT THERE, not that it said no:
#: an absent owner refused nothing and the copy already on the peer keeps working,
#: so these never enter the refusal arm (nor does ``held``, the offline lend).
_REF_ABSENCE_CODES = frozenset({"owner_offline", "owner_unreachable", ""})


def _evidence_text(evidence: Mapping[str, Any], key: str) -> str:
    """A text field of an evidence row, or ``""`` when it is not a string.

    The row is the peer's file (and, at the viewer, the peer's claim over the
    mesh): a hand-edited ``{"code": ["x"]}`` must not become ``"['x']"`` in a
    sentence or in ``--json`` (review round 1, R1-n2), so a non-string reads as
    absent rather than being stringified.
    """
    value = evidence.get(key)
    return value if isinstance(value, str) else ""


def ref_evidence_refused(evidence: Mapping[str, Any] | None) -> bool:
    """Whether a ref's evidence row records the OWNER refusing its last sync.

    THE ONE PREDICATE for readiness (the red row) and the member ``--repair``
    (which re-pulls exactly those refs, review round 1 R1-M1): if the two
    disagreed, readiness could name a repair that skips the ref it is red for.
    """
    if not isinstance(evidence, Mapping):
        return False
    state = _evidence_text(evidence, "state")
    if state in _REF_REFUSAL_STATES:
        return True
    return state == "unavailable" and _evidence_text(evidence, "code") not in _REF_ABSENCE_CODES


def _evidence_at(evidence: Mapping[str, Any]) -> float:
    """The evidence stamp for ordering; an undated row sorts oldest."""
    from local_operator.network.credentials.types import peer_number

    return peer_number(evidence.get("at"), default=0)


class _RefEvidenceReader:
    """Per-ref sync evidence for ONE ``mcp_servers_fact`` call (or one CLI read).

    Caches the network list (read once, R1-n1), each network's ``mcp_state``
    document (shared with the URL-login path's ``evidence_by_network``) and each
    ref's answer (two servers referencing one secret read it once).
    """

    def __init__(
        self,
        root: Path,
        evidence_by_network: dict[str, dict[str, dict[str, Any]]] | None = None,
    ) -> None:
        self.root = root
        self.by_network = evidence_by_network if evidence_by_network is not None else {}
        self._networks: list[tuple[str, str]] | None = None
        self._pull_network: str | None = None
        self._by_ref: dict[str, dict[str, Any] | None] = {}

    def networks(self) -> list[tuple[str, str]]:
        if self._networks is None:
            try:
                from local_operator.network import store as net_store

                self._networks = [
                    (str(record.network_id), str(record.self_device_id or ""))
                    for record in net_store.list_networks(self.root)
                ]
            except Exception:  # noqa: BLE001 — unreadable records read as no evidence
                self._networks = []
        return self._networks

    def pull_network(self) -> str:
        """The network a member pull acts in, or ``""`` when it cannot be read.

        The SAME call the relay's ``SyncEngine._placement`` and the member
        ``--repair`` make (``PlacementDocument.resolve`` with no network id): the
        lowest-id document with entries. ``self_device`` only stamps
        ``written_by`` on the loaded document, so it cannot change the answer.
        """
        if self._pull_network is None:
            try:
                from local_operator.network.credentials.placement import (
                    PlacementDocument,
                )

                resolved = PlacementDocument.resolve(self.root)
                self._pull_network = (
                    str(getattr(resolved, "network_id", "") or "") if resolved else ""
                )
            except Exception:  # noqa: BLE001 — unknown pull network: no flag, old remedy
                self._pull_network = ""
        return self._pull_network

    def evidence(self, ref_id: str) -> dict[str, Any] | None:
        if ref_id not in self._by_ref:
            self._by_ref[ref_id] = _ref_evidence(self, ref_id)
        return self._by_ref[ref_id]

    def forget(self) -> None:
        """Drop the cached evidence (not the network list) after a write.

        The member repair pulls, which rewrites ``mcp_state``; a second server
        referencing the same secret must then read the new row, not the cached
        refusal, or it would pull the same key twice.
        """
        self.by_network.clear()
        self._by_ref.clear()


def _ref_evidence(reader: _RefEvidenceReader, ref_id: str) -> dict[str, Any] | None:
    """The durable sync outcome THIS device recorded for a shared secret ``ref_id``.

    WHY (2026-12-18): ``set`` answers "does the name resolve in the store here",
    which a refused copy does not change — the readiness row read green while the
    peer's own ``mcp_state`` said the owner had refused the last sync. The same
    per-network document already carries those outcomes for secret keys
    (``secret:<NAME>``, written by the sync engine's pull and copy paths), so the
    ref gets the row the URL login path already gets.

    Value-free by construction: only the placement entry's owner and the evidence
    row's closed fields are read; no store value is touched. Mirrors
    ``_mcp_credential_row``'s ``current_owner_evidence`` guard — evidence counts
    only for a share THIS device holds and does not own, and only when the evidence
    names that same owner (a row left from an earlier owner says nothing about the
    current share). Any read failure is no evidence for that network, which (with
    no other network answering) renders today's presence-only row: never a
    guessed refusal.

    EVERY NETWORK, NOT THE FIRST (review round 1, R1-M2): ``${NAME}`` resolves
    from one device-wide store whatever the network, so a refusal recorded in ANY
    network where this device holds the share describes the value the server
    uses. First-network-wins let a network where this device is not a holder (or
    has no evidence) hide a fresh refusal recorded in another. Selection is
    :func:`_select_ref_reading`. ``network_id`` is attached to say which network
    the reading came from — for LOCAL use only (the repair); ``_server_refs``
    strips it before the fact is published (R2-m1).
    """
    try:
        from local_operator.network.credentials import mcp_state
        from local_operator.network.credentials.placement import placement_entries_for
        from local_operator.network.credentials.types import credential_key_for_secret

        key = credential_key_for_secret(ref_id)
    except Exception:  # noqa: BLE001 — an unbuildable key reads as no evidence
        return None
    readings: list[dict[str, Any]] = []
    for network_id, self_device in reader.networks():
        try:
            placed = placement_entries_for(secret=ref_id, root=reader.root, network_id=network_id)
            if placed is None:
                continue
            _placed_network, entry = placed
            owner = str(getattr(entry, "owner_device", "") or "")
            if not owner or not self_device or owner == self_device:
                # This device owns the share here (or nobody does, or which device
                # this is cannot be read): there is no copy to have been refused,
                # and the store's own presence is the answer.
                continue
            if not entry.is_holder(self_device):
                # NOT A HOLDER here: no copy is due, so an evidence row (left from
                # a grant since withdrawn, say) does not describe a share this
                # device can use in this network.
                continue
            if network_id not in reader.by_network:
                reader.by_network[network_id] = mcp_state.load(network_id, reader.root)
            row = reader.by_network[network_id].get(key)
        except Exception:  # noqa: BLE001 — one unreadable network never hides another
            continue
        if not isinstance(row, Mapping) or _evidence_text(row, "owner_device") != owner:
            continue
        evidence: dict[str, Any] = {
            field: row[field]
            for field in _REF_EVIDENCE_TEXT_FIELDS
            if isinstance(row.get(field), str)
        }
        if _evidence_at(row) > 0:
            evidence["at"] = row["at"]
        if not evidence.get("state"):
            continue
        evidence["network_id"] = network_id
        readings.append(evidence)
    selected = _select_ref_reading(readings)
    if selected is not None and ref_evidence_refused(selected):
        # STRICT, like the repair (R2-M1): retryable only when the refusal sits in
        # the pull network itself. The reading's guards already proved this device
        # holds the key in the reading's network, so equality also means "held
        # where the pull acts". Unknown pull network → no flag (old behaviour).
        pull_network = reader.pull_network()
        if pull_network:
            selected = {**selected, "retry_here": selected["network_id"] == pull_network}
    return selected


def _select_ref_reading(readings: list[dict[str, Any]]) -> dict[str, Any] | None:
    """The one reading that speaks for a ref across every network (review round 2).

    WHY PER OWNER (manager-approved refinement of R1-M2's "refusal wins"): the
    store is device-wide, so the SAME owner accepting the same key later really
    does supersede its own earlier refusal, whichever network either was recorded
    in — otherwise a 30-day-old refusal frozen in one network outranked a sync
    5 s ago in another, and nothing could ever clear it. Two DIFFERENT owners are
    two independent claims on one name, and one of them refusing still means the
    value may be the wrong one, so across owners a refusal still wins.

    The rule, order-independent by construction (no step depends on which
    network was read first):

    * group verdicts (a refusal or ``synced``) strictly by ``owner_device`` — the
      id, never the display name, which is the peer's free text;
    * within one owner the newest DATED verdict wins (undated sorts oldest; an
      exact tie goes to the refusal, the closed direction);
    * across owners any owner whose winner is a refusal makes the ref refused
      (the newest such), else the newest ``synced``;
    * with no verdict at all, the newest other reading (``held``/owner-absent),
      which is carried only for ``--json`` and never displaces a verdict.

    Ties on the stamp break on ``network_id`` so the repair's network choice is
    deterministic too.
    """
    if not readings:
        return None

    def order(row: dict[str, Any]) -> tuple[float, int, str]:
        return (
            _evidence_at(row),
            1 if ref_evidence_refused(row) else 0,
            str(row.get("network_id") or ""),
        )

    verdicts = [
        row
        for row in readings
        if ref_evidence_refused(row) or _evidence_text(row, "state") == "synced"
    ]
    if not verdicts:
        return max(readings, key=order)
    by_owner: dict[str, list[dict[str, Any]]] = {}
    for row in verdicts:
        by_owner.setdefault(_evidence_text(row, "owner_device"), []).append(row)
    winners = [max(rows, key=order) for rows in by_owner.values()]
    refused = [row for row in winners if ref_evidence_refused(row)]
    return max(refused or winners, key=order)


def latest_ref_evidence(
    root: Path, ref_id: str, *, reader: _RefEvidenceReader | None = None
) -> dict[str, Any] | None:
    """The evidence readiness would attach to ``ref_id`` on this device.

    For the member ``--repair``, which must re-pull a present ref readiness
    reports as refused (R1-M1) — the same guards and the same selection, so the
    remedy readiness prints acts on exactly the refs it is red for. A local file
    read; no dial, no value read. Unlike the published fact this keeps the
    reading's ``network_id``: the repair pulls only through that network.
    ``reader`` (from :func:`ref_evidence_reader`) shares one network list and
    one ``mcp_state`` read across a whole repair call (R2-n1).
    """
    return (reader if reader is not None else _RefEvidenceReader(root)).evidence(ref_id)


def ref_evidence_reader(root: Path) -> _RefEvidenceReader:
    """One per-call evidence reader, for a caller that asks about several refs."""
    return _RefEvidenceReader(root)


def _server_refs(
    root: Path,
    raw: Mapping[str, Any],
    presence: dict[str, bool | None] | None = None,
    *,
    ref_evidence: _RefEvidenceReader | None = None,
) -> list[dict[str, Any]]:
    """Every ``${NAME}`` reference a user-scope server declares, with its state.

    All transports: a stdio server's spawn environment is exactly as much a
    credential question as an HTTP header, and the readiness row now answers it
    instead of skipping the row. The parser is ``mcp.secret_refs``' one parser;
    presence comes from ``mcpdefs.reference_present``, the same read the state
    verb publishes. Values never appear — only names, bindings and a boolean.

    A ref shared from another device also carries ``evidence`` — the last sync
    outcome this device recorded for it (see :func:`_ref_evidence`). Additive and
    omitted when there is none, so an older viewer renders the row it always did.
    """
    from types import SimpleNamespace

    from local_operator.mcp.secret_refs import public_secret_refs
    from local_operator.network.mcpdefs import reference_present

    def _text_map(value: Any) -> dict[str, str]:
        return (
            {str(key): str(item) for key, item in value.items()}
            if isinstance(value, Mapping)
            else {}
        )

    parsed = public_secret_refs(
        SimpleNamespace(env=_text_map(raw.get("env")), headers=_text_map(raw.get("headers")))
    )
    cache = presence if presence is not None else {}
    reader = ref_evidence if ref_evidence is not None else _RefEvidenceReader(root)
    rows: list[dict[str, Any]] = []
    for ref in parsed:
        ref_id = str(ref.get("id") or "")
        if not ref_id:
            continue
        if ref_id not in cache:
            cache[ref_id] = reference_present(root, ref_id)
        row: dict[str, Any] = {
            "id": ref_id,
            "bindings": [dict(binding) for binding in ref.get("bindings") or []],
            "set": cache[ref_id],
        }
        evidence = reader.evidence(ref_id)
        if evidence:
            # The CLOSED list, not ``dict(evidence)``: the internal reading also
            # carries ``network_id``, which must not travel (R2-m1).
            row["evidence"] = {
                field: evidence[field] for field in _REF_EVIDENCE_FIELDS if field in evidence
            }
        rows.append(row)
    return rows


def mcp_servers_fact(root: Path, *, read_only: bool = False) -> dict[str, Any]:
    """The USER-SCOPE MCP servers, their login rows and their credential shapes.

    Reads the file the WRITERS target (``<root>/mcp.json``), not the merged
    discovery list: a project-scope server is cwd-dependent and says nothing
    about what an offload — whose cwd the sender picks — will see (design §8.6).
    A missing or unreadable file reads as "no servers"; the sentence for that
    state already says "missing or empty".

    Each row carries the references it declares (``refs``: id, bindings and
    whether THIS root's store resolves it — all transports, because a stdio
    spawn environment is a credential question too) and the literal bindings
    still waiting for adoption (``literal_keys``). Names only; no value is read.
    """
    path = root / "mcp.json"
    withheld: list[str] = []
    servers: list[dict[str, Any]] = []
    document: Any = None
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        document = None
    except (OSError, UnicodeDecodeError, ValueError):
        document = None
    entries = document.get("mcpServers") if isinstance(document, dict) else None
    if not isinstance(entries, Mapping):
        entries = {}
    literal_keys: list[dict[str, Any]] = []
    try:
        from local_operator.mcp.credential_sources import literal_credential_keys

        literal_keys = literal_credential_keys(root)
    except Exception:  # noqa: BLE001 — an unreadable file already reads as no servers
        literal_keys = []
    presence: dict[str, bool | None] = {}
    # One evidence read per network, not per server. These are the same durable,
    # value-free broker outcomes ``server_states`` already renders: readiness must
    # not replace an observed owner refusal with a guess from a local row.
    evidence_by_network: dict[str, dict[str, dict[str, Any]]] = {}
    # Per-ref evidence, shared across servers like ``presence``: two servers that
    # reference the same secret read its placement and evidence once, and the
    # network list is read once per fact, not once per server (R1-n1).
    ref_evidence = _RefEvidenceReader(root, evidence_by_network)
    store = None
    store_unreadable = False
    try:
        store = _open_store(root) if not read_only else _open_store(root, read_only=True)
        store_unreadable = read_only and _read_only_store_unavailable(store)
    except Exception:  # noqa: BLE001 — an unopenable store is "could not be read"
        store_unreadable = True
    try:
        for name, raw in sorted(entries.items(), key=lambda pair: str(pair[0])):
            if not isinstance(raw, Mapping):
                continue
            transport = _transport_of(raw)
            url = _safe_text(raw.get("url"), limit=300)
            shape = _credential_shape(str(name)) or _credential_shape(raw.get("url"))
            if shape:
                # THE DEFINITIONS RULE: a row whose text looks like a credential
                # is withheld and NAMED rather than sent. The name goes in the
                # withheld list (or the shape label when even the name is the
                # credential-shaped thing); the value never travels.
                held_name = str(name)
                withheld.append(
                    held_name
                    if not _credential_shape(held_name)
                    else f"a value shaped like {shape}"
                )
                continue
            has_row: bool | None = None
            has_placement = False
            diagnostics: dict[str, Any] | None = None
            auth_evidence: dict[str, Any] | None = None
            if transport in ("http", "sse") and url:
                from local_operator.mcp.auth import mcp_grant_diagnostics

                # One row observation supplies both presence and advisory facts;
                # neither a registration row nor unreadability proves a login.
                diagnostics = mcp_grant_diagnostics(url, store, unreadable=store_unreadable)
                has_row = diagnostics["has_row"]
                # THIS device's own placement document: does an entry for the
                # server exist HERE? It is what tells the viewer whether a share
                # on the owner's books has REACHED this device — the pull is paid
                # on an explicit act (``lop network credentials``), never on the
                # provider path, so a peer that has not pulled cannot borrow and
                # must not be reported as ready to.
                from local_operator.network.credentials import mcp_state
                from local_operator.network.credentials.placement import (
                    placement_entries_for,
                )

                placed = placement_entries_for(mcp_url=url, root=root)
                has_placement = placed is not None
                if placed is not None:
                    network_id, _entry = placed
                    if network_id not in evidence_by_network:
                        evidence_by_network[network_id] = mcp_state.load(network_id, root)
                    auth_evidence = evidence_by_network[network_id].get(f"mcp:{url}")
            servers.append(
                {
                    "name": _safe_text(name, limit=120),
                    "url": url,
                    "transport": transport,
                    # The config declared an auth block of its own: a hint for the
                    # credential verdict's copy, never a claim about the server.
                    "auth_declared": bool(raw.get("oauth") or raw.get("auth")),
                    "has_row": has_row,
                    "has_placement": has_placement,
                    "refs": _server_refs(
                        root,
                        raw,
                        presence,
                        ref_evidence=ref_evidence,
                    ),
                    "literal_keys": [
                        dict(row) for row in literal_keys if str(row.get("server")) == str(name)
                    ],
                    **({"auth_diagnostics": diagnostics} if diagnostics is not None else {}),
                    **({"auth_evidence": auth_evidence} if auth_evidence else {}),
                }
            )
    finally:
        if store is not None:
            try:
                store.close()
            except Exception:  # noqa: BLE001 — a close failure must not fail the report
                pass
    return {"servers": servers, "withheld": withheld, "config_path": str(path)}


def shareable_lines(rows: Iterable[Mapping[str, Any]]) -> list[str]:
    """The ``shareable here`` block — one spelling for the CLI and the agent digest.

    Rendered from ``lop network credentials``'s own ``--json`` rows (the
    device-level ledger, design §2), so the two surfaces cannot drift the way the
    readiness rows once did: ``login held`` names the share command, ``no login here
    yet`` reuses :func:`mcp_login_remedy` verbatim, and an unreadable store says so
    rather than reading as "no login" (the three-valued rule the MCP credential rows
    already follow). An already-shared server nests its holders the way the network
    blocks do. Empty input renders NOTHING — the block is additive, and a device that
    declares no HTTP/SSE servers has no ledger to print.

    TWO ROW KINDS share the block: an MCP-server row (``server``/``transport``/
    ``login_here``, the original shape) and a PROVIDER-LOGIN row (``provider``/
    ``kind``/``identity_label``; Radient org projection, 2026-09-29). The provider
    row exists only when this device HOLDS the login — there is no server list to
    say "no login here yet" about — so it renders the held sentence, and, when the
    classifier read one, the identity the operator signed in as. The Radient row
    adds one caution line naming its person scope (design review round 1, D1).
    """
    materialized = [row for row in rows if isinstance(row, Mapping)]
    if not materialized:
        return []
    lines = ["shareable here:"]
    for row in materialized:
        if "provider" in row:
            # ``label`` when the row carries one (the github row names its serving
            # arm there; ``kind`` stays the stable machine field).
            lines.append(
                f"  {row.get('provider')}  {row.get('label') or row.get('kind')}  "
                f"login held — share: {row.get('remedy') or ''}"
            )
            # Why it would not be lent, or when its token expires (``lend_lines``),
            # at the place a share is decided.
            lines.extend(f"      {note}" for note in row.get("lend_notes") or [])
            # ONE CAUTION LINE, RADIENT ONLY (design review round 1, D1): the org
            # login is the family's person-scoped account — it can publish and
            # delete teams and agents — and its row was otherwise word-for-word the
            # openai row, so the caution lived only in the GUIDE. Other provider
            # logins are lent under the same one-device rule; only this one reads
            # as an org-scoped grant without the cue.
            if row.get("provider") == "radient":
                lines.append("      organization account — share only to your own devices")
            label = str(row.get("identity_label") or "")
            if label:
                lines.append(f"      signed in as {label}")
        else:
            login = row.get("login_here")
            if login is True:
                summary = f"login held — share: {row.get('remedy') or ''}"
            elif row.get("login_dead"):
                summary = f"login no longer valid — {row.get('remedy') or ''}"
            elif login is False:
                summary = f"no login here yet — {row.get('remedy') or ''}"
            else:
                summary = "login state not known — this device's credential store could not be read"
            lines.append(f"  {row.get('server')}  {row.get('transport')}  {summary}")
        for holder in row.get("shared_with") or []:
            if not isinstance(holder, Mapping):
                continue
            lines.append(
                f"      shared with {holder.get('name') or holder.get('device')} "
                f"({holder.get('scope')})"
            )
    return lines


def default_model_fact(root: Path) -> dict[str, Any]:
    """The configured default model pair, resolved through the product's own resolver.

    ``bootstrap.resolve_hosting_model`` is the exact resolver
    ``resolve_model_configuration`` delegates the pair to (bootstrap.py:141);
    the latter additionally BUILDS a ``ModelConfiguration`` — provider client
    metadata and a best-effort static key read out of the credential store —
    that this fact never reads, and building it on a report path would drag
    the credential store into a question that is only about the pair. Same
    resolution, none of the surface.

    ``config.yml`` is checked for existence BEFORE ``ConfigManager`` is
    constructed: that constructor creates the config root on a device that has
    none, and a report must not be the reason a directory exists.

    It is then parsed by the strict reader BEFORE construction too (PR #3869 QA
    round 2, Q-2): ``ConfigManager`` never raises on a malformed file — it
    renames it to ``config.yml.bad.<stamp>`` and loads defaults. This fact is
    the first thing :func:`collect_peer_facts` reads, i.e. it runs on a PEER's
    ``net_readiness`` probe, so without the guard a viewer's read-only question
    moved this node's config aside — and every later reader (the subagent-tier
    sync included) then saw defaults and installed over them.
    """
    config_file = root / "config.yml"
    if not config_file.exists():
        return {"hosting": "", "model_name": "", "resolved": False, "reason": "no config.yml"}
    from local_operator import settings_io

    try:
        settings_io.require_readable_config_path(config_file)
    except settings_io.ConfigUnreadableError:
        # The same sentence the constructor-side failure below gives: to the
        # viewer it is one problem, "this node's config cannot be read".
        return {
            "hosting": "",
            "model_name": "",
            "resolved": False,
            "reason": "its config could not be read (ConfigUnreadableError)",
        }
    try:
        from local_operator.bootstrap import resolve_hosting_model
        from local_operator.config import ConfigManager

        hosting, model_name = resolve_hosting_model(ConfigManager(root), None, None, None)
    except ValueError as exc:
        # The product's own not-configured messages (hosting unset, no default for
        # the provider): a config that PARSES and names no usable pair.
        return {
            "hosting": "",
            "model_name": "",
            "resolved": False,
            "reason": _safe_text(str(exc), limit=200),
        }
    except Exception as exc:  # noqa: BLE001 — a config that cannot be read is a fact
        # A DIFFERENT sentence, because it is a different problem: a corrupt or
        # partial file is not "no default configured", and a row that said so
        # would send someone to set a model that is already set.
        return {
            "hosting": "",
            "model_name": "",
            "resolved": False,
            "reason": _safe_text(f"its config could not be read ({exc.__class__.__name__})"),
        }
    return {
        "hosting": _safe_text(hosting, limit=120),
        "model_name": _safe_text(model_name, limit=200),
        "resolved": True,
        "reason": "",
        "credential_required": _default_needs_credential(hosting),
    }


def _default_needs_credential(hosting: str) -> bool:
    """Whether a create on this device would demand a credential for ``hosting``.

    THE CREATE PREFLIGHT'S OWN EXEMPTION, answered on the device that runs it:
    ``relay._model_credential_refusal`` never refuses a keyless provider (a local
    server, ``allows_missing_api_key``) or the mock wire, so a readiness row that
    demanded a login for one predicted a refusal the create never makes. Read
    from THIS device's registry, not the viewer's: the two builds may differ, and
    the create runs here. An unknown id still needs a credential (fail toward the
    row that names the gap, never toward a silent pass).
    """
    from local_operator.providers.registry import get_provider_definition

    definition = get_provider_definition(hosting)
    return not (
        definition is not None and (definition.allows_missing_api_key or definition.wire == "mock")
    )


def has_local_provider_credential(
    root: Path, provider: str, *, read_only: bool = False
) -> bool | None:
    """Whether this device holds a credential row for ``provider``.

    Three-valued like ``has_stored_row``: ``None`` is "the store could not be
    read", which must never read as "no login here" (that answer sends the
    operator to a login they may already have). An absent store file is a
    definite ``False`` — see :func:`_open_store`.
    """
    if not provider:
        return False
    try:
        store = _open_store(root) if not read_only else _open_store(root, read_only=True)
    except Exception:  # noqa: BLE001 — an unopenable store is "could not be read"
        return None
    if store is None:
        return False
    try:
        if read_only and _read_only_store_unavailable(store):
            return None
        return bool(list(store.list_credentials(provider)))
    except Exception:  # noqa: BLE001
        return None
    finally:
        try:
            store.close()
        except Exception:  # noqa: BLE001
            pass


def placement_fact(
    *, provider: str = "", mcp_url: str = "", secret: str = "", root: Path, network_id: str = ""
) -> dict[str, Any]:
    """The placement entry for a key (owner + holders) and this device's observation.

    ``{}`` when there is no entry — absence is a refusal (nobody may borrow)
    and the viewer reads it as such, never as "unknown". The observation rides
    the same lookup: it is the borrower-side memory of the last borrow attempt,
    which is what lets the verdict say ``owner_offline`` with a last-seen stamp
    instead of guessing from reachability. ``secret`` is the class-2 key
    (``secret:<NAME>``) the stdio readiness row consults.
    """
    from local_operator.network.credentials import placement as placement_mod
    from local_operator.network.credentials.state import PlacementState

    found = placement_mod.placement_entries_for(
        provider=provider, mcp_url=mcp_url, secret=secret, root=root, network_id=network_id
    )
    if found is None:
        return {}
    network_id, entry = found
    # ``PlacementState`` lives in its own module (the state file is the client's
    # durable memory); reached through ``credentials.placement`` it resolves at
    # runtime but not for the type checker, which is why every other caller
    # imports it from ``credentials.state`` directly (cli.py's credentials arm
    # is the precedent).
    observation = PlacementState.load(network_id, root=root).observation(entry.key)
    return {
        "owner_device": entry.owner_device,
        # A name another device chose: through the shape guard like every other
        # carried string (round 1, MINOR-2).
        "owner_device_name": _safe_text(entry.owner_device_name, limit=120),
        "holders": [{"device": holder.device, "scope": holder.scope} for holder in entry.holders],
        "observation": _bounded_observation(observation),
    }


def _bounded_observation(row: Mapping[str, Any] | None) -> dict[str, Any]:
    """The observation fields a verdict reads, and nothing else.

    The stored row also carries ``key`` (the credential's NAME) and
    ``last_grant_id``; neither is needed to word the sentence, and "names
    only" is cheaper to keep true by construction than to audit later.
    """
    if not isinstance(row, Mapping):
        return {}
    return {
        "status": _bounded(row.get("status") or "", 40),
        "reason": _safe_text(row.get("reason") or "", limit=200),
        "owner_device": _bounded(row.get("owner_device") or "", 80),
        "observed_at": row.get("observed_at"),
        "retry_after_ms": row.get("retry_after_ms"),
        "last_grant_at": row.get("last_grant_at"),
    }


def selected_model_fact(root: Path, selector: str, *, session_id: str = "") -> dict[str, Any]:
    """The requested session selector, never silently replaced by a peer default.

    Readiness is read-only: eligible permission remains unverified until native
    runtime resolution succeeds. This uses the same keyless reading as the UI.
    """
    from local_operator.providers.model_access import serving_model_access_here

    claim = serving_model_access_here(selector, config_dir=root)
    return {
        "selector": selector,
        "session_id": session_id,
        "provider": claim.provider if claim is not None else "",
        "state": claim.effective_state if claim is not None else "absent",
        "usable": claim is not None and claim.state == "ok",
        **(
            {
                name: getattr(claim, name)
                for name in (
                    "owner_device",
                    "owner_label",
                    "observed_at",
                    "last_grant_at",
                    "last_grant_expires_at",
                )
            }
            if claim is not None
            else {}
        ),
    }


def selected_model_row(
    member: Any,
    fact: Mapping[str, Any],
    *,
    selector: str,
    session_id: str,
    peer_label: str,
    source: str = SOURCE_PEER,
    observer_is_admin: bool = False,
) -> dict[str, Any]:
    """Selected access in the established readiness sentence/remedy register.

    Facts are keyless observations, never authorization to use a cached bearer.
    The offline CLI uses this SAME builder, but with unknown peer facts rather
    than inventing an answer from the viewer's local credential store.
    """
    provider = _bounded(fact.get("provider") or selector.partition("/")[0], 80)
    owner = _bounded(fact.get("owner_label") or fact.get("owner_device") or "its owner", 120)
    state = str(fact.get("state") or "pending")
    readings = {
        "local": (f"{peer_label} serves selected {provider} from its own login", ()),
        "effective_borrow": (
            f"{peer_label} resolved native {provider} access from {owner}; the "
            f"next request verifies the owner again",
            (f"continue on {peer_label}; the owner is resolved automatically on the next request",),
        ),
        "eligible_borrow_unverified": (
            f"{peer_label} may borrow {provider} from {owner}, but native "
            f"access has not been verified",
            (
                f"send the next request on {peer_label} to verify {owner} "
                f"automatically, then re-check",
            ),
        ),
        "expired": (
            f"{peer_label}'s last {provider} grant from {owner} expired; "
            f"borrowing permission is still present",
            (
                f"send the next request on {peer_label}; it resolves fresh native "
                f"access from {owner} automatically",
            ),
        ),
        "pending": (
            f"selected {provider} access on {peer_label} has not converged or been verified",
            (
                f"re-check when {peer_label}'s relay is reachable; the next "
                f"request verifies access automatically",
            ),
        ),
        "owner_unavailable": (
            f"{peer_label} cannot verify selected {provider} access because {owner} is unavailable",
            (
                f"re-check after {owner} and {peer_label}'s relay are reachable, "
                f"or choose another model",
            ),
        ),
        "withdrawn": (
            f"{peer_label}'s access to borrow selected {provider} from {owner} was withdrawn",
            (
                f"use another model or sign in to {provider} on {peer_label}; "
                f"withdrawn permission is not regranted automatically",
            ),
        ),
        "device_bound": (
            f"selected {provider} requires a sign-in on {peer_label}; its "
            f"device-bound login cannot be borrowed",
            (f"sign in to {provider} on {peer_label}, or choose another model",),
        ),
        "absent": (
            f"{peer_label} has no effective access to selected {provider}",
            (f"sign in to {provider} on {peer_label}, or choose another model",),
        ),
    }
    # A HELD GRANT is access the owner lent BEFORE it became unreachable, served
    # from the borrower's memory until the offline hold ends (up to 24 hours since
    # 2026-11-13). Reading it as a fresh resolve ("the next request verifies the
    # owner again") was wrong for that whole window (design review m1), so it says
    # what it is and when it stops. The end is the receipt's
    # ``last_grant_expires_at`` (the hold end, ``effective.note_resolution``),
    # rendered in UTC because the reader may sit in another time zone.
    held_until = fact.get("last_grant_expires_at")
    until = (
        time.strftime(" until %H:%M UTC", time.gmtime(held_until))
        if isinstance(held_until, (int, float)) and not isinstance(held_until, bool)
        else ""
    )
    readings["held_offline"] = (
        f"{peer_label} is using {provider} access {owner} lent before it went "
        f"offline{until}; nothing is refreshed until {owner} is back",
        (
            f"continue on {peer_label}; reconnect {owner} before then, or sign in to "
            f"{provider} on {peer_label} to stop depending on it",
        ),
    )
    # THE OWNER WAITING ON A RENEWING NODE (mesh-credential-renewal §B.3 R4, §D D2):
    # the login is the peer's own and is lent for renewal; the node holding it did
    # not answer the claim, so the peer will not renew it until that node hands it
    # back. The receipt's ``owner_label`` is the NODE here.
    readings["awaiting_handback"] = (
        f"{peer_label} is waiting for {owner} to hand back its {provider} login; "
        f"it comes back as soon as {owner} reconnects",
        (f"reconnect {owner}, or sign in to {provider} again on {peer_label}",),
    )
    if state not in readings:
        state = "pending"
    detail, remedies = readings[state]
    if state == "expired" and observer_is_admin and getattr(member, "role", "") == "admin":
        import shlex

        # The command runs as the BORROWER, not the observer: observing admin
        # authority cannot make a drive/read borrower eligible to force refresh.
        # Require its known member role as well; missing role fails closed. The
        # owner's independent ADMIN/holder checks remain the final authority.
        # Quote peer facts so a provider name cannot become shell syntax.
        remedies = (
            *remedies,
            f"{peer_label}: `lop network credential refresh {shlex.quote(provider)} --json`",
        )
    row = _capability_row(
        device_id=member.device_id,
        device_name=peer_label,
        capability=CAPABILITY_SELECTED_MODEL_CREDENTIAL,
        ok=fact.get("usable") is True and state in {"local", "effective_borrow", "held_offline"},
        code=state,
        detail=detail,
        remedies=remedies,
        source=source,
    )
    row.update(selector=selector, session_id=session_id)
    # Explicit allowlist: never forward native account payloads or bearer data.
    row.update(
        {name: _bounded(fact.get(name) or "", 120) for name in ("owner_device", "owner_label")}
    )
    for name in ("observed_at", "last_grant_at", "last_grant_expires_at"):
        value = fact.get(name)
        row[name] = (
            value if isinstance(value, (int, float)) and not isinstance(value, bool) else None
        )
    return row


def _openai_catalogue_fact(root: Path) -> str | None:
    """``shared_catalogue.catalogue_authority`` read through THIS report's no-write store.

    Only the native-login rung's reader is swapped; every other rung is the
    gate's. An ABSENT ``auth.db`` reads unknown here, not "no login", because
    that is what the gate does (``native_oauth_inventory`` answers ``None`` and
    ``_share`` then refuses nothing): the row predicts the gate, not a better one.
    """
    from local_operator.providers.shared_catalogue import catalogue_authority

    def native_local() -> bool | None:
        try:
            store = _open_store(root, read_only=True)
        except Exception:  # noqa: BLE001 — an unopenable store is "could not be read"
            return None
        if store is None:
            return None
        try:
            if _read_only_store_unavailable(store):
                return None
            return any(
                not (row.data or {}).get("mesh_origin") for row in store.list_credentials("openai")
            )
        except Exception:  # noqa: BLE001
            return None
        finally:
            try:
                store.close()
            except Exception:  # noqa: BLE001
                pass

    return catalogue_authority(root, native_local=native_local)


def collect_peer_facts(
    root: Path,
    *,
    home: Path | None = None,
    selector: str = "",
    session_id: str = "",
    repository: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Everything the viewer needs from THIS device, as facts. Names only."""
    model = default_model_fact(root)
    provider = str(model.get("hosting") or "")
    return {
        "schema": READINESS_SCHEMA,
        "default_model": {
            "hosting": model["hosting"],
            "model_name": model["model_name"],
            "resolved": model["resolved"],
            "reason": model["reason"],
            # Absent on an unresolved default and on every older peer; the row
            # reads its absence as "legacy sentences", never as a pass.
            **(
                {"credential_required": model["credential_required"]}
                if "credential_required" in model
                else {}
            ),
        },
        "selected_model_access": (
            selected_model_fact(root, selector, session_id=session_id) if selector else None
        ),
        "provider": provider,
        # The provider is the ``provider`` key above; the fact is three-valued
        # (True / False / None = the store could not be read).
        "has_local": has_local_provider_credential(root, provider, read_only=True),
        "credential_placement": placement_fact(provider=provider, root=root),
        # ADDITIVE ON THE WIRE: which rung answers openai's model catalogue here
        # (``local``/``none``/``borrows``; None = unreadable), from the GATE's own
        # first rungs (``shared_catalogue.catalogue_authority``). The viewer's
        # ``model_switch`` row needs it because a local openai login or key on
        # this device skips the share entirely, whatever the default provider is
        # (review round 1, MINOR-1 / QA Q1). An older peer omits it: no row.
        "openai_catalogue": _openai_catalogue_fact(root),
        "mcp": mcp_servers_fact(root, read_only=True),
        "git": git_identity_fact(home),
        "repository": repository_fact(home, repository=repository),
        "tooling": tooling_fact(home),
        # ADDITIVE ON THE WIRE (2026-11-06): a viewer built before this key ignores
        # it, and this build reads its ABSENCE as "which GitHub credential that peer
        # would push with is not knowable" — never as "it has none".
        "github": github_fact(root, home),
        "operator": operator_fact(),
        "memory": memory_fact(),
        # ADDITIVE ON THE WIRE: what this device's relay unit says OOMPolicy is.
        # A viewer built before this key ignores it; this build reads its ABSENCE
        # (an older peer) as no claim, never as a gap.
        "relay_unit": relay_unit_fact(),
        # ADDITIVE ON THE WIRE: a viewer built before this key ignores it, and a
        # viewer reading a peer built before it renders ``unknown`` — never ok.
        "serve_daemons": serve_daemons_fact(root),
        # ADDITIVE ON THE WIRE (2026-11-11): names, tree hashes and mirror origin of
        # this device's user skills — never content. Absent from older peers.
        "skills": skills_fact(root),
        # ADDITIVE ON THE WIRE: an older viewer ignores it, and an older peer's
        # answer lacks it, which this build reads as "nothing to report" (no row).
        "custom_instructions": custom_instructions_fact(root),
        # ADDITIVE ON THE WIRE: the fallback chain this device's default would
        # actually walk, and whose it is (mirrored from the operator's device or
        # this device's own). An older viewer ignores it; an older peer omits it
        # and the model-credential row then reads byte-for-byte as before.
        "failover": _failover_fact(root, model),
        # ADDITIVE ON THE WIRE (2026-11-13): an older viewer ignores it; this
        # build reads its ABSENCE (an older peer) as ``peer_too_old`` on the
        # browser row, never as "no browser".
        "browser": browser_fact(),
        # Same additive contract as ``custom_instructions``.
        "subagent_tiers": subagent_tiers_fact(root),
        # ADDITIVE ON THE WIRE: which role-pinned tiers this device cannot
        # resolve. An older viewer ignores it; an older peer omits it and no
        # ``subagent_tier_pins`` row is drawn (absence is never "all resolve").
        "subagent_tier_pins": subagent_tier_pins_fact(root),
    }


def skills_fact(root: Path) -> dict[str, Any] | None:
    """This device's user skills as the skill sync sees them; ``None`` if unreadable."""
    try:
        from local_operator.network import skillsync

        return {"skills": skillsync.skill_state(root)["skills"]}
    except Exception:  # noqa: BLE001 — a fact is not a gate; the row reads None as unknown
        return None


def skills_row(
    member: Any,
    facts: Mapping[str, Any],
    *,
    peer_label: str,
    local: Sequence[Any],
    own_device_id: str,
) -> dict[str, Any]:
    """(k) Does the peer hold this device's own skills, current? Informational.

    ``local`` is this device's ``skillsync.authored_skills`` (the only skills it
    sends); ``facts["skills"]`` is the peer's own ``skill_state``. Every skill
    that will not travel is NAMED with its reason, so an oversize skill is never
    a silent absence on the far side.
    """
    fact = facts.get("skills")
    held_in = fact.get("skills") if isinstance(fact, Mapping) else None
    if not isinstance(held_in, Mapping):
        return _capability_row(
            device_id=member.device_id,
            device_name=peer_label,
            capability=CAPABILITY_SKILLS,
            ok=False,
            code=CODE_UNKNOWN,
            detail="the peer's answer did not carry its skills (it may predate skill sync)",
            # The remedy push/tick/state already give for an old peer, so this
            # row is not the one surface that leaves the operator guessing
            # (QA round 1, Q-4).
            remedies=[f"run `lop-update` on {peer_label}, then re-check"],
            source=SOURCE_UNKNOWN,
        )
    current: list[str] = []
    kept: list[str] = []
    shadowed: list[str] = []
    missing: list[str] = []
    untravelled: list[str] = []
    for skill in local:
        name = str(getattr(skill, "name", "") or "")
        if getattr(skill, "status", "") != "ready":
            untravelled.append(f"{name} ({getattr(skill, 'reason', '') or 'cannot travel'})")
            continue
        held = held_in.get(name)
        held = held if isinstance(held, Mapping) else None
        if held is not None and str(held.get("tree_hash") or "") == getattr(skill, "tree_hash", ""):
            current.append(name)
        elif held is not None and held.get("mirror_wins"):
            # The peer owns this name elsewhere, yet this device's EARLIER copy
            # still sits in its skills/<name> and wins there; "kept as its own"
            # would be false (QA round 3, Q-8). Counted as kept for the sums.
            shadowed.append(name)
        elif held is not None and (
            not held.get("origin") or held.get("origin") != own_device_id or held.get("edited")
        ):
            kept.append(name)
        else:
            missing.append(name)
    sendable = len(current) + len(kept) + len(shadowed) + len(missing)
    parts = [f"{peer_label} holds {len(current)} of this device's {sendable} sendable skills"]
    if kept:
        parts.append(f"kept as its own: {_name_list(kept)}")
    if shadowed:
        parts.append(
            f"has its own {_name_list(shadowed)}, but an earlier synced copy still wins "
            f"there; delete skills/<name> on {peer_label} to use its own"
        )
    if missing:
        parts.append(f"not synced yet: {_name_list(missing)}")
    if untravelled:
        parts.append(f"will not travel: {'; '.join(untravelled)}")
    return _capability_row(
        device_id=member.device_id,
        device_name=peer_label,
        capability=CAPABILITY_SKILLS,
        ok=not missing,
        code="" if not missing else CODE_SKILLS_NOT_SYNCED,
        detail="; ".join(parts),
        remedies=(
            [
                "the mesh syncs skills about once a minute; to do it now, run "
                f"`lop network skills push --peer {peer_label}`"
            ]
            if missing
            else []
        ),
        source=SOURCE_PEER,
        observed={
            "current": current,
            "kept": kept,
            "shadowed": shadowed,
            "missing": missing,
            "untravelled": [
                str(getattr(s, "name", "")) for s in local if getattr(s, "status", "") != "ready"
            ],
        },
    )


#: Wire bounds on the tier-pins fact: the peer answers from its own registry, but
#: the viewer renders whatever arrives, so neither side trusts an unbounded list.
MAX_TIER_PIN_ROLES = 32
MAX_TIER_PIN_NAME_CHARS = 64


class _ScannedRegistry:
    """An ``AgentRegistry`` frozen at the scan it was built with, for one probe.

    Forwards every read, but has no ``refresh_now`` (``_routing_profile`` skips
    the per-launch refresh when the attribute is absent) and answers
    ``require_complete_metadata`` from one check made here, so resolving N roles
    costs one tree scan, not N. Valid only because the probe is a single
    point-in-time answer: a launch must keep the real, refreshing registry.
    """

    def __init__(self, registry: Any) -> None:
        self._registry = registry
        self._incomplete: Exception | None = None
        try:
            registry.require_complete_metadata()
        except Exception as exc:  # noqa: BLE001 — re-raised per role, as a launch would
            self._incomplete = exc

    def require_complete_metadata(self) -> None:
        if self._incomplete is not None:
            raise self._incomplete

    def __getattr__(self, name: str) -> Any:
        if name == "refresh_now":
            raise AttributeError(name)
        return getattr(self._registry, name)


def _role_suggestion_still_possible(root: Path, selector: str) -> bool:
    """Check what can be ruled out without a shared catalogue refresh or login.

    When access or spec construction cannot be proved on a read-only probe,
    report the unresolved tier as a *fallback* — not a certain launch refusal.
    """
    from local_operator.model.configure import (
        ModelSelectionRefused,
        require_offered_model,
    )
    from local_operator.providers.registry import (
        credential_provider_id,
        get_provider_definition,
        resolve_env_key,
    )

    provider, _, model_id = selector.partition("/")
    try:
        require_offered_model(provider, model_id, root=root)
    except ModelSelectionRefused as exc:
        # A cold borrower may learn its OpenAI ids during launch preparation.
        if provider != "openai" or exc.code != "model_unknown":
            return False
    definition = get_provider_definition(provider)
    if definition is None:
        return False
    from local_operator.config import read_config_values
    from local_operator.providers.local import (
        LOCAL_PROVIDER_IDS,
        configured_local_providers,
    )

    if provider in LOCAL_PROVIDER_IDS:
        values = read_config_values(root)
        return values is None or provider in configured_local_providers(values)
    if definition.allows_missing_api_key or resolve_env_key(provider):
        return True
    if (
        has_local_provider_credential(root, credential_provider_id(provider), read_only=True)
        is not False
    ):
        return True
    if provider == "openai":
        # A receipt may expire, or the owner may need to refresh it. Do not
        # borrow or contact that owner from this read-only fact.
        return True
    return False


def subagent_tier_pins_fact(root: Path) -> dict[str, Any] | None:
    """The role-pinned effort tiers this device cannot resolve, by tier.

    ``{"unresolved": [{"tier": "hi", "roles": ["architect", "designer"],
    "missing": True}]}`` — ``missing`` is ``True`` when nothing is configured at
    the tier (the ``subagents: {}`` node) and ``False`` when a value is present
    but unusable. Role and tier NAMES only: the configured selector is never
    sent, so a credential pasted into ``subagents.models`` cannot leave the node
    through this report.

    Resolved through the launch's own resolver (``resolve_member_model`` over
    this root's ``read_effort_tier_targets``), never a second tier parser. If an
    eligible role suggestion could bypass the tier, report it in
    ``fallback_roles`` instead; an offline diagnostic cannot promise it will
    be available for a particular launch. Only a role's OWN pin counts:
    a launch tier or a roster slot is chosen per call, and the inherit sentinel
    names no tier. ``None`` when the registry or config cannot be read — a
    readiness answer never fails on it.
    """
    try:
        from local_operator import settings_io
        from local_operator.agent_profiles import is_role, list_seeds
        from local_operator.agents import AgentRegistry
        from local_operator.harness.subagent import (
            read_effort_tier_targets,
            resolve_member_model,
        )

        # GUARD BEFORE ``read_effort_tier_targets`` CONSTRUCTS A MANAGER (#3869's
        # Q-2 rule, ``definitions._subagent_tiers_on_disk``): ``ConfigManager``
        # renames a malformed config.yml aside and loads defaults, and this runs
        # on a PEER's read-only probe. Unreadable → ``None``: no pins row, and
        # the viewer learns of the broken config from the ``model_credential``
        # row (and, once a push has recorded the refusal, the ``subagent_tiers``
        # row), not from this one. No file → no tiers, without constructing a
        # manager that would write one.
        config_file = root / "config.yml"
        if config_file.exists():
            settings_io.require_readable_config_path(config_file)
            targets = read_effort_tier_targets(root)
        else:
            targets = {}
        # ``initialize``/``migrate`` off: a readiness probe must not create or
        # migrate the peer's role store as a side effect of reading it.
        # ONE SCAN FOR EVERY ROLE (review round 1, M1). ``resolve_member_model``
        # is the launch's resolver, and a launch re-reads the registry per call
        # (``_routing_profile`` → ``refresh_now``; ``require_complete_metadata``
        # rescans an incomplete tree). Here that ran once PER ROLE: 60 rescans of
        # 72 agent.yml files took 7.6-8.8 s, past ``READINESS_OP_TIMEOUT_S``, so
        # the viewer lost EVERY row for the peer, on the link reader thread. An
        # infinite interval keeps the constructor's scan for the whole probe,
        # and ``_ScannedRegistry`` answers the two per-launch refreshes from it.
        registry = _ScannedRegistry(
            AgentRegistry(root, refresh_interval=math.inf, initialize=False, migrate=False)
        )
        # Packaged seeds too: ``resolve_profile`` falls through to them, so a
        # seed's pin is what a launch of that name would honour.
        names = {str(agent.name) for agent in registry.list_agents() if is_role(agent)}
        names |= set(list_seeds())
    except Exception:  # noqa: BLE001 — a readiness answer must not fail on this
        return None
    by_tier: dict[str, dict[str, Any]] = {}
    for name in sorted(names, key=str.casefold):
        try:
            resolution = resolve_member_model(name, agent_registry=registry, tier_targets=targets)
        except Exception:  # noqa: BLE001 — one unreadable role is not all of them
            continue
        if (
            resolution.tier_source != "row"
            or resolution.role_pins_inherit
            or not resolution.unavailable
            or not resolution.tier
        ):
            continue
        entry = by_tier.setdefault(
            str(resolution.tier),
            {"tier": str(resolution.tier), "roles": [], "missing": True},
        )
        # Keep role names only on the wire. An unresolved fallback tier
        # still matters (e.g. a replica cannot take a local suggestion), but
        # an ordinary launch may not need it at all.
        group = "roles"
        if resolution.suggestion:
            try:
                possible = _role_suggestion_still_possible(root, resolution.suggestion)
            except Exception:  # noqa: BLE001 — no offline proof of ineligibility
                possible = True
            if possible:
                group = "fallback_roles"
        role_names = entry.setdefault(group, [])
        if len(role_names) < MAX_TIER_PIN_ROLES:
            role_names.append(name[:MAX_TIER_PIN_NAME_CHARS])
        entry["missing"] = entry["missing"] and bool(resolution.unavailable_quiet)
    return {"unresolved": [by_tier[tier] for tier in sorted(by_tier)]}


def subagent_tier_pins_row(
    member: Any, facts: Mapping[str, Any], *, peer_label: str
) -> dict[str, Any] | None:
    """(p) Can this peer launch every role whose profile pins an effort tier?

    ``None`` (no row) when the peer did not answer the fact (older build, or an
    unreadable registry) or every pinned tier resolves — the healthy case adds no
    prose to every peer's report, as with ``custom_instructions``. Otherwise a
    non-gating ``warn`` row naming each tier, the roles pinned to it, and the
    remedy the launch refusal itself prints (``missing_tier_remedy``).
    """
    fact = facts.get("subagent_tier_pins")
    if not isinstance(fact, Mapping):
        return None
    entries = [
        entry
        for entry in (fact.get("unresolved") or [])
        if isinstance(entry, Mapping)
        and isinstance(entry.get("tier"), str)
        and entry.get("tier")
        and isinstance(entry.get("roles"), list)
        and (
            entry.get("roles")
            or (isinstance(entry.get("fallback_roles"), list) and entry["fallback_roles"])
        )
    ][:MAX_TIER_PIN_ROLES]
    if not entries:
        return None
    from local_operator.harness.subagent import missing_tier_remedy

    # INTERPLAY WITH THE (n) ``subagent_tiers`` ROW (PR #3869). That row says
    # WHOSE tier map the node holds (it kept its own over the operator's); this
    # one says WHICH ROLES cannot launch. Both may be drawn for one node, so they
    # must not contradict: the shared remedy names the mesh push, but #3869's
    # apply never installs over a node's own map (``_apply_subagent_tiers_locked``:
    # authored/edited keep theirs). Advising the push there sends the operator
    # round a loop that changes nothing, so a node holding its own map gets the
    # remedy that works on it instead (the launch refusal there says the same,
    # ``local_missing_tier_remedy``). Keyed on the node's STATUS, not on a
    # recorded conflict: a node that authored its own map refuses the push
    # before any conflict exists. An older peer omits the fact and keeps the push
    # remedy (true for the ``subagents: {}`` node it targets). An UNREADABLE node
    # draws no pins row at all (the fact is ``None`` there); the broken config
    # shows in ``model_credential``, and in the (n) row only once a push has
    # recorded the refusal.
    tiers_fact = facts.get("subagent_tiers")
    tiers_status = str(tiers_fact.get("status") or "") if isinstance(tiers_fact, Mapping) else ""
    keeps_own = tiers_status in ("authored", "edited")
    # ``--peer`` takes a name or a device id (``RelayServer._resolve_peer``); the
    # name reads better, but only a single shell-safe token is printed as one, so
    # the command still runs as printed for a name with spaces or quotes.
    name = str(getattr(member, "name", "") or "")
    push_peer = name if re.fullmatch(r"[A-Za-z0-9._-]+", name) else str(member.device_id)

    def unconfigured_remedy(tier: str) -> str:
        return missing_tier_remedy(
            tier, where=peer_label, push_peer=push_peer, keeps_own_map=keeps_own
        )

    clauses: list[str] = []
    remedies: list[str] = []
    observed: list[dict[str, Any]] = []
    for entry in entries:
        tier = str(entry["tier"])[:MAX_TIER_PIN_NAME_CHARS]
        roles = [
            str(role)[:MAX_TIER_PIN_NAME_CHARS] for role in entry["roles"][:MAX_TIER_PIN_ROLES]
        ]
        missing = entry.get("missing") is not False
        state = "is not configured" if missing else "is configured but unusable"
        fallback_roles = entry.get("fallback_roles")
        fallback = (
            [str(role)[:MAX_TIER_PIN_NAME_CHARS] for role in fallback_roles[:MAX_TIER_PIN_ROLES]]
            if isinstance(fallback_roles, list)
            else []
        )
        if roles:
            clauses.append(f"tier '{tier}' {state} (pinned by {', '.join(roles)})")
        if fallback:
            clauses.append(f"fallback tier '{tier}' {state} (for {', '.join(fallback)})")
        remedies.append(
            unconfigured_remedy(tier)
            if missing
            else f"Correct subagents.models.{tier} on {peer_label} to a provider/model id"
        )
        observation = {"tier": tier, "roles": roles, "missing": missing}
        if fallback:
            observation["fallback_roles"] = fallback
        observed.append(observation)
    detail = (
        f"{peer_label} cannot launch subagents whose role pins an effort tier it "
        f"cannot resolve: {'; '.join(clauses)}. Sessions there still run, but "
        "those roles refuse to launch."
    )
    if any("fallback_roles" in entry for entry in observed):
        # i18n: ignore existing English-only mesh diagnostics; identifiers are wire facts
        detail = (
            f"{peer_label} has unresolved subagent tiers: {'; '.join(clauses)}. "
            "A role with a suggestion can launch if its suggestion is eligible; otherwise "
            "it needs its fallback tier. Roles without a suggestion need their pinned tier."
        )
    return _capability_row(
        device_id=member.device_id,
        device_name=peer_label,
        capability=CAPABILITY_SUBAGENT_TIER_PINS,
        ok=False,
        code=CODE_TIER_UNAVAILABLE,
        detail=detail,
        remedies=remedies,
        source=SOURCE_PEER,
        observed={"unresolved": observed},
    )


def _failover_fact(root: Path, model: Mapping[str, Any]) -> dict[str, Any] | None:
    from local_operator.network import routing_sync

    return routing_sync.failover_fact(
        root,
        hosting=str(model.get("hosting") or ""),
        model_name=str(model.get("model_name") or ""),
    )


def custom_instructions_fact(root: Path) -> dict[str, Any] | None:
    """Whose custom instructions this device holds, and the last revision it refused.

    Status, origin device and the recorded refusal's ``code``/``reason`` only —
    never the text or a digest of it. ``None`` when the state cannot be read: a
    readiness answer never fails on it.
    """
    try:
        from local_operator.network import definitions

        state = definitions.operator_instructions_state(root)
    except Exception:  # noqa: BLE001 — a readiness answer must not fail on this
        return None
    conflict = state.get("conflict")
    return {
        "status": str(state.get("status") or ""),
        "origin": str(state.get("origin") or ""),
        "conflict": (
            {
                key: str(conflict.get(key) or "")
                for key in ("origin", "code", "reason")
                if conflict.get(key)
            }
            if isinstance(conflict, Mapping)
            else None
        ),
    }


def custom_instructions_row(
    member: Any, facts: Mapping[str, Any], *, peer_label: str, origin_label: Callable[[str], str]
) -> dict[str, Any] | None:
    """(k) Did this peer keep its own custom instructions over another device's?

    ``None`` (no row) when there is nothing to name: an older peer without the
    fact, a peer holding a mirror or none, or a refusal about a file that is gone
    (its status is then ``absent`` and the next sync installs). A refusal it still
    stands by reads as a non-gating ``warn`` row carrying the shared sentence and
    remedy (:func:`definitions.instructions_conflict_notice`).
    """
    fact = facts.get("custom_instructions")
    if not isinstance(fact, Mapping):
        return None
    conflict = fact.get("conflict")
    if not isinstance(conflict, Mapping) or str(fact.get("status") or "") not in (
        "authored",
        "edited",
        "unreadable",
    ):
        return None
    from local_operator.network import definitions

    origin = str(conflict.get("origin") or "")
    return _capability_row(
        device_id=member.device_id,
        device_name=peer_label,
        capability=CAPABILITY_CUSTOM_INSTRUCTIONS,
        ok=False,
        code=CODE_KEPT_OWN,
        detail=definitions.instructions_conflict_notice(
            conflict,
            peer_label=peer_label,
            sender_label=(origin_label(origin) or origin) if origin else "",
        ),
        source=SOURCE_PEER,
        observed={"status": str(fact.get("status") or ""), "origin": origin},
    )


def _attach_failover(row: dict[str, Any], facts: Mapping[str, Any], *, server: Any) -> None:
    """Name the peer's effective fallback chain on its model-credential row.

    WHY ON THIS ROW: "can the default be served" and "what happens when it is
    rate-limited" are one question for an operator handing a node work — a node
    whose chain is primary-only ends a turn on the first borrowed 429. Riding the
    existing row (sentence + ``observed.failover``) instead of a new capability
    keeps enrollment's closed capability set (``enrollment.public_report``)
    untouched. Absent fact (an older peer) leaves the row exactly as it was.
    """
    fact = facts.get("failover")
    if not isinstance(fact, Mapping):
        return
    from local_operator.network import routing_sync

    origin = str(fact.get("origin") or "")
    self_id = str(getattr(getattr(server, "identity", None), "device_id", "") or "")
    label = ""
    if origin:
        label = (
            _self_label(server)
            if origin == self_id
            else str(server._member_name(origin) or "")  # noqa: SLF001 — the mesh's own name
        )
    # The sentence only when the peer HAS routing to name: a bare peer's row keeps
    # its existing words (its empty chain is still in ``observed``), so a viewer
    # reading an unconfigured fleet sees no new prose on every row.
    if fact.get("hops") or fact.get("model_fallback") is False:
        sentence = routing_sync.failover_sentence(fact, origin_label=label)
        detail = str(row.get("detail") or "")
        # Q-1: a detail that does not already end a sentence gets one, or the
        # failover sentence runs on from it ("... is refused Fails over to: ...").
        if detail and not detail.rstrip().endswith((".", "!", "?")):
            detail = detail.rstrip() + "."
        row["detail"] = f"{detail} {sentence}".strip()
    observed = dict(row.get("observed") or {})
    observed["failover"] = {
        key: fact.get(key)
        for key in ("chain_key", "hops", "source", "origin", "model_fallback")
        if key in fact
    }
    row["observed"] = observed


def subagent_tiers_fact(root: Path) -> dict[str, Any] | None:
    """Whose subagent tier map this device holds, and the last revision it refused.

    Status, origin and the refusal's ``code``/``reason`` only; ``None`` when the
    state cannot be read, so a readiness answer never fails on it.
    """
    try:
        from local_operator.network import definitions

        state = definitions.subagent_tiers_state(root)
    except Exception:  # noqa: BLE001 — a readiness answer must not fail on this
        return None
    conflict = state.get("conflict")
    return {
        "status": str(state.get("status") or ""),
        "origin": str(state.get("origin") or ""),
        "conflict": (
            {
                key: str(conflict.get(key) or "")
                for key in ("origin", "code", "reason")
                if conflict.get(key)
            }
            if isinstance(conflict, Mapping)
            else None
        ),
    }


def subagent_tiers_row(
    member: Any, facts: Mapping[str, Any], *, peer_label: str
) -> dict[str, Any] | None:
    """(n) Did this peer keep its own subagent tier map over another device's?

    :func:`custom_instructions_row`'s rules: no row for an older peer, a mirror,
    no map, or a refusal about a map that is gone; a refusal still standing is a
    non-gating ``warn`` row with the shared sentence
    (:func:`definitions.tiers_conflict_notice`).
    """
    fact = facts.get("subagent_tiers")
    if not isinstance(fact, Mapping):
        return None
    conflict = fact.get("conflict")
    if not isinstance(conflict, Mapping) or str(fact.get("status") or "") not in (
        "authored",
        "edited",
        "unreadable",
    ):
        return None
    from local_operator.network import definitions

    return _capability_row(
        device_id=member.device_id,
        device_name=peer_label,
        capability=CAPABILITY_SUBAGENT_TIERS,
        ok=False,
        code=CODE_KEPT_OWN,
        detail=definitions.tiers_conflict_notice(conflict, peer_label=peer_label),
        source=SOURCE_PEER,
        observed={
            "status": str(fact.get("status") or ""),
            "origin": str(conflict.get("origin") or ""),
        },
    )


#: The RAM below which a swapless member is reported as a resilience risk. 4 GB
#: is the measured line, not a guess: cloud-node-1 at 2 GB with no swap OOM-killed
#: its own relay running ordinary session work plus one Next.js build, and the
#: same work fits on this family's 8 GB hosts with headroom.
RESILIENCE_MIN_RAM_MB = 4096


def relay_unit_fact() -> dict[str, Any]:
    """This device's relay-unit OOM policy (``relay.installed_unit_oom_policy``).

    No-raise: a readiness answer never fails on a diagnostic fact.
    """
    try:
        from local_operator.network import relay as relay_mod

        return relay_mod.installed_unit_oom_policy()
    except Exception:  # noqa: BLE001 — a diagnostic fact degrades to unknown
        return {"supervisor": None}


def _relay_oom_policy_gap(facts: Mapping[str, Any]) -> bool:
    """Whether the peer PROVED its installed relay unit lacks ``OOMPolicy=continue``."""
    from local_operator.network import relay as relay_mod

    unit = facts.get("relay_unit")
    return (
        isinstance(unit, Mapping)
        and unit.get("supervisor") == "systemd"
        and unit.get("installed") is True
        and unit.get("readable") is True
        and unit.get("oom_policy") != relay_mod.RELAY_OOM_POLICY
    )


def _relay_oom_policy_remedy(peer_label: str) -> str:
    return (
        f"on {peer_label}, run `lop network install`: it rewrites the relay unit with "
        "OOMPolicy=continue and reloads systemd without restarting the relay (an "
        "update does the same)"
    )


def memory_fact() -> dict[str, Any]:
    """Total RAM and swap on THIS device, in MB, or ``None`` per unknown field.

    Read through ``memory_guard``'s own probes so the readiness row and the
    admission gate cannot disagree about what the host has. Swap TOTAL (not
    free) on Linux, because the question is "is there any swap to absorb a
    burst", which a momentarily full swap does not answer.
    """
    from local_operator import memory_guard

    total = memory_guard._total_memory_mb()
    swap_total: int | None = None
    try:
        with open("/proc/meminfo", encoding="utf-8") as handle:
            for line in handle:
                if line.startswith("SwapTotal:"):
                    swap_total = int(line.split()[1]) // 1024
                    break
    except (OSError, ValueError):
        swap_total = None
    if swap_total is None and sys.platform == "darwin":
        # macOS grows swap on demand (dynamic_pager), so a Mac is never
        # "swapless" in the sense that kills a Linux node; say so with a value
        # that cannot trip the rule rather than leave it unknown.
        swap_total = -1
    return {"total_mb": total, "swap_total_mb": swap_total}


def resilience_row(member: Any, facts: Mapping[str, Any], *, peer_label: str) -> dict[str, Any]:
    """(h) Can this peer host offloaded sessions without OOM-killing its relay?"""
    fact = facts.get("memory")
    total = fact.get("total_mb") if isinstance(fact, Mapping) else None
    swap = fact.get("swap_total_mb") if isinstance(fact, Mapping) else None
    if not isinstance(total, int) or isinstance(total, bool) or total <= 0:
        # An older peer does not carry the fact; that is not a risk claim.
        return _capability_row(
            device_id=member.device_id,
            device_name=peer_label,
            capability=CAPABILITY_RESILIENCE,
            ok=False,
            code=CODE_UNKNOWN,
            detail="the peer's answer did not carry its memory size",
            source=SOURCE_UNKNOWN,
        )
    swapless = isinstance(swap, int) and not isinstance(swap, bool) and swap == 0
    # 2026-11-11: a session child's OOM kill stopped the relay UNIT five times on
    # a 15.7 GB node, because the unit ran on systemd's default OOMPolicy=stop.
    # RAM alone does not answer this row; the unit's policy is the other half.
    policy_gap = _relay_oom_policy_gap(facts)
    if total < RESILIENCE_MIN_RAM_MB and swapless:
        return _capability_row(
            device_id=member.device_id,
            device_name=peer_label,
            capability=CAPABILITY_RESILIENCE,
            ok=False,
            code=CODE_LOW_MEMORY,
            detail=(
                f"{peer_label} has {total} MB of RAM and no swap: a few concurrent "
                "sessions plus one build can exhaust it, and the kernel OOM killer "
                "may then end its mesh relay and take every session there off the mesh"
            ),
            remedies=[
                f"on {peer_label}, add a swap file (for example 2-4 GB) or move it to a "
                f"host with at least {RESILIENCE_MIN_RAM_MB // 1024} GB of RAM",
                f"run `lop update` on {peer_label} so its relay unit carries "
                "OOMScoreAdjust and its runtimes refuse to start when memory is short",
                *([_relay_oom_policy_remedy(peer_label)] if policy_gap else []),
            ],
            source=SOURCE_PEER,
            observed={"total_mb": total, "swap_total_mb": swap},
        )
    if policy_gap:
        return _capability_row(
            device_id=member.device_id,
            device_name=peer_label,
            capability=CAPABILITY_RESILIENCE,
            ok=False,
            code=CODE_RELAY_OOM_POLICY,
            detail=(
                f"{peer_label}'s relay service stops whenever the kernel OOM-kills any "
                "session process there (its unit does not set OOMPolicy=continue), so "
                "one heavy session takes the device off the mesh until the relay restarts"
            ),
            remedies=[_relay_oom_policy_remedy(peer_label)],
            source=SOURCE_PEER,
            observed={
                "total_mb": total,
                "swap_total_mb": swap,
                "oom_policy": facts["relay_unit"].get("oom_policy"),
            },
        )
    return _capability_row(
        device_id=member.device_id,
        device_name=peer_label,
        capability=CAPABILITY_RESILIENCE,
        ok=True,
        detail=(
            f"{peer_label} has {total} MB of RAM"
            + ("" if not isinstance(swap, int) or swap < 0 else f" and {swap} MB of swap")
        ),
        source=SOURCE_PEER,
        observed={"total_mb": total, "swap_total_mb": swap},
    )


def restart_authority_fact(root: Path, *, network_id: str, viewer_device_id: str) -> dict[str, Any]:
    """The RECEIVER's current restart grant for one authenticated viewer.

    `net_restart` reads the sender's row from the receiver's store on every use.
    A viewer-local self row cannot answer that question: grants are deliberately
    receiver-local. The link supplies both ids, never the request frame. An
    unreadable store is `None` (unknown); a readable record with no active grant
    is `False`, the same closed answer the authorizer gives.
    """
    from local_operator.network import store as store_mod
    from local_operator.network.types import OP_CAPABILITY

    try:
        record = store_mod.load(network_id, root)
    except Exception:  # noqa: BLE001 — a diagnostic fact degrades to unknown, never denial
        record = None
    granted: bool | None = None
    if record is not None:
        member = record.member(viewer_device_id)
        granted = bool(
            member is not None
            and member.active
            and OP_CAPABILITY["net_restart"] in member.capabilities
        )
    return {
        "network_id": network_id,
        "device_id": viewer_device_id,
        "update_granted": granted,
    }


def peer_restart_row(
    member: Any, facts: Mapping[str, Any], *, record: Any, peer_label: str
) -> dict[str, Any]:
    """Can THIS device ask this peer to restart its relay for recovery?

    Only the receiver's authenticated answer may assert permission or denial.
    Offline peers and older builds that omit the fact stay UNKNOWN: their
    remedy is conditional recovery guidance, never a claim about the grant.
    """
    from local_operator.network.types import OP_CAPABILITY

    required = OP_CAPABILITY["net_restart"]
    network_id = str(getattr(record, "network_id", "") or "")
    viewer_device_id = str(getattr(record, "self_device_id", "") or "")
    authority = facts.get("restart_authority")
    granted: Any = None
    if isinstance(authority, Mapping):
        same_scope = (
            bool(network_id and viewer_device_id)
            and authority.get("network_id") == network_id
            and authority.get("device_id") == viewer_device_id
        )
        if same_scope:
            candidate = authority.get("update_granted")
            granted = candidate if isinstance(candidate, bool) else None
    known = isinstance(granted, bool)
    remedy = (
        f"on {peer_label}, run `lop network member grant "
        f"{network_id or '<network>'} {viewer_device_id or '<this-device-id>'} {required}`"
    )
    return _capability_row(
        device_id=member.device_id,
        device_name=peer_label,
        capability=CAPABILITY_PEER_RESTART,
        ok=granted is True,
        code="" if granted is True else CODE_UPDATE_GRANT_MISSING if known else CODE_UNKNOWN,
        detail=(
            f"{peer_label} grants this device {required!r}; peer relay restart is permitted"
            if granted is True
            else (
                f"this device cannot restart {peer_label}'s relay because it lacks "
                f"the {required!r} grant there"
                if known
                else f"cannot confirm whether {peer_label} grants this device "
                f"{required!r} for relay restart"
            )
        ),
        remedies=(
            [] if granted is True else [remedy if known else f"if restart is refused, {remedy}"]
        ),
        source=SOURCE_PEER if known else SOURCE_UNKNOWN,
        observed={
            "network_id": network_id,
            "device_id": viewer_device_id,
            "update_granted": granted,
        },
    )


# ---------------------------------------------------------------------------
# (i) The serve daemon: current, and supervised?
# ---------------------------------------------------------------------------
#
# WHY THIS ROW EXISTS (2026-10-28, lop-remote-node-2): the process that HOSTS
# offloaded sessions on a node is its ``lop serve`` daemon, not its relay. The
# build row reads the relay's handshake stamp, so a node whose relay was on
# 0.90.18 read "same build" while its serve daemon — started by hand from an SSH
# shell weeks earlier — still served 0.90.1. ``lop services status`` named it
# STALE; ``ready`` and ``peers`` did not. The same daemon lived in the SSH
# login's ``session-2122.scope``: no unit held it, so nothing would restart it.
#
# THE FACT IS THE RECORD, AND ONLY A PROVEN ONE. Each record is read through the
# helpers ``lop services`` uses (``serve_registry.scan``, ``services._current_stamp``,
# ``services._serves_current_build``), but a record is trusted ONLY when three
# things hold at once: the record's pid is alive, its heartbeat is fresh
# (``live``), and the process now holding that pid was BORN when the record says
# (``procstate.same_birth``).
# Anything less is reported as "not known", never as a verdict about whatever now
# holds the pid: a record left by a SIGKILLed daemon names a pid a stranger can
# take, and the first version of this row called that stranger's cgroup a
# supervised, current daemon (#3075 review round 1, R1-M1 / QA Q4).
#
# This is NOT the address probe ``lop services status`` makes, so the two can
# still word one daemon differently; they cannot disagree about a recycled pid,
# which is the case that produced a false ok.

#: Per-field viewer bound: every peer-supplied string is cut to this BEFORE it is
#: composed, whatever the producer claims to have bounded (QA Q3: a peer frame
#: under the link bound rendered a 1.75 MB line).
SERVE_FIELD_LIMIT = 64
#: How many daemons a row names before "and N more" (QA Q3, R1-m1).
SERVE_DAEMONS_RENDERED = 8
#: The known names of a ``lop serve`` unit. NONE SHIPS YET, so no holder passes
#: today unless it is literally one of these; any other ``.service`` (sshd,
#: crond, a transient test unit) is "held by X, not a lop serve unit" — never ok
#: (R1-m5). Lives here so the follow-up that ships the unit adds its name once.
SERVE_UNIT_NAMES: frozenset[str] = frozenset({"lop-serve.service", "local-operator-serve.service"})


def _peer_text(value: Any, limit: int = SERVE_FIELD_LIMIT) -> str | None:
    """A peer-supplied string made safe to put on a terminal, or ``None``.

    ``None`` for anything that is not a ``str`` — a wrong type is "not known",
    and coercing it with ``str()`` is how ``['v']`` once rendered as a version
    (QA Q1). Control sequences go through the product's one terminal stripper
    (``ansi.strip_control_sequences``: C0/C1, CSI, OSC/DCS with payload), then
    whitespace collapses so a field cannot forge a second report line (QA Q2).
    """
    if not isinstance(value, str):
        return None
    from local_operator.ansi import strip_control_sequences

    return " ".join(strip_control_sequences(value).split())[:limit]


def _cgroup_of(pid: int) -> str | None:
    """``pid``'s unified (v2) or systemd-named (v1) cgroup path, or ``None``.

    Linux only, read-only, never raises: a missing ``/proc`` entry or another
    platform is "not known", which the row renders as such — never as
    supervised.
    """
    if not sys.platform.startswith("linux"):
        return None
    try:
        text = Path(f"/proc/{int(pid)}/cgroup").read_text(encoding="utf-8", errors="replace")
    except (OSError, ValueError, TypeError):
        return None
    fallback: str | None = None
    for line in text.splitlines():
        parts = line.split(":", 2)
        if len(parts) != 3:
            continue
        if parts[0] == "0" and parts[1] == "":
            return _bounded(parts[2], 300)
        if parts[1] == "name=systemd":
            fallback = _bounded(parts[2], 300)
    return fallback


#: A login session's scope, as logind names it: ``session-<id>.scope``.
_LOGIN_SCOPE_RE = re.compile(r"^session-[A-Za-z0-9_.-]+\.scope$")


def serve_supervision(cgroup: Any) -> tuple[str, str]:
    """What holds a process, read from its cgroup path: ``(kind, segment)``.

    ``kind`` is ``unit`` (a known ``lop serve`` unit, :data:`SERVE_UNIT_NAMES`),
    ``other_unit`` (some other ``*.service`` — something holds it, but nothing we
    know restarts a serve daemon), ``login_session`` (a logind
    ``session-*.scope``) or ``unknown``. The INNERMOST ``.service``/``.scope``
    segment decides, because a user service sits under ``user@<uid>.service``
    and a session scope under ``user-<uid>.slice``. A non-string (a skewed or
    hostile peer's value) is ``unknown`` — it must never raise (QA Q1).
    """
    if not isinstance(cgroup, str) or not cgroup:
        return ("unknown", "")
    for segment in reversed([part for part in cgroup.split("/") if part]):
        if segment.endswith(".service"):
            return ("unit" if segment in SERVE_UNIT_NAMES else "other_unit", segment)
        if segment.endswith(".scope"):
            return ("login_session" if _LOGIN_SCOPE_RE.match(segment) else "unknown", segment)
    return ("unknown", "")


def _daemon_identity(record: Any, state: str) -> str:
    """Is the process at ``record.pid`` the daemon this record describes?

    ``proven`` / ``not_reporting`` (heartbeat lapsed: ``wedged``) /
    ``not_this_daemon`` (a different process holds the pid) / ``unproven`` (the
    record predates birth tokens, or the platform has none). Only ``proven`` may
    produce a verdict; the rest are reported as not known.

    START TIME, never the pid alone: ``same_birth`` compares the record's birth
    token with the one sampled now (Linux: ``/proc/<pid>/stat`` starttime in clock
    ticks), which a recycled pid cannot match. NO CMDLINE CHECK, deliberately:
    ``services.is_serve_command`` (the strict brand proof ``reclaim`` signals on)
    refuses a console-script daemon whose argv is ``python …/bin/lop serve`` —
    measured on lop-remote-node-2, it rejected a real, birth-matching ``lop
    serve`` — and adding it here would turn every such daemon into "another
    process holds that pid". The birth match already excludes a stranger.
    """
    from local_operator import procstate

    if state != "live":
        return "not_reporting"
    born = procstate.same_birth(
        getattr(record, "birth_scheme", "") or None,
        getattr(record, "birth_token", "") or None,
        int(record.pid),
    )
    if born is False:
        return "not_this_daemon"
    if born is None:
        return "unproven"
    return "proven"


def serve_daemons_fact(root: Path) -> dict[str, Any]:
    """Every recorded ``lop serve`` daemon under ``root``, plus the install.

    READER MODE (``reap=False``): the readiness path must not be the reason a
    record moves (``test_reads_create_nothing``). A ``stale`` record (its pid is
    gone) hosts nothing and is left out. Every other record carries its
    ``identity`` (:func:`_daemon_identity`), and its cgroup is read ONLY when the
    identity is proven — a stranger's cgroup is not this device's to report.

    NAMES AND VERSIONS ONLY: no ``prefix``/``install_kind`` (the viewer reads
    neither, and the prefix names the account; R1-m3), never the record's
    ``claim_key``/``access_token``. NEVER RAISES, whatever a record holds: this
    runs inside the peer's ``net_readiness`` handler (QA Q1).
    """
    from local_operator import services
    from local_operator.server import registry as serve_registry

    daemons: list[dict[str, Any]] = []
    try:
        scanned = serve_registry.scan(root, reap=False)
    except Exception:  # noqa: BLE001 — an unreadable namespace is "no daemons known"
        scanned = []
    for record, state in scanned:
        if state == "stale":
            continue
        try:
            identity = _daemon_identity(record, state)
            daemons.append(
                {
                    "pid": int(record.pid),
                    "state": _bounded(state, 16),
                    "identity": identity,
                    "version": _bounded(record.version or "", 40),
                    "source_ref": _bounded(record.source_ref or "", 80),
                    "reloadable": bool(getattr(record, "reloadable", False)),
                    "cgroup": _cgroup_of(record.pid) if identity == "proven" else None,
                }
            )
        except Exception:  # noqa: BLE001 — one torn record costs itself only
            continue
    daemons.sort(key=lambda daemon: daemon["pid"])
    # The install is read only when there is a daemon to compare against it: a
    # device that never ran `lop serve` pays nothing for this check.
    install = services._current_stamp() if daemons else None  # noqa: SLF001
    return {
        "platform": sys.platform,
        "install": (
            None
            if install is None
            else {
                "version": _bounded(install.version or "", 40),
                "source_ref": _bounded(install.source_ref or "", 80),
            }
        ),
        "daemons": daemons,
    }


# Resolve keyed copy at report time: the process language can change while the
# relay lives. The legacy `state` wire field remains diagnostic; identity is the
# only evidence used to judge the process (#3075 R2-n2).
_serve_copy = tr("cli.serve_readiness")


def _identity_unknown_sentence(identity: str) -> str:
    message = {
        "not_reporting": cli_serve_readiness.not_reporting,
        "not_this_daemon": cli_serve_readiness.not_this_daemon,
        "unproven": cli_serve_readiness.unproven,
    }.get(identity, cli_serve_readiness.unknown_state)
    return _serve_copy(message())


def _serve_unknown_row(member: Any, *, peer_label: str, detail: str) -> dict[str, Any]:
    return _capability_row(
        device_id=member.device_id,
        device_name=peer_label,
        capability=CAPABILITY_SERVE_DAEMON,
        ok=False,
        code=CODE_UNKNOWN,
        detail=detail,
        source=SOURCE_UNKNOWN,
    )


def _pid_list(pids: Sequence[int]) -> str:
    shown = ", ".join(f"pid {pid}" for pid in pids[:SERVE_DAEMONS_RENDERED])
    extra = len(pids) - SERVE_DAEMONS_RENDERED
    return shown + (f" and {extra} more" if extra > 0 else "")


def serve_daemon_row(
    member: Any,
    facts: Mapping[str, Any],
    *,
    peer_label: str,
    source: str = SOURCE_PEER,
) -> dict[str, Any]:
    """(i) Is the ``lop serve`` daemon on ``peer_label`` current and supervised?

    Verdicts, all non-gating (``NON_GATING_EQUIPMENT``): STALE (its build differs
    from the install's; ``lop services restart`` reloads it in place — what fixed
    lop-remote-node-2), UNSUPERVISED (Linux: only a login session's scope holds
    it), and ok. Everything that cannot be established is ``unknown`` — an older
    peer, an unreadable install, a record whose process identity is not proven,
    and ANY wrong-typed field (the whole fact or one entry) — never a false ok.

    THE VIEWER TRUSTS NOTHING THE PEER SENT (QA Q1-Q3): each field is type-checked,
    every string goes through :func:`_peer_text`, and the daemon list is capped at
    :data:`SERVE_DAEMONS_RENDERED` names, so a hostile answer costs this one row,
    renders in well under 1 KB, and leaves every other row of the report intact.
    """
    from local_operator import services

    fact = facts.get("serve_daemons")
    if not isinstance(fact, Mapping):
        return _serve_unknown_row(
            member,
            peer_label=peer_label,
            detail=(
                "the peer's answer did not carry its serve daemons (it predates this "
                "check), so whether they are current is not known"
            ),
        )
    malformed = _serve_unknown_row(
        member,
        peer_label=peer_label,
        detail=(
            f"the serve-daemon facts from {peer_label} are malformed, so whether its "
            "`lop serve` daemons are current is not known"
        ),
    )
    raw_daemons = fact.get("daemons")
    install = fact.get("install")
    platform = fact.get("platform")
    if not isinstance(raw_daemons, list) or not isinstance(platform, str):
        return malformed
    if install is not None and not isinstance(install, Mapping):
        return malformed
    entries: list[dict[str, Any]] = []
    for entry in raw_daemons:
        if not isinstance(entry, Mapping):
            return malformed
        pid = entry.get("pid")
        version = _peer_text(entry.get("version"))
        ref = _peer_text(entry.get("source_ref") or "")
        cgroup = entry.get("cgroup")
        # A peer that predates identity proofs sends no ``identity``: its pid was
        # never checked against a start time, so it is UNPROVEN, never proven.
        identity = entry.get("identity", "unproven")
        # A peer PID is a positive signed pid_t, not an arbitrary JSON integer.
        # Reject group/broadcast selectors and overflow before rendering; bounding
        # strings alone leaves hostile integer detail unbounded. Do not use this
        # viewer's host-specific PID limit to judge a different device's PID.
        if (
            not isinstance(pid, int)
            or isinstance(pid, bool)
            or not 1 <= pid <= 2**31 - 1
            or version is None
            or ref is None
            or (cgroup is not None and not isinstance(cgroup, str))
            or not isinstance(identity, str)
        ):
            return malformed
        entries.append(
            {
                "pid": pid,
                "record": SimpleNamespace(version=version, source_ref=ref),
                "cgroup": _peer_text(cgroup, 300) if cgroup is not None else None,
                "reloadable": entry.get("reloadable") is True,
                "identity": identity,
            }
        )
    if not entries:
        return _capability_row(
            device_id=member.device_id,
            device_name=peer_label,
            capability=CAPABILITY_SERVE_DAEMON,
            ok=True,
            detail=f"no `lop serve` daemon is running on {peer_label}",
            source=source,
        )
    install_version = _peer_text(install.get("version")) if install is not None else None
    install_ref = _peer_text(install.get("source_ref") or "") if install is not None else None
    stamp = (
        SimpleNamespace(version=install_version, source_ref=install_ref or "")
        if install_version
        else None
    )
    linux = platform.startswith("linux")
    stale: list[int] = []
    stale_labels: set[str] = set()
    held: list[str] = []
    other: list[str] = []
    unknown_reasons: dict[int, list[str]] = {}
    unproven_current = 0
    unproven_gap = False
    unproven_gap_reloadable = True
    fine: list[str] = []
    movable = True
    observed: list[dict[str, Any]] = []
    for item in entries:
        pid = item["pid"]
        record = item["record"]
        label = services._record_label(record)  # noqa: SLF001 — services' own spelling
        identity = item["identity"]
        if identity != "proven":
            # NOT A VERDICT ABOUT WHATEVER HOLDS THE PID (R1-M1): only the
            # recorded daemon's own fresh, born-matching process is judged.
            # Keep each reason attached to its PID. A set of reasons beside an
            # aggregate PID list incorrectly assigns every reason to every daemon.
            unknown_reasons.setdefault(pid, []).append(_identity_unknown_sentence(identity))
            evidence: dict[str, Any] = {"pid": pid, "identity": _bounded(identity, 16)}
            if identity == "unproven" and stamp is not None:
                # A RECORD/install gap is useful during upgrades, but without a
                # birth match it is never evidence about the process at this PID.
                # Remain UNKNOWN; services restart performs its own guarded probe.
                evidence.update(recorded=label, install=services._record_label(stamp))
                if services._serves_current_build(record, stamp):  # noqa: SLF001
                    unproven_current += 1
                else:
                    unproven_gap = True
                    unproven_gap_reloadable = unproven_gap_reloadable and item["reloadable"]
                    unknown_reasons[pid].append(
                        _serve_copy(
                            cli_serve_readiness.recorded_gap(
                                recorded=label, install=services._record_label(stamp)
                            )
                        )
                    )
            observed.append(evidence)
            continue
        kind, holder = serve_supervision(item["cgroup"]) if linux else ("n/a", "")
        is_current = stamp is not None and services._serves_current_build(  # noqa: SLF001
            record, stamp
        )
        observed.append(
            {
                "pid": pid,
                "serving": label,
                "install": "" if stamp is None else services._record_label(stamp),  # noqa: SLF001
                "supervision": kind,
                "holder": holder,
            }
        )
        if stamp is None:
            unknown_reasons.setdefault(pid, []).append(
                _serve_copy(cli_serve_readiness.install_unknown())
            )
        elif not is_current:
            movable = movable and item["reloadable"]
            stale.append(pid)
            stale_labels.add(label)
        if kind == "login_session":
            held.append(f"pid {pid} in {holder}")
        elif kind == "other_unit":
            other.append(f"pid {pid} under {holder}")
        elif kind == "unknown" and linux:
            unknown_reasons.setdefault(pid, []).append(
                _serve_copy(cli_serve_readiness.cgroup_unknown())
            )
        if stamp is not None and is_current and kind in ("unit", "n/a"):
            fine.append(
                f"the `lop serve` daemon on {peer_label} (pid {pid}) runs the installed "
                f"build ({label})" + (f" under {holder}" if kind == "unit" else "")
            )
    sentences: list[str] = []
    if stale:
        sentences.append(
            _serve_copy(
                cli_serve_readiness.stale(
                    count=len(stale),
                    device=peer_label,
                    pids=_pid_list(stale),
                    builds=", ".join(sorted(stale_labels)[:SERVE_DAEMONS_RENDERED]),
                    install=services._record_label(stamp),  # noqa: SLF001
                )
            )
        )
    if held:
        # ONE SENTENCE FOR EVERY DAEMON A LOGIN HOLDS: the consequence is the same
        # for each, and the first render repeated it per pid.
        one = len(held) == 1
        shown = ", ".join(held[:SERVE_DAEMONS_RENDERED]) + (
            f" and {len(held) - SERVE_DAEMONS_RENDERED} more"
            if len(held) > SERVE_DAEMONS_RENDERED
            else ""
        )
        subject = (
            f"the `lop serve` daemon on {peer_label} ({shown}) is"
            if one
            else f"the `lop serve` daemons on {peer_label} ({shown}) are"
        )
        it, they, hosts = ("it", "it", "hosts") if one else ("them", "they", "host")
        sentences.append(
            # "A LOGOUT CAN", not "a logout does": measured on lop-remote-node-2,
            # logind's default KillUserProcesses=no left the stale daemon alive in
            # a session already `closing`. A reboot always ends it.
            f"{subject} held only by a login session, not a service unit: nothing "
            f"restarts {it}, so a reboot ends {it} and every remote session {they} {hosts}, "
            "and a logout can too"
        )
    if other:
        # NAMED NEUTRALLY, NEVER OK (R1-m5): no `lop serve` unit ships, so another
        # unit holding the daemon (sshd from a host without pam_systemd, crond) is
        # not a supervisor that restarts it.
        holders = ", ".join(other[:SERVE_DAEMONS_RENDERED]) + (
            f" and {len(other) - SERVE_DAEMONS_RENDERED} more"
            if len(other) > SERVE_DAEMONS_RENDERED
            else ""
        )
        sentences.append(
            _serve_copy(
                cli_serve_readiness.other_unit(count=len(other), device=peer_label, holders=holders)
            )
        )
    if unknown_reasons:
        # Cap the displayed reasons with the PIDs, not independently: the full
        # count still selects the correct grammatical number for a capped list.
        # Group only identical complete diagnoses: different recorded builds or
        # identity failures must remain associated with the right PIDs. Cap PIDs
        # before grouping so coalescing cannot widen the existing output bound.
        grouped: dict[tuple[str, ...], list[int]] = {}
        for pid, why in list(unknown_reasons.items())[:SERVE_DAEMONS_RENDERED]:
            grouped.setdefault(tuple(why), []).append(pid)
        reasons = "; ".join(
            _serve_copy(
                cli_serve_readiness.pid_reason(
                    count=len(pids), pids=", ".join(map(str, pids)), reason="; ".join(why)
                )
            )
            for why, pids in grouped.items()
        )
        extra = len(unknown_reasons) - SERVE_DAEMONS_RENDERED
        if extra > 0:
            reasons += " " + _serve_copy(cli_serve_readiness.and_more(count=extra))
        sentences.append(
            _serve_copy(
                cli_serve_readiness.unknown(
                    count=len(unknown_reasons), device=peer_label, reasons=reasons
                )
            )
        )
    if not sentences:
        return _capability_row(
            device_id=member.device_id,
            device_name=peer_label,
            capability=CAPABILITY_SERVE_DAEMON,
            ok=True,
            detail="; ".join(fine[:SERVE_DAEMONS_RENDERED])
            + (
                f" and {len(fine) - SERVE_DAEMONS_RENDERED} more"
                if len(fine) > SERVE_DAEMONS_RENDERED
                else ""
            ),
            source=source,
            observed={"daemons": observed[:SERVE_DAEMONS_RENDERED]},
        )
    remedies: list[str] = []
    if stale:
        remedies.append(
            f"on {peer_label}, run `lop services restart`: it reloads the daemon in place "
            "onto the installed build"
            if movable
            else f"on {peer_label}, restart `lop serve` by hand: this daemon cannot reload "
            "itself in place"
        )
    if held or other:
        # NAMED, NOT PRESCRIBED: no `lop serve` service unit ships yet, and a
        # hand-written unit would be a second supervisor the update path does not
        # know about. The follow-up is the unit; until it lands the honest remedy
        # is the check an operator can actually run.
        remedies.append(
            "a `lop serve` service unit is a planned follow-up and does not exist yet; "
            f"until it ships, re-check {peer_label} after any reboot or logout and start "
            "`lop serve` again if it is gone"
        )
    if not stale and unproven_gap:
        # Match services.reload_serve_daemons: it deliberately skips a record
        # already on the installed build. Unknown identity alone is not a
        # restartable fault, and a reload never guarantees a birth-time sample.
        # A stale neighbour already supplied this command; do not repeat it.
        remedy = (
            cli_serve_readiness.identity_restart(device=peer_label)
            if unproven_gap_reloadable
            else cli_serve_readiness.identity_restart_manual(device=peer_label)
        )
        remedies.append(_serve_copy(remedy))
    elif unknown_reasons and not (stale or held or other):
        if unproven_current:
            remedies.append(
                _serve_copy(cli_serve_readiness.identity_no_action(count=unproven_current))
            )
        else:
            remedies.append(f"on {peer_label}, run `lop services status` to see each daemon")
    # The code names the first fix a reader can act on now: the in-place reload
    # runs today, the supervision gap waits on the follow-up, and "not known"
    # comes last.
    code = CODE_SERVE_STALE if stale else CODE_UNSUPERVISED if (held or other) else CODE_UNKNOWN
    return _capability_row(
        device_id=member.device_id,
        device_name=peer_label,
        capability=CAPABILITY_SERVE_DAEMON,
        ok=False,
        code=code,
        detail="; ".join(sentences),
        remedies=remedies,
        source=source,
        observed={"daemons": observed[:SERVE_DAEMONS_RENDERED]},
    )


#: How THIS device is named in its own serve-daemon row.
THIS_DEVICE_LABEL = "this device"


def local_serve_daemon_rows(root: Path, *, device_id: str = "") -> list[dict[str, Any]]:
    """This device's own serve-daemon row, or nothing when no daemon is recorded.

    The local half of the check (the brief's "local doctor/readiness surface"):
    ``ready`` run ON a node is exactly where its operator looks, and the peer
    rows only ever describe OTHER members. Empty when nothing is recorded so a
    device that never ran ``lop serve`` keeps its report byte-for-byte.
    """
    fact = serve_daemons_fact(root)
    if not fact.get("daemons"):
        return []
    member = SimpleNamespace(device_id=device_id, name=THIS_DEVICE_LABEL)
    return [
        serve_daemon_row(
            member,
            {"serve_daemons": fact},
            peer_label=THIS_DEVICE_LABEL,
            source=SOURCE_LOCAL,
        )
    ]


def local_github_source_rows(root: Path, *, device_id: str = "") -> list[dict[str, Any]]:
    """What THIS device lends or borrows for GitHub, one row per share it is part of.

    Empty for a device in no GitHub share, whatever logins it has: a ``gh`` login
    nobody asked it to lend is not a finding. Non-gating, so a warn never changes
    the verdict. Metadata and the last check only: no token is read, nothing dialled.
    """
    try:
        return _github_lend_rows(root, device_id=device_id)
    except Exception:  # noqa: BLE001 — a broken ladder or placement read states nothing here
        return []


def _label_with_expiry(label: str, expiry: str) -> str:
    """``label`` and its expiry as one phrase; the joining punctuation is translated."""
    if not expiry:
        return label
    return _github_text(_github_strings.label_with_expiry(label=label, expiry=expiry))


def _github_lend_rows(root: Path, *, device_id: str) -> list[dict[str, Any]]:
    from local_operator.network import store
    from local_operator.network.credentials import github as github_mod
    from local_operator.network.credentials import mcp_state
    from local_operator.network.credentials.messages import github_refusal_sentence
    from local_operator.network.credentials.placement import PlacementDocument
    from local_operator.network.credentials.state import PlacementState

    rows: list[dict[str, Any]] = []

    def add(detail: str, *, ok: bool, step: str = "", observed: dict[str, Any]) -> None:
        rows.append(
            _capability_row(
                device_id=device_id,
                device_name=THIS_DEVICE_LABEL,
                capability=CAPABILITY_GITHUB_LEND,
                ok=ok,
                code="" if ok else CAPABILITY_GITHUB_LEND,
                detail=detail,
                remedies=(step,) if step else (),
                source=SOURCE_LOCAL,
                observed=observed,
            )
        )

    lending = False
    for record in store.list_networks(root):
        me = record.self_device_id
        entry = PlacementDocument.load(record.network_id, root).entry(github_mod.GITHUB_KEY)
        if entry is None:
            continue
        if entry.owner_device == me:
            # One row however many networks share it: it is one credential.
            lending = lending or any(holder.device != me for holder in entry.holders)
            continue
        if not entry.is_holder(me):
            continue
        owner = _safe_text(entry.owner_device_name or entry.owner_device, limit=120)
        evidence = mcp_state.load(record.network_id, root).get(github_mod.GITHUB_KEY) or {}
        code = str(evidence.get("code") or "")
        if code in github_mod.NOT_LENDABLE_CODES:
            # The last ask was refused; the sentence already ends in the step.
            add(
                github_refusal_sentence(code, owner),
                ok=False,
                observed={"refusal": code},
            )
            continue
        source, expires = PlacementState.load(record.network_id, root).last_lent(
            github_mod.GITHUB_KEY
        )
        if source:
            words, attention = (
                github_mod.expiry_words(expires)
                if source == github_mod.SOURCE_TOKEN
                else ("", False)
            )
            label = github_mod.lent_label(source)
            add(
                _github_text(
                    _github_strings.ready_borrows(
                        owner=owner, label=_label_with_expiry(label, words)
                    )
                ),
                ok=not attention,
                step=github_mod.replace_on_step(owner) if attention else "",
                observed={"source": source, "expires": expires},
            )
    if not lending:
        return rows
    source = github_mod.resolve_source(root)
    if source not in (*github_mod.LENDABLE_SOURCES, github_mod.SOURCE_GH):
        return rows
    observed = {"source": source, "label": github_mod.source_label(source, root)}
    reason = github_mod.not_lent_reason(source, root)
    words, attention = "", False
    if source == github_mod.SOURCE_TOKEN:
        observed["expires"] = github_mod.token_check(root).get("expires", "")
        words, attention = github_mod.expiry_words(observed["expires"])
    if reason:
        detail = (
            _github_text(_github_strings.reason_with_expiry(reason=reason, expiry=words))
            if words
            else reason
        )
    else:
        detail = _github_text(
            _github_strings.ready_lends(label=_label_with_expiry(observed["label"], words))
        )
    due = bool(reason) or attention
    add(
        detail,
        ok=not due,
        step=github_mod.limited_token_step(source) if due else "",
        observed=observed,
    )
    return rows


# ---------------------------------------------------------------------------
# This side's own credential facts (the composer's half)
# ---------------------------------------------------------------------------


class Viewer(Protocol):
    """What a verdict builder needs of THIS device's facts.

    A Protocol rather than the concrete :class:`ViewerFacts`, because the unit
    matrix drives every builder with small handwritten doubles (they pin which
    QUESTION a verdict asks, not how the answer is stored) — and a nominal
    parameter type turned each of those doubles into a type-check error instead
    of a test. ``ViewerFacts`` is the production implementation; nothing else
    should implement this accidentally. ``close()`` is deliberately absent: the
    composer owns lifetime and calls it on the concrete class.
    """

    device_id: str

    def provider_rows(self, provider: str) -> list[Any] | None: ...

    def holds_mcp_login(self, url: str) -> bool | None: ...

    def placement(
        self, *, provider: str = "", mcp_url: str = "", network_id: str = ""
    ) -> dict[str, Any]: ...


class ViewerFacts:
    """This device's credential facts, resolved lazily and closed in one place.

    One SQLite handle is reused across the provider row and every MCP server in
    one report (the ``_provider_rows``/``McpTokenStorage`` pattern), and closed
    by the composer's ``finally`` — a store left open per request is a handle
    leak on a path a listing can hit several times a minute.
    """

    def __init__(self, root: Path, *, device_id: str = "") -> None:
        self.root = root
        self.device_id = device_id
        self._store: Any = None
        self._opened = False
        self._store_unreadable = False

    def _open(self) -> Any:
        if not self._opened:
            try:
                self._store = _open_store(self.root, read_only=True)
                self._store_unreadable = _read_only_store_unavailable(self._store)
            except Exception:  # noqa: BLE001 — unopenable is "could not be read"
                self._store = None
                self._store_unreadable = True
            self._opened = True
        return self._store

    def provider_rows(self, provider: str) -> list[Any] | None:
        """This device's rows for ``provider``: ``[]`` none, ``None`` unreadable."""
        if not provider:
            return []
        store = self._open()
        if self._store_unreadable:
            return None
        if store is None:
            return []
        try:
            return list(store.list_credentials(provider))
        except Exception:  # noqa: BLE001
            return None

    def holds_mcp_login(self, url: str) -> bool | None:
        store = self._open()
        if self._store_unreadable:
            return None
        if store is None:
            return False
        return _mcp_row_exists(store, url)

    def mcp_login_usable(self, url: str) -> bool | None:
        """Whether this device's login for ``url`` is one the runtime would USE.

        Optional on the ``Viewer`` protocol (read with ``getattr``, like
        ``secret_placement``): it only refines the "holds a login" row for a
        tombstoned grant, so a viewer without it keeps the plain wording.
        """
        store = self._open()
        if self._store_unreadable:
            return None
        if store is None:
            return False
        from local_operator.mcp.auth import server_has_stored_grant

        return server_has_stored_grant(url, store)

    def placement(
        self, *, provider: str = "", mcp_url: str = "", network_id: str = ""
    ) -> dict[str, Any]:
        return placement_fact(
            provider=provider, mcp_url=mcp_url, root=self.root, network_id=network_id
        )

    def secret_placement(self, name: str) -> dict[str, Any]:
        """The class-2 placement entry for one store secret, if the network has one.

        Separate from the MCP URL lookup because the two are distinct key
        namespaces; absence means no device has declared a share of this name,
        which is what separates the stdio row's copy remedy from its source
        remedy.
        """
        return placement_fact(secret=name, root=self.root)

    def close(self) -> None:
        if self._store is not None:
            try:
                self._store.close()
            except Exception:  # noqa: BLE001
                pass
            self._store = None


# ---------------------------------------------------------------------------
# Row builders (verdicts composed on the viewing side)
# ---------------------------------------------------------------------------


def _row_class(capability: str) -> str:
    """The class a capability row carries (F8): build parity is an ADMISSION
    fact — a peer on another build is not admitted to run this device's work —
    and every other capability row is equipment about that peer."""
    return CLASS_ADMISSION if capability == CAPABILITY_BUILD else CLASS_EQUIPMENT


def _capability_row(
    *,
    device_id: str,
    device_name: str,
    capability: str,
    ok: bool,
    detail: str,
    code: str = "",
    remedies: Iterable[str] = (),
    source: str,
    observed: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    row: dict[str, Any] = {
        "check": "readiness",
        "capability": capability,
        "class": _row_class(capability),
        "device_id": device_id,
        "device_name": device_name,
        "ok": bool(ok),
        "detail": detail,
        "remedies": [str(item) for item in remedies],
        "source": source,
    }
    if code:
        row["code"] = code
    if observed:
        row["observed"] = dict(observed)
    return row


def _label(member: Any) -> str:
    return str(getattr(member, "name", "") or "") or str(getattr(member, "device_id", ""))


def _peer_too_old_rows(member: Any) -> list[dict[str, Any]]:
    """One row per peer-side check for a peer that predates this report."""
    detail = "the peer predates readiness reporting, so its answer is not available"
    # §2.9 (QA round 1, Q3): a remedy names a product action, and the action here
    # is an update ON THE PEER — the old sentence printed two ``lop-`` commands.
    remedy = (
        f"if {_label(member)} is running an older build, ask Local Operator to update "
        "it, then re-check"
    )
    return [
        _capability_row(
            device_id=member.device_id,
            device_name=_label(member),
            capability=capability,
            ok=False,
            code=CODE_PEER_TOO_OLD,
            detail=detail,
            remedies=[remedy],
            source=SOURCE_UNKNOWN,
        )
        for capability in PEER_SIDE_CHECKS
    ]


def not_asked_rows(
    member: Any,
    *,
    detail: str,
    remedies: Iterable[str] = (),
    capabilities: Sequence[str] = PEER_SIDE_CHECKS,
) -> list[dict[str, Any]]:
    """One ``not_asked`` row per capability for a peer nothing could be asked of.

    TWO CALLERS, one shape: the composer uses it for a peer that did not answer
    (or answered too late), and ``cli._ready_locally`` uses it for the no-relay
    fallback — a row that was never dialled says so and is ``ok: false``, the
    same discipline the doctor's endpoint rows follow.
    """
    return [
        _capability_row(
            device_id=member.device_id,
            device_name=_label(member),
            capability=capability,
            ok=False,
            code=CODE_NOT_ASKED,
            detail=detail,
            remedies=remedies,
            source=SOURCE_UNKNOWN,
        )
        for capability in capabilities
    ]


def _anchor_mismatch_row(
    member: Any, fact: Mapping[str, Any], *, peer_label: str
) -> dict[str, Any] | None:
    """The operator-anchor key mismatch row, or ``None`` when the keys do not differ.

    WHY (operator report, 2026-12-26): a signed approval is verified against the
    anchor INSTALLED ON THE PEER (``operator.verify.signature_verdict`` compares the
    signer's ``operator_key_id`` with ``key_id_for(operator_spki)``). Rotating the
    operator's key left a node pinning the old anchor, so the runtime refused every
    signed answer — while this row said ok. "Approvals for offloaded work can be
    signed from your devices" holds only while BOTH devices pin the SAME key; the
    mismatch is named with both fingerprints (the values a person compares) and the
    product action that re-installs the anchor.

    ADDITIVE ON THE WIRE: ``anchor_key_id`` is absent from a peer built before it,
    and an absent key on EITHER side is "not knowable" — ``None`` here, so the row
    reads byte-for-byte as it always has: never a mismatch, no new ok-claim either.

    DIRECTION comes from WHO CAN SIGN, never from the peer's ``verify_only`` alone
    (review round 1, MAJOR-1): a verify-only VIEWER (a node running ``ready``) looking
    at a verify-only node is two nodes pinning different anchors, and naming the
    peer as the stale side there was a false FAIL whose remedy re-planted the same
    key. ``self_signs`` is this host's own answer — the ``_can_sign_here`` probe that
    produces ``verify_only`` in :func:`operator_fact` — and ``peer_signs`` is the
    peer's ``verify_only`` inverted, since a host that is not verify-only holds the
    private half for the anchor it names. Exactly ONE signer means the other side
    pins the stale anchor; both or neither means this report cannot say which, and
    the row then names both fingerprints and claims no side.

    Both displayed fingerprints are derived from the key ids that were COMPARED
    (:func:`_short_anchor_fp`): a fingerprint printed beside the compared digest
    could only disagree with it (review round 1, MINOR-2).
    """
    peer_key_id = _bounded(fact.get("anchor_key_id") or "", 80).strip()
    own_key_id = local_anchor_identity()["key_id"]
    if not peer_key_id or not own_key_id or peer_key_id == own_key_id:
        return None
    peer_fp = _short_anchor_fp(peer_key_id)
    own_fp = _short_anchor_fp(own_key_id)
    # The host probe runs ONLY on the mismatch branch — a healthy report pays no
    # keychain read — and asks about the key this device names as its own anchor:
    # a staged-only statement cannot borrow whatever other key the host holds.
    self_signs = _can_sign_here(own_key_id)
    peer_signs = not fact.get("verify_only")
    if self_signs and not peer_signs:
        detail = (
            f"operator authority on {peer_label} is pinned to a different operator key: "
            f"the anchor installed there is {peer_fp}, this device's operator anchor is "
            f"{own_fp} — approvals signed from your devices are refused there, so "
            "offloaded work parks"
        )
        remedies = [
            # §2.9: a product action, never a terminal command. A NEW approval is what
            # re-installs the anchor this device holds now.
            f"ask Local Operator to set up operator authority on {peer_label} again "
            "(one approval and one admin password prompt): the new approval installs "
            "this device's current operator key there, then approvals for offloaded "
            "work can be answered from your devices"
        ]
    elif peer_signs and not self_signs:
        detail = (
            f"operator authority on {peer_label} signs with a different operator key "
            f"than the anchor installed here: {peer_label} signs with {peer_fp}, while "
            f"this device pins {own_fp} — approvals signed on {peer_label} are refused "
            "here, so offloaded work parks"
        )
        remedies = [
            f"ask Local Operator to set up operator authority on this machine again "
            f"from {peer_label} (one approval and one admin password prompt): the new "
            f"approval pins {peer_label}'s operator key here, then approvals for "
            "offloaded work can be answered from your devices"
        ]
    else:
        # NEITHER side signs (two nodes) or BOTH do (two operator devices): this
        # report cannot tell which anchor is the stale one, so it claims neither.
        detail = (
            f"this device pins {own_fp}, {peer_label} pins {peer_fp} — only one of them "
            "can be the operator's current key, so an approval for offloaded work can "
            "verify on only one of the two"
        )
        remedies = [
            "compare those two fingerprints with the key you sign approvals with, then "
            "ask Local Operator to set up operator authority on whichever side does "
            "not match (one approval and one admin password prompt)"
        ]
    return _capability_row(
        device_id=member.device_id,
        device_name=peer_label,
        capability=CAPABILITY_OPERATOR_AUTHORITY,
        ok=False,
        code=CODE_ANCHOR_KEY_MISMATCH,
        detail=detail,
        remedies=remedies,
        source=SOURCE_PEER,
    )


def operator_row(member: Any, facts: Mapping[str, Any], *, peer_label: str) -> dict[str, Any]:
    """(a) Can an approval that needs the operator be ALLOWED there?"""
    fact = facts.get("operator")
    if not isinstance(fact, Mapping):
        return _capability_row(
            device_id=member.device_id,
            device_name=peer_label,
            capability=CAPABILITY_OPERATOR_AUTHORITY,
            ok=False,
            code=CODE_UNKNOWN,
            detail="the peer's answer did not carry this check",
            source=SOURCE_UNKNOWN,
        )
    level = str(fact.get("level") or "")
    reason = _bounded(fact.get("reason") or "", 200)
    # ANCHOR KEY MISMATCH (2026-12-26): an installed anchor is authority for THIS
    # operator only while both devices pin the same key. Checked BEFORE the ok
    # branches below, and only on an installed level: a peer whose anchor is not
    # installed already fails with its own code, and a peer (or local anchor) with
    # no key id to compare reads exactly as it always has.
    if level in ("operator-presence", "operator-file-only"):
        mismatch = _anchor_mismatch_row(member, fact, peer_label=peer_label)
        if mismatch is not None:
            return mismatch
    # THE VERIFY-ONLY HOST (OQ6): an anchor is installed — public data — but the
    # private half is not on this host, so nothing can be SIGNED there. The row
    # stays ok (the authority exists and approvals can be answered) while saying
    # where the signing actually happens; the level values are unchanged.
    if fact.get("verify_only") and level in ("operator-presence", "operator-file-only"):
        return _capability_row(
            device_id=member.device_id,
            device_name=peer_label,
            capability=CAPABILITY_OPERATOR_AUTHORITY,
            ok=True,
            detail=(
                f"operator authority is installed on {peer_label}: approvals for "
                "offloaded work can be signed from your devices"
            ),
            source=SOURCE_PEER,
        )
    if level == "operator-presence":
        return _capability_row(
            device_id=member.device_id,
            device_name=peer_label,
            capability=CAPABILITY_OPERATOR_AUTHORITY,
            ok=True,
            detail=f"operator authority is installed on {peer_label}, with a presence check",
            source=SOURCE_PEER,
        )
    if level == "operator-file-only":
        return _capability_row(
            device_id=member.device_id,
            device_name=peer_label,
            capability=CAPABILITY_OPERATOR_AUTHORITY,
            ok=True,
            detail=(
                f"operator authority is installed on {peer_label}, but its key is a 0600 "
                "file: any process running as this user can sign for the operator — "
                "presence is not enforced there"
            ),
            source=SOURCE_PEER,
        )
    if level == "anchor-unpinned":
        code = CODE_ANCHOR_UNPINNED
        staged = ""
    elif level == "unreported":
        code = CODE_UNUSABLE
        staged = ""
    else:
        code = CODE_NOT_INSTALLED
        staged = " (an anchor is staged but not installed)" if fact.get("anchor_installed") else ""
    sentence = (
        f"operator authority is not installed on {peer_label}{staged}"
        + (f" ({reason})" if reason and reason != "ok" else "")
        + ": an approval that needs the operator — a write or command offloaded there — "
        "parks until someone installs it"
    )
    return _capability_row(
        device_id=member.device_id,
        device_name=peer_label,
        capability=CAPABILITY_OPERATOR_AUTHORITY,
        ok=False,
        code=code,
        detail=sentence,
        remedies=[
            # §2.9: a remedy names a PRODUCT action, never a terminal command — and
            # never a surface the reader may not have (design round 1, D1/D2: no
            # ship of a Mesh tab exists until the setup card does, so the interim
            # action is the agent path).
            f"ask Local Operator to set up operator authority on {peer_label} (one "
            "approval and one admin password prompt), then approvals for offloaded work "
            "can be answered from your devices"
        ],
        source=SOURCE_PEER,
    )


class BuildComparison(NamedTuple):
    """``compare_builds``'s answer: the verdict, plus the versions it compared.

    ``state`` is ``equal``/``behind``/``ahead``/``unknown`` — and ``unknown`` covers
    an absent OR unparsable version on either side, never a default: the
    ``build_row`` contract since slice 1 is that an unknown build must not read as
    parity.
    """

    state: str
    peer_version: str
    own_version: str


def compare_builds(peer_build: Any, own_build: Any) -> BuildComparison:
    """Order two build stamps — the ONE version comparison every surface reads.

    Extracted from :func:`build_row` so the ``peers`` row (``cli._peer_line`` and
    the agent digest) can state the same verdict in one segment without a second
    comparison drifting from this one: the same ``update.parse_version`` ordering
    and the same three-valued degradation — a stamp that is absent, or present but
    unparsable, on EITHER side comes back ``unknown``.
    """
    peer_version = (
        _bounded(peer_build.get("version") or "", 40) if isinstance(peer_build, Mapping) else ""
    )
    own_version = (
        _bounded(own_build.get("version") or "", 40) if isinstance(own_build, Mapping) else ""
    )
    if not peer_version:
        return BuildComparison("unknown", peer_version, own_version)
    from local_operator.update import parse_version

    mine = parse_version(own_version)
    theirs = parse_version(peer_version)
    if mine is None or theirs is None:
        return BuildComparison("unknown", peer_version, own_version)
    if theirs == mine:
        return BuildComparison("equal", peer_version, own_version)
    if theirs < mine:
        return BuildComparison("behind", peer_version, own_version)
    return BuildComparison("ahead", peer_version, own_version)


def build_suffix(comparison: BuildComparison) -> str:
    """The reachable row's build segment — ONE spelling for the CLI and the digest.

    ``""`` when nothing is known (the row must render exactly as it always has,
    never a default), the bare version when the parity is not actionable from here,
    and the ``lop-update`` hint ONLY when the peer is behind — that is the case
    whose remedy runs on the peer's side; an ahead peer's remedy would be on THIS
    device and stays ``ready``'s business.
    """
    if comparison.state == "unknown":
        return ""
    if comparison.state == "behind":
        # §2.9 (QA round 1, Q3's disposition): the suffix names the ACTION, not
        # the command — "run `lop-update` there" was the last command-shaped
        # remedy in this report.
        return (
            f"  build {comparison.peer_version} — behind this device "
            f"({comparison.own_version}); ask Local Operator to update it there"
        )
    return f"  build {comparison.peer_version}"


def build_row(
    member: Any,
    *,
    peer_build: Mapping[str, Any],
    own_build: Mapping[str, Any],
    peer_label: str,
) -> dict[str, Any]:
    """(b) Is the peer on the same build? Composed here, works for old peers."""
    comparison = compare_builds(peer_build, own_build)
    peer_version = comparison.peer_version
    own_version = comparison.own_version
    observed = {
        "this": own_version,
        "peer": peer_version,
        "peer_source_ref": _bounded(
            (peer_build.get("source_ref") if isinstance(peer_build, Mapping) else "") or "", 80
        ),
    }
    if not peer_version:
        return _capability_row(
            device_id=member.device_id,
            device_name=peer_label,
            capability=CAPABILITY_BUILD,
            ok=False,
            code=CODE_UNKNOWN,
            detail=(
                f"the build stamp {peer_label} runs did not arrive (it predates build "
                "reporting, or sent none), so build parity is not known"
            ),
            remedies=[f"ask Local Operator to update the build on {peer_label}, then re-check"],
            source=SOURCE_PEER,
            observed=observed,
        )
    if comparison.state == "unknown":
        return _capability_row(
            device_id=member.device_id,
            device_name=peer_label,
            capability=CAPABILITY_BUILD,
            ok=False,
            code=CODE_UNKNOWN,
            detail=(
                f"the build versions are not comparable (this device {own_version or 'unknown'}, "
                f"{peer_label} {peer_version}), so build parity is not known"
            ),
            remedies=[
                "ask Local Operator to update both devices to a comparable build, then " "re-check"
            ],
            source=SOURCE_PEER,
            observed=observed,
        )
    if comparison.state == "equal":
        return _capability_row(
            device_id=member.device_id,
            device_name=peer_label,
            capability=CAPABILITY_BUILD,
            ok=True,
            detail=f"{peer_label} runs the same build as this device ({peer_version})",
            source=SOURCE_PEER,
            observed=observed,
        )
    if comparison.state == "behind":
        return _capability_row(
            device_id=member.device_id,
            device_name=peer_label,
            capability=CAPABILITY_BUILD,
            ok=False,
            code=CODE_BEHIND,
            detail=(
                f"{peer_label} is behind this device: it runs {peer_version} and this device "
                f"runs {own_version} — work offloaded there runs its older build"
            ),
            remedies=[
                f"ask Local Operator to update it there ({peer_label} runs an older "
                "build), then re-check"
            ],
            source=SOURCE_PEER,
            observed=observed,
        )
    return _capability_row(
        device_id=member.device_id,
        device_name=peer_label,
        capability=CAPABILITY_BUILD,
        ok=False,
        code=CODE_AHEAD,
        detail=(
            f"{peer_label} is ahead ({peer_version} > {own_version}) — this side may lack "
            "capabilities the peer expects"
        ),
        remedies=["ask Local Operator to update this device, then re-check"],
        source=SOURCE_PEER,
        observed=observed,
    )


def _ssh_github_clause(facts: Mapping[str, Any], peer_label: str) -> str:
    """The SSH-shell sentence, TRUE FOR THIS PEER (#3075 review R1-m4).

    "No GitHub access by design" holds only when the peer has no gh login of its
    own: a node with ``~/.config/gh/hosts.yml`` carrying an entry gives an SSH
    shell GitHub access through that login. So the strong sentence is stated
    only on the tooling fact's ``has_entry is False``; any other reading says the
    one thing that is always true — the brokered credential is not handed to an
    interactive shell.
    """
    tooling = facts.get("tooling")
    auth = tooling.get("gh_auth") if isinstance(tooling, Mapping) else None
    has_entry = auth.get("has_entry") if isinstance(auth, Mapping) else None
    if has_entry is False:
        return (
            f"An SSH shell on {peer_label} has no GitHub access by design: only "
            "sessions Local Operator launches there get the brokered credential"
        )
    return (
        f"An SSH shell on {peer_label} is not handed the brokered GitHub credential: "
        "only sessions Local Operator launches there get it"
    )


def _github_scope_clause(fact: Mapping[str, Any], peer_label: str, where: str = "") -> str:
    """What a peer-held GitHub credential covers, or an explicit "not knowable".

    Scopes are only knowable for the App arm, whose permissions are fixed
    (:data:`credentials.github.GITHUB_PERMISSIONS`) and narrowed to designated
    repositories. A token or a gh login carries its scopes inside the credential,
    which no report reads — so the sentence says that instead of implying coverage
    the operator would have to discover by failing.

    THREE REPOSITORY CELLS, NOT TWO (review R1-3). ``null`` on the fact is "the
    designated list could not be read there"; ``[]`` is "none is designated", which
    is a mint that REFUSES. Collapsing the first into the second told an operator
    with an unreadable config that their narrowing was empty — a definite claim
    about a file this report never read.
    """
    from local_operator.network.credentials import github as github_mod

    permissions = fact.get("permissions")
    stated = (
        ", ".join(f"{name}: {level}" for name, level in sorted(permissions.items()))
        if isinstance(permissions, Mapping) and permissions
        # The constant, not a second literal: the mint's permissions are one fact
        # owned by ``credentials.github`` (review NIT).
        else ", ".join(
            f"{name}: {level}" for name, level in sorted(github_mod.GITHUB_PERMISSIONS.items())
        )
    )
    if str(fact.get("source") or "") != "app":
        unknown = (
            "this report cannot read the scopes that credential carries, so whether "
            "it covers a push is not knowable from here"
        )
        if "repositories_origin" not in fact:
            return unknown
        # The token arms are narrowed by lop's git helper alone, to the same
        # designation the App would mint for — so the list IS stated, the scopes
        # are not.
        phrase = _designation_phrase(fact, where or peer_label)
        return f"{unknown}; lop's git helper serves it for {phrase}"
    if "repositories_origin" in fact:
        return f"it mints {stated}, narrowed to {_designation_phrase(fact, where or peer_label)}"
    if "repositories" not in fact:
        return f"it mints {stated}; what that mint is narrowed to is not stated here"
    repositories = fact.get("repositories")
    if repositories is None:
        return (
            f"it mints {stated}, but the designated repositories could not be read "
            "there, so what that mint would cover is not known"
        )
    if not repositories:
        return (
            f"it mints {stated}, but no repository is designated there, so a mint "
            "would refuse rather than widen"
        )
    shown = _name_list([str(name) for name in repositories])
    return f"it mints {stated}, narrowed to {shown}, which is what a push and a PR need"


def _designation_phrase(fact: Mapping[str, Any], where: str) -> str:
    """Localized display of existing provenance; never resolve or lend here."""
    from local_operator.network.credentials import github as github_mod

    names = [str(name) for name in (fact.get("repositories") or []) if str(name)]
    try:
        count = int(fact.get("repositories_count") or len(names))
    except (TypeError, ValueError):
        count = len(names)
    origin = str(fact.get("repositories_origin") or "")
    try:
        excluded = int(fact.get("excluded_count") or 0)
    except (TypeError, ValueError):
        excluded = 0
    opted = _github_text(_github_strings.readiness_opted(count=excluded)) if excluded else ""
    error = github_mod.listing_failure_text(str(fact.get("repositories_error") or ""))
    if not count:
        if origin == "unavailable":
            return _github_text(
                _github_strings.readiness_unavailable(failure=f" ({error})" if error else "")
            )
        return _github_text(_github_strings.readiness_empty(opted=opted))
    shown = (
        names
        if count <= 5 and len(names) == count
        else [*names[:5], _github_text(_github_strings.readiness_more(count=count - 5))]
    )
    ago = github_mod.listed_ago(fact.get("repositories_age_s"))
    if origin == "explicit":
        source = _github_text(_github_strings.readiness_explicit(opted=opted))
    elif origin == "last_good":
        source = _github_text(
            _github_strings.readiness_last_good(
                ago=ago, opted=opted, failure=f": {error}" if error else ""
            )
        )
    else:
        source = _github_text(_github_strings.readiness_enumerated(ago=ago, opted=opted))
    # Keep the full-list pointer OUTSIDE the inner group: the surrounding
    # capability clause can add its own parentheses without a doubled close.
    pointer = (
        _github_text(
            _github_strings.readiness_pointer(
                command="lop network credential github repos", owner=where
            )
        )
        if where
        else ""
    )
    return _github_text(
        _github_strings.readiness_list(
            # Keep the conjunction in this owned message. The shared helper
            # remains English-only and is outside this GitHub extraction.
            form="one" if len(shown) == 1 else "other",
            head=", ".join(shown[:-1]),
            last=shown[-1],
            count=count,
            source=source,
            pointer=pointer,
        )
    )


def _github_observed(fact: Any) -> dict[str, Any]:
    """The peer's GitHub ladder answer as a machine field, never as prose.

    ``None`` means "the peer did not say" (an older peer, or one whose secret
    store could not be read) and is deliberately distinct from the empty string,
    which is a peer that answered "no arm". A consumer must never read the
    former as the latter.
    """
    if not isinstance(fact, Mapping):
        return {"source": None}
    return {"source": fact.get("source")}


def _viewer_github_source(viewer: Any) -> tuple[Mapping[str, Any] | None, str]:
    """THIS device's GitHub ladder: ``(fact, source)``, read once per question.

    Shared by the git row (:func:`_github_push_clause`) and the tooling row
    (:func:`_github_push_covered`) so the two cannot disagree about whether this
    device can fund a share it is named the source of (PR #4497 review R1-1: the
    tooling row skipped this read and went green on a share the git row, in the
    same report, said would be refused). ``source`` is a ladder arm, ``""`` when
    the ladder is empty, or :data:`SOURCE_UNKNOWN` when there is no root to read
    (a viewer double, an offline reader) — never a guess.
    """
    own_root = getattr(viewer, "root", None) if viewer is not None else None
    local = github_fact(own_root) if own_root is not None else None
    if not isinstance(local, Mapping):
        return None, SOURCE_UNKNOWN
    return local, str(local.get("source") or "")


def _github_push_clause(
    facts: Mapping[str, Any], *, member: Any, viewer: Any, peer_label: str
) -> str:
    """Which GitHub credential a push on ``peer_label`` would actually use.

    The sentence this replaced said push "is brokered when that device has a
    GitHub credential configured", which is true of two different states with
    different consequences: the peer's OWN copy (or its own gh login) is not
    revoked when a share ends and may not carry the scopes the work needs, while
    a brokered grant is minted per request, narrowed, and revoked with it.
    Reporting the stronger of the two is the lie this function removes
    (2026-11-06).

    Every branch that cannot establish the answer SAYS SO — an older peer that
    sends no ``github`` fact, an unreadable store, an unreadable narrowing list —
    rather than falling back on "brokered".
    """
    from local_operator.network.credentials import github as github_mod

    fact = facts.get("github")
    if not isinstance(fact, Mapping):
        return (
            "whether a push there would use a GitHub credential copied onto that "
            f"device or one brokered from its owner is not knowable from here: "
            f"{peer_label}'s build does not report its GitHub source"
        )
    source = str(fact.get("source") or "")
    if source in (github_mod.SOURCE_UNREADABLE, SOURCE_UNKNOWN):
        return (
            f"{peer_label}'s GitHub source could not be resolved (its secret store "
            "could not be read), so which credential a push there would use is not known"
        )
    if viewer is None:
        # A builder driven without a viewer (a unit double, an offline reader) has
        # not loaded this device's placement documents, so it cannot see a share at
        # all — and must not read that absence as "nobody shares one".
        return (
            "whether a push there would use a GitHub credential copied onto that device "
            "or one brokered from its owner is not knowable here: this report did not "
            "read this device's placement documents"
        )
    # arm -> (the noun the sentence attaches "X's own" / "a copy of Y's" to, the
    # SECRET name a mesh copy of it lands under)
    arms = {
        github_mod.SOURCE_APP: ("App credential", github_mod.APP_SECRET_NAME),
        github_mod.SOURCE_TOKEN: ("GITHUB_TOKEN token", github_mod.TOKEN_SECRET_NAME),
        # gh's login is the device's own by construction: a device-code sign-in on
        # that machine creates it and no share can, so it has no secret name.
        github_mod.SOURCE_GH: ("gh CLI login", ""),
    }
    device_id = str(getattr(member, "device_id", ""))
    placement = viewer.placement(provider=github_mod.GITHUB_KEY) if viewer is not None else {}
    placement = placement if isinstance(placement, Mapping) else {}
    placement_owner = str(placement.get("owner_device") or "")

    def owner_label(device: str) -> str:
        return _owner_label(placement, fallback=device) or device

    if source in arms:
        label, secret_name = arms[source]
        if not secret_name:
            # gh's login is the device's own by construction: a device-code sign-in
            # on that machine creates it and no share can.
            held = f"{peer_label}'s own {label}"
        elif "origin" not in fact:
            # A peer built before the provenance fact: "its own" would be a guess
            # about a store this report cannot see, and a mesh copy of the same
            # token looks identical from here.
            held = f"a {label} on {peer_label} whose provenance this report cannot tell"
        elif isinstance(fact.get("origin"), Mapping):
            # The marker names the DEVICE the copy came from; no name rides it, so
            # the id is what this report can honestly print.
            origin_device = _safe_text(str(fact["origin"].get("owner_device") or ""), limit=80)
            held = (
                f"a copy of {origin_device}'s {label}"
                if origin_device
                else f"{peer_label}'s own {label}"
            )
        else:
            held = f"{peer_label}'s own {label}"
        covered = _github_scope_clause(fact, peer_label)
        return (
            f"a push there uses {held}, not a brokered grant: the mesh does not revoke "
            f"it when a share ends, and {covered}"
        )
    if placement_owner and device_id in _holder_names(placement):
        if placement_owner == str(getattr(viewer, "device_id", "")):
            # THE SHARE MUST BE FUNDED BY THIS DEVICE'S OWN LADDER (review R1-2).
            # The placement says this device is the source; the share path refuses
            # at ``no_source`` when ``github.source_present`` is False, so claiming
            # a grant here without checking the ladder was the same lie the MCP
            # branch had — with a sentence that read MORE confident than before.
            local, source_here = _viewer_github_source(viewer)
            if source_here in (SOURCE_UNKNOWN, github_mod.SOURCE_UNREADABLE):
                return (
                    f"the share for github names this device as {peer_label}'s source, "
                    "but this device's GitHub source could not be resolved, so whether "
                    "that borrow could be served is not known"
                )
            if not source_here:
                return (
                    f"the share for github names this device as {peer_label}'s source, "
                    "but this device holds no GitHub credential to lend: a push there "
                    f"would be refused until one is set up here — {github_mod.no_source_arms()}"
                )
            reason = github_mod.not_lent_reason(source_here, viewer.root if viewer else None)
            if reason:
                return (
                    f"the share for github names this device as {peer_label}'s source, "
                    f"but a push there would be refused. {reason}"
                )
            covered = _github_scope_clause(local or {}, peer_label, "this device")
        else:
            covered = (
                f"what that grant covers is decided on {owner_label(placement_owner)}, "
                "which this report cannot read from here"
            )
        held = fact.get("held")
        if isinstance(held, Mapping):
            from local_operator.network.credentials.mcp_state import held_until_clause

            until = held_until_clause(held.get("until"))
            if until:
                # THE OFFLINE HOLD (2026-11-14): the owner is away and the peer pushes
                # with the grant it lent before it went — until the token's own end
                # when that comes first (an App token lives 1 h), never past 24 h.
                lender = _safe_text(str(held.get("owner_name") or ""), limit=120) or owner_label(
                    placement_owner
                )
                return (
                    f"a push there uses the GitHub grant {lender} lent before it went "
                    f"offline{until}; nothing is renewed until {lender} is back, and {covered}"
                )
        # Since 2026-11-14 a lent grant outlives its 15-minute window while the owner
        # is away (the offline hold), so "revoked when the grant ends" was no longer
        # true; the sentence says what does end it.
        return (
            f"a push there borrows a grant from {owner_label(placement_owner)}: minted "
            f"for that request, kept while {owner_label(placement_owner)} is offline "
            f"until the token ends (at most 24 h), and dropped at once on a panic or a "
            f"share revoke; {covered}"
        )
    if placement_owner:
        return (
            "a GitHub credential is shared in this network, but "
            f"{peer_label} is not among its holders, so a push there would be refused "
            "until its owner shares it: `lop network credential share github --with "
            f"{peer_label}` on the device that holds it"
        )
    return (
        f"{peer_label} holds no GitHub credential and no share of one, so a push "
        "there would be refused: `lop network credential share github --with "
        f"{peer_label}` from a device with a limited GitHub token or a GitHub App, or set "
        "a GitHub credential up there"
    )


def git_row(
    member: Any, facts: Mapping[str, Any], *, peer_label: str, viewer: Any = None
) -> dict[str, Any]:
    """(c) Will offloaded work that commits have an author?"""
    fact = facts.get("git")
    if not isinstance(fact, Mapping):
        return _capability_row(
            device_id=member.device_id,
            device_name=peer_label,
            capability=CAPABILITY_GIT,
            ok=False,
            code=CODE_UNKNOWN,
            detail="the peer's answer did not carry this check",
            source=SOURCE_UNKNOWN,
        )
    # PEER TEXT, SO TERMINAL-SAFE (#3075 review R1-m1 / QA Q2): a `user.name`
    # carrying ESC/BEL reached the terminal raw before this; ``_peer_text``
    # strips control sequences and rejects a non-string.
    name = (_peer_text(fact.get("user_name") or "", 200) or "").strip()
    email = (_peer_text(fact.get("user_email") or "", 200) or "").strip()
    if name and email:
        return _capability_row(
            device_id=member.device_id,
            device_name=peer_label,
            capability=CAPABILITY_GIT,
            ok=True,
            detail=(
                f"{peer_label} commits as {name} <{email}> ("
                + _github_push_clause(facts, member=member, viewer=viewer, peer_label=peer_label)
                + "). "
                # BY DESIGN, SAID WHERE IT IS ASKED (2026-10-28): an operator who
                # SSHed into a node and found `git push` unauthenticated read it as
                # a broken credential. The brokered credential is handed to the
                # sessions the product launches, never to an interactive shell, so
                # the shell's refusal is the design, not a fault.
                + _ssh_github_clause(facts, peer_label)
            ),
            source=SOURCE_PEER,
            observed=_github_observed(facts.get("github")),
        )
    missing = " and ".join(
        label for label, value in (("user.name", name), ("user.email", email)) if not value
    )
    # THE REMEDY IS FILLED WITH THIS DEVICE'S OWN VALUES (design §3): an identity is
    # non-secret, one-time, per-device config, so the suggestion is made
    # copy-pasteable when this device has a value to suggest — verified against the
    # design note, which decided documented one-time setup rather than brokering
    # (brokering would cost a grants store, TTLs and a repair path for something
    # that is not a secret). A value this device lacks keeps the shipped ``"…"``
    # placeholder: inventing one for the peer would be a suggestion that cannot run,
    # and this row stays read-only — it is a suggestion the operator may replace.
    local = git_identity_fact()
    suggested_name = local.get("user_name") or "…"
    suggested_email = local.get("user_email") or "…"
    return _capability_row(
        device_id=member.device_id,
        device_name=peer_label,
        capability=CAPABILITY_GIT,
        ok=False,
        code=CODE_NO_GIT_IDENTITY,
        detail=(
            f"{peer_label} has no git identity ({missing} unresolved in its global "
            "config): offloaded work that commits will fail or commit under the wrong "
            "author"
        ),
        remedies=[
            f"on {peer_label} set its git author name and email (this device suggests "
            f"{suggested_name} <{suggested_email}>)"
        ],
        source=SOURCE_PEER,
    )


def _repository_path_form(path: str) -> str:
    """``path`` without the trailing slashes a person types or a tool appends.

    Comparison only: ``/home/peer/`` and ``/home/peer`` name one directory, and
    ``~/`` and ``~`` name one home. A root keeps its single slash so no path
    ever compares equal to the empty string.
    """
    text = path.strip()
    stripped = text.rstrip("/")
    return stripped or ("/" if text.startswith("/") else "")


def _peer_home_dir(facts: Mapping[str, Any]) -> str:
    """The peer's home directory as its own facts state it, or ``""``.

    A home-relative request can only be checked against the peer's answer by
    resolving it ON THE PEER, and the peer's home is the one thing neither side
    spells out for this purpose: the tooling fact reports ``~/.local/bin`` (the
    directory its PATH remedy names), which is the home's only appearance on the
    wire. A peer that reports no such directory — an older build with no tooling
    fact, or a bin directory this build did not derive from a home — leaves the
    home unknown, and the row then cannot verify a home-relative request at all.
    """
    tooling = facts.get("tooling")
    if not isinstance(tooling, Mapping):
        return ""
    suffix = "/.local/bin"
    local_bin = _repository_path_form(str(tooling.get("local_bin_dir") or ""))
    if not local_bin.endswith(suffix):
        return ""
    home = local_bin[: -len(suffix)]
    return home if home.startswith("/") else ""


def _same_repository_path(requested: str, answered: str, *, peer_home: str = "") -> bool:
    """Whether the peer's answer is about the path the caller named.

    The request may be written the way a person writes it — ``~/local-operator``,
    ``~`` for the device's home, or a path relative to that home — while the peer
    always answers with the absolute path it resolved. A home-relative request is
    therefore matched against THE PEER'S HOME plus the request's own tail, never
    against the answer's tail alone: the tail carries no evidence of the home, so
    a one-component ``~/api`` used to match ``/srv/other/api`` — an ``ok`` about a
    working copy nobody named. ``peer_home`` is what the peer's facts report
    (see :func:`_peer_home_dir`); without it the request cannot be resolved, and
    nothing is claimed to match — a claim this row makes only when it can. An
    absolute request names one path on the peer and is compared exactly.
    """
    want = _repository_path_form(requested)
    have = _repository_path_form(answered)
    if want == have:
        return True
    if not want or want.startswith("/"):
        return False
    home = _repository_path_form(peer_home)
    if not home.startswith("/"):
        return False
    if want == "~":
        return home == have
    tail = want[2:] if want.startswith("~/") else want
    return _repository_path_form(f"{home}/{tail}") == have


def repository_row(
    member: Any,
    facts: Mapping[str, Any],
    *,
    peer_label: str,
    repository: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Does the peer have the working copy an offloaded session would edit?

    ``repository`` is what the CALLER named (``lop network ready
    --repository-path …``).
    The row is about that working copy and no other: with nothing named it says
    so instead of reporting whatever checkout the peer happens to hold — the
    peer's own install directory answered ``ok`` for a question nobody asked,
    which is how a report about repository X came back describing Y.
    """
    fact = facts.get("repository")
    requested_path = str((repository or {}).get("path") or "").strip()
    requested_url = str((repository or {}).get("url") or "").strip()
    if not requested_path and not requested_url:
        # THE QUESTION WAS NOT ASKED, so no answer about the filesystem is
        # rendered — including a peer's own answer, which its build derives
        # from its install and which predates this report's request.
        return _capability_row(
            device_id=member.device_id,
            device_name=peer_label,
            capability=CAPABILITY_REPOSITORY,
            ok=False,
            code=CODE_UNKNOWN,
            detail=(
                "no repository was named for this report, so which working copy "
                f"offloaded work would use on {peer_label} is not known"
            ),
            remedies=[
                "re-check naming the repository: `lop network ready --repository-path "
                "<its path on that device> --repository-url <clone URL>`"
            ],
            source=SOURCE_UNKNOWN,
            observed={"path": "", "state": "unrequested"},
        )
    if not isinstance(fact, Mapping):
        return _capability_row(
            device_id=member.device_id,
            device_name=peer_label,
            capability=CAPABILITY_REPOSITORY,
            ok=False,
            code=CODE_UNKNOWN,
            detail="the peer's answer did not carry this check",
            source=SOURCE_UNKNOWN,
        )
    path = _bounded(fact.get("path") or "", 500)
    url = _bounded(fact.get("url") or "", 500)
    state = str(fact.get("state") or "")
    common = {
        "device_id": member.device_id,
        "device_name": peer_label,
        "capability": CAPABILITY_REPOSITORY,
        "source": SOURCE_PEER,
        "observed": {"path": path, "state": state},
    }
    # A PEER THAT IGNORED THE REQUEST ANSWERS ABOUT ITS OWN DIRECTORY (old
    # builds derived the path from their install). Comparing the two is the only
    # way the caller can tell an answer about ITS repository from an answer
    # about somebody else's: same-shaped row, different question.
    if (
        requested_path
        and path
        and not _same_repository_path(requested_path, path, peer_home=_peer_home_dir(facts))
    ):
        return _capability_row(
            **common,
            ok=False,
            code=CODE_UNKNOWN,
            detail=(
                f"{peer_label} answered about {path}, not the requested "
                f"{requested_path}: nothing here says whether that working copy exists"
            ),
            remedies=[
                "update the build on "
                f"{peer_label}, or check {requested_path} there by hand, then re-check"
            ],
        )
    if state == "checkout" and path:
        return _capability_row(
            **common,
            ok=True,
            detail=(
                f"{peer_label} has a git checkout at {path}: offloaded work has a "
                "working copy there"
            ),
        )
    if state not in ("missing", "not_git_checkout") or not path:
        return _capability_row(
            **common,
            ok=False,
            code=CODE_UNKNOWN,
            detail=(
                "the peer could not identify a repository working copy to check at "
                f"{path or 'the requested path'}"
            ),
            remedies=["re-check with the repository's peer-side path and clone URL"],
        )
    missing = state == "missing"
    detail = (
        f"{peer_label} has no working copy at {path}: offloaded work for that repository "
        "cannot edit or test it there"
        if missing
        else f"{path} on {peer_label} exists but is not a git checkout: offloaded work "
        "does not have the repository's working copy there"
    )
    if url:
        command = shlex.join(["git", "clone", url, path])
        remedy = f"on {peer_label}, run `{command}`, then re-check"
        if not missing:
            remedy = (
                f"on {peer_label}, move the non-checkout directory aside if it holds anything "
                f"to keep, then run `{command}` and re-check"
            )
    else:
        remedy = (
            f"on {peer_label}, provide the repository clone URL, then clone it into {path} "
            "and re-check"
        )
    return _capability_row(
        **common,
        ok=False,
        code=CODE_NO_REPOSITORY if missing else CODE_NOT_GIT_CHECKOUT,
        detail=detail,
        remedies=[remedy],
    )


def mcp_servers_row(member: Any, facts: Mapping[str, Any], *, peer_label: str) -> dict[str, Any]:
    """(d) Does the peer have any user-scope MCP surface at all?"""
    fact = facts.get("mcp")
    if not isinstance(fact, Mapping):
        return _capability_row(
            device_id=member.device_id,
            device_name=peer_label,
            capability=CAPABILITY_MCP_SERVERS,
            ok=False,
            code=CODE_UNKNOWN,
            detail="the peer's answer did not carry this check",
            source=SOURCE_UNKNOWN,
        )
    servers = [row for row in fact.get("servers") or [] if isinstance(row, Mapping)]
    withheld = [str(item) for item in fact.get("withheld") or []]
    config_path = _bounded(fact.get("config_path") or "", 300) or "its mcp.json"
    if servers:
        count = len(servers)
        detail = (
            f"{peer_label} has {count} user-scope MCP "
            f"{'server' if count == 1 else 'servers'} declared in {config_path}"
        )
        if withheld:
            shown = ", ".join(withheld[:5])
            held = len(withheld)
            detail += (
                f" ({held} {'row' if held == 1 else 'rows'} withheld from this report: {shown})"
            )
        return _capability_row(
            device_id=member.device_id,
            device_name=peer_label,
            capability=CAPABILITY_MCP_SERVERS,
            ok=True,
            detail=detail,
            source=SOURCE_PEER,
        )
    detail = (
        f"{peer_label} has no user-scope MCP servers ({config_path} is missing or empty): "
        "work that needs MCP tooling cannot run there"
    )
    if withheld:
        held = len(withheld)
        # Pluralisation, not "row(s)": this is the register a person reads (round
        # 2, D5 — the same class as D4, on the rare branch below it).
        detail += (
            f" ({held} {'row' if held == 1 else 'rows'} withheld from this report "
            "as credential-shaped)"
        )
    return _capability_row(
        device_id=member.device_id,
        device_name=peer_label,
        capability=CAPABILITY_MCP_SERVERS,
        ok=False,
        code=CODE_NO_MCP_SERVERS,
        detail=detail,
        remedies=[
            f"push the MCP server definitions from the device that has them to "
            f"{peer_label} (definitions travel; secret values never do), or add the "
            f"servers on {peer_label} itself"
        ],
        source=SOURCE_PEER,
    )


def _name_list(names: Sequence[str]) -> str:
    """``a``, ``a and b``, ``a, b and c`` — the register the tooling copy reads in."""
    if len(names) == 1:
        return names[0]
    return ", ".join(names[:-1]) + " and " + names[-1]


def _tool_cell(entry: Any) -> tuple[str, str]:
    """``(state, path)`` from one tool's fact cell; anything else is ``unknown``.

    A missing or malformed cell is read as NEITHER ``absent`` (that would send
    the operator to install what may exist) NOR present: ``unknown`` is the
    only claim left standing when the fact cannot be read — the same
    discipline as the tri-state probes it carries.
    """
    if not isinstance(entry, Mapping):
        return "unknown", ""
    state = str(entry.get("state") or "")
    if state not in ("on_path", "off_path", "absent", "unknown"):
        return "unknown", ""
    return state, _bounded(entry.get("path") or "", 300)


def _tooling_install_remedy(
    names: Sequence[str], fact: Mapping[str, Any], *, peer_label: str
) -> str:
    """The command that installs ``names`` ON THE PEER — not a description of one.

    The 2026-11-05 complaint: every tooling remedy read "ask Local Operator to
    install gh, glab, node, npm, make and docker on <peer>", which names neither
    a command nor a way to run one — a reader had to work out the install
    themselves on a machine they were not sitting at. The peer reports which
    package manager it has (:func:`_package_manager_fact`), so the row names
    that device's own one-liner and the tools it covers.

    Several absent tools collapse into ONE command where the manager installs
    them together (``brew install gh glab node``), because that is what a person
    would actually type; ``npm`` rides node's formula, and macOS's ``make``
    belongs to the developer tools rather than the package manager. A peer whose
    manager this build cannot name keeps an honest sentence — the tools, and the
    device to run them on — rather than a command that might not exist there.
    """
    platform = _safe_text(fact.get("platform") or "", limit=40)
    manager = fact.get("package_manager")
    manager_name = (
        _safe_text(manager.get("name") or "", limit=40) if isinstance(manager, Mapping) else ""
    )
    recipe = TOOLING_INSTALL_RECIPES.get((platform, manager_name))
    if not recipe:
        return (
            f"on {peer_label}, install {_name_list(names)} with that device's own package "
            "manager (for example `brew install` on macOS or `sudo apt-get install` on "
            "Debian/Ubuntu), then re-check"
        )
    packages: list[str] = []
    separate: list[str] = []
    unclaimed: list[str] = []
    for name in names:
        package = (recipe.get("packages") or {}).get(name)
        command = (recipe.get("separate") or {}).get(name)
        if package and package not in packages:
            packages.append(package)
        elif command and command not in separate:
            separate.append(command)
        elif not package and not command:
            unclaimed.append(name)
    commands = [str(recipe["template"]).format(packages=" ".join(packages))] if packages else []
    commands.extend(separate)
    if not commands:
        return (
            f"on {peer_label}, install {_name_list(names)} with that device's own package "
            "manager, then re-check"
        )
    sentence = (
        f"on {peer_label}, run `{commands[0]}`"
        + "".join(f", then `{command}`" for command in commands[1:])
        + f" to install {_name_list(names)} there"
    )
    covers = recipe.get("covers") or {}
    shipped = [f"{name} ships with {covers[name]}" for name in names if name in covers]
    if shipped:
        sentence += " (" + "; ".join(shipped) + ")"
    if unclaimed:
        sentence += f"; {_name_list(unclaimed)} needs its own install route there"
    return sentence + ", then re-check"


def _github_push_covered(
    facts: Mapping[str, Any], *, member: Any, viewer: Any
) -> tuple[bool | None, str, str]:
    """Would a push on this peer get a GitHub credential WITHOUT a gh login there?

    Returns ``(covered, how, owner)``. ``covered`` is ``True`` only for a credential
    this report can stand behind, ``False`` for a known gap, ``None`` when a fact it
    needs cannot be read (no viewer, an older peer, an unreadable store). ``how``
    picks the sentence, because the states are different facts: ``"app"``/
    ``"token"`` (the peer's own ladder arm — the git row calls that "not a brokered
    grant", so this row must not call it "granted"), ``"share_here"`` (this device
    is the share's source AND its ladder can fund it), ``"share_elsewhere"``
    (another device is the source; this report cannot read that device's store, so
    it states the share, not that pushes work), ``"unfunded_here"`` /
    ``"unreadable_here"`` (this device is the source but has nothing to lend / its
    ladder cannot be read), or ``""`` (no share for this peer).

    Reads the same facts as :func:`_github_push_clause` — the peer's own ladder,
    the github placement's holders, and (owner = this device) this device's ladder
    via :func:`_viewer_github_source` — so the tooling and git rows of one report
    cannot disagree (PR #4497 review R1-1 / QA Q1).
    """
    from local_operator.network.credentials import github as github_mod

    fact = facts.get("github")
    source = str(fact.get("source") or "") if isinstance(fact, Mapping) else SOURCE_UNKNOWN
    if source in (github_mod.SOURCE_APP, github_mod.SOURCE_TOKEN):
        return True, source, ""
    if viewer is not None:
        placement = viewer.placement(provider=github_mod.GITHUB_KEY)
        placement = placement if isinstance(placement, Mapping) else {}
        placement_owner = str(placement.get("owner_device") or "")
        if placement_owner and str(getattr(member, "device_id", "")) in (_holder_names(placement)):
            owner = _owner_label(placement, fallback=placement_owner) or placement_owner
            if placement_owner != str(getattr(viewer, "device_id", "")):
                return True, "share_elsewhere", owner
            # THE OWNER MUST BE ABLE TO LEND: a share whose source is an empty
            # ladder is refused at ``no_source`` on every borrow, so a holder entry
            # alone is not a credential the peer can use.
            _, source_here = _viewer_github_source(viewer)
            if source_here and source_here not in (SOURCE_UNKNOWN, github_mod.SOURCE_UNREADABLE):
                # A gh login, or a token the last check turned down, funds nothing.
                if github_mod.not_lent_reason(source_here, viewer.root):
                    return False, "unfunded_here", owner
                return True, "share_here", owner
            if not source_here:
                return False, "unfunded_here", owner
            return None, "unreadable_here", owner
    if viewer is None or source in (SOURCE_UNKNOWN, github_mod.SOURCE_UNREADABLE):
        return None, "", ""
    return False, "", ""


def _github_share_remedy(viewer: Any, peer_label: str) -> str:
    """The share verb, addressed to a device the reader can find (design D5).

    "the device that holds a GitHub login" did not say which device; when this
    device's own ladder can lend, the answer is "this device".
    """
    from local_operator.network.credentials import github as github_mod

    _, source_here = _viewer_github_source(viewer)
    where = (
        "on this device"
        if source_here in github_mod.LENDABLE_SOURCES
        else "on a device with a limited GitHub token or a GitHub App"
    )
    return (
        f"{where}, run `lop network credential share github --with {peer_label}` so "
        "pushes and PR writes there get a granted credential"
    )


def tooling_row(
    member: Any, facts: Mapping[str, Any], *, peer_label: str, viewer: Any = None
) -> dict[str, Any]:
    """(g) What command-line tooling would a lane find on this peer?

    The 2026-10-06 request: a lane on cloud-node-1 discovered mid-task that
    node/npm/make/docker were absent and ``gh`` was present but not on PATH and
    not signed in — and the report said nothing about any of it. Three DISTINCT
    remedy-bearing states, kept distinct here because they are different acts:
    an install, a one-line PATH fix, and a sign-in. The row is non-gating
    equipment (``NON_GATING_EQUIPMENT``): a device missing docker is not less
    onboarded, and the missing tool is repaired at its own point of use — the
    lane acquires tooling through the product's console flow, which asks first.
    """
    fact = facts.get("tooling")
    if not isinstance(fact, Mapping):
        return _capability_row(
            device_id=member.device_id,
            device_name=peer_label,
            capability=CAPABILITY_TOOLING,
            ok=False,
            code=CODE_UNKNOWN,
            detail="the peer's answer did not carry this check",
            source=SOURCE_UNKNOWN,
        )
    tools = fact.get("tools")
    tools = tools if isinstance(tools, Mapping) else {}
    cells = {name: _tool_cell(tools.get(name)) for name in TOOLING_TOOLS}
    absent = [name for name in TOOLING_TOOLS if cells[name][0] == "absent"]
    off_path = [name for name in TOOLING_TOOLS if cells[name][0] == "off_path"]
    unknown = [name for name in TOOLING_TOOLS if cells[name][0] == "unknown"]
    # The login question is asked only where a login could be USED: a gh that
    # is absent or unreadable makes "signed in?" moot, and the row already
    # names gh's own state. ``unknown`` covers both a login fact the answer
    # did not carry and an unreadable hosts file — neither may pass as signed in.
    auth = fact.get("gh_auth")
    auth = auth if isinstance(auth, Mapping) else {}
    gh_state = cells["gh"][0]
    login = "moot"
    login_reason = ""
    if gh_state in ("on_path", "off_path"):
        # NIT-1 (review round 1): only a real ``False`` reads "no stored login";
        # None, a missing key, or a malformed value (a skewed peer's shape) is
        # UNKNOWN WITH ITS REASON — a fact that cannot be read is never a claim.
        has_entry = auth.get("has_entry") if auth else None
        if has_entry is True:
            login = "ok"
        elif has_entry is False:
            login = "absent"
        else:
            login = "unknown"
            carried = auth.get("reason") if auth else None
            if isinstance(carried, str) and carried:
                login_reason = _bounded(carried, 80)
            elif auth and "has_entry" in auth:
                login_reason = "the reported value was not a boolean"
            else:
                login_reason = "the answer did not carry the login fact"
    if not absent and not off_path and not unknown and login == "ok":
        return _capability_row(
            device_id=member.device_id,
            device_name=peer_label,
            capability=CAPABILITY_TOOLING,
            ok=True,
            detail=(
                f"{peer_label} has the lane toolchain ({', '.join(TOOLING_TOOLS)}) and a "
                "stored GitHub CLI login"
            ),
            source=SOURCE_PEER,
        )
    clauses: list[str] = []
    if absent:
        # The clause carries the PROBE'S SCOPE, never "not installed" (review
        # round 1, MINOR-1): neither probe sees everywhere (an nvm-managed node
        # off PATH reads absent), so the sentence says where the check looked,
        # and the remedy below covers the installed-but-invisible possibility.
        clauses.append(f"has no {_name_list(absent)} on its PATH or in ~/.local/bin")
    if off_path:
        clauses.append(f"has {_name_list(off_path)} installed but not on its PATH")
    if unknown:
        clauses.append(f"could not complete its tooling check for {_name_list(unknown)}")
    if login == "unknown":
        clause = "could not read its stored GitHub CLI login"
        if login_reason:
            clause += f" ({login_reason})"
        clauses.append(clause)
    # A MISSING gh LOGIN IS NOT AN OUTCOME CLAIM (2026-11-23). Pushes and PR writes
    # there use a GRANTED github credential (GH_TOKEN per command, see the network
    # guide), not the peer's own gh login: live, a session on a node with no gh
    # login read a private repository through `gh api` on the borrowed grant while
    # this row said offloaded work "will fail there". So the login is its own
    # sentence, separate from the tools tail (which is about missing binaries), and
    # it states only facts: the peer has no CLI login of its own, and whether a
    # GitHub credential is shared with it.
    #
    # PR #4497 round 1 (review R1-1/R1-3, QA Q1/Q2, design D3/D4): green only for a
    # credential this report can stand behind, and each green states WHICH one (a
    # share funded here, a share from another device, the peer's own arm) without
    # opening on the missing login as a caveat; a red leads with the real gap.
    from local_operator.network.credentials import github as github_mod

    push_covered: bool | None = None
    push_how = ""
    login_sentence = ""  # standalone sentence (lowercase start unless a label)
    green_clause = ""  # what follows "has the lane toolchain (...); " on a green row
    if login == "absent":
        push_covered, push_how, owner = _github_push_covered(facts, member=member, viewer=viewer)
        no_login = "(its own GitHub CLI login is optional and not set up)"
        if push_how in (github_mod.SOURCE_APP, github_mod.SOURCE_TOKEN):
            arm = "GitHub App credential" if push_how == github_mod.SOURCE_APP else "GITHUB_TOKEN"
            green_clause = (
                f"pushes and PR writes there use the {arm} it holds (no GitHub CLI login "
                "is needed)"
            )
        elif push_how == "share_here":
            green_clause = (
                "pushes and PR writes there use the GitHub credential this device shares "
                "with it (no GitHub CLI login of its own is needed)"
            )
        elif push_how == "share_elsewhere":
            # This device cannot read the owner's store: state the share, not that a
            # push will work (the git row says the same: "decided on <owner>").
            green_clause = (
                f"a GitHub credential is shared with it from {owner} for pushes and PR "
                f"writes (no GitHub CLI login of its own is needed); whether {owner} can "
                "serve it is decided there"
            )
        elif push_how == "unfunded_here":
            login_sentence = (
                f"the share for github names this device as {peer_label}'s source, but "
                "this device holds no GitHub credential to lend, so pushes and PR writes "
                f"there have none to use {no_login}"
            )
        elif push_how == "unreadable_here":
            login_sentence = (
                f"the share for github names this device as {peer_label}'s source, but "
                "this device's GitHub source could not be resolved, so whether pushes and "
                f"PR writes there would get a credential is not known {no_login}"
            )
        elif push_covered is False:
            login_sentence = (
                f"no GitHub credential is shared with {peer_label}, so pushes and PR "
                f"writes there have none to use {no_login}"
            )
        else:
            login_sentence = (
                f"{peer_label} has no GitHub CLI login of its own (optional); this device "
                "cannot tell whether a GitHub credential is shared with it"
            )
        if green_clause and push_covered is True:
            # Follows a sentence about this peer, so "there"/"it" resolve to it.
            login_sentence = green_clause
    if absent or off_path:
        tail = ": offloaded work that needs them will fail there"
    elif unknown or login == "unknown":
        tail = ": whether that would block offloaded work is not known"
    else:
        tail = ""
    if clauses:
        detail = f"{peer_label} " + "; ".join(clauses) + tail
        if login_sentence:
            # A label keeps its own case; a fixed opening word starts the sentence.
            opener = login_sentence
            if not opener.startswith(peer_label):
                opener = opener[:1].upper() + opener[1:]
            detail += f". {opener}"
    else:
        detail = login_sentence
    if not clauses and push_covered is True:
        # Only the optional login is missing and a credential this report can stand
        # behind funds push/PR-write: a clean bill of health, no caveat first.
        return _capability_row(
            device_id=member.device_id,
            device_name=peer_label,
            capability=CAPABILITY_TOOLING,
            ok=True,
            detail=(
                f"{peer_label} has the lane toolchain ({', '.join(TOOLING_TOOLS)}); " + green_clause
            ),
            source=SOURCE_PEER,
            observed={"absent": [], "off_path": [], "unknown": [], "gh_login": login},
        )
    # The code cell picks the FIRST fix in this order — an install, then a PATH
    # fix, then the login, then "could not read" last: a concrete repair a
    # reader can start on outranks a probe that could not answer.
    if absent:
        code = CODE_NOT_INSTALLED
    elif off_path:
        code = CODE_NOT_ON_PATH
    elif login == "absent":
        code = CODE_NOT_AUTHENTICATED
    else:
        code = CODE_UNKNOWN
    remedies: list[str] = []
    if absent:
        remedies.append(_tooling_install_remedy(absent, fact, peer_label=peer_label))
    for name in off_path:
        where = cells[name][1]
        directory = os.path.dirname(where) if where else ""
        remedy = f"on {peer_label}, {name} is installed at {where} but not on its PATH"
        if directory:
            remedy += (
                ": put that directory on the PATH there (`export "
                f'PATH="{directory}:$PATH"` in the shell that runs the work, or the '
                "same line in that device's shell profile)"
            )
        else:
            remedy += ": put its directory on the PATH there"
        remedy += " (work can use that path directly meanwhile)"
        remedies.append(remedy)
    if login == "absent":
        # AFTER the install and PATH fixes (design D1 / QA Q3): a row red for a
        # missing binary leads with the fix for that binary. When the login is the
        # only gap these are the first remedies, so the credential fix leads there.
        if push_how == "unfunded_here":
            # The share already stands; what is missing is something for it to lend.
            remedies.append(
                # The step for what is here now: a first token, or a replacement.
                github_mod.limited_token_step(_viewer_github_source(viewer)[1])
            )
        elif push_how == "unreadable_here":
            remedies.append(
                "check that this device's secret store can be read (its GitHub source "
                "could not be resolved), then re-check"
            )
        elif push_covered is not True:
            remedies.append(_github_share_remedy(viewer, peer_label))
        remedies.append(
            f"optional: on {peer_label}, `gh auth login` gives that device its own GitHub "
            "CLI login; it is not what makes pushes or PR writes work there"
        )
    if unknown or login == "unknown":
        remedies.append(f"check the tooling on {peer_label} and re-check")
    return _capability_row(
        device_id=member.device_id,
        device_name=peer_label,
        capability=CAPABILITY_TOOLING,
        ok=False,
        code=code,
        detail=detail,
        remedies=remedies,
        source=SOURCE_PEER,
        observed={"absent": absent, "off_path": off_path, "unknown": unknown, "gh_login": login},
    )


def browser_fact() -> dict[str, Any]:
    """This device's browser hosting, as facts (see ``node_host.browser_fact``).

    Lazy import and a defensive wrapper: the readiness op must answer even if the
    browser module cannot load, and an unreadable fact says ``unknown``.
    """
    try:
        from local_operator.browser_bridge.node_host import browser_fact as _fact

        return _fact()
    except Exception as error:  # noqa: BLE001 - a fact that cannot be read says so
        return {"host": "unknown", "error": str(error)[:200]}


def browser_row(member: Any, facts: Mapping[str, Any], *, peer_label: str) -> dict[str, Any]:
    """(l) Would a session offloaded to this peer get a ``browser`` tool?

    Non-gating equipment (``NON_GATING_EQUIPMENT``). Four readings:

    * ``n/a`` — a user's desktop app or extension serves this device; the
      node-managed browser is never installed on a user's machine;
    * ``ok`` — the node-managed Chrome unit is active, the bridge daemon healthy
      and the extension paired;
    * ``warn`` not installed — the remedy names the command AND that it needs
      the operator's authorisation (installing software on a node is theirs to
      decide, so the row never reads as an instruction to go and do it);
    * ``warn`` installed but unusable (unit down, daemon down, unpaired) — the
      remedy is ``--repair``, which re-applies only what is no longer in place.
    """
    fact = facts.get("browser")
    if not isinstance(fact, Mapping):
        # Worded like the neighbouring rows for a missing fact (tooling,
        # operator_authority): every 0.102.x peer DOES answer readiness and
        # simply predates this one check, so "predates readiness reporting"
        # was untrue of it (round 1, U6). The update remedy stays.
        return _capability_row(
            device_id=member.device_id,
            device_name=peer_label,
            capability=CAPABILITY_BROWSER,
            ok=False,
            code=CODE_UNKNOWN,
            detail="the peer's answer did not carry this check",
            remedies=[f"update lop on {peer_label}, then re-check"],
            source=SOURCE_UNKNOWN,
        )
    host = str(fact.get("host") or "")
    # Every n/a detail below states WHY without repeating "n/a": the state
    # column already prints it (round 1, U10).
    if host == "user":
        return _capability_row(
            device_id=member.device_id,
            device_name=peer_label,
            capability=CAPABILITY_BROWSER,
            ok=True,
            detail=(
                f"a user's browser host (desktop app or extension) serves {peer_label}; "
                "the node-managed browser is for headless nodes only"
            ),
            source=SOURCE_PEER,
            observed={"not_applicable": True, "host": "user"},
        )
    if host in ("unsupported_platform", "unsupported_distro"):
        # A host setup would refuse reads n/a, never "not installed": that
        # row's remedy is the very command that refuses (round 1, R1-6).
        if host == "unsupported_distro":
            detail = (
                f"the node-managed browser needs a dnf/rpm distribution, and {peer_label} "
                "is not one"
            )
        else:
            platform_name = _safe_text(str(fact.get("platform") or "not Linux x86_64"), limit=60)
            detail = (
                f"the node-managed browser supports Linux x86_64 only, and {peer_label} is "
                f"{platform_name}; other devices use the extension or the desktop app"
            )
        return _capability_row(
            device_id=member.device_id,
            device_name=peer_label,
            capability=CAPABILITY_BROWSER,
            ok=True,
            detail=detail,
            source=SOURCE_PEER,
            observed={"not_applicable": True, "host": host},
        )
    if host == "node":
        unit_active = bool(fact.get("unit_active"))
        daemon_healthy = bool(fact.get("daemon_healthy"))
        paired = bool(fact.get("paired"))
        observed = {
            "host": "node",
            "unit_active": unit_active,
            "unit_state": str(fact.get("unit_state") or ""),
            "daemon_healthy": daemon_healthy,
            "paired": paired,
        }
        chrome = str(fact.get("chrome_version") or "").removeprefix("Google ").strip()
        extension = str(fact.get("extension_version") or "")
        if unit_active and daemon_healthy and paired and fact.get("operator_key_held_locally"):
            # Usable, but no PERSON can approve a new site here (review R2-3):
            # the node holds its operator key, so a signature could come from
            # the agent itself, and the browser tool refuses to raise cards.
            return _capability_row(
                device_id=member.device_id,
                device_name=peer_label,
                capability=CAPABILITY_BROWSER,
                ok=False,
                code=CODE_UNUSABLE,
                detail=(
                    f"{chrome or 'Chrome'} (node-managed, headless) works, but {peer_label} "
                    "holds the operator key's private half, so no one can approve new "
                    "sites there"
                ),
                remedies=[
                    f"remove the operator key file from {peer_label} (it belongs on the "
                    "operator's own computer), then run `lop browser setup --node --repair "
                    f"--authorised-by '<who, when>'` on {peer_label}"
                ],
                source=SOURCE_PEER,
                observed={**observed, "operator_key_held_locally": True},
            )
        if unit_active and daemon_healthy and paired:
            return _capability_row(
                device_id=member.device_id,
                device_name=peer_label,
                capability=CAPABILITY_BROWSER,
                ok=True,
                detail=(
                    f"{chrome or 'Chrome'} (node-managed, headless), extension {extension} paired"
                ),
                source=SOURCE_PEER,
                observed=observed,
            )
        problems: list[str] = []
        if not unit_active:
            problems.append(f"its Chrome unit is {observed['unit_state'] or 'not active'}")
        if not daemon_healthy:
            problems.append("its browser bridge daemon is not answering")
        if not paired:
            problems.append("its extension is not paired")
        return _capability_row(
            device_id=member.device_id,
            device_name=peer_label,
            capability=CAPABILITY_BROWSER,
            ok=False,
            code=CODE_UNUSABLE,
            detail=(
                f"{peer_label} has the node-managed browser installed but unusable: "
                + "; ".join(problems)
                + ": sessions there have no browser tool"
            ),
            remedies=[
                f"on {peer_label}: "
                "`lop browser setup --node --repair --authorised-by '<who, when>'`"
            ],
            source=SOURCE_PEER,
            observed=observed,
        )
    if host == "none":
        return _capability_row(
            device_id=member.device_id,
            device_name=peer_label,
            capability=CAPABILITY_BROWSER,
            ok=False,
            code=CODE_NOT_INSTALLED,
            detail=f"sessions on {peer_label} have no browser tool",
            remedies=[
                f"on {peer_label}: `lop browser setup --node --authorised-by '<who, when>'` "
                "(operator authorisation required; guide://browser 'Headless nodes')"
            ],
            source=SOURCE_PEER,
            observed={"host": "none"},
        )
    return _capability_row(
        device_id=member.device_id,
        device_name=peer_label,
        capability=CAPABILITY_BROWSER,
        ok=False,
        code=CODE_UNKNOWN,
        detail=(
            f"{peer_label} could not read its browser hosting "
            f"({fact.get('error') or 'no answer'})"
        ),
        remedies=[f"on {peer_label}: run `lop browser setup --node --dry-run` and re-check"],
        source=SOURCE_PEER,
        observed={"host": host or "unknown"},
    )


def _peer_too_old_rows_for(member: Any, capability: str) -> dict[str, Any]:
    """The ``peer_too_old`` row for ONE capability a peer's answer lacked."""
    for row in _peer_too_old_rows(member):
        if row["capability"] == capability:
            return row
    raise ValueError(capability)  # pragma: no cover - capability is in PEER_SIDE_CHECKS


def _holder_names(placement: Mapping[str, Any]) -> list[str]:
    names: list[str] = []
    for row in placement.get("holders") or []:
        if isinstance(row, Mapping) and row.get("device"):
            names.append(str(row["device"]))
    return names


def _owner_label(placement: Mapping[str, Any], *, fallback: str = "") -> str:
    # A name another device chose (it rides the placement document): through the
    # shape guard like every other carried string (round 1, MINOR-2).
    return (
        _safe_text(
            str(placement.get("owner_device_name") or "")
            or str(placement.get("owner_device") or ""),
            limit=120,
        )
        or fallback
    )


def _observation_failure(observation: Mapping[str, Any]) -> str:
    """The rendered sentence for a refused borrow memory, or ``""``.

    ``render_broker_error`` is the credentials slice's ONE sentence builder for
    a refused grant, so the observation's wording cannot drift from what the
    operator reads when the same refusal happens for real.
    """
    status = str(observation.get("status") or "")
    if status not in ("owner_offline", "grant_invalid"):
        return ""
    from local_operator.network.credentials.messages import render_broker_error
    from local_operator.network.credentials.types import BrokerError

    last_seen_s: float | None = None
    stamp = observation.get("last_grant_at")
    try:
        if stamp:
            last_seen_s = max(0.0, time.time() - float(stamp))
    except (TypeError, ValueError):
        last_seen_s = None
    error = BrokerError(
        code=status,
        message=_bounded(observation.get("reason") or "", 200),
        owner_device=_bounded(observation.get("owner_device") or "", 80),
        owner_device_name="",
    )
    return render_broker_error(
        error,
        owner_name=str(observation.get("owner_device") or "the owner device"),
        last_seen_s=last_seen_s,
    )


def _model_choice_remedy(peer_label: str) -> str:
    """Offer only a remedy supported by the peer's observed credential state.

    Readiness cannot distinguish a deliberately withheld credential from one not
    shared yet, so it must not re-offer sharing. The peer payload also has no
    alternative-provider inventory: keep the selector as a placeholder rather
    than inventing an example the peer may be unable to serve.
    """
    return (
        f"create with --model <provider>/<model-id> naming a provider {peer_label} " "holds instead"
    )


def model_credential_row(
    member: Any,
    facts: Mapping[str, Any],
    *,
    viewer: Viewer,
    peer_label: str,
) -> dict[str, Any]:
    """(e) Can the peer's default model be served — own login or a borrow?

    THIS ROW PREDICTS THE CREATE PREFLIGHT (``relay._model_credential_refusal``),
    which refuses ``model_credential_missing`` before minting anything when a
    create without ``--model`` resolves to a default the peer cannot serve. Two
    things kept the row from saying so: it demanded a login for a keyless default
    the create accepts, and its negative sentences named a provider, never the
    peer's DEFAULT or the refusal the operator would actually meet. A peer that
    publishes ``credential_required`` gets both; an older peer's facts lack it and
    keep the legacy sentences byte-for-byte (nothing about them is inferred).

    Deliberately NOT changed: an unreadable store stays UNKNOWN. The create treats
    "cannot tell" as no accusation, which is not proof the default is servable.
    No decline is asserted either — no decision is persisted to read one from, so
    a missing holder is reported as the fact it is, with a model-choice remedy
    and never a re-offer of the share.
    """
    raw_model = facts.get("default_model")
    # Normalize once so the framing below retains a Mapping type. Missing or
    # malformed facts still take the legacy path: an empty mapping is unresolved.
    model: Mapping[str, Any] = raw_model if isinstance(raw_model, Mapping) else {}
    framed = bool(model.get("resolved")) and isinstance(model.get("credential_required"), bool)
    if framed and model.get("credential_required") is False:
        pair = _default_pair(model)
        return _capability_row(
            device_id=member.device_id,
            device_name=peer_label,
            capability=CAPABILITY_MODEL_CREDENTIAL,
            ok=True,
            detail=f"{peer_label}'s default model {pair} needs no credential",
            source=SOURCE_PEER,
        )
    row = _model_credential_verdict(member, facts, viewer=viewer, peer_label=peer_label)
    if framed and not row["ok"] and row.get("code") in (CODE_NOT_SHARED, CODE_NO_CREDENTIAL):
        # The default is the subject, the refusal is the consequence, and the first
        # remedy changes the DEFAULT — the thing that is wrong. Sharing is never
        # offered (a withheld credential may be deliberate, and nothing persisted
        # says otherwise), and no config is written by a report.
        row["detail"] = (
            f"{peer_label}'s default model {_default_pair(model)} cannot be served "
            f"({row['detail']}); a create there without --model is refused"
        )
        row["remedies"] = [
            f"set {peer_label}'s default to a model it holds (`/model default` in its "
            "window), or " + str(row["remedies"][0])
        ]
    return row


def model_switch_row(
    member: Any,
    facts: Mapping[str, Any],
    *,
    viewer: Viewer,
    peer_label: str,
    network_id: str,
) -> dict[str, Any] | None:
    """(j) Would a ``/model`` switch to openai on this peer be refused for scope?

    Predicts ``shared_catalogue._share``'s strict refusal, and only it: the peer
    reports that its openai catalogue is answered by a borrow
    (``openai_catalogue == "borrows"`` — the gate's own first rungs, so a local
    login, env/stored key or local-only mark yields no row), and THIS device's
    document for the peer's network holds it at SESSION scope. Only the OWNER can
    widen a share, so the row is emitted only when the viewer owns the entry in
    that network — the network the printed command names (MINOR-3: an owner in
    several networks must not read another network's entry). ``None`` (no row)
    everywhere else, including an older peer that does not report the fact. It
    never offers a share the operator has not made; it names the widening of one
    that exists, as a decision, and writes nothing.
    """
    if not network_id or not getattr(viewer, "device_id", ""):
        return None
    if facts.get("openai_catalogue") != "borrows":
        return None
    own = viewer.placement(provider="openai", network_id=network_id)
    if str(own.get("owner_device") or "") != viewer.device_id:
        return None
    holder = next(
        (
            row
            for row in own.get("holders") or []
            if isinstance(row, Mapping) and row.get("device") == member.device_id
        ),
        None,
    )
    if holder is None or holder.get("scope") == "device":
        return None
    from local_operator.providers.shared_catalogue import device_scope_share_command

    command = device_scope_share_command(member.device_id, network_id)
    return _capability_row(
        device_id=member.device_id,
        device_name=peer_label,
        capability=CAPABILITY_MODEL_SWITCH,
        ok=False,
        code=CODE_SESSION_SCOPED_SHARE,
        detail=(
            f"model switching on {peer_label} needs a device-scoped share of openai: "
            f"it borrows openai from this device per session, so turns run but a "
            f"`/model openai/...` switch there is refused"
        ),
        remedies=[
            f"to allow it (your decision: it lends openai to every session on "
            f"{peer_label}), run on this device: `{command}`"
        ],
        source=SOURCE_LOCAL,
    )


def _default_pair(model: Mapping[str, Any]) -> str:
    hosting = _bounded(model.get("hosting") or "", 120)
    name = _bounded(model.get("model_name") or "", 200)
    return f"{hosting}/{name}" if name else hosting


def _model_credential_verdict(
    member: Any,
    facts: Mapping[str, Any],
    *,
    viewer: Viewer,
    peer_label: str,
) -> dict[str, Any]:
    """The provider-level verdict chain :func:`model_credential_row` frames."""
    model = facts.get("default_model")
    if not isinstance(model, Mapping):
        return _capability_row(
            device_id=member.device_id,
            device_name=peer_label,
            capability=CAPABILITY_MODEL_CREDENTIAL,
            ok=False,
            code=CODE_UNKNOWN,
            detail="the peer's answer did not carry this check",
            source=SOURCE_UNKNOWN,
        )
    hosting = _bounded(model.get("hosting") or "", 120)
    resolved = bool(model.get("resolved"))
    if not hosting or not resolved:
        reason = _bounded(model.get("reason") or "", 200)
        if reason.startswith("its config could not be read"):
            sentence = (
                f"{peer_label}'s config could not be read, so its default model is "
                "unknown — work offloaded there cannot start"
            )
        else:
            sentence = (
                f"{peer_label} has no default model configured"
                + (f" ({reason})" if reason else "")
                + ": work offloaded there cannot start"
            )
        return _capability_row(
            device_id=member.device_id,
            device_name=peer_label,
            capability=CAPABILITY_MODEL_CREDENTIAL,
            ok=False,
            code=CODE_NOT_CONFIGURED,
            detail=sentence,
            remedies=[
                "set the peer's default (`/model default` in its window, or "
                "`local-operator config edit model_name <model>` there), then sign in "
                "to its provider on the peer"
            ],
            source=SOURCE_PEER,
        )
    provider = _bounded(facts.get("provider") or hosting, 120)
    held = facts.get("has_local")
    placement = facts.get("credential_placement")
    placement = placement if isinstance(placement, Mapping) else {}
    observation = placement.get("observation")
    observation = observation if isinstance(observation, Mapping) else {}
    if held is True:
        return _capability_row(
            device_id=member.device_id,
            device_name=peer_label,
            capability=CAPABILITY_MODEL_CREDENTIAL,
            ok=True,
            detail=f"{peer_label} serves {provider} from its own login",
            source=SOURCE_PEER,
        )
    owner = str(placement.get("owner_device") or "")
    peer_is_holder = member.device_id in _holder_names(placement)
    if owner and peer_is_holder:
        # A real observation failure is more specific than store uncertainty and
        # must keep its established precedence. A definite local row above still
        # outranks it: that row is positive proof the peer can serve itself.
        observed_failure = _observation_failure(observation)
        if observed_failure:
            return _capability_row(
                device_id=member.device_id,
                device_name=peer_label,
                capability=CAPABILITY_MODEL_CREDENTIAL,
                ok=False,
                code=CODE_OBSERVED_FAILURE,
                detail=(
                    f"the credential {peer_label} would borrow for {provider} is not "
                    f"reachable. {observed_failure}"
                ),
                remedies=[
                    f"re-check after the owner is reachable, or sign in to {provider} on "
                    f"{peer_label}"
                ],
                source=SOURCE_PEER,
            )
    # Placement is only a borrow ROUTE, not proof that the peer's store is
    # readable. Unknown follows an observed failure but precedes every ok route.
    if held is None:
        return _capability_row(
            device_id=member.device_id,
            device_name=peer_label,
            capability=CAPABILITY_MODEL_CREDENTIAL,
            ok=False,
            code=CODE_UNKNOWN,
            detail=(
                "a credential store could not be read (this side or the peer's), so "
                "whether this provider can be served is not known"
            ),
            remedies=[f"check the credential store on {peer_label} and here, then re-check"],
            source=SOURCE_UNKNOWN,
        )
    if owner and owner == member.device_id:
        # The placement says the PEER owns this key, yet no local row was found
        # on it (``held`` is not True, or this branch was reached first). The
        # two documents disagree; report the disagreement rather than pick one.
        return _capability_row(
            device_id=member.device_id,
            device_name=peer_label,
            capability=CAPABILITY_MODEL_CREDENTIAL,
            ok=False,
            code=CODE_UNKNOWN,
            detail=(
                f"the placement entry for {provider} names {peer_label} as its owner, but "
                "no credential row was found there — the two do not agree yet"
            ),
            remedies=[f"sign in to {provider} on {peer_label} and re-check"],
            source=SOURCE_PEER,
        )
    if owner and peer_is_holder:
        if owner == viewer.device_id:
            return _capability_row(
                device_id=member.device_id,
                device_name=peer_label,
                capability=CAPABILITY_MODEL_CREDENTIAL,
                ok=True,
                detail=(
                    f"{peer_label} borrows {provider} from this device (a grant is issued "
                    "per request; nothing to copy)"
                ),
                source=SOURCE_PEER,
            )
        return _capability_row(
            device_id=member.device_id,
            device_name=peer_label,
            capability=CAPABILITY_MODEL_CREDENTIAL,
            ok=True,
            detail=(
                f"{peer_label} borrows {provider} from "
                f"{_owner_label(placement, fallback='another device')} (not verified from here)"
            ),
            source=SOURCE_PEER,
        )
    if owner and not peer_is_holder:
        return _capability_row(
            device_id=member.device_id,
            device_name=peer_label,
            capability=CAPABILITY_MODEL_CREDENTIAL,
            ok=False,
            code=CODE_NOT_SHARED,
            detail=(
                f"{provider} is shared in this network, but {peer_label} is not among its "
                "holders: a borrow there would be refused"
            ),
            remedies=[_model_choice_remedy(peer_label)],
            source=SOURCE_PEER,
        )
    mine = viewer.provider_rows(provider)
    if mine:
        # A SHARE THIS DEVICE ALREADY MADE IS NOT "NOT SHARED". ``pull_placement``
        # is paid on an explicit act (``lop network credentials``, client.py's
        # own docstring), never on the provider path — so a peer that has not
        # pulled yet answers with an EMPTY placement, and a report that stopped
        # here would (a) deny a share that is on the books on THIS device and
        # (b) send the operator to repeat a command that already ran. Read this
        # device's own document: a peer that is a holder THERE is missing the
        # pull, not the share.
        own_entry = viewer.placement(provider=provider)
        if member.device_id in _holder_names(own_entry):
            return _capability_row(
                device_id=member.device_id,
                device_name=peer_label,
                capability=CAPABILITY_MODEL_CREDENTIAL,
                ok=False,
                code=CODE_NOT_SHARED,
                detail=(
                    f"the share for {provider} is on this network's books, but {peer_label} "
                    "has not pulled the placement yet: nothing would reach it until it does"
                ),
                remedies=[
                    f"pull the placement on {peer_label} (it pulls the share), then re-check"
                ],
                source=SOURCE_LOCAL,
            )
        return _capability_row(
            device_id=member.device_id,
            device_name=peer_label,
            capability=CAPABILITY_MODEL_CREDENTIAL,
            ok=False,
            code=CODE_NOT_SHARED,
            detail=(
                f"this device is signed in to {provider} but does not share it with "
                f"{peer_label}, so nothing would reach it"
            ),
            remedies=[_model_choice_remedy(peer_label)],
            source=SOURCE_LOCAL,
        )
    if mine is None:
        return _capability_row(
            device_id=member.device_id,
            device_name=peer_label,
            capability=CAPABILITY_MODEL_CREDENTIAL,
            ok=False,
            code=CODE_UNKNOWN,
            detail=(
                "a credential store could not be read (this side or the peer's), so "
                "whether this provider can be served is not known"
            ),
            remedies=[f"check the credential store on {peer_label} and here, then re-check"],
            source=SOURCE_UNKNOWN,
        )
    return _capability_row(
        device_id=member.device_id,
        device_name=peer_label,
        capability=CAPABILITY_MODEL_CREDENTIAL,
        ok=False,
        code=CODE_NO_CREDENTIAL,
        detail=(
            f"neither {peer_label} nor this device holds a credential for {provider}: "
            "offloaded work on that model cannot start"
        ),
        remedies=[
            f"{_model_choice_remedy(peer_label)}, or sign in to {provider} on "
            f"{peer_label} to use its own account"
        ],
        source=SOURCE_LOCAL,
    )


def mcp_credential_rows(
    member: Any,
    facts: Mapping[str, Any],
    *,
    viewer: Viewer,
    peer_label: str,
    viewer_label: str = "",
) -> list[dict[str, Any]]:
    """(f) Per user-scope server: does the peer hold what it needs to run it?

    HTTP/SSE keeps its existing login/placement verdict (byte-identical rows).
    A stdio server used to be skipped; its credential question is the references
    in its spawn environment, so it now gets a row driven by the peer's own ref
    states: all set is a pass; a missing name that has a placement entry is a
    copy that has not arrived; a missing name with no entry has no source here.
    """
    fact = facts.get("mcp")
    if not isinstance(fact, Mapping):
        return []
    rows: list[dict[str, Any]] = []
    for server in fact.get("servers") or []:
        if not isinstance(server, Mapping):
            continue
        transport = str(server.get("transport") or "")
        url = _bounded(server.get("url") or "", 300)
        name = _bounded(server.get("name") or "", 120) or url
        if not name:
            continue
        literals = [
            row
            for row in server.get("literal_keys") or []
            if isinstance(row, Mapping) and row.get("has_value")
        ]
        # AN HTTP/SSE SERVER WHOSE CREDENTIAL IS A LITERAL IS NOT A LOGIN CASE.
        # The motivating static-header shape (slack's Authorization) has no auth
        # block and no login row; sending it to "sign in here first" is a repair
        # dead end when the operator already holds the value. Dispatch it through
        # the same literal-aware row as stdio. A server with an auth block or an
        # existing login keeps the login copy: literal handling must not hide a
        # separate OAuth failure.
        literal_only = bool(literals) and not server.get("refs")
        # A header-reference server with no login share anywhere is a ref question
        # (see ``mcp_header_ref_server`` for why "anywhere" is the boundary).
        shared = bool(
            server.get("has_placement")
            or server.get("auth_evidence")
            or (url and viewer.placement(mcp_url=url).get("owner_device"))
        )
        if (
            transport not in ("http", "sse")
            or (
                literal_only
                and server.get("has_row") is not True
                and not server.get("auth_declared")
            )
            or mcp_header_ref_server(server, shared=shared)
        ):
            row = _mcp_ref_row(
                member,
                name=name,
                server=server,
                viewer=viewer,
                peer_label=peer_label,
            )
            if row is not None:
                rows.append(row)
            continue
        if not url:
            continue
        row = _mcp_credential_row(
            member,
            url=url,
            name=name,
            server=server,
            viewer=viewer,
            peer_label=peer_label,
            viewer_label=viewer_label,
        )
        if isinstance(server.get("auth_diagnostics"), Mapping):
            row["observed"] = {
                **(row.get("observed") or {}),
                "auth_diagnostics": dict(server["auth_diagnostics"]),
                # WHOSE STORE (2026-11-23): these diagnostics describe the PEER's
                # own login (``server`` is an entry of the peer's ``mcp`` fact), not
                # this device's. On a borrow they read "no usable grant" by design;
                # naming the device stops a reader taking them as the owner's.
                "auth_diagnostics_device": str(member.device_id),
            }
        rows.append(row)
    return rows


_mcp_ref_copy = tr("network.readiness")


def _mcp_ref_row(
    member: Any,
    *,
    name: str,
    server: Mapping[str, Any],
    viewer: Viewer,
    peer_label: str,
) -> dict[str, Any] | None:
    """A non-login server's row: does the PEER report its credential refs present?

    Covers stdio and the HTTP/SSE literal-only shape. Three cases, in the order
    the operator can act on them: no references but a literal binding (a
    credential that can NEVER travel until it is adopted — the pre-fix state, now
    named instead of silently absent); no references and no literal (no question
    to answer, so no vacuous ``ok`` row); references, whose ``set`` state is
    three-valued (``None`` = the peer's store could not be read) and where
    anything but a definite ``True`` is reported as missing, the same closed
    direction the rest of this module takes.
    """
    refs = [
        ref
        for ref in server.get("refs") or []
        if isinstance(ref, Mapping) and str(ref.get("id") or "")
    ]
    if not refs:
        literals = [
            row
            for row in server.get("literal_keys") or []
            if isinstance(row, Mapping) and row.get("has_value")
        ]
        if not literals:
            return None
        bindings = [
            f"{_bounded(row.get('field') or '', 20)}.{_bounded(row.get('key') or '', 120)}"
            for row in literals
        ]
        return _capability_row(
            device_id=member.device_id,
            device_name=peer_label,
            capability=CAPABILITY_MCP_CREDENTIAL,
            ok=False,
            code=CODE_NO_CREDENTIAL,
            detail=(
                f"{name} on {peer_label} still holds its credentials as literal "
                f"values ({', '.join(bindings)}); they never travel over the mesh"
            ),
            remedies=[
                f"run lop network mcp credentials --adopt on {peer_label}, then "
                f"lop network mcp credentials --repair on {peer_label} to deliver it to members"
            ],
            source=SOURCE_PEER,
            observed={"server": name, "literal_keys": bindings},
        )
    names = [str(ref.get("id")) for ref in refs]
    missing = [str(ref.get("id")) for ref in refs if ref.get("set") is not True]
    observed = {"server": name, "refs": names}
    if not missing:
        evidence_row = _mcp_ref_evidence_row(
            member, name=name, refs=refs, peer_label=peer_label, observed=observed
        )
        if evidence_row is not None:
            return evidence_row
        return _mcp_ref_present_row(member, name=name, peer_label=peer_label, observed=observed)
    shown = ", ".join(_bounded(item, 120) for item in missing)
    lookup = getattr(viewer, "secret_placement", None)
    shared = False
    if callable(lookup):
        for ref_name in missing:
            entry: Any = lookup(ref_name) or {}
            holders = {
                str(holder.get("device") or "")
                for holder in entry.get("holders") or []
                if isinstance(holder, Mapping)
            }
            # A share that does not LIST the peer will never reach it: reporting
            # "not synced yet" there would send the operator to wait for a copy
            # nobody granted. Only a real holder row takes the copy branch.
            if member.device_id in holders:
                shared = True
                break
    if shared:
        return _capability_row(
            device_id=member.device_id,
            device_name=peer_label,
            capability=CAPABILITY_MCP_CREDENTIAL,
            ok=False,
            code=CODE_NOT_SHARED,
            detail=(
                f"the referenced credentials for {name} ({shown}) are shared in this "
                f"network but have not reached {peer_label}"
            ),
            remedies=[
                "run lop network mcp credentials --repair on the owner, then wait for "
                "the next sync"
            ],
            source=SOURCE_PEER,
            observed=observed,
        )
    return _capability_row(
        device_id=member.device_id,
        device_name=peer_label,
        capability=CAPABILITY_MCP_CREDENTIAL,
        ok=False,
        code=CODE_NO_CREDENTIAL,
        detail=f"{peer_label} has no credential for {shown} referenced by {name}",
        remedies=[f"set {shown} on {peer_label}, or share it from the owner"],
        source=SOURCE_PEER,
        observed=observed,
    )


_RefReading = tuple[str, Mapping[str, Any], dict[str, Any]]


def _mcp_ref_present_row(
    member: Any, *, name: str, peer_label: str, observed: dict[str, Any]
) -> dict[str, Any]:
    """The #5020 presence-only row: every ref resolves, usability unverified."""
    return _capability_row(
        device_id=member.device_id,
        device_name=peer_label,
        capability=CAPABILITY_MCP_CREDENTIAL,
        ok=True,
        # The fact reports presence; it is not proof of usable credentials.
        detail=_mcp_ref_copy(
            network_readiness.mcp_references_present(server=name, peer=peer_label)
        ),
        source=SOURCE_PEER,
        observed=observed,
    )


def _mcp_ref_evidence_row(
    member: Any,
    *,
    name: str,
    refs: list[Mapping[str, Any]],
    peer_label: str,
    observed: dict[str, Any],
) -> dict[str, Any] | None:
    """The all-refs-present row, read against the peer's recorded sync outcomes.

    WHY (2026-12-18): ``set is True`` only says the name resolves in the peer's
    store. When the peer's own durable evidence (``refs[].evidence``, value-free,
    attached by ``_server_refs``) says the OWNER refused the last sync of that
    shared secret, the presence-only green was a false pass: an offload would be
    handed a server whose credential the owner has withdrawn or rejected.

    CLOSED DIRECTION: any refusal makes the row ``ok=False`` /
    ``observed_failure``, however old; a recorded refusal never reads as usable.
    STALE IS NOT A VERDICT: past :data:`AUTH_EVIDENCE_FRESH_S` (or undated, or
    stamped too far ahead) the sentence says when it was last refused and that it
    may be out of date, and the remedy is the member-side retry that rewrites the
    row, the same split ``_mcp_credential_row`` makes for an owner's login. A
    ``synced`` record only dates the presence row ("last accepted"); it is not
    proof the MCP server accepts the value, so the copy says that too.

    ``None`` when no ref carries a refusal or a synced record: the caller then
    renders today's presence-only row byte-identically (owner-offline and held
    records are absences, not answers).

    ALL OR NOTHING FOR "ACCEPTED" (review round 1, M-1/D1): the accepted sentence
    dates the server's references as a whole, so it is used only when EVERY ref
    has a ``synced`` record. One synced ref beside one with no outcome (or an
    owner-absent/held record) is the #5020 presence-only sentence, unchanged —
    the partial readings ride only in the additive ``observed.ref_evidence``.

    OUT OF REACH (review round 3, R3-M1/D7): a refusal the peer flags
    ``retry_here: False`` was recorded in a network its pulls do not act in, so
    the row stays red in every freshness arm and its remedy says plainly that no
    retry or re-share in this version can reach it; the stale/undated detail
    drops "try the sync again". Fresh keeps its definite detail.
    """
    readings: list[_RefReading] = []
    for ref in refs:
        evidence = ref.get("evidence")
        if isinstance(evidence, Mapping) and _evidence_text(evidence, "state"):
            readings.append(
                (
                    str(ref.get("id")),
                    evidence,
                    auth_evidence_observed(evidence.get("at")),
                )
            )
    refused = [row for row in readings if ref_evidence_refused(row[1])]
    accepted = [row for row in readings if _evidence_text(row[1], "state") == "synced"]
    if not refused and not accepted:
        return None
    observed = {
        **observed,
        # Additive: the per-ref reading behind the sentence, from the same
        # ``auth_evidence_observed`` call, so --json and ``detail`` cannot disagree.
        "ref_evidence": [
            {
                "id": _bounded(ref_id, 120),
                "state": _bounded(_evidence_text(evidence, "state"), 20),
                "code": _bounded(_evidence_text(evidence, "code"), 64),
                "at_utc": seen["at_utc"],
                "age_s": seen["age_s"],
                "fresh": seen["fresh"],
            }
            for ref_id, evidence, seen in readings
        ],
    }
    if not refused and len(accepted) < len(refs):
        # Mixed: some ref has no accepted record, so nothing dates the server's
        # references as a whole — presence-only sentence, readings kept in --json.
        return _mcp_ref_present_row(member, name=name, peer_label=peer_label, observed=observed)

    def owners(chosen: list[_RefReading]) -> str:
        labels: list[str] = []
        for _ref_id, evidence, _seen in chosen:
            label = _bounded(_evidence_text(evidence, "owner_name"), 120) or _bounded(
                _evidence_text(evidence, "owner_device"), 80
            )
            if label and label not in labels:
                labels.append(label)
        return ", ".join(labels) or "the owner"

    def newest(chosen: list[_RefReading]) -> dict[str, Any]:
        # The most recent dated observation speaks for the group; an undated one
        # only when none is dated.
        dated = [seen for _r, _e, seen in chosen if seen["age_s"] is not None]
        return min(dated, key=lambda seen: seen["age_s"]) if dated else chosen[0][2]

    def oldest(chosen: list[_RefReading]) -> dict[str, Any]:
        # THE ACCEPTED GROUP IS ONLY AS CURRENT AS ITS OLDEST READING (review
        # round 2, D5): "last accepted 1 min ago" over a ref last synced 3 h ago
        # dropped that ref's "may be out of date" hedge. Any undated reading makes
        # the whole group undated — its age is unknown, so the group's is too.
        if any(seen["age_s"] is None for _r, _e, seen in chosen):
            return next(seen for _r, _e, seen in chosen if seen["age_s"] is None)
        return max((seen for _r, _e, seen in chosen), key=lambda seen: seen["age_s"])

    def ref_list(chosen: list[_RefReading]) -> str:
        return ", ".join(_bounded(ref_id, 120) for ref_id, _e, _s in chosen)

    def stuck(chosen: list[_RefReading]) -> list[_RefReading]:
        # A refusal recorded OUTSIDE the network this peer pulls through (review
        # round 3, R3-M1/D7). ``is False`` only: an absent flag (an older peer)
        # or a non-bool from a peer's hand-edited file is "unknown", and keeps
        # the remedy that peer always got.
        return [row for row in chosen if row[1].get("retry_here") is False]

    def other_network_remedy(chosen: list[_RefReading]) -> str:
        # HONESTY OVER A FALSE REMEDY: neither the member ``--repair`` nor an
        # owner re-share can reach a refusal recorded in a network the peer does
        # not pull through (the wire cannot name a network), so say that rather
        # than prescribing a step that provably leaves the row red.
        return _mcp_ref_copy(
            network_readiness.mcp_ref_other_network_remedy(
                peer=peer_label, refs=ref_list(chosen), owner=owners(chosen)
            )
        )

    if refused:
        fresh = [row for row in refused if row[2]["fresh"]]
        remedies: list[str] = []
        if fresh:
            owner = owners(fresh)
            detail = _mcp_ref_copy(
                network_readiness.mcp_ref_refused(
                    peer=peer_label,
                    refs=ref_list(fresh),
                    server=name,
                    owner=owner,
                    when=newest(fresh)["phrase"],
                )
            )
            # The definite detail stands whichever network the refusal is in; only
            # the remedy depends on whether a retry can reach it.
            blocked = stuck(fresh)
            reachable = [row for row in fresh if row[1].get("retry_here") is not False]
            if reachable:
                remedies.append(
                    _mcp_ref_copy(
                        network_readiness.mcp_ref_refused_remedy(
                            owner=owners(reachable), refs=ref_list(reachable), peer=peer_label
                        )
                    )
                )
            if blocked:
                remedies.append(other_network_remedy(blocked))
        else:
            owner = owners(refused)
            seen = newest(refused)
            blocked = stuck(refused)
            if len(blocked) == len(refused):
                # Every refusal is out of reach: the hedged detail must not end in
                # "try the sync again", which nothing on either device can do.
                message = (
                    network_readiness.mcp_ref_refused_other_network(
                        peer=peer_label,
                        refs=ref_list(refused),
                        server=name,
                        owner=owner,
                        when=seen["phrase"],
                    )
                    if seen["phrase"]
                    else network_readiness.mcp_ref_refused_other_network_undated(
                        peer=peer_label, refs=ref_list(refused), server=name, owner=owner
                    )
                )
            else:
                message = (
                    network_readiness.mcp_ref_refused_stale(
                        peer=peer_label,
                        refs=ref_list(refused),
                        server=name,
                        owner=owner,
                        when=seen["phrase"],
                    )
                    if seen["phrase"]
                    else network_readiness.mcp_ref_refused_undated(
                        peer=peer_label, refs=ref_list(refused), server=name, owner=owner
                    )
                )
                # Some refusal IS in the pull network, so the retry can act on it.
                remedies.append(
                    _mcp_ref_copy(network_readiness.mcp_ref_retry_remedy(peer=peer_label))
                )
            detail = _mcp_ref_copy(message)
            if blocked:
                remedies.append(other_network_remedy(blocked))
        return _capability_row(
            device_id=member.device_id,
            device_name=peer_label,
            capability=CAPABILITY_MCP_CREDENTIAL,
            ok=False,
            code=CODE_OBSERVED_FAILURE,
            detail=detail,
            remedies=remedies,
            source=SOURCE_PEER,
            observed=observed,
        )
    owner = owners(accepted)
    seen = oldest(accepted)
    shown = ref_list(accepted)
    if not seen["phrase"]:
        accepted_message = network_readiness.mcp_references_accepted_undated(
            server=name, peer=peer_label, refs=shown, owner=owner
        )
    elif seen["fresh"]:
        accepted_message = network_readiness.mcp_references_accepted(
            server=name, peer=peer_label, refs=shown, owner=owner, when=seen["phrase"]
        )
    else:
        accepted_message = network_readiness.mcp_references_accepted_stale(
            server=name, peer=peer_label, refs=shown, owner=owner, when=seen["phrase"]
        )
    return _capability_row(
        device_id=member.device_id,
        device_name=peer_label,
        capability=CAPABILITY_MCP_CREDENTIAL,
        ok=True,
        detail=_mcp_ref_copy(accepted_message),
        source=SOURCE_PEER,
        observed=observed,
    )


#: How long a recorded owner refusal (``auth_evidence`` state ``expired``) may be
#: presented as the CURRENT state of the owner's login, in seconds.
#:
#: WHY A BOUND AT ALL (2026-11-23): an evidence row is rewritten only by the next
#: borrow attempt — ``mcp_state.clear`` has no caller and ``retire_held`` touches
#: ``held`` rows only — so a refusal recorded once stays on the books however the
#: owner's login changes afterwards. Live on v0.112.5, ``ready`` printed
#: "<owner>: sign in again" from a 54-minute-old ``interactive_required`` row while
#: that owner's own MCP client was authenticating to the same server.
#:
#: WHY THIS VALUE: the refusal asks the owner for an interactive sign-in, and
#: ``mcp.auth.INTERACTIVE_GRANT_TIMEOUT_S`` (600 s) bounds how long such a sign-in
#: runs before it completes or is abandoned; 900 s is that window plus margin. It
#: is derived from that constant, not from a measured re-auth distribution — none
#: is recorded.
#:
#: EACH SIDE: at or under the bound the row keeps the definite "sign in again" verdict
#: (dated). Over it — or with no recorded time — the row stays ``ok=False`` with the
#: same ``observed_failure`` code (a failed validation NEVER reads as ``synced``),
#: but the sentence says when the last attempt was refused and sends the operator to
#: re-try the borrow before signing in again.
#: Mirror of ``mcp.auth.INTERACTIVE_GRANT_TIMEOUT_S`` (review R1-4), pinned equal by
#: ``test_fresh_window_is_derived_from_the_interactive_grant_timeout``. Not imported:
#: ``mcp.auth`` pulls ~160 modules (measured 0.16 s) that every readiness import
#: would then pay, and this file imports ``mcp.auth`` lazily everywhere else.
_INTERACTIVE_GRANT_TIMEOUT_S = 600.0
AUTH_EVIDENCE_FRESH_S = _INTERACTIVE_GRANT_TIMEOUT_S + 300.0

#: How far AHEAD of this device's clock a peer's stamp may sit and still be read as
#: skew (PR #4497 review R1-2). ``at`` is written with the PEER's clock; clamping
#: any negative age to zero let a peer running days fast keep a refusal "fresh"
#: ("under a minute ago") indefinitely — the stale-refusal bug again. Five minutes
#: covers ordinary NTP drift; anything further ahead is not a time this report can
#: date, so it takes the same UNDATED path as a missing stamp.
AUTH_EVIDENCE_FUTURE_SKEW_S = 300.0


def auth_evidence_observed(at: Any, *, now: float | None = None) -> dict[str, Any]:
    """When an evidence row was observed: one reading for the sentence AND ``--json``.

    Returns ``at_utc`` (ISO-8601 UTC, ``None`` when unrecorded), ``age_s`` (whole
    seconds, ``None`` when unrecorded), ``fresh`` (inside
    :data:`AUTH_EVIDENCE_FRESH_S`) and ``phrase`` ("16:45 UTC, 54 min ago"). The
    CLI renders ``detail`` and ``--json`` carries the same ``detail`` plus these
    fields, so both readers get one computation and cannot disagree.

    ``at`` is the PEER's clock and ``now`` this device's: a small negative age is
    skew, clamped to zero rather than reported as a future observation. A stamp more
    than :data:`AUTH_EVIDENCE_FUTURE_SKEW_S` ahead is undated: ``None``/``None``/
    ``False``/``""``, the same reading as no stamp at all (and ``null`` for both
    JSON fields, design D6, so a reader checks for "unknown" one way).
    """
    from local_operator.network.credentials.types import peer_number

    undated: dict[str, Any] = {"at_utc": None, "age_s": None, "fresh": False, "phrase": ""}
    stamp = peer_number(at, default=0)
    if stamp <= 0:
        return undated
    current = time.time() if now is None else now
    if stamp - current > AUTH_EVIDENCE_FUTURE_SKEW_S:
        return undated
    age = max(0, int(current - stamp))
    if age < 60:
        ago = "under a minute ago"
    elif age < 3600:
        ago = f"{age // 60} min ago"
    elif age < 48 * 3600:
        ago = f"{age // 3600} h ago"
    else:
        ago = f"{age // 86400} d ago"
    # The clock time alone is ambiguous past a day, so older rows carry the date.
    clock = time.strftime("%H:%M UTC" if age < 86400 else "%Y-%m-%d %H:%M UTC", time.gmtime(stamp))
    return {
        "at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(stamp)),
        "age_s": age,
        "fresh": age <= AUTH_EVIDENCE_FRESH_S,
        "phrase": f"{clock}, {ago}",
    }


def _mcp_credential_row(
    member: Any,
    *,
    url: str,
    name: str,
    server: Mapping[str, Any],
    viewer: Viewer,
    peer_label: str,
    viewer_label: str = "",
) -> dict[str, Any]:
    # THE NAME MUST BE ONE **THIS DEVICE** RESOLVES (review/QA round 2). ``name`` is
    # the PEER's label for the server — its placement or mcp fact — and the command
    # is typed HERE: a peer calling it ``notion`` while this device calls it
    # ``notion-work`` produced a command this device answers with "not configured",
    # and a viewer with no ``mcp.json`` at all emitted a name out of the peer's book.
    # The name therefore comes from the viewer's OWN config file, the same read the
    # share verb and the ledger make; when this device has no entry for the URL, the
    # clause's no-command placeholder is the truthful answer.
    viewer_root = getattr(viewer, "root", None)
    login_name = mcp_server_name_for_url(viewer_root, url) if isinstance(viewer_root, Path) else ""
    # A row without a grant the runtime would use is NO row: the runtime goes
    # straight to the borrow, so the verdict must reach the holder/borrow branch
    # below instead of telling the operator to sign in on this peer.
    has_row = mcp_server_login_here(server)
    diagnostics = server.get("auth_diagnostics")
    placement = viewer.placement(mcp_url=url)
    owner = str(placement.get("owner_device") or "")
    # A TOMBSTONED LOCAL LOGIN WITH NO SHARE IS STILL A LOCAL REPAIR (review round
    # 1, m1). The runtime will not use a dead row, so with a share it borrows and
    # the row must reach the borrow branch below. With NO share there is nothing
    # to borrow, and the device demonstrably had a login: the definite "sign in
    # again on <peer>" is the truth, not the hedged "if it needs a sign-in" copy.
    dead_unshared = (
        isinstance(diagnostics, Mapping)
        and server.get("has_row") is True
        and diagnostics.get("access_state") == "dead"
        and not owner
        and not server.get("has_placement")
    )
    local_unavailable = (
        isinstance(diagnostics, Mapping)
        and (has_row is True or dead_unshared)
        and diagnostics.get("sharing_mode") == "unavailable"
    )
    peer_is_holder = member.device_id in _holder_names(placement)
    evidence = server.get("auth_evidence")
    evidence = evidence if isinstance(evidence, Mapping) else {}
    evidence_owner = str(evidence.get("owner_device") or "")
    owner_evidence_is_newer = True
    if local_unavailable:
        assert isinstance(diagnostics, Mapping)  # narrowed by local_unavailable
        from local_operator.network.credentials.types import peer_number

        # A local grant is the runtime's first rung. Only a refusal observed
        # AFTER its current chain began may supersede it; an older refusal, a
        # tie, or missing timing keeps the repair on this device. Refresh
        # rotations carry the chain stamp, so this compares grant identity, not
        # the last metadata write.
        evidence_at = peer_number(evidence.get("at"), default=0)
        local_grant_at = peer_number(diagnostics.get("grant_chain_at"), default=0)
        owner_evidence_is_newer = (
            evidence_at > 0 and local_grant_at > 0 and evidence_at > local_grant_at
        )
    current_owner_evidence = (
        bool(owner)
        and peer_is_holder
        and server.get("has_placement") is True
        and evidence_owner == owner
        and owner_evidence_is_newer
        and (local_unavailable or has_row is False)
    )
    if current_owner_evidence and evidence.get("state") == "expired":
        # This is an OBSERVED owner refusal, not an inference from a copied row
        # or an expiry stamp. The session warning already names this device; the
        # readiness detail and its remedy must send the operator to that same one.
        owner_label = _bounded(evidence.get("owner_name") or "", 120) or _owner_label(
            placement, fallback=owner
        )
        seen = auth_evidence_observed(evidence.get("at"))
        observed = {
            "server": name,
            "url": url,
            "auth_evidence": dict(evidence),
            # Additive (2026-11-23): the observation time a JSON reader needs to
            # tell a recent refusal from a recorded one; same reading as ``detail``.
            "auth_evidence_at": seen["at_utc"],
            "auth_evidence_age_s": seen["age_s"],
            "auth_evidence_fresh": seen["fresh"],
        }
        if seen["fresh"]:
            # Today's sentence, unchanged up to "until then" (other surfaces and
            # tests match "<owner>: sign in again"), dated at the end.
            detail = (
                f"{owner_label}: sign in again — {peer_label} cannot borrow the login "
                f"for {name} ({url}) until then (refusal observed {seen['phrase']})"
            )
            remedies: tuple[str, ...] = (f"sign in again on {owner_label}",)
        else:
            # STALE OR UNDATED: still a failure (never ``synced``), but the last
            # recorded answer is not a live verdict on the owner's login. Only a
            # new borrow rewrites the row, so the remedy is the member-side repair
            # that makes one (``--repair`` borrows once and records its answer).
            when = f"at {seen['phrase']}" if seen["phrase"] else "at a time that was not recorded"
            # ONE ask (design D2): "re-check" read as re-running `ready`, which
            # returns this same row; only a new borrow (the remedy's --repair)
            # rewrites it.
            detail = (
                f"{peer_label}'s last borrow of the login for {name} ({url}) from "
                f"{owner_label} was refused {when}, which may be out of date; try the "
                f"borrow again before anyone signs in on {owner_label}"
            )
            remedies = (
                f"on {peer_label}, run `lop network mcp credentials --repair` to try the "
                f"borrow again; sign in again on {owner_label} only if it is refused again",
            )
        return _capability_row(
            device_id=member.device_id,
            device_name=peer_label,
            capability=CAPABILITY_MCP_CREDENTIAL,
            ok=False,
            code=CODE_OBSERVED_FAILURE,
            detail=detail,
            remedies=remedies,
            source=SOURCE_PEER,
            observed=observed,
        )
    if current_owner_evidence and evidence.get("state") == "held":
        # THE OFFLINE HOLD FOR MCP (2026-11-14, "Yes, GitHub and MCP"): the owner is
        # away and the peer serves the access token it lent before it went, until the
        # row's ``until`` — the token's own end when that comes first, so a 1 h MCP
        # token never reads as a 24 h hold. Same sentence shape as the model row's
        # ``held_offline`` reading (``selected_model_row``). Past its end the row is
        # not usable any more and falls through to the branches below.
        from local_operator.network.credentials.mcp_state import held_until_clause

        until = held_until_clause(evidence.get("until"))
        if until:
            owner_label = _bounded(evidence.get("owner_name") or "", 120) or _owner_label(
                placement, fallback=owner
            )
            return _capability_row(
                device_id=member.device_id,
                device_name=peer_label,
                capability=CAPABILITY_MCP_CREDENTIAL,
                ok=True,
                code=CODE_HELD_OFFLINE,
                detail=(
                    f"{peer_label} is using the {name} sign-in {owner_label} lent before "
                    f"it went offline{until}; nothing is renewed until {owner_label} is back"
                ),
                remedies=(
                    f"continue on {peer_label}; reconnect {owner_label} before then, or "
                    f"sign in to {name} on {peer_label} to stop depending on it",
                ),
                source=SOURCE_PEER,
                observed={"server": name, "url": url, "auth_evidence": dict(evidence)},
            )
    if local_unavailable:
        # A usable-but-unavailable grant (expired with no refresh, or a live
        # unconfirmed send) is still the runtime's local rung, and a tombstoned
        # one counts here only when nothing is shared (``dead_unshared``). Without
        # current owner-expiry evidence this is a LOCAL repair, and both
        # sentences must name the same device. A tombstoned row WITH a share is
        # not here: the runtime borrows, so the borrow branch answers it.
        assert isinstance(diagnostics, Mapping)  # narrowed by local_unavailable
        return _capability_row(
            device_id=member.device_id,
            device_name=peer_label,
            capability=CAPABILITY_MCP_CREDENTIAL,
            ok=False,
            code=CODE_LOCAL_GRANT_UNAVAILABLE,
            detail=(
                f"{peer_label}'s stored login for {name} ({url}) is unavailable; "
                f"sign in again on {peer_label}"
            ),
            remedies=(f"sign in again on {peer_label}",),
            source=SOURCE_PEER,
            observed={
                "server": name,
                "url": url,
                "auth_diagnostics": dict(diagnostics),
                "auth_diagnostics_device": str(member.device_id),
            },
        )
    if has_row is True:
        return _capability_row(
            device_id=member.device_id,
            device_name=peer_label,
            capability=CAPABILITY_MCP_CREDENTIAL,
            ok=True,
            detail=f"{peer_label} holds its own login for {name} ({url})",
            source=SOURCE_PEER,
            observed={"server": name, "url": url},
        )
    # As with the provider row, placement cannot substitute for a readable
    # peer store. Check its tri-state fact before any self-borrow shortcut.
    if has_row is None:
        return _capability_row(
            device_id=member.device_id,
            device_name=peer_label,
            capability=CAPABILITY_MCP_CREDENTIAL,
            ok=False,
            code=CODE_UNKNOWN,
            detail=(
                f"{peer_label}'s credential store could not be read, so whether it holds "
                f"a login for {name} is not known"
            ),
            remedies=[f"check the credential store on {peer_label}, then re-check"],
            source=SOURCE_UNKNOWN,
            observed={"server": name, "url": url},
        )
    if owner and owner == member.device_id:
        # An owner cannot issue its promised grant without the local row. This
        # must precede the generic holder success when the owner is also listed
        # as a holder; only a positively read row above proves the self-serve.
        return _capability_row(
            device_id=member.device_id,
            device_name=peer_label,
            capability=CAPABILITY_MCP_CREDENTIAL,
            ok=False,
            code=CODE_UNKNOWN,
            detail=(
                f"the placement entry for {name} names {peer_label} as its owner, but "
                "no credential row was found there — the two do not agree yet"
            ),
            remedies=[f"sign in to {name} on {peer_label}, then re-check"],
            source=SOURCE_PEER,
            observed={"server": name, "url": url},
        )
    if owner and peer_is_holder:
        # THE PULL GAP, per server: this device's own document says the peer is a
        # holder, but the peer's OWN answer says it has no placement entry for
        # the url — the share has not reached it yet, and a borrow there would
        # find nothing until it pulls. Both halves are observed facts; the row
        # reports the gap rather than either half's comfortable reading.
        if not server.get("has_placement"):
            return _capability_row(
                device_id=member.device_id,
                device_name=peer_label,
                capability=CAPABILITY_MCP_CREDENTIAL,
                ok=False,
                code=CODE_NOT_SHARED,
                detail=(
                    f"the login for {name} is shared with {peer_label} on this device's "
                    "books, but it has not pulled the placement yet: nothing would reach "
                    "it until it does"
                ),
                remedies=[
                    f"pull the placement on {peer_label} (it pulls the share), then re-check"
                ],
                source=SOURCE_LOCAL,
                observed={"server": name, "url": url},
            )
        if owner == viewer.device_id:
            # A SHARE ON THE BOOKS IS NOT A CREDENTIAL IN THE STORE (2026-11-06).
            # The device the placement names as the owner is the device that must
            # SERVE the borrow, and the serve path refuses at ``no_local_credential``
            # when ``credentials.offers.credential_here`` — the read below, the same
            # store and the same ``holds_grant`` predicate — finds nothing to lend.
            # Deriving the verdict from the placement alone therefore promised a
            # borrow this device cannot fund: a re-authentication through the UI has
            # been observed to leave the row the share path reads in ``absent``, while
            # the placement still named this device the owner and the peer a holder.
            served = viewer.holds_mcp_login(url)
            if served is None:
                return _capability_row(
                    device_id=member.device_id,
                    device_name=peer_label,
                    capability=CAPABILITY_MCP_CREDENTIAL,
                    ok=False,
                    code=CODE_UNKNOWN,
                    detail=(
                        f"the share for {name} names this device as {peer_label}'s "
                        "source, but this device's credential store could not be read, "
                        "so whether it still holds a login to serve is not known"
                    ),
                    remedies=["check the credential store on this device, then re-check"],
                    source=SOURCE_UNKNOWN,
                    observed={"server": name, "url": url, "shareable_here": None},
                )
            if served is False:
                return _capability_row(
                    device_id=member.device_id,
                    device_name=peer_label,
                    capability=CAPABILITY_MCP_CREDENTIAL,
                    ok=False,
                    code=CODE_NO_CREDENTIAL,
                    detail=(
                        f"the share for {name} names this device as {peer_label}'s "
                        f"source, but this device's store holds no MCP login for {url}: "
                        "a borrow there would be refused, so nothing can be served "
                        "until this device signs in"
                    ),
                    remedies=[
                        f"{mcp_login_remedy(url, name=login_name)} — the share already "
                        "stands, and the borrow serves it once this device holds the login"
                    ],
                    source=SOURCE_LOCAL,
                    observed={"server": name, "url": url, "shareable_here": False},
                )
            usable_lookup = getattr(viewer, "mcp_login_usable", None)
            # THIS device's own usability (tri-state; ``None`` = not readable or a
            # viewer without the probe). Carried in ``observed`` because the row also
            # carries the PEER's ``auth_diagnostics`` (see ``mcp_credential_rows``),
            # which on a healthy borrow say ``usable_grant: false`` — the borrower
            # has no login of its own. Without this field a JSON reader saw only that
            # and read the green owner row as contradicting itself (2026-11-23).
            local_usable = usable_lookup(url) if callable(usable_lookup) else None
            local_usable = local_usable if isinstance(local_usable, bool) else None
            if local_usable is False:
                # Shareable and served, but tombstoned: ``holds_grant`` keeps it on
                # the share path deliberately, and a borrower's own request comes
                # back with the repair sentence. Say that here rather than a green
                # row over a grant that is already dead.
                return _capability_row(
                    device_id=member.device_id,
                    device_name=peer_label,
                    capability=CAPABILITY_MCP_CREDENTIAL,
                    ok=False,
                    code=CODE_LOCAL_GRANT_UNAVAILABLE,
                    detail=(
                        f"this device's login for {name} is the source {peer_label} "
                        "borrows, but it is no longer valid: every borrow would tell "
                        f"{peer_label} to sign in again here"
                    ),
                    remedies=[
                        f"{mcp_dead_login_remedy(name=login_name)}; the share stays in place, "
                        "so the borrow works again once this device does"
                    ],
                    source=SOURCE_LOCAL,
                    observed={
                        "server": name,
                        "url": url,
                        "shareable_here": True,
                        "local_grant_usable": False,
                    },
                )
            return _capability_row(
                device_id=member.device_id,
                device_name=peer_label,
                capability=CAPABILITY_MCP_CREDENTIAL,
                ok=True,
                detail=(
                    f"this device holds a shareable login for {name} and shares it "
                    f"with {peer_label}: a grant is issued per request, so nothing is "
                    "copied and the borrow revokes with it"
                ),
                source=SOURCE_LOCAL,
                observed={
                    "server": name,
                    "url": url,
                    "shareable_here": True,
                    "local_grant_usable": local_usable,
                },
            )
        return _capability_row(
            device_id=member.device_id,
            device_name=peer_label,
            capability=CAPABILITY_MCP_CREDENTIAL,
            ok=True,
            detail=(
                f"{peer_label} borrows the login for {name} from "
                f"{_owner_label(placement, fallback='another device')} (not verified from here)"
            ),
            source=SOURCE_PEER,
            observed={"server": name, "url": url},
        )
    if owner and not peer_is_holder:
        owner_label = _owner_label(placement, fallback="the device that owns the login")
        share = mcp_share_command(url, peer_label)
        return _capability_row(
            device_id=member.device_id,
            device_name=peer_label,
            capability=CAPABILITY_MCP_CREDENTIAL,
            ok=False,
            code=CODE_NOT_SHARED,
            detail=(
                f"a login for {name} is shared in this network, but {peer_label} is not "
                "among its holders: a borrow there would be refused"
            ),
            remedies=[
                (
                    f"on {viewer_label or 'this device'}, run `{share}` — the login is held "
                    f"here, so the share runs here, not on {peer_label}"
                    if owner == viewer.device_id
                    else (
                        f"on {owner_label} (which holds the login for {name}), run `{share}` "
                        f"— the share runs where the login is, not on {peer_label}"
                    )
                )
            ],
            source=SOURCE_PEER,
            observed={"server": name, "url": url},
        )
    mine = viewer.holds_mcp_login(url)
    usable_lookup = getattr(viewer, "mcp_login_usable", None)
    if mine and callable(usable_lookup) and usable_lookup(url) is False:
        # A TOMBSTONED login here (review round 2, m1): still shareable on purpose,
        # but "holds a login … share it" promised a working borrow. Same sentence
        # the ledger and the share receipt print.
        return _capability_row(
            device_id=member.device_id,
            device_name=peer_label,
            capability=CAPABILITY_MCP_CREDENTIAL,
            ok=False,
            code=CODE_NOT_SHARED,
            detail=(
                f"this device's login for {name} is no longer valid and is not shared "
                f"with {peer_label}"
            ),
            remedies=[
                f"{mcp_dead_login_remedy(name=login_name)}, then on "
                f"{viewer_label or 'this device'} run `{mcp_share_command(url, peer_label)}` "
                "(the share runs where the login is, "
                f"not on {peer_label})"
            ],
            source=SOURCE_LOCAL,
            observed={"server": name, "url": url},
        )
    if mine:
        return _capability_row(
            device_id=member.device_id,
            device_name=peer_label,
            capability=CAPABILITY_MCP_CREDENTIAL,
            ok=False,
            code=CODE_NOT_SHARED,
            detail=(
                f"this device holds a login for {name} but does not share it with "
                f"{peer_label}, so nothing would reach it"
            ),
            remedies=[
                f"on {viewer_label or 'this device'}, run "
                f"`{mcp_share_command(url, peer_label)}` — the login is held here, so the "
                f"share runs here, not on {peer_label}"
            ],
            source=SOURCE_LOCAL,
            observed={"server": name, "url": url},
        )
    if mine is None:
        # ``None`` is not an empty viewer store. Keep the no-placement fallback
        # tri-state too, or an open-WAL/corrupt login gets a sign-in-first remedy.
        return _capability_row(
            device_id=member.device_id,
            device_name=peer_label,
            capability=CAPABILITY_MCP_CREDENTIAL,
            ok=False,
            code=CODE_UNKNOWN,
            detail=(
                "this device's credential store could not be read, so whether it holds "
                f"a login for {name} ({url}) is not known"
            ),
            remedies=["check the credential store on this device, then re-check"],
            source=SOURCE_UNKNOWN,
            observed={"server": name, "url": url},
        )
    if server.get("auth_declared"):
        return _capability_row(
            device_id=member.device_id,
            device_name=peer_label,
            capability=CAPABILITY_MCP_CREDENTIAL,
            ok=False,
            code=CODE_NO_CREDENTIAL,
            detail=(
                f"this device has no MCP login for {url}; "
                f"{mcp_login_remedy(url, name=login_name)}"
            ),
            remedies=[
                f"{mcp_login_remedy(url, name=login_name)}, then on "
                f"{viewer_label or 'this device'} run `{mcp_share_command(url, peer_label)}` "
                "(the share runs where the login is, "
                f"not on {peer_label})"
            ],
            source=SOURCE_LOCAL,
            observed={"server": name, "url": url},
        )
    # NEITHER SIDE HOLDS A ROW AND THE CONFIG DECLARES NO AUTH BLOCK. The copy
    # must not claim certainty about the server's auth — plenty of servers need
    # no sign-in at all — so it opens with "if" and keeps the same command the
    # certain case names.
    return _capability_row(
        device_id=member.device_id,
        device_name=peer_label,
        capability=CAPABILITY_MCP_CREDENTIAL,
        ok=False,
        code=CODE_NO_CREDENTIAL,
        detail=(
            f"if the `{name}` server needs a sign-in, this device has no MCP login for {url} — "
            f"{mcp_login_remedy(url, name=login_name)}"
        ),
        remedies=[f"{mcp_login_remedy(url, name=login_name)}, then share it with {peer_label}"],
        source=SOURCE_LOCAL,
        observed={"server": name, "url": url},
    )


# ---------------------------------------------------------------------------
# Reachability (this side; observed facts, never inference)
# ---------------------------------------------------------------------------


def _route_observation(host: str, port: int) -> dict[str, Any]:
    from local_operator.network import addresses as addresses_mod

    try:
        return dict(addresses_mod.route_observation(host, port))
    except Exception:  # noqa: BLE001 — an unobservable route is `null`, not an error
        return {"source_address": None, "interface": None, "error": ""}


def _observed_route_text(observed: Mapping[str, Any]) -> str:
    source = observed.get("source_address")
    interface = observed.get("interface")
    if source and interface:
        return f" (this device routes to it from {source} via {interface})"
    if source:
        return f" (this device routes to it from {source})"
    return ""


#: The outcomes that mean "this declared address did not lead to the peer from
#: here": a refused connection, silence, no route, an unresolvable or
#: undiallable address. When the member answers at ANOTHER address this run
#: IDENTIFIED, one of these renders INFORMATIONAL (see ``_reachability_rows``):
#: the relay advertises the host's own interface addresses — on EC2 that
#: includes the VPC-private one — and an address no remote device can use is not
#: evidence about the peer's health. With no usable address anywhere the row
#: keeps failing, which is the honest negative this verb must never lose.
#: Deliberately NOT here: ``connected_unverified``/``connected_elsewhere`` (a
#: stranger answered the port — a security fact), ``handshake_failed`` (the
#: address answered and no link came up — a defect at that address),
#: ``not_attempted`` (unproven), and ``no_endpoint`` (nothing was dialled).
_INFORMATIONAL_OUTCOMES: frozenset[str] = frozenset(
    {"refused", "no_answer", "no_answer_elsewhere", "no_route", "resolve_failed", "bad_endpoint"}
)


def _private_address_note(endpoint: str) -> str:
    """The provenance clause for an address no remote device can use.

    ``relay.advertise_endpoints`` publishes the HOST'S OWN interface addresses,
    and on EC2 that set includes the VPC-private address — which is exactly the
    kind of address a remote viewer cannot dial. Naming that provenance is what
    turns the row from "another failure" into a fact a reader can act on
    (use the other address). Empty for anything not private/link-local, where
    the failure's own sentence is the honest explanation.

    THE NOTE NAMES THE KIND, NOT AN ABSOLUTE (design round 1, D8): "remote
    devices cannot use it" overclaimed — a device on the same network could —
    while the sentence this rides says "not remote-usable from this device",
    the scope that is actually true. The kind is what this clause contributes;
    the scope lives in the clause it rides.
    """
    host, _port = _split_endpoint(endpoint)
    try:
        octets = socket.inet_aton(host)
    except OSError:
        return ""
    first, second = octets[0], octets[1]
    if first == 10 or (first == 172 and 16 <= second <= 31) or (first == 192 and second == 168):
        return " (the machine's own private address)"
    if first == 169 and second == 254:
        return " (a link-local address)"
    return ""


def reachability_reading(row: Mapping[str, Any]) -> str:
    """The human sentence for a reachability row — this verb's own register.

    Kept HERE rather than routed through ``resume.doctor_detail_words``, and the
    reason is the whole point of this report: doctor's renderer maps every
    ``connect_failed:`` stage — including ``ConnectionRefusedError`` — to
    "nothing answered at that address", which is exactly the conflation this
    slice exists to end. A refused connection means the host is UP and nothing
    is listening on that port; an operator told "nothing answered" goes to check
    a machine that already answered. Doctor's own output and tables are
    deliberately untouched (their pins stay exactly as they were); this function
    reads doctor's CODES (``detail``) plus the observed facts and composes the
    sentence this report owes.

    PEER CLAIMS ARE VERIFIED CLAIMS (design round 1, D1). A TCP accept is not a
    peer answer — any listener on a declared address satisfies it — so "the peer
    answered" appears only for the socket this report DIALED and identified (or
    an address) a completed handshake lives at (``connected_link``: the live
    link's own address, identified when that link came up). An accept nobody
    identified renders the observed fact and nothing more — EXCEPT under a live
    link this report cannot PIN to a declared address (an inbound link's source
    socket, or an outbound address the peer no longer declares): there the peer
    claim rides the link fact (the peer is up; ``connected_unpinned``) with no
    address named at all, and the peer's own reachable address is not reddened
    because of the link's shape (round 2, R2-1/Q-3; round 3, R3-2 — the token
    names the condition, not a direction).
    """
    observed = row.get("observed")
    observed = observed if isinstance(observed, Mapping) else {}
    outcome = str(observed.get("outcome") or "")
    detail = str(row.get("detail") or "")
    winner = str(observed.get("winner") or "")
    winner_verified = bool(observed.get("winner_verified"))
    link_address = str(observed.get("link_address") or "")
    if observed.get("out_of_scope"):
        # EXCLUDED FROM THE DECISION, VISIBLE IN THE READING (F9 ruling,
        # 2026-10-04): the candidate was never askable from this device's
        # network position, so its row must not read as a failure — and its raw
        # failure cause must not ride along either. The shared clause IS the
        # reading, one spelling for every reader.
        return out_of_scope_clause(row)
    if observed.get("informational"):
        # REPORTED, NOT FAILED (drill finding, 2026-10-03; design round 1, D1):
        # this address did not lead to the peer from this device, but the peer
        # ANSWERS at an address this run identified — so the member is reachable
        # and the row must not read as a failure of the check. And its raw
        # failure cause must not ride along either: "nothing is listening on
        # that port" names a wrong action in the exact row this flip exists
        # for. The shared clause IS the reading (D3) — the same string doctor's
        # renderers hang, so the two surfaces cannot drift.
        return informational_clause(row)
    if row.get("probed") is False:
        # The no-relay fallback: nothing was dialled, and its ``detail`` is
        # already a sentence for a person ("not probed: no relay is running …").
        return detail or "not probed"
    if outcome == "connected":
        return "the peer answered at this address"
    if outcome == "connected_link":
        return "the peer's link runs at this address"
    if outcome == "connected_unpinned":
        # R2-1/Q-3: the accept is the observed fact; the peer claim rides the
        # live link this report cannot pin to an address — namable neither as a
        # dialled host nor as a source socket — so none is named. THE VERB IS
        # ``something``, like ``connected_unverified`` (design round 1, D5): the
        # accept at this address is un-identified, and "this address accepted"
        # read as a self-contradiction beside a claim that the address cannot be
        # attributed at all. THE WHY LIVES IN ``detail`` (D5): the link's
        # recorded address is not among the peer's declared endpoints — an
        # address fact, not a caveat on the mesh, and never a direction (the
        # token names the condition).
        return (
            "the peer is up (its link is live); something accepted a TCP connection "
            "at this address"
        )
    if outcome == "connected_unverified":
        # THE D1 SENTENCE: something accepted a TCP connection, and nothing
        # identified it as the peer. The link's address is still a true fact and
        # helps the reader tell "a stranger holds this port" from "my peer is
        # fine on another address".
        sentence = (
            "something accepted a TCP connection at this address; it was not "
            "identified as the peer"
        )
        if link_address:
            sentence += f" (the peer's link runs at {link_address})"
        return sentence
    if outcome == "refused":
        return (
            "something answered this address and refused the connection — the host is up; "
            "nothing is listening on that port"
        )
    if outcome == "no_answer_elsewhere":
        if winner and winner_verified:
            where = (
                f"its link runs at {winner}" if winner == link_address else f"it answered {winner}"
            )
            return f"the peer is up ({where}); this address did not answer"
        if link_address:
            return f"the peer is up (its link runs at {link_address}); this address did not answer"
        if observed.get("link_unpinned"):
            # The link fact without an address (R2-1/Q-3): the peer IS up; only
            # this address failed.
            return "the peer is up (its link is live); this address did not answer"
        return "this address did not answer"
    if outcome == "no_answer":
        return "nothing answered this address before the budget ran out" + _observed_route_text(
            observed
        )
    if outcome == "no_route":
        return "this device's own routing said the address is unreachable from here"
    if outcome == "resolve_failed":
        return "the address does not resolve from this device"
    if outcome == "handshake_failed":
        # The dial REACHED the address and the link did not come up; the tail is
        # a refusal code the peer's own build decides, so it reads in doctor's
        # refusal words rather than as a bare wire token (round 1 reconciliation;
        # "the link was refused" is doctor's own wording for exactly this family).
        # ONE family reads in THIS VERB's words instead: doctor's gloss for the
        # report-budget state names the doctor's own clock ("the doctor ran out
        # of time before the handshake"), and the clock that actually expired
        # here is this report's (round 2, R2-2).
        from local_operator.network import relay as relay_mod
        from local_operator.resume import doctor_detail_words

        if detail.partition(":")[0] == relay_mod.HANDSHAKE_NOT_ATTEMPTED:
            return "the address answered, but the report ran out of time before the handshake"
        words = doctor_detail_words(detail) or detail
        return f"the address answered, but no link came up ({words})"
    if outcome == "bad_endpoint":
        return "the address it publishes cannot be dialled"
    if outcome == "not_attempted":
        return "the report ran out of time before this address was tried"
    if outcome == "no_endpoint":
        # Doctor's own vocabulary for a member that published nothing (round 1,
        # MINOR-1): the fall-through below printed the bare token into the human
        # line and the agent digest.
        return "no address published for it — nothing was dialled"
    if outcome == "connected_elsewhere":
        sentence = (
            "something accepted a TCP connection at this address; it was not "
            "identified as the peer"
        )
        if winner and winner_verified:
            sentence += (
                f" (the peer's link runs at {winner})"
                if winner == link_address
                else f" (the peer answered on {winner})"
            )
        elif link_address:
            sentence += f" (the peer's link runs at {link_address})"
        return sentence
    return detail or "no reading for this row"


def _classify_outcome(detail: str, *, route_ok: bool, winner_elsewhere: bool) -> str:
    from local_operator.network import relay as relay_mod

    if detail == relay_mod.DETAIL_NO_ANSWER:
        return "no_answer_elsewhere" if winner_elsewhere else "no_answer"
    if detail == relay_mod.DETAIL_NOT_ATTEMPTED:
        return "not_attempted"
    if detail == relay_mod.DETAIL_BAD_ENDPOINT:
        return "bad_endpoint"
    if detail.startswith(relay_mod.CONNECT_FAILED_PREFIX):
        klass = detail.split(":", 1)[1]
        if klass == "ConnectionRefusedError":
            return "refused"
        if klass in ("TimeoutError", "socket.timeout"):
            return "no_answer_elsewhere" if winner_elsewhere else "no_answer"
        if klass == "gaierror":
            return "resolve_failed"
        if not route_ok:
            # The kernel could not resolve a route at all: that is this side's
            # own routing talking, and it is a different remedy from a black
            # hole on the path.
            return "no_route"
        return "no_answer_elsewhere" if winner_elsewhere else "no_answer"
    return "no_answer_elsewhere" if winner_elsewhere else "no_answer"


def _reachability_remedies(
    outcome: str, *, peer_label: str, observed: Mapping[str, Any]
) -> list[str]:
    # WHOSE CLAIM IS IT: "the peer answered elsewhere" is advice built on a PEER
    # fact, so it rides only on an identified answer — the socket this run
    # dialled and handshaked, or the live link's own address (identified when
    # that link came up). An accept nobody identified must not send anyone to
    # "the working address" (design round 1, D1: a non-peer listener holding a
    # candidate port produced exactly that advice).
    winner = str(observed.get("winner") or "")
    winner_verified = bool(observed.get("winner_verified"))
    link_address = str(observed.get("link_address") or "")
    where = winner if (winner and winner_verified) else link_address
    if outcome == "refused":
        if where:
            # The peer IS up — it answered at an identified address — so "start
            # the relay" would be the wrong advice about THIS address; the
            # address is what needs fixing.
            return [f"point {peer_label} at the working address: it answered on {where}"]
        if observed.get("link_unpinned"):
            # The peer is up (its link is live) but the link names no address
            # this report may cite (R2-1/Q-3), so the advice is about the
            # address alone — and never "start the relay" for a peer that is
            # demonstrably running.
            return [
                f"the peer is up (its link is live), so this address is stale — "
                f"fix or drop it on {peer_label}"
            ]
        return [f"start {peer_label}'s relay, then re-check"]
    if outcome == "no_answer":
        admits = ""
        source = observed.get("source_address")
        interface = observed.get("interface")
        if source and interface:
            admits = f"this device's address ({source}, via {interface})"
        elif source:
            admits = f"this device's address ({source})"
        else:
            admits = "this device's address"
        return [
            f"on {peer_label} check it is up, then check that any firewall or security "
            f"group on the path admits {admits}"
        ]
    if outcome == "no_answer_elsewhere":
        if where:
            return [f"point the peer at the working address: it answered on {where}"]
        if observed.get("link_unpinned"):
            return [
                f"the peer is up (its link is live); this address looks stale — "
                f"fix or drop it on {peer_label}"
            ]
        return [f"re-check once {peer_label} answers at this address"]
    if outcome == "connected_unverified":
        return [f"check that {peer_label}'s relay is what listens at this address, then re-check"]
    if outcome == "connected_elsewhere":
        return [f"if {peer_label} should serve this address, check nothing else has taken it"]
    if outcome == "no_route":
        return ["fix this device's routing or VPN for this address, then re-check"]
    if outcome == "resolve_failed":
        return [
            "have the peer publish an address that resolves from here (or fix DNS on this device)"
        ]
    if outcome == "handshake_failed":
        # Two clocks can produce this state and the remedy differs by WHICH one
        # expired: the peer's handshake never came up vs THIS report's budget
        # running out after the address answered (round 3, D6). The stage word
        # rides `observed` so the remedy can split on it — same distinction the
        # reading makes.
        from local_operator.network import relay as relay_mod

        if observed.get("dial_stage") == relay_mod.HANDSHAKE_NOT_ATTEMPTED:
            return [
                "re-run this report — the address answered; the budget that ran "
                "out was this report's"
            ]
        return [f"re-check once {peer_label}'s relay answers a handshake again"]
    return []


def _identified_endpoints(rows: Sequence[Mapping[str, Any]]) -> list[str]:
    """The addresses this report IDENTIFIED an answer at — both row dialects.

    ``connected`` handshaked THIS run; ``connected_link`` is the live link's own
    declared address. ``connected_unpinned`` is excluded on purpose — a live
    link with no pinnable address is a real answer that names nothing, so it
    cannot vouch for another row (round 4's whole distinction). DOCTOR'S
    DIALECT counts a ``handshake`` row that came back ok: that row IS the
    verification at its endpoint, and a connected accept whose handshake the
    budget never ran (the ``handshake_not_attempted`` row) is not one — the
    same "an accept nobody identified must not vouch" rule, one row shape over.
    """
    usable: list[str] = []
    for row in rows:
        outcome = str((row.get("observed") or {}).get("outcome") or "")
        if outcome in ("connected", "connected_link"):
            usable.append(str(row["endpoint"]))
        elif row.get("check") == "handshake" and row.get("ok") and row.get("endpoint"):
            usable.append(str(row["endpoint"]))
    return usable


def _did_not_lead(row: Mapping[str, Any]) -> bool:
    """Whether this reachability row is an address that did not lead to the peer.

    The two dialects carry their facts in different fields and both are read
    here rather than normalized: the readiness row's ``observed.outcome`` (the
    closed set above) and the doctor row's ``detail`` — the probe's own codes,
    read through the PRODUCER's constants so a rename cannot drift this
    classifier away from the strings the probe writes. ``not_attempted`` is in
    neither family: unproven is not a fact about the address.
    """
    outcome = str((row.get("observed") or {}).get("outcome") or "")
    if outcome:
        return outcome in _INFORMATIONAL_OUTCOMES
    detail = str(row.get("detail") or "")
    if not detail:
        return False
    from local_operator.network import relay as relay_mod

    return detail in (
        relay_mod.DETAIL_NO_ANSWER,
        relay_mod.DETAIL_BAD_ENDPOINT,
    ) or detail.startswith(relay_mod.CONNECT_FAILED_PREFIX)


def informational_clause(row: Mapping[str, Any]) -> str:
    """The sentence an informational row reads in place of its raw failure.

    ONE SPELLING FOR EVERY READER (design round 1, D1/D3): ``ready``'s reading
    returns this string verbatim, and doctor's two renderers
    (``cli._cmd_doctor`` and the agent digest in ``network/tool.py``) hang it
    after the row's detail words — so order and punctuation cannot drift
    between the surfaces, and the doctor reader keeps the provenance note the
    readiness reader gets.

    THE RAW FAILURE IS NOT PARROTED (D1): the failed reading's own cause
    ("nothing is listening on that port") points the reader at a wrong action
    in the exact row this flip exists for, so the clause REPLACES it — stating
    what is true of the address (not remote-usable from here; the kind of
    address it is, when that is known; and the address that works). The raw
    outcome stays a machine fact in ``observed``/``detail``.

    Empty for a row the flip did not mark.
    """
    observed = row.get("observed")
    if not isinstance(observed, Mapping) or not observed.get("informational"):
        return ""
    usable = ", ".join(str(item) for item in observed.get("usable_elsewhere") or ())
    note = _private_address_note(str(row.get("endpoint") or ""))
    if not usable and observed.get("covered_by_link"):
        # The link vouches without naming an address (an inbound link records
        # the dialer's source socket, which is not one the peer can be pointed
        # at -- R2-1/Q-3), so the clause names the link, never an address.
        return f"not remote-usable from this device{note}; the peer is reachable over its live link"
    return f"not remote-usable from this device{note}; the peer is reachable at {usable}"


def out_of_scope_clause(row: Mapping[str, Any]) -> str:
    """The sentence an out-of-scope row reads in place of its raw failure.

    ONE SPELLING FOR EVERY READER (F9 ruling, 2026-10-04; same pattern as
    :func:`informational_clause`): ``ready``'s reading returns this string
    verbatim. The raw failure is NOT parroted — "nothing answered this address"
    points at a wrong action in the exact rows this rule exists for; the fact
    that matters is that the question cannot be asked from here at all.
    """
    host, _port = _split_endpoint(str(row.get("endpoint") or ""))
    return (
        f"out of scope: {host} is a private (RFC1918) address of a network this "
        "device is not on; the peer cannot be asked at it from here"
    )


def mark_informational(rows: list[dict[str, Any]]) -> None:
    """Mark "did not lead to the peer from here" rows informational, in place.

    ONE SEMANTICS, TWO PRODUCERS (drill finding, 2026-10-03): ``ready``'s
    ``_reachability_rows`` and ``doctor``'s ``RelayServer._probe_member`` emit
    different row shapes for the same fact — a declared address that did not
    lead to the peer from here — and both must report it as INFORMATION when
    the member answers at an address this report identified: the relay
    advertises the host's own interface addresses (on EC2, the VPC-private
    one), and that kind of address is not evidence about the peer's health. THE
    FLIP REQUIRES A VERIFIED ANSWER: with none, every row keeps failing — the
    honest negative (a member nothing answers for must never read healthy).
    Capability rows and the doctor's credential-repair rows are different
    checks and are never touched. The flipped row keeps its observed facts and
    gains ``informational`` plus the addresses that ARE usable; readiness
    remedies are cleared because action items under an ok row misread — the
    reading names the address to use instead.
    """
    usable = _identified_endpoints(rows)
    if not usable:
        return
    for row in rows:
        if row["ok"]:
            continue
        if str(row.get("check") or "") != "reachability":
            continue
        if not _did_not_lead(row):
            continue
        row["ok"] = True
        observed = row.setdefault("observed", {})
        observed["informational"] = True
        observed["usable_elsewhere"] = list(usable)
        if "remedies" in row:
            row["remedies"] = []


#: The readiness outcomes that mean SILENCE: the candidate was dialled and
#: nothing answered before the budget ran out. Narrower than the scope family
#: (``_SCOPE_OUTCOMES``) on purpose: a bad or unresolvable endpoint, a missing
#: route and an undialled candidate are not silence a live link can vouch for.
_SILENT_OUTCOMES: frozenset[str] = frozenset({"no_answer", "no_answer_elsewhere"})


def _silent_row(row: Mapping[str, Any]) -> bool:
    """Whether a reachability row recorded SILENCE, in either dialect.

    The readiness dialect rides ``observed.outcome``; the doctor dialect rides
    ``detail``, read through the PRODUCER's constants (``_did_not_lead``'s
    discipline): ``no_answer``, or a connect that TIMED OUT.
    """
    observed = row.get("observed")
    outcome = str(observed.get("outcome") or "") if isinstance(observed, Mapping) else ""
    if outcome:
        return outcome in _SILENT_OUTCOMES
    detail = str(row.get("detail") or "")
    from local_operator.network import relay as relay_mod

    if detail == relay_mod.DETAIL_NO_ANSWER:
        return True
    if detail.startswith(relay_mod.CONNECT_FAILED_PREFIX):
        return detail.split(":", 1)[1] in ("TimeoutError", "socket.timeout")
    return False


def link_is_live(server: Any, device_id: str) -> bool:
    """Whether ``device_id`` has a live link NOW, read under the link table's lock.

    ``_link_for`` scans ``server.links`` while ``register_link``/``link_closed``
    mutate it under ``_links_lock`` (an RLock); an unlocked scan from a control
    thread can raise "dictionary changed size during iteration" and fail a whole
    report (#4110 round 1, R1-3). Callers read this AFTER their probe, so a link
    that began closing during the probe never vouches (R1-4).
    """
    lock = getattr(server, "_links_lock", None)
    if lock is None:
        return server._link_for(device_id) is not None  # noqa: SLF001 — the one link seam
    with lock:
        return server._link_for(device_id) is not None  # noqa: SLF001 — the one link seam


def mark_covered_by_link(
    rows: list[dict[str, Any]], *, link_live: bool, own_addresses: Sequence[str]
) -> None:
    """A LIVE LINK vouches for a peer whose declared address gave no answer.

    WHY (live-link false red, 2026-11-16): a peer that DIALS IN while the direct
    address it advertises is dead -- a NAT'd laptop, a node advertising its
    VPC-private address -- is demonstrably up: its link is live and carries
    traffic. Both producers still read the silent address as a fault and named a
    firewall or a relay restart, so a working pair reported red.
    :func:`mark_informational` could not help: it needs an IDENTIFIED address to
    vouch, and an inbound link has none to give.

    CONSTRAINTS, each the honest negative of its neighbour:
    * only with a live link (``server._link_for``: never one that has begun
      closing); with none every row keeps its fault and its exact remedy;
    * only SILENCE (:func:`_silent_row`): a timeout or no answer before the
      budget ran out. A REFUSAL proves something answered there and refused, so
      the address really is wrong (its existing "its link is live" advice stays);
      a malformed or unresolvable address is a config fault a live link does not
      excuse (#4110 round 1, R1-5); a candidate this run never dialled is unproven
      and proves nothing either way;
    * a row another rule already claimed (scope, informational) is left alone;
    * a PRIVATE address on a /16 this device itself holds keeps its fault (the
      F9 counter-probe): from the same LAN that address is askable, so silence
      there while the peer is up IS a path fault worth naming, link or not;
    * reporting only: no dial, backoff or wire change.
    The flipped row keeps its observed facts and gains ``informational`` plus
    ``covered_by_link``; its remedies are cleared, because action items under an
    ok row misread, and :func:`informational_clause` names the link instead.
    """
    if not link_live:
        return
    for row in rows:
        if row["ok"] or str(row.get("check") or "") != "reachability":
            continue
        endpoint = str(row.get("endpoint") or "")
        if not endpoint or not _silent_row(row):
            continue
        host = endpoint.rpartition(":")[0] or endpoint
        if _private_block(host) is not None and not _off_network(host, own_addresses):
            continue
        row["ok"] = True
        observed = row.setdefault("observed", {})
        observed["informational"] = True
        observed["covered_by_link"] = True
        observed.setdefault("usable_elsewhere", [])
        if "remedies" in row:
            row["remedies"] = []


#: The outcomes in which the candidate gave NO answer at all — the only ones a
#: scope exclusion may cover. A refusal or a started handshake PROVES something
#: at that address answered, which refutes "cannot route to it"; a connected row
#: is a positive and is never touched. ``not_attempted`` is in: for a candidate
#: off this device's networks the report's budget is not what made the question
#: unanswerable.
_SCOPE_OUTCOMES: frozenset[str] = frozenset(
    {
        "no_answer",
        "no_answer_elsewhere",
        "no_route",
        "resolve_failed",
        "bad_endpoint",
        "not_attempted",
    }
)


def _no_answer_row(row: Mapping[str, Any]) -> bool:
    """Whether this reachability row recorded NO answer at all, in either dialect.

    The readiness dialect rides ``observed.outcome`` (the ``_SCOPE_OUTCOMES``
    set); the doctor dialect rides ``detail`` — the probe's own codes, read
    through the PRODUCER's constants so a rename cannot drift this gate away
    from the strings the probe writes (``_did_not_lead``'s own discipline).
    Anything that DID answer — a refusal, a started handshake, a connect — is
    not a scope candidate, and neither is a row whose answer cannot be read.
    """
    observed = row.get("observed")
    outcome = str(observed.get("outcome") or "") if isinstance(observed, Mapping) else ""
    if outcome:
        return outcome in _SCOPE_OUTCOMES
    detail = str(row.get("detail") or "")
    if not detail:
        return False
    from local_operator.network import relay as relay_mod

    if detail in (
        relay_mod.DETAIL_NO_ANSWER,
        relay_mod.DETAIL_BAD_ENDPOINT,
        relay_mod.DETAIL_NOT_ATTEMPTED,
    ):
        return True
    if detail.startswith(relay_mod.CONNECT_FAILED_PREFIX):
        # A REFUSED connection is an answer — something is listening at that
        # address; every other connect failure (a timeout, a resolution
        # failure, a route the kernel could not find) is the no-answer family
        # the scope rule covers.
        return detail.split(":", 1)[1] != "ConnectionRefusedError"
    return False


def _private_block(host: str) -> tuple[int, int] | None:
    """The candidate's private /16, when it is an RFC1918 address.

    THE CLASS HALF of the scope rule (F9 ruling, 2026-10-04): 10/8, 172.16/12
    and 192.168/16 are meaningful only on the networks that own them — a device
    off those networks cannot reach them by construction. The /16 (the first two
    octets) is the finest network boundary address math alone gives (netmasks
    are not read here), and it is the CONSERVATIVE granularity: only a candidate
    that shares NO /16 with any of this device's addresses is excluded, so an
    address a routed private range could plausibly reach keeps its honest
    negative.
    """
    try:
        octets = socket.inet_aton(host)
    except OSError:
        return None
    first, second = octets[0], octets[1]
    if first == 10 or (first == 172 and 16 <= second <= 31) or (first == 192 and second == 168):
        return (first, second)
    return None


def _off_network(host: str, own_addresses: Sequence[str]) -> bool:
    """Whether an RFC1918 candidate is off-network FOR THIS DEVICE (F9).

    THE POSITION HALF: this device's own addresses are the observed answer to
    "what networks is this device on", and holding none on the candidate's
    private /16 means the candidate is unreachable from here by construction —
    the dial is not a question this device can ask the peer, so it must not
    count as a failure. A property of the address class AND the reading device's
    position, stated generally — never a carve-out for one host or one pair —
    and decided from the CANDIDATE set (which addresses are even askable from
    here), not by re-grading a failed row's verdict after the fact.
    """
    block = _private_block(host)
    if block is None:
        return False
    own_blocks = {item for item in (_private_block(addr) for addr in own_addresses) if item}
    return block not in own_blocks


def mark_out_of_scope(rows: list[dict[str, Any]], own_addresses: Sequence[str]) -> None:
    """Mark never-askable candidates out of scope, in place (F9 ruling).

    EXCLUDED FROM THE DECISION, VISIBLE IN THE READING: a candidate off this
    device's networks does not participate in any verdict, while still being
    REPORTED — a candidate list that silently omits an address is a different
    lie from one that miscounts it. The row keeps every observed fact, gains
    ``out_of_scope``, and its ``ok`` flips so no fold counts it; the reading
    says "out of scope" in so many words, and remedies are cleared because
    action items under a non-failing row misread (the informational flip's own
    discipline).

    ONE SEMANTICS, TWO PRODUCERS (design round 1, D3): ``ready``'s own rows and
    ``doctor``'s endpoint rows are the two dialects that read the same address —
    this flip, like :func:`mark_informational` beside it, reads both
    (``_no_answer_row``), so the two surfaces cannot drift about a question that
    cannot be asked from here.

    ONLY ROWS THAT GOT NO ANSWER ARE CANDIDATES: a refusal or a started
    handshake is an answer, and an answer refutes "cannot route to it". A
    connected row is a positive and is never touched; the unverified-accept
    rule is untouched either — an out-of-scope row carries no usable address
    and never vouches for another row.
    """
    for row in rows:
        if row["ok"]:
            continue
        if not _no_answer_row(row):
            continue
        host, _port = _split_endpoint(str(row.get("endpoint") or ""))
        if not _off_network(host, own_addresses):
            continue
        # THE DEFAULT ARRIVES ON THE FLIP, not before the gate (agent review
        # round 1, N1): a row this rule does not claim must not gain an empty
        # ``observed`` on the way past — the sibling's own discipline.
        row["ok"] = True
        observed = row.setdefault("observed", {})
        if isinstance(observed, dict):
            observed["out_of_scope"] = True
        if "remedies" in row:
            row["remedies"] = []


def _reachability_rows(
    member: Any,
    *,
    record: Any,
    server: "RelayServer",
    deadline: float | None,
    since: float,
) -> tuple[list[dict[str, Any]], Any]:
    """Probe every declared endpoint; return the rows and whatever link we hold.

    THE PROBE ALWAYS RUNS, even when a link exists: the observed per-endpoint
    facts are this report's product, and having the link is not evidence about
    which of the peer's addresses answers from HERE. When a link already
    exists the probed winner socket is closed rather than dialled again —
    dialling would EVICT the live link (newest wins), and a read-only report
    must not churn the operator's link to learn what it already knows.

    A TCP ACCEPT IS NOT A PEER ANSWER (design round 1, D1): any listener on a
    declared address satisfies a bare connect — a non-peer process holding a
    candidate port made this verb state the peer answered. So this loop tracks
    WHICH socket was identified — the one this run dialled and handshaked
    (``connected``), or an address a completed handshake already lives at, the
    existing link's own address (``connected_link``). Everything else that
    merely accepted renders as the observed fact (``connected_unverified`` /
    ``connected_elsewhere``) and never as the peer; ``winner_verified`` /
    ``link_address`` ride ``observed`` so the readings and remedies make the
    same distinction this loop does.

    AND A LINK'S ADDRESS MUST PIN TO A DECLARED ENDPOINT (round 2, R2-1/Q-3).
    Only an outbound link records the dialled host, and even that may have left
    the declared set; a link the PEER established records its source socket —
    an ephemeral port that is nobody's address and dies with the connection.
    Such a link is presented as the link fact alone (``connected_unpinned``:
    the peer is up; no address named), and the peer's own reachable address is
    not reddened merely because the link's address cannot be named.
    """
    from local_operator.network import addresses as addresses_mod
    from local_operator.network import relay as relay_mod

    # THE VIEWER'S OWN POSITION, read once for the scope rule below: this
    # device's answer to "what networks am I on" (local reads plus one route
    # lookup — no traffic).
    own_addresses = addresses_mod.local_ipv4_addresses()
    peer_label = _label(member)
    link = server._link_for(member.device_id)  # noqa: SLF001 — the one link seam
    endpoints = list(member.endpoints)
    # THE ONE ADDRESS THAT NEEDS NO NEW HANDSHAKE: a link's recorded address may
    # name the peer only when the link CAME UP at one of the member's DECLARED
    # endpoints — the outbound case (``relay.py`` records the dialled host). An
    # inbound link records the dialer's SOURCE socket (``register_link`` writes
    # ``f"{addr[0]}:{addr[1]}"`` on the accepting side) and an outbound link can
    # lose its recorded address from the declared set the same way — in both
    # cases the recorded address is one the peer cannot be pointed at, so it is
    # published only on a declared-endpoint match and an unpinnable live link is
    # presented as the LINK FACT alone — the peer is up — with no address
    # anywhere (round 2, R2-1/Q-3). The flag names the CONDITION, not a
    # direction: an outbound link whose address left the declared set is "
    # unpinned too, and must not carry a direction claim (round 3, R3-2).
    raw_link_addr = str(link.peer_addr or "") if link is not None else ""
    prior_addr = raw_link_addr if raw_link_addr in endpoints else ""
    link_unpinned = link is not None and not prior_addr
    if not endpoints:
        # NOTHING WAS DECLARED, so nothing was dialled — doctor's ``no_endpoint``
        # vocabulary (the renderer is this verb's, see ``reachability_reading``).
        row = {
            "check": "reachability",
            "class": CLASS_ADMISSION,
            "device_id": member.device_id,
            "device_name": peer_label,
            "endpoint": "",
            "ok": False,
            "detail": "no_endpoint",
            "observed": {
                "outcome": "no_endpoint",
                "source_address": None,
                "interface": None,
                "elapsed_ms": None,
                "budget_s": None,
                "attempted": False,
                "last_seen_at": member.last_seen_at,
            },
            "remedies": [f"have {peer_label} publish an address for the relay, then re-check"],
        }
        return [row], link
    probe = relay_mod.probe_candidates(
        endpoints,
        deadline=deadline,
        connect_cap=relay_mod.PROBE_CONNECT_TIMEOUT_S,
        wait_all=True,
    )
    elapsed_ms = round((time.monotonic() - since) * 1000, 1)
    winner = probe.winner if probe.sock is not None else ""
    winner_identified = False
    dial_failed = ""
    if probe.sock is not None:
        if link is not None:
            relay_mod._close_quietly(probe.sock)  # noqa: SLF001 — see the docstring
        else:
            remaining = None if deadline is None else max(0.0, deadline - time.monotonic())
            if remaining is not None and remaining <= 0:
                # The probe ANSWERED inside its cap, but the report's own budget
                # ran out before the handshake could start. Mirror doctor: close
                # the socket and say which clock ran out rather than start a
                # dial with no budget (or, worse, with no bound at all).
                relay_mod._close_quietly(probe.sock)  # noqa: SLF001
                dial_failed = relay_mod.handshake_not_attempted_reason(winner, budget="report")
            else:
                try:
                    link, reason = server.dial(
                        record.network_id,
                        host=winner,
                        epoch=record.epoch,
                        timeout_s=remaining,
                        connected=probe.sock,
                        expected_device=member.device_id,
                    )
                except Exception as exc:  # noqa: BLE001 — a refused handshake is a row
                    from local_operator.network.types import MeshRefusal

                    link, reason = None, exc.code if isinstance(exc, MeshRefusal) else str(exc)
                if link is None:
                    dial_failed = reason or "unreachable"
            # IDENTIFIED means THIS run's handshake completed: the only socket
            # whose acceptance may be called the peer's answer outright.
            winner_identified = link is not None
    # Does any PEER claim about the winner hold? The dialled socket identified
    # it; the live link's own address was identified when that link came up.
    winner_claim_ok = bool(winner) and (
        winner_identified or (bool(prior_addr) and winner == prior_addr)
    )
    rows: list[dict[str, Any]] = []
    for attempt in probe.attempts:
        route = _route_observation(*_split_endpoint(attempt.endpoint))
        route_ok = not route.get("error")
        winner_elsewhere = bool(winner) and attempt.endpoint != winner
        is_winner = bool(winner) and attempt.endpoint == winner
        is_link_addr = bool(prior_addr) and attempt.endpoint == prior_addr
        if is_link_addr and attempt.connected:
            # The live link's own address: identified when that link came up.
            outcome = "connected_link"
            detail = relay_mod.DETAIL_OK
            ok = True
        elif is_winner and winner_identified:
            outcome = "connected"
            detail = relay_mod.DETAIL_OK
            ok = True
        elif attempt.connected and link_unpinned:
            # ACCEPTED while a live link cannot be pinned to a declared address
            # (R2-1/Q-3): the accept is still un-identified — nothing here says
            # the peer answered AT this address — but the live link proves the
            # PEER is up, and rendering the peer's own reachable address as
            # unverified merely because the link's address cannot be named would
            # be a false red. The link fact is presented with no address at all,
            # and THE WHY RIDES ``detail`` (design round 1, D5): the reading
            # stays in the family's register while the address fact that
            # explains it lives one field over.
            outcome = "connected_unpinned"
            detail = (
                "accepted_unpinned_link: the link's recorded address is not one the peer declares"
            )
            ok = True
        elif is_winner and link is not None:
            # ACCEPTED, NEVER IDENTIFIED — the D1 state: a link existed, so the
            # winner socket was closed un-dialled (no-churn), and nothing here
            # may say the peer answered at this address.
            outcome = "connected_unverified"
            detail = "accepted_unverified"
            ok = False
        elif is_winner:
            # The address answered but the dial did not come up: a refusal, or
            # the report's budget expired before the handshake started.
            outcome = "handshake_failed"
            detail = dial_failed or "unreachable"
            ok = False
        elif attempt.connected:
            outcome = "connected_elsewhere"
            detail = (
                relay_mod.doctor_link_elsewhere_detail(winner)
                if winner_claim_ok
                else "accepted_unverified"
            )
            ok = False
        else:
            outcome = _classify_outcome(
                attempt.detail, route_ok=route_ok, winner_elsewhere=winner_elsewhere
            )
            detail = attempt.detail
            ok = False
        observed = {
            "outcome": outcome,
            "source_address": route.get("source_address"),
            "interface": route.get("interface"),
            "elapsed_ms": attempt.latency_ms if attempt.latency_ms else elapsed_ms,
            "budget_s": relay_mod.PROBE_CONNECT_TIMEOUT_S,
            "attempted": attempt.detail != relay_mod.DETAIL_NOT_ATTEMPTED,
            "last_seen_at": member.last_seen_at,
        }
        if attempt.dial_silent and not attempt.connected:
            # The producer's attempt evidence (U3): set only for an issued
            # connect that drew nothing. ``outcome`` cannot say it — a local
            # OSError and an unstarted worker both classify as ``no_answer``.
            observed["dial_silent"] = True
        if winner:
            observed["winner"] = winner
            observed["winner_verified"] = bool(winner_claim_ok)
        if link_unpinned:
            # A live link this report cannot pin to a declared address: only the
            # LINK FACT may travel — never its recorded address (round 2,
            # R2-1/Q-3). The flag states that condition and nothing else (round
            # 3, R3-2).
            observed["link_unpinned"] = True
        if outcome == "handshake_failed":
            # The dial-failure STAGE word, for the one family whose remedy
            # differs: this report's own budget vs the peer's handshake (round
            # 3, D6). The stage home is relay's; the sentence is ours.
            observed["dial_stage"] = detail.partition(":")[0]
        if prior_addr and attempt.endpoint != prior_addr:
            # The one OTHER address this report may name as the peer's: the live
            # link's own. Published so readings and remedies cite a verified
            # elsewhere-answer instead of an accept.
            observed["link_address"] = prior_addr
        rows.append(
            {
                "check": "reachability",
                "class": CLASS_ADMISSION,
                "device_id": member.device_id,
                "device_name": peer_label,
                "endpoint": attempt.endpoint,
                "ok": bool(ok),
                "detail": detail,
                "observed": observed,
                "remedies": _reachability_remedies(
                    outcome, peer_label=peer_label, observed=observed
                ),
            }
        )
    # Scope first: an out-of-scope candidate must not be re-dressed by the
    # informational flip on the way out (that flip serves addresses that WERE
    # askable and did not lead; the two rules must not both claim a row).
    mark_out_of_scope(rows, own_addresses)
    mark_informational(rows)
    # LAST: an address another answer already vouched for keeps that reading.
    # Re-read AFTER the probe (R1-4): ``link`` above was taken before it, and a
    # link that began closing meanwhile must not vouch.
    mark_covered_by_link(
        rows, link_live=link_is_live(server, member.device_id), own_addresses=own_addresses
    )
    return rows, link


def _split_endpoint(endpoint: str) -> tuple[str, int]:
    """``host:port`` from an endpoint string, with a dial-meaningful default."""
    address, _, port_text = endpoint.rpartition(":")
    try:
        return (address or endpoint), int(port_text)
    except ValueError:
        return (address or endpoint), 0


# ---------------------------------------------------------------------------
# The composer (runs on the viewing side) and the ops
# ---------------------------------------------------------------------------


def _ask_readiness(
    server: "RelayServer",
    link: Any,
    *,
    timeout: float = READINESS_OP_TIMEOUT_S,
    selector: str = "",
    session_id: str = "",
    repository: Mapping[str, Any] | None = None,
) -> tuple[dict[str, Any] | None, str]:
    """Ask the peer for its facts. Returns ``(facts, "")`` or ``(None, reason)``."""
    request = {
        "op": "net_readiness",
        "req": server._next_relay_req(),  # noqa: SLF001
        "locality": "remote",
    }
    if selector:
        request.update(selector=selector, session_id=session_id)
    if isinstance(repository, Mapping):
        request["repository"] = {
            key: _bounded(repository.get(key) or "", 500) for key in ("path", "url")
        }
    reply = link.request(request, timeout=timeout)
    if reply is None:
        return None, "the readiness request did not arrive before the bound"
    if reply.get("op") != "ack":
        return None, _bounded(reply.get("message") or "the peer refused the readiness request", 200)
    detail = reply.get("detail")
    if not isinstance(detail, Mapping):
        return None, "the peer's answer carried nothing this build can read"
    return dict(detail), ""


def _peer_checks(
    member: Any,
    *,
    record: Any,
    server: "RelayServer",
    viewer: Viewer,
    deadline: float | None,
    selector: str = "",
    session_id: str = "",
    repository: Mapping[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Every readiness row for ONE member: reachability, then capabilities."""
    peer_label = _label(member)
    since = time.monotonic()
    rows, link = _reachability_rows(
        member, record=record, server=server, deadline=deadline, since=since
    )
    # Keep an UNKNOWN row on every early return. Only the peer's authenticated
    # answer may replace it with a grant verdict; the viewer's own row is not
    # evidence of what this receiver permits.
    restart_index = len(rows)
    rows.append(peer_restart_row(member, {}, record=record, peer_label=peer_label))
    selected_row: dict[str, Any] | None = None
    if selector:
        selected_row = selected_model_row(
            member,
            {"state": "owner_unavailable" if link is None else "pending"},
            selector=selector,
            session_id=session_id,
            peer_label=peer_label,
            source=SOURCE_UNKNOWN,
        )
        rows.append(selected_row)
    if link is None:
        # NO LINK, SO NOTHING WAS ASKED — and the build row degrades with the
        # rest: its source is the handshake, and there was no handshake.
        rows.extend(
            not_asked_rows(
                member,
                detail="not asked: the peer did not answer",
                capabilities=(CAPABILITY_BUILD, *PEER_SIDE_CHECKS),
            )
        )
        return rows
    rows.append(
        build_row(
            member,
            peer_build=link.peer_build,
            own_build=getattr(server, "build", {}) or {},
            peer_label=peer_label,
        )
    )
    if wire.PEER_READINESS_V1 not in link.capabilities:
        rows.extend(_peer_too_old_rows(member))
        return rows
    # THE ASK SPENDS THE REPORT'S OWN BUDGET, never more: every wait inside one
    # run shares the deadline the composer opened, so the whole op stays inside
    # the CLI's client guard (the listing budget plus its margin) — a report
    # that outlives its reader is one nobody reads. A peer reached too late in
    # the run degrades like any other unanswered ask.
    remaining = None if deadline is None else deadline - time.monotonic()
    if remaining is not None and remaining <= 0.5:
        rows.extend(
            not_asked_rows(
                member, detail="not asked: the report's budget ran out before the request"
            )
        )
        return rows
    timeout = (
        READINESS_OP_TIMEOUT_S if remaining is None else min(READINESS_OP_TIMEOUT_S, remaining)
    )
    facts, problem = _ask_readiness(
        server,
        link,
        timeout=timeout,
        selector=selector,
        session_id=session_id,
        repository=repository,
    )
    if facts is None:
        rows.extend(not_asked_rows(member, detail=f"not asked: {problem}", remedies=()))
        return rows
    rows[restart_index] = peer_restart_row(member, facts, record=record, peer_label=peer_label)
    rows.extend(
        _fact_rows(
            member,
            facts,
            record=record,
            server=server,
            viewer=viewer,
            selector=selector,
            session_id=session_id,
            repository=repository,
            selected_row=selected_row,
        )
    )
    return rows


def _self_member(
    server: "RelayServer", target: str, *, by_id_only: bool = False
) -> tuple[Any, Any] | None:
    """``(record, member)`` when ``target`` names THIS device, else ``None``.

    Matched on this device's id, its identity name or its own member row's name
    in a network it belongs to; the first network that lists it wins, which is
    the one its facts are about (facts are per device, not per network).
    """
    from local_operator.network import store as store_mod

    identity = getattr(server, "identity", None)
    own_id = str(getattr(identity, "device_id", "") or "")
    if not (target and own_id):
        return None
    own_name = str(getattr(identity, "name", "") or "")
    for record in store_mod.list_networks(server.root):
        for member in record.members:
            if member.device_id != own_id:
                continue
            if target == own_id or (not by_id_only and target in (own_name, member.name)):
                return record, member
    return None


def _self_checks(
    member: Any,
    *,
    record: Any,
    server: "RelayServer",
    viewer: Viewer,
    selector: str = "",
    session_id: str = "",
    repository: Mapping[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """The rows ``ready --peer <self>`` prints: this device's own facts, no dial.

    Same facts (``collect_peer_facts``) and the same row builders a viewer uses
    on this device's answer, so a node reads exactly what its owner would. No
    reachability, build or restart rows: those are questions about a LINK, and
    there is no link to oneself.
    """
    facts = collect_peer_facts(
        server.root, selector=selector, session_id=session_id, repository=repository
    )
    selected_row: dict[str, Any] | None = None
    rows: list[dict[str, Any]] = []
    if selector:
        selected_row = {}
        rows.append(selected_row)
    rows.extend(
        _fact_rows(
            member,
            facts,
            record=record,
            server=server,
            viewer=viewer,
            selector=selector,
            session_id=session_id,
            repository=repository,
            selected_row=selected_row,
        )
    )
    return rows


def _fact_rows(
    member: Any,
    facts: Mapping[str, Any],
    *,
    record: Any,
    server: "RelayServer",
    viewer: Viewer,
    selector: str,
    session_id: str,
    repository: Mapping[str, Any] | None,
    selected_row: dict[str, Any] | None,
) -> list[dict[str, Any]]:
    """The capability rows built from one device's readiness facts.

    Shared by a peer's answer (:func:`_peer_checks`) and this device's own
    (:func:`_self_checks`), so the two cannot word the same fact differently.
    """
    peer_label = _label(member)
    rows: list[dict[str, Any]] = []
    rows.append(operator_row(member, facts, peer_label=peer_label))
    rows.append(git_row(member, facts, peer_label=peer_label, viewer=viewer))
    rows.append(repository_row(member, facts, peer_label=peer_label, repository=repository))
    rows.append(mcp_servers_row(member, facts, peer_label=peer_label))
    try:
        from local_operator.network import skillsync

        own_skills: list[Any] = list(skillsync.authored_skills(server.root))
    except Exception:  # noqa: BLE001 — this device's own skills unreadable: compare none
        own_skills = []
    rows.append(
        skills_row(
            member,
            facts,
            peer_label=peer_label,
            local=own_skills,
            own_device_id=str(getattr(getattr(server, "identity", None), "device_id", "") or ""),
        )
    )
    credential_row = model_credential_row(member, facts, viewer=viewer, peer_label=peer_label)
    _attach_failover(credential_row, facts, server=server)
    rows.append(credential_row)
    switch_row = model_switch_row(
        member,
        facts,
        viewer=viewer,
        peer_label=peer_label,
        network_id=str(getattr(record, "network_id", "") or ""),
    )
    if switch_row is not None:
        rows.append(switch_row)
    selected = facts.get("selected_model_access")
    if selected_row is not None:
        selected = (
            selected
            if isinstance(selected, Mapping) and selected.get("selector") == selector
            else {}
        )
        row = selected_model_row(
            member,
            selected,
            selector=selector,
            session_id=session_id,
            peer_label=peer_label,
            observer_is_admin=getattr(record, "self_role", "") == "admin",
        )
        selected_row.update(row)
    rows.append(tooling_row(member, facts, peer_label=peer_label, viewer=viewer))
    rows.append(browser_row(member, facts, peer_label=peer_label))
    rows.append(resilience_row(member, facts, peer_label=peer_label))
    instructions_row = custom_instructions_row(
        member,
        facts,
        peer_label=peer_label,
        origin_label=lambda device_id: (
            _self_label(server)
            if device_id == str(getattr(getattr(server, "identity", None), "device_id", "") or "")
            else str(server._member_name(device_id) or "")  # noqa: SLF001 — the mesh's own name
        ),
    )
    if instructions_row is not None:
        rows.append(instructions_row)
    tiers_row = subagent_tiers_row(member, facts, peer_label=peer_label)
    if tiers_row is not None:
        rows.append(tiers_row)
    tier_pins_row = subagent_tier_pins_row(member, facts, peer_label=peer_label)
    if tier_pins_row is not None:
        rows.append(tier_pins_row)
    rows.append(serve_daemon_row(member, facts, peer_label=peer_label))
    rows.extend(
        mcp_credential_rows(
            member,
            facts,
            viewer=viewer,
            peer_label=peer_label,
            viewer_label=_self_label(server),
        )
    )
    return rows


def compose(
    server: "RelayServer",
    *,
    peer: str = "",
    selector: str = "",
    session_id: str = "",
    repository: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """The ``peer_readiness`` local op's body: the readiness report.

    Row order is doctor's (identity → network → membership → per member:
    reachability → capability rows). ``peer`` names one device by id OR name —
    resolved through the relay's one name resolver rather than string-compared,
    because the verb is typed by a person (``--peer cloud-node-1``).
    """
    from local_operator.network import relay as relay_mod
    from local_operator.network import store as store_mod

    deadline = time.monotonic() + relay_mod.LISTING_PROBE_BUDGET_S
    # ``--peer <this device>`` ANSWERS LOCALLY (mesh lane 64949): a node's
    # operator chasing a GitHub lapse ran ``ready --peer <its own name>`` and got
    # ``unknown_peer``, because the resolver (rightly) never matches the asking
    # device as a PEER. The rows it wanted are the ones this device would send a
    # viewer, so they are built from the same facts, read here with no dial.
    # A PEER WINS A NAME (review N2): a peer that happens to share this device's
    # name is still the device a person typing that name means; only this
    # device's id, or a name no peer answers to, means self.
    from local_operator.network.types import MeshRefusal

    own = _self_member(server, peer, by_id_only=True) if peer else None
    device_id = ""
    if peer and own is None:
        try:
            device_id = server._resolve_peer(peer)  # noqa: SLF001
        except MeshRefusal as exc:
            own = _self_member(server, peer) if exc.code == "unknown_peer" else None
            if own is None:
                raise
    identity_missing = server.identity is None or not server.identity.device_id
    checks: list[dict[str, Any]] = []
    if identity_missing:
        checks.append(
            {
                "check": "identity",
                "class": CLASS_ADMISSION,
                "ok": False,
                "detail": "identity_missing",
            }
        )
    viewer = ViewerFacts(
        server.root, device_id=server.identity.device_id if server.identity else ""
    )
    try:
        for record in store_mod.list_networks(server.root):
            if record.stale:
                checks.append(
                    {
                        "check": "network",
                        "class": CLASS_ADMISSION,
                        "network_id": record.network_id,
                        "ok": False,
                        "detail": record.stale,
                    }
                )
            standing = relay_mod.membership_state(record)
            if standing["state"] != "active":
                checks.append(
                    {
                        "check": "membership",
                        "class": CLASS_ADMISSION,
                        "network_id": record.network_id,
                        "ok": False,
                        "code": standing["state"],
                        "detail": standing["sentence"],
                        "remedies": standing["remedies"],
                    }
                )
            if own is not None:
                if own[0].network_id == record.network_id:
                    checks.extend(
                        _self_checks(
                            own[1],
                            record=record,
                            server=server,
                            viewer=viewer,
                            selector=selector,
                            session_id=session_id,
                            repository=repository,
                        )
                    )
                continue
            for member in record.active_members():
                if member.device_id == record.self_device_id:
                    continue
                if device_id and member.device_id != device_id:
                    continue
                checks.extend(
                    _peer_checks(
                        member,
                        record=record,
                        server=server,
                        viewer=viewer,
                        deadline=deadline,
                        selector=selector,
                        session_id=session_id,
                        repository=repository,
                    )
                )
    finally:
        viewer.close()
    if not device_id and own is None:
        # THIS DEVICE'S OWN SERVE DAEMON, beside its peers' (2026-10-28): `ready`
        # run ON a node is where that node's operator looks. Left out of a
        # `--peer` report, which asked about another device.
        checks.extend(
            local_serve_daemon_rows(
                server.root,
                device_id=server.identity.device_id if server.identity else "",
            )
        )
        checks.extend(
            local_github_source_rows(
                server.root,
                device_id=server.identity.device_id if server.identity else "",
            )
        )
    return {
        "checks": checks,
        "identity_present": not identity_missing,
        "identity_dir": str(store_mod.network_root(server.root)),
        # AND THE BUILD THIS PROCESS RUNS (design round 1, D5): the drill's own
        # shape is a relay that ANSWERS while a build beyond the running one is
        # installed, and a bare "running, pid N" gave it a clean bill. Same
        # reading and same words as `lop network status` — a relay answering
        # this call is the one process that can read its own image path.
        "relay": (
            f"running, pid {os.getpid()}"
            + relay_mod.generation_clause(relay_mod.generation_reading(os.getpid()))
        ),
    }


def _non_gating_equipment(row: Mapping[str, Any]) -> bool:
    """Whether this row is equipment that never holds the onboarding verdict."""
    return (
        str(row.get("class") or "") == CLASS_EQUIPMENT
        and str(row.get("capability") or "") in NON_GATING_EQUIPMENT
    )


#: The clause a failed non-gating equipment row reads in place of a bare FAIL —
#: ONE spelling (design round 1, D1): the verify receipt appends it and every
#: renderer appends it, so the same state cannot read fatal on one surface and
#: "not required" on another (the ``informational_clause`` pattern).
NON_GATING_NOTE = "not required for onboarding"


def non_gating_clause(row: Mapping[str, Any]) -> str:
    """The clause a failed non-gating equipment row carries, for any reader.

    Empty for rows that are ok or gating; the clause exists exactly so the
    non-gating state is legible wherever the row would otherwise read as a bare
    FAIL.
    """
    return "" if row.get("ok") or not _non_gating_equipment(row) else NON_GATING_NOTE


#: The row-state register (F8 residual, 2026-10-04): the ONE cell that answers
#: what a row's reading is, for machines and people alike. The human renderer
#: prints these four tokens (``ok``/``n/a`` padded to its column) and the row
#: facts the ``ready`` JSON carries hold them verbatim — ``ready --json`` is
#: the drill's acceptance surface, and a reader there scans ROWS, not the
#: aggregate, so a reported-but-non-gating row must say so ON itself
#: (``warn``) instead of reading failure-shaped (a bare ``ok: false``). One
#: register, so the printed line and the JSON cannot disagree.
ROW_STATE_OK = "ok"
ROW_STATE_WARN = "warn"
ROW_STATE_FAIL = "FAIL"
ROW_STATE_NOT_APPLICABLE = "n/a"


def row_state(row: Mapping[str, Any]) -> str:
    """This row's state cell — the classification, computed once for every reader.

    Precedence, the renderer's historic one:

    - ``n/a`` — excluded from the decision, visible in the reading (the F9
      out-of-scope flip): not a failure, and not a verification either;
    - ``ok`` — the row's own positive fact;
    - ``warn`` — failed equipment that cannot hold the onboarding verdict
      (exactly the rows :func:`onboarding_failures` excludes): named and NOT
      fatal, the same reading the verify receipt gives it, so the row the
      operator is sent to read cannot contradict the flow;
    - ``FAIL`` — everything else that failed: admission rows and still-gating
      equipment.

    ADDITIVE, never a rewrite: the row keeps every fact it had (``ok`` stays
    the raw reported result — the fail is REPORTED, not rewritten) so a
    row-scanner can branch on this cell without misreading the facts beneath
    it. An unknown shape falls through to ``FAIL``: absence of classification
    never excuses a failure.
    """
    observed = row.get("observed")
    observed = observed if isinstance(observed, Mapping) else {}
    if observed.get("out_of_scope") or observed.get("not_applicable"):
        return ROW_STATE_NOT_APPLICABLE
    if row.get("ok"):
        return ROW_STATE_OK
    if _non_gating_equipment(row):
        return ROW_STATE_WARN
    return ROW_STATE_FAIL


#: The renderer's column forms of the register: ``ok``/``n/a`` carry the pad,
#: ``warn``/``FAIL`` fill the four cells. PRESENTATION ONLY — keyed by the
#: register above so the column and the machine cell are one spelling.
_STATE_COLUMN: dict[str, str] = {
    ROW_STATE_OK: "ok ",
    ROW_STATE_WARN: "warn",
    ROW_STATE_FAIL: "FAIL",
    ROW_STATE_NOT_APPLICABLE: "n/a ",
}


def onboarding_failures(checks: Iterable[Mapping[str, Any]]) -> list[Mapping[str, Any]]:
    """The rows that hold the ONBOARDING verdict (F8 ruling, 2026-10-04).

    The flow's requirement is "the device is onboarded": admission rows plus
    every equipment row EXCEPT the non-gating MCP pair. A failed MCP row is
    still REPORTED — its own ``warn`` row in every renderer and the receipt's
    named note (:func:`equipment_note`) — it just cannot fail an onboarding,
    because its real dependency refuses at its own point of use: the share
    verb's ``no_local_credential`` refusal, the placement/borrow path, and the
    interactive sign-in gate — where the work that needs it actually runs.

    Operator/git/model equipment rows keep gating by default (same-class
    candidates for the operator to re-grade; see ``NON_GATING_EQUIPMENT``), so
    this fold is NOT "admission only" in the strict sense — it is admission
    plus the equipment still marked gating.

    ITS SECOND READER IS ``ready``'S OWN VERDICT (design round 1, D1): the
    report the operator is told to read must not call fatal the same state the
    onboarding flow calls "not required for onboarding" — the row reads
    ``warn … — not required for onboarding`` there too, and the two surfaces
    cannot disagree about whether it gates.
    """
    return [row for row in checks if not row.get("ok") and not _non_gating_equipment(row)]


def equipment_note(checks: Iterable[Mapping[str, Any]]) -> str:
    """One line naming failed non-gating equipment, for the verify receipt.

    Shape (F8 ruling): ``mcp logins: slack — not required for onboarding``.
    Empty when no named non-gating row failed. TOOLING joined the non-gating
    set on 2026-10-06 and is deliberately NOT named here: this note exists for
    the VERIFY receipt, an onboarding surface, while a tooling gap is a fit
    question for a lane's work — it is reported on the ready rows and the
    agent digest themselves, and it is repaired at its own point of use. The
    note names WHAT is not set up and
    defers the state to the rows themselves (their details carry the branch —
    no login, not shared, an unreadable store), so it cannot misdescribe a
    branch it does not read — WHICH IS WHY THE SERVERS BRANCH READS THE CODE
    (design round 1, D4): only the row that actually read the peer's own
    declaration may say "none declared"; a check the peer's answer did not
    carry is "unknown", never a claim about it.
    """
    logins: list[str] = []
    no_servers = False
    servers_unknown = False
    for row in checks:
        if row.get("ok") or not _non_gating_equipment(row):
            continue
        capability = str(row.get("capability") or "")
        if capability == CAPABILITY_MCP_SERVERS:
            if str(row.get("code") or "") == CODE_NO_MCP_SERVERS:
                no_servers = True
            else:
                servers_unknown = True
            continue
        observed = row.get("observed")
        observed = observed if isinstance(observed, Mapping) else {}
        name = str(observed.get("server") or observed.get("url") or "").strip()
        if name and name not in logins:
            logins.append(name)
    parts: list[str] = []
    if logins:
        parts.append(f"mcp logins: {', '.join(logins)}")
    if no_servers:
        parts.append("mcp servers: none declared")
    if servers_unknown:
        parts.append("mcp servers: unknown")
    if not parts:
        return ""
    return "; ".join(parts) + f" — {NON_GATING_NOTE}"


#: Appended when a report ran without a device identity. ONE string for the
#: CLI register and the agent digest (agent review round 1, NIT-2: the two
#: surfaces had already drifted — "no device identity (identity_missing)" on
#: one, "no mesh identity" on the other).
NO_IDENTITY_LINE = (
    "this device has no device identity (identity_missing): create a network here, or "
    "re-pair with a new invite"
)

#: The empty-report line, shared for the same reason.
NOTHING_TO_CHECK_LINE = "nothing to check: no networks, or no other members yet"


def uplink_lines(check: Mapping[str, Any], state: str) -> list[str]:
    """An ``uplink`` row (``network.uplink``) and its remedies, for ready AND doctor.

    The detail is already composed, localized prose, so it is printed as written
    and never through ``doctor_detail_words`` (whose colon parsing is for dial
    codes). The device row has no label; a per-peer row names the peer.
    """
    label = str(check.get("device_name") or check.get("device_id") or "")
    head = f"{state} uplink" + (f" {label}" if label else "")
    lines = [f"{head}: {check.get('detail', '')}".rstrip()]
    lines.extend(f"    - {remedy}" for remedy in check.get("remedies") or ())
    return lines


def render_check_lines(checks: Iterable[Mapping[str, Any]]) -> list[str]:
    """The ``ready`` rows, one loop for BOTH surfaces (CLI register + digest).

    The two surfaces built these rows separately and had already drifted in
    spacing and in the no-identity sentence (agent review round 1, NIT-2) — a
    drift class where an agent and the person beside it read different words
    about one state. Reachability rows read through :func:`reachability_reading`
    (this verb's register; doctor's renderer conflates a refusal with silence),
    capability rows carry composed sentences, and every remedy indents under
    its row the way the membership lines do. A failed non-gating equipment row
    reads ``warn`` with its clause (design round 1, D1) instead of ``FAIL`` —
    the state that must not read as a blocker on the very surface the operator
    is sent to. The column reads :func:`row_state`, one register with the
    ``state`` cell the machine row facts carry (F8 residual): a reader and a
    row-scanner cannot disagree about whether a row gates.
    """
    from local_operator.resume import doctor_detail_words

    lines: list[str] = []
    for check in checks:
        # The state column comes from the ONE register (:func:`row_state`) —
        # the same computation stamps the ``state`` cell the machine row facts
        # carry (F8 residual), so the column a person reads and the cell a
        # scanner branches on cannot disagree about whether a row gates.
        state = _STATE_COLUMN[row_state(check)]
        kind = str(check.get("check") or "")
        label = str(check.get("device_name") or check.get("device_id") or "")
        if kind == "readiness":
            line = (
                f"{state} {kind} {check.get('capability', '')} {label}: "
                f"{check.get('detail', '')}".rstrip()
            )
            clause = non_gating_clause(check)
            if clause:
                line += f" — {clause}"
            lines.append(line)
        elif kind == "uplink":
            # Remedies included: this branch owns the row's whole reading.
            lines.extend(uplink_lines(check, state))
            continue
        elif kind == "reachability":
            lines.append(
                f"{state} {kind} {label} {check.get('endpoint', '')}: "
                f"{reachability_reading(check)}".rstrip()
            )
        else:
            # identity / network / membership: doctor's grammar, doctor's words.
            lines.append(
                f"{state} {kind} {check.get('device_id', '')} "
                f"{doctor_detail_words(str(check.get('detail', '')))}".rstrip()
            )
        for remedy in check.get("remedies") or ():
            lines.append(f"    - {remedy}")
    return lines


def make_handler(server: "RelayServer") -> Any:
    """The ``net_readiness`` peer-op handler: THIS device's facts, read-only."""

    def _handle(link: "PeerLink", frame: dict[str, Any]) -> dict[str, Any]:
        # Equipment facts are this device's own. Restart authority is different:
        # it is THIS RECEIVER's grant for the authenticated sender, read from
        # the link's network/member ids rather than anything the request claims.
        facts = collect_peer_facts(
            server.root,
            selector=_bounded(frame.get("selector") or "", 240),
            session_id=_bounded(frame.get("session_id") or "", 80),
            repository=(
                frame.get("repository") if isinstance(frame.get("repository"), Mapping) else None
            ),
        )
        facts["restart_authority"] = restart_authority_fact(
            server.root,
            network_id=link.network_id,
            viewer_device_id=link.device_id,
        )
        return facts

    return _handle


def local_handler(server: "RelayServer") -> Any:
    """The ``peer_readiness`` local op: compose the report for one or every peer."""

    def _handle(frame: dict[str, Any]) -> dict[str, Any]:
        return compose(
            server,
            peer=str(frame.get("peer") or ""),
            selector=_bounded(frame.get("selector") or "", 240),
            session_id=_bounded(frame.get("session_id") or "", 80),
            repository=(
                frame.get("repository") if isinstance(frame.get("repository"), Mapping) else None
            ),
        )

    return _handle


def install(server: "RelayServer") -> None:
    """Register this slice's ops on ``server`` (relay construction calls this).

    NOT ``slow``: the peer handler is local file reads. The LOCAL op dials and
    asks, bounded internally by the listing budget the composer starts with,
    exactly like ``net_doctor`` — a control call that can outlast its caller is
    the defect both verbs avoid by holding one budget.
    """
    server.register_ops(
        {"net_readiness": make_handler(server)},
        local_handlers={"peer_readiness": local_handler(server)},
    )
