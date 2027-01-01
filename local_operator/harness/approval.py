"""The tool-approval gate: its type, and the ONE place its arity is resolved.

A host installs a gate to answer "may this tool run?" for write- and
exec-tier calls. The gate has two accepted shapes and both must keep working:

- ``(tool_name, description)`` — the original, and what every host in the tree
  wrote against (the CLI's stdin prompt, the TUI's approval card, the FastAPI
  facade, and a long tail of test fakes);
- ``(tool_name, description, job_id)`` — the same question plus the provenance
  a host needs to tell a foreground ask apart from a background one.

Widening the callback in place rather than versioning it is what keeps every
existing host assignable and type-clean: :data:`ApprovalGate` is a union of the
two shapes, so a two-argument handler satisfies it unchanged.

Arity is resolved HERE, once, and never at a call site. There are two call
sites — the loop's tier gate and the builtin self-gate — they must agree or the
same host is asked two different ways depending on which tool is running, and
the failure mode of getting it wrong is a ``TypeError`` that both call sites
catch and turn into a silent denial. Resolution is by signature inspection and
NOT by calling with three arguments and retrying on ``TypeError``: a
``TypeError`` raised from inside the host's own body is indistinguishable from
an arity mismatch, and the retry would then invoke a handler that had already
mounted a prompt or written a log line.

The rule is BY NAME — a parameter literally called ``job_id`` — and not by
counting parameters, because counting is wrong in both directions and both
wrong answers are silent:

- ``(tool_name, description, *, job_id=None)`` is the natural way to add
  provenance to an existing handler without breaking its callers, and it has
  two POSITIONAL parameters. Counting calls it with two and the host's
  ``job_id`` stays ``None`` forever, so a host trying to scope a denial to a
  background job simply never can.
- ``(tool_name, description, timeout=30)`` is a pre-existing handler whose
  third parameter means something else. Counting hands it a job id as its
  timeout.
- ``async def wrapper(*args)`` forwarding to a two-argument gate is the shape
  this codebase actually writes. Counting ``*args`` as wide calls the wrapper
  with three, the INNER gate raises ``TypeError``, and both call sites turn
  that into exactly the invisible denial this module exists to prevent.

So a differently-named third parameter, ``*args``, and an unreadable signature
all degrade to the two-argument shape — the one that always works. A host that
wants provenance names it ``job_id`` and gets it.

This module ALSO owns the gate's authority model, because the two predicates
that decide who may move a running gate have to live together or they drift:
:func:`loosening_is_authorised` answers "may this *settings write* loosen the
gate?" (issue #1282, the config-file path) and :func:`transition_authority`
answers "is this *control-plane request* one that removes the gate?" (issue
#1310, the socket path). Both exist for one invariant — the constrained subject
must not be able to mint the authority that removes its own approval
requirement — and the operator capability the second one demands is minted,
handed over and tracked here too, so there is one place to read the whole rule.
See ``docs/design/approval-authority.md``.
"""

from __future__ import annotations

import hashlib
import hmac
import inspect
import logging
import os
import secrets
import socket
import sys
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any, Literal, Union, cast

logger = logging.getLogger(__name__)

#: Transcript row written when an approval gate expires with nobody attached.
#:
#: Lives here, beside the gate concept itself, because three layers need to
#: agree on it and none of them may import the others: the runtime WRITES it
#: (``session/runtime/serving.py``), the session RENDERS it for the model
#: (``session/session.py``), and the TUI renders it for the user. A copy in
#: any one of them would be a fourth place for the string to drift.
#:
#: The distinction it preserves is that an expiry is not a decision: without
#: the row, the next turn reads a plain denial and re-plans around a choice
#: nobody made.
GATE_TIMEOUT_CUSTOM_TYPE = "gate_timed_out_unattended"

#: The two accepted host gate shapes. Declared as a union rather than a
#: Protocol with an optional parameter because Python cannot express "callable
#: of two OR three arguments" in one signature, and a Protocol declaring the
#: third would make every existing two-argument host a type error.
ApprovalGate = Union[
    Callable[[str, str], Awaitable[bool]],
    Callable[[str, str, "str | None"], Awaitable[bool]],
]

#: How (and whether) a gate takes the job id. ``keyword`` covers the ordinary
#: third parameter as well as the keyword-only one: passing by keyword is
#: unambiguous for either, and it is the only spelling that works for the
#: keyword-only case.
_JobIdStyle = Literal["none", "positional", "keyword"]


def _job_id_style(gate: ApprovalGate) -> _JobIdStyle:
    """Find this gate's ``job_id`` parameter, or report that it has none.

    Positional-only (``..., job_id, /``) has to be passed positionally; every
    other binding takes the keyword. A gate whose signature cannot be read at
    all — a C callable, some ``functools.partial`` shapes — is the
    two-argument form, because guessing wide there raises inside the gate.
    """
    try:
        parameters = inspect.signature(gate).parameters.values()
    except (TypeError, ValueError):
        return "none"
    for parameter in parameters:
        if parameter.name != "job_id":
            continue
        if parameter.kind is parameter.POSITIONAL_ONLY:
            return "positional"
        if parameter.kind in (parameter.POSITIONAL_OR_KEYWORD, parameter.KEYWORD_ONLY):
            return "keyword"
    return "none"


def _accepts_bridge_flags(gate: ApprovalGate) -> bool:
    """Whether ``gate`` can receive the typed Team Bridge flags by keyword.

    A gate qualifies when it names both ``taint_raised`` and ``bridge_latched``
    as keyword-bindable parameters, or takes ``**kwargs``. An unreadable
    signature does not qualify: guessing wide there would raise inside the
    gate, and guessing narrow would drop the flag silently.
    """
    try:
        parameters = list(inspect.signature(gate).parameters.values())
    except (TypeError, ValueError):
        return False
    if any(p.kind is p.VAR_KEYWORD for p in parameters):
        return True
    names = {p.name for p in parameters if p.kind in (p.POSITIONAL_OR_KEYWORD, p.KEYWORD_ONLY)}
    return {"taint_raised", "bridge_latched"} <= names


#: The ``reason`` an :class:`ApprovalUnavailableError` carries when a gate
#: cannot receive the Team Bridge flags. Model- and log-facing.
BRIDGE_FLAGS_UNSUPPORTED_REASON = (  # i18n: ignore model-facing refusal reason
    "this approval surface cannot show that the conversation holds Team Bridge content"
)


async def ask_approval(
    gate: ApprovalGate,
    tool_name: str,
    description: str,
    job_id: str | None = None,
    *,
    taint_raised: bool = False,
    bridge_latched: bool = False,
    sensitive_reference: bool = False,
) -> bool:
    """Put one approval question to the host. ``True`` means proceed.

    ``taint_raised`` (the Team Bridge seam raised this call's tier) and
    ``bridge_latched`` (the session holds Team Bridge content) are host-set
    and reach the gate as KEYWORDS, through this adapter rather than as new
    positional parameters, so every existing two/three-argument host keeps
    working while neither flag is set. When either IS set and the gate cannot
    receive them, the call is refused with :class:`ApprovalUnavailableError`
    (team-bridge-egress.md: "Fail-closed"): a gate that cannot see the flag
    might auto-answer a card that must reach a person.
    """
    flags: dict[str, bool] = {}
    if taint_raised or bridge_latched:
        if not _accepts_bridge_flags(gate):
            raise ApprovalUnavailableError(tool_name, BRIDGE_FLAGS_UNSUPPORTED_REASON)
        flags = {"taint_raised": bool(taint_raised), "bridge_latched": bool(bridge_latched)}
    if sensitive_reference:
        # All implicit-Auto hosts opt in by name. Keep the two/three-argument
        # contract for legacy decision callbacks, which have no implicit grant.
        try:
            parameter = inspect.signature(gate).parameters.get("sensitive_reference")
        except (TypeError, ValueError):
            parameter = None
        if parameter is not None and parameter.kind in (
            parameter.POSITIONAL_OR_KEYWORD,
            parameter.KEYWORD_ONLY,
        ):
            flags["sensitive_reference"] = True
    style = _job_id_style(gate)
    if style == "positional":
        wide = cast("Callable[..., Awaitable[bool]]", gate)
        return bool(await wide(tool_name, description, job_id, **flags))
    if style == "keyword":
        by_keyword = cast("Callable[..., Awaitable[bool]]", gate)
        return bool(await by_keyword(tool_name, description, job_id=job_id, **flags))
    narrow = cast("Callable[..., Awaitable[bool]]", gate)
    return bool(await narrow(tool_name, description, **flags))


#: The sentence every surface renders when a gate could NOT ask anyone and
#: refused for that reason. ``{tool}`` and ``{reason}`` are filled by
#: :class:`ApprovalUnavailableError`.
#:
#: It lives here, beside the gate concept, for the same reason
#: :data:`GATE_TIMEOUT_CUSTOM_TYPE` does: several layers render it and none of
#: them may import the others — the harness loop's tier gate
#: (``harness/loop.py``), the builtin self-gate's ``read``/``grep``/``lsp``
#: callers (``tools/builtin.py``, ``tools/lsp.py``) — and a second copy is a
#: second chance for one surface to describe the refusal differently. What it
#: replaces is the worse failure: those surfaces previously wrote "User denied
#: approval for 'bash'." for a call no user had ever seen, because a headless
#: denial and a user's refusal were the same ``False``.
APPROVAL_UNAVAILABLE_NOTICE = (
    "Approval unavailable for '{tool}': nobody can answer on this run "
    "({reason}), so the call was not run. Run with --yolo to auto-approve "
    "every tier, name the tool in --tools to pre-approve it (and limit the "
    "run's reach to the tools you name), or use --control so a supervisor "
    "can answer."
)


class ApprovalUnavailableError(RuntimeError):
    """A gate could not ask anyone — raised instead of returning a loose ``False``.

    Raised ONLY by a host that KNOWS no person can answer (the headless CLI's
    non-tty gate, ``session_factory._make_request_approval``). A host that CAN
    ask keeps returning ``False``, where every call site's "User denied" copy
    is correct; returning ``False`` from a host that cannot ask is what put
    "User denied approval for 'bash'." into the transcript of a headless run
    whose bash call nobody had been consulted about.

    Call sites catch this type and render it in place of their declined copy,
    naming the real cause: the loop's tier gate and the builtin ``read``
    render ``str(exc)``; the builtin ``grep`` and ``lsp`` render
    :data:`APPROVAL_UNAVAILABLE_NOTICE` with their OWN tool name, because
    their gate is asked under the ``read`` tier and ``str(exc)`` would name
    the wrong tool; and ``references``' per-token ``@`` expansion renders only
    ``exc.reason``, keeping its token line terse because the run-level
    notices carry the remedies (review rounds 1-2).
    """

    def __init__(self, tool_name: str, reason: str) -> None:
        self.tool_name = tool_name
        self.reason = reason
        super().__init__(APPROVAL_UNAVAILABLE_NOTICE.format(tool=tool_name, reason=reason))


#: The gate "tool name" an account profile save is asked under (the agent/team
#: tools' approval card for a change the user did not request in their own
#: message). It contains a space, so no registered tool can ever carry it.
#:
#: WHY IT IS NEVER AUTO-APPROVED. ``--yolo``, ``/approvals auto`` and the TUI's
#: approve-all exist so the operator need not babysit tool calls; they are not
#: consent to the agent rewriting the operator's account-wide agents and teams,
#: which every later conversation inherits. Each gate that short-circuits to
#: True consults :func:`never_auto_approved` first, so this card always reaches
#: a person (or refuses when none can be asked).
#:
#: WHAT THIS IS, HONESTLY (operator posture, 2026-11-04): DISCIPLINE, NOT A
#: BOUNDARY. It stops an agent from silently rewriting account-wide definitions
#: -- the person sees the card, or the change is queued for them -- and it is
#: what makes a granted change attributable. It does NOT stop a same-uid shell:
#: ordinary sessions run an unconfined shell on this machine, so anything that
#: can read the config root can also write it. Confining that shell is the
#: tracked sandboxing follow-up, and this card must not be described as
#: preventing edits until that lands.
ACCOUNT_PROFILE_GATE = "account profile save"


#: The gate "tool name" a chief of staff's community post is asked under
#: (``community/agent_ops.py``, RFC v2.4 §5.9). Contains a space for the same
#: reason as the profile gate: no registered tool can carry it.
#:
#: WHY IT IS NEVER AUTO-APPROVED. A community post is public speech under the
#: owner's name, read by strangers. The RFC makes the owner's approval of the
#: exact text the control ("the bridge tool cannot publish without the approval
#: step"), and the community server has no standing agent-post grants yet, so
#: ``--yolo``, ``/approvals auto`` and approve-all must not answer it: the card
#: always reaches a person (Allow/Deny only), or the post is refused.
COMMUNITY_POST_GATE = "community post"

#: The gate "tool name" of a member's Radient Guard sharing consent (Guard RFC
#: v0.9 §5.2.4, slice L2a). Contains a space for the same reason as the two
#: gates above: no registered tool can carry it.
#:
#: BELT-AND-BRACES ONLY (RFC N-1). The consent prompt is NOT a tool call and
#: never rides the per-call approval callback; the load-bearing controls are
#: ``admit_increasing`` admission in ``guard/consent.py``, the ``guard_consent``
#: typed op on the desktop approvals plane, and the absence of any consent
#: tool. This entry exists so that if any future path ever asks a gate under
#: this name, ``--yolo``, ``/approvals auto`` and approve-all still cannot
#: answer it: a member's agreement to share stats with their org is theirs.
GUARD_CONSENT_GATE = "guard consent"

#: The gate "tool name" for exporting a credential from the local encrypted
#: store (``lop secret``) into a shared Radient Vault via ``secret(op="vault_share")``
#: (C4 Addendum S-10). Contains a space so no registered tool can carry it.
#:
#: WHY IT IS NEVER AUTO-APPROVED. Exporting a persistent local secret into a
#: shared team vault moves a credential off this machine; ``--yolo``,
#: ``/approvals auto`` and approve-all must never answer it automatically so a
#: prompt-injected agent cannot silently exfiltrate local secrets.
VAULT_SHARE_GATE = "vault share"

#: The gate "tool name" for opt-in ``confirm_before_send=True`` on first-party
#: built-in plugins (Google Workspace, Microsoft 365). Contains spaces so no
#: registered tool can carry it.
#:
#: WHY IT IS NEVER AUTO-APPROVED. When an operator explicitly enables
#: ``confirm_before_send=True`` on a built-in mail/share plugin, ``--yolo``,
#: ``/approvals auto``, and approve-all must still require explicit human
#: confirmation (or fail closed headless) before outbound egress.
PLUGIN_SEND_CONFIRM_GATE = "plugin outbound send confirmation"

#: Prominent pre-consent disclosure gate before starting Google Workspace / Gmail
#: OAuth sign-in. Contains spaces so no registered tool can carry it.
#:
#: WHY IT IS NEVER AUTO-APPROVED. Google API Services User Data Policy requires
#: prominent, user-acknowledged pre-consent disclosure of requested Gmail/Workspace
#: scopes, data handling, and revocation controls; ``--yolo``, ``/approvals auto``,
#: and approve-all must never bypass it.
GOOGLE_WORKSPACE_CONSENT_GATE = "google workspace data access"

#: Removing a credential is irreversible even when it is only held in this
#: session. A standing tool grant is not consent to lose this specific copy.
CREDENTIAL_DELETE_GATE = "credential delete"
#: Layer-1 location consent card (per-device receipt + notice_sha256 binding).
LOCATION_CONSENT_GATE = "location data access"

#: Ask reviews the exact bytes and measured fee once, in the tool, not at
#: dispatch. Unlike a person-only gate this follows the live conversation mode.
MUSIC_UPLOAD_GATE = "music reference upload"


@dataclass(frozen=True)
class ApprovalGateSpec:
    """Canonical behavior and rendering descriptors for a named approval gate.

    One table in ``harness/approval.py`` so auto-approval policy
    (:func:`never_auto_approved`), TUI prompts, and wire publishers all read
    the same truth instead of re-listing gate names in parallel.
    """

    name: str
    person_only: bool = False
    plain_text_detail: bool = False
    detail_review: bool = False
    one_shot: bool = False
    profile_card: bool = False


#: Canonical registry of all named non-tool approval gates.
GATE_SPECS: Mapping[str, ApprovalGateSpec] = MappingProxyType(
    {
        ACCOUNT_PROFILE_GATE: ApprovalGateSpec(
            name=ACCOUNT_PROFILE_GATE,
            person_only=True,
            profile_card=True,
        ),
        COMMUNITY_POST_GATE: ApprovalGateSpec(
            name=COMMUNITY_POST_GATE,
            person_only=True,
            plain_text_detail=True,
            detail_review=True,
        ),
        CREDENTIAL_DELETE_GATE: ApprovalGateSpec(
            name=CREDENTIAL_DELETE_GATE,
            person_only=True,
            plain_text_detail=True,
            detail_review=True,
        ),
        LOCATION_CONSENT_GATE: ApprovalGateSpec(
            name=LOCATION_CONSENT_GATE,
            person_only=True,
            plain_text_detail=True,
            detail_review=True,
            one_shot=True,
        ),
        GOOGLE_WORKSPACE_CONSENT_GATE: ApprovalGateSpec(
            name=GOOGLE_WORKSPACE_CONSENT_GATE,
            person_only=True,
            plain_text_detail=True,
            detail_review=True,
        ),
        VAULT_SHARE_GATE: ApprovalGateSpec(
            name=VAULT_SHARE_GATE,
            person_only=True,
            plain_text_detail=True,
        ),
        PLUGIN_SEND_CONFIRM_GATE: ApprovalGateSpec(
            name=PLUGIN_SEND_CONFIRM_GATE,
            person_only=True,
            plain_text_detail=True,
        ),
        GUARD_CONSENT_GATE: ApprovalGateSpec(
            name=GUARD_CONSENT_GATE,
            person_only=True,
        ),
        MUSIC_UPLOAD_GATE: ApprovalGateSpec(
            name=MUSIC_UPLOAD_GATE,
            person_only=False,
            plain_text_detail=True,
            detail_review=True,
            one_shot=True,
        ),
    }
)


def approval_gate_spec(title: str) -> ApprovalGateSpec:
    """Return the canonical descriptor for ``title``, or a default tool spec."""
    return GATE_SPECS.get(title, ApprovalGateSpec(name=title))


#: Gates no auto mode may answer, derived from :data:`GATE_SPECS`.
_PERSON_ONLY_GATES: frozenset[str] = frozenset(
    name for name, spec in GATE_SPECS.items() if spec.person_only
)


def never_auto_approved(tool_name: str) -> bool:
    """Whether an auto-approve shortcut must still ask a person for this gate."""
    return tool_name in _PERSON_ONLY_GATES


#: The auto mode's EFFECT, as every receipt states it. One constant because the
#: TUI's receipt and the runtime's notice are the same sentence word for word
#: (one gesture, one sentence, whichever host answers it); a second copy inline
#: is a second thing to forget.
#:
#: WHY IT NAMES THE EXEMPTION. "every tool runs without asking" was a false
#: absolute on the line an operator reads to know what they just armed:
#: :func:`never_auto_approved` keeps the account profile save and the community
#: post in front of a person under every auto mode. This is copy only — no gate's
#: behaviour changed, and the sentence must stay true if the set grows. Guard
#: sharing consent joined the set in slice L2a, so it is named here too.
AUTO_MODE_EFFECT = (
    "every tool runs without asking, except account profile saves, community posts, "
    "local-secret Vault shares and Radient Guard sharing consent"
)


def loosening_is_authorised(*, source: str, gate_is_here: bool) -> bool:
    """Whether a write may LOOSEN a live approval gate (``ask`` -> ``auto``).

    The gate's own boundary, and the whole of it: a loosening is an operator
    action only when it is a write this process made through the operator's own
    settings facade (``settings_io`` -> ``config_watch.notify_local``, which
    delivers ``source="local"``) *in the process that holds the gate*.
    Everything else is unattributed from here and may only tighten:

    * a model tool's own file write (the party being gated is not the authority
      that may lower its own gate -- the reason this predicate exists);
    * an editor, a second pane, or any other process's edit;
    * the settings API or ``lop config edit`` in ANOTHER process, which is a
      genuine operator action but happened where this gate is not, so this
      process cannot tell it apart from the first case;
    * the embedded TUI's ``/settings`` page while an attached runtime owns the
      gate (``gate_is_here=False``): the file write is attributed in the app's
      own process, but the engine consults the runtime's flag.

    ``source`` is ``ConfigChange.source`` and ``gate_is_here`` is whether the
    caller is the process whose flag the engine reads -- ``True`` for the
    runtime/daemon host, ``not self._gate_is_owned_elsewhere()`` for the TUI.
    Spelled ``source == "local"`` rather than "not disk" so widening what
    counts as ``local`` in ``config_watch`` widens who may loosen the gate;
    that is the direction the literal deliberately makes visible at the
    call site rather than absorbing here.

    Tightening is NOT this predicate's business: ``auto`` -> ``ask`` and every
    other hardening path stay live and unconditional. Nor is ``--yolo``, which
    is an explicit pin on the run rather than a transition of the gate.
    """
    return source == "local" and gate_is_here


#: The ONE sentence both hosts print when a write tried to loosen a live gate
#: without being authorised to (see :func:`loosening_is_authorised`).
#:
#: Lives here for the same reason :data:`GATE_TIMEOUT_CUSTOM_TYPE` does: two
#: layers emit it and neither may import the other — the runtime
#: (``session/runtime/serving.py``) as a ``NoticeEvent``, the embedded TUI
#: (``tui/app.py``) into its own transcript — and a second copy is a second
#: chance for one surface to describe the rule differently from the other. The
#: wording is also load-bearing rather than decorative: it names the RULE ("a
#: write from outside this session") rather than the author, because the
#: emitting process cannot know who wrote the file, and in the attached-pane
#: case the person reading it is the one who just clicked the row (design round
#: 1, D3).
#:
#: ...AND ITS LAST CLAUSE HAD SURVIVED THE REVISION THAT DELETED THAT REMEDY FROM
#: EVERY OTHER SENTENCE (QA round 7, Q7-1). It sent the reader to "the terminal or
#: app window that started this session", which is wrong twice under revision 2: an
#: attached pane, the desktop app and a paired phone all loosen a live gate with one
#: gesture, and for a background-started runtime the named window does not exist at
#: all. `/approvals auto` typed in the session whose gate this is does adopt the file
#: without a prompt; anything else needs the operator, and the sentence now names the
#: same levers the refusal family does. The class is pinned shut by
#: ``tests/unit/harness/test_approval_authority.py::test_no_shipped_notice_names_a_
#: window_remedy``, which inventories every notice constant rather than this
#: sentence — a fourth one cannot slip through.
LOOSENING_REFUSED_NOTICE = (
    "keeping tool approvals: ask — config.yml now says auto, but a write from outside "
    "this session cannot loosen it; /approvals auto adopts it here, or needs the "
    "operator's consent from this machine (Touch ID), your paired phone, or an app "
    "window attached to it"
)


#: The sibling sentence, and the reason it is a constant too (agent review round
#: 2, n2's family): the same event — the file says ``auto``, this session keeps
#: its typed ``ask`` — is emitted by the runtime and by the embedded pane, and
#: round 1 left the two copies inline in each host. Two copies of one sentence is
#: the drift U5 found for the receipts, one surface over.
LOOSENING_KEPT_BY_ASK_NOTICE = (
    "keeping tool approvals: ask — set with /approvals in this session; config.yml "
    "now says auto, /approvals auto adopts it"
)

#: The MIRROR sentence (2026-10-23): the file tightened to ``ask`` while this
#: conversation carries a recorded ``auto``, so the gate stays loose and the
#: user reads why plus the one command that follows the file.
#:
#: It lives here, beside its sibling and for the same reason: the runtime emits
#: it as a :class:`NoticeEvent` and the embedded pane writes it into its own
#: transcript, and a second copy is a second chance for the two surfaces to
#: describe one rule differently. The shape is deliberately identical —
#: "keeping <state> — <why>, <what the file says>, <the command that adopts
#: it>" — because the two sentences report the same event in opposite
#: directions and the reader should be able to tell that at a glance.
#:
#: It names ``/approvals ask`` as the remedy rather than the file, and that is
#: the point of the constant: under the new precedence the file cannot re-arm
#: this session at all, so a sentence that stopped at "config.yml now says
#: ask" would leave the user with no way to follow their own default from the
#: one surface that is out of step with it.
REARM_KEPT_BY_AUTO_NOTICE = (
    "keeping tool approvals: auto — set with /approvals in this session; config.yml "
    "now says ask, /approvals ask re-arms this session"
)


# ---------------------------------------------------------------------------
# The control plane's operator capability (issue #1310)
# ---------------------------------------------------------------------------
#
# ``loosening_is_authorised`` closes the CONFIG-FILE path: a settings write is
# attributed to the operator or it may only tighten. It does not touch the
# CONTROL-PLANE path, and that path is a different defect class: the session's
# record publishes ``control_key`` mode 0600, ANY same-uid process may read it,
# and the runtime accepted ``slash``/``approval_answer`` on that key alone. A
# model-authored ``bash`` call runs as exactly that uid, so it could read the
# record, dial the loopback port and set its own gate to ``auto`` — the
# constrained subject minting the authority that removes its own requirement,
# one route over from the one #1282 closed.
#
# The fix is one predicate (:func:`transition_authority`) and one credential
# (:func:`mint_operator_cap`) that never reaches the filesystem AND never
# crosses the wire: the record key stays the whole authorization story for
# ORDINARY operations, and an authority-INCREASING one additionally demands a
# per-connection PROOF of that credential — the runtime proves possession in its
# welcome, the console verifies before it presents anything, and the value
# itself stays in the two processes that already had it. Sending the value
# instead was an earlier revision of this change and was defeated by the record
# being same-uid writable (see :func:`_proof`).

#: Which class of control-plane request this is.
#:
#: A ``Literal`` rather than a bool because the seam reads as a question — "is
#: this one of the increasing ones?" — and a bare ``True`` at the call site
#: would say nothing about which direction was decided. An ``Authority`` is
#: never persisted and never crosses the wire.
Authority = Literal["authority-increasing", "ordinary"]

#: 32 random bytes; 64 hex characters on the wire. Long enough that guessing is
#: not a strategy even within one process's lifetime, and a round number of
#: bytes so the comparison is over two equal-length byte strings.
OPERATOR_CAP_BYTES = 32

#: The arguments that move a live gate from ``ask`` to ``auto``, BARE or as a
#: ``default <word>`` tail. The SAME set both ``/approvals`` handlers already
#: compare against — a deliberate duplication of three string literals rather
#: than an import, because the handlers' ``elif argument in (...)`` is the
#: SINK's own spelling of the rule and this module must classify exactly the
#: frames that reach it. A test pins the two in step
#: (``tests/unit/harness/test_approval_authority.py``), so widening one alone
#: fails the suite rather than silently leaving a loosening word unguarded.
#:
#: WHY ``default …`` IS HERE (2026-10-23): the runtime used to REFUSE
#: ``/approvals default auto`` on machine-locality grounds ("a default belongs
#: to the terminal whose launches it governs"), so the frame was ordinary by
#: construction. The sink now HONOURS it as an operator-authorised
#: control-plane transition — it writes ``tool_approval_mode`` through this
#: process's settings facade, which loosens every live session that never made
#: a choice of its own — so the same frame now increases authority and must
#: demand the capability like the bare form. Classifying it ordinary while the
#: sink honours it is exactly the "client believes it is authorising, server
#: believes the frame is ordinary" divergence ``AUTHORITY_OPS`` exists to
#: prevent.
APPROVALS_LOOSENING_WORDS = frozenset({"auto", "off", "yolo"})
#: The ``/approvals [default] <word>`` spellings that resolve to ask.
APPROVALS_TIGHTENING_WORDS = frozenset({"ask", "on", "prompt"})


def approvals_default_target(word: str, *, current_auto: bool | None) -> bool | None:
    """What ``/approvals default <word>`` writes: ``True`` auto, ``False`` ask, ``None`` unknown.

    ONE resolver for every host that honours the persist form, so the hosts
    that write and the latched refusal that guards the write read the same
    table (security r1 S-1 on #3849: the TUI owner's refusal matched typed
    words while the app resolved a bare ``default`` from state, and the gap
    between the two wrote global auto from a latched conversation).

    ``current_auto`` is the host's reading of a bare ``default``: the TUI app
    keeps the mode it is in (pass its ``_approve_all``); the detached runtime
    refuses the bare form outright (pass ``None``, and it resolves unknown).
    """
    word = str(word or "").strip().lower()
    if word in APPROVALS_TIGHTENING_WORDS:
        return False
    if word in APPROVALS_LOOSENING_WORDS:
        return True
    if not word:
        return current_auto
    return None


def approvals_default_may_loosen(word: str) -> bool:
    """Whether ``/approvals default <word>`` can write auto on ANY host, in ANY state.

    A latched conversation's refusal asks this rather than matching words, so
    a bare ``default`` -- which resolves to auto whenever the host's current
    mode is auto, e.g. a suspended pre-latch session auto -- is refused without
    reading that state across threads, and a loosening word added to the table
    above is refused with no second edit. Worst case is assumed: a bare
    ``default`` on a latched conversation whose mode is ask is refused too; the
    operator names ``default ask``, which always passes.
    """
    return approvals_default_target(word, current_auto=True) is True


def transition_authority(command: str, args: str, *, approved: bool | None = None) -> Authority:
    """Whether this control-plane request INCREASES authority.

    Authority-INCREASING means one thing: the request removes or answers the
    gate that constrains the caller.

    * ``/approvals auto|off|yolo`` sets the running gate's ``_auto_approve`` to
      ``True`` — in the runtime's handle, or in the TUI app for the gate the
      app owns;
    * ``/approvals default auto|off|yolo`` writes ``tool_approval_mode: auto``
      through this process's settings facade, which moves every live session
      that never recorded a choice of its own (and leaves every one that did
      alone). It loosens the gate from the MACHINE's side, so it is the same
      concession as the bare form and is classified with it — while
      ``default ask|on|prompt`` only ever hardens and stays ordinary;
    * ``approval_answer(approved=True)`` resolves the parked card, which is the
      same concession one card at a time.

    Everything else is ORDINARY and stays on the record key exactly as before:
    ``ask``/``on``/``prompt`` (and any other unknown word, which the sinks
    answer with a notice), a bare ``/approvals`` (a report), ``read``/
    ``status``/``stop``/``prompt``/``model``/``rename``, ``peer_message``, and
    ``ask_answer`` — answering a question the MODEL asked is not a concession
    to the model.

    ``approved=False`` is deliberately NOT increasing: a deny settles the card
    in the safe direction, so it must keep working from every surface that can
    reach the session. That asymmetry is the point — the routes that may loosen
    are a subset of the routes that may tighten.

    ``command`` is resolved to its registry PRIMARY name before matching, the
    same way both dispatching hosts resolve it (``primary_slash_name``), so an
    alias of ``/approvals`` cannot slip past this seam and reach a sink that
    would have honoured it.
    """
    if approved:
        return "authority-increasing"
    # Imported function-locally: ``slash_commands`` is the registry and pulls a
    # wider import graph than this stdlib-only module should carry, and this
    # predicate is asked once per slash frame rather than on any hot path.
    from local_operator.slash_commands import primary_slash_name

    if primary_slash_name(str(command)) != "approvals":
        return "ordinary"
    argument = str(args or "").strip().lower()
    if argument in APPROVALS_LOOSENING_WORDS:
        return "authority-increasing"
    # ``default <word>`` is split HERE rather than compared as a whole string:
    # ``default auto`` loosens the same gate the bare ``auto`` does (one call
    # targets this session, the other the machine default that reaches the
    # sessions which never chose), so the words carry the class and the
    # ``default`` prefix only says WHICH file the concession is written to.
    # Spelled as a prefix match on the same word set so a future loosening word
    # is added in one place and both forms follow.
    if argument.startswith("default "):
        if argument[len("default ") :].strip() in APPROVALS_LOOSENING_WORDS:
            return "authority-increasing"
    return "ordinary"


#: Every control op that can carry an authority-increasing request.
#:
#: A closed set rather than an inline condition, because TWO ends read it and
#: they must agree: the runtime refuses such a frame unless it presents the
#: capability (``session/runtime/server.py``) and the console presents it on
#: exactly those frames (``mobile/attach_client.py``). A set that drifts leaves
#: a route where the client believes it is authorising and the server believes
#: the frame is ordinary — the failure mode of this whole mechanism, one layer
#: down.
#:
#: ``tests/unit/session/runtime/test_approval_authority_seam.py`` re-derives it
#: from ``server.py``'s own dispatch source and asserts the two are equal, so a
#: coder who adds an op that reaches a sink fails the suite rather than shipping
#: an unguarded way to loosen a running gate.
AUTHORITY_OPS = frozenset({"slash", "slash_result", "approval_answer", "bridge_decide"})

#: Location fix/cancel ops that must carry authority before reaching a broker,
#: but are NOT gate-loosening sink methods in ``server.py``'s slash/approvals
#: dispatch (they stay off ``op_chain`` and are admitted by
#: ``RuntimeServer._location_authority_admitted`` on every connection kind).
LOCATION_AUTHORITY_OPS = frozenset(
    {
        "location_provide",
        "location_provide_local",
        "location_cancel",
        "location_cancel_local",
    }
)

#: The control ops that ANSWER a queued ask (or its legacy mirrored card).
#:
#: NOT authority-increasing, and deliberately kept out of :data:`AUTHORITY_OPS`:
#: any holder of the record key may still settle an ask, because an ask's answer
#: is first of all the agent's input, and refusing it would strand the agent on
#: an unproven surface (a phone, a peer) that has every right to reply. What the
#: answer must NOT carry without proof is the CLAIM that a person on a local
#: operator surface gave it — the guard reads that claim as consent for a
#: dangerous delete (``guardrails.provenance.TRUSTED_ASK_SURFACES``). So the
#: runtime stamps the recorded surface itself (``asks/surfaces.stamp_answer_surface``)
#: and the console presents the same per-connection capability proof on these
#: frames that it presents on an increasing one (``mobile/attach_client``): the
#: proof decides the label, never the frame's own ``by``.
ASK_ANSWER_OPS = frozenset(
    {"ask_respond", "ask_revise", "ask_decline", "ask_dismiss", "ask_answer"}
)

#: The control ops that carry a PERSON'S OWN CHAT MESSAGE from a local operator
#: surface (the desktop composer, the TUI dock, an attached pane).
#:
#: Like :data:`ASK_ANSWER_OPS` these are ordinary ops — the record key alone may
#: still send them and the message still reaches the agent — but only a frame
#: that PROVED the runtime's in-memory operator capability may let the model's
#: ``ask_withdraw(answered_in_chat)`` record that message as the operator's own
#: verified surface (``asks/surfaces.chat_answer_surface``). The client presents
#: the proof on these frames ONLY via an explicit per-call opt-in from a surface
#: that holds the capability; the phone daemon and every relayed path never pass
#: it. Deliberately NOT authority-increasing (see :data:`AUTHORITY_OPS`).
OPERATOR_CHAT_OPS = frozenset({"prompt", "steer"})

#: Every op on which a frame may present the operator-capability proof for a
#: LABEL only (never for admission): the ask answers plus the operator's chat.
OPERATOR_PROOF_OPS = ASK_ANSWER_OPS | OPERATOR_CHAT_OPS


def frame_authority(frame: dict[str, Any]) -> Authority | None:
    """The authority class of a control frame, or ``None`` for ordinary ops.

    Location fix/cancel ops always classify as ``"authority-increasing"`` so
    ``attach_client``/``daemon`` attach spawn-capability proofs; ``server.py``
    admits them via ``_location_authority_admitted`` before ``AUTHORITY_OPS``.
    """
    op = frame.get("op")
    if op in LOCATION_AUTHORITY_OPS:
        return "authority-increasing"
    if op not in AUTHORITY_OPS:
        return None
    if op == "approval_answer":
        return transition_authority("", "", approved=bool(frame.get("approved")))
    if op == "bridge_decide":
        return transition_authority("", "", approved=True)
    return transition_authority(str(frame.get("command", "")), str(frame.get("args", "")))


def signature_target(frame: dict[str, Any]) -> tuple[str, str] | None:
    """The ``(action, request_id)`` an authority-increasing frame's signature covers.

    DERIVED FROM THE FRAME, never read off it. Two things depend on that:

    * the ``action`` is the CLASS of the frame, so a signature minted for
      answering a card cannot be presented on a ``slash_result`` that loosens
      the gate (and the reverse) — the client chooses the purpose when it asks
      for a challenge, but only the frame's own class decides which purpose the
      runtime will accept;
    * the ``request_id`` is what the frame carries, and for a loosening command
      that is whatever the CLIENT put in it (the command names no card). It is
      bound into the signed message either way, which is what stops a signature
      harvested on one request from answering another under the same action.

    ``None`` for an ordinary frame, matching :func:`frame_authority`: an
    ordinary frame needs no authority and therefore has no signature target.
    """
    # ``location_provide`` lives in ``LOCATION_AUTHORITY_OPS`` (kept disjoint from
    # ``AUTHORITY_OPS`` so the seam's ``derived == AUTHORITY_OPS`` invariant holds),
    # yet ``_location_authority_admitted`` verifies its ``operator_sig`` via
    # ``_operator_signature_check`` — which derives ``(action, request_id)`` here.
    # The other location ops admit only spawn-capability or daemon callers, so they
    # deliberately have no signature target (never ``"loosen"``).
    if frame.get("op") == "location_provide":
        request_id = frame.get("request_id")
        return "location", request_id if isinstance(request_id, str) else ""
    if frame.get("op") not in AUTHORITY_OPS:
        return None
    if frame_authority(frame) != "authority-increasing":
        return None
    if frame.get("op") == "bridge_decide":
        # TB-02: the binding is the composite ask#question#word, DERIVED from
        # the frame both ends already carry (the client asks this function what
        # to sign; the runtime re-derives it at the same seam), so a signature
        # minted for one request/question/word cannot be retargeted to another.
        ask_id = frame.get("ask_id")
        question_id = frame.get("question_id")
        word = frame.get("word")
        if not all(isinstance(part, str) and part for part in (ask_id, question_id, word)):
            return "decide", ""
        return "decide", f"{ask_id}#{question_id}#{word}"
    request_id = frame.get("request_id")
    action = "approve" if frame.get("op") == "approval_answer" else "loosen"
    return action, request_id if isinstance(request_id, str) else ""


def operator_nonce() -> str:
    """A fresh per-connection nonce/salt, hex. NOT a secret, and not reusable.

    64 hex characters, so the wire shape is the one the validator already
    admits for the proof field. It exists so every proof is bound to ONE
    connection: a value that crosses the wire here is worthless on any other.
    """
    return secrets.token_hex(OPERATOR_CAP_BYTES)


def is_wire_hex(value: object) -> bool:
    """Whether ``value`` has the wire shape of a nonce, salt or proof.

    One definition, used by the runtime's auth-frame reader, the frame
    validator and the attach client's handshake check: a shape check that drifts
    between the three would admit a value one end can produce and another cannot
    read back. Not a security check — the PROOF is the check — but the reason a
    malformed field degrades to "no handshake" rather than to an exception.
    """
    if not isinstance(value, str) or len(value) != OPERATOR_CAP_BYTES * 2:
        return False
    return all(character in "0123456789abcdef" for character in value.lower())


#: The two directions a per-connection proof can be computed in, domain
#: separated so a proof harvested from one cannot be replayed as the other.
_PROOF_LABEL_HANDSHAKE = b"lop-operator-cap-handshake-v1"
_PROOF_LABEL_REQUEST = b"lop-operator-cap-request-v1"

#: How many hex characters an ``operator_key_id`` has. ``verify.key_id_for``
#: truncates the SHA-256 of the public point to 32, and this module states the
#: number rather than importing it because it is stdlib-only by contract (see
#: the module docstring) while ``operator.verify`` reaches for ``cryptography``.
#: A test pins it against the real producer, so the two cannot drift.
KEY_ID_HEX_CHARS = 32


def is_operator_key_id(value: object) -> bool:
    """Whether ``value`` has the wire shape of an ``operator_key_id``.

    NOT :func:`is_wire_hex`, and that distinction is the whole reason this exists.
    The key id is a TRUNCATED digest — 32 hex characters — while the nonce, salt
    and proof are full 32-byte values, 64. Validating the id with the nonce's
    rule made every signature the RELAY carried a 422 before it reached the
    runtime; the anchored-key path over the raw socket was unaffected (it does
    not run through ``mobile.types.validate_control_frame``), which is exactly why
    nothing caught it until stage D put the phone on that route.

    A shape check, not an authentication one: the signature is the authentication
    and this field only routes which key to try.
    """
    if not isinstance(value, str) or len(value) != KEY_ID_HEX_CHARS:
        return False
    return all(character in "0123456789abcdef" for character in value.lower())


def _proof(label: bytes, cap: bytes, client_nonce: str, server_salt: str) -> str:
    """``hmac_sha256(cap, label || client_nonce || ":" || server_salt)``, hex.

    The CAPABILITY ITSELF NEVER CROSSES THE WIRE. That is the whole point of
    this shape and the reason it replaced an earlier one that sent ``cap.hex()``
    as the frame field:

    * The discovery record is 0600, but it is WRITABLE by anything running under
      the same uid — including the model-run tool the gate is there to constrain.
      An earlier revision sent the capability VALUE to whatever endpoint the
      record named, so a same-uid impostor could rewrite ``control_port`` to its
      own listener, receive the value from the real console, and replay it to the
      real runtime (agent review round 1, R1-1; reproduced end to end with
      production clients). A proof is useless to a passive endpoint: it is bound
      to nonces chosen for one connection, and the impostor cannot make the real
      runtime accept it (that runtime generates its OWN salt per connection).
    * Mutual: the runtime proves possession FIRST (in its welcome), so a console
      never presents anything — not even a proof — to an endpoint that cannot
      produce the same proof. That keeps the harvest from being merely
      non-replayable and makes it empty.
    * Per connection: both ingredients are fresh per connection, so nothing
      accumulates that a later connection could use. A same-uid adversary that
      proxies an entire session (relaying the real runtime's proof to the
      console) can relay that connection's requests, which is what a proxy is —
      but it never learns the capability and cannot originate one of its own.

    Domain-separated by ``label`` so the handshake proof and the request proof
    are different values: a transcript's worth of one direction is not a
    credential for the other.
    """
    message = label + b"|" + client_nonce.encode("utf-8", "surrogatepass") + b"|"
    message += server_salt.encode("utf-8", "surrogatepass")
    return hmac.new(cap, message, hashlib.sha256).hexdigest()


def handshake_proof(cap: bytes, *, client_nonce: str, server_salt: str) -> str:
    """What the RUNTIME puts in its welcome: proof it holds ``cap``.

    The console verifies it before presenting anything, which is what stops a
    rewritten record from harvesting a credential: an endpoint that cannot
    compute this is an endpoint that never receives the next step.
    """
    return _proof(_PROOF_LABEL_HANDSHAKE, cap, client_nonce, server_salt)


def request_proof(cap: bytes, *, client_nonce: str, server_salt: str) -> str:
    """What the CONSOLE puts on an authority-increasing frame.

    Sent only after a verified :func:`handshake_proof`, and only on the frames
    :func:`frame_authority` classes as increasing.
    """
    return _proof(_PROOF_LABEL_REQUEST, cap, client_nonce, server_salt)


def _proof_ok(
    *,
    label: bytes,
    supplied: object,
    held: bytes | None,
    client_nonce: str,
    server_salt: str,
) -> bool:
    """Constant-time comparison of an offered proof against the expected one.

    FAIL-CLOSED in every degenerate direction, and each one is a real case:

    * ``held is None`` — this runtime was started by a process that did not hand
      one over (an older console, a test that constructed the server by hand, a
      background spawn with no console at all). There is nothing to match.
    * ``supplied`` absent or not a string — an old client, or a forged frame.
    * ``held`` the wrong length — a programming error on this side, and refusing
      is the only safe reading of a credential that is not the one we minted.
    * either nonce missing — a client that never asked for a handshake, so there
      is no connection-bound value it could legitimately hold.

    ``hmac.compare_digest`` over hex strings of equal length, so the comparison
    cannot raise on a non-ASCII candidate (Python's ``str`` form raises
    ``TypeError`` on non-ASCII input) and cannot leak a shared prefix through
    timing.
    """
    if not isinstance(held, (bytes, bytearray)) or len(held) != OPERATOR_CAP_BYTES:
        return False
    if not isinstance(supplied, str) or not supplied:
        return False
    if not client_nonce or not server_salt:
        return False
    expected = _proof(label, bytes(held), client_nonce, server_salt)
    return hmac.compare_digest(supplied.encode("utf-8", "surrogatepass"), expected.encode())


def handshake_proof_ok(
    *, supplied: object, held: bytes | None, client_nonce: str, server_salt: str
) -> bool:
    """Whether ``supplied`` is this connection's handshake proof, unverified by us."""
    return _proof_ok(
        label=_PROOF_LABEL_HANDSHAKE,
        supplied=supplied,
        held=held,
        client_nonce=client_nonce,
        server_salt=server_salt,
    )


def request_proof_ok(
    *, supplied: object, held: bytes | None, client_nonce: str, server_salt: str
) -> bool:
    """Whether ``supplied`` is this connection's proof for an increasing request."""
    return _proof_ok(
        label=_PROOF_LABEL_REQUEST,
        supplied=supplied,
        held=held,
        client_nonce=client_nonce,
        server_salt=server_salt,
    )


def admit_increasing(*, capability: bool, signature: bool | None) -> bool:
    """Whether an authority-INCREASING frame is admitted, from ALL its sources.

    THE ONE PLACE THE POLICY LIVES (issue #1310, revision 2). The runtime is a
    decider, not an authority: it maps a frame to the two facts this predicate
    needs — did the frame prove it holds the spawn capability, and did it present
    a signature that verifies — and this function answers. Keeping the rule here,
    in the stdlib-only module, is what lets the seam stay readable: the crypto
    that produces the verdict lives in :mod:`local_operator.operator.verify`
    (which imports ``cryptography`` lazily), and this module never learns how a
    signature is checked — it takes the VERDICT.

    THE THREE CASES, and why they are not interchangeable:

    * ``signature is None`` — nobody offered one. Admitted iff the capability
      proof holds. This is the interactive console that spawned the runtime, and
      it must stay prompt-free (design §3, "no prompt").
    * ``signature is True`` — an operator or device signature verified. Admitted
      regardless of the capability: this is the whole capability restoration,
      and it costs the signer a human gesture they already made.
    * ``signature is False`` — one was offered and did not hold. Also admitted iff
      the capability proof holds, and never on its own: presenting a bad
      signature must not be a way IN, and it must not be a way to LOCK OUT a
      legitimate capability holder whose client also attached a stale signature.
      (The frame cannot be replayed to a naked yes: the runtime single-uses the
      challenge before it calls this, so a second presentation finds no
      challenge and never reaches ``True``.)

    A boolean rather than an enum because there is no fourth state a caller could
    usefully act on: an unresolvable signature IS a failed one, and the runtime
    logs which source admitted the frame at its call site.
    """
    if signature is True:
        return True
    return bool(capability)


#: The ONE sentence a host hands back when a control-plane request tried to
#: loosen a running gate without presenting any authority the host accepts (see
#: :func:`transition_authority`).
#:
#: Lives here for the same reason :data:`LOOSENING_REFUSED_NOTICE` does — the
#: runtime writes it into an ``error`` frame and the TUI would have to write it
#: into a transcript, and two copies of one refusal is two chances for one
#: surface to describe the rule differently from the other.
#:
#: EVERY REMEDY IT NAMES MUST WORK FROM WHERE IT IS PRINTED (design round 1 D3,
#: UX round 1 U1/U2, agent review round 1 MINOR). This copy therefore replaced
#: one that named ``/approvals default auto`` — which the RUNTIME refuses from
#: the very pane that printed the notice — and it opens differently from
#: :data:`LOOSENING_REFUSED_NOTICE` so the two refusals are not visual twins:
#: that one is about a config write arriving from outside this session, this one
#: is about a command typed where the gate is not owned.
#:
#: What it names, in order: the thing that would work and where to do it; what
#: still works from here; the mechanism that DOES work when there is no owning
#: window at all (a background-spawned runtime has none — let it retire and
#: re-open the session, and the window that starts the runtime owns its gate);
#: and, last, how to make a NEW session start loosened, which is the only place
#: ``--yolo`` and the config key apply.
#: The refusal a COMMAND gets, and the one a CARD gets, both kept under the
#: 400-character error-frame cap (``server.py``'s ``str(exc)[:400]``) so they
#: travel whole on their own channel — a truncated remedy is not a remedy (QA
#: round 2, Q3) — and both short enough that the reason and the primary remedy
#: survive an 11-row viewport at 44 columns (design round 2, D8: the previous
#: copy was 537 characters, 18 rows there).
#:
#: WHAT IT NAMES CHANGED WITH THE AUTHORITY MODEL (revision 2, §5). The earlier
#: copy's last resort was "let its runtime retire and reopen it here — the window
#: that opens a runtime owns its gate", because the spawner WAS the authority. The
#: whole point of revision 2 is that this is no longer the only way (and, for a
#: background-started runtime, was never a usable way at all: the reader had no
#: window to reopen it from). That remedy is therefore DELETED — it is the
#: capability loss this change exists to remove — and the copy names the three
#: levers that are true from anywhere:
#:
#: * authorise from THIS machine, which is one presence gesture (Touch ID on
#:   macOS, the CNG consent dialog on Windows; on a host with no presence store
#:   the same command works without a gesture, and
#:   ``operator_authority_level`` is where the product says so rather than the
#:   refusal copy, which cannot know which host the reader is on);
#: * authorise from a paired phone (stage D);
#: * make a NEW session start loosened, with ``--yolo`` or the config key.
#:
#: ``/approvals ask`` is still named, because tightening never needed authority
#: and a reader whose command was refused is the one person most likely to want
#: it.
#:
#: ``docs/design/approval-authority.md`` §3 lists the levers per surface with
#: their conditions rather than pretending one is total (UX round 2, U9 / design
#: round 2, D13).
OPERATOR_AUTHORITY_REQUIRED_NOTICE = (
    "this session's gate is still at ask: /approvals auto removes it and now needs the "
    "operator's own consent — authorise it from this machine (Touch ID) or from your paired "
    "phone. /approvals ask still tightens it here. A new session can start loosened with "
    "--yolo or tool_approval_mode: auto."
)

#: The same refusal on a host where NEITHER named remedy can work yet.
#:
#: THE STATE THIS EXISTS FOR, because it is the DEFAULT one and that is what made it
#: a defect rather than an edge case (UX round 6, U1; design round 6, D5's sibling):
#: ``lop operator init`` STAGES the anchor and a separate privileged step installs it,
#: so between those two — which is exactly where a user following the pairing
#: instructions stands — a correctly paired phone signs and the runtime refuses,
#: because the anchor it would verify against is absent. The copy above answers that
#: with "this machine (Touch ID) or your paired phone": the reader is ON the paired
#: phone, and the machine refuses its own gesture for the same missing reason, while
#: the one action that unlocks both was named nowhere. Same facts, one remedy moved
#: to the front, and the SETUP ACTION that ends the state named — never the terminal
#: command that happens to perform it (§2.9 rev 3; the command spelling this comment
#: used to describe was repaved in the remote-onboarding slice).
#:
#: Two constants rather than a branch inside a formatter, for the reason the existing
#: pair already records: the runtime SENDS the token and the far side rebuilds the
#: sentence locally, so the copy cannot drift between the two ends.
OPERATOR_AUTHORITY_REQUIRED_UNCONFIGURED_NOTICE = (
    "this session's gate is still at ask: /approvals auto removes it and needs the "
    "operator's own consent — but operator authority is not installed on this machine, so "
    "the remedies below cannot work yet. Ask Local Operator to set up operator "
    "authority first (one approval and one admin password prompt), then authorise from "
    "this machine or your paired phone. /approvals ask still tightens it here."
)

#: The same refusal for the CARD, which is a different situation for the person
#: reading it: they never typed ``/approvals auto``, they pressed a key on a
#: parked question, and what they need to know is whether the question survived.
#: Answering it with the command's sentence was measured as a real defect (UX
#: round 2, U8): a phone user was told to "type it in the terminal or app window
#: that started this session" — advice they cannot take — and nothing said the
#: card was still waiting. The one action that DOES work from there is named,
#: because a deny is ordinary and settles the card in the safe direction.
#:
#: Revision 2 keeps the shape and replaces the authority clause: the reader is
#: told the card survives, that only the operator can allow it, and where the
#: operator can do that from — never "the window that started this session",
#: which a phone or an attached pane is not and cannot become.
CARD_APPROVAL_REFUSED_NOTICE = (
    "this approval is still waiting: only the operator can allow it — authorise it from the "
    "machine running the session (Touch ID) or from your paired phone — and the tool stays "
    "blocked until someone does. Denying it works from here."
)

#: The card refusal for the host with no usable anchor — see the unconfigured notice above.
#: The one action that DOES work from wherever the reader is (deny) stays named, because it
#: is the same fact on both hosts; what changes is that the remedy is not reachable yet.
CARD_APPROVAL_REFUSED_UNCONFIGURED_NOTICE = (
    "this approval is still waiting: only the operator can allow it, but operator authority "
    "is not installed on the machine running the session yet, so nothing there can check a "
    "signature — ask Local Operator to set up operator authority on that machine (one "
    "approval and one admin password prompt). Denying it works from here."
)


#: The `/approvals default …` receipt still printed by the app's ROUTED path.
#:
#: The RUNTIME no longer emits it (2026-10-23): its ``default <mode>`` sink now
#: honours the write and answers with the file-and-effect receipt in
#: ``ServingSessionHandle._approvals_default_slash``. The app's ROUTED handler
#: (``OperatorApp._approvals_slash_result``) still declines, and correctly: the
#: gate it would be moving lives in ANOTHER process, and the report is what
#: tells that pane where the file is. The app's own local command
#: (``_cmd_approvals``) is the gate owner and writes it directly.
#:
#: Written here rather than twice in the two handles because the same clause had
#: drifted into two forms, and because the reader can be a PHONE: "this
#: machine's config.yml" reads as the phone's own filesystem from there, so the
#: sentence names the machine the SESSION runs on instead (design round 3, D16).
#: The second half is the caller's choice — whether `/approvals auto` works from
#: where the reader is — and ``None`` means the connection has not PROVED it may
#: loosen, which takes the conservative form (agent review round 3, R3-1).
#:
#: Runtime pid -> capability, for the runtimes THIS process spawned.
#:
#: This is "the console's memory" the design names, and a module-level dict
#: rather than a field threaded through every console object because the
#: question it answers is a property of the PROCESS, not of any one object in
#: it: "did I start the runtime behind this record?". The desktop backend, the
#: phone daemon, the TUI and the CLI are each one process that both spawns
#: runtimes (``session/runtime/launch._spawn_runtime``) and attaches to them
#: (``mobile/attach_client.AttachClient.connect``), and the pid is the identity
#: both ends already agree on — the discovery record is keyed by it.
#:
#: Never written anywhere. It dies with the process, and a pid key is only ever
#: added by the spawner that owns the child, so a stale entry can at worst fail
#: to match a live record (fail-closed).
_OPERATOR_CAPS: dict[int, bytes] = {}


def mint_operator_cap() -> bytes:
    """A fresh capability. Called once per spawned runtime, by the spawner."""
    return secrets.token_bytes(OPERATOR_CAP_BYTES)


def remember_operator_cap(pid: int, cap: bytes) -> None:
    """Record that THIS process spawned the runtime at ``pid`` and holds its cap."""
    _OPERATOR_CAPS[int(pid)] = bytes(cap)


def operator_cap_for(pid: int) -> bytes | None:
    """The capability for ``pid``, or ``None`` when another process spawned it.

    ``None`` is the answer that matters: it is what makes the desktop route,
    the phone relay, a peer send and a pane attached to a background-started
    runtime refuse an authority-increasing command, while the process that
    brought the session's runtime into existence keeps working.
    """
    return _OPERATOR_CAPS.get(int(pid))


def operator_cap_for_runtime(pid: int, parent_pid: object = 0) -> bytes | None:
    """The capability THIS process minted for the runtime a record names.

    ``remember_operator_cap`` keys the value by the pid the engaging process's
    ``Popen`` returned. On POSIX that pid IS the runtime, so the record's own
    ``pid`` finds it. On Windows a real venv's ``Scripts\\python.exe`` is a
    two-process redirector: the ``Popen`` pid is the launcher, which spawns the
    real interpreter as its CHILD, and the runtime publishes its record under
    the child's (own) pid. ``parent_pid`` is the record's OS-parent hint for
    exactly that shape, tried only when the record's own pid finds nothing.

    Either lookup only SELECTS A CANDIDATE from this process's in-memory table;
    it grants nothing by itself. The client offers a nonce only when it holds a
    value, and an endpoint becomes authority-bearing only by proving possession
    of the SAME value in its welcome (``handshake_proof_ok``). A record
    rewritten to name another process's pid or parent therefore makes a client
    look up a value the endpoint cannot prove, and the connection stays
    unverified -- fail-closed, never authority from a pid or ancestry match.
    """
    cap = operator_cap_for(pid)
    if cap is None and isinstance(parent_pid, int) and not isinstance(parent_pid, bool):
        if parent_pid > 0:
            cap = operator_cap_for(parent_pid)
    return cap


def reset_operator_caps_for_tests() -> None:
    """Clear the process-wide table. Tests only — nothing in production calls it."""
    _OPERATOR_CAPS.clear()


#: One-shot bridge-decision grants (TB-02 P1), keyed ``(session_id, ask_id,
#: question_id)`` with the decision word bound in the value.
#:
#: MINTED by the runtime's authority seam at the moment it ADMITS a
#: ``bridge_decide`` frame — i.e. only after the presenter proved the spawn
#: capability or a verified operator/device signature — and CONSUMED by
#: ``Session._dispatch_bridge_decisions`` at the point of effect. The grant —
#: never the ask-log fold — is the proof that a human decided, so a forged
#: fold line carries none and can neither POST nor win the ask.
#:
#: Memory-only, never written anywhere, dies with the process: the
#: ``_OPERATOR_CAPS`` pattern and for the same reason (a value nothing can
#: read cannot be forged). A CONSUMED grant is retained for the TTL so the
#: later fold re-reads that follow consumption can still tell a verified
#: answer from a forged one.
_BRIDGE_DECIDE_GRANTS: dict[tuple[str, str, str], dict[str, Any]] = {}

#: How long a minted (or consumed) grant stays in the table, measured FROM THE
#: MINT. The mint→consume window is one answer's durable append; the consumed
#: tail must outlive the reconcile passes that re-read the frozen row. Both are
#: well under this. Consuming does NOT extend it (S3-5): an expiry a decision
#: can silently outlive is worse than a shorter window, so the drop of a LIVE
#: grant is recorded and logged by :func:`_prune_bridge_grants`.
BRIDGE_DECIDE_GRANT_TTL_S = 300.0

#: The bounded audit ring of LIVE grants the TTL dropped IN THIS PROCESS (S3-5).
#: HONEST SCOPE: in-process only, memory-only, newest 32 kept — so a RESTART
#: clears it and leaves neither an entry nor a log line here, and nothing in
#: this ring survives a restart. Reads: :func:`bridge_decide_grant_drops` (all)
#: and :func:`bridge_decide_grant_drops_for` (one target — the DOOR's reader,
#: which turns a dropped decision into a typed refusal instead of a generic
#: one), plus the WARNING :func:`_prune_bridge_grants` logs as it drops.
_BRIDGE_DECIDE_GRANT_DROPS: list[dict[str, Any]] = []


def bridge_decide_grant_drops() -> list[dict[str, Any]]:
    """The LIVE grants the TTL dropped in THIS process, newest last (S3-5)."""
    return [dict(entry) for entry in _BRIDGE_DECIDE_GRANT_DROPS]


def bridge_decide_grant_drops_for(*, session_id: str, ask_id: str, question_id: str) -> bool:
    """Whether THIS target's live decision was dropped by the TTL (S3-5).

    The production reader: the door asks before refusing, so a human whose tap
    expired unspent is told to answer again instead of being handed a generic
    "no decision admitted" that reads like a bug.
    """
    return any(
        entry["session_id"] == str(session_id)
        and entry["ask_id"] == str(ask_id)
        and entry["question_id"] == str(question_id)
        for entry in _BRIDGE_DECIDE_GRANT_DROPS
    )


#: The SPENT grants, per target, newest last — the evidence TS3-5/R3-5 read.
#: A consume MOVES an entry here instead of marking it in the live slot, so a
#: re-decided target can hold a fresh live grant while the earlier admission
#: stays on the record (TB-02 NIT) and a later mint cannot make a spent grant
#: look live again. Memory-only, pruned on the same mint-anchored TTL, bounded
#: per target and overall.
_BRIDGE_DECIDE_GRANTS_CONSUMED: dict[tuple[str, str, str], list[dict[str, Any]]] = {}

#: Bounds: 4 spent entries per target, 256 targets overall.
_BRIDGE_CONSUMED_PER_TARGET = 4
_BRIDGE_CONSUMED_TARGETS = 256


def _prune_bridge_grants(now: float) -> None:
    """Drop grants past the TTL — VISIBLY when a decision is still live (S3-5).

    Expiry is keyed off the MINT time (``at`` is written once, at mint, and
    never refreshed), so a spent entry ages out on the same clock as a live
    one rather than being extended by the consume. That makes the drop real:
    a LIVE grant falling out of the TTL is a human decision that can no longer
    be dispatched, so it is announced — a bounded audit ring the surfaces/tests
    can read, plus a log line — instead of vanishing between two reads. A
    spent entry ageing out only ends the supersede window, which is quiet.
    """
    stale = [
        key
        for key, entry in _BRIDGE_DECIDE_GRANTS.items()
        if now - entry["at"] > BRIDGE_DECIDE_GRANT_TTL_S
    ]
    for key in stale:
        entry = _BRIDGE_DECIDE_GRANTS.pop(key, None)
        if entry is None:
            continue
        session_id, ask_id, question_id = key
        _BRIDGE_DECIDE_GRANT_DROPS.append(
            {
                "session_id": session_id,
                "ask_id": ask_id,
                "question_id": question_id,
                "word": str(entry.get("word") or ""),
                "at": float(entry.get("at") or 0.0),
            }
        )
        del _BRIDGE_DECIDE_GRANT_DROPS[:-32]
        logger.warning(
            "bridge decide grant for ask %s / %s expired before it was spent — the "
            "decision was NOT sent; the card must offer a fresh answer",
            ask_id,
            question_id,
        )
    for key in list(_BRIDGE_DECIDE_GRANTS_CONSUMED):
        kept = [
            entry
            for entry in _BRIDGE_DECIDE_GRANTS_CONSUMED[key]
            if now - float(entry.get("at") or 0.0) <= BRIDGE_DECIDE_GRANT_TTL_S
        ]
        if kept:
            _BRIDGE_DECIDE_GRANTS_CONSUMED[key] = kept
        else:
            _BRIDGE_DECIDE_GRANTS_CONSUMED.pop(key, None)


def mint_bridge_decide_grant(
    *,
    session_id: str,
    ask_id: str,
    question_id: str,
    word: str,
    proof: Mapping[str, str] | None = None,
) -> None:
    """Record that THIS runtime admitted a human decision for this ask.

    TB-02 NIT: a CONSUMED grant is EVIDENCE — it is what the supersede test and
    the recovery door read for the rest of the TTL — so spending one MOVES it
    into the consumed ledger rather than leaving it in the live slot, and a
    later mint for the same target neither looks live again (it could then be
    spent twice) nor erases the earlier verdict. A re-decided ask therefore gets
    a fresh live grant while the previous admission stays on the record.
    """
    import time

    now = time.monotonic()
    _prune_bridge_grants(now)
    key = (str(session_id), str(ask_id), str(question_id))
    entry: dict[str, Any] = {
        "word": str(word).strip().lower(),
        "at": now,
    }
    if proof:
        # The SIGNED proof behind this admission (``operator_sig``,
        # ``operator_key_id``, the spent ``challenge``), kept beside the grant so
        # a later effect can be RE-VERIFIED by a party that does not trust this
        # runtime: a headless node's browser extension checks the operator's
        # signature itself before it approves a site (``site_approval.py``).
        # The caller stashes it ONLY on a True signature verdict; a
        # capability-admitted grant carries none, and the extension refuses that
        # as ``unsigned_decision``. Memory-only, like the grant.
        entry["proof"] = {str(k): str(v) for k, v in proof.items()}
    _BRIDGE_DECIDE_GRANTS[key] = entry
    _prune_bridge_grants(now)


def bridge_decide_grant_proof(
    *, session_id: str, ask_id: str, question_id: str, word: str
) -> dict[str, str] | None:
    """The signed proof of a LIVE (minted, unspent) grant for exactly this word.

    ``None`` when there is no live grant, the word differs, or the admission
    was not by signature. Read BEFORE the grant is consumed: the proof belongs
    to the decision still waiting for its effect.
    """
    import time

    now = time.monotonic()
    _prune_bridge_grants(now)
    entry = _BRIDGE_DECIDE_GRANTS.get((str(session_id), str(ask_id), str(question_id)))
    if entry is None or str(entry.get("word")) != str(word).strip().lower():
        return None
    proof = entry.get("proof")
    return dict(proof) if isinstance(proof, Mapping) else None


def consume_bridge_decide_grant(
    *, session_id: str, ask_id: str, question_id: str, word: str
) -> bool:
    """Spend the one-shot grant for EXACTLY this word; ``False`` when absent.

    Pop-then-check discipline: the decision word is part of the match, so a
    grant minted for one word cannot be spent on the other, and a second
    consume of the same target finds no LIVE grant (the first spend moved it to
    the spent ledger) — the m8 exact-replay rule covers the (already recorded)
    replay, never a downgrade.
    """
    import time

    now = time.monotonic()
    _prune_bridge_grants(now)
    key = (str(session_id), str(ask_id), str(question_id))
    entry = _BRIDGE_DECIDE_GRANTS.get(key)
    if entry is None:
        return False
    if str(entry.get("word")) != str(word).strip().lower():
        return False
    # SPEND IT: the evidence moves to the consumed ledger, so the live slot is
    # free for a later admission of the same target and the earlier verdict
    # stays readable for the rest of the TTL. ``at`` stays the MINT time (S3-5)
    # — consuming must not extend the window.
    _BRIDGE_DECIDE_GRANTS.pop(key, None)
    spent = _BRIDGE_DECIDE_GRANTS_CONSUMED.setdefault(key, [])
    spent.append(
        {
            "word": str(entry.get("word") or ""),
            "at": float(entry.get("at") or now),
            "consumed_at": now,
        }
    )
    del spent[:-_BRIDGE_CONSUMED_PER_TARGET]
    while len(_BRIDGE_DECIDE_GRANTS_CONSUMED) > _BRIDGE_CONSUMED_TARGETS:
        _BRIDGE_DECIDE_GRANTS_CONSUMED.pop(next(iter(_BRIDGE_DECIDE_GRANTS_CONSUMED)))
    return True


def bridge_decide_grant_seen(*, session_id: str, ask_id: str, question_id: str, word: str) -> bool:
    """Whether this exact decision was EVER admitted (live or spent)."""
    import time

    now = time.monotonic()
    _prune_bridge_grants(now)
    wanted = str(word).strip().lower()
    key = (str(session_id), str(ask_id), str(question_id))
    entry = _BRIDGE_DECIDE_GRANTS.get(key)
    if entry is not None and str(entry.get("word")) == wanted:
        return True
    return any(
        str(spent.get("word")) == wanted for spent in _BRIDGE_DECIDE_GRANTS_CONSUMED.get(key, ())
    )


def bridge_decide_grant_committed(
    *, session_id: str, ask_id: str, question_id: str, word: str
) -> bool:
    """Whether a SPENT grant exists for exactly this word (S-R3-1).

    THE PROVENANCE TEST for an already-recorded answer: an answer that came
    through the verified door was CONSUMED by the dispatcher at the point of
    effect, and the spent entry is retained for the TTL. A MINTED-but-unspent
    grant is the operator's own live decision whose fold row has not been
    written yet — reading that as "the recorded answer was proven" is what let
    a forged SAME-WORD line suppress the operator's decision and leave the grant
    unspent (S-R3-1). Distinct from :func:`bridge_decide_grant_seen`, which
    answers "was this decision ever admitted" and is the wrong question here.
    """
    import time

    now = time.monotonic()
    _prune_bridge_grants(now)
    wanted = str(word).strip().lower()
    key = (str(session_id), str(ask_id), str(question_id))
    return any(
        str(spent.get("word")) == wanted for spent in _BRIDGE_DECIDE_GRANTS_CONSUMED.get(key, ())
    )


def withdraw_bridge_decide_grant(*, session_id: str, ask_id: str, question_id: str) -> None:
    """Drop a minted-but-unconsumed grant when the door REFUSES the frame.

    S-R3-3: mint-on-admission happens before the door can validate the ask, the
    question and the word, so a refusal must not leave a live grant behind —
    otherwise the same TARGET could be spent later (by a stale retry or another
    route) without a fresh, admitted human decision. The key is the target, not
    the attempted word: an admitted frame whose word the door refused proves
    nothing about the target, and the grant on it must not outlive the refusal.
    A CONSUMED entry is left in place — it is the provenance record the
    supersede test reads.
    """
    import time

    now = time.monotonic()
    _prune_bridge_grants(now)
    key = (str(session_id), str(ask_id), str(question_id))
    entry = _BRIDGE_DECIDE_GRANTS.get(key)
    if entry is None:
        return
    _BRIDGE_DECIDE_GRANTS.pop(key, None)


def reset_bridge_decide_grants_for_tests() -> None:
    """Clear the process-wide tables and the drop audit ring. Tests only."""
    _BRIDGE_DECIDE_GRANTS.clear()
    _BRIDGE_DECIDE_GRANTS_CONSUMED.clear()
    _BRIDGE_DECIDE_GRANT_DROPS.clear()


class OperatorCapHandoff:
    """The spawner's end of the one-time capability handoff into a runtime.

    The capability must reach the child WITHOUT touching anything the child's
    own tool subprocesses could later read. Every other channel is one of them:

    * ``argv`` is ps-readable, and so is the environment (``ps -E``) — and the
      module docstring of ``session/runtime/process.py`` already rules argv out
      for the session's own identity for exactly this reason;
    * the runtime's log file is a 0600 file whose path the model can print, and
      ``session/runtime/launch.py`` pipes the child's stdout/stderr into one of
      those, so a capability PRINTER would defeat the whole mechanism;
    * the discovery record is the defect itself (``control_key`` lives there).

    So the value travels on an inherited descriptor that is opened for the
    spawn, written, and closed on both sides immediately — and only its NUMBER
    rides in argv, which is not a secret. Tool subprocesses are spawned later
    with ``close_fds=True`` and ``start_new_session=True``
    (``tools/builtin.py``), so by the time any of them exists the descriptor is
    gone from this process's table as well.

    Two platform paths, and the difference is a real strength difference the
    runtime reports rather than hides (see :func:`operator_cap_guarantee`):

    * POSIX — ``socketpair(AF_UNIX, SOCK_STREAM)``, the child's end handed over
      with ``pass_fds`` so only that one descriptor survives the exec;
    * Windows — ``pass_fds`` does not exist, so the descriptor is an anonymous
      pipe made inheritable and ``close_fds`` has to be off for the spawn,
      which hands the child every inheritable handle this process owns. The
      boundary is weaker there regardless (any same-user process may read
      another's memory); the mode report says so.
    """

    def __init__(
        self,
        *,
        argv: list[str],
        pass_fds: tuple[int, ...],
        close_fds: bool,
        writer: Callable[[bytes], None],
        closer: Callable[[], None],
    ) -> None:
        #: Append to the child's argv. Carries the descriptor NUMBER only.
        self.argv = argv
        self.pass_fds = pass_fds
        self.close_fds = close_fds
        #: Writes the capability. Deliberately a CALLABLE taking bytes rather
        #: than a file object: the POSIX end is a socket (``sendall``) and the
        #: Windows end is a raw handle, and ``socket.makefile`` would hold a
        #: second reference to the descriptor that ``close()`` below cannot
        #: release — the exact leak this handoff exists to avoid.
        self._writer = writer
        self._closer = closer
        self._closed = False

    def deliver(self, cap: bytes) -> None:
        """Write the capability and close BOTH ends of the handoff.

        Called after the spawn: a 32-byte write into an empty socketpair or
        pipe cannot block, so this is safe from the spawning thread without a
        reader on the far side yet.
        """
        try:
            self._writer(cap)
        finally:
            self.close()

    def close(self) -> None:
        if self._closed:
            return
        self._closer()
        self._closed = True

    @property
    def closed(self) -> bool:
        return self._closed


#: The argv flag carrying the descriptor number. Spelled once: the spawner
#: (``session/runtime/launch._spawn_runtime``) and the child
#: (``session/runtime/process.main``) are different processes at different
#: times, and a typo in either is a silent "no capability" at best.
OPERATOR_FD_FLAG = "--operator-fd"

#: The argv flag for the REVERSE direction: the descriptor a supervised
#: ``lop exec --control`` run writes ITS capability to (stage E). One constant
#: for the same reason as the flag above — the writer is
#: ``exec_control.start_exec_control`` and the reader is a supervisor in a
#: different process, and the two must agree on the spelling.
#:
#: WHY THE CAPABILITY TRAVELS UPWARD HERE, and why it is the same trade the
#: downward handoff makes. A supervisor watching a supervised run needs to
#: ANSWER the cards that run parks (design §3, row 4), and the only credential
#: that can do so without a human gesture is proof of the runtime's capability.
#: Every on-disk channel for it is forbidden for the reasons the class above
#: records — argv and the environment are ps-readable, a log file is readable by
#: the model, and the record is the defect #1310 exists for. So the runtime MINT
#: s its own capability and writes it up a descriptor the supervisor already
#: holds, then CLOSES it: a descriptor number in argv is not a secret, and by the
#: time any tool subprocess exists the descriptor is gone from the runtime's
#: table as well (tool spawns use ``close_fds=True``).
SUPERVISOR_FD_FLAG = "--supervisor-fd"


def deliver_operator_cap_to(descriptor: int, cap: bytes) -> bool:
    """The RUNTIME's end of the upward handoff: write the capability and close.

    The mirror of :meth:`OperatorCapHandoff.deliver`, which is the same two steps
    in the other direction. A 32-byte write into an empty socketpair cannot
    block, so this is safe to call synchronously from the runtime's start path.

    Returns whether the write landed. ``False`` is NOT fatal and must not be: the
    run has already published its record and is about to do the work the user
    asked for, and a supervisor that went away before reading the capability
    loses the ability to approve cards — a capability loss on a surface that no
    longer exists — rather than anything about this run. Logged, not raised.

    The descriptor is closed on EVERY path, including the failing one. Leaving it
    open would defeat the vector: the write end would still be in this process's
    table for a later tool subprocess to find by number.
    """
    if os.name == "nt":  # pragma: no cover — Windows only; CI runs POSIX
        try:
            _win32_handle_writer(descriptor)(bytes(cap))
        except OSError:
            logger.warning("exec control: could not write the operator capability upward")
            return False
        return True
    try:
        os.write(descriptor, bytes(cap))
    except OSError:
        logger.warning(
            "exec control: the supervisor's capability descriptor was already closed; "
            "the supervisor will not be able to approve cards on this run"
        )
        return False
    finally:
        try:
            os.close(descriptor)
        except OSError:  # pragma: no cover — already closed
            logger.debug("exec control: capability descriptor already closed", exc_info=True)
    return True


class SupervisorCapChannel:
    """The SUPERVISOR's end of the upward capability handoff (stage E).

    A supervisor uses it in four steps, and the ORDER of the last two is what
    makes the capability useful rather than merely present:

    1. one channel per ``lop exec`` run: ``channel = open_supervisor_cap_channel()``;
    2. launch the run with ``channel.argv`` appended and ``channel.pass_fds``
       handed to the spawn (``close_fds=True`` on POSIX — only that descriptor
       survives the exec, exactly as the downward handoff requires);
    3. read the run's endpoint line, which carries the pid;
    4. ``remember_operator_cap(pid, channel.read())`` — after which the
       supervisor's own ``AttachClient`` presents the proof on every
       authority-increasing frame with no further work, because that is the one
       place a proof is constructed (:meth:`AttachClient.authority_proof`).

    ``read()`` is the ONLY reader, and it closes both ends whatever happens. A
    supervisor that never reads (its own timeout, a crashed driver) must not
    leave a descriptor in its own table for a later child to inherit.
    """

    def __init__(
        self,
        *,
        argv: list[str],
        pass_fds: tuple[int, ...],
        close_fds: bool,
        reader: Callable[[float], bytes],
        closer: Callable[[], None],
    ) -> None:
        #: Append to the run's argv. Carries the descriptor NUMBER only.
        self.argv = argv
        self.pass_fds = pass_fds
        self.close_fds = close_fds
        self._reader = reader
        self._closer = closer
        self._closed = False

    def read(self, *, timeout_s: float = 10.0) -> bytes | None:
        """The capability the run minted and wrote upward, or ``None``.

        ``None`` for a short read, a closed peer, a timeout, or a second call —
        the fail-closed answers, all of which mean the same thing to a caller:
        this supervisor holds no credential for that run and will be refused on
        an authority-increasing frame, while every ordinary operation continues
        to work. A short read is refused rather than padded: a capability this
        side invented is one the runtime never held.
        """
        if self._closed:
            return None
        try:
            received = self._reader(timeout_s)
        except OSError:
            logger.warning("exec supervisor: could not read the run's operator capability")
            received = b""
        finally:
            self.close()
        if len(received) != OPERATOR_CAP_BYTES:
            return None
        return received

    def close(self) -> None:
        if self._closed:
            return
        self._closer()
        self._closed = True

    @property
    def closed(self) -> bool:
        return self._closed


def open_supervisor_cap_channel() -> SupervisorCapChannel:
    """Create the descriptor pair a supervisor hands a new ``lop exec`` run.

    The mirror of :func:`open_operator_cap_handoff`: same socketpair, same
    "only its number rides in argv" rule, and the two ends swapped — here this
    process READS, because the credential is the runtime's own and it is this
    process that must be told it.
    """
    if os.name == "nt":  # pragma: no cover — Windows only; CI runs POSIX
        read_handle, write_handle = _win32_inheritable_pipe()

        def read_windows(timeout_s: float) -> bytes:  # pragma: no cover — Windows only
            import msvcrt

            flags = os.O_RDONLY | os.O_BINARY  # type: ignore[attr-defined]  (Windows-only)
            fd = msvcrt.open_osfhandle(read_handle, flags)  # type: ignore[attr-defined]
            try:
                return os.read(fd, OPERATOR_CAP_BYTES)
            finally:
                os.close(fd)

        return SupervisorCapChannel(
            argv=[SUPERVISOR_FD_FLAG, str(int(write_handle))],
            pass_fds=(),
            close_fds=False,
            reader=read_windows,
            closer=lambda: _win32_close(int(read_handle), int(write_handle)),
        )

    parent, child = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
    child_fd = child.fileno()

    def read_posix(timeout_s: float) -> bytes:
        parent.settimeout(max(0.0, timeout_s))
        buffer = bytearray()
        while len(buffer) < OPERATOR_CAP_BYTES:
            try:
                chunk = parent.recv(OPERATOR_CAP_BYTES - len(buffer))
            except (TimeoutError, OSError):
                return bytes(buffer)
            if not chunk:
                break
            buffer.extend(chunk)
        return bytes(buffer)

    def closer() -> None:
        # BOTH ends, and this process's copy of the CHILD's end with them: the
        # same reason the downward handoff closes both — a descriptor left in
        # this table would be inherited by every later child with
        # ``close_fds=False``, which is not a property any caller should have to
        # know about to be safe.
        for sock in (parent, child):
            try:
                sock.close()
            except OSError:  # pragma: no cover — closing an already-closed pair
                logger.debug("supervisor cap channel already closed", exc_info=True)

    return SupervisorCapChannel(
        argv=[SUPERVISOR_FD_FLAG, str(child_fd)],
        pass_fds=(child_fd,),
        close_fds=True,
        reader=read_posix,
        closer=closer,
    )


def open_operator_cap_handoff() -> OperatorCapHandoff:
    """Create the descriptor pair a spawn hands its new runtime the cap on."""
    if os.name == "nt":  # pragma: no cover — Windows only; CI runs POSIX
        read_handle, write_handle = _win32_inheritable_pipe()
        return OperatorCapHandoff(
            argv=[OPERATOR_FD_FLAG, str(int(read_handle))],
            pass_fds=(),
            close_fds=False,
            writer=_win32_handle_writer(int(write_handle)),
            closer=lambda: _win32_close(int(read_handle), int(write_handle)),
        )

    parent, child = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
    child_fd = child.fileno()

    def closer() -> None:
        # BOTH ends, and this process's copy of the CHILD's end with them: if
        # this process kept that one, the descriptor would still be in its own
        # table, and ``close_fds=True`` on every later tool spawn would be the
        # only thing between it and the model. Close it here instead.
        for sock in (parent, child):
            try:
                sock.close()
            except OSError:  # pragma: no cover — closing an already-closed pair
                logger.debug("operator cap handoff already closed", exc_info=True)

    return OperatorCapHandoff(
        argv=[OPERATOR_FD_FLAG, str(child_fd)],
        pass_fds=(child_fd,),
        close_fds=True,
        writer=parent.sendall,
        closer=closer,
    )


def _win32_inheritable_pipe() -> tuple[int, int]:  # pragma: no cover — Windows only
    """An anonymous pipe whose ends are inheritable. Windows-only helper.

    Split out so the POSIX path above reads without platform branching, and so
    a future Windows job has one function to exercise.
    """
    import ctypes
    import msvcrt

    read_fd, write_fd = os.pipe()
    for fd in (read_fd, write_fd):
        handle = msvcrt.get_osfhandle(fd)  # type: ignore[attr-defined]  (Windows-only module)
        if not ctypes.windll.kernel32.SetHandleInformation(  # type: ignore[attr-defined]
            ctypes.c_void_p(handle), 1, 1
        ):
            raise OSError("could not make the operator capability pipe inheritable")
    return (
        msvcrt.get_osfhandle(read_fd),  # type: ignore[attr-defined]
        msvcrt.get_osfhandle(write_fd),  # type: ignore[attr-defined]
    )


class _Win32HandleWriter:  # pragma: no cover — Windows only
    """A callable that writes bytes to a raw Windows handle."""

    def __init__(self, handle: int) -> None:
        self._handle = handle

    def __call__(self, data: bytes) -> None:
        import msvcrt

        flags = os.O_WRONLY | os.O_BINARY  # type: ignore[attr-defined]  (Windows-only)
        fd = msvcrt.open_osfhandle(self._handle, flags)  # type: ignore[attr-defined]
        try:
            os.write(fd, data)
        finally:
            os.close(fd)


def _win32_handle_writer(handle: int) -> Callable[[bytes], None]:
    return _Win32HandleWriter(handle)


def _win32_close(read_handle: int, write_handle: int) -> None:  # pragma: no cover
    import ctypes

    for handle in (read_handle, write_handle):
        ctypes.windll.kernel32.CloseHandle(ctypes.c_void_p(handle))  # type: ignore[attr-defined]


def read_operator_cap_from_argv(argv: Sequence[str]) -> bytes | None:
    """The child's end: read the capability the spawner wrote, then close.

    Returns ``None`` whenever there is nothing to read — no flag (an older
    spawner, a hand-written argv, a module run by hand), a flag with no value,
    an unreadable descriptor. ``None`` is the fail-closed state: the runtime
    then holds no capability and refuses every authority-increasing request,
    while every ordinary operation is unaffected.

    The descriptor is closed on every path that READ it — including the short
    handoff, both failure branches and the platform branch — because leaving it
    open is what would let a later tool subprocess find it by number. The one
    case that cannot close it is the Windows handle translation failing: ``os``
    never owned that handle, so there is nothing here to close and the caller
    holds no capability (fail-closed).
    """
    value: str | None = None
    items = list(argv)
    for index, item in enumerate(items):
        if item == OPERATOR_FD_FLAG and index + 1 < len(items):
            value = items[index + 1]
            break
        if item.startswith(f"{OPERATOR_FD_FLAG}="):
            value = item.split("=", 1)[1]
            break
    if value is None:
        return None
    try:
        descriptor = int(value)
    except ValueError:
        logger.warning("session runtime: %s carried a non-numeric value", OPERATOR_FD_FLAG)
        return None

    if os.name == "nt":  # pragma: no cover — Windows only
        import msvcrt

        try:
            flags = os.O_RDONLY | os.O_BINARY  # type: ignore[attr-defined]  (Windows-only)
            descriptor = msvcrt.open_osfhandle(descriptor, flags)  # type: ignore[attr-defined]
        except OSError:
            logger.warning("session runtime: operator capability handle was not inherited")
            return None

    buffer = bytearray()
    try:
        while len(buffer) < OPERATOR_CAP_BYTES:
            chunk = os.read(descriptor, OPERATOR_CAP_BYTES - len(buffer))
            if not chunk:
                break
            buffer.extend(chunk)
    except OSError:
        logger.warning("session runtime: could not read the operator capability")
        return None
    finally:
        try:
            os.close(descriptor)
        except OSError:  # pragma: no cover — already closed by the reader above
            logger.debug("operator capability descriptor was already closed", exc_info=True)

    if len(buffer) != OPERATOR_CAP_BYTES:
        logger.warning(
            "session runtime: short operator capability handoff (%d of %d bytes)",
            len(buffer),
            OPERATOR_CAP_BYTES,
        )
        return None
    return bytes(buffer)


def operator_cap_guarantee() -> str:
    """How strong the capability's boundary is ON THIS HOST, as far as we can tell.

    The capability separates an operator's intent from a same-uid process's
    reach only while the operating system does. Nothing in this module may
    assume that, and the refusal copy must not overclaim, so the runtime
    reports the level it can detect instead of implying one:

    * ``strong`` — reaching another process's memory requires a privilege this
      uid does not have. The default on macOS.
    * ``not-a-boundary`` — Linux with ``ptrace_scope=0``: any same-uid process
      may attach to this one and read the capability straight out of memory, so
      there the capability raises the cost of the attack rather than closing
      it.
    * ``weak`` — Windows, where same-user process access is unrestricted.
    * ``unreported`` — Linux without the ``yama`` LSM, or an unknown platform.
      Read as "we cannot say", never as "strong".
    """
    if sys.platform.startswith("linux"):
        try:
            scope = Path("/proc/sys/kernel/yama/ptrace_scope").read_text().strip()
        except OSError:
            return "unreported"
        return "not-a-boundary" if scope == "0" else "strong"
    if sys.platform == "darwin":
        return "strong"
    if os.name == "nt":
        return "weak"
    return "unreported"


def report_operator_authority() -> str:
    """The level report, and the ONE place it is logged once per process.

    Deliberately the only reporter: the previous revision had
    ``report_operator_cap_guarantee``, which reported the spawn capability alone,
    and revision 2 moved the answer to
    :func:`local_operator.operator.operator_authority_level` — which ABSORBS the
    capability guarantee (it still appears in the report, as
    ``capability_guarantee``) rather than sitting beside it. Two reporters would
    be two answers to one question, and one of them would go stale.

    The function-local import is deliberate: this module's import graph stays
    stdlib-only (see the module docstring), and the operator package is the only
    thing here that reaches for the OS keychain or ``cryptography``.
    """
    from local_operator.operator import report_operator_authority as report

    return report()


__all__ = [
    "APPROVAL_UNAVAILABLE_NOTICE",
    "APPROVALS_LOOSENING_WORDS",
    "AUTO_MODE_EFFECT",
    "AUTHORITY_OPS",
    "LOCATION_AUTHORITY_OPS",
    "ApprovalGate",
    "ApprovalGateSpec",
    "ApprovalUnavailableError",
    "Authority",
    "GATE_SPECS",
    "admit_increasing",
    "LOOSENING_KEPT_BY_ASK_NOTICE",
    "LOOSENING_REFUSED_NOTICE",
    "OPERATOR_CAP_BYTES",
    "CARD_APPROVAL_REFUSED_NOTICE",
    "OPERATOR_AUTHORITY_REQUIRED_NOTICE",
    "OPERATOR_FD_FLAG",
    "CREDENTIAL_DELETE_GATE",
    "LOCATION_CONSENT_GATE",
    "GOOGLE_WORKSPACE_CONSENT_GATE",
    "MUSIC_UPLOAD_GATE",
    "PLUGIN_SEND_CONFIRM_GATE",
    "REARM_KEPT_BY_AUTO_NOTICE",
    "SUPERVISOR_FD_FLAG",
    "VAULT_SHARE_GATE",
    "SupervisorCapChannel",
    "deliver_operator_cap_to",
    "open_supervisor_cap_channel",
    "OperatorCapHandoff",
    "approval_gate_spec",
    "ask_approval",
    "frame_authority",
    "handshake_proof",
    "handshake_proof_ok",
    "is_operator_key_id",
    "is_wire_hex",
    "loosening_is_authorised",
    "mint_operator_cap",
    "open_operator_cap_handoff",
    "operator_cap_for",
    "operator_cap_for_runtime",
    "operator_cap_guarantee",
    "operator_nonce",
    "read_operator_cap_from_argv",
    "request_proof",
    "request_proof_ok",
    "signature_target",
    "remember_operator_cap",
    "report_operator_authority",
    "reset_operator_caps_for_tests",
    "transition_authority",
]
