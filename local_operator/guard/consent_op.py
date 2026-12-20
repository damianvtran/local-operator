"""The ``guard_consent`` typed approval op: the desktop's host-level Guard card.

WHY A TYPED OP (Guard RFC v0.9 §5.2.2, R2-m2). The desktop approvals plane's
generic ``POST /v1/desktop/approvals/{id}/approve`` takes no body, so it cannot
prove which disclosure was on screen. Registering ``guard_consent`` in
``network.approval_ops`` makes that route (and ``lop network approvals
approve``) refuse the card through ``require_generic_approvable``; the only
way to accept it is ``/approve-operation`` with the closed
``OperationApprovalAcknowledgment{operation, request_digest,
disclosure_digest}``. The engine recomputes both digests from the record on
disk and refuses a mismatch BEFORE the signer runs, and that body has no scope
field, so an accept is all-or-nothing by construction.

MEASURED, NOT ASSUMED: the typed engine accepts a ``machine`` where-block.
The RFC left this open. ``profile_approval.py``'s ``profile_save`` op already
files ``machine={key_id, spki_fp}`` with ``what={"anchor", op}`` and is signed
through ``/approve-operation`` (``network.credentials.desktop_approval``
``operation()`` requires exactly that envelope), so ``guard_consent`` uses the
same shape and the RFC's fallback route is not needed.

THE DIGESTS. ``request_digest`` is the approvals store's digest over the
record's immutables, which include ``what.guard_consent.prompt_digest`` -- the
digest of the queued SQLite row -- so it binds the queued prompt. The
``disclosure_digest`` is the engine's digest over :func:`disclosure`, which
carries ``rendered_terms_digest`` and the exact asked/granted scopes, so a
renderer showing stale terms is refused before signing.

WHO MAY SIGN. ``file_only_signing = True`` is an explicit operator decision,
recorded here as ``approval_ops`` requires: the CTO decision of 2026-11-27
(Guard RFC binding input) rules out hardware and biometric requirements
("no hardware requirements"), so a member whose operator key is file-backed
can still answer on the desktop. A presence key signs as well.

WHAT APPLY DOES. :func:`apply` hands the signed card to
``GuardConsentHost.accept_signed``, which re-verifies the signature
(``verify_for_run``), maps it to ``admit_increasing(signature=True)`` and
sends the ONE signed grant. A deny on this card is the member's "Don't share"
(``reconcile_mirrors`` folds it into the queue, sticky).
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Mapping

from local_operator.network import approval_ops
from local_operator.network.types import MeshRefusal

if TYPE_CHECKING:  # pragma: no cover
    from local_operator.guard.consent import PromptRow

OP = "guard_consent"

#: The ``requested_by`` every mirror card carries; ``_intent`` refuses a card
#: filed by anything else, so a forged card cannot stand in for the queue row.
_REQUESTED_BY = {"surface": "guard-host"}


def _refuse(code: str, message: str) -> MeshRefusal:
    return MeshRefusal(code, message)


def _request_id(row: PromptRow) -> str:
    from local_operator.network.wire import crockford

    seed = f"{row.digest}|{row.mirror_seq}".encode()
    return "req_" + crockford(hashlib.sha256(seed).digest()[:8])


def _payload(row: PromptRow) -> dict[str, Any]:
    from .optional_consent import Choice

    optional = isinstance(row, Choice)
    return {
        "version": 2 if optional else 1,
        **(row.extra() if isinstance(row, Choice) else {}),
        "tenant": row.tenant,
        "org_display_name": row.org_display_name,
        "collection_rev": row.collection_rev,
        "revocation_gen": row.revocation_gen,
        "reason": row.reason,
        "scopes": list(row.scopes),
        "asked_scopes": list(row.asked_scopes),
        "grant_scopes": list(row.grant_scopes),
        "rendered_terms_digest": row.terms_digest,
        "prompt_digest": row.digest,
    }


def file_mirror(root: Path, row: PromptRow, *, now: float) -> str | None:
    """File the card for ``row``; its approval id, or ``None`` without an operator anchor."""

    from local_operator.guard.consent import MIRROR_WINDOW_S
    from local_operator.network import approvals as A

    trio = A.local_anchor_trio(root)
    if trio is None:
        return None
    anchor = {key: trio[key] for key in ("key_id", "spki_fp", "statement_digest")}
    record = A.create_request(
        kind=A.KIND_GUARD_CONSENT,
        request_id=_request_id(row),
        requested_by=dict(_REQUESTED_BY),
        machine={"key_id": anchor["key_id"], "spki_fp": anchor["spki_fp"]},
        what={"anchor": anchor, OP: _payload(row)},
        credential_ref=None,
        created_at=now,
        expires_at=now + MIRROR_WINDOW_S,
        root=root,
    )
    return str(record["approval_id"])


def settle_mirror(root: Path, approval_id: str) -> None:
    """Withdraw a card the queue already answered (another surface, a newer rev)."""

    from local_operator.network import approvals as A

    A.withdraw(approval_id, requested_by=dict(_REQUESTED_BY), root=root)


def _matches_mirror(record: Mapping[str, Any], row: PromptRow) -> bool:
    return (
        record.get("approval_id") == row.approval_id
        and record.get("request_id") == _request_id(row)
        and _intent(record) == _payload(row)
    )


def retire_mirror(root: Path, row: PromptRow, *, reset_pending: bool = False) -> bool:
    """Retire this exact outgoing link or report the refusal that won its lock.

    Unlike background settlement, any uncertainty must leave the queue link
    intact for retry. Nonterminal conflicts can still receive a desktop deny.
    """
    from .optional_consent import Choice

    return _retire_link(
        root,
        row.approval_id,
        lambda record: _matches_mirror(record, row),
        reset_pending,
        optional=isinstance(row, Choice),
    )


def retire_optional_reset(root: Path, tenant: str, approval_id: str) -> None:
    """Reset owns the entire typed ledger. Never fold an optional skip into base consent."""

    def matches(record: Mapping[str, Any]) -> bool:
        payload = _intent(record)
        return (
            record.get("approval_id") == approval_id
            and payload["version"] == 2
            and payload["tenant"] == tenant
        )

    _retire_link(root, approval_id, matches, reset_pending=True)


def _retire_link(
    root: Path,
    approval_id: str,
    matches: Callable[[Mapping[str, Any]], bool],
    reset_pending: bool,
    *,
    optional: bool = False,
) -> bool:
    from local_operator.network import approvals as A

    state = ""

    def check(record: Mapping[str, Any]) -> None:
        nonlocal state
        if not matches(record):
            raise _refuse("guard_consent_expected_mismatch", "this is not the linked Guard card")
        # Keep the winner observed under the lock; a second, unlocked read
        # could lose the evidence to an intervening I/O failure or sweep.
        state = record["state"]

    try:
        A.withdraw(approval_id, requested_by=dict(_REQUESTED_BY), root=root, _check_record=check)
    except MeshRefusal as exc:
        if exc.code == "approval_withdraw_conflict":
            # A pending reset fences all decisions. Typed approvals also
            # fence deny at approval time (require_deny_safe), so the signed
            # grant's own refresh can advance to its sibling before returning.
            deny_fenced = optional and state in (A.STATE_APPROVED, A.STATE_CONNECTING)
            if not reset_pending and not deny_fenced and not A.is_terminal(state):
                raise
            return state == A.STATE_DENIED
        if exc.code == "approval_expired":
            return False
        if exc.code == "unknown_approval":
            # The general approvals reader deliberately conflates missing and
            # unreadable records. Only actual absence settles cleanup.
            try:
                A.record_path(approval_id, root).stat()
            except FileNotFoundError:
                return False
        raise
    return False


def mirror_state(root: Path, approval_id: str) -> str:
    """The card's folded state, or ``missing``."""

    from local_operator.network import approvals as A

    if not approval_id:
        return "missing"
    try:
        return str(A.load_record(approval_id, root=root).get("state") or "missing")
    except (MeshRefusal, OSError, ValueError):
        return "missing"


def recorded_denial(root: Path, row: PromptRow) -> bool:
    """Read a completed decision, never authorize a new one on an old card.

    A migrated prompt may have no login witness. Its original digest, mirror
    sequence and envelope must still agree with the *persisted* denial.
    """
    from local_operator.network import approvals as A

    if not row.approval_id:
        return False
    try:
        record = A.load_record(row.approval_id, root=root)
        return record.get("state") == A.STATE_DENIED and _matches_mirror(record, row)
    except (MeshRefusal, OSError, ValueError):
        return False


def require_current(record: Mapping[str, Any], root: Path | None) -> PromptRow:
    """Require the exact account-bound mirror for display, signing and decision.

    A tenant/revision or a signed payload alone is not a login witness. This
    also rejects unsupported card versions and pre-binding queues.
    """
    from local_operator.guard.consent import GuardConsentHost
    from local_operator.network.identity import network_root

    try:
        payload = _intent(record)
        host = GuardConsentHost(network_root(root).parent, mirror=False)
        if payload["version"] == 2:
            from .optional_consent import OptionalConsent

            # The base and both optional purposes can have the same revision.
            # Only the exact current optional mirror can authorize this card.
            row = OptionalConsent(host).settings(payload["tenant"]).prompt
        else:
            row = host.prompt(payload["tenant"], payload["collection_rev"])
        if row and row.approval_id == record.get("approval_id") and _payload(row) == payload:
            return row
    except Exception:  # noqa: BLE001 - no verifiable link, no disclosure or decision
        pass
    raise _refuse("guard_consent_expected_mismatch", "this is not the reviewed Guard card")


def require_deny_safe(record: Mapping[str, Any], root: Path | None) -> None:
    """Refuse a ``deny`` of a card whose grant is in flight or already landed.

    Called by the approvals store's ``_record_decision`` under the record's own lock, for this
    kind only (the per-kind guard pattern of ``pair_op.require_acked``). WHY at the store: the
    store allows ``deny`` from ``approved``/``connecting`` (a runner's mid-run stop), but for
    a Guard card the "run" is the one signed grant, and once the queue row is ``committing``
    (claimed, send in progress) or ``accepted`` (landed) a deny written now only leaves the
    card saying "denied" beside a live consent: a false "not shared" on the control that must
    be unambiguous. Every surface that can deny (the desktop route, the phone relay, a TUI)
    reaches this one write, so the rule cannot be bypassed by a surface that forgot the check
    (L2d security round 1, S-1).

    Deliberately NARROWER than "the prompt is no longer pending": a prompt already ``declined``
    or ``superseded`` (the relay declines the queue row FIRST so the queue arbitrates, then
    denies the card) must still let the card be denied, and refusing it would strand the
    decision. But an unreadable or unrelated queue cannot prove whose choice this is.
    """
    from local_operator.guard.consent import PROMPT_ACCEPTED, PROMPT_COMMITTING

    payload = _intent(record)
    if payload["version"] == 2:
        from local_operator.network.identity import network_root

        from .consent import GuardConsentHost
        from .optional_consent import OptionalConsent

        # A refresh can replace a settled card. Its per-id receipt still wins,
        # even though it can no longer be the current prompt.
        host = GuardConsentHost(network_root(root).parent, mirror=False)
        if record.get("state") in ("approved", "connecting") or OptionalConsent(host).locked(
            payload["tenant"], str(record.get("approval_id") or "")
        ):
            raise _refuse(
                "approval_decision_conflict", "this optional Guard choice has already been answered"
            )
    row = require_current(record, root)
    if row.state in (PROMPT_COMMITTING, PROMPT_ACCEPTED):
        raise _refuse(
            "approval_decision_conflict",
            "this Guard request has already been answered with a yes and the grant is being "
            "or has been recorded; it cannot be declined now. Use Stop sharing to turn "
            "sharing off",
        )


def _intent(record: Mapping[str, Any]) -> dict[str, Any]:
    try:
        what = record["what"]
        if record["kind"] != OP or set(what) != {"anchor", OP}:
            raise ValueError("not a guard consent envelope")
        if record.get("credential_ref") is not None:
            raise ValueError("a guard consent carries no credential")
        payload = what[OP]
        anchor = what["anchor"]
        if record.get("machine") != {"key_id": anchor["key_id"], "spki_fp": anchor["spki_fp"]}:
            raise ValueError("guard consent subject mismatch")
        if record.get("requested_by") != _REQUESTED_BY:
            raise ValueError("guard consent filed by another surface")
        expected_keys = {
            "version",
            "tenant",
            "org_display_name",
            "collection_rev",
            "revocation_gen",
            "reason",
            "scopes",
            "asked_scopes",
            "grant_scopes",
            "rendered_terms_digest",
            "prompt_digest",
        }
        if not isinstance(payload, dict) or type(payload.get("version")) is not int:
            raise ValueError("invalid guard consent version")
        if payload["version"] == 2:
            from .consent import _TERMS_DIGEST, SCOPES
            from .optional_consent import AI, KEYS, PROCESSOR, display_name, positive

            expected_keys.add("item")
            item = payload["item"]
            scopes = payload["grant_scopes"]
            if (
                item not in KEYS
                or payload["reason"] != "optional"
                or payload["asked_scopes"] != [item]
                or not isinstance(scopes, list)
                or scopes != sorted(set(scopes))
                or scopes != payload["scopes"]
                or not {"trace_detail", item} <= set(scopes) <= SCOPES | set(KEYS)
                or not positive(payload["collection_rev"])
                or type(payload["revocation_gen"]) is not int
                or payload["revocation_gen"] < 0
                or not payload["org_display_name"]
                or payload["org_display_name"] != display_name(payload["org_display_name"])
                or not _TERMS_DIGEST.fullmatch(payload["rendered_terms_digest"])
                or not _TERMS_DIGEST.fullmatch(payload["prompt_digest"])
            ):
                raise ValueError("invalid optional disclosure")
            if item == AI:
                expected_keys.update(PROCESSOR, {"processing_consent_gen"})
                if not positive(payload["processing_consent_gen"]) or any(
                    payload[k] != v for k, v in PROCESSOR.items()
                ):
                    raise ValueError("unknown processor terms")
        elif payload["version"] != 1 or payload["reason"] == "optional":
            raise ValueError("unknown guard consent version")
        if set(payload) != expected_keys:
            raise ValueError("guard consent payload is not exact")
        return dict(payload)
    except (KeyError, TypeError, ValueError) as exc:
        raise _refuse(
            "guard_consent_payload_invalid", "this Guard card is not an exact queued prompt"
        ) from exc


def disclosure(record: dict[str, Any]) -> dict[str, Any]:
    """Every fact the member is agreeing to, as data (the renderer's source)."""

    payload = _intent(record)
    return {
        "version": payload["version"],
        **{
            k: payload[k]
            for k in (
                "item",
                "processor_id",
                "route_region",
                "processor_terms_version",
                "processing_consent_gen",
            )
            if k in payload
        },
        "operation": OP,
        "approval_id": str(record.get("approval_id") or ""),
        "tenant": payload["tenant"],
        "org_display_name": payload["org_display_name"],
        "reason": payload["reason"],
        "collection_rev": payload["collection_rev"],
        "revocation_gen": payload["revocation_gen"],
        # What the buttons mean: "Share" grants exactly ``asked_scopes`` (the
        # offered scopes, or the added ones on a widening). All or nothing.
        "asked_scopes": payload["asked_scopes"],
        "grant_scopes": payload["grant_scopes"],
        "rendered_terms_digest": payload["rendered_terms_digest"],
        "prompt_digest": payload["prompt_digest"],
        "expires_at": record.get("expires_at"),
        "signing_principal": (record.get("what") or {}).get("anchor", {}).get("key_id"),
    }


def expected(record: Mapping[str, Any]) -> dict[str, Any]:
    from local_operator.network import approvals as A

    payload = _intent(record)
    return {
        "request_digest": A.request_digest(record),
        "tenant": payload["tenant"],
        "collection_rev": payload["collection_rev"],
        "prompt_digest": payload["prompt_digest"],
    }


def apply(approval_id: str, expected_block: dict[str, Any], root: Path) -> dict[str, Any]:
    """Send the one signed grant for a signed card; raises ``MeshRefusal`` on refusal."""

    from local_operator.guard.consent import (
        GuardConsentHost,
        GuardConsentRefused,
        default_transport,
    )
    from local_operator.network import approvals as A

    record = A._load_raw(approval_id, root)
    if expected_block != expected(record):
        raise _refuse("guard_consent_expected_mismatch", "this is not the reviewed Guard card")
    from local_operator.network.credentials import desktop_approval

    host = GuardConsentHost(root, transport=lambda: default_transport(root))
    try:
        # Who relayed the yes: ``desktop`` unless the phone relay's twin wrapped this call in
        # ``desktop_approval.answering_as("mobile")`` (an allow-listed set, never a request value).
        outcome = host.accept_signed(
            approval_id, expected_block, source=desktop_approval.answer_surface()
        )
    except GuardConsentRefused as exc:
        raise _refuse(exc.code, str(exc)) from exc
    if outcome.status == "revoked_first":
        # The grant may have reached Radient, but a later stop (or an org-level
        # "Don't share") landed while it was in flight, and the later choice won
        # (L2a QA Q5: the old copy claimed Radient recorded nothing).
        raise _refuse(
            outcome.code or "guard_revoked_locally",
            "You stopped sharing (or chose not to share) while this answer was being "
            "sent, so Guard kept that later choice. Nothing new is being shared.",
        )
    if outcome.status != "granted":
        if outcome.code in ("org_mfa_enrollment_required", "org_mfa_reauth_required"):
            from local_operator.providers.failover import org_mfa_guidance

            raise _refuse(
                outcome.code,
                org_mfa_guidance(
                    outcome.code,
                    org_name=outcome.org_name,
                    surface="desktop",
                ),
            )
        raise _refuse(
            outcome.code or "guard_consent_not_granted",
            "Radient did not record this Guard answer; nothing new is being shared. "
            "Try again from this card.",
        )
    return {"state": "granted", "approval_id": approval_id, "tenant": expected_block["tenant"]}


class _GuardConsentOp:
    op = OP
    kind = OP
    file_only_signing = True  # CTO decision 2026-11-27; see the module docstring.
    cli_approvable = False

    def intent(self, record: dict[str, Any]) -> dict[str, Any] | None:
        try:
            return _intent(record)
        except MeshRefusal:
            return None

    disclosure = staticmethod(disclosure)
    expected = staticmethod(expected)

    def apply(self, approval_id: str, expected: dict[str, Any], root: Path) -> dict[str, Any]:
        return apply(approval_id, expected, root)

    def generic_refusal(self, record: Mapping[str, Any], approval_id: str) -> MeshRefusal:
        return _refuse(
            "guard_consent_typed_approval_required",
            "Review this Radient Guard card in full and answer it there; it cannot be "
            "approved from a list. Nothing was shared.",
        )


approval_ops.register(_GuardConsentOp())
