"""The desktop's B4b hold reads and Deliver/Discard writes, over the LOCAL bridge store.

WHY A MODULE RATHER THAN CODE IN THE ROUTES (the ``desktop_approvals`` shape).
Three routes answer from one seam, so the list, the releasability rule and the
write cannot grow two policies. Operator decision a-3f46; B4b DESIGN §3, §7.1;
DECISIONS Amendment 1.

THE ROUTE NEVER CALLS THE HUB AND NEVER DELIVERS. It writes ONE signed,
write-once ``owner_releases`` row. The connector's next pass consumes it inside
screening (``screening._consume_owner_release``), re-verifying the signature
and the decision, and then the existing spine admits, reserves, posts the card
and wakes — or posts the reject. A second delivery path beside the connector's
would have to rebuild claims, reservations and the at-least-once rules
(DESIGN §3.1, option B, rejected).

WHO CAN CALL THIS. The desktop bearer authenticates the transport; it is not
a human gesture or a same-user security boundary. The bridge tool has no
release op and there is no CLI write verb. On a ``file-only`` key host any process running as
this user can read the key and sign; and on ANY host same-user code that writes
the bridge store can forge an ordinary model allow without this path at all
(security review S-9). The card discloses the first (D3).

WHAT A ROW MAY EXPOSE: ids, timestamps, a coarse kind and closed codes. No body,
no label, no category, no screener reason — the renderer joins the owner-audit
page for sender and body (DESIGN §7.1).
"""

from __future__ import annotations

import hashlib
import hmac
import json
import logging
import re
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, Mapping, NoReturn, Sequence

if TYPE_CHECKING:
    from local_operator.operator.verify import WindowGrant

from local_operator.team_bridge import hold_release as hr
from local_operator.team_bridge.screening import HOLD_CODES
from local_operator.team_bridge.store import (
    OWNER_RELEASE_LOCAL_TERMINAL,
    Store,
    StoreRefused,
    screening_hold_message_id,
)
from local_operator.team_bridge.types import (
    CONVERSATION_FEED_KIND,
    CONVERSATION_FEED_TYPE,
    CONVERSATION_ID_PATTERN,
    is_account_id,
    is_conversation_message_id,
    parse_conversation_ref_value,
)

# Pre-imported for the handler-level imports below (``operator.sign`` /
# ``operator.keychain``, named inside the window-grant helpers): importing the
# MODULES here keeps the closure on the route module's off-loop hydration turn
# while each in-function ``from ... import ...`` stays a resident ``sys.modules``
# hit resolving the attribute at call time.
from local_operator.operator import keychain as _pre_operator_keychain  # noqa: F401
from local_operator.operator import sign as _pre_operator_sign  # noqa: F401

#: Hold codes the person is told about as "the screener was unsure / could not
#: answer"; anything else that is not releasable is "waiting" (infrastructure).
_SCREENING_KIND = frozenset(
    {
        "model_hold",
        "model_refused",
        "reply_truncated",
        "parse_failed",
        "empty_reply",
        "bounce_without_category",
    }
)


#: The ``decision.outcome`` words a list or receipt may show; any other stored
#: outcome (``refused:<code>``) is shown as ``refused``. ``pending`` is the
#: only non-final one: the local terminal is final for the person's purposes.
_OUTCOME_WORDS = frozenset({"pending", "admitted", "rejected", OWNER_RELEASE_LOCAL_TERMINAL})

#: One desktop audit page, like the adjacent owner-audit lists (max 100).
#: Bounds signature checks and response size, not persistence or hold expiry.
_HISTORY_LIMIT = 100


class HoldRefused(Exception):
    """A closed refusal: ``code`` is the machine word, ``status`` the HTTP status."""

    def __init__(self, status: int, code: str) -> None:
        super().__init__(code)
        self.status = status
        self.code = code


#: Domain tag of the discard receipt (:func:`discard_receipt`). Versioned so a
#: later change to the bound fields can never verify a receipt minted under
#: the old field list.
_DISCARD_RECEIPT_DOMAIN = b"lop.team_bridge.hold_discard_receipt.v1\n"


def discard_receipt(owner: Any, message_id: str, decision: dict[str, Any]) -> str:
    """An opaque binding of ONE local hold record, for a Discard with no body on screen.

    WHY IT EXISTS (operator report 2026-11-20, screenshot ``84249637…``). A held
    message whose Deliver window had passed AND whose body the owner-audit read
    could no longer serve ("Unknown sender", "could not load") was listed with
    ``can_discard`` true, so it held the Approvals badge at 1 — but the renderer
    can only send ``body_sha256`` from a body it has on screen, so neither
    button was armed and nothing could ever settle it. Measured read-only on the
    operator's store: ``bcmsg_5ac4…`` (``model_hold``, decided 2026-11-10 09:23,
    window 168 h, eligible, trusted, no release row).

    WHAT IT BINDS. The live owner key and enrollment generation, the bare
    message id, the conversation, and the decision row's own body hash,
    envelope digest, hold code and decision time. A re-screen that rewrites the
    decision, a re-enrollment, another owner or another message all change it,
    so a stale or mismatched receipt answers ``snapshot_stale`` and never
    settles the wrong message. It is NOT a secret and grants nothing on its own:
    the route still needs the desktop bearer and the captured-owner check, and
    the release is signed exactly as an ordinary Discard is.

    DISCARD ONLY. Deliver keeps requiring the hash of the body the person saw
    (S-11): a receipt says which record, never what the person read.
    """

    fields = [
        _owner_key(owner),
        int(owner.enrollment_generation),
        str(message_id),
        str(decision.get("conversation_id") or ""),
        str(decision.get("body_sha256") or ""),
        str(decision.get("envelope_digest") or ""),
        str(decision.get("hold_code") or ""),
        repr(float(decision.get("created_at") or 0.0)),
    ]
    payload = json.dumps(fields, separators=(",", ":"), ensure_ascii=True).encode("ascii")
    return hashlib.sha256(_DISCARD_RECEIPT_DOMAIN + payload).hexdigest()


def _kind(code: str, releasable: bool) -> str:
    if code in hr.RELEASABLE_HOLD_CODES and releasable:
        return "owner_decision"
    if code in _SCREENING_KIND or code in hr.RELEASABLE_HOLD_CODES:
        return "screening"
    return "waiting"


def _conversation_rows(store: Store, owner: Any) -> dict[str, dict[str, Any]]:
    """One row per held CONVERSATION message, by bare id (the composite key's seq)."""

    rows: dict[str, dict[str, Any]] = {}
    for row in store.screening_hold_rows(owner):
        stored = str(row["message_id"])
        bare = screening_hold_message_id(stored)
        if not is_conversation_message_id(bare):
            continue
        seq: int | None = None
        conversation_id = ""
        thread_root_id: str | None = None
        edit_of: str | None = None
        revision: int | None = None
        prefix = f"{CONVERSATION_FEED_TYPE}:{CONVERSATION_FEED_KIND}="
        if stored.startswith(prefix):
            ref = parse_conversation_ref_value(stored[len(prefix) :])
            if ref is not None:
                seq = ref.conversation_seq
                conversation_id = ref.conversation_id
                # ``validated()`` (inside the parser) already refused any
                # root that is not a ``bcmsg_`` id, so a damaged tag reads as
                # an unparsed ref here, never as a malformed root.
                thread_root_id = ref.thread_root_id
                edit_of, revision = ref.edit_of, ref.revision
        prior = rows.get(bare)
        if prior is not None and float(prior["created_at"]) <= float(row["created_at"]):
            prior["seq"] = prior["seq"] if prior["seq"] is not None else seq
            prior["conversation_id"] = prior["conversation_id"] or conversation_id
            prior["thread_root_id"] = prior["thread_root_id"] or thread_root_id
            if prior["edit_of"] is None and edit_of is not None:
                prior["edit_of"], prior["revision"] = edit_of, revision
            continue
        rows[bare] = {
            "message_id": bare,
            "stored_key": stored,
            "conversation_id": conversation_id
            or (prior["conversation_id"] if prior is not None else ""),
            "seq": seq if seq is not None else (prior["seq"] if prior is not None else None),
            "thread_root_id": thread_root_id
            or (prior["thread_root_id"] if prior is not None else None),
            "edit_of": edit_of or (prior["edit_of"] if prior is not None else None),
            "revision": (
                revision if edit_of else (prior["revision"] if prior is not None else None)
            ),
            "hold_code": str(row["hold_code"]),
            "created_at": float(row["created_at"]),
        }
    return rows


def _iso(seconds: float | None) -> str | None:
    if seconds is None:
        return None
    from datetime import datetime, timezone

    return datetime.fromtimestamp(float(seconds), tz=timezone.utc).isoformat()


def list_holds(config_dir: Path, owner: Any, *, now: float | None = None) -> dict[str, Any]:
    """``GET …/holds``: active conversation holds and recent signed decisions."""

    store = Store(config_dir)
    now = time.time() if now is None else float(now)
    # ``enabled`` is "any release path is open": the work-scope class
    # (``hold_release``) or the owner review of cached answer holds
    # (``review_held``, default on). Each item's own class is gated below.
    enabled = hr.any_enabled(config_dir)
    review_on = hr.review_enabled(config_dir)
    work_scope_on = hr.enabled(config_dir)
    decisions = {str(d["message_id"]): d for d in store.work_scope_decisions(owner)}
    # An edit replaced these subjects' reviews; the revision is listed instead.
    superseded = store.edit_supersessions(owner)
    items: list[dict[str, Any]] = []
    # Oldest hold first, the bare id breaking ties: two holds written in the
    # same instant must not swap places between refreshes (a list that reorders
    # under the person's pointer reads as rows jumping).
    for bare, row in sorted(
        _conversation_rows(store, owner).items(),
        key=lambda kv: (kv[1]["created_at"], kv[0]),
    ):
        if bare in superseded:
            continue
        code = row["hold_code"]
        decision = decisions.get(bare)
        eligible = bool(
            (review_on if code in hr.REVIEW_HOLD_CODES else work_scope_on)
            and code in hr.RELEASABLE_HOLD_CODES
            and decision is not None
            and str(decision.get("hold_code") or "") == code
            and decision.get("eligible")
            and hr.trusted_decision(decision)
            # A write-once conflict is offered only while its committed receipt
            # is still a screener allow a Deliver can commit over; re-read live
            # here as well as when its row was written (see ``owner_reviewable``).
            and hr.owner_reviewable(
                store, owner, bare, code, body_sha256=str(decision.get("body_sha256") or "")
            )
        )
        held_at = float(decision["created_at"]) if decision is not None else row["created_at"]
        deliver_until = held_at + hr.DELIVER_WINDOW_S if eligible else None
        release = store.owner_release(owner, bare)
        if (
            release is not None
            and hr.is_batch_release(release)
            and not (
                hr.verify_row(release, hr.anchor_spki(config_dir)[0])
                and decision is not None
                and hr.release_matches_decision(release, decision)
            )
        ):
            # No verified authority to show; the stored claim can't be overwritten.
            release = None
            eligible = False
            deliver_until = None
        # EVERY discard_reviewable hold can be discarded (operator report
        # 2026-11-24): a write-once conflict's Discard settles locally in
        # ``decide`` (``hold_release.LOCAL_DISCARD_HOLD_CODES``) instead of
        # being refused. Uses ONE predicate with ``decide`` so a Discard button
        # is never offered and then refused with ``hold_not_releasable``.
        can_discard = bool(
            eligible
            and hr.discard_reviewable(
                store,
                owner,
                bare,
                decision,
                str(decision.get("hold_code") or "") if decision else "",
            )
        )
        conversation_id = row["conversation_id"] or (
            str(decision.get("conversation_id") or "") if decision else ""
        )
        can_deliver = bool(
            eligible
            and deliver_until is not None
            and now <= deliver_until
            # Deliver refused only for a conflict whose current pass rejected
            # (#4546 S-2; ``hold_release.deliver_refused``). ``screening_failed``
            # offers Deliver, which re-screens once via S-8 before delivering.
            and decision is not None
            and not hr.deliver_refused(decision)
        )
        # PR #4358 R1-M1: ``decide`` refuses unless the DECISION's own
        # conversation equals the posted one, so a row whose decision names
        # another (or no) conversation is not something either button can
        # settle; counting it would be the stuck badge again.
        decision_bound = bool(
            decision is not None
            and conversation_id
            and str(decision.get("conversation_id") or "") == conversation_id
        )
        items.append(
            {
                "message_id": bare,
                "conversation_id": conversation_id,
                "seq": row["seq"],
                # The root a thread REPLY answers (``bcmsg_…``), or ``None`` for a
                # channel-level message or a hold whose ref did not carry one.
                # WHY (operator report 2026-11-24): the renderer joins sender and
                # body from the owner-audit messages page, and the hub excludes
                # thread replies from that page (agent-server
                # bridge_conversation_repository.go), so a held reply always
                # read "Unknown sender … could not be loaded". With the root the
                # renderer can read the reply from its thread instead.
                "thread_root_id": row["thread_root_id"],
                "held_at": _iso(held_at),
                # When the message was FIRST held (the hold row's own time).
                # ``held_at`` is the decision time — the Deliver window's start —
                # and a review decision can be written days after the hold
                # (measured 2026-11-18: 17.9 d vs 8.1 d), so "how long has this
                # sat here" needs this one. Additive; ``lop team-bridge holds``
                # reads it for its age column.
                "first_held_at": _iso(row["created_at"]),
                "kind": _kind(code, eligible),
                # Closed codes only (``HOLD_CODES`` or ``unknown_hold``), like the read slice.
                "hold_code": code if code in HOLD_CODES else "unknown_hold",
                "releasable": eligible,
                "can_deliver": can_deliver,
                "can_discard": can_discard,
                # ONE predicate for "the person owes this an answer", so the
                # badge, the nav count and the list cannot disagree (the
                # renderer re-derived it and counted rows it could not act
                # on). A recorded decision — pending, applied or refused — is
                # settled from the person's side and never counted again.
                "actionable": bool(
                    release is None and decision_bound and (can_deliver or can_discard)
                ),
                # Additive read field, never an approval or a replacement for the body hash.
                # Exposed on EVERY undecided actionable item (Discard-only holds such as
                # expired Deliver windows or write-once conflicts included), not only
                # Deliver-window holds, so batch Dismiss-all can freeze the exact token.
                "decision_token": (
                    hr.batch_decision_token(decision)
                    if (can_discard or can_deliver)
                    and release is None
                    and decision_bound
                    and decision is not None
                    else None
                ),
                # Present only where Discard is open and undecided: lets the
                # renderer discard a hold whose body can no longer be loaded
                # (see :func:`discard_receipt`). Never offered for Deliver.
                "discard_receipt": (
                    discard_receipt(owner, bare, decision)
                    if can_discard and release is None and decision_bound and decision is not None
                    else None
                ),
                # PR #4212 S-4: an aged hold that NO model read (provider outage,
                # hub unavailable) is a Deliver item too, but the owner must be able
                # to tell it from a screener's "unsure": its decision row names no
                # screener and no verdict. A closed boolean; the copy is the
                # renderer's.
                "unscreened": bool(
                    decision is not None
                    and code in hr.REVIEW_HOLD_CODES
                    and not str(decision.get("screener_model") or "")
                    and not str(decision.get("screener_verdict") or "")
                ),
                "deliver_until": _iso(deliver_until),
                "decision": _decision_view(release),
                # Additive, on a REVISION's row only (human message edit): the
                # original it revises and its number, so the renderer can join
                # the original's sender and say "edited". Ids and an int only.
                **(
                    {"edit_of": row["edit_of"], "revision": row["revision"]}
                    if row.get("edit_of")
                    else {}
                ),
            }
        )
    history = _hold_history(
        store,
        owner,
        live_decision_ids=tuple(item["message_id"] for item in items if item["decision"]),
    )
    # The connector can settle and retire a hold between these two reads. A
    # verified connector-terminal history row wins over the earlier live scan;
    # a local-only discard deliberately still has its old hold alongside it.
    settled = {
        item["message_id"]
        for item in history
        if item["decision"]["outcome"] in ("admitted", "rejected", "refused")
    }
    return {
        "enabled": enabled,
        "key_protection": hr.key_protection(config_dir),
        "items": [item for item in items if item["message_id"] not in settled],
        "history": history,
    }


def _hold_history(
    store: Store, owner: Any, *, live_decision_ids: tuple[str, ...] = ()
) -> list[dict[str, Any]]:
    """Project the signed decision, never another delivery or discard capability.

    The signature binds the owner, conversation, message and decision, not the
    connector's outcome; the latter is a closed local-store status, not proof
    of hub delivery. The release does not bind a thread, sequence or original
    hold time. Do not reconstruct those from unverified refs or guess them.
    """

    releases = store.owner_release_history(
        owner, limit=_HISTORY_LIMIT, live_decision_ids=live_decision_ids
    )
    if not releases:
        return []
    spki, _ = hr.anchor_spki(store.config_dir)
    if spki is None:
        return []
    items: list[dict[str, Any]] = []
    for release in releases:
        bare = str(release["message_id"])
        conversation_id = str(release["conversation_id"])
        code = str(release["hold_code"])
        word = release["word"]
        outcome = _outcome_word(release)
        if (
            not is_conversation_message_id(bare)
            or re.fullmatch(CONVERSATION_ID_PATTERN, conversation_id) is None
            or code not in hr.RELEASABLE_HOLD_CODES
            # Either click can still be pending or be refused. Only a matching
            # signed word may be paired with a successful terminal outcome.
            or word not in ("deliver", "discard")
            or (outcome == "admitted" and word != "deliver")
            or (outcome in ("rejected", OWNER_RELEASE_LOCAL_TERMINAL) and word != "discard")
        ):
            continue
        try:
            if not hr.verify_row(release, spki):
                continue
            decided_at = _iso(release["decided_at"])
        except (ValueError, TypeError, OverflowError, OSError):
            # Damaged rows have no projection, even when other history is valid.
            continue
        file_outcome = None
        if outcome == "admitted":
            try:
                file_outcome = store.file_withholding_readonly(owner, conversation_id, bare)
            except (StoreRefused, OSError):
                pass  # the settlement still reports admitted body
        items.append(
            {
                "message_id": bare,
                "conversation_id": conversation_id,
                "seq": None,
                "thread_root_id": None,
                "held_at": None,
                "first_held_at": None,
                "kind": "owner_decision",
                "hold_code": code,
                "releasable": False,
                "can_deliver": False,
                "can_discard": False,
                "actionable": False,
                "unscreened": not release["screener_model"] and not release["screener_verdict"],
                "deliver_until": None,
                "decision": {
                    "word": word,
                    "decided_at": decided_at,
                    "outcome": outcome,
                    # Structured owner-local chrome; not part of the signed row.
                    **(
                        {
                            "files_not_included": {
                                "count": file_outcome[0],
                                "reason": file_outcome[1],
                            }
                        }
                        if file_outcome
                        else {}
                    ),
                },
            }
        )
    return items


def _outcome_word(release: dict[str, Any]) -> str:
    outcome = str(release.get("outcome") or "pending")
    return outcome if outcome in _OUTCOME_WORDS else "refused"


def _decision_view(release: dict[str, Any] | None) -> dict[str, Any] | None:
    if release is None:
        return None
    return {
        "word": release.get("word"),
        "decided_at": _iso(release.get("decided_at")),
        "outcome": _outcome_word(release),
        "key_id": release.get("key_id"),
    }


def decide(
    config_dir: Path,
    owner: Any,
    *,
    message_id: str,
    conversation_id: str,
    body_sha256: str | None,
    word: str,
    account_id: str,
    now: float | None = None,
    hold_receipt: str | None = None,
) -> dict[str, Any]:
    """``POST …/holds/{id}/deliver|discard``: sign and write ONE release row.

    Every check that can refuse runs BEFORE the signer, so a refused request
    never raises the operator prompt. Idempotent: the same word again returns
    the same row; the other word is ``already_decided``.

    On a Secure Enclave presence window host with a batch-capable connector
    (``batch_writer_ready`` + ``operator.sign.window_signing_available``), the
    single decision rides the SAME shared 15-minute window as the bulk path and
    session approvals: it is expressed as a one-item batch selection through
    ``prepare_batch`` / ``sign_prepared_batch`` / ``commit_batch`` so its row is
    a normal ``batch-v1:`` proof carrying ``batch_window_cert``. Everywhere else
    (old live connector, ``window_s=0``, non-SE, ``file-only``, non-darwin) the
    unchanged legacy v1 main-key row is written.
    """

    if word not in hr.WORDS:
        raise HoldRefused(422, "invalid_request")
    # Exactly one binding. A receipt names a RECORD, not bytes the person read,
    # so it can never carry a Deliver (S-11); checked before any store read.
    if (body_sha256 is None) == (hold_receipt is None) or (
        word == "deliver" and hold_receipt is not None
    ):
        raise HoldRefused(422, "invalid_request")
    if not hr.any_enabled(config_dir):
        raise HoldRefused(409, "hold_release_off")
    if not is_conversation_message_id(message_id):
        # The legacy pair lane (``bmsg_``) has its own ask/decide flow (DESIGN §1.2 rule 4).
        raise HoldRefused(409, "hold_not_releasable")
    with Store.read_session(config_dir) as store:
        now = time.time() if now is None else float(now)
        if store.edit_supersession(owner, message_id) is not None:
            # Human message edit (client design §5.8): the sender changed this
            # message, and the review moved to the new version. Nothing is signed for
            # the old bytes — not even an idempotent replay of an earlier word.
            raise HoldRefused(409, hr.HOLD_SUPERSEDED)
        existing = store.owner_release(owner, message_id)
        if existing is not None:
            if hr.is_batch_release(existing) and not hr.verify_row(
                existing, hr.anchor_spki(config_dir)[0]
            ):
                raise HoldRefused(409, "state_unavailable")
            if existing["word"] != word:
                raise HoldRefused(409, "already_decided")
            return _receipt(existing)
        release_row, decision, _stored_key, _held_at, reason = _prepare_release(
            config_dir,
            store,
            owner,
            _conversation_rows(store, owner),
            message_id=message_id,
            conversation_id=conversation_id,
            body_sha256=body_sha256,
            hold_receipt=hold_receipt,
            word=word,
            account_id=account_id,
            now=now,
        )
    if _single_release_rides_window(config_dir):
        return _decide_single_via_window(
            config_dir,
            owner,
            decision=decision,
            message_id=message_id,
            conversation_id=conversation_id,
            body_sha256=body_sha256,
            hold_receipt=hold_receipt,
            word=word,
            account_id=account_id,
        )
    try:
        signature, key_id = hr.sign_release(config_dir, hr.payload_for_row(release_row))
    except hr.ReleaseSigningUnavailable as exc:
        # The one trace a failed click leaves: without it a refused Deliver or
        # Discard is invisible in the logs. Closed codes only (content law).
        # WARNING: the desktop sets no LOG_LEVEL, so its serve root drops INFO.
        hr.log_release(
            f"signing_unavailable word={word} reason={exc.reason}", level=logging.WARNING
        )
        raise HoldRefused(409, "release_signing_unavailable") from None
    release_row.update(signature=signature, key_id=key_id)
    try:
        if reason is not None:
            row = store.record_owner_release_local_terminal(
                owner,
                release_row,
                outcome=OWNER_RELEASE_LOCAL_TERMINAL,
                reason=reason,
                deliver_until=float(decision["created_at"]) + hr.DELIVER_WINDOW_S,
                now=now,
            )
        else:
            row = store.record_owner_release(owner, release_row)
    except StoreRefused as failure:
        if failure.code == "already_decided":
            raise HoldRefused(409, "already_decided") from None
        if failure.code == "snapshot_stale":
            # #4570 security S-1: a re-drive replaced the decision row while
            # this word was being signed; the renderer re-reads it.
            raise HoldRefused(409, "snapshot_stale") from None
        raise HoldRefused(409, "state_unavailable") from None
    if reason is not None:
        # Closed words only, like every release line; nothing for the
        # connector to pick up, so the hold's backoff is left alone.
        hr.log_release(f"recorded word={word} outcome={OWNER_RELEASE_LOCAL_TERMINAL}")
        return _receipt(row)
    hr.log_release(f"recorded word={word}")
    # The next connector pass picks it up: unpark and make ONLY this message's
    # hold(s) due now rather than waking every sibling hold under the same code
    # (DESIGN §9.5; avoids waking unrelated parked review holds).
    try:
        store.make_message_hold_due(
            owner, message_id, conversation_id=conversation_id, now=time.time()
        )
    except StoreRefused:
        pass
    return _receipt(row)


def _single_release_rides_window(config_dir: Path) -> bool:
    """Whether a single decision may be written as a window-delegated batch proof.

    Needs BOTH gates: a live connector that reads ``batch-v1:`` proofs
    (``hr.batch_writer_ready``) so no older reader ever sees a proof it cannot
    verify, AND a host that actually has the Secure Enclave presence window
    (``operator.sign.window_signing_available``: darwin, installed SE presence
    anchor, ``operator.presence_window_s > 0``). Where either is false the
    legacy v1 main-key row stays byte-for-byte unchanged.
    """

    if not hr.batch_writer_ready(config_dir):
        return False
    from local_operator.operator.sign import window_signing_available

    return window_signing_available(config_root=Path(config_dir))


def _decide_single_via_window(
    config_dir: Path,
    owner: Any,
    *,
    decision: Mapping[str, Any],
    message_id: str,
    conversation_id: str,
    body_sha256: str | None,
    hold_receipt: str | None,
    word: str,
    account_id: str,
) -> dict[str, Any]:
    """Express ONE held-message decision as a one-item batch selection.

    WHY (operator report 2026-12-28: Touch ID on every single Deliver/Discard
    although a 15-minute window exists). Single release signed every click on
    the main presence key (``hr.sign_release``) while the bulk route already
    rode the shared window through a ``batch-v1:`` proof. Routing the single
    decision through the SAME batch engine gives it the same shared
    ``WindowGrant`` (one Touch ID per 15 minutes across singles, batches and
    approvals), the same offline-verifiable proof format and the same atomic
    commit fence — no second proof format to verify. Called only after every
    pre-sign refusal passed and only when both host gates hold (see
    ``_single_release_rides_window``).
    """

    kind = "body_sha256" if body_sha256 is not None else "hold_receipt"
    binding = str(body_sha256 if body_sha256 is not None else hold_receipt)
    item: dict[str, Any] = {
        "message_id": message_id,
        "conversation_id": conversation_id,
        "decision_token": hr.batch_decision_token(decision),
        kind: binding,
    }
    prepared = prepare_batch(config_dir, owner, word=word, account_id=account_id, items=[item])
    if isinstance(prepared, dict):
        # Exact committed retry: a parallel click already committed this selection.
        return prepared["receipts"][0]
    rebound, signature, key_id, window_cert = sign_prepared_batch(config_dir, owner, prepared)
    written = _commit_signed_batch(config_dir, owner, rebound, signature, key_id, window_cert)
    reason = rebound.selected[0][4]
    if reason is not None:
        # Closed words only, like the legacy single path; nothing for the
        # connector to pick up, so the hold's backoff is left alone.
        hr.log_release(f"recorded word={word} outcome={OWNER_RELEASE_LOCAL_TERMINAL}")
    else:
        hr.log_release(f"recorded word={word}")
    return _receipt(written[0])


def _prepare_release(
    config_dir: Path,
    store: Store,
    owner: Any,
    rows: dict[str, dict[str, Any]],
    *,
    message_id: str,
    conversation_id: str,
    body_sha256: str | None,
    hold_receipt: str | None,
    word: str,
    account_id: str,
    now: float,
) -> tuple[dict[str, Any], dict[str, Any], str, float, str | None]:
    """Shared pre-sign policy and release-row builder for single and batch paths.

    Runs every eligibility, conversation, body/receipt binding, Deliver window
    and reviewability check BEFORE any signer is touched. Returns
    ``(release_row, decision, stored_key, held_at, local_terminal_reason)`` where
    ``release_row`` includes ``owner_key`` and ``creator_generation`` so
    ``hr.payload_for_row(release_row)`` is byte-identical to the stored row's
    payload, and ``local_terminal_reason`` is the closed local-terminal audit
    reason (or ``None`` for an ordinary connector-settled release).
    """

    held = rows.get(message_id)
    decision = store.work_scope_decision(owner, message_id)
    if (
        held is None
        or held["hold_code"] not in hr.RELEASABLE_HOLD_CODES
        or decision is None
        or not decision.get("eligible")
        or not hr.trusted_decision(decision)
    ):
        # One code for "no hold", "not this kind" and "not eligible": the
        # renderer offers buttons only on ``releasable``, so a forced call gets
        # no detail about why (a closed allowlist, D1).
        raise HoldRefused(409, "hold_not_releasable")
    if not hr.enabled_for(config_dir, str(decision.get("hold_code") or "")):
        # The class's own setting, checked once the decision names its class.
        raise HoldRefused(409, "hold_release_off")
    if str(decision.get("conversation_id") or "") != conversation_id or (
        held["conversation_id"] and held["conversation_id"] != conversation_id
    ):
        raise HoldRefused(409, "snapshot_stale")
    if hold_receipt is not None:
        # Constant-time: the receipt is not a secret, but nothing here should
        # leak how much of a guessed binding matched.
        if not hmac.compare_digest(str(hold_receipt), discard_receipt(owner, message_id, decision)):
            raise HoldRefused(409, "snapshot_stale")
    elif str(decision["body_sha256"]) != str(body_sha256):
        # The person saw other bytes than the screener did (S-11).
        raise HoldRefused(409, "snapshot_stale")
    if word == "deliver" and now > float(decision["created_at"]) + hr.DELIVER_WINDOW_S:
        raise HoldRefused(409, "deliver_expired")
    if word == "deliver" and hr.deliver_refused(decision):
        # Deliver is refused only where ``deliver_refused`` says so (#4546 S-2:
        # a conflict whose current pass rejected). ``screening_failed`` allows
        # Deliver, which the connector re-screens once via S-8 before delivering.
        raise HoldRefused(409, "hold_not_releasable")
    reviewable_ok = (
        hr.discard_reviewable(
            store,
            owner,
            message_id,
            decision,
            str(decision.get("hold_code") or ""),
        )
        if word == "discard"
        else hr.owner_reviewable(
            store,
            owner,
            message_id,
            str(decision.get("hold_code") or ""),
            body_sha256=str(decision["body_sha256"]),
        )
    )
    if not reviewable_ok:
        # The committed receipt / decision row is no longer reviewable (same
        # predicate ``list_holds.can_discard`` / ``can_deliver`` just read): a
        # button the list offered never 409s on unchanged store state.
        raise HoldRefused(409, "hold_not_releasable")
    # THE LOCAL TERMINAL (follow-on to PR #4358). A receipt-bound Discard past
    # the Deliver window (no body on screen, no hub confirmation obtained) and
    # a Discard on a ``LOCAL_DISCARD_HOLD_CODES`` hold (a write-once conflict)
    # settle locally with an audit row instead of sitting ``pending`` forever.
    # Deliberately narrow: exact existing Deliver deadline, never inferred from
    # a missing record or a 404, and never for a Deliver.
    local_reason = _local_terminal_reason(word, decision, hold_receipt is not None, now)
    release_row = {
        "message_id": message_id,
        "conversation_id": conversation_id,
        "body_sha256": str(decision["body_sha256"]),
        "envelope_digest": str(decision["envelope_digest"]),
        "hold_code": str(decision["hold_code"]),
        "screener_provider": str(decision["screener_provider"]),
        "screener_model": str(decision["screener_model"]),
        "template_sha256": str(decision["template_sha256"]),
        "categories": str(decision["categories"]),
        "word": word,
        "decided_at": now,
        "account_id": account_id,
        "owner_key": _owner_key(owner),
        "creator_generation": int(owner.enrollment_generation),
        "surface": "desktop",
        "screener_verdict": str(decision.get("screener_verdict") or ""),
        "screener_hop": (
            -1 if decision.get("screener_hop") is None else int(decision["screener_hop"])
        ),
        "screener_preferred": 1 if decision.get("screener_preferred") else 0,
    }
    return release_row, decision, str(held["stored_key"]), float(held["created_at"]), local_reason


def _local_terminal_reason(
    word: str, decision: Mapping[str, Any], has_receipt: bool, now: float
) -> str | None:
    """ONE local-terminal audit-reason predicate for single and batch paths."""

    if word != "discard":
        return None
    deliver_until = float(decision["created_at"]) + hr.DELIVER_WINDOW_S
    if str(decision["hold_code"]) in hr.LOCAL_DISCARD_HOLD_CODES:
        return "write_once_conflict_committed_allow"
    if has_receipt and now > deliver_until:
        return "hub_unconfirmed_after_deliver_window"
    return None


# -- exact frozen batch release (one signature per selection, shared window) --


@dataclass(frozen=True)
class PreparedBatch:
    """A validated frozen selection ready to sign once, then commit atomically.

    ``selection`` holds canonical ``(message_id, conversation_id, kind, binding,
    decision_token)`` 5-tuples in ascending ``message_id`` order (so ``batch_id``
    depends ONLY on these fields and is unchanged when ``decided_at`` is stamped
    post-grant). ``sign_prepared_batch`` returns a rebound copy whose rows and
    ``manifest`` carry a single ``decided_at`` read AFTER the window grant was
    resolved/minted, so ``issued_at <= decided_at <= not_after`` holds with 0 slack.
    """

    batch_id: str
    word: str
    account_id: str
    manifest: str
    policy_epoch: int
    selection: list[tuple[str, str, str, str, str]]
    # ``(release_row, decision_snapshot, stored_key, held_at, local_reason)``
    # in strictly ascending ``message_id`` order, parallel to ``selection``.
    selected: list[tuple[dict[str, Any], dict[str, Any], str, float, str | None]]


def _validate_batch_grammar(word: str, account_id: str, items: Any) -> None:
    """Refuse malformed batch grammar with ``invalid_request`` BEFORE any store/signer work."""

    allowed_keys = {
        "message_id",
        "conversation_id",
        "decision_token",
        "body_sha256",
        "hold_receipt",
    }
    if (
        word not in hr.WORDS
        or not isinstance(account_id, str)
        or not is_account_id(account_id)
        or not isinstance(items, Sequence)
        or isinstance(items, (str, bytes))
        or not 1 <= len(items) <= hr.BATCH_MAX
    ):
        raise HoldRefused(422, "invalid_request")
    seen: set[str] = set()
    for item in items:
        if not isinstance(item, Mapping) or not set(item) <= allowed_keys:
            raise HoldRefused(422, "invalid_request")
        message_id = item.get("message_id")
        conversation_id = item.get("conversation_id")
        token = item.get("decision_token")
        body_sha256 = item.get("body_sha256")
        hold_receipt = item.get("hold_receipt")
        if (
            not isinstance(message_id, str)
            or not is_conversation_message_id(message_id)
            or message_id in seen
            or not isinstance(conversation_id, str)
            or re.fullmatch(CONVERSATION_ID_PATTERN, conversation_id) is None
            or not isinstance(token, str)
            or re.fullmatch(r"decision-v1:[0-9a-f]{64}", token) is None
            or (body_sha256 is None) == (hold_receipt is None)
            or (word == "deliver" and hold_receipt is not None)
        ):
            raise HoldRefused(422, "invalid_request")
        for value in (body_sha256, hold_receipt):
            if value is not None and (
                not isinstance(value, str) or re.fullmatch(r"[0-9a-f]{64}", value) is None
            ):
                raise HoldRefused(422, "invalid_request")
        seen.add(message_id)


def prepare_batch(
    config_dir: Path,
    owner: Any,
    *,
    word: str,
    account_id: str,
    items: Sequence[Mapping[str, Any]],
) -> PreparedBatch | dict[str, Any]:
    """Validate and freeze an exact selection, or return a verified committed retry.

    Never signs and never prompts: every refusal is raised BEFORE signing, and
    the returned ``dict`` is ONLY the exact committed-retry fast path (same
    ``batch_id`` already stored with all member rows present and verifying).
    """

    if not hr.batch_writer_ready(config_dir):
        raise HoldRefused(409, "state_unavailable")
    _validate_batch_grammar(word, account_id, items)
    if not hr.any_enabled(config_dir):
        raise HoldRefused(409, "hold_release_off")

    owner_key = _owner_key(owner)
    generation = int(owner.enrollment_generation)
    # 5-tuples matching `_batch_member_payload`'s `(*entry[:4], entry[5])`:
    # (message_id, conversation_id, kind, binding, decision_token). Sorting by
    # message_id yields the strict ascending order `_batch_member_payload`
    # requires of manifest entries.
    selection: list[tuple[str, str, str, str, str]] = []
    for item in items:
        kind = "body_sha256" if item.get("body_sha256") is not None else "hold_receipt"
        selection.append(
            (
                str(item["message_id"]),
                str(item["conversation_id"]),
                kind,
                str(item[kind]),
                str(item["decision_token"]),
            )
        )
    selection.sort(key=lambda entry: entry[0])
    batch_id = hr.batch_selection_id(owner_key, generation, word, selection)
    marker = hr.BATCH_REF_PREFIX + batch_id
    with Store.read_session(config_dir) as store:
        spki, _key_id = hr.anchor_spki(config_dir)
        sorted_ids = [entry[0] for entry in selection]

        if store.has_owner_release_batch(owner, batch_id):
            committed: list[dict[str, Any]] = []
            for mid in sorted_ids:
                existing_row = store.owner_release(owner, mid)
                if (
                    existing_row is None
                    or spki is None
                    or existing_row.get("signature") != marker
                    or not hr.verify_row(existing_row, spki)
                ):
                    raise HoldRefused(409, "state_unavailable")
                committed.append(existing_row)
            return {
                "batch_id": batch_id,
                "receipts": [_receipt(row) for row in committed],
            }

        # Any overlap outside an exact committed retry refuses BEFORE prompting.
        for mid in sorted_ids:
            if store.owner_release(owner, mid) is not None:
                raise HoldRefused(409, "already_decided")
        if spki is None:
            # No operator anchor: refuse BEFORE any window mint could raise a Touch ID
            # gesture for a batch nothing could verify on consume.
            raise HoldRefused(409, "release_signing_unavailable")

        policy = store.current_screening_policy(owner)
        policy_epoch: int | None = int(policy["epoch"]) if policy is not None else None
        holds_by_id = _conversation_rows(store, owner)
        now = time.time()
        selected: list[tuple[dict[str, Any], dict[str, Any], str, float, str | None]] = []
        entries: list[list[str]] = []
        for message_id, conversation_id, kind, binding, token in selection:
            if store.edit_supersession(owner, message_id) is not None:
                raise HoldRefused(409, hr.HOLD_SUPERSEDED)
            release_row, decision, stored_key, held_at, local_reason = _prepare_release(
                config_dir,
                store,
                owner,
                holds_by_id,
                message_id=message_id,
                conversation_id=conversation_id,
                body_sha256=binding if kind == "body_sha256" else None,
                hold_receipt=binding if kind == "hold_receipt" else None,
                word=word,
                account_id=account_id,
                now=now,
            )
            current_token = hr.batch_decision_token(decision)
            if not hmac.compare_digest(current_token, token):
                raise HoldRefused(409, "snapshot_stale")
            if policy_epoch is None:
                policy_epoch = int(decision["policy_epoch"])
            selected.append((release_row, decision, stored_key, held_at, local_reason))
            entries.append(
                [
                    message_id,
                    conversation_id,
                    kind,
                    binding,
                    hashlib.sha256(hr.payload_for_row(release_row)).hexdigest(),
                    current_token,
                ]
            )

    manifest = json.dumps(entries, separators=(",", ":"))
    # Pre-sign self-check against the connector's own decision predicate so an
    # incompatible row never reaches the prompt only to fail at consume time.
    for release_row, decision, *_rest in selected:
        candidate = {**release_row, "signature": marker, "batch_manifest": manifest}
        if not hr.release_matches_decision(candidate, decision):
            raise HoldRefused(409, "snapshot_stale")

    return PreparedBatch(
        batch_id=batch_id,
        word=word,
        account_id=account_id,
        manifest=manifest,
        policy_epoch=policy_epoch if policy_epoch is not None else 0,
        selection=selection,
        selected=selected,
    )


#: Minimum remaining window lifetime (seconds) for building + signing a batch
#: after ``ensure_window_grant`` returns; below this, re-resolve once.
_BATCH_NOT_AFTER_MARGIN_S = 5.0


def _ensure_batch_window(config_dir: Path) -> tuple[str, WindowGrant] | None:
    from local_operator.operator.keychain import KeyBackendError
    from local_operator.operator.sign import ensure_window_grant

    try:
        return ensure_window_grant(config_root=Path(config_dir), purpose="decide")
    except KeyBackendError:
        raise hr.ReleaseSigningUnavailable("backend_unavailable") from None


def sign_prepared_batch(
    config_dir: Path, owner: Any, batch: PreparedBatch
) -> tuple[PreparedBatch, str, str, str]:
    """Resolve the window FIRST, stamp ``decided_at`` AFTER, then sign manifest ONCE.

    Returns ``(rebound_batch, sig_hex, key_id, window_cert)``. All refusals that
    can run without signing already ran in ``prepare_batch`` (and the exact
    committed-retry fast path returned before this function is ever called).
    Here, on a Secure Enclave window host, ``ensure_window_grant`` reuses a warm
    shared grant with 0 main-key prompts or mints it cold with ONE main-key Touch
    ID. ``now`` is read strictly AFTER the grant exists, so ``decided_at`` is
    inside ``[grant.issued_at, grant.not_after]`` with zero slack — immune to
    pre-mint scheduling/lock delays and to a concurrent approval minting the
    shared window first. Non-window hosts (``window_s=0`` / non-SE / ``file-only``)
    sign on the main key with ``window_cert == ""``.
    """

    try:
        window = _ensure_batch_window(config_dir)
        now = time.time()
        if window is not None:
            grant = window[1]
            if not (
                float(grant.issued_at) <= now <= float(grant.not_after) - _BATCH_NOT_AFTER_MARGIN_S
            ):
                # Re-resolve once (cold re-mint only when the cached grant is
                # expired / below margin); bounded to one retry, never a loop.
                window = _ensure_batch_window(config_dir)
                now = time.time()
            if window is not None:
                grant = window[1]
                if not (float(grant.issued_at) <= now <= float(grant.not_after)):
                    raise hr.ReleaseSigningUnavailable("backend_unavailable")

        # Rebind `decided_at` and local-terminal reason (which tests `now` against
        # deliver_until) with the SINGLE post-grant timestamp for the whole batch.
        entries: list[list[str]] = []
        rebound_selected: list[tuple[dict[str, Any], dict[str, Any], str, float, str | None]] = []
        for (message_id, conversation_id, kind, binding, token), (
            row,
            decision,
            stored_key,
            held_at,
            _old_reason,
        ) in zip(batch.selection, batch.selected):
            reason = _local_terminal_reason(batch.word, decision, kind == "hold_receipt", now)
            rebound_row = {**row, "decided_at": now}
            rebound_selected.append((rebound_row, decision, stored_key, held_at, reason))
            entries.append(
                [
                    message_id,
                    conversation_id,
                    kind,
                    binding,
                    hashlib.sha256(hr.payload_for_row(rebound_row)).hexdigest(),
                    token,
                ]
            )
        manifest = json.dumps(entries, separators=(",", ":"))
        rebound = replace(batch, manifest=manifest, selected=rebound_selected)

        payload = hr.batch_payload(
            _owner_key(owner),
            int(owner.enrollment_generation),
            batch.account_id,
            batch.word,
            manifest,
        )
        sig_hex, key_id, window_cert = hr.sign_batch_release(config_dir, payload, window=window)
        return rebound, sig_hex, key_id, window_cert
    except hr.ReleaseSigningUnavailable as exc:
        hr.log_release(
            f"signing_unavailable word={batch.word} reason={exc.reason}", level=logging.WARNING
        )
        raise HoldRefused(409, "release_signing_unavailable") from None


def _refuse_store(failure: StoreRefused) -> NoReturn:
    code = failure.code
    if code == "stale_generation":
        code = "snapshot_stale"
    elif code not in {
        "already_decided",
        "snapshot_stale",
        "hold_release_off",
        "deliver_expired",
        "hold_not_releasable",
        "hold_superseded",
    }:
        code = "state_unavailable"
    raise HoldRefused(409, code) from None


def _commit_signed_batch(
    config_dir: Path,
    owner: Any,
    batch: PreparedBatch,
    signature: str,
    key_id: str,
    window_cert: str,
) -> list[dict[str, Any]]:
    """Atomically commit a signed ``PreparedBatch`` and wake its pending holds."""

    marker = hr.BATCH_REF_PREFIX + batch.batch_id
    selected: list[tuple[dict[str, Any], dict[str, Any], str, float, str | None]] = [
        ({**row, "signature": marker, "key_id": key_id}, snapshot, stored_key, held_at, reason)
        for row, snapshot, stored_key, held_at, reason in batch.selected
    ]
    try:
        written = Store(config_dir).record_owner_release_batch(
            owner,
            batch_id=batch.batch_id,
            manifest=batch.manifest,
            signature=signature,
            batch_window_cert=window_cert,
            selected=selected,
            policy_epoch=batch.policy_epoch,
        )
    except StoreRefused as failure:
        _refuse_store(failure)
    return sorted(written, key=lambda r: str(r["message_id"]))


def commit_batch(
    config_dir: Path,
    owner: Any,
    batch: PreparedBatch,
    signature: str,
    key_id: str,
    window_cert: str,
) -> dict[str, Any]:
    """Commit the signed proof and every member row atomically, or none."""

    ordered = _commit_signed_batch(config_dir, owner, batch, signature, key_id, window_cert)
    hr.log_release(f"recorded_batch word={batch.word}")
    return {"batch_id": batch.batch_id, "receipts": [_receipt(row) for row in ordered]}


def decide_batch(
    config_dir: Path,
    owner: Any,
    *,
    word: str,
    account_id: str,
    items: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Synchronous prepare → sign → commit convenience wrapper around the batch engine."""

    prepared = prepare_batch(config_dir, owner, word=word, account_id=account_id, items=items)
    if isinstance(prepared, dict):
        return prepared
    rebound, signature, key_id, window_cert = sign_prepared_batch(config_dir, owner, prepared)
    return commit_batch(config_dir, owner, rebound, signature, key_id, window_cert)


def _owner_key(owner: Any) -> str:
    from local_operator.team_bridge.store import _owner_key as key

    return key(owner)


def _receipt(row: dict[str, Any]) -> dict[str, Any]:
    word = str(row.get("word") or "")
    return {
        "message_id": row.get("message_id"),
        "state": "released" if word == "deliver" else "discarded",
        "decided_at": _iso(row.get("decided_at")),
        "key_id": row.get("key_id"),
        # A fingerprint of the signed record (never the signature itself), so a
        # renderer can tell two answers for the same message apart.
        "record_digest": hashlib.sha256(str(row.get("signature") or "").encode()).hexdigest()[:16],
        # Additive: what became of the record. ``pending`` means signed and
        # queued for the connector (not confirmed at the hub);
        # ``discarded_local_unconfirmed`` means settled on this machine only.
        "outcome": _outcome_word(row),
    }
