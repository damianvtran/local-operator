"""Live, single-writer Cloud view of a serving handle's real gates and ask log.

No cold lookup and no alternate answer queue. The socket handed down by the
supervisor is *not* an operator capability. It can convey only ordinary owner
answers, after the control plane has consumed that exact gesture's admission.
"""

from __future__ import annotations

import asyncio
import hashlib
import secrets
import time
from collections import OrderedDict
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from local_operator.remote_compute.cloud_authority import CloudAuthority, CloudRequestScope

from local_operator.asks import answer_proof, store
from local_operator.asks.surfaces import weakest_surface
from local_operator.harness.approval import GATE_SPECS, ApprovalUnavailableError
from local_operator.remote_compute import runner_request_wire as wire
from local_operator.remote_compute.runner_request_wire import Refused
from local_operator.session.runtime.cloud_idle import OwnerIdle

# The full set can exceed both the existing mobile projection and the relay's
# HTTP budget. The first page rides SSE; the same revision fences every cursor.
_PAGE_BYTES = 128 * 1024
_RECEIPTS = 256


def _digest(*values: Any) -> str:
    return hashlib.sha256(wire.encode(values)).hexdigest()


def protected_questions(questions: list[Any]) -> bool:
    """Read producer flags, never guess a request's trust class from prose."""
    return any(
        any(
            (q.get(k) if isinstance(q, Mapping) else getattr(q, k, None))
            for k in ("secret", "persist", "question_id", "human_required", "bridge", "site")
        )
        for q in questions
    )


class CloudApprovalUnavailable(ApprovalUnavailableError):
    """Model-facing refusal, not an owner decision or a suggestion to bypass policy."""

    def __str__(self) -> str:
        return (
            "This request needs an eligible original device. Cloud cannot collect that "
            "permission; nothing ran. Do not retry the action. Continue with available "
            "information or report the limitation."
        )


@dataclass(frozen=True)
class _Card:
    local_id: str
    item: dict[str, Any]


@dataclass(frozen=True, repr=False)
class ProtectedReview:
    """From an independently isolated host only, never from an HTTP request.

    The trusted reader reconstructs full disclosure and viewer-scoped facts.
    No such reader exists on the current Fargate host. In particular, the
    tool summary is not the command and cannot instantiate this adapter.
    """

    authority: CloudAuthority
    scope: CloudRequestScope
    original: dict[str, Any]
    disclosure: dict[str, Any]
    statement: dict[str, Any]


@dataclass(frozen=True)
class _Settlement:
    comparison: str
    receipt: dict[str, Any]
    tombstone: dict[str, Any]


def attach_owner(
    handle: Any, sock: Any, session_id: str, generation: int, *, segment_cutoff_ns: int
) -> None:
    from local_operator.remote_compute.runner_requests import serve_owner

    live = LiveRequests(handle, session_id, generation, segment_cutoff_ns)
    handle._cloud_requests = live
    live.publish(force=True)
    handle._cloud_request_task = asyncio.create_task(serve_owner(sock, live))


class LiveRequests:
    """All methods run on the originating session loop, including the final CAS."""

    def __init__(
        self, handle: Any, session_id: str, generation: int, segment_cutoff_ns: int
    ) -> None:
        self.handle = handle
        self.idle = OwnerIdle()
        self._segment_cutoff_ns = segment_cutoff_ns
        self.session_id = session_id
        self.generation = generation
        self.incarnation = secrets.token_hex(16)
        self._epoch = 0
        self._last_inputs: Any = None
        self._lock = asyncio.Lock()
        self._settled: OrderedDict[str, _Settlement] = OrderedDict()
        self._cards: dict[str, _Card] = {}
        self._versions: dict[str, tuple[str, str]] = {}
        self._meta: dict[str, Any] = {}
        self.protected_blocking: set[str] = set()
        self.protected_review: Callable[[str], ProtectedReview | None] | None = None
        self._authorities: dict[str, ProtectedReview] = {}
        self._disconnected = False
        self._unavailable: OrderedDict[str, _Card] = OrderedDict()

    def disconnect(self) -> None:
        self._disconnected = True
        self.idle.disconnect(self.handle)
        for review in self._authorities.values():
            review.authority.disconnect(self.incarnation)
        self._authorities.clear()
        # The inherited endpoint is one-shot: unlike an owner SSE disconnect,
        # this cannot reconnect. Do not park a real tool for an observer.
        for key, future in list(self.handle._pending_futures.items()):
            if future.done():
                continue
            if key in self.handle._pending_question_ids:
                from local_operator.session.runtime.serving import AskUnavailableError

                future.set_exception(AskUnavailableError("relay unavailable"))
            else:
                future.set_exception(CloudApprovalUnavailable("approval", "relay unavailable"))
        self.invalidate()
        self.publish(force=True)

    def invalidate(self) -> None:
        # Interrupt can leave an idle, durable ask open. Give it a new binding
        # even when its text and local request id have not changed.
        self._epoch += 1
        self._last_inputs = None

    def _live(self) -> bool:
        h = self.handle
        return not (
            self._disconnected
            or h._disposing
            or h._draining
            or h._updating
            or h._retiring_cause
            or h._gates_closed_for_exit
        )

    def _writable(self) -> bool:
        return time.monotonic_ns() < self._segment_cutoff_ns

    def _check_cutoff(self, cutoff_ns: int) -> None:
        if time.monotonic_ns() >= min(cutoff_ns, self._segment_cutoff_ns):
            raise Refused("request_stale")

    def _card(
        self,
        kind: str,
        key: str,
        payload: dict[str, Any],
        state: str,
        actions: tuple[str, ...] = (),
        *,
        reason: str = "",
        complete: bool = True,
        origin: str = "self",
    ) -> _Card:
        if not self._writable():
            actions = ()
            reason = "requires_original_device"
        ident = "r_" + _digest(self.session_id, origin, kind, key)[:32]
        item: dict[str, Any] = {
            "id": ident,
            "kind": kind,
            "origin": origin,
            "state": state,
            "detail_complete": complete,
            "actions": [{"action": action, "proof": "none"} for action in actions],
            (kind if kind in ("ask", "typed") else "gate"): payload,
        }
        if reason:
            item["reason"] = reason
        # Only content relevant to this request invalidates it. Random versions
        # prevent an old A binding becoming usable after an A -> B -> A change.
        fingerprint = _digest(self._epoch, item)
        prev = self._versions.get(ident)
        revision = prev[1] if prev and prev[0] == fingerprint else secrets.token_hex(16)
        self._versions[ident] = (fingerprint, revision)
        item["revision"] = revision
        if actions:
            item["binding"] = _digest(
                self.session_id, self.generation, self.incarnation, ident, revision
            )
        return _Card(key, item)

    def check_reachable(self, key: str, *, question: bool = False) -> None:
        """Only a genuinely unreachable card terminates without a user decision."""
        card = next(
            (c for c in self._cards.values() if c.local_id == key and "gate" in c.item), None
        )
        if self._live() and card is not None and card.item["actions"]:
            return
        if card:
            terminal = dict(
                card.item, state="unavailable", actions=[], revision=secrets.token_hex(16)
            )
            terminal.pop("binding", None)
            self._unavailable[key] = _Card(key, terminal)
            if len(self._unavailable) > 16:
                self._unavailable.popitem(last=False)
        if question:
            from local_operator.session.runtime.serving import AskUnavailableError

            raise AskUnavailableError("requires the original device")
        raise CloudApprovalUnavailable("approval", "requires the original device")

    def _gates(self, pending: tuple[Any, ...]) -> list[_Card]:
        h = self.handle
        cards = []
        for gate in pending:
            key = gate.request_id
            future = h._pending_futures.get(key)
            if future is None or future.done():
                continue
            payload = gate.to_json()
            if gate.kind == "ask":
                if store.parse_mirror_request_id(key) is not None:
                    continue
                protected = gate.secret or gate.persist or key in self.protected_blocking
                cards.append(
                    self._card(
                        "blocking_ask",
                        key,
                        payload,
                        "pending",
                        () if protected else ("ask_answer",),
                        reason="requires_original_device" if protected else "",
                    )
                )
                continue
            # The displayed summary is not protected disclosure. Special gates
            # have their own typed decision routes; even generic Deny is wrong.
            special = (
                gate.person_only
                or gate.title in GATE_SPECS
                or gate.profile_proposal_ids
                or key.startswith("prv_")
                or gate.secret
                or gate.persist
            )
            payload.update(
                approval_mode="auto" if h._auto_approve else "ask",
                approval_provenance="session" if h._explicit_approvals_mode else "global",
                approval_global_mode=h._default_approvals_mode or "",
            )
            cards.append(
                self._card(
                    "approval",
                    key,
                    payload,
                    "pending",
                    () if special else ("deny",),
                    reason="requires_original_device" if special else "authority_unavailable",
                    complete=False,
                )
            )
        return cards

    def _asks(self) -> list[_Card]:
        queue = self.handle._session.ask_queue()
        if queue is None:
            return []
        cards = []
        now = wire.now_ms()
        # queue.projection() deliberately caps at 20 and drops host-only consent
        # metadata. Use its underlying full fold and the same visibility rules.
        for record in queue.records():
            key, state = record["ask_id"], record["status"]
            expires = record["expires_at"]
            if (
                state == store.STATUS_EXPIRED
                or (expires and now - expires > store.LATE_WINDOW_S * 1000)
                or store.lapsed_hidden(state, expires, now, queue.lapsed_visible_ms())
                or store.dismissed_hidden(
                    state, record.get("dismissed_at"), expires, now, relay=bool(record.get("relay"))
                )
            ):
                continue
            draft = queue.draft_question_ids(key)
            payload = store.pending_row(record, draft)
            # The ask log, not the inbox, retains answers and provenance. Never
            # duplicate response text, private decision proof or routing metadata.
            for field in (
                "answers",
                "answered_by",
                "context",
                "context_dropped",
                "surfaced_in",
                "relay",
            ):
                payload.pop(field, None)
            origin = "self"
            relay = record.get("relay")
            if relay:
                origin = "child_" + _digest(self.session_id, relay.get("session_id"))[:24]
            questions = payload["questions"]
            protected = (
                relay
                or draft
                or not queue.minted_here(key)
                or record.get("consent")
                or record.get("attachments")
                or record.get("browser_handoff")
                or record.get("console_handoff")
                or not questions
                or protected_questions(questions)
            )
            actions: tuple[str, ...] = ()
            if not protected:
                if state == store.STATUS_OPEN:
                    actions = ("ask_respond", "ask_decline", "ask_dismiss")
                elif (
                    state == store.STATUS_ANSWERED
                    and not record["delivered"]
                    and not queue.revision_refusal(key)
                ):
                    actions = ("ask_revise",)
                elif state == store.STATUS_TIMED_OUT:
                    actions = ("ask_dismiss",)
            cards.append(
                self._card(
                    "ask",
                    key,
                    payload,
                    state,
                    actions,
                    origin=origin,
                    reason="requires_original_device" if protected else "",
                )
            )
        return cards

    def refresh(self, *, force: bool = False) -> None:
        h = self.handle
        projection = h._projection
        pending = h._fold.pending_requests()
        inputs = (
            pending,
            projection.asks,
            projection.asks_open,
            projection.location_prompt,
            h._auto_approve,
            h._explicit_approvals_mode,
            h._default_approvals_mode,
            self._live(),
            self._writable(),
        )
        if not force and inputs == self._last_inputs:
            return
        if pending or projection.asks_open or projection.location_prompt or h._pending_futures:
            self.idle.invalidate()
        if not self._live():
            raise Refused("session_not_running")
        gates = self._gates(pending)
        asks = self._asks()
        cards = gates + asks + list(self._unavailable.values())
        location = projection.location_prompt
        if location:
            # No location fix, target identity or proof is a generic answer.
            cards.append(
                self._card(
                    "typed",
                    str(location.get("request_id") or location.get("id") or "location"),
                    {
                        "operation": "location",
                        "descriptor": {
                            k: location[k] for k in ("expires_at", "expires_at_ms") if k in location
                        },
                    },
                    "pending",
                    reason="requires_paired_device",
                    complete=False,
                )
            )
        self._cards = {c.item["id"]: c for c in cards}
        if len(self._cards) != len(cards):
            raise Refused("request_stale")
        self._versions = {key: self._versions[key] for key in self._cards if key in self._versions}
        for key, review in tuple(self._authorities.items()):
            if key not in self._cards or self._cards[key].item["revision"] != review.scope.revision:
                review.authority.settled(review.scope)
                self._authorities.pop(key)
        self._meta = {
            "schema": "requests_v1",
            "generation": self.generation,
            "session_id": self.session_id,
            "set_revision": _digest(
                self.incarnation, [(k, c.item["revision"]) for k, c in self._cards.items()]
            ),
            "trust_revision": None,
            "availability": "live" if self._writable() else "legacy",
            "capabilities": ["read", *wire.ORDINARY] if self._writable() else ["read"],
            "total": len(cards),
            "pending_count": len(gates),
            "asks_open": sum(c.item["state"] == store.STATUS_OPEN for c in asks),
        }
        self._last_inputs = inputs
        projection.requests_v1 = self.page()

    def publish(self, *, force: bool = False) -> None:
        try:
            self.refresh(force=force)
        except Exception:  # A failed fold cannot leave actionable stale data on the live surface.
            self._last_inputs = None
            self.handle._projection.requests_v1 = {
                "schema": "requests_v1",
                "session_id": self.session_id,
                "generation": self.generation,
                "set_revision": self.incarnation,
                "availability": "unavailable",
                "trust_revision": None,
                "complete": False,
                "capabilities": ["read"],
                "items": [],
                "pending_count": None,
                "total": None,
                "asks_open": None,
            }

    def page(self, cursor: str | None = None) -> dict[str, Any]:
        page = {**self._meta, "items": [], "complete": True}
        size = len(wire.encode(page)) + 128
        for ident, card in self._cards.items():
            token = _digest(page["set_revision"], ident)
            if cursor is not None:
                if token != cursor:
                    continue
                cursor = None
            more = len(wire.encode(card.item)) + 1
            if size + more > _PAGE_BYTES and page["items"]:
                page.update(next_cursor=token, complete=False)
                break
            if size + more > wire.MAX_RESPONSE:
                raise Refused("request_too_large")
            page["items"].append(card.item)
            size += more
        if cursor is not None:
            raise Refused("request_stale")
        return page

    def _review(
        self, card: _Card, body: dict[str, Any] | None = None
    ) -> tuple[ProtectedReview, dict[str, Any]]:
        from local_operator.remote_compute.cloud_authority import (
            CloudAuthority,
            CloudPolicy,
        )
        from local_operator.remote_compute.cloud_authority_roster import ROUTE

        item = card.item
        if self.protected_review is None or item["kind"] != "approval" or not item["actions"]:
            raise Refused("request_proof_required")
        review = self.protected_review(card.local_id)
        if review is None or type(review.authority) is not CloudAuthority:
            raise Refused("request_proof_required")
        scope = review.scope
        if (
            scope.session_id != self.session_id
            or scope.generation != self.generation
            or scope.daemon_session_id != self.handle._session.session_id
            or scope.incarnation != self.incarnation
            or scope.origin != "self"
            or scope.id != item["id"]
            or scope.kind != item["kind"]
            or scope.revision != item["revision"]
            or scope.request_id != card.local_id
            or scope.internal_binding != item["binding"]
            or not scope.trust_revision
        ):
            raise Refused("request_stale")
        # All fields, including the admission and its phase-specific expiry,
        # come from independent observations. The HTTP envelope only compares.
        if body is not None and body["admission"] != {
            "scope": {k: getattr(scope, k) for k in ROUTE},
            "login_binding": scope.login_binding,
            "public_binding": scope.public_binding,
            "lease_id": scope.lease_id,
            "expires_at_ms": scope.lease_expires_at_ms,
            "trust_revision": scope.trust_revision,
        }:
            raise Refused("request_stale")
        from local_operator.remote_compute.cloud_authority_codec import canonical

        if canonical(review.original) != canonical(item["gate"]):
            raise Refused("request_stale")
        policy = CloudPolicy.from_live(
            original=review.original, disclosure=review.disclosure, statement=review.statement
        )
        args: dict[str, Any] = dict(scope=scope, policy=policy, disclosure=review.disclosure)
        if body is not None:
            args.update(request=body["request"], connection_id=self.incarnation)
        elif review.authority.offers(**args).get("approve_once") != "approve":
            raise Refused("request_proof_required")
        self._authorities[item["id"]] = review
        return review, args

    def challenge(self, ident: str, body: dict[str, Any]) -> dict[str, Any]:
        wire.validate(body, challenge=True)
        self._check_cutoff(self._segment_cutoff_ns)
        card = self._match(ident, body["request"])
        try:
            review, args = self._review(card, body)
            return review.authority.challenge(**args)
        except Refused:
            raise
        except ValueError:
            raise Refused("request_proof_invalid") from None

    def detail(self, ident: str, attempt_id: str | None = None) -> dict[str, Any]:
        saved = self._settled.get(attempt_id or "")
        if saved and saved.receipt["id"] != ident:
            raise Refused("not_found")
        card = self._cards.get(ident)
        if card is None and saved is None:
            saved = next(
                (v for v in reversed(self._settled.values()) if v.receipt["id"] == ident), None
            )
        result = {
            k: self._meta[k]
            for k in (
                "schema",
                "session_id",
                "generation",
                "set_revision",
                "trust_revision",
                "availability",
            )
        }
        if card is not None:
            result["item"] = card.item
            if self.protected_review is not None:
                # Dedicated protected disclosure only, not the shared SSE index.
                try:
                    review, _ = self._review(card)
                except (ValueError, OSError):
                    pass
                else:
                    result["trust_revision"] = review.scope.trust_revision
                    result["item"] = dict(
                        card.item,
                        disclosure=review.disclosure,
                        detail_complete=True,
                        actions=[
                            *card.item["actions"],
                            {"action": "approve_once", "proof": "approve"},
                        ],
                    )
                    result["item"].pop("reason", None)
        elif saved is not None:
            result["item"] = saved.tombstone
        else:
            raise Refused("not_found")
        if saved is not None and saved.receipt["attempt_id"] == attempt_id:
            result["receipt"] = saved.receipt
        return result

    def _match(self, ident: str, request: dict[str, Any]) -> _Card:
        self.refresh(force=True)
        card = self._cards.get(ident)
        if card is None:
            raise Refused("request_stale")
        item = card.item
        if item["revision"] != request["revision"] or item.get("binding") != request["binding"]:
            raise Refused("request_stale")
        action, data = request["action"], request["input"]
        if action == "approve_once":
            if self.protected_review is None or item["kind"] != "approval" or not item["actions"]:
                raise Refused("request_proof_required")
        elif {"action": action, "proof": "none"} not in item["actions"]:
            raise Refused("request_unsupported")
        if action == "ask_answer" and data["question_index"] != item["gate"]["question_index"]:
            raise Refused("request_stale")
        if action == "ask_dismiss" and not data and item["state"] != store.STATUS_TIMED_OUT:
            raise Refused()
        if action in ("ask_respond", "ask_revise"):
            questions = item["ask"]["questions"]
            answers = data["answers"]
            if len(answers) != len(questions) or any(
                q["id"] not in answers or (not q.get("multi") and len(answers[q["id"]]) > 1)
                for q in questions
            ):
                raise Refused()
        return card

    async def _apply(self, card: _Card, request: dict[str, Any]) -> dict[str, Any]:
        """Only existing local handlers can settle. Never forward op, by or remember."""
        h, key = self.handle, card.local_id
        action, data = request["action"], request["input"]
        if action == "deny":
            state = await h.approval_answer(key, False, False)
        elif action == "ask_answer":
            state = await h.ask_answer(
                key, data["value"], question_index=data["question_index"], by="remote"
            )
        elif action == "ask_respond":
            state = await h.ask_respond(key, data["answers"], by="remote")
        elif action == "ask_revise":
            await h.ask_revise(key, data["answers"], by="remote")
            state = "answered"
        elif action == "ask_decline":
            state = await h.ask_decline(key, by="remote")
        elif action == "ask_dismiss":
            state = await h.ask_dismiss(key, by="remote", reason=data.get("reason"))
        else:
            raise Refused("request_unsupported")
        result: dict[str, Any] = {
            "id": card.item["id"],
            "action": action,
            "attempt_id": request["attempt_id"],
            "status": "settled",
            "state": state,
        }
        if action in ("ask_respond", "ask_decline", "ask_revise"):
            row = h._session.ask_queue().find(key)
            if not row:
                raise Refused("request_unconfirmed")
            stored = (row.get("answered_by") or {}).get("surface") or "remote"
            result["delivered"] = bool(row.get("delivered"))
            result["answer_proof"] = answer_proof.reply_block(
                stamped="remote",
                recorded=weakest_surface("remote", stored),
                reason=answer_proof.UNSIGNED,
            )
        return result

    async def answer(
        self, ident: str, body: dict[str, Any], commit: Callable[[dict[str, Any]], Awaitable[int]]
    ) -> dict[str, Any]:
        wire.validate(body)
        admission, request = body["admission"], body["request"]
        scope = admission["scope"]
        if (
            scope["session_id"] != self.session_id
            or scope["generation"] != self.generation
            or scope["daemon_session_id"] != self.handle._session.session_id
        ):
            raise Refused("request_stale")
        attempt_id = request["attempt_id"]
        async with self._lock:
            saved = self._settled.get(attempt_id)
            if saved is None:
                self._match(ident, request)
            compare = wire.callback(ident, body)
            comparison = _digest(
                admission["login_binding"],
                scope,
                ident,
                request["binding"],
                request["revision"],
                request["action"],
                compare["input_digest"],
            )
            if saved is not None:
                if saved.comparison != comparison:
                    raise Refused("idempotency_conflict")
                return saved.receipt
            decision = None
            if request["action"] == "approve_once":
                try:
                    review, args = self._review(self._cards[ident], body)
                    decision = review.authority.verify_once(**args)
                except ValueError:
                    raise Refused("request_proof_invalid") from None
            # Serialize competing gestures, not local Stop. The epoch, expiry,
            # actual gate and policy are re-read after the one remote await.
            cutoff = await commit(compare)
            self._check_cutoff(cutoff)
            card = self._match(ident, request)
            wire.check_expiry(admission)
            self._check_cutoff(cutoff)
            try:
                if decision is not None:
                    from local_operator.remote_compute.cloud_authority import (
                        AuthorityRefused,
                    )

                    review, args = self._review(card, body)
                    try:
                        review.authority.consume_once(decision, **args)
                    except AuthorityRefused:
                        raise Refused("request_proof_invalid") from None
                    wire.check_expiry(admission)
                    self._check_cutoff(cutoff)
                    state = await self.handle.approval_answer(card.local_id, True, False)
                    receipt = {
                        "id": ident,
                        "action": "approve_once",
                        "attempt_id": attempt_id,
                        "status": "settled",
                        "state": state,
                    }
                else:
                    receipt = await self._apply(card, request)
            except Refused:
                raise
            except ValueError:
                raise Refused("request_stale") from None
            self._versions.pop(ident, None)
            self.publish(force=True)
            after = self._cards.get(ident)
            receipt["revision"] = after.item["revision"] if after else secrets.token_hex(16)
            tombstone = {k: v for k, v in card.item.items() if k not in ("binding", "reason")}
            tombstone.update(actions=[], state=receipt["state"], revision=receipt["revision"])
            if "ask" in tombstone:
                tombstone["ask"] = dict(
                    tombstone["ask"],
                    status=receipt["state"],
                    delivered=receipt.get("delivered", False),
                )
            self._settled[attempt_id] = _Settlement(comparison, receipt, tombstone)
            if len(self._settled) > _RECEIPTS:
                self._settled.popitem(last=False)
            self.handle._notify()
            return receipt
