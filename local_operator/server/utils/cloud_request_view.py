"""One Cloud viewer's request cut. No local session, peer, or cold-engage path."""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from typing import Any

from local_operator.asks.store import parse_mirror_request_id
from local_operator.remote_compute import cloud_request_wire as wire
from local_operator.session.frontend_state import (
    FrontendSessionState,
    FrontendStateStore,
    PendingGateState,
)


@dataclass(frozen=True)
class Card:
    item: dict[str, Any]
    offer: wire.Offer
    context_only: bool = False
    # A local, widget-safe address that changes with the displayed binding. An
    # old picker, including one mounted before a reconnect, cannot target its
    # replacement just because both runtime asks are called a-1234.
    handle: str = field(default_factory=lambda: "cloud-" + uuid.uuid4().hex[:16])

    def body(self, action: str, data: dict[str, Any]) -> dict[str, Any]:
        if (action, "none") not in self.offer.actions:
            raise wire.refusal(422)
        body = {
            "binding": self.item["binding"],
            "revision": self.item["revision"],
            "action": action,
            "input": data,
            "attempt_id": str(uuid.uuid4()),
        }
        self.offer.check(body, challenge=False)
        return body


class CloudRequestView:
    def __init__(self, sid: str) -> None:
        self.sid = sid
        self.epoch = uuid.uuid4().hex
        self.version = 0
        self.cards: dict[str, Card] = {}
        self.availability = "legacy"
        self.waiting: int | None = None
        self.partial = False
        self.revision: tuple[int, str, str | None] | None = None
        self.store = FrontendStateStore(self._state())

    def _state(self, **fields: Any) -> FrontendSessionState:
        return FrontendSessionState(
            session_id=f"cloud:{self.sid}", epoch=self.epoch, sequence=self.version, **fields
        )

    def find(self, handle: str) -> Card | None:
        return next((c for c in self.cards.values() if c.handle == handle), None)

    def clear(self) -> None:
        self.cards.clear()
        self.waiting = None
        self.partial = False
        self.revision = None
        self.version += 1
        self.store.replace_and_notify(self._state())

    def invalidate(self, card: Card | None = None) -> None:
        # A gap is not a settlement. Keep the previous cards for context, but
        # retire their widget ids and require a fresh owner-authorized read.
        if card is not None and self.find(card.handle) is None:
            return
        self.version += 1
        for key, current in self.cards.items():
            if (card is None or current is card) and current.offer.actions:
                self.cards[key] = Card(current.item, wire.Offer(()))
        self.store.notify_current_snapshot()

    def apply(self, page: dict[str, Any]) -> None:
        wire.check_page(page, self.sid)
        revision = page["generation"], page["set_revision"], page["trust_revision"]
        if self.revision and self.revision[0] > page["generation"]:
            self.invalidate()
            return
        cards = {}
        if not page["complete"]:
            # Absence from a prefix does not remove a sibling. A subsequent
            # complete read will replace these stale, non-actionable rows.
            cards.update(
                {k: Card(v.item, wire.Offer(()), context_only=True) for k, v in self.cards.items()}
            )
        for item in page["items"]:
            key = item["id"]
            offer = wire.offer_for(page, item)
            previous = self.cards.get(key)
            if (
                previous
                and not previous.context_only
                and previous.item == item
                and previous.offer == offer
                and self.revision
                and (self.revision[0], self.revision[2]) == (revision[0], revision[2])
            ):
                cards[key] = previous
            else:
                cards[key] = Card(item, offer)
        if (
            self.revision == revision
            and cards == self.cards
            and self.partial == (not page["complete"])
            and self.availability == page["availability"]
            and self.store.state_reference().pending_gates_total == page["pending_count"]
            and self.store.state_reference().asks_open == page["asks_open"]
        ):
            return
        gates = [
            c.item["gate"]
            for c in cards.values()
            if not c.context_only and "gate" in c.item and c.item["state"] == "pending"
        ]
        asks = [c.item["ask"] for c in cards.values() if not c.context_only and "ask" in c.item]
        self.version += 1
        state = self._state(
            pending_gate=gates[0] if gates else None,
            pending_gates=gates,
            pending_gates_total=page["pending_count"],
            pending_gates_truncated=not page["complete"],
            asks=asks,
            asks_open=page["asks_open"],
            asks_truncated=not page["complete"],
        )
        self.cards, self.revision = cards, revision
        self.availability = page["availability"]
        self._publish(state)

    def _publish(self, state: FrontendSessionState) -> None:
        pending, asks = state.pending_gates_total, state.asks_open
        self.waiting = pending + asks if pending is not None and asks is not None else None
        self.partial = bool(
            state.pending_gates_truncated
            or state.asks_truncated
            or (pending or 0) > len(state.pending_gates or [])
            or (asks or 0) > sum(q.status == "open" for q in state.asks or [])
        )
        self.store.replace_and_notify(state)

    def legacy(self, projection: dict[str, Any]) -> None:
        # .18 projects an older queue, not a safe answer door. Never synthesize
        # generation, authority, or an answer from the pending-message queue.
        if self.revision or not projection.keys() & {
            "pending",
            "pending_gate",
            "pending_gates",
            "asks",
            "asks_open",
            "ask_proof",
            "pending_count",
            "pending_gates_total",
            "pending_gates_truncated",
            "asks_truncated",
            "location_prompt",
        }:
            return
        current = self.store.state
        asks = projection.get("asks", current.asks)
        # A sparse legacy frame can explicitly clear one family without
        # replacing the other. Preserve settled rows as history, never debt.
        if projection.get("asks_open") == 0:
            asks = [
                q
                for q in asks or ()
                if (q.get("status", "open") if isinstance(q, dict) else q.status) != "open"
            ]
        gates = projection.get("pending_gates")
        if not isinstance(gates, list):
            front = projection.get("pending", projection.get("pending_gate"))
            if not projection.keys() & {"pending", "pending_gate"}:
                gates = current.pending_gates or []
            else:
                gates = [front] if isinstance(front, dict) else []
        if asks is not None:
            gates = [
                g
                for g in gates
                if not (
                    (g.get("kind") if isinstance(g, dict) else g.kind) == "ask"
                    and parse_mirror_request_id(
                        str(g.get("request_id", "") if isinstance(g, dict) else g.request_id)
                    )
                    is not None
                )
            ]
        # A legacy producer may mark a gate terminal before the full
        # requests_v1 cut arrives. It is visible history, not a pending gate.
        replace_gates = projection.keys() & {"pending", "pending_gate", "pending_gates"}
        unavailable = [
            PendingGateState.model_validate(g)
            for g in gates
            if isinstance(g, dict) and g.get("state") == "unavailable"
        ]
        gates = [g for g in gates if not isinstance(g, dict) or g.get("state") != "unavailable"]
        count = projection.get(
            "pending_gates_total",
            projection.get(
                "pending_count", len(gates) if replace_gates else current.pending_gates_total
            ),
        )
        if count == 0:
            gates = []
        self.version += 1
        state = self._state(
            pending_gate=gates[0] if gates else None,
            pending_gates=gates,
            pending_gates_total=count,
            pending_gates_truncated=projection.get(
                "pending_gates_truncated", current.pending_gates_truncated
            ),
            ask_proof=projection.get("ask_proof", getattr(current, "ask_proof", None)),
            asks=asks,
            asks_open=projection.get("asks_open", current.asks_open),
            asks_truncated=projection.get("asks_truncated", current.asks_truncated),
            location_prompt=projection.get("location_prompt", current.location_prompt),
        )
        items = [
            {
                "id": "legacy-gate-" + g.request_id,
                "kind": "approval" if g.kind == "approval" else "blocking_ask",
                "gate": g.model_dump(),
                "state": "pending",
            }
            for g in state.pending_gates or ()
        ] + [
            {
                "id": "legacy-ask-" + q.ask_id,
                "kind": "ask",
                "ask": q.model_dump(),
                "state": q.status,
            }
            for q in state.asks or ()
        ]
        if not replace_gates:
            items.extend(c.item for c in self.cards.values() if c.item["state"] == "unavailable")
        for gate in unavailable:
            items.append(
                {
                    "id": "legacy-gate-" + gate.request_id,
                    "kind": "approval" if gate.kind == "approval" else "blocking_ask",
                    "gate": gate.model_dump(),
                    "state": "unavailable",
                }
            )
        if state.location_prompt:
            items.append(
                {
                    "id": "legacy-location",
                    "kind": "typed",
                    "typed": {"operation": "location"},
                    "state": "pending",
                }
            )
        if [c.item for c in self.cards.values()] != items:
            self.cards = {item["id"]: Card(item, wire.Offer(())) for item in items}
        self._publish(state)
