"""Short-lived Desktop display evidence, never a queue or an authorization store.

The renderer echoes the public binding unchanged (the protected confirmation
context commits to it). Retain only comparison fingerprints and input shape,
never the user's answers, disclosure, challenge, signature or upstream token.
"""

from __future__ import annotations

import hashlib
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any

from local_operator.remote_compute import cloud_request_wire as wire


def _fingerprint(*parts: object) -> bytes:
    return hashlib.sha256(repr(parts).encode()).digest()


@dataclass
class _View:
    revision: tuple[int, str, str | None]
    capabilities: list[str]
    items: dict[str, tuple[bytes, wire.Offer]] = field(default_factory=dict)


class DisplayedRequests:
    """One event-loop-local book. Eviction requires a fresh owner read."""

    def __init__(self) -> None:
        self._views: OrderedDict[bytes, _View] = OrderedDict()

    def view(self, login: object, sid: str) -> _View | None:
        return self._views.get(_fingerprint(login, sid))

    def forget(self, login: object, sid: str) -> None:
        self._views.pop(_fingerprint(login, sid), None)

    def display(
        self,
        login: object,
        page: dict[str, Any],
        *,
        continuation: bool = False,
    ) -> dict[str, Any]:
        sid = page["session_id"]
        key = _fingerprint(login, sid)
        old = self._views.get(key)
        revision = (page["generation"], page["set_revision"], page["trust_revision"])
        detail = "item" in page
        if continuation and (old is None or revision != old.revision):
            raise wire.refusal(409)
        if detail:
            # Detail doesn't advertise set capabilities. A deep link can be
            # viewed immediately, but needs the matching set to enable actions.
            caps = old.capabilities if old and old.revision == revision else []
        else:
            caps = page["capabilities"]
        view = _View(revision, caps)
        if old and (detail or continuation) and old.revision == revision:
            view.items.update(old.items)
        result = []
        for item in [page["item"]] if detail else page["items"]:
            offer = wire.offer_for({**page, "capabilities": caps}, item)
            view.items.pop(item["id"], None)
            if offer.actions:
                view.items[item["id"]] = (_fingerprint(item["revision"], item["binding"]), offer)
            result.append(
                {**item, "actions": [{"action": a, "proof": p} for a, p in offer.actions]}
            )
        self._views[key] = view
        self._views.move_to_end(key)
        if len(self._views) > 128:
            self._views.popitem(last=False)
        return {**page, **({"item": result[0]} if detail else {"items": result})}

    def lookup(self, login: object, sid: str, rid: str, body: dict[str, Any]) -> wire.Offer:
        view = self.view(login, sid)
        row = view.items.get(rid) if view else None
        if not row or row[0] != _fingerprint(body["revision"], body["binding"]):
            raise wire.refusal(409)
        return row[1]

    def withdraw(self, login: object, sid: str, rid: str, body: dict[str, Any]) -> None:
        view = self.view(login, sid)
        row = view.items.get(rid) if view else None
        if row and view and row[0] == _fingerprint(body["revision"], body["binding"]):
            del view.items[rid]
