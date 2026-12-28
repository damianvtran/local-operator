"""Context-local binding between a profile review card and its proposal ids.

Host-only plumbing (stdlib-only leaf, no import cycles). Keeps the 2/3-argument
``ApprovalGate`` callback signature intact while letting a batched card's ids and
its explicit human-denial outcome travel with the coroutine that awaits
``ask_approval``. A mutable list box is used because ``asyncio`` tasks copy their
``Context`` on creation — mutating the shared list is visible across both sides.
"""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from typing import Iterator

_GATE_PROPOSAL_IDS: ContextVar[tuple[str, ...]] = ContextVar(
    "gate_profile_proposal_ids", default=()
)
_GATE_DENIAL_BOX: ContextVar[list[bool] | None] = ContextVar(
    "gate_profile_denial_box", default=None
)


def current_gate_proposal_ids() -> tuple[str, ...]:
    """Proposal ids bound to the approval card being raised in this context."""
    return _GATE_PROPOSAL_IDS.get()


@contextmanager
def profile_card_scope(ids: tuple[str, ...] | list[str]) -> Iterator[list[bool]]:
    """Bind proposal ids and collect explicit-denial evidence for one card await."""
    box: list[bool] = []
    token_ids = _GATE_PROPOSAL_IDS.set(tuple(ids))
    token_box = _GATE_DENIAL_BOX.set(box)
    try:
        yield box
    finally:
        _GATE_DENIAL_BOX.reset(token_box)
        _GATE_PROPOSAL_IDS.reset(token_ids)


def note_explicit_gate_denial() -> None:
    """Record (inside the card's scope) that a person explicitly denied the card."""
    box = _GATE_DENIAL_BOX.get()
    if box is not None:
        box.append(True)
