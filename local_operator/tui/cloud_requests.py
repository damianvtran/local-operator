"""Cloud cards in the existing TUI queue, without invoking a local approval policy."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING, Any

from local_operator.i18n.keys import (
    relay_asks,
    tui_library,
    tui_small,
    wire_tool_rows_bridge,
)
from local_operator.i18n.text import tr
from local_operator.remote_compute.cloud_tiers import (
    CLOUD_BRAND,
    cloud_refusal_copy_text,
)
from local_operator.tui.widgets.ask_queue import AskRow, ask_rows

if TYPE_CHECKING:
    from local_operator.server.utils.cloud_request_view import Card, CloudRequestView

_asks = tr("relay.asks")
_small = tr("tui.small")


def _choices() -> list[dict[str, str]]:
    # Closing a picker, including a passive picker opened on the user's behalf,
    # must never translate to a denial. Deny is a separate, non-default row.
    return [
        {"label": _asks(relay_asks.arrival_close())},
        {"label": _asks(relay_asks.pending_deny())},
    ]


def terminal_rows(view: CloudRequestView) -> list[AskRow]:
    """Keep the canonical asks and gate counts separate; combine only for display."""
    rows = []
    for card in view.cards.values():
        item, handle = card.item, card.handle
        kind = item["kind"]
        actions = {a for a, p in card.offer.actions if p == "none"}
        revising = "ask_revise" in actions
        gate = item.get("gate") or {}
        row = dict(item.get("ask") or {})
        heading = CLOUD_BRAND
        if kind == "ask" and row:
            if revising:
                heading += " · " + tr("tui.library")(tui_library.hint_edit())
                row["status"] = "open"
            # No command execution or Bridge/site decision through ordinary
            # text input. Keep full options, recommendations and descriptions.
            row["questions"] = [
                {
                    k: q[k]
                    for k in (
                        "id",
                        "question",
                        "multi",
                        "options",
                        "recommended",
                        "recommended_all",
                    )
                    if k in q
                }
                for q in row.get("questions", ())
                if isinstance(q, dict)
            ]
        else:
            if item["state"] != "pending":
                continue
            if kind == "approval":
                heading += " · " + _asks(relay_asks.pending_kind_approval())
            title = gate.get("title") or (item.get("typed") or {}).get("operation") or kind
            question = "\n".join(
                str(x) for x in (title, gate.get("bridge_notice"), gate.get("detail")) if x
            )
            options = gate.get("options") if kind == "blocking_ask" else None
            if not options or len(options) < 2:
                if kind == "blocking_ask":
                    actions.clear()
                options = (
                    _choices()
                    if "deny" in actions
                    else [
                        {"label": _asks(relay_asks.arrival_close())},
                        {"label": _small(tui_small.settings_view_read_only_pane())},
                    ]
                )
            row = {
                "status": "open",
                "urgent": True,
                "questions": [
                    {
                        "id": handle,
                        "question": question,
                        "options": options,
                        "recommended": gate.get("recommended") if "ask_answer" in actions else None,
                    }
                ],
            }
        readonly = not actions.intersection(("ask_respond", "ask_revise", "ask_answer", "deny"))
        if readonly:
            heading += " · " + _small(tui_small.settings_view_read_only_pane())
        elif kind != "approval":
            heading += " · " + _asks(relay_asks.card_approval_notice_short())
        # Runtime ids can collide across children; only the local, per-cut
        # handle goes into widget IDs, drafts and callbacks, never a binding.
        row["ask_id"] = handle
        rows.append(
            replace(
                ask_rows([row])[0],
                card_title=heading,
                read_only=readonly,
                can_decline="ask_decline" in actions,
                can_dismiss="ask_dismiss" in actions,
                allow_free_text=not readonly and kind != "approval",
            )
        )
    return rows


def picker_action(card: Card, answers: dict[str, list[str]]) -> tuple[str, dict[str, Any]] | None:
    """An Escape, skip or close on a blocking request never answers it."""
    kind = card.item["kind"]
    if kind == "ask":
        action = "ask_revise" if card.item["state"] == "answered" else "ask_respond"
        return action, {"answers": answers}
    if set(answers) != {card.handle}:
        return None
    values = answers[card.handle]
    if kind == "approval" and values == [_asks(relay_asks.pending_deny())]:
        return "deny", {}
    if kind == "blocking_ask" and len(values) == 1:
        return "ask_answer", {"question_index": card.offer.index, "value": values[0]}
    return None


def request_outcome(
    *, receipt: dict[str, Any] | None = None, error: Exception | None = None
) -> dict[str, Any]:
    if error is not None:
        if getattr(error, "status", None) == 504:
            text = tr("wire.tool_rows.bridge")(wire_tool_rows_bridge.outcome_short_unconfirmed())
        elif getattr(error, "status", None) in (409, 422):
            text = _small(tui_small.settings_view_read_only_pane())
        else:
            text = cloud_refusal_copy_text(error)
        return {"ok": False, "error": f"{CLOUD_BRAND} · {text}"}
    assert receipt is not None
    if receipt["action"] == "deny":
        notice = _small(tui_small.approval_decision_denied()).strip()
    elif receipt["action"] == "ask_dismiss":
        notice = _asks(relay_asks.status_dismissed())
    elif receipt.get("delivered") is False:
        notice = _asks(relay_asks.status_delivering())
    else:
        notice = _asks(relay_asks.sheet_settled())
    if receipt.get("answer_proof", {}).get("counted") is False:
        notice += " · " + _asks(relay_asks.card_proof_not_counted())
    return {"ok": True, "notice": f"{CLOUD_BRAND} · {notice}", "receipt": receipt}
