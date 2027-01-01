"""Cloud cards in the existing TUI queue, without invoking a local approval policy."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING, Any

from local_operator.i18n.keys import relay_asks
from local_operator.i18n.keys import tui_cloud_requests as labels
from local_operator.i18n.keys import tui_small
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
_cloud = tr("tui.cloud_requests")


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
    for number, card in enumerate(view.cards.values(), 1):
        item, handle = card.item, card.handle
        kind = item["kind"]
        actions = {a for a, p in card.offer.actions if p == "none"}
        unavailable = item["state"] == "unavailable"
        if unavailable:
            actions.clear()
        revising = "ask_revise" in actions
        gate = item.get("gate") or {}
        row = dict(item.get("ask") or {})
        if kind == "ask" and row:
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
            if item["state"] != "pending" and not unavailable:
                continue
            title = gate.get("title") or (item.get("typed") or {}).get("operation") or kind
            question = " · ".join(
                str(x) for x in (title, gate.get("bridge_notice"), gate.get("detail")) if x
            )
            options = gate.get("options") if kind == "blocking_ask" else None
            if not options or len(options) < 2:
                if kind == "blocking_ask":
                    actions.clear()
                options = _choices() if "deny" in actions else []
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
        if unavailable or card.context_only:
            row["status"] = "unavailable"
        if readonly:
            reason = item.get("reason")
            if view.availability == "legacy" or reason == "upgrade_required":
                label = labels.card_legacy()
            elif reason == "requires_original_device":
                label = labels.card_original()
            elif reason == "requires_paired_device":
                label = labels.card_paired()
            else:
                label = labels.card_unavailable()
        elif kind == "approval":
            label = labels.card_deny_only()
        elif revising:
            label = labels.card_edit()
        else:
            label = labels.card_unsigned()
        heading = _cloud(label)
        marker = _cloud(labels.card_unavailable()) if unavailable else ""
        if marker:
            # The two complete labels together can exceed a narrow picker's
            # title budget. Keep the terminal status persistent and let the
            # read-only detail wrap the reason, not replace it with a brand.
            if heading != marker and row["questions"]:
                detail = row["questions"][0]
                detail["question"] = f"{detail.get('question', '')}\n{heading}"
            heading = marker
        # Runtime ids can collide across children; only the local, per-cut
        # handle goes into widget IDs, drafts and callbacks, never a binding.
        row["ask_id"] = handle
        rows.append(
            replace(
                ask_rows([row])[0],
                card_title=heading,
                display_id=f"#{number}",
                receipt_label=marker,
                urgent=not readonly and bool(row.get("urgent")),
                can_revise=revising,
                edit_label=_cloud(labels.queue_edit()) if revising else "",
                read_only=readonly,
                can_decline="ask_decline" in actions,
                can_dismiss="ask_dismiss" in actions,
                allow_free_text=not readonly and kind != "approval",
            )
        )
    return rows


def queue_summary(view: CloudRequestView, rows: list[AskRow]) -> str:
    if view.partial:
        parts = [_cloud(labels.queue_partial())]
        if view.waiting is not None:
            parts.append(_cloud(labels.queue_waiting(count=str(view.waiting))))
        return " · ".join(parts)
    if not any(r.answerable for r in rows) and any(r.delivering for r in rows):
        return _cloud(labels.receipt_delivering())
    open_rows = [row for row in rows if row.answerable]
    if not open_rows and any(row.receipt_label for row in rows):
        return _cloud(labels.card_unavailable())
    if open_rows and all(row.read_only for row in open_rows):
        reasons = {row.card_title for row in open_rows}
        reason = next(iter(reasons)) if len(reasons) == 1 else _cloud(labels.card_unavailable())
        return f"{len(open_rows)} · {reason}" if len(open_rows) > 1 else reason
    if any(row.read_only for row in open_rows):
        # The bar opens the list. A mixed list cannot promise an answer on
        # its head row, or conflate a protected gate with a writable one.
        return _cloud(labels.queue_waiting(count=str(len(open_rows))))
    return ""


def picker_action(card: Card, answers: dict[str, list[str]]) -> tuple[str, dict[str, Any]] | None:
    """An Escape, skip or close on a blocking request never answers it."""
    kind = card.item["kind"]
    if kind == "ask":
        # Editing is a different gesture. Never reclassify a stale response
        # as a correction to an answer submitted by another viewer.
        return "ask_respond", {"answers": answers}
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
            text = _cloud(labels.receipt_unconfirmed())
        elif getattr(error, "status", None) == 409:
            text = _cloud(labels.receipt_stale())
        elif getattr(error, "status", None) in (403, 422):
            text = _cloud(labels.card_unavailable())
        else:
            text = cloud_refusal_copy_text(error)
        return {"ok": False, "error": f"{CLOUD_BRAND} · {text}"}
    assert receipt is not None
    if receipt["action"] == "deny":
        notice = _small(tui_small.approval_decision_denied()).strip()
    elif receipt["action"] == "ask_dismiss":
        notice = _asks(relay_asks.status_dismissed())
    elif receipt["action"] == "ask_decline":
        notice = _cloud(labels.receipt_declined())
    elif receipt.get("delivered") is False:
        notice = _cloud(labels.receipt_delivering())
    else:
        notice = _cloud(labels.receipt_answered())
    return {"ok": True, "notice": f"{CLOUD_BRAND} · {notice}", "receipt": receipt}
