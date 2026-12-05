"""Build an operator's composer row for a CHILD — the one decode path, two hosts.

docs/SUBAGENT_COMPOSER.md §3.4 item 5: the owner's in-process ``Session.child_input``
and the runtime's ``ServingSessionHandle.child_input`` both land here, so a
TUI, the desktop, the phone relay and a mesh peer decode attachments through
EXACTLY the helpers the parent's own ``prompt``/``steer`` use
(``image_blocks_in_thread``, ``audio_blocks``, ``document_blocks``). A second
decoder would be a second place for a paste to half-decode or a file chip to
vanish; this module exists so there is only one.

The row is a real ``Message.user`` (text, images, audio, documents) carrying
the client's ``command_id`` as its ``id`` so Esc-recall (``child_recall``) can
name it, plus the ``input_mode``/``input_path`` annotation the parent path
stamps. The ``<operator-message>`` envelope and the ``hub_receipt`` marker are
NOT applied here — ``SubagentComms.operator_input`` owns them, because it is
the only place that knows whether the row is being injected, buffered or used
as a resume instruction.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, cast

from local_operator.harness.types import Message

if TYPE_CHECKING:
    from local_operator.harness.types import AudioContent, DocumentContent, ImageContent

__all__ = ["build_child_message", "child_model_of", "ALLOWED_DELIVERIES"]

#: The busy-delivery words ``Session.steer_message`` understands; anything
#: else is refused at the wire (``validate_control_frame``), never coerced.
ALLOWED_DELIVERIES: frozenset[str] = frozenset({"steer", "queue", "both"})


def child_model_of(comms: Any, job_id: str) -> Any:
    """The CHILD's current model spec, for ``document_blocks``' injection stamp.

    A document block records how the turn was expected to reach the model
    (``server.document_blocks`` docstring, amendment 6); for a child that is
    the child's model, not the parent's. ``None`` when the child is not live —
    the helper then stamps nothing, which is what a resume (new model picked
    at launch) wants.
    """
    record = None
    lookup = getattr(comms, "_record", None)
    if callable(lookup):
        try:
            record = lookup(job_id)
        except Exception:  # noqa: BLE001 — a reduced double reads as "no child"
            record = None
    child = getattr(record, "child", None)
    return getattr(child, "model", None) if child is not None else None


async def build_child_message(
    *,
    text: str,
    command_id: str,
    images: list[dict[str, str]] | list["ImageContent"] | None = None,
    audio: list[dict[str, str]] | list["AudioContent"] | None = None,
    files: list[dict[str, Any]] | list["DocumentContent"] | None = None,
    input_mode: str | None = None,
    input_path: str | None = None,
    model: Any = None,
) -> Message:
    """Decode the wire's attachments with the parent's helpers and build the row.

    Already-decoded blocks (an in-process owner that bounded them itself) pass
    through, for the reason ``ServingSessionHandle.prompt`` documents: a caller
    that bounded already must not be made to yield again. ``files`` entries that
    are still ``FileRef`` dicts are resolved through ``document_blocks`` and a
    missing digest raises ``AttachmentMissing`` BEFORE anything is queued.
    """
    # Local imports: ``server`` imports widely and this module is reached from
    # ``harness`` — the same direction ``serving.py`` already takes.
    from local_operator.session.runtime.server import (
        audio_blocks,
        document_blocks,
        image_blocks_in_thread,
    )

    image_rows = (
        cast(list["ImageContent"], images)
        if _already_decoded(images)
        else await image_blocks_in_thread(cast(list[dict[str, str]] | None, images))
    )
    audio_rows = (
        cast(list["AudioContent"], audio)
        if _already_decoded(audio)
        else audio_blocks(cast(list[dict[str, str]] | None, audio))
    )
    document_rows = (
        cast(list["DocumentContent"], files)
        if _already_decoded(files)
        else document_blocks(cast(list[dict[str, Any]] | None, files), model)
    )
    extra: dict[str, Any] = {"id": command_id}
    if input_mode:
        extra["input_mode"] = input_mode
    if input_path:
        extra["input_path"] = input_path
    return Message.user(text, image_rows, audio_rows, document_rows, **extra)


def _already_decoded(rows: Any) -> bool:
    """True when ``rows`` is a non-empty list of content blocks, not wire dicts."""
    return bool(rows) and isinstance(rows, list) and not isinstance(rows[0], dict)
