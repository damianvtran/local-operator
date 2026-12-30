"""Canonical input-surface and profile-trust classifiers shared by session and transcript.

LEAF ON PURPOSE: stdlib-only at module scope so ``session.prefix_cache``,
``session.transcript`` (via lazy import inside ``_PrefixSink``), and
``session.session`` share ONE implementation with zero import-graph weight.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

#: ``provider_payload`` key on a user row whose prompt arrived over a REMOTE
#: connection (mesh member, peer pilot, relayed phone). Invisible to the model and
#: to providers, like the harness-injection stamp beside it, and read only by
#: ``Session._note_run_input``: such a row is the user's turn, but it is not the
#: owner typing at this machine, so it never authorizes a card-free account
#: profile save (operator: "a peer ... request never authorizes an edit").
REMOTE_PROMPT_KEY = "lop_remote_prompt"

#: ``provider_payload`` key on a user row naming the SURFACE its human input came
#: from (ADR 0009 Decision 1, mobile repo ``docs/adr/0009-*``). Why it exists: the
#: phone should hear about work it started, and the desktop about everything
#: else, and no other record says which surface a turn came from (``origin.json``
#: is the code path that created a directory, ``mesh.json`` the device). The
#: value is decided by the runtime from the AUTHENTICATED connection
#: (``server._input_surface_for``), never read off a frame, and defaults to
#: ``tui`` for the in-process owner. Invisible to the model and to providers,
#: like the remote-prompt stamp beside it.
INPUT_SURFACE_KEY = "lop_input_surface"

#: The routing vocabulary. ``unknown`` is the reading for a conversation with no
#: stamped human input (a legacy row, a channel-only conversation) and routes as
#: non-mobile, which errs quiet on the phone.
INPUT_SURFACES = frozenset({"mobile", "remote", "desktop", "tui", "unknown"})

#: ``provider_payload`` key on a user row admitted from Local Operator Computer's
#: OWN on-screen surface (the Option+Space HUD's voice admission into a Computer
#: session). ``lop_input_surface`` cannot say this: the HUD and the desktop chat
#: composer both arrive on the ``desktop`` connection. Such a turn is an
#: ON-SCREEN job — the session arms the request-local directive note and withholds
#: the off-screen surfaces for that turn only (``Session._with_on_screen_note``,
#: ``Session._withheld_tools_now``); the next prompt re-arms or clears it, so a
#: session that was an ordinary chat is never altered for good. Invisible to the
#: model and to providers, like the surface stamp beside it.
ON_SCREEN_TURN_KEY = "lop_on_screen_turn"

#: Internal inputs that carry no outside party's words (``_note_run_input``).
_PROFILE_BENIGN_INPUTS = frozenset(
    {
        "wake_prompt",
        "monitor_prompt",
        "job_result",
        "session_incident",
        "session_model_switch",
        "session_credential_redaction",
        "todo_reminder",
        "project_reminder",
        "owed_reply_reminder",
        "profile_proposal_result",
        # ask_withdrawn (ASK_WITHDRAWN_MESSAGE_TYPE): host or model withdrawal
        # receipts carry no outside party words. "benign" is neutral in
        # _note_run_input and _PrefixSink (never sets _run_owner_consent,
        # never sets _run_untrusted_input, never clears prior taint).
        "ask_withdrawn",
    }
)


@dataclass(frozen=True, slots=True)
class ProfileTrustFold:
    """Exact 4-bit summary of ``_reconstruct_profile_trust`` over a dropped prefix.

    Computed forward in O(1) state during ``_PrefixSink.observe`` and persisted
    as an optional key inside the v1 prefix sidecar so resumed sessions never
    materialise the dropped prefix to decide whether the episode is tainted.

    * ``has_record`` — whether any ``profile_trust`` custom row appeared in the
      prefix.
    * ``record_tainted`` — valid when ``has_record`` is True: whether the newest
      prefix ``profile_trust`` row was True/corrupt OR any non-assistant/non-tool
      message after it classified as ``untrusted``.
    * ``untrusted_since_assistant`` — whether any non-assistant/non-tool message
      since the newest ``assistant`` message in the prefix (or from start if
      none) classified as ``untrusted``; equals the legacy backward walk over
      the prefix when entering with ``anchored=True``.
    * ``legacy_tainted`` — exact result of the legacy (no-record) backward walk
      over the prefix alone starting with ``anchored=False``.
    """

    has_record: bool
    record_tainted: bool
    untrusted_since_assistant: bool
    legacy_tainted: bool


def _is_remote_prompt(message: Any) -> bool:
    payload = getattr(message, "provider_payload", None)
    return isinstance(payload, Mapping) and bool(payload.get(REMOTE_PROMPT_KEY))


def _input_surface_of(message: Any) -> str | None:
    """The stamped surface of one row, or ``None`` when it carries no stamp."""
    payload = getattr(message, "provider_payload", None)
    if not isinstance(payload, Mapping):
        return None
    value = payload.get(INPUT_SURFACE_KEY)
    return value if isinstance(value, str) and value in INPUT_SURFACES else None


def _profile_input_class(message: Any) -> str:
    """``owner`` | ``consent`` | ``untrusted`` | ``benign`` for one run input.

    The ONE classifier both the live run (``Session._note_run_input``), the
    prefix fold (``_PrefixSink.observe``), and episode reconstruction
    (``_reconstruct_profile_trust``) use, so a resume can never classify
    history differently from the run that lived it. Fails CLOSED: remote
    prompts, harness injections, unknown internal types and ask answers not
    provably a person on a local surface are ``untrusted``. ``owner`` is a
    typed, non-injected, non-remote user row.
    """
    from local_operator.asks.surfaces import PROFILE_CONSENT_SURFACES
    from local_operator.harness.rows import is_harness_injection
    from local_operator.supplements.trigger import ask_answer_is_person

    custom_type = getattr(message, "custom_type", None)
    if _is_remote_prompt(message) or is_harness_injection(message):
        return "untrusted"
    if custom_type == "ask_response":
        details = getattr(message, "details", None)
        by = details.get("answered_by") if isinstance(details, Mapping) else None
        # ``desktop``/``tui`` are consent only because the runtime now stamps
        # every WIRE answer's surface from a per-connection capability proof
        # (``asks/surfaces.stamp_answer_surface``): a frame's own ``by`` can no
        # longer write them, so an unproven answer reads ``unverified``/``remote``
        # and lands here as untrusted.
        if (
            ask_answer_is_person(message)
            and isinstance(by, Mapping)
            and by.get("surface") in PROFILE_CONSENT_SURFACES
        ):
            return "consent"
        return "untrusted"
    if custom_type is not None:
        return "benign" if custom_type in _PROFILE_BENIGN_INPUTS else "untrusted"
    if getattr(message, "role", None) != "user":
        return "untrusted"
    return "owner"
