"""Provider codes cross snapshots intact; only presentation resolves their labels.

This boundary is deliberately TUI-only: backend DTOs and HTTP state codes remain
machine-readable. Retaining codes avoids credential-store reads on locale repaint
and prevents translated text from becoming an authentication predicate.
"""

from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType
from typing import TYPE_CHECKING

from local_operator.i18n.keys import tui_provider_state as _state
from local_operator.i18n.resolve import RTL_LOCALES
from local_operator.i18n.text import tr

if TYPE_CHECKING:
    from local_operator.i18n.display import TechnicalSpan
    from local_operator.i18n.messages import RenderedMessage


@dataclass(frozen=True)
class ProviderStateRow:
    """An opaque provider identity paired with an untranslated backend state."""

    provider_id: str
    state_code: str


_resolve = tr("tui.provider_state")

_STATE_MESSAGES = MappingProxyType(
    {
        "logged_in": _state.logged_in(),
        "env_key": _state.env_key(),
        "needs_login": _state.needs_login(),
        "local_ready": _state.local_ready(),
        "local_unconfigured": _state.local_unconfigured(),
    }
)

#: Non-deferred TUI catalogue ids emitted on ``NoticeEvent.code`` for org-MFA
#: dead grants, mapped back to their canonical reauth reason so TUI notice
#: rendering stays single-source-of-truth and always instructs ``/login radient``.
MFA_NOTICE_CODE_TO_REASON = MappingProxyType(
    {
        "tui.provider_state.mfa_enrollment_required": "mfa_enrollment_required",
        "tui.provider_state.mfa_enrollment_required_generic": "mfa_enrollment_required",
        "tui.provider_state.mfa_reauth_required": "mfa_reauth_required",
        "tui.provider_state.mfa_reauth_required_generic": "mfa_reauth_required",
    }
)

_TRAILING_PUNCT = frozenset(".,;:!?۔؟،؛")


def provider_state_label(state_code: str) -> str:
    """Resolve at paint time; unknown codes fail loudly rather than hiding drift."""
    return _resolve(_STATE_MESSAGES[state_code])


def trailing_command_spans(text: str, command: str) -> tuple["TechnicalSpan", ...]:
    """Locate the template's trailing ``command`` via ``rfind`` with strict token boundaries.

    Searching from the right prevents a hostile ``org_name`` at the front of the
    sentence (e.g. ``"Evil/login radient"``) from stealing the span or crashing
    ``isolated_status_text``'s whole-token prefix/suffix validator.
    """
    from local_operator.i18n.display import TechnicalSpan

    if not command:
        return ()
    idx = text.rfind(command)
    if idx < 0:
        return ()
    if idx > 0 and not text[idx - 1].isspace():
        return ()
    suffix = idx + len(command)
    while suffix < len(text) and text[suffix] in _TRAILING_PUNCT:
        suffix += 1
    if suffix < len(text) and not text[suffix].isspace():
        return ()
    return (TechnicalSpan(idx, idx + len(command), command),)


def mfa_reauth_record(
    reason: str | None,
    org_name: str | None = None,
    *,
    locale: str | None = None,
) -> tuple["RenderedMessage", tuple["TechnicalSpan", ...]] | None:
    """Raw localized ``RenderedMessage`` + trailing ``/login radient`` span for org-MFA banners.

    Callers that wrap or fit across columns (``NoticeBlock``, ``welcome``,
    ``usage_panel``) MUST consume this raw record first and apply bidi
    isolation AFTER fitting/wrapping so isolates stay balanced on every line.
    """
    from local_operator.i18n.messages import render_record
    from local_operator.i18n.text import active_locale
    from local_operator.providers.oauth.callback_server import (
        REAUTH_REASON_MFA_ENROLLMENT_REQUIRED,
        REAUTH_REASON_MFA_REAUTH_REQUIRED,
        sanitize_org_name,
    )

    clean_org = sanitize_org_name(org_name)
    if reason == REAUTH_REASON_MFA_ENROLLMENT_REQUIRED:
        message = (
            _state.mfa_enrollment_required(org_name=clean_org)
            if clean_org
            else _state.mfa_enrollment_required_generic()
        )
    elif reason == REAUTH_REASON_MFA_REAUTH_REQUIRED:
        message = (
            _state.mfa_reauth_required(org_name=clean_org)
            if clean_org
            else _state.mfa_reauth_required_generic()
        )
    else:
        return None
    target_locale = locale if locale is not None else active_locale()
    record = render_record(message.code, dict(message.params), locale=target_locale)
    spans = trailing_command_spans(record.text, "/login radient")
    return record, spans


def mfa_reauth_banner(
    reason: str | None,
    org_name: str | None = None,
    *,
    locale: str | None = None,
    display: bool = False,
) -> str | None:
    """One-line TUI banner for Radient org-MFA reauth, or ``None`` for other reasons.

    ALWAYS instructs ``/login radient`` (never ``lop login radient``), because
    TUI readers are already inside the interactive slash-command surface.
    Applies RTL bidi isolation for ``/login radient`` when ``display=True``,
    falling back safely to per-line RLI wrapping if hostile text fails strict
    island validation.
    """
    from local_operator.i18n.display import isolated_status_text
    from local_operator.tui.i18n_status import strip_display_controls

    built = mfa_reauth_record(reason, org_name, locale=locale)
    if built is None:
        return None
    record, spans = built
    if not display or record.source_locale not in RTL_LOCALES:
        return record.text
    try:
        return isolated_status_text(record, spans)
    except ValueError:
        clean = strip_display_controls(record.text)
        return "\n".join(f"\u2067{line}\u2069" for line in clean.split("\n"))


def org_mfa_tui_guidance(
    code: str,
    *,
    org_name: str | None = None,
    locale: str | None = None,
    display: bool = False,
) -> str:
    """Actionable TUI copy for HTTP 403 ``org_mfa_*`` refusals (``/login radient``)."""
    from local_operator.providers.oauth.callback_server import (
        REAUTH_REASON_MFA_REAUTH_REQUIRED,
        org_mfa_reason_for_code,
    )

    reason = org_mfa_reason_for_code(code) or REAUTH_REASON_MFA_REAUTH_REQUIRED
    return (
        mfa_reauth_banner(reason, org_name, locale=locale, display=display)
        or "Two-step verification required — run /login radient"
    )
