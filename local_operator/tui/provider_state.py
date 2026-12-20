"""Provider codes cross snapshots intact; only presentation resolves their labels.

This boundary is deliberately TUI-only: backend DTOs and HTTP state codes remain
machine-readable. Retaining codes avoids credential-store reads on locale repaint
and prevents translated text from becoming an authentication predicate.
"""

from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType

from local_operator.i18n.keys import tui_provider_state as _state
from local_operator.i18n.text import tr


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


def provider_state_label(state_code: str) -> str:
    """Resolve at paint time; unknown codes fail loudly rather than hiding drift."""
    return _resolve(_STATE_MESSAGES[state_code])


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
    Applies Urdu bidi isolation for ``/login radient`` when ``display=True``.
    """
    from local_operator.i18n.display import TechnicalSpan, isolated_status_text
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
    if not display or record.source_locale != "ur":
        return record.text
    command = "/login radient"
    start = record.text.find(command)
    if start < 0:
        return record.text
    return isolated_status_text(record, [TechnicalSpan(start, start + len(command), command)])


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
