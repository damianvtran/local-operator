"""Render credential deletion consent before it reaches any client.

The approval wire carries finished text, not a message identity. The CLI
prompt and approval detail therefore share one deferred namespace without
making every connecting client load copy it will never resolve itself.
"""

from __future__ import annotations

from local_operator.i18n.keys import wire_credential_delete as k
from local_operator.i18n.text import tr

_t = tr("wire.credential_delete")


def delete_detail(name: str, *, stored: bool) -> str:
    """Describe the one selected copy using the caller's literal display name."""
    if stored:
        return _t(k.card_stored(name=name))
    return _t(k.card_session(name=name))


def delete_confirmation() -> str:
    """The terminal question after the complete detail has been printed."""
    return _t(k.card_confirm())
