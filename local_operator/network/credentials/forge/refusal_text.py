"""What a person reads when a forge operation is refused.

A refusal's own message is written where it happens, usually on the owner device, which does not
know the borrower's language. So the borrower says what the CODE means in its own language and
keeps the message after it as the detail: names, limits and the git command that helps.
"""

from __future__ import annotations

from local_operator.i18n.messages import Msg
from local_operator.i18n.text import tr_record
from local_operator.network.credentials.forge.errors import ForgeRefusal

_text = tr_record("cli.forge")


def refusal_line(refusal: ForgeRefusal) -> str:
    """``[code] sentence``, safe to print on a terminal."""
    detail = "".join(ch for ch in refusal.message if ch.isprintable())
    said = _text(Msg(f"cli.forge.refusal.{refusal.code}", {"detail": detail}))
    # In English the message already says it all, and more exactly.
    return f"[{refusal.code}] {detail if said.source_locale in (None, 'en') else said.text}"
