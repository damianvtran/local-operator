"""Style session mentions and neutralize Bridge links in flattened TUI prose.

WHY THIS EXISTS
===============

Rich's ``Markdown`` turns every ``[Label](url)`` into a span carrying
``Style(color=signal, underline=True, link=url)``. Left untouched, a
``session://<id>`` link would:

1. emit a raw OSC-8 ``session://...`` hyperlink to the terminal emulator (which
   the desktop/browser does not own), and
2. make :meth:`TranscriptBlock.link_at` forward clicks to
   :meth:`OperatorApp._open_link`, producing an HTTP-only refusal warning.

Instead, :func:`style_session_mentions` rewrites matching spans in place on the
flattened :class:`rich.text.Text`:

* **Valid mentions** (:func:`~local_operator.session.mentions.parse_session_href`)
  drop ``link`` completely (zero OSC-8 leak), paint in the ``session.mention`` /
  ``session.mention_ground`` semantic tokens (``signal`` bold on ``surface``, no
  underline — contrast-safe across all 54 themes, including under By-response
  ``muted_rows`` narration, and never spending the closed ``accent`` budget),
  and optionally attach a Textual ``@click`` action in style ``meta``.
* **All ``bridge:`` links** (no terminal route) and malformed ``session:`` links drop
  ``link`` and ``underline`` and reset ink to ``markdown.paragraph`` so they
  degrade cleanly to plain text with zero OSC-8 leak.
* **Code fences and inline code** carry no Rich ``link`` span at all, so they
  stay completely untouched by construction.
* **Copy/selection** stays exact because ``text.plain`` is never modified.
"""

from __future__ import annotations

import re
from collections.abc import Callable

from rich.style import Style
from rich.text import Span, Text

from local_operator.session.mentions import is_session_scheme, parse_session_href
from local_operator.tui import bindings

__all__ = ["style_session_mentions"]


# Match the scheme, not just well-formed destinations: even an invalid Bridge
# link must not reach the terminal's external handler. Only sessions can open.
_BRIDGE_SCHEME = re.compile(r"^\s*bridge:", re.IGNORECASE | re.ASCII)


def _is_internal_link(href: str) -> bool:
    return is_session_scheme(href) or _BRIDGE_SCHEME.match(href) is not None


def _non_link_meta(style: Style) -> dict[str, object]:
    """Copy existing style meta entries without inheriting any Rich link."""
    if not style._meta:
        return {}
    return dict(style.meta)


def style_session_mentions(
    text: Text,
    *,
    action: Callable[[str], str | None] | None = None,
    highlight: bool = True,
) -> None:
    """Rewrite ``session:`` and ``bridge:`` spans in place, stripping OSC-8 links.

    Replaces matching :class:`~rich.text.Span` entries in ``text._spans`` rather
    than appending via ``text.stylize``: Rich's ``Style.__add__`` treats
    ``link=None`` as unset/inherit, so an appended span cannot remove an
    underlying ``link='session://...'`` from a flattened Markdown run.

    When ``highlight=False`` (untrusted surfaces such as external bridge
    bodies), every ``session:`` link — valid or malformed — is stripped to
    plain paragraph text with no highlight and no click action.
    """
    spans = text._spans
    if not spans:
        return

    # Fast path: most assistant messages carry no internal link at all.
    has_internal_link = any(
        isinstance(span.style, Style)
        and span.style.link is not None
        and _is_internal_link(span.style.link)
        for span in spans
    )
    if not has_internal_link:
        return

    mention_style = bindings.style("session.mention") if highlight else None
    mention_bg = bindings.ground_hex("session.mention_ground") if highlight else None
    plain_color = bindings.style("markdown.paragraph").color

    for index, span in enumerate(spans):
        style = span.style
        if not isinstance(style, Style) or not style.link:
            continue
        link = style.link
        if not _is_internal_link(link):
            continue

        session_id = parse_session_href(link) if highlight else None
        meta = _non_link_meta(style)

        if session_id is not None and mention_style is not None:
            target = action(session_id) if action is not None else None
            if target is not None:
                meta["@click"] = target
            replacement = Style(
                color=mention_style.color,
                bgcolor=mention_bg,
                bold=True,
                italic=style.italic,
                strike=style.strike,
                underline=False,
                meta=meta or None,
            )
        else:
            # Bridge, malformed session or untrusted surface (`highlight=False`):
            # degrade to plain prose ink with zero link and zero underline.
            replacement = Style(
                color=plain_color,
                bgcolor=style.bgcolor,
                bold=style.bold,
                italic=style.italic,
                strike=style.strike,
                underline=False,
                meta=meta or None,
            )

        spans[index] = Span(span.start, span.end, replacement)
