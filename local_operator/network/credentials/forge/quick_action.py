"""Finds text that GitLab would run as a command instead of storing as words.

A line reading ``/merge``, ``/approve`` or ``/submit_review approve`` in a comment or a
description IS that action on GitLab, through the API as much as in the UI. The owner
device lends a bot to write comments, never to merge, so such text is refused before
anything is sent.

GitLab's parser (``lib/gitlab/quick_actions/extractor.rb``, read 2026-12-23) DELETES
every ``\\r`` and then matches ``^/name``, a space and arguments or the end of the line.
So ``/mer\\rge`` reaches it as ``/merge``, and only a slash in the first column counts: an
indented line, a quote (``> /merge``) and a list item are words there and pass here.

It also skips code fences, HTML blocks and comments. That takes its Markdown parser to
decide, and an unclosed fence is where two parsers disagree, so those lines are refused.

The rule is the SHAPE of the line, not a list of command names: GitLab adds commands, and
a list would be wrong from that day. Text is refused, never rewritten: an agent whose
words were silently changed cannot tell.
"""

from __future__ import annotations

import re
import unicodedata

_COMMAND_LINE = re.compile(r"^/[^\s/]+(?=\s|\Z)[^\n]*", re.MULTILINE)


def find_quick_action(text: str) -> str | None:
    """The first line of ``text`` that could run as a command, or ``None``."""
    # Both readings of a CR: the one GitLab has today, and the one a client expects.
    for form in (text.replace("\r", ""), text.replace("\r\n", "\n").replace("\r", "\n")):
        # Stripped, in case something on the way trims the text and so moves an indented
        # first line to the first column. Later lines keep their place either way.
        found = _COMMAND_LINE.search(form.lstrip())
        if found is not None:
            return found[0].strip()
    return None


def has_control_character(text: str) -> bool:
    """Whether ``text`` holds a control character other than tab, LF and CR.

    No comment needs one, and what each system on the way does with it is a guess.
    """
    return any(unicodedata.category(ch) == "Cc" and ch not in "\t\n\r" for ch in text)
