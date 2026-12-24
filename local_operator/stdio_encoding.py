"""UTF-8 console streams for Windows so CLI output cannot die on encoding.

WHY THIS EXISTS. Windows Python binds ``sys.stdout`` and ``sys.stderr`` to the
console code page — cp1252 on the Western-locale machines issue #5781 came from
— and any character outside that table raises ``UnicodeEncodeError`` inside
``print``, taking the command down with it. That is how an arrow (U+2192) in a
session-end line killed an ``exec_worker`` run. POSIX terminals are UTF-8 in
practice, so the failure is invisible on the machines the code is developed on.

Reconfiguring in place (rather than replacing ``sys.stdout``) keeps the stream
object identity that wrappers and capture hold onto, and ``errors="replace"``
turns any character the target console still cannot render into ``?`` instead
of an exception. An explicit non-empty ``PYTHONIOENCODING`` is the user's (or a
test's) deliberate choice — e.g. a harness forcing cp1252 to exercise ASCII
fallbacks — so it is left untouched; only the interpreter's default console
encoding is widened. Best-effort by design: a stream with no ``reconfigure`` or
one that refuses (closed, or wrapped around something that cannot be rewrapped)
keeps the interpreter's default — failing to *improve* the encoding must never
be why a command fails to start.
"""

from __future__ import annotations

import os
import sys


def ensure_utf8_stdio() -> None:
    """Reconfigure ``sys.stdout``/``sys.stderr`` to UTF-8 on Windows, safely.

    A no-op on POSIX, where the streams already default to UTF-8, and whenever
    ``PYTHONIOENCODING`` is set to a non-empty value: that explicit override
    (from the user or a test) decides the encoding and must not be reversed.
    Safe to call from any console entry point and more than once; ``OSError``
    and ``ValueError`` from ``reconfigure`` (a closed or detached stream, or
    ``io.UnsupportedOperation``, which subclasses both) are ignored.
    """
    if os.name != "nt" or os.environ.get("PYTHONIOENCODING"):
        return
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if not callable(reconfigure):
            continue
        try:
            reconfigure(encoding="utf-8", errors="replace")
        except (OSError, ValueError):
            continue
