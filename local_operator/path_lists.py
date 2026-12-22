"""Settings that hold several paths in one string, such as extra skill folders."""

from __future__ import annotations

import os
import re
from pathlib import Path

from local_operator import procstate

#: One entry of a Windows list: a drive's own colon belongs to it, any other ends it.
_WINDOWS_ENTRY = re.compile(r"(?:(?:\\\\\?\\)?[A-Za-z]:(?=[\\/]))?[^;:]*")


def split_path_list(text: str) -> list[Path]:
    """The paths in ``text``, in order, with ``~`` expanded and empty entries dropped.

    Windows separates paths with ``;`` because ``C:\\`` has a colon of its own. The
    documented form was ``~/one:~/two`` for a long time and worked there, so a colon
    still separates unless it is a drive letter's.
    """
    parts = _WINDOWS_ENTRY.findall(text) if procstate.is_windows() else text.split(os.pathsep)
    return [Path(part).expanduser() for part in parts if part.strip()]
