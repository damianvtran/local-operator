"""Say so when an import fails because this process's own install is gone.

WHY THIS EXISTS (2026-12-21). An install directory was removed while live sessions
still ran from it. Most first-party imports in this codebase are function-local, so
each session kept working until it needed a module it had not loaded yet, and then
showed the raw failure: ``No module named 'local_operator.providers.recovery_probe'``
ended a turn, and the same shape refused a model switch. Every one of those is ONE
fact -- the install this process loaded is no longer on disk -- and the only place
that sees all of them is the import system, so that is where it is named. Call sites
need no ``try``/``except`` and no list of modules exists to go stale.

HOW. :func:`watch` appends a finder to ``sys.meta_path``. Python asks the last finder
only when every other one has failed, so a working import never reaches it. It raises
:class:`LoadedTreeGone`, whose text is already the sentence a person should read, and
remembers that it did (:attr:`TreeWatch.needed`) so the runtime can start moving even
when the caller swallowed the error.

A MODULE THAT IS REALLY MISSING STAYS LOUD. With the install present the finder
declines, and Python raises its ordinary ``ModuleNotFoundError`` with the real name:
a packaging mistake must never be reported as a move.

A TRANSIENT WINDOW IS NOT A MOVE. The finder has no install-settle of its own, so an
in-place upgrade (old tree removed before the new one is written) can fail a turn's
first-party import with :class:`LoadedTreeGone` inside that window. The drain's
sustained-missing settle means no successor is started for that turn: the failure is
terminal for THAT turn — try again in a moment — not a handover.

STDLIB ONLY, and loaded at module scope by the runtime: code that explains a missing
install cannot itself be waiting to be imported from it.
"""

from __future__ import annotations

import logging
import sys
from collections.abc import Callable, Sequence
from pathlib import Path

logger = logging.getLogger(__name__)

_PACKAGE = __name__.partition(".")[0] + "."


class LoadedTreeGone(ModuleNotFoundError):
    """A module could not be loaded because this process's install was removed.

    ``ModuleNotFoundError`` so that every existing guard around an optional import
    still holds. ``name`` is deliberately left unset: ``from package import module``
    swallows a ``ModuleNotFoundError`` that names the module it asked for and raises
    a bare "cannot import name" instead, which would put the raw text back.
    """

    def __init__(self, module: str, message: str, *, moving: bool) -> None:
        super().__init__(message)
        self.module = module
        #: Whether there is another install to move to. ``False`` means nothing will
        #: happen until a person installs one, so it is a failure and reads as one.
        self.moving = moving


class TreeWatch:
    """The finder, and what it has seen. One per process (:func:`watch`)."""

    def __init__(
        self, paths: Sequence[Path], *, can_move: Callable[[], bool], moving: str, missing: str
    ) -> None:
        self._paths = tuple(paths)
        self._can_move = can_move
        self._moving = moving
        self._missing = missing
        #: The first module that was needed and could not be loaded, or ``""``.
        #: Written from whichever thread imported; a plain attribute is enough
        #: because it only ever goes from empty to set.
        self.needed = ""

    def gone(self, fullname: str = "") -> bool:
        """Is the install this process loaded missing from disk?

        The sampled paths answer it once a removal has finished. A removal is not
        atomic, though, and a module can disappear before the sampled files do, so
        a failed FIRST-PARTY import also asks whether anything already loaded has
        lost its file. That is a stat per loaded module, paid only on a failure
        that a healthy install never produces.
        """
        try:
            if not all(path.exists() for path in self._paths):
                return True
            if not fullname.startswith(_PACKAGE):
                return False
            files = [
                getattr(module, "__file__", None)
                for name, module in list(sys.modules.items())
                if name.startswith(_PACKAGE)
            ]
            return any(file and not Path(file).exists() for file in files)
        except OSError:  # an unreadable path is not evidence of a removed one
            return False

    def find_spec(self, fullname: str, path: object = None, target: object = None) -> None:
        """Decline, unless the module is missing because the install is.

        Only SUBMODULES (``path`` is the parent's): a probe for an optional
        top-level package must keep answering "not installed". A dependency's
        submodule is covered as well as ours, since both leave with the install.
        """
        if path is None or not self.gone(fullname):
            return None
        logger.warning("import of %s failed: this process's install is gone from disk", fullname)
        self.needed = self.needed or fullname
        moving = self._can_move()
        raise LoadedTreeGone(fullname, self._moving if moving else self._missing, moving=moving)


def import_failed() -> bool:
    """Has any import in this process failed because its install was removed?"""
    return any(isinstance(finder, TreeWatch) and finder.needed for finder in sys.meta_path)


def watch(
    paths: Sequence[Path], *, can_move: Callable[[], bool], moving: str, missing: str
) -> TreeWatch:
    """Start naming imports that fail because ``paths`` are gone.

    The two sentences are finished text, and ``can_move`` (which picks between them)
    must not import anything new: both are used when nothing more can be loaded.
    """
    watcher = TreeWatch(paths, can_move=can_move, moving=moving, missing=missing)
    sys.meta_path.append(watcher)  # type: ignore[arg-type]  # a finder needs only find_spec
    return watcher
