"""Tell a thread it is running an older lop build than the machine's install/store.

THE LIVE FAILURE (Dec 15-18). A pipx install updates ``site-packages`` IN PLACE,
so a per-thread runtime (``python -m local_operator.session.runtime.process``,
spawned from the install's ``sys.executable``) keeps running the code it booted
with while the stores it shares with newer processes move on. The newer build
wrote a Guard store at a schema generation the old code refuses
(``GuardConsentRefused`` / ``GuardStoreRefused``: "unknown schema generation"),
and the refusal escaped turn setup, so the operator's message got no reply and
no error row. Restarting the thread is the fix; this module is what says so.

Two readings, both cheap and runtime-side only (the update path itself --
``update.disk_build``, daemon moves -- is not touched here):

* :func:`check_install_skew` compares the version this process LOADED with the
  ``local_operator-*.dist-info`` now on disk under ``sys.prefix``, read fresh
  (``importlib.invalidate_caches`` plus a direct glob, never the cached
  ``importlib.metadata`` answer). Reported once per process.
* :func:`store_skew_text` maps a store refusal to the same restart advice.

Stdlib plus :mod:`local_operator.buildwatch` (stdlib only) at module scope.
"""

from __future__ import annotations

import glob
import importlib
import logging
import os
import re
import sys

from local_operator.buildwatch import update_pair_text

logger = logging.getLogger(__name__)

#: Whether this process already reported an install skew (once per runtime).
_REPORTED = False

_DIST_INFO_RE = re.compile(r"^local_operator-([^-]+)\.dist-info$")


def loaded_version() -> str:
    """The version of the code this process imported, ``""`` if unreadable.

    ``config._package_version`` is read once per process, at the first manager
    construction -- before any turn runs -- so it names the boot build, not
    whatever has since been written over it.
    """
    try:
        from local_operator.config import _package_version

        return str(_package_version() or "")
    except Exception:  # noqa: BLE001 — an unreadable version classifies nothing
        logger.debug("loaded version unreadable", exc_info=True)
        return ""


def installed_versions(prefix: str | None = None) -> list[str]:
    """Versions of every ``local_operator`` dist-info under ``prefix`` right now."""
    root = prefix or os.environ.get("LOP_BUILD_PREFIX") or sys.prefix
    importlib.invalidate_caches()
    found: list[str] = []
    pattern = os.path.join(glob.escape(root), "lib", "python*", "site-packages", "*.dist-info")
    for path in glob.glob(pattern):
        match = _DIST_INFO_RE.match(os.path.basename(path))
        if match:
            found.append(match.group(1))
    return sorted(found)


def _key(version: str) -> tuple[int, ...]:
    return tuple(int(part) for part in re.findall(r"\d+", version)[:4])


def skew_text(loaded: str, installed: str) -> str:
    """The incident line for a runtime whose build differs from the install."""
    older = bool(loaded and installed) and _key(loaded) < _key(installed)
    pair = update_pair_text(loaded, installed)
    which = "an older" if older else "a different"
    return (
        f"[session incident] this thread is running {which} lop build ({loaded}) than "
        f"this machine's install/store ({installed}){f' [{pair}]' if pair else ''}; "
        "restart the thread to pick up the installed build."
    )


def check_install_skew(prefix: str | None = None) -> str | None:
    """The skew incident text the FIRST time it is seen in this process, else ``None``."""
    global _REPORTED
    if _REPORTED:
        return None
    loaded = loaded_version()
    if not loaded:
        return None
    try:
        installed = installed_versions(prefix)
    except Exception:  # noqa: BLE001 — an unreadable install proves nothing
        logger.debug("installed version unreadable", exc_info=True)
        return None
    if not installed or loaded in installed:
        return None
    _REPORTED = True
    return skew_text(loaded, installed[-1])


def is_store_skew(exc: BaseException) -> bool:
    """Whether ``exc`` is a shared store refusing this build's schema generation."""
    name = type(exc).__name__
    if name in ("GuardConsentRefused", "GuardStoreRefused"):
        return True
    return "unknown schema generation" in str(exc)


def store_skew_text(exc: BaseException) -> str:
    """The incident line for a store refusal: same restart advice, store named."""
    loaded = loaded_version() or "unknown"
    return (
        f"[session incident] this thread is running an older lop build ({loaded}) than "
        f"this machine's install/store (a store refused it: {exc}); restart the thread "
        "to pick up the installed build."
    )


def _reset_for_tests() -> None:
    global _REPORTED
    _REPORTED = False


__all__ = [
    "check_install_skew",
    "installed_versions",
    "is_store_skew",
    "loaded_version",
    "skew_text",
    "store_skew_text",
]
