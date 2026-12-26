"""Radient-only availability predicate for ``places`` and ``guide://places``.

Kept dependency-light (no httpx, no broker import) so ``Session.deferred_tool_names``
can call it on every prompt without slowing startup. Signed out (no Radient
login and no ``RADIENT_API_KEY``) must return ``False`` quietly and never raise.
"""

from __future__ import annotations

import os
from pathlib import Path


def places_radient_available(config_dir: Path | str | None = None) -> bool:
    """True iff Radient credentials exist (``RADIENT_API_KEY`` env or login).

    Never contacts the network and never raises: a malformed config directory
    or unreadable credential file means "not available", matching ``createIf``.
    """
    try:
        if str(os.environ.get("RADIENT_API_KEY") or "").strip():
            return True
        from local_operator.web_search.radient import radient_login_present

        cd: Path | None
        if config_dir is None:
            from local_operator.paths import config_dir as default_config_dir

            cd = default_config_dir()
        else:
            cd = Path(config_dir)
        return bool(radient_login_present(cd))
    except Exception:  # noqa: BLE001 — availability predicate must never raise
        return False
