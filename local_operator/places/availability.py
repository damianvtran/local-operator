"""Radient-only availability predicate for ``places`` and ``guide://places``.

Kept dependency-light (no httpx, no broker import, no AuthStore construction)
so ``Session.deferred_tool_names`` can call it on every prompt without slowing
startup. Signed out (no Radient login and no ``RADIENT_API_KEY``) must return
``False`` quietly and never raise.
"""

from __future__ import annotations

import os
from pathlib import Path


def places_radient_available(config_dir: Path | str | None = None) -> bool:
    """True iff Radient credentials exist (``RADIENT_API_KEY`` env or login).

    Never contacts the network, constructs ``AuthStore`` via ``build_auth_store``,
    opens a writable store (DDL), or decrypts credential rows. This predicate runs
    on every prompt's deferred-tool pass and twice per ``create_session`` (tool
    builder and ``guide://places`` predicate); ``radient_login_present`` built a
    mesh-aware writable store and decrypted rows on each call, which also broke
    ``create_session``'s exact ``build_auth_store`` root-binding count pin.

    Canonical hub branch probes ``cd / "auth.db"`` read-only for an enabled
    ``radient`` row using ``AuthStore._connect_read_only``'s sidecar rule and
    ``list_credentials``'s ``disabled_cause IS NULL`` filter. Never creates
    ``auth.db`` or ``-wal``/``-shm`` files. Never raises: an unreadable store or
    missing table means "not available", matching ``createIf``.
    """
    try:
        if str(os.environ.get("RADIENT_API_KEY") or "").strip():
            return True
        cd: Path | None
        if config_dir is None:
            from local_operator.paths import config_dir as default_config_dir

            cd = default_config_dir()
        else:
            cd = Path(config_dir)

        from local_operator.providers.radient_credentials import (
            canonical_radient_destination,
        )
        from local_operator.web_search.radient import _radient_base_url

        base = _radient_base_url(cd)
        if not canonical_radient_destination(base):
            from local_operator.providers.registry import provider_secret_value

            return bool(provider_secret_value("RADIENT_API_KEY", base=cd))

        db = cd / "auth.db"
        if not db.is_file():
            # Signed out / never logged in: touch zero SQLite state, create zero files.
            return False

        import sqlite3

        from local_operator.providers.registry import credential_provider_id

        # auth_store.py sidecar rule (``_wal_sidecars_present`` / ``_connect_read_only``):
        # plain ``mode=ro`` only when BOTH sidecars already exist (reads live WAL
        # without creating files); otherwise ``immutable=1`` never creates -wal/-shm.
        both_sidecars = all(
            db.with_suffix(db.suffix + suffix).is_file() for suffix in ("-wal", "-shm")
        )
        suffix = "?mode=ro" if both_sidecars else "?mode=ro&immutable=1"
        conn = sqlite3.connect(db.resolve().as_uri() + suffix, uri=True, timeout=1.0)
        try:
            row = conn.execute(
                "SELECT 1 FROM auth_credentials "
                "WHERE provider = ? AND disabled_cause IS NULL LIMIT 1",
                (credential_provider_id("radient"),),
            ).fetchone()
            return row is not None
        finally:
            conn.close()
    except Exception:  # noqa: BLE001 — availability predicate must never raise
        return False
