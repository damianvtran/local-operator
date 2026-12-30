"""Public feature negotiation: no credentials, and one resolved locale tag.

The map is safe to serve to any local client because it carries no credentials
and no configuration values — with exactly one deliberate exception: the
RESOLVED ``language`` tag (a shipped-locale string, not a raw config value;
RFC §2.5). Authenticated desktop callers additionally receive the current
owner's fresh, cached hub conversation capabilities and an opaque Team setup
completion edge when available. This is observed support,
not a build fact; public callers receive only the ordinary runtime map.
"""

from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException, Request

from local_operator.i18n.resolve import locale_direction, resolve_language
from local_operator.server.desktop import desktop_posture
from local_operator.server.features import feature_flags
from local_operator.server.models.schemas import CRUDResponse
from local_operator.server.utils.executors import run_interactive

router = APIRouter(tags=["Capabilities"])


def _collect_capabilities(
    authorized_config_dir: Path | None, desktop_store: Any = None
) -> dict[str, Any]:
    """Assemble capability flags and resolved locale off the event loop.

    ``resolve_language()`` reads ``config.yml`` and
    ``cached_conversation_features()`` reads the local status cache; running
    them on the interactive worker pool prevents disk I/O from stalling the
    event loop while keeping every probe per-request so live edits take effect
    immediately.
    """
    # Resolve once: a live config edit between two reads must not pair one
    # locale's copy with another's direction. Held preferences remain en/ltr.
    language = resolve_language()
    features = feature_flags()
    revision = None
    if authorized_config_dir is not None:
        from local_operator.team_bridge.client import (
            BridgeRefusal,
            BridgeSignInRequired,
            get_status_discipline,
        )

        try:
            features.update(
                get_status_discipline(authorized_config_dir).cached_conversation_features()
            )
        except (BridgeRefusal, BridgeSignInRequired):
            pass  # Unknown/signed-out is absence, never invented support.
        # Existing desktop poll, no upstream call. This wakes a renderer whose
        # profile read won the race with setup, even on a Team without Guard.
        # It is neither a feature flag nor authority to share anything.
        if desktop_store is not None:
            from local_operator.hub_org.enrol import team_setup_revision
            from local_operator.hub_org.team_catalogue import desktop_login

            # A new read-only store chooses database order, which can differ
            # from the row selected by /me on a multi-account desktop.
            with desktop_login(desktop_store, refresh=False):
                revision = team_setup_revision(authorized_config_dir)
    return {
        "desktop_contract": 1,
        **({"team_setup_revision": revision} if revision else {}),
        # The signal the UI needs to choose its path WITHOUT guessing, and
        # it has to answer the claim handshake too: false while the plane
        # is closed (including a daemon nobody has claimed yet, where the
        # UI's job is to claim it), true once the app's env capability or
        # an accepted claim governs it. Reading the env variable here
        # directly was how a claimed daemon reported "no desktop" while
        # its routes had already opened — see `server/desktop.py`.
        "desktop_available": desktop_posture().enabled,
        "desktop_auth": "bearer",
        # Runtime subsystem versions plus the guarded, observed hub flag
        # above; no renderer-completion or aggregate "full parity" claim.
        "features": features,
        # The language this backend RESOLVES to (RFC §2.5): config
        # `language` -> LOP_LANG -> OS -> en, normalised and filtered to
        # shipped locales. Resolved per call so a config edit reaches the
        # client's next read without a restart; "en" until a translation
        # wave passes audit and widens the shipped set (§6).
        "language": language,
        # Additive negotiation metadata; older clients keep reading the
        # existing language field. This is text direction, not a claim that
        # every client implements RTL layout or that Urdu is eligible.
        "language_direction": locale_direction(language),
    }


@router.get("/v1/capabilities", response_model=CRUDResponse)
async def capabilities(request: Request):
    # The map itself lives in `local_operator.server.features.feature_flags` --
    # off this route because the mobile daemon imports it too, and the deferred
    # `references` import (with the startup-cost reasoning the guard in
    # `tests/unit/test_import_graph.py` enforces) moved there with it. The route
    # stays the HTTP face of the same function.
    # Bare Starlette ``Request`` instances constructed directly in unit tests
    # may omit ``scope["app"]``; look it up defensively so ``run_interactive``
    # falls back cleanly to ``asyncio.to_thread``.
    app = request.scope.get("app")
    authorized_config_dir: Path | None = None
    desktop_store = None
    if request.headers.get("authorization"):
        # The public build negotiation stays public. Account-scoped hub facts
        # are added only for an authorized desktop caller, using the existing
        # status cache: polling capabilities must never enroll or publish.
        from local_operator.server.desktop import require_desktop

        try:
            await require_desktop(request)
        except HTTPException:
            pass  # Public negotiation still works; no account facts are added.
        else:
            app_state = getattr(app, "state", None)
            config_manager = getattr(app_state, "config_manager", None)
            if config_manager is not None:
                authorized_config_dir = config_manager.config_dir
                desktop_store = getattr(getattr(app_state, "desktop_auth", None), "store", None)
    result = await run_interactive(app, _collect_capabilities, authorized_config_dir, desktop_store)
    return CRUDResponse(
        status=200,
        message="Backend capabilities retrieved.",
        result=result,
    )
