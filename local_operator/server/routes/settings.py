"""Desktop settings are a projection of settings_io, never a second schema.

Only registered keys cross this boundary. Arbitrary config mappings (variables,
credentials, provider headers) are deliberately not serialized. Writes use the
same merge/reset facade as the CLI and TUI so literal dotted keys and concurrent
edits retain their established semantics.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Mapping
from typing import Any
from urllib.parse import urlsplit

from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel, ConfigDict

from local_operator import keymap as _keymap
from local_operator import settings_io
from local_operator.config import ConfigManager
from local_operator.i18n.boot import follow_language
from local_operator.i18n.keys import wire_errors_settings as _we
from local_operator.i18n.keys import wire_settings_account_policy as _ap
from local_operator.i18n.resolve import resolve_language
from local_operator.server.dependencies import get_config_manager
from local_operator.server.desktop import require_desktop
from local_operator.server.models.schemas import CRUDResponse
from local_operator.server.utils.executors import run_interactive

# Cheap and stdlib-only on purpose: the two registry drainers (this route and
# the TUI page) must be able to ask "may the agent-messages section render
# here, right now" without importing the client stack or fetching anything
# (RFC §5.6 makes the section's visibility dynamic; §5.4 says the static
# registry is not the gate). See `team_bridge.availability`.
from local_operator.team_bridge import availability as bridge_availability

router = APIRouter(tags=["Settings"], dependencies=[Depends(require_desktop)])
# The underlying manager writes a whole YAML snapshot. Serialize this server's
# read/merge/write operations, not just the final rename, to preserve siblings.
_write_lock = asyncio.Lock()
logger = logging.getLogger(__name__)
# This budget includes waiting for an already-running status read. Saving a local
# setting must not be hostage to an unreachable bridge (whose HTTP timeout is
# intentionally longer). Cancellation leaves ordinary fresh-boundary retry intact.
_IDENTITY_RECONCILE_TIMEOUT_S = 5.0
_IDENTITY_KEYS = frozenset({"team_bridge.session", "aida.name"})


def _bridge_identity(manager: ConfigManager, key: str) -> tuple[str, str | None] | None:
    """The effective bridge identity, not raw input or arbitrary session titles.

    Poll the directory-scoped watcher's last-good snapshot, rather than trusting
    a long-lived route manager's pre-write cache. This is local IO only; shared
    settings_io and watchers deliberately gain no network side effects.
    """

    if key not in _IDENTITY_KEYS:
        return None
    from local_operator.config_watch import process_watcher
    from local_operator.team_bridge.cos_name import cos_display_name
    from local_operator.team_bridge.settings import TeamBridgeSettings

    watcher = process_watcher(manager.config_dir)
    watcher.poll_now()
    return (
        TeamBridgeSettings.from_values(watcher.values).session,
        cos_display_name(manager.config_dir),
    )


async def _reconcile_bridge_identity(manager: ConfigManager) -> None:
    """Best-effort UI-only mutation boundary AFTER persistence and outside its lock.

    The response acknowledges the local edit, never a remote identity echo. A
    refusal/timeout must not misreport a successful settings write as failed.
    Log safe categories only: HTTP exception prose can contain private values.
    """

    from local_operator.team_bridge.client import get_status_discipline

    try:
        check = await asyncio.wait_for(
            get_status_discipline(manager.config_dir).reconcile_identity_mutation(),
            timeout=_IDENTITY_RECONCILE_TIMEOUT_S,
        )
        if check.error is not None:
            logger.warning("team_bridge: identity reconciliation deferred (status unavailable)")
    except Exception as exc:  # noqa: BLE001 - the local setting has already been saved
        logger.warning("team_bridge: identity reconciliation deferred (%s)", type(exc).__name__)


class SettingEdit(BaseModel):
    model_config = ConfigDict(extra="forbid")
    value: Any
    base: dict[str, list[str]] | None = None
    #: The operator's explicit yes to FIRST turning Keenable on, as the opaque
    #: `confirmation` token the 409 carried. Absent means a change that would
    #: activate it is refused with that 409 (full disclosure plus token) and
    #: nothing is saved. The token is bound to this operation, the normalized
    #: value and the provider/exclusion state it was issued for; the server
    #: checks it inside the config write lock, and a token that no longer matches
    #: gets a fresh 409 (`stale: true`) instead of a save. A client sends it only
    #: after the operator confirms, and only the token from the 409 it showed.
    #: Additive and optional: an older client never sends it and is simply asked
    #: to confirm.
    keenable_confirmation: str | None = None


class SettingReset(BaseModel):
    """Optional body of ``POST /v1/settings/{key}/reset`` (see ``SettingEdit``)."""

    model_config = ConfigDict(extra="forbid")
    keenable_confirmation: str | None = None


class SettingView(BaseModel):
    key: str
    section: str
    label: str
    kind: str
    help: str
    value: Any
    default: Any
    is_default: bool
    minimum: float | None
    maximum: float | None
    members: list[str]
    choices: list[dict[str, Any]]
    empty_unsets: bool
    redacted: bool = False
    # The three fields the registry AUTHORS and only this projection can serve.
    #
    # Why they belong on the wire rather than in the renderer: a warning is a
    # consequence the registry wrote for a specific key ("disables sticky
    # routing - prompt cache goes cold"), and a gate is the key whose value
    # decides whether another key may be edited at all. A desktop renderer can
    # neither invent nor infer either one - `kind` says how a value is edited and
    # `is_default` is a value comparison - so without these fields the surface
    # can only render a gated child as enabled and saveable, which is how it
    # shipped.
    #
    # ADDITIVE AND OPTIONAL. A client that ignores them sees the response it saw
    # before this field existed - byte-identical for a key that carries none of
    # the three, and for every other key the change is the addition of these
    # three keys and nothing else. That matters because the desktop app and this
    # server release independently: an older app must keep working against this
    # server and a newer app must keep working against an older one. The app
    # reads all three only when present (`BackendSetting` in the desktop
    # contract), so a server that predates them degrades to the previous
    # behaviour rather than failing. Nothing is withheld and no existing field
    # changes meaning, which is why the capability stays `features.settings: 1`
    # rather than moving behind a new bit.
    warning: str = ""
    placeholder: str = ""
    gated_by: str | None = None
    #: A live sentence about this row's CURRENT server-side posture, and
    #: whether the row can change effective behaviour. Agent messages in
    #: §5.6 F (plan lapse / confirmed kill): the local preference rows stay
    #: visible for honesty, but the note is the contract's own sentence — the
    #: neutral "Agent messages are turned off" in v1 (review round 2, R9) —
    #: and the UI presents the controls view-only rather than implying an edit
    #: resumes the flow (H1 review round 1, Q3/D3). Additive and optional,
    #: like the three fields above: a client that ignores them sees the
    #: response it saw before, and every other row carries the defaults.
    state_note: str = ""
    read_only: bool = False
    #: The value grammar of a HOTKEY row (``"app"`` / ``"desktop"``), DERIVED
    #: in ``settings_io``'s registry from ``keymap.KEY_ACTIONS`` — never
    #: authored twice, so the wire cannot disagree with what the writers
    #: enforce. Additive on the same terms as the three fields above: a client
    #: that ignores it sees the previous response, and an app that predates it
    #: keeps rendering hotkeys by the rules it already shipped.
    hotkey_scope: str = ""
    #: Whether this HOTKEY row may be CLEARED. DERIVED in ``settings_io``'s
    #: registry from ``keymap.KEY_ACTIONS`` (like ``hotkey_scope``), so the
    #: wire cannot disagree with what the writers enforce. When true the
    #: client offers a Clear affordance and stores the exact string `"none"`
    #: via PATCH; reset deletes the key and restores the default. Additive in
    #: the same sense: an older app ignores it, an older server omits it.
    clearable: bool = False
    #: What an INT/FLOAT row counts ("hours"), so a UI can render a bounded
    #: control from ``minimum``/``maximum``/``unit`` without parsing the help.
    #: The stored value is always in this unit. Additive on the same terms as
    #: the fields above: an older app ignores it, an older server omits it.
    unit: str = ""
    #: The row's own extra search words (``tui.theme`` also answers to
    #: "color", the keymap rows to "keyboard"). MATCHED in the client, never
    #: rendered: search lives in the app, but the vocabulary has to stay in the
    #: same declaration as the row or a new setting ships unsearchable.
    #: Additive on the same terms as the fields above - an older app ignores
    #: it, an older server omits it, and the default is empty.
    synonyms: list[str] = []


class SettingsView(BaseModel):
    sections: list[dict[str, str]]
    settings: list[SettingView]


def _private_endpoint(value: Any) -> bool:
    if not isinstance(value, str) or not value.startswith(("http://", "https://")):
        return False
    try:
        url = urlsplit(value)
        # Settings is not a secret editor. Userinfo, query parameters and
        # fragments may carry inline credentials under arbitrary vendor names.
        return bool(url.username or url.password or url.query or url.fragment)
    except ValueError:
        return True


def _live_keymap(manager: ConfigManager) -> dict[str, str]:
    """The LIVE app-scope keymap, resolved from config ONCE per request (R9).

    `_live_help` used to re-read the config for EVERY row — 200-odd rows, each
    one a config snapshot — to substitute a chord that only the `display.dock`
    line names. One snapshot per response is both cheaper and the honest shape:
    every row describes the same keymap.
    """
    values = manager.get_config().values
    return {
        action.id: _keymap.effective_key(action, values)
        for action in _keymap.KEY_ACTIONS
        if action.scope == "app"
    }


def _view(
    manager: ConfigManager,
    setting: settings_io.Setting,
    live: Mapping[str, str] | None = None,
) -> SettingView:
    value = (
        settings_io.read_chains(manager)
        if setting.kind is settings_io.Kind.CASCADE
        else settings_io.read_setting(manager, setting)
    )
    state_note = ""
    read_only = False
    if setting.section == bridge_availability.BRIDGE_SECTION:
        # The posture comes from the process-local record the status
        # discipline writes (never a fetch here): §5.6 F renders its note and
        # asks the UI to present the controls view-only (Q3/D3).
        observed = bridge_availability.observed(manager.config_dir)
        if observed is not None and observed.get("read_only"):
            read_only = True
            note = observed.get("note")
            if isinstance(note, str):
                state_note = note
    return SettingView(
        key=setting.key,
        section=setting.section,
        label=setting.label,
        kind=setting.kind.value,
        help=_live_help(setting, live),
        value=None if _private_endpoint(value) else value,
        default=settings_io.setting_default(manager, setting),
        redacted=_private_endpoint(value),
        is_default=settings_io.is_default(manager, setting),
        minimum=setting.minimum,
        maximum=setting.maximum,
        members=list(setting.members),
        choices=[
            {"value": c.value, "label": c.label, "description": c.description}
            for c in setting.resolved_choices
        ],
        empty_unsets=setting.empty_unsets,
        warning=setting.warning,
        placeholder=setting.placeholder,
        gated_by=setting.gated_by,
        hotkey_scope=setting.hotkey_scope,
        clearable=setting.clearable,
        unit=setting.unit,
        synonyms=list(setting.synonyms),
        state_note=state_note,
        read_only=read_only,
    )


def _follow_language_write(manager: ConfigManager, key: str) -> None:
    """Move this server's active locale after a ``language`` write, before rendering.

    The server activates its locale once at boot and nothing else moved it, so
    the registry copy (``settings_io`` label/help/choices, frozen at the boot
    locale) and every ``tr(...)`` wire resolver kept painting the boot language
    after the user changed it. Called INSIDE the write lock and BEFORE ``_view``
    so the PATCH's own response already carries the new language. The value is
    the one the write just stored, not the process watcher's snapshot (see
    ``i18n.boot.follow_language``). Writes from another process reach the same
    mover through the desktop feed's config doorbell.
    """
    if key == "language":
        follow_language(manager.get_config().values.get("language", "auto"))


def _setting(key: str) -> settings_io.Setting:
    setting = settings_io.resolve_key(key)
    if setting is None:
        # Refusals carry the RFC §2.6 envelope ({code, params, text}) so clients
        # can react to `code` and older readers still get the sentence in
        # `text`. The contract is `detail: str | {code, params, text}` while
        # routes migrate in slices (docs/design/i18n.md §2.6).
        raise HTTPException(404, _we.not_registered().envelope())
    return setting


def _live_help(setting: settings_io.Setting, live: Mapping[str, str] | None) -> str:
    """``setting.help``, with any shipped app chord replaced by its live remap.

    The dock's help line names the subagent-panel chord, and a row that kept
    saying ``ctrl+g`` after a remap would send a desktop user after a key the
    terminal no longer answers to. Same token-substitution rule the TUI paints
    with (``keymap.substitute_keys``) — the copy is translated and audited, so
    the chord is rewritten, not templated. A no-op while every row is default,
    and `live` is resolved once by the caller.
    """
    if live is None:
        return setting.help
    return _keymap.substitute_keys(setting.help, live)


@router.get("/v1/settings", response_model=CRUDResponse[SettingsView])
async def list_settings(request: Request, manager: ConfigManager = Depends(get_config_manager)):
    def _load_settings() -> SettingsView:
        settings_io._require_readable_config(manager)
        manager.reload()
        root = manager.config_dir
        live = _live_keymap(manager)
        return SettingsView(
            sections=[
                {
                    "name": section.name,
                    "title": section.title,
                    "scope": section.scope.value,
                    "description": section.description,
                }
                for section in settings_io.SECTIONS
                # §5.6: a dynamically-gated section (agent messages) is
                # ABSENT — both its header and every row belonging to it —
                # until this daemon has observed an eligible state. The
                # record is written by the status discipline's boundary
                # reads (`team_bridge.availability`); a daemon that never
                # read shows nothing, which is the fail-closed direction.
                if bridge_availability.section_visible(section.name, root)
            ],
            settings=[
                _view(manager, setting, live)
                for setting in settings_io.SETTINGS
                if bridge_availability.section_visible(setting.section, root)
            ],
        )

    async with _write_lock:
        try:
            view = await run_interactive(request.app, _load_settings)
        except settings_io.ConfigUnreadableError:
            raise HTTPException(409, _we.config_unreadable().envelope())
        return CRUDResponse(
            status=200,
            message="Settings retrieved.",
            result=view,
        )


def _write_cascade(manager: ConfigManager, edit: SettingEdit) -> None:
    # Base is mandatory for a GUI edit: an unchanged chain from a stale screen
    # must never overwrite a newer chain written in a terminal session.
    if edit.base is None or not isinstance(edit.value, dict):
        raise ValueError("Provide the edited chains and their original snapshot.")
    for key, hops in edit.value.items():
        if not isinstance(key, str) or not key.strip() or len(key) > 512:
            raise ValueError("Each chain needs a non-empty name of at most 512 characters.")
        if not isinstance(hops, list) or len(hops) > 100:
            raise ValueError("Each chain must be a list of at most 100 models.")
        for hop in hops:
            if not isinstance(hop, str) or len(hop) > 1024:
                raise ValueError("Each model must be a selector of at most 1024 characters.")
            # Existing display labels can carry effort. Only new text must
            # clear the same validator the TUI uses; otherwise a harmless edit
            # to a different chain would make preserved effort uneditable.
            if hop not in edit.base.get(key, []):
                problem = settings_io.validate_hop(hop)
                if problem:
                    raise ValueError(problem)
    settings_io.write_chains(manager, edit.value, base=edit.base)


def _keenable_confirmation_required(
    manager: ConfigManager, error: settings_io.KeenableActivationUnconfirmed
) -> HTTPException:
    """The 409 that carries the FULL disclosure before anything is saved.

    ``text`` is the whole localized notice; ``code`` is the stable token a client
    switches on (never the prose); ``confirmation`` is the token for exactly this
    operation, value and state, and ``stale`` is true when the client sent one
    that no longer matches. ``dialog`` is the confirm card's own localized copy
    (title, the two button labels and the line to show after a cancel), so a
    Desktop client renders the same words the TUI card does without a second
    copy of them. The client shows the text, and only an explicit yes retries
    with ``keenable_confirmation`` set to that token.
    """
    from local_operator.i18n.keys import web_search as _ws_copy
    from local_operator.web_search.providers import keenable_selection_message

    locale = resolve_language(manager.get_config().values.get("language", "auto"))
    body = keenable_selection_message().envelope(code=error.code, locale=locale)
    body["confirmation"] = error.token
    body["stale"] = error.stale
    body["dialog"] = {
        "title": _ws_copy.keenable_confirm_title().envelope(locale=locale)["text"],
        "confirm_label": _ws_copy.keenable_confirm_button().envelope(locale=locale)["text"],
        "cancel_label": _ws_copy.keenable_cancel_button().envelope(locale=locale)["text"],
        "cancelled": _ws_copy.keenable_change_cancelled().envelope(locale=locale)["text"],
    }
    return HTTPException(409, body)


@router.patch("/v1/settings/{key}", response_model=CRUDResponse[SettingView])
async def edit_setting(
    key: str,
    edit: SettingEdit,
    request: Request,
    manager: ConfigManager = Depends(get_config_manager),
):
    setting = _setting(key)
    if _private_endpoint(edit.value):
        raise HTTPException(422, _we.inline_credentials().envelope())

    def _apply_edit() -> tuple[SettingView, bool]:
        before = _bridge_identity(manager, key)
        try:
            if setting.kind is settings_io.Kind.CASCADE:
                _write_cascade(manager, edit)
            elif setting.empty_unsets and edit.value == "":
                settings_io.reset_setting(
                    manager, setting, keenable_confirmation=edit.keenable_confirmation
                )
            else:
                settings_io.write_setting(
                    manager,
                    setting,
                    edit.value,
                    keenable_confirmation=edit.keenable_confirmation,
                )
        except settings_io.ConfigUnreadableError:
            raise HTTPException(409, _we.config_unreadable().envelope())
        except settings_io.KeenableActivationUnconfirmed as error:
            # Decided inside the config lock against the state being committed,
            # before any write: nothing was saved. The client shows the text.
            raise _keenable_confirmation_required(manager, error) from None
        except ValueError as error:
            # The ValueError prose is the settings_io layer's own sentence
            # (translated at its source in a later slice); `text` carries it
            # VERBATIM so readers that only show the string see no change.
            raise HTTPException(422, _we.invalid_value(error=str(error)).envelope()) from None
        except OSError:
            raise HTTPException(
                503,
                _ap.error_write_failed().envelope(
                    code="setting_write_failed",
                    # The injected manager owns this backend's config; neither
                    # an ambient TUI locale nor client input owns error copy.
                    locale=resolve_language(manager.get_config().values.get("language", "auto")),
                ),
            ) from None
        changed_identity = before != _bridge_identity(manager, key)
        _follow_language_write(manager, key)
        result = _view(manager, setting, _live_keymap(manager))
        return result, changed_identity

    async with _write_lock:
        result, changed_identity = await run_interactive(request.app, _apply_edit)
    if changed_identity:
        await _reconcile_bridge_identity(manager)
    if key == "team_bridge.enabled":
        # The explicit OFF is the other authoritative off event besides the
        # hub's Turn off; the explicit ON may follow a resume with no new
        # commit. Reconcile the connector on the SAME setting value just
        # persisted, off the loop because launchctl is synchronous. Best-effort:
        # the settings write already succeeded and must not become an error.
        from local_operator.team_bridge.connector.install import sync_connector_service

        await run_interactive(request.app, sync_connector_service, manager.config_dir)
    if key.startswith("vpn."):
        # Reconcile the opt-in VPN supervisor daemon immediately after saving
        # any vpn.* setting, off the event loop because launchctl/systemctl is
        # synchronous. Best-effort: never fails a persisted setting write.
        from local_operator.vpn.install import sync_vpn_service

        await run_interactive(request.app, sync_vpn_service, manager.config_dir)
    return CRUDResponse(status=200, message="Setting saved.", result=result)


@router.post("/v1/settings/{key}/reset", response_model=CRUDResponse[SettingView])
async def reset_setting(
    key: str,
    request: Request,
    body: SettingReset | None = None,
    manager: ConfigManager = Depends(get_config_manager),
):
    setting = _setting(key)
    confirmation = body.keenable_confirmation if body else None

    def _apply_reset() -> tuple[SettingView, bool]:
        before = _bridge_identity(manager, key)
        try:
            settings_io.reset_setting(manager, setting, keenable_confirmation=confirmation)
        except settings_io.ConfigUnreadableError:
            raise HTTPException(409, _we.config_unreadable().envelope())
        except settings_io.KeenableActivationUnconfirmed as error:
            raise _keenable_confirmation_required(manager, error) from None
        except ValueError as error:
            # The ValueError prose is the settings_io layer's own sentence
            # (translated at its source in a later slice); `text` carries it
            # VERBATIM so readers that only show the string see no change.
            raise HTTPException(422, _we.invalid_value(error=str(error)).envelope()) from None
        except OSError:
            raise HTTPException(
                503,
                _ap.error_write_failed().envelope(
                    code="setting_write_failed",
                    # The injected manager owns this backend's config; neither
                    # an ambient TUI locale nor client input owns error copy.
                    locale=resolve_language(manager.get_config().values.get("language", "auto")),
                ),
            ) from None
        changed_identity = before != _bridge_identity(manager, key)
        _follow_language_write(manager, key)
        result = _view(manager, setting, _live_keymap(manager))
        return result, changed_identity

    async with _write_lock:
        result, changed_identity = await run_interactive(request.app, _apply_reset)
    if changed_identity:
        await _reconcile_bridge_identity(manager)
    if key.startswith("vpn."):
        from local_operator.vpn.install import sync_vpn_service

        await run_interactive(request.app, sync_vpn_service, manager.config_dir)
    return CRUDResponse(status=200, message="Setting reset.", result=result)
