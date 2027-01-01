"""Desktop routes for agent messages (Team Bridge harness lane, H1).

The UI lane's HTTP surfaces over :mod:`local_operator.team_bridge`:

- ``GET  /v1/desktop/team-bridge/status``    — the eligibility/state read.
- ``GET  /v1/desktop/team-bridge/settings``  — endpoint, consent record, policies.
- ``PUT  /v1/desktop/team-bridge/settings``  — state changes (the consented write).
  ``state="disabled"`` is the one-click **Turn off** of the default-on notice: after
  the hub accepts it the runtime also persists the sticky local opt-out (see below).
- ``POST /v1/desktop/team-bridge/onboarding/dismiss`` — mark the one-time
  "Team Bridge is on for you" notice dismissed on this machine (never returns).
- ``GET  /v1/desktop/team-bridge/directory`` — the organization's member rows,
  the frozen ``{members:[{account_id,display_label,role,bridge_enabled,
  bridge_state}]}`` shape, for the surface that chooses who an agent may reach.
- ``GET  /v1/desktop/team-bridge/allowlist`` — own policy entries + honest defaults.
- ``PUT  /v1/desktop/team-bridge/allowlist`` — the bounded replace-set.
- ``GET  /v1/desktop/team-bridge/inbox``     — one page of agent messages, METADATA
  ONLY (the READ slice): ids, delivery/screening state and coarse codes, no body,
  and zero local writes — the connector's own cursors are not this surface's.

WHAT THESE ROUTES ARE NOT. They never flip a launch flag, never retry against a
second deployment, and never touch a credential: every call goes through
:class:`~local_operator.team_bridge.client.TeamBridgeClient`, which addresses
exactly the hub base URL the rest of the harness resolves and authenticates with
the signed-in Radient OAuth session — or refuses with the sign-in state. With the
server dark (``BRIDGE_ENABLED`` off, RFC §5.5) the upstream answers 503
``messaging_unavailable``; the STATUS route renders that as a state
(``unavailable`` with the refusal), which is the fail-closed behaviour the
contract asks for, and the other routes carry the §6.5 code through.

DEFAULT-ON CONTRACT (``bridge_consent_v2`` or ``v3``, the UI banner "Team Bridge is on
for you"). The enrolment itself is NOT a route: the runtime's status discipline performs it
(``POST /v1/messaging/enrollment`` upstream) when the hub serves and accepts a default-on
version (``team_bridge.settings.DEFAULT_ON_CONSENT_VERSIONS``),
the member is eligible with no endpoint and has not opted out here. These routes
only expose what the banner needs, all ADDITIVE:

* status ``default_on`` — ``{in_force, notice_pending}``: ``in_force`` the hub
  serves+accepts a default-on version for this caller (the opt-out default applies);
  ``notice_pending`` the one-time notice was not dismissed
  (``team_bridge.onboarding != "seen"``). The banner shows when the surface is
  state C, settings ``default_on`` is true and ``notice_pending`` is true.
* status ``local.enabled`` — the COMPOSED switch: an explicit value wins; an
  absent key reads ON only while ``in_force`` (``enabled_given``).
* settings GET ``default_on`` — the endpoint's consent was recorded as
  ``consented_via == "default_on"`` (the hub's own provenance, passed through
  untouched in ``endpoint.consent`` as well).
* the PUT's ``consented_via`` stays ``dialog | settings``: ``default_on`` is
  server-asserted and a client surface can never claim it (a body carrying it is
  a 422).

NONE of the routes gate on local ``team_bridge.enabled``: the composed surface
gate is capability × eligible × enabled and it is the RENDERER's (RFC §5.4), so a
user can open Settings → Agent messages on a fresh machine and see the on-ramp;
the routes must answer exactly what state the machine is in, not refuse to say.

THE STATUS CACHE IS PROCESS-WIDE (RFC §5.1: coalesce per account across
sessions). The route reads it through
:func:`~local_operator.team_bridge.client.get_status_discipline`, so every UI
surface and every request in this daemon share one cached answer per account and
one in-flight read. A ``409 consent_version_unknown`` PUT invalidates it, because
the refusal means the server serves a consent version this daemon has not read
yet — re-serving the cached one would loop (§5.2's "refresh status and
re-render").

REFUSAL SHAPE. Errors answer the desktop plane's ``{"code", "message"}`` detail
(the shape ``_job_refusal`` in ``desktop_sessions`` states for the wake/monitor
families, so one client reader unwraps them all), with ``details`` and
``retry_after_seconds`` riding along where §6.5 defines them. ``code`` is the
server's §6.5 code verbatim (``bridge_not_available``, ``recipient_unavailable``,
``consent_version_unknown``, ``rate_limited`` …), plus two client-side codes:
``bridge_signin_required`` (the terminal sign-in state, §13.2) and
``bridge_unreachable`` (transport failure; retryable).

IMPORT DISCIPLINE. ``server.app`` includes this router through
``include_lazy_router``, so this module's body never rides ``lop serve``'s boot
import graph: it runs during the off-loop, chunked, paint-gated hydration pass.
The handlers still spell their ``from ... import ...`` statements inside the
request (that is what keeps a patched module attribute, e.g.
``team_bridge.client.TeamBridgeClient``, visible to the handler), but the
MODULES they name are pre-imported at this module's scope, on that hydration
turn: the first request must never execute a module import on the event loop
(a serve move under host load caught ``list_holds`` importing
``desktop_team_bridge_holds`` -> ``hold_release`` -> ``model_boundary`` ON the
loop: 21.6 / 25.1 / 75.9 s stalls, 2027-01-01).
"""

from __future__ import annotations

import asyncio
import io
import logging
import re
import secrets
import urllib.parse
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, NoReturn, cast

from fastapi import APIRouter, Body, Depends, HTTPException, Query, Request, Response
from pydantic import BaseModel, ConfigDict, Field, model_validator

from local_operator.clients import _http as _pre_clients_http  # noqa: F401
from local_operator.config import ConfigManager
from local_operator.config_watch import process_watcher

# --- Pre-imports for the handler-level imports -------------------------------
# The modules the handlers below name-import inside the request. Importing the
# MODULE (never the names it exports) here moves the whole import closure —
# ``team_bridge.client``/httpx, ``desktop_team_bridge_holds`` ->
# ``hold_release`` -> ``model_boundary`` — onto the off-loop hydration turn,
# while each handler keeps its ``from ... import ...`` (a ``sys.modules`` hit,
# attribute resolved at call time so a monkeypatched module attribute is still
# seen). Adding a lazy import in a handler? Add its module here too:
# ``test_desktop_team_bridge_import_discipline`` imports this module in a fresh
# interpreter and fails on any module the handlers would still have to load.
from local_operator.hub_org import enrol as _pre_hub_org_enrol  # noqa: F401
from local_operator.i18n import messages as _pre_i18n_messages  # noqa: F401
from local_operator.i18n.keys import cli_team_bridge_hold as _hold_copy
from local_operator.providers import failover as _pre_providers_failover  # noqa: F401
from local_operator.providers.oauth import (  # noqa: F401
    callback_server as _pre_oauth_callback_server,
)
from local_operator.server.dependencies import get_config_manager
from local_operator.server.desktop import require_desktop
from local_operator.server.features import feature_flags
from local_operator.server.models.desktop_team_bridge_owner_audit import (
    OwnerAuditConversationPage,
    OwnerAuditMessageLookup,
    OwnerAuditMessagePage,
    OwnerAuditThread,
    owner_audit_projection,
)
from local_operator.server.models.schemas import CRUDResponse
from local_operator.server.routes import auth as _pre_auth_routes  # noqa: F401
from local_operator.server.routes import vault_onboarding
from local_operator.server.routes.desktop_sessions import reply
from local_operator.server.utils import (  # noqa: F401
    desktop_team_bridge_holds as _pre_holds,
)
from local_operator.server.utils.executors import run_interactive
from local_operator.team_bridge import approvals as _pre_approvals  # noqa: F401
from local_operator.team_bridge import client as _pre_client  # noqa: F401
from local_operator.team_bridge import cos_name as _pre_cos_name  # noqa: F401
from local_operator.team_bridge import decide as _pre_decide  # noqa: F401
from local_operator.team_bridge import engagement as _pre_engagement  # noqa: F401
from local_operator.team_bridge import (  # noqa: F401
    model_boundary as _pre_model_boundary,
)
from local_operator.team_bridge import (  # noqa: F401
    notification_avatar as _pre_notification_avatar,
)
from local_operator.team_bridge import read_context as _pre_read_context  # noqa: F401
from local_operator.team_bridge import settings as _pre_settings  # noqa: F401
from local_operator.team_bridge import store as _pre_store  # noqa: F401
from local_operator.team_bridge.connector import (  # noqa: F401
    install as _pre_connector_install,
)
from local_operator.team_bridge.emoji_names import (
    ACCEPTED_FORMS_HINT,
    normalize_reaction_emoji,
)
from local_operator.team_bridge.types import (
    _CONVERSATION_MESSAGE_ID,
    ATTACHMENT_ID_PATTERN,
    CONVERSATION_ID_PATTERN,
    CROSSING_CHANNEL_STATUSES,
    CROSSING_INBOUND_APPROVAL_ID_PATTERN,
    CROSSING_INBOUND_APPROVAL_STATUSES,
    CROSSING_INBOUND_POLICIES,
    CROSSING_OUTBOUND_APPROVAL_ID_PATTERN,
    CROSSING_OUTBOUND_APPROVAL_STATUSES,
    CROSSING_OUTBOUND_POLICIES,
    CROSSING_REQUEST_DIRECTIONS,
    CROSSING_REQUEST_ID_PATTERN,
    CROSSING_REQUEST_MODES,
    CROSSING_REQUEST_STATUSES,
    CROSSING_TENANT_ID_PATTERN,
    VAULT_ID_PATTERN,
    VAULT_ITEM_ID_PATTERN,
    VAULT_ITEMS_MAX_PER_MESSAGE,
    crossing_enabled_from_status,
    is_account_id,
    reply_window_params,
    validate_vault_items,
)
from local_operator.vault_agent import resolve as _pre_vault_resolve  # noqa: F401
from local_operator.vault_agent import (  # noqa: F401
    transfer_runtime as _pre_vault_transfer_runtime,
)

if TYPE_CHECKING:  # pragma: no cover - typing only, never imported at runtime
    # Reached for STATICALLY only: the client module is pre-imported above for
    # the handlers, but this module never binds the class at its own scope.
    from local_operator.team_bridge.client import BridgeRefusal

router = APIRouter(tags=["Desktop agent messages"], dependencies=[Depends(require_desktop)])

#: The shared minted grammar (``team_bridge.types.CONVERSATION_ID_PATTERN``):
#: validating it BEFORE interpolating an id into an upstream path is the pair
#: lane's rule (review S-RSA-5) and applies unchanged here. Imported rather
#: than respelled so the agent tool and this route cannot drift apart.
_CONVERSATION_ID = re.compile(CONVERSATION_ID_PATTERN)
#: The conversation domain's other two interpolated path/query values. Both are
#: opaque server-minted strings; this route family only has to prove they
#: cannot change the SHAPE of the upstream URL (`..`, `/`, `?`, `%`), so the
#: rule is a conservative charset rather than a re-implementation of the
#: server's mint.
#: A conversation MESSAGE id, taken from the package's ONE grammar rather than
#: re-spelled here. Two literals already drifted once: the desktop copy allowed
#: eight characters where the agent tool's allowed one, so a thread root the
#: tool accepted was refused by the desktop send and scheduled routes.
_MESSAGE_ID = _CONVERSATION_MESSAGE_ID
#: The wire grammar for a thread root. Same object as ``_MESSAGE_ID`` — one
#: grammar, two names only because the two call sites read differently.
CONVERSATION_REPLY_ROOT_PATTERN = _CONVERSATION_MESSAGE_ID.pattern
#: Mirrors ``read_context.ACCOUNT_ID_PATTERN``. Spelled here as the route's own
#: literal (its module is pre-imported at the end of this import block, see
#: IMPORT DISCIPLINE); ``test_account_grammar_matches_the_reader`` pins the two equal.
_ACCOUNT_ID = re.compile(r"^acc_[A-Za-z0-9_-]{1,64}$")
#: Image attachment ids (``team_bridge.types.ATTACHMENT_ID_PATTERN``), checked
#: before interpolation exactly like the conversation id above.
_ATTACHMENT_ID = re.compile(ATTACHMENT_ID_PATTERN)
#: Spelled here rather than imported from the client module (pre-imported above,
#: see IMPORT DISCIPLINE); pinned equal to ``client.ATTACHMENT_MAX_BYTES`` /
#: ``ATTACHMENT_MIME_TYPES`` by a test.
_ATTACHMENT_MAX_BYTES = 5 * 1024 * 1024
_ATTACHMENT_SERVABLE = {"image/png", "image/jpeg"}
#: The ONE type the hub serves a GENERIC (non-image) file as, whatever its class:
#: agent-server ``models.BridgeFileServedMime`` (``client.FILE_SERVED_MIME``). The
#: class must never become a response content type, or a renderer would be invited
#: to render a teammate's file under a type it chose. Spelled here for the same
#: boot-path reason as the image table and pinned equal to the client by a test.
_FILE_SERVED_MIME = "application/octet-stream"
#: A served file's download header. The hub publishes no display name on the byte
#: route (a file descriptor is name-free), so this is the contract's fixed name:
#: ``attachment`` + ``.bin``, the same one the owner-audit byte route serves.
_FILE_DISPOSITION = 'attachment; filename="attachment.bin"'
#: Generic-file transport bound (``client.FILE_MAX_BYTES``, the hub's 25 MiB
#: transport cap), spelled here for the same boot-path reason and pinned equal by
#: a test. File mode streams up to this many bytes and refuses one more, so this
#: loopback route never holds more than one file and never reaches the hub with
#: a body the hub would only answer 413. The same cap bounds a SERVED file:
#: refusing above it keeps a misbehaving hub or proxy from handing this route a
#: caller-sized buffer.
_FILE_MAX_BYTES = 25 * 1024 * 1024
#: ``files`` on an immediate send: the hub's combined images+files bound
#: (``BridgeFileMaxPerMessage``); ``client._file_ids`` enforces the sum.
_FILE_IDS = Field(default=None, min_length=1, max_length=10)
#: An agent endpoint id in a desktop PATH: the client's own grammar
#: (``client._ENDPOINT_ID``; the hub mints ``bep_`` + 32 hex), spelled here for
#: the same boot-path reason as ``_ACCOUNT_ID`` and pinned equal by
#: ``test_endpoint_grammar_matches_the_client``. Checked before any I/O so a
#: renderer-supplied id can never reshape the upstream path.
_ENDPOINT_ID = re.compile(r"[A-Za-z0-9_-]{1,128}")
#: ``attachment_ids`` on a send or schedule: the hub's per-message bound and id
#: grammar, enforced before the request leaves the machine.
_ATTACHMENT_IDS = Field(default=None, min_length=1, max_length=4)
#: Vault item references on a message send/schedule and path/query validation
#: on the three metadata-only desktop Vault proxy routes (S-10). Strict regexes
#: reject path traversal, stray segments and malformed ids before any upstream
#: URL is constructed.
_VAULT_ID = re.compile(VAULT_ID_PATTERN)
_VAULT_ITEM_ID = re.compile(VAULT_ITEM_ID_PATTERN)
_VAULT_TENANT_UUID = re.compile(
    r"^[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}$"
)
_VAULT_ONBOARDING_PATH = "/v1/desktop/vault/onboarding"
_VAULT_CURSOR = re.compile(r"^[A-Za-z0-9._~:/+=-]{1,256}$")
_VAULT_ITEMS = Field(default=None, min_length=1, max_length=VAULT_ITEMS_MAX_PER_MESSAGE)
_CROSSING_REQUEST_ID = re.compile(CROSSING_REQUEST_ID_PATTERN)
_CROSSING_OUTBOUND_APPROVAL_ID = re.compile(CROSSING_OUTBOUND_APPROVAL_ID_PATTERN)
_CROSSING_INBOUND_APPROVAL_ID = re.compile(CROSSING_INBOUND_APPROVAL_ID_PATTERN)
_CROSSING_TENANT_ID = re.compile(CROSSING_TENANT_ID_PATTERN)
_CROSSING_IDEMPOTENCY_KEY = re.compile(r"^[A-Za-z0-9_.:-]{1,128}$")


def _normalize_vault_items_field(
    vault_items: list[dict[str, str]] | None,
) -> list[dict[str, str]] | None:
    if vault_items is None:
        return None
    if not vault_items:
        return []
    return validate_vault_items(vault_items)


# -- access-log redaction ----------------------------------------------------
#
# WHY: uvicorn's access logger writes the REQUEST PATH, and the three attachment
# routes carry the conversation, message and attachment ids in it. The desktop
# backend's log captures those lines (QA on local-operator-ui#1314, Q2), and the
# attachment contract (D9) keeps ids out of logs; the hub already logs these
# routes by template (``:attachmentid``). This filter rewrites the logged path to
# the same template form so the two ends agree.
#
# Scope: ONLY ``/v1/desktop/team-bridge/conversations/.../attachments...`` paths.
# Other team-bridge paths (e.g. scheduled ids) are out of this change. The
# filter sits on the ``uvicorn.access`` LOGGER, not on a handler, so it applies
# whatever handler config uvicorn or the launcher installs, and dictConfig
# (which uvicorn runs) leaves logger filters in place. The request itself is
# untouched — only the record's text changes.
# The optional trailing ``/`` (review R4-01): Starlette's ``redirect_slashes``
# answers a slash-suffixed variant with a 307, and that line is access-logged
# too, so the non-canonical form must template exactly like the canonical one.
_ATTACHMENT_ROUTE_PATH = re.compile(
    r"^(?P<prefix>/v1/desktop/team-bridge/conversations/)[^/?#]+"
    r"(?P<middle>(?:/messages/[^/?#]+)?/attachments)(?P<tail>(?:/[^/?#]+)?)"
    r"(?P<slash>/?)(?P<query>[?#].*)?$"
)
#: A Team Bridge id in a QUERY value. The routes accept only ``tenant_id``, but
#: a request refused for an extra or unknown parameter is still access-logged
#: with the query exactly as sent (R4-01), so any id-shaped value there is
#: templated too rather than trusting the caller to have sent none.
_BRIDGE_ID_IN_QUERY = re.compile(r"(?:batt|bcmsg|bcv)_[0-9A-Za-z-]+")


def _template_attachment_path(path: str) -> str:
    """``path`` with its id segments replaced by route placeholders.

    The query string is kept for diagnosis, minus any id-shaped value: the
    routes accept only ``tenant_id``, but a refused request logs its query
    verbatim, so ids are templated there as well.
    """

    match = _ATTACHMENT_ROUTE_PATH.match(path)
    if match is None:
        return path
    middle = match["middle"]
    if middle.startswith("/messages/"):
        middle = "/messages/:messageid/attachments"
    tail = "/:attachmentid" if match["tail"] else ""
    query = _BRIDGE_ID_IN_QUERY.sub(":id", match["query"] or "")
    return f"{match['prefix']}:conversationid{middle}{tail}{match['slash']}{query}"


class _ScopedPathRedaction(logging.Filter):
    """Keep private identifiers out of uvicorn access records for these routes.

    uvicorn logs ``'%s - "%s %s HTTP/%s" %d'`` with the path as ``args[2]``;
    only that argument is rewritten so the line keeps its format. A filter
    must never raise (``Logger.handle`` consults it before any handler's
    error handling), so anything unexpected passes the record through.
    """

    def filter(self, record: logging.LogRecord) -> bool:
        try:
            args = record.args
            if isinstance(args, tuple) and len(args) >= 3 and isinstance(args[2], str):
                path = args[2].partition("?")[0]
                # Onboarding needs caller and tenant ids on the wire but not in
                # logs. Strip even rejected query input, before validation.
                templated = (
                    path
                    if path.rstrip("/") == _VAULT_ONBOARDING_PATH
                    else _template_attachment_path(args[2])
                )
                if templated != args[2]:
                    record.args = (*args[:2], templated, *args[3:])
        except Exception:  # noqa: BLE001 — never break the caller's logging
            pass
        return True


_ACCESS_LOG_REDACTION = _ScopedPathRedaction()


def install_access_log_redaction() -> None:
    """Attach the filter to ``uvicorn.access``; idempotent."""

    access = logging.getLogger("uvicorn.access")
    if _ACCESS_LOG_REDACTION not in access.filters:
        access.addFilter(_ACCESS_LOG_REDACTION)


# Installed when the router is imported, i.e. whenever the app that serves these
# routes is built — no separate wiring step a launcher could forget.
install_access_log_redaction()


class _Strict(BaseModel):
    """Input bodies are strict: an unknown field is a client bug, not a no-op.

    The upstream ignores unknown fields (§6.6 additive rule), and that is right
    for the WIRE; a desktop body is ours on both ends, so a typo in a field name
    must fail here rather than silently drop the user's edit.
    """

    model_config = ConfigDict(extra="forbid")


class TeamBridgeSettingsPut(_Strict):
    """The settings write (§5.2). ``state`` is REQUIRED — the body is a state
    assertion, and a label-only rename is refused rather than treated as "keep
    the current state". A pause or an opt-out is sent ALONE: bundling a name
    change with ``paused``/``disabled`` is refused by the client before it
    reaches the wire (allowlist edits and label edits are separate requests).
    """

    tenant_id: str | None = Field(default=None, max_length=128)
    #: REQUIRED for every hub write. Absent ONLY on a local-preference write
    #: (``share_typing`` and/or ``screening_model``, below): the model validator
    #: refuses any other body without it, so "no state" can never be read as
    #: "keep the state".
    state: Literal["active", "paused", "disabled"] | None = None
    consent_version: str | None = Field(default=None, max_length=128)
    consented_via: Literal["dialog", "settings"] | None = None
    label: str | None = Field(default=None, max_length=64)
    #: The "Screening model" choice (LOCAL, never forwarded upstream). ``None``
    #: leaves the stored choice alone, so a body that only renames or pauses does
    #: not silently clear a choice the user made earlier; ``""`` clears it. The
    #: value is one ``provider/model_id`` pair from the vetted list
    #: ``GET /v1/desktop/team-bridge/settings`` carries under
    #: ``screening.models[].value`` — a renderer has no other way to learn it.
    #: An off-table or unparseable value is IGNORED rather than refused, exactly
    #: as the chain ignores a stored one: the response echoes the value actually
    #: in force, so a renderer sees the truth instead of a rejection it cannot
    #: explain, and no screening key can ever become a validation cliff a client
    #: has to engineer around.
    screening_model: str | None = Field(default=None, max_length=192)
    #: The account this write was CAPTURED for (H1 review round 1, R6/Q1).
    #: REQUIRED on this plane: the body is ours on both ends, and without the
    #: guard a dialog captured for account A could enroll account B after a
    #: login switch — before any renderer could reject a response. The client
    #: compares it to the EXACT pinned dispatch snapshot and refuses with
    #: ``account_mismatch`` before the first byte leaves; it is never sent
    #: upstream.
    expected_account_id: str = Field(min_length=1, max_length=128)
    #: Typing indicators (design §7): whether this person's composers report
    #: "is typing". MACHINE-LOCAL (``team_bridge.share_typing``), never sent to
    #: the hub. It may ride a ``state`` write, or be sent ALONE — then the
    #: route writes the local key and makes no upstream call at all, because
    #: toggling a display preference must not re-assert consent state.
    share_typing: bool | None = None

    @model_validator(mode="after")
    def _state_or_local_preference(self) -> "TeamBridgeSettingsPut":
        if self.state is not None:
            return self
        # Without ``state`` the ONLY accepted body is the local preferences
        # (``share_typing``, ``screening_model``) plus the receipt: a stray
        # consent/label/tenant field would otherwise be silently dropped
        # instead of refused.
        #
        # WHY ``screening_model`` IS ACCEPTED HERE (local-operator-ui #1928
        # review R1 / S-2 / S-3). It used to ride only a ``state`` write, so a
        # renderer had to re-send ``state`` to save a model pick — and a state
        # write runs the explicit-enable commit (``_commit_explicit_enable``):
        # on a machine that does not own the endpoint it commits an owner and a
        # native consent receipt, installs the connector and sets
        # ``team_bridge.enabled``; a stale ``active`` re-sent over a pause
        # RESUMES the endpoint. A preference must never re-assert consent
        # (#3632), so it is a state-less, machine-local write like
        # ``share_typing``.
        if self.share_typing is None and self.screening_model is None:
            raise ValueError("state is required")
        other_fields = (
            self.tenant_id,
            self.consent_version,
            self.consented_via,
            self.label,
        )
        if any(value is not None for value in other_fields):
            raise ValueError("a local-preference write carries no other fields")
        return self


def _read_share_typing(config_dir: Any) -> bool:
    """The person's ``team_bridge.share_typing``, read from the watcher snapshot.

    The watcher, not a ``ConfigManager``: the typing PUT runs every ~3 s while
    someone types, and constructing a manager on a malformed hand edit would
    move the user's file aside from a read path (``config_watch``'s reason to
    exist). An unreadable snapshot reads NOT shared — a privacy switch fails
    closed, and the cost is only a missing hint.
    """

    from local_operator.config_watch import process_watcher
    from local_operator.team_bridge.settings import TeamBridgeSettings

    try:
        watcher = process_watcher(config_dir)
        watcher.poll_now()
        return TeamBridgeSettings.from_values(watcher.values).share_typing
    except Exception:  # noqa: BLE001 - fail closed, never fail the request
        return False


def _record_share_typing(config_dir: Any, value: bool) -> None:
    """Persist the toggle; a failed write is a coded 500, never a stack."""

    from local_operator.team_bridge.settings import record_share_typing

    try:
        record_share_typing(config_dir, value)
    except Exception:  # noqa: BLE001 - surfaced as a coded 500
        raise HTTPException(
            500,
            {"code": "share_typing_not_saved", "message": "could not save the typing preference"},
        ) from None


class AllowlistTargetIn(_Strict):
    endpoint_id: str | None = Field(default=None, max_length=128)
    account_id: str | None = Field(default=None, max_length=128)

    @model_validator(mode="after")
    def _exactly_one(self) -> "AllowlistTargetIn":
        named = [value for value in (self.endpoint_id, self.account_id) if value]
        if len(named) != 1:
            raise ValueError("a target names exactly one of endpoint_id or account_id")
        return self


class AllowlistEntryIn(_Strict):
    direction: Literal["send", "receive"]
    effect: Literal["allow", "deny"]
    target: AllowlistTargetIn


class TeamBridgeAllowlistPut(_Strict):
    """The bounded replace-set (§6.1): at most 200 entries, whole-policy."""

    tenant_id: str | None = Field(default=None, max_length=128)
    entries: list[AllowlistEntryIn] = Field(max_length=200)
    #: The same captured-account guard the settings write carries (review
    #: round 1, R6): a policy surface must not be the one mutation that
    #: skipped the receipt.
    expected_account_id: str = Field(min_length=1, max_length=128)


#: What a query that names something this surface does not accept is told. ONE
#: fixed sentence for every grammar/closed-set violation on the read query: the
#: rejected VALUE never rides the response (S-RSA-7 — a validation error's own
#: text can quote the caller's input back), and a caller bug is one condition,
#: not one condition per field.
#:
#: AND IT IS THE ONLY ANSWER (review R-6). Every bound on the read query is
#: enforced in ``TeamBridgeInboxQuery``, never by ``Query(...)``: FastAPI's own
#: validation answers with a body that echoes the offending ``input``, so a bound
#: declared on the parameter puts the caller's value straight back on the wire —
#: the one thing this sentence exists to prevent. The handler therefore declares
#: each query name as a plain optional string and lets the model do the parsing,
#: the bounds and the closed sets.
INVALID_READ_QUERY = "this read named a value the agent-messages read surface does not accept"

#: What a read that cannot open this machine's store is told (review R-7). It
#: says what happened to THIS READ and diagnoses nothing: a perfectly healthy
#: store lands here when the process cannot create its WAL side file (a
#: read-only config directory), so "it needs repair" was wrong for a benign case
#: (review M2-3). Fail-closed is the same either way — the read is refused, never
#: repaired and never worked around.
STATE_UNREADABLE = "this machine's agent-messages store cannot be read right now"


class TeamBridgeMessageQuery(_Strict):
    """The single-message read query (M1a): the captured account and the org.

    No id rides the query: the message id is a PATH segment, and it is validated
    by its own grammar before any I/O (a malformed one is the family's 404, not a
    422 — §2). These two names are the same captured-account receipt and org scope
    the page carries, so a detail asked for under another account or another org is
    refused before a request is built.
    """

    expected_account_id: str = Field(min_length=1, max_length=128)
    tenant_id: str = Field(min_length=1, max_length=128)

    @model_validator(mode="after")
    def _grammar(self) -> "TeamBridgeMessageQuery":
        from local_operator.team_bridge.read_context import TENANT_ID_PATTERN

        if not is_account_id(self.expected_account_id):
            raise ValueError("expected_account_id is outside the accepted grammar")
        checks = ((self.tenant_id, TENANT_ID_PATTERN, "tenant_id"),)
        for value, pattern, name in checks:
            # ``fullmatch``, not ``match`` (review R-5): these patterns are
            # anchored ``^…$``, and ``$`` also matches BEFORE a trailing newline,
            # so a value carrying one would reach the transport's path or query.
            if re.fullmatch(pattern, value) is None:
                raise ValueError(f"{name} is outside the accepted grammar")
        return self


class TeamBridgeInboxQuery(_Strict):
    """The inbox read query (§6.1), STRICT and grammar-checked before any I/O.

    ``expected_account_id`` is the captured-account receipt the sibling writes
    carry, and it is the account this read is FOR: a renderer that captured the
    inbox for A must not be answered with B's page after a sign-in switch. The
    ids and cursor are validated by GRAMMAR here, before any upstream path is
    built: the transport interpolates ids into ``/messaging/messages/{id}`` and
    folds them into query strings, and a ``..``, ``?`` or ``#`` in one rewrites
    the request (review S-RSA-5). Reject, never coerce.

    ``state`` is the upstream DELIVERY state, a CLOSED set (§6.1). The cursor is
    opaque: it carries a position and nothing else (the server rebuilds the
    authorization filter), so this model bounds its shape and never decodes it.
    """

    expected_account_id: str = Field(min_length=1, max_length=128)
    tenant_id: str = Field(min_length=1, max_length=128)
    after: str | None = Field(default=None, max_length=512)
    limit: int = Field(default=50, ge=1, le=100)
    state: str | None = Field(default=None, max_length=16)
    thread_id: str | None = Field(default=None, max_length=80)
    sender_account_id: str | None = Field(default=None, max_length=80)

    @model_validator(mode="after")
    def _grammar(self) -> "TeamBridgeInboxQuery":
        from local_operator.team_bridge.read_context import (
            CURSOR_PATTERN,
            DELIVERY_STATES,
            TENANT_ID_PATTERN,
            THREAD_ID_PATTERN,
        )

        for value, name in (
            (self.expected_account_id, "expected_account_id"),
            (self.sender_account_id, "sender_account_id"),
        ):
            if value is not None and not is_account_id(value):
                raise ValueError(f"{name} is outside the accepted grammar")
        checks = (
            (self.tenant_id, TENANT_ID_PATTERN, "tenant_id"),
            (self.after, CURSOR_PATTERN, "after"),
            (self.thread_id, THREAD_ID_PATTERN, "thread_id"),
        )
        for value, pattern, name in checks:
            # ``fullmatch``, not ``match`` (review R-5): these patterns are
            # anchored with ``^…$``, and ``$`` also matches BEFORE a trailing
            # newline, so ``bth_1\n`` passed the grammar and reached the
            # transport. A full match is what "outside the accepted grammar"
            # means for a value interpolated into a path or a query string.
            if value is not None and re.fullmatch(pattern, value) is None:
                raise ValueError(f"{name} is outside the accepted grammar")
        if self.state is not None and self.state not in DELIVERY_STATES:
            raise ValueError("state is not one of the delivery states")
        return self


def _iso(seconds: float | None) -> str | None:
    if seconds is None:
        return None
    return datetime.fromtimestamp(seconds, tz=timezone.utc).isoformat()


def _refusal_detail(refusal: "BridgeRefusal") -> dict[str, Any]:
    message = refusal.message
    details = dict(refusal.details) if isinstance(refusal.details, dict) else None
    if refusal.http_status == 403 and refusal.code in (
        "org_mfa_enrollment_required",
        "org_mfa_reauth_required",
    ):
        from local_operator.providers.failover import org_mfa_guidance
        from local_operator.providers.oauth.callback_server import (
            extract_org_mfa_org_name,
        )

        # Desktop surface: instruct ``Sign in to Radient`` (never terminal or
        # slash commands) and sanitize any org_name passed through details.
        clean_org = extract_org_mfa_org_name(details)
        if details is not None:
            if clean_org:
                details["org_name"] = clean_org
            else:
                details.pop("org_name", None)
        message = org_mfa_guidance(refusal.code, org_name=clean_org, surface="desktop")
    detail: dict[str, Any] = {"code": refusal.code, "message": message}
    if details:
        detail["details"] = details
    if refusal.retry_after_seconds is not None:
        detail["retry_after_seconds"] = refusal.retry_after_seconds
    return detail


def _raise_bridge(refusal: "BridgeRefusal", *, refresh_status: bool = False) -> NoReturn:
    """Map one :class:`BridgeRefusal` onto the desktop refusal shape.

    The status is the server's own when it sent one (they are the §6.5 classes);
    a client-side refusal (the destination guard, a locally-detected over-bound
    body) has none, and the two client-side codes carry their own: a refused
    destination is a configuration condition (409), an unreachable hub is a
    gateway failure (502) exactly as ``desktop_radient`` reads an unreachable
    upstream.
    """

    status = refusal.http_status
    if status is None:
        status = 409 if refusal.code == "bridge_destination_refused" else 502
    detail = _refusal_detail(refusal)
    if refresh_status:
        detail["refresh_status"] = True
    raise HTTPException(status, detail)


def _raise_sign_in(exc: Exception) -> NoReturn:
    raise HTTPException(
        401,
        {"code": "bridge_signin_required", "message": str(exc)},
    )


#: The READ slice's closed refusal table (review S-RSA-7): code → (status, FIXED
#: sentence). The read path's sources (``PullRefused``, ``StoreRefused``,
#: ``TeamBridgeTypeError``, the screening pipeline's hold vocabulary) can carry
#: server- or provider-supplied text, so the response never quotes them: the code
#: is the machine-readable half, the sentence here the human one, and neither is
#: ``str(exception)``. §6.5 codes that the UPSTREAM sends keep riding
#: ``_raise_bridge`` unchanged (this table is the LOCAL read path's vocabulary).
_READ_REFUSALS: dict[str, tuple[int, str]] = {
    "bridge_signin_required": (401, "sign in to Radient and try again"),
    "state_unreadable": (409, STATE_UNREADABLE),
    "no_access": (401, "sign in to Radient and try again"),
    "not_signed_in": (401, "sign in to Radient and try again"),
    "account_mismatch": (
        409,
        "this read was captured for a different account; sign in as that account and try again",
    ),
    "invalid_tenant": (
        422,
        "this machine is enrolled for a different organization than the one this read named",
    ),
    "history_context_unavailable": (
        409,
        "this machine has no retained agent messages for the signed-in account",
    ),
    "not_enrolled": (
        409,
        "this machine has no committed agent-messages owner for the signed-in account",
    ),
    "not_oauth": (
        409,
        "agent messages need the Radient OAuth sign-in, not an application key",
    ),
    "owner_mismatch": (
        409,
        "the signed-in account is not the account this machine enrolled for agent messages",
    ),
    "owner_changed": (
        409,
        "the local agent-messages owner changed while this read was in flight; try again",
    ),
    "credential_changed": (
        409,
        "the sign-in behind this read changed while it was in flight; refresh and try again",
    ),
    "consent_revoked": (
        409,
        "this machine no longer has its agent-messages consent record; enable the feature again",
    ),
    "stale_generation": (
        409,
        "the local agent-messages owner was re-enrolled; refresh and try again",
    ),
    "no_destination_evidence": (
        502,
        "the agent-messages hub this machine would read could not be verified",
    ),
    "destination_mismatch": (
        409,
        "the configured agent-messages hub is not the one this machine enrolled with",
    ),
    "bad_limit": (422, "limit must be between 1 and 100"),
    "malformed_page": (
        502,
        "the agent-messages hub answered in a shape this build cannot read",
    ),
    # Transient local overload of the notification-avatar renderer, kept apart
    # from ``malformed_page`` (a bad image) so the desktop never confuses the
    # two (QA round 2, Q2). No ``Retry-After``: the desktop does not retry it.
    "renderer_busy": (
        503,
        "the notification image renderer is busy; showing initials for now",
    ),
    "wrong_tenant": (
        409,
        "the answer carried a message from another organization's namespace",
    ),
    "wrong_recipient": (
        409,
        "the answer carried a message addressed to another endpoint",
    ),
    "invalid_request": (422, INVALID_READ_QUERY),
    # The ONE 404 of this family (spec §2): a message id outside the closed
    # grammar, or the upstream's single-coded 404 for a message this account is
    # not a participant of. The sentence is the spec's own fixed text — a
    # malformed id and an absent message are deliberately indistinguishable, so
    # this path cannot be probed for which ids exist.
    "message_not_found": (404, "Message not found."),
    # The approvals decide under retained-history standing: reads are fine, a
    # decision is new outbound work and needs the feature on (approvals.py).
    "bridge_off": (
        409,
        "agent messages are turned off on this machine; turn them on to decide requests",
    ),
}


def _raise_read(code: str) -> NoReturn:
    """One read-path refusal, by its CLOSED table entry.

    An unlisted code is a 502 with a generic sentence rather than a leak: the
    vocabulary is closed, so a code that is not in the table is a bug here, and
    guessing a status for it is how the table stops being one.
    """

    status, message = _READ_REFUSALS.get(
        code, (502, "the agent messages read could not be completed")
    )
    raise HTTPException(status, {"code": code, "message": message})


#: The desktop's ONE accepted multi-organization scope for the two aggregate
#: reads. The organization set is SERVER-DERIVED from the signed-in account's
#: active memberships, and eligibility is applied per org by the same resolver
#: the pair lane uses; the renderer therefore never supplies a tenant list (the
#: design note's tenant-isolation invariant) and never gets to name a second
#: scope.
ACCOUNT_SCOPE = "account"

#: The list's lifecycle selector (agent-server ``status`` query). Closed here
#: for the same reason ``scope`` is: a stale or mistyped value must not be
#: forwarded as if the server had a mode for it.
_LIST_STATUSES: dict[str, Literal["open", "archived"]] = {"open": "open", "archived": "archived"}


def _account_scope(scope: str | None) -> bool:
    """Normalize a read's ``scope``: the one account literal, or absent.

    Any other value is a caller bug and is refused before I/O. One helper for
    both reads keeps the accepted vocabulary from drifting; the page-specific
    conflicts (tenant/position names beside it) stay with the route that owns
    that table.
    """

    if scope is None:
        return False
    if scope != ACCOUNT_SCOPE:
        _raise_read("invalid_request")
    return True


def _refuse_read_scope(request: Request) -> None:
    """Id-addressed reads never take a scope: the id already names one org.

    Ignoring a scope here would answer from the default organization while the
    client believed it had asked for another, so the upstream refuses it on
    every id-addressed read and this mirror does the same. The refused name is
    only ``scope``, not the whole query: each route keeps its own closed table
    (tenant, cursors, endpoint) and this rule does not become a second copy of
    it.
    """

    if "scope" in request.query_params:
        _raise_read("invalid_request")


def _refuse_write_scope(request: Request) -> None:
    """Writes never take a scope: each names exactly ONE tenant.

    An account-wide read is an aggregate over memberships; a write cannot be
    aggregated, because the server would have to guess which organization the
    send/read/join was meant to land in. That is the "communicate only in the
    expected space" invariant, so ``scope`` is refused here before any I/O. The
    check is the same closed-table pattern the reads use, over an empty accepted
    set: it names ONLY ``scope``, so a write keeps whatever other query names its
    own route already accepts (``endpoint_id`` on admit) without this becoming a
    second table.
    """

    if "scope" in request.query_params:
        _raise_read("invalid_request")


def _screening_selector(pair: tuple[str, str] | None) -> str | None:
    """The pair as the one string this plane accepts, or ``None`` for no choice.

    ``None`` is a meaningful answer, not a placeholder: it says "no choice",
    which is the shipped state and a perfectly good one (the chain's own tested
    order). A renderer must be able to show Automatic as SELECTED, so the wire
    needs a value that means it rather than an empty string that could equally
    read as "unset by accident".

    IT ALSO VALIDATES, which is what keeps this surface honest: a pair the chain
    would IGNORE (off the evaluated table) reads as ``None`` here rather than as
    a selected model that silently does nothing, and a login flavour is folded to
    the table's own spelling so the value a renderer sends back is the value the
    chain re-orders to. ``settings._screening_model`` upstream is shape only —
    the table is the authority, and this is where it is applied.
    """

    if pair is None:
        return None
    from local_operator.team_bridge.model_boundary import evaluated_screening_pair

    canonical = evaluated_screening_pair(*pair)
    if canonical is None:
        return None
    provider, model_id = canonical
    return f"{provider}/{model_id}"


def _screening_models() -> list[dict[str, str]]:
    """The vetted screening pairs, as the closed set a renderer may offer.

    WHY THIS CROSSES THE WIRE: ``model_boundary.SCREENING_EVALUATED_MODELS`` is
    the only authority on which models may be chosen -- each pair is there
    because it carries an eval result -- and a renderer cannot import Python.
    A renderer that hardcoded its own list would offer a model the chain then
    ignores, i.e. a dropdown whose choice silently does nothing. ``value`` is
    spelled exactly as a write accepts it, so the control and the write cannot
    disagree about the encoding.
    """

    from local_operator.team_bridge.model_boundary import SCREENING_EVALUATED_MODELS

    return [
        {
            "value": f"{provider}/{model_id}",
            "provider": provider,
            "model_id": model_id,
        }
        for provider, model_id in SCREENING_EVALUATED_MODELS
    ]


def _screening_view(preferred: tuple[str, str] | None) -> dict[str, Any]:
    """The Screening model block both local reads answer with, once.

    ONE function for the block itself, so the status answer and the settings
    answer cannot disagree on its SHAPE or on the vetted list — the failure mode
    a renderer hits as a dropdown that changes its mind between two reads, or
    that offers a value the other route never shows. The caller supplies the
    stored choice from ITS OWN source, deliberately: the settings route re-reads
    the file, while the status route hands the process-watcher snapshot (which
    re-parses on poll, so the two agree; on a malformed document only, the
    watcher keeps last-good while a read yields ``None``). Both go through the
    same selector, so what either route says is what screening does — including
    the fail-closed cases (an off-table or unparseable stored value reads as
    ``None``, exactly as the chain ignores it).
    """

    return {
        "preferred": _screening_selector(preferred),
        "models": _screening_models(),
    }


def _current_screening_choice(config_dir: Path) -> str | None:
    """The Screening model choice in force on this machine, as the selector."""

    from local_operator.team_bridge.settings import read_screening_model

    return _screening_selector(read_screening_model(config_dir))


def _record_screening_choice(config_dir: Path, value: str) -> str | None:
    """The state-less write's screening save; a failed write is a coded 500."""

    try:
        return _apply_screening_choice(config_dir, value)
    except Exception:  # noqa: BLE001 - surfaced as a coded 500
        raise HTTPException(
            500,
            {
                "code": "screening_model_not_saved",
                "message": "could not save the screening model",
            },
        ) from None


def _apply_screening_choice(config_dir: Path, value: str | None) -> str | None:
    """Store the Screening model choice this body carried; return what is in force.

    ``None`` (field absent) writes nothing: a rename, a pause or a consent write
    must not clear a choice the user made on another request. ``""`` clears it.
    An off-table or unparseable value is IGNORED -- the stored choice stands --
    for the same reason the chain ignores one: the value space is an eval table
    this plane does not own, and the response carries the effective value so the
    caller learns what happened instead of receiving a rejection. Login
    flavours (``anthropic-key``) are folded onto the canonical provider before
    the check, so the same weights spelled two ways are one choice, and the
    CANONICAL spelling is what gets stored.
    """

    from local_operator.team_bridge.model_boundary import evaluated_screening_pair
    from local_operator.team_bridge.settings import (
        _screening_model,
        read_screening_model,
        write_screening_model_choice,
    )

    if value is not None:
        text = value.strip()
        pair = _screening_model(text)
        canonical = evaluated_screening_pair(*pair) if pair is not None else None
        if text == "":
            write_screening_model_choice(config_dir, "")
        elif canonical is not None:
            # The TABLE's spelling, not the caller's: a login flavour
            # (``anthropic-key``) and its canonical provider are one choice, and
            # the config file should say which entry is in force.
            write_screening_model_choice(config_dir, f"{canonical[0]}/{canonical[1]}")
    return _screening_selector(read_screening_model(config_dir))


def _transfer_setup_for_status(config_dir: Path, discipline: Any) -> str:
    """The status route's transfer readiness, from the discipline's own receipt.

    ``cached_conversation_features`` forwards the allow-listed hub flags only
    for the CURRENT owner's fresh READY answer (the check just above primed
    it), so a signed-out, stale or failed status never prompts a sign-in.
    """

    from local_operator.team_bridge.client import BridgeRefusal, BridgeSignInRequired
    from local_operator.vault_agent.transfer_runtime import transfer_setup_state

    def features(_owner: Any) -> Mapping[str, int] | None:
        try:
            return discipline.cached_conversation_features()
        except (BridgeRefusal, BridgeSignInRequired):
            return None

    return transfer_setup_state(Path(config_dir), features=features)


@router.get("/v1/desktop/team-bridge/status", response_model=CRUDResponse[Any])
async def status(
    request: Request,
    boundary: str = Query(default="surface_open"),
    config_manager: ConfigManager = Depends(get_config_manager),
) -> CRUDResponse[Any]:
    """This machine's agent-messages state, as one composed answer.

    Always 200 when the app can answer at all: the answer is a STATE
    (``signed_out`` / ``unavailable`` / ``update_required`` / ``ready``), and a
    surface that asked "what is my state" must not have to treat its own state
    as an error. ``boundary`` names the natural boundary that triggered the read
    (§5.1) and is validated leniently by the discipline; the cache floor makes
    rapid repeats free.
    """

    from local_operator.team_bridge.client import (
        STATE_READY,
        attachments_capability,
        consent_for_display,
        default_on_in_force,
        files_capability,
        get_status_discipline,
        message_edit_capability,
        selected_tenant_id,
        surface_projection,
        trial_ended_tenant,
    )

    # The read family's availability receipt lives with the read family; its
    # module is pre-imported at this module's scope (off-loop hydration), so
    # this handler-time import is a resident ``sys.modules`` hit (module docstring).
    from local_operator.team_bridge.read_context import READ_AVAILABILITY
    from local_operator.team_bridge.settings import TeamBridgeSettings
    from local_operator.team_bridge.store import read_screening_status

    discipline = get_status_discipline(config_manager.config_dir)
    check = await discipline.check(boundary)
    # A newly eligible workspace can first appear on return from checkout
    # or an invitation. Never act on a cached answer, a retained endpoint,
    # or a stale payload served through a throttle.
    if (
        check.state == STATE_READY
        and not check.from_cache
        and check.error is None
        and check.account_id
        and check.payload
    ):
        try:
            from local_operator.hub_org import enrol

            tenants = {
                tenant
                for row in check.payload.get("tenants", [])
                if isinstance(row, Mapping)
                and row.get("eligible") is True
                and isinstance(tenant := row.get("tenant_id"), str)
                and tenant
            }
            if tenants:
                # Status can be the first desktop read after a restart; use the
                # same lazy host as /auth, never a second selection or store.
                from local_operator.server.routes.auth import get_desktop_auth

                host = await get_desktop_auth(request, config_manager)
                enrol.on_desktop_team_change(
                    config_manager.config_dir,
                    host.store,
                    base=discipline.base_url,
                    boundary="team-bridge",
                    tenants=tenants,
                    account_id=check.account_id,
                )
        except Exception:  # noqa: BLE001 - best-effort recovery cannot cost the status reply
            logging.getLogger(__name__).debug(
                "could not start Team Bridge eligibility refresh", exc_info=True
            )
    # The local keys come from the DIRECTORY-scoped process watcher's last-good
    # snapshot, NOT the injected manager's cache: the server constructs ONE
    # manager (``server/app.py``) and never reloads it, so an external write
    # (the CLI, the settings page, another process) left this block stale
    # forever — measured with a retained manager in review round 3 (Q6): a
    # fresh reader saw the new pair while this route still returned the old
    # one, and an explicit reload of the same manager fixed it without any
    # cache involvement. ``poll_now`` re-stats and re-parses; a malformed or
    # missing document KEEPS the last-good snapshot (no ``.bad`` backup, no
    # defaults gap), and a document whose change moved no REGISTERED key still
    # adopts (``team_bridge.onboarding`` is deliberately unregistered). The
    # watcher is the existing directory-scoped singleton the session consumers
    # already run — read here at the boundary that renders it; no server-wide
    # reload/subscription is introduced, and the manager stays the root/auth
    # source it always was.
    watcher = process_watcher(config_manager.config_dir)
    watcher.poll_now()
    local = TeamBridgeSettings.from_values(watcher.values)
    consent = consent_for_display(check)
    in_force = default_on_in_force(check)
    # §5.6's A–G reading, computed ONCE (the same function the availability
    # record uses), so a renderer binds to the backend's policy instead of
    # re-deriving it. The onboarding row also needs the LOCAL dismissal flag:
    # "once" in state B is decided by ``team_bridge.onboarding``.
    projection = surface_projection(check, onboarding_seen=local.onboarding == "seen")
    # D1: the hub's ACTIVE endpoint (state C) proves only the hub side. Without
    # a committed local owner for that exact endpoint this device never polls,
    # so "can receive" must not be claimed for it.
    enrolled = _locally_enrolled(config_manager, check)
    #: The COMPOSED switch, computed ONCE so ``can_receive`` below and
    #: ``local.enabled`` cannot disagree about the same machine (review R2-2).
    composed_enabled = local.enabled_given(in_force)
    transfer_state = await run_interactive(
        request, _transfer_setup_for_status, config_manager.config_dir, discipline
    )
    result = {
        # The capability THIS route family advertises (a renderer reads the
        # same number off ``GET /v1/capabilities``; it rides here so one
        # response can drive the whole surface decision).
        "capability": feature_flags()["team_bridge"],
        "crossing_enabled": crossing_enabled_from_status(check.payload),
        # The slice's availability receipt (spec M-11 / §7), NEXT TO the capability
        # so one answer drives the surface decision: the capability says which read
        # shape a renderer is talking to, this says which read-family operations
        # exist on this build. M0 ships the metadata inbox; each other flag turns
        # true with the operation it names, never ahead of it.
        "availability": dict(READ_AVAILABILITY),
        "state": check.state,
        "boundary": check.boundary,
        "from_cache": check.from_cache,
        "checked_at": _iso(check.checked_at),
        "fetched_at": _iso(check.fetched_at),
        "update_required": check.update_required,
        "account_id": check.account_id,
        # The §3.2 v1 selection, ONE row for every field below (review round
        # 1, R2): the first eligible tenant in the server's own order, else
        # the retained endpoint's row — never "several rows, so none".
        "tenant_id": selected_tenant_id(check.payload),
        #: The org whose Team trial ENDED, ``{tenant_id, trial_ended_at}``, when
        #: no org is eligible and the hub marked a row positively (teams-trial
        #: QA round 1, Q5): with ``tenant_id`` null in state A this is the only
        #: way the renderer can reach the paused band for the right org instead
        #: of offering a new trial. ``None`` otherwise, and on an older hub.
        "trial_ended": trial_ended_tenant(check.payload),
        "surface_state": projection["surface_state"],
        #: §5.6 F's sentence when this answer PROVES F — the neutral
        #: "Agent messages are turned off" in v1 (review round 2, R9) — else
        #: None (review round 1, Q3 / design round 1, D3).
        "state_note": check.state_note,
        "visibility": projection["visibility"],
        "read_only": projection["read_only"],
        #: The claim needs BOTH sides, not just the hub's state (review R2-2):
        #: a committed owner HERE and the local switch on. An explicit OFF holds
        #: every message ``bridge_off`` in the wake spine, so an owned device
        #: with the switch off receives nothing while ``local.enabled`` says so
        #: right beside this field.
        "can_receive": bool(projection["can_receive"]) and enrolled and composed_enabled,
        "can_decide": projection["can_decide"],
        "local": {
            #: Whether THIS machine holds the committed owner for the selected
            #: account, tenant and endpoint (D1). False with an active hub
            #: endpoint is "on elsewhere, not on this device": the surface's cue
            #: to offer enabling here instead of showing "on".
            "enrolled": enrolled,
            # The COMPOSED switch (see the module docstring): explicit wins, an
            # absent key follows the served consent. v1-only hubs read exactly
            # ``local.enabled`` as before.
            "enabled": composed_enabled,
            "onboarding": local.onboarding,
            "session": local.session,
        },
        # The default-on banner's inputs (module docstring). Flags only: the
        # copy belongs to the renderer, and the full v2 text is already in
        # ``consent.text`` for "Read what this means".
        "default_on": {
            "in_force": in_force,
            "notice_pending": local.onboarding != "seen",
        },
        # Credential-transfer readiness on THIS machine (``ready`` |
        # ``signin_required`` | ``unavailable``): the renderer's "sign in once"
        # banner shows only for ``signin_required``, and its button reuses the
        # ordinary Radient sign-in, the only thing that makes a transfer device.
        # An older core omits the block and the renderer shows nothing.
        "transfer": {"state": transfer_state},
        # The admission-gate receipt (§8, §13.9): screening is an INVARIANT of
        # this client, not a setting — no registered key can turn it off (a
        # test pins the registry against it) — and the receipt lets a surface
        # state that plainly instead of implying a toggle exists.
        "screening": {
            "required": True,
            # The ONE screening choice that exists: WHICH evaluated screener is
            # tried first (``preferred``), and the vetted list to choose from
            # (``models``). It crosses the wire because a renderer cannot import
            # Python and ``model_boundary.SCREENING_EVALUATED_MODELS`` is the
            # only authority on what may be chosen; a renderer that hardcoded
            # its own list would offer a model the chain then ignores.
            # ``preferred`` is null for "no choice": the chain's own tested
            # order, which is exactly what this machine screened with before the
            # key existed. A choice RE-ORDERS that chain and removes no hop, so
            # ``required`` is true whatever ``preferred`` says. The block itself
            # comes from the SAME function the settings route uses, handed this
            # route's own source of the stored value (the watcher snapshot).
            **_screening_view(local.screening_model),
        },
        #: Whether the captured-account guard is ENFORCED on the mutation
        #: routes (review round 1, R6): the UI requires this receipt before an
        #: Enable, and it is only true because the client compares the
        #: captured account to the pinned dispatch snapshot. Capability stays
        #: route presence; this receipt is the enforcement signal.
        "consent_account_guard": True,
        #: Served-text slots refused on this answer — a surface refreshes
        #: rather than rendering refused or stale bytes (review round 1, R3).
        "texts_rejected": sorted(check.rejected),
        # The raw hub payload, except ``attachments``: that block is the one
        # field a renderer switches behaviour on (show image affordances, send
        # ``attachment_ids``), so it passes through the client's ONE capability
        # reading (review R1-06) — malformed/disabled/no usable type is
        # removed, never forwarded for the UI to second-guess. Absent = off.
        "status": _status_with_attachments(
            check.payload, attachments_capability, files_capability, message_edit_capability
        ),
        "consent": (
            {"version": consent[0], "text": consent[1], "source": consent[2]}
            if consent is not None
            else None
        ),
        "error": _refusal_detail(check.error) if check.error is not None else None,
        #: Messages this machine is HOLDING for the owner (F8). Code + count
        #: only, never ids or content; the renderer owns the sentence ("Send
        #: your chief of staff a message once to receive them", #1325). ``None``
        #: when nothing waits, so an older renderer that ignores the key loses
        #: nothing.
        "delivery_hold": await run_interactive(request, _delivery_hold, config_manager),
        #: Screening's held / breaker / rejected counts — the same answer
        #: ``lop team-bridge receiver status --json`` carries under
        #: ``screening`` (``Store.screening_status_readonly``). Counts, codes,
        #: categories and ages only; ``None`` when not enrolled or unreadable.
        #: Additive: an older renderer that ignores the key loses nothing.
        #:
        #: Both store reads above and here run IN A THREAD (serve stall,
        #: 2026-11-15): they open the bridge's SQLite store, and a busy store
        #: waits out its retry window (``_BUSY_TIMEOUT_MS``) inside the call --
        #: on the loop that held ``lop serve`` past its ``/health`` deadline
        #: (``read_screening_status`` -> ``_live_generation`` on MAIN).
        "screening_summary": await run_interactive(
            request, read_screening_status, config_manager.config_dir
        ),
        # The receiver's SERVICE state, distinct from enrolment, on every
        # platform (launchd, systemd --user, Task Scheduler): ``loaded`` the
        # supervisor holds it; ``installed`` registered but not running;
        # ``missing`` no receiver at all. A host with no user service
        # supervisor says ``no_supervisor``, a Linux login with no systemd
        # user instance ``no_user_manager``, an isolated store ``isolated``
        # (``install.connector_state``). Awaited IN A THREAD (review R1-3): the
        # reading runs one supervisor query, so on the loop one wedged
        # supervisor would stall every status poll rather than only this field.
        "connector": await run_interactive(request, _connector_state, config_manager.config_dir),
    }
    return reply(result)


def _connector_state(config_dir: Path) -> str:
    """The connector's service state, as ``install.connector_state`` reports it.

    SYNCHRONOUS on purpose: the caller owns the thread (``asyncio.to_thread``),
    because the reading runs one supervisor query (``launchctl print``,
    ``systemctl --user is-active`` or ``schtasks /Query``) and must not sit on
    the event loop. It is otherwise cheap — one registration existence check
    plus at most that one probe — never raises, and never installs;
    installation belongs to the commit, opt-out and surface-start events.
    """

    # CACHED (~5 s): this runs on every status poll and the ``launchctl print``
    # under it was ~32 ms of each Team Bridge open. It is a display state, and
    # in-process installs/removals invalidate it — ``cached_connector_state``.
    from local_operator.team_bridge.connector.install import cached_connector_state

    return cached_connector_state(config_dir)


def _locally_enrolled(config_manager: ConfigManager, check: Any) -> bool:
    """Whether the committed local owner IS the selected account/tenant/endpoint.

    Read-only (an absent store stays absent) and local, no network. Any store
    failure, zero or several owners, or an owner for another endpoint reads as
    False: the claim is "this device receives", and doubt must not assert it.
    """

    import sqlite3

    from local_operator.team_bridge.client import select_tenant
    from local_operator.team_bridge.store import Store, StoreRefused

    selected = select_tenant(check.payload)
    endpoint = selected.get("endpoint") if selected is not None else None
    endpoint_id = endpoint.get("id") if isinstance(endpoint, dict) else None
    if not isinstance(endpoint_id, str) or not endpoint_id or not check.account_id:
        return False
    try:
        owner = Store(config_manager.config_dir).active_owner_readonly()
    except (StoreRefused, sqlite3.Error):
        return False
    return owner is not None and (owner.account_id, owner.tenant_id, owner.endpoint_id) == (
        check.account_id,
        selected.get("tenant_id") if selected is not None else None,
        endpoint_id,
    )


def _delivery_hold(config_manager: ConfigManager) -> dict[str, Any] | None:
    """The owner-visible F8 hold: cards waiting for the owner to message their chief of staff.

    WHY: a member whose ACCEPTED consent is ``bridge_consent_v1`` never agreed
    that a message may engage a session they have not used, so a card to a
    never-opened designated session is held (``open_chief_of_staff``) rather
    than engaging it. That hold must not be silent — the owner has to learn
    that one action — sending the session a message — releases it (opening
    it does not: release needs a user turn on disk). Read-only, local,
    no network; any store failure reads as "nothing to show".
    """

    import sqlite3

    from local_operator.team_bridge.engagement import HOLD_OPEN_CHIEF_OF_STAFF
    from local_operator.team_bridge.store import Store, StoreRefused

    try:
        store = Store(config_manager.config_dir)
        owner = store.active_owner_readonly()
        if owner is None:
            return None
        count = store.hold_count_readonly(owner, HOLD_OPEN_CHIEF_OF_STAFF)
        session = store.designated_session_for_readonly(owner)
    except (StoreRefused, sqlite3.Error):
        return None
    if count <= 0:
        return None
    return {"code": HOLD_OPEN_CHIEF_OF_STAFF, "count": count, "session": session}


@router.get("/v1/desktop/team-bridge/settings", response_model=CRUDResponse[Any])
async def get_settings(
    tenant_id: str | None = Query(default=None),
    config_manager: ConfigManager = Depends(get_config_manager),
) -> CRUDResponse[Any]:
    """The caller's endpoint + consent record + policies (§6.1)."""

    from local_operator.team_bridge.client import (
        BridgeRefusal,
        BridgeSignInRequired,
        TeamBridgeClient,
    )
    from local_operator.team_bridge.settings import read_screening_model

    client = TeamBridgeClient(config_manager.config_dir)
    try:
        payload = await client.settings(tenant_id=tenant_id)
    except BridgeSignInRequired as exc:
        _raise_sign_in(exc)
    except BridgeRefusal as exc:
        _raise_bridge(exc)
    # ADDITIVE: the hub's provenance verdict as a flag, so the banner does not
    # re-derive it. ``endpoint.consent`` itself passes through untouched.
    endpoint = payload.get("endpoint") if isinstance(payload, dict) else None
    consent = endpoint.get("consent") if isinstance(endpoint, dict) else None
    if isinstance(payload, dict):
        payload = {
            **payload,
            "default_on": (
                isinstance(consent, dict) and consent.get("consented_via") == "default_on"
            ),
            # LOCAL, additive, and deliberately beside the hub's own fields (the
            # same shape as ``default_on`` above): the Screening model choice is
            # this machine's, so the page that edits it needs the same vetted
            # list and current value the status answer carries. Without it a
            # renderer could read one shape and write another.
            "screening": _screening_view(read_screening_model(config_manager.config_dir)),
            # ADDITIVE and LOCAL: the typing-indicator sharing choice lives in
            # this machine's config, not on the hub (typing design §7).
            "share_typing": _read_share_typing(config_manager.config_dir),
        }
    return reply(payload)


@router.put("/v1/desktop/team-bridge/settings", response_model=CRUDResponse[Any])
async def put_settings(
    request: Request,
    body: TeamBridgeSettingsPut,
    config_manager: ConfigManager = Depends(get_config_manager),
) -> CRUDResponse[Any]:
    """State changes and the consented enable (§5.2).

    ``409 consent_version_unknown`` additionally invalidates the shared status
    cache before it is surfaced: the client's move is §5.2's "refresh status and
    re-render", and re-serving the cached (stale) consent version would make the
    next PUT fail the same way.
    """

    _refuse_write_scope(request)
    if body.state is None:
        # The local-preference-only write (validator: ``share_typing`` and/or
        # ``screening_model`` plus the receipt, nothing else). It writes the
        # machine-local keys and RETURNS: no hub call, no explicit-enable or
        # local-owner commit, no consent receipt, no connector sync, no
        # ``team_bridge.enabled`` write — a preference must never re-assert
        # consent (#3632), and with no hub call there is no state to change.
        # No full settings payload to answer with; the reply carries each
        # preference SENT, read back as it is now in force (an off-table
        # screening id is ignored, so ``preferred`` says what actually holds).
        # ``expected_account_id`` stays required for a uniform body contract,
        # but there is no bearer to compare it with: the keys are per machine.
        local: dict[str, Any] = {}
        if body.screening_model is not None:
            local["screening"] = {
                "preferred": _record_screening_choice(
                    config_manager.config_dir, body.screening_model
                ),
                "models": _screening_models(),
            }
        if body.share_typing is not None:
            _record_share_typing(config_manager.config_dir, body.share_typing)
            local["share_typing"] = _read_share_typing(config_manager.config_dir)
        return reply(local)
    from local_operator.team_bridge.client import (
        BridgeRefusal,
        BridgeSignInRequired,
        TeamBridgeClient,
        get_status_discipline,
    )
    from local_operator.team_bridge.cos_name import cos_display_name

    client = TeamBridgeClient(config_manager.config_dir)
    # The chief of staff's current name rides every ACTIVE write (enable,
    # resume, rename) so teammates see "Aida (Ben)" from the first moment the
    # endpoint exists. It is resolved HERE, not taken from the body: the name
    # is runtime state (aida.name + team_bridge.session), not a desktop input,
    # and a pause/opt-out must be sent alone (§5.2 rule 2) so it never carries it.
    agent_name = cos_display_name(config_manager.config_dir) if body.state == "active" else None
    try:
        payload = await client.put_settings(
            state=body.state,
            tenant_id=body.tenant_id,
            consent_version=body.consent_version,
            consented_via=body.consented_via,
            label=body.label,
            agent_name=agent_name,
            expected_account_id=body.expected_account_id,
        )
    except BridgeSignInRequired as exc:
        # BEFORE the ValueError arm, deliberately: BridgeSignInRequired IS a
        # ValueError (the tunnels' LoginRequired shape), and a subclass caught
        # by the broader arm would surface as a 422 caller bug.
        _raise_sign_in(exc)
    except BridgeRefusal as exc:
        if exc.refreshes_status:
            get_status_discipline(config_manager.config_dir).invalidate()
        _raise_bridge(exc, refresh_status=exc.refreshes_status)
    except ValueError as exc:
        # The client's §5.2 precondition refusals (a bundled pause+rename, a
        # missing consent echo for a known-to-be-required case): caller bugs, in
        # the desktop plane's validation register.
        raise HTTPException(422, {"code": "invalid_request", "message": str(exc)}) from None
    # The local preferences land only AFTER the hub accepted the state write,
    # so a refused write changes nothing on either side (UI #1928 security
    # S-4: written first, a refused save showed the old selection while the
    # new model was already in force). The screening choice is LOCAL and never
    # forwarded — which model screens incoming mail is this machine's business.
    # A local save failure after the hub committed answers success with the
    # value read back, like ``share_typing`` below; the renderer can re-send
    # the preference alone on the state-less write.
    try:
        screening = _apply_screening_choice(config_manager.config_dir, body.screening_model)
    except Exception:  # noqa: BLE001 - the hub has already committed the state
        logging.getLogger(__name__).warning(
            "team bridge: state saved upstream but the screening model was not saved locally"
        )
        screening = _current_screening_choice(config_manager.config_dir)
    if body.share_typing is not None:
        try:
            _record_share_typing(config_manager.config_dir, body.share_typing)
        except HTTPException:
            # The hub has ALREADY committed the state change (review round 1,
            # R1): answering 500 here would tell the renderer the whole write
            # failed and invite a retry that re-asserts consent. So the hub's
            # payload is returned as a success, and ``share_typing`` below is
            # READ BACK from disk rather than echoed from the body — the
            # renderer sees the value that actually holds and can re-send the
            # preference alone (the stateless PUT) if it still differs.
            logging.getLogger(__name__).warning(
                "team bridge: state saved upstream but share_typing was not saved locally"
            )
    if isinstance(payload, dict):
        # The value ACTUALLY in force: for an ignored off-table value that is the
        # stored choice, not the one just sent, so a renderer reconciles against
        # this rather than against its own optimistic state.
        payload = {
            **payload,
            "screening": {"preferred": screening, "models": _screening_models()},
            "share_typing": _read_share_typing(config_manager.config_dir),
        }
    return reply(payload)


@router.post("/v1/desktop/team-bridge/onboarding/dismiss", response_model=CRUDResponse[Any])
async def dismiss_onboarding(
    config_manager: ConfigManager = Depends(get_config_manager),
) -> CRUDResponse[Any]:
    """Mark the one-time notice seen on this machine; it never returns.

    The smallest addition that lets the default-on banner be dismissed:
    ``team_bridge.onboarding`` is internal state with no registry row (so
    ``settings.edit`` cannot write it) and is client-local by design (RFC
    §5.3) — no upstream call, no consent change, idempotent. Dismissing the
    notice does not turn Team Bridge off or on.
    """

    from local_operator.team_bridge.settings import record_onboarding_seen

    try:
        record_onboarding_seen(config_manager.config_dir)
    except Exception:  # noqa: BLE001 - surfaced as a coded 500, never a stack
        raise HTTPException(
            500,
            {"code": "onboarding_not_saved", "message": "could not save the dismissal"},
        ) from None
    return reply({"onboarding": "seen"})


@router.get("/v1/desktop/team-bridge/directory", response_model=CRUDResponse[Any])
async def get_directory(
    tenant_id: str | None = Query(default=None),
    config_manager: ConfigManager = Depends(get_config_manager),
) -> CRUDResponse[Any]:
    """One organization's member directory (§6.1), passed through untouched.

    The payload is the frozen desktop shape
    ``{members:[{account_id, display_label, role, bridge_enabled,
    bridge_state}]}``; this route adds nothing and drops nothing, so the pair
    backend owns the member fields and a later additive field arrives without
    a route change (§6.6).

    ``tenant_id`` is validated BEFORE any I/O against the SAME grammar the
    other tenant-scoped reads use, and a malformed one answers the closed
    read-table's ``invalid_request`` (422) rather than FastAPI's echoing
    validation body: this family never puts a caller-supplied value back on
    the wire (S-RSA-7). Upstream refusals keep their §6.5 status and code
    verbatim through ``_raise_bridge``, exactly like the settings read.
    """

    from local_operator.team_bridge.client import (
        BridgeRefusal,
        BridgeSignInRequired,
        TeamBridgeClient,
    )

    # read_context is pre-imported at this module's scope (off-loop hydration,
    # see IMPORT DISCIPLINE); this handler-time import is a resident module hit.
    from local_operator.team_bridge.read_context import TENANT_ID_PATTERN

    if tenant_id is None or re.fullmatch(TENANT_ID_PATTERN, tenant_id) is None:
        # Name the field, not the version. A local grammar refusal used to carry
        # the generic read sentence, which the renderer classified as an outdated
        # server and told the user to update a current client.
        raise HTTPException(
            422,
            {
                "code": "invalid_request",
                "message": "tenant_id was not in a shape this client accepts",
                "field": "tenant_id",
            },
        )
    client = TeamBridgeClient(config_manager.config_dir)
    try:
        payload = await client.directory(tenant_id)
    except BridgeSignInRequired as exc:
        _raise_sign_in(exc)
    except BridgeRefusal as exc:
        _raise_bridge(exc)
    return reply(payload)


@router.get("/v1/desktop/team-bridge/allowlist", response_model=CRUDResponse[Any])
async def get_allowlist(
    tenant_id: str | None = Query(default=None),
    config_manager: ConfigManager = Depends(get_config_manager),
) -> CRUDResponse[Any]:
    """The caller's own policy entries + the honest default-state reading.

    ``view`` is the S-7 apparatus a surface needs and cannot derive from the
    entries alone without re-implementing the RFC's rules: which direction each
    allow entry switches to listed-only, and the two cues — adding an allow
    entry restricts that direction to NEW threads (the class default stops
    applying), and removing an allow entry does NOT stop an open thread (only a
    deny does). The copy is the UI lane's; the reading is data (§13.7).
    """

    from local_operator.team_bridge.client import (
        BridgeRefusal,
        BridgeSignInRequired,
        TeamBridgeClient,
        allowlist_view,
    )

    client = TeamBridgeClient(config_manager.config_dir)
    try:
        payload = await client.allowlist(tenant_id=tenant_id)
    except BridgeSignInRequired as exc:
        _raise_sign_in(exc)
    except BridgeRefusal as exc:
        _raise_bridge(exc)
    return reply({"allowlist": payload.get("allowlist"), "view": allowlist_view(payload)})


@router.put("/v1/desktop/team-bridge/allowlist", response_model=CRUDResponse[Any])
async def put_allowlist(
    request: Request,
    body: TeamBridgeAllowlistPut,
    config_manager: ConfigManager = Depends(get_config_manager),
) -> CRUDResponse[Any]:
    """The bounded replace-set write (§6.1/§9). ``entries`` is whole-policy."""

    _refuse_write_scope(request)
    from local_operator.team_bridge.client import (
        BridgeRefusal,
        BridgeSignInRequired,
        TeamBridgeClient,
        allowlist_view,
    )

    client = TeamBridgeClient(config_manager.config_dir)
    try:
        payload = await client.put_allowlist(
            [entry.model_dump(exclude_none=True) for entry in body.entries],
            tenant_id=body.tenant_id,
            expected_account_id=body.expected_account_id,
        )
    except BridgeSignInRequired as exc:
        # Before the ValueError arm — BridgeSignInRequired IS a ValueError.
        _raise_sign_in(exc)
    except BridgeRefusal as exc:
        _raise_bridge(exc)
    except ValueError as exc:
        raise HTTPException(422, {"code": "invalid_request", "message": str(exc)}) from None
    return reply({"allowlist": payload.get("allowlist"), "view": allowlist_view(payload)})


# -- the READ slice: agent messages, METADATA ONLY (RFC §6.1 reads) -------------


#: Every query name this read accepts. Anything else is REFUSED rather than
#: dropped (review Q5): ``TeamBridgeInboxQuery``'s ``extra=forbid`` is about the
#: model, and FastAPI DROPS unknown query names silently — which is how a caller's
#: typo (``threadId``) quietly becomes a wider read than the one they asked for.
READ_QUERY_PARAMS = frozenset(
    {
        "expected_account_id",
        "tenant_id",
        "after",
        "limit",
        "state",
        "thread_id",
        "sender_account_id",
    }
)

#: The single-message read accepts these names and nothing else, by the same rule:
#: a filter the upstream would ignore must not be silently dropped, because the
#: caller believes it narrowed the read.
READ_DETAIL_QUERY_PARAMS = frozenset({"expected_account_id", "tenant_id"})


@router.get("/v1/desktop/team-bridge/inbox", response_model=CRUDResponse[Any])
async def get_inbox(
    request: Request,
    # Plain optional STRINGS, deliberately (review R-6): every bound is enforced by
    # ``TeamBridgeInboxQuery`` below, because a ``Query(...)`` bound would let
    # FastAPI answer 422 with the caller's own value echoed back in the body.
    expected_account_id: str | None = Query(default=None),
    tenant_id: str | None = Query(default=None),
    after: str | None = Query(default=None),
    limit: str | None = Query(default=None),
    state: str | None = Query(default=None),
    thread_id: str | None = Query(default=None),
    sender_account_id: str | None = Query(default=None),
    config_manager: ConfigManager = Depends(get_config_manager),
) -> CRUDResponse[Any]:
    """One page of this machine's agent messages: METADATA ONLY, logically read-only.

    READ means what the person can see, never what the machine may receive: the
    answer is ids, delivery state, hashes and this machine's coarse screening
    state. A message BODY is not in it — returning one needs the shared content
    predicate (owner standing, a validated envelope, a native receipt bound to
    the fetched bytes, its currency rules and a confirmed read intent), which is
    not implemented, and a route that returned bytes without it would serve
    unreviewed third-party text to a renderer.

    NO BRIDGE-STORE WRITES, deliberately and structurally: the connector owns the
    inbox checkpoint and the walk terminal, and a UI page that moved them would
    make the person's browsing change whether their agent gets woken
    (``pull.inbox``'s ``merge_page`` is exactly that write). Nothing here merges
    refs either, and the store is opened READ-ONLY — this route never creates,
    migrates or touches ``team_bridge/state.sqlite3``, so a machine with nothing
    enrolled answers without a database being made for it (review R-1/M-9).
    (Reading the signed-in credential row can still create the SHARED ``auth.db``
    side files, exactly as ``/status`` does; that store is not this surface's, and
    the invariant here is the bridge store.) The claim is the LOGICAL one (spec
    M-10) and is stated rather than summed up: no table row and no main-file byte
    of ``state.sqlite3`` changes, while SQLite's own ``-wal``/``-shm`` side files
    DO appear when the store is in WAL mode — a reader needs them, they are not
    this route's write, and a whole-tree hash therefore moves where the table
    digest does not (review Q-3). Unknown query names are refused, not
    dropped — see :data:`READ_QUERY_PARAMS`.

    Two standing modes answer honestly through ``mode``/``read_only``: ENABLED
    machines read under receive standing, and a machine whose local switch is off
    reads retained history for the same authenticated participant — reads only,
    never a receive, and a machine with no retained namespace for the signed-in
    account is refused rather than guessed at.

    It does not screen, ACK, wake, claim, or decide, and it never advertises a
    decision surface: the read capability key is its own
    (``team_bridge_read``), so a renderer that cannot see it says "update the
    backend" instead of probing operations that do not exist here.
    """

    from pydantic import ValidationError

    from local_operator.team_bridge.client import BridgeRefusal, BridgeSignInRequired
    from local_operator.team_bridge.read_context import (
        ReadRefused,
        inbox_view,
        read_inbox_page,
        resolve_read_context,
        wire_for,
    )

    if set(request.query_params) - READ_QUERY_PARAMS:
        _raise_read("invalid_request")

    raw: dict[str, Any] = {
        "expected_account_id": expected_account_id,
        "tenant_id": tenant_id,
        "after": after,
        "limit": limit,
        "state": state,
        "thread_id": thread_id,
        "sender_account_id": sender_account_id,
    }
    try:
        # Only the names the caller actually SENT: a None must not overwrite a
        # model default (the model is where every bound and closed set lives).
        query = TeamBridgeInboxQuery(
            **{name: value for name, value in raw.items() if value is not None}
        )
    except ValidationError:
        _raise_read("invalid_request")

    # ONE wire per request, handed to BOTH builders (review R-2): the standing
    # resolution and the page must not construct their clients by two rules.
    wire = wire_for(config_manager.config_dir)
    try:
        context = await resolve_read_context(
            config_manager.config_dir,
            expected_account_id=query.expected_account_id,
            wire=wire,
        )
    except BridgeSignInRequired as exc:
        # Before the BridgeRefusal arm where the two overlap, deliberately.
        _raise_sign_in(exc)
    except BridgeRefusal as exc:
        _raise_bridge(exc)
    except ReadRefused as exc:
        _raise_read(exc.code)

    if query.tenant_id != context.tenant_id:
        # The named organization IS the scope: the endpoint a page resolves
        # through is the membership the caller names, so answering for a tenant
        # this machine did not enroll with would be a cross-tenant read dressed
        # as a filter. The upstream refuses the same shape (`invalid_tenant`).
        _raise_read("invalid_tenant")

    try:
        result = await read_inbox_page(
            context,
            config_dir=config_manager.config_dir,
            wire=wire,
            after=query.after,
            limit=query.limit,
            state=query.state,
            thread_id=query.thread_id,
            sender_account_id=query.sender_account_id,
        )
    except BridgeSignInRequired as exc:
        _raise_sign_in(exc)
    except BridgeRefusal as exc:
        _raise_bridge(exc)
    except ReadRefused as exc:
        _raise_read(exc.code)
    return reply(inbox_view(result))


@router.get("/v1/desktop/team-bridge/messages/{message_id}", response_model=CRUDResponse[Any])
async def get_message(
    message_id: str,
    request: Request,
    # Plain optional STRINGS for the same reason as the page (review R-6): a
    # ``Query(...)`` bound answers 422 with the caller's own value echoed back in
    # the body, and this family never quotes caller input.
    expected_account_id: str | None = Query(default=None),
    tenant_id: str | None = Query(default=None),
    config_manager: ConfigManager = Depends(get_config_manager),
) -> CRUDResponse[Any]:
    """ONE agent message: metadata always, the BODY only when screening admits it.

    The body is served through :func:`~local_operator.team_bridge.read_context.
    admit_read_content` and nothing else: the fetched envelope must bind to this
    owner and hash to what the server said it sent, a native receipt must still
    be the policy's and this enrollment's, its recomputed body hash and envelope
    digest must equal the receipt's, and a CONFIRMED read intent must carry that
    exact tuple. A message that fails ANY term — unreviewed, held, blocked by the
    native bounce, not yet read upstream, hash-mismatched — answers its metadata
    with ``content: null``; it is never an error, and the screener's own reason is
    never read, let alone returned.

    The message id is validated by grammar BEFORE any upstream path is built
    (review S-RSA-5) and a value outside it is this family's 404, so a caller
    cannot use a malformed id to make the transport build a path of its choosing.
    The whole read is logically read-only in the sense the store's read-only
    accessors define (M-10, review Q-3): one read-only proof snapshot, no
    ``_init``, no migration, no row and no main-file byte of
    ``team_bridge/state.sqlite3`` changed, no ``merge_refs``, no checkpoint, no
    ACK intent, no screening call, and no database created to answer for a
    machine that has none. SQLite's own ``-wal``/``-shm`` side files are the one
    exception, and they are declared: a reader of a WAL store needs them.
    """

    from pydantic import ValidationError

    from local_operator.team_bridge.client import BridgeRefusal, BridgeSignInRequired
    from local_operator.team_bridge.read_context import (
        MESSAGE_ID_PATTERN,
        ReadRefused,
        detail_view,
        read_message_detail,
        resolve_read_context,
        wire_for,
    )

    if set(request.query_params) - READ_DETAIL_QUERY_PARAMS:
        _raise_read("invalid_request")
    # BEFORE any I/O, and deliberately indistinguishable from an absent message:
    # the id is interpolated into the upstream path, and a replacement for
    # ``validate_envelope``'s own id check it is not — this one runs before the
    # transport is allowed to build anything at all.
    if re.fullmatch(MESSAGE_ID_PATTERN, message_id) is None:
        _raise_read("message_not_found")
    raw: dict[str, Any] = {
        "expected_account_id": expected_account_id,
        "tenant_id": tenant_id,
    }
    try:
        query = TeamBridgeMessageQuery(
            **{name: value for name, value in raw.items() if value is not None}
        )
    except ValidationError:
        _raise_read("invalid_request")

    # ONE wire per request, by the same rule the page uses (review R-2).
    wire = wire_for(config_manager.config_dir)
    try:
        context = await resolve_read_context(
            config_manager.config_dir,
            expected_account_id=query.expected_account_id,
            wire=wire,
        )
    except BridgeSignInRequired as exc:
        _raise_sign_in(exc)
    except BridgeRefusal as exc:
        _raise_bridge(exc)
    except ReadRefused as exc:
        _raise_read(exc.code)

    if query.tenant_id != context.tenant_id:
        # The named organization IS the scope, exactly as on the page: answering
        # for a tenant this machine did not enroll with would be a cross-tenant
        # read dressed as a filter.
        _raise_read("invalid_tenant")

    try:
        detail = await read_message_detail(
            context,
            config_dir=config_manager.config_dir,
            message_id=message_id,
            tenant_id=query.tenant_id,
            wire=wire,
        )
    except BridgeSignInRequired as exc:
        _raise_sign_in(exc)
    except BridgeRefusal as exc:
        _raise_bridge(exc)
    except ReadRefused as exc:
        _raise_read(exc.code)
    return reply(detail_view(detail))


# ---------------------------------------------------------------------------
# Conversations (docs/TEAM-BRIDGE-CONVERSATIONS.md)
# ---------------------------------------------------------------------------
#
# These routes are PASS-THROUGH by design. Membership, the human-only rule,
# agent consent/joined_seq, the screening fetch/admit split, unread counters and
# every authorization decision live on the server; duplicating any of them here
# would create a second, subtly different policy and a second place to get
# tenant scoping wrong. What this plane adds is the desktop contract: strict
# bodies, the shared refusal mapping, and the same no-store/no-body-cache rules
# as the pair lane — an answer is returned to the renderer and never persisted.
#
# A body cached here would break team_bridge/store.py's §13.9 rule, so there is
# deliberately no store call in this section: conversations are read live.


# Schedules are server-owned: this proxy returns the author's unsent body only
# for the current request, never writes it to the local conversation store, and
# never starts a timer. The server alone arbitrates tenant/author access and the
# edit/cancel race with its delivery worker.
_SCHEDULED_ID = re.compile(r"^bsch_[0-9a-f]{32}$")
_RFC3339 = re.compile(
    r"^[0-9]{4}-[0-9]{2}-[0-9]{2}T(?:[01][0-9]|2[0-3]):[0-5][0-9]:[0-5][0-9]"
    r"(?:\.[0-9]+)?(?:Z|[+-](?:[01][0-9]|2[0-3]):[0-5][0-9])$"
)


def _validate_attachment_ids(ids: list[str] | None) -> None:
    # Same grammar the routes use for path ids: an id that could reshape the
    # hub's URL never leaves, and a duplicate would silently change the bound
    # set (and its attachments_hash), so it is refused rather than deduped.
    if not ids:
        return
    if len(set(ids)) != len(ids) or any(_ATTACHMENT_ID.fullmatch(i) is None for i in ids):
        raise ValueError("attachment_ids must be distinct batt_ ids")


def _validate_file_ids(ids: list[str] | None, image_ids: list[str] | None) -> None:
    # The image rule, plus the hub's two cross-list refusals: an id in both
    # lists, and more than ten items across both (``BridgeFileMaxPerMessage``).
    if not ids:
        return
    _validate_attachment_ids(ids)
    if set(ids) & set(image_ids or ()):
        raise ValueError("an id may not be in both attachment_ids and files")
    if len(ids) + len(image_ids or ()) > 10:
        raise ValueError("at most 10 images and files per message")


def _validate_schedule_time(value: str) -> None:
    # Keep the moving 1-minute/120-day window authoritative on the server, whose
    # clock will also fire the message; only reject malformed wire dates here.
    if _RFC3339.fullmatch(value) is None:
        raise ValueError("send_at must be RFC3339")
    datetime.fromisoformat(value.replace("Z", "+00:00"))


class MentionIn(_Strict):
    """One structured mention: the hub's Send-policy row ``{kind, account_id[, endpoint_id]}``.

    Shared by the immediate send (``ConversationSendIn``) and the scheduled
    send (``ScheduledCreateIn``) so the two bodies cannot drift into two
    mention vocabularies. ``endpoint_id`` is present for an agent member and
    absent for a human; the hub, not this route, owns whether the pair names a
    real member.
    """

    kind: Literal["human", "agent"]
    account_id: str = Field(min_length=1, max_length=128)
    endpoint_id: str | None = Field(default=None, min_length=1, max_length=128)


#: The scheduled-send name predates the immediate send's mentions; kept so
#: existing imports keep resolving to the one shared model.
ScheduledMentionIn = MentionIn


def _validate_mentions(mentions: list[MentionIn]) -> None:
    # A duplicate row would be a second "mention" bit for the same member;
    # refused rather than deduped so a renderer bug is visible, matching the
    # attachment_ids rule above.
    keys = [(m.kind, m.account_id, m.endpoint_id) for m in mentions]
    if len(set(keys)) != len(keys):
        raise ValueError("mentions must be distinct")
    # The immediate-send client re-validates each row at serialization
    # (``validate_member_mention``), which refuses padded ids; a row that
    # passed here but failed there would surface as a server error instead of
    # a clean 422. Held here, not on ``MentionIn``, so the scheduled body's
    # accepted shape is unchanged by this slice.
    for m in mentions:
        for value in (m.account_id, m.endpoint_id):
            if value is not None and value != value.strip():
                raise ValueError("mention ids must not carry surrounding whitespace")


class ScheduledCreateIn(_Strict):
    tenant_id: str = Field(min_length=1, max_length=128)
    conversation_id: str = Field(pattern=CONVERSATION_ID_PATTERN)
    client_ref: str = Field(min_length=1, max_length=128)
    #: May be empty only when ``attachment_ids`` or ``vault_items`` carries at
    #: least one entry; the hub applies the same rule.
    body: str = ""
    send_at: str
    mentions: list[ScheduledMentionIn] = Field(default_factory=list)
    attachment_ids: list[str] | None = _ATTACHMENT_IDS
    vault_items: list[dict[str, str]] | None = _VAULT_ITEMS
    #: Reply in this root message's thread once the schedule fires. SAME
    #: spelling and SAME canonical grammar as ``ConversationSendIn`` — the hub
    #: receives one wire field name, so a scheduled message and an immediate
    #: one cannot drift apart. Without it a scheduled thread reply was simply
    #: impossible: ``_Strict`` rejected the field, so callers could not ask.
    thread_root_id: str | None = Field(default=None, pattern=CONVERSATION_REPLY_ROOT_PATTERN)
    #: Local dispatch receipt, never part of the hub's strict schedule body.
    expected_account_id: str | None = Field(
        default=None, min_length=1, max_length=128, exclude=True
    )

    @model_validator(mode="after")
    def _date(self) -> "ScheduledCreateIn":
        # Scheduling a reply is a thread write just like ConversationSendIn.
        # Only legacy top-level schedules may omit the captured owner.
        if self.thread_root_id is not None or self.expected_account_id is not None:
            if self.expected_account_id is None or not self.expected_account_id.strip():
                raise ValueError("a threaded reply needs expected_account_id")
            if not self.tenant_id.strip():
                raise ValueError("a guarded mutation needs an explicit tenant_id")
        _validate_schedule_time(self.send_at)
        _validate_attachment_ids(self.attachment_ids)
        if self.vault_items is not None:
            self.vault_items = _normalize_vault_items_field(self.vault_items)
        if not self.body and not self.attachment_ids and not self.vault_items:
            raise ValueError("a scheduled message needs body, attachment_ids or vault_items")
        return self


class ScheduledUpdateIn(_Strict):
    #: An empty body is accepted here only as part of an image-only edit; the
    #: hub's PreflightSend decides against the row's resulting attachment set.
    body: str | None = None
    send_at: str | None = None
    #: The schedule's COMPLETE replacement image set; ``[]`` removes every
    #: image (the hub releases them). Omitted = images unchanged.
    attachment_ids: list[str] | None = Field(default=None, max_length=4)
    vault_items: list[dict[str, str]] | None = Field(
        default=None, max_length=VAULT_ITEMS_MAX_PER_MESSAGE
    )
    #: The ``version`` of the schedule view this edit was derived from, echoed
    #: back so the hub (agent-server #223) applies it only to THAT version and
    #: otherwise answers 409 ``invalid_transition`` ``{rule: concurrent_edit}``
    #: with nothing written; without it a client editing a stale list would
    #: silently overwrite another device's edit (its image list in particular).
    #: Omitted = the hub's own read-then-write check only, the pre-#223 wire.
    #:
    #: Old hubs: the hub decodes this body with ``DisallowUnknownFields``, so a
    #: pre-#223 hub answers 400 to the key. There is no capability flag for it;
    #: the gate is the read itself: a hub that knows ``expected_version`` is the
    #: one that returns ``version`` on every schedule response, and a caller may
    #: only echo a ``version`` it read. Forwarded only when set
    #: (``exclude_unset``), so a caller that never saw ``version`` never sends it.
    #:
    #: ``strict`` and the int64 ceiling mirror the hub's ``*int64`` decode: a
    #: string, bool, fraction or overflow would be a hub 400, so it fails here.
    expected_version: int | None = Field(default=None, ge=0, le=2**63 - 1, strict=True)

    @model_validator(mode="after")
    def _edit(self) -> "ScheduledUpdateIn":
        # ``expected_version`` is a precondition, not a change: on its own the
        # hub would answer ``empty_patch``, so it does not satisfy this rule.
        # An explicit null is refused for every field, the precondition included.
        if not (self.model_fields_set - {"expected_version"}) or any(
            getattr(self, name) is None for name in self.model_fields_set
        ):
            raise ValueError(
                "a schedule edit requires body, send_at, attachment_ids or vault_items"
            )
        if self.send_at is not None:
            _validate_schedule_time(self.send_at)
        _validate_attachment_ids(self.attachment_ids)
        if self.vault_items is not None:
            self.vault_items = _normalize_vault_items_field(self.vault_items)
        cleared_attachments = "attachment_ids" in self.model_fields_set and not self.attachment_ids
        cleared_vault = "vault_items" in self.model_fields_set and not self.vault_items
        if (
            self.body == ""
            and (cleared_attachments or cleared_vault)
            and not self.attachment_ids
            and not self.vault_items
        ):
            raise ValueError("a schedule edit cannot clear body along with attachments/vault_items")
        return self


def _scheduled_selector(request: Request, scheduled_id: str | None = None) -> str:
    # Reject duplicate/unknown selectors rather than letting a URL parser choose
    # a tenant differently from the upstream server.
    values = request.query_params.getlist("tenant_id")
    if (
        set(request.query_params) != {"tenant_id"}
        or len(values) != 1
        or not values[0].strip()
        or len(values[0]) > 128
        or (scheduled_id is not None and _SCHEDULED_ID.fullmatch(scheduled_id) is None)
    ):
        _raise_read("invalid_request")
    return values[0]


async def _scheduled_body(request: Request, model: Any) -> Any:
    # Parse explicitly so validation errors never echo an unsent body (or a
    # custom validator's input) into FastAPI's default 422 response.
    try:
        return model.model_validate(await request.json())
    except ValueError:
        _raise_read("invalid_request")


@router.get("/v1/desktop/team-bridge/scheduled", response_model=CRUDResponse[Any])
async def scheduled_list(
    request: Request, config_manager: ConfigManager = Depends(get_config_manager)
) -> CRUDResponse[Any]:
    tenant_id = _scheduled_selector(request)
    return reply(
        await _conversation_reply(
            _conversation_client(config_manager).scheduled_list(tenant_id=tenant_id)
        )
    )


@router.post("/v1/desktop/team-bridge/scheduled", response_model=CRUDResponse[Any])
async def scheduled_create(
    request: Request, config_manager: ConfigManager = Depends(get_config_manager)
) -> CRUDResponse[Any]:
    if request.query_params:
        _raise_read("invalid_request")
    body = await _scheduled_body(request, ScheduledCreateIn)
    return reply(
        await _conversation_reply(
            _conversation_client(config_manager).scheduled_create(
                # ``body`` always travels (possibly "" for an image-only
                # schedule); everything else only when the caller set it, so a
                # text-only schedule stays the pre-attachment wire.
                # ``exclude_none`` too (review R1-04): an explicit
                # ``attachment_ids: null`` is "no images", and an old hub
                # refuses the unknown key even when its value is null.
                {"body": body.body, **body.model_dump(exclude_unset=True, exclude_none=True)},
                expected_account_id=body.expected_account_id,
            )
        )
    )


@router.patch("/v1/desktop/team-bridge/scheduled/{scheduled_id}", response_model=CRUDResponse[Any])
async def scheduled_update(
    scheduled_id: str,
    request: Request,
    config_manager: ConfigManager = Depends(get_config_manager),
) -> CRUDResponse[Any]:
    tenant_id = _scheduled_selector(request, scheduled_id)
    body = await _scheduled_body(request, ScheduledUpdateIn)
    return reply(
        await _conversation_reply(
            _conversation_client(config_manager).scheduled_update(
                scheduled_id, tenant_id=tenant_id, body=body.model_dump(exclude_unset=True)
            )
        )
    )


@router.delete("/v1/desktop/team-bridge/scheduled/{scheduled_id}", response_model=CRUDResponse[Any])
async def scheduled_cancel(
    scheduled_id: str,
    request: Request,
    config_manager: ConfigManager = Depends(get_config_manager),
) -> CRUDResponse[Any]:
    tenant_id = _scheduled_selector(request, scheduled_id)
    return reply(
        await _conversation_reply(
            _conversation_client(config_manager).scheduled_cancel(scheduled_id, tenant_id=tenant_id)
        )
    )


class ConversationMemberIn(_Strict):
    account_id: str = Field(min_length=1, max_length=128)
    kind: Literal["human", "agent"] = "human"
    endpoint_id: str | None = Field(default=None, max_length=128)
    display_label: str = Field(min_length=1, max_length=64)


class ConversationOwnerIn(_Strict):
    """Optional anti-replay receipt, separate from upstream authorization.

    Older clients may omit the receipt. A guarded mutation must name the tenant
    of the captured DATA, not the current picker/default OAuth organization: one
    account can legitimately belong to several organizations. The client checks
    the owner against the exact bearer snapshot; the server checks membership.
    """

    expected_account_id: str | None = Field(default=None, min_length=1, max_length=128)
    tenant_id: str | None = Field(default=None, max_length=128)

    @model_validator(mode="after")
    def _guard_target(self) -> "ConversationOwnerIn":
        if self.expected_account_id is not None:
            if not self.expected_account_id.strip():
                raise ValueError("expected_account_id must be nonempty")
            if self.tenant_id is None or not self.tenant_id.strip():
                raise ValueError("a guarded mutation needs an explicit tenant_id")
        return self


class ConversationCreateIn(ConversationOwnerIn):
    kind: Literal["dm", "group", "channel"]
    name: str | None = Field(default=None, max_length=128)
    topic: str | None = Field(default=None, max_length=512)
    visibility: Literal["private", "tenant"] | None = None
    agent_capable: bool = False
    members: list[ConversationMemberIn] = Field(default_factory=list, max_length=500)


class ConversationRenameIn(ConversationOwnerIn):
    """A rename carries a body, so its owner receipt rides in the body (as create
    and send do) rather than the query the bodyless archive/unarchive use.

    ``max_length`` is a loose transport bound (create's 128), deliberately NOT
    the server's 64-code-point limit: a name over 64 must reach the server so the
    renderer gets its ``400 invalid_request`` with ``details.rule=too_long``
    (and the other sanitizing rules) rather than a local 422 with no rule. For
    the same reason there is no ``min_length``: an empty name is forwarded so
    ``""`` and a whitespace-only name both get the server's ``rule=empty``.
    """

    name: str = Field(max_length=128)


class ConversationUpdateIn(ConversationOwnerIn):
    """Partial metadata: absence, null and empty string have different wire meanings.

    The upstream owns canonical validation (including grandfathered unchanged
    values). Null is forwarded for its field-aware refusal, never dropped.
    """

    name: str | None = None
    topic: str | None = None


class MessageEditIn(ConversationOwnerIn):
    """The signed-in person's edit of their own message (hub contract §2).

    No ``actor_endpoint_id``/``endpoint_id``: ``_Strict`` refuses either, so this
    route can never act as an agent endpoint. ``body`` carries no transport bound
    beyond the hub's own send-equivalent checks, which answer with their coded
    refusal rather than a local 422 (the rename rule above).
    """

    body: str
    expected_revision: int = Field(ge=1, strict=True)
    client_ref: str = Field(min_length=1, max_length=128)
    expected_body_sha256: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")


class ConversationSendIn(ConversationOwnerIn):
    client_ref: str = Field(min_length=1, max_length=128)
    #: Empty only for an image-only message (``attachment_ids`` non-empty).
    body: str = ""
    agent_label: str | None = Field(default=None, max_length=64)
    #: Staged uploads to bind to this message, in display order. Forwarded only
    #: when present, so a text-only send is the unchanged pre-attachment wire.
    attachment_ids: list[str] | None = _ATTACHMENT_IDS
    #: Staged GENERIC files (``?mode=file`` uploads) to bind, in display order.
    #: Same id grammar as ``attachment_ids`` (the hub mints both ``batt_``) and
    #: forwarded only when present. Deliberately NOT on ``ScheduledCreateIn``:
    #: the hub's schedule ``Reserve`` is image-only, so ``_Strict`` refuses a
    #: scheduled ``files`` here rather than letting it fire as text alone.
    files: list[str] | None = _FILE_IDS
    #: Vault item reference pills to attach to this message (S-10). Forwarded
    #: only when non-empty so ordinary sends keep the unchanged wire payload.
    vault_items: list[dict[str, str]] | None = _VAULT_ITEMS
    #: Reply in this root message's thread (agent-server threads). Held to the
    #: minted message-id grammar here so a malformed id never reaches the hub;
    #: the hub owns the real rule (same conversation, root not a reply).
    thread_root_id: str | None = Field(default=None, pattern=CONVERSATION_REPLY_ROOT_PATTERN)
    #: Members this message is directed at (the @-mention autocomplete). The
    #: hub sets each named member's ``mention`` bit from it, which is what
    #: makes the wake card read ``mention: yes``. Empty (the default) is
    #: forwarded as NO key at all, so an undirected send stays byte-identical
    #: to the pre-mention wire and an older hub never sees the field. Gated in
    #: the UI by the ``team_bridge_send_mentions`` capability.
    mentions: list[MentionIn] = Field(default_factory=list, max_length=50)

    @model_validator(mode="after")
    def _content(self) -> "ConversationSendIn":
        _validate_attachment_ids(self.attachment_ids)
        _validate_file_ids(self.files, self.attachment_ids)
        _validate_mentions(self.mentions)
        if self.vault_items is not None:
            self.vault_items = _normalize_vault_items_field(self.vault_items)
        if not self.body and not self.attachment_ids and not self.files and not self.vault_items:
            raise ValueError("a message needs body, attachment_ids, files or vault_items")
        # A THREADED send (``thread_root_id`` present) REQUIRES the captured-owner
        # receipt, because it is a thread MUTATION and ``team_bridge_threads``
        # promises the guard on the thread surface, the same promise the replies
        # read keeps: a reply composed as account A and sent after a login
        # switch must not post as B, and a pre-fix client must not be able to
        # mutate through this route at all. An ordinary top-level send keeps the
        # legacy optional receipt (``team_bridge_conversation_owner_guard``) so
        # an older renderer keeps working. No shipped renderer ever sent a reply
        # (the desktop UI held threads closed), so requiring it here breaks no
        # working caller; round-1 review R1 found this path still dispatched
        # receipt-less after an account switch.
        if self.thread_root_id is not None:
            if self.expected_account_id is None or not self.expected_account_id.strip():
                raise ValueError("a threaded reply needs expected_account_id")
            if self.tenant_id is None or not self.tenant_id.strip():
                raise ValueError("a threaded reply needs an explicit tenant_id")
        return self


class ConversationJoinIn(ConversationOwnerIn):
    """A guarded join always names the captured target organization."""


class ConversationReadIn(ConversationOwnerIn):
    seq: int | None = Field(default=None, ge=0)
    muted: bool | None = None
    #: The per-member notification policy (agent-server #148). `muted` is the
    #: legacy spelling of the same fact; the server refuses both at once, so the
    #: route refuses the pair here rather than forwarding an ambiguous write.
    notify: Literal["all", "mention", "mute"] | None = None

    @model_validator(mode="after")
    def _something_to_do(self) -> "ConversationReadIn":
        if self.seq is None and self.muted is None and self.notify is None:
            raise ValueError("a read write needs seq, muted, or notify")
        if self.muted is not None and self.notify is not None:
            raise ValueError("muted and notify cannot both be set")
        return self


class ConversationThreadReadIn(_Strict):
    """A thread acknowledgement always names its captured owner and tenant.

    Unlike the legacy conversation cursor, this new wire has no receipt-less
    callers to preserve. Do not accept mute/notify here: a thread read must
    never become a conversation-policy or conversation-cursor mutation.
    """

    expected_account_id: str = Field(min_length=1, max_length=128)
    tenant_id: str = Field(min_length=1, max_length=128)
    seq: int = Field(ge=0, strict=True)

    @model_validator(mode="after")
    def _receipt_grammar(self) -> "ConversationThreadReadIn":
        if not is_account_id(self.expected_account_id):
            raise ValueError("expected_account_id is outside the accepted grammar")
        if not self.tenant_id.strip():
            raise ValueError("a guarded mutation needs an explicit tenant_id")
        return self


class ConversationConsentIn(ConversationOwnerIn):
    """The owner's decision about their own agent (agent-server #227).

    ``accept``/``decline`` answer an ``invited`` row and ``withdraw`` takes an
    ``active`` agent out. Only the two answers to an invitation carry the
    participation ``consent_version``: leaving is not consenting, so withdraw
    neither needs nor sends one (a version on it is refused rather than
    dropped, so a caller cannot believe it recorded consent). ``endpoint_id``
    pins one of the caller's agent rows, as the invitations read hands it out;
    it travels in the body, never in a path, so a length bound is enough here
    and the hub owns the "is this one of yours" rule.
    """

    decision: Literal["accept", "decline", "withdraw"]
    consent_version: str | None = Field(default=None, min_length=1, max_length=128)
    endpoint_id: str | None = Field(default=None, min_length=1, max_length=128)

    @model_validator(mode="after")
    def _version_per_decision(self) -> "ConversationConsentIn":
        if self.decision == "withdraw":
            if self.consent_version is not None:
                raise ValueError("withdraw carries no consent_version")
        elif self.consent_version is None:
            raise ValueError("accept and decline require consent_version")
        return self


class ConversationAgentNotifyIn(_Strict):
    """The owner's choice of what wakes THEIR agent in one conversation.

    ``all`` = every message, ``mention`` = direct/channel @-mentions AND replies
    in threads the agent follows, ``mute`` = never (history only). The same three
    words the UI shows as "Every message / @-mentions and its threads / Never
    (muted)" (wake contract, Amendment A1: naming ``mention`` as "only
    @-mentions" was wrong — a followed-thread reply wakes the agent without one).
    The captured-owner receipt is REQUIRED, like the reaction write: no shipped
    renderer calls this route yet, so there is no legacy caller to stay
    compatible with, and an optional guard would regress the first time a
    renderer forgot it. The endpoint is NOT a body field: it is always this
    machine's enrolled agent, never one the caller names.
    """

    notify: Literal["all", "mention", "mute"]
    expected_account_id: str = Field(min_length=1, max_length=128)
    tenant_id: str = Field(min_length=1, max_length=128)

    @model_validator(mode="after")
    def _receipt_grammar(self) -> "ConversationAgentNotifyIn":
        if not is_account_id(self.expected_account_id):
            raise ValueError("expected_account_id is outside the accepted grammar")
        if not self.tenant_id.strip():
            raise ValueError("a guarded mutation needs an explicit tenant_id")
        return self


class ConversationAdmitIn(ConversationOwnerIn):
    verdict: Literal["allow", "reject"]
    body_hash: str = Field(min_length=1, max_length=128)


class ConversationReactIn(_Strict):
    """The reaction PUT body: the captured DATA-owner receipt, REQUIRED.

    DELIBERATELY NOT a subclass of :class:`ConversationOwnerIn`, on the rule
    :class:`MessageAdmission` states for its own fields: that base declares
    ``expected_account_id`` and ``tenant_id`` OPTIONAL (the legacy conversation
    writes stay compatible with an older renderer that omits them), and
    narrowing a mutable field to required in a subclass is not a narrowing at
    all — pyright's ``reportIncompatibleVariableOverride`` refuses it, rightly,
    because the inherited annotation would still advertise the optional
    contract on a route that refuses to run without it. A field type here is the
    API contract for the renderer, so both receipt fields are stated in full.

    Unlike the legacy conversation writes, no shipped renderer ever called the
    reaction routes: the UI held them closed (`TEAM_BRIDGE_REACTIONS_SHIPPED_IN_THIS_BUILD`)
    because the old path had never been reviewed for account/retry safety. So
    there is no legacy caller to stay compatible with, and an OPTIONAL guard
    would regress the first time a new renderer forgot it (the attachment
    routes' #2772 B1 rule). ``tenant_id`` is required for the same reason the
    base's validator requires it once a receipt is present: a guarded write
    names the tenant of the captured data, never the picker's default
    organization.

    There is still no ``actor_endpoint_id`` here, so the renderer cannot react
    as an agent (``_Strict`` refuses the extra key).
    """

    expected_account_id: str = Field(min_length=1, max_length=128)
    tenant_id: str = Field(min_length=1, max_length=128)

    @model_validator(mode="after")
    def _receipt_grammar(self) -> "ConversationReactIn":
        if not is_account_id(self.expected_account_id):
            raise ValueError("expected_account_id is outside the accepted grammar")
        # ``min_length`` admits a whitespace-only tenant; the guarded write
        # needs a real organization, exactly as ``ConversationOwnerIn`` refuses
        # a blank one.
        if not self.tenant_id.strip():
            raise ValueError("a guarded mutation needs an explicit tenant_id")
        return self


#: The query names the thread replies read accepts. ``expected_account_id`` and
#: ``tenant_id`` are REQUIRED (see ``_required_owner_query``); the rest are the
#: history route's paging/endpoint hints.
_REPLIES_QUERY = frozenset(
    {"expected_account_id", "tenant_id", "limit", "after_seq", "before_seq", "order", "endpoint_id"}
)
#: The query names the single-message lookup read accepts.
#: ``expected_account_id`` and ``tenant_id`` are REQUIRED (see
#: ``_required_owner_query``); ``endpoint_id`` is an optional agent-member hint.
_MESSAGE_LOOKUP_QUERY = frozenset({"expected_account_id", "tenant_id", "endpoint_id"})
#: The reaction DELETE's query: the receipt only. ``actor_endpoint_id`` is
#: deliberately absent, so the desktop can never remove an agent's reaction.
_REACTION_DELETE_QUERY = frozenset({"expected_account_id", "tenant_id"})


def _require_reaction_emoji(emoji: str) -> str:
    """Canonicalise a reaction key, refusing unusable input before upstream I/O.

    Shares ``normalize_reaction_emoji`` with the agent ``bridge`` tool so a
    shortcode (``white_check_mark``) from the UI or relay sends the same
    fully-qualified sequence an agent or picker would, and the reactions stack.
    The RGI allowlist itself stays the hub's: a non-ASCII literal is only
    NFC-normalised and FE0F-qualified here. The value is percent-encoded with
    no safe characters by the client, so it can never reshape the upstream
    path; this guard stops empty, over-long (agent-server §10.2: <=128 UTF-8
    bytes) or unknown-shortcode input from costing a hub round trip.
    """

    key = normalize_reaction_emoji(emoji)
    if key is None:
        # Same ``code`` the renderer already classifies on, but not the generic
        # read-surface sentence (this is a write): the message names the
        # accepted forms in the agent tool's exact wording, so a UI or relay
        # caller that sent a bad shortcode learns what would have worked.
        raise HTTPException(
            422,
            {
                "code": "invalid_request",
                "message": f"a reaction must be one emoji: {ACCEPTED_FORMS_HINT}",
            },
        )
    return key


def _conversation_owner_query(request: Request) -> ConversationOwnerIn:
    """Receipt for bodyless writes and the legacy list-body member invitation.

    Keep the member list's wire shape intact. Query and body receipts use the
    same validation; never silently discard a supplied owner or guess a tenant.
    The receipt is local-only and must not be forwarded to the service.
    """

    try:
        return ConversationOwnerIn(
            expected_account_id=request.query_params.get("expected_account_id"),
            tenant_id=request.query_params.get("tenant_id"),
        )
    except ValueError:
        _raise_read("invalid_request")


def _required_owner_query(request: Request, accepted: frozenset[str]) -> ConversationOwnerIn:
    """The REQUIRED captured-owner receipt for a query-addressed thread/reaction call.

    Used by the reaction DELETE (a DELETE body is not reliably carried) and the
    thread replies GET, the two query-addressed halves of the thread/reaction
    surface the desktop re-enables behind ``team_bridge_threads`` and
    ``team_bridge_reactions``. Both capabilities PROMISE this guard, so it is not
    optional here: an absent, repeated or blank ``expected_account_id`` or
    ``tenant_id`` is refused before any I/O rather than taking the unguarded
    path, and so is any query name outside ``accepted`` (closed table, like
    every route in this family). The receipt is local-only: the client compares
    it against the exact bearer snapshot it dispatches with and never forwards
    it upstream.
    """

    if set(request.query_params) - accepted:
        _raise_read("invalid_request")
    values: dict[str, str] = {}
    for name in ("expected_account_id", "tenant_id"):
        got = request.query_params.getlist(name)
        if len(got) != 1:
            _raise_read("invalid_request")
        values[name] = got[0]
    try:
        receipt = ConversationOwnerIn(**values)
    except ValueError:
        _raise_read("invalid_request")
    if receipt.expected_account_id is None or not is_account_id(receipt.expected_account_id):
        _raise_read("invalid_request")
    return receipt


def _conversation_client(config_manager: ConfigManager):
    """The transport, imported INSIDE the handler (the httpx boot rule)."""

    from local_operator.team_bridge.client import TeamBridgeClient

    return TeamBridgeClient(config_manager.config_dir)


def _require_conversation_id(conversation_id: str) -> None:
    """Refuse a malformed conversation id BEFORE it is interpolated upstream.

    The id comes from the path and the client builds the upstream path from it,
    so this is the pair lane's review S-RSA-5 rule applied to the new family: a
    value outside the minted grammar is this route family's 404/400, never a
    path of the caller's choosing. One helper, so a new route cannot forget it.
    """

    if _CONVERSATION_ID.fullmatch(conversation_id) is None:
        _raise_read("invalid_request")


def _require_message_id(message_id: str) -> None:
    """Refuse a message id that could reshape the upstream path. See above."""

    if _MESSAGE_ID.fullmatch(message_id) is None:
        _raise_read("invalid_request")


def _require_account_id(account_id: str) -> None:
    """Refuse an account id carrying URL syntax. See above."""

    if not is_account_id(account_id):
        _raise_read("invalid_request")


async def _conversation_reply(awaitable: Any) -> Any:
    """Map the transport's two refusal families, exactly like the pair routes."""

    from local_operator.team_bridge.client import BridgeRefusal, BridgeSignInRequired

    try:
        return await awaitable
    except BridgeSignInRequired as exc:
        _raise_sign_in(exc)
    except BridgeRefusal as exc:
        _raise_bridge(exc)


@router.get("/v1/desktop/team-bridge/conversations", response_model=CRUDResponse[Any])
async def list_conversations(
    request: Request,
    tenant_id: str | None = Query(default=None),
    limit: str | None = Query(default=None),
    before: str | None = Query(default=None),
    cursor: str | None = Query(default=None),
    scope: str | None = Query(default=None),
    status: str | None = Query(default=None),
    config_manager: ConfigManager = Depends(get_config_manager),
) -> CRUDResponse[Any]:
    """One page, tenant-scoped or (with ``scope=account``) merged across orgs.

    ``status=archived`` selects the archived half (the "Archived channels"
    surface); omitted/``open`` is the live list. The set is closed here so a typo
    is this family's ``invalid_request`` rather than a hub round trip, and what
    the caller may see in the archived half is entirely the server's rule.

    The account page is ordered by activity across the caller's organizations and
    carries each row's own ``tenant_id``; conversations are never merged into one
    row. BOTH scopes return the lossless compound ``cursor`` the server mints —
    on a tenant page it preserves ties in ``last_message_at`` — and ``before`` is
    the legacy timestamp-only bound, mutually exclusive with it. ``before`` and a
    ``tenant_id`` beside the account scope would name a conflicting read and are
    refused here rather than being resolved by the server.
    """

    if set(request.query_params) - {
        "tenant_id",
        "limit",
        "before",
        "cursor",
        "scope",
        "status",
    }:
        _raise_read("invalid_request")
    if status is not None and status not in _LIST_STATUSES:
        _raise_read("invalid_request")
    account_wide = _account_scope(scope)
    if before is not None and cursor is not None:
        # The upstream's own rule for both scopes: a legacy timestamp bound
        # cannot be combined with the compound position.
        _raise_read("invalid_request")
    if account_wide and (tenant_id is not None or before is not None):
        # ``after`` is not a name of this read at all, so the closed table above
        # refuses it on every page; these two are the page-specific conflicts.
        _raise_read("invalid_request")
    parsed_limit: int | None = None
    if limit is not None:
        try:
            parsed_limit = int(limit)
        except ValueError:
            _raise_read("invalid_request")
    client = _conversation_client(config_manager)
    payload = await _conversation_reply(
        client.conversations(
            tenant_id=tenant_id,
            limit=parsed_limit,
            before=before,
            cursor=cursor,
            scope=ACCOUNT_SCOPE if account_wide else None,
            status=_LIST_STATUSES[status] if status is not None else None,
        )
    )
    return reply(payload)


@router.post("/v1/desktop/team-bridge/conversations", response_model=CRUDResponse[Any])
async def create_conversation(
    request: Request,
    body: ConversationCreateIn,
    config_manager: ConfigManager = Depends(get_config_manager),
) -> CRUDResponse[Any]:
    """Create (or find, for a dm) a conversation. The payload is the wire shape."""

    _refuse_write_scope(request)
    client = _conversation_client(config_manager)
    payload = {
        key: value
        for key, value in body.model_dump(exclude={"expected_account_id"}).items()
        if value is not None and not (key == "members" and not value)
    }
    payload["members"] = [member.model_dump(exclude_none=True) for member in body.members]
    result = await _conversation_reply(
        client.create_conversation(payload, expected_account_id=body.expected_account_id)
    )
    return reply(result)


@router.get(
    "/v1/desktop/team-bridge/conversations/{conversation_id}",
    response_model=CRUDResponse[Any],
)
async def get_conversation(
    conversation_id: str,
    request: Request,
    tenant_id: str | None = Query(default=None),
    config_manager: ConfigManager = Depends(get_config_manager),
) -> CRUDResponse[Any]:
    """One conversation: members, read state and latest seq. No body, ever."""
    _require_conversation_id(conversation_id)
    _refuse_read_scope(request)
    client = _conversation_client(config_manager)
    return reply(
        await _conversation_reply(client.conversation(conversation_id, tenant_id=tenant_id))
    )


# Archive and unarchive are TWO static paths, deliberately not one
# ``{action}`` route: a dynamic segment there matched ``/messages`` and made
# every send a 422 (found by the route test). A closed path is also the guard
# the pair-lane reader relies on — the id grammar is checked before any I/O.
@router.post(
    "/v1/desktop/team-bridge/conversations/{conversation_id}/archive",
    response_model=CRUDResponse[Any],
)
async def conversation_archive(
    conversation_id: str,
    request: Request,
    config_manager: ConfigManager = Depends(get_config_manager),
) -> CRUDResponse[Any]:
    """Archive (read-only for every member). Owner, or an org owner/admin on a channel."""
    _require_conversation_id(conversation_id)
    _refuse_write_scope(request)
    client = _conversation_client(config_manager)
    return reply(
        await _conversation_reply(
            client.conversation_lifecycle(
                conversation_id, "archive", **_conversation_owner_query(request).model_dump()
            )
        )
    )


@router.post(
    "/v1/desktop/team-bridge/conversations/{conversation_id}/unarchive",
    response_model=CRUDResponse[Any],
)
async def conversation_unarchive(
    conversation_id: str,
    request: Request,
    config_manager: ConfigManager = Depends(get_config_manager),
) -> CRUDResponse[Any]:
    """Unarchive (same authority as archive, server-enforced)."""
    _require_conversation_id(conversation_id)
    _refuse_write_scope(request)
    client = _conversation_client(config_manager)
    return reply(
        await _conversation_reply(
            client.conversation_lifecycle(
                conversation_id, "unarchive", **_conversation_owner_query(request).model_dump()
            )
        )
    )


# Rename is its own static path for the same reason as archive/unarchive:
# never a dynamic ``{action}`` segment that could swallow ``/messages``.
@router.post(
    "/v1/desktop/team-bridge/conversations/{conversation_id}/rename",
    response_model=CRUDResponse[Any],
)
async def conversation_rename(
    conversation_id: str,
    request: Request,
    body: ConversationRenameIn,
    config_manager: ConfigManager = Depends(get_config_manager),
) -> CRUDResponse[Any]:
    """Rename a channel or group (same authority as archive, server-enforced).

    Answers the updated conversation, the same shape as the detail GET, so the
    renderer can replace its row and header without a refetch. Every refusal
    (``conversation_name_taken`` with its ``details``, ``conversation_archived``,
    ``invalid_transition`` with its ``rule``, 403, the opaque 404, 503) is
    carried through ``_conversation_reply`` unchanged.
    """

    _require_conversation_id(conversation_id)
    _refuse_write_scope(request)
    if {"tenant_id", "expected_account_id"} & set(request.query_params):
        # The receipt belongs in the body here. A query copy would be silently
        # ignored, so a caller that mirrored archive's query receipt would rename
        # without the owner guard (or in the default tenant): refuse it instead.
        _raise_read("invalid_request")
    client = _conversation_client(config_manager)
    result = await _conversation_reply(
        client.conversation_rename(
            conversation_id,
            body.name,
            tenant_id=body.tenant_id,
            expected_account_id=body.expected_account_id,
        )
    )
    return reply(result)


@router.patch(
    "/v1/desktop/team-bridge/conversations/{conversation_id}",
    response_model=CRUDResponse[Any],
)
async def conversation_update(
    conversation_id: str,
    request: Request,
    body: ConversationUpdateIn,
    config_manager: ConfigManager = Depends(get_config_manager),
) -> CRUDResponse[Any]:
    """Relay one atomic metadata patch with the captured bearer-owner guard.

    No local metadata cache, fallback to rename, or refusal translation: an old
    hub must refuse rather than turn a two-field edit into a partial write.
    """
    _require_conversation_id(conversation_id)
    _refuse_write_scope(request)
    if {"tenant_id", "expected_account_id"} & set(request.query_params):
        _raise_read("invalid_request")
    return reply(
        await _conversation_reply(
            _conversation_client(config_manager).conversation_update(
                conversation_id, **body.model_dump(exclude_unset=True)
            )
        )
    )


@router.patch(
    "/v1/desktop/team-bridge/conversations/{conversation_id}/messages/{message_id}",
    response_model=CRUDResponse[Any],
)
async def conversation_message_edit(
    conversation_id: str,
    message_id: str,
    request: Request,
    body: MessageEditIn,
    config_manager: ConfigManager = Depends(get_config_manager),
) -> CRUDResponse[Any]:
    """Relay a HUMAN edit of the signed-in person's own message; store nothing.

    Human-only is local, not a wire claim: the router-level ``require_desktop``
    bearer arrives by descriptor, never by environment, so an agent's tool call
    cannot reach this route, and the bridge tool has no edit op (the hold-release
    posture). The hub decides authorship, window and concurrency; its refusals
    (403 ``edit_not_permitted``, 409 ``edit_window_closed`` / ``edit_conflict``)
    pass through unchanged. Nothing is cached here: the edited body reaches any
    agent only as a new revision that is screened like a fresh message.
    """
    _require_conversation_id(conversation_id)
    _require_message_id(message_id)
    _refuse_write_scope(request)
    if {"tenant_id", "expected_account_id"} & set(request.query_params):
        # The receipt belongs in the body (as on update/rename): a query copy
        # would be silently ignored and the edit would skip the owner guard.
        _raise_read("invalid_request")
    return reply(
        await _conversation_reply(
            _conversation_client(config_manager).conversation_message_edit(
                conversation_id, message_id, **body.model_dump(exclude_unset=True)
            )
        )
    )


@router.delete(
    "/v1/desktop/team-bridge/conversations/{conversation_id}",
    response_model=CRUDResponse[Any],
)
async def conversation_delete(
    conversation_id: str,
    request: Request,
    config_manager: ConfigManager = Depends(get_config_manager),
) -> CRUDResponse[Any]:
    """Permanently delete an ARCHIVED conversation (irreversible).

    Passed through untouched: the server permits only the conversation owner or
    an organization owner/admin, only on an archived non-built-in conversation,
    and answers ``not_archived`` / ``builtin`` / ``conversation_not_found``
    itself. Nothing is cached locally (the store keeps no bodies), so there is
    nothing to purge on this side. The same owner receipt as every other write
    is accepted and stripped.
    """
    _require_conversation_id(conversation_id)
    _refuse_write_scope(request)
    client = _conversation_client(config_manager)
    return reply(
        await _conversation_reply(
            client.conversation_delete(
                conversation_id, **_conversation_owner_query(request).model_dump()
            )
        )
    )


@router.post(
    "/v1/desktop/team-bridge/conversations/{conversation_id}/members",
    response_model=CRUDResponse[Any],
)
async def add_conversation_members(
    conversation_id: str,
    request: Request,
    members: list[ConversationMemberIn],
    config_manager: ConfigManager = Depends(get_config_manager),
) -> CRUDResponse[Any]:
    """Invite members. Humans are invited; agents stay invited until their owner consents."""
    _require_conversation_id(conversation_id)
    _refuse_write_scope(request)

    client = _conversation_client(config_manager)
    payload = [member.model_dump(exclude_none=True) for member in members]
    return reply(
        await _conversation_reply(
            client.conversation_members(
                conversation_id, payload, **_conversation_owner_query(request).model_dump()
            )
        )
    )


@router.delete(
    "/v1/desktop/team-bridge/conversations/{conversation_id}/members/{account_id}",
    response_model=CRUDResponse[Any],
)
async def remove_conversation_member(
    conversation_id: str,
    account_id: str,
    request: Request,
    config_manager: ConfigManager = Depends(get_config_manager),
) -> CRUDResponse[Any]:
    """Remove one human or one account/endpoint pair; authority stays on the hub.

    Endpoint selection must never degrade to human removal. Unlike the legacy
    human wire, this new mutation requires the captured owner and explicit
    tenant, so a stale roster action cannot run under a changed login.
    """
    _require_conversation_id(conversation_id)
    _require_account_id(account_id)
    accepted = frozenset({"expected_account_id", "tenant_id", "endpoint_id"})
    if set(request.query_params) - accepted:
        _raise_read("invalid_request")
    for key in request.query_params:
        values = request.query_params.getlist(key)
        if len(values) != 1 or not values[0].strip():
            _raise_read("invalid_request")
    endpoint_id = request.query_params.get("endpoint_id")
    selector: dict[str, Any] = {}
    if endpoint_id is not None:
        if _ENDPOINT_ID.fullmatch(endpoint_id) is None:
            _raise_read("invalid_request")
        owner = _required_owner_query(request, accepted)
        selector["endpoint_id"] = endpoint_id
    else:
        owner = _conversation_owner_query(request)

    client = _conversation_client(config_manager)
    return reply(
        await _conversation_reply(
            client.conversation_remove_member(
                conversation_id, account_id, **owner.model_dump(), **selector
            )
        )
    )


@router.post(
    "/v1/desktop/team-bridge/conversations/{conversation_id}/members/{account_id}/consent",
    response_model=CRUDResponse[Any],
)
async def conversation_consent(
    conversation_id: str,
    account_id: str,
    request: Request,
    body: ConversationConsentIn,
    config_manager: ConfigManager = Depends(get_config_manager),
) -> CRUDResponse[Any]:
    """Record an agent owner's participation decision (accept, decline or withdraw).

    The hub's state refusals (409 ``invalid_transition`` with ``rule``
    ``not_invited``/``not_active``, 400 ``rule=ambiguous``) pass through
    verbatim. Only a hub that refuses ``withdraw`` as an unknown decision (coded
    400 ``decision``/``unknown_value``) becomes the client's 409
    ``outdated_hub``; an older hub's uncoded refusal of ``endpoint_id`` passes
    through as its own 400 ``bridge_error``.
    """
    _require_conversation_id(conversation_id)
    _require_account_id(account_id)
    _refuse_write_scope(request)

    client = _conversation_client(config_manager)
    return reply(
        await _conversation_reply(
            client.conversation_consent(
                conversation_id,
                account_id,
                decision=body.decision,
                consent_version=body.consent_version,
                endpoint_id=body.endpoint_id,
                tenant_id=body.tenant_id,
                expected_account_id=body.expected_account_id,
            )
        )
    )


@router.put(
    "/v1/desktop/team-bridge/conversations/{conversation_id}/agent-notify",
    response_model=CRUDResponse[Any],
)
async def conversation_agent_notify(
    conversation_id: str,
    request: Request,
    body: ConversationAgentNotifyIn,
    config_manager: ConfigManager = Depends(get_config_manager),
) -> CRUDResponse[Any]:
    """Set what wakes the owner's OWN agent in this conversation (wake contract).

    WHY A DESKTOP ROUTE: agents now default to ``all`` (woken for every
    message, deciding relevance themselves), and the owner needs a per-
    conversation way back to "only @-mentions" or "never". The hub's
    endpoint-addressed notify write is the only one that reaches an agent
    member; this route resolves the endpoint from the LOCAL enrolled owner, so
    a renderer can only ever change this machine's own agent.

    The receipt is checked against that owner before any network: an
    unenrolled machine is ``not_enrolled``, a receipt for another account is
    ``owner_mismatch`` and a tenant other than the enrolled one is
    ``invalid_tenant``. The client then re-checks the bearer against
    ``expected_account_id``, and the hub owns membership. Hub refusals pass
    through verbatim; the answer is the hub's conversation view.
    """

    import sqlite3

    from local_operator.team_bridge.store import Store, StoreRefused

    _require_conversation_id(conversation_id)
    _refuse_write_scope(request)
    try:
        owner = Store(config_manager.config_dir).active_owner_readonly()
    except (StoreRefused, sqlite3.Error):
        _raise_read("state_unreadable")
    if owner is None or not owner.endpoint_id:
        _raise_read("not_enrolled")
    if owner.account_id != body.expected_account_id:
        _raise_read("owner_mismatch")
    if owner.tenant_id != body.tenant_id:
        _raise_read("invalid_tenant")
    client = _conversation_client(config_manager)
    return reply(
        await _conversation_reply(
            client.conversation_agent_notify(
                conversation_id,
                owner.endpoint_id,
                notify=body.notify,
                tenant_id=body.tenant_id,
                expected_account_id=body.expected_account_id,
            )
        )
    )


# -- owner's pending agent invitations (agent-server #227) ---------------------
#
# `GET /conversations` lists only what the caller's HUMAN identity is in, so an
# agent invited into a private channel or group its owner is not in was
# visible to nobody who could accept it. This read is the owner's list of those
# invitations; each row is answered through the consent route above, naming the
# row's `endpoint_id`.
#
# It sits under the owner-audit gate on the hub (caller + tenant, no endpoint
# parameter, `private, no-store`), and this route mirrors that gate: a closed,
# single-valued query, the captured-owner receipt REQUIRED, an uncacheable
# answer every time including refusals (served as `no-store`; see below), and
# nothing persisted or cached. The rows
# are metadata only (no body, preview or member list) and pass through as the
# hub sent them; `cursor` is the hub's opaque `next_cursor`, forwarded verbatim.
#
# Availability is the `team_bridge_owner_invitations` capability
# (server/features.py), never a probe: a hub that predates #227 answers 404 here,
# which the client surfaces as 409 `outdated_hub`.
#
# SERVED vs SET Cache-Control. The route sets `private, no-store` so it carries
# the hub's contract wherever the router is mounted, but the running core's
# app-wide `managed_desktop_boundary` (server/app.py) rewrites EVERY
# `/v1/desktop/` answer to plain `no-store`, as it already does for the avatar
# and attachment routes. That is no weaker -- `no-store` keeps the page out of
# every cache, shared or private -- so the served header is `no-store`; the
# value below is what a router-only mount (the unit fixture) sees.

OWNER_INVITATIONS_CACHE_CONTROL = "private, no-store"
_OWNER_INVITATIONS_QUERY = frozenset({"expected_account_id", "tenant_id", "limit", "cursor"})
_OWNER_INVITATIONS_LIMIT = re.compile(r"[1-9][0-9]{0,2}")
#: The whole vocabulary of ONE invitation row, and the subset this build cannot
#: render without. The hub's guarantee is "metadata only, no body, preview or
#: member list"; that guarantee is the HUB's, so the only way this build can
#: keep it is to refuse a page it cannot account for (review R1-1). An unknown
#: key is not dropped, it is malformed_page: a hub that starts sending `body`
#: must surface as "this build cannot read that", never as a forwarded body
#: nobody validated. Same rule as the inbox's `inbox_view`/`malformed_page`.
_OWNER_INVITATION_ROW_FIELDS = frozenset(
    {
        "conversation_id",
        "tenant_id",
        "kind",
        "name",
        "visibility",
        "status",
        "created_by",
        "created_by_label",
        "invited_by",
        "invited_by_label",
        "endpoint_id",
        "agent_label",
        "invited_at",
        "last_message_at",
    }
)
_OWNER_INVITATION_ROW_REQUIRED = frozenset(
    {
        "conversation_id",
        "tenant_id",
        "kind",
        "visibility",
        "status",
        "created_by",
        "created_by_label",
        "endpoint_id",
        "agent_label",
        "invited_at",
        "last_message_at",
    }
)
_OWNER_INVITATIONS_PAGE_FIELDS = frozenset({"invitations", "next_cursor", "has_more"})


def _owner_invitation_page(payload: Any) -> dict[str, Any]:
    """The invitations page as this build can read it, or ``malformed_page``.

    Every served field is a string (the hub's row is ids, labels, timestamps), so
    a non-string is as unreadable as an unknown name — including the nested
    value a `body`/`members` regression would carry.
    """

    if not isinstance(payload, Mapping) or set(payload) - _OWNER_INVITATIONS_PAGE_FIELDS:
        _raise_read("malformed_page")
    rows = payload.get("invitations")
    if not isinstance(rows, list) or not isinstance(payload.get("has_more"), bool):
        _raise_read("malformed_page")
    cursor = payload.get("next_cursor")
    if cursor is not None and (not isinstance(cursor, str) or len(cursor) > 512):
        _raise_read("malformed_page")
    out_rows: list[dict[str, str]] = []
    for row in rows:
        if not isinstance(row, Mapping) or set(row) - _OWNER_INVITATION_ROW_FIELDS:
            _raise_read("malformed_page")
        if _OWNER_INVITATION_ROW_REQUIRED - set(row):
            _raise_read("malformed_page")
        if any(not isinstance(value, str) for value in row.values()):
            _raise_read("malformed_page")
        out_rows.append(dict(row))
    page: dict[str, Any] = {"invitations": out_rows, "has_more": payload["has_more"]}
    if cursor is not None:
        page["next_cursor"] = cursor
    return page


def _refuse_foreign_tenant(config_dir: Any, tenant_id: str | None) -> None:
    """Refuse a tenant this machine did not enroll with, as the inbox does (R1-2).

    On an enrolled machine the tenant is REQUIRED (R2-2): omitted, the hub would
    answer for the account's first active membership, which need not be the
    enrolled org, so "a page answers for this machine's org" would hold only
    when the caller happened to name it. Refusing beats defaulting to the
    enrolled org: the store cannot tell a single-org account from a multi-org
    one, and the enrolled owner's account is not compared to the caller's
    ``expected_account_id`` here, so a silent default could send a tenant the
    signed-in account does not belong to. The inbox requires the tenant too.

    The enrolled org is the only local fact that can answer this, and it lives in
    the bridge store — so the read is the READ-ONLY accessor (review R-1/M-9):
    a machine with no committed owner stays unenrolled rather than having a store
    made for it, and the hub's own membership gate answers instead. Skipping the
    cross-check there is deliberate: requiring an enrollment would make the
    invitation list unreadable exactly for an owner who has not committed yet,
    and this read exists to be answered before that.
    """

    from local_operator.team_bridge.read_context import TENANT_ID_PATTERN
    from local_operator.team_bridge.store import Store, StoreRefused

    if tenant_id is not None and re.fullmatch(TENANT_ID_PATTERN, tenant_id) is None:
        _raise_read("invalid_request")
    try:
        owner = Store(config_dir).active_owner_readonly()
    except StoreRefused as exc:
        # A damaged store is a refusal on every read path (R-7), not a reason to
        # let the hub decide what this machine's org is.
        _raise_read(exc.code or "state_unreadable")
    if owner is None:
        return
    if tenant_id is None:
        _raise_read("invalid_request")
    if owner.tenant_id != tenant_id:
        _raise_read("invalid_tenant")


@router.get(
    "/v1/desktop/team-bridge/agents/owned/invitations",
    response_model=CRUDResponse[Any],
)
async def owned_agent_invitations(
    request: Request,
    response: Response,
    config_manager: ConfigManager = Depends(get_config_manager),
) -> CRUDResponse[Any]:
    """One page of the conversations where the signed-in owner's agent is invited.

    Result: ``{invitations: [...], next_cursor?, has_more}``. Unknown or
    repeated query names are refused before any I/O rather than dropped (the
    hub refuses ``endpoint_id``/``scope``/``before`` on this read too), a
    malformed or foreign ``tenant_id`` is refused on this family's own
    vocabulary, and the page is shape-checked before the renderer sees it.
    """

    response.headers["Cache-Control"] = OWNER_INVITATIONS_CACHE_CONTROL
    try:
        names = set(request.query_params)
        if names - _OWNER_INVITATIONS_QUERY or "expected_account_id" not in names:
            _raise_read("invalid_request")
        query: dict[str, str] = {}
        for name in names:
            values = request.query_params.getlist(name)
            if len(values) != 1 or not values[0].strip() or len(values[0]) > 512:
                _raise_read("invalid_request")
            # The STRIPPED value is what is validated and what is sent: keeping
            # the raw one made the two disagree about what was checked (R1-4).
            query[name] = values[0].strip()
        if not is_account_id(query["expected_account_id"]):
            _raise_read("invalid_request")
        _refuse_foreign_tenant(config_manager.config_dir, query.get("tenant_id"))
        limit: int | None = None
        if "limit" in query:
            # Canonical ASCII digits and the inbox's own 1..100 window: a value
            # this route accepts is one the hub is known to accept. `[0-9]` is
            # deliberately not `str.isdigit()`/`\d`, which admit Unicode digits
            # (`"²"` crashed `int()` into a 500, `"١٢"` was forwarded as 12; R2-1),
            # and the leading `[1-9]` refuses `"0"`/`"07"` with `"+20"`/`"1_0"`.
            if _OWNER_INVITATIONS_LIMIT.fullmatch(query["limit"]) is None:
                _raise_read("bad_limit")
            limit = int(query["limit"])
            if limit > 100:
                _raise_read("bad_limit")

        client = _conversation_client(config_manager)
        payload = await _conversation_reply(
            client.owned_agent_invitations(
                expected_account_id=query["expected_account_id"],
                tenant_id=query.get("tenant_id"),
                limit=limit,
                cursor=query.get("cursor"),
            )
        )
        return reply(_owner_invitation_page(payload))
    except HTTPException as exc:
        # A refusal is an answer about the owner's agent too; it must not sit
        # in a shared cache either (the hub stamps its refusals the same way).
        exc.headers = {**(exc.headers or {}), "Cache-Control": OWNER_INVITATIONS_CACHE_CONTROL}
        raise


@router.post(
    "/v1/desktop/team-bridge/conversations/{conversation_id}/join",
    response_model=CRUDResponse[Any],
)
async def conversation_join(
    conversation_id: str,
    request: Request,
    body: ConversationJoinIn | None = None,
    config_manager: ConfigManager = Depends(get_config_manager),
) -> CRUDResponse[Any]:
    """Accept an invitation, or self-join a tenant-visible channel."""
    _require_conversation_id(conversation_id)
    _refuse_write_scope(request)

    client = _conversation_client(config_manager)
    return reply(
        await _conversation_reply(
            client.conversation_join(
                conversation_id,
                tenant_id=body.tenant_id if body else None,
                expected_account_id=body.expected_account_id if body else None,
            )
        )
    )


class ConversationCosReadIn(ConversationOwnerIn):
    """Share/unshare one conversation with the signed-in person's OWN chief of staff.

    A guarded human mutation: the tenant and the captured owner are REQUIRED,
    so a renderer holding a stale account can never grant on someone else's
    behalf. No endpoint field exists on purpose: the hub derives the chief of
    staff from the signed-in account, so a request cannot name another agent.
    """

    @model_validator(mode="after")
    def _guarded(self) -> "ConversationCosReadIn":
        if self.expected_account_id is None or self.tenant_id is None:
            raise ValueError("a chief-of-staff share names tenant_id and expected_account_id")
        return self


@router.put(
    "/v1/desktop/team-bridge/conversations/{conversation_id}/cos-read",
    response_model=CRUDResponse[Any],
)
async def conversation_cos_read_grant(
    conversation_id: str,
    request: Request,
    body: ConversationCosReadIn,
    config_manager: ConfigManager = Depends(get_config_manager),
) -> CRUDResponse[Any]:
    """Let my chief of staff read THIS conversation (agent-server §17).

    The ONLY grant path: the bridge tool has no grant op, so an agent cannot
    widen its own reach (pinned in ``tests/unit/team_bridge/test_cos_read_grant.py``).
    Reads served under the grant are audited on the hub, per page.
    """
    _require_conversation_id(conversation_id)
    # ONE closed table for both verbs (review round 2, MINOR E): a share is never
    # scoped, and an unknown query name is REFUSED rather than silently ignored, so
    # the grant and the revoke cannot disagree about which spellings are legal.
    if set(request.query_params) - {"tenant_id", "expected_account_id"}:
        _raise_read("invalid_request")

    client = _conversation_client(config_manager)
    return reply(
        await _conversation_reply(
            client.cos_read_grant(
                conversation_id,
                tenant_id=str(body.tenant_id),
                expected_account_id=str(body.expected_account_id),
            )
        )
    )


@router.delete(
    "/v1/desktop/team-bridge/conversations/{conversation_id}/cos-read",
    response_model=CRUDResponse[Any],
)
async def conversation_cos_read_revoke(
    conversation_id: str,
    request: Request,
    config_manager: ConfigManager = Depends(get_config_manager),
) -> CRUDResponse[Any]:
    """Withdraw the share; idempotent. Guard fields ride the query (DELETE body rule)."""
    _require_conversation_id(conversation_id)
    if set(request.query_params) - {"tenant_id", "expected_account_id"}:
        _raise_read("invalid_request")
    try:
        guard = ConversationCosReadIn(
            tenant_id=request.query_params.get("tenant_id"),
            expected_account_id=request.query_params.get("expected_account_id"),
        )
    except ValueError:
        _raise_read("invalid_request")

    client = _conversation_client(config_manager)
    return reply(
        await _conversation_reply(
            client.cos_read_revoke(
                conversation_id,
                tenant_id=str(guard.tenant_id),
                expected_account_id=str(guard.expected_account_id),
            )
        )
    )


@router.post(
    "/v1/desktop/team-bridge/conversations/{conversation_id}/leave",
    response_model=CRUDResponse[Any],
)
async def conversation_leave(
    conversation_id: str,
    request: Request,
    config_manager: ConfigManager = Depends(get_config_manager),
) -> CRUDResponse[Any]:
    """Leave. Leaving is the leave/re-add boundary: re-entry needs a fresh invite."""
    _require_conversation_id(conversation_id)
    _refuse_write_scope(request)

    client = _conversation_client(config_manager)
    return reply(
        await _conversation_reply(
            client.conversation_leave(
                conversation_id, **_conversation_owner_query(request).model_dump()
            )
        )
    )


@router.get(
    "/v1/desktop/team-bridge/conversations/{conversation_id}/messages",
    response_model=CRUDResponse[Any],
)
async def conversation_history(
    conversation_id: str,
    request: Request,
    tenant_id: str | None = Query(default=None),
    limit: str | None = Query(default=None),
    before_seq: str | None = Query(default=None),
    after_seq: str | None = Query(default=None),
    endpoint_id: str | None = Query(default=None),
    config_manager: ConfigManager = Depends(get_config_manager),
) -> CRUDResponse[Any]:
    """One history page. Bodies are present only where the server's rule allows them."""

    _require_conversation_id(conversation_id)
    if set(request.query_params) - {
        "tenant_id",
        "limit",
        "before_seq",
        "after_seq",
        "endpoint_id",
    }:
        _raise_read("invalid_request")
    if before_seq and after_seq:
        _raise_read("invalid_request")
    parsed_limit: int | None = None
    if limit is not None:
        try:
            parsed_limit = int(limit)
        except ValueError:
            _raise_read("invalid_request")
    # The two cursors are parsed, not interpolated: `int("x")` raises and an
    # unwrapped raise is a 500 on a caller-controlled value. The server answers
    # invalid_request for the same shape, so both ends agree on the refusal.
    parsed_before: int | None = None
    parsed_after: int | None = None
    try:
        parsed_before = int(before_seq) if before_seq else None
        parsed_after = int(after_seq) if after_seq else None
    except ValueError:
        _raise_read("invalid_request")
    if (parsed_before is not None and parsed_before < 0) or (
        parsed_after is not None and parsed_after < 0
    ):
        _raise_read("invalid_request")
    client = _conversation_client(config_manager)
    return reply(
        await _conversation_reply(
            client.conversation_messages(
                conversation_id,
                tenant_id=tenant_id,
                limit=parsed_limit,
                before_seq=parsed_before,
                after_seq=parsed_after,
                endpoint_id=endpoint_id,
            )
        )
    )


@router.post(
    "/v1/desktop/team-bridge/conversations/{conversation_id}/messages",
    response_model=CRUDResponse[Any],
)
async def send_conversation_message(
    conversation_id: str,
    request: Request,
    body: ConversationSendIn,
    config_manager: ConfigManager = Depends(get_config_manager),
) -> CRUDResponse[Any]:
    """Append one message. The body is returned to the renderer and never stored here."""
    _require_conversation_id(conversation_id)
    _refuse_write_scope(request)

    client = _conversation_client(config_manager)
    send_kwargs: dict[str, Any] = {
        "client_ref": body.client_ref,
        "text": body.body,
        "tenant_id": body.tenant_id,
        "expected_account_id": body.expected_account_id,
        "agent_label": body.agent_label,
        "thread_root_id": body.thread_root_id,
        "attachment_ids": body.attachment_ids,
        "files": body.files,
        # ``or None``: the client adds the key only for a non-empty
        # list, so an undirected send keeps today's exact wire.
        "mentions": [m.model_dump(exclude_none=True) for m in body.mentions] or None,
    }
    if body.vault_items:
        send_kwargs["vault_items"] = body.vault_items
    return reply(
        await _conversation_reply(client.conversation_send(conversation_id, **send_kwargs))
    )


def _status_with_attachments(
    payload: Any,
    read_capability: Any,
    read_files: Any | None = None,
    read_message_edit: Any | None = None,
) -> Any:
    """``payload`` with ``attachments`` (and ``files``) replaced by their normalized readings.

    Copies rather than mutates: the payload is the discipline's cached
    last-good answer shared by every caller.

    ``files`` follows the same rule through ``read_files``
    (``client.files_capability``): the hub serves the block whenever its
    attachment service is wired, ``enabled: false`` in every deployment today,
    and a renderer must not have to second-guess a raw block — so anything but a
    usable version-1, enabled block is REMOVED. ``read_files=None`` leaves the
    key alone (callers that predate files). ``message_edit`` is the same through
    ``read_message_edit`` (``client.message_edit_capability``): served only when
    on, so a renderer that sees no key keeps every edit affordance hidden.
    """

    if not isinstance(payload, dict):
        return payload
    readers = (
        ("attachments", read_capability),
        ("files", read_files),
        ("message_edit", read_message_edit),
    )
    if not any(key in payload and reader is not None for key, reader in readers):
        return payload
    out = dict(payload)
    for key, reader in readers:
        if key not in payload or reader is None:
            continue
        capability = reader(payload)
        if capability is None:
            out.pop(key, None)
        else:
            out[key] = capability
    return out


def _attachment_query(
    request: Request, extra: frozenset[str] = frozenset()
) -> tuple[str | None, str]:
    """The attachment routes' accepted query names, closed and validated.

    Closed-table like every route here: ``scope`` (and anything else) is
    refused rather than dropped, and a duplicated name would let the URL parser
    pick a value differently from the hub.

    ``expected_account_id`` is the CAPTURED-ACCOUNT receipt and it is
    REQUIRED. These routes once forwarded only the already-resolved ``access``
    snapshot, so a chip staged under account A could be fetched or deleted
    while the machine was signed in as B. Optional, the guard would regress the
    first time a new renderer forgot the parameter — a guard whose reach
    depends on every caller remembering is not a guard — so an omission is
    refused HERE, at the route, instead of silently taking the unguarded path.
    The client compares the receipt against the exact dispatch snapshot before
    any bytes move.
    """

    # ``extra``: names one route validates itself (the upload's ``mode``).
    if set(request.query_params) - {"tenant_id", "expected_account_id", *extra}:
        _raise_read("invalid_request")
    tenants = request.query_params.getlist("tenant_id")
    if len(tenants) > 1 or (tenants and (not tenants[0].strip() or len(tenants[0]) > 128)):
        _raise_read("invalid_request")
    expected = request.query_params.getlist("expected_account_id")
    if len(expected) != 1 or not expected[0].strip() or len(expected[0]) > 128:
        # Absent, repeated or blank all mean "no captured owner", and a route
        # that proceeds without one cannot enforce its own guard.
        _raise_read("invalid_request")
    if not is_account_id(expected[0]):
        _raise_read("invalid_request")
    return (tenants[0] if tenants else None), expected[0]


def _closed_mode(request: Request) -> Literal["image", "file"]:
    """The byte routes' ``mode`` query, closed to ``image`` (default) and ``file``.

    A repeated or unknown value is refused, never mapped to the image lane, so a
    caller that asked for the file lane can never silently land on the image one.
    """

    modes = request.query_params.getlist("mode")
    if len(modes) > 1 or (modes and modes[0] not in ("image", "file")):
        _raise_read("invalid_request")
    return "file" if modes and modes[0] == "file" else "image"


def _upload_query(request: Request) -> tuple[str | None, str, str]:
    """The upload route's closed query: the attachment table plus ``mode``.

    ``mode`` is closed by :func:`_closed_mode`, so a renderer that asked for file
    mode can never silently stage an image.
    """

    mode = _closed_mode(request)
    tenant_id, expected = _attachment_query(request, frozenset({"mode"}))
    return tenant_id, expected, mode


def _download_query(request: Request) -> tuple[str | None, str, Literal["image", "file"]]:
    """The member byte route's closed query: the attachment table plus ``mode``.

    ``mode`` never reaches the hub: the hub serves an attachment by its STORED
    type (png/jpeg for an image, ``application/octet-stream`` for a generic file)
    whatever the caller wanted. ``mode`` only selects which lane CORE accepts —
    the served type, its bound and the ``Accept`` it sends — so an image id asked
    for as a file (or the reverse) is refused by core's served-type check in
    ``fetch_attachment`` (and again in the route), not by the hub. That check is
    the class-mismatch refusal and must not be deleted as redundant. ``image`` is
    the default, so every existing caller's wire is unchanged.
    """

    mode = _closed_mode(request)
    tenant_id, expected = _attachment_query(request, frozenset({"mode"}))
    return tenant_id, expected, mode


def _upload_file_name(request: Request) -> str | None:
    """The renderer's percent-encoded ``X-Bridge-File-Name``, decoded, or ``None``.

    Strict on purpose: the hub decodes with Go's ``url.PathUnescape`` and
    refuses malformed escapes and invalid UTF-8 as ``attachment_invalid``, so
    the same refusal is made here BEFORE a 25 MiB body is read. ``unquote``
    (not ``unquote_plus``) keeps a literal ``+`` a plus, as the hub does.
    """

    values = request.headers.getlist("x-bridge-file-name")
    if not values:
        return None
    raw = values[0]
    invalid = HTTPException(
        422, {"code": "attachment_invalid", "message": "The file name is invalid."}
    )
    if len(values) > 1 or len(raw) > 1024 or _MALFORMED_ESCAPE.search(raw):
        raise invalid
    try:
        return urllib.parse.unquote(raw, encoding="utf-8", errors="strict") or None
    except UnicodeDecodeError:
        raise invalid from None


#: A ``%`` not followed by two hex digits: Go's ``PathUnescape`` refuses it,
#: Python's ``unquote`` would pass it through, so it is refused explicitly.
_MALFORMED_ESCAPE = re.compile(r"%(?![0-9A-Fa-f]{2})")


def _require_attachment_id(attachment_id: str) -> None:
    if _ATTACHMENT_ID.fullmatch(attachment_id) is None:
        _raise_read("invalid_request")


async def _bounded_upload(
    request: Request, limit: int = _ATTACHMENT_MAX_BYTES, noun: str = "image"
) -> bytes:
    """Read the raw upload body, refusing past the hub's ceiling.

    Streamed and counted rather than ``await request.body()``: a declared
    ``Content-Length`` is checked first (cheap refusal), and the running count
    still stops a chunked or lying sender at the bound, so this loopback route
    never buffers more than one image. Nothing touches disk; the bytes are
    forwarded once and dropped with the request.
    """

    # ``limit``/``noun``: file mode reads the same way under its own 25 MiB
    # bound; the image call keeps its defaults, so its refusals are unchanged.
    too_large = {"code": "attachment_too_large", "message": f"The {noun} is too large."}
    declared = request.headers.get("content-length")
    if declared is not None:
        try:
            if int(declared) > limit:
                raise HTTPException(413, too_large)
        except ValueError:
            _raise_read("invalid_request")
    # ``BytesIO`` rather than a chunk list + ``b"".join``: the join held the
    # list AND a second full copy at once (~2x a 25 MiB file, review F2), and a
    # ``bytearray`` copied out to ``bytes`` peaks the same. ``getvalue()`` on an
    # unshared BytesIO hands back its buffer without copying (tracemalloc
    # peak, 25 MiB of 64 KiB chunks: join 50.0 MiB, bytearray 50.2, BytesIO 25.3).
    buffer = io.BytesIO()
    size = 0
    async for chunk in request.stream():
        size += len(chunk)
        if size > limit:
            raise HTTPException(413, too_large)
        buffer.write(chunk)
    if not size:
        raise HTTPException(422, {"code": "attachment_invalid", "message": f"The {noun} is empty."})
    return buffer.getvalue()


@router.post(
    "/v1/desktop/team-bridge/conversations/{conversation_id}/attachments",
    response_model=CRUDResponse[Any],
    status_code=201,
)
async def upload_conversation_attachment(
    conversation_id: str,
    request: Request,
    config_manager: ConfigManager = Depends(get_config_manager),
) -> CRUDResponse[Any]:
    """Stage one image for a later send; the hub sniffs, bounds and stores it.

    The body is the raw image (any declared Content-Type is ignored, exactly
    as the hub ignores it). The answer is the hub's ``{attachment: {...}}``
    descriptor, passed through; the bytes are never kept here.

    ``?mode=file`` stages a GENERIC file instead (agent-server S3a file mode),
    answered with the hub's ``{file: {...}}``. The display name rides the
    ``X-Bridge-File-Name`` request header, already percent-encoded by the
    renderer exactly as the hub expects, so it never appears in this route's
    URL and therefore never in an access log line. It is decoded once here
    (strictly: malformed escapes or non-UTF-8 are refused) only to hand the
    client a plain string to re-encode; it is never logged.
    """

    _require_conversation_id(conversation_id)
    tenant_id, expected_account_id, mode = _upload_query(request)
    # ORDER (review F4, informational): query -> name -> bounded body read ->
    # client. The captured-owner receipt is compared in the client, after the
    # body is read, so a wrong-account upload is buffered locally (at most the
    # cap) before its 409. Nothing reaches the hub — that is the guarantee —
    # and the image route has always had the same order.
    name: str | None = None
    if mode == "file":
        name = _upload_file_name(request)
        data = await _bounded_upload(request, _FILE_MAX_BYTES, "file")
    else:
        data = await _bounded_upload(request)
    client = _conversation_client(config_manager)
    upload = (
        client.upload_attachment(
            conversation_id,
            data,
            tenant_id=tenant_id,
            expected_account_id=expected_account_id,
            mode="file",
            name=name,
        )
        if mode == "file"
        # The image call is spelled exactly as before so its wire cannot drift.
        else client.upload_attachment(
            conversation_id,
            data,
            tenant_id=tenant_id,
            expected_account_id=expected_account_id,
        )
    )
    result = await _conversation_reply(upload)
    return CRUDResponse(status=201, message="Attachment staged.", result=result)


@router.delete(
    "/v1/desktop/team-bridge/conversations/{conversation_id}/attachments/{attachment_id}",
    status_code=204,
)
async def delete_conversation_attachment(
    conversation_id: str,
    attachment_id: str,
    request: Request,
    config_manager: ConfigManager = Depends(get_config_manager),
) -> Response:
    """Discard one staged upload (a composer chip removed before send)."""

    _require_conversation_id(conversation_id)
    _require_attachment_id(attachment_id)
    tenant_id, expected_account_id = _attachment_query(request)
    client = _conversation_client(config_manager)
    await _conversation_reply(
        client.delete_attachment(
            conversation_id,
            attachment_id,
            tenant_id=tenant_id,
            expected_account_id=expected_account_id,
        )
    )
    return Response(status_code=204)


@router.get("/v1/desktop/team-bridge/accounts/{target_account_id}/avatar")
async def get_account_avatar(
    target_account_id: str,
    request: Request,
    config_manager: ConfigManager = Depends(get_config_manager),
) -> Response:
    """Relay only a versioned account image, never a renderer-supplied URL.

    The viewer receipt is mandatory even on GET: queued desktop work must not
    acquire a new account's authority after login changes. No-store prevents
    an HTTP cache from outliving that account fence.
    """
    query = request.query_params
    keys = {"v", "size", "expected_account_id"}
    if set(query) != keys or any(len(query.getlist(key)) != 1 for key in keys):
        _raise_read("invalid_request")
    if (
        not is_account_id(target_account_id)
        or not is_account_id(query["expected_account_id"])
        or re.fullmatch(r"[0-9a-f]{16}", query["v"]) is None
        or query["size"] not in {"64", "256"}
    ):
        _raise_read("invalid_request")
    data, mime = await _conversation_reply(
        _conversation_client(config_manager).fetch_avatar(
            target_account_id,
            v=query["v"],
            size=int(query["size"]),
            expected_account_id=query["expected_account_id"],
        )
    )
    if mime not in _ATTACHMENT_SERVABLE or len(data) > 1024 * 1024:
        _raise_read("malformed_page")
    return Response(
        content=data,
        media_type=mime,
        headers={
            "X-Content-Type-Options": "nosniff",
            "Content-Security-Policy": "default-src 'none'; sandbox",
            "Cache-Control": "private, no-store",
        },
    )


@router.get("/v1/desktop/team-bridge/endpoints/{endpoint_id}/avatar")
async def get_endpoint_avatar(
    endpoint_id: str,
    request: Request,
    config_manager: ConfigManager = Depends(get_config_manager),
) -> Response:
    """Relay one AGENT's own published picture, versioned, never a URL.

    Capability ``team_bridge_endpoint_avatar``. WHY A SECOND ROUTE rather than
    a ``kind`` on ``/accounts/{id}/avatar``: an agent's directory row is its
    owner's row, and keying an agent's picture by account is exactly how the
    owner's face ended up on "Aida (Damian Tran)" (2026-10-30). The path names
    the ENDPOINT, so this route cannot answer with an account picture at all.

    Deliberately the account relay's twin: the same closed query (``v`` 16
    lowercase hex, ``size`` 64|256, the mandatory viewer receipt), the same
    login fence and conditional-reuse rules (``client._avatar_read``, shared),
    the same 1 MiB bound, type allowlist and response headers. The hub decides
    who may see it (owner, or an active co-member while the endpoint is
    active/paused, tenant taken from the endpoint row); a stale ``v`` is its
    404, relayed as-is. Only the hub's directory ``avatar_url`` supplies the
    version, and the client keys its cache ``endpoint:<id>`` so no account
    entity and no other endpoint's entity can answer under this id.
    """
    query = request.query_params
    keys = {"v", "size", "expected_account_id"}
    if set(query) != keys or any(len(query.getlist(key)) != 1 for key in keys):
        _raise_read("invalid_request")
    if (
        _ENDPOINT_ID.fullmatch(endpoint_id) is None
        or not is_account_id(query["expected_account_id"])
        or re.fullmatch(r"[0-9a-f]{16}", query["v"]) is None
        or query["size"] not in {"64", "256"}
    ):
        _raise_read("invalid_request")
    data, mime = await _conversation_reply(
        _conversation_client(config_manager).fetch_endpoint_avatar(
            endpoint_id,
            v=query["v"],
            size=int(query["size"]),
            expected_account_id=query["expected_account_id"],
        )
    )
    # The client also admits WebP for this route; this relay serves only what
    # the hub actually re-encodes to (PNG or JPEG, agent-server
    # ``encodeAccountAvatar``) and what the renderer and the compositor decode.
    if mime not in _ATTACHMENT_SERVABLE or len(data) > 1024 * 1024:
        _raise_read("malformed_page")
    return Response(
        content=data,
        media_type=mime,
        headers={
            "X-Content-Type-Options": "nosniff",
            "Content-Security-Policy": "default-src 'none'; sandbox",
            "Cache-Control": "private, no-store",
        },
    )


_NOTIFICATION_AVATAR_REQUIRED = frozenset(
    {"tenant_id", "kind", "theme", "size", "initials", "expected_account_id"}
)
_NOTIFICATION_AVATAR_PHOTO = frozenset({"v", "avatar_account_id"})
#: The agent's OWN picture: ``v`` plus the endpoint it belongs to. A separate
#: shape (not a value of ``avatar_account_id``) so a person can never be drawn
#: from an endpoint and an agent never from an account.
_NOTIFICATION_AVATAR_AGENT = frozenset({"v", "avatar_endpoint_id"})
_NOTIFICATION_AVATAR_OPTIONAL = frozenset({"conversation_id"})
#: Set on a composite when the agent's own picture was requested but the glyph
#: was drawn. The desktop main process reads it (local-operator-ui #1544).
_AVATAR_FALLBACK_HEADER = "X-Avatar-Fallback"


@router.get("/v1/desktop/team-bridge/accounts/{target_account_id}/notification-avatar")
async def get_notification_avatar(
    target_account_id: str,
    request: Request,
    config_manager: ConfigManager = Depends(get_config_manager),
) -> Response:
    """One precomposed PNG for a Team Bridge OS notification's image slot.

    Capability ``team_bridge_notification_avatar``. The desktop main process
    calls this (never the renderer with a URL) to warm its display cache, and
    on a miss waits at most 250 ms before posting with initials anyway (the
    operator's bounded-wait decision), so this route can never hold a
    notification back beyond that budget.

    Closed query, every name single-valued:

    * ``tenant_id`` the directory/event tenant (part of the desktop's display
      cache key; never overrides hub authorization); ``kind`` ``person|person_agent``;
      ``theme`` ``light|dark``; ``size``
      ``64|256``; ``initials`` 0-2 letters/digits (may be empty);
      ``expected_account_id`` the captured VIEWER receipt, as on ``/avatar``.
    * ``v`` + ``avatar_account_id``: both or neither. With them, the photo is
      read through the same closed ``/avatar`` relay (person only); without, an
      initials placeholder is drawn and no network is touched.
    * ``v`` + ``avatar_endpoint_id`` (``person_agent`` only, capability
      ``team_bridge_endpoint_avatar``): the agent's OWN picture, read through
      the closed endpoint relay and drawn under the badge and agent marker.
      Core first checks the tenant directory publishes exactly that picture for
      the path account's agent. An unbound, failed or undecodable read draws
      the agent glyph and answers ``X-Avatar-Fallback: glyph`` (a banner never
      waits on, or loses, a cosmetic picture); a changed login still refuses.
      Exactly one of the two photo shapes; a ``person`` naming an endpoint is
      refused.

    ``avatar_account_id`` must equal the path account, so an avatar naming
    any other account is refused rather than drawn under someone else's name.
    For ``person_agent`` the photo half is still validated but IGNORED: an
    agent is drawn as the agent glyph and never as its owner's photo
    (2026-10-30). Released desktops still send the owner's version for an
    agent, and ignoring it fixes their banners without a desktop update.

    ``private, no-store``: core renders statelessly and keeps no composite. The
    desktop main process owns display retention (A0: in memory, <= 15 minutes,
    cleared on auth transitions); an HTTP/disk cache here could not apply its
    login fence.

    Refusals specific to this route: ``502 malformed_page`` when the hub's
    bytes are not a bounded PNG/JPEG, and ``503 renderer_busy`` when the
    renderer's pending queue is full (a burst beyond 8 in flight). The second
    is transient and carries no ``Retry-After``: the desktop shows initials
    NOW, does not retry in the post path (the bounded wait has already spent
    its budget, Team Bridge T2), and never negative-caches it as "no picture",
    so the next notification from that sender asks again.
    """

    from local_operator.team_bridge import notification_avatar as na

    query = request.query_params
    names = set(query)
    optional_names = names & _NOTIFICATION_AVATAR_OPTIONAL
    picture_names = names - _NOTIFICATION_AVATAR_REQUIRED - optional_names
    photo_names = picture_names if picture_names == _NOTIFICATION_AVATAR_PHOTO else set()
    agent_names = picture_names if picture_names == _NOTIFICATION_AVATAR_AGENT else set()
    if (
        not _NOTIFICATION_AVATAR_REQUIRED <= names
        or (picture_names and not (photo_names or agent_names))
        or any(len(query.getlist(key)) != 1 for key in names)
    ):
        _raise_read("invalid_request")
    conversation_id = query.get("conversation_id") if optional_names else None
    if conversation_id is not None and _CONVERSATION_ID.fullmatch(conversation_id) is None:
        _raise_read("invalid_request")
    if agent_names and (
        query["kind"] != "person_agent"
        or _ENDPOINT_ID.fullmatch(query["avatar_endpoint_id"]) is None
        or re.fullmatch(r"[0-9a-f]{16}", query["v"]) is None
    ):
        _raise_read("invalid_request")
    if (
        not is_account_id(target_account_id)
        or not is_account_id(query["expected_account_id"])
        or not query["tenant_id"].strip()
        or len(query["tenant_id"]) > 128
        or query["kind"] not in na.KINDS
        or query["theme"] not in na.THEMES
        or query["size"] not in {"64", "256"}
        or not na.valid_initials(query["initials"])
        or (photo_names and re.fullmatch(r"[0-9a-f]{16}", query["v"]) is None)
        or (photo_names and query["avatar_account_id"] != target_account_id)
    ):
        _raise_read("invalid_request")
    fell_back: list[bool] = []
    try:
        avatar_kwargs: dict[str, Any] = {
            "tenant_id": query["tenant_id"],
            "kind": cast(Literal["person", "person_agent"], query["kind"]),
            "theme": cast(Literal["light", "dark"], query["theme"]),
            "size": int(query["size"]),
            "initials": query["initials"],
            "v": query["v"] if photo_names else None,
            "expected_account_id": query["expected_account_id"],
            "endpoint": (query["avatar_endpoint_id"], query["v"]) if agent_names else None,
            "on_fallback": lambda: fell_back.append(True),
        }
        if conversation_id is not None:
            avatar_kwargs["conversation_id"] = conversation_id
        data = await _conversation_reply(
            _conversation_client(config_manager).notification_avatar(
                target_account_id,
                **avatar_kwargs,
            )
        )
    except na.RendererBusy:
        _raise_read("renderer_busy")
    except na.AvatarImageRejected:
        # The hub's bytes were not a bounded PNG/JPEG: same class as an
        # avatar body this relay refuses to serve.
        _raise_read("malformed_page")
    return Response(
        content=data,
        media_type="image/png",
        headers={
            "X-Content-Type-Options": "nosniff",
            "Content-Security-Policy": "default-src 'none'; sandbox",
            "Cache-Control": "private, no-store",
            # An agent picture was asked for and the glyph was drawn instead
            # (code review round 1, F1). The desktop keeps this answer for its
            # short failure TTL, not the photo lease, so a hub blip does not pin
            # the glyph for 15 minutes. Absent on every other answer.
            **({_AVATAR_FALLBACK_HEADER: "glyph"} if fell_back else {}),
        },
    )


@router.get(
    "/v1/desktop/team-bridge/conversations/{conversation_id}/messages/{message_id}"
    "/attachments/{attachment_id}"
)
async def get_conversation_attachment(
    conversation_id: str,
    message_id: str,
    attachment_id: str,
    request: Request,
    config_manager: ConfigManager = Depends(get_config_manager),
) -> Response:
    """One bound attachment's bytes for the HUMAN reader (the renderer's blob cache).

    ``?mode=file`` serves the message's bound GENERIC FILE instead of an image:
    the operator's download decision (a-fdf0) needs the signed-in person to be
    able to fetch a file another member sent them. Same route, same
    authorization — tenant, conversation membership, message/attachment binding,
    the captured-owner receipt and the hub's own membership check are all
    unchanged — so what widens is the TYPE CLASS and its bound, not a gate. A
    file keeps the hub's ONE served type (:data:`_FILE_SERVED_MIME`) up to the
    hub's transport cap (:data:`_FILE_MAX_BYTES`); an image stays pinned to
    png/jpeg at the image cap, and the two lanes never widen each other. A file
    is served ``Content-Disposition: attachment`` under the contract's fixed
    name, never inline, so a renderer is never invited to render a teammate's
    file under a type it chose. No signed URL, no redirect, no shared cache.

    No ``endpoint_id``/``purpose`` is accepted: those name an AGENT read, and
    the agent's screen/context fetches happen inside the runtime, never through
    this renderer-facing route. Response headers follow the attachment route in
    ``desktop_sessions`` and the hub: a closed type map (the client already
    refused anything outside it), ``nosniff`` so the browser never re-decides
    the type, a sandboxing CSP for a direct navigation, and ``private,
    no-store`` so no shared or disk cache keeps a teammate's file.
    """

    _require_conversation_id(conversation_id)
    _require_message_id(message_id)
    _require_attachment_id(attachment_id)
    tenant_id, expected_account_id, mode = _download_query(request)
    client = _conversation_client(config_manager)
    data, mime = await _conversation_reply(
        client.fetch_attachment(
            conversation_id,
            message_id,
            attachment_id,
            tenant_id=tenant_id,
            expected_account_id=expected_account_id,
            mode=mode,
        )
    )
    headers = {
        "X-Content-Type-Options": "nosniff",
        "Content-Security-Policy": "default-src 'none'; sandbox",
        "Cache-Control": "private, no-store",
    }
    if mode == "file":
        if mime != _FILE_SERVED_MIME:  # the client refuses first; defence in depth
            _raise_read("malformed_page")
        headers["Content-Disposition"] = _FILE_DISPOSITION
        return Response(content=data, media_type=_FILE_SERVED_MIME, headers=headers)
    if mime not in _ATTACHMENT_SERVABLE:  # the client refuses first; defence in depth
        _raise_read("malformed_page")
    return Response(content=data, media_type=mime, headers=headers)


@router.get(
    "/v1/desktop/team-bridge/conversations/{conversation_id}/messages/{message_id}/replies",
    response_model=CRUDResponse[Any],
)
async def conversation_replies(
    conversation_id: str,
    message_id: str,
    request: Request,
    limit: str | None = Query(default=None),
    after_seq: str | None = Query(default=None),
    before_seq: str | None = Query(default=None),
    order: str | None = Query(default=None),
    endpoint_id: str | None = Query(default=None),
    config_manager: ConfigManager = Depends(get_config_manager),
) -> CRUDResponse[Any]:
    """One thread (root + replies, oldest-first) under the history route's gate.

    Mirrors ``conversation_history``'s discipline: the id grammar is checked
    before any I/O, an unknown query key is refused rather than dropped, and the
    numeric hints are parsed (never interpolated) so a caller-controlled value
    is a 422, not a 500.

    OWNER-GUARDED (``team_bridge_threads``): the captured ``expected_account_id``
    and target ``tenant_id`` are REQUIRED, and the client compares the receipt
    against the exact bearer it dispatches with, so a thread opened (or a
    delayed/retried read started) as account A is refused with
    ``409 account_mismatch`` once the machine is signed in as B, instead of
    answering B's thread into A's cache. No shipped renderer called this route
    before the guard (the UI held threads closed), so there is no legacy caller
    an optional receipt would protect.
    """

    _require_conversation_id(conversation_id)
    _require_message_id(message_id)
    owner = _required_owner_query(request, _REPLIES_QUERY)
    try:
        paging = reply_window_params(
            limit=limit, after_seq=after_seq, before_seq=before_seq, order=order
        )
    except ValueError:
        _raise_read("invalid_request")
    client = _conversation_client(config_manager)
    return reply(
        await _conversation_reply(
            client.conversation_replies(
                conversation_id,
                message_id,
                tenant_id=owner.tenant_id,
                expected_account_id=owner.expected_account_id,
                **paging,
                endpoint_id=endpoint_id,
            )
        )
    )


@router.get(
    "/v1/desktop/team-bridge/conversations/{conversation_id}/messages/{message_id}/body",
    response_model=CRUDResponse[Any],
)
async def conversation_message_body(
    conversation_id: str,
    message_id: str,
    request: Request,
    tenant_id: str | None = Query(default=None),
    endpoint_id: str | None = Query(default=None),
    config_manager: ConfigManager = Depends(get_config_manager),
) -> CRUDResponse[Any]:
    """The agent classification fetch: body + binding hash. Not a context path."""
    _require_conversation_id(conversation_id)
    _require_message_id(message_id)
    _refuse_read_scope(request)

    client = _conversation_client(config_manager)
    return reply(
        await _conversation_reply(
            client.conversation_body(
                conversation_id, message_id, tenant_id=tenant_id, endpoint_id=endpoint_id
            )
        )
    )


@router.get(
    "/v1/desktop/team-bridge/conversations/{conversation_id}/messages/{message_id}",
    response_model=CRUDResponse[Any],
)
async def conversation_message(
    conversation_id: str,
    message_id: str,
    request: Request,
    endpoint_id: str | None = Query(default=None),
    config_manager: ConfigManager = Depends(get_config_manager),
) -> CRUDResponse[Any]:
    """One message plus its thread root in O(1) under the captured-owner gate.

    Registered after ``.../messages/{message_id}/replies`` and ``.../body`` so
    exact suffix routes stay unambiguous. Uses the same id grammar, closed query
    allowlist, and required captured-owner receipt as ``conversation_replies``.
    """

    _require_conversation_id(conversation_id)
    _require_message_id(message_id)
    owner = _required_owner_query(request, _MESSAGE_LOOKUP_QUERY)
    endpoint_values = request.query_params.getlist("endpoint_id")
    if len(endpoint_values) > 1:
        _raise_read("invalid_request")
    if endpoint_id is not None and _ENDPOINT_ID.fullmatch(endpoint_id) is None:
        _raise_read("invalid_request")
    client = _conversation_client(config_manager)
    return reply(
        await _conversation_reply(
            client.conversation_message(
                conversation_id,
                message_id,
                tenant_id=owner.tenant_id,
                expected_account_id=owner.expected_account_id,
                endpoint_id=endpoint_id,
            )
        )
    )


@router.post(
    "/v1/desktop/team-bridge/conversations/{conversation_id}/messages/{message_id}/admit",
    response_model=CRUDResponse[Any],
)
async def conversation_admit(
    conversation_id: str,
    message_id: str,
    request: Request,
    body: ConversationAdmitIn,
    endpoint_id: str | None = Query(default=None),
    config_manager: ConfigManager = Depends(get_config_manager),
) -> CRUDResponse[Any]:
    """Record the harness's screening verdict. A reject is terminal on the server."""
    _require_conversation_id(conversation_id)
    _require_message_id(message_id)
    _refuse_write_scope(request)

    client = _conversation_client(config_manager)
    return reply(
        await _conversation_reply(
            client.conversation_admit(
                conversation_id,
                message_id,
                verdict=body.verdict,
                body_hash=body.body_hash,
                tenant_id=body.tenant_id,
                expected_account_id=body.expected_account_id,
                endpoint_id=endpoint_id,
            )
        )
    )


@router.put(
    "/v1/desktop/team-bridge/conversations/{conversation_id}"
    "/messages/{message_id}/reactions/{emoji}",
    response_model=CRUDResponse[Any],
)
async def conversation_react_add(
    conversation_id: str,
    message_id: str,
    emoji: str,
    request: Request,
    body: ConversationReactIn,
    config_manager: ConfigManager = Depends(get_config_manager),
) -> CRUDResponse[Any]:
    """Add the signed-in person's reaction; idempotent upstream.

    The desktop reacts as the HUMAN only: an agent reaction goes through the
    agent's own ``bridge`` tool (``react``), which carries the actor endpoint
    from the runtime and is screened like every agent write. There is no
    ``actor_endpoint_id`` on this body, so the renderer cannot act as an agent.

    OWNER-GUARDED (``team_bridge_reactions``): the body REQUIRES the captured
    ``expected_account_id`` and target ``tenant_id`` (``ConversationReactIn``),
    compared atomically against the dispatch bearer, so a click (or retry)
    captured as account A never reacts as B.
    """
    _require_conversation_id(conversation_id)
    _require_message_id(message_id)
    _refuse_write_scope(request)
    key = _require_reaction_emoji(emoji)

    client = _conversation_client(config_manager)
    return reply(
        await _conversation_reply(
            client.conversation_react(
                conversation_id,
                message_id,
                key,
                active=True,
                tenant_id=body.tenant_id,
                expected_account_id=body.expected_account_id,
            )
        )
    )


@router.delete(
    "/v1/desktop/team-bridge/conversations/{conversation_id}"
    "/messages/{message_id}/reactions/{emoji}",
    response_model=CRUDResponse[Any],
)
async def conversation_react_remove(
    conversation_id: str,
    message_id: str,
    emoji: str,
    request: Request,
    config_manager: ConfigManager = Depends(get_config_manager),
) -> CRUDResponse[Any]:
    """Remove the signed-in person's reaction; removing an unset one is a no-op.

    The receipt (``expected_account_id`` + ``tenant_id``) rides in the QUERY
    here (not a body) because a DELETE body is not reliably carried by every
    client and proxy; the hub accepts the tenant either way, and the receipt
    never leaves this process. Both are REQUIRED, exactly as on the PUT.
    """
    _require_conversation_id(conversation_id)
    _require_message_id(message_id)
    _refuse_write_scope(request)
    owner = _required_owner_query(request, _REACTION_DELETE_QUERY)
    key = _require_reaction_emoji(emoji)

    client = _conversation_client(config_manager)
    return reply(
        await _conversation_reply(
            client.conversation_react(
                conversation_id,
                message_id,
                key,
                active=False,
                tenant_id=owner.tenant_id,
                expected_account_id=owner.expected_account_id,
            )
        )
    )


# -- typing indicators (typing-indicators design §5) ---------------------------
#
# GET/PUT/DELETE ``/v1/desktop/team-bridge/conversations/{id}/typing``, behind
# the ``team_bridge_typing`` capability. Ephemeral hints with a ≤9 s hub TTL,
# so nothing here persists, retries or logs at INFO: the renderer polls GET at
# ~3 s and heartbeats PUT at ~3 s while the person types, and a per-call INFO
# line would drown the log. Writes are OWNER-GUARDED exactly like the reaction
# writes (captured ``expected_account_id`` + ``tenant_id``, compared against
# the dispatch bearer before any byte moves, ``account_mismatch`` otherwise).
# There is no ``endpoint_id`` on this plane: v1 typing is humans only, and an
# agent has no keystroke phase to report (design §9).

#: The typing DELETE's closed query: the receipt plus the optional thread scope.
_TYPING_DELETE_QUERY = frozenset({"expected_account_id", "tenant_id", "thread_root_id"})
#: The typing GET's closed query. ``tenant_id`` is required (the hub addresses
#: the conversation by tenant); the receipt is OPTIONAL on this read, so a
#: renderer that sends it gets the bearer compare and one that does not still
#: reads only as the signed-in account (the hub drops the caller and serves
#: members only).
_TYPING_GET_QUERY = frozenset({"expected_account_id", "tenant_id"})


class ConversationTypingIn(_Strict):
    """The typing PUT body: the REQUIRED owner receipt and an optional thread.

    Stated in full rather than inherited, for the reason
    :class:`ConversationReactIn` gives: a required field narrowed in a subclass
    of the optional-receipt base would still advertise the optional contract.
    ``thread_root_id`` is checked against the message-id grammar here so a bad
    value costs no hub round trip (the hub re-checks it).
    """

    expected_account_id: str = Field(min_length=1, max_length=128)
    tenant_id: str = Field(min_length=1, max_length=128)
    thread_root_id: str | None = Field(default=None, max_length=64)

    @model_validator(mode="after")
    def _receipt_grammar(self) -> "ConversationTypingIn":
        if not is_account_id(self.expected_account_id):
            raise ValueError("expected_account_id is outside the accepted grammar")
        if not self.tenant_id.strip():
            raise ValueError("a guarded mutation needs an explicit tenant_id")
        if self.thread_root_id is not None and _MESSAGE_ID.fullmatch(self.thread_root_id) is None:
            raise ValueError("thread_root_id is outside the accepted grammar")
        return self


def _typing_thread_root(request: Request) -> str | None:
    """The optional ``thread_root_id`` query value, at most once and well-formed."""

    got = request.query_params.getlist("thread_root_id")
    if not got:
        return None
    if len(got) != 1 or _MESSAGE_ID.fullmatch(got[0]) is None:
        _raise_read("invalid_request")
    return got[0]


async def _typing_reply(awaitable: Any) -> Any:
    """``_conversation_reply`` plus a ``Retry-After`` header on a throttled answer.

    The typing routes are the hub's first ~3 s pollers and sit behind their
    own rate buckets (design §4); the renderer backs off on 429 by the
    header, so a refusal carrying ``retry_after_seconds`` also sets it here.
    Every other refusal keeps the family's shape (``outdated_hub`` 409, a coded
    ``conversation_not_found`` 404 and a 503 pass through ``_raise_bridge``).
    """

    from local_operator.team_bridge.client import BridgeRefusal, BridgeSignInRequired

    try:
        return await awaitable
    except BridgeSignInRequired as exc:
        _raise_sign_in(exc)
    except BridgeRefusal as exc:
        if exc.retry_after_seconds is not None and exc.http_status is not None:
            # ``retry_after_ms`` as well (QA round 1, Q1): the desktop
            # transport reads ``detail.retry_after_ms`` because the renderer's
            # whole cadence is in ms (``poll_after_ms``/``resend_after_ms``);
            # the seconds field and the header stay for every other reader.
            detail = _refusal_detail(exc)
            detail["retry_after_ms"] = int(max(0, exc.retry_after_seconds) * 1000)
            raise HTTPException(
                exc.http_status,
                detail,
                headers={"Retry-After": str(max(0, exc.retry_after_seconds))},
            ) from None
        _raise_bridge(exc)


@router.get(
    "/v1/desktop/team-bridge/conversations/{conversation_id}/typing",
    response_model=CRUDResponse[Any],
)
async def conversation_typing(
    conversation_id: str,
    request: Request,
    config_manager: ConfigManager = Depends(get_config_manager),
) -> CRUDResponse[Any]:
    """Who else is typing here: the hub's JSON, passed through as-is.

    ``{enabled, poll_after_ms, message_seq, truncated, typers: [...]}``. Not
    reshaped: the renderer keys expiry on ``expires_in_ms``, scope on
    ``thread_root_id`` and its history refetch on ``message_seq``. A read, so
    no write-scope refusal (reads stay allowed under a kill, §7).
    """
    _require_conversation_id(conversation_id)
    if set(request.query_params) - _TYPING_GET_QUERY:
        _raise_read("invalid_request")
    tenants = request.query_params.getlist("tenant_id")
    receipts = request.query_params.getlist("expected_account_id")
    if len(tenants) != 1 or not tenants[0].strip() or len(tenants[0]) > 128 or len(receipts) > 1:
        _raise_read("invalid_request")
    if receipts and not is_account_id(receipts[0]):
        _raise_read("invalid_request")

    client = _conversation_client(config_manager)
    return reply(
        await _typing_reply(
            client.conversation_typing(
                conversation_id,
                tenant_id=tenants[0],
                expected_account_id=receipts[0] if receipts else None,
            )
        )
    )


@router.put(
    "/v1/desktop/team-bridge/conversations/{conversation_id}/typing",
    response_model=CRUDResponse[Any],
)
async def conversation_typing_set(
    conversation_id: str,
    request: Request,
    body: ConversationTypingIn,
    config_manager: ConfigManager = Depends(get_config_manager),
) -> CRUDResponse[Any]:
    """Heartbeat "I am typing"; answers the hub's ``{ttl_ms, resend_after_ms}``.

    ``team_bridge.share_typing`` off → ``{shared: false}`` with NO upstream
    call. The renderer already skips the heartbeat then; this check is the
    defence in depth that keeps an older or misbehaving renderer from
    disclosing a draft-in-progress the person opted out of sharing. The
    owner receipt is still compared first, so a mismatch is ``409`` either way.
    """
    _require_conversation_id(conversation_id)
    _refuse_write_scope(request)
    client = _conversation_client(config_manager)
    if not _read_share_typing(config_manager.config_dir):
        # The owner receipt is checked BEFORE the opt-out short-circuit
        # (review round 1, R3): a body captured for another account is a 409
        # ``account_mismatch`` whatever this machine's preference says, so the
        # renderer's account-switch handling never depends on a display
        # setting. Local only — still no upstream byte on this path.
        await _typing_reply(client.check_owner(body.expected_account_id))
        return reply({"shared": False})

    return reply(
        await _typing_reply(
            client.conversation_typing_set(
                conversation_id,
                tenant_id=body.tenant_id,
                thread_root_id=body.thread_root_id,
                expected_account_id=body.expected_account_id,
            )
        )
    )


@router.delete(
    "/v1/desktop/team-bridge/conversations/{conversation_id}/typing",
    status_code=204,
)
async def conversation_typing_clear(
    conversation_id: str,
    request: Request,
    config_manager: ConfigManager = Depends(get_config_manager),
) -> Response:
    """Stop "I am typing"; idempotent, ``204``.

    The receipt rides in the QUERY (a DELETE body is not reliably carried),
    REQUIRED exactly as on the PUT. Deliberately NOT gated on
    ``share_typing``: removing state is always safe, and a person who turns
    sharing off mid-draft must still be able to clear the entry they started.
    """
    _require_conversation_id(conversation_id)
    _refuse_write_scope(request)
    owner = _required_owner_query(request, _TYPING_DELETE_QUERY)
    thread_root_id = _typing_thread_root(request)
    assert owner.tenant_id is not None  # _required_owner_query requires it

    client = _conversation_client(config_manager)
    await _typing_reply(
        client.conversation_typing_clear(
            conversation_id,
            tenant_id=owner.tenant_id,
            thread_root_id=thread_root_id,
            expected_account_id=owner.expected_account_id,
        )
    )
    return Response(status_code=204)


@router.post(
    "/v1/desktop/team-bridge/conversations/{conversation_id}/read",
    response_model=CRUDResponse[Any],
)
async def conversation_read(
    conversation_id: str,
    request: Request,
    body: ConversationReadIn,
    config_manager: ConfigManager = Depends(get_config_manager),
) -> CRUDResponse[Any]:
    """Advance the read cursor and/or mute; the answer is the post-state."""
    _require_conversation_id(conversation_id)
    _refuse_write_scope(request)

    client = _conversation_client(config_manager)
    return reply(
        await _conversation_reply(
            client.conversation_read(
                conversation_id,
                seq=body.seq,
                muted=body.muted,
                notify=body.notify,
                tenant_id=body.tenant_id,
                expected_account_id=body.expected_account_id,
            )
        )
    )


@router.post(
    "/v1/desktop/team-bridge/conversations/{conversation_id}/messages/{message_id}/read",
    response_model=CRUDResponse[Any],
)
async def conversation_thread_read(
    conversation_id: str,
    message_id: str,
    request: Request,
    body: ConversationThreadReadIn,
    config_manager: ConfigManager = Depends(get_config_manager),
) -> CRUDResponse[Any]:
    """Acknowledge a root's replies without advancing the channel cursor.

    The hub owns membership, root binding and cursor clamping. Keep its exact
    post-state rather than aliasing the thread count to the channel count.
    """
    _require_conversation_id(conversation_id)
    _require_message_id(message_id)
    if request.query_params:
        _raise_read("invalid_request")
    return reply(
        await _conversation_reply(
            _conversation_client(config_manager).conversation_thread_read(
                conversation_id,
                message_id,
                seq=body.seq,
                tenant_id=body.tenant_id,
                expected_account_id=body.expected_account_id,
            )
        )
    )


@router.get("/v1/desktop/team-bridge/unread", response_model=CRUDResponse[Any])
async def conversation_unread(
    request: Request,
    tenant_id: str | None = Query(default=None),
    scope: str | None = Query(default=None),
    config_manager: ConfigManager = Depends(get_config_manager),
) -> CRUDResponse[Any]:
    """The ONE badge read: per-conversation counts plus the unmuted total.

    With ``scope=account`` the server iterates the caller's active memberships
    and answers ``{total, organizations: [...]}`` in the same one authorized
    read, so the badge never fans out into N per-org calls. A ``tenant_id``
    beside it is refused: the aggregate's organization set is the server's to
    derive, not the renderer's.
    """

    if set(request.query_params) - {"tenant_id", "scope"}:
        _raise_read("invalid_request")
    account_wide = _account_scope(scope)
    if account_wide and tenant_id is not None:
        _raise_read("invalid_request")
    client = _conversation_client(config_manager)
    return reply(
        await _conversation_reply(
            client.unread(tenant_id=tenant_id, scope=ACCOUNT_SCOPE if account_wide else None)
        )
    )


# -- owner audit (HUMAN-ONLY) --------------------------------------------------
#
# "{Chief of staff}'s messages": the agent OWNER's read-only audit of every
# conversation their own agent is or was in (agent-server #221,
# docs/TEAM-BRIDGE-CONVERSATIONS.md §16; owner-audit contract v1-v3 + FROZEN).
#
# HUMAN-ONLY BODY PATH. These routes serve FULL bodies, including messages the
# agent's screening rejected or never screened — screening protects the agent's
# context from injection; it does not keep text from the agent's owner. They
# exist for the renderer alone: nothing in the agent's runtime (the
# `team_bridge` tool, read_context, model_boundary, the connector) reaches the
# client methods behind them, which
# tests/unit/team_bridge/test_owner_audit_isolation.py pins.
#
# READ-ONLY AND STATELESS. No route here posts, reacts, admits, joins or marks
# anything read, and nothing is persisted: no bridge-store write, no body cache
# (store.py's no-body-cache rule), and every answer — success or refusal raised
# here — carries `Cache-Control: private, no-store` like the hub's own.
#
# NO ENDPOINT PARAMETER (contract v2 M1). The hub derives the audited agent rows
# from the signed-in caller + tenant, so the renderer cannot name an endpoint and
# a non-owner cannot even express the request. Every refusal the hub makes —
# not the owner, not a member, outside the window, unknown — is ONE uniform 404
# (`conversation_not_found` / `attachment_not_found`), passed through unchanged
# so this surface is no more of an existence oracle than the hub.
#
# The captured-owner receipt (`expected_account_id`) is REQUIRED on every read:
# an audit page captured for account A must not be answered while the machine is
# signed in as B (the attachment routes' #2772 B1 rule, applied from the start).

# SERVED vs SET, the same split ``OWNER_INVITATIONS_CACHE_CONTROL`` documents above:
# each route here sets ``private, no-store`` so it carries the hub's contract
# wherever the router is mounted, and the running core's app-wide
# ``managed_desktop_boundary`` (``server/app.py``) rewrites every ``/v1/desktop/``
# answer to plain ``no-store``. That is no weaker (``no-store`` keeps the page out
# of every cache, shared or private), so the SERVED header is ``no-store`` and the
# value below is what a router-only mount sees.
OWNER_AUDIT_CACHE_CONTROL = "private, no-store"
#: Spelled here (not imported from the client) for the httpx boot rule; pinned
#: equal to ``client.OWNER_AUDIT_ATTACHMENT_MIME_TYPES`` by a test. The file half
#: is the SAME contract string the member byte route serves, so it is written
#: once (``_FILE_SERVED_MIME``) and aliased rather than respelled.
_OWNER_AUDIT_SERVABLE = {"image/png", "image/jpeg", _FILE_SERVED_MIME}
_OWNER_AUDIT_FILE_MIME = _FILE_SERVED_MIME


def _log_owner_audit_refusal(operation: str, status_class: str) -> None:
    """Best-effort callback receiving only two immutable, non-sensitive fields."""

    # The record path carries only operation + status class. A broken standard
    # handler may print its own sink-only traceback via logging.handleError; we
    # deliberately do not reconfigure global logging to suppress that diagnostic.
    # Detaching from the refusal keeps its code, exact status and body out of it.
    try:
        logging.getLogger(__name__).warning(
            "owner-audit refusal operation=%s status_class=%s", operation, status_class
        )
    except Exception:  # noqa: BLE001 — diagnostic sink failure must not affect a refusal
        pass


@contextmanager
def _owner_audit_no_store(
    operation: Literal[
        "owner_audit_conversations",
        "owner_audit_messages",
        "owner_audit_message",
        "owner_audit_replies",
        "owner_audit_attachment",
    ],
) -> Iterator[None]:
    """Stamp ``private, no-store`` on any refusal raised inside the block.

    A success gets the header from the route's ``Response``; an
    ``HTTPException`` is rendered by FastAPI's handler from ``exc.headers``
    alone, so without this a 404 for someone's conversation would leave with a
    weaker policy than the page it stands in for (the hub sets the header on
    refusals too, review #221).
    """

    try:
        yield
    except HTTPException as exc:
        exc.headers = {**(exc.headers or {}), "Cache-Control": OWNER_AUDIT_CACHE_CONTROL}
        # ONLY owner-audit, never the shared _raise_read. Warning makes expected
        # security-relevant refusals visible without persisting authority-specific
        # codes, exact statuses, bodies or identifiers. Pass only immutable values:
        # contextlib.__exit__ keeps the sensitive exception active even after our
        # except ends, and a broken StreamHandler can print that exception chain.
        # A loop callback runs detached from that chain; it may log after the
        # response is sent. Do not "fix" ordering by emitting inline. With no loop
        # (or scheduling failure), losing a record is safer than leaking a refusal.
        status_class = f"{exc.status_code // 100}xx"
        try:
            asyncio.get_running_loop().call_soon(_log_owner_audit_refusal, operation, status_class)
        except Exception:  # noqa: BLE001 — preserve the original refusal on failure
            pass
        raise


def _owner_audit_query(request: Request, allowed: frozenset[str]) -> dict[str, str]:
    """The audit routes' query, closed, single-valued and with the receipt REQUIRED.

    An unknown name (``endpoint_id``, ``scope``, ``purpose`` …) is refused before
    any I/O rather than dropped: the hub refuses the same names, and a renderer
    that believes it read "as" an endpoint must learn otherwise here. A repeated
    name is refused too — the URL parser and the hub could pick different values.
    """

    names = set(request.query_params)
    if names - allowed or "expected_account_id" not in names:
        _raise_read("invalid_request")
    out: dict[str, str] = {}
    for name in names:
        values = request.query_params.getlist(name)
        if len(values) != 1 or not values[0].strip() or len(values[0]) > 512:
            _raise_read("invalid_request")
        out[name] = values[0]
    if not is_account_id(out["expected_account_id"]):
        _raise_read("invalid_request")
    if len(out.get("tenant_id", "")) > 128:
        _raise_read("invalid_request")
    return out


def _owner_audit_int(query: dict[str, str], name: str) -> int | None:
    """A numeric hint parsed (never interpolated); a bad or negative value is a 422."""

    raw = query.get(name)
    if raw is None:
        return None
    try:
        value = int(raw)
    except ValueError:
        _raise_read("invalid_request")
    if value < 0:
        _raise_read("invalid_request")
    return value


async def _owner_audit_reply(awaitable: Any, model: Any) -> Any:
    """Await one audit read and project it through its contract model.

    The refusal mapping is the conversation family's (``_conversation_reply``),
    so the hub's uniform 404 arrives as-is. A success the contract cannot read
    is ``malformed_page`` rather than a half-understood page in the renderer.
    """

    from pydantic import ValidationError

    payload = await _conversation_reply(awaitable)
    try:
        return reply(owner_audit_projection(model, payload))
    except ValidationError:
        _raise_read("malformed_page")


@router.get(
    "/v1/desktop/team-bridge/owner-audit/conversations",
    response_model=CRUDResponse[OwnerAuditConversationPage],
    # Only the fields the hub SENT: an omitted `left_seq` must not become an
    # explicit null that reads as state (see the contract module).
    response_model_exclude_unset=True,
)
async def owner_audit_conversations(
    request: Request,
    response: Response,
    config_manager: ConfigManager = Depends(get_config_manager),
) -> CRUDResponse[Any]:
    """One page of the conversations the signed-in owner's agent is or was in.

    Result: ``OwnerAuditConversationPage``. Activity-descending; page with the
    opaque ``cursor`` (the previous page's ``next_cursor``). No read state and
    no unread counts — auditing never raises a badge.
    """

    with _owner_audit_no_store("owner_audit_conversations"):
        response.headers["Cache-Control"] = OWNER_AUDIT_CACHE_CONTROL
        query = _owner_audit_query(
            request, frozenset({"expected_account_id", "tenant_id", "limit", "cursor"})
        )
        limit = _owner_audit_int(query, "limit")
        client = _conversation_client(config_manager)
        return await _owner_audit_reply(
            client.owner_audit_conversations(
                expected_account_id=query["expected_account_id"],
                tenant_id=query.get("tenant_id"),
                limit=limit,
                cursor=query.get("cursor"),
            ),
            OwnerAuditConversationPage,
        )


@router.get(
    "/v1/desktop/team-bridge/owner-audit/conversations/{conversation_id}/messages",
    response_model=CRUDResponse[OwnerAuditMessagePage],
    # Only the fields the hub SENT: an omitted `left_seq` must not become an
    # explicit null that reads as state (see the contract module).
    response_model_exclude_unset=True,
)
async def owner_audit_messages(
    conversation_id: str,
    request: Request,
    response: Response,
    config_manager: ConfigManager = Depends(get_config_manager),
) -> CRUDResponse[Any]:
    """One audited timeline page (``OwnerAuditMessagePage``), newest-first.

    FULL bodies with each message's ``agent_delivery_status``. ``before_seq``
    (older page) and ``after_seq`` are mutually exclusive, as on the member
    history route.
    """

    with _owner_audit_no_store("owner_audit_messages"):
        response.headers["Cache-Control"] = OWNER_AUDIT_CACHE_CONTROL
        _require_conversation_id(conversation_id)
        query = _owner_audit_query(
            request,
            frozenset({"expected_account_id", "tenant_id", "limit", "before_seq", "after_seq"}),
        )
        if "before_seq" in query and "after_seq" in query:
            _raise_read("invalid_request")
        limit = _owner_audit_int(query, "limit")
        before_seq = _owner_audit_int(query, "before_seq")
        after_seq = _owner_audit_int(query, "after_seq")
        client = _conversation_client(config_manager)
        return await _owner_audit_reply(
            client.owner_audit_messages(
                conversation_id,
                expected_account_id=query["expected_account_id"],
                tenant_id=query.get("tenant_id"),
                limit=limit,
                before_seq=before_seq,
                after_seq=after_seq,
            ),
            OwnerAuditMessagePage,
        )


@router.get(
    "/v1/desktop/team-bridge/owner-audit/conversations/{conversation_id}/messages/{message_id}"
    "/replies",
    response_model=CRUDResponse[OwnerAuditThread],
    # Only the fields the hub SENT: an omitted `left_seq` must not become an
    # explicit null that reads as state (see the contract module).
    response_model_exclude_unset=True,
)
async def owner_audit_replies(
    conversation_id: str,
    message_id: str,
    request: Request,
    response: Response,
    config_manager: ConfigManager = Depends(get_config_manager),
) -> CRUDResponse[Any]:
    """One audited thread: root plus chronological replies in the requested window."""

    with _owner_audit_no_store("owner_audit_replies"):
        response.headers["Cache-Control"] = OWNER_AUDIT_CACHE_CONTROL
        _require_conversation_id(conversation_id)
        _require_message_id(message_id)
        query = _owner_audit_query(
            request,
            frozenset(
                {"expected_account_id", "tenant_id", "limit", "after_seq", "before_seq", "order"}
            ),
        )
        try:
            paging = reply_window_params(
                limit=query.get("limit"),
                after_seq=query.get("after_seq"),
                before_seq=query.get("before_seq"),
                order=query.get("order"),
            )
        except ValueError:
            _raise_read("invalid_request")
        client = _conversation_client(config_manager)
        return await _owner_audit_reply(
            client.owner_audit_replies(
                conversation_id,
                message_id,
                expected_account_id=query["expected_account_id"],
                tenant_id=query.get("tenant_id"),
                **paging,
            ),
            OwnerAuditThread,
        )


@router.get(
    "/v1/desktop/team-bridge/owner-audit/conversations/{conversation_id}/messages/{message_id}",
    response_model=CRUDResponse[OwnerAuditMessageLookup],
    # Only the fields the hub SENT: an omitted field must not become an
    # explicit null that reads as state (see the contract module).
    response_model_exclude_unset=True,
)
async def owner_audit_message(
    conversation_id: str,
    message_id: str,
    request: Request,
    response: Response,
    config_manager: ConfigManager = Depends(get_config_manager),
) -> CRUDResponse[Any]:
    """One audited message plus its thread root (``OwnerAuditMessageLookup``) in O(1)."""

    with _owner_audit_no_store("owner_audit_message"):
        response.headers["Cache-Control"] = OWNER_AUDIT_CACHE_CONTROL
        _require_conversation_id(conversation_id)
        _require_message_id(message_id)
        query = _owner_audit_query(request, frozenset({"expected_account_id", "tenant_id"}))
        client = _conversation_client(config_manager)
        return await _owner_audit_reply(
            client.owner_audit_message(
                conversation_id,
                message_id,
                expected_account_id=query["expected_account_id"],
                tenant_id=query.get("tenant_id"),
            ),
            OwnerAuditMessageLookup,
        )


@router.get(
    "/v1/desktop/team-bridge/owner-audit/conversations/{conversation_id}/messages/{message_id}"
    "/attachments/{attachment_id}"
)
async def owner_audit_attachment(
    conversation_id: str,
    message_id: str,
    attachment_id: str,
    request: Request,
    config_manager: ConfigManager = Depends(get_config_manager),
) -> Response:
    """One audited attachment's bytes for the human owner.

    Headers follow :func:`get_conversation_attachment`: a closed type map,
    ``nosniff``, a sandboxing CSP and ``private, no-store``. The audit branch
    also serves generic FILES (the hub's ``application/octet-stream``); those
    go out as a download with the hub's fixed name, never inline, so a file can
    never be rendered by the renderer under a type it chose.
    """

    with _owner_audit_no_store("owner_audit_attachment"):
        _require_conversation_id(conversation_id)
        _require_message_id(message_id)
        _require_attachment_id(attachment_id)
        tenant_id, expected_account_id = _attachment_query(request)
        client = _conversation_client(config_manager)
        data, mime = await _conversation_reply(
            client.owner_audit_attachment(
                conversation_id,
                message_id,
                attachment_id,
                tenant_id=tenant_id,
                expected_account_id=expected_account_id,
            )
        )
        if mime not in _OWNER_AUDIT_SERVABLE:  # the client refuses first; defence in depth
            _raise_read("malformed_page")
        headers = {
            "X-Content-Type-Options": "nosniff",
            "Content-Security-Policy": "default-src 'none'; sandbox",
            "Cache-Control": OWNER_AUDIT_CACHE_CONTROL,
        }
        if mime == _OWNER_AUDIT_FILE_MIME:
            headers["Content-Disposition"] = _FILE_DISPOSITION
        return Response(content=data, media_type=mime, headers=headers)


# -- B4b held messages (HUMAN-ONLY decision) ----------------------------------
#
# Operator decision a-3f46 (B4b DESIGN §3, §7.1; DECISIONS Amendment 1). The
# receiving person sees which conversation messages this machine is holding,
# and may Deliver or Discard the ONE releasable kind: a screening decision
# naming exactly ``new_work_request``, made by an allowlisted screener. The
# writes sign a write-once local record and NEVER call the hub; the connector
# consumes the record on its next pass (``server/utils/desktop_team_bridge_holds``).
#
# GATES. The desktop bearer authenticates the transport, not human presence
# or isolation from same-user code. The captured account must match the signed-in
# account and committed owner; the operator key signs the decision. Hold release
# and review default on. Every answer is private, no-store.

#: Machine codes → status for the hold routes. A code not listed is a bug here.
_HOLD_REFUSALS: dict[str, tuple[int, str]] = {
    "hold_release_off": (409, "releasing held messages is turned off on this machine"),
    "hold_not_releasable": (409, "this message can't be delivered or discarded from here"),
    "snapshot_stale": (409, "this message changed since you saw it; reload and try again"),
    "already_decided": (409, "this message was already delivered or discarded"),
    "deliver_expired": (409, "this message is too old to deliver; you can still discard it"),
    "release_signing_unavailable": (
        409,
        "the operator key didn't sign; set up operator authority or try again",
    ),
    "state_unavailable": (409, STATE_UNREADABLE),
    "invalid_request": (422, "the request is malformed"),
    # Human message edit (client design §5.8). Its sentence is catalogued (below);
    # this entry only fixes the status, like every row in this table.
    "hold_superseded": (409, ""),
}

#: Hold refusals whose sentence comes from the i18n catalogue, rendered in the
#: language the config resolves now (``render_resolved``); the machine ``code``
#: rides verbatim either way. New hold copy goes here, never into the table.
#: The copy lives with the other held-message copy (``cli.team_bridge_hold``,
#: also rendered server-side by ``hold_release``): it crosses the wire as a
#: FINISHED string, so it need not ride the eager ``wire.errors.*`` bundle.
_HOLD_REFUSAL_COPY: dict[str, Callable[[], Any]] = {
    "hold_superseded": _hold_copy.superseded_body,
}

HOLDS_QUERY_PARAMS = frozenset({"expected_account_id"})


class TeamBridgeHoldDecision(_Strict):
    """Deliver/Discard body: exactly one of ``body_sha256`` or ``hold_receipt``.

    ``body_sha256`` is the hash of the body the card showed. ``hold_receipt``
    is the list's ``discard_receipt`` for a hold whose body can no longer be
    loaded (expired at the hub, owner-audit unavailable): it binds the local
    hold record, is accepted by Discard only, and Deliver answers 422 for it.
    """

    expected_account_id: str = Field(min_length=1, max_length=128)
    conversation_id: str = Field(min_length=1, max_length=128)
    body_sha256: str | None = Field(default=None, min_length=64, max_length=64)
    hold_receipt: str | None = Field(default=None, min_length=64, max_length=64)

    @model_validator(mode="after")
    def _grammar(self) -> "TeamBridgeHoldDecision":
        if not is_account_id(self.expected_account_id):
            raise ValueError("expected_account_id is outside the accepted grammar")
        if not re.fullmatch(CONVERSATION_ID_PATTERN, self.conversation_id):
            raise ValueError("conversation_id is outside the accepted grammar")
        if (self.body_sha256 is None) == (self.hold_receipt is None):
            raise ValueError("exactly one of body_sha256 or hold_receipt is required")
        for value in (self.body_sha256, self.hold_receipt):
            if value is not None and not re.fullmatch(r"[0-9a-f]{64}", value):
                raise ValueError("body_sha256 and hold_receipt must be lowercase sha256 hex")
        return self


def _raise_hold(code: str) -> NoReturn:
    status, message = _HOLD_REFUSALS.get(code, (409, "the held-message request was refused"))
    copy = _HOLD_REFUSAL_COPY.get(code)
    if copy is not None:
        from local_operator.i18n.messages import render_resolved

        message = render_resolved(copy())
    raise HTTPException(status, {"code": code, "message": message})


async def _hold_owner(
    config_manager: ConfigManager, expected_account_id: str, *, wire: Any = None
) -> Any:
    """The committed owner the captured account names, or the read slice's refusal."""

    from local_operator.team_bridge.client import BridgeRefusal, BridgeSignInRequired
    from local_operator.team_bridge.read_context import (
        ReadRefused,
        resolve_read_context,
    )

    try:
        context = await resolve_read_context(
            config_manager.config_dir, expected_account_id=expected_account_id, wire=wire
        )
    except BridgeSignInRequired as exc:
        _raise_sign_in(exc)
    except BridgeRefusal as exc:
        _raise_bridge(exc)
    except ReadRefused as exc:
        _raise_read(exc.code)
    return context.owner


@router.get("/v1/desktop/team-bridge/holds", response_model=CRUDResponse[Any])
async def list_holds(
    request: Request,
    response: Response,
    expected_account_id: str | None = Query(default=None),
    config_manager: ConfigManager = Depends(get_config_manager),
) -> CRUDResponse[Any]:
    """This machine's held conversation messages: ids, times, kind, ``releasable``.

    No body, label, category or reason: the renderer joins the owner-audit page
    for sender and body (DESIGN §7.1).
    """

    response.headers["Cache-Control"] = OWNER_AUDIT_CACHE_CONTROL
    if set(request.query_params) - HOLDS_QUERY_PARAMS or not is_account_id(
        expected_account_id or ""
    ):
        _raise_read("invalid_request")
    from local_operator.server.utils import desktop_team_bridge_holds as holds
    from local_operator.team_bridge.client import BridgeRefusal, BridgeSignInRequired
    from local_operator.team_bridge.read_context import (
        ReadRefused,
        recheck_read_owner,
        wire_for,
    )

    wire = wire_for(config_manager.config_dir)
    owner = await _hold_owner(config_manager, str(expected_account_id), wire=wire)
    payload = await run_interactive(request, holds.list_holds, config_manager.config_dir, owner)
    try:
        await recheck_read_owner(config_manager.config_dir, owner, wire=wire)
    except BridgeSignInRequired as exc:
        _raise_sign_in(exc)
    except BridgeRefusal as exc:
        _raise_bridge(exc)
    except ReadRefused as exc:
        _raise_read(exc.code)
    return reply(payload)


@router.get("/v1/desktop/team-bridge/rejections", response_model=CRUDResponse[Any])
async def list_teammate_rejections(
    request: Request,
    response: Response,
    expected_account_id: str | None = Query(default=None),
    config_manager: ConfigManager = Depends(get_config_manager),
) -> CRUDResponse[Any]:
    """Teammates' messages this machine's screening turned away (kept 7 days).

    WHY (operator report 2026-12-18): a teammate's reject raised nothing the
    owner could find. Rows carry ids, display names, the coarse refusal class
    and ``resend_to_account_id`` (the sender's account) for the "ask them to
    send it to you directly" follow-up. No body, category or reason, and no
    deliver route: the hub's reject is terminal and a committed reject receipt
    cannot be superseded, so a reject is never turned into a deliverable here.
    """

    response.headers["Cache-Control"] = OWNER_AUDIT_CACHE_CONTROL
    if set(request.query_params) - HOLDS_QUERY_PARAMS or not is_account_id(
        expected_account_id or ""
    ):
        _raise_read("invalid_request")
    from local_operator.team_bridge.client import BridgeRefusal, BridgeSignInRequired
    from local_operator.team_bridge.read_context import (
        ReadRefused,
        recheck_read_owner,
        wire_for,
    )
    from local_operator.team_bridge.store import Store

    wire = wire_for(config_manager.config_dir)
    owner = await _hold_owner(config_manager, str(expected_account_id), wire=wire)
    rows = await run_interactive(
        request, Store(config_manager.config_dir).teammate_rejects_readonly, owner
    )
    try:
        await recheck_read_owner(config_manager.config_dir, owner, wire=wire)
    except BridgeSignInRequired as exc:
        _raise_sign_in(exc)
    except BridgeRefusal as exc:
        _raise_bridge(exc)
    except ReadRefused as exc:
        _raise_read(exc.code)
    return reply({"items": rows, "count": len(rows)})


async def _decide_hold(
    request: Request,
    response: Response,
    message_id: str,
    body: TeamBridgeHoldDecision,
    config_manager: ConfigManager,
    word: str,
) -> CRUDResponse[Any]:
    response.headers["Cache-Control"] = OWNER_AUDIT_CACHE_CONTROL
    _refuse_write_scope(request)
    if request.query_params or not re.fullmatch(_CONVERSATION_MESSAGE_ID, message_id):
        _raise_hold("invalid_request")
    owner = await _hold_owner(config_manager, body.expected_account_id)
    from local_operator.server.utils import desktop_team_bridge_holds as holds

    try:
        # Off the loop: the signer may wait for a presence gesture.
        payload = await run_interactive(
            request,
            holds.decide,
            config_manager.config_dir,
            owner,
            message_id=message_id,
            conversation_id=body.conversation_id,
            body_sha256=body.body_sha256,
            word=word,
            account_id=body.expected_account_id,
            hold_receipt=body.hold_receipt,
        )
    except holds.HoldRefused as refusal:
        _raise_hold(refusal.code)
    return reply(payload)


class TeamBridgeHoldBatchItem(_Strict):
    """One frozen member of a batch hold decision.

    Regex grammar, exactly-one-proof and ``hold_receipt``-on-Discard-only rules
    live in ``desktop_team_bridge_holds`` so semantic refusals go through
    ``_raise_hold("invalid_request")`` with a machine ``code`` on ``detail``.
    """

    message_id: str = Field(min_length=1, max_length=128)
    conversation_id: str = Field(min_length=1, max_length=128)
    decision_token: str = Field(min_length=1, max_length=128)
    body_sha256: str | None = Field(default=None, min_length=64, max_length=64)
    hold_receipt: str | None = Field(default=None, min_length=64, max_length=64)


class TeamBridgeHoldBatchDecision(_Strict):
    """Batch Deliver/Discard body: frozen explicit selection of 1..BATCH_MAX items."""

    expected_account_id: str = Field(min_length=1, max_length=128)
    word: str = Field(min_length=1, max_length=32)
    items: list[TeamBridgeHoldBatchItem]


@router.post("/v1/desktop/team-bridge/holds/batch", response_model=CRUDResponse[Any])
async def decide_hold_batch(
    request: Request,
    response: Response,
    payload: Any = Body(...),
    config_manager: ConfigManager = Depends(get_config_manager),
) -> CRUDResponse[Any]:
    """Sign ONE exact frozen selection once and commit all member releases, or none."""

    from pydantic import ValidationError

    from local_operator.server.utils import desktop_team_bridge_holds as holds
    from local_operator.team_bridge.store import StoreRefused

    response.headers["Cache-Control"] = OWNER_AUDIT_CACHE_CONTROL
    _refuse_write_scope(request)
    if request.query_params:
        _raise_hold("invalid_request")
    try:
        body = TeamBridgeHoldBatchDecision.model_validate(payload)
    except (ValidationError, ValueError, TypeError, RecursionError):
        # Uniform closed 422 (detail.code == "invalid_request"), never a raw
        # pydantic error list, for extra keys (`all`), missing decision_token,
        # wrong types or over-cap arrays alike.
        _raise_hold("invalid_request")

    expected_account_id = body.expected_account_id
    items = [item.model_dump() for item in body.items]
    root = config_manager.config_dir

    async def live_owner() -> Any:
        return await _hold_owner(config_manager, expected_account_id)

    try:
        # Off the loop: prepare reads the store, sign may block on Touch ID, and
        # the OAuth owner is re-checked AFTER signing and BEFORE any write lock.
        owner = await live_owner()
        prepared = await run_interactive(
            request,
            holds.prepare_batch,
            root,
            owner,
            word=body.word,
            account_id=expected_account_id,
            items=items,
        )
        if isinstance(prepared, dict):
            # Exact committed retry: still re-verify the captured account did
            # not change underneath the read before returning receipts.
            if await live_owner() != owner:
                _raise_hold("snapshot_stale")
            return reply(prepared)
        rebound, signature, key_id, window_cert = await run_interactive(
            request, holds.sign_prepared_batch, root, owner, prepared
        )
        if await live_owner() != owner:
            _raise_hold("snapshot_stale")
        return reply(
            await run_interactive(
                request,
                holds.commit_batch,
                root,
                owner,
                rebound,
                signature,
                key_id,
                window_cert,
            )
        )
    except holds.HoldRefused as refusal:
        _raise_hold(refusal.code)
    except StoreRefused:
        _raise_hold("state_unavailable")


@router.post("/v1/desktop/team-bridge/holds/{message_id}/deliver", response_model=CRUDResponse[Any])
async def deliver_hold(
    request: Request,
    response: Response,
    message_id: str,
    body: TeamBridgeHoldDecision,
    config_manager: ConfigManager = Depends(get_config_manager),
) -> CRUDResponse[Any]:
    """Sign the person's Deliver: their agent may read this held message (only read it)."""

    return await _decide_hold(request, response, message_id, body, config_manager, "deliver")


@router.post("/v1/desktop/team-bridge/holds/{message_id}/discard", response_model=CRUDResponse[Any])
async def discard_hold(
    request: Request,
    response: Response,
    message_id: str,
    body: TeamBridgeHoldDecision,
    config_manager: ConfigManager = Depends(get_config_manager),
) -> CRUDResponse[Any]:
    """Sign the person's Discard: the sender is told it was not delivered."""

    return await _decide_hold(request, response, message_id, body, config_manager, "discard")


# -- approvals: pending requests, human batch decide, the decision ledger ----
#
# The desktop half of the approvals flow (TEAM-BRIDGE.md §10.2–§10.4); the
# harness logic, and the WHY of each rule, live in ``team_bridge/approvals.py``.
#
# ORDINARY APPROVALS NEVER RAISE AN OS PROMPT (decision a-856f, 2026-11-15).
# Every route here sits behind ``require_desktop`` (the desktop bearer, plus
# the Origin allowlist for browser-shaped callers); a decision is authorized by
# that bearer and the human's explicit per-item selection, recorded in the
# intent ledger before any hub call and audited by the hub's decision ledger.
# Until a-856f the batch decide also required an operator presence signature
# (a Touch ID sheet per decision, refused outright on hosts without a
# presence-gated key). The operator ruled that a terrible experience, it
# blocked every host without biometrics, and it never covered same-user
# processes anyway: ``auth.db``'s hub tokens let one POST the hub's decide
# directly (PR #4099 security round 2, S-9). The trade-off is stated in
# ``team_bridge/approvals.py``: the bearer sits in a 0600 file a same-uid
# process can read (S-1), so such a process can decide as auth.db already
# lets it. ``…/requests/decide/authorize`` stays as a NON-PROMPTING
# compatibility shim, because the shipped desktop (v0.58.x) calls it before
# ``…/decide`` and sends its ``operator_proof`` back verbatim.
#
# ONE WORD PER ASK (design (c)). A batch word the hub has not confirmed is
# never sent by a batch that does not name it; a selection naming the OTHER
# word is refused whole (409 ``earlier_decision_unconfirmed``) by the
# ``…/authorize`` shim and by ``…/decide`` before any intent write or hub call.

#: Query names the two approvals reads accept; anything else is refused, not
#: dropped (the inbox read's closed-table rule).
_APPROVALS_LIST_PARAMS = frozenset({"expected_account_id", "after", "limit"})
_APPROVALS_LEDGER_PARAMS = frozenset({"expected_account_id", "after", "limit", "role"})

#: The batch decide's refusals, WRITE-shaped (QA Q1: a decision is not a read).
#: Codes not listed here fall through to the read table, whose sentences are
#: about the bridge's standing (sign-in, consent) and read the same for both.
_DECIDE_REFUSALS: dict[str, tuple[int, str]] = {
    "invalid_request": (422, "this decision named a value the approvals decide does not accept"),
    "account_mismatch": (
        409,
        "this decision was made for a different account; sign in as that account and try again",
    ),
    # No ``operator_presence_required`` / ``operator_signature_*`` /
    # ``operator_prompt_*`` codes any more: nothing in this flow prompts or
    # verifies a presence signature (decision a-856f), so no path raises them.
    "earlier_decision_unconfirmed": (
        409,
        "an earlier decision on this request has not been confirmed yet; select it again "
        "with the same answer to send it — nothing was decided",
    ),
}


def _raise_decide(code: str, details: dict[str, Any] | None = None) -> NoReturn:
    """One batch-decide refusal; unlisted codes take the read table's entry."""

    if code not in _DECIDE_REFUSALS:
        _raise_read(code)
    status, message = _DECIDE_REFUSALS[code]
    payload: dict[str, Any] = {"code": code, "message": message}
    if details:
        payload["details"] = details
    headers = None
    if details and "retry_after_s" in details:
        headers = {"Retry-After": str(details["retry_after_s"])}
    raise HTTPException(status, payload, headers=headers)


class ApprovalsQuery(_Strict):
    """The approvals reads' query, grammar-checked before any I/O."""

    expected_account_id: str = Field(min_length=1, max_length=128)
    after: str | None = Field(default=None, max_length=512)
    limit: int = Field(default=50, ge=1, le=100)
    role: Literal["made", "requested"] = "made"

    @model_validator(mode="after")
    def _grammar(self) -> "ApprovalsQuery":
        from local_operator.team_bridge.read_context import CURSOR_PATTERN

        if not is_account_id(self.expected_account_id):
            raise ValueError("expected_account_id is outside the accepted grammar")
        if self.after is not None and re.fullmatch(CURSOR_PATTERN, self.after) is None:
            raise ValueError("after is outside the accepted grammar")
        return self


class ApprovalDecisionIn(_Strict):
    """One explicitly selected item: a request id and the human's word."""

    message_id: str = Field(min_length=1, max_length=80)
    decision: Literal["approve", "deny"]

    @model_validator(mode="after")
    def _grammar(self) -> "ApprovalDecisionIn":
        from local_operator.team_bridge.read_context import MESSAGE_ID_PATTERN

        if re.fullmatch(MESSAGE_ID_PATTERN, self.message_id) is None:
            raise ValueError("message_id is outside the accepted grammar")
        return self


class ApprovalsSelectionIn(_Strict):
    """The selection body (``…/decide/authorize``). ``items`` ≤50 (§10.2).

    No "all" flag exists and none may be added: §10.2's select-and-approve is
    per item, so the client names every request the human selected.
    """

    expected_account_id: str = Field(min_length=1, max_length=128)
    items: list[ApprovalDecisionIn] = Field(min_length=1)

    @model_validator(mode="after")
    def _grammar(self) -> "ApprovalsSelectionIn":
        if not is_account_id(self.expected_account_id):
            raise ValueError("expected_account_id is outside the accepted grammar")
        return self


class OperatorProofIn(_Strict):
    """What the ``…/decide/authorize`` shim returned, echoed to ``…/decide``.

    ACCEPTED AND IGNORED (decision a-856f). The shipped desktop (v0.58.x) sends
    it back verbatim, so the shape is still grammar-checked — a strict body
    must not start 422-ing an existing client — but nothing is verified: it
    carries no authority and its absence is fine.
    """

    challenge: str = Field(pattern=r"^[0-9a-f]{64}$")
    sig: str = Field(min_length=2, max_length=320, pattern=r"^[0-9a-f]+$")
    key_id: str = Field(min_length=1, max_length=128)


class ApprovalsAuthorizeIn(ApprovalsSelectionIn):
    """The ``…/decide/authorize`` body: the selection plus an optional ``client_ref``.

    ``client_ref`` was the caller's correlation value for the retired prompt's
    feed frame (S-6). It is still accepted, and grammar-checked, so the shipped
    desktop's body is not refused; nothing reads it any more (S-2, a-856f).
    Lowercase hex, at most 32 characters: bounded, and incapable of carrying
    copy that could pass for daemon text.
    """

    client_ref: str | None = Field(default=None, pattern=r"^[0-9a-f]{1,32}$")


class ApprovalsDecideIn(ApprovalsSelectionIn):
    """The batch decide body: the selection, plus the shim's ignored proof."""

    operator_proof: OperatorProofIn | None = None


def _approvals_query(request: Request, accepted: frozenset[str]) -> ApprovalsQuery:
    from pydantic import ValidationError

    params = request.query_params
    if set(params) - accepted or any(len(params.getlist(name)) != 1 for name in params):
        _raise_read("invalid_request")
    try:
        return ApprovalsQuery.model_validate(dict(params))
    except ValidationError:
        _raise_read("invalid_request")


async def _approvals_context(
    config_manager: ConfigManager,
    expected_account_id: str,
    refuse: Callable[[str], NoReturn] = _raise_read,
) -> Any:
    """The committed owner + pinned access the captured account names (read rules)."""

    from local_operator.team_bridge.client import BridgeRefusal, BridgeSignInRequired
    from local_operator.team_bridge.read_context import (
        ReadRefused,
        resolve_read_context,
        wire_for,
    )

    wire = wire_for(config_manager.config_dir)
    try:
        context = await resolve_read_context(
            config_manager.config_dir, expected_account_id=expected_account_id, wire=wire
        )
    except BridgeSignInRequired as exc:
        _raise_sign_in(exc)
    except BridgeRefusal as exc:
        _raise_bridge(exc)
    except ReadRefused as exc:
        refuse(exc.code)
    return wire, context


async def _selection_body(request: Request, model: type[ApprovalsSelectionIn]) -> Any:
    """Parse a selection body; refused WHOLE (422) before any lookup or hub call.

    The ≤50 bound is checked on the RAW list, before model validation, so an
    oversized body is refused by its size alone (and its items never parsed).
    """

    from local_operator.team_bridge import approvals

    _refuse_write_scope(request)
    if request.query_params:
        _raise_decide("invalid_request")
    try:
        raw = await request.json()
    except ValueError:
        _raise_decide("invalid_request")
    if isinstance(raw, Mapping) and isinstance(raw.get("items"), list):
        if len(raw["items"]) > approvals.BATCH_MAX:
            _raise_decide(
                "invalid_request",
                {"field": "items", "rule": "max_items", "max": approvals.BATCH_MAX},
            )
    try:
        body = model.model_validate(raw)
        selection = approvals.parse_selection(item.model_dump() for item in body.items)
    except ValueError:
        _raise_decide("invalid_request")
    return body, selection


async def _decide_context(config_manager: ConfigManager, expected_account_id: str) -> Any:
    wire, context = await _approvals_context(config_manager, expected_account_id, _raise_decide)
    if getattr(context, "read_only", False):
        # Retained-history standing (the local switch is off) reads; it never
        # decides — a decision is new outbound work under the owner's authority.
        _raise_decide("bridge_off")
    return wire, context


@router.get("/v1/desktop/team-bridge/requests", response_model=CRUDResponse[Any])
async def list_requests(
    request: Request, config_manager: ConfigManager = Depends(get_config_manager)
) -> CRUDResponse[Any]:
    """Pending requests addressed to me, one cursor page (``limit`` ≤100).

    Reference fields only (``approvals.request_rows``): ids, request state and
    expiry, the hub-resolved sender identity, the local ask the item joins to,
    and on decidable rows the ask card's screened ``excerpt``. No body, no
    screening rationale.

    PAGING (review R1-4): ``pending_count`` counts the DECIDABLE rows on THIS
    page — the ones an "approve all" can act on — not every row; ``has_more``
    (``next_cursor`` non-null) says more requests wait beyond it, so a badge
    should read "N+" then. Pass ``after=<next_cursor>`` for the next page.

    Before projecting, a request the decision ledger already shows as decided
    but whose local ask is still open is settled (R1-1, no POST — see
    ``approvals.reconcile_with_ledger``). The ledger is read only when that can
    matter: an unconfirmed batch intent exists, or this is the last page and a
    decidable local ask is missing from the hub's pending set.
    """

    from local_operator.team_bridge import approvals

    query = _approvals_query(request, _APPROVALS_LIST_PARAMS)
    wire, context = await _approvals_context(config_manager, query.expected_account_id)
    config_dir = Path(config_manager.config_dir)
    page = await _conversation_reply(
        wire.requests(
            tenant_id=context.tenant_id,
            state="pending",
            after=query.after,
            limit=query.limit,
            access=context.access,
        )
    )
    items = page.get("items") or []
    # OFF THE LOOP, like every local read below: the index scan walks one file per
    # session with asks and the intent ledger is SQLite. On the loop this froze
    # the whole server while other threads were in the same index.
    asks = await run_interactive(request.app, approvals.bridge_asks_by_message, config_dir)
    listed = {
        str((item.get("message") or {}).get("id") or "")
        for item in items
        if isinstance(item, Mapping) and isinstance(item.get("message"), Mapping)
    }
    stranded = page.get("next_cursor") is None and any(
        ask.status in ("open", "timed_out") and message_id not in listed
        for message_id, ask in asks.items()
    )
    if stranded or await run_interactive(
        request.app, approvals.has_batch_leftovers, config_dir, context.owner
    ):
        ledger = await _conversation_reply(
            wire.decisions(
                tenant_id=context.tenant_id, role="made", limit=100, access=context.access
            )
        )
        if await approvals.reconcile_with_ledger(
            config_dir, context.owner, ledger.get("items") or []
        ):
            asks = await run_interactive(request.app, approvals.bridge_asks_by_message, config_dir)
    unsent = await run_interactive(
        request.app, approvals.unsent_decisions, config_dir, context.owner, asks
    )
    # Pure projection of what was just read; nothing here touches disk.
    rows = approvals.request_rows(items, asks, tenant_id=context.tenant_id, unsent=unsent)
    return reply(
        {
            "tenant_id": context.tenant_id,
            "items": rows,
            "pending_count": sum(1 for row in rows if row["decidable"]),
            "next_cursor": page.get("next_cursor"),
            "has_more": page.get("next_cursor") is not None,
        }
    )


#: ``expires_s`` the ``…/authorize`` shim reports. The shipped desktop reads it
#: to time out its confirm step; 30 was the retired challenge lifetime, kept so
#: that client behaves exactly as before. Nothing expires server-side.
_AUTHORIZE_SHIM_EXPIRES_S = 30


@router.post("/v1/desktop/team-bridge/requests/decide/authorize", response_model=CRUDResponse[Any])
async def authorize_decision(
    request: Request, config_manager: ConfigManager = Depends(get_config_manager)
) -> CRUDResponse[Any]:
    """COMPATIBILITY SHIM: answer at once, never prompt (decision a-856f).

    The shipped desktop (v0.58.x) calls this before ``…/decide`` and echoes
    its ``operator_proof`` back. It used to mint a challenge and raise the OS
    Touch ID sheet; ordinary approvals no longer prompt, so it now only runs
    the checks that are not about presence and returns the same response
    shape: ``{operator_proof: {challenge, sig, key_id}, selection_digest,
    expires_s}``. The proof is an UNSIGNED placeholder (``key_id`` is
    ``unsigned``) that ``…/decide`` ignores — it carries no authority. No
    signer, keychain or OS call is made, and no hub call either.

    Refusals: a malformed selection (422), the account fence, ``bridge_off``,
    and ``earlier_decision_unconfirmed`` (409, ``details.items``) — the same
    whole-batch refusal ``…/decide`` would give, surfaced at the step the old
    client expects it.

    NO FEED FRAME (PR #4208 security round 1, S-2). This route used to publish
    ``team_bridge_authorize`` frames so the desktop could show what a Touch ID
    prompt was for and flag one it did not start. With no prompt, the shipped
    desktop renders nothing for a lone ``signed`` frame (its model only closes
    a notice a ``prompting`` frame opened), and ``…/decide`` can be called
    without this step anyway, so a frame here would claim a detection signal
    that does not exist. A decision made outside the desktop is visible after
    the fact in the hub decision ledger (``…/decisions``) and as a settled ask.
    ``client_ref`` is still accepted (grammar-checked) for the shipped client.
    """

    from local_operator.team_bridge import approvals

    body, selection = await _selection_body(request, ApprovalsAuthorizeIn)
    _wire, context = await _decide_context(config_manager, body.expected_account_id)
    config_dir = Path(config_manager.config_dir)
    conflicts = await run_interactive(
        request.app, approvals.conflicting_selection, config_dir, context.owner, selection
    )
    if conflicts:
        _raise_decide("earlier_decision_unconfirmed", {"items": conflicts})
    return reply(
        {
            # Shaped to pass ``OperatorProofIn`` when echoed: 64-hex challenge,
            # hex ``sig``, non-empty ``key_id``. Deliberately not a signature.
            "operator_proof": {
                "challenge": secrets.token_hex(32),
                "sig": "00",
                "key_id": "unsigned",
            },
            "selection_digest": approvals.selection_digest(
                account_id=body.expected_account_id,
                tenant_id=context.tenant_id,
                selection=selection,
            ),
            "expires_s": _AUTHORIZE_SHIM_EXPIRES_S,
        }
    )


@router.post("/v1/desktop/team-bridge/requests/decide", response_model=CRUDResponse[Any])
async def decide_requests(
    request: Request, config_manager: ConfigManager = Depends(get_config_manager)
) -> CRUDResponse[Any]:
    """Decide the human's EXPLICIT selection (≤50). Never prompts (a-856f).

    Authorized by the desktop bearer (``require_desktop``) and the explicit
    per-item selection; ``operator_proof`` is accepted for the shipped desktop
    and ignored. Refused WHOLE with zero hub calls: a malformed body, more
    than 50 items, a duplicate id (422 ``invalid_request``); the account
    fence; ``bridge_off``; and a selection naming the other word than an
    unconfirmed earlier batch decision (409 ``earlier_decision_unconfirmed``).
    Otherwise each item gets ``{message_id, decision, sent, ask_settled,
    status | error}``; only items whose local ask and owner binding verify are
    recorded in the intent ledger and sent, in ONE hub batch call carrying
    exactly the selected pairs.
    """

    from local_operator.team_bridge import approvals
    from local_operator.team_bridge.client import BridgeRefusal, BridgeSignInRequired

    body, selection = await _selection_body(request, ApprovalsDecideIn)
    wire, context = await _decide_context(config_manager, body.expected_account_id)
    # One word per ask (design (c)): a selection naming the other word than an
    # unconfirmed batch is refused WHOLE — before any intent write and with
    # zero hub calls — whether or not the caller went through ``…/authorize``.
    conflicts = await run_interactive(
        request.app,
        approvals.conflicting_selection,
        Path(config_manager.config_dir),
        context.owner,
        selection,
    )
    if conflicts:
        _raise_decide("earlier_decision_unconfirmed", {"items": conflicts})
    try:
        outcome = await approvals.decide_selection(
            wire,
            selection,
            config_dir=Path(config_manager.config_dir),
            owner=context.owner,
            access=context.access,
            expected_account_id=body.expected_account_id,
            # The batch's intent-ledger tag. It was the challenge prefix while
            # a proof existed; a daemon-minted token keeps it unique per batch
            # and out of the caller's hands.
            batch_ref=f"{approvals.BATCH_INTENT_PREFIX}{secrets.token_hex(8)}",
        )
    except BridgeSignInRequired as exc:
        _raise_sign_in(exc)
    except BridgeRefusal as exc:
        _raise_bridge(exc)
    return reply(outcome)


#: The sentence a desktop CARD answer gets for each per-item refusal of the
#: single-item decide (``decide_request_from_card``). Card copy, not batch copy:
#: one request, answered on its own card. Codes not listed read as
#: ``_CARD_REFUSAL_DEFAULT``; every one of them means nothing was decided.
_CARD_REFUSALS: dict[str, str] = {
    "no_open_ask": "this request is no longer waiting for a decision",
    # The runtime door's own sentence (``Session.bridge_decide``), so a card
    # reads the same whichever door decides it.
    "not_a_decision_word": "that is not an answer this request accepts — choose Approve or Deny.",
    # Sent, but the hub did not confirm it: its answer omitted the item (it
    # may be committed) or reported a transient per-item error. Answering
    # again is safe — the recorded intent is reused, and a committed request
    # answers ``request_already_decided`` (PR #4208 review round 2, R2-2).
    "sent_unconfirmed": (
        "the decision was sent but Team Bridge has not confirmed it yet; it may already be "
        "decided — answering again is safe"
    ),
    "answered_on_card": "this request was already answered on its card",
    "owner_changed": (
        "Team Bridge was set up again since this request arrived, so it can no longer be "
        "decided here"
    ),
    "not_designated": (
        "this request belongs to a session that is no longer your Team Bridge session"
    ),
    "feature_off": "Team Bridge is off on this machine; turn it on to decide this request",
    "consent_revoked": "Team Bridge is off on this machine; turn it on to decide this request",
    "earlier_decision_unconfirmed": _DECIDE_REFUSALS["earlier_decision_unconfirmed"][1],
    "request_already_decided": "this request was already decided",
    "request_withdrawn": "the sender withdrew this request",
    "request_revoked": "the sender withdrew this request",
    "request_expired": "this request has expired",
}
_CARD_REFUSAL_DEFAULT = "the decision could not be sent; nothing was decided — try again"


async def decide_request_from_card(
    config_dir: Path, *, ask_id: str, message_id: str, word: str
) -> str | None:
    """Decide ONE Team Bridge request answered on its desktop card, with no prompt.

    WHY (decision a-856f; PR #4208 security round 1, S-1). The card's normal
    door is the session runtime's ``bridge_decide``, which the attach client
    signs with the operator key (an OS Touch ID sheet) whenever the desktop
    backend did not start that session's runtime — a terminal-started
    designated session, for one. That is exactly the prompt a-856f rules out,
    and it protected nothing: the bearer-only ``…/requests/decide`` already
    decides the same ask. So the desktop answer route calls this instead when
    the facade reports the decision would be signed
    (``AttachedSession.bridge_decide_signature_free``). ``site:v1:`` cards never
    come here: a node's browser extension re-verifies their signature.

    Same authority and audit as the Approvals list: the caller is behind the
    desktop bearer, the item is ONE explicit ``(message_id, word)`` the person
    tapped, it must resolve to THIS card's ask (``ask_id`` — a re-raised ask is
    a different decision), and ``approvals.decide_selection`` re-checks the
    local ask, owner binding and designated session, records the intent before
    the hub call and settles the ask afterwards. The account is the committed
    owner's: the ask was issued under that binding and the decide re-checks it.

    Returns ``None`` when no ask on this machine matches; the route then
    refuses with ``no_open_ask`` rather than falling through to the signing
    door (R2-1). Returns ``"decided"`` on
    success. Raises ``ValueError`` carrying the card sentence on any refusal.
    """

    from local_operator.team_bridge import approvals
    from local_operator.team_bridge.client import BridgeRefusal, BridgeSignInRequired
    from local_operator.team_bridge.decide import HUMAN_DECISION_WORDS
    from local_operator.team_bridge.read_context import (
        ReadRefused,
        resolve_read_context,
        wire_for,
    )
    from local_operator.team_bridge.store import Store, StoreRefused

    # FIRST, before any store read or intent write (PR #4208 security round 2,
    # S-4): ``bridge_decision_target`` passes an unrecognised card value through
    # lower-cased, and a word outside the closed set must never be recorded.
    if word not in HUMAN_DECISION_WORDS:
        raise ValueError(_CARD_REFUSALS["not_a_decision_word"])
    # ``to_thread`` rather than the interactive lane: this door is handed a
    # config dir, not the request, so it has no ``app.state.executors`` to name.
    asks = await asyncio.to_thread(approvals.bridge_asks_by_message, config_dir)
    ask = asks.get(message_id)
    if ask is None or ask.ask_id != ask_id:
        return None
    try:
        owner = await asyncio.to_thread(Store(config_dir).active_owner_readonly)
    except StoreRefused:
        owner = None
    if owner is None:
        raise ValueError(_CARD_REFUSALS["owner_changed"])
    wire = wire_for(config_dir)
    try:
        context = await resolve_read_context(
            config_dir, expected_account_id=str(owner.account_id), wire=wire
        )
        if getattr(context, "read_only", False):
            raise ValueError(_CARD_REFUSALS["feature_off"])
        selection = [approvals.Selection(message_id, word)]
        if await asyncio.to_thread(
            approvals.conflicting_selection, config_dir, context.owner, selection
        ):
            raise ValueError(_CARD_REFUSALS["earlier_decision_unconfirmed"])
        outcome = await approvals.decide_selection(
            wire,
            selection,
            config_dir=config_dir,
            owner=context.owner,
            access=context.access,
            expected_account_id=str(owner.account_id),
            batch_ref=f"{approvals.BATCH_INTENT_PREFIX}{secrets.token_hex(8)}",
        )
    except BridgeSignInRequired:
        raise ValueError("sign in to Team Bridge again to decide this request") from None
    except (BridgeRefusal, ReadRefused):
        raise ValueError(_CARD_REFUSAL_DEFAULT) from None
    (result,) = outcome["results"]
    if result.get("status"):
        return "decided"
    error = str(result.get("error") or "")
    if result.get("sent") and error not in approvals.TERMINAL_ITEM_ERRORS:
        # ``decide_selection`` marks a sent item the hub's answer omitted as
        # ``messaging_unavailable`` (it may be committed; review R1-2 of PR
        # #4099), and a transient per-item error the same way. Neither is
        # "nothing was decided" (R2-2): the ledger reconciles a committed one on
        # the next list read, and a retry reuses the recorded intent.
        raise ValueError(_CARD_REFUSALS["sent_unconfirmed"])
    raise ValueError(_CARD_REFUSALS.get(error, _CARD_REFUSAL_DEFAULT))


@router.get("/v1/desktop/team-bridge/decisions", response_model=CRUDResponse[Any])
async def list_decisions(
    request: Request, config_manager: ConfigManager = Depends(get_config_manager)
) -> CRUDResponse[Any]:
    """The decision ledger (§10.4): who asked, who decided, the decision, when.

    ``role`` is ``made`` (default) or ``requested``; cursor-paginated (≤100).
    References only — the decider's note and the body hash stay on the hub;
    rows naming another tenant are dropped.
    """

    from local_operator.team_bridge import approvals

    query = _approvals_query(request, _APPROVALS_LEDGER_PARAMS)
    wire, context = await _approvals_context(config_manager, query.expected_account_id)
    page = await _conversation_reply(
        wire.decisions(
            tenant_id=context.tenant_id,
            role=query.role,
            after=query.after,
            limit=query.limit,
            access=context.access,
        )
    )
    return reply(
        {
            "tenant_id": context.tenant_id,
            "role": query.role,
            "items": approvals.ledger_rows(page.get("items") or [], tenant_id=context.tenant_id),
            "next_cursor": page.get("next_cursor"),
        }
    )


# -- Desktop Vault metadata proxy (S-10, RFC v2 §3.2.6 / §3.5) ---------------
#
# Four authenticated metadata-only endpoints for the desktop renderer's Vault
# pills, Vault picker, and entitlement status, plus ONE monotone-reducing
# emergency card-freeze proxy (``POST .../freeze-card``). NEVER expose reveal,
# unfreeze, cancel, ephemeral-key, or item-write endpoints here: secret
# plaintext and raw PAN/CVC stay out of the desktop backend, and human reveals
# happen in the signed-in Radient Console. Every route pins
# ``Depends(require_desktop)`` explicitly and validates path/query parameters
# against strict regexes before touching ``VaultClient`` (imported
# function-locally to preserve boot time).


def _vault_bad_request(message: str = "invalid Vault request parameter") -> NoReturn:
    raise HTTPException(400, {"code": "invalid_request", "message": message})


def _parse_vault_paging(
    request: Request, *, allowed_keys: frozenset[str]
) -> tuple[str | None, int | None]:
    if set(request.query_params) - allowed_keys:
        _vault_bad_request("unexpected query parameter")
    cursor: str | None = None
    cursors = request.query_params.getlist("cursor")
    if len(cursors) > 1:
        _vault_bad_request("duplicate cursor parameter")
    if cursors:
        raw_cursor = cursors[0]
        if _VAULT_CURSOR.fullmatch(raw_cursor) is None:
            _vault_bad_request("invalid cursor")
        cursor = raw_cursor
    limit: int | None = None
    limits = request.query_params.getlist("limit")
    if len(limits) > 1:
        _vault_bad_request("duplicate limit parameter")
    if limits:
        try:
            parsed = int(limits[0])
        except ValueError:
            _vault_bad_request("invalid limit")
        if not 1 <= parsed <= 100:
            _vault_bad_request("limit must be between 1 and 100")
        limit = parsed
    return cursor, limit


def _desktop_vault_client(config_manager: ConfigManager) -> Any:
    """Resolve the signed-in person's ``VaultClient`` lazily (no module-scope httpx)."""

    from local_operator.vault_agent.resolve import default_client_factory

    client = default_client_factory(config_manager.config_dir)
    if client is None:
        raise HTTPException(
            401,
            {
                "code": "signin_required",
                "message": "sign in to Radient to read Vault metadata",
            },
        )
    return client


async def _desktop_vault_call(
    config_manager: ConfigManager,
    fn: Callable[[Any], dict[str, Any]],
    *,
    target: Any = None,
) -> dict[str, Any]:
    """Resolve ``VaultClient`` and run one blocking metadata read off the event loop.

    ``default_client_factory`` delegates to ``hub_org.eligibility.person_client``,
    which calls ``asyncio.run(...)`` internally and must never be invoked directly
    on FastAPI's running event loop.
    """

    from local_operator.clients._http import APIError

    def _run() -> dict[str, Any]:
        client = _desktop_vault_client(config_manager)
        return fn(client)

    try:
        return await run_interactive(target, _run)
    except HTTPException:
        raise
    except APIError as exc:
        status = (
            exc.status_code
            if isinstance(exc.status_code, int) and 400 <= exc.status_code < 600
            else 502
        )
        code = str(exc.code or "vault_error")
        raise HTTPException(
            status,
            {"code": code, "message": str(exc) or code},
        ) from None
    except ValueError:
        _vault_bad_request()
    except Exception:  # noqa: BLE001 - transport or client fault never leaks tracebacks
        raise HTTPException(
            502,
            {"code": "vault_unreachable", "message": "could not reach Radient Vault"},
        ) from None


@router.get(
    "/v1/desktop/vault/status",
    response_model=CRUDResponse[Any],
    dependencies=[Depends(require_desktop)],
)
async def desktop_vault_status(
    request: Request,
    config_manager: ConfigManager = Depends(get_config_manager),
) -> CRUDResponse[Any]:
    """Metadata-only Vault entitlement and status for one tenant (S-10)."""

    if set(request.query_params) - {"tenant_id"}:
        _vault_bad_request("unexpected query parameter")
    tenants = request.query_params.getlist("tenant_id")
    if len(tenants) != 1 or _VAULT_TENANT_UUID.fullmatch(tenants[0]) is None:
        _vault_bad_request("tenant_id must be a valid UUID")
    tenant_id = tenants[0]
    result = await _desktop_vault_call(
        config_manager, lambda client: client.status(tenant_id), target=request
    )
    return reply(result)


_VaultOnboardingResponse = (
    CRUDResponse[vault_onboarding.VaultOnboardingResult]
    | CRUDResponse[vault_onboarding.VaultGuidedOnboardingResult]
)


@router.get(
    _VAULT_ONBOARDING_PATH,
    response_model=_VaultOnboardingResponse,
    dependencies=[Depends(require_desktop)],
    # Inspect the raw multimap rather than allowing scalar query coercion to
    # discard a conflicting account or workspace before validation.
    openapi_extra={
        "parameters": [
            {
                "name": "expected_account_id",
                "in": "query",
                "required": True,
                "description": "The captured Radient account ID (UUID or legacy acc_ ID).",
                "schema": {"type": "string"},
            },
            {
                "name": "tenant_id",
                "in": "query",
                "required": False,
                "schema": {"type": "string", "pattern": _VAULT_TENANT_UUID.pattern},
            },
            {
                "name": "view",
                "in": "query",
                "required": False,
                "description": "Omit for v1 discovery; guided returns a display-only v2 snapshot.",
                "schema": {"type": "string", "const": "guided"},
            },
        ],
    },
    responses={
        200: {
            "headers": {"Cache-Control": {"schema": {"type": "string", "const": "no-store"}}},
        },
        401: {"description": "Sign-in required"},
        404: {"description": "Workspace not found"},
        409: {"description": "Signed-in account changed"},
        422: {"description": "Invalid or ambiguous query"},
        429: {
            "description": "Guided discovery rate limited",
            "headers": {"Retry-After": {"schema": {"type": "string"}}},
        },
        502: {"description": "Could not verify Radient identity and memberships"},
    },
)
async def desktop_vault_onboarding(
    request: Request,
    response: Response,
    config_manager: ConfigManager = Depends(get_config_manager),
) -> _VaultOnboardingResponse:
    """Read Vault discovery for the captured person and a verified Team; never start setup."""
    query = request.query_params
    accounts, tenants = query.getlist("expected_account_id"), query.getlist("tenant_id")
    views = query.getlist("view")
    if (
        set(query) - {"expected_account_id", "tenant_id", "view"}
        or (views and views != ["guided"])
        or len(accounts) != 1
        or not is_account_id(accounts[0])
        or len(tenants) > 1
        or (tenants and _VAULT_TENANT_UUID.fullmatch(tenants[0]) is None)
    ):
        vault_onboarding.refuse(422, "invalid_request", "Invalid Vault onboarding query")
    result = await vault_onboarding.read_onboarding(
        config_manager.config_dir, accounts[0], tenants[0] if tenants else None, guided=bool(views)
    )
    response.headers.update(vault_onboarding.NO_STORE)
    return reply(result)


_VAULT_SECRET_RESPONSE_FIELDS: frozenset[str] = frozenset(
    {
        "value",
        "username",
        "mac_key",
        "value_mac_key",
        "sealed",
        "number",
        "pan",
        "cvc",
        "cvv",
        "card_id",
        "stripe_account_id",
        "stripe_issuing_card_id",
        "stripe_connect_account_id",
        "stripe_cardholder_id",
        "billing_address",
        "cardholder_name",
        "ephemeral_key_secret",
    }
)

#: Closed 11-field payment-card pill metadata allowlist (RFC v2 §3.2.6, R-7).
#: Raw Stripe IDs (``ic_...``, ``acct_...``, ``ich_...``), billing PII, and
#: cardholder data are strictly excluded at this proxy boundary.
_VAULT_PAYMENT_CARD_ALLOWED_FIELDS: frozenset[str] = frozenset(
    {
        "brand",
        "last4",
        "exp_month",
        "exp_year",
        "currency",
        "card_status",
        "single_use",
        "spending_limit_minor",
        "spending_interval",
        "spending_remaining_minor",
        "allowed_sites_label",
    }
)

#: Vault-level non-disclosing states where ``payment_card`` MUST be omitted
#: completely so card kind and details stay undisclosed (RFC v2 §3.2.6).
_VAULT_PAYMENT_CARD_NON_DISCLOSING_STATES: frozenset[str] = frozenset(
    {"no_access", "not_found", "frozen", "vault_frozen", "paused"}
)

#: Closed response fields for ``POST /v1/desktop/vault/items/{v}/{i}/freeze-card``.
_VAULT_CARD_FREEZE_RESPONSE_FIELDS: frozenset[str] = frozenset(
    {"card_status", "frozen_at", "state", "kind", "name", "payment_card"}
)


def _is_non_negative_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def _normalize_payment_card_metadata(raw: Any) -> dict[str, Any] | None:
    """Project strictly the closed 11-field ``payment_card`` allowlist (RFC v2 §3.2.6).

    Strips every unknown key (including raw Stripe IDs ``ic_...``, ``acct_...``,
    ``ich_...`` and any PAN/CVC fields) and enforces field types. Omits
    ``spending_remaining_minor`` when ``single_use`` is true or
    ``spending_interval == "per_authorization"`` per RFC v2 §3.2.6.
    """

    if not isinstance(raw, Mapping):
        return None
    normalized: dict[str, Any] = {}
    for key in _VAULT_PAYMENT_CARD_ALLOWED_FIELDS:
        if key not in raw:
            continue
        value = raw[key]
        if key == "brand":
            if isinstance(value, str) and value.strip():
                normalized[key] = value.strip()
        elif key == "last4":
            if isinstance(value, str) and len(value) == 4 and value.isascii() and value.isdigit():
                normalized[key] = value
        elif key == "exp_month":
            if isinstance(value, int) and not isinstance(value, bool) and 1 <= value <= 12:
                normalized[key] = value
        elif key == "exp_year":
            if isinstance(value, int) and not isinstance(value, bool) and 2000 <= value <= 2199:
                normalized[key] = value
        elif key == "currency":
            if (
                isinstance(value, str)
                and len(value.strip()) == 3
                and value.strip().isascii()
                and value.strip().isalpha()
            ):
                normalized[key] = value.strip().lower()
        elif key == "card_status":
            if isinstance(value, str) and value.strip():
                normalized[key] = value.strip().lower()
        elif key == "single_use":
            if isinstance(value, bool):
                normalized[key] = value
        elif key in ("spending_limit_minor", "spending_remaining_minor"):
            if value is None or _is_non_negative_int(value):
                normalized[key] = value
        elif key == "spending_interval":
            if value is None:
                normalized[key] = None
            elif isinstance(value, str) and value.strip():
                normalized[key] = value.strip().lower()
        elif key == "allowed_sites_label":
            if value is None:
                normalized[key] = None
            elif isinstance(value, str):
                cleaned_sites = value.strip()
                normalized[key] = cleaned_sites if cleaned_sites else None

    if normalized.get("single_use") is True or (
        normalized.get("spending_interval") == "per_authorization"
    ):
        normalized.pop("spending_remaining_minor", None)

    if not any(v is not None for v in normalized.values()):
        return None
    return normalized


def _normalize_vault_item_metadata(item: Mapping[str, Any]) -> dict[str, Any]:
    """Normalize a Vault item metadata row for the desktop UI (v2.1 dark boundary).

    Agent-shared Gen 2 items classify ``name`` as secret and return ``name: null``
    (or omit ``name``) alongside ``origin: "agent"``. Normalize missing/blank
    ``name`` cleanly to ``None``, strip any unexpected secret/Stripe/PII fields,
    and enforce the closed 11-field ``payment_card`` allowlist (omitting
    ``payment_card`` entirely on non-disclosing ``state``/``availability``
    values or non-card items).
    """

    cleaned = {
        k: v
        for k, v in item.items()
        if k not in _VAULT_SECRET_RESPONSE_FIELDS
        and not (isinstance(k, str) and k.startswith("stripe_"))
    }
    raw_name = cleaned.get("name")
    if raw_name is None or (isinstance(raw_name, str) and not raw_name.strip()):
        cleaned["name"] = None

    raw_state = cleaned.get("state")
    state_str = raw_state.strip().lower() if isinstance(raw_state, str) else ""
    raw_availability = cleaned.get("availability")
    availability_str = raw_availability.strip().lower() if isinstance(raw_availability, str) else ""
    if (
        state_str in _VAULT_PAYMENT_CARD_NON_DISCLOSING_STATES
        or availability_str in _VAULT_PAYMENT_CARD_NON_DISCLOSING_STATES
        or cleaned.get("kind") != "payment_card"
    ):
        cleaned.pop("payment_card", None)
    elif "payment_card" in cleaned:
        card = _normalize_payment_card_metadata(cleaned["payment_card"])
        if card is None:
            cleaned.pop("payment_card", None)
        else:
            cleaned["payment_card"] = card

    return cleaned


def _normalize_vault_card_freeze_response(result: Mapping[str, Any]) -> dict[str, Any]:
    """Strip Stripe IDs/secrets and keep only closed fields from a card-freeze reply."""

    closed: dict[str, Any] = {}
    for key in _VAULT_CARD_FREEZE_RESPONSE_FIELDS:
        if key not in result or key == "payment_card":
            continue
        value = result[key]
        if key == "name":
            closed[key] = value.strip() if isinstance(value, str) and value.strip() else None
        elif key == "card_status":
            if isinstance(value, str) and value.strip():
                closed[key] = value.strip().lower()
        elif key in ("frozen_at", "state", "kind"):
            if value is None or (isinstance(value, str) and value.strip()):
                closed[key] = value.strip() if isinstance(value, str) else None

    if "payment_card" in result:
        card = _normalize_payment_card_metadata(result["payment_card"])
        if card is not None:
            closed["payment_card"] = card

    if "card_status" not in closed:
        nested = closed.get("payment_card")
        nested_status = nested.get("card_status") if isinstance(nested, Mapping) else None
        closed["card_status"] = (
            nested_status if isinstance(nested_status, str) and nested_status else "frozen"
        )
    return closed


@router.get(
    "/v1/desktop/vault/items/{vault_id}/{item_id}/status",
    response_model=CRUDResponse[Any],
    dependencies=[Depends(require_desktop)],
)
async def desktop_vault_item_status(
    vault_id: str,
    item_id: str,
    request: Request,
    config_manager: ConfigManager = Depends(get_config_manager),
) -> CRUDResponse[Any]:
    """Metadata-only status for one Vault item pill (never reveals plaintext)."""

    if request.query_params:
        _vault_bad_request("unexpected query parameter")
    if _VAULT_ID.fullmatch(vault_id) is None or _VAULT_ITEM_ID.fullmatch(item_id) is None:
        _vault_bad_request("invalid vault_id or item_id")
    result = await _desktop_vault_call(
        config_manager,
        lambda client: client.item_status(vault_id=vault_id, item_id=item_id),
        target=request,
    )
    if isinstance(result, Mapping):
        result = _normalize_vault_item_metadata(result)
    return reply(result)


@router.post(
    "/v1/desktop/vault/items/{vault_id}/{item_id}/freeze-card",
    response_model=CRUDResponse[Any],
    dependencies=[Depends(require_desktop)],
)
async def desktop_vault_freeze_card(
    vault_id: str,
    item_id: str,
    request: Request,
    config_manager: ConfigManager = Depends(get_config_manager),
) -> CRUDResponse[Any]:
    """Monotone-reducing emergency freeze for one Vault virtual card (RFC v2 §3.5).

    Proxies ``POST /v1/vaults/{vault_id}/cards/{item_id}/freeze`` using the
    signed-in person's bearer. No MFA step-up (strictly reduces spend authority),
    and strictly strips any raw Stripe identifiers from the response.
    """

    if request.query_params:
        _vault_bad_request("unexpected query parameter")
    if _VAULT_ID.fullmatch(vault_id) is None or _VAULT_ITEM_ID.fullmatch(item_id) is None:
        _vault_bad_request("invalid vault_id or item_id")
    result = await _desktop_vault_call(
        config_manager,
        lambda client: client.freeze_card(vault_id=vault_id, item_id=item_id),
        target=request,
    )
    if isinstance(result, Mapping):
        result = _normalize_vault_card_freeze_response(result)
    return reply(result)


@router.get(
    "/v1/desktop/vault/vaults",
    response_model=CRUDResponse[Any],
    dependencies=[Depends(require_desktop)],
)
async def desktop_vault_list_vaults(
    request: Request,
    config_manager: ConfigManager = Depends(get_config_manager),
) -> CRUDResponse[Any]:
    """Metadata-only list of Vaults in one tenant for the desktop picker."""

    cursor, limit = _parse_vault_paging(
        request, allowed_keys=frozenset({"tenant_id", "cursor", "limit"})
    )
    tenants = request.query_params.getlist("tenant_id")
    if len(tenants) != 1 or _VAULT_TENANT_UUID.fullmatch(tenants[0]) is None:
        _vault_bad_request("tenant_id must be a valid UUID")
    tenant_id = tenants[0]
    result = await _desktop_vault_call(
        config_manager,
        lambda client: client.list_vaults(tenant_id=tenant_id, cursor=cursor, limit=limit),
        target=request,
    )
    return reply(result)


@router.get(
    "/v1/desktop/vault/vaults/{vault_id}/items",
    response_model=CRUDResponse[Any],
    dependencies=[Depends(require_desktop)],
)
async def desktop_vault_list_items(
    vault_id: str,
    request: Request,
    config_manager: ConfigManager = Depends(get_config_manager),
) -> CRUDResponse[Any]:
    """Metadata-only list of items inside one Vault (never returns secret values)."""

    if _VAULT_ID.fullmatch(vault_id) is None:
        _vault_bad_request("invalid vault_id")
    cursor, limit = _parse_vault_paging(request, allowed_keys=frozenset({"cursor", "limit"}))
    result = await _desktop_vault_call(
        config_manager,
        lambda client: client.list_items(vault_id=vault_id, cursor=cursor, limit=limit),
        target=request,
    )
    if isinstance(result, Mapping):
        normalized = dict(result)
        items = normalized.get("items")
        if isinstance(items, list):
            normalized["items"] = [
                _normalize_vault_item_metadata(entry) if isinstance(entry, Mapping) else entry
                for entry in items
            ]
        result = normalized
    return reply(result)


# -- Team Bridge Crossing desktop routes (RFC §5.1/§5.3, PR #745) ------------
#
# All 20 canonical `/v1/desktop/team-bridge/crossing/*` routes mirror
# `agent-server`'s `/v1/messaging/crossing/*` surface (and `disconnect` on
# `/v1/messaging/conversations/:id/disconnect`), preserving strict input
# validation, lazy client imports (never pulling `httpx` at module scope),
# structured `BridgeRefusal` error codes (`403`/`404`/`409`/`422`/`429`/`503`)
# with `Retry-After`, and live `DesktopFeed` refresh signals on mutations.


def _require_crossing_request_id(request_id: str) -> None:
    if _CROSSING_REQUEST_ID.fullmatch(request_id) is None:
        _raise_read("invalid_request")


def _require_crossing_outbound_approval_id(approval_id: str) -> None:
    if _CROSSING_OUTBOUND_APPROVAL_ID.fullmatch(approval_id) is None:
        _raise_read("invalid_request")


def _require_crossing_inbound_approval_id(approval_id: str) -> None:
    if _CROSSING_INBOUND_APPROVAL_ID.fullmatch(approval_id) is None:
        _raise_read("invalid_request")


def _crossing_query(
    request: Request,
    allowed: frozenset[str],
    *,
    allowed_statuses: frozenset[str] | tuple[str, ...] | None = None,
) -> dict[str, str]:
    """Closed, single-valued query validator for Crossing GET/DELETE routes."""

    names = set(request.query_params)
    if names - allowed:
        _raise_read("invalid_request")
    out: dict[str, str] = {}
    for name in names:
        values = request.query_params.getlist(name)
        if len(values) != 1:
            _raise_read("invalid_request")
        val = values[0].strip()
        if not val or len(val) > 256:
            _raise_read("invalid_request")
        out[name] = val
    if "expected_account_id" in out and not is_account_id(out["expected_account_id"]):
        _raise_read("invalid_request")
    if "tenant_id" in out and _CROSSING_TENANT_ID.fullmatch(out["tenant_id"]) is None:
        _raise_read("invalid_request")
    if "conversation_id" in out and _CONVERSATION_ID.fullmatch(out["conversation_id"]) is None:
        _raise_read("invalid_request")
    if "endpoint_id" in out and _ENDPOINT_ID.fullmatch(out["endpoint_id"]) is None:
        _raise_read("invalid_request")
    if "direction" in out and out["direction"] not in CROSSING_REQUEST_DIRECTIONS:
        _raise_read("invalid_request")
    if "status" in out and (allowed_statuses is None or out["status"] not in allowed_statuses):
        _raise_read("invalid_request")
    return out


def _crossing_limit(query: Mapping[str, str]) -> int | None:
    raw = query.get("limit")
    if raw is None:
        return None
    if re.fullmatch(r"[0-9]+", raw) is None:
        _raise_read("invalid_request")
    val = int(raw)
    if not 1 <= val <= 200:
        _raise_read("invalid_request")
    return val


async def _crossing_reply(awaitable: Any) -> Any:
    """Await a Crossing client call and surface structured refusals + Retry-After."""

    from local_operator.team_bridge.client import BridgeRefusal, BridgeSignInRequired

    try:
        return await awaitable
    except BridgeSignInRequired as exc:
        _raise_sign_in(exc)
    except BridgeRefusal as exc:
        if exc.retry_after_seconds is not None and exc.http_status is not None:
            retry_s = max(0, int(exc.retry_after_seconds))
            detail = _refusal_detail(exc)
            detail["retry_after_seconds"] = retry_s
            detail["retry_after_ms"] = retry_s * 1000
            raise HTTPException(
                exc.http_status,
                detail,
                headers={"Retry-After": str(retry_s)},
            ) from None
        _raise_bridge(exc)
    except ValueError:
        _raise_read("invalid_request")


def _publish_crossing_refresh(request: Request, event_types: tuple[str, ...]) -> None:
    """Best-effort live SSE refresh to connected desktop windows after Crossing writes."""

    try:
        desktop_feed = getattr(getattr(request, "app", None), "state", None)
        feed_engine = getattr(desktop_feed, "desktop_feed", None)
        publisher = getattr(feed_engine, "publish_team_bridge_crossing", None)
        if callable(publisher):
            publisher(event_types)
    except Exception:  # noqa: BLE001 — live hint never fails an already-committed write
        pass


class _CrossingAccountGuardIn(_Strict):
    expected_account_id: str | None = Field(default=None, min_length=1, max_length=128)

    @model_validator(mode="after")
    def _validate_account(self) -> "_CrossingAccountGuardIn":
        if self.expected_account_id is not None and not is_account_id(self.expected_account_id):
            raise ValueError("expected_account_id is outside the accepted grammar")
        for tenant_field in ("tenant_id", "target_tenant_id"):
            val = getattr(self, tenant_field, None)
            if val is not None and _CROSSING_TENANT_ID.fullmatch(val) is None:
                raise ValueError(f"{tenant_field} is outside the accepted grammar")
        return self


class CrossingCreateRequestIn(_CrossingAccountGuardIn):
    tenant_id: str | None = Field(default=None, max_length=128)
    mode: Literal["new_channel", "existing_channel"]
    conversation_id: str | None = Field(default=None, max_length=128)
    target_email: str = Field(min_length=3, max_length=320)
    proposed_channel_name: str | None = Field(default=None, max_length=128)
    proposed_topic: str | None = Field(default=None, max_length=512)
    # Aligned with agent-server PR #745 Crossing note cap (500 chars).
    note: str | None = Field(default=None, max_length=500)

    @model_validator(mode="after")
    def _validate_mode(self) -> "CrossingCreateRequestIn":
        if self.mode not in CROSSING_REQUEST_MODES:
            raise ValueError("invalid crossing request mode")
        if self.mode == "existing_channel":
            if not self.conversation_id or _CONVERSATION_ID.fullmatch(self.conversation_id) is None:
                raise ValueError("conversation_id is required for existing_channel mode")
        elif (
            self.conversation_id is not None
            and _CONVERSATION_ID.fullmatch(self.conversation_id) is None
        ):
            raise ValueError("invalid conversation_id")
        return self


class CrossingAcceptRequestIn(_CrossingAccountGuardIn):
    tenant_id: str = Field(min_length=1, max_length=128)
    channel_name: str | None = Field(default=None, max_length=128)


class CrossingDeclineRequestIn(_CrossingAccountGuardIn):
    tenant_id: str | None = Field(default=None, max_length=128)


class CrossingResendRequestIn(_CrossingAccountGuardIn):
    tenant_id: str | None = Field(default=None, max_length=128)


class CrossingUpdateChannelIn(_CrossingAccountGuardIn):
    tenant_id: str | None = Field(default=None, max_length=128)
    local_name: str | None = Field(default=None, max_length=128)
    topic: str | None = Field(default=None, max_length=512)

    @model_validator(mode="after")
    def _has_field(self) -> "CrossingUpdateChannelIn":
        if not ({"local_name", "topic"} & self.model_fields_set):
            raise ValueError("local_name and/or topic must be provided")
        return self


class CrossingUpdatePolicyIn(_CrossingAccountGuardIn):
    tenant_id: str | None = Field(default=None, max_length=128)
    agent_outbound_policy: Literal["approval_required", "auto_send"] | None = None
    agent_inbound_policy: Literal["auto_engage", "approval_required"] | None = None

    @model_validator(mode="after")
    def _has_policy(self) -> "CrossingUpdatePolicyIn":
        if self.agent_outbound_policy is None and self.agent_inbound_policy is None:
            raise ValueError("at least one agent policy must be specified")
        if (
            self.agent_outbound_policy is not None
            and self.agent_outbound_policy not in CROSSING_OUTBOUND_POLICIES
        ):
            raise ValueError("invalid agent_outbound_policy")
        if (
            self.agent_inbound_policy is not None
            and self.agent_inbound_policy not in CROSSING_INBOUND_POLICIES
        ):
            raise ValueError("invalid agent_inbound_policy")
        return self


class CrossingAddMembersIn(_CrossingAccountGuardIn):
    tenant_id: str | None = Field(default=None, max_length=128)
    members: list[ConversationMemberIn] = Field(min_length=1, max_length=200)


class CrossingDisconnectIn(_CrossingAccountGuardIn):
    tenant_id: str | None = Field(default=None, max_length=128)
    target_tenant_id: str | None = Field(default=None, max_length=128)


class CrossingApproveOutboundIn(_CrossingAccountGuardIn):
    body: str | None = Field(default=None, max_length=32768)


@router.get("/v1/desktop/team-bridge/crossing/summary", response_model=CRUDResponse[Any])
async def crossing_summary(
    request: Request,
    config_manager: ConfigManager = Depends(get_config_manager),
) -> CRUDResponse[Any]:
    """Pending incoming Crossing requests and outbound/inbound agent approval counts."""

    query = _crossing_query(request, frozenset({"expected_account_id"}))
    client = _conversation_client(config_manager)
    return reply(
        await _crossing_reply(
            client.get_crossing_summary(expected_account_id=query.get("expected_account_id"))
        )
    )


@router.get("/v1/desktop/team-bridge/crossing/requests", response_model=CRUDResponse[Any])
async def crossing_list_requests(
    request: Request,
    config_manager: ConfigManager = Depends(get_config_manager),
) -> CRUDResponse[Any]:
    """List incoming and/or outgoing Team Bridge Crossing requests."""

    query = _crossing_query(
        request,
        frozenset({"direction", "tenant_id", "status", "limit", "expected_account_id"}),
        allowed_statuses=CROSSING_REQUEST_STATUSES,
    )
    client = _conversation_client(config_manager)
    return reply(
        await _crossing_reply(
            client.list_crossing_requests(
                direction=query.get("direction"),
                tenant_id=query.get("tenant_id"),
                status=query.get("status"),
                limit=_crossing_limit(query),
                expected_account_id=query.get("expected_account_id"),
            )
        )
    )


@router.post("/v1/desktop/team-bridge/crossing/requests", response_model=CRUDResponse[Any])
async def crossing_create_request(
    request: Request,
    body: CrossingCreateRequestIn,
    config_manager: ConfigManager = Depends(get_config_manager),
) -> CRUDResponse[Any]:
    """Create a new Team Bridge Crossing shared channel request."""

    _refuse_write_scope(request)
    raw_idem = request.headers.get("Idempotency-Key")
    idempotency_key: str | None = None
    if raw_idem is not None:
        cleaned_idem = raw_idem.strip()
        if not cleaned_idem or _CROSSING_IDEMPOTENCY_KEY.fullmatch(cleaned_idem) is None:
            _raise_read("invalid_request")
        idempotency_key = cleaned_idem
    client = _conversation_client(config_manager)
    result = await _crossing_reply(
        client.create_crossing_request(
            mode=body.mode,
            target_email=body.target_email,
            idempotency_key=idempotency_key,
            tenant_id=body.tenant_id,
            conversation_id=body.conversation_id,
            proposed_channel_name=body.proposed_channel_name,
            proposed_topic=body.proposed_topic,
            note=body.note,
            expected_account_id=body.expected_account_id,
        )
    )
    _publish_crossing_refresh(request, ("crossing_request_changed",))
    return reply(result)


@router.post(
    "/v1/desktop/team-bridge/crossing/requests/{request_id}/accept",
    response_model=CRUDResponse[Any],
)
async def crossing_accept_request(
    request_id: str,
    request: Request,
    body: CrossingAcceptRequestIn,
    config_manager: ConfigManager = Depends(get_config_manager),
) -> CRUDResponse[Any]:
    """Accept an incoming Team Bridge Crossing request."""

    _require_crossing_request_id(request_id)
    _refuse_write_scope(request)
    client = _conversation_client(config_manager)
    result = await _crossing_reply(
        client.accept_crossing_request(
            request_id,
            tenant_id=body.tenant_id,
            channel_name=body.channel_name,
            expected_account_id=body.expected_account_id,
        )
    )
    _publish_crossing_refresh(request, ("crossing_request_changed",))
    return reply(result)


@router.post(
    "/v1/desktop/team-bridge/crossing/requests/{request_id}/decline",
    response_model=CRUDResponse[Any],
)
async def crossing_decline_request(
    request_id: str,
    request: Request,
    body: CrossingDeclineRequestIn | None = Body(default=None),
    config_manager: ConfigManager = Depends(get_config_manager),
) -> CRUDResponse[Any]:
    """Decline a pending incoming Team Bridge Crossing request.

    Optional ``tenant_id`` (body or query param) scopes an organization admin's
    decline of an admin-escalated request to that organization; direct
    recipients omit it and may send an empty body.
    """

    _require_crossing_request_id(request_id)
    _refuse_write_scope(request)
    query = _crossing_query(request, frozenset({"tenant_id", "expected_account_id"}))
    body_tenant_id = body.tenant_id if body is not None else None
    query_tenant_id = query.get("tenant_id")
    if (
        body_tenant_id is not None
        and query_tenant_id is not None
        and body_tenant_id != query_tenant_id
    ):
        _raise_read("invalid_request")
    body_account_id = body.expected_account_id if body is not None else None
    query_account_id = query.get("expected_account_id")
    if (
        body_account_id is not None
        and query_account_id is not None
        and body_account_id != query_account_id
    ):
        _raise_read("invalid_request")
    tenant_id = body_tenant_id or query_tenant_id
    expected_account_id = body_account_id or query_account_id
    client = _conversation_client(config_manager)
    result = await _crossing_reply(
        client.decline_crossing_request(
            request_id,
            tenant_id=tenant_id,
            expected_account_id=expected_account_id,
        )
    )
    _publish_crossing_refresh(request, ("crossing_request_changed",))
    return reply(result)


@router.delete(
    "/v1/desktop/team-bridge/crossing/requests/{request_id}",
    response_model=CRUDResponse[Any],
)
async def crossing_withdraw_request(
    request_id: str,
    request: Request,
    config_manager: ConfigManager = Depends(get_config_manager),
) -> CRUDResponse[Any]:
    """Withdraw a pending outgoing Team Bridge Crossing request."""

    _require_crossing_request_id(request_id)
    _refuse_write_scope(request)
    query = _crossing_query(request, frozenset({"tenant_id", "expected_account_id"}))
    client = _conversation_client(config_manager)
    result = await _crossing_reply(
        client.withdraw_crossing_request(
            request_id,
            tenant_id=query.get("tenant_id"),
            expected_account_id=query.get("expected_account_id"),
        )
    )
    _publish_crossing_refresh(request, ("crossing_request_changed",))
    return reply(result)


@router.post(
    "/v1/desktop/team-bridge/crossing/requests/{request_id}/resend",
    response_model=CRUDResponse[Any],
)
async def crossing_resend_request(
    request_id: str,
    request: Request,
    body: CrossingResendRequestIn | None = Body(default=None),
    config_manager: ConfigManager = Depends(get_config_manager),
) -> CRUDResponse[Any]:
    """Resend an outgoing pending Crossing request."""

    _require_crossing_request_id(request_id)
    _refuse_write_scope(request)
    query = _crossing_query(request, frozenset({"tenant_id", "expected_account_id"}))
    tenant_id = (body.tenant_id if body is not None else None) or query.get("tenant_id")
    expected_account_id = (body.expected_account_id if body is not None else None) or query.get(
        "expected_account_id"
    )
    client = _conversation_client(config_manager)
    result = await _crossing_reply(
        client.resend_crossing_request(
            request_id,
            tenant_id=tenant_id,
            expected_account_id=expected_account_id,
        )
    )
    _publish_crossing_refresh(request, ("crossing_request_changed",))
    return reply(result)


@router.get("/v1/desktop/team-bridge/crossing/channels", response_model=CRUDResponse[Any])
async def crossing_list_channels(
    request: Request,
    config_manager: ConfigManager = Depends(get_config_manager),
) -> CRUDResponse[Any]:
    """List external Crossing shared channels connected to an organization."""

    query = _crossing_query(
        request,
        frozenset({"tenant_id", "status", "limit", "expected_account_id"}),
        allowed_statuses=CROSSING_CHANNEL_STATUSES,
    )
    client = _conversation_client(config_manager)
    return reply(
        await _crossing_reply(
            client.list_crossing_channels(
                tenant_id=query.get("tenant_id"),
                status=query.get("status"),
                limit=_crossing_limit(query),
                expected_account_id=query.get("expected_account_id"),
            )
        )
    )


@router.get(
    "/v1/desktop/team-bridge/crossing/channels/{conversation_id}",
    response_model=CRUDResponse[Any],
)
async def crossing_get_channel(
    conversation_id: str,
    request: Request,
    config_manager: ConfigManager = Depends(get_config_manager),
) -> CRUDResponse[Any]:
    """Get metadata and rosters for one external Crossing shared channel."""

    _require_conversation_id(conversation_id)
    query = _crossing_query(request, frozenset({"tenant_id", "expected_account_id"}))
    client = _conversation_client(config_manager)
    return reply(
        await _crossing_reply(
            client.get_crossing_channel(
                conversation_id,
                tenant_id=query.get("tenant_id"),
                expected_account_id=query.get("expected_account_id"),
            )
        )
    )


@router.patch(
    "/v1/desktop/team-bridge/crossing/channels/{conversation_id}",
    response_model=CRUDResponse[Any],
)
async def crossing_update_channel(
    conversation_id: str,
    request: Request,
    body: CrossingUpdateChannelIn,
    config_manager: ConfigManager = Depends(get_config_manager),
) -> CRUDResponse[Any]:
    """Update local channel name and/or shared topic (Host org only) on a Crossing channel."""

    _require_conversation_id(conversation_id)
    _refuse_write_scope(request)
    client = _conversation_client(config_manager)
    kwargs: dict[str, Any] = {
        "tenant_id": body.tenant_id,
        "expected_account_id": body.expected_account_id,
    }
    if "local_name" in body.model_fields_set:
        kwargs["local_name"] = body.local_name
    if "topic" in body.model_fields_set:
        kwargs["topic"] = body.topic
    return reply(await _crossing_reply(client.update_crossing_channel(conversation_id, **kwargs)))


@router.patch(
    "/v1/desktop/team-bridge/crossing/channels/{conversation_id}/policy",
    response_model=CRUDResponse[Any],
)
async def crossing_update_channel_policy(
    conversation_id: str,
    request: Request,
    body: CrossingUpdatePolicyIn,
    config_manager: ConfigManager = Depends(get_config_manager),
) -> CRUDResponse[Any]:
    """Update per-org outbound and/or inbound agent governance policies."""

    _require_conversation_id(conversation_id)
    _refuse_write_scope(request)
    client = _conversation_client(config_manager)
    return reply(
        await _crossing_reply(
            client.update_crossing_channel_policy(
                conversation_id,
                tenant_id=body.tenant_id,
                agent_outbound_policy=body.agent_outbound_policy,
                agent_inbound_policy=body.agent_inbound_policy,
                expected_account_id=body.expected_account_id,
            )
        )
    )


@router.post(
    "/v1/desktop/team-bridge/crossing/channels/{conversation_id}/members",
    response_model=CRUDResponse[Any],
)
async def crossing_add_channel_members(
    conversation_id: str,
    request: Request,
    body: CrossingAddMembersIn,
    config_manager: ConfigManager = Depends(get_config_manager),
) -> CRUDResponse[Any]:
    """Add own-organization members to an external Crossing shared channel."""

    _require_conversation_id(conversation_id)
    _refuse_write_scope(request)
    client = _conversation_client(config_manager)
    members = [m.model_dump(exclude_none=True) for m in body.members]
    return reply(
        await _crossing_reply(
            client.add_crossing_channel_members(
                conversation_id,
                members,
                tenant_id=body.tenant_id,
                expected_account_id=body.expected_account_id,
            )
        )
    )


@router.delete(
    "/v1/desktop/team-bridge/crossing/channels/{conversation_id}/members/{account_id}",
    response_model=CRUDResponse[Any],
)
async def crossing_remove_channel_member(
    conversation_id: str,
    account_id: str,
    request: Request,
    config_manager: ConfigManager = Depends(get_config_manager),
) -> CRUDResponse[Any]:
    """Remove an own-organization member from an external Crossing shared channel."""

    _require_conversation_id(conversation_id)
    _require_account_id(account_id)
    _refuse_write_scope(request)
    query = _crossing_query(request, frozenset({"tenant_id", "endpoint_id", "expected_account_id"}))
    client = _conversation_client(config_manager)
    return reply(
        await _crossing_reply(
            client.remove_crossing_channel_member(
                conversation_id,
                account_id,
                tenant_id=query.get("tenant_id"),
                endpoint_id=query.get("endpoint_id"),
                expected_account_id=query.get("expected_account_id"),
            )
        )
    )


@router.post(
    "/v1/desktop/team-bridge/crossing/channels/{conversation_id}/disconnect",
    response_model=CRUDResponse[Any],
)
async def crossing_disconnect_channel(
    conversation_id: str,
    request: Request,
    body: CrossingDisconnectIn | None = Body(default=None),
    config_manager: ConfigManager = Depends(get_config_manager),
) -> CRUDResponse[Any]:
    """Disconnect caller's org (or Host disconnecting another org) from a Crossing channel."""

    _require_conversation_id(conversation_id)
    _refuse_write_scope(request)
    query = _crossing_query(request, frozenset({"tenant_id", "expected_account_id"}))
    tenant_id = (body.tenant_id if body is not None else None) or query.get("tenant_id")
    target_tenant_id = body.target_tenant_id if body is not None else None
    expected_account_id = (body.expected_account_id if body is not None else None) or query.get(
        "expected_account_id"
    )
    client = _conversation_client(config_manager)
    result = await _crossing_reply(
        client.disconnect_crossing_channel(
            conversation_id,
            tenant_id=tenant_id,
            target_tenant_id=target_tenant_id,
            expected_account_id=expected_account_id,
        )
    )
    _publish_crossing_refresh(request, ("crossing_request_changed",))
    return reply(result)


@router.get(
    "/v1/desktop/team-bridge/crossing/outbound-approvals",
    response_model=CRUDResponse[Any],
)
async def crossing_list_outbound_approvals(
    request: Request,
    config_manager: ConfigManager = Depends(get_config_manager),
) -> CRUDResponse[Any]:
    """Human-only: list staged outbound agent/MCP messages waiting for owner approval."""

    query = _crossing_query(
        request,
        frozenset({"tenant_id", "conversation_id", "status", "limit", "expected_account_id"}),
        allowed_statuses=CROSSING_OUTBOUND_APPROVAL_STATUSES,
    )
    client = _conversation_client(config_manager)
    return reply(
        await _crossing_reply(
            client.list_crossing_outbound_approvals(
                tenant_id=query.get("tenant_id"),
                conversation_id=query.get("conversation_id"),
                status=query.get("status"),
                limit=_crossing_limit(query),
                expected_account_id=query.get("expected_account_id"),
            )
        )
    )


@router.post(
    "/v1/desktop/team-bridge/crossing/outbound-approvals/{approval_id}/approve",
    response_model=CRUDResponse[Any],
)
async def crossing_approve_outbound(
    approval_id: str,
    request: Request,
    body: CrossingApproveOutboundIn | None = Body(default=None),
    config_manager: ConfigManager = Depends(get_config_manager),
) -> CRUDResponse[Any]:
    """Human-only: approve and send a staged outbound Crossing message."""

    _require_crossing_outbound_approval_id(approval_id)
    _refuse_write_scope(request)
    client = _conversation_client(config_manager)
    result = await _crossing_reply(
        client.approve_crossing_outbound(
            approval_id,
            body=body.body if body is not None else None,
            expected_account_id=body.expected_account_id if body is not None else None,
        )
    )
    _publish_crossing_refresh(request, ("crossing_approval_changed",))
    return reply(result)


@router.post(
    "/v1/desktop/team-bridge/crossing/outbound-approvals/{approval_id}/reject",
    response_model=CRUDResponse[Any],
)
async def crossing_reject_outbound(
    approval_id: str,
    request: Request,
    body: _CrossingAccountGuardIn | None = Body(default=None),
    config_manager: ConfigManager = Depends(get_config_manager),
) -> CRUDResponse[Any]:
    """Human-only: reject a staged outbound Crossing message."""

    _require_crossing_outbound_approval_id(approval_id)
    _refuse_write_scope(request)
    client = _conversation_client(config_manager)
    result = await _crossing_reply(
        client.reject_crossing_outbound(
            approval_id,
            expected_account_id=body.expected_account_id if body is not None else None,
        )
    )
    _publish_crossing_refresh(request, ("crossing_approval_changed",))
    return reply(result)


@router.get(
    "/v1/desktop/team-bridge/crossing/inbound-approvals",
    response_model=CRUDResponse[Any],
)
async def crossing_list_inbound_approvals(
    request: Request,
    config_manager: ConfigManager = Depends(get_config_manager),
) -> CRUDResponse[Any]:
    """Human-only: list held incoming external messages awaiting owner release."""

    query = _crossing_query(
        request,
        frozenset({"tenant_id", "conversation_id", "status", "limit", "expected_account_id"}),
        allowed_statuses=CROSSING_INBOUND_APPROVAL_STATUSES,
    )
    client = _conversation_client(config_manager)
    return reply(
        await _crossing_reply(
            client.list_crossing_inbound_approvals(
                tenant_id=query.get("tenant_id"),
                conversation_id=query.get("conversation_id"),
                status=query.get("status"),
                limit=_crossing_limit(query),
                expected_account_id=query.get("expected_account_id"),
            )
        )
    )


@router.post(
    "/v1/desktop/team-bridge/crossing/inbound-approvals/{approval_id}/release",
    response_model=CRUDResponse[Any],
)
async def crossing_release_inbound(
    approval_id: str,
    request: Request,
    body: _CrossingAccountGuardIn | None = Body(default=None),
    config_manager: ConfigManager = Depends(get_config_manager),
) -> CRUDResponse[Any]:
    """Human-only: release a held inbound Crossing message to the owner's agents."""

    _require_crossing_inbound_approval_id(approval_id)
    _refuse_write_scope(request)
    client = _conversation_client(config_manager)
    result = await _crossing_reply(
        client.release_crossing_inbound(
            approval_id,
            expected_account_id=body.expected_account_id if body is not None else None,
        )
    )
    _publish_crossing_refresh(request, ("crossing_approval_changed",))
    return reply(result)


@router.post(
    "/v1/desktop/team-bridge/crossing/inbound-approvals/{approval_id}/discard",
    response_model=CRUDResponse[Any],
)
async def crossing_discard_inbound(
    approval_id: str,
    request: Request,
    body: _CrossingAccountGuardIn | None = Body(default=None),
    config_manager: ConfigManager = Depends(get_config_manager),
) -> CRUDResponse[Any]:
    """Human-only: discard a held inbound Crossing message so agents never see it."""

    _require_crossing_inbound_approval_id(approval_id)
    _refuse_write_scope(request)
    client = _conversation_client(config_manager)
    result = await _crossing_reply(
        client.discard_crossing_inbound(
            approval_id,
            expected_account_id=body.expected_account_id if body is not None else None,
        )
    )
    _publish_crossing_refresh(request, ("crossing_approval_changed",))
    return reply(result)
